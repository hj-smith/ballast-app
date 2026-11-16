"""INV-010 可复跑验收：账户、持仓、代码均为编造数据。"""
import sqlite3
from datetime import date
from decimal import Decimal

from invest.modules.data import get_security, resolve
from invest.modules.ledger import Account, AccountState, Lot, init_schema, save_state
from invest.modules.portfolio import checkup, refresh_prices, render_checkup_html
from invest.platform.runtime.paths import ACCOUNTS_DB, PROJECT_ROOT

DAY = date(2026, 11, 16)
REPORT_ROOT = PROJECT_ROOT / "报告" / "持仓体检"
ACCOUNT = "INV-010-虚构-体检账户"
ACCOUNT_MISSING = "INV-010-虚构-缺价账户"
MISSING_CODE = "600083"  # 已退市，日线库补了也只有旧价
D = Decimal


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def build(account_id, rows, cash="10000"):
    state = AccountState(Account(account_id, "REAL", opening_cash=D(cash), opening_as_of=DAY))
    for seq, (code, qty, cost) in enumerate(rows):
        state.lots.append(Lot(f"OPENING:{seq}", resolve("SSE", code, DAY), "OPENING", None, None,
                              qty, None if cost is None else D(cost),
                              "CONFIRMED" if cost is not None else "PENDING"))
    ACCOUNTS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ACCOUNTS_DB)
    init_schema(conn)
    save_state(conn, state)
    conn.close()
    return state


def main():
    print("全部样例均为编造账户与编造持仓，不代表任何真实账户。")
    print(f"例 1：按 {DAY} 收盘价估值、权重与 HHI")
    build(ACCOUNT, [("600036", 1000, "40000.00"), ("513650", 5000, "9500.00")])
    result = checkup(ACCOUNT, DAY)
    stock, etf = result["holdings"]
    check("总市值", result["totals"]["market_value"], D("53170"))
    check("已估值部分 / 未估值证券数",
          (result["totals"]["valued_market_value"], result["totals"]["unpriced_count"]),
          (D("53170"), 0))
    check("现金", result["totals"]["cash"], D("10000"))
    check("600036 收盘价与日期 / 市值", (stock.price, stock.price_date, stock.market_value),
          (D("43.40"), DAY, D("43400")))
    check("513650 收盘价与日期 / 市值", (etf.price, etf.price_date, etf.market_value),
          (D("1.954"), DAY, D("9770")))
    check("权重（保留 5 位）", [stock.weight, etf.weight], [D("0.81625"), D("0.18375")])
    check("前 1/3/5 大集中度",
          (result["concentration"]["top1"], result["concentration"]["top3"],
           result["concentration"]["top5"]),
          (D("0.81625"), D("1.00000"), D("1.00000")))
    check("HHI", result["concentration"]["hhi"], D("0.70003"))
    check("板块 / 品种", [(stock.board, stock.instrument_type), (etf.board, etf.instrument_type)],
          [("MAIN", "STOCK"), ("ETF", "ETF")])
    check("可卖数量待确认", [stock.sellable_qty, etf.sellable_qty], [None, None])

    print("例 2：浮动盈亏与收益率")
    check("600036 浮动盈亏", stock.pnl, D("3400"))
    check("513650 浮动盈亏", etf.pnl, D("270"))
    check("收益率（保留 5 位）", [stock.pnl_pct, etf.pnl_pct], [D("0.08500"), D("0.02842")])
    print("手算：(43.40 − 40.00) × 1000 = 3400；(1.954 − 1.90) × 5000 = 270。")

    print(f"例 3：加一只补不到价的 {MISSING_CODE}，HHI 标不可用")
    build(ACCOUNT_MISSING, [("600036", 1000, "40000.00"), ("513650", 5000, "9500.00"),
                            (MISSING_CODE, 100, "500.00")])
    refresh = refresh_prices(ACCOUNT_MISSING, DAY)
    for item in refresh["refreshed"]:
        print(f"  补价：{item['code']} {item['name']}　各来源 {item['sources']}")
    print(f"  失败原文：{refresh['failed']}")
    missing = checkup(ACCOUNT_MISSING, DAY)
    check("补价后仍无近价", [holding.price for holding in missing["holdings"]],
          [D("43.40"), D("1.954"), None])
    print(f"  缺价原因：{missing['holdings'][2].price_reason}")
    check("完整市值不可用 / 已估值部分 / 未估值证券数",
          (missing["totals"]["market_value"], missing["totals"]["valued_market_value"],
           missing["totals"]["unpriced_count"]),
          (None, D("53170"), 1))
    check("HHI 状态与前 1 大", (missing["concentration"]["status"],
                              missing["concentration"]["hhi"],
                              missing["concentration"]["top1"]),
          ("UNAVAILABLE", None, None))
    print(f"  不可用原因：{missing['concentration']['reason']}")
    check("权重不给假数字", [holding.weight for holding in missing["holdings"]], [None, None, None])

    print("例 4：生成单文件 HTML 并读回检查")
    path = render_checkup_html(result, REPORT_ROOT / f"持仓体检_{ACCOUNT}_{DAY}.html")
    text = path.read_text(encoding="utf-8")
    print(f"  文件：{path}　大小 {path.stat().st_size} 字节")
    check("无外部链接与本地存储", [token in text for token in
                                ("http://", "https://", "localStorage")], [False, False, False])
    check("页脚写明数据日期与来源", ("数据日期：2026-11-16" in text, "新浪日线（原价，不复权）" in text),
          (True, True))
    print(f"例 5：证券属性按估值日 {DAY} 取版本（ETF 的 valid_from 是真实上市日）")
    for holding in result["holdings"]:
        record = get_security(holding.security_id, DAY)
        check(f"{holding.code} 名称/板块/品种/代码 = 当日版本",
              (holding.name, holding.board, holding.instrument_type, holding.code),
              (record["name"], record["board"], record["instrument_type"], record["code"]))
    etf_id = resolve("SSE", "513650", DAY)
    check("513650 当日版本的上市日", get_security(etf_id, DAY)["list_date"], date(2023, 4, 4))
    try:
        get_security(etf_id, date(2023, 4, 3))
    except LookupError as error:
        print(f"  上市日前一天 2023-04-03 查不到版本，原文：{error}")

    print("验收通过：五个例子全部实际 = 期望。")


if __name__ == "__main__":
    main()
