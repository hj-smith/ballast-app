"""INV-016 可复跑验收：账户与批次全部编造，公司行动与行情用 std 本地数据。

六个例子：招行 2026 年中分红进账本 → 送转新批次 → 快照期初不补 → 重跑不重复 →
股息视图（TTM、股息率、年度估算、已到账、应收、已公布未除权）→ 体检与 HTML 的股息一节。
"""
import json
import sqlite3
from datetime import date
from decimal import Decimal

from invest.modules.data import resolve
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.imports.staging import SCHEMA as IMPORTS_SCHEMA
from invest.modules.ledger import (
    Account, AccountState, Lot, apply_corporate_actions, init_applied_table, init_schema,
    save_state, sellable_qty, total_qty,
)
from invest.modules.portfolio import (
    checkup, dividend_view, render_checkup_html, ttm_cash_per_share,
)
from invest.platform.runtime.paths import ACCOUNTS_DB, PROJECT_ROOT

DAY = date(2026, 11, 16)
CMC = resolve("SSE", "600036", DAY)      # 招商银行
CMCC = resolve("SSE", "600941", DAY)     # 中国移动
YCM = resolve("SZSE", "002181", DAY)     # 粤传媒（已公布未除权的例子）
ETF = resolve("SSE", "513650", DAY)      # 标普 500ETF 南方（ETF 分红没接入）
REPORT_ROOT = PROJECT_ROOT / "报告" / "持仓体检"
D = Decimal


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def _connect():
    ACCOUNTS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ACCOUNTS_DB)
    init_schema(conn)
    init_applied_table(conn)
    return conn


def build(account_id, rows, cash="10000", on=None):
    """rows：(security_id, qty, 成本合计或 None, acquired_trading_date, sellable_from[, lot_id])。

    同名账户重建时清掉它以前的公司行动处理记录，例子才能反复跑。
    """
    on = on or DAY
    state = AccountState(Account(account_id, "REAL", opening_cash=D(cash), opening_as_of=on))
    for seq, row in enumerate(rows):
        security_id, qty, cost, acquired, sellable = row[:5]
        lot_id = row[5] if len(row) > 5 else (
            f"BUY:{account_id}:{seq}" if acquired else f"OPENING:{account_id}:{seq}")
        state.lots.append(Lot(lot_id, security_id, "BUY" if acquired else "OPENING", acquired,
                              sellable, qty, None if cost is None else D(cost),
                              "PENDING" if cost is None else "CONFIRMED"))
    conn = _connect()
    conn.execute("DELETE FROM ledger_action_applied WHERE account_id = ?", (account_id,))
    conn.commit()
    save_state(conn, state)
    conn.close()
    return state


def save(state):
    conn = _connect()
    save_state(conn, state)
    conn.close()


def applied_rows(account_id):
    conn = _connect()
    count = conn.execute("SELECT count(*) FROM ledger_action_applied WHERE account_id = ?",
                         (account_id,)).fetchone()[0]
    conn.close()
    return count


def main():
    print("全部样例均为编造账户与编造批次，行情与公司行动取 std 本地数据。")
    actions = load_corporate_actions().to_dict("records")

    print("\n例 1：招商银行 2026 年中分红进账本（10 派 10.03 元）")
    state = build("INV-016-虚构-招行分红",
                  [(CMC, 1000, "43000.00", date(2026, 6, 30), date(2026, 7, 1))])
    records = apply_corporate_actions(state, actions, date(2026, 7, 10))
    cash = next(record for record in records
                if record["action_type"] == "CASH_DIVIDEND"
                and record["ex_date"] == date(2026, 7, 10))
    check("处理状态 / 每股派息", (cash["status"], cash["per_share"]), ("APPLIED", D("1.003")))
    check("持股 / 应收金额", (cash["qty"], cash["amount"]), (1000, D("1003.000")))
    check("到账日 / 派息日依据", (cash["pay_date"], cash["pay_date_rule"]),
          (date(2026, 7, 10), "CNINFO"))
    check("依据来源", cash["sources"], ("cninfo", "eastmoney", "sina"))
    check("到账后现金 / 应收已结清",
          (state.cash, [(item.amount, item.settled) for item in state.receivables]),
          (D("11003.000"), [(D("1003.000"), True)]))
    print("  手算：1000 × 1.003 = 1003.00 元。每股 1.003 = 10 派 10.03 元 ÷ 10；登记日 07-09、"
          "除息日 07-10（三源一致）；派息日 07-10 取巨潮（新浪没有这个字段）。")

    print("\n例 2：编造 10 送 2 转 3，1000 股变 1500 股、新批次零成本")
    state = build("INV-016-虚构-送转",
                  [(CMC, 1000, "43000.00", date(2026, 6, 30), date(2026, 7, 1))])
    bonus = [
        {"security_id": CMC, "action_type": "BONUS_SHARE", "ratio_per_share": "0.2",
         "announce_date": "2026-06-01", "record_date": "2026-07-09", "ex_date": "2026-07-10",
         "plan_status": "实施", "source": "sina"},
        {"security_id": CMC, "action_type": "TRANSFER_SHARE", "ratio_per_share": "0.3",
         "announce_date": "2026-06-01", "record_date": "2026-07-09", "ex_date": "2026-07-10",
         "plan_status": "实施", "source": "sina"},
    ]
    records = apply_corporate_actions(state, bonus, date(2026, 7, 10))
    row = next(record for record in records if record["action_type"] == "BONUS_SHARE")
    check("送转比例（送 0.2 + 转 0.3） / 新增股数", (row["per_share"], row["qty"]), (D("0.5"), 500))
    check("总股数", total_qty(state, CMC), 1500)
    check("新批次零成本、上市日起可卖",
          [(lot.qty_remaining, lot.cost_basis, lot.sellable_from)
           for lot in state.lots if lot.origin == "BONUS"],
          [(500, D("0"), date(2026, 7, 10))])
    check("上市日缺失按除权日", (row["listing_date"], row["listing_date_rule"]),
          (date(2026, 7, 10), "EX_DATE"))
    check("07-10 可卖", sellable_qty(state, CMC, date(2026, 7, 10)), 1500)

    print("\n例 3：2026-08-01 快照导入的 1000 股招行，07-10 那次分红不补")
    state = build("INV-016-虚构-快照期初",
                  [(CMC, 1000, "43000.00", None, date(2026, 8, 1))])
    records = apply_corporate_actions(state, actions, DAY)
    skipped = [record for record in records
               if record["status"] == "SKIPPED" and record["ex_date"] == date(2026, 7, 10)]
    check("07-10 派息列为不处理",
          [(record["action_type"], record["reason"]) for record in skipped],
          [("CASH_DIVIDEND", "除权日 2026-07-10 不晚于起点 2026-08-01，不补")])
    check("现金不动 / 没有应收 / 没有入账", (state.cash, state.receivables,
                                            [record for record in records
                                             if record["status"] == "APPLIED"]),
          (D("10000"), [], []))
    print("  快照日之前的行动一律不补：那时持有多少不知道。")

    print("\n例 3b：期初批次没有可卖日期时，快照日取导入行的 statement_as_of")
    batch_id, row_id = "INV016-BATCH", "INV016-ROW"
    conn = _connect()
    for sql in IMPORTS_SCHEMA:
        conn.execute(sql)
    conn.execute("INSERT OR REPLACE INTO imports_batch"
                 " (batch_id, account_id, source_kind, statement_kind, received_at, status)"
                 " VALUES (?, ?, ?, ?, ?, ?)",
                 (batch_id, "INV-016-虚构-快照无日", "MANUAL", "POSITION_SNAPSHOT",
                  "2026-08-02T01:30:00+00:00", "CONFIRMED"))
    conn.execute("INSERT OR REPLACE INTO imports_row"
                 " (row_id, batch_id, line_number, normalized_fields, row_status)"
                 " VALUES (?, ?, ?, ?, ?)",
                 (row_id, batch_id, 1, json.dumps({"statement_as_of": "2026-08-01"},
                                                  ensure_ascii=False), "APPLIED"))
    conn.commit()
    conn.close()
    state = build("INV-016-虚构-快照无日",
                  [(CMC, 1000, "43000.00", None, None, f"IMPORT:{row_id}")])
    records = apply_corporate_actions(state, actions, DAY)
    skipped = [record for record in records
               if record["status"] == "SKIPPED" and record["ex_date"] == date(2026, 7, 10)]
    check("statement_as_of 当快照日，07-10 同样不补", len(skipped), 1)
    check("现金不动", state.cash, D("10000"))

    print("\n例 4：连跑两次 apply_corporate_actions，第二次处理 0 条、现金不变")
    state = build("INV-016-虚构-重跑",
                  [(CMC, 1000, "43000.00", date(2026, 6, 30), date(2026, 7, 1))])
    first = apply_corporate_actions(state, actions, DAY)
    cash_after_first = state.cash
    second = apply_corporate_actions(state, actions, DAY)
    check("第一次处理条数 / 现金", (sum(1 for r in first if r["status"] == "APPLIED"),
                              cash_after_first), (1, D("11003.000")))
    check("第二次处理 0 条", sum(1 for r in second if r["status"] == "APPLIED"), 0)
    check("第二次列为已处理",
          [record["reason"] for record in second if record["status"] == "ALREADY_APPLIED"],
          ["同一行动已处理过，不重复派息"])
    check("现金不变", state.cash, cash_after_first)
    check("处理记录表只一条", applied_rows("INV-016-虚构-重跑"), 1)

    print("\n例 5：股息视图——600036、600941 的 TTM 每股、股息率、年度估算（价格用 std 收盘价）")
    state = build("INV-016-虚构-股息视图",
                  [(CMC, 1000, "43000.00", date(2026, 6, 30), date(2026, 7, 1)),
                   (CMCC, 500, "52000.00", date(2026, 6, 30), date(2026, 7, 1))])
    apply_corporate_actions(state, actions, DAY)
    save(state)
    view = dividend_view("INV-016-虚构-股息视图", DAY)
    rows = {row["code"]: row for row in view["holdings"]}
    check("600036 TTM 每股（1.013 + 1.003）",
          ttm_cash_per_share(CMC, DAY), D("2.016"))
    check("600941 TTM 每股（2.2012 + 2.5100）",
          ttm_cash_per_share(CMCC, DAY), D("4.7112"))
    check("600036 股息率（2.016 / 43.40）", rows["600036"]["dividend_yield"], D("0.04645"))
    check("600941 股息率（4.7112 / 104.49）", rows["600941"]["dividend_yield"], D("0.04509"))
    check("600036 年度估算（2.016 × 1000）", rows["600036"]["annual_dividend"], D("2016.000"))
    check("600941 年度估算（4.7112 × 500）", rows["600941"]["annual_dividend"], D("2355.6000"))
    check("已到账（1003.00 / 1255.00）",
          (rows["600036"]["received_cash"], rows["600941"]["received_cash"]),
          (D("1003.000"), D("1255.000")))
    check("应收未到账", (rows["600036"]["receivable"], rows["600941"]["receivable"]),
          (D("0"), D("0")))
    check("合计年度估算（2016.00 + 2355.60）", view["totals"]["annual_dividend"], D("4371.6000"))
    check("组合股息率（4371.60 / 95645.00）", view["totals"]["dividend_yield"], D("0.04571"))
    check("已到账合计", view["totals"]["received_cash"], D("2258.000"))
    print("  手算：证券市值 43.40 × 1000 + 104.49 × 500 = 95645.00；"
          "4371.60 / 95645.00 = 4.571%；两笔到账都在窗口内（招行 07-10、移动 09-30）。")

    print("\n例 5b：已公布未除权（粤传媒 0.015 元董事会决议通过）与 ETF 分红未接入")
    state = build("INV-016-虚构-待除权与ETF",
                  [(YCM, 2000, "20000.00", date(2026, 7, 1), date(2026, 7, 2)),
                   (ETF, 5000, "9500.00", date(2026, 7, 1), date(2026, 7, 2))])
    apply_corporate_actions(state, actions, DAY)
    save(state)
    view = dividend_view("INV-016-虚构-待除权与ETF", DAY)
    rows = {row["code"]: row for row in view["holdings"]}
    check("002181 TTM 每股（08-06 除息 0.063）", rows["002181"]["ttm_cash_per_share"],
          D("0.063"))
    check("002181 股息率（0.063 / 10.74）", rows["002181"]["dividend_yield"], D("0.00587"))
    check("002181 年度估算（0.063 × 2000） / 已到账",
          (rows["002181"]["annual_dividend"], rows["002181"]["received_cash"]),
          (D("126.000"), D("126.000")))
    check("002181 已公布未除权",
          [(item["plan_status"], item["cash_per_share"], item["announce_date"])
           for item in rows["002181"]["pending"]],
          [("董事会决议通过", D("0.015"), date(2026, 11, 7))])
    check("513650 分红未接入 / 原因",
          (rows["513650"]["ttm_cash_per_share"], rows["513650"]["ttm_reason"]),
          (None, "ETF 分红未接入（基金分红口径不在公司行动表里）"))
    check("缺记录时年度估算不补零", rows["513650"]["annual_dividend"], None)
    check("组合股息率不可用 / 原因",
          (view["totals"]["dividend_yield"], view["totals"]["yield_reason"]),
          (None, "513650 没有分红记录，股息率算不全"))

    print("\n例 6：体检的 dividend 字段与 HTML 的股息一节")
    result = checkup("INV-016-虚构-股息视图", DAY)
    check("体检 dividend 字段是股息视图",
          result["dividend"]["totals"]["dividend_yield"], D("0.04571"))
    check("体检股息块逐只条数", len(result["dividend"]["holdings"]), 2)
    path = render_checkup_html(result, REPORT_ROOT / f"持仓体检_INV-016_股息_{DAY}.html")
    text = path.read_text(encoding="utf-8")
    print(f"  文件：{path}　大小 {path.stat().st_size} 字节")
    check("有股息一节", ('<h2>股息</h2>' in text, 'id="dividend"' in text), (True, True))
    check("无外部链接与本地存储",
          [token in text for token in ("http://", "https://", "localStorage")],
          [False, False, False])

    print("\n验收通过：六个例子的实际 = 期望全部成立。")


if __name__ == "__main__":
    main()
