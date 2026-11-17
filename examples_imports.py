"""INV-007 可复跑验收：全部持仓、成交与账户均为编造数据。"""
import csv
import sqlite3
from datetime import date
from decimal import Decimal
from uuid import uuid4

from invest.modules.data import resolve
from invest.modules.imports import (
    add_manual_rows, confirm, diff_against_ledger, drop_snapshot_position, import_csv, list_pending,
)
from invest.modules.ledger import Account, AccountState, init_schema, load_state, save_state, sellable_qty, total_qty
from invest.platform.runtime.paths import ACCOUNTS_DB, SYSTEM_ROOT

DAY = date(2026, 11, 16)
DATA = SYSTEM_ROOT / "examples_data"
RUN = uuid4().hex[:12]


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def account(label):
    state = AccountState(Account(f"INV-007-虚构-{RUN}-{label}", "REAL",
                                 opening_cash=Decimal("100000"), opening_as_of=DAY))
    ACCOUNTS_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        init_schema(conn)
        save_state(conn, state)
    conn.close()
    return state


def restored(state):
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        result = load_state(conn, state.account.account_id, state.rules)
    conn.close()
    return result


def batch_status(batch):
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        result = conn.execute("SELECT status FROM imports_batch WHERE batch_id=?", (batch,)).fetchone()[0]
    conn.close()
    return result


def etf_fills():
    """虚构ETF成交CSV：境内股票次日卖、跨境同日卖，共用真实导入确认路径。"""
    state = account("ETF成交")
    path = SYSTEM_ROOT / "scratch" / "INV-017" / f"etf_fills_{RUN}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        ("510300", "BUY", "2026-11-16", "09:30:00", "4.00"),
        ("513650", "BUY", "2026-11-16", "10:00:00", "2.00"),
        ("513650", "SELL", "2026-11-16", "11:00:00", "2.10"),
        ("510300", "SELL", "2026-11-17", "10:00:00", "4.10"),
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["code", "side", "trading_date", "executed_at", "price", "qty", "fee_total"])
        writer.writerows([*row, 100, "0"] for row in rows)
    batch = import_csv(path, state.account.account_id, "FILLS")
    check("ETF成交CSV四行入账", len(confirm(batch)["applied"]), 4)
    loaded = restored(state)
    check("ETF成交按主数据分类（证券专属行仍优先）", [fill.instrument_type for fill in loaded.fills],
          ["ETF_DOMESTIC_EQUITY", "ETF_CROSS_BORDER_513650", "ETF_CROSS_BORDER_513650", "ETF_DOMESTIC_EQUITY"])
    check("境内股票ETF次日可卖、跨境ETF当日可卖", [lot.sellable_from for lot in loaded.lots],
          [date(2026, 11, 17), date(2026, 11, 16)])
    check("两只ETF最终持仓与现金", (sum(lot.qty_remaining for lot in loaded.lots), loaded.cash),
          (0, Decimal("100020.00")))
    return loaded


def main():
    stock, etf = (resolve("SSE", code, DAY) for code in ("600036", "513650"))
    print("全部样例均为编造数据，不代表任何真实账户或持仓。")
    print("例 1：持仓快照、未知证券与差异表")
    state = account("持仓")
    identity = state.account.account_id
    batch = import_csv(DATA / "inv007_positions.csv", identity, "POSITION_SNAPSHOT")
    rows = list_pending(batch)
    check("两行明确、一行待确认", [row["row_status"] for row in rows], ["CONFIRMED", "CONFIRMED", "PENDING"])
    check("未知证券原样保留", (rows[2]["raw_fields"]["code"], rows[2]["normalized_fields"]["security_id"]), ("999999", None))
    result = confirm(batch)
    check("入账与待确认行数", (len(result["applied"]), len(result["pending"])), (2, 1))
    loaded = restored(state)
    check("OPENING 按可用拆分的数量与成本", [(lot.origin, lot.qty_remaining, lot.cost_basis) for lot in loaded.lots],
          [("OPENING", 800, Decimal("32000.00")), ("OPENING", 200, Decimal("8000.00")),
           ("OPENING", 5000, Decimal("9500.00"))])
    check("不编买入日；可用部分快照日可卖，其余下一交易日", [(lot.acquired_trading_date, lot.sellable_from) for lot in loaded.lots],
          [(None, date(2026, 11, 16)), (None, date(2026, 11, 17)), (None, date(2026, 11, 16))])
    check("快照日可卖 / 次日可卖", (sellable_qty(loaded, stock, date(2026, 11, 16)), sellable_qty(loaded, stock, date(2026, 11, 17))),
          (800, 1000))
    diff = diff_against_ledger(identity, batch)
    print("差异表（数量单位：股/份；空值表示未知）：")
    print(diff.to_string(index=False))
    check("两只已识别证券数量差", diff[diff.security_id.notna()].difference.tolist(), [0, 0])
    check("可卖量仅作观测保存", diff.broker_sellable_qty.tolist(), [800, 5000, 100])
    check("重复确认不加仓", confirm(batch)["applied"], [])

    print("例 2：相同文件重复导入")
    again = import_csv(DATA / "inv007_positions.csv", identity, "POSITION_SNAPSHOT")
    check("重复文件标记", batch_status(again), "DUPLICATE_FILE")
    check("重复文件确认结果", confirm(again)["status"], "重复文件")
    check("账本完整状态不变", restored(state) == loaded, True)

    print("例 3：华泰格式同日同价同量的两笔不同成交")
    trades = account("成交")
    trade_id = trades.account.account_id
    batch = import_csv(DATA / "inv007_huatai_fills.csv", trade_id, "FILLS")
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        detected = conn.execute("SELECT format_id FROM imports_batch WHERE batch_id=?", (batch,)).fetchone()[0]
    conn.close()
    check("自动识别华泰", detected, "huatai")
    check("两笔都入账", len(confirm(batch)["applied"]), 2)
    loaded_trades = restored(trades)
    check("成交数 / 数量 / 来源", (len(loaded_trades.fills), total_qty(loaded_trades, stock),
                                         [fill.source for fill in loaded_trades.fills]), (2, 200, ["IMPORT", "IMPORT"]))
    check("实际费用 / 现金", (sum((fee.amount for _, fee in loaded_trades.fee_items), Decimal("0")), loaded_trades.cash),
          (Decimal("5.08"), Decimal("91994.92")))
    check("费用均为实际值", {fee.amount_kind for _, fee in loaded_trades.fee_items}, {"ACTUAL"})
    again = import_csv(DATA / "inv007_huatai_fills.csv", trade_id, "FILLS")
    confirm(again)
    check("重复成交文件与账本不变", (batch_status(again), restored(trades) == loaded_trades), ("DUPLICATE_FILE", True))

    print("例 4：手工缺成本仍入账")
    manual = account("手工")
    batch = add_manual_rows(manual.account.account_id, [{"code": "600036", "qty": 77}])
    check("成本字段缺失", list_pending(batch)[0]["field_states"]["cost_price"]["status"], "MISSING")
    confirm(batch)
    lot = restored(manual).lots[0]
    check("数量 / 成本状态 / 成本", (lot.qty_remaining, lot.basis_status, lot.cost_basis), (77, "PENDING", None))

    print("例 5：列序变化与额外备注")
    reordered = account("列序")
    batch = import_csv(DATA / "inv007_reordered.csv", reordered.account.account_id, "POSITION_SNAPSHOT")
    row = list_pending(batch)[0]
    check("备注保留", row["raw_fields"]["备注"], "纯属编造的演示持仓")
    check("列序不影响识别", (row["normalized_fields"]["code"], row["normalized_fields"]["qty"]), ("600036", 1000))
    confirm(batch)
    check("列序变化后正常入账", total_qty(restored(reordered), stock), 1000)

    print("补核：不同文件同成交号、无成交号两行、缺字段与新快照")
    batch = import_csv(DATA / "inv007_overlap.csv", trade_id, "FILLS")
    check("跨文件同成交号去重", len(confirm(batch)["duplicates"]), 1)
    batch = import_csv(DATA / "inv007_no_ids.csv", trade_id, "FILLS")
    check("无成交号按行保留两笔", len(confirm(batch)["applied"]), 2)
    check("累计成交数量", total_qty(restored(trades), stock), 400)
    batch = add_manual_rows(trade_id, [{"code": "600036", "qty": 500, "sellable_qty": 500}])
    check("有成交的证券：新快照仅观测", len(confirm(batch)["observed"]), 1)
    check("有成交的证券：差异不自动调平", diff_against_ledger(trade_id, batch).iloc[0]["difference"], 100)
    batch = add_manual_rows(identity, [{"code": "600036", "qty": 1100, "sellable_qty": 900, "statement_as_of": "2026-11-17"}])
    check("只靠快照的证券：以本次快照为准", len(confirm(batch)["applied"]), 1)
    check("替换后数量 / 次日起可卖", (total_qty(restored(state), stock), sellable_qty(restored(state), stock, date(2026, 11, 17)),
                                     sellable_qty(restored(state), stock, date(2026, 11, 18))), (1100, 900, 1100))
    batch = add_manual_rows(identity, [{"code": "600036", "qty": 1100, "sellable_qty": 1300}])
    confirm(batch)
    check("可用大于总数按未知", [lot.sellable_from for lot in restored(state).lots if lot.security_id == stock], [None])
    batch = add_manual_rows(identity, [{"code": "600036", "备注": "虚构缺数量"}])
    check("缺数量保留待确认", list_pending(batch)[0]["field_states"]["qty"]["status"], "MISSING")
    check("缺数量不造批次", len(confirm(batch)["pending"]), 1)
    check("其他持仓不受影响", (total_qty(restored(state), stock), total_qty(restored(state), etf)), (1100, 5000))
    drop_snapshot_position(identity, etf)
    check("确认已清仓后", total_qty(restored(state), etf), 0)
    print("例6：ETF成交导入接统一规则子类")
    etf_fills()
    print("验收通过：六个例子与补核全部实际 = 期望。")


if __name__ == "__main__":
    main()
