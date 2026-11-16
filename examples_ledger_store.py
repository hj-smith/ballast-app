"""INV-006 账本落库、关库重开与账户送股分摊的可复跑验收。"""
import sqlite3
from dataclasses import fields
from datetime import date

from examples_ledger import (
    BROKER, CALENDAR, DAY, NEXT, RULES, STOCK, D, account, book, check, fill,
    opening_lot,
)
from invest.modules.ledger import (
    apply_bonus_shares, apply_cash_dividend, apply_fill, compute_fees,
    init_schema, load_state, save_state, sellable_qty, total_qty,
)
from invest.platform.runtime.paths import BUSINESS_DB


def roundtrip(state):
    with sqlite3.connect(BUSINESS_DB) as conn:
        init_schema(conn)
        save_state(conn, state)
    conn.close()
    with sqlite3.connect(BUSINESS_DB) as conn:
        restored = load_state(conn, state.account.account_id, RULES)
    conn.close()
    for field in fields(state):
        check(f"重开后 {field.name} 相等",
              getattr(restored, field.name) == getattr(state, field.name), True)
    return restored


def main():
    BUSINESS_DB.parent.mkdir(parents=True, exist_ok=True)
    print("例 1：买卖完成后保存、关闭、重开")
    state = account()
    state.account.account_id = "INV-006-例1"
    book(state, fill("买100", "BUY", 100, "10"))
    book(state, fill("次日卖100", "SELL", 100, "11", NEXT))
    restored = roundtrip(state)
    check("现金 / 股数", (restored.cash, total_qty(restored, STOCK)), (D("10089.43"), 0))
    check("费用流水条数", len(restored.fee_items), len(state.fee_items))
    check("成交顺序", [item.fill_id for item in restored.fills], ["买100", "次日卖100"])

    print("例 2：T+1 与 FIFO 保存后保留")
    state = account()
    state.account.account_id = "INV-006-例2"
    state.lots.append(opening_lot(100, basis="1000"))
    book(state, fill("买200", "BUY", 200, "10"))
    book(state, fill("卖30", "SELL", 30, "10"))
    restored = roundtrip(state)
    check("当日 / 次日可卖", (sellable_qty(restored, STOCK, DAY),
                              sellable_qty(restored, STOCK, NEXT)), (70, 270))

    print("例 3：同一份成交状态重复保存，不增加行")
    with sqlite3.connect(BUSINESS_DB) as conn:
        init_schema(conn)
        save_state(conn, state)
        save_state(conn, state)
        count, = conn.execute("SELECT COUNT(*) FROM ledger_fill WHERE account_id=? AND fill_id=?",
                              (state.account.account_id, "买200")).fetchone()
        check("同一成交行数", count, 1)
        check("重复保存完整状态", load_state(conn, state.account.account_id, RULES) == state, True)
        check("其他账户保持不变", load_state(conn, "INV-006-例1", RULES).cash, D("10089.43"))
    conn.close()

    print("例 4：三个批次各 105 股，账户取整后分摊")
    state = account()
    state.account.account_id = "INV-006-例4"
    for index in range(3):
        lot = opening_lot(105, basis="1050")
        lot.lot_id = f"期初{index + 1}"
        state.lots.append(lot)
    apply_bonus_shares(state, STOCK, D("0.1"), DAY, NEXT)
    check("送股数 / 批次分摊",
          (total_qty(state, STOCK) - 315,
           [lot.qty_remaining for lot in state.lots if lot.origin == "BONUS"]),
          (31, [11, 10, 10]))
    restored = roundtrip(state)
    check("上市前 / 后可卖", (sellable_qty(restored, STOCK, DAY),
                              sellable_qty(restored, STOCK, NEXT)), (315, 346))

    print("补核：未知批次字段、面值、分红应收和已结状态")
    state = account()
    state.account.account_id = "INV-006-补核"
    state.lots.append(opening_lot(105, acquired=None))
    state.face_values[STOCK] = D("1.0000000001")
    apply_cash_dividend(state, STOCK, D("0.1234567891"), DAY, NEXT)
    restored = roundtrip(state)
    check("应收精度", restored.receivables[0].amount, D("12.9629628555"))
    restored.advance_to(NEXT)
    restored = roundtrip(restored)
    check("到账且已结", (restored.cash, restored.receivables[0].settled),
          (D("10012.9629628555"), True))
    restored.advance_to(NEXT)
    check("重开不重复到账", restored.cash, D("10012.9629628555"))

    print("补核：重开后接续同委托最低佣金，零成交不记明细")
    state = account(cash="100000")
    state.account.account_id = "INV-006-佣金"
    book(state, fill("分笔1", "BUY", 800, "10", order="同一委托"))
    restored = roundtrip(state)
    trade = fill("分笔2", "BUY", 800, "10", order="同一委托")
    fees = compute_fees(trade, restored, BROKER, RULES)
    check("接续佣金", sum((fee.amount for fee in fees if fee.fee_type == "COMMISSION"), D("0")), D("0.00"))
    apply_fill(restored, trade, fees, CALENDAR)
    before = (len(restored.fills), len(restored.fee_items))
    apply_fill(restored, fill("零成交", "BUY", 0, "10"), [], CALENDAR)
    check("零成交不记明细", (len(restored.fills), len(restored.fee_items)), before)
    restored = roundtrip(restored)
    empty = account()
    empty.account.account_id = restored.account.account_id
    with sqlite3.connect(BUSINESS_DB) as conn:
        save_state(conn, empty)
        check("同账户以本次状态为准", load_state(conn, empty.account.account_id, RULES) == empty, True)
    conn.close()
    print("验收通过：持久化、完整状态往返与账户送股分摊全部实际 = 期望。")


if __name__ == "__main__":
    main()
