"""账本状态的 SQLite 持久化；仅管理 ledger_ 表，金额以 TEXT 原样保存。"""
from dataclasses import astuple
from datetime import date, datetime, timezone
from decimal import Decimal

from .model import (
    Account, AccountState, CashMovement, DividendReceivable, FeeItem, Fill,
    Lot, LotCloseAllocation,
)


SCHEMA = (
    """CREATE TABLE IF NOT EXISTS ledger_account (
        account_id TEXT PRIMARY KEY, account_type TEXT, currency TEXT,
        opening_cash TEXT, opening_as_of TEXT, cash TEXT, as_of TEXT)""",
    """CREATE TABLE IF NOT EXISTS ledger_position_lot (
        account_id TEXT, seq INTEGER, lot_id TEXT, security_id TEXT, origin TEXT,
        acquired_trading_date TEXT, sellable_from TEXT, qty_remaining INTEGER,
        cost_basis TEXT, basis_status TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_fill (
        account_id TEXT, seq INTEGER, fill_id TEXT, order_id TEXT, security_id TEXT,
        exchange TEXT, board TEXT, instrument_type TEXT, side TEXT, qty INTEGER,
        price TEXT, trading_date TEXT, executed_at TEXT, source TEXT,
        PRIMARY KEY (account_id, fill_id))""",
    """CREATE TABLE IF NOT EXISTS ledger_fee_item (
        account_id TEXT, seq INTEGER, fill_id TEXT, fee_type TEXT, amount TEXT,
        rule_id TEXT, amount_kind TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_cash_movement (
        account_id TEXT, seq INTEGER, movement_type TEXT, signed_amount TEXT,
        effective_date TEXT, ref TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_lot_close_allocation (
        account_id TEXT, seq INTEGER, fill_id TEXT, lot_id TEXT, qty INTEGER,
        cost_released TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_action_entitlement (
        account_id TEXT, seq INTEGER, security_id TEXT, amount TEXT, ex_date TEXT,
        pay_date TEXT, ref TEXT, settled INTEGER, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_order_accumulator (
        account_id TEXT, kind TEXT, seq INTEGER, key_type TEXT, key_id TEXT,
        amount TEXT, PRIMARY KEY (account_id, kind, key_type, key_id))""",
    """CREATE TABLE IF NOT EXISTS ledger_face_value (
        account_id TEXT, seq INTEGER, security_id TEXT, face_value TEXT,
        PRIMARY KEY (account_id, security_id))""",
)

CHILD_TABLES = (
    "ledger_position_lot", "ledger_fill", "ledger_fee_item", "ledger_cash_movement",
    "ledger_lot_close_allocation", "ledger_action_entitlement",
    "ledger_order_accumulator", "ledger_face_value",
)


def init_schema(conn):
    """创建本卡涉及的第 1 期账本表；已有表保持不变。"""
    with conn:
        for sql in SCHEMA:
            conn.execute(sql)


def _encode(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _insert_rows(conn, table, account_id, rows):
    for seq, row in enumerate(rows):
        values = (account_id, seq, *(_encode(value) for value in row))
        placeholders = ", ".join("?" for _ in values)
        conn.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)


def save_state(conn, state):
    """在一个事务内替换指定账户的整份状态，其他账户及其他模块的表不变。"""
    account_id = state.account.account_id
    with conn:
        for table in CHILD_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE account_id = ?", (account_id,))
        conn.execute("""INSERT INTO ledger_account VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                account_type=excluded.account_type, currency=excluded.currency,
                opening_cash=excluded.opening_cash, opening_as_of=excluded.opening_as_of,
                cash=excluded.cash, as_of=excluded.as_of""",
                     tuple(_encode(value) for value in
                           (*astuple(state.account), state.cash, state.as_of)))
        for table, items in (
            ("ledger_position_lot", state.lots),
            ("ledger_fill", state.fills),
            ("ledger_cash_movement", state.cash_movements),
            ("ledger_lot_close_allocation", state.lot_close_allocations),
            ("ledger_action_entitlement", state.receivables),
        ):
            _insert_rows(conn, table, account_id, (astuple(item) for item in items))
        _insert_rows(conn, "ledger_fee_item", account_id,
                     ((fill_id, *astuple(fee)) for fill_id, fee in state.fee_items))
        _insert_rows(conn, "ledger_face_value", account_id, state.face_values.items())
        for kind, amounts in (("GROSS", state.order_gross_amounts),
                              ("COMMISSION", state.order_commissions)):
            conn.executemany("INSERT INTO ledger_order_accumulator VALUES (?, ?, ?, ?, ?, ?)",
                             ((account_id, kind, seq, *key, str(amount))
                              for seq, (key, amount) in enumerate(amounts.items())))


def _optional_date(text):
    return None if text is None else date.fromisoformat(text)


def _optional_decimal(text):
    return None if text is None else Decimal(text)


def _rows(conn, table, account_id):
    return [tuple(row)[2:] for row in conn.execute(
        f"SELECT * FROM {table} WHERE account_id = ? ORDER BY seq", (account_id,))]


def load_state(conn, account_id, rules) -> AccountState:
    """恢复所有状态字段；规则由调用方明确提供，不重放成交或权益。"""
    identity, kind, currency, opening_cash, opening_as_of, cash, as_of = conn.execute(
        "SELECT * FROM ledger_account WHERE account_id = ?", (account_id,)).fetchone()
    state = AccountState(Account(identity, kind, currency,
                                 opening_cash=Decimal(opening_cash),
                                 opening_as_of=date.fromisoformat(opening_as_of)), rules=rules)
    state.cash = Decimal(cash)
    state.as_of = date.fromisoformat(as_of)
    state.lots = [Lot(lot_id, security_id, origin, _optional_date(acquired),
                      _optional_date(sellable), qty, _optional_decimal(cost), status)
                  for lot_id, security_id, origin, acquired, sellable, qty, cost, status
                  in _rows(conn, "ledger_position_lot", account_id)]
    state.fills = [Fill(fill_id, order_id, security_id, exchange, board, instrument,
                        side, qty, Decimal(price), date.fromisoformat(day),
                        datetime.fromisoformat(executed), source)
                   for fill_id, order_id, security_id, exchange, board, instrument,
                   side, qty, price, day, executed, source
                   in _rows(conn, "ledger_fill", account_id)]
    state.fee_items = [(fill_id, FeeItem(kind, Decimal(amount), rule_id, amount_kind))
                       for fill_id, kind, amount, rule_id, amount_kind
                       in _rows(conn, "ledger_fee_item", account_id)]
    state.cash_movements = [CashMovement(kind, Decimal(amount), date.fromisoformat(day), ref)
                            for kind, amount, day, ref
                            in _rows(conn, "ledger_cash_movement", account_id)]
    state.lot_close_allocations = [LotCloseAllocation(fill_id, lot_id, qty,
                                                     _optional_decimal(cost))
                                   for fill_id, lot_id, qty, cost
                                   in _rows(conn, "ledger_lot_close_allocation", account_id)]
    state.receivables = [DividendReceivable(security_id, Decimal(amount),
                                            date.fromisoformat(ex_date),
                                            date.fromisoformat(pay_date), ref, bool(settled))
                         for security_id, amount, ex_date, pay_date, ref, settled
                         in _rows(conn, "ledger_action_entitlement", account_id)]
    state.face_values = {security_id: Decimal(amount) for security_id, amount
                         in _rows(conn, "ledger_face_value", account_id)}
    for kind, amounts in (("GROSS", state.order_gross_amounts),
                          ("COMMISSION", state.order_commissions)):
        amounts.update(((key_type, key_id), Decimal(amount))
                       for key_type, key_id, amount in conn.execute(
                           """SELECT key_type, key_id, amount FROM ledger_order_accumulator
                              WHERE account_id = ? AND kind = ? ORDER BY seq""",
                           (account_id, kind)))
    return state
