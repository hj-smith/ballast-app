"""账本状态的 SQLite 持久化；仅管理 ledger_ 表，金额以 TEXT 原样保存。"""
from dataclasses import astuple
from datetime import date, datetime, timezone
from decimal import Decimal

from .model import (
    Account, AccountState, CashMovement, DividendReceivable, FeeItem, Fill,
    Lot, LotCloseAllocation, Qty,
)


SCHEMA = (
    """CREATE TABLE IF NOT EXISTS ledger_account (
        account_id TEXT PRIMARY KEY, account_type TEXT, currency TEXT,
        opening_cash TEXT, opening_as_of TEXT, cash TEXT, as_of TEXT)""",
    """CREATE TABLE IF NOT EXISTS ledger_position_lot (
        account_id TEXT, seq INTEGER, lot_id TEXT, security_id TEXT, origin TEXT,
        acquired_trading_date TEXT, sellable_from TEXT, qty_remaining BLOB,
        cost_basis TEXT, basis_status TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_fill (
        account_id TEXT, seq INTEGER, fill_id TEXT, order_id TEXT, security_id TEXT,
        exchange TEXT, board TEXT, instrument_type TEXT, side TEXT, qty BLOB,
        price TEXT, trading_date TEXT, executed_at TEXT, source TEXT,
        PRIMARY KEY (account_id, fill_id))""",
    """CREATE TABLE IF NOT EXISTS ledger_fee_item (
        account_id TEXT, seq INTEGER, fill_id TEXT, fee_type TEXT, amount TEXT,
        rule_id TEXT, amount_kind TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_cash_movement (
        account_id TEXT, seq INTEGER, movement_type TEXT, signed_amount TEXT,
        effective_date TEXT, ref TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS ledger_lot_close_allocation (
        account_id TEXT, seq INTEGER, fill_id TEXT, lot_id TEXT, qty BLOB,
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


# 无类型亲和性：保留绑定值的 INTEGER / TEXT 存储类型，不把小数文本转成 REAL。
_QTY_TABLES = (
    ("ledger_position_lot", "qty_remaining", 5, SCHEMA[1]),
    ("ledger_fill", "qty", 7, SCHEMA[2]),
    ("ledger_lot_close_allocation", "qty", 2, SCHEMA[5]),
)


def _upgrade_qty_columns(conn):
    """在首次保存小数的同一事务内升级旧表，保留已有记录和索引。"""
    for table, column, _, ddl in _QTY_TABLES:
        if not any(row[1] == column and row[2] == "INTEGER"
                   for row in conn.execute(f"PRAGMA table_info({table})")):
            continue
        schema_objects = [row[0] for row in conn.execute(
            "SELECT sql FROM sqlite_master WHERE tbl_name = ? "
            "AND type IN ('index', 'trigger') AND sql IS NOT NULL", (table,)
        )]
        new = f"{table}_decimal"
        conn.execute(ddl.replace(table, new, 1))
        conn.execute(f"INSERT INTO {new} SELECT * FROM {table}")
        conn.execute(f"DROP TABLE {table}")
        conn.execute(f"ALTER TABLE {new} RENAME TO {table}")
        for sql in schema_objects:
            conn.execute(sql)


def _is_fractional(qty: Qty) -> bool:
    return isinstance(qty, Decimal) and qty != qty.to_integral_value()


def _encode_qty(qty: Qty) -> int | str:
    return str(qty) if _is_fractional(qty) else int(qty)


def _decode_qty(qty: int | str) -> Qty:
    return qty if isinstance(qty, int) else Decimal(qty)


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


def _insert_rows(conn, table, account_id, rows, qty_index=None):
    for seq, row in enumerate(rows):
        if qty_index is not None:
            row = (*row[:qty_index], _encode_qty(row[qty_index]), *row[qty_index + 1:])
        values = (account_id, seq, *(_encode(value) for value in row))
        placeholders = ", ".join("?" for _ in values)
        conn.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)


ALL_REAL_ACCOUNT_ID = "ALL_REAL"


def save_state(conn, state):
    """在一个事务内替换指定账户的整份状态，其他账户及其他模块的表不变。"""
    account_id = state.account.account_id
    if account_id == ALL_REAL_ACCOUNT_ID:
        raise ValueError("ALL_REAL 为多渠道合并总账视图，请按具体渠道账户保存")
    with conn:
        qty_items = (state.lots, state.fills, state.lot_close_allocations)
        if (any(_is_fractional(lot.qty_remaining) for lot in state.lots)
                or any(_is_fractional(fill.qty) for fill in state.fills)
                or any(_is_fractional(item.qty) for item in state.lot_close_allocations)):
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            _upgrade_qty_columns(conn)
        for table in CHILD_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE account_id = ?", (account_id,))
        conn.execute("""INSERT INTO ledger_account VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                account_type=excluded.account_type, currency=excluded.currency,
                opening_cash=excluded.opening_cash, opening_as_of=excluded.opening_as_of,
                cash=excluded.cash, as_of=excluded.as_of""",
                     tuple(_encode(value) for value in
                           (*astuple(state.account), state.cash, state.as_of)))
        for (table, _, index, _), items in zip(_QTY_TABLES, qty_items):
            _insert_rows(conn, table, account_id, (astuple(item) for item in items), index)
        for table, items in (
            ("ledger_cash_movement", state.cash_movements),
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
    """恢复所有状态字段；规则由调用方明确提供，不重放成交或权益。支持 ALL_REAL 合并全部在用实盘渠道账户。"""
    if account_id == ALL_REAL_ACCOUNT_ID:
        has_profile = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_profile'"
        ).fetchone() is not None
        if has_profile:
            real_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT a.account_id FROM ledger_account a "
                    "LEFT JOIN account_profile p USING (account_id) "
                    "WHERE a.account_type='REAL' AND p.deleted_at IS NULL "
                    "ORDER BY a.account_id"
                ).fetchall()
            ]
        else:
            real_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT account_id FROM ledger_account WHERE account_type='REAL' ORDER BY account_id"
                ).fetchall()
            ]
        if not real_ids:
            today_d = date.today()
            return AccountState(Account(ALL_REAL_ACCOUNT_ID, "REAL", "CNY", opening_cash=Decimal("0"), opening_as_of=today_d), rules=rules)
        subs = [load_state(conn, rid, rules) for rid in real_ids]
        merged = AccountState(
            Account(
                ALL_REAL_ACCOUNT_ID,
                "REAL",
                subs[0].account.currency,
                opening_cash=sum((s.account.opening_cash for s in subs), Decimal("0")),
                opening_as_of=min(s.account.opening_as_of for s in subs),
            ),
            rules=rules,
        )
        merged.cash = sum((s.cash for s in subs), Decimal("0"))
        merged.as_of = max(s.as_of for s in subs)
        for s in subs:
            merged.lots.extend(s.lots)
            merged.fills.extend(s.fills)
            merged.fee_items.extend(s.fee_items)
            merged.cash_movements.extend(s.cash_movements)
            merged.lot_close_allocations.extend(s.lot_close_allocations)
            merged.receivables.extend(s.receivables)
            merged.face_values.update(s.face_values)
            merged.order_gross_amounts.update(s.order_gross_amounts)
            merged.order_commissions.update(s.order_commissions)
        return merged

    identity, kind, currency, opening_cash, opening_as_of, cash, as_of = conn.execute(
        "SELECT * FROM ledger_account WHERE account_id = ?", (account_id,)).fetchone()
    state = AccountState(Account(identity, kind, currency,
                                 opening_cash=Decimal(opening_cash),
                                 opening_as_of=date.fromisoformat(opening_as_of)), rules=rules)
    state.cash = Decimal(cash)
    state.as_of = date.fromisoformat(as_of)
    state.lots = [Lot(lot_id, security_id, origin, _optional_date(acquired),
                      _optional_date(sellable), _decode_qty(qty), _optional_decimal(cost), status)
                  for lot_id, security_id, origin, acquired, sellable, qty, cost, status
                  in _rows(conn, "ledger_position_lot", account_id)]
    state.fills = [Fill(fill_id, order_id, security_id, exchange, board, instrument,
                        side, _decode_qty(qty), Decimal(price), date.fromisoformat(day),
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
    state.lot_close_allocations = [LotCloseAllocation(fill_id, lot_id, _decode_qty(qty),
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
