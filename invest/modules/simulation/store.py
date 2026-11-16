"""sim_ 运行记录；与统一账本同库，金额以 TEXT 保存。"""
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
import json
import sqlite3

from invest.platform.runtime.paths import ACCOUNTS_DB


@dataclass
class Nav:
    run_id: str
    trading_date: date
    cash: Decimal
    stock_value: Decimal | None
    receivable: Decimal
    nav: Decimal | None
    unvalued_count: int


SCHEMA = (
    """CREATE TABLE IF NOT EXISTS sim_run (
        run_id TEXT PRIMARY KEY, account_id TEXT, scenario TEXT, params_json TEXT,
        start TEXT, end TEXT, status TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS sim_order (
        order_id TEXT PRIMARY KEY, run_id TEXT, security_id TEXT, side TEXT,
        qty INTEGER, limit_price TEXT, at_close INTEGER, visible_at TEXT,
        computed_at TEXT, submitted_at TEXT, effective_at TEXT, eligible_from TEXT,
        status TEXT, filled_qty INTEGER, source TEXT, detail_json TEXT)""",
    """CREATE TABLE IF NOT EXISTS sim_attempt (
        run_id TEXT, seq INTEGER, order_id TEXT, trading_date TEXT, event TEXT,
        scenario TEXT, reason TEXT, price_proxy TEXT, capacity INTEGER,
        capacity_remaining INTEGER, filled_qty INTEGER, detail_json TEXT,
        PRIMARY KEY (run_id, seq))""",
    """CREATE TABLE IF NOT EXISTS sim_nav (
        run_id TEXT, trading_date TEXT, cash TEXT, stock_value TEXT,
        receivable TEXT, nav TEXT, unvalued_count INTEGER,
        PRIMARY KEY (run_id, trading_date))""",
)


def encode(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, Enum):
        return value.value
    return value


def to_json(value):
    return json.dumps(value, default=encode, ensure_ascii=False, sort_keys=True)


def connect():
    return sqlite3.connect(ACCOUNTS_DB)


def init_schema(conn):
    with conn:
        for sql in SCHEMA:
            conn.execute(sql)


def save_run(conn, run_id, scenario, params, start, end):
    with conn:
        conn.execute("INSERT INTO sim_run VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (run_id, f"SIM:{run_id}", scenario.value, to_json(params),
                      start.isoformat(), end.isoformat(), "RUNNING",
                      datetime.now(timezone.utc).isoformat()))


def save_orders(conn, orders):
    with conn:
        for order in orders:
            values = (order.order_id, order.run_id, order.security.security_id,
                      order.side, order.qty, order.limit_price, order.at_close,
                      order.visible_at, order.computed_at, order.submitted_at,
                      order.effective_at,
                      to_json(asdict(order.eligible_from)) if order.eligible_from else None,
                      order.status, order.filled_qty, order.source, to_json(asdict(order)))
            conn.execute("INSERT OR REPLACE INTO sim_order VALUES (" +
                         ",".join("?" for _ in values) + ")",
                         tuple(encode(value) for value in values))


def save_attempts(conn, run_id, seq, attempts):
    with conn:
        for attempt in attempts:
            values = (run_id, seq, attempt.order_id, attempt.trading_date,
                      attempt.event, attempt.scenario, attempt.reason,
                      attempt.price_proxy, attempt.capacity, attempt.capacity_remaining,
                      attempt.filled_qty, to_json(asdict(attempt)))
            conn.execute("INSERT INTO sim_attempt VALUES (" +
                         ",".join("?" for _ in values) + ")",
                         tuple(encode(value) for value in values))
            seq += 1
    return seq


def save_nav(conn, item):
    with conn:
        conn.execute("INSERT INTO sim_nav VALUES (?, ?, ?, ?, ?, ?, ?)",
                     tuple(encode(value) for value in asdict(item).values()))


def load_nav(run_id):
    with connect() as conn:
        rows = conn.execute("SELECT * FROM sim_nav WHERE run_id=? ORDER BY trading_date",
                            (run_id,)).fetchall()
    return [Nav(identity, date.fromisoformat(day), Decimal(cash),
                None if stock is None else Decimal(stock), Decimal(receivable),
                None if nav is None else Decimal(nav), missing)
            for identity, day, cash, stock, receivable, nav, missing in rows]


def load_run(run_id):
    with connect() as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM sim_run WHERE run_id=?", (run_id,)).fetchone())
    row["params"] = json.loads(row.pop("params_json"))
    return row


def compare(run_a, run_b):
    """并排返回两情景统计与逐日费用后净值；缺估值时回撤也标未知。"""
    result = {}
    with connect() as conn:
        for run_id in (run_a, run_b):
            run = load_run(run_id)
            curve = load_nav(run_id)
            account_id = run["account_id"]
            fees = sum((Decimal(row[0]) for row in conn.execute(
                "SELECT amount FROM ledger_fee_item WHERE account_id=?", (account_id,))), Decimal(0))
            fills = conn.execute("SELECT COUNT(*) FROM ledger_fill WHERE account_id=?",
                                 (account_id,)).fetchone()[0]
            reasons = dict(conn.execute("""SELECT reason, COUNT(*) FROM sim_attempt
                WHERE run_id=? AND reason != 'FILLED' GROUP BY reason ORDER BY reason""", (run_id,)))
            peak = Decimal(run["params"]["account_spec"]["opening_cash"])
            drawdown = Decimal(0)
            for item in curve:
                if item.nav is not None:
                    peak = max(peak, item.nav)
                    if peak:
                        drawdown = max(drawdown, (peak - item.nav) / peak)
            result[run_id] = {
                "scenario": run["scenario"], "ending_nav": curve[-1].nav if curve else None,
                "total_fees": fees, "fill_count": fills, "unfilled_reasons": reasons,
                "max_drawdown": None if any(item.nav is None for item in curve) else drawdown,
                "nav": curve,
            }
    return result
