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
    # SIM-3 追加：候选后评一行 = 一个候选 × 一个情景 × 一种退出方式 × 一个计算版本。
    """CREATE TABLE IF NOT EXISTS candidate_outcome (
        outcome_id TEXT PRIMARY KEY, candidate_id TEXT, scan_run_id TEXT, rule_id TEXT,
        security_id TEXT, signal_day TEXT, signal_at TEXT, scenario TEXT, exit_mode TEXT,
        horizon INTEGER, calc_version TEXT, state TEXT,
        entry_day TEXT, entry_event TEXT, entry_price TEXT, entry_qty INTEGER,
        entry_fees TEXT, exit_day TEXT, exit_event TEXT, exit_price TEXT, exit_qty INTEGER,
        exit_fees TEXT, valuation_day TEXT, valuation_price TEXT, cash TEXT,
        stock_value TEXT, receivable TEXT, payable TEXT, entry_attempts INTEGER,
        exit_attempts INTEGER, first_buy_reason TEXT, blocked_buy_json TEXT,
        blocked_sell_json TEXT, r TEXT, invested_r TEXT, invested_cost TEXT,
        mfe TEXT, mae TEXT, benchmark_r TEXT, benchmark_fixed_r TEXT,
        benchmark_status TEXT, computed_at TEXT, detail_json TEXT, gross_r TEXT)""",
)

CANDIDATE_COLUMNS = (
    "outcome_id", "candidate_id", "scan_run_id", "rule_id", "security_id", "signal_day",
    "signal_at", "scenario", "exit_mode", "horizon", "calc_version", "state",
    "entry_day", "entry_event", "entry_price", "entry_qty", "entry_fees",
    "exit_day", "exit_event", "exit_price", "exit_qty", "exit_fees",
    "valuation_day", "valuation_price", "cash", "stock_value", "receivable", "payable",
    "entry_attempts", "exit_attempts", "first_buy_reason", "blocked_buy_json",
    "blocked_sell_json", "r", "invested_r", "invested_cost", "mfe", "mae",
    "benchmark_r", "benchmark_fixed_r", "benchmark_status", "computed_at", "detail_json",
    "gross_r",
)
CANDIDATE_MONEY_COLUMNS = (
    "entry_price", "entry_fees", "exit_price", "exit_fees", "valuation_price", "cash",
    "stock_value", "receivable", "payable", "r", "invested_r", "invested_cost",
    "mfe", "mae", "benchmark_r", "benchmark_fixed_r", "gross_r",
)
CANDIDATE_DATE_COLUMNS = ("signal_day", "entry_day", "exit_day", "valuation_day")
CANDIDATE_DATETIME_COLUMNS = ("signal_at", "computed_at")
CANDIDATE_JSON_COLUMNS = ("blocked_buy_json", "blocked_sell_json", "detail_json")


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


def save_outcomes(conn, rows) -> int:
    """候选后评按 outcome_id 覆盖写（同一候选、情景、退出方式、计算版本只留一份最新结果）。"""
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO candidate_outcome (" +
            ", ".join(CANDIDATE_COLUMNS) + ") VALUES (" +
            ", ".join("?" for _ in CANDIDATE_COLUMNS) + ")",
            [tuple(_outcome_value(row[column]) for column in CANDIDATE_COLUMNS) for row in rows])
    return len(rows)


def _outcome_value(value):
    if isinstance(value, (dict, list)):
        return to_json(value)
    return encode(value)


def load_outcomes(rule_id=None, scenario=None, calc_version=None) -> list[dict]:
    """读候选后评；金额还原成 Decimal、日期还原成 date、JSON 列还原成字典（缺数据保持 None）。"""
    query = "SELECT " + ", ".join(CANDIDATE_COLUMNS) + " FROM candidate_outcome"
    clauses, values = [], []
    for column, value in (("rule_id", rule_id), ("scenario", scenario),
                          ("calc_version", calc_version)):
        if value is not None:
            clauses.append(f"{column}=?")
            values.append(value.value if isinstance(value, Enum) else value)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    with connect() as conn:
        rows = conn.execute(query, values).fetchall()
    return [_decode_outcome(dict(zip(CANDIDATE_COLUMNS, row))) for row in rows]


def _decode_outcome(row: dict) -> dict:
    for column in CANDIDATE_MONEY_COLUMNS:
        if row[column] is not None:
            row[column] = Decimal(row[column])
    for column in CANDIDATE_DATE_COLUMNS:
        if row[column] is not None:
            row[column] = date.fromisoformat(row[column])
    for column in CANDIDATE_DATETIME_COLUMNS:
        if row[column] is not None:
            row[column] = datetime.fromisoformat(row[column])
    for column in CANDIDATE_JSON_COLUMNS:
        if row[column] is not None:
            row[column] = json.loads(row[column])
    return row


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
