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
    # SIM-4 追加：规则账户（一个账户 = 一个 run × 一个执行情景）与逐日前向模拟的状态。
    """CREATE TABLE IF NOT EXISTS strategy_account (
        account_id TEXT PRIMARY KEY, name TEXT, run_id TEXT, scenario TEXT,
        policy_json TEXT, rule_ids TEXT, start_day TEXT, current_day TEXT,
        status TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS strategy_position (
        position_id TEXT PRIMARY KEY, account_id TEXT, security_id TEXT, rule_ids TEXT,
        entry_day TEXT, entry_order_id TEXT, entry_qty INTEGER, qty INTEGER,
        entry_price TEXT, entry_fees TEXT, exit_mode TEXT, horizon INTEGER,
        exit_due_day TEXT, exit_order_id TEXT, exit_day TEXT, exit_price TEXT,
        exit_fees TEXT, exit_gross TEXT, status TEXT, realized_pnl TEXT)""",
    """CREATE TABLE IF NOT EXISTS strategy_order (
        order_id TEXT PRIMARY KEY, account_id TEXT, kind TEXT, security_id TEXT,
        rule_id TEXT, rule_ids TEXT, position_id TEXT, attempt INTEGER,
        signal_day TEXT, exit_mode TEXT, horizon INTEGER, exit_due_day TEXT,
        status TEXT, note TEXT)""",
    """CREATE TABLE IF NOT EXISTS strategy_skip (
        account_id TEXT, seq INTEGER, trading_date TEXT, security_id TEXT, rule_id TEXT,
        reason TEXT, detail TEXT, PRIMARY KEY (account_id, seq))""",
    """CREATE TABLE IF NOT EXISTS strategy_step (
        account_id TEXT, trading_date TEXT, nav TEXT, cash TEXT, stock_value TEXT,
        receivable TEXT, entries INTEGER, exits INTEGER, orders_created INTEGER,
        note TEXT, completed_at TEXT, PRIMARY KEY (account_id, trading_date))""",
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


# ------------------------------------------------------- SIM-4 规则账户

ACCOUNT_COLUMNS = (
    "account_id", "name", "run_id", "scenario", "policy_json", "rule_ids",
    "start_day", "current_day", "status", "created_at",
)
ACCOUNT_DATE_COLUMNS = ("start_day", "current_day")
ACCOUNT_JSON_COLUMNS = ("policy_json", "rule_ids")

POSITION_COLUMNS = (
    "position_id", "account_id", "security_id", "rule_ids", "entry_day",
    "entry_order_id", "entry_qty", "qty", "entry_price", "entry_fees", "exit_mode",
    "horizon", "exit_due_day", "exit_order_id", "exit_day", "exit_price",
    "exit_fees", "exit_gross", "status", "realized_pnl",
)
POSITION_MONEY_COLUMNS = ("entry_price", "entry_fees", "exit_price", "exit_fees",
                         "exit_gross", "realized_pnl")
POSITION_DATE_COLUMNS = ("entry_day", "exit_due_day", "exit_day")
POSITION_JSON_COLUMNS = ("rule_ids",)

STRATEGY_ORDER_COLUMNS = (
    "order_id", "account_id", "kind", "security_id", "rule_id", "rule_ids",
    "position_id", "attempt", "signal_day", "exit_mode", "horizon", "exit_due_day",
    "status", "note",
)
STRATEGY_ORDER_DATE_COLUMNS = ("signal_day", "exit_due_day")
STRATEGY_ORDER_JSON_COLUMNS = ("rule_ids",)

SKIP_COLUMNS = ("account_id", "seq", "trading_date", "security_id", "rule_id",
                "reason", "detail")
SKIP_DATE_COLUMNS = ("trading_date",)

STEP_COLUMNS = ("account_id", "trading_date", "nav", "cash", "stock_value",
                "receivable", "entries", "exits", "orders_created", "note",
                "completed_at")
STEP_MONEY_COLUMNS = ("nav", "cash", "stock_value", "receivable")
STEP_DATE_COLUMNS = ("trading_date",)


def _row_value(value):
    if isinstance(value, (dict, list)):
        return to_json(value)
    return encode(value)


def _write(conn, table, columns, rows):
    with conn:
        conn.executemany(
            f"INSERT OR REPLACE INTO {table} (" + ", ".join(columns) + ") VALUES (" +
            ", ".join("?" for _ in columns) + ")",
            [tuple(_row_value(row[column]) for column in columns) for row in rows])


def _read(conn, table, columns, clauses, values):
    query = f"SELECT " + ", ".join(columns) + f" FROM {table}" + (
        " WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY rowid"
    return [dict(zip(columns, row)) for row in conn.execute(query, values)]


def _decode(row, money=(), dates=(), jsons=()):
    for column in money:
        if row[column] is not None:
            row[column] = Decimal(row[column])
    for column in dates:
        if row[column] is not None:
            row[column] = date.fromisoformat(row[column])
    for column in jsons:
        if row[column] is not None:
            row[column] = json.loads(row[column])
    return row


def save_account(conn, row):
    _write(conn, "strategy_account", ACCOUNT_COLUMNS, [row])


def load_account(conn, account_id):
    rows = _read(conn, "strategy_account", ACCOUNT_COLUMNS, ["account_id=?"], (account_id,))
    return _decode(rows[0], dates=ACCOUNT_DATE_COLUMNS, jsons=ACCOUNT_JSON_COLUMNS)


def load_accounts(conn):
    return [_decode(row, dates=ACCOUNT_DATE_COLUMNS, jsons=ACCOUNT_JSON_COLUMNS)
            for row in _read(conn, "strategy_account", ACCOUNT_COLUMNS, [], ())]


def load_account_by_run(conn, run_id):
    rows = _read(conn, "strategy_account", ACCOUNT_COLUMNS, ["run_id=?"], (run_id,))
    return _decode(rows[0], dates=ACCOUNT_DATE_COLUMNS, jsons=ACCOUNT_JSON_COLUMNS)


def load_run_of(conn, account_id):
    return load_account(conn, account_id)["run_id"]


def update_account(conn, account_id, current_day, end_day, status):
    with conn:
        conn.execute("UPDATE strategy_account SET current_day=?, status=? WHERE account_id=?",
                     (encode(current_day), status, account_id))
        conn.execute("UPDATE sim_run SET end=? WHERE run_id=(SELECT run_id FROM "
                     "strategy_account WHERE account_id=?)", (encode(end_day), account_id))


def save_positions(conn, rows):
    _write(conn, "strategy_position", POSITION_COLUMNS, rows)


def load_positions(conn, account_id=None):
    clauses, values = (["account_id=?"], (account_id,)) if account_id else ([], ())
    return [_decode(row, money=POSITION_MONEY_COLUMNS, dates=POSITION_DATE_COLUMNS,
                    jsons=POSITION_JSON_COLUMNS)
            for row in _read(conn, "strategy_position", POSITION_COLUMNS, clauses, values)]


def save_strategy_orders(conn, rows):
    _write(conn, "strategy_order", STRATEGY_ORDER_COLUMNS, rows)


def load_strategy_orders(conn, account_id):
    return [_decode(row, dates=STRATEGY_ORDER_DATE_COLUMNS,
                    jsons=STRATEGY_ORDER_JSON_COLUMNS)
            for row in _read(conn, "strategy_order", STRATEGY_ORDER_COLUMNS,
                             ["account_id=?"], (account_id,))]


def save_skips(conn, rows):
    _write(conn, "strategy_skip", SKIP_COLUMNS, rows)


def load_skips(conn, account_id):
    return [_decode(row, dates=SKIP_DATE_COLUMNS)
            for row in _read(conn, "strategy_skip", SKIP_COLUMNS,
                             ["account_id=?"], (account_id,))]


def save_step(conn, row):
    _write(conn, "strategy_step", STEP_COLUMNS, [row])


def load_steps(conn, account_id):
    return [_decode(row, money=STEP_MONEY_COLUMNS, dates=STEP_DATE_COLUMNS)
            for row in _read(conn, "strategy_step", STEP_COLUMNS,
                             ["account_id=?"], (account_id,))]


def get_step(conn, account_id, trading_date):
    rows = _read(conn, "strategy_step", STEP_COLUMNS, ["account_id=?", "trading_date=?"],
                 (account_id, trading_date.isoformat()))
    return None if not rows else _decode(rows[0], money=STEP_MONEY_COLUMNS,
                                         dates=STEP_DATE_COLUMNS)


def next_skip_seq(conn, account_id):
    row = conn.execute("SELECT COALESCE(MAX(seq) + 1, 0) FROM strategy_skip WHERE account_id=?",
                       (account_id,)).fetchone()
    return row[0]


def next_attempt_seq(conn, run_id):
    row = conn.execute("SELECT COALESCE(MAX(seq) + 1, 0) FROM sim_attempt WHERE run_id=?",
                       (run_id,)).fetchone()
    return row[0]


def next_order_index(conn, run_id):
    return conn.execute("SELECT COUNT(*) FROM sim_order WHERE run_id=?", (run_id,)).fetchone()[0]


def load_order_details(conn, run_id):
    """读回本 run 已落库的委托（含 `detail_json` 里的完整委托），供前向模拟次日续跑。"""
    rows = conn.execute("SELECT order_id, status, detail_json FROM sim_order WHERE run_id=? "
                        "ORDER BY rowid", (run_id,)).fetchall()
    return [{"order_id": order_id, "status": status, "detail": json.loads(detail)}
            for order_id, status, detail in rows]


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
