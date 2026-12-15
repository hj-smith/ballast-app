"""复盘与风控台账：自建辅助表、成交配对统计、持仓期间诊断与导出用的取数。

- 核心账本（ledger_*）只读，一律走 `paths.ACCOUNTS_DB`（与 server.py 一致）；
  自建辅助表全部建在 `paths.BUSINESS_DB`，用 `CREATE TABLE IF NOT EXISTS`，不改核心表结构。
- 金额 Decimal、日期 date、时间戳北京时间。
- 需要行情的诊断（持仓期间最大浮盈浮亏、换仓机会成本）由调用方传入 `bars_of`，
  调用方用 `invest.app.kit.daily_bars` 提供，保证与页面图表同一复权口径。
"""
from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from invest.modules.ledger import load_seed, load_state
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB, SEED_ROOT

BJ = timezone(timedelta(hours=8))
ZERO = Decimal("0")
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS invest_calendar_event (
        id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT, security_id TEXT,
        event_date TEXT NOT NULL, event_type TEXT NOT NULL, title TEXT NOT NULL,
        note TEXT, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS invest_watchlist (
        account TEXT NOT NULL, security_id TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL,
        PRIMARY KEY (account, security_id))""",
    """CREATE TABLE IF NOT EXISTS invest_radar_mark (
        account TEXT NOT NULL, notice_key TEXT NOT NULL, state TEXT NOT NULL,
        marked_at TEXT NOT NULL, PRIMARY KEY (account, notice_key))""",
    """CREATE TABLE IF NOT EXISTS invest_radar_keyword (
        word TEXT PRIMARY KEY, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS kill_switch_rule (
        id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT NOT NULL, security_id TEXT NOT NULL,
        field TEXT NOT NULL, op TEXT NOT NULL, value REAL, text TEXT NOT NULL, due_date TEXT,
        created_at TEXT NOT NULL, checked_at TEXT, state TEXT, actual_value REAL)""",
    """CREATE TABLE IF NOT EXISTS risk_redline_config (
        account TEXT PRIMARY KEY, max_drawdown REAL, stop_loss REAL, position_cap REAL,
        updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS trade_setup_tag (
        account TEXT NOT NULL, fill_id TEXT NOT NULL, setup_tag TEXT NOT NULL, reason TEXT,
        created_at TEXT NOT NULL, PRIMARY KEY (account, fill_id))""",
    """CREATE TABLE IF NOT EXISTS rebalance_pair (
        id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT NOT NULL,
        sell_security_id TEXT NOT NULL, sell_date TEXT NOT NULL, sell_amount REAL,
        buy_security_id TEXT NOT NULL, buy_date TEXT NOT NULL, buy_amount REAL,
        reason TEXT, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS research_memo (
        id INTEGER PRIMARY KEY AUTOINCREMENT, security_id TEXT NOT NULL,
        version INTEGER NOT NULL, core_logic TEXT NOT NULL, target_price REAL, risks TEXT,
        price_at REAL, price_date TEXT, created_at TEXT NOT NULL,
        UNIQUE (security_id, version))""",
    """CREATE TABLE IF NOT EXISTS daily_review_card (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        day TEXT NOT NULL, account TEXT, market_note TEXT, trade_review TEXT,
        discipline INTEGER, plan TEXT, watch_codes TEXT, created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL, deleted_at TEXT)""",
)
SETUP_TAGS = ("底部首板", "缩量回踩", "趋势突破", "价值加仓", "龙回头", "超跌反转", "情绪冲动追高", "其他")
EVENT_TYPES = ("解禁", "股东大会", "业绩会", "分红派息", "调研", "其他")
KILL_FIELDS = {"price": "股价（元）", "pe_ttm": "市盈率 TTM（倍）", "roe_ttm": "ROE TTM（%）",
               "pnl_pct": "持仓浮动盈亏（%）", "dividend_yield": "股息率（%）"}
KILL_OPS = {"<": "低于", "<=": "不高于", ">": "高于", ">=": "不低于", "due": "到期复核"}


def _now() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connect():
    conn = sqlite3.connect(BUSINESS_DB)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


_READY_PATH: Path | None = None


def ensure_tables() -> None:
    """按当前 BUSINESS_DB 路径幂等建表与安全迁移软删列/复盘卡主键（兼容旧库与隔离测试库）。"""
    global _READY_PATH
    cur_path = Path(BUSINESS_DB)
    if _READY_PATH == cur_path:
        return
    with connect() as conn:
        for sql in SCHEMA:
            conn.execute(sql)
        # 为旧表安全补齐 deleted_at 回收站列
        for tbl in ("invest_calendar_event", "kill_switch_rule", "rebalance_pair", "research_memo"):
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "deleted_at" not in cols:
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN deleted_at TEXT")
        # 迁移旧版以 day 为唯一主键的 daily_review_card 到带独立 id + deleted_at 的结构，保留全部旧卡
        card_cols = {row[1] for row in conn.execute("PRAGMA table_info(daily_review_card)").fetchall()}
        if "id" not in card_cols:
            conn.executescript(
                """
                ALTER TABLE daily_review_card RENAME TO daily_review_card_legacy;
                CREATE TABLE daily_review_card (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day TEXT NOT NULL, account TEXT, market_note TEXT, trade_review TEXT,
                    discipline INTEGER, plan TEXT, watch_codes TEXT, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, deleted_at TEXT);
                INSERT INTO daily_review_card
                    (day, account, market_note, trade_review, discipline, plan, watch_codes, created_at, updated_at, deleted_at)
                SELECT day, account, market_note, trade_review, discipline, plan, watch_codes, created_at, updated_at, NULL
                FROM daily_review_card_legacy;
                DROP TABLE daily_review_card_legacy;
                """
            )
        elif "deleted_at" not in card_cols:
            conn.execute("ALTER TABLE daily_review_card ADD COLUMN deleted_at TEXT")
    _READY_PATH = cur_path


def notice_key(source, security_id, published_at, title) -> str:
    """公告标识：来源 + 证券 + 发布时间 + 标题的散列，标已读/已处理用它做主键。"""
    raw = f"{source}|{security_id}|{published_at}|{title}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- 账本与主数据

def state_of(account_id: str):
    """账本状态（批次、成交、费用、现金）。一页里多处要用账本时，取一次传下去。"""
    conn = sqlite3.connect(ACCOUNTS_DB)
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    conn.close()
    return state


def ledger_accounts() -> list[dict]:
    """账本里的全部在用账户（排除回收站已软删账户，兼容无 account_profile 的旧库）；真实账户排前面。"""
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        has_profile = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_profile'"
        ).fetchone() is not None
        if has_profile:
            rows = conn.execute(
                "SELECT a.account_id, a.account_type, a.as_of, a.cash "
                "FROM ledger_account a LEFT JOIN account_profile p USING(account_id) "
                "WHERE p.deleted_at IS NULL"
            ).fetchall()
        else:
            rows = conn.execute("SELECT account_id, account_type, as_of, cash FROM ledger_account").fetchall()
    accounts = [{"account_id": account_id, "account_type": kind, "as_of": as_of, "cash": Decimal(cash)}
                for account_id, kind, as_of, cash in rows]
    return sorted(accounts, key=lambda item: (item["account_type"] == "PAPER", item["account_id"]))


def positions_of(account_id: str) -> list[str]:
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        rows = conn.execute("SELECT DISTINCT security_id FROM ledger_position_lot "
                            "WHERE account_id=? AND qty_remaining>0 ORDER BY security_id",
                            (account_id,)).fetchall()
    return [row[0] for row in rows]


def pick_account(account: str | None) -> str | None:
    """当前账户：给的就用；没给取有持仓的真实账户，其次有持仓的模拟账户，再次第一个账户。"""
    accounts = ledger_accounts()
    known = {item["account_id"] for item in accounts}
    if account and account in known:
        return account
    if not accounts:
        return None
    held = [(item, positions_of(item["account_id"])) for item in accounts]
    for item, holdings in held:
        if holdings and item["account_type"] != "PAPER":
            return item["account_id"]
    for item, holdings in held:
        if holdings:
            return item["account_id"]
    return accounts[0]["account_id"]


def names(day: date) -> dict[str, dict]:
    """证券代码与名称（day 当日生效版本）。"""
    from invest.modules.data.securities import universe
    table = universe(day, ("STOCK", "ETF"))
    return table.set_index("security_id")[["code", "name"]].to_dict("index")


def find_security_id(text: str, day: date) -> str | None:
    """代码或名称找证券；找不到返回 None。"""
    text = str(text).strip().lower().removeprefix("sh").removeprefix("sz").removeprefix("bj")
    if not text:
        return None
    for security_id, item in names(day).items():
        if item["code"] == text:
            return security_id
    for security_id, item in names(day).items():
        if item["name"] == text:
            return security_id
    return None


# ---------------------------------------------------------------- 自选 / 关注池

def watchlist(account_id: str) -> list[dict]:
    ensure_tables()
    with connect() as conn:
        rows = conn.execute("SELECT security_id, note, created_at FROM invest_watchlist "
                            "WHERE account=? ORDER BY created_at DESC", (account_id,)).fetchall()
    return [{"security_id": security_id, "note": note, "created_at": created_at}
            for security_id, note, created_at in rows]


def add_watch(account_id: str, security_id: str, note: str = "") -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO invest_watchlist (account, security_id, note, created_at) "
                     "VALUES (?,?,?,?)", (account_id, security_id, note.strip(), _now()))


def drop_watch(account_id: str, security_id: str) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("DELETE FROM invest_watchlist WHERE account=? AND security_id=?",
                     (account_id, security_id))


# ---------------------------------------------------------------- 自定义事件

def calendar_events(account_id: str, start: date | None = None, end: date | None = None,
                    include_deleted: bool = False) -> list[dict]:
    ensure_tables()
    clause, params = ("" if include_deleted else " AND deleted_at IS NULL"), [account_id]
    if start:
        clause, params = clause + " AND event_date>=?", params + [start.isoformat()]
    if end:
        clause, params = clause + " AND event_date<=?", params + [end.isoformat()]
    with connect() as conn:
        rows = conn.execute("SELECT id, security_id, event_date, event_type, title, note, created_at "
                            "FROM invest_calendar_event WHERE account=?" + clause +
                            " ORDER BY event_date, id", params).fetchall()
    return [{"id": row[0], "security_id": row[1], "event_date": date.fromisoformat(row[2]),
             "event_type": row[3], "title": row[4], "note": row[5], "created_at": row[6]} for row in rows]


def add_event(account_id: str, security_id: str | None, event_date: date, event_type: str,
              title: str, note: str = "") -> int:
    ensure_tables()
    with connect() as conn:
        cursor = conn.execute(
            "INSERT INTO invest_calendar_event (account, security_id, event_date, event_type, title, "
            "note, created_at) VALUES (?,?,?,?,?,?,?)",
            (account_id, security_id, event_date.isoformat(), event_type, title.strip(), note.strip(), _now()))
    return int(cursor.lastrowid)


def update_event(account_id: str, event_id: int, *, security_id: str | None = None,
                 event_date: date | None = None, event_type: str | None = None,
                 title: str | None = None, note: str | None = None) -> None:
    ensure_tables()
    sets, params = [], []
    if security_id is not None:
        sets.append("security_id=?"); params.append(security_id)
    if event_date is not None:
        sets.append("event_date=?"); params.append(event_date.isoformat())
    if event_type is not None:
        sets.append("event_type=?"); params.append(event_type)
    if title is not None:
        sets.append("title=?"); params.append(title.strip())
    if note is not None:
        sets.append("note=?"); params.append(note.strip())
    if not sets:
        return
    with connect() as conn:
        conn.execute(f"UPDATE invest_calendar_event SET {', '.join(sets)} WHERE account=? AND id=?",
                     (*params, account_id, event_id))


def delete_event(account_id: str, event_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE invest_calendar_event SET deleted_at=? WHERE account=? AND id=?",
                     (_now(), account_id, event_id))


def restore_event(account_id: str, event_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE invest_calendar_event SET deleted_at=NULL WHERE account=? AND id=?",
                     (account_id, event_id))


# ---------------------------------------------------------------- 公告雷达

def radar_marks(account_id: str) -> dict[str, str]:
    ensure_tables()
    with connect() as conn:
        rows = conn.execute("SELECT notice_key, state FROM invest_radar_mark WHERE account=?",
                            (account_id,)).fetchall()
    return dict(rows)


def mark_notice(account_id: str, notice_key: str, state: str) -> None:
    """state 取 READ（已读）、HANDLED（已处理）或 CLEAR（撤销标记）。"""
    ensure_tables()
    with connect() as conn:
        if state == "CLEAR":
            conn.execute("DELETE FROM invest_radar_mark WHERE account=? AND notice_key=?",
                         (account_id, notice_key))
            return
        conn.execute("INSERT OR REPLACE INTO invest_radar_mark (account, notice_key, state, marked_at) "
                     "VALUES (?,?,?,?)", (account_id, notice_key, state, _now()))


def radar_keywords() -> list[str]:
    ensure_tables()
    with connect() as conn:
        rows = conn.execute("SELECT word FROM invest_radar_keyword ORDER BY word").fetchall()
    return [row[0] for row in rows]


def add_radar_keyword(word: str) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("INSERT OR IGNORE INTO invest_radar_keyword (word, created_at) VALUES (?,?)",
                     (word.strip(), _now()))


def drop_radar_keyword(word: str) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("DELETE FROM invest_radar_keyword WHERE word=?", (word,))


# ---------------------------------------------------------------- 证伪条件 Kill-Switch

def kill_switch_rules(account_id: str, include_deleted: bool = False) -> list[dict]:
    ensure_tables()
    clause = "" if include_deleted else " AND deleted_at IS NULL"
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, security_id, field, op, value, text, due_date, created_at, checked_at, "
            f"state, actual_value FROM kill_switch_rule WHERE account=?{clause} ORDER BY id", (account_id,)).fetchall()
    return [{"id": row[0], "security_id": row[1], "field": row[2], "op": row[3],
             "value": None if row[4] is None else Decimal(str(row[4])), "text": row[5],
             "due_date": None if row[6] is None else date.fromisoformat(row[6]),
             "created_at": row[7], "checked_at": row[8], "state": row[9],
             "actual_value": None if row[10] is None else Decimal(str(row[10]))} for row in rows]


def add_kill_switch(account_id: str, security_id: str, field: str, op: str, value: float | None,
                    text: str, due_date: date | None) -> int:
    ensure_tables()
    with connect() as conn:
        cursor = conn.execute(
            "INSERT INTO kill_switch_rule (account, security_id, field, op, value, text, due_date, "
            "created_at) VALUES (?,?,?,?,?,?,?,?)",
            (account_id, security_id, field, op, value, text.strip(),
             None if due_date is None else due_date.isoformat(), _now()))
    return int(cursor.lastrowid)


def update_kill_switch(account_id: str, rule_id: int, *, field: str | None = None, op: str | None = None,
                       value: float | None = None, text: str | None = None, due_date: date | None = None) -> None:
    ensure_tables()
    sets, params = [], []
    if field is not None:
        sets.append("field=?"); params.append(field)
    if op is not None:
        sets.append("op=?"); params.append(op)
    if value is not None:
        sets.append("value=?"); params.append(value)
    if text is not None:
        sets.append("text=?"); params.append(text.strip())
    if due_date is not None:
        sets.append("due_date=?"); params.append(due_date.isoformat())
    if not sets:
        return
    with connect() as conn:
        conn.execute(f"UPDATE kill_switch_rule SET {', '.join(sets)} WHERE account=? AND id=?",
                     (*params, account_id, rule_id))


def delete_kill_switch(account_id: str, rule_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE kill_switch_rule SET deleted_at=? WHERE account=? AND id=?",
                     (_now(), account_id, rule_id))


def restore_kill_switch(account_id: str, rule_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE kill_switch_rule SET deleted_at=NULL WHERE account=? AND id=?",
                     (account_id, rule_id))


def save_kill_state(rule_id: int, state: str, actual_value: float | None) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE kill_switch_rule SET state=?, actual_value=?, checked_at=? WHERE id=?",
                     (state, actual_value, _now(), rule_id))


# ---------------------------------------------------------------- 红线配置

def redline(account_id: str) -> dict:
    """账户红线（百分数口径：-15 表示回撤 -15%，25 表示单票上限 25%）。没有配置时三项为 None。"""
    ensure_tables()
    with connect() as conn:
        row = conn.execute("SELECT max_drawdown, stop_loss, position_cap, updated_at "
                           "FROM risk_redline_config WHERE account=?", (account_id,)).fetchone()
    if row is None:
        return {"max_drawdown": None, "stop_loss": None, "position_cap": None, "updated_at": None}
    return {"max_drawdown": None if row[0] is None else Decimal(str(row[0])),
            "stop_loss": None if row[1] is None else Decimal(str(row[1])),
            "position_cap": None if row[2] is None else Decimal(str(row[2])), "updated_at": row[3]}


def save_redline(account_id: str, max_drawdown: float | None, stop_loss: float | None,
                 position_cap: float | None) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO risk_redline_config "
                     "(account, max_drawdown, stop_loss, position_cap, updated_at) VALUES (?,?,?,?,?)",
                     (account_id, max_drawdown, stop_loss, position_cap, _now()))


# ---------------------------------------------------------------- 成交与标签

def _fee_by_fill(state) -> dict[str, Decimal]:
    fees: dict[str, Decimal] = {}
    for fill_id, item in state.fee_items:
        fees[fill_id] = fees.get(fill_id, ZERO) + item.amount
    return fees


def fills(account_id: str, state=None) -> list[dict]:
    """账户全部成交（真实与模拟同表），按成交时间升序，附该笔全部费用合计。"""
    state = state or state_of(account_id)
    fees = _fee_by_fill(state)
    rows = []
    for fill in sorted(state.fills, key=lambda f: (f.trading_date, f.executed_at, f.fill_id)):
        rows.append({"fill_id": fill.fill_id, "security_id": fill.security_id, "side": fill.side,
                     "qty": fill.qty, "price": fill.price, "trading_date": fill.trading_date,
                     "executed_at": fill.executed_at, "fee": fees.get(fill.fill_id, ZERO),
                     "amount": fill.price * fill.qty, "source": fill.source})
    return rows


def round_trips(account_id: str, state=None) -> dict:
    """先进先出把持仓批次与卖出配成回合（与账本真实平仓分摊口径一致，含期初 OPENING 批次）。

    盈亏 = 卖出净额（扣卖出费用）− 该批次释放的买入/期初成本，收益率为对释放成本。
    未平仓的批次状态 OPEN，只计笔数，不进胜率与盈亏比；配不上任何批次的卖出单列在
    `unmatched`（账本口径异常，不静默丢掉）。
    """
    state = state or state_of(account_id)
    fees = _fee_by_fill(state)
    open_lots: dict[str, list[dict]] = {}
    trips, unmatched = [], []

    # 1. 先载入期初（OPENING）持仓批次，按账本平仓分摊还原初始数量与成本，防止卖出期初仓被误配到后买批次（修 N04）
    alloc_by_lot: dict[str, list] = {}
    for alloc in getattr(state, "lot_close_allocations", ()):
        alloc_by_lot.setdefault(alloc.lot_id, []).append(alloc)
    for lot in state.lots:
        if lot.origin != "OPENING":
            continue
        closed_prev = sum((Decimal(a.qty) for a in alloc_by_lot.get(lot.lot_id, ())), Decimal(0))
        init_qty = Decimal(lot.qty_remaining) + closed_prev
        if init_qty <= 0:
            continue
        if lot.cost_basis is None:
            init_cost = None
        else:
            released_known = [a.cost_released for a in alloc_by_lot.get(lot.lot_id, ())]
            if any(c is None for c in released_known):
                init_cost = None
            else:
                init_cost = Decimal(lot.cost_basis) + sum((Decimal(c) for c in released_known), ZERO)
        open_lots.setdefault(lot.security_id, []).append({
            "entry_fill": lot.lot_id, "security_id": lot.security_id,
            "entry_date": lot.acquired_trading_date or state.account.opening_as_of,
            "qty": init_qty, "left": init_qty,
            "cost": init_cost, "closed_qty": Decimal(0), "proceeds": ZERO,
            "exit_date": None,
        })

    # 2. 再按成交时间顺序接入 BUY 与核销 SELL
    for fill in sorted(state.fills, key=lambda f: (f.trading_date, f.executed_at, f.fill_id)):
        fee = fees.get(fill.fill_id, ZERO)
        if fill.side == "BUY":
            open_lots.setdefault(fill.security_id, []).append({
                "entry_fill": fill.fill_id, "security_id": fill.security_id,
                "entry_date": fill.trading_date, "qty": fill.qty, "left": fill.qty,
                "cost": fill.price * fill.qty + fee, "closed_qty": Decimal(0), "proceeds": ZERO,
                "exit_date": None})
            continue
        net = fill.price * fill.qty - fee
        remaining = fill.qty
        for lot in open_lots.get(fill.security_id, []):
            take = min(lot["left"], remaining)
            if not take:
                continue
            lot["left"] -= take
            remaining -= take
            lot["closed_qty"] += take
            lot["proceeds"] += net * Decimal(take) / Decimal(fill.qty)
            lot["exit_date"] = fill.trading_date
            if not remaining:
                break
        if remaining:
            unmatched.append({"fill_id": fill.fill_id, "security_id": fill.security_id,
                              "date": fill.trading_date, "qty": remaining})
    for lots in open_lots.values():
        for lot in lots:
            closed = lot["closed_qty"]
            cost_closed = (lot["cost"] * Decimal(closed) / Decimal(lot["qty"])
                           if (closed and lot["cost"] is not None) else None)
            pnl = None if cost_closed is None else lot["proceeds"] - cost_closed
            trips.append({"entry_fill": lot["entry_fill"], "security_id": lot["security_id"],
                          "entry_date": lot["entry_date"], "exit_date": lot["exit_date"],
                          "qty": lot["qty"], "closed_qty": closed, "open_qty": lot["left"],
                          "cost": lot["cost"], "cost_closed": cost_closed, "pnl": pnl,
                          "ret": None if not cost_closed else pnl / cost_closed,
                          "state": "OPEN" if lot["left"] else "CLOSED"})
    return {"trips": trips, "unmatched": unmatched}


def setup_tags(account_id: str) -> dict[str, dict]:
    ensure_tables()
    with connect() as conn:
        rows = conn.execute("SELECT fill_id, setup_tag, reason, created_at FROM trade_setup_tag "
                            "WHERE account=?", (account_id,)).fetchall()
    return {row[0]: {"tag": row[1], "reason": row[2], "created_at": row[3]} for row in rows}


def save_setup_tag(account_id: str, fill_id: str, tag: str, reason: str = "") -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO trade_setup_tag (account, fill_id, setup_tag, reason, "
                     "created_at) VALUES (?,?,?,?,?)", (account_id, fill_id, tag, reason.strip(), _now()))


def setup_stats(account_id: str, state=None) -> list[dict]:
    """按交易模式标签统计：笔数、已平仓笔数、胜率、平均收益率、平均盈亏额与盈亏比。

    标签打在买入批次的成交上（entry fill）；未打标签的批次归入「未打标签」一行，
    让统计口径不留暗格。
    """
    tags = setup_tags(account_id)
    groups: dict[str, dict] = {}
    for trip in round_trips(account_id, state)["trips"]:
        label = tags.get(trip["entry_fill"], {}).get("tag", "未打标签")
        group = groups.setdefault(label, {"tag": label, "count": 0, "closed": 0, "wins": 0,
                                          "rets": [], "pnls": [], "days": []})
        group["count"] += 1
        if trip["state"] != "CLOSED":
            continue
        group["closed"] += 1
        group["rets"].append(trip["ret"])
        group["pnls"].append(trip["pnl"])
        group["days"].append((trip["exit_date"] - trip["entry_date"]).days)
        if trip["pnl"] > 0:
            group["wins"] += 1
    rows = []
    for label, group in groups.items():
        wins = [pnl for pnl in group["pnls"] if pnl > 0]
        losses = [pnl for pnl in group["pnls"] if pnl <= 0]
        average_win = sum(wins, ZERO) / len(wins) if wins else None
        average_loss = sum(losses, ZERO) / len(losses) if losses else None
        rows.append({
            "tag": label, "count": group["count"], "closed": group["closed"], "wins": group["wins"],
            "win_rate": None if not group["closed"] else Decimal(group["wins"]) / Decimal(group["closed"]),
            "avg_ret": None if not group["rets"] else sum(group["rets"], ZERO) / len(group["rets"]),
            "total_pnl": sum(group["pnls"], ZERO) if group["pnls"] else None,
            "avg_win": average_win, "avg_loss": average_loss,
            "payoff": None if not average_win or not average_loss else average_win / -average_loss,
            "avg_days": None if not group["days"] else Decimal(sum(group["days"])) / len(group["days"]),
        })
    return sorted(rows, key=lambda row: (row["tag"] == "未打标签", -row["count"]))


def lot_excursions(account_id: str, bars_of, day: date, state=None) -> list[dict]:
    """逐持仓批次实算 MFE / MAE 与自高点的当前回撤。

    - 结算口径：每股成本取该批次买入成交（lot_id 去掉 "BUY:" 前缀就是买入成交编号，
      与账本自己生成批次用的是同一条规则），含买入费用；快照或送转来的批次没有成交可对，
      退回到 cost_basis ÷ 剩余数量。
    - 窗口：买入日前 10 个自然日到 day（未平仓）；已平仓批次取到它自己的平仓日——
      先用账本的平仓分配记录（ledger_lot_close_allocation），没有分配记录时用先进先出配对推算，
      两者都缺才退到该证券最后一笔卖出日并在状态里写明是近似。
      前导 10 天是为了让买入日当天的除权也能进复权因子（复权计算跳过窗口第一根）。
    - 价格用后复权（bars_of(security_id, start, end, "hfq")），成本按买入当日因子折算到同一口径，
      除权除息不会被误算成波动；收益率因此含分红送转的复权效应。
    - MFE =（窗口最高价 − 每股成本）/ 每股成本；MAE 用窗口最低价；
      回撤自高点 =（最新收盘 − 窗口最高价）/ 窗口最高价。
    """
    state = state or state_of(account_id)
    fees = _fee_by_fill(state)
    entry_fills = {fill.fill_id: fill for fill in state.fills}
    sells: dict[str, date] = {}
    for fill in state.fills:
        if fill.side == "SELL":
            current = sells.get(fill.security_id)
            if current is None or fill.trading_date > current:
                sells[fill.security_id] = fill.trading_date
    closes: dict[str, date] = {}
    for allocation in state.lot_close_allocations:
        fill = entry_fills.get(allocation.fill_id)
        if fill is None:
            continue
        current = closes.get(allocation.lot_id)
        if current is None or fill.trading_date > current:
            closes[allocation.lot_id] = fill.trading_date
    if not closes:
        closes = {trip["entry_fill"]: trip["exit_date"] for trip in round_trips(account_id, state)["trips"]
                  if trip["exit_date"] is not None}
    cache: dict[str, object] = {}
    rows: list[dict] = []
    for lot in state.lots:
        entry = entry_fills.get(lot.lot_id.removeprefix("BUY:"))
        if entry is not None:
            cost_per_share = (entry.price * entry.qty + fees.get(entry.fill_id, ZERO)) / entry.qty
            acquired, quantity = entry.trading_date, entry.qty
        elif lot.cost_basis is not None and lot.qty_remaining:
            cost_per_share = lot.cost_basis / lot.qty_remaining
            acquired, quantity = lot.acquired_trading_date, lot.qty_remaining
        else:
            cost_per_share, acquired, quantity = None, lot.acquired_trading_date, lot.qty_remaining
        if cost_per_share is None or acquired is None:
            rows.append({"lot_id": lot.lot_id, "security_id": lot.security_id, "qty": quantity,
                         "status": "缺买入日或成本，无法诊断", "mfe": None, "mae": None,
                         "drawdown": None, "acquired": acquired, "end": None,
                         "cost_per_share": None, "high": None, "low": None, "last": None})
            continue
        closed_day = closes.get(lot.lot_id) or (closes.get(entry.fill_id) if entry is not None else None)
        approximate = not lot.qty_remaining and closed_day is None
        end = day if lot.qty_remaining else min(day, closed_day or sells.get(lot.security_id, day))
        if lot.security_id not in cache:
            cache[lot.security_id] = bars_of(lot.security_id, acquired - timedelta(days=10), day, "hfq")
        bars = cache[lot.security_id]
        part = bars[(bars["trading_date"] >= acquired) & (bars["trading_date"] <= end)]
        if part.empty:
            rows.append({"lot_id": lot.lot_id, "security_id": lot.security_id, "qty": quantity,
                         "status": f"日线库在 {acquired} 至 {end} 没有这只证券的行情", "mfe": None,
                         "mae": None, "drawdown": None, "acquired": acquired, "end": end,
                         "cost_per_share": cost_per_share, "high": None, "low": None, "last": None})
            continue
        cost_adj = cost_per_share * Decimal(str(float(part["factor"].iloc[0])))
        high, low, last = (Decimal(str(float(part["high"].max()))),
                           Decimal(str(float(part["low"].min()))),
                           Decimal(str(float(part["close"].iloc[-1]))))
        rows.append({"lot_id": lot.lot_id, "security_id": lot.security_id, "qty": quantity,
                     "status": ("持仓中" if lot.qty_remaining else
                                f"已平仓（余 0 股，窗口到 {end}，用最后一笔卖出日近似）" if approximate
                                else f"已平仓（余 0 股，窗口到 {end}）"),
                     "mfe": (high - cost_adj) / cost_adj, "mae": (low - cost_adj) / cost_adj,
                     "drawdown": (last - high) / high if high else None,
                     "acquired": acquired, "end": part["trading_date"].iloc[-1],
                     "cost_per_share": cost_per_share, "high": high, "low": low, "last": last})
    return rows


# ---------------------------------------------------------------- 换仓机会成本

def rebalance_pairs(account_id: str, include_deleted: bool = False) -> list[dict]:
    ensure_tables()
    clause = "" if include_deleted else " AND deleted_at IS NULL"
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, sell_security_id, sell_date, sell_amount, buy_security_id, buy_date, "
            f"buy_amount, reason, created_at FROM rebalance_pair WHERE account=?{clause} ORDER BY id DESC",
            (account_id,)).fetchall()
    return [{"id": row[0], "sell_security_id": row[1], "sell_date": date.fromisoformat(row[2]),
             "sell_amount": None if row[3] is None else Decimal(str(row[3])),
             "buy_security_id": row[4], "buy_date": date.fromisoformat(row[5]),
             "buy_amount": None if row[6] is None else Decimal(str(row[6])),
             "reason": row[7], "created_at": row[8]} for row in rows]


def add_rebalance_pair(account_id: str, sell_security_id: str, sell_date: date,
                       sell_amount: float | None, buy_security_id: str, buy_date: date,
                       buy_amount: float | None, reason: str = "") -> int:
    ensure_tables()
    with connect() as conn:
        cursor = conn.execute(
            "INSERT INTO rebalance_pair (account, sell_security_id, sell_date, sell_amount, "
            "buy_security_id, buy_date, buy_amount, reason, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (account_id, sell_security_id, sell_date.isoformat(), sell_amount, buy_security_id,
             buy_date.isoformat(), buy_amount, reason.strip(), _now()))
    return int(cursor.lastrowid)


def update_rebalance_pair(account_id: str, pair_id: int, *, sell_amount: float | None = None,
                          buy_amount: float | None = None, reason: str | None = None) -> None:
    ensure_tables()
    sets, params = [], []
    if sell_amount is not None:
        sets.append("sell_amount=?"); params.append(sell_amount)
    if buy_amount is not None:
        sets.append("buy_amount=?"); params.append(buy_amount)
    if reason is not None:
        sets.append("reason=?"); params.append(reason.strip())
    if not sets:
        return
    with connect() as conn:
        conn.execute(f"UPDATE rebalance_pair SET {', '.join(sets)} WHERE account=? AND id=?",
                     (*params, account_id, pair_id))


def delete_rebalance_pair(account_id: str, pair_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE rebalance_pair SET deleted_at=? WHERE account=? AND id=?",
                     (_now(), account_id, pair_id))


def restore_rebalance_pair(account_id: str, pair_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE rebalance_pair SET deleted_at=NULL WHERE account=? AND id=?",
                     (account_id, pair_id))


def rebalance_result(pair: dict, bars_of, day: date) -> dict:
    """换仓后两只股票的复权收益率与换仓净胜：卖出的那只（如果当初没卖）与买入的那只各涨了多少。

    用前复权（bars_of 的 qfq）从换仓日后的第一根日线算到最新，起算点差异由首个可得交易日兜住；
    净胜 = 买入标的收益率 − 卖出标的收益率，正数表示这次换仓换对了。
    """
    def change(security_id: str, start: date) -> tuple[Decimal | None, date | None, str | None]:
        bars = bars_of(security_id, start, day, "qfq")
        part = bars[bars["trading_date"] >= start]
        if part.empty:
            return None, None, f"{security_id} 在 {start} 之后没有行情"
        first, last = Decimal(str(float(part["close"].iloc[0]))), Decimal(str(float(part["close"].iloc[-1])))
        return last / first - 1, part["trading_date"].iloc[0], None

    sell_ret, sell_start, sell_reason = change(pair["sell_security_id"], pair["sell_date"])
    buy_ret, buy_start, buy_reason = change(pair["buy_security_id"], pair["buy_date"])
    return {**pair, "sell_ret": sell_ret, "sell_start": sell_start, "sell_reason": sell_reason,
            "buy_ret": buy_ret, "buy_start": buy_start, "buy_reason": buy_reason,
            "net": None if sell_ret is None or buy_ret is None else buy_ret - sell_ret}


# ---------------------------------------------------------------- 研究备忘录（支持新建、编辑与软删恢复）

def memos(security_id: str, include_deleted: bool = False) -> list[dict]:
    ensure_tables()
    clause = "" if include_deleted else " AND deleted_at IS NULL"
    with connect() as conn:
        rows = conn.execute(f"SELECT id, version, core_logic, target_price, risks, price_at, "
                            f"price_date, created_at FROM research_memo WHERE security_id=?{clause} "
                            "ORDER BY version DESC", (security_id,)).fetchall()
    return [{"id": row[0], "version": row[1], "core_logic": row[2],
             "target_price": None if row[3] is None else Decimal(str(row[3])), "risks": row[4],
             "price_at": None if row[5] is None else Decimal(str(row[5])), "price_date": row[6],
             "created_at": row[7]} for row in rows]


def memo_feed(limit: int = 20, include_deleted: bool = False) -> list[dict]:
    """全部标的的备忘录，最新在前——查看同一只股票历次版本时按标的筛。"""
    ensure_tables()
    clause = "" if include_deleted else " WHERE deleted_at IS NULL"
    with connect() as conn:
        rows = conn.execute(f"SELECT id, security_id, version, core_logic, target_price, risks, "
                            f"price_at, price_date, created_at FROM research_memo{clause} "
                            "ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": row[0], "security_id": row[1], "version": row[2], "core_logic": row[3],
             "target_price": None if row[4] is None else Decimal(str(row[4])), "risks": row[5],
             "price_at": None if row[6] is None else Decimal(str(row[6])), "price_date": row[7],
             "created_at": row[8]} for row in rows]


def add_memo(security_id: str, core_logic: str, target_price: float | None, risks: str,
             price_at: float | None, price_date: date | None) -> int:
    """新建一条研究备忘录（支持同标的多版留痕，也可随时编辑或软删恢复）。"""
    ensure_tables()
    with connect() as conn:
        version = conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM research_memo "
                               "WHERE security_id=?", (security_id,)).fetchone()[0]
        cursor = conn.execute(
            "INSERT INTO research_memo (security_id, version, core_logic, target_price, risks, "
            "price_at, price_date, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (security_id, version, core_logic.strip(), target_price, risks.strip(), price_at,
             None if price_date is None else price_date.isoformat(), _now()))
    return int(cursor.lastrowid)


def update_memo(memo_id: int, *, core_logic: str | None = None,
                target_price: float | None = None, risks: str | None = None) -> None:
    ensure_tables()
    sets, params = [], []
    if core_logic is not None:
        sets.append("core_logic=?"); params.append(core_logic.strip())
    if target_price is not None:
        sets.append("target_price=?"); params.append(target_price)
    if risks is not None:
        sets.append("risks=?"); params.append(risks.strip())
    if not sets:
        return
    with connect() as conn:
        conn.execute(f"UPDATE research_memo SET {', '.join(sets)} WHERE id=?", (*params, memo_id))


def delete_memo(memo_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE research_memo SET deleted_at=? WHERE id=?", (_now(), memo_id))


def restore_memo(memo_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE research_memo SET deleted_at=NULL WHERE id=?", (memo_id,))


# ---------------------------------------------------------------- 每日复盘卡（支持分户多卡、编辑与软删恢复）

def review_card(day: date, account_id: str | None = None) -> dict | None:
    ensure_tables()
    with connect() as conn:
        if account_id is not None:
            row = conn.execute(
                "SELECT id, day, account, market_note, trade_review, discipline, plan, watch_codes, "
                "created_at, updated_at FROM daily_review_card "
                "WHERE day=? AND account=? AND deleted_at IS NULL ORDER BY id DESC LIMIT 1",
                (day.isoformat(), account_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, day, account, market_note, trade_review, discipline, plan, watch_codes, "
                "created_at, updated_at FROM daily_review_card "
                "WHERE day=? AND deleted_at IS NULL ORDER BY id DESC LIMIT 1",
                (day.isoformat(),),
            ).fetchone()
    if row is None:
        return None
    return {"id": row[0], "day": date.fromisoformat(row[1]), "account": row[2], "market_note": row[3],
            "trade_review": row[4], "discipline": row[5], "plan": row[6], "watch_codes": row[7],
            "created_at": row[8], "updated_at": row[9]}


def review_cards(limit: int = 30, account_id: str | None = None, include_deleted: bool = False) -> list[dict]:
    ensure_tables()
    clauses, params = [], []
    if not include_deleted:
        clauses.append("deleted_at IS NULL")
    if account_id is not None:
        clauses.append("account=?"); params.append(account_id)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, day, account, market_note, trade_review, discipline, plan, watch_codes, "
            f"created_at, updated_at FROM daily_review_card{where} ORDER BY day DESC, id DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return [{"id": row[0], "day": date.fromisoformat(row[1]), "account": row[2], "market_note": row[3],
             "trade_review": row[4], "discipline": row[5], "plan": row[6], "watch_codes": row[7],
             "created_at": row[8], "updated_at": row[9]} for row in rows]


def save_review_card(day: date, account_id: str | None, market_note: str, trade_review: str,
                     discipline: int | None, plan: str, watch_codes: str,
                     card_id: int | None = None) -> int:
    """按独立复盘卡保存：同一天不同账户各自保存不互相覆盖，指定 card_id 时原位更新。"""
    ensure_tables()
    stamp = _now()
    with connect() as conn:
        if card_id is not None:
            conn.execute(
                "UPDATE daily_review_card SET day=?, account=?, market_note=?, trade_review=?, "
                "discipline=?, plan=?, watch_codes=?, updated_at=? WHERE id=?",
                (day.isoformat(), account_id, market_note.strip(), trade_review.strip(), discipline,
                 plan.strip(), watch_codes.strip(), stamp, card_id),
            )
            return int(card_id)
        existing = conn.execute(
            "SELECT id FROM daily_review_card WHERE day=? AND COALESCE(account,'')=? AND deleted_at IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (day.isoformat(), account_id or ""),
        ).fetchone()
        if existing is not None:
            conn.execute(
                "UPDATE daily_review_card SET market_note=?, trade_review=?, discipline=?, plan=?, "
                "watch_codes=?, updated_at=? WHERE id=?",
                (market_note.strip(), trade_review.strip(), discipline, plan.strip(),
                 watch_codes.strip(), stamp, existing[0]),
            )
            return int(existing[0])
        cursor = conn.execute(
            "INSERT INTO daily_review_card (day, account, market_note, trade_review, discipline, "
            "plan, watch_codes, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (day.isoformat(), account_id, market_note.strip(), trade_review.strip(), discipline,
             plan.strip(), watch_codes.strip(), stamp, stamp),
        )
        return int(cursor.lastrowid)


def delete_review_card(card_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE daily_review_card SET deleted_at=? WHERE id=?", (_now(), card_id))


def restore_review_card(card_id: int) -> None:
    ensure_tables()
    with connect() as conn:
        conn.execute("UPDATE daily_review_card SET deleted_at=NULL WHERE id=?", (card_id,))
