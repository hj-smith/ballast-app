"""扫描运行与存储（设计说明 §6.2 的 `rule_def` / `scan_run` / `scan_candidate` / `scan_error`）。

存在**业务库** `数据\业务.sqlite`（`paths.BUSINESS_DB`）：规则定义、运行与候选是筛选的业务事实，
不是账本与导入表；`实现约定` 只把 `ledger_`、`imports_` 表放进示例库，所以这里不动示例库。

口径：
- 池子 = 当日版本的沪深主板 A 股（`securities` 的 SCD 版本 + 上市 / 退市日），只取本窗口内有日线的；
- 共同过滤按 `filters.check` 的固定顺序，第一个不通过的是剔除原因；当日没有行情的记 `NO_BAR`；
  `scan_run` 里的过滤数、`excluded_json` 一律记**默认（最严）口径**的一份；规则自带 `filter_params`
  时再按规则各算一份（龙回头豁免"最近 5 根不得有跌停"），命中与否按各自那份算；
- 规则只在通过本规则过滤的行上判；命中写一条 `scan_candidate`；
- `WAITING_DATA` 的规则（本期 `value_dip@1`）不进待评列表，在 `excluded_json` 里记
  `WAITING_DATA:value_dip@1 = 0`；`rule_def.status` 按规则自带的状态写；
- 一次扫描一个 run：零命中且无错 → `零命中`；有证券出错 → `partial` 并留 `scan_error` 行；
  重跑永远是新 run，不覆盖旧 run。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

from invest.modules.data import STD_SECURITIES_PATH
from invest.modules.screening import features, filters
from invest.modules.screening import rules as rules_module
from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.runtime.paths import BUSINESS_DB

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS rule_def (
        rule_id TEXT PRIMARY KEY, version INTEGER NOT NULL, rule_hash TEXT NOT NULL,
        params_json TEXT NOT NULL, description TEXT NOT NULL, status TEXT NOT NULL,
        registered_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS scan_run (
        run_id TEXT PRIMARY KEY, trading_date TEXT NOT NULL, mode TEXT NOT NULL,
        rule_ids TEXT NOT NULL, rule_hashes TEXT NOT NULL, data_through TEXT NOT NULL,
        status TEXT NOT NULL, pool_count INTEGER NOT NULL, evaluated_count INTEGER NOT NULL,
        hit_count INTEGER NOT NULL, error_count INTEGER NOT NULL,
        excluded_json TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS scan_candidate (
        candidate_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, trading_date TEXT NOT NULL,
        security_id TEXT NOT NULL, rule_id TEXT NOT NULL, signal_at TEXT NOT NULL,
        hit_reason TEXT NOT NULL, feature_snapshot TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS scan_error (
        run_id TEXT NOT NULL, security_id TEXT, stage TEXT NOT NULL, message TEXT NOT NULL,
        occurred_at TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS scan_candidate_run ON scan_candidate (run_id, rule_id)",
    "CREATE INDEX IF NOT EXISTS scan_run_date ON scan_run (trading_date)",
)

WARMUP_CALENDAR_DAYS = 400      # 规则最多要 120 根热身，400 个自然日约 270 个交易日
DEFAULT_RULE_IDS = tuple(sorted(rules_module.RULES))
RULE_ACTIVE = "ACTIVE"
WAITING_DATA = "WAITING_DATA"
WAITING_PREFIX = f"{WAITING_DATA}:"      # excluded_json 里记 WAITING_DATA 规则的键前缀
STATUS_OK = "成功"
STATUS_EMPTY = "零命中"
STATUS_PARTIAL = "partial"
DEFAULT_FILTERS = filters.FilterParams()


def connect() -> sqlite3.Connection:
    BUSINESS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(BUSINESS_DB)
    conn.executescript(";\n".join(SCHEMA))
    return conn


def register_rules(conn, rules) -> int:
    """把规则定义与参数写进 `rule_def`（同 rule_id 以这次为准；含义变了要换版本号）。"""
    now = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO rule_def VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(rule.rule_id, rule.version, rule.rule_hash, rule.params_json, rule.description,
              rule.status, now) for rule in rules])
    return len(rules)


def _pool(start: date, end: date, universe_ids=None) -> pd.DataFrame:
    """[start, end] 内任一交易日属于沪深主板 A 股的证券（按 SCD 版本取其中最新一版）。"""
    std = pd.read_parquet(STD_SECURITIES_PATH)
    for column in ("list_date", "delist_date", "valid_from", "valid_to"):
        std[column] = pd.to_datetime(std[column])
    mask = ((std["valid_from"] <= pd.Timestamp(end))
            & (std["valid_to"].isna() | (std["valid_to"] > pd.Timestamp(start)))
            & std["instrument_type"].isin(DEFAULT_FILTERS.instrument_types)
            & std["exchange"].isin(DEFAULT_FILTERS.exchanges)
            & std["board"].isin(DEFAULT_FILTERS.boards))
    pool = std[mask].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    if universe_ids is not None:
        pool = pool[pool["security_id"].isin(set(universe_ids))]
    return pool.reset_index(drop=True)


def _day_bounds(security: dict, days_index: pd.DatetimeIndex) -> tuple[int, int]:
    """这只证券在本段交易日里的上榜区间 [起, 止)（按上市日 / 退市日）。"""
    start = 0
    if not pd.isna(security["list_date"]):
        start = int(days_index.searchsorted(pd.Timestamp(security["list_date"])))
    end = len(days_index)
    if not pd.isna(security["delist_date"]):
        end = int(days_index.searchsorted(pd.Timestamp(security["delist_date"])))
    return start, end


def _execute(rule_ids, days: list[date], universe_ids=None, mode: str = "DAY") -> list[str]:
    if not days:
        return []
    requested = [rules_module.get(rule_id) for rule_id in rule_ids]
    rules = [rule for rule in requested if rule.status == RULE_ACTIVE]
    waiting = [rule for rule in requested if rule.status != RULE_ACTIVE]
    start, end = days[0], days[-1]
    days_index = pd.DatetimeIndex(pd.to_datetime(days))
    pool = _pool(start, end, universe_ids)
    pool_ids = list(pool["security_id"])
    history_start = start - timedelta(days=WARMUP_CALENDAR_DAYS)
    bars = features.load_bars(history_start, end, set(pool_ids))
    actions = features.load_actions(history_start, end)
    limit_table = features.LimitTable()
    names = filters.name_index()
    by_security = {security_id: frame.reset_index(drop=True)
                   for security_id, frame in bars.groupby("security_id", sort=False)}

    pool_counts = np.zeros(len(days), dtype="int64")
    day_rows: list[np.ndarray] = []
    reason_rows: list[np.ndarray] = []
    candidates: list[dict] = []
    errors: list[dict] = []
    started_at = datetime.now(timezone.utc)
    data_through = bars["trading_date"].max() if len(bars) else end

    for security in pool.to_dict("records"):
        security_id = security["security_id"]
        mine = by_security.get(security_id)
        if mine is None:                       # 本窗口内一根日线都没有：不进池子
            continue
        lo, hi = _day_bounds(security, days_index)
        if hi > lo:
            pool_counts[lo:hi] += 1
        error_lo, error_hi = (lo, hi) if lo < hi else (0, len(days))
        ordinals = filters.day_ordinals(mine["trading_date"])
        risk, delisting = filters.status_on(names, security_id, ordinals)
        try:
            frame = features.build_features(mine, actions.get(security_id), security,
                                            limit_table, risk)
        except Exception as error:            # 单只出错记原文，别的证券继续扫
            errors.append({"security_id": security_id, "stage": "FEATURES",
                           "lo": error_lo, "hi": error_hi,
                           "message": f"{type(error).__name__}: {error}",
                           "occurred_at": datetime.now(timezone.utc).isoformat()})
            continue
        in_range = np.array([start <= day <= end for day in frame["trading_date"]], dtype=bool)
        if not in_range.any():
            continue
        strict = filters.check(frame, security, risk, delisting)
        keeps = {rule.rule_id: (strict if rule.filter_params is None else filters.check(
            frame, security, risk, delisting, rule.filter_params)).isna().to_numpy() & in_range
            for rule in rules}
        day_rows.append(ordinals[in_range])
        reason_rows.append(strict.to_numpy()[in_range])
        try:
            hits = [(rule,) + rules_module.evaluate(rule, frame) for rule in rules]
        except Exception as error:
            errors.append({"security_id": security_id, "stage": "RULES",
                           "lo": error_lo, "hi": error_hi,
                           "message": f"{type(error).__name__}: {error}",
                           "occurred_at": datetime.now(timezone.utc).isoformat()})
            continue
        for rule, hit, conditions in hits:
            for position in np.flatnonzero(hit.to_numpy() & keeps[rule.rule_id]):
                signal_day = frame["trading_date"].iloc[position]
                candidates.append({
                    "trading_date": signal_day,
                    "security_id": security_id,
                    "rule_id": rule.rule_id,
                    "signal_at": session_close_utc(security["exchange"],
                                                   signal_day).isoformat(),
                    "hit_reason": json.dumps(rules_module.reasons_at(conditions, position),
                                             ensure_ascii=False),
                    "feature_snapshot": json.dumps(
                        features.snapshot(frame.iloc[position], signal_day), ensure_ascii=False),
                })

    all_days = (np.concatenate(day_rows) if day_rows else np.array([], dtype="int64"))
    all_reasons = (np.concatenate(reason_rows) if reason_rows else np.array([], dtype=object))
    present = pd.Series(all_days).value_counts()
    failures = pd.DataFrame({"day": all_days, "reason": all_reasons})
    failures = failures[failures["reason"].notna()]
    excluded = failures.value_counts()
    by_day: dict[int, list[dict]] = {}
    for item in candidates:
        by_day.setdefault(item["trading_date"].toordinal(), []).append(item)
    errors_by_day: dict[int, int] = {}
    for item in errors:
        for position in range(item["lo"], item["hi"]):
            key = days[position].toordinal()
            errors_by_day[key] = errors_by_day.get(key, 0) + 1

    finished_at = datetime.now(timezone.utc)
    run_ids: list[str] = []
    conn = connect()
    register_rules(conn, requested)
    try:
        with conn:
            for day_position, day in enumerate(days):
                run_id = f"SCAN-{day:%Y%m%d}-{uuid4().hex[:8]}"
                run_ids.append(run_id)
                ordinal = day.toordinal()
                present_count = int(present.get(ordinal, 0))
                pool_count = max(int(pool_counts[np.searchsorted(days_index, pd.Timestamp(day))]),
                                 present_count)
                failures_of_day = excluded[excluded.index.get_level_values("day") == ordinal]
                counts = {str(index[1]): int(count)
                          for index, count in failures_of_day.items()}
                counts[filters.NO_DAY_BAR] = pool_count - present_count
                counts = {key: value for key, value in counts.items() if value}
                for rule in waiting:                     # 整条跳过的规则：在 run 里记明原因
                    counts[f"{WAITING_PREFIX}{rule.rule_id}"] = 0
                filtered_out = sum(value for key, value in counts.items()
                                   if key != filters.NO_DAY_BAR)
                mine = by_day.get(ordinal, [])
                day_errors = errors_by_day.get(ordinal, 0)
                status = (STATUS_PARTIAL if day_errors else
                          STATUS_EMPTY if not mine else STATUS_OK)
                conn.execute(
                    "INSERT INTO scan_run VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, day.isoformat(), mode,
                     json.dumps([rule.rule_id for rule in requested], ensure_ascii=False),
                     json.dumps([rule.rule_hash for rule in requested], ensure_ascii=False),
                     data_through.isoformat(), status, pool_count,
                     present_count - filtered_out, len(mine), day_errors,
                     json.dumps(counts, ensure_ascii=False),
                     started_at.isoformat(), finished_at.isoformat()))
                conn.executemany(
                    "INSERT INTO scan_candidate VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(f"{run_id}-{item['security_id']}-{item['rule_id']}", run_id,
                      item["trading_date"].isoformat(), item["security_id"], item["rule_id"],
                      item["signal_at"], item["hit_reason"], item["feature_snapshot"])
                     for item in mine])
                conn.executemany(
                    "INSERT INTO scan_error VALUES (?, ?, ?, ?, ?)",
                    [(run_id, item["security_id"], item["stage"], item["message"],
                      item["occurred_at"]) for item in errors
                     if item["lo"] <= day_position < item["hi"]])
    finally:
        conn.close()
    return run_ids


def scan(rule_ids, day: date, universe=None) -> str:
    """扫一个交易日：返回 scan_run 的 run_id。universe 给定时只评这些 security_id。"""
    return _execute(list(rule_ids), [day], universe, mode="DAY")[0]


def scan_range(rule_ids, start: date, end: date, universe=None) -> list[str]:
    """逐交易日扫 [start, end]：每个交易日一个 run，返回全部 run_id。"""
    days = trading_days_between("SSE", start, end)
    return _execute(list(rule_ids), days, universe, mode="RANGE")


def load_run(run_id: str) -> dict:
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM scan_run WHERE run_id = ?", (run_id,)).fetchone()
        columns = [item[0] for item in conn.execute(
            "SELECT * FROM scan_run LIMIT 0").description]
    finally:
        conn.close()
    record = dict(zip(columns, row))
    record["excluded"] = json.loads(record["excluded_json"])
    return record


def load_candidates(run_id: str) -> pd.DataFrame:
    conn = connect()
    try:
        return pd.read_sql_query("SELECT * FROM scan_candidate WHERE run_id = ? ORDER BY rule_id, "
                                 "security_id", conn, params=(run_id,))
    finally:
        conn.close()


def load_errors(run_id: str) -> pd.DataFrame:
    conn = connect()
    try:
        return pd.read_sql_query("SELECT * FROM scan_error WHERE run_id = ?", conn,
                                 params=(run_id,))
    finally:
        conn.close()


def rule_defs() -> pd.DataFrame:
    conn = connect()
    try:
        return pd.read_sql_query("SELECT * FROM rule_def ORDER BY rule_id", conn)
    finally:
        conn.close()
