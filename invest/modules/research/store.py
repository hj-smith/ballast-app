"""每日研究意见和改主意条件核查结果存取。"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from invest.platform.runtime.paths import ACCOUNTS_DB

BJ = timezone(timedelta(hours=8))


def _json_default(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"不能序列化 {type(value).__name__}")


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=_json_default, allow_nan=False)


def _connect(db_path):
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def ensure_tables():
    with _connect(ACCOUNTS_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS llm_daily_view (
            id INTEGER PRIMARY KEY, account TEXT, security_id TEXT, day TEXT,
            model TEXT, actual_model TEXT, prompt_version TEXT, fact_sheet_json TEXT,
            output_json TEXT, input_tokens INTEGER, output_tokens INTEGER,
            elapsed_seconds REAL, created_at TEXT
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS llm_trigger_check (
            id INTEGER PRIMARY KEY, account TEXT, security_id TEXT, day TEXT,
            source_view_id INTEGER, trigger_index INTEGER, trigger_json TEXT,
            old_value_json TEXT, new_value_json TEXT, triggered INTEGER
        )""")


def save_daily_view(record):
    ensure_tables()
    created_at = datetime.now(BJ).isoformat()
    with _connect(ACCOUNTS_DB) as conn:
        cursor = conn.execute("""INSERT INTO llm_daily_view
            (account, security_id, day, model, actual_model, prompt_version, fact_sheet_json,
             output_json, input_tokens, output_tokens, elapsed_seconds, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (
                record["account"], record["security_id"], str(record["day"]), record["model"],
                record["actual_model"], record["prompt_version"], dumps(record["fact_sheet"]),
                dumps(record["output"]), record["input_tokens"], record["output_tokens"],
                record["elapsed_seconds"], created_at))
        row_id = cursor.lastrowid
    return {**record, "id": row_id, "created_at": created_at}


def load_daily_views(account, day):
    """按证券返回同日最新一行（组合的 security_id 为“组合”），旧行保留。"""
    ensure_tables()
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""SELECT * FROM llm_daily_view WHERE id IN (
            SELECT MAX(id) FROM llm_daily_view WHERE account=? AND day=? GROUP BY security_id
        ) ORDER BY id""", (account, str(day))).fetchall()
    result = []
    checks = load_trigger_checks(account, day)
    for row in rows:
        record = dict(row)
        record["fact_sheet"] = json.loads(record.pop("fact_sheet_json"))
        record["output"] = json.loads(record.pop("output_json"))
        record["trigger_checks"] = [check for check in checks
                                    if record["security_id"] == "组合" or check["security_id"] == record["security_id"]]
        result.append(record)
    return result


def load_previous_daily_views(account, day):
    """每只证券严格早于分析日的最近结论，同日多次结论取最新 id。"""
    ensure_tables()
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""SELECT * FROM llm_daily_view AS v
            WHERE v.account=? AND v.day<? AND v.security_id!='组合'
              AND v.id=(SELECT p.id FROM llm_daily_view AS p
                  WHERE p.account=v.account AND p.security_id=v.security_id AND p.day<?
                  ORDER BY p.day DESC, p.id DESC LIMIT 1)
            ORDER BY v.security_id""", (account, str(day), str(day))).fetchall()
    return [{**dict(row), "fact_sheet": json.loads(row["fact_sheet_json"]),
             "output": json.loads(row["output_json"])} for row in rows]


def save_trigger_checks(account, day, checks):
    """保存当天的代码核查结果；重复计算替换本日结果，不改结论或源事实。"""
    ensure_tables()
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        conn.execute("DELETE FROM llm_trigger_check WHERE account=? AND day=?", (account, str(day)))
        conn.executemany("""INSERT INTO llm_trigger_check
            (account, security_id, day, source_view_id, trigger_index, trigger_json,
             old_value_json, new_value_json, triggered) VALUES (?,?,?,?,?,?,?,?,?)""",
            [(account, check["security_id"], str(day), check["source_view_id"], check["trigger_index"],
              dumps(check["trigger"]), dumps(check["old_value"]), dumps(check["new_value"]),
              check["triggered"]) for check in checks])
    return load_trigger_checks(account, day)


def load_trigger_checks(account, day):
    ensure_tables()
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""SELECT * FROM llm_trigger_check
            WHERE account=? AND day=? ORDER BY security_id, trigger_index""", (account, str(day))).fetchall()
    result = []
    for row in rows:
        check = dict(row)
        check["trigger"] = json.loads(check.pop("trigger_json"))
        check["old_value"] = json.loads(check.pop("old_value_json"))
        check["new_value"] = json.loads(check.pop("new_value_json"))
        check["triggered"] = None if check["triggered"] is None else bool(check["triggered"])
        result.append(check)
    return result


def ensure_candidate_review_table():
    """候选评级固定写业务库；与示例账户库的路由无关。"""
    from invest.platform.runtime.paths import BUSINESS_DB
    with _connect(BUSINESS_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS llm_candidate_review (
            id INTEGER PRIMARY KEY, day TEXT, scan_run_id TEXT, candidate_id TEXT,
            security_id TEXT, rule_id TEXT, model TEXT, actual_model TEXT,
            prompt_version TEXT, fact_sheet_json TEXT, output_json TEXT,
            input_tokens INTEGER, output_tokens INTEGER, elapsed_seconds REAL,
            created_at TEXT
        )""")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_candidate_review_day "
            "ON llm_candidate_review (day, candidate_id, id)"
        )


def save_candidate_review(record):
    from invest.platform.runtime.paths import BUSINESS_DB
    ensure_candidate_review_table()
    created_at = datetime.now(BJ).isoformat()
    with _connect(BUSINESS_DB) as conn:
        cursor = conn.execute("""INSERT INTO llm_candidate_review
            (day, scan_run_id, candidate_id, security_id, rule_id, model, actual_model,
             prompt_version, fact_sheet_json, output_json, input_tokens, output_tokens,
             elapsed_seconds, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                str(record["day"]), record["scan_run_id"], record["candidate_id"],
                record["security_id"], record["rule_id"], record["model"], record["actual_model"],
                record["prompt_version"], dumps(record["fact_sheet"]), dumps(record["output"]),
                record["input_tokens"], record["output_tokens"], record["elapsed_seconds"], created_at))
        row_id = cursor.lastrowid
    return {**record, "id": row_id, "created_at": created_at}


def load_candidate_reviews(day):
    """每个扫描候选读同日最新评级，保留其他扫描批次的候选来源。"""
    from invest.platform.runtime.paths import BUSINESS_DB
    ensure_candidate_review_table()
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""SELECT * FROM llm_candidate_review WHERE id IN (
            SELECT MAX(id) FROM llm_candidate_review WHERE day=? GROUP BY candidate_id
        ) ORDER BY rule_id, id""", (str(day),)).fetchall()
    result = []
    for row in rows:
        record = dict(row)
        record["fact_sheet"] = json.loads(record.pop("fact_sheet_json"))
        record["output"] = json.loads(record.pop("output_json"))
        result.append(record)
    return result
