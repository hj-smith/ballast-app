"""每日研究意见存取；仅新建 llm_daily_view 表。"""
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


def ensure_tables():
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS llm_daily_view (
            id INTEGER PRIMARY KEY, account TEXT, security_id TEXT, day TEXT,
            model TEXT, actual_model TEXT, prompt_version TEXT, fact_sheet_json TEXT,
            output_json TEXT, input_tokens INTEGER, output_tokens INTEGER,
            elapsed_seconds REAL, created_at TEXT
        )""")


def save_daily_view(record):
    ensure_tables()
    created_at = datetime.now(BJ).isoformat()
    with sqlite3.connect(ACCOUNTS_DB) as conn:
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
    for row in rows:
        record = dict(row)
        record["fact_sheet"] = json.loads(record.pop("fact_sheet_json"))
        record["output"] = json.loads(record.pop("output_json"))
        result.append(record)
    return result
