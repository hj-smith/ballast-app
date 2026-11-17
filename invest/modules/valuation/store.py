"""VAL-4 研究估值快照存取；只创建本模块三张表。"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from invest.platform.runtime.paths import BUSINESS_DB

PIT_LABEL = "研究口径：使用当前表值（可能含后续重述）"


def _json_default(value):
    if isinstance(value, Decimal):
        return {"__decimal__": str(value)}
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, pd.DataFrame):
        return value.reset_index().to_dict("records")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"不能序列化 {type(value).__name__}")


def _object_hook(value):
    return Decimal(value["__decimal__"]) if set(value) == {"__decimal__"} else value


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=_json_default, allow_nan=False)


def loads(value):
    return json.loads(value, object_hook=_object_hook)


def freeze(value):
    """把算子、日期和 DataFrame 固定为可直接落库及返回界面的结构。"""
    return loads(dumps(value))


def ensure_tables():
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS valuation_run (
            run_id TEXT PRIMARY KEY, security_id TEXT, as_of TEXT,
            asset_class TEXT, asset_basis_json TEXT, params_json TEXT,
            input_refs_json TEXT, pit_label TEXT, created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS valuation_result (
            run_id TEXT, method TEXT, role TEXT, per_share TEXT,
            discount_premium TEXT, operator_result_json TEXT,
            PRIMARY KEY (run_id, method)
        );
        CREATE TABLE IF NOT EXISTS valuation_asset_override (
            security_id TEXT, asset_class TEXT, valid_from TEXT,
            valid_to TEXT, reason TEXT,
            PRIMARY KEY (security_id, valid_from)
        );
        """)


def asset_override(security_id, on_date):
    ensure_tables()
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("""SELECT * FROM valuation_asset_override
            WHERE security_id=? AND valid_from<=? AND (valid_to IS NULL OR ?<valid_to)
            ORDER BY valid_from DESC LIMIT 1""", (security_id, str(on_date), str(on_date))).fetchone()
    return dict(row) if row else None


def save_valuation(run):
    ensure_tables()
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.execute("INSERT INTO valuation_run VALUES (?,?,?,?,?,?,?,?,?)", (
            run["run_id"], run["security_id"], run["as_of"], run["asset_class"],
            dumps(run["asset_basis"]), dumps(run["params"]), dumps(run["inputs"]),
            run["pit_label"], run["created_at"]))
        conn.executemany("INSERT INTO valuation_result VALUES (?,?,?,?,?,?)", [(
            run["run_id"], row["method"], row["role"],
            None if row["per_share"] is None else str(row["per_share"]),
            None if row["discount_premium"] is None else str(row["discount_premium"]),
            dumps(row["result"])) for row in run["results"]])


def load_latest_valuation(security_id):
    """返回最近创建的运行及方法表；日期、引用和参数均来自已保存快照。"""
    ensure_tables()
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.row_factory = sqlite3.Row
        record = conn.execute("SELECT * FROM valuation_run WHERE security_id=? "
                              "ORDER BY created_at DESC, rowid DESC LIMIT 1", (security_id,)).fetchone()
        if record is None:
            return None
        run = dict(record)
        results = conn.execute("SELECT * FROM valuation_result WHERE run_id=? ORDER BY rowid",
                               (run["run_id"],)).fetchall()
    return {"run_id": run["run_id"], "security_id": run["security_id"], "as_of": run["as_of"],
            "asset_class": run["asset_class"], "asset_basis": loads(run["asset_basis_json"]),
            "params": loads(run["params_json"]), "inputs": loads(run["input_refs_json"]),
            "pit_label": run["pit_label"], "created_at": run["created_at"],
            "results": [{"method": row["method"], "role": row["role"],
                         "per_share": None if row["per_share"] is None else Decimal(row["per_share"]),
                         "discount_premium": None if row["discount_premium"] is None else Decimal(row["discount_premium"]),
                         "result": loads(row["operator_result_json"])} for row in results]}
