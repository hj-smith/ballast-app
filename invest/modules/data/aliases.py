"""名称别名：规范化后精确查询，保留来源和生效区间。"""
import sqlite3
import unicodedata
from datetime import datetime, timezone

import pandas as pd

from invest.platform.runtime.paths import BUSINESS_DB, RAW_ROOT, STD_ROOT


def normalize_name(name):
    return "".join(unicodedata.normalize("NFKC", name).split())


def _connect():
    BUSINESS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(BUSINESS_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS security_alias (
        alias TEXT, security_id TEXT, source TEXT, valid_from TEXT,
        valid_to TEXT, created_at TEXT)""")
    return conn


def rebuild_source_aliases():
    """从全部 SCD2 版本和已落盘新浪名单重建来源别名，保留用户确认。"""
    versions = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    rows = set()
    for item in versions.itertuples():
        start = pd.Timestamp(item.valid_from).date().isoformat()
        end = None if pd.isna(item.valid_to) else pd.Timestamp(item.valid_to).date().isoformat()
        source = "SINA_NAME" if item.source == "akshare.fund_etf_category_sina" else "EXCHANGE_NAME"
        rows.add((normalize_name(item.name), item.security_id, source, start, end))
    for path in sorted((RAW_ROOT / "sina" / "fund_etf_category_sina").rglob("*.parquet")):
        day = pd.Timestamp(path.parent.name.removeprefix("dt="))
        active = versions[(versions.valid_from <= day) &
                          (versions.valid_to.isna() | (versions.valid_to > day))]
        for code, name in pd.read_parquet(path)[["代码", "名称"]].itertuples(index=False, name=None):
            exchange = {"sh": "SSE", "sz": "SZSE"}[code[:2]]
            for item in active[(active.exchange == exchange) & (active.code == code[2:])].itertuples():
                end = None if pd.isna(item.valid_to) else pd.Timestamp(item.valid_to).date().isoformat()
                rows.add((normalize_name(name), item.security_id, "SINA_NAME",
                          pd.Timestamp(item.valid_from).date().isoformat(), end))
    created = datetime.now(timezone.utc).isoformat()
    conn = _connect()
    with conn:
        conn.execute("DELETE FROM security_alias WHERE source IN ('EXCHANGE_NAME', 'SINA_NAME')")
        conn.executemany("INSERT INTO security_alias VALUES (?, ?, ?, ?, ?, ?)",
                         [(*row, created) for row in rows])
    conn.close()
    return len(rows)


def lookup_by_name(name, on_date) -> list[str]:
    conn = _connect()
    rows = conn.execute("SELECT DISTINCT security_id FROM security_alias WHERE alias=? "
                        "AND valid_from<=? AND (valid_to IS NULL OR valid_to>?) ORDER BY security_id",
                        (normalize_name(name), on_date.isoformat(), on_date.isoformat())).fetchall()
    conn.close()
    return [row[0] for row in rows]


def remember_alias(name, security_id, on_date):
    """保存用户明确确认过的名称；同名多证券仍交由查询返回候选。"""
    conn = _connect()
    with conn:
        conn.execute("INSERT INTO security_alias SELECT ?, ?, 'USER_CONFIRMED', ?, NULL, ? "
                     "WHERE NOT EXISTS (SELECT 1 FROM security_alias WHERE alias=? AND security_id=? "
                     "AND source='USER_CONFIRMED' AND valid_from=? AND valid_to IS NULL)",
                     (normalize_name(name), security_id, on_date.isoformat(),
                      datetime.now(timezone.utc).isoformat(), normalize_name(name),
                      security_id, on_date.isoformat()))
    conn.close()
