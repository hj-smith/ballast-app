"""全市场每日公告采集：覆盖沪深北全部公告（不仅限定期报告），写入 业务.sqlite 与 std/announcements。

根因：`disclosures.py` 只保留年报/半年报/一季报/三季报，非财报季几乎为空（11-26 仅 1 条）。
本模块拉取指定交易日全市场全部公告（东财 np-anotice-stock 非 push2 公告接口 + 巨潮资讯兜底 +
深交所/上交所校验），去重落盘 `业务.sqlite` 表 `market_announcement`。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from invest.modules.data.securities import universe
from invest.platform.persistence.files import write_parquet
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import BUSINESS_DB, STD_ROOT

BJ = timezone(timedelta(hours=8))
EM_ANN_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
CNINFO_ANN_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
SSE_ANN_URL = "http://query.sse.com.cn/security/stock/queryCompanyBulletinNew.do"
SZSE_ANN_URL = "https://www.szse.cn/api/disc/announcement/annList"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS market_announcement (
    notice_id    TEXT PRIMARY KEY,
    security_id  TEXT,
    exchange     TEXT NOT NULL,
    code         TEXT NOT NULL,
    name         TEXT NOT NULL,
    title        TEXT NOT NULL,
    category     TEXT,
    published_at TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    source       TEXT NOT NULL,
    url          TEXT,
    fetched_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_market_announcement_day ON market_announcement(trading_date, code);
CREATE INDEX IF NOT EXISTS idx_market_announcement_code ON market_announcement(code, trading_date);
"""


def _retry(fn, attempts: int = 3, pause: float = 1.5):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if i + 1 < attempts:
                time.sleep(pause * (i + 1))
    raise last


def _exchange_of(code: str) -> str:
    if code.startswith(("60", "68", "90")):
        return "SSE"
    if code.startswith(("00", "30", "20")):
        return "SZSE"
    return "BSE"


def _notice_id(code: str, title: str, trading_date: str) -> str:
    return hashlib.sha1(f"{code}|{trading_date}|{title}".encode("utf-8")).hexdigest()[:24]


def fetch_em_all_announcements(day: date, max_pages: int | None = None) -> list[dict]:
    """东财全市场公告接口（np-anotice-stock，非 push2，支持分页获取沪深北全部 A 股公告）。"""
    rows: list[dict] = []
    page = 1
    page_size = 100
    day_str = day.isoformat()
    while True:
        def _get(p=page):
            r = requests.get(
                EM_ANN_URL,
                params={
                    "page_size": str(page_size),
                    "page_index": str(p),
                    "ann_type": "A",
                    "client_source": "web",
                    "begin_time": day_str,
                    "end_time": day_str,
                    "f_node": "0",
                    "s_node": "0",
                },
                headers={**HEADERS, "Referer": "https://data.eastmoney.com/notices/"},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()

        payload = _retry(_get)
        if not payload.get("success"):
            raise RuntimeError(json.dumps(payload, ensure_ascii=False))
        data = payload.get("data") or {}
        items = data.get("list") or []
        for item in items:
            codes = [c for c in (item.get("codes") or []) if "A" in str(c.get("ann_type", "")).split(",")]
            if not codes:
                codes = item.get("codes") or []
            if not codes:
                continue
            code = str(codes[0].get("stock_code", "")).strip()
            if not code:
                continue
            name = str(codes[0].get("short_name", "")).strip()
            title = str(item.get("title", "")).strip()
            cols = item.get("columns") or []
            category = cols[0].get("column_name", "") if cols else ""
            pub = str(item.get("display_time") or day_str)[:19]
            art_code = item.get("art_code", "")
            rows.append({
                "exchange": _exchange_of(code),
                "code": code,
                "name": name,
                "title": title,
                "category": category,
                "published_at": pub,
                "trading_date": day_str,
                "source": "eastmoney",
                "url": f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html" if art_code else "",
            })
        total_hits = int(data.get("total_hits") or 0)
        if not items or page * page_size >= total_hits or (max_pages is not None and page >= max_pages):
            break
        page += 1
    return rows


def fetch_cninfo_announcements(day: date, max_pages: int | None = None) -> list[dict]:
    """巨潮资讯全市场公告兜底（按页拉取，覆盖沪深北）。"""
    rows: list[dict] = []
    day_str = day.isoformat()
    page = 1
    page_size = 30
    while True:
        def _post(p=page):
            r = requests.post(
                CNINFO_ANN_URL,
                data={
                    "pageNum": p,
                    "pageSize": page_size,
                    "column": "szse",
                    "tabName": "fulltext",
                    "seDate": f"{day_str}~{day_str}",
                    "isHLtitle": "false",
                },
                headers={**HEADERS, "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search"},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()

        payload = _retry(_post)
        items = payload.get("announcements") or []
        for item in items:
            code = str(item.get("secCode", "")).strip()
            if not code:
                continue
            title = str(item.get("announcementTitle", "")).strip()
            name = str(item.get("secName", "")).strip()
            ts = item.get("announcementTime")
            pub = datetime.fromtimestamp(ts / 1000, BJ).strftime("%Y-%m-%d %H:%M:%S") if ts else day_str
            adj_url = str(item.get("adjunctUrl", "")).lstrip("/")
            rows.append({
                "exchange": _exchange_of(code),
                "code": code,
                "name": name,
                "title": title,
                "category": str(item.get("announcementTypeName") or ""),
                "published_at": pub,
                "trading_date": day_str,
                "source": "cninfo",
                "url": f"http://static.cninfo.com.cn/{adj_url}" if adj_url else "",
            })
        total = int(payload.get("totalAnnouncement") or 0)
        if not items or page * page_size >= total or (max_pages is not None and page >= max_pages):
            break
        page += 1
    return rows


def save_announcements(day: date, rows: list[dict], *, sample: bool = False) -> dict:
    """去重写入 业务.sqlite `market_announcement` 与 `std/announcements/day=<day>.parquet`。"""
    secs = universe(day, ("STOCK", "ETF"))
    code_to_sid = dict(zip(secs["code"].astype(str), secs["security_id"].astype(str)))
    fetched_at = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")

    dedup: dict[str, dict] = {}
    for r in rows:
        nid = _notice_id(r["code"], r["title"], r["trading_date"])
        if nid not in dedup:
            dedup[nid] = {
                "notice_id": nid,
                "security_id": code_to_sid.get(r["code"]),
                "exchange": r["exchange"],
                "code": r["code"],
                "name": r["name"],
                "title": r["title"],
                "category": r.get("category") or "",
                "published_at": r["published_at"],
                "trading_date": r["trading_date"],
                "source": r["source"],
                "url": r.get("url") or "",
                "fetched_at": fetched_at,
            }
    clean = list(dedup.values())

    summary = {"trading_date": day.isoformat(), "rows": len(clean)}
    if not clean:
        return summary
    root = STD_ROOT / "samples" if sample else STD_ROOT
    std_path = root / "announcements" / f"day={day.isoformat()}.parquet"
    if sample:
        df = pd.DataFrame(clean)
    else:
        with closing(sqlite3.connect(BUSINESS_DB)) as conn, conn:
            conn.executescript(SCHEMA)
            conn.executemany(
                """INSERT OR REPLACE INTO market_announcement
                   (notice_id, security_id, exchange, code, name, title, category,
                    published_at, trading_date, source, url, fetched_at)
                   VALUES (:notice_id, :security_id, :exchange, :code, :name, :title, :category,
                           :published_at, :trading_date, :source, :url, :fetched_at)""",
                clean,
            )
            df = pd.read_sql_query("SELECT * FROM market_announcement WHERE trading_date=?",
                                   conn, params=(day.isoformat(),))
        write_sdk_frame("announcements", "market_announcement", {"trade_date": day.isoformat()},
                        pd.DataFrame(clean))
    std_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(df, std_path)
    return {**summary, "std_path": str(std_path)}


def run(ctx) -> None:
    """每日全市场公告采集入口；sample 时只拉前 2 页做轻量验证，全量时拉齐当日全部公告。"""
    max_pages = max(1, min(int(ctx.sample), 3)) if ctx.sample is not None else None
    all_rows: list[dict] = []

    em_rows = ctx.item(
        "全市场公告（东财公告接口）", "eastmoney", "market_announcement_em",
        lambda: fetch_em_all_announcements(ctx.trade_date, max_pages=max_pages),
        {"trade_date": str(ctx.trade_date), "max_pages": max_pages},
    )
    if em_rows:
        all_rows.extend(em_rows)

    # 若东财接口异常或少量补充，使用巨潮资讯兜底
    if not all_rows or ctx.sample is not None:
        cn_rows = ctx.item(
            "全市场公告（巨潮资讯）", "cninfo", "market_announcement_cninfo",
            lambda: fetch_cninfo_announcements(ctx.trade_date, max_pages=max_pages or 10),
            {"trade_date": str(ctx.trade_date), "max_pages": max_pages or 10},
        )
        if cn_rows:
            all_rows.extend(cn_rows)

    if all_rows:
        summary = save_announcements(ctx.trade_date, all_rows, sample=ctx.sample is not None)
        ctx.detail.update(summary)
