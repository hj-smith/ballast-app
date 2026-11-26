"""全市场个股与板块资金流采集（非 push2 稳健源：同花顺 + 新浪财经兜底）。

根因：东财 `push2.eastmoney.com/api/qt/clist/get` 对本机 IP 返回 502 / 断开限流，导致连续 8 天全失败。
改用同花顺资金流接口（5,200+ 个股、90 行业、387 概念）为主，新浪财经 `MoneyFlow.ssl_bkzj_ssggzj`
作分页兜底与 `--sample` 轻量采样，落盘 raw 与 `std/fund_flow/day=<date>.parquet`。
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import akshare as ak
import pandas as pd
import requests

from invest.platform.persistence.files import write_parquet
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import STD_ROOT

SINA_FLOW_URL = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_bkzj_ssggzj"
SINA_HEADERS = {
    "Referer": "https://vip.stock.finance.sina.com.cn/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}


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


def fetch_sina_fund_flow(max_pages: int = 60, page_size: int = 100) -> pd.DataFrame:
    """新浪个股资金流分页拉取（免费非 push2 接口）。"""
    rows = []
    for page in range(1, max_pages + 1):
        def _get(p=page):
            r = requests.get(
                SINA_FLOW_URL,
                params={"page": p, "num": page_size, "sort": "r0_net", "asc": 0},
                headers=SINA_HEADERS,
                timeout=20,
            )
            r.raise_for_status()
            return r.json()
        batch = _retry(_get)
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["code"] = df["symbol"].astype(str).str[-6:]
    for col in ("symbol", "code", "name"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    for col in df.columns:
        if col not in ("symbol", "code", "name"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def run(ctx) -> None:
    """采集全市场个股资金流（+ 行业/概念资金流），写入 raw 与 std/fund_flow。"""
    sample = ctx.sample
    frame = None
    source_used = None

    if sample is not None:
        pages = max(1, min(int(sample), 5))
        frame = ctx.item(
            f"个股资金流（新浪采样 {pages} 页）", "sina", "stock_fund_flow_sina",
            lambda: fetch_sina_fund_flow(max_pages=pages, page_size=100),
            {"indicator": "今日", "sample_pages": pages},
        )
        source_used = "sina"
    else:
        frame = ctx.item(
            "全市场今日个股资金流（同花顺）", "ths", "stock_fund_flow_individual_ths",
            lambda: _retry(lambda: ak.stock_fund_flow_individual_ths(symbol="即时")),
            {"indicator": "即时"},
        )
        source_used = "ths"
        if frame is None or frame.empty:
            frame = ctx.item(
                "全市场今日个股资金流（新浪兜底）", "sina", "stock_fund_flow_sina",
                lambda: fetch_sina_fund_flow(max_pages=60, page_size=100),
                {"indicator": "今日"},
            )
            source_used = "sina"

        ctx.item(
            "行业今日资金流（同花顺）", "ths", "stock_fund_flow_industry_ths",
            lambda: _retry(lambda: ak.stock_fund_flow_industry_ths(symbol="即时")),
            {"indicator": "即时"},
        )
        ctx.item(
            "概念今日资金流（同花顺）", "ths", "stock_fund_flow_concept_ths",
            lambda: _retry(lambda: ak.stock_fund_flow_concept_ths(symbol="即时")),
            {"indicator": "即时"},
        )

    if frame is not None and not frame.empty:
        out = frame.copy()
        out["trading_date"] = ctx.trade_date
        out["source"] = source_used
        out["fetched_at"] = datetime.now(timezone.utc)
        std_path = STD_ROOT / "fund_flow" / f"day={ctx.trade_date.isoformat()}.parquet"
        std_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(out, std_path)
        write_sdk_frame(source_used, "stock_fund_flow_std", {"trade_date": str(ctx.trade_date)}, out)
        ctx.detail["std_path"] = str(std_path)
        ctx.detail["rows"] = len(out)
        ctx.detail["source"] = source_used
