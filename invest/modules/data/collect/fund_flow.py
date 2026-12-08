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


FUND_FLOW_COLUMNS = [
    "code", "name", "close", "pct_chg", "turnover_pct",
    "inflow_yuan", "outflow_yuan", "net_inflow_yuan", "amount_yuan",
    "main_net_yuan", "trading_date", "source", "fetched_at",
]


def _parse_cn_amount(val) -> float | None:
    """解析同花顺中文单位金额（如 '5276.64万' / '1.14亿'）为元。"""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip().replace(",", "")
    if not s or s in ("--", "-", "nan", "None"):
        return None
    mult = 1.0
    if s.endswith("亿"):
        mult = 1e8
        s = s[:-1]
    elif s.endswith("万"):
        mult = 1e4
        s = s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def _parse_pct(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip().rstrip("%")
    if not s or s in ("--", "-", "nan", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def normalize_fund_flow(frame: pd.DataFrame, source: str, trade_date, fetched_at: datetime) -> pd.DataFrame:
    """统一同花顺（全量）与新浪（抽样/兜底）的 std/fund_flow 列结构，杜绝双口径混写。"""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=FUND_FLOW_COLUMNS)
    if source == "ths":
        out = pd.DataFrame({
            "code": frame["股票代码"].astype(str).str.strip().str.zfill(6),
            "name": frame["股票简称"].fillna("").astype(str).str.strip(),
            "close": pd.to_numeric(frame["最新价"], errors="coerce"),
            "pct_chg": frame["涨跌幅"].map(_parse_pct),
            "turnover_pct": frame["换手率"].map(_parse_pct),
            "inflow_yuan": frame["流入资金"].map(_parse_cn_amount),
            "outflow_yuan": frame["流出资金"].map(_parse_cn_amount),
            "net_inflow_yuan": frame["净额"].map(_parse_cn_amount),
            "amount_yuan": frame["成交额"].map(_parse_cn_amount),
            "main_net_yuan": frame["净额"].map(_parse_cn_amount),
        })
    elif source == "sina":
        out = pd.DataFrame({
            "code": frame["code"].astype(str).str.strip().str.zfill(6),
            "name": frame["name"].fillna("").astype(str).str.strip(),
            "close": pd.to_numeric(frame["trade"], errors="coerce"),
            "pct_chg": pd.to_numeric(frame["changeratio"], errors="coerce") * 100.0,
            "turnover_pct": pd.to_numeric(frame["turnover"], errors="coerce") / 100.0,
            "inflow_yuan": pd.to_numeric(frame["inamount"], errors="coerce"),
            "outflow_yuan": pd.to_numeric(frame["outamount"], errors="coerce"),
            "net_inflow_yuan": pd.to_numeric(frame["netamount"], errors="coerce"),
            "amount_yuan": pd.to_numeric(frame["amount"], errors="coerce"),
            "main_net_yuan": pd.to_numeric(frame["r0_net"], errors="coerce"),
        })
    else:
        raise ValueError(f"未知资金流来源：{source}")

    out["trading_date"] = trade_date
    out["source"] = source
    out["fetched_at"] = fetched_at
    out = out[out["code"].str.len() == 6].drop_duplicates("code", keep="first").reset_index(drop=True)
    return out[FUND_FLOW_COLUMNS]


def run(ctx) -> None:
    """采集全市场个股资金流（+ 行业/概念资金流），写入 raw 与统一结构的 std/fund_flow。"""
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
        out = normalize_fund_flow(frame, source_used, ctx.trade_date, datetime.now(timezone.utc))
        root = STD_ROOT if sample is None else STD_ROOT / "samples"
        std_path = root / "fund_flow" / f"day={ctx.trade_date.isoformat()}.parquet"
        std_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(out, std_path)
        dataset = "stock_fund_flow_std" if sample is None else "stock_fund_flow_std_sample"
        write_sdk_frame(source_used, dataset, {"trade_date": str(ctx.trade_date)}, out)
        ctx.detail["std_path"] = str(std_path)
        ctx.detail["rows"] = len(out)
        ctx.detail["source"] = source_used
        ctx.detail["columns"] = list(out.columns)
