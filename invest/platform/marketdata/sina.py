"""新浪日线适配器（std 日线的主值来源）。

依据《本地数据库_设计草案_掌门审阅》补充裁决：新浪（经 AKShare，不复权）为主源。
- 股票走 `stock_zh_a_daily(adjust="")`：成交量单位股、成交额单位元。
- ETF 走 `fund_etf_hist_sina`：`stock_zh_a_daily` 对 ETF 只给两位小数（见
  `研读\\通达信连通与三源对账.md` ④），ETF 专用接口是三位小数。
- 复权因子走 `stock_zh_a_daily(adjust="hfq-factor")`，原样落 std（本卡不做复权计算）。

只负责取数、落 raw、换算成统一列；每次请求串行，间隔 ≥1 秒。
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone

import akshare as ak
import pandas as pd

from invest.platform.persistence.raw import write_sdk_frame

SOURCE = "sina"
PAUSE_SECONDS = 1.0
PREFIX = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}
DAILY_COLUMNS = [
    "security_id", "trading_date", "open", "high", "low", "close",
    "volume", "amount", "source", "fetched_at",
]
ADJ_FACTOR_COLUMNS = ["security_id", "trading_date", "hfq_factor", "source", "fetched_at"]


def _unified(security_id: str, raw: pd.DataFrame, start: date, end: date,
             fetched_at: datetime) -> pd.DataFrame:
    """把新浪返回表换成统一列（价格元、成交量股/份、成交额元），并裁到 [start, end]。"""
    df = raw.copy()
    df["trading_date"] = pd.to_datetime(df["date"]).dt.date
    df = df[(df["trading_date"] >= start) & (df["trading_date"] <= end)]
    df = df.sort_values("trading_date").reset_index(drop=True)
    return pd.DataFrame({
        "security_id": security_id,
        "trading_date": df["trading_date"],
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": df["volume"].astype("int64"),
        "amount": df["amount"].astype(float),
        "source": SOURCE,
        "fetched_at": fetched_at,
    })[DAILY_COLUMNS]


def fetch_daily(security_id: str, exchange: str, code: str, instrument_type: str,
                start: date, end: date) -> pd.DataFrame:
    """取一只证券的不复权日线，返回统一列 DataFrame。"""
    fetched_at = datetime.now(timezone.utc)
    symbol = PREFIX[exchange] + code
    if instrument_type == "ETF":
        raw = ak.fund_etf_hist_sina(symbol=symbol)
        write_sdk_frame(SOURCE, "fund_etf_hist_sina", {"symbol": symbol}, raw)
    else:
        params = {
            "symbol": symbol,
            "start_date": start.strftime("%Y%m%d"),
            "end_date": end.strftime("%Y%m%d"),
            "adjust": "",
        }
        raw = ak.stock_zh_a_daily(**params)
        write_sdk_frame(SOURCE, "stock_zh_a_daily", params, raw)
    time.sleep(PAUSE_SECONDS)
    return _unified(security_id, raw, start, end, fetched_at)


def fetch_adj_factor(security_id: str, exchange: str, code: str) -> pd.DataFrame:
    """取后复权因子原样（含新浪的 1900-01-01 哨兵行），不做复权计算。"""
    fetched_at = datetime.now(timezone.utc)
    symbol = PREFIX[exchange] + code
    params = {"symbol": symbol, "start_date": "19900101", "end_date": "20301231",
              "adjust": "hfq-factor"}
    raw = ak.stock_zh_a_daily(**params)
    write_sdk_frame(SOURCE, "stock_zh_a_daily", params, raw)
    time.sleep(PAUSE_SECONDS)
    return pd.DataFrame({
        "security_id": security_id,
        "trading_date": pd.to_datetime(raw["date"]).dt.date,
        "hfq_factor": raw["hfq_factor"].astype(float),
        "source": SOURCE,
        "fetched_at": fetched_at,
    }).sort_values("trading_date").reset_index(drop=True)[ADJ_FACTOR_COLUMNS]
