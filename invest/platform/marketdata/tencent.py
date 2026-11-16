"""腾讯日线适配器（对账来源，独立上游）。

依据《本地数据库_设计草案_掌门审阅》补充裁决：腾讯（经 AKShare，不复权）只进对账表。
`stock_zh_a_hist_tx` 已把成交量按手×100 换成股、成交额×10000 换成元
（`akshare/index/index_stock_zh.py:335 _tx_volume_multiplier`），返回表里的
`turnover` 是换手率、不是成交额，别混用。

只负责取数、落 raw、换算成统一列；每次请求串行，间隔 ≥1 秒。
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone

import akshare as ak
import pandas as pd

from invest.platform.persistence.raw import write_sdk_frame

SOURCE = "tencent"
PAUSE_SECONDS = 1.0
PREFIX = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}
DAILY_COLUMNS = [
    "security_id", "trading_date", "open", "high", "low", "close",
    "volume", "amount", "source", "fetched_at",
]


def fetch_daily(security_id: str, exchange: str, code: str, instrument_type: str,
                start: date, end: date) -> pd.DataFrame:
    """取一只证券的不复权日线，返回统一列 DataFrame（股票、ETF 同一个接口）。"""
    fetched_at = datetime.now(timezone.utc)
    symbol = PREFIX[exchange] + code
    params = {
        "symbol": symbol,
        "start_date": start.strftime("%Y%m%d"),
        "end_date": end.strftime("%Y%m%d"),
        "adjust": "",
    }
    raw = ak.stock_zh_a_hist_tx(**params)
    write_sdk_frame(SOURCE, "stock_zh_a_hist_tx", params, raw)
    time.sleep(PAUSE_SECONDS)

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
