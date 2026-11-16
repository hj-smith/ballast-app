"""通达信日线适配器（第三源，mootdx）。

依据《本地数据库_设计草案_掌门审阅》补充裁决与 `研读\\通达信连通与三源对账.md`：
- 必须跳过 tdxpy 的 SetupCmd3 握手（发过它之后同连接所有 K 线请求只回 2 字节错误码），
  补丁打在本地适配层，不改 site-packages。
- 服务器用实测可用清单写死（`bestip()` 用同一套会失败的握手，本机返回 None）。
- 单位：成交量原始为「手」且向下截断，×100 换成股；成交额已是元（协议按 float32 传，
  尾数有舍入）；价格是不复权价。

只负责取数、落 raw、换算成统一列；每次请求串行，间隔 ≥1 秒。
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone
from itertools import cycle

import pandas as pd
from tdxpy.hq import TdxHq_API
from tdxpy.parser.setup_commands import SetupCmd1, SetupCmd2

from invest.platform.persistence.raw import write_sdk_frame


class HqNoSetup3(TdxHq_API):
    def setup(self) -> None:
        SetupCmd1(self.client).call_api()
        SetupCmd2(self.client).call_api()


SOURCE = "tdx"
PAUSE_SECONDS = 1.0
DAILY_COLUMNS = [
    "security_id", "trading_date", "open", "high", "low", "close",
    "volume", "amount", "source", "fetched_at",
]
# 研读/通达信连通与三源对账.md §1.2：18 台逐台验证过 K 线的服务器。
SERVERS = (
    ("124.70.199.56", 7709), ("123.60.84.66", 7709), ("123.60.73.44", 7709),
    ("124.70.133.119", 7709), ("124.71.187.72", 7709), ("121.36.225.169", 7709),
    ("123.60.70.228", 7709), ("119.97.185.59", 7709), ("110.41.147.114", 7709),
    ("124.71.9.153", 7709), ("116.205.171.132", 7709), ("116.205.183.150", 7709),
    ("116.205.163.254", 7709), ("124.71.187.122", 7709), ("180.153.18.170", 7709),
    ("180.153.18.172", 80), ("60.191.117.167", 7709), ("202.108.253.139", 80),
)
SERVER = SERVERS[0]
_SERVER_ROTATION = cycle(SERVERS)
MARKETS = {"SSE": 1, "SZSE": 0, "BSE": 2}
BARS_PER_REQUEST = 800
LOT_SIZE = 100


def open_client():
    """每次连接轮换一台实测服务器；直接用协议客户端，不改 mootdx 全局配置。"""
    host, port = next(_SERVER_ROTATION)
    client = HqNoSetup3(heartbeat=False, auto_retry=False, raise_exception=True)
    client.connect(host, port, time_out=10)
    return client


def _bars(q, code: str, start: date, market: int) -> pd.DataFrame:
    """从最近一根往前翻页，直到越过 start 或没有更多。"""
    parts: list[pd.DataFrame] = []
    offset = 0
    while True:
        part = pd.DataFrame(q.get_security_bars(9, market, code, offset, BARS_PER_REQUEST)).rename(
            columns={"vol": "volume"})
        time.sleep(PAUSE_SECONDS)
        if part.empty:
            break
        parts.append(part)
        earliest = pd.to_datetime(part["datetime"]).min().date()
        if earliest <= start or len(part) < BARS_PER_REQUEST:
            break
        offset += BARS_PER_REQUEST
    return pd.concat(parts, ignore_index=False)


def fetch_daily(security_id: str, exchange: str, code: str, instrument_type: str,
                start: date, end: date) -> pd.DataFrame:
    """取一只证券的不复权日线，返回统一列 DataFrame（股票、ETF 同一接口）。"""
    fetched_at = datetime.now(timezone.utc)
    q = open_client()
    try:
        raw = _bars(q, code, start, MARKETS[exchange])
    finally:
        q.disconnect()
    write_sdk_frame(SOURCE, "security_bars", {"symbol": code, "frequency": 9}, raw)

    df = raw.copy()
    df["trading_date"] = pd.to_datetime(df["datetime"]).dt.date
    df = df[(df["trading_date"] >= start) & (df["trading_date"] <= end)]
    df = df.drop_duplicates(subset=["trading_date"]).sort_values("trading_date")
    df = df.reset_index(drop=True)
    return pd.DataFrame({
        "security_id": security_id,
        "trading_date": df["trading_date"],
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": (df["volume"].astype(float) * LOT_SIZE).astype("int64"),
        "amount": df["amount"].astype(float),
        "source": SOURCE,
        "fetched_at": fetched_at,
    })[DAILY_COLUMNS]
