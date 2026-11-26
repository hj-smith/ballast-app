"""东财 push2his 直连取数（分钟线 / 个股资金流）。

为什么不用 AKShare 封装（实测依据，见 研读/数据可回补性实测.md）：
1. `stock_zh_a_hist_min_em` 每个周期都先调 `code_id_map_em()`（另一次 push2 请求），
   300 只股票就是 600 次请求，本机实测一天内 4 次都撞上 push2 限流/502。
2. `period='1'` 它走的是 trends2 接口（ndays=5，只能回 5 个交易日）；kline 接口
   klt=1 单次只回当日 240 根。这里按周期分别走对的那条路。

实测深度（2026-11-17 凌晨，浦发银行 600000）：
- klt=1 单次 240 根 = 1 个交易日；跨月范围请求会被服务器直接断连。
- klt=5 单次 1488 根 = 31 个交易日（2026-09-28 ~ 2026-11-16）。
- fflow daykline（lmt=0）回全部分档资金流历史。
"""
from __future__ import annotations

import time

import pandas as pd
import requests

HDRS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
}

KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TRENDS_URL = "https://push2his.eastmoney.com/api/qt/stock/trends2/get"
FFLOW_URL = "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get"

KLINE_COLS = [
    "bar_time", "open", "close", "high", "low", "volume", "amount",
    "amplitude", "pct_chg", "chg", "turnover",
]
TRENDS_COLS = ["bar_time", "open", "close", "high", "low", "volume", "amount", "avg_price"]
FFLOW_COLS = [
    "trade_date", "main_net", "small_net", "medium_net", "large_net", "super_net",
    "main_net_pct", "small_net_pct", "medium_net_pct", "large_net_pct", "super_net_pct",
    "close", "pct_chg", "f64", "f65",
]


def secid(code: str) -> str:
    """6 位股票/ETF 代码 -> 东财 secid。1=沪市(5/6/9 开头), 0=深市与北交所。"""
    c = str(code).zfill(6)
    return ("1." if c[0] in "569" else "0.") + c


def index_secid(code: str) -> str:
    """6 位指数代码 -> 东财 secid。399 开头为深证指数(0)，其余中证/上证指数为沪市(1)。"""
    c = str(code).zfill(6)
    return ("0." if c.startswith("399") else "1.") + c


def fetch_index_daily(code: str, beg: str = "20050101", end: str = "20500101",
                      lmt: str = "1000000") -> pd.DataFrame:
    """指数日线（东财 push2his klt=101）。返回列与 KLINE_COLS 一致，volume 为手，amount 为元。"""
    js = _get(
        KLINE_URL,
        {
            "secid": index_secid(code),
            "ut": "fa5fd1943c7b386f172d6893dbfba10b",
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101",
            "fqt": "0",
            "beg": beg,
            "end": end,
            "lmt": lmt,
        },
    )
    rows = [k.split(",") for k in (js.get("data") or {}).get("klines") or []]
    return _to_df(rows, KLINE_COLS)


def _get(url: str, params: dict, retries: int = 3, timeout: int = 45) -> dict:
    last: Exception | None = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=HDRS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001  东财会随机断连，退避重试是这台机器的现实
            last = e
            time.sleep(15 * (i + 1))
    raise last  # type: ignore[misc]


def _to_df(rows: list[list[str]], cols: list[str]) -> pd.DataFrame:
    if not rows or len(rows[0]) != len(cols):
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_min_kline(code: str, period: str = "5", beg: str = "0", end: str = "20500101",
                    lmt: str = "1000000") -> pd.DataFrame:
    """分钟 K 线。period: '1'（走 trends2，最近 5 个交易日）/'5'/'15'/'30'/'60'（走 kline）。"""
    if period == "1":
        js = _get(
            TRENDS_URL,
            {
                "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "ut": "7eea3edcaed734bea9cbfc24409ed989",
                "ndays": "5",
                "iscr": "0",
                "secid": secid(code),
            },
        )
        rows = [item.split(",") for item in (js.get("data") or {}).get("trends") or []]
        return _to_df(rows, TRENDS_COLS)

    js = _get(
        KLINE_URL,
        {
            "secid": secid(code),
            "ut": "fa5fd1943c7b386f172d6893dbfba10b",
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": period,
            "fqt": "0",
            "beg": beg,
            "end": end,
            "lmt": lmt,
        },
    )
    rows = [k.split(",") for k in (js.get("data") or {}).get("klines") or []]
    return _to_df(rows, KLINE_COLS)


def fetch_fund_flow(code: str) -> pd.DataFrame:
    """个股资金流日线（东财），lmt=0 取全历史。"""
    js = _get(
        FFLOW_URL,
        {
            "lmt": "0",
            "klt": "101",
            "secid": secid(code),
            "fields1": "f1,f2,f3,f7",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65",
            "ut": "b2884a393a59ad64002292a3e90d46a5",
        },
    )
    rows = [k.split(",") for k in (js.get("data") or {}).get("klines") or []]
    df = _to_df(rows, FFLOW_COLS)
    return df.drop(columns=["f64", "f65"]) if len(df.columns) == 15 else df
