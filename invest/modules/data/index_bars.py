"""VAL-3：发布机构官方指数日线；新浪仅取二十个交易日作对照。"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

from invest.modules.data.collect.config import CollectConfig
from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.runtime.paths import STD_ROOT
from .rates import _get, _load, _save

ROOT = STD_ROOT / "index_daily"
CHECK_ROOT = STD_ROOT / "index_daily_check"
CONFIG = CollectConfig()
COLUMNS = ["trading_date", "code", "open", "high", "low", "close", "volume", "amount",
           "pe_ttm", "volume_unit", "amount_unit", "source", "available_at", "raw_ref"]


def ingest_index_bars(codes, start: date, end: date, interval_seconds=5.0) -> dict:
    """逐年只请求本地缺口区间；已有交易日齐全的年份不访问来源。"""
    counts = {}
    for code in codes:
        count = 0
        for year in range(start.year, end.year + 1):
            first, last = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
            existing = load_index_daily(code, first, last)
            missing = sorted(set(trading_days_between("SSE", first, last)) - set(existing.trading_date))
            if not missing:
                continue
            first, last = missing[0], missing[-1]
            if CONFIG.index_providers[code] == "cnindex":
                response, raw = _get("cnindex", "index_daily",
                    "https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat",
                    {"indexCode": code, "startDate": first.isoformat(),
                     "endDate": last.isoformat(), "frequency": "day"}, interval_seconds)
                payload = response.json()["data"]
                table = pd.DataFrame(payload["data"], columns=payload["item"])
                table = table.rename(columns={"timestamp": "trading_date"})
                table["pe_ttm"] = None
                source = "cnindex"
            else:
                response, raw = _get("csindex", "index_daily",
                    "https://www.csindex.com.cn/csindex-home/perf/index-perf",
                    {"indexCode": code, "startDate": first.strftime("%Y%m%d"),
                     "endDate": last.strftime("%Y%m%d")}, interval_seconds)
                table = pd.DataFrame(response.json()["data"])
                source = "csindex"
                if not table.empty:
                    table = table.rename(columns={"tradeDate": "trading_date", "peg": "pe_ttm",
                                                  "tradingVol": "volume", "tradingValue": "amount"})
            if table.empty:  # 指数成立前无数据是正常业务缺失
                continue
            table["trading_date"] = pd.to_datetime(table["trading_date"]).dt.date
            table["code"], table["source"], table["raw_ref"] = code, source, raw
            table["available_at"] = table.trading_date.map(lambda d: session_close_utc("SSE", d))
            # 官方响应没有量额单位声明；保持原始数值并明确待确认，不暗猜换算。
            table["volume_unit"] = "SOURCE_UNIT_PENDING"
            table["amount_unit"] = "SOURCE_UNIT_PENDING"
            for field in ("open", "high", "low", "close", "volume", "amount", "pe_ttm"):
                table[field] = pd.to_numeric(table[field], errors="coerce")
            frame = table[COLUMNS]
            _save(ROOT, frame, ["code", "trading_date"])
            count += len(frame)
        counts[code] = count
    return counts


def load_index_daily(code, start: date, end: date) -> pd.DataFrame:
    frame = _load(ROOT, start, end)
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    return frame[frame.code == code].sort_values("trading_date").reset_index(drop=True)


def compare_sina(code, start: date, end: date) -> dict:
    """只向新浪请求二十条日 K；禁用时间窗直接返回业务说明，不请求。"""
    clock = datetime.now(timezone(timedelta(hours=8))).time()
    if time(16) <= clock <= time(17, 30) or clock >= time(18):
        return {"status": "NOT_APPLICABLE", "reason": "当前在任务卡规定的新浪禁用时窗"}
    symbol = ("sz" if code.startswith("399") else "sh") + code
    response, raw = _get("sina", "index_daily_check",
        "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
        {"symbol": symbol, "scale": 240, "ma": "no", "datalen": 20})
    frame = pd.DataFrame(response.json())
    frame["trading_date"] = pd.to_datetime(frame.day).dt.date
    frame["code"], frame["raw_ref"] = code, raw
    frame["close"] = pd.to_numeric(frame.close)
    frame["source"] = "sina"
    _save(CHECK_ROOT, frame, ["code", "trading_date"])
    official = load_index_daily(code, start, end)
    merged = official.merge(frame[["trading_date", "close"]], on="trading_date", suffixes=("", "_sina"))
    merged["close_diff"] = merged.close - merged.close_sina
    return {"status": "SOLVED", "rows": len(merged), "comparison": merged}
