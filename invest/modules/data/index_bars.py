"""VAL-3：发布机构官方指数日线；官方源缺行时自动切新浪 / 腾讯 / 东财兜底；新浪另取二十个交易日作对照。

“零新增”只有在目标交易日本来就已落盘时才是成功；目标日仍缺行就抛 `IndexBarsGap`，写明代码与缺口日期。
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import akshare as ak
import pandas as pd

from invest.modules.data.collect.config import CollectConfig
from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import STD_ROOT
from .rates import _get, _load, _save

ROOT = STD_ROOT / "index_daily"
CHECK_ROOT = STD_ROOT / "index_daily_check"
CONFIG = CollectConfig()
COLUMNS = ["trading_date", "code", "open", "high", "low", "close", "volume", "amount",
           "pe_ttm", "volume_unit", "amount_unit", "source", "available_at", "raw_ref"]
CATCH_UP_LOOKBACK_DAYS = 400
# 各核心指数真实发布/基日之后首个有行情的交易日，避免区间内漏掉的周一被误当成“成立前豁免”。
INDEX_INCEPTION_DATES: dict[str, date] = {
    "000300": date(2005, 1, 4),
    "000905": date(2005, 1, 4),
    "000852": date(2005, 1, 4),
    "000016": date(2004, 1, 2),
    "000688": date(2020, 1, 2),
    "399006": date(2010, 5, 31),
    "000922": date(2008, 1, 2),
    "000015": date(2005, 1, 4),
}


class IndexBarsGap(RuntimeError):
    """官方源和全部兜底源取完之后，目标交易日仍缺行。"""

    def __init__(self, gaps: dict, counts: dict, errors: dict):
        self.gaps, self.counts, self.errors = gaps, counts, errors
        detail = "；".join(f"{code} 缺 {len(days)} 个交易日（{days[0]}…{days[-1]}）" for code, days in gaps.items())
        reasons = "；".join(f"{code}: {' | '.join(items)}" for code, items in errors.items() if items)
        super().__init__(f"指数日线仍有缺口：{detail}；各源原文：{reasons or '无异常，源端无该日行'}；已新增 {counts}")


def _symbol(code: str) -> str:
    return ("sz" if code.startswith("399") else "sh") + code


def _sina(code, first, last):
    return ak.index_zh_daily_sina(symbol=_symbol(code)), {"symbol": _symbol(code)}


def _tencent(code, first, last):
    params = {"symbol": _symbol(code), "start_date": first.strftime("%Y%m%d"), "end_date": last.strftime("%Y%m%d")}
    return ak.index_zh_daily_tx(**params), params


def _eastmoney(code, first, last):
    params = {"symbol": _symbol(code), "start_date": first.strftime("%Y%m%d"), "end_date": last.strftime("%Y%m%d")}
    return ak.index_zh_daily_em(**params), params


# 东财最后兜底：本机 IP 常被 push2 临时限流，前两个源能补齐就不碰它。
FALLBACKS = (("sina", "index_zh_daily_sina", _sina),
             ("tencent", "index_zh_daily_tx", _tencent),
             ("eastmoney", "index_zh_daily_em", _eastmoney))


def _valid_close(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    close = pd.to_numeric(frame["close"], errors="coerce")
    return frame[close.notna() & (close > 0)]


def _missing_days(code, first: date, last: date) -> list[date]:
    existing = _valid_close(load_index_daily(code, first, last))
    days = set(trading_days_between("SSE", first, last))
    return sorted(days - set(existing.trading_date))


def _catch_up_start(code, start: date, end: date) -> date:
    """从本地最后一个有效收盘日的次日补起，不只补目标日。"""
    local = _valid_close(load_index_daily(code, end - timedelta(days=CATCH_UP_LOOKBACK_DAYS), end))
    return start if local.empty else min(start, local.trading_date.max() + timedelta(days=1))


def _index_floor_date(code: str, end: date) -> date | None:
    """取真实指数成立日（优先已知基准成立日，其次本地全历史最早有效日，绝不用单次请求区间最小值）。"""
    if code in INDEX_INCEPTION_DATES:
        return INDEX_INCEPTION_DATES[code]
    hist = _valid_close(load_index_daily(code, date(1990, 1, 1), end))
    return None if hist.empty else hist.trading_date.min()


def _sessions_only(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    dates = table["trading_date"]
    sessions = trading_days_between("SSE", dates.min(), dates.max())
    return table.loc[dates.isin(sessions)].copy()


def _store(table: pd.DataFrame, code: str, source: str, raw: str) -> int:
    table = table.copy()
    table["trading_date"] = pd.to_datetime(table["trading_date"]).dt.date
    table = _sessions_only(table)
    if table.empty:
        return 0
    table["code"], table["source"], table["raw_ref"] = code, source, raw
    table["available_at"] = table.trading_date.map(lambda d: session_close_utc("SSE", d))
    # 官方响应没有量额单位声明；保持原始数值并明确待确认，不暗猜换算。
    table["volume_unit"] = "SOURCE_UNIT_PENDING"
    table["amount_unit"] = "SOURCE_UNIT_PENDING"
    for field in ("open", "high", "low", "close", "volume", "amount", "pe_ttm"):
        if field not in table:
            table[field] = None
        table[field] = pd.to_numeric(table[field], errors="coerce")
    table = table[table["close"].notna() & (table["close"] > 0)]
    if table.empty:
        return 0
    frame = table[COLUMNS]
    _save(ROOT, frame, ["code", "trading_date"])
    return len(frame)


def _fetch_official(code, first: date, last: date, interval_seconds) -> int:
    if CONFIG.index_providers[code] == "cnindex":
        response, raw = _get("cnindex", "index_daily",
            "https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat",
            {"indexCode": code, "startDate": first.isoformat(),
             "endDate": last.isoformat(), "frequency": "day"}, interval_seconds)
        payload = response.json()["data"]
        table = pd.DataFrame(payload["data"], columns=payload["item"]).rename(columns={"timestamp": "trading_date"})
        table["pe_ttm"] = None
        source = "cnindex"
    else:
        response, raw = _get("csindex", "index_daily",
            "https://www.csindex.com.cn/csindex-home/perf/index-perf",
            {"indexCode": code, "startDate": first.strftime("%Y%m%d"),
             "endDate": (last + timedelta(days=1)).strftime("%Y%m%d")}, interval_seconds)
        table = pd.DataFrame(response.json()["data"])
        source = "csindex"
        if not table.empty:
            table = table.rename(columns={"tradeDate": "trading_date", "peg": "pe_ttm",
                                          "tradingVol": "volume", "tradingValue": "amount"})
            dates = pd.to_datetime(table["trading_date"], format="%Y%m%d").dt.date
            table = table.loc[dates.between(first, last)].copy()
            table["trading_date"] = dates.loc[table.index]
    return 0 if table.empty else _store(table, code, source, raw)


def _fetch_fallback(code, source, dataset, fetch, missing: list[date]) -> int:
    """兜底源只补本地缺的交易日，不覆盖官方源已有的行。"""
    table, params = fetch(code, missing[0], missing[-1])
    raw = write_sdk_frame(source, dataset, {"code": code, **params}, table)
    table = table.rename(columns={"date": "trading_date"})
    table["trading_date"] = pd.to_datetime(table["trading_date"]).dt.date
    table = table[table.trading_date.isin(set(missing))]
    return 0 if table.empty else _store(table, code, source, str(raw))


def ingest_index_bars(codes, start: date, end: date, interval_seconds=5.0, catch_up=True) -> dict:
    """逐只指数先查本地缺口；缺行才请求官方源，官方没给齐再逐个兜底源补。

    本地已齐则零新增算成功；取完所有源目标日仍缺行抛 `IndexBarsGap`（其余指数已照常落盘）。
    `catch_up` 为真时从本地最后有效日的次日补到 `end`，漏掉的中间交易日一并补齐。
    """
    counts, gaps, errors = {}, {}, {}
    for code in codes:
        first = _catch_up_start(code, start, end) if catch_up else start
        counts[code], errors[code] = 0, []
        missing = _missing_days(code, first, end)
        if not missing:
            continue
        try:
            counts[code] += _fetch_official(code, missing[0], missing[-1], interval_seconds)
        except Exception as error:  # 官方源失败原文留给缺口报告，随即切兜底源
            errors[code].append(f"官方源 {type(error).__name__}: {error}")
        missing = _missing_days(code, first, end)
        for source, dataset, fetch in FALLBACKS:
            if not missing:
                break
            try:
                counts[code] += _fetch_fallback(code, source, dataset, fetch, missing)
            except Exception as error:
                errors[code].append(f"{source} {type(error).__name__}: {error}")
            missing = _missing_days(code, first, end)
        # 仅豁免严格早于真实指数成立日之前的交易日；绝不把老指数漏掉的周一误当成立前豁免。
        floor = _index_floor_date(code, end)
        missing = [day for day in missing if floor is None or day >= floor]
        if missing:
            gaps[code] = [day.isoformat() for day in missing]
    if gaps:
        raise IndexBarsGap(gaps, counts, errors)
    return counts


def load_index_daily(code, start: date, end: date) -> pd.DataFrame:
    frame = _load(ROOT, start, end)
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    return _sessions_only(frame[frame.code == code]).sort_values("trading_date").reset_index(drop=True)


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
