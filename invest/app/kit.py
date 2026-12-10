"""页面模块共用的工具：渲染、缓存、后台作业、按代码找证券、复权日线。"""
from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from invest.modules.data.bars import (
    DAILY_COLUMNS, DAILY_ROOT, LISTED_FUND_DAILY, _partition_paths, load_daily, load_listed_fund_daily,
)
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.data.securities import STD_SECURITIES_PATH, _load_std
from invest.modules.screening.features import ACTION_SOURCE_PRIORITY, ex_date_factors

BJ = timezone(timedelta(hours=8))


def page(request, template, account=None, **context):
    """和老页面同一个外框（导航、账户切换）；section 默认取模板名。"""
    from invest.app.server import _page
    return _page(request, template, account or None, **context)


STOCK_PANELS: list[dict] = []  # 个股详情页底部页签插件：dict(key, title, order)


def page_url(path: str, **params) -> str:
    from invest.app.server import _url
    return _url(path, **params)


def fragment(request, template: str, **context):
    """渲染局部 HTML 片段（供页签懒加载等使用）。"""
    from invest.app.server import templates
    return templates.TemplateResponse(request, template, context)


def today() -> date:
    from invest.app.server import _today
    return _today()


def clean_json(obj):
    """递归将非有限浮点转换为 JSON 空值。"""
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: clean_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(value) for value in obj]
    return obj


# ---------------------------------------------------------------- 缓存与后台作业
_CACHE: dict = {}
_SIG_CACHE: dict = {}
_SIG_LOCKS: dict = {}
_BUILD_CACHE = ContextVar("build_cache", default=None)


@contextmanager
def fresh_cache_scope():
    """外层已有文件签名缓存时，避免重建时命中旧的 TTL 结果。"""
    token = _BUILD_CACHE.set({})
    try:
        yield
    finally:
        _BUILD_CACHE.reset(token)


def file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def files_sig(paths) -> tuple:
    return tuple((path, file_sig(path)) for path in paths)


def db_sig(path: Path) -> tuple:
    return file_sig(path), file_sig(path.with_name(path.name + "-wal"))


def sqlite_conn(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA cache_size=-32000")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def cached(key, seconds: float, fn):
    """同一个 key 在 seconds 秒内只算一次。"""
    local = _BUILD_CACHE.get()
    if local is not None:
        if key not in local:
            local[key] = fn()
        return local[key]
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < seconds:
        return hit[1]
    value = fn()
    _CACHE[key] = (time.time(), value)
    return value


def cached_sig(slot, sig, fn):
    """单槽事件失效缓存：底层数据签名 sig 不变直接命中，签名一变立即重算并覆盖旧值（不积压旧键）。"""
    hit = _SIG_CACHE.get(slot)
    if hit is not None and hit[0] == sig:
        return hit[1]
    lock = _SIG_LOCKS.get(slot)
    if lock is None:
        lock = _SIG_LOCKS.setdefault(slot, threading.RLock())
    with lock:
        hit = _SIG_CACHE.get(slot)
        if hit is not None and hit[0] == sig:
            return hit[1]
        value = fn()
        _SIG_CACHE[slot] = (sig, value)
        return value


JOBS: dict[str, dict] = {}


def background(key: str, fn, *args, **kwargs) -> dict:
    """在后台线程跑 fn；同一个 key 正在跑就不重复开。页面用返回的状态显示进度。"""
    job = JOBS.get(key)
    if job and job["state"] == "running":
        return job
    job = {"state": "running", "started": datetime.now(BJ), "result": None, "error": None}
    JOBS[key] = job

    def run():
        try:
            job["result"] = fn(*args, **kwargs)
            job["state"] = "done"
        except Exception as exc:  # 页面上要看到原文错误
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["state"] = "error"
        job["finished"] = datetime.now(BJ)

    threading.Thread(target=run, daemon=True).start()
    return job


# ---------------------------------------------------------------- 证券
def securities() -> pd.DataFrame:
    """当前生效的证券主数据（每个证券身份一行）。"""
    def build():
        std = _load_std()
        current = std[std["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
        return current[["security_id", "exchange", "code", "name", "board", "instrument_type",
                        "list_date", "delist_date", "risk_status"]].reset_index(drop=True)
    return cached_sig("securities", file_sig(STD_SECURITIES_PATH), build)


_KIND_ALIASES: dict[str, tuple[str, ...]] = {
    "fund": ("OTC_FUND",),
    "otc": ("OTC_FUND",),
    "otc_fund": ("OTC_FUND",),
    "gold": ("GOLD_ACCUM",),
    "gold_accum": ("GOLD_ACCUM",),
    "etf": ("ETF", "LOF", "REIT"),
    "stock": ("STOCK", "ETF", "LOF", "REIT"),
    "a_stock": ("STOCK",),
}


def find_security(text: str, instrument_type: str | None = None) -> dict | None:
    """按代码（600036 / sh600036）或名称找证券；可按 instrument_type/kind 消除股票与场外基金重号。"""
    text = text.strip().lower().removeprefix("sh").removeprefix("sz").removeprefix("bj")
    table = securities()
    want = (instrument_type or "").strip().lower()
    allowed: tuple[str, ...] | None = None
    if want:
        allowed = _KIND_ALIASES.get(want, (want.upper(),))
        sub = table[table["instrument_type"].isin(allowed)]
        if not sub.empty:
            table = sub
    hit = table[table["code"].str.lower() == text]
    if not allowed:
        listed_funds = hit[hit["instrument_type"].isin(LISTED_FUND_DAILY)]
        if not listed_funds.empty:
            hit = listed_funds
    if hit.empty:
        hit = table[table["name"].str.lower() == text]
    if hit.empty:
        hit = table[table["name"].str.lower().str.contains(text, regex=False)]
    return None if hit.empty else hit.iloc[0].to_dict()


def search_securities(text: str, limit: int = 12) -> list[dict]:
    text = text.strip().lower()
    table = securities()
    hit = table[table["code"].str.lower().str.startswith(text)
                | table["name"].str.lower().str.contains(text, regex=False)]
    hit = (hit.assign(_listed_fund=hit["instrument_type"].isin(LISTED_FUND_DAILY),
                      _exact=hit["code"].str.lower() == text)
           .sort_values(["_exact", "_listed_fund"], ascending=False, kind="stable")
           .drop_duplicates(["code", "instrument_type"]))
    rows = hit.head(limit)[["code", "name", "instrument_type"]].to_dict("records")
    if len(rows) < limit and len(text) >= 2:
        # 场内没有的再到全市场场外基金名录里找（支付宝、银行买的基金）
        funds = _fund_catalog()
        key = "".join(text.split())
        found = funds[funds["code"].str.startswith(key) | funds["key"].str.contains(key, regex=False)]
        found = found.assign(rank=(found["key"] != key) * 2 + ~found["key"].str.startswith(key),
                             size=found["key"].str.len()).sort_values(["rank", "size", "code"])
        seen = {(row["code"], row["instrument_type"]) for row in rows}
        rows += [{"code": code, "name": name, "instrument_type": "OTC_FUND"}
                 for code, name in found[["code", "name"]].head(limit).itertuples(index=False)
                 if (code, "OTC_FUND") not in seen][:limit - len(rows)]
    return rows


def _fund_catalog() -> pd.DataFrame:
    from invest.modules.data.multi_asset_nav import FUND_CATALOG, refresh_all_fund_catalog

    def build():
        frame = refresh_all_fund_catalog()[["code", "name"]].copy()
        frame["key"] = frame["name"].str.casefold().str.replace(r"\s+", "", regex=True)
        return frame
    return cached_sig("fund-catalog", file_sig(FUND_CATALOG), build)


def security_by_id(security_id: str) -> dict:
    table = securities()
    return table[table["security_id"] == security_id].iloc[0].to_dict()


# ---------------------------------------------------------------- 复权日线
def actions_of(security_id: str) -> pd.DataFrame:
    """一只证券的公司行动：同一除权日同类行动只留优先级最高的来源（与选股模块同一口径）。"""
    frame = load_corporate_actions(security_id)
    frame = frame[frame["ex_date"].notna()].copy()
    priority = {source: rank for rank, source in enumerate(ACTION_SOURCE_PRIORITY)}
    frame["_priority"] = frame["source"].map(priority).fillna(len(priority))
    frame = frame.sort_values(["ex_date", "action_type", "_priority"])
    return frame.drop_duplicates(["ex_date", "action_type"], keep="first").reset_index(drop=True)


def daily_partitions(start: date, end: date) -> list[Path]:
    return _partition_paths(DAILY_ROOT, start, end)


def batch_daily(files, ids, columns, start=None, end=None) -> pd.DataFrame:
    """每个年份分区只读一次，向 Parquet 下推证券和日期条件。"""
    filters = [("security_id", "in", list(ids))]
    if start is not None:
        filters.append(("trading_date", ">=", start))
    if end is not None:
        filters.append(("trading_date", "<=", end))
    if not files or not ids:
        return pd.DataFrame(columns=columns)
    return pd.concat(
        [pd.read_parquet(path, columns=columns, filters=filters) for path in files],
        ignore_index=True,
    )


_PREFETCHED_BARS = ContextVar("prefetched_daily_bars", default=None)


@contextmanager
def prefetch_daily(ids, start: date, end: date):
    files = daily_partitions(start, end)
    ids = tuple(sorted(set(ids)))
    sig = (ids, start, end, files_sig(files))

    def build():
        frame = batch_daily(files, ids, DAILY_COLUMNS, start, end)
        return {
            sid: part.sort_values("trading_date").reset_index(drop=True)
            for sid, part in frame.groupby("security_id", sort=False)
        }

    parts = cached_sig("batch-etf-daily", sig, build)
    token = _PREFETCHED_BARS.set((set(ids), start, end, parts))
    try:
        yield
    finally:
        _PREFETCHED_BARS.reset(token)


def _daily_source(security_id: str, start: date, end: date) -> pd.DataFrame:
    batch = _PREFETCHED_BARS.get()
    if batch is None:
        return load_daily(security_id, start, end)
    ids, first, last, parts = batch
    if security_id not in ids or not (first <= start <= end <= last):
        return load_daily(security_id, start, end)
    frame = parts.get(security_id)
    if frame is None:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    return frame[frame["trading_date"].between(start, end)].reset_index(drop=True)


def daily_bars(security_id: str, start: date | None = None, end: date | None = None,
               adjust: str = "qfq") -> pd.DataFrame:
    """日线：adjust = qfq（前复权，最新价不变）/ hfq（后复权，首日价不变）/ none（除权真实价）。

    复权因子由交易所口径的除权参考价逐日累乘（screening.features.ex_date_factors），
    返回列：trading_date, open, high, low, close, volume, amount, factor。
    """
    end = end or today()
    start = start or date(1990, 1, 1)
    info = securities().set_index("security_id")
    security = info.loc[security_id].to_dict() | {"security_id": security_id} if security_id in info.index else {}
    kind = security.get("instrument_type")
    if kind in OFF_EXCHANGE:
        return _off_exchange_bars(security, start, end, adjust)
    if kind in LISTED_FUND_DAILY:
        bars = load_listed_fund_daily(security, start, end)
    else:
        bars = _daily_source(security_id, start, end)
    bars = bars[["trading_date", "open", "high", "low", "close", "volume", "amount"]].copy()
    for column in ("open", "high", "low", "close", "volume", "amount"):
        bars[column] = bars[column].astype(float)
    if adjust == "none" or kind in LISTED_FUND_DAILY:
        bars["factor"] = 1.0
    else:
        closes = bars["close"].to_numpy()
        steps = np.ones(len(bars))
        for item in ex_date_factors(list(bars["trading_date"]), closes, actions_of(security_id)):
            steps[item["position"]] *= item["price_k"]
        factor = np.cumprod(steps)        # ??????? 1
        if adjust == "qfq" and len(factor):
            factor = factor / factor[-1]
        bars["factor"] = factor
        for column in ("open", "high", "low", "close"):
            bars[column] = bars[column] * factor
    return bars.reset_index(drop=True)


OFF_EXCHANGE = ("OTC_FUND", "GOLD_ACCUM")


def _off_exchange_bars(security: dict, start: date, end: date, adjust: str) -> pd.DataFrame:
    """场外基金按单位净值、积存金按 Au99.99 克价，做成开高低收同价、无成交量的日线，K 线图和表头照常用。
    复权：基金分红按累计复权净值换算，qfq 最新价不变、hfq 首日价不变。"""
    from invest.modules.data import load_asset_price_series
    raw, adjusted = load_asset_price_series(security, start, end)
    if adjust == "none" or raw.empty:
        price = raw
    else:
        anchor = -1 if adjust == "qfq" else 0
        price = adjusted * (raw.iloc[anchor] / adjusted.iloc[anchor])
    bars = pd.DataFrame({"trading_date": list(price.index), "close": price.to_numpy(dtype=float)})
    for column in ("open", "high", "low"):
        bars[column] = bars["close"]
    bars["volume"] = 0.0
    bars["amount"] = 0.0
    bars["factor"] = (price / raw.reindex(price.index)).to_numpy(dtype=float) if not raw.empty else []
    return bars[["trading_date", "open", "high", "low", "close", "volume", "amount", "factor"]]


def resample(bars: pd.DataFrame, period: str) -> pd.DataFrame:
    """日线聚合成周线（W）或月线（M）：开取首、收取末、高低取极值、量额求和；日期用该周期最后一个交易日。"""
    if period == "D":
        return bars
    frame = bars.copy()
    stamp = pd.to_datetime(frame["trading_date"])
    frame["_key"] = stamp.dt.to_period("W-FRI" if period == "W" else "M")
    grouped = frame.groupby("_key", sort=True)
    return pd.DataFrame({
        "trading_date": grouped["trading_date"].last(), "open": grouped["open"].first(),
        "high": grouped["high"].max(), "low": grouped["low"].min(), "close": grouped["close"].last(),
        "volume": grouped["volume"].sum(), "amount": grouped["amount"].sum(),
    }).reset_index(drop=True)
