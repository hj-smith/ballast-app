"""页面模块共用的工具：渲染、缓存、后台作业、按代码找证券、复权日线。"""
from __future__ import annotations

import threading
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from invest.modules.data.bars import load_daily
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.data.securities import _load_std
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


def cached(key, seconds: float, fn):
    """同一个 key 在 seconds 秒内只算一次。"""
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
    """当前有效的全部股票和 ETF（每只一行）：security_id, exchange, code, name, board, instrument_type, list_date。"""
    def build():
        std = _load_std()
        current = std[std["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
        return current[["security_id", "exchange", "code", "name", "board", "instrument_type",
                        "list_date", "delist_date", "risk_status"]].reset_index(drop=True)
    return cached("securities", 3600, build)


def find_security(text: str) -> dict | None:
    """按代码（600036 / sh600036）或名称找证券；名称先精确再包含。"""
    text = text.strip().lower().removeprefix("sh").removeprefix("sz").removeprefix("bj")
    table = securities()
    for hit in (table[table["code"] == text], table[table["name"] == text],
                table[table["name"].str.contains(text, regex=False)]):
        if not hit.empty:
            return hit.iloc[0].to_dict()
    return None


def search_securities(text: str, limit: int = 12) -> list[dict]:
    text = text.strip().lower()
    table = securities()
    hit = table[table["code"].str.startswith(text) | table["name"].str.contains(text, regex=False)]
    return hit.head(limit)[["code", "name", "instrument_type"]].to_dict("records")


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


def daily_bars(security_id: str, start: date | None = None, end: date | None = None,
               adjust: str = "qfq") -> pd.DataFrame:
    """日线：adjust = qfq（前复权，最新价不变）/ hfq（后复权，首日价不变）/ none（除权真实价）。

    复权因子由交易所口径的除权参考价逐日累乘（screening.features.ex_date_factors），
    返回列：trading_date, open, high, low, close, volume, amount, factor。
    """
    end = end or today()
    start = start or date(1990, 1, 1)
    bars = load_daily(security_id, start, end)
    bars = bars[["trading_date", "open", "high", "low", "close", "volume", "amount"]].copy()
    for column in ("open", "high", "low", "close", "volume", "amount"):
        bars[column] = bars[column].astype(float)
    if adjust == "none":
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
