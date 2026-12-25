"""场外 QDII 基金海外指数 + 汇率动态估算引擎。

规则：
1. 仅对场外 QDII / 跨境基金生效，国内 A 股、债券、货币基金一律不估算。
2. 仅当对应海外市场已有**严格晚于官方最新净值日**的已收盘交易日时触发估算；
   一旦基金公司发布的新官方净值追平或超过海外收盘日，自动无缝切回官方真值。
3. 区间推算公式（人民币份额）：
   est_nav(d) = official_nav(d0) * (IndexBasket(d) / IndexBasket(d_base)) * (FX(d) / FX(d_base))
   其中美元/外币计价份额不重复乘汇率。
4. 若官方净值滞后多于 1 个海外交易日（如海外连开 2 天而官方停在更早日期）：
   - 估算现价与市值按累积到最新海外收盘日 d_m 的 est_nav(d_m) 计算；
   - 单日估算盈亏基准 prev_nav 取前一个海外收盘日 d_{m-1} 的 est_nav(d_{m-1})，
     确保单日涨跌只反映最近 1 个海外交易日，不把多日累计涨跌误算进当日盈亏。
5. 行情源：优先直连腾讯公开日线接口（us.NDX / us.INX / hkHSI / hkHSTECH 及 whUSDCNY / whHKDCNY / whEURCNY / whCNYJPY），
   内存短缓存 5 分钟；不可达时才回退本地 global_bars 历史，仍缺数据时诚实返回 None（回退官方净值）。
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

from invest.modules.data.feed_guard import (
    GLOBAL_FEED_GUARD,
    classify_us_quote_freshness,
    fetch_bytes_with_guard,
)
from invest.platform.runtime.paths import STD_ROOT

logger = logging.getLogger(__name__)

_UA = {"User-Agent": "Mozilla/5.0"}
_CACHE_TTL_SECONDS = 300.0
_CACHE_LOCK = threading.Lock()
_SERIES_CACHE: dict[str, tuple[float, dict[date, float]]] = {}

_GLOBAL_MACRO_PARQUET = STD_ROOT / "global_bars" / "global_macro_futures_fx_daily.parquet"
_PARQUET_MAP = {
    "us.NDX": "^NDX",
    "us.INX": "^GSPC",
    "hkHSI": "^HSI",
    "jpN225": "^N225",
    "deGDAXI": "^GDAXI",
    "whUSDCNY": "CNY=X",
    "whEURCNY": None,
    "whHKDCNY": None,
    "whCNYJPY": None,
}

_Q4 = Decimal("0.0001")


@dataclass(frozen=True)
class QdiiProxySpec:
    components: tuple[tuple[str, float], ...]
    fx_symbol: str       # "" 表示美元/原币份额或无需换汇
    fx_invert: bool      # True 表示外汇报价为“1人民币兑多少外币”（如 CNYJPY），换算外币资产需取倒数
    short_label: str     # 如 "纳指100+汇率"
    detail_label: str    # 如 "纳指100 + 美元汇率"


@dataclass(frozen=True)
class QdiiEstimate:
    est_nav: Decimal
    est_date: date
    prev_nav: Decimal
    prev_date: date
    official_nav: Decimal
    official_nav_date: date
    short_tag: str
    basis_text: str
    index_return_1d: float
    fx_return_1d: float
    lag_days: int


# 常见场外 QDII 代码精确映射（优先于名称关键词匹配）
_CODE_OVERRIDES: dict[str, QdiiProxySpec] = {
    # 纳指100 / 纳指科技联接
    "017091": QdiiProxySpec((("us.NDX", 1.0),), "whUSDCNY", False, "纳指100+汇率", "纳斯达克100 + 美元汇率"),
    "000834": QdiiProxySpec((("us.NDX", 1.0),), "whUSDCNY", False, "纳指100+汇率", "纳斯达克100 + 美元汇率"),
    "008971": QdiiProxySpec((("us.NDX", 1.0),), "whUSDCNY", False, "纳指100+汇率", "纳斯达克100 + 美元汇率"),
    "270042": QdiiProxySpec((("us.NDX", 1.0),), "whUSDCNY", False, "纳指100+汇率", "纳斯达克100 + 美元汇率"),
    "016532": QdiiProxySpec((("us.NDX", 1.0),), "whUSDCNY", False, "纳指100+汇率", "纳斯达克100 + 美元汇率"),
    "016533": QdiiProxySpec((("us.NDX", 1.0),), "whUSDCNY", False, "纳指100+汇率", "纳斯达克100 + 美元汇率"),
    # 标普500
    "050025": QdiiProxySpec((("us.INX", 1.0),), "whUSDCNY", False, "标普500+汇率", "标普500 + 美元汇率"),
    "017641": QdiiProxySpec((("us.INX", 1.0),), "whUSDCNY", False, "标普500+汇率", "标普500 + 美元汇率"),
    "019305": QdiiProxySpec((("us.INX", 1.0),), "whUSDCNY", False, "标普500+汇率", "标普500 + 美元汇率"),
    # 全球科技主动 QDII（偏科技纳指为主 + 标普为辅）
    "006373": QdiiProxySpec((("us.NDX", 0.7), ("us.INX", 0.3)), "whUSDCNY", False, "美股科技+汇率", "70%纳指100 + 30%标普500 + 美元汇率"),
    "021842": QdiiProxySpec((("us.NDX", 0.7), ("us.INX", 0.3)), "whUSDCNY", False, "美股科技+汇率", "70%纳指100 + 30%标普500 + 美元汇率"),
    "024239": QdiiProxySpec((("us.NDX", 0.7), ("us.INX", 0.3)), "whUSDCNY", False, "美股科技+汇率", "70%纳指100 + 30%标普500 + 美元汇率"),
    # 全球精选主动 QDII（美股核心成长：标普500 + 纳指100 各半）
    "486002": QdiiProxySpec((("us.INX", 0.5), ("us.NDX", 0.5)), "whUSDCNY", False, "美股+汇率", "50%标普500 + 50%纳指100 + 美元汇率"),
    "021277": QdiiProxySpec((("us.INX", 0.5), ("us.NDX", 0.5)), "whUSDCNY", False, "美股+汇率", "50%标普500 + 50%纳指100 + 美元汇率"),
    # 港股 / 恒生科技
    "000071": QdiiProxySpec((("hkHSI", 1.0),), "whHKDCNY", False, "恒生+汇率", "恒生指数 + 港元汇率"),
    "012348": QdiiProxySpec((("hkHSTECH", 1.0),), "whHKDCNY", False, "恒生科技+汇率", "恒生科技 + 港元汇率"),
    "012349": QdiiProxySpec((("hkHSTECH", 1.0),), "whHKDCNY", False, "恒生科技+汇率", "恒生科技 + 港元汇率"),
    # 日经 / 德国
    "020712": QdiiProxySpec((("jpN225", 1.0),), "whCNYJPY", True, "日经225+汇率", "日经225 + 日元汇率"),
    "000614": QdiiProxySpec((("deGDAXI", 1.0),), "whEURCNY", False, "德国DAX+汇率", "德国DAX + 欧元汇率"),
}


def classify_qdii_proxy(code: str, name: str) -> QdiiProxySpec | None:
    """识别场外 QDII 基金并返回其对应的海外指数+汇率代理规则；非 QDII 基金返回 None。"""
    clean_code = str(code or "").strip().zfill(6) if str(code or "").strip().isdigit() else str(code or "").strip()
    title = str(name or "").strip()
    upper = title.upper()

    is_usd_share = ("美元" in title) and ("人民币" not in title)

    if clean_code in _CODE_OVERRIDES:
        spec = _CODE_OVERRIDES[clean_code]
        if is_usd_share and spec.fx_symbol == "whUSDCNY":
            return QdiiProxySpec(
                spec.components,
                "",
                False,
                spec.short_label.replace("+汇率", ""),
                spec.detail_label.replace(" + 美元汇率", "（美元份额）"),
            )
        return spec

    # 严格限定为 QDII / 明确海外市场基金，避免误伤国内 A 股或固收基金
    has_qdii = "QDII" in upper
    overseas_hits = any(k in title for k in ("纳斯达克", "纳指", "标普500", "标普 500", "日经225", "德国DAX", "海外中国互联", "美国50"))
    if not (has_qdii or overseas_hits):
        return None
    # 债基/货币类 QDII 不用股指估算
    if any(k in title for k in ("债", "货币", "美元债", "高收益债", "短债")):
        return None

    fx_usd = "" if is_usd_share else "whUSDCNY"
    fx_suffix = "" if is_usd_share else "+汇率"
    fx_detail = "（美元份额）" if is_usd_share else " + 美元汇率"

    if any(k in title for k in ("恒生科技", "中国互联", "中概互联")):
        return QdiiProxySpec((("hkHSTECH", 1.0),), "whHKDCNY", False, "恒生科技+汇率", "恒生科技 + 港元汇率")
    if any(k in title for k in ("恒生", "港股")):
        return QdiiProxySpec((("hkHSI", 1.0),), "whHKDCNY", False, "恒生+汇率", "恒生指数 + 港元汇率")
    if any(k in title for k in ("日经", "日本")):
        return QdiiProxySpec((("jpN225", 1.0),), "whCNYJPY", True, "日经225+汇率", "日经225 + 日元汇率")
    if any(k in title for k in ("德国", "DAX", "欧洲")):
        return QdiiProxySpec((("deGDAXI", 1.0),), "whEURCNY", False, "德国DAX+汇率", "德国DAX + 欧元汇率")
    if any(k in title for k in ("纳斯达克", "纳指")):
        return QdiiProxySpec((("us.NDX", 1.0),), fx_usd, False, f"纳指100{fx_suffix}", f"纳斯达克100{fx_detail}")
    if "标普" in title:
        return QdiiProxySpec((("us.INX", 1.0),), fx_usd, False, f"标普500{fx_suffix}", f"标普500{fx_detail}")
    if any(k in title for k in ("科技", "AI", "人工智能", "芯片", "半导体", "信息")):
        return QdiiProxySpec((("us.NDX", 0.7), ("us.INX", 0.3)), fx_usd, False, f"美股科技{fx_suffix}", f"70%纳指100 + 30%标普500{fx_detail}")
    if any(k in title for k in ("全球", "美国", "美股", "海外", "欧美", "精选", "成长")):
        return QdiiProxySpec((("us.INX", 0.5), ("us.NDX", 0.5)), fx_usd, False, f"美股{fx_suffix}", f"50%标普500 + 50%纳指100{fx_detail}")
    return None


def _fetch_tencent_kline(symbol: str, days: int = 20) -> dict[date, float]:
    """从腾讯公开日线接口拉取最近 N 个交易日收盘价（us.NDX / us.INX / hkHSI / hkHSTECH / whUSDCNY 等）。"""
    if symbol.startswith("us"):
        url = f"https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get?param={symbol},day,,,{days},qfq"
    elif symbol.startswith("hk"):
        url = f"https://web.ifzq.gtimg.cn/appstock/app/hkfqkline/get?param={symbol},day,,,{days},qfq"
    elif symbol.startswith("wh"):
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,,,{days},qfq"
    else:
        return {}

    raw, _, _ = fetch_bytes_with_guard(
        "tencent_kline",
        url,
        headers=_UA,
        timeout=6.0,
        max_retries=1,
    )
    payload = json.loads(raw.decode("utf-8"))
    node = (payload.get("data") or {}).get(symbol) or {}
    rows = node.get("day") or node.get("qfqday") or []
    series: dict[date, float] = {}
    for row in rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        try:
            d = date.fromisoformat(str(row[0])[:10])
            close = float(row[2])
            if close > 0:
                series[d] = close
        except (ValueError, TypeError):
            continue
    return series


def _load_local_parquet_series(symbol: str) -> dict[date, float]:
    """仅当在线接口不支持（如日经/DAX）或临时不可达时，回退本地 global_macro_futures_fx_daily.parquet。"""
    pq_sym = _PARQUET_MAP.get(symbol)
    if not pq_sym or not _GLOBAL_MACRO_PARQUET.is_file():
        return {}
    try:
        df = pd.read_parquet(_GLOBAL_MACRO_PARQUET, columns=["symbol", "trading_date", "close"])
        sub = df[df["symbol"] == pq_sym].sort_values("trading_date").tail(30)
        series: dict[date, float] = {}
        for r in sub.itertuples(index=False):
            if r.close is None or pd.isna(r.close) or float(r.close) <= 0:
                continue
            series[pd.Timestamp(r.trading_date).date()] = float(r.close)
        return series
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("读取本地海外指数缓存失败(%s): %s", symbol, exc)
        return {}


def get_market_series(symbol: str, *, force_refresh: bool = False) -> dict[date, float]:
    """带 5 分钟 TTL 缓存的海外指数/汇率日线获取。"""
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _SERIES_CACHE.get(symbol)
        if cached and not force_refresh and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return cached[1]

    series: dict[date, float] = {}
    if symbol.startswith(("us", "hk", "wh")):
        if GLOBAL_FEED_GUARD.symbol_cooldown_remaining("tencent_kline", symbol) <= 0.0:
            try:
                series = _fetch_tencent_kline(symbol, days=20)
                if series:
                    GLOBAL_FEED_GUARD.clear_symbol_failure("tencent_kline", symbol)
            except Exception as exc:
                GLOBAL_FEED_GUARD.record_symbol_failure("tencent_kline", symbol)
                logger.warning("拉取腾讯海外行情失败(%s): %s", symbol, exc)
    if not series:
        series = _load_local_parquet_series(symbol)

    if series:
        with _CACHE_LOCK:
            _SERIES_CACHE[symbol] = (now, series)
    return series


def fetch_market_snapshot(symbols: set[str], *, force_refresh: bool = False) -> dict[str, dict[date, float]]:
    """并发拉取所需的一组海外指数与汇率日线序列。"""
    targets = sorted(s for s in symbols if s)
    if not targets:
        return {}
    if len(targets) == 1:
        sym = targets[0]
        return {sym: get_market_series(sym, force_refresh=force_refresh)}
    out: dict[str, dict[date, float]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
        futs = {pool.submit(get_market_series, sym, force_refresh=force_refresh): sym for sym in targets}
        for fut, sym in futs.items():
            try:
                out[sym] = fut.result()
            except Exception as exc:
                logger.warning("并发拉取海外行情失败(%s): %s", sym, exc)
                out[sym] = {}
    return out


def _nearest_on_or_before(series: dict[date, float], target: date, max_lookback_days: int = 10) -> float | None:
    if target in series:
        return series[target]
    candidates = [d for d in series if d <= target and (target - d).days <= max_lookback_days]
    if not candidates:
        return None
    return series[max(candidates)]


def estimate_qdii_nav(
    code: str,
    name: str,
    official_nav: Decimal | float | None,
    official_nav_date: date | None,
    *,
    market_data: dict[str, dict[date, float]] | None = None,
) -> QdiiEstimate | None:
    """推算单只场外 QDII 基金基于最新已收盘海外指数与汇率的估算净值。

    若非 QDII 基金、官方净值已追平最新海外收盘日、或海外行情缺失，均返回 None。
    """
    if official_nav is None or official_nav_date is None:
        return None
    nav_dec = official_nav if isinstance(official_nav, Decimal) else Decimal(str(official_nav))
    if not nav_dec.is_finite() or nav_dec <= 0:
        return None

    spec = classify_qdii_proxy(code, name)
    if spec is None:
        return None

    needed = {sym for sym, _ in spec.components}
    if spec.fx_symbol:
        needed.add(spec.fx_symbol)
    data = market_data if market_data is not None else fetch_market_snapshot(needed)

    comp_series = [data.get(sym) or {} for sym, _ in spec.components]
    if any(not s for s in comp_series):
        return None

    # 所有组成指数的共同交易日
    common_dates = set(comp_series[0].keys())
    for s in comp_series[1:]:
        common_dates &= set(s.keys())
    if not common_dates:
        return None

    base_candidates = [d for d in common_dates if d <= official_nav_date]
    newer_dates = sorted(d for d in common_dates if d > official_nav_date)
    if not base_candidates or not newer_dates:
        # 官方净值已追平（或晚于）最新海外交易日，自动切回官方真值
        return None

    base_date = max(base_candidates)
    if (official_nav_date - base_date).days > 10:
        return None

    fx_series = data.get(spec.fx_symbol) or {} if spec.fx_symbol else {}
    fx_base: float | None = None
    if spec.fx_symbol:
        fx_base = _nearest_on_or_before(fx_series, official_nav_date)
        if not fx_base or fx_base <= 0:
            return None

    def _factor_on(target_date: date) -> tuple[float, float] | None:
        idx_factor = 0.0
        for (sym, weight), s in zip(spec.components, comp_series):
            v0 = s.get(base_date)
            v1 = s.get(target_date)
            if not v0 or not v1 or v0 <= 0 or v1 <= 0:
                return None
            idx_factor += weight * (v1 / v0)
        fx_factor = 1.0
        if spec.fx_symbol and fx_base is not None:
            fx_cur = _nearest_on_or_before(fx_series, target_date)
            if not fx_cur or fx_cur <= 0:
                return None
            fx_factor = (fx_base / fx_cur) if spec.fx_invert else (fx_cur / fx_base)
        return idx_factor, fx_factor

    last_date = newer_dates[-1]
    last_factors = _factor_on(last_date)
    if last_factors is None:
        return None
    last_idx_f, last_fx_f = last_factors
    est_nav = (nav_dec * Decimal(str(last_idx_f * last_fx_f))).quantize(_Q4, rounding=ROUND_HALF_UP)

    if len(newer_dates) == 1:
        prev_date = official_nav_date
        prev_nav = nav_dec
        idx_ret_1d = last_idx_f - 1.0
        fx_ret_1d = last_fx_f - 1.0
    else:
        prev_date = newer_dates[-2]
        prev_factors = _factor_on(prev_date)
        if prev_factors is None:
            return None
        prev_idx_f, prev_fx_f = prev_factors
        prev_nav = (nav_dec * Decimal(str(prev_idx_f * prev_fx_f))).quantize(_Q4, rounding=ROUND_HALF_UP)
        idx_ret_1d = (last_idx_f / prev_idx_f) - 1.0
        fx_ret_1d = (last_fx_f / prev_fx_f) - 1.0

    lag_days = len(newer_dates)
    mmdd_est = last_date.strftime("%m-%d")
    mmdd_off = official_nav_date.strftime("%m-%d")
    short_tag = f"估 {mmdd_est} · {spec.short_label}"
    lag_note = f"，含{lag_days}日累计" if lag_days > 1 else ""
    basis_text = f"按{spec.detail_label}估算（基准净值 {mmdd_off}{lag_note}）"
    return QdiiEstimate(
        est_nav=est_nav,
        est_date=last_date,
        prev_nav=prev_nav,
        prev_date=prev_date,
        official_nav=nav_dec,
        official_nav_date=official_nav_date,
        short_tag=short_tag,
        basis_text=basis_text,
        index_return_1d=round(idx_ret_1d, 6),
        fx_return_1d=round(fx_ret_1d, 6),
        lag_days=lag_days,
    )


def estimate_qdii_batch(
    items: list[tuple[str, str, Decimal | float | None, date | None]],
    *,
    force_refresh: bool = False,
) -> dict[tuple[str, date | None], QdiiEstimate]:
    """批量推算多只场外 QDII 基金，一次性并发拉取海外指数与汇率序列。"""
    needed: set[str] = set()
    specs: dict[str, QdiiProxySpec] = {}
    for code, name, nav, nav_date in items:
        if nav is None or nav_date is None:
            continue
        spec = classify_qdii_proxy(code, name)
        if spec is None:
            continue
        specs[code] = spec
        for sym, _ in spec.components:
            needed.add(sym)
        if spec.fx_symbol:
            needed.add(spec.fx_symbol)

    if not needed:
        return {}

    market_data = fetch_market_snapshot(needed, force_refresh=force_refresh)
    results: dict[tuple[str, date | None], QdiiEstimate] = {}
    for code, name, nav, nav_date in items:
        key = (code, nav_date)
        if key in results or code not in specs:
            continue
        est = estimate_qdii_nav(code, name, nav, nav_date, market_data=market_data)
        if est is not None:
            results[key] = est
    return results
