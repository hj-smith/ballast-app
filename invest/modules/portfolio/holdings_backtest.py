"""按当前市值复原持仓权重，与已落盘的实证曲线同窗比较。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from invest.modules.allocation import fund_portfolios
from invest.modules.allocation.engine import DEFAULT_SCHEME
from invest.modules.backtest import multi_year, quant_stats
from invest.modules.data.bars import ADJ_FACTOR_ROOT, DAILY_ROOT, _partition_paths
from invest.modules.data.securities import resolve
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

_SLEEVES = ("STOCK", "GOLD", "US_EQ", "BOND", "CB", "CASH", "OTHER")
_OTC_ROOT = STD_ROOT / "otc_funds"
_GOLD_PATH = STD_ROOT / "other_assets" / "gold_au9999.parquet"
_RF = 0.02
_ERP_SCHEME = "erp_gravity_balanced"
_NN4_PATH = DATA_ROOT / "回测" / "round50_neural_nav.parquet"
_NN4_COLUMN = "1000000_2018_1_raw"


def _nn4_reference():
    if not _NN4_PATH.is_file():
        return None
    frame = pd.read_parquet(_NN4_PATH)
    if _NN4_COLUMN not in frame:
        return None
    curve = frame[_NN4_COLUMN]
    if (not isinstance(curve.index, pd.DatetimeIndex) or not curve.index.is_unique
            or not curve.index.is_monotonic_increasing or len(curve) != 2159
            or curve.index[0] != pd.Timestamp("2018-01-02") or curve.index[-1] != pd.Timestamp("2026-11-26")
            or not np.isfinite(curve).all() or (curve <= 0).any() or curve.iloc[0] != 1):
        return None
    return curve.index.strftime("%Y-%m-%d").tolist(), curve.tolist()


def _erp_reference() -> tuple[list[str], dict] | None:
    from invest.modules.research.erp_allocation import _load_erp_model_json

    evidence = _load_erp_model_json()
    if evidence is None:
        return None
    backtest = evidence["backtest_11y"]
    for strategy in backtest["strategies"]:
        if strategy["id"] == "erp_a2_2_core_tilt":
            return backtest["dates"], {**strategy, "group": "cross_asset"}
    return None


def available_target_schemes() -> set[str]:
    if not multi_year.CURVES_JSON_PATH.is_file():
        return set()
    data = multi_year.load_multi_year_data(rebuild_if_missing=False)
    schemes = {row["id"] for row in data["strategies"] if row["group"] in ("cross_asset", "long_20y")}
    if _nn4_reference() is not None:
        schemes.add("nn4_all")
    if _erp_reference() is not None:
        schemes.add(_ERP_SCHEME)
    from invest.modules.backtest import long_horizon
    lh = long_horizon.load_long_horizon_20y(rebuild_if_missing=False)
    if lh:
        for sid in (lh.get("strategies") or {}):
            if sid != "benchmark_hs300":
                schemes.add(sid)
    return schemes


def _sleeve(security: dict) -> str:
    explicit = security.get("sleeve") or security.get("asset_sleeve")
    if explicit in _SLEEVES:
        return explicit
    kind = security.get("instrument_type")
    if kind == "CASH":
        return "CASH"
    try:
        from invest.modules.data.multi_asset_nav import classify_asset_sleeve
    except ImportError:
        code = security["code"]
        name = security.get("name", "")
        if kind == "GOLD_ACCUM" or code in ("518880", "000216") or "黄金" in name:
            return "GOLD"
        if code in ("513100", "513500") or any(word in name for word in ("纳指", "纳斯达克", "标普", "美股")):
            return "US_EQ"
        if code in ("511010", "511260", "511220", "001512") or "债" in name:
            return "BOND"
        if code == "511880" or any(word in name for word in ("货币", "日利", "现金")):
            return "CASH"
        return "STOCK" if kind in ("STOCK", "ETF", "OTC_FUND") else "OTHER"
    return classify_asset_sleeve(security)


def _allocation_row_sleeve(row: dict) -> str:
    if row["is_stock_sleeve"] or row["group"] == "CN_EQ":
        return "STOCK"
    if row["group"] in ("GOLD", "BOND", "CB", "CASH"):
        return row["group"]
    sleeve = _sleeve({**row, "instrument_type": "ETF"})
    return "OTHER" if sleeve == "STOCK" else sleeve


def _allocation(scheme: str, capital: float) -> dict:
    from invest.modules.allocation.engine import SCHEMES, compute_live_allocation

    if scheme not in SCHEMES:
        raise ValueError(f"未知配置方案：{scheme}")
    return compute_live_allocation(scheme, capital=capital)


_SLEEVE_CACHE: dict[str, tuple[float, dict]] = {}


def _target_sleeves(scheme: str, strategy: dict, capital: float) -> dict:
    from invest.modules.simulation.portfolio_paper import _STATIC_CLASS_WEIGHTS

    if scheme in fund_portfolios.CATALOG:
        return fund_portfolios.sleeve_weights(fund_portfolios.target(scheme, strategy["end_date"], capital))
    if scheme in _STATIC_CLASS_WEIGHTS:
        static = _STATIC_CLASS_WEIGHTS[scheme]
        return {("STOCK" if key in ("CN_EQ", "CN_DIV") else key): value for key, value in static.items()}
    if strategy.get("group", "cross_asset") not in ("cross_asset", "long_20y"):
        return {"STOCK": 1.0}
    now = perf_counter()
    hit = _SLEEVE_CACHE.get(scheme)
    if hit and now - hit[0] < 600:
        return dict(hit[1])
    weights = dict.fromkeys(_SLEEVES, 0.0)
    for row in _allocation(scheme, capital)["rows"]:
        weights[_allocation_row_sleeve(row)] += row["weight"]
    weights["CASH"] += max(0.0, 1.0 - sum(weights.values()))
    _SLEEVE_CACHE[scheme] = (now, dict(weights))
    return weights


def compute_all_schemes_compare(
    dated: list[str],
    user_nav: list[float],
    bench_nav: list[float],
    user_metrics: dict,
    bench_metrics: dict,
    capital: float = 1000000,
) -> tuple[list[dict], dict[str, list[float | None]]]:
    """按本次持仓回测完全相同的起止日，一次性横向对比当前持仓 vs 全部 Ballast 方案 vs 沪深300，并返回对齐净值曲线。"""
    from invest.modules.allocation.engine import portfolio_schemes

    if len(dated) < 2:
        return [], {}
    use_long = dated[0] < "2015-07-01"
    from invest.modules.backtest import long_horizon
    lh = long_horizon.load_long_horizon_20y(rebuild_if_missing=False)
    data = multi_year.for_capital(multi_year.load_multi_year_data(rebuild_if_missing=False), capital)
    my_dates = data.get("dates") or []
    my_strats = {
        row["id"]: row
        for row in data.get("strategies") or []
        if row.get("group") in ("cross_asset", "long_20y")
    }
    lh_dates = (lh.get("dates") or []) if lh else []
    lh_strats = (lh.get("strategies") or {}) if lh else {}
    erp = None if (use_long and lh) else _erp_reference()
    bench_map = dict(zip(dated, bench_nav))
    cal_years = sorted({int(d[:4]) for d in dated})

    rows: list[dict] = [{
        "id": "__user__",
        "short": "我的当前持仓",
        "is_user": True,
        "cagr": user_metrics.get("cagr"),
        "total_return": user_metrics.get("total_return"),
        "max_dd": user_metrics.get("max_dd"),
        "sharpe": user_metrics.get("sharpe"),
        "volatility": user_metrics.get("volatility"),
        "win_years": user_metrics.get("win_years"),
    }]
    aligned_navs: dict[str, list[float | None]] = {}

    for sid, meta in portfolio_schemes().items():
        if sid == "nn4_all":
            ranked = _nn4_reference()
            if ranked is None:
                continue
            s_dates, s_nav = ranked
        elif sid == _ERP_SCHEME and not (use_long and lh):
            if not erp:
                continue
            s_dates, st = erp
            s_nav = st.get("nav") or []
        elif use_long and lh and sid in lh_strats and lh_dates:
            s_dates = lh_dates
            s_nav = lh_strats[sid].get("nav") or []
        elif sid in my_strats and my_dates:
            s_dates = my_dates
            s_nav = my_strats[sid].get("nav") or []
        elif sid in lh_strats and lh_dates:
            s_dates = lh_dates
            s_nav = lh_strats[sid].get("nav") or []
        else:
            continue
        if len(s_dates) != len(s_nav):
            continue
        s_map = dict(zip(s_dates, s_nav))
        paired = [
            (d, float(s_map[d]), float(bench_map[d]))
            for d in dated
            if d in s_map and s_map[d] is not None and np.isfinite(s_map[d]) and float(s_map[d]) > 0
        ]
        if len(paired) < 20 or (sid == "nn4_all" and len(paired) != len(dated)):
            continue
        first_v = paired[0][1]
        p_dates = [x[0] for x in paired]
        p_nav = [x[1] / first_v for x in paired]
        p_bench = [x[2] / paired[0][2] for x in paired]
        # 按 dated 全长对齐（前置缺值留 None，供前端任意自由划选时间区间实时重算）
        last_v: float | None = None
        curve_aligned: list[float | None] = []
        for d in dated:
            raw_v = s_map.get(d)
            if raw_v is not None and np.isfinite(raw_v) and float(raw_v) > 0:
                last_v = float(raw_v) / first_v
            curve_aligned.append(last_v if d <= p_dates[-1] else None)
        aligned_navs[sid] = curve_aligned
        m = multi_year.compute_interval_metrics(p_dates, p_nav, p_bench, rf=_RF)
        _, wy = multi_year.compute_yearly_returns(p_dates, p_nav, cal_years)
        base_short = meta.get("short") or meta.get("name") or sid
        short_lbl = f"{base_short}（{p_dates[0][:4]}年起）" if p_dates[0][:4] > dated[0][:4] else base_short
        if p_dates[-1] < dated[-1]:
            short_lbl += f"（至 {p_dates[-1]}）"
        rows.append({
            "id": sid,
            "short": short_lbl,
            "start_date": p_dates[0],
            "end_date": p_dates[-1],
            "is_user": False,
            "cagr": m.get("cagr"),
            "total_return": m.get("total_return"),
            "max_dd": m.get("max_dd"),
            "sharpe": m.get("sharpe"),
            "volatility": m.get("ann_vol"),
            "win_years": wy,
        })

    rows.append({
        "id": "__bench__",
        "short": "沪深300（基准）",
        "is_user": False,
        "is_bench": True,
        "cagr": bench_metrics.get("cagr"),
        "total_return": bench_metrics.get("total_return"),
        "max_dd": bench_metrics.get("max_dd"),
        "sharpe": bench_metrics.get("sharpe"),
        "volatility": bench_metrics.get("volatility"),
        "win_years": bench_metrics.get("win_years"),
    })
    rows.sort(key=lambda r: (r.get("sharpe") if r.get("sharpe") is not None else -99.0), reverse=True)
    return rows, aligned_navs


def _series(values, dates) -> pd.Series:
    series = pd.Series(np.asarray(values, dtype=float), index=pd.to_datetime(dates))
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series.where(np.isfinite(series) & (series > 0)).dropna()


def _read_market(root, sid: str, start: date, end: date, column: str) -> pd.DataFrame:
    filters = [("security_id", "==", sid)]
    parts = [
        pd.read_parquet(path, columns=["trading_date", column], filters=filters)
        for path in _partition_paths(root, start, end)
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["trading_date", column])


def _direct_price(security: dict, start: date, end: date) -> tuple[pd.Series, pd.Series, str]:
    kind, code = security["instrument_type"], security["code"]
    if kind == "OTC_FUND":
        path = _OTC_ROOT / "user_nav" / f"{code}.parquet"
        if path.is_file():
            frame = pd.read_parquet(path)
            raw = _series(frame["unit_nav"], frame["trading_date"])
            return raw, _series(frame["adj_nav"], frame["trading_date"]), "user_nav"
        path = _OTC_ROOT / "nav_history.parquet"
        if not path.is_file():
            empty = pd.Series(dtype=float)
            return empty, empty, "nav_history.parquet"
        frame = pd.read_parquet(path, filters=[("code", "==", code)]).sort_values("nav_date")
        raw = _series(frame["unit_nav"], frame["nav_date"])
        # 历史表的每日涨幅含分红调整，按日连乘以免将除息当作亏损。
        change = pd.Series(frame["daily_chg"].to_numpy(), index=pd.to_datetime(frame["nav_date"]))
        change = change[~change.index.duplicated(keep="last")].reindex(raw.index)
        change = change.where(np.isfinite(change) & (change > -1))
        adjusted = (1 + change.fillna(raw.pct_change()).fillna(0)).cumprod()
        return raw, adjusted, "nav_history.parquet"
    if kind == "GOLD_ACCUM":
        frame = pd.read_parquet(_GOLD_PATH)
        raw = _series(frame["close"], frame["trading_date"])
        return raw, raw, "gold_au9999.parquet"
    sid = security["security_id"]
    frame = _read_market(DAILY_ROOT, sid, start, end, "close")
    raw = _series(frame["close"], frame["trading_date"])
    if kind == "STOCK":
        return _adjust_stock(raw, sid, start, end)
    from invest.modules.data.etf_actions import build_etf_total_return_series

    adjusted = build_etf_total_return_series(code, frame)
    return raw, _series(adjusted["adj_close"], adjusted["trading_date"]), "daily_bars + ETF 分红拆分"


def _adjust_stock(raw: pd.Series, sid: str, start: date, end: date) -> tuple[pd.Series, pd.Series, str]:
    factors = _read_market(ADJ_FACTOR_ROOT, sid, start, end, "hfq_factor")
    if not (pd.to_datetime(factors["trading_date"]) <= pd.Timestamp(start)).any():
        # 因子只在公司行动日变化，窗口首日还需要窗口之前的最近一个因子。
        older = sorted(ADJ_FACTOR_ROOT.glob("year=*/part-000.parquet"), reverse=True)
        for path in older:
            if int(path.parent.name[5:]) >= start.year:
                continue
            previous = pd.read_parquet(path, columns=["trading_date", "hfq_factor"],
                                       filters=[("security_id", "==", sid)])
            if not previous.empty:
                factors = pd.concat([previous, factors], ignore_index=True)
                break
    factor = _series(factors["hfq_factor"], factors["trading_date"])
    if factor.empty:
        from invest.modules.data.corporate_actions import build_stock_total_return_series

        adjusted, n_act = build_stock_total_return_series(sid, raw)
        if n_act > 0:
            return raw, adjusted, f"daily_bars + 公司行动全收益复权({n_act}次)"
        return raw, raw, "daily_bars（窗口内无除权事件）"
    aligned = factor.reindex(raw.index, method="ffill")
    adjusted = (raw * aligned).dropna()
    return raw, adjusted, "daily_bars + hfq_factor"


_LONG_ASSETS_CACHE: dict[str, object] = {"mtime": None, "df": None}


def _load_long_proxy_df() -> pd.DataFrame | None:
    """加载 2005-2026 官方底层全收益代理曲线（用于模式 B：基金/ETF 上市前按同大类官方指数无缝回溯，避免把早期 1% 小仓放大 60 倍）。"""
    path = STD_ROOT / "other_assets" / "long_horizon_assets.parquet"
    if not path.is_file():
        return None
    mt = path.stat().st_mtime_ns
    if _LONG_ASSETS_CACHE["mtime"] != mt or _LONG_ASSETS_CACHE["df"] is None:
        df = pd.read_parquet(path)
        df["trading_date"] = pd.to_datetime(df["trading_date"])
        df = df.sort_values("trading_date").drop_duplicates("trading_date", keep="last").set_index("trading_date")
        # 海外美股与黄金按 A 股收盘前 T-1 隔夜收盘对齐（零时区偷看）
        for col in ("sp500_cny_tr", "ndx100_cny_tr", "gold_cny_tr"):
            if col in df.columns:
                df[col] = df[col].shift(1).bfill()
        n = len(df)
        idx_arr = np.arange(n, dtype=float)
        df["cn_hs300_net"] = df["hs300_tri"] * ((1.0 - 0.005 / 252.0) ** idx_arr)
        df["cn_div_lv_net"] = df["csi_div_lowvol_tri"] * ((1.0 - 0.006 / 252.0) ** idx_arr)
        df["us_global_blend"] = (
            0.6 * (df["sp500_cny_tr"] / float(df["sp500_cny_tr"].dropna().iloc[0]))
            + 0.4 * (df["ndx100_cny_tr"] / float(df["ndx100_cny_tr"].dropna().iloc[0]))
        )
        _LONG_ASSETS_CACHE["df"] = df.ffill().bfill()
        _LONG_ASSETS_CACHE["mtime"] = mt
    return _LONG_ASSETS_CACHE["df"]


def _choose_pre_inception_proxy(holding: dict, sleeve: str) -> tuple[str, str] | None:
    """按资产真实大类选择上市前的官方人民币全收益底层代理（零后视镜挑冠）。"""
    code = str(holding.get("code") or "")
    name = str(holding.get("name") or "").upper()
    if sleeve == "GOLD":
        return "gold_cny_tr", "黄金人民币全收益(GLD×汇率)"
    if sleeve == "US_EQ":
        if any(k in name for k in ("纳指", "纳斯达克", "科技", "NDX")) or code in ("513100", "017091", "270042"):
            return "ndx100_cny_tr", "纳指100人民币全收益(QQQ×汇率)"
        if any(k in name for k in ("标普", "SP500", "S&P")) or code in ("513500", "513650", "050025"):
            return "sp500_cny_tr", "标普500人民币全收益(SPY×汇率)"
        return "us_global_blend", "全球美股人民币全收益(60%标普+40%纳指)"
    if sleeve in ("BOND", "CB"):
        return "bond5y_tr", "中债5年国债全收益"
    if sleeve == "CASH":
        return "cash_1y_tr", "中债1年短债现金收益"
    if sleeve == "STOCK":
        if any(k in name for k in ("红利低波",)) or code in ("512890", "007466", "007467"):
            return "cn_div_lv_net", "中证红利低波全收益(H20269)"
        return "cn_hs300_net", "沪深300全收益(H00300)"
    return None


def _splice_pre_inception(
    adjusted: pd.Series,
    holding: dict,
    sleeve: str,
    start: date,
) -> tuple[pd.Series, str | None, str | None]:
    """模式 B：若持仓真实净值晚于回测起点，上市前按同大类官方全收益底层无缝拼接至首日真实净值。"""
    if adjusted.empty:
        return adjusted, None, None
    real_first = adjusted.index[0]
    start_ts = pd.Timestamp(start)
    # 超过 20 个自然日缺口才启动大类底层前溯拼接
    if (real_first - start_ts).days <= 20:
        return adjusted, None, real_first.date().isoformat()
    proxy_df = _load_long_proxy_df()
    if proxy_df is None:
        return adjusted, None, real_first.date().isoformat()
    picked = _choose_pre_inception_proxy(holding, sleeve)
    if not picked or picked[0] not in proxy_df.columns:
        return adjusted, None, real_first.date().isoformat()
    col, label = picked
    p_ser = proxy_df[col].dropna()
    pre = p_ser.loc[start_ts:real_first]
    if len(pre) < 2 or float(pre.iloc[-1]) <= 0 or float(adjusted.iloc[0]) <= 0:
        return adjusted, None, real_first.date().isoformat()
    scale = float(adjusted.iloc[0]) / float(pre.iloc[-1])
    pre_part = pre.iloc[:-1] * scale
    combined = pd.concat([pre_part, adjusted]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined, f"{real_first.date().isoformat()} 前按{label}大类回溯", real_first.date().isoformat()


def _asset_prices(security: dict, start: date, end: date, *, allow_gold_proxy=True):
    """统一价格入口。代理曲线仅用于收益，交易须另取真实元/克。"""
    proxy = security["instrument_type"] == "GOLD_ACCUM" and not _GOLD_PATH.is_file()
    if proxy:
        if not allow_gold_proxy:
            empty = pd.Series(dtype=float)
            return empty, empty, "缺积存金克价", None
        security = {
            "security_id": resolve("SSE", "518880", end), "code": "518880",
            "exchange": "SSE", "instrument_type": "ETF", "name": "华安黄金ETF",
        }
    try:
        from invest.modules.data.multi_asset_nav import load_asset_price_series
    except ImportError:
        raw, adjusted, source = _direct_price(security, start, end)
    else:
        raw, adjusted = load_asset_price_series(security, start, end)
        if raw.empty and adjusted.empty:
            raw, adjusted, source = _direct_price(security, start, end)
        elif security["instrument_type"] == "STOCK":
            # 新浪因子是除权前收 / 参考价的累乘，价格须乘因子以消除除权跳变。
            raw, adjusted, source = _adjust_stock(_series(raw, raw.index), security["security_id"], start, end)
        else:
            source = "multi_asset_nav"
            if security["instrument_type"] == "OTC_FUND":
                source = "multi_asset_nav / user_nav"
            elif security["instrument_type"] == "GOLD_ACCUM":
                source = "multi_asset_nav / gold_au9999.parquet"
    raw = _series(raw, raw.index).loc[str(start):str(end)]
    adjusted = _series(adjusted, adjusted.index).loc[str(start):str(end)]
    if security["instrument_type"] == "GOLD_ACCUM":
        provenance = pd.read_parquet(_GOLD_PATH, columns=["trading_date", "source"])
        estimates = pd.to_datetime(provenance.loc[provenance["source"] == "ETF_518880_PROXY", "trading_date"])
        if allow_gold_proxy:
            proxy = adjusted.index.isin(estimates).any()
        else:
            raw = raw[~raw.index.isin(estimates)]
            adjusted = adjusted[~adjusted.index.isin(estimates)]
    return raw, adjusted, source, "518880" if proxy else None


def _holding_nav(prices: np.ndarray, weights: np.ndarray, quarters: np.ndarray, freq: str) -> np.ndarray:
    observed = np.isfinite(prices)
    previous = prices[:-1]
    ratios = np.ones_like(previous)
    np.divide(prices[1:], previous, out=ratios, where=observed[1:] & observed[:-1])
    nav = np.ones(len(prices))
    amounts = weights * observed[0]
    if amounts.sum():
        amounts /= amounts.sum()
    for i, returns in enumerate(ratios, start=1):
        amounts *= returns
        total = float(amounts.sum())
        if total:
            nav[i] = total
        else:
            nav[i] = nav[i - 1]
        active = observed[i]
        changed = not np.array_equal(active, observed[i - 1])
        if changed or freq != "NONE":
            target = weights * active
            if not target.sum():
                continue
            target /= target.sum()
            scheduled = freq == "Q" and quarters[i] != quarters[i - 1]
            band = freq == "BAND5" and total and np.any(np.abs(amounts / total - target) > 0.05)
            if changed or scheduled or band:
                amounts = nav[i] * target
    return nav


def _fan_percentiles(paths: np.ndarray, levels: tuple[int, ...]) -> np.ndarray:
    ranks = np.asarray(levels) * ((paths.shape[-1] - 1) / 100)
    low, high = ranks.astype(int), np.ceil(ranks).astype(int)
    paths.partition(np.union1d(low, high), axis=-1)
    lower = paths[..., low]
    interpolated = lower + (paths[..., high] - lower) * (ranks - low)
    return np.moveaxis(interpolated, -1, 0)


def _monte_carlo(curves: np.ndarray, capital: float, years: int, monthly_dca: float) -> dict:
    """用同一组相关月度冲击比较三组财富路径，每月末计入追加资金。"""
    months = years * 12
    daily = np.diff(np.log(curves), axis=0)
    drift = daily.mean(axis=0) * 21
    covariance = daily.T @ daily - len(daily) * np.outer(daily.mean(axis=0), daily.mean(axis=0))
    covariance *= 21 / max(1, len(daily) - 1)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    root = eigvecs * np.sqrt(np.maximum(eigvals, 0))
    shocks = np.random.default_rng(42).standard_normal((3, months, 1000))
    growth = np.einsum("ij,jkl->ikl", root, shocks)
    growth += drift[:, None, None]
    np.cumsum(growth, axis=1, out=growth)
    np.exp(growth, out=growth)
    levels = (10, 25, 50, 75, 90)
    if monthly_dca:
        capital_paths = np.reciprocal(growth)
        np.cumsum(capital_paths, axis=1, out=capital_paths)
        capital_paths *= monthly_dca
        capital_paths += capital
        capital_paths *= growth
        amount_fan = _fan_percentiles(capital_paths, levels)
    nav_fan = _fan_percentiles(growth, levels)
    if not monthly_dca:
        amount_fan = nav_fan * capital
    result = {"years": years, "months": list(range(months + 1)), "paths": 1000, "seed": 42,
              "initial_amount": capital, "monthly_dca": monthly_dca}
    for i, key in enumerate(("user", "target", "bench")):
        result[key] = {
            "nav": {f"p{level}": [1.0, *nav_fan[j, i].tolist()] for j, level in enumerate(levels)},
            "amount": {f"p{level}": [capital, *amount_fan[j, i].tolist()] for j, level in enumerate(levels)},
        }
    return result


def run_holdings_backtest(
    holdings: list[dict],
    target_scheme: str = DEFAULT_SCHEME,
    years: int = 5,
    rebal_freq: str = "NONE",
    cash_amount: float = 0.0,
    mc_years: int = 10,
    monthly_dca: float = 0.0,
) -> dict:
    """用市值权重回测。现金不计息，覆盖切换与用户组合再平衡按收盘处理。"""
    if rebal_freq not in ("NONE", "Q", "BAND5"):
        raise ValueError(f"未知再平衡频率：{rebal_freq}")
    if years < 1 or mc_years < 1 or cash_amount < 0 or monthly_dca < 0:
        raise ValueError("回测和推演年数须为正，现金与定投须为非负")

    scheme = target_scheme.removeprefix("alloc:")
    account_size = cash_amount + sum(float(item["market_value"]) for item in holdings)
    data = multi_year.for_capital(multi_year.load_multi_year_data(rebuild_if_missing=False), account_size)
    strategies = {row["id"]: row for row in data["strategies"]}
    bench = strategies[data["meta"]["benchmark_id"]]
    target_dates = dates = pd.to_datetime(data["dates"])
    splice_date = None
    disclosure = None

    lh = None
    if years >= 12 or (scheme not in strategies and scheme != _ERP_SCHEME):
        from invest.modules.backtest import long_horizon
        lh = long_horizon.load_long_horizon_20y(rebuild_if_missing=False)

    if scheme == "nn4_all":
        ranked = _nn4_reference()
        if ranked is None:
            raise ValueError("三小神经纯排名整手曲线缺失或不完整，暂不可比较。")
        target_dates = pd.to_datetime(ranked[0])
        target = {"group": "ai_shadow", "nav": ranked[1]}
        disclosure = ("三小神经纯排名 · 固定 100 万元起投，按月选 25 只，不给上月目标加分。"
                      "整手、分日卖买，已扣模拟费用和冲击。回测止于 2026-11-26，11-27 起的模拟成交另计。"
                      "早年财报滞后、退市股覆盖不全。多年度研究中的留任版采用另一套规则。")
    elif lh and scheme in (lh.get("strategies") or {}) and "benchmark_hs300" in lh["strategies"]:
        target_dates = dates = pd.to_datetime(lh["dates"])
        target = lh["strategies"][scheme]
        bench = lh["strategies"]["benchmark_hs300"]
        splice_date = (lh.get("meta") or {}).get("splice_date")
        disclosure = (lh.get("meta") or {}).get("disclosure")
    elif scheme == _ERP_SCHEME:
        erp = _erp_reference()
        if erp is None:
            raise ValueError("ERP 估值重力增强方案没有可用的历史净值")
        erp_dates, target = erp
        target_dates = pd.to_datetime(erp_dates)
    else:
        target = strategies[scheme]
        if scheme in fund_portfolios.CATALOG:
            splice_date = None if scheme in fund_portfolios.LEARNED else fund_portfolios.SWITCH
            disclosure = (f"{target['start_date']} 至 {target['end_date']}。按持仓总额就近选取 100 万或 300 万档。{fund_portfolios.basis(scheme, account_size)}"
                          "当前持仓和沪深 300 使用相同交易日。大类目标取回测末期的月度配置。")
    reference = pd.DataFrame({"target": pd.Series(target["nav"], index=target_dates, dtype=float),
                              "bench": pd.Series(bench["nav"], index=dates, dtype=float)})
    reference = reference.where(np.isfinite(reference) & (reference > 0)).dropna()
    if scheme == "nn4_all" and not reference.index.equals(target_dates):
        raise ValueError("三小神经与沪深 300 的共同交易日不完整，暂不可比较。")
    if years < 20:
        reference = reference.loc[reference.index[-1] - pd.DateOffset(years=years):]
    dates = reference.index
    if len(dates) < 2:
        raise ValueError("目标方案与沪深300的共同样本不足两个交易日")
    start, end = dates[0].date(), dates[-1].date()

    sleeve_values = dict.fromkeys(_SLEEVES, 0.0)
    sleeve_values["CASH"] = float(cash_amount)
    coverage, columns, weights = [], [], []
    invested = [holding for holding in holdings if holding["instrument_type"] != "CASH"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        observations = iter(list(executor.map(lambda holding: _asset_prices(holding, start, end), invested)))
    for holding in holdings:
        value = float(holding["market_value"])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"持仓市值须为非负有限数：{holding['code']}")
        cash_position = holding["instrument_type"] == "CASH"
        sleeve = "CASH" if cash_position else _sleeve(holding)
        sleeve_values[sleeve] += value
        if cash_position:
            cash_amount += value
            coverage.append({
                "security_id": holding["security_id"], "code": holding["code"],
                "start_date": start.isoformat(), "end_date": end.isoformat(),
                "source": "cash", "proxy": None, "valid_days": len(dates),
            })
            continue
        _, prices, source, proxy = next(observations)
        prices, pre_proxy_note, real_start = _splice_pre_inception(prices, holding, sleeve, start)
        if pre_proxy_note:
            proxy = pre_proxy_note if not proxy else f"{proxy}；{pre_proxy_note}"
        aligned = prices.reindex(dates, method="ffill")
        actual_start = actual_end = None
        if not prices.empty:
            actual_start, actual_end = prices.index[[0, -1]]
            aligned = aligned.where((dates >= actual_start) & (dates <= actual_end))
        coverage.append({
            "security_id": holding["security_id"], "code": holding["code"],
            "start_date": actual_start.date().isoformat() if actual_start is not None else None,
            "real_start_date": real_start,
            "end_date": actual_end.date().isoformat() if actual_end is not None else None,
            "source": source, "proxy": proxy, "valid_days": int(aligned.notna().sum()),
        })
        columns.append(aligned.to_numpy(dtype=float))
        weights.append(value)
    capital = sum(sleeve_values.values())
    if capital <= 0:
        raise ValueError("当前持仓和现金的合计市值须为正")
    columns.append(np.ones(len(dates)))
    weights.append(float(cash_amount))
    prices = np.column_stack(columns)
    if not np.any(np.isfinite(prices) & (np.asarray(weights) > 0)):
        raise ValueError("回测区间内没有任何有效持仓价格，现金也为零")
    user_nav = _holding_nav(prices, np.asarray(weights), dates.to_period("Q").asi8, rebal_freq)
    ref = reference.to_numpy(dtype=float)
    curves = np.column_stack((user_nav, ref / ref[0]))
    dated = dates.strftime("%Y-%m-%d").tolist()
    nav_lists = curves.T.tolist()
    daily_returns = curves[1:] / curves[:-1] - 1
    vol = daily_returns.std(axis=0)
    metrics = {}
    calendar_years = sorted(set(dates.year))
    for i, key in enumerate(("user", "target", "bench")):
        row = multi_year.compute_interval_metrics(dated, nav_lists[i], nav_lists[1], rf=_RF)
        _, win_years = multi_year.compute_yearly_returns(dated, nav_lists[i], calendar_years)
        qa = quant_stats.audit_return_series(daily_returns[:, i], risk_free=_RF)
        metrics[key] = {
            **{name: row[name] for name in ("cagr", "total_return", "max_dd", "sharpe", "calmar")},
            "volatility": row["ann_vol"], "win_years": win_years,
            "corr_to_target": float(np.corrcoef(daily_returns[:, i], daily_returns[:, 1])[0, 1])
            if vol[i] > 0 and vol[1] > 0 else None,
            "excess_vs_target": row["excess_cagr"],
            "psr": qa["psr"],
            "lo_t_stat": qa["lo_t_stat"],
            "min_track_years": qa["min_track_years"],
            "hist_var_95": qa["hist_var_95"],
            "hist_es_95": qa["hist_es_95"],
            "longest_underwater_days": qa["longest_underwater_days"],
        }
    target_weights = _target_sleeves(scheme, target, capital)
    sleeve_compare = {
        key: {"current_weight": val / capital, "target_weight": target_weights.get(key, 0.0),
              "gap": val / capital - target_weights.get(key, 0.0)}
        for key, val in sleeve_values.items()
    }
    t0 = perf_counter()
    monte_carlo = _monte_carlo(curves, capital, mc_years, monthly_dca)
    monte_carlo["elapsed_ms"] = (perf_counter() - t0) * 1000
    all_schemes_compare, scheme_navs = compute_all_schemes_compare(
        dated, nav_lists[0], nav_lists[2], metrics["user"], metrics["bench"], capital,
    )
    return {
        "dates": dated, "user_nav": nav_lists[0], "target_nav": nav_lists[1], "bench_nav": nav_lists[2],
        "metrics": metrics, "coverage": coverage, "sleeve_compare": sleeve_compare,
        "monte_carlo": monte_carlo, "all_schemes_compare": all_schemes_compare,
        "scheme_navs": scheme_navs, "splice_date": splice_date, "disclosure": disclosure,
    }

