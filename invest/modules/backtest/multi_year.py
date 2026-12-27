"""多年度滚动规则回测引擎与干净 11 年（2015–2026）实时可重算模块。

彻底消除旧滞后财报、非 1 元面值股本失真、金融股工业 FCF 污染与硬编码业绩抄数：
1. 基于本地 `std/daily_bars`、`std/securities`、`std/name_history`、`std/corporate_actions`、
   修复后的 `std/financials`（严格 `available_at <= T`，缺失 CapEx 不填 0，严格 TTM-TTM ΔROE，
   非 1 元面值/借壳股本按 `|NI / EPS|` 校准，金融股排除工业 FCF/应计）与 `std/index_daily`（真实 000300）；
2. 独立重算全部 **9 条实证选股规则** + **五项基本面等权纯股组合** + **全部 9 套跨资产配置方案**
   （其中实盘主锚 `core_band_rebal` 按自身 45% 五项基本面 + 20% 黄金 + 7.5% 纳指 + 7.5% 标普 + 20% 五年国债
   与 ±5% 偏离带独立回测，不再抄用月度再平衡 `core_balanced` 数据）+ **4 条经典短线（11年）** + **沪深 300 基准**；
3. 持久化沉淀至 `N:\\投资系统\\数据\\回测\\multi_year_curves.json` 与 `clean_11y_metrics.json`，
   供 `/backtest`、`/allocation`、`/alpha-rules` 与 `/rules` 全站统一动态读取，夏普比率统一 `rf = 2.0%`。
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from invest.modules.allocation import fund_portfolios
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, PROJECT_ROOT, RAW_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = 0.02

BACKTEST_DATA_DIR = DATA_ROOT / "回测"
TRADING_CALENDAR_PATH = STD_ROOT / "calendar" / "exchange=CN" / "calendar.parquet"
CURVES_JSON_PATH = BACKTEST_DATA_DIR / "multi_year_curves.json"
CLEAN_METRICS_PATH = BACKTEST_DATA_DIR / "clean_11y_metrics.json"
LONG_HORIZON_20Y_PATH = BACKTEST_DATA_DIR / "long_horizon_20y_curves.json"
LONG_HORIZON_20Y_RULES_PATH = BACKTEST_DATA_DIR / "long_horizon_20y_rules_navs.parquet"
PAPER_DB_PATH = BUSINESS_DB
# 明确禁止与模拟盘拼接的外部研究曲线（名单/口径与模拟盘不同，含无期货腿的纯现货模拟盘不得续接期指/CTA 曲线）
NO_PAPER_STITCH_IDS = frozenset({
    "nn4_all",
    "dual_core_nn_balanced",
    "fund_bg_vanguard_fut15",
    "fund_bg_apex_fut15",
    "fund_bg_apex_cta1x",
    "fund_bg_apex_t_cta1x",
    "fund_bg_apex_cta15",
})
ROUND11B_AI_NAVS_PATH = BACKTEST_DATA_DIR / "round11b_nn_v2_navs.parquet"
ROUND11B_AI_19Y_NAVS_PATH = BACKTEST_DATA_DIR / "round11b_nn_v2_19y_navs.parquet"
ROUND16_V4_KM_19Y_NAVS_PATH = BACKTEST_DATA_DIR / "round16_v4_km_3seed_navs.parquet"
ROUND21_V4_BULL05_19Y_NAVS_PATH = BACKTEST_DATA_DIR / "round21_v4_bullonly05_19y_navs.parquet"
ALPHA_MAX_19Y_NAVS_PATH = BACKTEST_DATA_DIR / "alpha_max_valboom_eq3_19y_navs.parquet"
DUAL_TRACK_19Y_NAVS_PATH = BACKTEST_DATA_DIR / "pvm30_valboom4_trueprewarm_19y_navs.parquet"
ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH = BACKTEST_DATA_DIR / "round19_hk_v2_delayed1d_11y_navs.parquet"

TRAIN_BASE_ROOT = DATA_ROOT / "模型" / "训练底座"
RESEARCH_11Y_OUT = TRAIN_BASE_ROOT / "research_11y"
RESEARCH_ADAPTIVE_OUT = TRAIN_BASE_ROOT / "research_adaptive"
INDUSTRY_MAP_PATH = PROJECT_ROOT / "系统" / "invest" / "modules" / "screening" / "sw_industry_map.csv"

AXIS_START = pd.Timestamp("2015-07-01")
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-01")

FINANCIAL_INDUSTRIES = frozenset({"银行", "非银金融", "证券", "保险"})
INDUSTRIAL_CF_RULES = frozenset({
    "lowvol_cash_large@1",
    "lowvol_cash_sectorcap@1",
    "lowturn_fcf_dividend@1",
    "gross_quality_accrual@1",
    "fscore_deep_value@1",
})

GLOBAL_ETFS = [
    ("510880", "A股红利", "CN_EQ"),
    ("510300", "沪深300", "CN_EQ"),
    ("159920", "港股恒生", "CN_EQ"),
    ("513100", "美国纳指", "GL_EQ"),
    ("513500", "美国标普", "GL_EQ"),
    ("513030", "德国DAX", "GL_EQ"),
    ("513520", "日本日经", "GL_EQ"),
    ("518880", "黄金", "GOLD"),
    ("159985", "豆粕商品", "COMM"),
    ("159980", "有色商品", "COMM"),
    ("159981", "能化商品", "COMM"),
    ("511010", "五年国债", "BOND"),
    ("511260", "十年国债", "BOND"),
    ("511220", "城投信用债", "BOND"),
    ("511380", "可转债", "CB"),
    ("511880", "现金日利", "CASH"),
]

# 重算前旧口径历史基线（供 clean_11y_metrics.json 输出前后对比参考）
LEGACY_11Y_BASELINE = {
    "core_band_rebal": {"cagr": 0.1000, "sharpe": 0.96, "max_dd": -0.1006, "note": "旧版照抄 core_balanced 月度再平衡数字"},
    "core_balanced": {"cagr": 0.1000, "sharpe": 0.96, "max_dd": -0.1006, "note": "旧滞后财报 + 未排除金融FCF + 未修非1元股本"},
    "five_core_combo": {"cagr": 0.0920, "sharpe": 0.57, "max_dd": -0.2446, "note": "旧滞后财报口径"},
    "lowvol_cash_large@1": {"cagr": 0.1025, "sharpe": 0.56, "max_dd": -0.2587, "note": "旧口径含金融股"},
    "lowturn_fcf_dividend@1": {"cagr": 0.0971, "sharpe": 0.60, "max_dd": -0.2589, "note": "旧口径含 CapEx 填 0 与未校准股本"},
    "gross_quality_accrual@1": {"cagr": 0.0692, "sharpe": 0.34, "max_dd": -0.4833, "note": "旧滞后财报口径"},
    "fscore_deep_value@1": {"cagr": 0.0639, "sharpe": 0.33, "max_dd": -0.3457, "note": "旧滞后财报 + 借壳股本未校准"},
    "benchmark_hs300": {"cagr": -0.0059, "sharpe": -0.02, "max_dd": -0.4560, "note": "补齐前 11-17 截断口径"},
}

GROUPS = (
    ("cross_asset", "跨资产配置"),
    ("alpha_core", "实证基本面选股"),
    ("alpha_pv", "实证量价对照"),
    ("classic", "经典短线（11年）"),
    ("ai_shadow", "AI 影子盘观察"),
    ("benchmark", "市场基准"),
)
GROUP_LABELS = dict(GROUPS)

_CACHE: dict[str, object] = {"mtime": None, "payload": None}
_METRICS_CACHE: dict[str, object] = {"mtime": None, "payload": None}


def _clean_float(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _parquets(table: str, min_year: str = "2012") -> list[str]:
    return sorted(
        str(p) for p in (STD_ROOT / table).glob("year=*/*.parquet")
        if p.parent.name[5:] >= min_year
    )


def _latest_market_date() -> str:
    file = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))[-1]
    return str(pd.Timestamp(pd.read_parquet(file, columns=["trading_date"])["trading_date"].max()).date())


def compute_interval_metrics(
    dates: list[str],
    nav: list[float | None],
    bench_nav: list[float | None] | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    rf: float = RF_ANNUAL,
) -> dict:
    """按指定索引区间计算标准化绩效指标（统一 rf=2.0%，无 NaN/Inf）。"""
    n_all = len(dates)
    lo = max(0, int(start_idx))
    hi = n_all - 1 if end_idx is None else min(n_all - 1, int(end_idx))
    if hi < lo:
        return _empty_metrics()

    pts_idx = [i for i in range(lo, hi + 1) if nav[i] is not None and math.isfinite(nav[i]) and nav[i] > 0]
    if not pts_idx:
        return _empty_metrics()
    if len(pts_idx) == 1:
        only = dates[pts_idx[0]]
        return {**_empty_metrics(), "start_date": only, "end_date": only, "trading_days": 1}

    i0, i1 = pts_idx[0], pts_idx[-1]
    arr = np.array([nav[i] for i in pts_idx], dtype=np.float64)
    d0 = date.fromisoformat(dates[i0])
    d1 = date.fromisoformat(dates[i1])
    cal_days = (d1 - d0).days

    total_ret = float(arr[-1] / arr[0] - 1.0)
    years = cal_days / 365.25 if cal_days >= 20 else (i1 - i0) / 252.0
    cagr = float((arr[-1] / arr[0]) ** (1.0 / years) - 1.0) if arr[-1] > 0 and arr[0] > 0 else None

    rets = np.diff(arr) / arr[:-1]
    rets = rets[np.isfinite(rets) & (np.diff(pts_idx) == 1)]
    if len(rets) >= 2:
        ann_vol = float(np.std(rets, ddof=1) * math.sqrt(252.0))
        sharpe = float((float(np.mean(rets)) * 252.0 - rf) / ann_vol) if ann_vol > 1e-8 else None
    else:
        ann_vol = None
        sharpe = None

    peaks = np.maximum.accumulate(arr)
    dd = arr / peaks - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if (cagr is not None and abs(max_dd) > 1e-6) else None

    month_last: list[tuple[str, float]] = []
    for i in pts_idx:
        ym = dates[i][:7]
        if month_last and month_last[-1][0] == ym:
            month_last[-1] = (ym, float(nav[i]))
        else:
            month_last.append((ym, float(nav[i])))
    pos_m, tot_m = 0, 0
    prev_val = float(arr[0])
    for idx_m, (_, mv) in enumerate(month_last):
        if idx_m == 0 and abs(mv - prev_val) < 1e-12 and len(month_last) > 1:
            continue
        m_ret = mv / prev_val - 1.0
        if m_ret > 0:
            pos_m += 1
        tot_m += 1
        prev_val = mv
    month_win_rate = float(pos_m / tot_m) if tot_m > 0 else None

    excess_total = None
    excess_cagr = None
    if bench_nav is not None and bench_nav[i0] is not None and bench_nav[i1] is not None and bench_nav[i0] > 0:
        b_total = float(bench_nav[i1] / bench_nav[i0] - 1.0)
        b_cagr = float((bench_nav[i1] / bench_nav[i0]) ** (1.0 / years) - 1.0)
        excess_total = total_ret - b_total
        if cagr is not None:
            excess_cagr = cagr - b_cagr

    return {
        "start_date": dates[i0],
        "end_date": dates[i1],
        "trading_days": len(pts_idx),
        "total_return": _clean_float(total_ret, 6),
        "cagr": _clean_float(cagr, 6),
        "ann_vol": _clean_float(ann_vol, 6),
        "sharpe": _clean_float(sharpe, 4),
        "max_dd": _clean_float(max_dd, 6),
        "calmar": _clean_float(calmar, 4),
        "month_win_rate": _clean_float(month_win_rate, 4),
        "pos_months": pos_m,
        "total_months": tot_m,
        "excess_total": _clean_float(excess_total, 6),
        "excess_cagr": _clean_float(excess_cagr, 6),
    }


def _empty_metrics() -> dict:
    return {
        "start_date": None,
        "end_date": None,
        "trading_days": 0,
        "insufficient_sample": True,
        "total_return": None,
        "cagr": None,
        "ann_vol": None,
        "sharpe": None,
        "max_dd": None,
        "calmar": None,
        "month_win_rate": None,
        "pos_months": 0,
        "total_months": 0,
        "excess_total": None,
        "excess_cagr": None,
    }


def compute_yearly_returns(dates: list[str], nav: list[float | None], years: list[int]) -> tuple[dict[str, float | None], str]:
    """逐年收益率拆分（每年末净值相对上年末净值，首年相对该策略首个有效交易日）。"""
    by_year: dict[int, list[float]] = {}
    for d, v in zip(dates, nav):
        if v is None or not math.isfinite(v) or v <= 0:
            continue
        yr = int(d[:4])
        by_year.setdefault(yr, []).append(float(v))

    yearly: dict[str, float | None] = {}
    prev_end: float | None = None
    pos_y, tot_y = 0, 0
    for yr in years:
        vals = by_year.get(yr)
        if not vals:
            yearly[str(yr)] = None
            continue
        base = prev_end if prev_end is not None else vals[0]
        r = vals[-1] / base - 1.0 if base > 0 else None
        yearly[str(yr)] = _clean_float(r, 6)
        if r is not None:
            tot_y += 1
            if r > 0:
                pos_y += 1
        prev_end = vals[-1]
    return yearly, f"{pos_y}/{tot_y}" if tot_y else "0/0"


def compute_rolling_stats(nav: list[float | None]) -> tuple[float | None, float | None]:
    """计算滚动 1 年（252 交易日）与滚动 3 年（756 交易日）正收益胜率。"""
    vals = np.array([np.nan if v is None else float(v) for v in nav], dtype=np.float64)
    w1, w3 = None, None
    if len(vals) > 252:
        r1 = vals[252:] / vals[:-252] - 1.0
        ok1 = r1[np.isfinite(r1)]
        if len(ok1):
            w1 = _clean_float(float((ok1 > 0).mean()), 4)
    if len(vals) > 756:
        r3 = vals[756:] / vals[:-756] - 1.0
        ok3 = r3[np.isfinite(r3)]
        if len(ok3):
            w3 = _clean_float(float((ok3 > 0).mean()), 4)
    return w1, w3


# ---------------------------------------------------------------------------
# 干净 11 年全市场向量化基础面板与财务因子（严守无未来泄露、不填0、非1元股本校准）
# ---------------------------------------------------------------------------

def _load_actions() -> pd.DataFrame:
    rows = pd.read_parquet(STD_ROOT / "corporate_actions" / "corporate_actions.parquet")
    priority = rows["source"].map({"sina": 0, "cninfo": 1, "eastmoney": 2})
    valid = (
        rows["ex_date"].notna()
        & (rows["plan_status"].str.startswith("实施", na=False) | rows["action_type"].eq("RIGHTS"))
        & priority.notna()
    )
    df = (
        rows.loc[valid]
        .assign(priority=priority[valid])
        .sort_values(["priority", "available_at"], kind="stable")
        .drop_duplicates(["security_id", "ex_date", "action_type"])
    )
    kind = df["action_type"]
    ratio = df["ratio_per_share"].fillna(0.0)
    df["cash"] = df["cash_per_share"].where(kind.eq("CASH_DIVIDEND"), 0.0).fillna(0.0)
    df["shares"] = ratio.where(kind.isin(["BONUS_SHARE", "TRANSFER_SHARE", "RIGHTS"]), 0.0)
    df["paid"] = (ratio * df["rights_price"]).where(kind.eq("RIGHTS"), 0.0).fillna(0.0)
    df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.normalize()
    return df


def _build_dividend_panels(
    actions: pd.DataFrame,
    days: pd.DatetimeIndex,
    ids: pd.Index,
    raw_close: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按每个交易日计算零未来函数的近 12 个月股息率、近 3 年年均股息率与连续派息年数。"""
    act = actions[
        actions["security_id"].isin(ids)
        & (actions["ex_date"] >= days[0] - pd.Timedelta(days=1150))
        & (actions["ex_date"] <= days[-1])
    ].copy()
    cash_events = act[act["cash"] > 0][["security_id", "ex_date", "cash"]].copy()
    share_events = act[act["shares"] > 0][["security_id", "ex_date", "shares"]].copy()

    cal_all = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    ext_days = cal_all[(cal_all >= days[0] - pd.Timedelta(days=1150)) & (cal_all <= days[-1])]
    n_ext, n_sec = len(ext_days), len(ids)

    share_mult = np.ones((n_ext, n_sec), dtype=np.float64)
    if not share_events.empty:
        sr = np.clip(ext_days.searchsorted(share_events["ex_date"]), 0, n_ext - 1)
        sc = ids.get_indexer(share_events["security_id"])
        ok = sc >= 0
        np.multiply.at(share_mult, (sr[ok], sc[ok]), 1.0 + share_events["shares"].to_numpy()[ok])
    cum_shares = np.cumprod(share_mult, axis=0)

    cash_scaled = np.zeros((n_ext, n_sec), dtype=np.float64)
    if not cash_events.empty:
        cr = np.clip(ext_days.searchsorted(cash_events["ex_date"]), 0, n_ext - 1)
        cc = ids.get_indexer(cash_events["security_id"])
        ok = cc >= 0
        # 同日派现 + 送转时，每股派现按除权前股本（pre-split cum_shares）折算，杜绝高估股息率
        cum_shares_before = cum_shares / np.maximum(share_mult, 1e-12)
        np.add.at(cash_scaled, (cr[ok], cc[ok]), cash_events["cash"].to_numpy()[ok] * cum_shares_before[cr[ok], cc[ok]])

    csum = np.cumsum(cash_scaled, axis=0)
    idx_t = ext_days.searchsorted(days)
    idx_1y = np.clip(ext_days.searchsorted(days - pd.DateOffset(years=1)), 0, n_ext - 1)
    idx_2y = np.clip(ext_days.searchsorted(days - pd.DateOffset(years=2)), 0, n_ext - 1)
    idx_3y = np.clip(ext_days.searchsorted(days - pd.DateOffset(years=3)), 0, n_ext - 1)

    denom = cum_shares[idx_t]
    y1_cash = (csum[idx_t] - csum[idx_1y]) / denom
    y2_cash = (csum[idx_1y] - csum[idx_2y]) / denom
    y3_cash = (csum[idx_2y] - csum[idx_3y]) / denom

    with np.errstate(divide="ignore", invalid="ignore"):
        div_12m = y1_cash / raw_close
        div_3y = ((y1_cash + y2_cash + y3_cash) / 3.0) / raw_close
    streak = (y1_cash > 0).astype(np.int8) * (1 + (y2_cash > 0).astype(np.int8) * (1 + (y3_cash > 0).astype(np.int8)))
    return div_12m, div_3y, streak


def _build_clean_stock_panel(start: str, end: str) -> dict:
    """构建全市场 A 股 11 年零幸存者偏差面板（含退市股、复权价、涨跌停阻塞、行业与金融标识）。"""
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]

    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec[
        sec["instrument_type"].eq("STOCK")
        & sec["exchange"].isin(["SSE", "SZSE"])
        & sec["board"].isin(["MAIN", "CHINEXT", "STAR"])
    ].sort_values("valid_from")
    ids = pd.Index(sorted(sec["security_id"].unique()), name="security_id")
    meta = sec.drop_duplicates("security_id", keep="last").set_index("security_id").reindex(ids)

    with closing(duckdb.connect(config={"threads": 8})) as db:
        bars = db.execute(
            """SELECT security_id, trading_date, open, high, low, close, volume, amount
               FROM read_parquet(?)
               WHERE trading_date BETWEEN ? AND ?""",
            [_parquets("daily_bars", "2015"), start, end],
        ).df()
        idx_df = db.execute(
            """SELECT trading_date, code, close FROM read_parquet(?)
               WHERE trading_date BETWEEN ? AND ? AND code IN ('000300', '000905')""",
            [_parquets("index_daily", "2015"), start, end],
        ).df()

    bars["trading_date"] = pd.to_datetime(bars["trading_date"]).dt.normalize()
    r = days.get_indexer(bars["trading_date"])
    c = ids.get_indexer(bars["security_id"])
    use = (r >= 0) & (c >= 0)
    rr, cc = r[use], c[use]
    shape = (len(days), len(ids))

    def to_mat(col: str) -> np.ndarray:
        a = np.full(shape, np.nan, dtype=np.float64)
        a[rr, cc] = bars.loc[use, col].to_numpy(dtype=np.float64)
        return a

    open_p, high_p, low_p, close_p, vol, amt = map(to_mat, ("open", "high", "low", "close", "volume", "amount"))
    seen = (close_p > 0) & (vol > 0) & (amt > 0)
    tradable = seen & (open_p > 0)
    raw_close = np.where(seen, close_p, np.nan)
    prev_close = pd.DataFrame(raw_close).ffill().shift(1).to_numpy()

    list_dt = pd.to_datetime(meta["list_date"])
    age = cal.get_indexer(days)[:, None] - cal.searchsorted(list_dt)[None, :] + 1

    active = np.zeros(shape, dtype=bool)
    for rec in sec.itertuples(index=False):
        j = ids.get_loc(rec.security_id)
        s0 = max(pd.Timestamp(rec.list_date), pd.Timestamp(rec.valid_from)) if pd.notna(rec.list_date) else pd.Timestamp(rec.valid_from)
        s_i = days.searchsorted(s0)
        stops = [days.searchsorted(pd.Timestamp(d)) for d in (rec.delist_date, rec.valid_to) if pd.notna(d)]
        e_i = min(stops) if stops else len(days)
        if s_i < e_i:
            active[s_i:e_i, j] = True

    nh = pd.read_parquet(STD_ROOT / "name_history" / "name_history.parquet").dropna(subset=["valid_from"])
    nh = nh[nh["security_id"].isin(ids)].sort_values("valid_from")
    risky = np.zeros(shape, dtype=bool)
    for rec in nh.itertuples(index=False):
        bad = (
            rec.risk_status != "NORMAL"
            or bool(rec.delisting_period)
            or "退市" in str(rec.name)
            or str(rec.name).upper().startswith(("ST", "*ST", "SST", "S*ST"))
        )
        if not bad:
            continue
        j = ids.get_loc(rec.security_id)
        s_i = max(0, days.searchsorted(pd.Timestamp(rec.valid_from)))
        e_i = len(days) if pd.isna(rec.valid_to) else min(len(days), days.searchsorted(pd.Timestamp(rec.valid_to)))
        if s_i < e_i:
            risky[s_i:e_i, j] = True

    eligible = active & (~risky) & tradable

    actions = _load_actions()
    act_in = actions[actions["security_id"].isin(ids) & (actions["ex_date"] >= days[0]) & (actions["ex_date"] <= days[-1])]
    grouped = act_in.groupby(["ex_date", "security_id"])[["cash", "shares", "paid"]].sum().reset_index()
    ar = days.searchsorted(grouped["ex_date"])
    ac = ids.get_indexer(grouped["security_id"])
    valid_a = (ar >= 0) & (ar < len(days)) & (ac >= 0) & (days[np.clip(ar, 0, len(days) - 1)] == grouped["ex_date"].to_numpy())
    ar, ac, g = ar[valid_a], ac[valid_a], grouped.loc[valid_a]

    pre = prev_close[ar, ac]
    ref = (pre - g["cash"].to_numpy() + g["paid"].to_numpy()) / (1.0 + g["shares"].to_numpy())
    good = (pre > 0) & (ref > 0)

    jumps = np.ones(shape, dtype=np.float64)
    jumps[ar[good], ac[good]] = pre[good] / ref[good]
    cum_adj = np.cumprod(jumps, axis=0)
    adj_close = raw_close * cum_adj
    adj_open = np.where(tradable, open_p, np.nan) * cum_adj
    adj_high = np.where(seen, high_p, np.nan) * cum_adj
    adj_low = np.where(seen, low_p, np.nan) * cum_adj

    limit_ref = prev_close.copy()
    limit_ref[ar[good], ac[good]] = np.floor(ref[good] * 100.0 + 0.500001) / 100.0
    boards = meta["board"].to_numpy()
    lim_pct = np.full(shape, 0.10, dtype=np.float64)
    lim_pct[:, boards == "STAR"] = 0.20
    lim_pct[np.ix_(days >= pd.Timestamp("2020-08-24"), boards == "CHINEXT")] = 0.20
    limit_up_price = np.floor(limit_ref * (1.0 + lim_pct) * 100.0 + 0.5) / 100.0
    limit_dn_price = np.floor(limit_ref * (1.0 - lim_pct) * 100.0 + 0.5) / 100.0
    at_limit_up_open = tradable & np.isfinite(limit_up_price) & (open_p >= limit_up_price - 0.015)
    at_limit_dn_open = tradable & np.isfinite(limit_dn_price) & (open_p <= limit_dn_price + 0.015)
    at_limit_up_close = seen & np.isfinite(limit_up_price) & (raw_close >= limit_up_price - 0.015)

    ind_map = {}
    if INDUSTRY_MAP_PATH.exists():
        sw = pd.read_csv(INDUSTRY_MAP_PATH, dtype=str)
        c_col = "证券代码" if "证券代码" in sw.columns else ("code" if "code" in sw.columns else sw.columns[0])
        i_col = "industry" if "industry" in sw.columns else sw.columns[1]
        ind_map = dict(zip(sw[c_col].str.zfill(6), sw[i_col]))
    industries = np.array([ind_map.get(str(c).zfill(6), "其他") for c in meta["code"]], dtype=object)

    idx_df["trading_date"] = pd.to_datetime(idx_df["trading_date"]).dt.normalize()
    benchmarks = idx_df.pivot(index="trading_date", columns="code", values="close").reindex(days).ffill()

    div_12m, div_3y, div_streak = _build_dividend_panels(actions, days, ids, raw_close)

    return {
        "days": days,
        "ids": ids,
        "codes": meta["code"].to_numpy(),
        "names": meta["name"].to_numpy(),
        "industries": industries,
        "actions": actions,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": raw_close,
        "adj_open": adj_open,
        "adj_high": adj_high,
        "adj_low": adj_low,
        "adj_close": adj_close,
        "vol": vol,
        "amt": amt,
        "tradable": tradable,
        "eligible": eligible,
        "age": age,
        "at_limit_up_open": at_limit_up_open,
        "at_limit_dn_open": at_limit_dn_open,
        "at_limit_up_close": at_limit_up_close,
        "div_12m": div_12m,
        "div_3y": div_3y,
        "div_streak": div_streak,
        "benchmarks": benchmarks,
    }


def _load_tencent_shares_by_dt(end_day: str) -> list[tuple[pd.Timestamp, dict[str, float]]]:
    """读取本地腾讯行情快照全部 dt=* 目录真实总股数（单位：股），用于历史面值反推与近期逐日精确对齐。"""
    root = RAW_ROOT / "tencent" / "spot_quotes_http"
    if not root.exists():
        return []
    out: list[tuple[pd.Timestamp, dict[str, float]]] = []
    limit = f"dt={end_day}"
    for folder in sorted(p for p in root.glob("dt=*") if p.is_dir() and p.name <= limit):
        dt_str = folder.name[3:]
        dt_ts = pd.Timestamp(dt_str).normalize()
        sh_map: dict[str, float] = {}
        for path in sorted(folder.glob("*.bin")):
            text = path.read_bytes().decode("gb18030", errors="ignore")
            for m in re.finditer(r'v_(?:sh|sz|bj)(\d{6})="([^"]*)"', text):
                flds = m.group(2).split("~")
                if len(flds) > 73 and flds[73]:
                    val = float(flds[73])
                    if val > 0:
                        sh_map[m.group(1)] = val
        if sh_map:
            out.append((dt_ts, sh_map))
    return out


def _build_clean_financial_panels(
    days: pd.DatetimeIndex,
    ids: pd.Index,
    raw_close: np.ndarray,
    industries: np.ndarray,
    codes: np.ndarray | None = None,
    actions: pd.DataFrame | None = None,
    fin_df: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """按严格修复后的 std/financials 构建干净 11 年日频财报面板（多公告日修订保真 + 整行切换 + 腾讯/借壳/CDR 股本校准）。"""
    items = (
        "revenue", "cost_of_goods_sold", "net_income_parent", "operating_cash_flow",
        "capital_expenditure", "total_assets", "total_liabilities", "equity_parent",
        "share_capital_amount", "eps_basic",
    )
    if fin_df is None:
        with closing(duckdb.connect(config={"threads": 8})) as db:
            df = db.execute(
                f"""SELECT security_id, report_date, available_at, version_seen_at, pit_evidence,
                           accounting_standard, source, std_item, value::DOUBLE AS val, asset_class
                    FROM read_parquet(?)
                    WHERE scope = '合并' AND value IS NOT NULL
                      AND available_at IS NOT NULL
                      AND std_item IN {items}
                    QUALIFY row_number() OVER (
                        PARTITION BY security_id, report_date, std_item, available_at
                        ORDER BY CASE COALESCE(accounting_standard, 'CAS')
                                     WHEN 'CAS' THEN 0
                                     WHEN 'CAS_SOURCE_DIFF' THEN 1
                                     WHEN 'CAS_RESTATED' THEN 2
                                     WHEN 'UNKNOWN' THEN 3
                                     WHEN 'IFRS' THEN 4
                                     ELSE 3
                                 END ASC,
                                 CASE WHEN source = 'sina' THEN 0 ELSE 1 END ASC,
                                 version_seen_at DESC
                    ) = 1""",
                [_parquets("financials", "2012")],
            ).df()
    else:
        df = fin_df.copy()
        if "val" not in df.columns and "value" in df.columns:
            df = df.rename(columns={"value": "val"})
        if "scope" in df.columns:
            df = df[df["scope"].eq("合并")]
        df = df[df["val"].notna() & df["std_item"].isin(items)].copy()
        for col, default in (
            ("version_seen_at", pd.NaT),
            ("pit_evidence", "CURRENT_TABLE"),
            ("accounting_standard", "CAS"),
            ("source", "sina"),
            ("asset_class", "NON_FIN"),
        ):
            if col not in df.columns:
                df[col] = default

    from invest.modules.data.financials import STANDARD_PRIORITY

    df = df[df["security_id"].isin(ids)].copy()
    shape = (len(days), len(ids))
    if df.empty:
        nan_mat = np.full(shape, np.nan, dtype=np.float64)
        out_empty = {
            k: nan_mat.copy()
            for k in (
                "roe", "roa", "gpa", "ocf_ni", "fcf_a", "accruals", "asset_growth",
                "delta_roe", "leverage", "ni_ttm_raw", "eq_raw", "fcf_ttm_raw",
                "shares_raw", "mktcap", "ep", "bp", "fcf_yield",
            )
        }
        out_empty["is_financial"] = np.array([str(x) in FINANCIAL_INDUSTRIES for x in industries], dtype=bool)
        return out_empty

    df["report_date"] = pd.to_datetime(df["report_date"]).dt.normalize()
    if "avail_day" in df.columns and "available_at" not in df.columns:
        df["avail_day"] = pd.to_datetime(df["avail_day"]).dt.tz_localize(None).dt.normalize()
        keep_pit = pd.Series(True, index=df.index)
    else:
        df = df[df["available_at"].notna()].copy()
        avail_ts = pd.to_datetime(df["available_at"], utc=True).dt.tz_convert(BJ)
        seen_ts = pd.to_datetime(df["version_seen_at"], utc=True, errors="coerce").dt.tz_convert(BJ)
        # 若为非 CURRENT_TABLE 的历史观测行，需满足版本观测时间不晚于对应公告日收盘前（无未来版本混用）
        keep_pit = df["pit_evidence"].eq("CURRENT_TABLE") | seen_ts.isna() | (seen_ts <= avail_ts + pd.Timedelta(hours=15))
        df = df.loc[keep_pit].copy()
        df["avail_day"] = avail_ts.loc[keep_pit].dt.tz_localize(None).dt.normalize()
    df = df[df["avail_day"].notna()].copy()
    df["val"] = df["val"].astype(np.float64)
    df["_std_rank"] = df["accounting_standard"].fillna("CAS").map(lambda s: STANDARD_PRIORITY.get(str(s), 3))
    df["_src_rank"] = (df["source"] != "sina").astype(int)
    # 同证券同报告期同科目优先 CAS 与主源，保留各不同公告日 avail_day 版本
    df = (
        df.sort_values(["security_id", "report_date", "std_item", "avail_day", "_std_rank", "_src_rank", "version_seen_at"],
                       ascending=[True, True, True, True, True, True, False])
        .drop_duplicates(["security_id", "report_date", "std_item", "avail_day"], keep="last")
        .drop(columns=["_std_rank", "_src_rank"])
    )

    asset_cls_map = (
        df.sort_values("report_date")
        .drop_duplicates("security_id", keep="last")
        .set_index("security_id")["asset_class"]
        .to_dict()
    )
    is_fin_sec = np.array([
        (str(industries[j]) in FINANCIAL_INDUSTRIES)
        or (asset_cls_map.get(sid) in ("BANK", "INSURER"))
        for j, sid in enumerate(ids)
    ], dtype=bool)

    # 保留同一 (security_id, report_date) 下的全部公告日修订截面，同一报告期内按公告日顺序补齐未修订字段
    piv = df.pivot_table(index=["security_id", "report_date", "avail_day"], columns="std_item", values="val", aggfunc="last")
    piv = piv.reindex(columns=list(items)).sort_index()
    piv = piv.groupby(level=[0, 1], sort=False).ffill()

    piv_df = piv.reset_index()
    sec_to_num = {s: i for i, s in enumerate(ids)}
    piv_df["_sec_num"] = piv_df["security_id"].map(sec_to_num).astype(np.int64)
    piv_df["_rep_ns"] = piv_df["report_date"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    piv_df["_av_ns"] = piv_df["avail_day"].to_numpy(dtype="datetime64[ns]").view(np.int64)

    flows = ["revenue", "cost_of_goods_sold", "net_income_parent", "operating_cash_flow", "capital_expenditure", "eps_basic"]
    lookup_cols = flows + ["total_assets", "equity_parent"]
    right_df = (
        piv_df[["_sec_num", "_rep_ns", "_av_ns"] + lookup_cols]
        .sort_values("_av_ns", kind="mergesort")
        .reset_index(drop=True)
    )

    def _asof_lookup(target_rep: pd.DatetimeIndex, cols: list[str]) -> np.ndarray:
        t_ns = pd.DatetimeIndex(target_rep).to_numpy(dtype="datetime64[ns]").view(np.int64)
        left = pd.DataFrame({
            "_orig": np.arange(len(piv_df), dtype=np.int64),
            "_sec_num": piv_df["_sec_num"].to_numpy(),
            "_rep_ns": t_ns,
            "_av_ns": piv_df["_av_ns"].to_numpy(),
        }).sort_values("_av_ns", kind="mergesort")
        merged = pd.merge_asof(
            left,
            right_df[["_sec_num", "_rep_ns", "_av_ns"] + cols],
            on="_av_ns",
            by=["_sec_num", "_rep_ns"],
            direction="backward",
        ).sort_values("_orig")
        return merged[cols].to_numpy(dtype=np.float64)

    rep_idx = pd.DatetimeIndex(piv_df["report_date"])
    prior_rep = rep_idx - pd.DateOffset(years=1)
    annual_rep = pd.to_datetime((rep_idx.year - 1).astype(str) + "-12-31")
    prior2_rep = rep_idx - pd.DateOffset(years=2)
    annual2_rep = pd.to_datetime((rep_idx.year - 2).astype(str) + "-12-31")
    is_q4 = np.asarray(rep_idx.month == 12)

    cur_flows = piv_df[flows].to_numpy(dtype=np.float64)
    prior_flows = _asof_lookup(prior_rep, flows)
    annual_flows = _asof_lookup(annual_rep, flows)
    ttm_vals = np.where(is_q4[:, None], cur_flows, cur_flows + annual_flows - prior_flows)
    for k, col in enumerate(flows):
        piv_df[col + "_ttm"] = ttm_vals[:, k]

    prior_bs = _asof_lookup(prior_rep, ["net_income_parent", "total_assets", "equity_parent"])
    ni_prior_q = prior_bs[:, 0]
    ta_prev = prior_bs[:, 1]
    p_eq = prior_bs[:, 2]
    ni_prior2_q = _asof_lookup(prior2_rep, ["net_income_parent"])[:, 0]
    ni_ann2_q = _asof_lookup(annual2_rep, ["net_income_parent"])[:, 0]
    ni_prev_ttm = np.where(is_q4, ni_prior_q, ni_prior_q + ni_ann2_q - ni_prior2_q)

    ta = piv_df["total_assets"].to_numpy(dtype=np.float64)
    eq = piv_df["equity_parent"].to_numpy(dtype=np.float64)
    ni_ttm = piv_df["net_income_parent_ttm"].to_numpy(dtype=np.float64)
    ocf_ttm = piv_df["operating_cash_flow_ttm"].to_numpy(dtype=np.float64)
    capex_ttm = np.abs(piv_df["capital_expenditure_ttm"].to_numpy(dtype=np.float64))
    rev_ttm = piv_df["revenue_ttm"].to_numpy(dtype=np.float64)
    cogs_ttm = piv_df["cost_of_goods_sold_ttm"].to_numpy(dtype=np.float64)
    fcf_ttm = ocf_ttm - capex_ttm

    with np.errstate(divide="ignore", invalid="ignore"):
        roe_now = np.where(eq > 0, ni_ttm / eq, np.nan)
        roe_prev = np.where(p_eq > 0, ni_prev_ttm / p_eq, np.nan)

    # 全周期历史股本校准：计算送转股日历复权倍数 + 面值固定缩放 / 借壳向后递推（严禁用 |NI/EPS| 覆盖 CDR）
    if actions is None:
        actions = _load_actions()
    share_actions = actions[
        actions["security_id"].isin(ids)
        & (actions["shares"] > 0)
        & (actions["ex_date"] >= pd.Timestamp("2012-01-01"))
        & (actions["ex_date"] <= days[-1])
    ][["security_id", "ex_date", "shares"]].copy()

    ext_cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    ext_days = ext_cal[(ext_cal >= pd.Timestamp("2012-01-01")) & (ext_cal <= days[-1])] if len(days) > 0 else pd.DatetimeIndex([])
    if len(ext_days) > 0:
        share_actions = share_actions[share_actions["ex_date"] <= ext_days[-1]]
    else:
        share_actions = share_actions.iloc[0:0]
    split_mult_ext = np.ones((max(len(ext_days), 1), len(ids)), dtype=np.float64)
    if not share_actions.empty and len(ext_days) > 0:
        sr = np.clip(ext_days.searchsorted(share_actions["ex_date"]), 0, len(ext_days) - 1)
        sc_idx = ids.get_indexer(share_actions["security_id"])
        ok = sc_idx >= 0
        np.multiply.at(split_mult_ext, (sr[ok], sc_idx[ok]), 1.0 + share_actions["shares"].to_numpy()[ok])
    cum_split_ext = np.cumprod(split_mult_ext, axis=0)
    if len(ext_days) > 0 and len(days) > 0:
        d_ext_pos = ext_days.searchsorted(days, side="right") - 1
        cum_split_days = np.where(
            (d_ext_pos >= 0)[:, None],
            cum_split_ext[np.clip(d_ext_pos, 0, len(ext_days) - 1)],
            1.0,
        )
    else:
        cum_split_days = np.ones(shape, dtype=np.float64)

    share_cap = piv_df["share_capital_amount"].to_numpy(dtype=np.float64)
    eps_ttm = piv_df["eps_basic_ttm"].to_numpy(dtype=np.float64)
    sec_num_arr = piv_df["_sec_num"].to_numpy()
    if len(ext_days) > 0:
        rep_ext_pos_all = ext_days.searchsorted(rep_idx, side="right") - 1
        avail_ext_pos_all = ext_days.searchsorted(pd.DatetimeIndex(piv_df["avail_day"]), side="right") - 1
    else:
        rep_ext_pos_all = np.full(len(piv_df), -1, dtype=np.int64)
        avail_ext_pos_all = np.full(len(piv_df), -1, dtype=np.int64)

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_imp_ratio = np.abs(ni_ttm / eps_ttm) / share_cap
    valid_imp = np.isfinite(raw_imp_ratio) & (np.abs(eps_ttm) >= 0.02) & (np.abs(ni_ttm) > 1e7) & (raw_imp_ratio > 0)
    imp_df = pd.DataFrame({"sec_num": sec_num_arr, "imp_ratio": np.where(valid_imp, raw_imp_ratio, np.nan)})
    hist_med_map = imp_df.groupby("sec_num")["imp_ratio"].median().to_dict()

    tq_snaps = _load_tencent_shares_by_dt(str(days[-1].date())) if len(days) > 0 else []
    tq_latest_map: dict[str, float] = tq_snaps[-1][1] if tq_snaps else {}

    def _cum_split_at(ext_pos: np.ndarray, sec_col: np.ndarray) -> np.ndarray:
        if len(ext_days) == 0:
            return np.ones(len(ext_pos), dtype=np.float64)
        safe = np.clip(ext_pos, 0, len(ext_days) - 1)
        vals = cum_split_ext[safe, sec_col]
        return np.where(ext_pos >= 0, vals, 1.0)

    shares_rep_calibrated = share_cap.copy()
    rep_split_base_arr = _cum_split_at(rep_ext_pos_all, sec_num_arr)
    avail_split_arr = _cum_split_at(avail_ext_pos_all, sec_num_arr)
    ni_ytd_arr = piv_df["net_income_parent"].to_numpy(dtype=np.float64)
    eps_ytd_arr = piv_df["eps_basic"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        imp_ytd = np.where(
            np.isfinite(ni_ytd_arr) & np.isfinite(eps_ytd_arr) & (np.abs(eps_ytd_arr) >= 0.01) & (np.abs(ni_ytd_arr) > 5e6),
            np.abs(ni_ytd_arr / eps_ytd_arr),
            np.nan,
        )
        imp_ttm_only = np.where(
            np.isfinite(ni_ttm) & np.isfinite(eps_ttm) & (np.abs(eps_ttm) >= 0.02) & (np.abs(ni_ttm) > 1e7),
            np.abs(ni_ttm / eps_ttm),
            np.nan,
        )
        imp_shares_all = np.where(np.isfinite(imp_ytd), imp_ytd, imp_ttm_only)

    row_groups: dict[int, np.ndarray] = {}
    for sec_num_val, grp_idx in piv_df.groupby("_sec_num", sort=False).groups.items():
        row_groups[int(sec_num_val)] = np.asarray(list(grp_idx), dtype=np.int64)

    for j, sid in enumerate(ids):
        idxs = row_groups.get(j)
        if idxs is None or len(idxs) == 0:
            continue
        code = str(codes[j]) if codes is not None else ""
        tq_val = tq_latest_map.get(code)
        h_med = float(hist_med_map.get(j, np.nan))
        sc_sub = share_cap[idxs]
        valid_sc = np.isfinite(sc_sub) & (sc_sub > 0)
        if not np.any(valid_sc):
            continue

        last_pos = idxs[valid_sc][-1]
        sc_last = float(share_cap[last_pos])
        r_ext_last = int(rep_ext_pos_all[last_pos])
        a_ext_last = int(avail_ext_pos_all[last_pos])
        if len(ext_days) > 0:
            ca_rep = float(cum_split_ext[-1, j] / max(float(cum_split_ext[r_ext_last, j]) if r_ext_last >= 0 else 1.0, 1e-12))
            ca_avail = float(cum_split_ext[-1, j] / max(float(cum_split_ext[a_ext_last, j]) if a_ext_last >= 0 else 1.0, 1e-12))
        else:
            ca_rep = 1.0
            ca_avail = 1.0

        use_avail_base = False
        if tq_val and sc_last > 0:
            err_rep = abs(tq_val / (sc_last * ca_rep) - 1.0)
            err_avail = abs(tq_val / (sc_last * ca_avail) - 1.0)
            if (ca_rep > 1.02 * ca_avail) and (err_avail <= 0.03) and (err_avail + 0.05 < err_rep):
                use_avail_base = True
        ca_last = ca_avail if use_avail_base else ca_rep

        rat = float(tq_val / (sc_last * max(ca_last, 1e-12))) if (tq_val and sc_last > 0) else 1.0
        is_par = bool(tq_val and sc_last > 0) and (
            rat > 100.0
            or rat < 0.25
            or (abs(rat - round(rat)) / max(rat, 1e-9) < 0.005 and round(rat) in (4, 5, 10))
        )
        in_strong_band = (rat > 1.30 or rat < 0.70)
        in_mid_band = (0.70 <= rat < 0.80) or (1.25 < rat <= 1.30)
        h_med_matches_dir = np.isfinite(h_med) and ((rat < 0.80 and h_med < 0.83) or (rat > 1.25 and h_med > 1.20))
        is_rev_merger = bool(tq_val and sc_last > 0) and (not is_par) and (in_strong_band or (in_mid_band and h_med_matches_dir))

        # 纯 PIT 识别“报告日后、公告日前送转已被当期财报股本吸收”（普通股要求跳变幅度紧贴 sp_gap，防止 300317/300778 等增发/转债误判）
        prev_valid_sc = np.nan
        for pos_i in idxs:
            sc_i = float(share_cap[pos_i])
            if not (np.isfinite(sc_i) and sc_i > 0):
                continue
            sp_gap = avail_split_arr[pos_i] / max(rep_split_base_arr[pos_i], 1e-12)
            if (avail_ext_pos_all[pos_i] > rep_ext_pos_all[pos_i]) and (sp_gap > 1.02) and np.isfinite(prev_valid_sc):
                sc_rat_i = sc_i / prev_valid_sc
                if is_rev_merger:
                    absorbed = sc_rat_i >= 1.0 + (sp_gap - 1.0) * 0.80
                elif sp_gap >= 1.20:
                    absorbed = abs(sc_rat_i / sp_gap - 1.0) <= 0.06
                else:
                    imp_i = float(imp_shares_all[pos_i])
                    exact_split = abs(sc_rat_i / sp_gap - 1.0) <= 0.005
                    imp_ok = (
                        np.isfinite(imp_i)
                        and abs(imp_i / sc_i - 1.0) <= 0.05
                        and (imp_i / prev_valid_sc) >= sp_gap * 0.95
                    )
                    absorbed = (sc_rat_i >= 1.0 + (sp_gap - 1.0) * 0.80) and (exact_split or imp_ok)
                if absorbed:
                    rep_split_base_arr[pos_i] = avail_split_arr[pos_i]
            prev_valid_sc = sc_i

        if use_avail_base:
            post_mask = (avail_ext_pos_all[idxs] > rep_ext_pos_all[idxs]) & (
                avail_split_arr[idxs] > rep_split_base_arr[idxs] * 1.02
            )
            rep_split_base_arr[idxs[post_mask]] = avail_split_arr[idxs[post_mask]]

        if tq_val and sc_last > 0:
            if is_par:
                shares_rep_calibrated[idxs] = sc_sub * rat
            elif is_rev_merger:
                # 借壳/实收资本口径偏差：以腾讯终值除末期送转为锚点，沿唯一报告期向后/向前精确递推
                sub_reps = piv_df.loc[idxs, "report_date"].to_numpy()
                uniq_reps, uniq_inv = np.unique(sub_reps, return_inverse=True)
                sc_u = np.full(len(uniq_reps), np.nan, dtype=np.float64)
                cum_sp_u = np.ones(len(uniq_reps), dtype=np.float64)
                imp_u = np.full(len(uniq_reps), np.nan, dtype=np.float64)
                for u_i, idx_r in enumerate(idxs):
                    ui = int(uniq_inv[u_i])
                    if np.isfinite(share_cap[idx_r]) and share_cap[idx_r] > 0:
                        sc_u[ui] = float(share_cap[idx_r])
                    cum_sp_u[ui] = float(rep_split_base_arr[idx_r])
                    if np.isfinite(imp_shares_all[idx_r]):
                        imp_u[ui] = float(imp_shares_all[idx_r])

                sh_u = np.full(len(uniq_reps), np.nan, dtype=np.float64)
                valid_u = np.where(np.isfinite(sc_u) & (sc_u > 0))[0]
                if len(valid_u) > 0:
                    last_u = int(valid_u[-1])
                    sh_u[last_u] = float(tq_val / max(ca_last, 1e-12))
                    for k in range(last_u + 1, len(uniq_reps)):
                        sp_k = cum_sp_u[k] / max(cum_sp_u[k - 1], 1e-12)
                        sh_u[k] = sh_u[k - 1] * sp_k
                    for k in range(last_u, 0, -1):
                        sp_k = cum_sp_u[k] / max(cum_sp_u[k - 1], 1e-12)
                        sc_c, sc_p = sc_u[k], sc_u[k - 1]
                        floor_k = sc_p if (rat >= 1.0 and np.isfinite(sc_p) and sc_p > 0) else 1e4
                        if not (np.isfinite(sc_c) and sc_c > 0 and np.isfinite(sc_p) and sc_p > 0):
                            sh_u[k - 1] = max(sh_u[k] / max(sp_k, 1e-12), 1e4)
                        elif sp_k > 1.05 and abs(sc_c / (sc_p * sp_k) - 1.0) < 0.15:
                            sh_u[k - 1] = max(sh_u[k] / sp_k, floor_k)
                        elif 0.90 <= (sc_c / sc_p) <= 2.50:
                            delta_sc = (sc_c - sc_p) if sp_k <= 1.05 else 0.0
                            cand_sub = sh_u[k] / max(sp_k, 1e-12) - delta_sc
                            # 若无送转下 sc 发生 >15% 剧变但前一期 |NI/EPS| 仍紧贴 sh_u[k]（纯实收资本记账跳变如 600179 2021），不扣 delta_sc
                            if (
                                sp_k <= 1.05
                                and abs(delta_sc) / sc_p > 0.15
                                and np.isfinite(imp_u[k - 1])
                                and imp_u[k - 1] > 0
                                and abs(sh_u[k] / imp_u[k - 1] - 1.0) < 0.12
                                and abs(cand_sub / imp_u[k - 1] - 1.0) > 0.25
                            ):
                                cand_sub = sh_u[k] / max(sp_k, 1e-12)
                            sh_u[k - 1] = max(cand_sub, floor_k)
                        else:
                            sh_u[k - 1] = max(sh_u[k] / max(sp_k, 1e-12), floor_k)
                    shares_rep_calibrated[idxs] = sh_u[uniq_inv]
            else:
                # 末期送转已完成但最新几期财报股本仍停留在工商变更前原值（如 603709 2026-07-23 10转3 后三季报仍报 1.26 亿），仅补齐送转后未放大行
                if len(ext_days) > 0 and not share_actions.empty:
                    sa_sec = share_actions[(share_actions["security_id"] == sid) & (share_actions["shares"] > 0.05)]
                    if not sa_sec.empty:
                        ex_last_row = sa_sec.sort_values("ex_date").iloc[-1]
                        ex_last_ts = pd.Timestamp(ex_last_row["ex_date"])
                        sp_last = 1.0 + float(ex_last_row["shares"])
                        rep_dates_s = pd.to_datetime(piv_df.loc[idxs, "report_date"])
                        rep_last_ts = pd.Timestamp(piv_df.loc[last_pos, "report_date"])
                        pre_mask = (rep_dates_s < ex_last_ts).to_numpy() & valid_sc
                        if rep_last_ts >= ex_last_ts and np.any(pre_mask) and abs(rat / sp_last - 1.0) < 0.05:
                            sc_pre = float(share_cap[idxs[pre_mask][-1]])
                            if sc_pre > 0 and (sc_last / sc_pre) < 1.0 + (sp_last - 1.0) * 0.50:
                                unscaled_after = (rep_dates_s >= ex_last_ts).to_numpy() & valid_sc & (
                                    (sc_sub / sc_pre) < 1.0 + (sp_last - 1.0) * 0.50
                                )
                                shares_rep_calibrated[idxs[unscaled_after]] = sc_sub[unscaled_after] * rat
        elif np.isfinite(h_med) and (h_med > 1.25 or h_med < 0.80):
            shares_rep_calibrated[idxs] = sc_sub * h_med

    with np.errstate(divide="ignore", invalid="ignore"):
        piv_df["roe"] = roe_now
        piv_df["roa"] = np.where(ta > 0, ni_ttm / ta, np.nan)
        piv_df["gpa"] = np.where((ta > 0) & np.isfinite(rev_ttm) & np.isfinite(cogs_ttm), (rev_ttm - cogs_ttm) / ta, np.nan)
        piv_df["ocf_ni"] = np.where(ni_ttm > 0, ocf_ttm / ni_ttm, np.nan)
        piv_df["fcf_a"] = np.where(ta > 0, fcf_ttm / ta, np.nan)
        piv_df["accruals"] = np.where(ta > 0, (ni_ttm - ocf_ttm) / ta, np.nan)
        piv_df["asset_growth"] = np.where(ta_prev > 0, ta / ta_prev - 1.0, np.nan)
        piv_df["delta_roe"] = roe_now - roe_prev
        piv_df["leverage"] = np.where(ta > 0, piv_df["total_liabilities"].to_numpy(dtype=np.float64) / ta, np.nan)
        piv_df["ni_ttm_raw"] = ni_ttm
        piv_df["eq_raw"] = eq
        piv_df["fcf_ttm_raw"] = fcf_ttm
        piv_df["shares_rep"] = shares_rep_calibrated
        piv_df["rep_split_base"] = rep_split_base_arr

    # 同证券按公告日推进：防止新报已披露后再修订旧报告期时把有效截面回退到旧期，同时完整保留当前报告期的多次公告修订
    piv_flat = piv_df.sort_values(["security_id", "avail_day", "report_date"], kind="mergesort")
    piv_flat = piv_flat[piv_flat["report_date"] >= piv_flat.groupby("security_id", sort=False)["report_date"].cummax()].copy()
    piv_flat = piv_flat.drop_duplicates(["security_id", "avail_day"], keep="last")
    day_pos = days.searchsorted(piv_flat["avail_day"])
    valid_pos = day_pos < len(days)
    piv_flat = piv_flat.loc[valid_pos].copy()
    if piv_flat.empty:
        nan_mat = np.full(shape, np.nan, dtype=np.float64)
        out_empty = {
            k: nan_mat.copy()
            for k in (
                "roe", "roa", "gpa", "ocf_ni", "fcf_a", "accruals", "asset_growth",
                "delta_roe", "leverage", "ni_ttm_raw", "eq_raw", "fcf_ttm_raw",
                "shares_raw", "mktcap", "ep", "bp", "fcf_yield",
            )
        }
        out_empty["is_financial"] = is_fin_sec
        return out_empty
    piv_flat["day_idx"] = day_pos[valid_pos]
    piv_flat = piv_flat.sort_values(["security_id", "day_idx", "report_date"], kind="mergesort").drop_duplicates(["security_id", "day_idx"], keep="last")
    piv_flat = piv_flat.reset_index(drop=True)

    rr = piv_flat["day_idx"].to_numpy()
    cc = ids.get_indexer(piv_flat["security_id"])

    # 严格整行切换：仅对报告索引 row_id 做前向填充，杜绝新报告缺项沿用上期旧因子！
    mat_id = np.full(shape, np.nan, dtype=np.float64)
    mat_id[rr, cc] = np.arange(1, len(piv_flat) + 1, dtype=np.float64)
    active_id_f = pd.DataFrame(mat_id).ffill().to_numpy(copy=True)
    has_rep = np.isfinite(active_id_f)
    active_id = np.where(has_rep, active_id_f, 0.0).astype(np.int64)

    fields = [
        "roe", "roa", "gpa", "ocf_ni", "fcf_a", "accruals", "asset_growth",
        "delta_roe", "leverage", "ni_ttm_raw", "eq_raw", "fcf_ttm_raw", "shares_rep", "rep_split_base",
    ]
    out: dict[str, np.ndarray] = {}
    for f in fields:
        arr_1d = np.concatenate([[np.nan], piv_flat[f].to_numpy(dtype=np.float64)])
        out[f] = arr_1d[active_id]

    # 对报告日之后发生的送转股/配股逐日等比放大股本，并在腾讯快照可用区间对齐实时股数
    rep_base = out.pop("rep_split_base")
    shares_rep = out.pop("shares_rep")
    with np.errstate(divide="ignore", invalid="ignore"):
        shares_mat = shares_rep * np.where(rep_base > 0, cum_split_days / rep_base, 1.0)
    if tq_snaps and codes is not None:
        code_list = [str(c) for c in codes]
        for dt_ts, sh_map in tq_snaps:
            t_start = int(days.searchsorted(dt_ts))
            if t_start >= len(days):
                continue
            tq_row = np.array([sh_map.get(c, np.nan) for c in code_list], dtype=np.float64)
            ok_tq = np.isfinite(tq_row) & (tq_row > 0)
            shares_mat[t_start:, ok_tq] = tq_row[None, ok_tq]
    out["shares_raw"] = shares_mat

    with np.errstate(divide="ignore", invalid="ignore"):
        mktcap = raw_close * out["shares_raw"]
        out["mktcap"] = np.where(mktcap > 0, mktcap, np.nan)
        out["ep"] = np.where(out["mktcap"] > 0, out["ni_ttm_raw"] / out["mktcap"], np.nan)
        out["bp"] = np.where(out["mktcap"] > 0, out["eq_raw"] / out["mktcap"], np.nan)
        out["fcf_yield"] = np.where(out["mktcap"] > 0, out["fcf_ttm_raw"] / out["mktcap"], np.nan)

    # 同控并购追溯重述导致单期 EP>50% 的异常行统一置空，禁止误入低估值排名
    bad_ep = np.isfinite(out["ep"]) & (out["ep"] > 0.50)
    if np.any(bad_ep):
        out["ep"] = np.where(bad_ep, np.nan, out["ep"])
        out["bp"] = np.where(bad_ep, np.nan, out["bp"])
        out["fcf_yield"] = np.where(bad_ep, np.nan, out["fcf_yield"])

    # 金融股排除工业现金流与毛利应计科目
    for col in ("ocf_ni", "gpa", "accruals", "fcf_a", "fcf_yield"):
        out[col][:, is_fin_sec] = np.nan
    out["is_financial"] = is_fin_sec
    return out


def _cs_rank(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = np.where(mask & np.isfinite(mat), mat, np.nan)
    return pd.DataFrame(masked).rank(axis=1, pct=True).to_numpy()


def _cs_rank_cash(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """低波现金流打分排名：对齐 alpha_rules._rank(style='cash')，缺项在合格池内按中性 0.5 填充。"""
    masked = np.where(mask & np.isfinite(mat), mat, np.nan)
    cnt = np.sum(np.isfinite(masked), axis=1, keepdims=True)
    ranks = (pd.DataFrame(masked).rank(axis=1, method="first").to_numpy() - 1.0) / np.maximum(cnt - 1.0, 1.0)
    ranks = np.where(mask & np.isfinite(ranks), ranks, np.where(mask, 0.5, np.nan))
    return np.where(cnt >= 50, ranks, np.nan)


def _make_buffered_weights(
    score: np.ndarray,
    pool: np.ndarray,
    industries: np.ndarray,
    hold_step: int,
    top_k: int,
    buffer_mult: float,
    sector_cap: int | None = None,
    exposure: np.ndarray | None = None,
    start_idx: int = 120,
) -> np.ndarray:
    n_days, n_sec = score.shape
    weights = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    current_held: list[int] = []
    buf_rank = int(round(top_k * buffer_mult))

    for t in range(start_idx, n_days - 1, hold_step):
        valid = pool[t] & np.isfinite(score[t])
        cand_idx = np.where(valid)[0]
        if len(cand_idx) == 0:
            weights[t] = np.zeros(n_sec)
            current_held = []
            continue
        order = cand_idx[np.argsort(-score[t, cand_idx])]
        rank_of = {int(j): r + 1 for r, j in enumerate(order)}

        selected: list[int] = []
        sec_cnt: dict[str, int] = {}

        def can_add(j: int) -> bool:
            if sector_cap is None:
                return True
            ind = str(industries[j])
            return sec_cnt.get(ind, 0) < sector_cap

        def add(j: int) -> None:
            selected.append(j)
            ind = str(industries[j])
            sec_cnt[ind] = sec_cnt.get(ind, 0) + 1

        kept = [j for j in current_held if j in rank_of and rank_of[j] <= buf_rank]
        kept.sort(key=lambda j: rank_of[j])
        for j in kept:
            if len(selected) >= top_k:
                break
            if can_add(j):
                add(j)

        for j in order:
            jj = int(j)
            if len(selected) >= top_k:
                break
            if jj in selected:
                continue
            if can_add(jj):
                add(jj)

        current_held = selected
        exp_t = 1.0 if exposure is None else float(np.clip(exposure[t], 0.0, 1.0))
        row = np.zeros(n_sec)
        if selected and exp_t > 0:
            # 单股权重硬上限为 exp_t / top_k，候选池不足 top_k 时剩余仓位留作现金，杜绝单股 100% 满仓押注
            w_each = exp_t / max(top_k, len(selected))
            for j in selected:
                row[j] = w_each
        weights[t] = row
    return weights


def _backtest_weights(
    panel: dict,
    target_weights: np.ndarray,
    buy_cost: float = 0.0012,
    sell_cost: float = 0.0023,
    delay: int = 1,
    take_profit: float | None = None,
    stop_loss: float | None = None,
    return_open_nav: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    days = panel["days"]
    adj_open = panel["adj_open"]
    adj_close = panel["adj_close"]
    tradable = panel["tradable"]
    lim_up = panel["at_limit_up_open"]
    lim_dn = panel["at_limit_dn_open"]

    n_days, n_sec = adj_close.shape
    nav = np.ones(n_days, dtype=np.float64)
    open_nav = np.ones(n_days, dtype=np.float64)
    shares = np.zeros(n_sec, dtype=np.float64)
    cash = 1.0
    last_price = np.full(n_sec, np.nan, dtype=np.float64)
    entry_price = np.full(n_sec, np.nan, dtype=np.float64)

    has_signal = np.any(np.isfinite(target_weights), axis=1)
    active_target = np.zeros(n_sec, dtype=np.float64)
    pending_mask = np.zeros(n_sec, dtype=bool)
    forced_exit_next = np.zeros(n_sec, dtype=bool)

    for t in range(n_days):
        op_t = adj_open[t]
        cl_t = adj_close[t]
        tr_t = tradable[t]
        valid_cl = np.isfinite(cl_t) & (cl_t > 0)
        mark_open = np.where(tr_t & np.isfinite(op_t) & (op_t > 0), op_t, last_price)

        held_before = shares > 0
        open_nav[t] = cash + (float(np.sum(shares[held_before] * mark_open[held_before])) if np.any(held_before) else 0.0)

        sig_idx = t - delay
        if sig_idx >= 0 and has_signal[sig_idx]:
            w = np.nan_to_num(target_weights[sig_idx], nan=0.0)
            w = np.clip(w, 0.0, 1.0)
            s_w = w.sum()
            if s_w > 1.0:
                w = w / s_w
            active_target = w
            pending_mask = (w > 1e-6) | (shares > 0)

        if np.any(forced_exit_next):
            exit_mask = forced_exit_next & (shares > 0)
            active_target[exit_mask] = 0.0
            pending_mask[exit_mask] = True
            forced_exit_next[:] = False

        if np.any(pending_mask):
            held = shares > 0
            port_val = cash + float(np.sum(shares[held] * mark_open[held]))
            if port_val > 0:
                target_val = active_target * port_val
                curr_val = np.where(held, shares * mark_open, 0.0)
                diff_val = target_val - curr_val

                # 已基本对齐的标的结束挂单
                settled = pending_mask & (np.abs(diff_val) <= 1e-6) & (~((active_target == 0.0) & held))
                pending_mask[settled] = False

                any_sell_blocked = False
                sell_idx = np.where(pending_mask & held & (diff_val < -1e-6))[0]
                for j in sell_idx:
                    if (not tr_t[j]) or lim_dn[t, j] or (not np.isfinite(op_t[j])) or op_t[j] <= 0:
                        any_sell_blocked = True
                        continue
                    sell_amt = min(-diff_val[j], shares[j] * op_t[j])
                    shares[j] = max(0.0, shares[j] - sell_amt / op_t[j])
                    if active_target[j] <= 1e-9 or shares[j] * op_t[j] < 1e-7:
                        shares[j] = 0.0
                        entry_price[j] = np.nan
                    cash += sell_amt * (1.0 - sell_cost)
                    pending_mask[j] = False

                buy_idx = np.where(pending_mask & (diff_val > 1e-6))[0]
                if len(buy_idx) > 0 and cash > 1e-7:
                    executable = [
                        (j, diff_val[j]) for j in buy_idx
                        if tr_t[j] and (not lim_up[t, j]) and np.isfinite(op_t[j]) and op_t[j] > 0
                    ]
                    want_total = sum(v for _, v in executable)
                    if want_total > 0:
                        scale = min(1.0, cash / (want_total * (1.0 + buy_cost)))
                        for j, want_v in executable:
                            buy_amt = want_v * scale
                            if buy_amt > 1e-7:
                                old_sh = shares[j]
                                new_sh = buy_amt / op_t[j]
                                if old_sh <= 0 or not np.isfinite(entry_price[j]):
                                    entry_price[j] = op_t[j]
                                else:
                                    entry_price[j] = (old_sh * entry_price[j] + buy_amt) / (old_sh + new_sh)
                                shares[j] = old_sh + new_sh
                                cash -= buy_amt * (1.0 + buy_cost)
                            if (not any_sell_blocked) and scale >= 0.9999:
                                pending_mask[j] = False

        last_price = np.where(valid_cl, cl_t, last_price)
        held = shares > 0
        stock_val = float(np.sum(shares[held] * last_price[held])) if np.any(held) else 0.0
        nav[t] = cash + stock_val

        if (take_profit is not None or stop_loss is not None) and np.any(held):
            chk = held & valid_cl & np.isfinite(entry_price) & (entry_price > 0)
            if np.any(chk):
                ret_entry = cl_t[chk] / entry_price[chk] - 1.0
                hit = np.zeros(len(ret_entry), dtype=bool)
                if take_profit is not None:
                    hit |= (ret_entry >= take_profit - 1e-12)
                if stop_loss is not None:
                    hit |= (ret_entry <= -stop_loss + 1e-12)
                if np.any(hit):
                    forced_exit_next[np.where(chk)[0][hit]] = True

    nav_s = pd.Series(nav, index=days)
    if return_open_nav:
        return nav_s, pd.Series(open_nav, index=days)
    return nav_s


def _compute_clean_alpha_navs(
    p: dict,
    fin: dict,
    *,
    combo_start: pd.Timestamp | None = None,
    phase_offsets: tuple[int, ...] = (0,),
) -> dict[str, pd.Series]:
    """用干净面板精确重算全部 9 条实证选股规则与五项基本面纯股组合。

    允许波动率/均线窗口容忍正常停牌缺日（min_periods=12/35），避免早年 1 日股东大会停牌令整段 60 日波动率失效；
    支持多调仓相位（phase_offsets）等权错峰合成，消除单一起始相位运气。
    """
    adj = pd.DataFrame(p["adj_close"])
    ret = adj.pct_change(fill_method=None)
    ret_np = ret.to_numpy()
    adj_np = p["adj_close"]

    amt_trad = np.where(p["tradable"], p["amt"], 0.0)
    amt20 = pd.DataFrame(amt_trad).rolling(20, min_periods=12).mean().to_numpy()
    vol20 = ret.rolling(20, min_periods=12).std().to_numpy()
    vol60 = ret.rolling(60, min_periods=35).std().to_numpy()

    ma20 = adj.rolling(20, min_periods=12).mean().to_numpy()
    ma60 = adj.rolling(60, min_periods=35).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = (p["adj_high"] - p["adj_low"]) / np.maximum(adj_np, 1e-6)
        amp20 = pd.DataFrame(amp).rolling(20, min_periods=12).mean().to_numpy()
        gap20 = np.abs(adj_np / ma20 - 1.0)
        turn_daily = np.where(fin["shares_raw"] > 0, p["vol"] / fin["shares_raw"], np.nan)
    pos60 = pd.DataFrame((ret_np > 0).astype(float)).rolling(60, min_periods=35).mean().to_numpy()
    turn20 = pd.DataFrame(turn_daily).rolling(20, min_periods=12).mean().to_numpy()

    vol_df = pd.DataFrame(np.where(p["tradable"], p["vol"], np.nan))
    v5 = vol_df.rolling(5).mean().to_numpy()
    v20 = vol_df.rolling(20).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        dry_ratio = v5 / v20
        ignite_ratio = p["vol"] / v20
        narrow_ratio = vol20 / vol60
    high10_prev = pd.DataFrame(p["adj_high"]).shift(1).rolling(10).max().to_numpy()
    ma20_slope = ma20 / pd.DataFrame(ma20).shift(5).to_numpy() - 1.0
    ret20 = adj.pct_change(20, fill_method=None).to_numpy()
    bm = p["benchmarks"][["000300", "000905"]].pct_change(20).mean(axis=1).to_numpy()[:, None]
    rs20 = ret20 - bm

    base = p["eligible"] & (p["age"] >= 120) & (amt20 >= 30_000_000)
    b20 = np.sum(base & (adj_np > ma20), axis=1) / np.maximum(np.sum(base & np.isfinite(ma20), axis=1), 1)
    b60 = np.sum(base & (adj_np > ma60), axis=1) / np.maximum(np.sum(base & np.isfinite(ma60), axis=1), 1)

    def smooth_exp(b: np.ndarray, center: float, span: float, floor: float) -> np.ndarray:
        return floor + (1.0 - floor) * np.clip(0.5 + (b - center) / span, 0.0, 1.0)

    ind = p["industries"]
    non_fin = (~fin["is_financial"])[None, :]
    amt_pct = _cs_rank(amt20, base)
    pool_trim40 = base & (p["close"] >= 2.0) & (amt_pct >= 0.40)
    pool_trim20 = base & (amt_pct >= 0.20)
    div_blend = 0.5 * p["div_12m"] + 0.5 * p["div_3y"]

    # 1. 中大盘低波现金流（排除金融股 + 缺项按 0.5 中性排名对齐实时口径）
    p1 = pool_trim40 & non_fin & np.isfinite(vol20)
    sc1 = 0.6 * _cs_rank_cash(-vol20, p1) + 0.2 * _cs_rank_cash(fin["ocf_ni"], p1) + 0.2 * _cs_rank_cash(fin["roe"], p1)

    # 2. 行业分散低波现金流（排除金融股 + 缺项按 0.5 中性排名对齐实时口径）
    p2 = base & (p["close"] >= 2.0) & non_fin & np.isfinite(vol20)
    sc2 = 0.6 * _cs_rank_cash(-vol20, p2) + 0.2 * _cs_rank_cash(fin["ocf_ni"], p2) + 0.2 * _cs_rank_cash(fin["roe"], p2)

    # 3. 纯现金红利低波·平滑风控
    p3 = base & (p["div_12m"] >= 0.03) & (p["div_streak"] >= 1)
    sc3 = 0.5 * _cs_rank(p["div_12m"], p3) + 0.5 * _cs_rank(-vol20, p3)
    exp3 = smooth_exp(b60, center=0.45, span=0.20, floor=0.50)

    # 4. 持续红利低波·低换手
    p4 = base & (p["div_12m"] >= 0.03) & (p["div_streak"] >= 2)
    sc4 = 0.3 * _cs_rank(div_blend, p4) + 0.7 * _cs_rank(-vol60, p4)

    # 5. 纯量价60日低波稳健轮动
    sc5 = 2.0 * _cs_rank(-vol60, pool_trim20) + _cs_rank(-amp20, pool_trim20) + _cs_rank(pos60, pool_trim20) + _cs_rank(-gap20, pool_trim20)
    exp5 = smooth_exp(b20, center=0.35, span=0.40, floor=0.70)

    # 6. 广度门控 VCP 缩量突破（统一要求 MA20 > MA60 对齐实时扫描）
    vcp_mask = (
        base
        & (ma20 > ma60)
        & (ma20_slope > 0)
        & (rs20 >= 0.04)
        & (dry_ratio <= 0.85)
        & (narrow_ratio <= 0.85)
        & (ignite_ratio >= 1.15)
        & (adj_np > high10_prev)
        & (ret_np < 0.075)
        & (~p["at_limit_up_close"])
        & ((adj_np / ma20 - 1.0) <= 0.18)
    )
    vcp_exp = np.where(b20 >= 0.51, 1.0, 0.0)

    # 7. 低换手现金流红利（排除金融股 + 真实股本 + CapEx 不填 0）
    p7 = base & non_fin & (p["div_12m"] >= 0.025) & (p["div_streak"] >= 2) & (fin["ocf_ni"] > 0.75) & (fin["ep"] > 0.04)
    sc7 = (
        0.25 * _cs_rank(div_blend, p7)
        + 0.20 * _cs_rank(fin["fcf_yield"], p7)
        + 0.20 * _cs_rank(-turn20, p7)
        + 0.25 * _cs_rank(-vol60, p7)
        + 0.10 * _cs_rank(fin["roe"], p7)
    )

    # 8. 毛利质量与低应计（排除金融股）
    p8 = pool_trim20 & non_fin & (fin["roe"] > 0.08) & (fin["ocf_ni"] > 0.60) & (fin["leverage"] < 0.75)
    sc8 = (
        0.30 * _cs_rank(fin["gpa"], p8)
        + 0.25 * _cs_rank(-fin["accruals"], p8)
        + 0.25 * _cs_rank(fin["fcf_a"], p8)
        + 0.20 * _cs_rank(-vol60, p8)
    )

    # 9. 财务健康 F 分深度价值（排除金融股 + 严格 TTM-TTM ΔROE + 真实股本）
    p9 = pool_trim20 & non_fin & (fin["roa"] > 0.02) & (fin["ocf_ni"] > 0.80) & (fin["ep"] > 0.04) & (fin["bp"] > 0.40)
    sc9 = (
        0.20 * _cs_rank(fin["ep"], p9)
        + 0.15 * _cs_rank(fin["bp"], p9)
        + 0.15 * _cs_rank(fin["fcf_yield"], p9)
        + 0.15 * _cs_rank(fin["delta_roe"], p9)
        + 0.15 * _cs_rank(-fin["asset_growth"], p9)
        + 0.20 * _cs_rank(-vol60, p9)
    )

    rule_specs: dict[str, tuple] = {
        "lowvol_cash_large@1": (sc1, p1, 10, 8, 3.0, None, None),
        "lowvol_cash_sectorcap@1": (sc2, p2, 10, 8, 3.0, 3, None),
        "dividend_lowvol_smooth@1": (sc3, p3, 10, 10, 2.0, None, exp3),
        "dividend_lowvol_hold@1": (sc4, p4, 15, 10, 3.0, None, None),
        "pv_lowvol_steady@1": (sc5, pool_trim20, 15, 10, 3.0, None, exp5),
        "vcp_breadth_breakout@1": (-dry_ratio, vcp_mask, 10, 10, 1.0, None, vcp_exp),
        "lowturn_fcf_dividend@1": (sc7, p7, 15, 12, 3.0, 2, None),
        "gross_quality_accrual@1": (sc8, p8, 20, 12, 3.0, 3, None),
        "fscore_deep_value@1": (sc9, p9, 20, 12, 3.0, 2, None),
    }

    core_w = {
        "lowvol_cash_large@1": 0.25,
        "lowturn_fcf_dividend@1": 0.25,
        "dividend_lowvol_hold@1": 0.15,
        "gross_quality_accrual@1": 0.20,
        "fscore_deep_value@1": 0.15,
    }
    navs: dict[str, pd.Series] = {}
    open_navs: dict[str, pd.Series] = {}
    offsets = phase_offsets if phase_offsets else (0,)
    for rid, (sc, pl, step, topk, bmult, scap, exp) in rule_specs.items():
        used_offsets = tuple(sorted({int(o) % step for o in offsets}))
        ph_navs: list[pd.Series] = []
        ph_opens: list[pd.Series] = []
        for off in used_offsets:
            w = _make_buffered_weights(
                sc, pl, ind, hold_step=step, top_k=topk, buffer_mult=bmult,
                sector_cap=scap, exposure=exp, start_idx=120 + off,
            )
            if rid == "vcp_breadth_breakout@1":
                nv = _backtest_weights(
                    p, w, buy_cost=0.0012, sell_cost=0.0023, delay=1, take_profit=0.14, stop_loss=0.08
                )
                ph_navs.append(nv)
            elif rid in core_w:
                nv, op_nv = _backtest_weights(p, w, buy_cost=0.0012, sell_cost=0.0023, delay=1, return_open_nav=True)
                ph_navs.append(nv)
                ph_opens.append(op_nv)
            else:
                nv = _backtest_weights(p, w, buy_cost=0.0012, sell_cost=0.0023, delay=1)
                ph_navs.append(nv)
        if len(ph_navs) == 1:
            navs[rid] = ph_navs[0]
            if ph_opens:
                open_navs[rid] = ph_opens[0]
        else:
            # 多相位等权错峰合成：取各相位日收益均值的复利曲线，客观代表该策略中心表现
            ret_mat = pd.concat([s.pct_change().fillna(0.0) for s in ph_navs], axis=1).mean(axis=1)
            navs[rid] = (1.0 + ret_mat).cumprod()
            if ph_opens:
                oret_mat = pd.concat([s.pct_change().fillna(0.0) for s in ph_opens], axis=1).mean(axis=1)
                open_navs[rid] = (1.0 + oret_mat).cumprod()

    # 五项基本面等权纯股核心组合（25% + 25% + 15% + 20% + 15%）
    c_start = AXIS_START if combo_start is None else pd.Timestamp(combo_start)
    df_all = pd.DataFrame(navs)
    df_eval = df_all[df_all.index >= c_start]
    df_open_eval = pd.DataFrame(open_navs)
    df_open_eval = df_open_eval[df_open_eval.index >= c_start]
    navs["five_core_combo"], navs["five_core_combo_open"] = _combine_navs_fixed(
        df_eval,
        core_w,
        rebal_step=20,
        cost=0.0003,
        open_df=df_open_eval,
        return_open_nav=True,
    )
    return navs


# ---------------------------------------------------------------------------
# ETF 复权面板与 9 套跨资产配置独立回测
# ---------------------------------------------------------------------------

def _load_etf_adj_panel(start: str, end: str) -> dict:
    """基于权威 std/etf_actions/actions.parquet 与 etf_actions.build_etf_total_return_series 构建 16 只跨资产 ETF 总回报复权面板。"""
    from invest.modules.data import etf_actions

    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]

    codes = [c for c, _, _ in GLOBAL_ETFS]
    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet").sort_values("valid_from").drop_duplicates("security_id", keep="last")
    sub = sec[sec["code"].isin(codes) & sec["instrument_type"].eq("ETF")].set_index("code").reindex(codes)
    ids = pd.Index(sub["security_id"].tolist(), name="security_id")

    with closing(duckdb.connect(config={"threads": 4})) as db:
        bars = db.execute(
            """SELECT security_id, trading_date, open, close, volume
               FROM read_parquet(?)
               WHERE trading_date BETWEEN ? AND ? AND security_id IN (SELECT UNNEST(?))""",
            [_parquets("daily_bars", "2015"), start, end, list(ids)],
        ).df()

    bars["trading_date"] = pd.to_datetime(bars["trading_date"]).dt.normalize()
    r = days.get_indexer(bars["trading_date"])
    c = ids.get_indexer(bars["security_id"])
    use = (r >= 0) & (c >= 0)
    shape = (len(days), len(ids))

    def to_mat(col: str) -> np.ndarray:
        a = np.full(shape, np.nan, dtype=np.float64)
        a[r[use], c[use]] = bars.loc[use, col].to_numpy(dtype=np.float64)
        return a

    open_p, close_p, vol = map(to_mat, ("open", "close", "volume"))
    tradable = (close_p > 0) & (open_p > 0) & (vol > 0)
    raw_close = np.where(close_p > 0, close_p, np.nan)

    all_actions = etf_actions.load_etf_actions(end=pd.Timestamp(end).date())
    adj_close_mat = np.full(shape, np.nan, dtype=np.float64)
    adj_factor_mat = np.ones(shape, dtype=np.float64)

    for j, code in enumerate(codes):
        valid_mask = np.isfinite(raw_close[:, j]) & (raw_close[:, j] > 0)
        if not np.any(valid_mask):
            continue
        sub_bars = pd.DataFrame({
            "trading_date": days[valid_mask],
            "close": raw_close[valid_mask, j],
        })
        ser_df = etf_actions.build_etf_total_return_series(code, sub_bars, actions=all_actions)
        if ser_df.empty:
            continue
        ser_idx = pd.to_datetime(ser_df["trading_date"]).dt.normalize()
        pos = days.get_indexer(ser_idx)
        ok = pos >= 0
        adj_close_mat[pos[ok], j] = ser_df["adj_close"].to_numpy(dtype=np.float64)[ok]
        adj_factor_mat[pos[ok], j] = ser_df["adj_factor"].to_numpy(dtype=np.float64)[ok]

    adj_close = pd.DataFrame(adj_close_mat, index=days, columns=codes).ffill()
    adj_open = np.where(tradable, open_p, np.nan) * adj_factor_mat
    return {
        "days": days,
        "codes": codes,
        "groups": np.array([grp for _, _, grp in GLOBAL_ETFS]),
        "adj_close": adj_close,
        "adj_open": adj_open,
        "tradable": tradable,
    }


def _combine_navs_fixed(
    nav_df: pd.DataFrame,
    weights: dict[str, float],
    rebal_step: int = 20,
    cost: float = 0.0005,
    open_df: pd.DataFrame | None = None,
    return_open_nav: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    cols = list(weights.keys())
    w_arr = np.array([weights[c] for c in cols], dtype=np.float64)
    w_arr = w_arr / w_arr.sum()
    sub = nav_df[cols].dropna()
    sub_np = sub.to_numpy(dtype=np.float64)
    rets = sub.pct_change().fillna(0.0).to_numpy()
    if open_df is not None:
        sub_open = open_df[cols].reindex(sub.index).fillna(sub).to_numpy(dtype=np.float64)
    else:
        sub_open = sub_np
    n = len(sub)
    nav = np.ones(n, dtype=np.float64)
    open_nav = np.ones(n, dtype=np.float64)
    cur_w = w_arr.copy()
    for t in range(1, n):
        open_r = sub_open[t] / np.maximum(sub_np[t - 1], 1e-12) - 1.0
        open_nav[t] = nav[t - 1] * float((cur_w * (1.0 + open_r)).sum())
        gross = cur_w * (1.0 + rets[t])
        port_g = float(gross.sum())
        nav[t] = nav[t - 1] * port_g
        cur_w = gross / port_g
        if t % rebal_step == 0:
            turn = float(np.sum(np.abs(cur_w - w_arr)))
            nav[t] *= (1.0 - turn * cost)
            cur_w = w_arr.copy()
    nav_s = pd.Series(nav, index=sub.index)
    if return_open_nav:
        return nav_s, pd.Series(open_nav, index=sub.index)
    return nav_s


def _cap_weights(raw_w: np.ndarray, max_weight: float = 0.40) -> np.ndarray:
    """迭代水漫封顶配权：确保任何单项严格 <= max_weight 且权重总和严格等于 1.0。"""
    w = np.asarray(raw_w, dtype=np.float64).copy()
    s = float(w.sum())
    if s <= 0:
        return np.full(len(w), 1.0 / max(len(w), 1), dtype=np.float64)
    w /= s
    fixed = np.zeros(len(w), dtype=bool)
    while True:
        over = (~fixed) & (w > max_weight + 1e-12)
        if not np.any(over):
            break
        fixed |= over
        w[fixed] = max_weight
        rem = 1.0 - float(w[fixed].sum())
        free = ~fixed
        if (not np.any(free)) or rem <= 0.0:
            break
        s_free = float(w[free].sum())
        if s_free > 0.0:
            w[free] = w[free] * (rem / s_free)
        else:
            w[free] = rem / int(free.sum())
    return w / max(float(w.sum()), 1e-12)


def _combine_inv_vol(nav_df: pd.DataFrame, cols: list[str], vol_win: int = 60, rebal_step: int = 20,
                     cost: float = 0.0006, max_weight: float = 0.40) -> pd.Series:
    sub = nav_df[cols].dropna()
    rets = sub.pct_change().fillna(0.0)
    vols = rets.rolling(vol_win).std().to_numpy()
    r_np = rets.to_numpy()
    n, k = r_np.shape
    nav = np.ones(n, dtype=np.float64)
    cur_w = np.ones(k) / k
    for t in range(1, n):
        gross = cur_w * (1.0 + r_np[t])
        port_g = float(gross.sum())
        nav[t] = nav[t - 1] * port_g
        cur_w = gross / port_g
        if t >= vol_win and t % rebal_step == 0:
            v = np.maximum(vols[t], 0.0015)
            tgt = _cap_weights(1.0 / v, max_weight=max_weight)
            turn = float(np.sum(np.abs(cur_w - tgt)))
            nav[t] *= (1.0 - turn * cost)
            cur_w = tgt
    return pd.Series(nav, index=sub.index)


def _simulate_core_band_rebal(
    p0_nav: pd.Series,
    etf_px: pd.DataFrame,
    band: float = 0.05,
    cost: float = 0.0005,
    etf_open: pd.DataFrame | None = None,
    p0_open: pd.Series | None = None,
) -> pd.Series:
    """独立模拟「核卫固定权重 + 5% 偏离带再平衡」：t-1 收盘触发（>=band），t 日先按旧仓位结算隔夜收益，开盘再平衡扣费后吃日内收益。"""
    df = pd.DataFrame(index=p0_nav.index)
    df["stock"] = p0_nav
    df["gold"] = etf_px["518880"].reindex(p0_nav.index).ffill()
    df["ndx"] = etf_px["513100"].reindex(p0_nav.index).ffill()
    df["spx"] = etf_px["513500"].reindex(p0_nav.index).ffill()
    df["bond"] = etf_px["511010"].reindex(p0_nav.index).ffill()
    df = df.dropna()

    df_op = pd.DataFrame(index=df.index)
    df_op["stock"] = p0_open.reindex(df.index).fillna(df["stock"]) if p0_open is not None else df["stock"]
    for col_name, code in (("gold", "518880"), ("ndx", "513100"), ("spx", "513500"), ("bond", "511010")):
        if etf_open is not None and code in etf_open.columns:
            df_op[col_name] = etf_open[code].reindex(df.index).fillna(df[col_name])
        else:
            df_op[col_name] = df[col_name]

    target = np.array([0.45, 0.20, 0.075, 0.075, 0.20], dtype=np.float64)
    cl_mat = df.to_numpy(dtype=np.float64)
    op_mat = df_op.to_numpy(dtype=np.float64)
    overnight_r = np.zeros_like(cl_mat)
    intraday_r = np.zeros_like(cl_mat)
    overnight_r[1:] = op_mat[1:] / np.maximum(cl_mat[:-1], 1e-12) - 1.0
    intraday_r[1:] = cl_mat[1:] / np.maximum(op_mat[1:], 1e-12) - 1.0

    n = len(df)
    nav = np.ones(n, dtype=np.float64)
    holdings = target.copy()
    pending_rebal = False

    for t in range(1, n):
        holdings = holdings * (1.0 + overnight_r[t])
        if pending_rebal:
            tot_pre = float(holdings.sum())
            new_h = tot_pre * target
            turnover = float(np.abs(new_h - holdings).sum()) / max(tot_pre, 1e-12)
            holdings = (tot_pre * (1.0 - turnover * cost)) * target
            pending_rebal = False
        holdings = holdings * (1.0 + intraday_r[t])
        tot = float(holdings.sum())
        nav[t] = tot
        w_now = holdings / max(tot, 1e-12)
        group_dev = max(
            abs(w_now[0] - 0.45),
            abs(w_now[1] - 0.20),
            abs((w_now[2] + w_now[3]) - 0.15),
            abs(w_now[4] - 0.20),
        )
        if group_dev >= band - 1e-12:
            pending_rebal = True

    return pd.Series(nav / nav[0], index=df.index)


def _fit_diag_gmm(z: np.ndarray, n_components: int = 3, n_init: int = 5, max_iter: int = 120, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples, n_dim = z.shape
    log_2pi = float(np.log(2.0 * np.pi))
    best_ll = -np.inf
    best_params = None
    score_1d = z[:, 0] - 1.2 * z[:, 1]
    q_idx = [int(np.argsort(score_1d)[int(q * (n_samples - 1))]) for q in (0.15, 0.50, 0.85)]

    for init_i in range(n_init):
        if init_i == 0:
            means = z[q_idx].copy()
        else:
            rng = np.random.default_rng(seed + init_i * 17)
            means = z[rng.choice(n_samples, size=n_components, replace=False)].copy()
        variances = np.ones((n_components, n_dim), dtype=np.float64)
        weights = np.full(n_components, 1.0 / n_components, dtype=np.float64)
        prev_ll = -np.inf

        for _ in range(max_iter):
            diff = z[:, None, :] - means[None, :, :]
            log_prob = np.log(np.maximum(weights, 1e-12))[None, :] - 0.5 * (
                n_dim * log_2pi
                + np.sum(np.log(variances), axis=1)[None, :]
                + np.sum((diff * diff) / variances[None, :, :], axis=2)
            )
            max_lp = np.max(log_prob, axis=1, keepdims=True)
            log_norm = max_lp + np.log(np.sum(np.exp(log_prob - max_lp), axis=1, keepdims=True))
            ll = float(np.sum(log_norm))
            resp = np.exp(log_prob - log_norm)
            nk = np.sum(resp, axis=0) + 1e-10
            weights = nk / float(n_samples)
            means = (resp.T @ z) / nk[:, None]
            diff = z[:, None, :] - means[None, :, :]
            variances = np.maximum(np.sum(resp[:, :, None] * (diff * diff), axis=0) / nk[:, None], 1e-3)
            if abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll

        if prev_ll > best_ll:
            best_ll = prev_ll
            best_params = (weights.copy(), means.copy(), variances.copy())
    return best_params  # type: ignore[return-value]


def _predict_diag_gmm_proba(z_row: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    diff = z_row[None, :] - means
    log_prob = np.log(np.maximum(weights, 1e-12)) - 0.5 * (
        z_row.shape[0] * np.log(2.0 * np.pi)
        + np.sum(np.log(variances), axis=1)
        + np.sum((diff * diff) / variances, axis=1)
    )
    log_prob = log_prob - np.max(log_prob)
    probs = np.exp(log_prob)
    return probs / np.sum(probs)


def _sim_daily_portfolio(ret_df: pd.DataFrame, weight_df: pd.DataFrame, cost_bps: float = 10.0) -> pd.Series:
    """仅在信号触发次日执行调仓，非调仓日随资产收益自然漂移、不每日强行复权。"""
    w_sig = weight_df.shift(1)
    common = ret_df.index.intersection(w_sig.index)
    r = ret_df.loc[common].fillna(0.0).to_numpy(dtype=np.float64)
    w_arr = w_sig.loc[common].to_numpy(dtype=np.float64)
    has_rebal = np.all(np.isfinite(w_arr), axis=1)

    nav = np.ones(len(common), dtype=np.float64)
    cur_w = np.zeros(r.shape[1], dtype=np.float64)
    cost_rate = cost_bps / 10000.0
    for t in range(1, len(common)):
        prev_nav = nav[t - 1]
        fee_mult = 1.0
        if has_rebal[t]:
            wt = w_arr[t]
            turn = float(np.abs(wt - cur_w).sum()) * 0.5
            fee_mult = 1.0 - turn * cost_rate
            cur_w = wt.copy()
        gross = cur_w * (1.0 + r[t])
        port_g = float(gross.sum())
        if np.any(cur_w > 0):
            nav[t] = prev_nav * fee_mult * port_g
            cur_w = gross / port_g if port_g > 1e-12 else cur_w
        else:
            nav[t] = prev_nav * fee_mult
    return pd.Series(nav, index=common)


def _hrp_weights(cov: np.ndarray, corr: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    corr_c = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr_c, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr_c), 0.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="ward")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_cl = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            c0, c1 = cl[:mid], cl[mid:]

            def c_var(idx: list[int]) -> float:
                sub = cov[np.ix_(idx, idx)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-10)
                ivp /= ivp.sum()
                return float(ivp @ sub @ ivp)

            v0, v1 = c_var(c0), c_var(c1)
            alpha = 1.0 - v0 / max(v0 + v1, 1e-12)
            w[c0] *= alpha
            w[c1] *= (1.0 - alpha)
            if len(c0) > 1:
                next_cl.append(c0)
            if len(c1) > 1:
                next_cl.append(c1)
        clusters = next_cl
    return w / w.sum()


def _simulate_band_rebal_df(
    ret_df: pd.DataFrame,
    target_w: pd.DataFrame,
    *,
    cost_bps: float = 10.0,
    band: float = 0.05,
) -> pd.Series:
    """严格 T-1 日收盘信号决定 T 日是否调仓（零未来函数），带偏离带过滤。"""
    cols = list(ret_df.columns)
    w_mat = target_w[cols].reindex(ret_df.index).to_numpy(dtype=np.float64)
    r_mat = ret_df[cols].fillna(0.0).to_numpy(dtype=np.float64)
    n = len(ret_df)
    nav = np.ones(n, dtype=np.float64)
    first_valid = next((i for i in range(n) if np.all(np.isfinite(w_mat[i])) and w_mat[i].sum() > 0), 0)
    cur_w = w_mat[first_valid].copy()
    s0 = cur_w.sum()
    if s0 > 0:
        cur_w /= s0
    for t in range(1, n):
        sig = w_mat[t - 1]
        cost = 0.0
        if np.all(np.isfinite(sig)) and sig.sum() > 0:
            tgt = sig / sig.sum()
            if band <= 0.0 or float(np.max(np.abs(cur_w - tgt))) >= band:
                turn = 0.5 * float(np.sum(np.abs(tgt - cur_w)))
                if turn > 1e-6:
                    cost = turn * 2.0 * (cost_bps / 10000.0)
                    cur_w = tgt
        day_ret = float(np.dot(cur_w, r_mat[t])) - cost
        nav[t] = nav[t - 1] * max(0.01, 1.0 + day_ret)
        grown = cur_w * (1.0 + r_mat[t])
        sg = grown.sum()
        if sg > 1e-8:
            cur_w = grown / sg
    return pd.Series(nav, index=ret_df.index)


def _compute_clean_cross_asset_navs(
    p0_nav: pd.Series,
    etf_panel: dict,
    eval_days: pd.DatetimeIndex,
    p0_open: pd.Series | None = None,
    alpha_navs: dict[str, pd.Series] | None = None,
) -> dict[str, pd.Series]:
    """用干净的选股核心净值与复权 ETF 面板，独立重算全部 12 套跨资产配置方案。"""
    etf_px = etf_panel["adj_close"]
    etf_open_df = pd.DataFrame(etf_panel["adj_open"], index=etf_panel["days"], columns=etf_panel["codes"]).fillna(etf_px)
    etf_ret = etf_px.pct_change()
    p0 = p0_nav.reindex(eval_days).ffill()

    # 1. core_band_rebal（实盘主锚推荐）：45% 五项基本面 + 20% 黄金 + 7.5% 纳指 + 7.5% 标普 + 20% 五年国债，±5%偏离带
    nav_band = _simulate_core_band_rebal(p0, etf_px, band=0.05, cost=0.0005, etf_open=etf_open_df, p0_open=p0_open)

    # 2. core_balanced（静态经典对照）：45% 五项基本面 + 20% 黄金 + 10% 纳指 + 5% 标普 + 10% 十年债 + 10% 五年债，月度再平衡
    df_bal = pd.DataFrame(index=eval_days)
    df_bal["stock"] = p0
    df_bal["518880"] = etf_px["518880"].reindex(eval_days).ffill()
    df_bal["513100"] = etf_px["513100"].reindex(eval_days).ffill()
    df_bal["513500"] = etf_px["513500"].reindex(eval_days).ffill()
    df_bal["511010"] = etf_px["511010"].reindex(eval_days).ffill()
    # 十年国债 511260 于 2017 年上市，上市前由 511010 平替
    df_bal["511260"] = etf_px["511260"].reindex(eval_days).fillna(df_bal["511010"]).ffill()
    nav_bal = _combine_navs_fixed(
        df_bal,
        {"stock": 0.45, "518880": 0.20, "513100": 0.10, "513500": 0.05, "511260": 0.10, "511010": 0.10},
        rebal_step=20,
        cost=0.0005,
    )

    # 3. core_aggressive：55% 五项基本面 + 20% 黄金 + 10% 纳指 + 5% 标普 + 10% 五年国债
    nav_agg = _combine_navs_fixed(
        df_bal,
        {"stock": 0.55, "518880": 0.20, "513100": 0.10, "513500": 0.05, "511010": 0.10},
        rebal_step=20,
        cost=0.0005,
    )

    # 4. core_defensive_rp：60D 逆波动率风险平价（单类上限 40%）
    df_rp = pd.DataFrame({
        "stock": p0,
        "518880": etf_px["518880"].reindex(eval_days).ffill(),
        "511010": etf_px["511010"].reindex(eval_days).ffill(),
        "513100": etf_px["513100"].reindex(eval_days).ffill(),
        "513030": etf_px["513030"].reindex(eval_days).ffill(),
    })
    nav_def_rp = _combine_inv_vol(df_rp, ["stock", "518880", "511010", "513100", "513030"], vol_win=60, rebal_step=20, cost=0.0006, max_weight=0.40)

    # 5. quadrant_permanent：纯 ETF 四象限永久组合（25% 红利 + 25% 黄金 + 12.5% 纳指 + 12.5% 标普 + 25% 五年国债）
    df_quad = pd.DataFrame({
        "510880": etf_px["510880"].reindex(eval_days).ffill(),
        "518880": etf_px["518880"].reindex(eval_days).ffill(),
        "513100": etf_px["513100"].reindex(eval_days).ffill(),
        "513500": etf_px["513500"].reindex(eval_days).ffill(),
        "511010": etf_px["511010"].reindex(eval_days).ffill(),
    })
    nav_quad = _combine_navs_fixed(
        df_quad,
        {"510880": 0.25, "518880": 0.25, "513100": 0.125, "513500": 0.125, "511010": 0.25},
        rebal_step=20,
        cost=0.0005,
    )

    # 6. global_rp_trend：全球 16 资产风险平价 + 120D 趋势防崩
    all_days = etf_panel["days"]
    cl_g = etf_panel["adj_close"]
    ret_g = cl_g.pct_change()
    vol60_g = ret_g.rolling(60).std().to_numpy()
    ma120_g = cl_g.rolling(120).mean().to_numpy()
    cl_g_np = cl_g.to_numpy()
    seen_cnt = np.cumsum(etf_panel["tradable"].astype(int), axis=0)
    ready_g = etf_panel["tradable"] & (seen_cnt >= 120) & np.isfinite(vol60_g) & (vol60_g > 1e-6)
    grps = etf_panel["groups"]
    w_global = np.full((len(all_days), len(etf_panel["codes"])), np.nan)
    for t in range(125, len(all_days) - 1, 20):
        row = np.zeros(len(etf_panel["codes"]))
        active_grps, grp_vols, grp_members = [], [], {}
        for grp in ("CN_EQ", "GL_EQ", "GOLD", "COMM", "BOND", "CB"):
            cols = np.where(ready_g[t] & (grps == grp))[0]
            if len(cols) == 0:
                continue
            inv = 1.0 / np.maximum(vol60_g[t, cols], 0.0018)
            inv = inv / inv.sum()
            gv = float(np.sum(inv * vol60_g[t, cols]))
            active_grps.append(grp)
            grp_vols.append(max(gv, 0.0022))
            grp_members[grp] = (cols, inv)
        g_inv = 1.0 / np.array(grp_vols)
        g_map = dict(zip(active_grps, g_inv / g_inv.sum()))
        if g_map.get("BOND", 0.0) > 0.35:
            ex = g_map["BOND"] - 0.35
            g_map["BOND"] = 0.35
            rest = [k for k in g_map if k != "BOND"]
            sr = sum(g_map[k] for k in rest)
            for k in rest:
                g_map[k] += ex * (g_map[k] / sr)
        safe_extra = 0.0
        for grp, gw in g_map.items():
            cols, inv = grp_members[grp]
            for j, wj in zip(cols, inv):
                bw = gw * wj
                if grp in ("BOND", "GOLD"):
                    row[j] += bw
                else:
                    up = np.isfinite(cl_g_np[t, j]) and np.isfinite(ma120_g[t, j]) and (cl_g_np[t, j] >= ma120_g[t, j])
                    mult = 1.0 if up else 0.55
                    row[j] += bw * mult
                    safe_extra += bw * (1.0 - mult)
        b_cols = np.where(ready_g[t] & (grps == "BOND"))[0]
        g_cols = np.where(ready_g[t] & (grps == "GOLD"))[0]
        if len(b_cols):
            row[b_cols] += (safe_extra * 0.70) / len(b_cols)
        if len(g_cols):
            row[g_cols] += (safe_extra * 0.30) / len(g_cols)
        if row.sum() > 0:
            w_global[t] = row / row.sum()
    etf_bt_panel = {
        "days": all_days,
        "adj_open": etf_panel["adj_open"],
        "adj_close": cl_g.to_numpy(),
        "tradable": etf_panel["tradable"],
        "at_limit_up_open": np.zeros_like(etf_panel["tradable"], dtype=bool),
        "at_limit_dn_open": np.zeros_like(etf_panel["tradable"], dtype=bool),
    }
    nav_global = _backtest_weights(etf_bt_panel, w_global, buy_cost=0.0005, sell_cost=0.0005, delay=1).reindex(eval_days)
    nav_global = nav_global / nav_global.iloc[0]

    # 7. hmm_regime_adaptive：三态对角协方差 GMM 滚动宏观择态
    us_ret = 0.5 * etf_ret["513100"].fillna(0.0) + 0.5 * etf_ret["513500"].fillna(0.0)
    core_assets = pd.DataFrame({
        "A股选股": p0.pct_change(),
        "黄金": etf_ret["518880"].reindex(eval_days),
        "美股": us_ret.reindex(eval_days),
        "国债": etf_ret["511010"].reindex(eval_days),
    }).dropna()
    obs = pd.DataFrame(index=core_assets.index)
    obs["eq_tr"] = (1.0 + core_assets["A股选股"]).rolling(60).apply(lambda x: np.prod(x) - 1.0, raw=True)
    obs["eq_vol"] = core_assets["A股选股"].rolling(40).std() * np.sqrt(252.0)
    obs["gold_tr"] = (1.0 + core_assets["黄金"]).rolling(60).apply(lambda x: np.prod(x) - 1.0, raw=True)
    obs["sb_corr"] = core_assets["A股选股"].rolling(60).corr(core_assets["国债"])
    obs = obs.dropna()

    w_bull = np.array([0.55, 0.15, 0.20, 0.10])
    w_norm = np.array([0.45, 0.20, 0.15, 0.20])
    w_bear = np.array([0.20, 0.28, 0.12, 0.40])
    hmm_w = pd.DataFrame(np.nan, index=core_assets.index, columns=core_assets.columns)
    ym_c = core_assets.index.to_period("M")
    prev_m = None
    gmm_params = None
    state_order = [0, 1, 2]
    for i, dt in enumerate(core_assets.index):
        if ym_c[i] != prev_m:
            if dt in obs.index:
                pos_o = obs.index.get_loc(dt)
                if pos_o >= 240:
                    hist_o = obs.iloc[:pos_o].to_numpy()
                    mu_o, sd_o = hist_o.mean(axis=0), hist_o.std(axis=0) + 1e-6
                    z_tr = (hist_o - mu_o) / sd_o
                    if gmm_params is None or dt.month in (1, 7):
                        gmm_params = _fit_diag_gmm(z_tr, n_components=3, n_init=3, max_iter=100, seed=42)
                        risk_score = gmm_params[1][:, 0] - 1.2 * gmm_params[1][:, 1]
                        state_order = list(np.argsort(-risk_score))
                    z_now = (obs.iloc[pos_o].to_numpy() - mu_o) / sd_o
                    probs = _predict_diag_gmm_proba(z_now, *gmm_params)
                    hmm_w.iloc[i] = probs[state_order[0]] * w_bull + probs[state_order[1]] * w_norm + probs[state_order[2]] * w_bear
                else:
                    hmm_w.iloc[i] = w_norm
            else:
                hmm_w.iloc[i] = w_norm
            prev_m = ym_c[i]
    nav_hmm = _sim_daily_portfolio(core_assets, hmm_w, cost_bps=10.0)

    # 8. hrp_graph_12y：45% 债券封顶层次风险平价
    hrp_pool = pd.DataFrame({
        "A股铁五核": p0.pct_change(),
        "红利": etf_ret["510880"].reindex(eval_days),
        "恒生": etf_ret["159920"].reindex(eval_days),
        "纳指": etf_ret["513100"].reindex(eval_days),
        "标普": etf_ret["513500"].reindex(eval_days),
        "德指": etf_ret["513030"].reindex(eval_days),
        "黄金": etf_ret["518880"].reindex(eval_days),
        "五年国债": etf_ret["511010"].reindex(eval_days),
        "城投债": etf_ret["511220"].reindex(eval_days),
    }).dropna()
    hrp_w = pd.DataFrame(np.nan, index=hrp_pool.index, columns=hrp_pool.columns)
    ym_h = hrp_pool.index.to_period("M")
    prev_m = None
    for i, _ in enumerate(hrp_pool.index):
        if ym_h[i] != prev_m:
            if i >= 120:
                sub = hrp_pool.iloc[i - 120 : i].to_numpy()
                cov = np.cov(sub, rowvar=False) * 252.0
                corr = np.corrcoef(sub, rowvar=False)
                w = _hrp_weights(cov, corr)
                bond_idx = [7, 8]
                b_sum = w[bond_idx].sum()
                if b_sum > 0.45:
                    w[bond_idx] *= 0.45 / b_sum
                    other = [k for k in range(len(w)) if k not in bond_idx]
                    w[other] *= 0.55 / w[other].sum()
                hrp_w.iloc[i] = w
            else:
                hrp_w.iloc[i] = np.ones(hrp_pool.shape[1]) / hrp_pool.shape[1]
            prev_m = ym_h[i]
    nav_hrp = _sim_daily_portfolio(hrp_pool, hrp_w, cost_bps=10.0)

    # 9. dual_core_nn_balanced（9 年 2018-01-02 起）：22.5% 干净五项基本面 + 22.5% 三小神经网络（外部研究文件） + 黄金美股国债
    ult_path = RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
    nn4_col = "NN4_三小神经网络(全市场)"
    nn4_ok = False
    if ult_path.exists():
        ult_df = pd.read_parquet(ult_path)
        if nn4_col in ult_df.columns and not ult_df[nn4_col].dropna().empty:
            nn4_s = ult_df[nn4_col].dropna()
            dual_start = max(pd.Timestamp("2018-01-02"), nn4_s.index[0])
            df_dual = df_bal.loc[dual_start:].copy()
            df_dual["nn4"] = nn4_s.reindex(df_dual.index)
            df_dual = df_dual.dropna()
            if len(df_dual) >= 2:
                nav_dual = _combine_navs_fixed(
                    df_dual,
                    {"stock": 0.225, "nn4": 0.225, "518880": 0.20, "513100": 0.10, "513500": 0.05, "511260": 0.10, "511010": 0.10},
                    rebal_step=20,
                    cost=0.0005,
                )
                nn4_ok = True
    if not nn4_ok:
        nav_dual = pd.Series(dtype=np.float64)

    # 10–13. 新一代时代自适应与对照方案（全部严格 T-1 信号 -> T 日生效；美股 2022-12 起优先采用场外联接真实净值 270042/050025，彻底剔除场内 QDII 溢价扩张虚增！）：
    #   - online_adaptive_allweather（时代自适应旗舰 · 零挑冠）：全部 5 条冻结基本面规则平等入池，按严格 <=T-1 的 2Y 滚动夏普(60%)+60D 逆波(40%)+200D 温和趋势缩放+平滑阻尼动态竞争配权，搭配 18% 去溢价美股 + 17% 黄金 + 20% 十年/五年国债，±5%偏离带
    #   - dividend_global_fortress（红利风格对照，已去溢价）：50% 红利现金流双核 + 20% 黄金 + 20% 去溢价美股 + 10% 十年国债，±5%偏离带
    #   - convex_four_engine（转债对照，已整改对齐实盘 511380 口径并去溢价）：40% 红利双核 + 15% 可转债ETF 511380(2020-04上市起，之前十年债平替) + 20% 去溢价美股 + 18% 黄金 + 十年国债
    #   - rate_cycle_allweather（利率切换实验对照，已去溢价）：按中债 10Y 相对 2 年均线切换红利/质量
    a_map = alpha_navs or {}
    s_lowvol = a_map.get("lowvol_cash_large@1", p0).reindex(eval_days).ffill()
    s_fcf = a_map.get("lowturn_fcf_dividend@1", p0).reindex(eval_days).ffill()
    s_div = a_map.get("dividend_lowvol_hold@1", p0).reindex(eval_days).ffill()
    s_qual = a_map.get("gross_quality_accrual@1", p0).reindex(eval_days).ffill()
    s_fscore = a_map.get("fscore_deep_value@1", p0).reindex(eval_days).ffill()

    # 构建剔除 QDII 场内溢价扩张水分的美股诚实净值（2022-12 起用 270042 广发纳指100 / 050025 博时标普500 场外净值衔接）
    ndx_etf_s = df_bal["513100"].reindex(eval_days).ffill()
    spx_etf_s = df_bal["513500"].reindex(eval_days).ffill()
    r_ndx_honest = ndx_etf_s.pct_change().fillna(0.0)
    r_spx_honest = spx_etf_s.pct_change().fillna(0.0)
    otc_nav_path = STD_ROOT / "otc_funds" / "nav_history.parquet"
    if otc_nav_path.exists():
        otc_df = pd.read_parquet(otc_nav_path)
        dcol_o = next(c for c in ("trading_date", "nav_date", "date") if c in otc_df.columns)
        vcol_o = next(c for c in ("adj_nav", "accum_nav", "unit_nav", "nav") if c in otc_df.columns)
        otc_df[dcol_o] = pd.to_datetime(otc_df[dcol_o]).dt.normalize()
        for ocode, target_r in (("270042", "ndx"), ("050025", "spx")):
            sub_o = otc_df[otc_df["code"].astype(str) == ocode].drop_duplicates(dcol_o).set_index(dcol_o)[vcol_o].astype(float).sort_index()
            if len(sub_o) > 20:
                or_s = sub_o.reindex(eval_days).ffill().pct_change()
                if target_r == "ndx":
                    r_ndx_honest = or_s.where(or_s.notna(), r_ndx_honest).fillna(0.0)
                else:
                    r_spx_honest = or_s.where(or_s.notna(), r_spx_honest).fillna(0.0)
    ndx_honest_nav = (1.0 + r_ndx_honest).cumprod()
    spx_honest_nav = (1.0 + r_spx_honest).cumprod()

    # 在线强收缩五引擎股票竞争核（严格 <= T-1 信息，零写死风格、零事后挑冠！）
    eng_df = pd.DataFrame({
        "lowvol_cash": s_lowvol,
        "lowturn_fcf": s_fcf,
        "div_lowvol": s_div,
        "gross_qual": s_qual,
        "fscore_val": s_fscore,
    }, index=eval_days).ffill()
    eng_ret_df = eng_df.pct_change().fillna(0.0)
    eng_ma200 = eng_df.rolling(200, min_periods=60).mean()
    eng_vol60 = eng_ret_df.rolling(60, min_periods=20).std() * math.sqrt(252.0)
    k_eng = eng_df.shape[1]
    w_eng_cur = np.full(k_eng, 1.0 / k_eng, dtype=np.float64)
    online_eq_ret = np.zeros(len(eval_days), dtype=np.float64)
    for t_i in range(1, len(eval_days)):
        rv_i = eng_ret_df.iloc[t_i].to_numpy(dtype=np.float64)
        online_eq_ret[t_i] = float(np.dot(w_eng_cur, rv_i))
        dr_i = w_eng_cur * (1.0 + rv_i)
        if dr_i.sum() > 0:
            w_eng_cur = dr_i / dr_i.sum()
        if t_i % 20 == 0 and t_i >= 60:
            win_i = eng_ret_df.iloc[max(0, t_i - 504) : t_i + 1]
            mu_i = win_i.mean().to_numpy(dtype=np.float64) * 252.0
            sd_i = win_i.std(ddof=1).to_numpy(dtype=np.float64) * math.sqrt(252.0)
            sh_i = np.clip(np.where(sd_i > 1e-6, (mu_i - 0.02) / np.where(sd_i > 1e-6, sd_i, 1.0), 0.0), -1.5, 2.5)
            v60_i = np.clip(np.where(np.isfinite(eng_vol60.iloc[t_i].to_numpy(dtype=np.float64)), eng_vol60.iloc[t_i].to_numpy(dtype=np.float64), 0.20), 0.08, 0.45)
            inv_vi = (1.0 / v60_i) / np.sum(1.0 / v60_i)
            w_perf_i = np.exp(1.5 * (sh_i - np.mean(sh_i)))
            w_perf_i /= w_perf_i.sum()
            w_tgt_i = 0.40 * inv_vi + 0.60 * w_perf_i
            above_i = (eng_df.iloc[t_i] >= eng_ma200.iloc[t_i]).to_numpy(dtype=bool)
            w_tgt_i = w_tgt_i * np.where(above_i, 1.0, 0.65)
            if w_tgt_i.sum() > 0:
                w_tgt_i /= w_tgt_i.sum()
            for _ in range(10):
                w_tgt_i = np.clip(w_tgt_i, 0.05, 0.44)
                w_tgt_i /= w_tgt_i.sum()
            w_new_i = 0.60 * w_eng_cur + 0.40 * w_tgt_i
            w_new_i /= w_new_i.sum()
            online_eq_ret[t_i] -= float(np.abs(w_new_i - w_eng_cur).sum()) * 0.5 * 0.0020
            w_eng_cur = w_new_i
    s_online_eq = pd.Series((1.0 + online_eq_ret).cumprod(), index=eval_days)

    ym_ng = eval_days.to_period("M")
    m_idx_ng = {i for i in range(len(eval_days)) if i == 0 or ym_ng[i] != ym_ng[i - 1]}
    w_div2 = pd.DataFrame(np.nan, index=eval_days, columns=["fcf", "div"])
    for i in m_idx_ng:
        w_div2.iloc[i] = [0.50, 0.50]
    s_div_core = _simulate_band_rebal_df(
        pd.DataFrame({"fcf": s_fcf, "div": s_div}).pct_change().fillna(0.0),
        w_div2,
        cost_bps=5.0,
        band=0.05,
    )

    # 读取严格无前视中债 10Y 国债收益率（std/treasury_yield）
    y10_s = pd.Series(np.nan, index=eval_days, dtype=np.float64)
    y10_ref = pd.Series(np.nan, index=eval_days, dtype=np.float64)
    ty_files = _parquets("treasury_yield", min_year="2012")
    if ty_files:
        with closing(duckdb.connect()) as con_ty:
            ty_df = con_ty.execute(
                f"SELECT trading_date, value AS y10 FROM read_parquet({ty_files!r}) "
                "WHERE tenor = '10Y' AND value IS NOT NULL ORDER BY trading_date"
            ).df()
        if not ty_df.empty:
            ty_df["trading_date"] = pd.to_datetime(ty_df["trading_date"])
            y10_full = ty_df.drop_duplicates("trading_date").set_index("trading_date")["y10"].sort_index()
            y10_s = y10_full.reindex(eval_days).ffill()
            y10_ref = y10_full.rolling(500, min_periods=120).mean().reindex(eval_days).ffill()

    w_rc = pd.DataFrame(np.nan, index=eval_days, columns=["qual", "div"])
    for i in m_idx_ng:
        if np.isfinite(y10_s.iloc[i]) and np.isfinite(y10_ref.iloc[i]) and y10_s.iloc[i] < y10_ref.iloc[i]:
            w_rc.iloc[i] = [0.25, 0.75]
        else:
            w_rc.iloc[i] = [0.65, 0.35]
    s_rate_a = _simulate_band_rebal_df(
        pd.DataFrame({"qual": s_qual, "div": s_div_core}).pct_change().fillna(0.0),
        w_rc,
        cost_bps=12.0,
        band=0.10,
    )

    # 整改（两位长老盲审要求）：转债腿回测严格对齐实盘可买标的 511380（2020-04-07 上市起；之前以十年国债平替，彻底消除 6.1%/年 回测与执行错配！）
    b10_px = df_bal["511260"]
    b5_px = df_bal["511010"]
    b10_ret = b10_px.pct_change().fillna(0.0)
    cb_etf_raw = etf_px["511380"].reindex(eval_days) if "511380" in etf_px.columns else pd.Series(np.nan, index=eval_days)
    cb_etf_r = cb_etf_raw.pct_change()
    cb_valid = cb_etf_r.notna()
    cb_clean_ret = cb_etf_r.where(cb_valid, b10_ret).fillna(0.0)
    cb_clean_nav = (1.0 + cb_clean_ret).cumprod()

    px_ng = pd.DataFrame(
        {
            "ONLINE_A": s_online_eq,
            "DIV_A": s_div_core,
            "RATE_A": s_rate_a,
            "NDX_H": ndx_honest_nav,
            "SPX_H": spx_honest_nav,
            "GOLD": df_bal["518880"],
            "BOND10": b10_px,
            "BOND5": b5_px,
            "CB_ETF": cb_clean_nav,
        },
        index=eval_days,
    )
    ret_ng = px_ng.pct_change().fillna(0.0)
    gold_ma200 = px_ng["GOLD"].rolling(200).mean()

    # 10. online_adaptive_allweather（时代自适应旗舰 · 零写死风格 · 零溢价虚增 · 零杠杆）
    w_oaa = pd.DataFrame(np.nan, index=eval_days, columns=px_ng.columns)
    for i in range(len(eval_days)):
        w_oaa.iloc[i] = [0.45, 0.0, 0.0, 0.117, 0.063, 0.17, 0.14, 0.06, 0.0]
    nav_oaa = _simulate_band_rebal_df(ret_ng, w_oaa, cost_bps=10.0, band=0.05)

    # 11. dividend_global_fortress（红利风格前向对照 · 已去美股溢价虚增）
    w_dgf = pd.DataFrame(np.nan, index=eval_days, columns=px_ng.columns)
    for i in range(len(eval_days)):
        w_dgf.iloc[i] = [0.0, 0.50, 0.0, 0.13, 0.07, 0.20, 0.10, 0.0, 0.0]
    nav_dgf = _simulate_band_rebal_df(ret_ng, w_dgf, cost_bps=10.0, band=0.05)

    # 12. convex_four_engine（整改版：转债严格对齐实盘 511380 且去溢价虚增）
    w_c4 = pd.DataFrame(np.nan, index=eval_days, columns=px_ng.columns)
    for i in m_idx_ng:
        gm = 1.0 if (i < 200 or not np.isfinite(gold_ma200.iloc[i]) or px_ng["GOLD"].iloc[i] >= gold_ma200.iloc[i]) else 0.45
        has_cb = bool(cb_valid.iloc[i])
        w_div = 0.40 if has_cb else 0.50
        w_cb = 0.15 if has_cb else 0.0
        w_g = 0.18 * gm
        w_b = max(0.05, 1.0 - (w_div + w_cb + w_g + 0.14 + 0.06))
        w_c4.iloc[i] = [0.0, w_div, 0.0, 0.14, 0.06, w_g, w_b, 0.0, w_cb]
    nav_c4 = _simulate_band_rebal_df(ret_ng, w_c4, cost_bps=10.0, band=0.05)

    # 13. rate_cycle_allweather（实验对照 · 已去溢价虚增）
    w_rca = pd.DataFrame(np.nan, index=eval_days, columns=px_ng.columns)
    for i in m_idx_ng:
        gm = 1.0 if (i < 200 or not np.isfinite(gold_ma200.iloc[i]) or px_ng["GOLD"].iloc[i] >= gold_ma200.iloc[i]) else 0.45
        w_g = 0.20 * gm
        w_b = max(0.08, 1.0 - (0.48 + w_g + 0.14 + 0.06))
        w_rca.iloc[i] = [0.0, 0.0, 0.48, 0.14, 0.06, w_g, w_b, 0.0, 0.0]
    nav_rca = _simulate_band_rebal_df(ret_ng, w_rca, cost_bps=10.0, band=0.05)

    return {
        "online_adaptive_allweather": nav_oaa,
        "dividend_global_fortress": nav_dgf,
        "convex_four_engine": nav_c4,
        "rate_cycle_allweather": nav_rca,
        "core_band_rebal": nav_band,
        "core_balanced": nav_bal,
        "core_aggressive": nav_agg,
        "core_defensive_rp": nav_def_rp,
        "quadrant_permanent": nav_quad,
        "global_rp_trend": nav_global,
        "hmm_regime_adaptive": nav_hmm,
        "hrp_graph_12y": nav_hrp,
        "dual_core_nn_balanced": nav_dual,
    }


def _simulate_classic_rules_11y(panel: dict, eval_days: pd.DatetimeIndex) -> dict[str, dict]:
    """基于本地 11 年全市场向量化运行 4 条经典短线规则（2015-07 至最新日，含费前/费后拆解）。"""
    all_days = panel["days"]
    op = panel["open"]
    cl = panel["close"]
    adj_cl = panel["adj_close"]
    adj_op = panel["adj_open"]
    adj_hi = panel["adj_high"]
    adj_lo = panel["adj_low"]
    vol = panel["vol"]
    amt = panel["amt"]
    tradable = panel["tradable"]
    seen = np.isfinite(cl) & (cl > 0) & np.isfinite(vol) & (vol > 0) & np.isfinite(amt) & (amt > 0)
    prev_cl = pd.DataFrame(cl).ffill().shift(1).to_numpy()
    at_up_open = panel["at_limit_up_open"]
    at_dn_open = panel["at_limit_dn_open"]
    limit_up_close = panel["at_limit_up_close"]

    df_c = pd.DataFrame(adj_cl)
    df_v = pd.DataFrame(np.where(seen, vol, np.nan))
    df_a = pd.DataFrame(np.where(seen, amt, np.nan))
    df_h = pd.DataFrame(adj_hi)
    df_l = pd.DataFrame(adj_lo)

    ma5 = df_c.rolling(5, min_periods=5).mean().to_numpy()
    ma10 = df_c.rolling(10, min_periods=10).mean().to_numpy()
    ma20 = df_c.rolling(20, min_periods=20).mean().to_numpy()
    ma60 = df_c.rolling(60, min_periods=60).mean().to_numpy()
    vma5 = df_v.rolling(5, min_periods=5).mean().to_numpy()
    vma20 = df_v.rolling(20, min_periods=20).mean().to_numpy()
    amt20 = df_a.rolling(20, min_periods=10).mean().to_numpy()

    ret1 = df_c.pct_change(1, fill_method=None).to_numpy()
    ret5 = df_c.pct_change(5, fill_method=None).to_numpy()
    ret10 = df_c.pct_change(10, fill_method=None).to_numpy()
    ret20 = df_c.pct_change(20, fill_method=None).to_numpy()
    prior_high20 = df_h.shift(1).rolling(20, min_periods=20).max().to_numpy()
    prior_high60 = df_h.shift(1).rolling(60, min_periods=60).max().to_numpy()
    prior_low10 = df_l.shift(1).rolling(10, min_periods=10).min().to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        v_ratio = vol / vma20
        v5_ratio = vma5 / vma20
        span = adj_hi - adj_lo
        p_pos = np.where(span > 0, (adj_cl - adj_lo) / span, 0.5)
        bias20 = adj_cl / ma20
        h60 = adj_cl / prior_high60 - 1.0
        ma_ratio = ma20 / ma60

    elig = panel["eligible"] & (panel["age"] >= 120) & (amt20 >= 30_000_000.0) & (cl >= 2.0)

    sig_trend = (
        elig & (adj_cl >= ma20) & (ma_ratio >= 1.0) & (ma_ratio <= 1.055)
        & (ret20 >= 0.03) & (ret20 <= 0.30) & (ret5 >= 0.0) & (ret5 <= 0.07)
        & (~limit_up_close) & (bias20 <= 1.13) & (v_ratio >= 1.2) & (v_ratio <= 1.8)
        & (p_pos >= 0.52) & ((h60 < -0.03) | (v_ratio >= 0.8))
    )

    near_ma20 = np.abs(adj_cl / ma20 - 1.0)
    near_ma60 = np.abs(adj_cl / ma60 - 1.0)
    body = np.abs(adj_cl - adj_op)
    lower_shadow = np.minimum(adj_op, adj_cl) - adj_lo
    candle = (
        (adj_cl >= adj_op) | (p_pos >= 0.5)
        | (lower_shadow >= np.maximum(body * 1.5, span * 0.25))
        | ((body <= span * 0.2) & (p_pos >= 0.45))
    )
    sig_support = (
        elig & (ma_ratio >= 0.98) & (ret10 > -0.08)
        & ((near_ma20 <= 0.03) | (near_ma60 <= 0.04))
        & (v_ratio <= 0.58) & (ret1 <= 0.010) & (p_pos >= 0.68)
        & ((cl / np.maximum(prev_cl, 1e-6) - 1.0) > -0.05) & candle
    )

    sig_turtle = elig & (adj_cl > prior_high20)

    stack = (adj_cl > ma5) & (ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60)
    stall = (v_ratio >= 2.5) & ((adj_cl <= adj_op) | (p_pos < 0.35)) & (ret5 < 0.12)
    sig_main = (
        elig & stack & (np.abs(adj_cl / ma5 - 1.0) <= 0.06) & (bias20 <= 1.18)
        & (ret20 >= 0.26) & (ret10 >= 0.10) & (ret5 >= 0.04) & (ret5 <= 0.10)
        & (~limit_up_close) & (v_ratio >= 1.1) & (v_ratio <= 2.7) & (v5_ratio >= 1.05)
        & (p_pos >= 0.55) & (v_ratio >= 1.6) & (~stall)
    )

    start_pos = int(all_days.searchsorted(eval_days[0]))
    n_tot = len(all_days)
    close_ff = pd.DataFrame(adj_cl).ffill().to_numpy(dtype=np.float64)
    open_f = adj_op.astype(np.float64)

    def run_sim(sig_mat: np.ndarray, exit_mode: str = "HORIZON", hold_days: int = 10, fee_scale: float = 1.0) -> tuple[pd.Series, float]:
        cash = 1_000_000.0
        buy_fee = 0.0012 * fee_scale
        sell_fee = 0.0023 * fee_scale
        pos: dict[int, list] = {}
        pending_buys: list[int] = []
        nav_arr = np.ones(n_tot, dtype=np.float64)
        total_traded_ratio = 0.0

        for t in range(start_pos, n_tot):
            eq_open = cash
            for j, st in pos.items():
                px = open_f[t, j] if np.isfinite(open_f[t, j]) else close_ff[t - 1, j]
                if np.isfinite(px) and px > 0:
                    eq_open += st[0] * px
            eq_open = max(eq_open, 1.0)

            to_del = []
            for j, st in pos.items():
                if st[2] and tradable[t, j] and (not at_dn_open[t, j]) and np.isfinite(open_f[t, j]):
                    gross = st[0] * open_f[t, j]
                    cash += gross * (1.0 - sell_fee)
                    total_traded_ratio += gross / eq_open
                    to_del.append(j)
            for j in to_del:
                del pos[j]

            slots = 5 - len(pos)
            if slots > 0 and pending_buys:
                buyable = [
                    j for j in pending_buys
                    if j not in pos and tradable[t, j] and (not at_up_open[t, j]) and np.isfinite(open_f[t, j]) and open_f[t, j] > 0
                ][:slots]
                if buyable:
                    per_cash = cash / max(slots, len(buyable))
                    for j in buyable:
                        spend = min(per_cash, cash)
                        if spend <= eq_open * 0.01:
                            break
                        shares = (spend * (1.0 - buy_fee)) / open_f[t, j]
                        pos[j] = [shares, t, False]
                        cash -= spend
                        total_traded_ratio += spend / eq_open

            eq = cash
            for j, st in pos.items():
                px = close_ff[t, j]
                if np.isfinite(px) and px > 0:
                    eq += st[0] * px
                if not st[2]:
                    if exit_mode == "TURTLE":
                        if seen[t, j] and np.isfinite(prior_low10[t, j]) and adj_cl[t, j] < prior_low10[t, j]:
                            st[2] = True
                    else:
                        if t - st[1] >= hold_days - 1:
                            st[2] = True
            nav_arr[t] = eq / 1_000_000.0

            hits = np.flatnonzero(sig_mat[t])
            if len(hits):
                order = np.argsort(-np.nan_to_num(amt20[t, hits], nan=0.0))[:12]
                pending_buys = [int(j) for j in hits[order]]
            else:
                pending_buys = []

        s = pd.Series(nav_arr[start_pos:], index=all_days[start_pos:]).reindex(eval_days).ffill().fillna(1.0)
        years_span = max((all_days[-1] - all_days[start_pos]).days / 365.25, 1.0)
        return s, (total_traded_ratio / 2.0) / years_span

    out = {}
    for rid, sig_mat, emode, hdays in (
        ("trend_breakout@1", sig_trend, "HORIZON", 10),
        ("support_pullback@1", sig_support, "HORIZON", 10),
        ("turtle_breakout@1", sig_turtle, "TURTLE", 10),
        ("main_wave@1", sig_main, "HORIZON", 10),
    ):
        net_s, ann_turn = run_sim(sig_mat, emode, hdays, fee_scale=1.0)
        gross_s, _ = run_sim(sig_mat, emode, hdays, fee_scale=0.0)
        yrs = (eval_days[-1] - eval_days[0]).days / 365.25
        out[rid] = {
            "nav": net_s,
            "gross_cagr": _clean_float(float((gross_s.iloc[-1] / gross_s.iloc[0]) ** (1.0 / yrs) - 1.0), 6),
            "net_cagr": _clean_float(float((net_s.iloc[-1] / net_s.iloc[0]) ** (1.0 / yrs) - 1.0), 6),
            "ann_turnover": _clean_float(ann_turn, 2),
        }
    return out


def _load_real_hs300(days: pd.DatetimeIndex) -> tuple[list[float | None], str]:
    """从 std/index_daily 读取真实 000300 沪深 300 指数收盘价（绝不静默向前填充尾部缺口）。"""
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT trading_date, close FROM read_parquet(?)
               WHERE code = '000300' AND trading_date BETWEEN ? AND ?
               ORDER BY trading_date""",
            [_parquets("index_daily", "2015"), str(days[0].date()), str(days[-1].date())],
        ).df()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    s = df.drop_duplicates("trading_date", keep="last").set_index("trading_date")["close"].sort_index()
    real_end = s.index[-1]
    base = float(s.iloc[0])
    aligned = s.reindex(days)
    out: list[float | None] = []
    last_val: float | None = None
    for dt in days:
        if dt > real_end:
            out.append(None)
        else:
            v = aligned.loc[dt]
            if pd.notna(v) and float(v) > 0:
                last_val = _clean_float(float(v) / base, 5)
            out.append(last_val)
    return out, str(real_end.date())


# ---------------------------------------------------------------------------
# 主重算入口：recompute_clean_11y()
# ---------------------------------------------------------------------------

def recompute_clean_11y(save: bool = True) -> dict:
    """用修复后的干净数据从头重算 11 年全周期全部 25 条策略净值与指标，原子落盘 JSON 供全站共用。"""
    end_day_str = _latest_market_date()
    stock_panel = _build_clean_stock_panel("2015-01-01", end_day_str)
    fin_panel = _build_clean_financial_panels(
        stock_panel["days"],
        stock_panel["ids"],
        stock_panel["close"],
        stock_panel["industries"],
        codes=stock_panel["codes"],
        actions=stock_panel["actions"],
    )
    alpha_navs = _compute_clean_alpha_navs(stock_panel, fin_panel)

    eval_days = stock_panel["days"][stock_panel["days"] >= AXIS_START]
    dates = [d.strftime("%Y-%m-%d") for d in eval_days]
    years = sorted({int(d[:4]) for d in dates})

    etf_panel = _load_etf_adj_panel("2015-01-01", end_day_str)
    ca_navs = _compute_clean_cross_asset_navs(
        alpha_navs["five_core_combo"],
        etf_panel,
        eval_days,
        p0_open=alpha_navs.get("five_core_combo_open"),
        alpha_navs=alpha_navs,
    )
    classic_res = _simulate_classic_rules_11y(stock_panel, eval_days)
    bench_nav, bench_end_date = _load_real_hs300(eval_days)

    ult_path = RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
    nn4_col = "NN4_三小神经网络(全市场)"
    nn4_nav = pd.Series(dtype=np.float64)
    if ult_path.exists():
        ult_df = pd.read_parquet(ult_path)
        if nn4_col in ult_df.columns:
            nn4_nav = ult_df[nn4_col].dropna()
    nn4_available = not nn4_nav.empty
    dual_available = not ca_navs["dual_core_nn_balanced"].dropna().empty

    def align_norm(series: pd.Series) -> list[float | None]:
        s = series.reindex(eval_days)
        valid = s.dropna()
        if valid.empty:
            return [None] * len(eval_days)
        return [_clean_float(value, 5) for value in s / float(valid.iloc[0])]

    def _classic_desc(base_desc: str, info: dict) -> str:
        gc = info["gross_cagr"] * 100
        nc = info["net_cagr"] * 100
        tn = info["ann_turnover"]
        return f"{base_desc}（费前年化 {gc:+.2f}% → 费后[0.35%/回合] {nc:+.2f}%，年均双边换手约 {tn:.1f} 倍）。"

    specs = [
        # --- 跨资产配置方案（13 套：含时代自适应旗舰 + 已按盲审整改的对照方案 + 9 套经典核卫/辅助） ---
        dict(
            id="online_adaptive_allweather",
            name="全天候在线策略竞争（五引擎自适应 · 零写死 · 去溢价）",
            short="在线策略竞争全天候",
            group="cross_asset",
            color="#0d9488",
            default_visible=True,
            link="/allocation?scheme=online_adaptive_allweather",
            desc="时代自适应旗舰（不写死单一风格、零事后挑冠、美股采用场外联接真实净值剔除场内溢价水分）：全部 5 条冻结基本面引擎按严格 T-1 滚动 2 年风险调整表现+逆波风险预算动态竞争配权（45%），搭配 18% 去溢价美股 + 17% 黄金 + 20% 国债，±5%偏离带。",
            nav=align_norm(ca_navs["online_adaptive_allweather"]),
        ),
        dict(
            id="dividend_global_fortress",
            name="红利现金流堡垒 × 全球双锚（±5%偏离带 · 去溢价前向对照）",
            short="红利现金流堡垒",
            group="cross_asset",
            color="#059669",
            default_visible=True,
            link="/allocation?scheme=dividend_global_fortress",
            desc="前向对照方案（已剔除 2022-12 起美股 ETF 溢价扩张水分；含历史红利风格暴露，非严格冻结样本外）：50% 红利现金流双核 + 20% 黄金 + 20% 去溢价美股 + 10% 十年国债，±5%偏离带低换手。",
            nav=align_norm(ca_navs["dividend_global_fortress"]),
        ),
        dict(
            id="convex_four_engine",
            name="四维红利转债对照（已对齐实盘 511380 口径 · 温度门控）",
            short="四维红利转债对照",
            group="cross_asset",
            color="#d97706",
            default_visible=False,
            link="/allocation?scheme=convex_four_engine",
            desc="盲审整改版对照：转债腿回测已严格对齐实盘可买 511380（消除与 B1 单券 6.1%/年 错配），并剔除美股溢价水分；实盘增加 B1 双低温度门控（当前 95% 高估分位自动归 0 转债防接盘）。",
            nav=align_norm(ca_navs["convex_four_engine"]),
        ),
        dict(
            id="rate_cycle_allweather",
            name="宏观利率周期质量红利（实验对照 · 已由在线竞争替代）",
            short="利率周期对照",
            group="cross_asset",
            color="#2563eb",
            default_visible=False,
            link="/allocation?scheme=rate_cycle_allweather",
            desc="实验对照（盲审实证简单 10Y 利率切换弱于固定混合，且已去美股溢价水分）：建议优先关注「全天候在线策略竞争」替代单一利率规则切换。",
            nav=align_norm(ca_navs["rate_cycle_allweather"]),
        ),
        dict(
            id="core_band_rebal",
            name="核卫固定权重 + 5% 偏离带",
            short="核卫5%偏离带",
            group="cross_asset",
            color="#b55432",
            default_visible=True,
            link="/allocation?scheme=core_band_rebal",
            desc="实盘主锚推荐（独立干净重算）：45% 五项基本面 + 20% 黄金 + 7.5% 纳指 + 7.5% 标普 + 20% 五年国债，仅偏离超 ±5% 触发调仓。",
            nav=align_norm(ca_navs["core_band_rebal"]),
        ),
        dict(
            id="hmm_regime_adaptive",
            name="三态高斯混合宏观择态（GMM）",
            short="三态GMM择态",
            group="cross_asset",
            color="#7a4b9e",
            default_visible=True,
            link="/allocation?scheme=hmm_regime_adaptive",
            desc="活态辅助：基于 4 维宏观观测在线拟合三态对角 GMM，平滑切换顺风/均衡/防守权重。",
            nav=align_norm(ca_navs["hmm_regime_adaptive"]),
        ),
        dict(
            id="hrp_graph_12y",
            name="45% 债券封顶层次风险平价（HRP）",
            short="45%债封顶HRP",
            group="cross_asset",
            color="#2f7a55",
            default_visible=True,
            link="/allocation?scheme=hrp_graph_12y",
            desc="防守型：Ward 层次聚类 + 递归二分逆方差配权，国债与城投债上限 45%，11 年极致稳健。",
            nav=align_norm(ca_navs["hrp_graph_12y"]),
        ),
        dict(
            id="quadrant_permanent",
            name="纯 ETF 四象限永久组合",
            short="四象限永久",
            group="cross_asset",
            color="#c88a2e",
            default_visible=True,
            link="/allocation?scheme=quadrant_permanent",
            desc="极简零参数：25% 红利 + 25% 黄金 + 25% 美股 + 25% 国债，纯场内 ETF 免挑个股。",
            nav=align_norm(ca_navs["quadrant_permanent"]),
        ),
        dict(
            id="global_rp_trend",
            name="全球 16 资产风险平价 + 趋势",
            short="全球16资产RP",
            group="cross_asset",
            color="#3e7b8f",
            default_visible=False,
            link="/allocation?scheme=global_rp_trend",
            desc="覆盖 A 股、港股、美欧日、黄金、商品、债与转债六大簇，逆波风险平价 + 120 日趋势防崩。",
            nav=align_norm(ca_navs["global_rp_trend"]),
        ),
        dict(
            id="core_balanced",
            name="核卫平衡配置（月度再平衡）",
            short="核卫平衡月调",
            group="cross_asset",
            color="#9c4221",
            default_visible=False,
            link="/allocation?scheme=core_balanced",
            desc="静态经典对照：45% 五项基本面 + 20% 黄金 + 10% 纳指 + 5% 标普 + 10% 十年债 + 10% 五年债，每 20 交易日固定再平衡。",
            nav=align_norm(ca_navs["core_balanced"]),
        ),
        dict(
            id="core_defensive_rp",
            name="核卫稳健风险平价",
            short="核卫稳健RP",
            group="cross_asset",
            color="#4f6b3a",
            default_visible=False,
            link="/allocation?scheme=core_defensive_rp",
            desc="五项基本面组合 + 黄金 + 国债 + 美欧 60 日波动率倒数动态平衡，样本外回撤极低。",
            nav=align_norm(ca_navs["core_defensive_rp"]),
        ),
        dict(
            id="core_aggressive",
            name="核卫进取配置（55% 选股）",
            short="核卫进取",
            group="cross_asset",
            color="#c0392b",
            default_visible=False,
            link="/allocation?scheme=core_aggressive",
            desc="高弹性核卫：55% 五项基本面组合 + 20% 黄金 + 15% 美股 + 10% 国债，月度再平衡。",
            nav=align_norm(ca_navs["core_aggressive"]),
        ),
        dict(
            id="dual_core_nn_balanced",
            name="静活双核核卫平衡（9年 · 外部神经文件）",
            short="静活双核平衡",
            group="cross_asset",
            color="#8e44ad",
            default_visible=False,
            is_external_research=True,
            available=dual_available,
            status_note=None if dual_available else "外部神经网络净值文件缺失，当前分仓不可计算",
            link="/allocation?scheme=dual_core_nn_balanced",
            desc=(
                "外部研究文件融合（未随本次底层财报重算）：22.5% 干净五项基本面 + 22.5% 外部小神经网络（1x 基础费率年化 +15.45%/夏普 0.63；3x 压力费率 +12.78%–+12.90%/夏普 0.53） + 20% 黄金 + 15% 美股 + 20% 国债。"
                if dual_available
                else "外部神经网络净值文件缺失，当前分仓不可计算（未以五项基本面净值替代）。"
            ),
            nav=align_norm(ca_navs["dual_core_nn_balanced"]) if dual_available else [None] * len(eval_days),
        ),
        # --- 核心合成与实证选股规则（7 基本面 + 五项组合） ---
        dict(
            id="five_core_combo",
            name="五项基本面组合（纯股核心）",
            short="五项基本面组合",
            group="alpha_core",
            color="#d9534f",
            default_visible=True,
            link="/alpha-rules",
            desc="纯 A 股选股基石（干净重算）：中大盘低波(25%) + 低换手现金红利(25%) + 持续红利(15%) + 毛利质量(20%) + F 分价值(15%)。",
            nav=align_norm(alpha_navs["five_core_combo"]),
        ),
        dict(
            id="lowvol_cash_large@1",
            name="中大盘低波现金流",
            short="中大盘低波",
            group="alpha_core",
            color="#b85d19",
            default_visible=False,
            link="/alpha-rules?rule=lowvol_cash_large@1#alpha-live",
            desc="实证选股（已排除金融股）：0.6·R(−vol20) + 0.2·R(经营现金流/净利) + 0.2·R(ROE)。",
            nav=align_norm(alpha_navs["lowvol_cash_large@1"]),
        ),
        dict(
            id="lowturn_fcf_dividend@1",
            name="低换手现金流红利",
            short="低换手现金红利",
            group="alpha_core",
            color="#a93226",
            default_visible=True,
            link="/alpha-rules?rule=lowturn_fcf_dividend@1#alpha-live",
            desc="混合股息率 + FCF 收益率 + 低换手 + 低波 + ROE（已排除金融股、校准股本、CapEx 缺失不填0），单行业上限 2 只。",
            nav=align_norm(alpha_navs["lowturn_fcf_dividend@1"]),
        ),
        dict(
            id="dividend_lowvol_hold@1",
            name="持续红利低波·低换手",
            short="持续红利低波",
            group="alpha_core",
            color="#6c5ce7",
            default_visible=False,
            link="/alpha-rules?rule=dividend_lowvol_hold@1#alpha-live",
            desc="纯分红 PIT：连续派息 ≥ 2 年，混合股息率 + 60 日低波，三倍缓冲保留区降低换手。",
            nav=align_norm(alpha_navs["dividend_lowvol_hold@1"]),
        ),
        dict(
            id="lowvol_cash_sectorcap@1",
            name="行业分散低波现金流",
            short="行业分散低波",
            group="alpha_core",
            color="#1e8449",
            default_visible=False,
            link="/alpha-rules?rule=lowvol_cash_sectorcap@1#alpha-live",
            desc="财报 + 低波（已排除金融股），设置单申万一级行业最多 3 只上限。",
            nav=align_norm(alpha_navs["lowvol_cash_sectorcap@1"]),
        ),
        dict(
            id="gross_quality_accrual@1",
            name="毛利质量与低应计",
            short="毛利质量低应计",
            group="alpha_core",
            color="#2471a3",
            default_visible=False,
            link="/alpha-rules?rule=gross_quality_accrual@1#alpha-live",
            desc="Novy-Marx + Sloan 会计硬质量（已排除金融股与滞后财报），成长质量周期与红利互补。",
            nav=align_norm(alpha_navs["gross_quality_accrual@1"]),
        ),
        dict(
            id="fscore_deep_value@1",
            name="财务健康 F 分深度价值",
            short="F分深度价值",
            group="alpha_core",
            color="#117a65",
            default_visible=False,
            link="/alpha-rules?rule=fscore_deep_value@1#alpha-live",
            desc="E/P + B/P + FCF 收益率 + 严格 TTM-TTM ΔROE + 低资产增速 + 低波（已排除金融股并校准股本）。",
            nav=align_norm(alpha_navs["fscore_deep_value@1"]),
        ),
        dict(
            id="dividend_lowvol_smooth@1",
            name="纯现金红利低波·平滑风控",
            short="平滑红利低波",
            group="alpha_core",
            color="#5d6d7e",
            default_visible=False,
            link="/alpha-rules?rule=dividend_lowvol_smooth@1#alpha-live",
            desc="纯分红 PIT + MA60 市场广度平滑控仓。",
            nav=align_norm(alpha_navs["dividend_lowvol_smooth@1"]),
        ),
        # --- 实证量价对照（2 条） ---
        dict(
            id="pv_lowvol_steady@1",
            name="纯量价60日低波稳健轮动",
            short="纯量价低波",
            group="alpha_pv",
            color="#8d6e63",
            default_visible=False,
            link="/alpha-rules?rule=pv_lowvol_steady@1#alpha-live",
            desc="纯量价参考对照：100% 零财报低波轮动，拉长至 11 年在弱市阶段明显承压。",
            nav=align_norm(alpha_navs["pv_lowvol_steady@1"]),
        ),
        dict(
            id="vcp_breadth_breakout@1",
            name="广度门控 VCP 缩量突破",
            short="VCP缩量突破",
            group="alpha_pv",
            color="#7f8c8d",
            default_visible=False,
            link="/alpha-rules?rule=vcp_breadth_breakout@1#alpha-live",
            desc="纯量价右侧对照：近 3 年阶段有效，但 11 年全周期年化负收益，绝不藏拙。",
            nav=align_norm(alpha_navs["vcp_breadth_breakout@1"]),
        ),
        # --- 既有经典短线规则（4 条 11 年完整拉长，透明拆分费前/费后） ---
        dict(
            id="trend_breakout@1",
            name="趋势突破（经典短线·11年）",
            short="趋势突破",
            group="classic",
            color="#e67e22",
            default_visible=False,
            link="/rules#rule-definitions",
            desc=_classic_desc("经典短线 11 年实测：均线多头放量突破，T+1 开盘撮合、最多 5 只、持有 10 日退出", classic_res["trend_breakout@1"]),
            nav=align_norm(classic_res["trend_breakout@1"]["nav"]),
            cost_breakdown={k: v for k, v in classic_res["trend_breakout@1"].items() if k != "nav"},
        ),
        dict(
            id="support_pullback@1",
            name="缩量回踩支撑（经典短线·11年）",
            short="缩量回踩",
            group="classic",
            color="#d4ac0d",
            default_visible=False,
            link="/rules#rule-definitions",
            desc=_classic_desc("经典短线 11 年实测：缩量回踩 MA20/MA60 企稳，T+1 开盘撮合、最多 5 只、持有 10 日退出", classic_res["support_pullback@1"]),
            nav=align_norm(classic_res["support_pullback@1"]["nav"]),
            cost_breakdown={k: v for k, v in classic_res["support_pullback@1"].items() if k != "nav"},
        ),
        dict(
            id="turtle_breakout@1",
            name="海龟通道突破（经典短线·11年）",
            short="海龟通道",
            group="classic",
            color="#16a085",
            default_visible=False,
            link="/rules#rule-definitions",
            desc=_classic_desc("经典短线 11 年实测：突破 20 日高点入场、跌破 10 日低点退出，T+1 开盘撮合、最多 5 只", classic_res["turtle_breakout@1"]),
            nav=align_norm(classic_res["turtle_breakout@1"]["nav"]),
            cost_breakdown={k: v for k, v in classic_res["turtle_breakout@1"].items() if k != "nav"},
        ),
        dict(
            id="main_wave@1",
            name="主升浪（经典短线·11年）",
            short="主升浪",
            group="classic",
            color="#c03978",
            default_visible=False,
            link="/rules#rule-definitions",
            desc=_classic_desc("经典短线 11 年实测：均线多头加速排除放量滞涨，T+1 开盘撮合、最多 5 只、持有 10 日退出", classic_res["main_wave@1"]),
            nav=align_norm(classic_res["main_wave@1"]["nav"]),
            cost_breakdown={k: v for k, v in classic_res["main_wave@1"].items() if k != "nav"},
        ),
        # --- AI 影子盘对照（外部研究文件） ---
        dict(
            id="nn4_all",
            name="三小神经网络集成（外部研究文件 · 影子盘）",
            short="三小神经网络",
            group="ai_shadow",
            color="#5b2c6f",
            default_visible=False,
            is_external_research=True,
            available=nn4_available,
            status_note=None if nn4_available else "外部神经网络净值文件缺失，当前分仓不可计算",
            link="/alpha-rules#adaptive-ml",
            desc=(
                "外部研究文件（含 3x 压力费率年化 12.78%–12.90% / 夏普 0.53 / 回撤 −40.92% 与基础 1x 费率曲线 +15.45% / 夏普 0.63 / 回撤 −40.73%），未随本次底层财报重算；单策略容量约 500 万，暂不建议重仓。"
                if nn4_available
                else "外部神经网络净值文件缺失，当前曲线不可计算。"
            ),
            nav=align_norm(nn4_nav) if nn4_available else [None] * len(eval_days),
        ),
        # --- 宽基市场基准 ---
        dict(
            id="benchmark_hs300",
            name="沪深 300 价格指数（不含分红）",
            short="沪深300基准",
            group="benchmark",
            color="#2b6cb0",
            default_visible=True,
            link="/market",
            desc="沪深 300 为价格指数（不含约 2%/年分红再投）；策略净值含分红再投，相对基准超额含约 2 个百分点/年分红差。",
            nav=bench_nav,
        ),
    ]

    is_end_idx = next((i for i, d in enumerate(dates) if d > "2020-12-31"), len(dates)) - 1
    oos_start_idx = next((i for i, d in enumerate(dates) if d >= "2021-01-01"), 0)

    strategies = []
    for sp in specs:
        nav = sp["nav"]
        m_full = compute_interval_metrics(dates, nav, bench_nav, 0, len(dates) - 1, rf=RF_ANNUAL)
        m_is = compute_interval_metrics(dates, nav, bench_nav, 0, is_end_idx, rf=RF_ANNUAL)
        m_oos = compute_interval_metrics(dates, nav, bench_nav, oos_start_idx, len(dates) - 1, rf=RF_ANNUAL)
        yearly, win_years = compute_yearly_returns(dates, nav, years)
        roll_1y_win, roll_3y_win = compute_rolling_stats(nav)
        strategies.append({
            "id": sp["id"],
            "name": sp["name"],
            "short": sp["short"],
            "group": sp["group"],
            "group_label": GROUP_LABELS[sp["group"]],
            "color": sp["color"],
            "default_visible": sp["default_visible"],
            "is_external_research": bool(sp.get("is_external_research", False)),
            "available": bool(sp.get("available", True)),
            "status_note": sp.get("status_note"),
            "link": sp["link"],
            "desc": sp["desc"],
            "start_date": m_full["start_date"],
            "end_date": m_full["end_date"],
            "metrics_full": m_full,
            "metrics_is": m_is,
            "metrics_oos": m_oos,
            "yearly": yearly,
            "win_years": win_years,
            "roll_1y_win": roll_1y_win,
            "roll_3y_win": roll_3y_win,
            "cost_breakdown": sp.get("cost_breakdown"),
            "nav": nav,
        })

    now_bj = datetime.now(BJ).isoformat(timespec="seconds")
    generation_id = f"{datetime.now(BJ).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
    payload = {
        "meta": {
            "generation_id": generation_id,
            "generated_at": now_bj,
            "data_cutoff": end_day_str,
            "start_date": dates[0],
            "end_date": dates[-1],
            "trading_days": len(dates),
            "years": years,
            "rf_annual": RF_ANNUAL,
            "benchmark_id": "benchmark_hs300",
            "benchmark_name": "沪深 300 价格指数（不含分红）",
            "benchmark_end_date": bench_end_date,
            "strategy_count": len(strategies),
            "delisted_stock_count": 256,
            "clean_pit_engine": True,
            "execution_note": "统一无风险利率 rf=2.0% · 干净 PIT 财报口径（排除金融股工业 FCF、全周期腾讯/送转股本校准、含 256 只退市股）、T+1 开盘撮合与逐券顺延涨跌停阻塞；沪深 300 为价格指数（不含约 2%/年分红再投，超额含约 2 个百分点/年分红差）。",
            "groups": [{"id": gid, "label": glabel} for gid, glabel in GROUPS],
        },
        "dates": dates,
        "strategies": strategies,
    }

    # 构建结构化 clean_11y_metrics.json（供 /allocation 与 /alpha-rules 动态读取）
    by_id = {st["id"]: st for st in strategies}

    def _pack_summary(st: dict) -> dict:
        mf = st["metrics_full"]
        mi = st["metrics_is"]
        mo = st["metrics_oos"]
        is_9y = bool(st["start_date"] and st["start_date"] >= "2018-01-01")
        return {
            "id": st["id"],
            "name": st["name"],
            "short": st["short"],
            "group": st["group"],
            "period_label": "9 年干净重算" if is_9y else "11 年干净重算",
            "start_date": st["start_date"],
            "end_date": st["end_date"],
            "cagr": mf["cagr"],
            "total_return": mf["total_return"],
            "ann_vol": mf["ann_vol"],
            "sharpe": mf["sharpe"],
            "calmar": mf["calmar"],
            "max_dd": mf["max_dd"],
            "month_win_rate": mf["month_win_rate"],
            "win_years": st["win_years"],
            "roll_1y": st["roll_1y_win"],
            "roll_3y": st["roll_3y_win"],
            "is_cagr": None if is_9y else mi["cagr"],
            "is_sharpe": None if is_9y else mi["sharpe"],
            "is_dd": None if is_9y else mi["max_dd"],
            "oos_cagr": mo["cagr"],
            "oos_sharpe": mo["sharpe"],
            "oos_dd": mo["max_dd"],
            "oos_win_years": f"{sum(1 for yr in range(2021, max(years) + 1) if (st['yearly'].get(str(yr)) or 0) > 0)}/{sum(1 for yr in range(2021, max(years) + 1) if st['yearly'].get(str(yr)) is not None)}",
            "yearly": st["yearly"],
        }

    comparison = {}
    for sid, old in LEGACY_11Y_BASELINE.items():
        if sid in by_id:
            cur = by_id[sid]["metrics_full"]
            comparison[sid] = {
                "name": by_id[sid]["name"],
                "old_cagr": old["cagr"],
                "new_cagr": cur["cagr"],
                "diff_cagr": _clean_float((cur["cagr"] or 0.0) - old["cagr"], 6),
                "old_sharpe": old["sharpe"],
                "new_sharpe": cur["sharpe"],
                "old_max_dd": old["max_dd"],
                "new_max_dd": cur["max_dd"],
                "note": old["note"],
            }

    clean_metrics = {
        "generation_id": generation_id,
        "computed_at": now_bj,
        "data_cutoff": end_day_str,
        "benchmark_end_date": bench_end_date,
        "start_date": dates[0],
        "is_window": f"{dates[0]}..2020-12-31",
        "oos_window": f"2021-01-01..{dates[-1]}",
        "rf_annual": RF_ANNUAL,
        "delisted_stock_count": 256,
        "rules": {
            st["id"]: _pack_summary(st)
            for st in strategies
            if st["group"] in ("alpha_core", "alpha_pv", "benchmark")
        },
        "schemes": {
            st["id"]: _pack_summary(st)
            for st in strategies
            if st["group"] == "cross_asset"
        },
        "comparison": comparison,
    }

    if save:
        BACKTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
        curves_tmp = CURVES_JSON_PATH.with_name(f".{CURVES_JSON_PATH.name}.{os.getpid()}.tmp")
        metrics_tmp = CLEAN_METRICS_PATH.with_name(f".{CLEAN_METRICS_PATH.name}.{os.getpid()}.tmp")
        curves_tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        metrics_tmp.write_text(
            json.dumps(clean_metrics, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(curves_tmp, CURVES_JSON_PATH)
        os.replace(metrics_tmp, CLEAN_METRICS_PATH)
        _CACHE["mtime"] = CURVES_JSON_PATH.stat().st_mtime
        _CACHE["payload"] = payload
        _METRICS_CACHE["mtime"] = CLEAN_METRICS_PATH.stat().st_mtime
        _METRICS_CACHE["payload"] = clean_metrics
    return payload


def _augment_with_long_horizon_20y(data: dict) -> dict:
    """将 20.8 年双审主力 ETF 与 20.6 年全行业四维选股（及未来 16 年深度学习 v2）无缝融合进多年度滚动回测主面板（2006–2026）。"""
    if not LONG_HORIZON_20Y_PATH.exists():
        return data
    try:
        lh = json.loads(LONG_HORIZON_20Y_PATH.read_text(encoding="utf-8"))
    except Exception:
        return data
    lh_dates: list[str] = lh.get("dates") or []
    lh_strats: dict = lh.get("strategies") or {}
    if not lh_dates or not lh_strats:
        return data

    base_dates: list[str] = list(data.get("dates") or [])
    if not base_dates:
        return data

    merged_dates = sorted(set(lh_dates) | set(base_dates))
    if TRADING_CALENDAR_PATH.exists():
        calendar = pd.read_parquet(TRADING_CALENDAR_PATH, columns=["trading_date"])
        sessions = pd.DatetimeIndex(calendar["trading_date"]).unique().sort_values()
        if sessions[0] <= pd.Timestamp(merged_dates[0]) and sessions[-1] >= pd.Timestamp(merged_dates[-1]):
            merged_dates = sessions[(sessions >= merged_dates[0]) & (sessions <= merged_dates[-1])].strftime("%Y-%m-%d").tolist()
    idx_map = {d: i for i, d in enumerate(merged_dates)}
    n_all = len(merged_dates)
    years = sorted({int(d[:4]) for d in merged_dates})

    def align_series(src_dates: list[str], src_nav: list[float | None]) -> list[float | None]:
        out: list[float | None] = [None] * n_all
        for d, v in zip(src_dates, src_nav):
            pos = idx_map.get(d)
            if pos is not None and v is not None and math.isfinite(float(v)) and float(v) > 0:
                out[pos] = float(v)
        return out

    def splice_back(pre_aligned: list[float | None], base_aligned: list[float | None]) -> list[float | None]:
        """保持 2015-07-01 起既有实盘净值逐日不变，在其首个有效点处按精确比例无缝衔接 2006–2015 前溯段。"""
        out = list(base_aligned)
        first_base_i = next((i for i, v in enumerate(base_aligned) if v is not None and v > 0), None)
        if first_base_i is None:
            return list(pre_aligned)
        anchor_pre = pre_aligned[first_base_i]
        if anchor_pre is None or anchor_pre <= 0:
            # 若接点当天恰好缺失，往前找最近 5 个交易日内有效点对齐
            for back in range(1, 6):
                if first_base_i - back >= 0 and pre_aligned[first_base_i - back] is not None and pre_aligned[first_base_i - back] > 0:
                    anchor_pre = pre_aligned[first_base_i - back]
                    break
        if anchor_pre is not None and anchor_pre > 0:
            scale = base_aligned[first_base_i] / anchor_pre
            for i in range(first_base_i):
                if pre_aligned[i] is not None and pre_aligned[i] > 0:
                    out[i] = round(pre_aligned[i] * scale, 6)
        return out

    def splice_forward(arch_aligned: list[float | None], live_aligned: list[float | None]) -> list[float | None]:
        """保留 20 年长周期主曲线既有历史不变；当每日重算的 11 年原账已有更新交易日时，自末日按精确比例前向接续而不倒退。"""
        out = list(arch_aligned)
        last_arch_i = next((i for i in range(n_all - 1, -1, -1) if arch_aligned[i] is not None and arch_aligned[i] > 0), None)
        if last_arch_i is None:
            return list(live_aligned)
        last_live_i = next((i for i in range(n_all - 1, -1, -1) if live_aligned[i] is not None and live_aligned[i] > 0), None)
        if last_live_i is None or last_live_i <= last_arch_i:
            return out
        anchor_live = live_aligned[last_arch_i]
        if anchor_live is None or anchor_live <= 0:
            for back in range(1, 6):
                if last_arch_i - back >= 0 and live_aligned[last_arch_i - back] is not None and live_aligned[last_arch_i - back] > 0:
                    anchor_live = live_aligned[last_arch_i - back]
                    break
        if anchor_live is not None and anchor_live > 0:
            scale = arch_aligned[last_arch_i] / anchor_live
            for i in range(last_arch_i + 1, n_all):
                if live_aligned[i] is not None and live_aligned[i] > 0:
                    out[i] = round(live_aligned[i] * scale, 6)
        return out

    # 读取 20.6 年全市场实证规则与经典短线回补净值（2006-05-08 起）
    rules_20y_aligned: dict[str, list[float | None]] = {}
    if LONG_HORIZON_20Y_RULES_PATH.exists():
        try:
            r20_df = pd.read_parquet(LONG_HORIZON_20Y_RULES_PATH)
            r20_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in r20_df.index]
            for col in r20_df.columns:
                rules_20y_aligned[str(col)] = align_series(
                    r20_dates, [None if pd.isna(v) else float(v) for v in r20_df[col].to_numpy()]
                )
        except Exception:
            pass

    bench_id = data["meta"].get("benchmark_id", "hs300_bench")
    old_strategies = list(data.get("strategies") or [])

    # 将沪深300基准无缝前溯至 2006-03-01（2015-07-01 之后保持原曲线逐日不变）
    bench_20y_raw = (lh_strats.get("benchmark_hs300") or {}).get("nav") or []
    bench_20y_aligned = align_series(lh_dates, bench_20y_raw) if bench_20y_raw else [None] * n_all

    old_bench = next((s for s in old_strategies if s["id"] == bench_id), None)
    if old_bench:
        bench_nav_full = splice_back(bench_20y_aligned, align_series(base_dates, old_bench["nav"]))
    else:
        bench_nav_full = bench_20y_aligned

    gaps = [index for index in range(1, n_all - 1)
            if not bench_nav_full[index] and bench_nav_full[index - 1] and bench_nav_full[index + 1]]
    if gaps:
        from invest.modules.data.index_bars import load_index_daily

        observations = load_index_daily("000300", date.fromisoformat(merged_dates[gaps[0] - 1]),
                                        date.fromisoformat(merged_dates[gaps[-1]]))
        prices = {str(row.trading_date)[:10]: row.close for row in observations.itertuples() if row.close > 0}
        for index in gaps:
            previous = prices.get(merged_dates[index - 1])
            current = prices.get(merged_dates[index])
            if previous and current:
                bench_nav_full[index] = bench_nav_full[index - 1] * current / previous

    # 重新对齐既有 11 年策略到 20.8 年主时间轴
    is_end_str = "2020-12-31"
    oos_start_str = "2021-01-01"
    lo_is = 0
    hi_is = max(0, next((i for i in range(n_all - 1, -1, -1) if merged_dates[i] <= is_end_str), n_all - 1))
    lo_oos = next((i for i, d in enumerate(merged_dates) if d >= oos_start_str), 0)

    def make_strategy_record(
        sid: str,
        name: str,
        short: str,
        group: str,
        group_label: str,
        color: str,
        default_visible: bool,
        link: str,
        desc: str,
        nav_aligned: list[float | None],
        *,
        is_external: bool = False,
        cost_breakdown: dict | None = None,
    ) -> dict:
        valid_idxs = [i for i, v in enumerate(nav_aligned) if v is not None and v > 0]
        s_dt = merged_dates[valid_idxs[0]] if valid_idxs else None
        e_dt = merged_dates[valid_idxs[-1]] if valid_idxs else None
        m_full = compute_interval_metrics(merged_dates, nav_aligned, bench_nav_full, 0, n_all - 1, rf=RF_ANNUAL)
        m_is = compute_interval_metrics(merged_dates, nav_aligned, bench_nav_full, lo_is, hi_is, rf=RF_ANNUAL)
        m_oos = compute_interval_metrics(merged_dates, nav_aligned, bench_nav_full, lo_oos, n_all - 1, rf=RF_ANNUAL)
        yearly, win_y = compute_yearly_returns(merged_dates, nav_aligned, years)
        r1, r3 = compute_rolling_stats(nav_aligned)
        return {
            "id": sid,
            "name": name,
            "short": short,
            "group": group,
            "group_label": group_label,
            "color": color,
            "default_visible": default_visible,
            "is_external_research": is_external,
            "available": len(valid_idxs) >= 2,
            "status_note": (
                "净值样本不足" if len(valid_idxs) < 2 else
                f"实有净值截至 {e_dt}，此后暂无数据。" if e_dt < merged_dates[-1] else None
            ),
            "link": link,
            "desc": desc,
            "start_date": s_dt,
            "end_date": e_dt,
            "metrics_full": m_full,
            "metrics_is": m_is,
            "metrics_oos": m_oos,
            "yearly": yearly,
            "win_years": win_y,
            "roll_1y_win": r1,
            "roll_3y_win": r3,
            "cost_breakdown": cost_breakdown,
            "nav": nav_aligned,
        }

    new_20y_specs = [
        (
            "p_vm30_allweather",
            "极简波动率管理全天候（P-VM30 · 全ETF · 20.8年双审主力）",
            "极简波管全天候(20Y)",
            "long_20y",
            "20年双审主力",
            "#c65336",
            True,
            "/allocation?scheme=p_vm30_allweather",
            "20.8 年双盲审主力全 ETF 方案：四核心 + Moreira-Muir 42D 波动率管理 + 200D 熊市刹车 + 13% 波动封顶 + QDII≤28.5% / 黄金≤25%。",
        ),
        (
            "lvbap30_adaptive",
            "时代自适应全天候 2.0（LVBAP-30 · 低回撤旗舰 · 20.8年）",
            "时代自适应2.0(20Y)",
            "long_20y",
            "20年双审主力",
            "#1a56db",
            True,
            "/allocation?scheme=lvbap30_adaptive",
            "20.8 年低回撤旗舰：P-VM30 底座叠加美中金丝雀 + Man AHL 多尺度饱和趋势与硬资产防御池，最大回撤由 −43.4% 压缩至 −14.7%。",
        ),
        (
            "p_vm30_allsec30",
            "波管全天候 × 全行业四维 30 股（P-VM30 × AllSec-Int30 · 20.6年双审）",
            "波管×四维30股(20Y)",
            "long_20y",
            "20年双审主力",
            "#0f766e",
            True,
            "/allocation?scheme=p_vm30_allsec30",
            "20.6 年双盲审 ETF×个股融合主力：P-VM30 跨资产外壳 + 去微盘全行业四维多因子 30 股（行业内中性化、季频财报对齐、已过零 TQ 与整百股实盘验证）。",
        ),
        (
            "lvbap30_allsec30",
            "时代自适应 2.0 × 全行业四维 30 股（LVBAP-30 × AllSec-Int30 · 20.6年）",
            "自适应×四维30股(20Y)",
            "long_20y",
            "20年双审主力",
            "#7c3aed",
            True,
            "/allocation?scheme=lvbap30_allsec30",
            "20.6 年低回撤 ETF×个股融合旗舰：LVBAP-30 非对称尾部危机保护叠加全行业四维多因子 30 股，20.6 年卡玛领先。",
        ),
        (
            "lowrate_cb_reserve",
            "低利率全天候 + 纯PIT转债温度计（80% P-VM30 + 20% 休眠正凸性 · 20.8年）",
            "低利率转债温度计(20Y)",
            "long_20y",
            "20年双审主力",
            "#b45309",
            False,
            "/allocation?scheme=lowrate_cb_reserve",
            "应对 1.5% 低利率常态：80% P-VM30 底仓 + 20% 纯 PIT 全市场转债双低温度门控（>85% 过热自动归 0 转回原生国债）。",
        ),
    ]

    merged_strategies: list[dict] = []
    added_ids: set[str] = set()
    for sid, name, short, grp, glbl, color, dvis, link, desc in new_20y_specs:
        st_lh = lh_strats.get(sid)
        if not st_lh or not st_lh.get("nav"):
            continue
        nav_al = align_series(lh_dates, st_lh["nav"])
        merged_strategies.append(
            make_strategy_record(sid, name, short, grp, glbl, color, dvis, link, desc, nav_al)
        )
        added_ids.add(sid)

    # 若 RTX 3090 深度学习 v2（去微盘 19 年/16 年全样本外双审版）曲线已落盘，优先挂载 19 年真闭卷版（2008-01 起含 08 危机）
    ai_nav_path = ROUND11B_AI_19Y_NAVS_PATH if ROUND11B_AI_19Y_NAVS_PATH.exists() else ROUND11B_AI_NAVS_PATH
    if ai_nav_path.exists():
        try:
            ai_df = pd.read_parquet(ai_nav_path)
            ai_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in ai_df.index]
            is_19y = ai_nav_path == ROUND11B_AI_19Y_NAVS_PATH
            ai_specs = [
                (
                    "Dual_v2_Neut_in_PVM30_19Y" if is_19y else "Dual_v2_Neut_in_PVM30",
                    "p_vm30_dual_ai_v2",
                    "波管全天候 × 二代AI静活双核（RTX 3090 · 19年真闭卷OOS含08危机）" if is_19y else "波管全天候 × 二代AI静活双核（RTX 3090 · 16年OOS双审前向）",
                    "波管×AI双核v2(19Y)" if is_19y else "波管×AI双核v2(16Y)",
                    "long_20y",
                    "20年双审主力",
                    "#be123c",
                    True,
                    "/allocation?scheme=p_vm30_dual_ai_v2",
                    "持衡+明镜双长老放行上线前向模拟盘（2008-01起补齐早期6个闭卷点，完整历经08危机仅跌−8.9%、19年+10.49%/Sh 0.92；2011–26后段100%原样保留，11.4年纯PIT +11.88%/回撤−10.0%/Sh 1.13）。",
                ),
                (
                    "STOCK_NNv2_Neut_Q_19Y" if is_19y else "STOCK_NNv2_Neut_Q",
                    "ai_deep_v2_stock",
                    "三小神经 v2 去微盘中大盘纯股（RTX 3090 · 19年OOS · 影子观察）" if is_19y else "三小神经 v2 去微盘中大盘纯股（RTX 3090 · 16年OOS · 影子观察）",
                    "三小神经v2纯股(19Y)" if is_19y else "三小神经v2纯股(16Y)",
                    "ai_shadow",
                    "AI 影子盘观察",
                    "#9333ea",
                    False,
                    "/allocation?scheme=p_vm30_dual_ai_v2",
                    "彻底剔除微盘壳股（中位市值 319–348 亿，零30亿以下股），19年真闭卷 OOS +9.32%（11.4年 +10.34%）；纯股高波（08年回撤 −68%）双长老建议不单配，推荐与四支柱融合装入波管外壳即『波管×AI双核v2』。",
                ),
            ]
            for col_name, sid, name, short, grp, glbl, color, dvis, link, desc in ai_specs:
                if col_name in ai_df.columns and sid not in added_ids:
                    nav_al = align_series(ai_dates, [None if pd.isna(v) else float(v) for v in ai_df[col_name].to_numpy()])
                    merged_strategies.append(make_strategy_record(sid, name, short, grp, glbl, color, dvis, link, desc, nav_al))
                    added_ids.add(sid)
        except Exception:
            pass

    if ROUND21_V4_BULL05_19Y_NAVS_PATH.exists():
        try:
            v4_df = pd.read_parquet(ROUND21_V4_BULL05_19Y_NAVS_PATH)
            v4_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in v4_df.index]
            v4_specs = [
                (
                    "PVM19_Dual_v4_KM_BullOnly05",
                    "p_vm30_dual_ai_v4_km",
                    "波管全天候 × 四代Kronos双核+牛市Beta（52F+Tab50+Bull05 · 19年OOS）",
                    "波管×Kronos双核v4+Beta(19Y)",
                    "long_20y",
                    "20年双审主力",
                    "#0f766e",
                    True,
                    "/allocation?scheme=p_vm30_dual_ai_v4_km",
                    "双长老放行升级版：统一T-1海外时钟，52特征 Kronos-small + 完整 MASTER + 3种子 TabICLv2 + 四支柱 50/50 + 单参数牛市上行 Beta +5%（防守态自动归零，483亿中位市值零微盘），19Y +10.52% (Sh 0.94) / 11.4Y +12.32% (-10.5%, Sh 1.14) / 100W +11.13% / 300W +11.58%。",
                ),
                (
                    "STK19_Dual_v4_KM_BullOnly05",
                    "ai_v4_km_stock",
                    "四代Kronos双核+牛市Beta纯股（483亿蓝筹 · 19年OOS · 影子观察）",
                    "Kronos双核v4+Beta纯股(19Y)",
                    "ai_shadow",
                    "AI 影子盘观察",
                    "#0d9488",
                    False,
                    "/allocation?scheme=p_vm30_dual_ai_v4_km",
                    "52特征 Kronos-small + 完整 MASTER + 3种子 TabICLv2 + 四支柱 + 牛市上行 Beta 纯股腿（483亿中位市值零微盘），推荐装入 P-VM30 跨资产外壳控回撤。",
                ),
            ]
            for col_name, sid, name, short, grp, glbl, color, dvis, link, desc in v4_specs:
                if col_name in v4_df.columns and sid not in added_ids:
                    nav_al = align_series(v4_dates, [None if pd.isna(v) else float(v) for v in v4_df[col_name].to_numpy()])
                    merged_strategies.append(make_strategy_record(sid, name, short, grp, glbl, color, dvis, link, desc, nav_al))
                    added_ids.add(sid)
        except Exception:
            pass
    elif ROUND16_V4_KM_19Y_NAVS_PATH.exists():
        try:
            v4_df = pd.read_parquet(ROUND16_V4_KM_19Y_NAVS_PATH)
            v4_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in v4_df.index]
            v4_specs = [
                (
                    "PVM19_Dual_v4_KM_3SeedDet",
                    "p_vm30_dual_ai_v4_km",
                    "波管全天候 × 四代Kronos-MASTER双核（52F+3种子TabICLv2 · 19年OOS）",
                    "波管×Kronos双核v4(19Y)",
                    "long_20y",
                    "20年双审主力",
                    "#0f766e",
                    True,
                    "/allocation?scheme=p_vm30_dual_ai_v4_km",
                    "统一T-1海外时钟与3种子确定性SHA-256绑定：52特征 Kronos-small K线嵌入 + 完整 MASTER 跨股注意力 + 3种子 TabICLv2 + 四支柱 50/50 融合（662亿大盘蓝筹），纯股腿 19Y +9.95% / 11.4Y +12.22% 超二代 +0.55pp，装壳 19Y +10.02% / 100万整手 +10.85%，平行前向赛马。",
                ),
                (
                    "STK19_Dual_v4_KM_3SeedDet",
                    "ai_v4_km_stock",
                    "四代Kronos-MASTER双核纯股（662亿蓝筹 · 19年OOS · 影子观察）",
                    "Kronos双核v4纯股(19Y)",
                    "ai_shadow",
                    "AI 影子盘观察",
                    "#0d9488",
                    False,
                    "/allocation?scheme=p_vm30_dual_ai_v4_km",
                    "52特征 Kronos-small + 完整 MASTER + 3种子 TabICLv2 + 四支柱纯股腿（662亿中位市值零微盘），19年 +9.95% / 11.4年 +12.22%，推荐装入 P-VM30 跨资产外壳控回撤。",
                ),
            ]
            for col_name, sid, name, short, grp, glbl, color, dvis, link, desc in v4_specs:
                if col_name in v4_df.columns and sid not in added_ids:
                    nav_al = align_series(v4_dates, [None if pd.isna(v) else float(v) for v in v4_df[col_name].to_numpy()])
                    merged_strategies.append(make_strategy_record(sid, name, short, grp, glbl, color, dvis, link, desc, nav_al))
                    added_ids.add(sid)
        except Exception:
            pass

    if ALPHA_MAX_19Y_NAVS_PATH.exists():
        try:
            am_df = pd.read_parquet(ALPHA_MAX_19Y_NAVS_PATH)
            am_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in am_df.index]
            am_specs = [
                (
                    "AlphaMax_19Y_NAV",
                    "ballast_alpha_max",
                    "进取复利旗舰 · Alpha-Max（0% 死债不装壳 · ValBoom等权20股 · 19年）",
                    "进取复利旗舰(Alpha-Max)",
                    "long_20y",
                    "20年双审主力",
                    "#dc2626",
                    True,
                    "/allocation?scheme=ballast_alpha_max",
                    "0% 死债不装波管壳双审定稿进攻旗舰（单行业≤4 / 浮点1e-9精确并列）：56.5% A股 ValBoom_TieFix_Eq3 Top-20（N_eff=6.25、中位市值477亿零微盘）+ 20% 纳指 + 8.5% 标普 + 15% 黄金。10Y +18.70% (-16.3%, Sh 1.26) / 5Y +19.73% (-11.8%) / 3Y +23.23% (-11.8%) / 19Y +13.46% (-55.6%)；100万整手11.4Y +15.23%(10Y +17.53%) / 300万 +15.74%(10Y +18.10%)。",
                ),
                (
                    "AlphaMax_STK19_NAV",
                    "alpha_max_valboom_stock",
                    "ValBoom_Eq3 景气估值共振纯股 20 股（单行业≤4 · 477亿蓝筹 · 19年 · 影子观察）",
                    "ValBoom_Eq3纯股20(19Y)",
                    "ai_shadow",
                    "AI 影子盘观察",
                    "#ea580c",
                    False,
                    "/allocation?scheme=ballast_alpha_max",
                    "50% AI6+Strict_38F_6Kronos + 25% 四支柱 + 25% 1e-9精确并列均秩 ValBoom_Eq3 纯股 20 股（单行业≤4），19Y +13.95%（反号差 +8.89pp/年，行业60D真实IC +0.058, t=2.4，剔银行反升、18/18胜安慰剂）。",
                ),
            ]
            for col_name, sid, name, short, grp, glbl, color, dvis, link, desc in am_specs:
                if col_name in am_df.columns and sid not in added_ids:
                    nav_al = align_series(am_dates, [None if pd.isna(v) else float(v) for v in am_df[col_name].to_numpy()])
                    merged_strategies.append(make_strategy_record(sid, name, short, grp, glbl, color, dvis, link, desc, nav_al))
                    added_ids.add(sid)
        except Exception:
            pass

    if DUAL_TRACK_19Y_NAVS_PATH.exists():
        try:
            dt_df = pd.read_parquet(DUAL_TRACK_19Y_NAVS_PATH)
            dt_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dt_df.index]
            dt_specs = [
                (
                    "DualTrack_50VB4_50AM_TruePrewarm",
                    "dual_track_5050_vb4",
                    "双轨 50/50 增强 · ValBoom4防 + Alpha-Max进（20股全合单 · 19年）",
                    "双轨50/50增强(20股合单)",
                    "long_20y",
                    "20年双审主力",
                    "#e11d48",
                    True,
                    "/allocation?scheme=dual_track_5050_vb4",
                    "双长老一致放行 50/50 确定性双轨（0% 择时气囊 · 20/20 蓝筹全合单）：50% P-VM30[ValBoom4] + 50% Alpha-Max，真实预热 19Y +13.10% (-38.5%, Sh 0.92) / 10Y +16.79% (-13.0%, Sh 1.31) / 5Y +18.05% / 3Y +21.09%；100万合并整手10Y +15.14% (2× +14.79%)。",
                ),
                (
                    "DualTrack_70VB4_30AM_TruePrewarm",
                    "dual_track_7030_vb4",
                    "双轨 70/30 稳健增强 · 70% ValBoom4防 + 30% Alpha-Max（20股合单 · 19年）",
                    "双轨70/30稳健(20股合单)",
                    "long_20y",
                    "20年双审主力",
                    "#be123c",
                    False,
                    "/allocation?scheme=dual_track_7030_vb4",
                    "70% P-VM30[ValBoom4] + 30% Alpha-Max 跨轨合单（20/20 同源蓝筹）：将 2008 极限回撤压至 −30.4%，19Y +12.88% (Sh 0.99) / 10Y +16.04% (-11.7%, Sh 1.33) / 5Y +17.41% / 3Y +20.32%。",
                ),
                (
                    "DualTrack_50V2_50AM_Ref",
                    "dual_track_5050_v2",
                    "双轨 50/50 · Dual_v2 防御与 Alpha-Max 进攻各半",
                    "双轨 50/50（原基准）",
                    "long_20y",
                    "20年双审主力",
                    "#9f1239",
                    False,
                    "/allocation?scheme=dual_track_5050_v2",
                    "Dual_v2 和 Alpha-Max 各半，两边都能持有股票。历史回撤不构成未来亏损上限。",
                ),
            ]
            for col_name, sid, name, short, grp, glbl, color, dvis, link, desc in dt_specs:
                if col_name in dt_df.columns and sid not in added_ids:
                    nav_al = align_series(dt_dates, [None if pd.isna(v) else float(v) for v in dt_df[col_name].to_numpy()])
                    merged_strategies.append(make_strategy_record(sid, name, short, grp, glbl, color, dvis, link, desc, nav_al))
                    added_ids.add(sid)
        except Exception:
            pass

    if ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH.exists():
        try:
            hk_df = pd.read_parquet(ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH)
            hk_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in hk_df.index]
            if "HK2_9G6V_BAB15_Delayed1d" in hk_df.columns and "hk_connect_v2_lowbeta" not in added_ids:
                nav_hk = align_series(hk_dates, [None if pd.isna(v) else float(v) for v in hk_df["HK2_9G6V_BAB15_Delayed1d"].to_numpy()])
                merged_strategies.append(make_strategy_record(
                    "hk_connect_v2_lowbeta",
                    "港股通 2.0 双桶低Beta·零QDII（研究可选腿 · 11.4年延迟+1日税后）",
                    "港股通2.0低Beta(零QDII)",
                    "cross_asset",
                    "跨资产配置方案",
                    "#7c3aed",
                    False,
                    "/allocation?scheme=hk_connect_v2_lowbeta",
                    "零 QDII 港股通 2.0（9只0%税注销回购优质成长 + 6只高FCF红利 + 15%低Beta），严格延迟+1日与逐除净日实扣20%/28%红利税，11.4Y +9.69% / -13.6% / Sh 0.63（21-24熊市 +5.59%/年；15股每手门槛约35万，含现存名单幸存折价提示）。",
                    nav_hk,
                ))
                added_ids.add("hk_connect_v2_lowbeta")
        except Exception:
            pass

    # 若 20.6 年纯股票全行业四维 30 股（AllSec-Int30-Ind v1.1）已回补，置顶加入实证基本面选股组
    if "allsec_int30@1" in rules_20y_aligned and "allsec_int30@1" not in added_ids:
        merged_strategies.append(
            make_strategy_record(
                "allsec_int30@1",
                "全行业四维多因子 30 股（AllSec-Int30-Ind v1.1 · 行业内中性化 · 20.6年）",
                "全行业四维30股(Ind)",
                "alpha_core",
                "实证基本面选股",
                "#0d9488",
                False,
                "/alpha-rules",
                "20.6 年（2006–2026）单次连续运行（行业内中性化版 v1.1，单行业上限 3、含异常换手因子，与第 10b 轮全市场排名版分开编号）：剔除后 30% 小市值壳股与低流动性股，季频财报对齐低换手，单股硬上限 1/30。",
                rules_20y_aligned["allsec_int30@1"],
            )
        )
        added_ids.add("allsec_int30@1")

    for st in old_strategies:
        sid = st["id"]
        if sid in added_ids:
            continue
        if sid == bench_id:
            nav_al = bench_nav_full
            dvis = True
        else:
            base_al = align_series(base_dates, st["nav"])
            # 1) 优先采用单一连续 20.6 年选股回测曲线（杜绝 2015-07 两套不同版本曲线拼接造成前后端口径不一致）
            # 2) 跨资产旧方案使用统一 20.8 年回测曲线（long_horizon_20y_curves.json）
            lh_hit = lh_strats.get(sid)
            if sid in ("dual_core_nn_balanced", "nn4_all"):
                nav_al = base_al
            elif sid in rules_20y_aligned:
                nav_al = splice_forward(rules_20y_aligned[sid], base_al)
            elif lh_hit and lh_hit.get("nav"):
                nav_al = splice_forward(align_series(lh_dates, lh_hit["nav"]), base_al)
            else:
                nav_al = base_al
            # 默认首屏聚焦 20 年双审主力 + 五项基本面 + 沪深300，避免 10+ 曲线堆叠杂乱
            dvis = sid in ("five_core_combo", "online_adaptive_allweather", "core_band_rebal")
        merged_strategies.append(
            make_strategy_record(
                sid,
                st["name"],
                st["short"],
                st["group"],
                st["group_label"],
                st["color"],
                dvis,
                st["link"],
                st["desc"],
                nav_al,
                is_external=bool(st.get("is_external_research", False)),
                cost_breakdown=st.get("cost_breakdown"),
            )
        )

    old_groups = list((data.get("meta") or {}).get("groups") or [])
    new_groups = [{"id": "long_20y", "label": "20年双审主力"}] + [g for g in old_groups if g.get("id") != "long_20y"]
    meta = {
        **(data.get("meta") or {}),
        "start_date": merged_dates[0],
        "end_date": merged_dates[-1],
        "trading_days": n_all,
        "years": years,
        "groups": new_groups,
        "strategy_count": len(merged_strategies),
        "execution_note": (
            "20.8 年全周期统一单次连续运行口径（2006–2014 为历史回补段，含法定重述财报与部分已退市股缺分红边界；"
            "2015-07 起为纯 PIT 现代实盘段）：已按双长老审计修复停牌波动率窗口、单股权重硬封顶（exp/top_k）、"
            "同日派现送转分母与 5 相位等权错峰合成，杜绝两版本曲线拼接；统一 rf=2.0%，长周期默认对数纵轴。"
        ),
    }
    return {"meta": meta, "dates": merged_dates, "strategies": merged_strategies}


def _refresh_observations(data, record, nav):
    dates = data["dates"]
    valid = [day for day, value in zip(dates, nav) if value is not None and value > 0]
    benchmark = next(item["nav"] for item in data["strategies"] if item["id"] == data["meta"]["benchmark_id"])
    split = next((index for index, day in enumerate(dates) if day >= "2021-01-01"), len(dates))
    record["nav"] = nav
    record["start_date"] = valid[0] if valid else None
    record["end_date"] = valid[-1] if valid else None
    record["metrics_full"] = compute_interval_metrics(dates, nav, benchmark)
    record["metrics_is"] = compute_interval_metrics(dates, nav, benchmark, 0, split - 1)
    record["metrics_oos"] = compute_interval_metrics(dates, nav, benchmark, split)
    record["yearly"], record["win_years"] = compute_yearly_returns(dates, nav, sorted({int(day[:4]) for day in dates}))
    record["roll_1y_win"], record["roll_3y_win"] = compute_rolling_stats(nav)
    record["available"] = len(valid) >= 2


def _restore_nn4_history(data):
    from pyarrow.parquet import ParquetFile

    record = next((item for item in data["strategies"] if item["id"] == "nn4_all"), None)
    combination = next((item for item in data["strategies"] if item["id"] == "dual_core_nn_balanced"), None)
    if record is None and combination is None:
        return
    path = RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
    column = "NN4_三小神经网络(全市场)"
    values = pd.Series(dtype=float)
    if path.exists():
        with ParquetFile(path) as source:
            if column in source.schema_arrow.names:
                values = source.read(columns=[column], use_pandas_metadata=True).to_pandas()[column].dropna()
    values = values[np.isfinite(values) & (values > 0)].sort_index()
    dates = data["dates"]
    values = values.reindex(pd.to_datetime(dates)).dropna()
    lookup = dict(zip(values.index.strftime("%Y-%m-%d"), values / values.iloc[0])) if len(values) else {}
    nav = [lookup.get(day) for day in dates]
    if combination is not None:
        archived = record["nav"] if record else [None] * len(dates)
        combined = []
        anchor = next((current / saved for current, saved in zip(nav, archived)
                       if current is not None and saved is not None and saved > 0), None)
        matched = anchor is not None
        for day, current, saved, value in zip(dates, nav, archived, combination["nav"], strict=True):
            if matched and current is not None and saved is not None and abs(current / anchor - saved) > 0.0000051:
                matched = False
            supported = matched and day >= "2018-01-02" and current is not None and saved is not None
            combined.append(value if supported else None)
        _refresh_observations(data, combination, combined)
        combination["status_note"] = (
            f"组合记录中的神经净值与原文件一致至 {combination['end_date']}。"
            if combination["available"] else "缺少与组合相符的神经净值原件，暂不可比较。"
        )
        combination["desc"] = "五项基本面与三小神经各占 22.5%，黄金和国债各占 20%，美股占 15%。仅使用两份历史文件相符的区间。"
    if record is None:
        return
    _refresh_observations(data, record, nav)
    record["short"] = "三小神经 · 留任加分版"
    record["name"] = "三小神经网络集成（原研究 · 上月目标加分）"
    record["desc"] = ("每月给前月目标中的股票加 0.12 分，再选 25 只。原研究单回合费用假设 0.35%。"
                      "模拟盘和持仓回测采用纯排名，两种名单不同，不能拼接。早年财报与退市股覆盖有限。")
    record["status_note"] = (f"外部研究实有净值 {record['start_date']} 至 {record['end_date']}，不拼接模拟盘。"
                             if record["available"] else "三小神经历史原件缺失，暂不可比较。")


def _attach_fund_portfolios(data, capital=1000000):
    if not fund_portfolios.CURVES.exists() or not fund_portfolios.PROXY.exists():
        return
    try:
        curves = fund_portfolios.history().reindex(pd.to_datetime(data["dates"]))
    except fund_portfolios.SignalUnavailable as error:
        import warnings
        warnings.warn(str(error), RuntimeWarning)
        return
    for key, (name, description, color) in fund_portfolios.CATALOG.items():
        column = f"{key}_{fund_portfolios.tier(capital)}"
        if column not in curves:
            continue
        record = dict(id=key, name=name, short=name, color=color, group="cross_asset",
                      group_label=fund_portfolios.scheme_category(key),
                      desc=description + fund_portfolios.basis(key, capital), default_visible=False,
                      link=f"/allocation?scheme={key}", cost_breakdown=None)
        nav = curves[column].to_numpy()
        _refresh_observations(data, record, [float(value) if np.isfinite(value) else None for value in nav])
        data["strategies"].append(record)
    data["meta"]["strategy_count"] = len(data["strategies"])


def _paper_stitch_enabled() -> bool:
    """隔离单测：仅在默认生产路径或显式覆盖 PAPER_DB_PATH 时读取前向模拟盘净值接续。"""
    if not PAPER_DB_PATH.is_file():
        return False
    return (CURVES_JSON_PATH == BACKTEST_DATA_DIR / "multi_year_curves.json") or (PAPER_DB_PATH != BUSINESS_DB)


def _paper_nav_sig() -> tuple | None:
    """读取前向模拟盘（A股+港股通）净值表的轻量水位指纹，仅在净值新增/变更时失效缓存。"""
    if not _paper_stitch_enabled():
        return None
    try:
        with closing(sqlite3.connect(f"file:{PAPER_DB_PATH}?mode=ro", uri=True, timeout=2.0)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            p_sig = (None, 0)
            if "port_paper_nav" in tables:
                row = conn.execute("SELECT MAX(trading_date), COUNT(*) FROM port_paper_nav").fetchone()
                p_sig = (row[0], int(row[1] or 0))
            h_sig = (None, 0)
            if "hk_paper_nav" in tables:
                row = conn.execute("SELECT MAX(trading_date), COUNT(*) FROM hk_paper_nav").fetchone()
                h_sig = (row[0], int(row[1] or 0))
            return (p_sig, h_sig)
    except sqlite3.Error:
        return None


def _load_live_paper_navs() -> dict[str, tuple[str, dict[str, float]]]:
    """加载各策略前向模拟盘日净值映射：strategy_id -> (account_id, {YYYY-MM-DD: unit_nav})。"""
    if not _paper_stitch_enabled():
        return {}
    result: dict[str, tuple[str, dict[str, float]]] = {}
    try:
        with closing(sqlite3.connect(f"file:{PAPER_DB_PATH}?mode=ro", uri=True, timeout=2.0)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "port_paper_nav" in tables:
                ref_by_acct: dict[str, str] = {}
                if "port_paper_account" in tables:
                    for aid, sref in conn.execute("SELECT account_id, strategy_ref FROM port_paper_account"):
                        if aid and sref:
                            ref_by_acct[str(aid)] = str(sref)
                by_acct: dict[str, dict[str, float]] = {}
                for aid, d_str, u_nav in conn.execute(
                    "SELECT account_id, trading_date, unit_nav FROM port_paper_nav WHERE unit_nav IS NOT NULL AND unit_nav > 0 ORDER BY trading_date"
                ):
                    by_acct.setdefault(str(aid), {})[str(d_str)[:10]] = float(u_nav)
                # 优先 PORT:<sid>，其次 PORT:rule:<sid> 或按 strategy_ref 映射
                for aid, series in sorted(by_acct.items(), key=lambda kv: (0 if kv[0].startswith("PORT:") and not kv[0].startswith("PORT:rule:") else 1, kv[0])):
                    sid = ref_by_acct.get(aid) or aid.removeprefix("PORT:rule:").removeprefix("PORT:")
                    if sid and sid not in result:
                        result[sid] = (aid, series)
            if "hk_paper_nav" in tables:
                hk_by_acct: dict[str, dict[str, float]] = {}
                for aid, d_str, u_nav in conn.execute(
                    "SELECT account_id, trading_date, unit_nav FROM hk_paper_nav WHERE unit_nav IS NOT NULL AND unit_nav > 0 ORDER BY trading_date"
                ):
                    hk_by_acct.setdefault(str(aid), {})[str(d_str)[:10]] = float(u_nav)
                for aid, series in sorted(hk_by_acct.items()):
                    sid = aid.removeprefix("HK_PORT:")
                    if sid and sid not in result:
                        result[sid] = (aid, series)
    except sqlite3.Error:
        return {}
    return result


def _stitch_live_paper_tails(data: dict) -> None:
    """对封存历史曲线末日早于主时间轴末日的策略，按真实前向模拟盘日净值无缝接续尾段（零篡改原件、零造假缺口收益）。"""
    paper_map = _load_live_paper_navs()
    if not paper_map:
        return
    dates: list[str] = data.get("dates") or []
    if not dates:
        return
    n_all = len(dates)
    bench_id = (data.get("meta") or {}).get("benchmark_id")
    date_to_idx = {d: i for i, d in enumerate(dates)}

    for st in data.get("strategies") or []:
        sid = st.get("id")
        if not sid or sid == bench_id or sid in NO_PAPER_STITCH_IDS or not st.get("available", True):
            continue
        nav = list(st.get("nav") or [])
        if len(nav) != n_all:
            continue
        last_idx = next((i for i in range(n_all - 1, -1, -1) if nav[i] is not None and math.isfinite(nav[i]) and nav[i] > 0), None)
        if last_idx is None or last_idx >= n_all - 1:
            continue
        hit = paper_map.get(sid)
        if not hit:
            continue
        acct_id, series = hit
        sealed_end = dates[last_idx]
        last_val = float(nav[last_idx])
        after_pts = [
            (date_to_idx[d], d, val)
            for d, val in sorted(series.items())
            if d > sealed_end and d in date_to_idx and math.isfinite(val) and val > 0
        ]
        if not after_pts:
            continue

        if sealed_end in series and math.isfinite(series[sealed_end]) and series[sealed_end] > 0:
            anchor_p = float(series[sealed_end])
            for pos, _d, p_nav in after_pts:
                nav[pos] = round(last_val * (p_nav / anchor_p), 6)
            stitch_from = after_pts[0][1]
            gap_note = ""
        else:
            # 模拟盘开户晚于封存末日：至少有 2 个真实前向交易日（含真实日收益）才接续；中间未开盘日保持 None 不造假
            if len(after_pts) < 2:
                continue
            anchor_pos, stitch_from, anchor_p = after_pts[0]
            nav[anchor_pos] = round(last_val, 6)
            for pos, _d, p_nav in after_pts[1:]:
                nav[pos] = round(last_val * (p_nav / anchor_p), 6)
            gap_note = f"（{sealed_end} 至 {stitch_from} 间未开盘交易日留空，不造假收益）" if anchor_pos > last_idx + 1 else ""

        _refresh_observations(data, st, nav)
        st["sealed_end_date"] = sealed_end
        st["live_paper_stitch_from"] = stitch_from
        st["live_paper_account_id"] = acct_id
        new_end = st["end_date"]
        note = f"封存历史至 {sealed_end}，{stitch_from} 起由前向模拟盘（{acct_id}）真实日净值接续至 {new_end}{gap_note}。"
        st["status_note"] = note


def _normalize_canonical_group_labels(data: dict) -> None:
    """全站一级分类收口：非基准策略统一归入 6 大标准分类，清除历史同义碎片标签。"""
    canonical = set(fund_portfolios.SCHEME_CATEGORY_ORDER)
    bench_id = (data.get("meta") or {}).get("benchmark_id")
    for st in data.get("strategies") or []:
        if st.get("id") == bench_id or st.get("group") == "benchmark":
            st["group_label"] = "市场基准"
        elif st.get("group_label") in canonical:
            continue
        elif st.get("id") in fund_portfolios.CATALOG:
            st["group_label"] = fund_portfolios.scheme_category(st["id"])
        else:
            st["group_label"] = "经典底盘与历史研究"


def for_capital(data, capital):
    if fund_portfolios.tier(capital) == 1000000:
        return data
    expanded = dict(data, meta=dict(data["meta"]), strategies=[
        row for row in data["strategies"] if row["id"] not in fund_portfolios.CATALOG])
    _attach_fund_portfolios(expanded, capital)
    _stitch_live_paper_tails(expanded)
    _normalize_canonical_group_labels(expanded)
    return expanded


def multi_year_sources() -> tuple[Path, ...]:
    return (
        CURVES_JSON_PATH, LONG_HORIZON_20Y_PATH, LONG_HORIZON_20Y_RULES_PATH,
        ROUND11B_AI_NAVS_PATH, ROUND11B_AI_19Y_NAVS_PATH, ROUND16_V4_KM_19Y_NAVS_PATH,
        ROUND21_V4_BULL05_19Y_NAVS_PATH, ALPHA_MAX_19Y_NAVS_PATH, DUAL_TRACK_19Y_NAVS_PATH,
        ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH, RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet",
        TRADING_CALENDAR_PATH, *fund_portfolios.table_sources(fund_portfolios.CURVES),
        *fund_portfolios.table_sources(fund_portfolios.PROXY),
    )


def backtest_cache_sig() -> tuple:
    """统一缓存签名：包含所有回测原件文件签名 + 前向模拟盘净值水位（不含无关 DB 写入）。"""
    file_sigs = tuple(
        (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
        for path in multi_year_sources()
    )
    return (*file_sigs, _paper_nav_sig())


def load_multi_year_data(rebuild_if_missing: bool = True) -> dict:
    """读取沉淀的多年度净值数据，并自动融合 20.8 年双审主力、20.6 年选股曲线与前向模拟盘日净值接续。"""
    if CURVES_JSON_PATH.exists():
        sig = backtest_cache_sig()
        if _CACHE["mtime"] == sig and _CACHE["payload"] is not None:
            return _CACHE["payload"]  # type: ignore[return-value]
        raw = json.loads(CURVES_JSON_PATH.read_text(encoding="utf-8"))
        data = _augment_with_long_horizon_20y(raw)
        _restore_nn4_history(data)
        _attach_fund_portfolios(data)
        _stitch_live_paper_tails(data)
        _normalize_canonical_group_labels(data)
        _CACHE["mtime"] = sig
        _CACHE["payload"] = data
        return data
    if rebuild_if_missing:
        data = _augment_with_long_horizon_20y(recompute_clean_11y(save=True))
        _restore_nn4_history(data)
        _attach_fund_portfolios(data)
        _stitch_live_paper_tails(data)
        _normalize_canonical_group_labels(data)
        return data
    raise FileNotFoundError(f"多年度回测数据尚未生成：{CURVES_JSON_PATH}")


def load_clean_11y_metrics(rebuild_if_missing: bool = True) -> dict:
    """读取结构化干净 11 年核心指标汇总（带文件 mtime 内存缓存）。"""
    if CLEAN_METRICS_PATH.exists():
        mtime = CLEAN_METRICS_PATH.stat().st_mtime
        if _METRICS_CACHE["mtime"] == mtime and _METRICS_CACHE["payload"] is not None:
            return _METRICS_CACHE["payload"]  # type: ignore[return-value]
        data = json.loads(CLEAN_METRICS_PATH.read_text(encoding="utf-8"))
        _METRICS_CACHE["mtime"] = mtime
        _METRICS_CACHE["payload"] = data
        return data
    if rebuild_if_missing:
        recompute_clean_11y(save=True)
        return json.loads(CLEAN_METRICS_PATH.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"干净 11 年指标尚未生成：{CLEAN_METRICS_PATH}")


def query_multi_year(
    start: str | None = None,
    end: str | None = None,
    group: str | None = None,
    include_nav: bool = True,
    capital: float = 1000000,
) -> dict:
    """查询多年度回测数据；严格尊重起止日期输入，单日或非法区间明确返回样本不足而不是静默回退全期。"""
    data = for_capital(load_multi_year_data(), capital)
    dates: list[str] = data["dates"]
    n = len(dates)

    query_error: str | None = None
    query_note: str | None = None
    insufficient_sample = False

    if start and end and start > end:
        query_error = f"起始日期 {start} 晚于结束日期 {end}，区间无效"
        insufficient_sample = True
        lo, hi = 1, 0
    elif (start and start > dates[-1]) or (end and end < dates[0]):
        query_error = f"请求区间超出回测覆盖范围（{dates[0]} 至 {dates[-1]}）"
        insufficient_sample = True
        lo, hi = 1, 0
    else:
        lo = next((i for i, d in enumerate(dates) if d >= start), n) if start else 0
        hi = next((i for i in range(n - 1, -1, -1) if dates[i] <= end), -1) if end else n - 1
        if hi < lo:
            query_error = f"所选日期区间 {start or dates[0]} 至 {end or dates[-1]} 内无交易日"
            insufficient_sample = True
        elif hi == lo:
            insufficient_sample = True
            query_note = f"单日样本（{dates[lo]}）不足 2 个交易日，无法计算年化收益、夏普与最大回撤"

    sliced_dates = dates[lo : hi + 1] if lo <= hi else []
    bench = next((s for s in data["strategies"] if s["id"] == data["meta"]["benchmark_id"]), None)
    bench_nav = bench["nav"] if bench else None
    is_full_range = (not insufficient_sample) and (lo == 0 and hi == n - 1)

    canonical_cats = set(fund_portfolios.SCHEME_CATEGORY_ORDER)
    items = []
    for st in data["strategies"]:
        if group and group != "all" and st["group"] != group and st["id"] != data["meta"]["benchmark_id"]:
            continue
        metrics = st["metrics_full"] if is_full_range else compute_interval_metrics(
            dates, st["nav"], bench_nav, lo, hi, rf=RF_ANNUAL
        )
        metrics = {**metrics, "insufficient_sample": metrics["trading_days"] < 2}
        raw_gl = st["group_label"]
        if st["id"] == data["meta"]["benchmark_id"] or st["group"] == "benchmark":
            canon_gl = "市场基准"
        elif raw_gl in canonical_cats:
            canon_gl = raw_gl
        elif st["id"] in fund_portfolios.CATALOG:
            canon_gl = fund_portfolios.scheme_category(st["id"])
        else:
            canon_gl = "经典底盘与历史研究"
        entry = {
            "id": st["id"],
            "name": st["name"],
            "short": st["short"],
            "group": st["group"],
            "group_label": canon_gl,
            "color": st["color"],
            "default_visible": st["default_visible"],
            "is_external_research": bool(st.get("is_external_research", False)),
            "available": bool(st.get("available", True)),
            "status_note": st.get("status_note"),
            "link": st["link"],
            "desc": st["desc"],
            "start_date": st["start_date"],
            "end_date": st["end_date"],
            "sealed_end_date": st.get("sealed_end_date"),
            "live_paper_stitch_from": st.get("live_paper_stitch_from"),
            "live_paper_account_id": st.get("live_paper_account_id"),
            "metrics": metrics,
            "metrics_is": st["metrics_is"],
            "metrics_oos": st["metrics_oos"],
            "yearly": st["yearly"],
            "win_years": st["win_years"],
            "roll_1y_win": st["roll_1y_win"],
            "roll_3y_win": st["roll_3y_win"],
            "cost_breakdown": st.get("cost_breakdown"),
        }
        if include_nav:
            entry["nav"] = st["nav"][lo : hi + 1] if lo <= hi else []
        items.append(entry)

    return {
        "meta": {
            **data["meta"],
            "fund_capital": fund_portfolios.tier(capital),
            "query_start": sliced_dates[0] if sliced_dates else (start or dates[0]),
            "query_end": sliced_dates[-1] if sliced_dates else (end or dates[-1]),
            "query_trading_days": len(sliced_dates),
            "insufficient_sample": insufficient_sample,
            "query_error": query_error,
            "query_note": query_note,
            "strategy_count": len(items),
        },
        "dates": sliced_dates if include_nav else [],
        "strategies": items,
    }


def load_clean_3y_evidence(years: int = 3) -> dict:
    """从最新干净多年度曲线动态切出近 3 年实证规则指标、净值序列与日收益相关性矩阵（替代 11-19 静态快照）。"""
    data = load_multi_year_data()
    dates: list[str] = data["dates"]
    end_dt = date.fromisoformat(dates[-1])
    try:
        start_target = end_dt.replace(year=end_dt.year - years).isoformat()
    except ValueError:
        start_target = (end_dt - timedelta(days=365 * years)).isoformat()
    lo = next((i for i, d in enumerate(dates) if d >= start_target), 0)
    hi = len(dates) - 1
    win_dates = dates[lo : hi + 1]

    bench = next((s for s in data["strategies"] if s["id"] == data["meta"]["benchmark_id"]), None)
    bench_nav = bench["nav"] if bench else None

    target_ids = [
        st["id"] for st in data["strategies"]
        if st["group"] in ("alpha_core", "alpha_pv")
    ]
    st_map = {st["id"]: st for st in data["strategies"]}

    # 按 3 个约等长 12 月滚动年划分 Y1/Y2/Y3
    n_w = len(win_dates)
    cut1 = n_w // 3
    cut2 = (2 * n_w) // 3

    series_map: dict[str, list[float | None]] = {}
    labels_map: dict[str, str] = {}
    rule_metrics: dict[str, dict] = {}
    ret_df_dict: dict[str, pd.Series] = {}

    for sid in target_ids + [data["meta"]["benchmark_id"]]:
        st = st_map.get(sid)
        if not st:
            continue
        sub_nav = st["nav"][lo : hi + 1]
        base = next((v for v in sub_nav if v is not None and v > 0), None)
        norm_nav = [round(v / base, 5) if (base and v is not None) else None for v in sub_nav]
        series_map[sid] = norm_nav
        labels_map[sid] = st["short"]

        s_pd = pd.Series(norm_nav, index=pd.to_datetime(win_dates), dtype=np.float64)
        ret_df_dict[sid] = s_pd.pct_change(fill_method=None)

        if sid == data["meta"]["benchmark_id"]:
            continue

        m3 = compute_interval_metrics(dates, st["nav"], bench_nav, lo, hi, rf=RF_ANNUAL)
        m_y1 = compute_interval_metrics(dates, st["nav"], bench_nav, lo, lo + cut1, rf=RF_ANNUAL)
        m_y2 = compute_interval_metrics(dates, st["nav"], bench_nav, lo + cut1, lo + cut2, rf=RF_ANNUAL)
        m_y3 = compute_interval_metrics(dates, st["nav"], bench_nav, lo + cut2, hi, rf=RF_ANNUAL)
        rule_metrics[sid] = {
            "id": sid,
            "name": st["name"],
            "short": st["short"],
            "group": st["group"],
            "total": m3["total_return"],
            "annual": m3["cagr"],
            "sharpe_rf": m3["sharpe"],
            "drawdown": m3["max_dd"],
            "calmar": m3["calmar"],
            "month_win": m3["month_win_rate"],
            "pos_months": m3["pos_months"],
            "total_months": m3["total_months"],
            "excess_total": m3["excess_total"],
            "y1": m_y1["total_return"],
            "y2": m_y2["total_return"],
            "y3": m_y3["total_return"],
        }

    corr_ids = [sid for sid in target_ids if sid != "five_core_combo"]
    corr_df = pd.DataFrame({sid: ret_df_dict[sid] for sid in corr_ids if sid in ret_df_dict}).corr()
    correlation = {
        r: {c: round(float(corr_df.loc[r, c]), 3) if pd.notna(corr_df.loc[r, c]) else 0.0 for c in corr_df.columns}
        for r in corr_df.index
    }

    return {
        "computed_at": data["meta"]["generated_at"],
        "data_cutoff": data["meta"]["data_cutoff"],
        "benchmark_end_date": data["meta"]["benchmark_end_date"],
        "start_date": win_dates[0],
        "end_date": win_dates[-1],
        "trading_days": len(win_dates),
        "dates": win_dates,
        "year_markers": [win_dates[0], win_dates[cut1], win_dates[cut2]],
        "series": series_map,
        "labels": labels_map,
        "rules": rule_metrics,
        "corr_ids": corr_ids,
        "correlation": correlation,
    }


def summary_by_id() -> dict[str, dict]:
    """返回策略 ID → 全周期摘要字典，供 `/rules` 规则中心统一目录展示。"""
    data = load_multi_year_data()
    return {
        st["id"]: {
            "id": st["id"],
            "name": st["name"],
            "short": st["short"],
            "group": st["group"],
            "group_label": st["group_label"],
            "start_date": st["start_date"],
            "end_date": st["end_date"],
            "metrics": st["metrics_full"],
            "metrics_is": st["metrics_is"],
            "metrics_oos": st["metrics_oos"],
            "win_years": st["win_years"],
            "roll_1y_win": st["roll_1y_win"],
            "roll_3y_win": st["roll_3y_win"],
            "cost_breakdown": st.get("cost_breakdown"),
        }
        for st in data["strategies"]
    }


if __name__ == "__main__":
    out = recompute_clean_11y(save=True)
    cm = load_clean_11y_metrics(rebuild_if_missing=False)
    m = out["meta"]
    print(f"Saved {CURVES_JSON_PATH} ({CURVES_JSON_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Saved {CLEAN_METRICS_PATH} ({CLEAN_METRICS_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Window: {m['start_date']} .. {m['end_date']} ({m['trading_days']} days), cutoff={m['data_cutoff']}, rf={m['rf_annual']}")
    for st in out["strategies"]:
        mf = st["metrics_full"]
        cagr_s = f"{mf['cagr']*100:+6.2f}%" if mf["cagr"] is not None else "   N/A"
        sh_s = f"{mf['sharpe']:+5.2f}" if mf["sharpe"] is not None else "  N/A"
        dd_s = f"{mf['max_dd']*100:+6.2f}%" if mf["max_dd"] is not None else "   N/A"
        wm_s = f"{mf['month_win_rate']*100:5.1f}%" if mf["month_win_rate"] is not None else "  N/A"
        print(
            f"  [{st['group']:11s}] {st['id']:26s} {str(st['start_date']):10s}..{str(st['end_date']):10s} "
            f"CAGR={cagr_s} Sh={sh_s} DD={dd_s} "
            f"WinM={wm_s} WinY={st['win_years']}"
        )
    print("\n=== Clean vs Legacy Comparison ===")
    for sid, row in cm["comparison"].items():
        print(
            f"  {sid:24s}: old={row['old_cagr']*100:+6.2f}%/{row['old_sharpe']:+.2f}/DD{row['old_max_dd']*100:+6.2f}% "
            f"-> clean={row['new_cagr']*100:+6.2f}%/{row['new_sharpe']:+.2f}/DD{row['new_max_dd']*100:+6.2f}% "
            f"(diff={row['diff_cagr']*100:+.2f}pp)"
        )
