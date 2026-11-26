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
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from invest.platform.runtime.paths import DATA_ROOT, PROJECT_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = 0.02

BACKTEST_DATA_DIR = DATA_ROOT / "回测"
CURVES_JSON_PATH = BACKTEST_DATA_DIR / "multi_year_curves.json"
CLEAN_METRICS_PATH = BACKTEST_DATA_DIR / "clean_11y_metrics.json"

RESEARCH_11Y_OUT = PROJECT_ROOT / "scratch" / "research_11y" / "out"
RESEARCH_ADAPTIVE_OUT = PROJECT_ROOT / "scratch" / "research_adaptive" / "out"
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
    if hi <= lo:
        return _empty_metrics()

    pts_idx = [i for i in range(lo, hi + 1) if nav[i] is not None and math.isfinite(nav[i]) and nav[i] > 0]
    if len(pts_idx) < 2:
        return _empty_metrics()

    i0, i1 = pts_idx[0], pts_idx[-1]
    arr = np.array([nav[i] for i in pts_idx], dtype=np.float64)
    d0 = date.fromisoformat(dates[i0])
    d1 = date.fromisoformat(dates[i1])
    cal_days = (d1 - d0).days

    total_ret = float(arr[-1] / arr[0] - 1.0)
    years = cal_days / 365.25 if cal_days >= 20 else max((len(arr) - 1) / 252.0, 1.0 / 252.0)
    cagr = float((arr[-1] / arr[0]) ** (1.0 / years) - 1.0) if arr[-1] > 0 and arr[0] > 0 else None

    rets = np.diff(arr) / arr[:-1]
    rets = rets[np.isfinite(rets)]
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
        np.add.at(cash_scaled, (cr[ok], cc[ok]), cash_events["cash"].to_numpy()[ok] * cum_shares[cr[ok], cc[ok]])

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


def _build_clean_financial_panels(
    days: pd.DatetimeIndex,
    ids: pd.Index,
    raw_close: np.ndarray,
    industries: np.ndarray,
) -> dict[str, np.ndarray]:
    """按严格修复后的 std/financials 构建干净 11 年日频财报面板（与 alpha_rules.py 口径一致）。"""
    items = (
        "revenue", "cost_of_goods_sold", "net_income_parent", "operating_cash_flow",
        "capital_expenditure", "total_assets", "total_liabilities", "equity_parent",
        "share_capital_amount", "eps_basic",
    )
    with closing(duckdb.connect(config={"threads": 8})) as db:
        df = db.execute(
            f"""SELECT security_id, report_date, available_at, std_item, value::DOUBLE AS val, asset_class
                FROM read_parquet(?)
                WHERE scope = '合并' AND value IS NOT NULL
                  AND available_at IS NOT NULL
                  AND std_item IN {items}
                QUALIFY row_number() OVER (
                    PARTITION BY security_id, report_date, std_item
                    ORDER BY available_at DESC, version_seen_at DESC,
                             CASE WHEN source = 'sina' THEN 0 ELSE 1 END
                ) = 1""",
            [_parquets("financials", "2012")],
        ).df()

    df = df[df["security_id"].isin(ids)].copy()
    df["report_date"] = pd.to_datetime(df["report_date"]).dt.normalize()
    df["avail_day"] = pd.to_datetime(df["available_at"], utc=True).dt.tz_convert(BJ).dt.tz_localize(None).dt.normalize()
    df = df[df["avail_day"].notna()]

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

    piv = df.pivot_table(index=["security_id", "report_date"], columns="std_item", values="val", aggfunc="first")
    piv = piv.reindex(columns=list(items))
    piv["avail_day"] = df.groupby(["security_id", "report_date"])["avail_day"].max()
    piv = piv.sort_index()

    flows = ["revenue", "cost_of_goods_sold", "net_income_parent", "operating_cash_flow", "capital_expenditure", "eps_basic"]
    sec_idx = piv.index.get_level_values(0)
    rep_idx = piv.index.get_level_values(1)
    prior_key = pd.MultiIndex.from_arrays([sec_idx, rep_idx - pd.DateOffset(years=1)])
    annual_key = pd.MultiIndex.from_arrays([sec_idx, pd.to_datetime((rep_idx.year - 1).astype(str) + "-12-31")])
    prior2_key = pd.MultiIndex.from_arrays([sec_idx, rep_idx - pd.DateOffset(years=2)])
    annual2_key = pd.MultiIndex.from_arrays([sec_idx, pd.to_datetime((rep_idx.year - 2).astype(str) + "-12-31")])
    is_q4 = np.asarray(rep_idx.month == 12)

    ttm_vals = piv[flows].to_numpy() + piv[flows].reindex(annual_key).to_numpy() - piv[flows].reindex(prior_key).to_numpy()
    ttm_vals = np.where(is_q4[:, None], piv[flows].to_numpy(), ttm_vals)
    for k, col in enumerate(flows):
        piv[col + "_ttm"] = ttm_vals[:, k]

    # 上年同期严格 TTM 净利润（与当期同为 12 个月 TTM，缺跨期分量保持 NaN）
    ni_col = piv["net_income_parent"]
    ni_prev_ttm = np.where(
        is_q4,
        ni_col.reindex(prior_key).to_numpy(),
        ni_col.reindex(prior_key).to_numpy() + ni_col.reindex(annual2_key).to_numpy() - ni_col.reindex(prior2_key).to_numpy(),
    )

    ta = piv["total_assets"]
    ta_prev = ta.reindex(prior_key).to_numpy()
    eq = piv["equity_parent"]
    p_eq = eq.reindex(prior_key).to_numpy()
    ni_ttm = piv["net_income_parent_ttm"]
    ocf_ttm = piv["operating_cash_flow_ttm"]
    # 缺失 CapEx 绝不填 0，保持 NaN
    capex_ttm = piv["capital_expenditure_ttm"].abs()
    rev_ttm = piv["revenue_ttm"]
    cogs_ttm = piv["cost_of_goods_sold_ttm"]
    fcf_ttm = ocf_ttm - capex_ttm

    roe_now = np.where(eq.to_numpy() > 0, ni_ttm.to_numpy() / eq.to_numpy(), np.nan)
    roe_prev = np.where(p_eq > 0, ni_prev_ttm / p_eq, np.nan)

    # 非 1 元面值与借壳股本校准（紫金矿业 0.1 元、洛阳钼业 0.2 元、分众传媒等）
    share_cap = piv["share_capital_amount"].to_numpy()
    eps_ttm = piv["eps_basic_ttm"].to_numpy()
    ni_arr = ni_ttm.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        implied_shares = np.abs(ni_arr / eps_ttm)
        par_ratio = implied_shares / share_cap
        use_implied = (
            np.isfinite(par_ratio)
            & (np.abs(ni_arr) > 5e7)
            & (np.abs(eps_ttm) >= 0.20)
            & ((par_ratio > 1.8) | (par_ratio < 0.5))
        )
        shares_est = np.where(use_implied, implied_shares, share_cap)

    with np.errstate(divide="ignore", invalid="ignore"):
        piv["roe"] = roe_now
        piv["roa"] = np.where(ta > 0, ni_ttm / ta, np.nan)
        piv["gpa"] = np.where((ta > 0) & rev_ttm.notna() & cogs_ttm.notna(), (rev_ttm - cogs_ttm) / ta, np.nan)
        piv["ocf_ni"] = np.where(ni_ttm > 0, ocf_ttm / ni_ttm, np.nan)
        piv["fcf_a"] = np.where(ta > 0, fcf_ttm / ta, np.nan)
        piv["accruals"] = np.where(ta > 0, (ni_ttm - ocf_ttm) / ta, np.nan)
        piv["asset_growth"] = np.where(ta_prev > 0, ta.to_numpy() / ta_prev - 1.0, np.nan)
        piv["delta_roe"] = roe_now - roe_prev
        piv["leverage"] = np.where(ta > 0, piv["total_liabilities"] / ta, np.nan)
        piv["ni_ttm_raw"] = ni_arr
        piv["eq_raw"] = eq.to_numpy()
        piv["fcf_ttm_raw"] = fcf_ttm.to_numpy()
        piv["shares_raw"] = shares_est

    piv_flat = piv.reset_index().sort_values(["security_id", "avail_day", "report_date"])
    piv_flat = piv_flat.drop_duplicates(["security_id", "avail_day"], keep="last")
    day_pos = days.searchsorted(piv_flat["avail_day"])
    valid_pos = day_pos < len(days)
    piv_flat = piv_flat.loc[valid_pos].copy()
    piv_flat["day_idx"] = day_pos[valid_pos]
    piv_flat = piv_flat.sort_values(["security_id", "day_idx", "report_date"]).drop_duplicates(["security_id", "day_idx"], keep="last")

    rr = piv_flat["day_idx"].to_numpy()
    cc = ids.get_indexer(piv_flat["security_id"])
    shape = (len(days), len(ids))

    fields = [
        "roe", "roa", "gpa", "ocf_ni", "fcf_a", "accruals", "asset_growth",
        "delta_roe", "leverage", "ni_ttm_raw", "eq_raw", "fcf_ttm_raw", "shares_raw",
    ]
    out: dict[str, np.ndarray] = {}
    for f in fields:
        mat = np.full(shape, np.nan, dtype=np.float64)
        mat[rr, cc] = piv_flat[f].to_numpy(dtype=np.float64)
        out[f] = pd.DataFrame(mat).ffill().to_numpy(copy=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        mktcap = raw_close * out["shares_raw"]
        out["mktcap"] = np.where(mktcap > 0, mktcap, np.nan)
        out["ep"] = np.where(out["mktcap"] > 0, out["ni_ttm_raw"] / out["mktcap"], np.nan)
        out["bp"] = np.where(out["mktcap"] > 0, out["eq_raw"] / out["mktcap"], np.nan)
        out["fcf_yield"] = np.where(out["mktcap"] > 0, out["fcf_ttm_raw"] / out["mktcap"], np.nan)

    # 金融股排除工业现金流与毛利应计科目
    for col in ("ocf_ni", "gpa", "accruals", "fcf_a", "fcf_yield"):
        out[col][:, is_fin_sec] = np.nan
    out["is_financial"] = is_fin_sec
    return out


def _cs_rank(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = np.where(mask & np.isfinite(mat), mat, np.nan)
    return pd.DataFrame(masked).rank(axis=1, pct=True).to_numpy()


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
            w_each = exp_t / len(selected)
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
) -> pd.Series:
    days = panel["days"]
    adj_open = panel["adj_open"]
    adj_close = panel["adj_close"]
    tradable = panel["tradable"]
    lim_up = panel["at_limit_up_open"]
    lim_dn = panel["at_limit_dn_open"]

    n_days, n_sec = adj_close.shape
    nav = np.ones(n_days, dtype=np.float64)
    shares = np.zeros(n_sec, dtype=np.float64)
    cash = 1.0
    last_price = np.full(n_sec, np.nan, dtype=np.float64)

    has_signal = np.any(np.isfinite(target_weights), axis=1)
    pending_target: np.ndarray | None = None

    for t in range(n_days):
        op_t = adj_open[t]
        cl_t = adj_close[t]
        tr_t = tradable[t]
        valid_cl = np.isfinite(cl_t) & (cl_t > 0)
        mark_open = np.where(tr_t & np.isfinite(op_t) & (op_t > 0), op_t, last_price)

        sig_idx = t - delay
        if sig_idx >= 0 and has_signal[sig_idx]:
            w = np.nan_to_num(target_weights[sig_idx], nan=0.0)
            w = np.clip(w, 0.0, 1.0)
            s_w = w.sum()
            if s_w > 1.0:
                w = w / s_w
            pending_target = w

        if pending_target is not None:
            held = shares > 0
            port_val = cash + float(np.sum(shares[held] * mark_open[held]))
            if port_val > 0:
                target_val = pending_target * port_val
                curr_val = np.where(held, shares * mark_open, 0.0)
                diff_val = target_val - curr_val

                sell_idx = np.where((diff_val < -1e-6) & held)[0]
                for j in sell_idx:
                    if (not tr_t[j]) or lim_dn[t, j] or (not np.isfinite(op_t[j])) or op_t[j] <= 0:
                        continue
                    sell_amt = min(-diff_val[j], shares[j] * op_t[j])
                    shares[j] = max(0.0, shares[j] - sell_amt / op_t[j])
                    if shares[j] * op_t[j] < 1e-7:
                        shares[j] = 0.0
                    cash += sell_amt * (1.0 - sell_cost)

                buy_idx = np.where(diff_val > 1e-6)[0]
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
                            if buy_amt <= 1e-7:
                                continue
                            shares[j] += buy_amt / op_t[j]
                            cash -= buy_amt * (1.0 + buy_cost)
            pending_target = None

        last_price = np.where(valid_cl, cl_t, last_price)
        held = shares > 0
        stock_val = float(np.sum(shares[held] * last_price[held])) if np.any(held) else 0.0
        nav[t] = cash + stock_val

    return pd.Series(nav, index=days)


def _compute_clean_alpha_navs(p: dict, fin: dict) -> dict[str, pd.Series]:
    """用干净 11 年面板精确重算全部 9 条实证选股规则与五项基本面纯股组合。"""
    adj = pd.DataFrame(p["adj_close"])
    ret = adj.pct_change(fill_method=None)
    ret_np = ret.to_numpy()
    adj_np = p["adj_close"]

    amt_trad = np.where(p["tradable"], p["amt"], 0.0)
    amt20 = pd.DataFrame(amt_trad).rolling(20).mean().to_numpy()
    vol20 = ret.rolling(20).std().to_numpy()
    vol60 = ret.rolling(60).std().to_numpy()

    ma20 = adj.rolling(20).mean().to_numpy()
    ma60 = adj.rolling(60).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = (p["adj_high"] - p["adj_low"]) / np.maximum(adj_np, 1e-6)
        amp20 = pd.DataFrame(amp).rolling(20).mean().to_numpy()
        gap20 = np.abs(adj_np / ma20 - 1.0)
        turn_daily = np.where(fin["shares_raw"] > 0, p["vol"] / fin["shares_raw"], np.nan)
    pos60 = pd.DataFrame((ret_np > 0).astype(float)).rolling(60).mean().to_numpy()
    turn20 = pd.DataFrame(turn_daily).rolling(20).mean().to_numpy()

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

    weights_map: dict[str, np.ndarray] = {}

    # 1. 中大盘低波现金流（排除金融股）
    p1 = pool_trim40 & non_fin
    sc1 = 0.6 * _cs_rank(-vol20, p1) + 0.2 * _cs_rank(fin["ocf_ni"], p1) + 0.2 * _cs_rank(fin["roe"], p1)
    weights_map["lowvol_cash_large@1"] = _make_buffered_weights(sc1, p1, ind, hold_step=10, top_k=8, buffer_mult=3.0)

    # 2. 行业分散低波现金流（排除金融股）
    p2 = base & (p["close"] >= 2.0) & non_fin
    sc2 = 0.6 * _cs_rank(-vol20, p2) + 0.2 * _cs_rank(fin["ocf_ni"], p2) + 0.2 * _cs_rank(fin["roe"], p2)
    weights_map["lowvol_cash_sectorcap@1"] = _make_buffered_weights(sc2, p2, ind, hold_step=10, top_k=8, buffer_mult=3.0, sector_cap=3)

    # 3. 纯现金红利低波·平滑风控
    p3 = base & (p["div_12m"] >= 0.03) & (p["div_streak"] >= 1)
    sc3 = 0.5 * _cs_rank(p["div_12m"], p3) + 0.5 * _cs_rank(-vol20, p3)
    exp3 = smooth_exp(b60, center=0.45, span=0.20, floor=0.50)
    weights_map["dividend_lowvol_smooth@1"] = _make_buffered_weights(sc3, p3, ind, hold_step=10, top_k=10, buffer_mult=2.0, exposure=exp3)

    # 4. 持续红利低波·低换手
    p4 = base & (p["div_12m"] >= 0.03) & (p["div_streak"] >= 2)
    sc4 = 0.3 * _cs_rank(div_blend, p4) + 0.7 * _cs_rank(-vol60, p4)
    weights_map["dividend_lowvol_hold@1"] = _make_buffered_weights(sc4, p4, ind, hold_step=15, top_k=10, buffer_mult=3.0)

    # 5. 纯量价60日低波稳健轮动
    sc5 = 2.0 * _cs_rank(-vol60, pool_trim20) + _cs_rank(-amp20, pool_trim20) + _cs_rank(pos60, pool_trim20) + _cs_rank(-gap20, pool_trim20)
    exp5 = smooth_exp(b20, center=0.35, span=0.40, floor=0.70)
    weights_map["pv_lowvol_steady@1"] = _make_buffered_weights(sc5, pool_trim20, ind, hold_step=15, top_k=10, buffer_mult=3.0, exposure=exp5)

    # 6. 广度门控 VCP 缩量突破
    vcp_mask = (
        base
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
    weights_map["vcp_breadth_breakout@1"] = _make_buffered_weights(-dry_ratio, vcp_mask, ind, hold_step=10, top_k=10, buffer_mult=1.0, exposure=vcp_exp)

    # 7. 低换手现金流红利（排除金融股 + 真实股本 + CapEx 不填 0）
    p7 = base & non_fin & (p["div_12m"] >= 0.025) & (p["div_streak"] >= 2) & (fin["ocf_ni"] > 0.75) & (fin["ep"] > 0.04)
    sc7 = (
        0.25 * _cs_rank(div_blend, p7)
        + 0.20 * _cs_rank(fin["fcf_yield"], p7)
        + 0.20 * _cs_rank(-turn20, p7)
        + 0.25 * _cs_rank(-vol60, p7)
        + 0.10 * _cs_rank(fin["roe"], p7)
    )
    weights_map["lowturn_fcf_dividend@1"] = _make_buffered_weights(sc7, p7, ind, hold_step=15, top_k=12, buffer_mult=3.0, sector_cap=2)

    # 8. 毛利质量与低应计（排除金融股）
    p8 = pool_trim20 & non_fin & (fin["roe"] > 0.08) & (fin["ocf_ni"] > 0.60) & (fin["leverage"] < 0.75)
    sc8 = (
        0.30 * _cs_rank(fin["gpa"], p8)
        + 0.25 * _cs_rank(-fin["accruals"], p8)
        + 0.25 * _cs_rank(fin["fcf_a"], p8)
        + 0.20 * _cs_rank(-vol60, p8)
    )
    weights_map["gross_quality_accrual@1"] = _make_buffered_weights(sc8, p8, ind, hold_step=20, top_k=12, buffer_mult=3.0, sector_cap=3)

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
    weights_map["fscore_deep_value@1"] = _make_buffered_weights(sc9, p9, ind, hold_step=20, top_k=12, buffer_mult=3.0, sector_cap=2)

    navs: dict[str, pd.Series] = {}
    for rid, w in weights_map.items():
        navs[rid] = _backtest_weights(p, w, buy_cost=0.0012, sell_cost=0.0023, delay=1)

    # 五项基本面等权纯股核心组合（25% + 25% + 15% + 20% + 15%）
    df_all = pd.DataFrame(navs)
    df_eval = df_all[df_all.index >= AXIS_START]
    navs["five_core_combo"] = _combine_navs_fixed(
        df_eval,
        {
            "lowvol_cash_large@1": 0.25,
            "lowturn_fcf_dividend@1": 0.25,
            "dividend_lowvol_hold@1": 0.15,
            "gross_quality_accrual@1": 0.20,
            "fscore_deep_value@1": 0.15,
        },
        rebal_step=20,
        cost=0.0003,
    )
    return navs


# ---------------------------------------------------------------------------
# ETF 复权面板与 9 套跨资产配置独立回测
# ---------------------------------------------------------------------------

def _load_etf_adj_panel(start: str, end: str) -> dict:
    """读取全部 16 只跨资产 ETF 复权后收盘价与可交易矩阵（含分红与份额拆算自动复权）。"""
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
    prev_close = pd.DataFrame(raw_close).ffill().shift(1).to_numpy()

    actions = _load_actions()
    act_in = actions[actions["security_id"].isin(ids) & (actions["ex_date"] >= days[0]) & (actions["ex_date"] <= days[-1])]
    grouped = act_in.groupby(["ex_date", "security_id"])[["cash", "shares", "paid"]].sum().reset_index()
    ar = days.searchsorted(grouped["ex_date"])
    ac = ids.get_indexer(grouped["security_id"])
    ok = (ar >= 0) & (ar < len(days)) & (ac >= 0) & (days[np.clip(ar, 0, len(days) - 1)] == grouped["ex_date"].to_numpy())
    ar, ac, g = ar[ok], ac[ok], grouped.loc[ok]

    pre = prev_close[ar, ac]
    ref = (pre - g["cash"].to_numpy() + g["paid"].to_numpy()) / (1.0 + g["shares"].to_numpy())
    good = (pre > 0) & (ref > 0)
    jumps = np.ones(shape, dtype=np.float64)
    jumps[ar[good], ac[good]] = pre[good] / ref[good]

    raw_ret = raw_close / prev_close - 1.0
    for j in range(len(codes)):
        for t in range(1, len(days)):
            if np.isfinite(raw_ret[t, j]) and abs(raw_ret[t, j]) > 0.35 and jumps[t, j] == 1.0:
                if np.isfinite(open_p[t, j]) and open_p[t, j] > 0:
                    ratio = prev_close[t, j] / open_p[t, j]
                    if ratio > 1.4 or ratio < 0.7:
                        jumps[t, j] = ratio

    cum_adj = np.cumprod(jumps, axis=0)
    adj_close = pd.DataFrame(raw_close * cum_adj, index=days, columns=codes).ffill()
    return {
        "days": days,
        "codes": codes,
        "groups": np.array([grp for _, _, grp in GLOBAL_ETFS]),
        "adj_close": adj_close,
        "adj_open": np.where(tradable, open_p, np.nan) * cum_adj,
        "tradable": tradable,
    }


def _combine_navs_fixed(nav_df: pd.DataFrame, weights: dict[str, float], rebal_step: int = 20, cost: float = 0.0005) -> pd.Series:
    cols = list(weights.keys())
    w_arr = np.array([weights[c] for c in cols], dtype=np.float64)
    w_arr = w_arr / w_arr.sum()
    sub = nav_df[cols].dropna()
    rets = sub.pct_change().fillna(0.0).to_numpy()
    n = len(sub)
    nav = np.ones(n, dtype=np.float64)
    cur_w = w_arr.copy()
    for t in range(1, n):
        gross = cur_w * (1.0 + rets[t])
        port_g = float(gross.sum())
        nav[t] = nav[t - 1] * port_g
        cur_w = gross / port_g
        if t % rebal_step == 0:
            turn = float(np.sum(np.abs(cur_w - w_arr)))
            nav[t] *= (1.0 - turn * cost)
            cur_w = w_arr.copy()
    return pd.Series(nav, index=sub.index)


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
            tgt = 1.0 / v
            tgt = tgt / tgt.sum()
            tgt = np.minimum(tgt, max_weight)
            tgt = tgt / tgt.sum()
            turn = float(np.sum(np.abs(cur_w - tgt)))
            nav[t] *= (1.0 - turn * cost)
            cur_w = tgt
    return pd.Series(nav, index=sub.index)


def _simulate_core_band_rebal(p0_nav: pd.Series, etf_px: pd.DataFrame, band: float = 0.05, cost: float = 0.0005) -> pd.Series:
    """独立模拟「核卫固定权重 + 5% 偏离带再平衡」（45% 五项基本面 + 20% 黄金 + 7.5% 纳指 + 7.5% 标普 + 20% 五年国债）。"""
    df = pd.DataFrame(index=p0_nav.index)
    df["stock"] = p0_nav
    df["gold"] = etf_px["518880"].reindex(p0_nav.index).ffill()
    df["ndx"] = etf_px["513100"].reindex(p0_nav.index).ffill()
    df["spx"] = etf_px["513500"].reindex(p0_nav.index).ffill()
    df["bond"] = etf_px["511010"].reindex(p0_nav.index).ffill()
    df = df.dropna()

    target = np.array([0.45, 0.20, 0.075, 0.075, 0.20], dtype=np.float64)
    rets = df.to_numpy(dtype=np.float64)
    daily_r = np.zeros_like(rets)
    daily_r[1:] = rets[1:] / np.maximum(rets[:-1], 1e-12) - 1.0

    n = len(df)
    nav = np.ones(n, dtype=np.float64)
    holdings = target.copy()
    pending_rebal = False

    for t in range(1, n):
        holdings = holdings * (1.0 + daily_r[t])
        tot = float(holdings.sum())
        if pending_rebal:
            new_h = tot * target
            turnover = float(np.abs(new_h - holdings).sum()) / max(tot, 1e-12)
            tot *= (1.0 - turnover * cost)
            holdings = tot * target
            pending_rebal = False
        nav[t] = tot
        w_now = holdings / max(tot, 1e-12)
        group_dev = max(
            abs(w_now[0] - 0.45),
            abs(w_now[1] - 0.20),
            abs((w_now[2] + w_now[3]) - 0.15),
            abs(w_now[4] - 0.20),
        )
        if group_dev > band:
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
    w_eff = weight_df.shift(1).ffill().fillna(0.0)
    common = ret_df.index.intersection(w_eff.index)
    r = ret_df.loc[common].fillna(0.0).to_numpy(dtype=np.float64)
    w = w_eff.loc[common].to_numpy(dtype=np.float64)
    nav = np.ones(len(common), dtype=np.float64)
    prev_w = np.zeros(r.shape[1], dtype=np.float64)
    cost_rate = cost_bps / 10000.0
    for t in range(1, len(common)):
        wt = w[t]
        turn = float(np.abs(wt - prev_w).sum()) * 0.5
        port_r = float(np.dot(wt, r[t])) - turn * cost_rate
        nav[t] = nav[t - 1] * (1.0 + port_r)
        denom = 1.0 + float(np.dot(wt, r[t]))
        prev_w = (wt * (1.0 + r[t])) / denom if denom > 1e-6 else wt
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


def _compute_clean_cross_asset_navs(p0_nav: pd.Series, etf_panel: dict, eval_days: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """用干净的五项基本面纯股净值与复权 ETF 面板，独立重算全部 9 套跨资产配置方案。"""
    etf_px = etf_panel["adj_close"]
    etf_ret = etf_px.pct_change()
    p0 = p0_nav.reindex(eval_days).ffill()

    # 1. core_band_rebal（实盘主锚推荐）：45% 五项基本面 + 20% 黄金 + 7.5% 纳指 + 7.5% 标普 + 20% 五年国债，±5%偏离带
    nav_band = _simulate_core_band_rebal(p0, etf_px, band=0.05, cost=0.0005)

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

    # 9. dual_core_nn_balanced（9 年 2018-01-02 起）：22.5% 干净五项基本面 + 22.5% 三小神经网络 + 黄金美股国债
    ult_path = RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
    if ult_path.exists():
        nn4_s = pd.read_parquet(ult_path)["NN4_三小神经网络(全市场)"].dropna()
    else:
        nn4_s = p0.loc["2018-01-02":]
    dual_start = max(pd.Timestamp("2018-01-02"), nn4_s.index[0])
    df_dual = df_bal.loc[dual_start:].copy()
    df_dual["nn4"] = nn4_s.reindex(df_dual.index).ffill()
    df_dual = df_dual.dropna()
    nav_dual = _combine_navs_fixed(
        df_dual,
        {"stock": 0.225, "nn4": 0.225, "518880": 0.20, "513100": 0.10, "513500": 0.05, "511260": 0.10, "511010": 0.10},
        rebal_step=20,
        cost=0.0005,
    )

    return {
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
    """用修复后的干净数据从头重算 11 年全周期全部 25 条策略净值与指标，落盘 JSON 供全站共用。"""
    end_day_str = _latest_market_date()
    stock_panel = _build_clean_stock_panel("2015-01-01", end_day_str)
    fin_panel = _build_clean_financial_panels(
        stock_panel["days"], stock_panel["ids"], stock_panel["close"], stock_panel["industries"]
    )
    alpha_navs = _compute_clean_alpha_navs(stock_panel, fin_panel)

    eval_days = stock_panel["days"][stock_panel["days"] >= AXIS_START]
    dates = [d.strftime("%Y-%m-%d") for d in eval_days]
    years = sorted({int(d[:4]) for d in dates})

    etf_panel = _load_etf_adj_panel("2015-01-01", end_day_str)
    ca_navs = _compute_clean_cross_asset_navs(alpha_navs["five_core_combo"], etf_panel, eval_days)
    classic_res = _simulate_classic_rules_11y(stock_panel, eval_days)
    bench_nav, bench_end_date = _load_real_hs300(eval_days)

    ult_path = RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
    nn4_nav = pd.read_parquet(ult_path)["NN4_三小神经网络(全市场)"].dropna() if ult_path.exists() else alpha_navs["five_core_combo"].loc["2018-01-02":]

    def align_norm(series: pd.Series) -> list[float | None]:
        s = series.reindex(eval_days)
        valid = s.dropna()
        if valid.empty:
            return [None] * len(eval_days)
        first_dt = valid.index[0]
        base = float(valid.iloc[0])
        s_filled = s.loc[first_dt:].ffill() / base
        out: list[float | None] = []
        for dt in eval_days:
            if dt < first_dt or dt not in s_filled.index:
                out.append(None)
            else:
                out.append(_clean_float(float(s_filled.loc[dt]), 5))
        return out

    def _classic_desc(base_desc: str, info: dict) -> str:
        gc = info["gross_cagr"] * 100
        nc = info["net_cagr"] * 100
        tn = info["ann_turnover"]
        return f"{base_desc}（费前年化 {gc:+.2f}% → 费后[0.35%/回合] {nc:+.2f}%，年均双边换手约 {tn:.1f} 倍）。"

    specs = [
        # --- 跨资产配置方案（9 套） ---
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
            name="静活双核核卫平衡（9年 · 影子盘观察）",
            short="静活双核平衡",
            group="cross_asset",
            color="#8e44ad",
            default_visible=False,
            link="/allocation?scheme=dual_core_nn_balanced",
            desc="影子盘观察（2018–2026）：22.5% 五项基本面 + 22.5% 三小神经网络 + 20% 黄金 + 15% 美股 + 20% 国债。",
            nav=align_norm(ca_navs["dual_core_nn_balanced"]),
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
        # --- AI 影子盘对照 ---
        dict(
            id="nn4_all",
            name="三小神经网络集成（影子盘观察）",
            short="三小神经网络",
            group="ai_shadow",
            color="#5b2c6f",
            default_visible=False,
            link="/alpha-rules#adaptive-ml",
            desc="2018–2026 滚动样本外影子盘观察（约 500 万容量，存在 2020 集中与微盘暴露风险，暂不建议重仓）。",
            nav=align_norm(nn4_nav),
        ),
        # --- 宽基市场基准 ---
        dict(
            id="benchmark_hs300",
            name="沪深 300 指数（市场基准）",
            short="沪深300基准",
            group="benchmark",
            color="#2b6cb0",
            default_visible=True,
            link="/market",
            desc="A 股宽基价格指数对照基准（中证 000300）。",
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
    payload = {
        "meta": {
            "generated_at": now_bj,
            "data_cutoff": end_day_str,
            "start_date": dates[0],
            "end_date": dates[-1],
            "trading_days": len(dates),
            "years": years,
            "rf_annual": RF_ANNUAL,
            "benchmark_id": "benchmark_hs300",
            "benchmark_name": "沪深 300 指数",
            "benchmark_end_date": bench_end_date,
            "strategy_count": len(strategies),
            "clean_pit_engine": True,
            "execution_note": "统一无风险利率 rf=2.0% · 干净 PIT 财报口径（排除金融股工业 FCF、非 1 元股本校准、含 256 只退市股）、T+1 开盘撮合与真实涨跌停拦截。",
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
        "computed_at": now_bj,
        "data_cutoff": end_day_str,
        "benchmark_end_date": bench_end_date,
        "start_date": dates[0],
        "is_window": f"{dates[0]}..2020-12-31",
        "oos_window": f"2021-01-01..{dates[-1]}",
        "rf_annual": RF_ANNUAL,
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
        CURVES_JSON_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        CLEAN_METRICS_PATH.write_text(
            json.dumps(clean_metrics, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        _CACHE["mtime"] = CURVES_JSON_PATH.stat().st_mtime
        _CACHE["payload"] = payload
        _METRICS_CACHE["mtime"] = CLEAN_METRICS_PATH.stat().st_mtime
        _METRICS_CACHE["payload"] = clean_metrics
    return payload


def build_multi_year_dataset(save: bool = True) -> dict:
    """统一调用干净 11 年回测引擎并落盘。"""
    return recompute_clean_11y(save=save)


def load_multi_year_data(rebuild_if_missing: bool = True) -> dict:
    """读取沉淀的多年度净值数据（带文件 mtime 内存缓存）。"""
    if CURVES_JSON_PATH.exists():
        mtime = CURVES_JSON_PATH.stat().st_mtime
        if _CACHE["mtime"] == mtime and _CACHE["payload"] is not None:
            return _CACHE["payload"]  # type: ignore[return-value]
        data = json.loads(CURVES_JSON_PATH.read_text(encoding="utf-8"))
        _CACHE["mtime"] = mtime
        _CACHE["payload"] = data
        return data
    if rebuild_if_missing:
        return recompute_clean_11y(save=True)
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
) -> dict:
    """查询多年度回测数据；支持起止日期切片、按组过滤与区间指标实时重算。"""
    data = load_multi_year_data()
    dates: list[str] = data["dates"]
    n = len(dates)

    lo, hi = 0, n - 1
    if start:
        lo = next((i for i, d in enumerate(dates) if d >= start), n - 1)
    if end:
        hi = next((i for i in range(n - 1, -1, -1) if dates[i] <= end), 0)
    if hi <= lo:
        lo, hi = 0, n - 1

    sliced_dates = dates[lo : hi + 1]
    bench = next((s for s in data["strategies"] if s["id"] == data["meta"]["benchmark_id"]), None)
    bench_nav = bench["nav"] if bench else None
    is_full_range = lo == 0 and hi == n - 1

    items = []
    for st in data["strategies"]:
        if group and group != "all" and st["group"] != group and st["id"] != data["meta"]["benchmark_id"]:
            continue
        metrics = st["metrics_full"] if is_full_range else compute_interval_metrics(
            dates, st["nav"], bench_nav, lo, hi, rf=RF_ANNUAL
        )
        entry = {
            "id": st["id"],
            "name": st["name"],
            "short": st["short"],
            "group": st["group"],
            "group_label": st["group_label"],
            "color": st["color"],
            "default_visible": st["default_visible"],
            "link": st["link"],
            "desc": st["desc"],
            "start_date": st["start_date"],
            "end_date": st["end_date"],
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
            entry["nav"] = st["nav"][lo : hi + 1]
        items.append(entry)

    return {
        "meta": {
            **data["meta"],
            "query_start": sliced_dates[0],
            "query_end": sliced_dates[-1],
            "query_trading_days": len(sliced_dates),
            "strategy_count": len(items),
        },
        "dates": sliced_dates if include_nav else [],
        "strategies": items,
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
        print(
            f"  [{st['group']:11s}] {st['id']:26s} {st['start_date']}..{st['end_date']} "
            f"CAGR={mf['cagr']*100:+6.2f}% Sh={mf['sharpe']:+5.2f} DD={mf['max_dd']*100:+6.2f}% "
            f"WinM={mf['month_win_rate']*100:5.1f}% WinY={st['win_years']}"
        )
    print("\n=== Clean vs Legacy Comparison ===")
    for sid, row in cm["comparison"].items():
        print(
            f"  {sid:24s}: old={row['old_cagr']*100:+6.2f}%/{row['old_sharpe']:+.2f}/DD{row['old_max_dd']*100:+6.2f}% "
            f"-> clean={row['new_cagr']*100:+6.2f}%/{row['new_sharpe']:+.2f}/DD{row['new_max_dd']*100:+6.2f}% "
            f"(diff={row['diff_cagr']*100:+.2f}pp)"
        )
