"""A3｜增量资金自适应定投（免卖出最优水填充 / ERP 温和倾斜）与分数凯利滚动风险预算引擎（KELLY-1）。

提供三项核心能力：
1. `plan_no_sell_dca(new_cash, current_holdings, target_weights, min_trade=100.0)`：
   面向 `/allocation` 的增量资金只买不卖最优化分流 API（精确 L2 单纯形水填充投影 + 省下卖出税费估算）。
2. `compute_fractional_kelly_budget(as_of_day=None, fraction=0.25)`：
   面向 `/allocation` 的当日分数凯利滚动风险预算与 Ledoit-Wolf 收缩协方差相关性诊断 API（严格 PIT）。
3. `build_phase1_a3_report(save=True)`：
   基于 `multi_year_curves.json`（干净 PIT 口径）与 `std/daily_bars`、`std/etf_actions`、`std/treasury_yield`、
   `std/index_daily`、`std/other_assets/futures_main.parquet` 运行 11 年真实增量定投 XIRR 仿真与分数凯利
   （0.25x / 0.50x × 252D / 504D × 1x/2x 费率）全量实证，落盘至 `数据/模型/phase1_a3_dca_kelly.json`。
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from invest.modules.backtest import multi_year
from invest.modules.data import etf_actions
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = 0.02
MODEL_JSON_PATH = DATA_ROOT / "模型" / "phase1_a3_dca_kelly.json"

# 真实 A 股与 ETF 交易费税（1x 基准）：股票买佣万 3、卖佣万 3 + 印花税千 1 = 0.13%；ETF 买卖各万 2、免印花税
STOCK_BUY_FEE = 0.0003
STOCK_SELL_COMM = 0.0003
STOCK_STAMP_DUTY = 0.0010
STOCK_SELL_FEE = STOCK_SELL_COMM + STOCK_STAMP_DUTY
ETF_BUY_FEE = 0.0002
ETF_SELL_FEE = 0.0002
FUTURES_ONEWAY_COST = 0.0003

ANCHOR_WEIGHTS: dict[str, float] = {
    "stock": 0.45,
    "gold": 0.20,
    "us": 0.15,
    "bond": 0.20,
}

ASSET_META: dict[str, dict[str, object]] = {
    "stock": {
        "label": "五项基本面股票组合",
        "code": "five_core_combo",
        "asset_type": "STOCK",
        "max_weight": 0.45,
    },
    "gold": {
        "label": "黄金 ETF",
        "code": "518880",
        "asset_type": "ETF",
        "max_weight": 0.35,
    },
    "us": {
        "label": "美股纳指 ETF",
        "code": "513100",
        "asset_type": "ETF",
        "max_weight": 0.35,
    },
    "bond": {
        "label": "五年国债 ETF",
        "code": "511010",
        "asset_type": "ETF",
        "max_weight": 0.45,
    },
    "comm_trend": {
        "label": "商品趋势 CTA",
        "code": "COMM_TSMOM_15",
        "asset_type": "ETF",
        "max_weight": 0.25,
    },
    "nn4": {
        "label": "三小神经网络集成",
        "code": "nn4_all",
        "asset_type": "STOCK",
        "max_weight": 0.25,
    },
    "cash": {
        "label": "现金货币（银华日利）",
        "code": "511880",
        "asset_type": "ETF",
        "max_weight": 1.00,
    },
}

COMM_FUTURES_SYMBOLS: tuple[str, ...] = (
    "RB0", "I0", "JM0",         # 黑色
    "CU0", "AL0", "ZN0",        # 有色
    "FU0", "MA0", "TA0", "RU0", "SC0",  # 能化
    "M0", "Y0", "C0", "SR0",    # 农产品
)


def _r(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _parse_as_of_day(as_of_day: date | str | pd.Timestamp | None) -> date | None:
    if as_of_day is None:
        return None
    if isinstance(as_of_day, pd.Timestamp):
        return as_of_day.date()
    if isinstance(as_of_day, datetime):
        return as_of_day.date()
    if isinstance(as_of_day, date):
        return as_of_day
    return date.fromisoformat(str(as_of_day)[:10])


def _infer_asset_type(key: str, asset_types: dict[str, str] | None = None) -> str:
    if asset_types and key in asset_types:
        return str(asset_types[key]).upper()
    if key in ASSET_META:
        return str(ASSET_META[key]["asset_type"])
    k_lo = str(key).lower()
    if any(tok in k_lo for tok in ("stock", "equity", "five_core", "nn4", "a股", "股票", "基本面")):
        return "STOCK"
    return "ETF"


def _fee_rates(asset_type: str, fee_scale: float = 1.0) -> tuple[float, float, float]:
    """返回 (买入费率, 卖出总费税率, 卖出印花税率)。"""
    if asset_type.upper() == "STOCK":
        return (
            STOCK_BUY_FEE * fee_scale,
            STOCK_SELL_FEE * fee_scale,
            STOCK_STAMP_DUTY * fee_scale,
        )
    return ETF_BUY_FEE * fee_scale, ETF_SELL_FEE * fee_scale, 0.0


# ---------------------------------------------------------------------------
# 核心数学工具：XIRR、Ledoit-Wolf 相关矩阵收缩、L2 单纯形水填充投影
# ---------------------------------------------------------------------------

def compute_xirr(cashflows: list[tuple[date | pd.Timestamp, float]]) -> float:
    """精确计算年化内部收益率 XIRR（Excel 标准 365 天/年口径，Brent 求根）。"""
    pts = [(pd.Timestamp(d).date(), float(a)) for d, a in cashflows if abs(float(a)) > 1e-12]
    pts.sort(key=lambda x: x[0])
    d0 = pts[0][0]
    times = np.array([(d - d0).days / 365.0 for d, _ in pts], dtype=np.float64)
    amts = np.array([a for _, a in pts], dtype=np.float64)

    def npv(rate: float) -> float:
        return float(np.sum(amts / np.power(1.0 + rate, times)))

    return float(brentq(npv, -0.95, 10.0, maxiter=200, xtol=1e-10))


def ledoit_wolf_corr_cov(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """保边缘波动率的 Ledoit-Wolf (2004) 解析收缩协方差估计。

    跨资产波动率跨度可达 10 倍（国债 ~2.2% vs 纳指 ~22.7%，方差差 100 倍），
    对原始协方差直接向标量单位阵收缩会严重扭曲国债方差；先标准化对相关矩阵做
    Ledoit-Wolf 解析最优收缩再乘回各自真实波动率，既消除相关性估计噪声又保真波动率尺度。
    """
    X = np.asarray(returns, dtype=np.float64)
    n, p = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    stds = np.sqrt(np.maximum(np.mean(Xc * Xc, axis=0), 1e-12))
    Z = Xc / stds[None, :]
    R = (Z.T @ Z) / float(n)
    R_norm2 = float(np.sum(R * R))
    delta2 = max(R_norm2 - float(p), 0.0)
    if delta2 <= 1e-18:
        R_lw = np.eye(p, dtype=np.float64)
        shrink = 1.0
    else:
        row_norm2 = np.sum(Z * Z, axis=1)
        beta2 = max(float(np.sum(row_norm2 * row_norm2)) / float(n * n) - R_norm2 / float(n), 0.0)
        shrink = float(np.clip(beta2 / delta2, 0.0, 1.0))
        R_lw = (1.0 - shrink) * R + shrink * np.eye(p, dtype=np.float64)
    np.fill_diagonal(R_lw, 1.0)
    ddof_scale = float(n) / max(float(n - 1), 1.0)
    cov = np.outer(stds, stds) * R_lw * ddof_scale
    return cov, R_lw, shrink


def _project_simplex_waterfill(gaps: np.ndarray, budget: float) -> tuple[np.ndarray, float]:
    """求解 min_{x >= 0, sum(x) = budget} 0.5 * ||x - gaps||_2^2 的精确水填充闭式解。"""
    u = np.sort(gaps)[::-1]
    cssv = np.cumsum(u) - float(budget)
    ind = np.arange(1, len(u) + 1, dtype=np.float64)
    cond = (u - cssv / ind) > 0.0
    rho = int(np.flatnonzero(cond)[-1])
    lam = float(cssv[rho] / float(rho + 1))
    x = np.maximum(gaps - lam, 0.0)
    return x, lam


# ---------------------------------------------------------------------------
# API 1：直接接入 /allocation 的增量资金免卖出最优分流函数
# ---------------------------------------------------------------------------

def plan_no_sell_dca(
    new_cash: float,
    current_holdings: dict[str, float],
    target_weights: dict[str, float],
    min_trade: float = 100.0,
    asset_types: dict[str, str] | None = None,
    fee_scale: float = 1.0,
) -> dict:
    """增量资金只买不卖最优化分流（水填充 / L2 单纯形投影）。

    输入本月新到账资金 `new_cash`、当前各类资产持仓市值 `current_holdings` 与目标权重 `target_weights`，
    在不卖出任何已有持仓的前提下，精确求解使买入后组合权重与目标权重 L2 距离最小的分配金额，
    自动剔除低于 `min_trade` 的碎单并重投影，同时测算相对「先卖后买再平衡」省下的卖出金额与费税。
    """
    assets = list(dict.fromkeys([*target_weights.keys(), *current_holdings.keys()]))
    w_raw = np.array([max(0.0, float(target_weights.get(a, 0.0))) for a in assets], dtype=np.float64)
    w_sum = float(w_raw.sum())
    w_t = w_raw / w_sum
    v = np.array([max(0.0, float(current_holdings.get(a, 0.0))) for a in assets], dtype=np.float64)
    c = max(0.0, float(new_cash))
    v_tot = float(v.sum())
    w_tot = v_tot + c

    ideal_v = w_tot * w_t
    gaps = ideal_v - v

    # 精确水填充 + min_trade 碎单剔除重投影
    x = np.zeros(len(assets), dtype=np.float64)
    water_level = 0.0
    unallocated = c
    if c >= min_trade and c > 0.0:
        active = np.ones(len(assets), dtype=bool)
        while np.any(active):
            idx = np.flatnonzero(active)
            x_sub, lam = _project_simplex_waterfill(gaps[idx], c)
            small = (x_sub > 1e-9) & (x_sub < min_trade)
            if not np.any(small):
                x = np.zeros(len(assets), dtype=np.float64)
                x[idx] = x_sub
                water_level = lam
                unallocated = max(0.0, c - float(x.sum()))
                break
            pos_small = np.flatnonzero(small)
            drop_local = pos_small[int(np.argmin(x_sub[pos_small]))]
            active[idx[drop_local]] = False

    post_v = v + x
    post_tot = float(post_v.sum())
    pre_w = (v / v_tot) if v_tot > 0.0 else np.zeros(len(assets), dtype=np.float64)
    post_w = (post_v / post_tot) if post_tot > 0.0 else np.zeros(len(assets), dtype=np.float64)

    pre_l1 = 0.5 * float(np.abs(pre_w - w_t).sum()) if v_tot > 0.0 else 1.0
    post_l1 = 0.5 * float(np.abs(post_w - w_t).sum()) if post_tot > 0.0 else 1.0
    pre_l2 = float(np.sqrt(np.sum((pre_w - w_t) ** 2))) if v_tot > 0.0 else float(np.sqrt(np.sum(w_t ** 2)))
    post_l2 = float(np.sqrt(np.sum((post_w - w_t) ** 2))) if post_tot > 0.0 else float(np.sqrt(np.sum(w_t ** 2)))
    pre_max = float(np.max(np.abs(pre_w - w_t))) if v_tot > 0.0 else float(np.max(w_t))
    post_max = float(np.max(np.abs(post_w - w_t))) if post_tot > 0.0 else float(np.max(w_t))

    # 估算本轮买入费率及相对「先卖后买调回目标权重」省下的卖出税费
    no_sell_buy_fee = 0.0
    full_rebal_sell_amt = 0.0
    full_rebal_sell_stamp = 0.0
    full_rebal_sell_comm = 0.0
    full_rebal_buy_fee = 0.0
    rows: list[dict] = []

    for i, a in enumerate(assets):
        atype = _infer_asset_type(a, asset_types)
        bf, sf, st = _fee_rates(atype, fee_scale)
        alloc_amt = float(x[i])
        no_sell_buy_fee += alloc_amt * bf

        g_i = float(gaps[i])
        if g_i < 0.0:
            sell_i = -g_i
            full_rebal_sell_amt += sell_i
            full_rebal_sell_stamp += sell_i * st
            full_rebal_sell_comm += sell_i * (sf - st)
        else:
            full_rebal_buy_fee += g_i * bf

        rows.append({
            "asset": a,
            "label": str(ASSET_META[a]["label"]) if a in ASSET_META else a,
            "asset_type": atype,
            "current_value": round(float(v[i]), 2),
            "target_weight": _r(float(w_t[i]), 6),
            "pre_weight": _r(float(pre_w[i]), 6),
            "post_weight": _r(float(post_w[i]), 6),
            "raw_gap": round(g_i, 2),
            "buy_amount": round(alloc_amt, 2),
            "buy_share_of_new_cash": _r(alloc_amt / c, 6) if c > 0.0 else 0.0,
            "est_buy_fee": round(alloc_amt * bf, 2),
            "post_drift_pp": round((float(post_w[i]) - float(w_t[i])) * 100.0, 2),
        })

    saved_extra_buy_fee = max(0.0, full_rebal_buy_fee - no_sell_buy_fee)
    saved_total_cost = full_rebal_sell_stamp + full_rebal_sell_comm + saved_extra_buy_fee
    exact_rebalanced = bool(np.all(gaps >= -1e-6) and unallocated < 1e-6)

    return {
        "new_cash": round(c, 2),
        "current_total": round(v_tot, 2),
        "post_total": round(post_tot, 2),
        "min_trade": round(float(min_trade), 2),
        "allocated_cash": round(float(x.sum()), 2),
        "unallocated_cash": round(unallocated, 2),
        "water_level_lambda": round(water_level, 4),
        "exact_target_reached": exact_rebalanced,
        "allocations": {a: round(float(x[i]), 2) for i, a in enumerate(assets)},
        "pre_weights": {a: _r(float(pre_w[i]), 6) for i, a in enumerate(assets)},
        "post_weights": {a: _r(float(post_w[i]), 6) for i, a in enumerate(assets)},
        "target_weights": {a: _r(float(w_t[i]), 6) for i, a in enumerate(assets)},
        "drift": {
            "pre_l1": _r(pre_l1, 6),
            "post_l1": _r(post_l1, 6),
            "pre_l2": _r(pre_l2, 6),
            "post_l2": _r(post_l2, 6),
            "pre_max_abs": _r(pre_max, 6),
            "post_max_abs": _r(post_max, 6),
            "l1_reduction_pct": _r((1.0 - post_l1 / pre_l1) * 100.0, 2) if pre_l1 > 1e-9 else 0.0,
        },
        "cost_comparison": {
            "fee_scale": fee_scale,
            "no_sell_buy_fee": round(no_sell_buy_fee, 2),
            "avoided_sell_amount": round(full_rebal_sell_amt, 2),
            "saved_stamp_duty": round(full_rebal_sell_stamp, 2),
            "saved_sell_commission": round(full_rebal_sell_comm, 2),
            "saved_extra_buy_commission": round(saved_extra_buy_fee, 2),
            "saved_total_fee_tax": round(saved_total_cost, 2),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 严格 PIT 本地数据加载与衍生腿构造（ETF 复权、ERP 温度、商品趋势 CTA）
# ---------------------------------------------------------------------------

def _parquets(table: str, min_year: str = "2014") -> list[str]:
    return sorted(
        str(p) for p in (STD_ROOT / table).glob("year=*/*.parquet")
        if p.parent.name[5:] >= min_year
    )


def _rolling_percentile_rank(series: pd.Series, window: int = 756, min_periods: int = 60) -> pd.Series:
    """严格 PIT 滚动历史分位排名（仅用 [t-window+1 .. t]）。"""
    arr = series.to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    for i in range(min_periods - 1, len(arr)):
        lo = max(0, i - window + 1)
        w = arr[lo : i + 1]
        out[i] = float(np.mean(w <= arr[i]))
    return pd.Series(out, index=series.index)


def _build_commodity_trend_nav(dates: pd.DatetimeIndex, y1_cgb: pd.Series, fee_scale: float = 1.0) -> pd.Series:
    """基于 15 个中国商品期货主连构造严格 PIT 月度再平衡 TSMOM（Moskowitz-Ooi-Pedersen 2012）。

    信号：20/60/120/252 日四周期等权趋势方向，单品种按 60 日波动率倒数缩放；
    月初首个交易日按 t-1 信号调仓并将组合 60 日实现波动率缩放至 10% 目标（总杠杆上限 1.5x）；
    叠加 PIT 1 年期中债国债收益率作为保证金利息，单边扣除 3bps（2x 压力 6bps）交易冲击成本。
    """
    fm_path = STD_ROOT / "other_assets" / "futures_main.parquet"
    fm = pd.read_parquet(fm_path, columns=["symbol", "trading_date", "close"])
    fm["trading_date"] = pd.to_datetime(fm["trading_date"]).dt.normalize()
    fm = fm[fm["symbol"].isin(COMM_FUTURES_SYMBOLS) & (fm["trading_date"] <= dates[-1])]

    piv = fm.pivot_table(index="trading_date", columns="symbol", values="close", aggfunc="last").sort_index()
    ret = piv.pct_change()
    sig = (
        np.sign(piv / piv.shift(20) - 1.0)
        + np.sign(piv / piv.shift(60) - 1.0)
        + np.sign(piv / piv.shift(120) - 1.0)
        + np.sign(piv / piv.shift(252) - 1.0)
    ) / 4.0
    vol60 = ret.rolling(60, min_periods=40).std() * math.sqrt(252.0)
    raw = (sig / np.maximum(vol60, 0.08)).to_numpy(dtype=np.float64)

    idx = piv.index
    ym = idx.to_period("M")
    mfirst = np.zeros(len(idx), dtype=bool)
    mfirst[1:] = ym[1:] != ym[:-1]

    r_np = ret.fillna(0.0).to_numpy(dtype=np.float64)
    w_mat = np.zeros_like(r_np)
    cur_w = np.zeros(r_np.shape[1], dtype=np.float64)

    for t in range(1, len(idx)):
        if mfirst[t] and t >= 260:
            row = np.nan_to_num(raw[t - 1], nan=0.0)
            p_sub = r_np[t - 60 : t] @ row
            pvol = float(np.std(p_sub, ddof=1) * math.sqrt(252.0))
            if pvol > 1e-4:
                row = row * (0.10 / pvol)
            gross = float(np.sum(np.abs(row)))
            if gross > 1.5:
                row = row * (1.5 / gross)
            cur_w = row
        w_mat[t] = cur_w

    turn = np.abs(np.diff(w_mat, axis=0, prepend=0.0)).sum(axis=1)
    rf_d = y1_cgb.reindex(idx).ffill().shift(1).fillna(RF_ANNUAL).to_numpy(dtype=np.float64) / 252.0
    daily_r = (w_mat * r_np).sum(axis=1) + rf_d - turn * (FUTURES_ONEWAY_COST * fee_scale)
    nav = pd.Series(np.cumprod(1.0 + daily_r), index=idx).reindex(dates).ffill()
    return nav / float(nav.dropna().iloc[0])


def _extend_series_from_paper_nav(
    base_dates: pd.DatetimeIndex,
    p0: pd.Series,
    nn4: pd.Series,
    cutoff_d: date | None,
) -> tuple[pd.DatetimeIndex, pd.Series, pd.Series]:
    """当目标日期晚于 multi_year_curves.json 截止日时，用实盘模拟账本 port_paper_nav 续接。

    - `five_core_combo` <- `PORT:five_core_equity`
    - `nn4_all` <- `PORT:nn_shadow_12m`
    仅使用 `trading_date > myc_end` 且 `<= cutoff_d`（且不超过本地日线最新交易日）的连续单位净值，
    按截止日锚点无缝拼接，不改写任何历史回测值。
    """
    myc_end = base_dates[-1].date()
    if cutoff_d is not None and cutoff_d <= myc_end:
        return base_dates, p0, nn4
    if not BUSINESS_DB.exists():
        return base_dates, p0, nn4

    latest_mkt = date.fromisoformat(multi_year._latest_market_date())
    max_d = min(cutoff_d, latest_mkt) if cutoff_d is not None else latest_mkt
    if max_d <= myc_end:
        return base_dates, p0, nn4

    with closing(sqlite3.connect(f"file:{BUSINESS_DB}?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            """SELECT account_id, trading_date, unit_nav
               FROM port_paper_nav
               WHERE account_id IN ('PORT:five_core_equity', 'PORT:nn_shadow_12m')
                 AND trading_date >= ? AND trading_date <= ?
               ORDER BY trading_date""",
            (myc_end.isoformat(), max_d.isoformat()),
        ).fetchall()
    if not rows:
        return base_dates, p0, nn4

    nav_by_acct: dict[str, dict[pd.Timestamp, float]] = {}
    for acct, dt_s, u_nav in rows:
        if u_nav is None:
            continue
        nav_by_acct.setdefault(str(acct), {})[pd.Timestamp(dt_s).normalize()] = float(u_nav)

    p0_map = nav_by_acct.get("PORT:five_core_equity") or {}
    ext_dates = sorted(ts for ts in p0_map.keys() if ts > base_dates[-1])
    if not ext_dates:
        return base_dates, p0, nn4

    anchor_ts = base_dates[-1]
    p0_anchor_u = p0_map.get(anchor_ts, 1.0)
    p0_base_end = float(p0.dropna().iloc[-1])
    p0_ext = pd.Series(
        [p0_base_end * (p0_map[ts] / p0_anchor_u) for ts in ext_dates],
        index=pd.DatetimeIndex(ext_dates),
        dtype=np.float64,
    )

    nn_map = nav_by_acct.get("PORT:nn_shadow_12m") or {}
    nn_anchor_u = nn_map.get(anchor_ts, 1.0)
    nn_base_end = float(nn4.dropna().iloc[-1])
    nn_vals: list[float] = []
    last_nn = nn_base_end
    for ts in ext_dates:
        if ts in nn_map and nn_anchor_u > 0:
            last_nn = nn_base_end * (nn_map[ts] / nn_anchor_u)
        nn_vals.append(last_nn)
    nn4_ext = pd.Series(nn_vals, index=pd.DatetimeIndex(ext_dates), dtype=np.float64)

    new_dates = base_dates.append(pd.DatetimeIndex(ext_dates))
    return new_dates, pd.concat([p0, p0_ext]), pd.concat([nn4, nn4_ext])


def _load_core_dataset(as_of_day: date | str | pd.Timestamp | None = None) -> dict:
    """加载干净 PIT 多年度曲线、核心 ETF 复权总回报、中债收益率、HS300 ERP 温度与商品趋势。"""
    cutoff_d = _parse_as_of_day(as_of_day)
    myc = multi_year.load_multi_year_data(rebuild_if_missing=False)
    all_dates = pd.DatetimeIndex(pd.to_datetime(myc["dates"]))
    if cutoff_d is not None:
        cutoff_ts = pd.Timestamp(cutoff_d)
        mask = all_dates <= cutoff_ts
        dates = all_dates[mask]
        n_keep = len(dates)
    else:
        dates = all_dates
        n_keep = len(dates)

    st_map = {s["id"]: s for s in myc["strategies"]}

    def _strat_series(sid: str) -> pd.Series:
        vals = st_map[sid]["nav"][:n_keep]
        return pd.Series([np.nan if v is None else float(v) for v in vals], index=dates, dtype=np.float64)

    p0 = _strat_series("five_core_combo")
    nn4 = _strat_series("nn4_all")
    dates, p0, nn4 = _extend_series_from_paper_nav(dates, p0, nn4, cutoff_d)
    end_d = dates[-1].date()

    # 1. 加载核心 ETF（518880 黄金、513100 纳指、513500 标普、511010 五年国债、511880 银华日利）复权总回报
    etf_codes = ("518880", "513100", "513500", "511010", "511880")
    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    sub_sec = sec[sec["code"].isin(etf_codes) & sec["instrument_type"].eq("ETF")]
    sid_to_code = dict(zip(sub_sec["security_id"], sub_sec["code"]))

    with closing(duckdb.connect(config={"threads": 4})) as db:
        eb = db.execute(
            """SELECT security_id, trading_date, close
               FROM read_parquet(?)
               WHERE trading_date BETWEEN '2014-01-01' AND ?
                 AND security_id IN (SELECT UNNEST(?)) AND close > 0
               ORDER BY trading_date""",
            [_parquets("daily_bars", "2014"), end_d.isoformat(), list(sid_to_code.keys())],
        ).df()
    eb["code"] = eb["security_id"].map(sid_to_code)
    eb["trading_date"] = pd.to_datetime(eb["trading_date"]).dt.normalize()
    all_ea = etf_actions.load_etf_actions(end=end_d)

    etf_adj: dict[str, pd.Series] = {}
    for code in etf_codes:
        sub = eb[eb["code"] == code][["trading_date", "close"]].drop_duplicates("trading_date", keep="last").sort_values("trading_date")
        ser = etf_actions.build_etf_total_return_series(code, sub, actions=all_ea)
        s = pd.Series(ser["adj_close"].to_numpy(dtype=np.float64), index=pd.to_datetime(ser["trading_date"]).dt.normalize())
        etf_adj[code] = s.reindex(dates).ffill()
    etf_df = pd.DataFrame(etf_adj, index=dates)

    # 2. 中债国债收益率（1Y / 10Y）与沪深 300 PE_TTM -> 严格 PIT 每日 A 股 ERP
    ty_files = _parquets("treasury_yield", "2014")
    ty = pd.concat([pd.read_parquet(f, columns=["trading_date", "curve", "tenor", "value"]) for f in ty_files], ignore_index=True)
    ty["trading_date"] = pd.to_datetime(ty["trading_date"]).dt.normalize()
    ty = ty[(ty["curve"] == "中债国债收益率曲线") & (ty["trading_date"] <= dates[-1])]
    ty["value"] = ty["value"].astype(np.float64)
    y10 = ty[ty["tenor"] == "10Y"].drop_duplicates("trading_date", keep="last").set_index("trading_date")["value"].sort_index()
    y1 = ty[ty["tenor"] == "1Y"].drop_duplicates("trading_date", keep="last").set_index("trading_date")["value"].sort_index()

    idx_files = _parquets("index_daily", "2011")
    idx_df = pd.concat([pd.read_parquet(f, columns=["trading_date", "code", "pe_ttm"]) for f in idx_files], ignore_index=True)
    idx_df["trading_date"] = pd.to_datetime(idx_df["trading_date"]).dt.normalize()
    hs300_pe = (
        idx_df[(idx_df["code"] == "000300") & (idx_df["trading_date"] <= dates[-1])]
        .drop_duplicates("trading_date", keep="last")
        .set_index("trading_date")["pe_ttm"]
        .astype(np.float64)
        .sort_index()
        .dropna()
    )
    erp_raw = ((1.0 / hs300_pe) - y10.reindex(hs300_pe.index).ffill()).dropna()
    erp_pct_pit = _rolling_percentile_rank(erp_raw, window=756, min_periods=60).shift(1).reindex(dates).ffill().fillna(0.5)
    dd252_pit = (p0 / p0.rolling(252, min_periods=20).max() - 1.0).shift(1).fillna(0.0)
    # 逆周期权益温度 [-1, +1]：高 ERP（低估）+ 较深回撤 -> 正值（加权最多 +10pp）；低 ERP + 创新高 -> 负值（减权最多 -10pp）
    erp_score = (erp_pct_pit - 0.5) * 2.0
    dd_score = np.clip((-dd252_pit - 0.05) / 0.10, -0.5, 1.0)
    tilt_score = np.clip(0.65 * erp_score + 0.35 * dd_score, -1.0, 1.0)
    eq_tilt_pp = tilt_score * 0.10

    # 3. 商品趋势 CTA 腿（1x 与 2x 费率版本）
    comm_nav_1x = _build_commodity_trend_nav(dates, y1, fee_scale=1.0)
    comm_nav_2x = _build_commodity_trend_nav(dates, y1, fee_scale=2.0)

    return {
        "meta": myc["meta"],
        "dates": dates,
        "strategies_map": st_map,
        "p0": p0,
        "nn4": nn4,
        "etf_df": etf_df,
        "y1": y1,
        "y10": y10,
        "hs300_pe": hs300_pe,
        "erp_raw": erp_raw,
        "erp_pct_pit": erp_pct_pit,
        "dd252_pit": dd252_pit,
        "eq_tilt_pp": eq_tilt_pp,
        "comm_nav_1x": comm_nav_1x,
        "comm_nav_2x": comm_nav_2x,
    }


# ---------------------------------------------------------------------------
# 任务 1：11 年真实增量现金流定投仿真器（XIRR）
# ---------------------------------------------------------------------------

def _simulate_dca_single(
    dates: pd.DatetimeIndex,
    rets_dca: np.ndarray,
    eq_tilt_arr: np.ndarray,
    init_cash: float,
    monthly_cash: float,
    mode: str,
    fee_scale: float = 1.0,
) -> dict:
    assets = ("stock", "gold", "us", "bond")
    anchor_arr = np.array([ANCHOR_WEIGHTS[a] for a in assets], dtype=np.float64)
    buy_fee = np.array([_fee_rates(str(ASSET_META[a]["asset_type"]), fee_scale)[0] for a in assets], dtype=np.float64)
    sell_fee = np.array([_fee_rates(str(ASSET_META[a]["asset_type"]), fee_scale)[1] for a in assets], dtype=np.float64)
    stamp_rate = np.array([_fee_rates(str(ASSET_META[a]["asset_type"]), fee_scale)[2] for a in assets], dtype=np.float64)

    ym = np.array([d.strftime("%Y-%m") for d in dates])
    is_month_first = np.zeros(len(dates), dtype=bool)
    is_month_first[0] = True
    is_month_first[1:] = ym[1:] != ym[:-1]

    holdings = np.zeros(4, dtype=np.float64)
    cashflows: list[tuple[date, float]] = []
    tot_buy_comm = 0.0
    tot_sell_comm = 0.0
    tot_stamp = 0.0
    tot_sell_amt = 0.0
    tot_invested = 0.0
    band_rebal_count = 0

    twr_nav = np.ones(len(dates), dtype=np.float64)
    val_hist = np.zeros(len(dates), dtype=np.float64)
    cost_hist = np.zeros(len(dates), dtype=np.float64)
    l1_drifts = np.zeros(len(dates), dtype=np.float64)
    max_drifts = np.zeros(len(dates), dtype=np.float64)

    def _exec_sell_rebal(inflow_amt: float, target_arr: np.ndarray) -> None:
        nonlocal holdings, tot_sell_comm, tot_stamp, tot_buy_comm, tot_sell_amt
        pre_v = float(holdings.sum())
        w_tot = pre_v + inflow_amt
        diff = w_tot * target_arr - holdings
        sells = np.maximum(-diff, 0.0)
        buys = np.maximum(diff, 0.0)
        s_fee = sells * sell_fee
        s_stamp = sells * stamp_rate
        s_comm = s_fee - s_stamp
        cash_for_buys = inflow_amt + float(np.sum(sells - s_fee))
        b_sum = float(buys.sum())
        actual_buys = buys * (cash_for_buys / b_sum) if b_sum > 1e-9 else np.zeros(4, dtype=np.float64)
        b_fee = actual_buys * buy_fee
        holdings = holdings - sells + (actual_buys - b_fee)
        tot_sell_amt += float(sells.sum())
        tot_sell_comm += float(s_comm.sum())
        tot_stamp += float(s_stamp.sum())
        tot_buy_comm += float(b_fee.sum())

    for t in range(len(dates)):
        prev_v = float(holdings.sum())
        if t > 0 and prev_v > 0.0:
            holdings = holdings * (1.0 + rets_dca[t])
            v_mkt = float(holdings.sum())
            twr_nav[t] = twr_nav[t - 1] * (v_mkt / prev_v)
        elif t > 0:
            twr_nav[t] = twr_nav[t - 1]

        inflow = 0.0
        if t == 0:
            inflow = init_cash if init_cash > 0.0 else monthly_cash
        elif is_month_first[t]:
            inflow = monthly_cash

        if inflow > 0.0:
            cashflows.append((dates[t].date(), -inflow))
            tot_invested += inflow
            pre_v = float(holdings.sum())

            if mode == "fixed_ratio":
                alloc = inflow * anchor_arr
                fees = alloc * buy_fee
                holdings += alloc - fees
                tot_buy_comm += float(fees.sum())
            elif mode == "no_sell_gap":
                plan = plan_no_sell_dca(inflow, dict(zip(assets, holdings.tolist())), ANCHOR_WEIGHTS, min_trade=100.0, fee_scale=fee_scale)
                alloc = np.array([plan["allocations"][a] for a in assets], dtype=np.float64)
                fees = alloc * buy_fee
                holdings += alloc - fees
                tot_buy_comm += float(fees.sum())
            elif mode == "erp_tilt_no_sell":
                tilt = float(eq_tilt_arr[t])
                w_dyn = {
                    "stock": 0.45 + tilt,
                    "gold": 0.20,
                    "us": 0.15,
                    "bond": 0.20 - tilt,
                }
                plan = plan_no_sell_dca(inflow, dict(zip(assets, holdings.tolist())), w_dyn, min_trade=100.0, fee_scale=fee_scale)
                alloc = np.array([plan["allocations"][a] for a in assets], dtype=np.float64)
                fees = alloc * buy_fee
                holdings += alloc - fees
                tot_buy_comm += float(fees.sum())
            elif mode == "sell_rebal_control":
                _exec_sell_rebal(inflow, anchor_arr)
            elif mode == "no_sell_gap_plus_band":
                plan = plan_no_sell_dca(inflow, dict(zip(assets, holdings.tolist())), ANCHOR_WEIGHTS, min_trade=100.0, fee_scale=fee_scale)
                alloc = np.array([plan["allocations"][a] for a in assets], dtype=np.float64)
                fees = alloc * buy_fee
                holdings += alloc - fees
                tot_buy_comm += float(fees.sum())
                # 若仅靠新钱补缺口后单类偏离仍 >= 5%，触发兜底卖出调回目标权重
                v_tmp = float(holdings.sum())
                if v_tmp > 0.0 and float(np.max(np.abs(holdings / v_tmp - anchor_arr))) >= 0.05:
                    _exec_sell_rebal(0.0, anchor_arr)
                    band_rebal_count += 1

            post_v = float(holdings.sum())
            denom = pre_v + inflow
            if denom > 0.0 and t > 0:
                twr_nav[t] *= post_v / denom

        v_now = float(holdings.sum())
        val_hist[t] = v_now
        cost_hist[t] = tot_invested
        if v_now > 0.0:
            w_now = holdings / v_now
            l1_drifts[t] = 0.5 * float(np.abs(w_now - anchor_arr).sum())
            max_drifts[t] = float(np.max(np.abs(w_now - anchor_arr)))

    end_val = float(holdings.sum())
    cashflows.append((dates[-1].date(), end_val))
    xirr = compute_xirr(cashflows)
    ds = [d.strftime("%Y-%m-%d") for d in dates]
    twr_m = multi_year.compute_interval_metrics(ds, twr_nav.tolist(), rf=RF_ANNUAL)
    wealth_dd = float(np.min(val_hist / np.maximum.accumulate(val_hist) - 1.0))
    cost_pnl_ratio = (val_hist - cost_hist) / np.maximum(cost_hist, 1.0)
    max_loss_vs_cost = float(np.min(cost_pnl_ratio))

    oos_mask = np.array([d >= pd.Timestamp("2021-01-01") for d in dates], dtype=bool)
    is_mask = ~oos_mask
    end_w = holdings / max(end_val, 1e-9)

    return {
        "xirr": _r(xirr, 6),
        "twr_cagr": twr_m["cagr"],
        "twr_sharpe": twr_m["sharpe"],
        "twr_max_dd": twr_m["max_dd"],
        "wealth_peak_dd": _r(wealth_dd, 6),
        "max_loss_vs_cost": _r(max_loss_vs_cost, 6),
        "ending_value": round(end_val, 2),
        "total_invested": round(tot_invested, 2),
        "net_profit": round(end_val - tot_invested, 2),
        "wealth_multiple": _r(end_val / tot_invested, 4),
        "contributions_count": len(cashflows) - 1,
        "total_fee_tax": round(tot_buy_comm + tot_sell_comm + tot_stamp, 2),
        "buy_commission": round(tot_buy_comm, 2),
        "sell_commission": round(tot_sell_comm, 2),
        "stamp_duty": round(tot_stamp, 2),
        "total_sell_amount": round(tot_sell_amt, 2),
        "band_rebal_triggers": band_rebal_count,
        "mean_l1_drift": _r(float(np.mean(l1_drifts)), 6),
        "mean_l1_drift_is_2015_2020": _r(float(np.mean(l1_drifts[is_mask])), 6),
        "mean_l1_drift_oos_2021_2026": _r(float(np.mean(l1_drifts[oos_mask])), 6),
        "mean_max_abs_drift": _r(float(np.mean(max_drifts)), 6),
        "ending_weights": {a: _r(float(end_w[i]), 4) for i, a in enumerate(assets)},
    }


def run_dca_experiments(dataset: dict) -> dict:
    """运行 11 年全量 3 资金路径 × 5 定投方式 × 1x/2x 费率 XIRR 仿真。"""
    dates = dataset["dates"]
    px_dca = pd.DataFrame({
        "stock": dataset["p0"],
        "gold": dataset["etf_df"]["518880"],
        "us": dataset["etf_df"]["513100"],
        "bond": dataset["etf_df"]["511010"],
    }, index=dates)
    rets_dca = px_dca.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    eq_tilt_arr = dataset["eq_tilt_pp"].to_numpy(dtype=np.float64)

    paths_spec = (
        ("init10w_m1w", "初始 10 万 + 每月定投 1 万", 100_000.0, 10_000.0),
        ("init50w_m2w", "初始 50 万 + 每月定投 2 万", 500_000.0, 20_000.0),
        ("init0_m1w", "初始 0 + 每月纯定投 1 万", 0.0, 10_000.0),
    )
    modes_spec = (
        ("fixed_ratio", "(a) 机械按目标权重等额买"),
        ("no_sell_gap", "(b) 目标缺口免卖出再平衡定投"),
        ("erp_tilt_no_sell", "(c) 缺口补齐 + ERP/回撤温和倾斜免卖出"),
        ("sell_rebal_control", "(对照) 传统先卖后买月度再平衡定投"),
        ("no_sell_gap_plus_band", "(扩展) 免卖出缺口定投 + ±5%偏离带兜底"),
    )

    results: dict[str, dict] = {}
    for pid, plabel, init_c, mon_c in paths_spec:
        by_mode: dict[str, dict] = {}
        for mid, mlabel in modes_spec:
            r1 = _simulate_dca_single(dates, rets_dca, eq_tilt_arr, init_c, mon_c, mid, fee_scale=1.0)
            r2 = _simulate_dca_single(dates, rets_dca, eq_tilt_arr, init_c, mon_c, mid, fee_scale=2.0)
            by_mode[mid] = {
                "label": mlabel,
                "fee_1x": r1,
                "fee_2x": r2,
                "xirr_2x_drag_bps": round((r2["xirr"] - r1["xirr"]) * 10000.0, 2),
            }
        # 计算各方案相对传统先卖后买对照省下的费税比例
        ctrl_fee_1x = by_mode["sell_rebal_control"]["fee_1x"]["total_fee_tax"]
        ctrl_fee_2x = by_mode["sell_rebal_control"]["fee_2x"]["total_fee_tax"]
        for mid in by_mode:
            f1 = by_mode[mid]["fee_1x"]["total_fee_tax"]
            f2 = by_mode[mid]["fee_2x"]["total_fee_tax"]
            by_mode[mid]["fee_saved_vs_sell_rebal_1x"] = round(ctrl_fee_1x - f1, 2)
            by_mode[mid]["fee_saved_pct_1x"] = _r((1.0 - f1 / ctrl_fee_1x) * 100.0, 2) if ctrl_fee_1x > 0 else 0.0
            by_mode[mid]["fee_saved_vs_sell_rebal_2x"] = round(ctrl_fee_2x - f2, 2)

        results[pid] = {
            "label": plabel,
            "init_cash": init_c,
            "monthly_cash": mon_c,
            "strategies": by_mode,
        }

    # 当日最新 PIT ERP 与温度诊断
    erp_last = float(dataset["erp_raw"].iloc[-1])
    erp_pct_last = float(dataset["erp_pct_pit"].iloc[-1])
    dd_last = float(dataset["dd252_pit"].iloc[-1])
    tilt_last = float(dataset["eq_tilt_pp"].iloc[-1])
    return {
        "window": f"{dates[0].strftime('%Y-%m-%d')}..{dates[-1].strftime('%Y-%m-%d')}",
        "trading_days": len(dates),
        "anchor_weights": ANCHOR_WEIGHTS,
        "fee_model_1x": {
            "stock_buy_commission": STOCK_BUY_FEE,
            "stock_sell_commission": STOCK_SELL_COMM,
            "stock_stamp_duty": STOCK_STAMP_DUTY,
            "etf_buy_commission": ETF_BUY_FEE,
            "etf_sell_commission": ETF_SELL_FEE,
            "etf_stamp_duty": 0.0,
        },
        "latest_erp_tilt_signal": {
            "as_of": dates[-1].strftime("%Y-%m-%d"),
            "hs300_pe_ttm": _r(float(dataset["hs300_pe"].iloc[-1]), 2),
            "cgb_10y_yield": _r(float(dataset["y10"].iloc[-1]), 6),
            "erp_value": _r(erp_last, 6),
            "erp_3y_pit_percentile": _r(erp_pct_last, 4),
            "five_core_dd252_pit": _r(dd_last, 6),
            "equity_tilt_pp": round(tilt_last * 100.0, 2),
            "tilted_target_weights": {
                "stock": _r(0.45 + tilt_last, 4),
                "gold": 0.20,
                "us": 0.15,
                "bond": _r(0.20 - tilt_last, 4),
            },
        },
        "paths": results,
    }


# ---------------------------------------------------------------------------
# 任务 2 & API 2：分数凯利（Ledoit-Wolf + Bayes-Stein + 非负/封顶约束）引擎
# ---------------------------------------------------------------------------

def solve_fractional_kelly_weights(
    ret_window: np.ndarray,
    rf_annual: float,
    fraction: float,
    max_weights: np.ndarray,
    prior_sr: float = 0.25,
) -> dict:
    """单截面分数凯利优化：保波动率 Ledoit-Wolf 收缩协方差 + Jorion Bayes-Stein 超额收益收缩 + SLSQP QP。"""
    T, N = ret_window.shape
    cov_d, corr_lw, lw_shrink = ledoit_wolf_corr_cov(ret_window)
    cov_ann = cov_d * 252.0
    vols = np.sqrt(np.maximum(np.diag(cov_ann), 1e-8))

    mu_raw = ret_window.mean(axis=0) * 252.0 - float(rf_annual)
    sr_win = np.clip(mu_raw / vols, -1.5, 1.5)
    mu_win = sr_win * vols
    mu_prior = float(prior_sr) * vols

    diff = mu_win - mu_prior
    inv_cov = np.linalg.pinv(cov_ann + 1e-7 * np.eye(N))
    quad = float(diff @ inv_cov @ diff)
    yrs_w = float(T) / 252.0
    phi_lo = 0.30 if prior_sr > 0.0 else 0.35
    phi = float(np.clip((N + 2.0) / ((N + 2.0) + max(yrs_w, 0.5) * max(quad, 1e-6)), phi_lo, 0.90))
    mu_shrunk = (1.0 - phi) * mu_win + phi * mu_prior

    # 无杠杆/单类上限约束下的分数凯利二次规划：max w^T mu - (1/(2*fraction)) w^T Sigma w
    inv_f = 1.0 / float(fraction)

    def obj(w: np.ndarray) -> float:
        return -(float(w @ mu_shrunk) - 0.5 * inv_f * float(w @ cov_ann @ w))

    def grad(w: np.ndarray) -> np.ndarray:
        return -(mu_shrunk - inv_f * (cov_ann @ w))

    w0 = np.minimum(np.full(N, 0.80 / N, dtype=np.float64), max_weights)
    if float(w0.sum()) > 1.0:
        w0 /= float(w0.sum())
    bounds = [(0.0, float(mw)) for mw in max_weights]
    cons = [{"type": "ineq", "fun": lambda w: 1.0 - float(np.sum(w)), "jac": lambda w: -np.ones(N)}]
    res = minimize(obj, w0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 300})
    w_opt = np.clip(res.x, 0.0, max_weights)
    w_sum = float(w_opt.sum())
    if w_sum > 1.0:
        w_opt /= w_sum
        w_sum = 1.0
    cash_w = max(0.0, 1.0 - w_sum)

    # 同时计算无约束经典凯利总杠杆（仅用于诊断对比，展示经典凯利为何在实盘极端失真）
    raw_kelly_unconstrained = inv_cov @ mu_raw
    shrunk_kelly_unconstrained = inv_cov @ mu_shrunk

    port_excess = float(w_opt @ mu_shrunk)
    port_vol = float(np.sqrt(max(float(w_opt @ cov_ann @ w_opt), 0.0)))
    return {
        "weights": w_opt,
        "cash_weight": cash_w,
        "lw_shrink": lw_shrink,
        "mu_shrink_phi": phi,
        "mu_raw": mu_raw,
        "mu_shrunk": mu_shrunk,
        "vols": vols,
        "corr_lw": corr_lw,
        "cov_ann": cov_ann,
        "port_expected_excess": port_excess,
        "port_expected_vol": port_vol,
        "unconstrained_raw_kelly_gross": float(np.sum(np.abs(raw_kelly_unconstrained))),
        "unconstrained_shrunk_kelly_gross": float(np.sum(np.abs(shrunk_kelly_unconstrained))),
    }


def _backtest_fractional_kelly(
    px_df: pd.DataFrame,
    cash_ret: pd.Series,
    rf_series: pd.Series,
    window: int,
    fraction: float,
    fee_scale: float = 1.0,
    prior_sr: float = 0.25,
) -> dict:
    cols = list(px_df.columns)
    n_assets = len(cols)
    rets = px_df.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    cr_np = cash_ret.reindex(px_df.index).fillna(0.0).to_numpy(dtype=np.float64)
    rf_np = rf_series.reindex(px_df.index).ffill().fillna(RF_ANNUAL).to_numpy(dtype=np.float64)
    idx = px_df.index
    ym = idx.to_period("M")
    mfirst = np.zeros(len(idx), dtype=bool)
    mfirst[1:] = ym[1:] != ym[:-1]

    buy_f = np.array([_fee_rates(str(ASSET_META[c]["asset_type"]), fee_scale)[0] for c in cols], dtype=np.float64)
    sell_f = np.array([_fee_rates(str(ASSET_META[c]["asset_type"]), fee_scale)[1] for c in cols], dtype=np.float64)
    max_w = np.array([float(ASSET_META[c]["max_weight"]) for c in cols], dtype=np.float64)

    nav = np.ones(len(idx), dtype=np.float64)
    # 预热期使用等权保守起步（无未来信息）
    cur_w = np.minimum(np.full(n_assets, 0.80 / n_assets, dtype=np.float64), max_w)
    cur_cash = max(0.0, 1.0 - float(cur_w.sum()))

    tot_turn = 0.0
    tot_fee_drag = 0.0
    w_hist: list[np.ndarray] = []
    cash_hist: list[float] = []
    lw_hist: list[float] = []
    phi_hist: list[float] = []
    raw_k_gross_hist: list[float] = []

    for t in range(1, len(idx)):
        fee_drag = 0.0
        if mfirst[t] and t >= window:
            sol = solve_fractional_kelly_weights(
                rets[t - window : t], float(rf_np[t]), fraction, max_w, prior_sr=prior_sr
            )
            w_tgt = sol["weights"]
            diff = w_tgt - cur_w
            buys = np.maximum(diff, 0.0)
            sells = np.maximum(-diff, 0.0)
            fee_drag = float(np.sum(buys * buy_f + sells * sell_f))
            tot_fee_drag += fee_drag
            tot_turn += 0.5 * (float(np.sum(np.abs(diff))) + abs(sol["cash_weight"] - cur_cash))
            cur_w = w_tgt.copy()
            cur_cash = sol["cash_weight"]
            w_hist.append(cur_w.copy())
            cash_hist.append(cur_cash)
            lw_hist.append(sol["lw_shrink"])
            phi_hist.append(sol["mu_shrink_phi"])
            raw_k_gross_hist.append(sol["unconstrained_raw_kelly_gross"])

        port_r = float(cur_w @ rets[t]) + cur_cash * cr_np[t]
        nav[t] = nav[t - 1] * (1.0 - fee_drag) * (1.0 + port_r)
        g_vec = cur_w * (1.0 + rets[t])
        g_cash = cur_cash * (1.0 + cr_np[t])
        tot_g = float(g_vec.sum()) + g_cash
        cur_w = g_vec / tot_g
        cur_cash = g_cash / tot_g

    ds = [d.strftime("%Y-%m-%d") for d in idx]
    nav_list = nav.tolist()
    m_full = multi_year.compute_interval_metrics(ds, nav_list, rf=RF_ANNUAL)
    pw_idx = min(window, len(idx) - 2)
    m_pw = multi_year.compute_interval_metrics(ds, nav_list, start_idx=pw_idx, rf=RF_ANNUAL)
    is_end_i = next((i for i, d in enumerate(ds) if d > "2020-12-31"), len(ds)) - 1
    oos_i = next((i for i, d in enumerate(ds) if d >= "2021-01-01"), 0)
    m_is = multi_year.compute_interval_metrics(ds, nav_list, start_idx=0, end_idx=is_end_i, rf=RF_ANNUAL) if is_end_i >= 20 else None
    m_oos = multi_year.compute_interval_metrics(ds, nav_list, start_idx=oos_i, end_idx=len(ds) - 1, rf=RF_ANNUAL)

    yrs_span = (idx[-1] - idx[0]).days / 365.25
    avg_w = np.mean(w_hist, axis=0) if w_hist else cur_w
    return {
        "metrics_full": m_full,
        "metrics_post_warmup": m_pw,
        "metrics_is": m_is,
        "metrics_oos": m_oos,
        "ann_turnover": _r(tot_turn / yrs_span, 4),
        "rebalance_count": len(w_hist),
        "avg_cash_weight": _r(float(np.mean(cash_hist)), 4) if cash_hist else 0.0,
        "avg_weights": {c: _r(float(avg_w[i]), 4) for i, c in enumerate(cols)},
        "avg_lw_shrinkage": _r(float(np.mean(lw_hist)), 4) if lw_hist else None,
        "avg_mu_shrink_phi": _r(float(np.mean(phi_hist)), 4) if phi_hist else None,
        "median_raw_kelly_gross_leverage": _r(float(np.median(raw_k_gross_hist)), 2) if raw_k_gross_hist else None,
    }


def run_kelly_experiments(dataset: dict) -> dict:
    """运行分数凯利（252D / 504D × 0.25x / 0.50x × 1x/2x 费率）及与基线跨资产策略对比。"""
    dates = dataset["dates"]
    cash_ret = dataset["etf_df"]["511880"].pct_change().fillna(0.0)
    y1_pit = dataset["y1"].reindex(dates).ffill().shift(1).fillna(RF_ANNUAL)

    pool_a_1x = pd.DataFrame({
        "stock": dataset["p0"],
        "gold": dataset["etf_df"]["518880"],
        "us": dataset["etf_df"]["513100"],
        "bond": dataset["etf_df"]["511010"],
        "comm_trend": dataset["comm_nav_1x"],
    }, index=dates)
    pool_a_2x = pool_a_1x.copy()
    pool_a_2x["comm_trend"] = dataset["comm_nav_2x"]

    pool_b_1x = pool_a_1x.copy()
    pool_b_1x["nn4"] = dataset["nn4"]
    pool_b_1x = pool_b_1x.loc["2018-01-02":].dropna()
    pool_b_2x = pool_a_2x.copy()
    pool_b_2x["nn4"] = dataset["nn4"]
    pool_b_2x = pool_b_2x.loc["2018-01-02":].dropna()

    # 单腿 11 年基线指标（透明展示底层 5 腿 + nn4 9 年独立表现）
    ds_all = [d.strftime("%Y-%m-%d") for d in dates]
    leg_metrics = {}
    for col in pool_a_1x.columns:
        leg_metrics[col] = {
            "label": ASSET_META[col]["label"],
            "code": ASSET_META[col]["code"],
            "metrics_11y": multi_year.compute_interval_metrics(ds_all, pool_a_1x[col].tolist(), rf=RF_ANNUAL),
        }
    ds_9y = [d.strftime("%Y-%m-%d") for d in pool_b_1x.index]
    leg_metrics["nn4"] = {
        "label": ASSET_META["nn4"]["label"],
        "code": ASSET_META["nn4"]["code"],
        "metrics_9y": multi_year.compute_interval_metrics(ds_9y, pool_b_1x["nn4"].tolist(), rf=RF_ANNUAL),
    }

    # Pool A (11Y 5 资产)：主模型 prior_sr=0.25 + 零先验敏感性 prior_sr=0.0
    pool_a_res: dict[str, dict] = {}
    pool_a_zero_prior: dict[str, dict] = {}
    for win in (252, 504):
        for frac in (0.25, 0.50):
            key = f"w{win}_f{int(frac * 100):02d}"
            r1 = _backtest_fractional_kelly(pool_a_1x, cash_ret, y1_pit, win, frac, fee_scale=1.0, prior_sr=0.25)
            r2 = _backtest_fractional_kelly(pool_a_2x, cash_ret, y1_pit, win, frac, fee_scale=2.0, prior_sr=0.25)
            pool_a_res[key] = {
                "window": win,
                "fraction": frac,
                "fee_1x": r1,
                "fee_2x_cagr": r2["metrics_full"]["cagr"],
                "fee_2x_sharpe": r2["metrics_full"]["sharpe"],
                "fee_2x_max_dd": r2["metrics_full"]["max_dd"],
                "fee_2x_drag_bps": round((r2["metrics_full"]["cagr"] - r1["metrics_full"]["cagr"]) * 10000.0, 2),
            }
            rz1 = _backtest_fractional_kelly(pool_a_1x, cash_ret, y1_pit, win, frac, fee_scale=1.0, prior_sr=0.0)
            pool_a_zero_prior[key] = {
                "window": win,
                "fraction": frac,
                "cagr": rz1["metrics_full"]["cagr"],
                "sharpe": rz1["metrics_full"]["sharpe"],
                "max_dd": rz1["metrics_full"]["max_dd"],
                "oos_cagr": rz1["metrics_oos"]["cagr"],
                "oos_sharpe": rz1["metrics_oos"]["sharpe"],
                "ann_turnover": rz1["ann_turnover"],
                "avg_cash_weight": rz1["avg_cash_weight"],
            }

    # Pool B (9Y 2018-2026 加入双核小神经 nn4)
    pool_b_res: dict[str, dict] = {}
    for win in (252, 504):
        for frac in (0.25, 0.50):
            key = f"w{win}_f{int(frac * 100):02d}"
            r1 = _backtest_fractional_kelly(pool_b_1x, cash_ret, y1_pit, win, frac, fee_scale=1.0, prior_sr=0.25)
            r2 = _backtest_fractional_kelly(pool_b_2x, cash_ret, y1_pit, win, frac, fee_scale=2.0, prior_sr=0.25)
            pool_b_res[key] = {
                "window": win,
                "fraction": frac,
                "fee_1x": r1,
                "fee_2x_cagr": r2["metrics_full"]["cagr"],
                "fee_2x_sharpe": r2["metrics_full"]["sharpe"],
                "fee_2x_max_dd": r2["metrics_full"]["max_dd"],
                "fee_2x_drag_bps": round((r2["metrics_full"]["cagr"] - r1["metrics_full"]["cagr"]) * 10000.0, 2),
            }

    # 现有核心跨资产基准（直接取自最新 multi_year_curves.json，保证同口径同基线）
    st_map = dataset["strategies_map"]
    benchmarks_11y = {}
    for sid in ("core_band_rebal", "hrp_graph_12y", "core_defensive_rp", "core_balanced"):
        st = st_map[sid]
        benchmarks_11y[sid] = {
            "name": st["name"],
            "metrics_full": st["metrics_full"],
            "metrics_is": st["metrics_is"],
            "metrics_oos": st["metrics_oos"],
        }
    # 9 年区间（2018-01-02..2026-11-26）同窗对比基准
    idx_2018 = next(i for i, d in enumerate(ds_all) if d >= "2018-01-02")
    benchmarks_9y = {}
    for sid in ("dual_core_nn_balanced", "core_band_rebal", "hrp_graph_12y", "core_defensive_rp"):
        st = st_map[sid]
        benchmarks_9y[sid] = {
            "name": st["name"],
            "metrics_9y": multi_year.compute_interval_metrics(ds_all, st["nav"], start_idx=idx_2018, rf=RF_ANNUAL),
            "metrics_oos": st["metrics_oos"],
        }

    return {
        "leg_metrics": leg_metrics,
        "pool_a_11y": {
            "window_range": f"{dates[0].strftime('%Y-%m-%d')}..{dates[-1].strftime('%Y-%m-%d')}",
            "assets": list(pool_a_1x.columns),
            "results": pool_a_res,
            "zero_prior_sensitivity": pool_a_zero_prior,
            "benchmarks_11y": benchmarks_11y,
        },
        "pool_b_9y_with_nn4": {
            "window_range": f"{pool_b_1x.index[0].strftime('%Y-%m-%d')}..{pool_b_1x.index[-1].strftime('%Y-%m-%d')}",
            "assets": list(pool_b_1x.columns),
            "results": pool_b_res,
            "benchmarks_9y": benchmarks_9y,
        },
    }


# ---------------------------------------------------------------------------
# API 2：直接接入 /allocation 的当日分数凯利建议风险预算与协方差相关性诊断
# ---------------------------------------------------------------------------

def compute_fractional_kelly_budget(
    as_of_day: date | str | pd.Timestamp | None = None,
    fraction: float = 0.25,
    window: int = 504,
    include_nn4: bool = False,
    prior_sr: float = 0.25,
    _dataset: dict | None = None,
) -> dict:
    """计算指定日期最新 0.25x / 0.50x 分数凯利建议风险预算与 Ledoit-Wolf 协方差相关性诊断。"""
    ds = _dataset if _dataset is not None else _load_core_dataset(as_of_day=as_of_day)
    dates = ds["dates"]
    cols_dict: dict[str, pd.Series] = {
        "stock": ds["p0"],
        "gold": ds["etf_df"]["518880"],
        "us": ds["etf_df"]["513100"],
        "bond": ds["etf_df"]["511010"],
        "comm_trend": ds["comm_nav_1x"],
    }
    if include_nn4:
        cols_dict["nn4"] = ds["nn4"]
    px = pd.DataFrame(cols_dict, index=dates).dropna()
    rets_df = px.pct_change().dropna()
    use_win = min(int(window), len(rets_df))
    ret_mat = rets_df.tail(use_win).to_numpy(dtype=np.float64)
    cols = list(px.columns)
    max_w = np.array([float(ASSET_META[c]["max_weight"]) for c in cols], dtype=np.float64)
    rf_now = float(ds["y1"].reindex(dates).ffill().iloc[-1])

    sol_req = solve_fractional_kelly_weights(ret_mat, rf_now, float(fraction), max_w, prior_sr=prior_sr)
    sol_25 = sol_req if abs(float(fraction) - 0.25) < 1e-9 else solve_fractional_kelly_weights(ret_mat, rf_now, 0.25, max_w, prior_sr=prior_sr)
    sol_50 = sol_req if abs(float(fraction) - 0.50) < 1e-9 else solve_fractional_kelly_weights(ret_mat, rf_now, 0.50, max_w, prior_sr=prior_sr)

    corr_lw = sol_req["corr_lw"]
    eigvals = np.linalg.eigvalsh(corr_lw)
    eigvals_desc = np.sort(eigvals)[::-1]
    absorption_top2 = float((eigvals_desc[0] + eigvals_desc[1]) / max(float(eigvals_desc.sum()), 1e-12))

    # 提取最高/最低相关性资产对用于直观诊断
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append({
                "pair": f"{ASSET_META[cols[i]]['label']} vs {ASSET_META[cols[j]]['label']}",
                "assets": [cols[i], cols[j]],
                "corr": _r(float(corr_lw[i, j]), 4),
            })
    pairs.sort(key=lambda item: float(item["corr"]))

    def _pack_weights(sol: dict) -> dict[str, float]:
        out = {c: _r(float(sol["weights"][i]), 4) for i, c in enumerate(cols)}
        out["cash"] = _r(float(sol["cash_weight"]), 4)
        return out

    asset_diag = []
    for i, c in enumerate(cols):
        asset_diag.append({
            "asset": c,
            "label": ASSET_META[c]["label"],
            "code": ASSET_META[c]["code"],
            "max_weight": float(max_w[i]),
            "ann_vol": _r(float(sol_req["vols"][i]), 4),
            "trailing_excess_return": _r(float(sol_req["mu_raw"][i]), 4),
            "shrunk_excess_return": _r(float(sol_req["mu_shrunk"][i]), 4),
            "weight_requested": _r(float(sol_req["weights"][i]), 4),
            "weight_quarter_kelly": _r(float(sol_25["weights"][i]), 4),
            "weight_half_kelly": _r(float(sol_50["weights"][i]), 4),
        })

    return {
        "as_of_day": dates[-1].strftime("%Y-%m-%d"),
        "window_days": use_win,
        "include_nn4": bool(include_nn4),
        "requested_fraction": float(fraction),
        "rf_cgb_1y": _r(rf_now, 6),
        "prior_sharpe": float(prior_sr),
        "suggested_weights": _pack_weights(sol_req),
        "quarter_kelly_025": {
            "weights": _pack_weights(sol_25),
            "expected_excess_return": _r(sol_25["port_expected_excess"], 4),
            "expected_ann_vol": _r(sol_25["port_expected_vol"], 4),
        },
        "half_kelly_050": {
            "weights": _pack_weights(sol_50),
            "expected_excess_return": _r(sol_50["port_expected_excess"], 4),
            "expected_ann_vol": _r(sol_50["port_expected_vol"], 4),
        },
        "covariance_diagnostics": {
            "ledoit_wolf_shrinkage": _r(sol_req["lw_shrink"], 4),
            "bayes_stein_mu_shrinkage": _r(sol_req["mu_shrink_phi"], 4),
            "unconstrained_raw_kelly_gross_leverage": _r(sol_req["unconstrained_raw_kelly_gross"], 2),
            "unconstrained_shrunk_kelly_gross_leverage": _r(sol_req["unconstrained_shrunk_kelly_gross"], 2),
            "top2_eigenvalue_absorption": _r(absorption_top2, 4),
            "eigenvalues": [_r(float(v), 4) for v in eigvals_desc],
            "correlation_matrix": {
                cols[i]: {cols[j]: _r(float(corr_lw[i, j]), 4) for j in range(len(cols))}
                for i in range(len(cols))
            },
            "most_diversifying_pairs": pairs[:3],
            "most_correlated_pairs": pairs[-3:][::-1],
        },
        "assets": asset_diag,
    }


# ---------------------------------------------------------------------------
# 全量实证运行与 JSON 落盘入口
# ---------------------------------------------------------------------------

def build_phase1_a3_report(save: bool = True) -> dict:
    """执行 A3 全部实证（11 年定投 XIRR + 分数凯利风险预算 + 当日实操快照），落盘 JSON。"""
    ds = _load_core_dataset(as_of_day=None)
    dca_res = run_dca_experiments(ds)
    kelly_res = run_kelly_experiments(ds)

    live_kelly_504_core = compute_fractional_kelly_budget(as_of_day=None, fraction=0.25, window=504, include_nn4=False, _dataset=ds)
    live_kelly_252_core = compute_fractional_kelly_budget(as_of_day=None, fraction=0.25, window=252, include_nn4=False, _dataset=ds)
    live_kelly_504_nn4 = compute_fractional_kelly_budget(as_of_day=None, fraction=0.25, window=504, include_nn4=True, _dataset=ds)

    # 示范两条可直接供 /allocation 验收的真实增量免卖出分流样例
    sample_dca_plan_balanced = plan_no_sell_dca(
        new_cash=10_000.0,
        current_holdings={"stock": 40_000.0, "gold": 26_000.0, "us": 19_000.0, "bond": 15_000.0},
        target_weights=ANCHOR_WEIGHTS,
        min_trade=100.0,
    )
    sample_dca_plan_erp_tilted = plan_no_sell_dca(
        new_cash=20_000.0,
        current_holdings={"stock": 210_000.0, "gold": 115_000.0, "us": 95_000.0, "bond": 80_000.0},
        target_weights=dca_res["latest_erp_tilt_signal"]["tilted_target_weights"],
        min_trade=100.0,
    )

    payload = {
        "meta": {
            "task_id": "KELLY-1",
            "module": "phase1_a3_dca_kelly",
            "generated_at_bj": datetime.now(BJ).isoformat(timespec="seconds"),
            "source_generation_id": ds["meta"]["generation_id"],
            "data_cutoff": ds["meta"]["data_cutoff"],
            "start_date": ds["dates"][0].strftime("%Y-%m-%d"),
            "end_date": ds["dates"][-1].strftime("%Y-%m-%d"),
            "trading_days": len(ds["dates"]),
            "rf_annual": RF_ANNUAL,
        },
        "dca_xirr_study": dca_res,
        "fractional_kelly_study": kelly_res,
        "live_api_snapshots": {
            "kelly_504d_core5": live_kelly_504_core,
            "kelly_252d_core5": live_kelly_252_core,
            "kelly_504d_with_nn4": live_kelly_504_nn4,
            "sample_no_sell_dca_10w_drift": sample_dca_plan_balanced,
            "sample_no_sell_dca_50w_erp_tilted": sample_dca_plan_erp_tilted,
        },
    }

    if save:
        MODEL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = MODEL_JSON_PATH.with_name(f".{MODEL_JSON_PATH.name}.{os.getpid()}.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, MODEL_JSON_PATH)
    return payload


if __name__ == "__main__":
    report = build_phase1_a3_report(save=True)
    print(f"Saved {MODEL_JSON_PATH} ({MODEL_JSON_PATH.stat().st_size / 1024:.1f} KB)")
    print("Meta:", json.dumps(report["meta"], ensure_ascii=False))
