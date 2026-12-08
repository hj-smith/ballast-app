"""估值重力驱动的逆周期动态配置（股债性价比 ERP 锚 · 任务卡 ERP-1）。

核心功能：
1. 严格 PIT 零前视构建 2015–最新交易日全市场股债性价比 ERP 面板：
   - 复用 `multi_year.py` 干净股本与 PIT 财报自算全市场市值加权 / 非金融市值加权 / 中位数 / 截尾等权 E/P，
     并与 `std/index_daily`（沪深300 / 中证500 / 中证1000 / 上证50）的 `1/PE_TTM` 逐日核对；
   - 结合 `std/treasury_yield` 计算 `ERP = E/P - 10Y_Treasury` 与 `10Y - 2Y` 国债期限利差；
   - 严格按当日可见的过去滚动 5 年（1260 交易日，满 252 日起步扩张窗口）计算 ERP 分位与 Z-Score，绝不使用全样本历史分位。
2. 在 `multi_year.py` 干净 11 年回测口径（2015-07-01 起、次日开盘价成交、统一 rf=2.0%、1x/2x 费率压力测试）下，
   完整实证 A2-1（权益 25%–65% 连续映射）、A2-2（核卫主锚 45% 叠加 35%–55% 温和 ERP 倾斜）以及 9 年双核对照（2018–2026）。
3. 提供可直接接入 `/allocation` 与 `/rebalance` 的实时函数：
   - `compute_live_erp_state(as_of_day=None)`
   - `compute_erp_gravity_weights(as_of_day=None, mode="a2_2", non_eq_mode="bond_absorb", capital=None)`
"""
from __future__ import annotations

import json
import math
import os
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from invest.modules.backtest import multi_year as my
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = my.RF_ANNUAL  # 0.02

MODEL_DATA_DIR = DATA_ROOT / "模型"
ERP_MODEL_JSON_PATH = MODEL_DATA_DIR / "phase1_a2_erp_allocation.json"

ROLLING_WINDOW_DAYS = 1260  # 5 年交易日滚动窗口
MIN_PERIODS_DAYS = 252      # 满 1 年（252 交易日）起步扩张窗口
MIN_VALID_STOCKS = 2000     # 全市场自算 TTM E/P 生效门槛（2016-04-28 起满 2000 只）

# 标准 5% 偏离带与核心费率口径（与 multi_year._simulate_core_band_rebal 对齐）
DEFAULT_BAND = 0.05
BASE_ETF_COST = 0.0005      # 1x 跨资产再平衡双边基线 5 bps（与 multi_year 一致）
STRESS_2X_ETF_COST = 0.0010 # 2x 双倍费率压力测试 10 bps
REAL_STOCK_COST_1X = 0.0020 # 实盘股票端双边均值摩擦（佣金+印花税+冲击约 20 bps）
REAL_STOCK_COST_2X = 0.0040 # 实盘股票端双倍压力摩擦（40 bps）

_JSON_CACHE: dict[str, object] = {"mtime": None, "payload": None}


def _clean_float(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _as_date_str(as_of_day: date | datetime | str | None) -> str | None:
    if as_of_day is None:
        return None
    if isinstance(as_of_day, datetime):
        return as_of_day.date().isoformat()
    if isinstance(as_of_day, date):
        return as_of_day.isoformat()
    return pd.Timestamp(as_of_day).date().isoformat()


def _load_treasury_panel(days: pd.DatetimeIndex) -> pd.DataFrame:
    """从 std/treasury_yield 读取 10Y/5Y/3Y/2Y/1Y 国债收益率并计算 10Y-2Y 与 10Y-1Y 期限利差。"""
    files = sorted(str(p) for p in (STD_ROOT / "treasury_yield").glob("year=*/*.parquet"))
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT trading_date,
                      max(CASE WHEN curve = '中债国债收益率曲线' AND tenor = '10Y' THEN value END) AS y10,
                      max(CASE WHEN curve = '中国国债收益率' AND tenor = '2Y' THEN value END) AS y2_cn,
                      max(CASE WHEN curve = '中债国债收益率曲线' AND tenor = '1Y' THEN value END) AS y1,
                      max(CASE WHEN curve = '中债国债收益率曲线' AND tenor = '3Y' THEN value END) AS y3,
                      max(CASE WHEN curve = '中债国债收益率曲线' AND tenor = '5Y' THEN value END) AS y5
               FROM read_parquet(?, union_by_name=true)
               GROUP BY trading_date
               ORDER BY trading_date""",
            [files],
        ).df()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    # 先在全历史上前向填充再取所需交易日：当天收益率晚间才发布时沿用上一日（增量刷新只传新交易日，不能只在 days 内填）
    full = df.set_index("trading_date")
    full = full[~full.index.duplicated(keep="last")]
    filled = full.reindex(full.index.union(days)).ffill()
    last_y2_dt = full["y2_cn"].last_valid_index()
    ty = filled.reindex(days)
    y2_interp = 0.5 * (ty["y1"] + ty["y3"])
    if last_y2_dt is not None:
        ty["y2"] = np.where(days <= last_y2_dt, ty["y2_cn"], y2_interp)
        ty["y2_source"] = np.where(days <= last_y2_dt, "chinabond_cn_2y", "chinabond_1y3y_interp")
    else:
        ty["y2"] = y2_interp
        ty["y2_source"] = "chinabond_1y3y_interp"
    ty["term_spread_10y_2y"] = ty["y10"] - ty["y2"]
    ty["term_spread_10y_1y"] = ty["y10"] - ty["y1"]
    return ty


def _load_index_ep_panel(days: pd.DatetimeIndex) -> pd.DataFrame:
    """从 std/index_daily 读取四大宽基指数（000300/000905/000852/000016）的 pe_ttm 并计算 1/pe_ttm。"""
    files = my._parquets("index_daily", "2015")
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT trading_date, code, pe_ttm
               FROM read_parquet(?, union_by_name=true)
               WHERE code IN ('000300', '000905', '000852', '000016')
                 AND pe_ttm IS NOT NULL AND pe_ttm > 0""",
            [files],
        ).df()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    piv = df.pivot_table(index="trading_date", columns="code", values="pe_ttm", aggfunc="last").reindex(days).ffill()
    return pd.DataFrame({
        "hs300_ep": 1.0 / piv["000300"],
        "zz500_ep": 1.0 / piv["000905"],
        "zz1000_ep": 1.0 / piv["000852"],
        "sz50_ep": 1.0 / piv["000016"],
        "hs300_pe": piv["000300"],
    }, index=days)


def _rolling_pit_stats(
    series: pd.Series,
    window: int = ROLLING_WINDOW_DAYS,
    min_periods: int = MIN_PERIODS_DAYS,
) -> pd.DataFrame:
    """严格 PIT 滚动窗口统计（仅使用 [t-window+1, t] 可见样本，满 min_periods 起步，绝无前视）。"""
    arr = series.to_numpy(dtype=np.float64)
    n = len(arr)
    pct = np.full(n, np.nan, dtype=np.float64)
    mean = np.full(n, np.nan, dtype=np.float64)
    std = np.full(n, np.nan, dtype=np.float64)
    zscore = np.full(n, np.nan, dtype=np.float64)
    win_n = np.zeros(n, dtype=np.int32)

    for t in range(n):
        val = arr[t]
        if not np.isfinite(val):
            continue
        lo = max(0, t - window + 1)
        win = arr[lo : t + 1]
        win = win[np.isfinite(win)]
        cnt = len(win)
        win_n[t] = cnt
        if cnt >= min_periods:
            less = float(np.sum(win < val))
            eq = float(np.sum(win == val))
            pct[t] = (less + 0.5 * eq) / cnt
            m = float(np.mean(win))
            sd = float(np.std(win, ddof=1)) if cnt > 1 else 0.0
            mean[t] = m
            std[t] = sd
            zscore[t] = (val - m) / sd if sd > 1e-8 else 0.0

    return pd.DataFrame(
        {"pct": pct, "mean": mean, "std": std, "zscore": zscore, "window_n": win_n},
        index=series.index,
    )


def build_pit_erp_panel(
    start: str = "2015-01-01",
    end: str | None = None,
    stock_panel: dict | None = None,
    fin_panel: dict | None = None,
) -> pd.DataFrame:
    """构建 2015–最新交易日严格 PIT 全市场股债性价比（ERP）与国债期限利差日频面板。"""
    end_day = end or my._latest_market_date()
    if stock_panel is None:
        stock_panel = my._build_clean_stock_panel(start, end_day)
    if fin_panel is None:
        fin_panel = my._build_clean_financial_panels(
            stock_panel["days"],
            stock_panel["ids"],
            stock_panel["close"],
            stock_panel["industries"],
            codes=stock_panel["codes"],
            actions=stock_panel["actions"],
        )

    days: pd.DatetimeIndex = stock_panel["days"]
    elig = stock_panel["eligible"] & (stock_panel["age"] >= 60)
    ep = fin_panel["ep"]
    ni = fin_panel["ni_ttm_raw"]
    mc = fin_panel["mktcap"]
    is_fin = fin_panel["is_financial"][None, :]

    valid = elig & np.isfinite(ep) & np.isfinite(mc) & (mc > 0) & np.isfinite(ni)
    cnt_v = valid.sum(axis=1)

    mc_sum = np.where(valid, mc, 0.0).sum(axis=1)
    ni_sum = np.where(valid, ni, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mcap_ep = np.where(mc_sum > 0, ni_sum / mc_sum, np.nan)

    valid_nf = valid & (~is_fin)
    mc_nf_sum = np.where(valid_nf, mc, 0.0).sum(axis=1)
    ni_nf_sum = np.where(valid_nf, ni, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mcap_ep_nonfin = np.where(mc_nf_sum > 0, ni_nf_sum / mc_nf_sum, np.nan)

    ep_masked = np.where(valid, ep, np.nan)
    n_days = len(days)
    med_ep = np.full(n_days, np.nan, dtype=np.float64)
    med_ep_pos = np.full(n_days, np.nan, dtype=np.float64)
    ew_ep = np.full(n_days, np.nan, dtype=np.float64)
    for t in range(n_days):
        if cnt_v[t] == 0:
            continue
        row = ep_masked[t, valid[t]]
        med_ep[t] = float(np.median(row))
        pos_row = row[row > 0]
        if len(pos_row):
            med_ep_pos[t] = float(np.median(pos_row))
        q01, q99 = np.percentile(row, [1.0, 99.0])
        ew_ep[t] = float(np.mean(np.clip(row, q01, q99)))

    ty = _load_treasury_panel(days)
    idx_ep = _load_index_ep_panel(days)

    full_mkt_ready = cnt_v >= MIN_VALID_STOCKS
    mcap_ep_clean = np.where(full_mkt_ready, mcap_ep, np.nan)
    mcap_ep_nf_clean = np.where(full_mkt_ready, mcap_ep_nonfin, np.nan)
    med_ep_clean = np.where(full_mkt_ready, med_ep, np.nan)
    ew_ep_clean = np.where(full_mkt_ready, ew_ep, np.nan)

    df = pd.DataFrame({
        "valid_stock_count": cnt_v,
        "mcap_ep": mcap_ep_clean,
        "mcap_ep_nonfin": mcap_ep_nf_clean,
        "median_ep": med_ep_clean,
        "median_ep_pos": np.where(full_mkt_ready, med_ep_pos, np.nan),
        "ew_ep": ew_ep_clean,
        "hs300_ep": idx_ep["hs300_ep"].to_numpy(),
        "zz500_ep": idx_ep["zz500_ep"].to_numpy(),
        "zz1000_ep": idx_ep["zz1000_ep"].to_numpy(),
        "sz50_ep": idx_ep["sz50_ep"].to_numpy(),
        "hs300_pe": idx_ep["hs300_pe"].to_numpy(),
        "y10": ty["y10"].to_numpy(),
        "y2": ty["y2"].to_numpy(),
        "y1": ty["y1"].to_numpy(),
        "y3": ty["y3"].to_numpy(),
        "y5": ty["y5"].to_numpy(),
        "y2_source": ty["y2_source"].to_numpy(),
        "term_spread_10y_2y": ty["term_spread_10y_2y"].to_numpy(),
        "term_spread_10y_1y": ty["term_spread_10y_1y"].to_numpy(),
    }, index=days)

    # 核心 ERP 序列：E/P - 10Y_Treasury
    df["erp_mcap"] = df["mcap_ep"] - df["y10"]
    df["erp_mcap_nonfin"] = df["mcap_ep_nonfin"] - df["y10"]
    df["erp_median"] = df["median_ep"] - df["y10"]
    df["erp_ew"] = df["ew_ep"] - df["y10"]
    df["erp_hs300"] = df["hs300_ep"] - df["y10"]
    df["erp_zz500"] = df["zz500_ep"] - df["y10"]

    # 严格 PIT 滚动 5 年分位、均值、标准差与 Z-Score（满 252 日起步）
    st_mcap = _rolling_pit_stats(df["erp_mcap"], ROLLING_WINDOW_DAYS, MIN_PERIODS_DAYS)
    st_med = _rolling_pit_stats(df["erp_median"], ROLLING_WINDOW_DAYS, MIN_PERIODS_DAYS)
    st_hs300 = _rolling_pit_stats(df["erp_hs300"], ROLLING_WINDOW_DAYS, MIN_PERIODS_DAYS)
    st_spread = _rolling_pit_stats(df["term_spread_10y_2y"], ROLLING_WINDOW_DAYS, MIN_PERIODS_DAYS)

    df["erp_pct_5y"] = st_mcap["pct"]
    df["erp_mean_5y"] = st_mcap["mean"]
    df["erp_std_5y"] = st_mcap["std"]
    df["erp_zscore_5y"] = st_mcap["zscore"]
    df["erp_window_days"] = st_mcap["window_n"]
    df["erp_median_pct_5y"] = st_med["pct"]
    df["erp_hs300_pct_5y"] = st_hs300["pct"]
    df["erp_hs300_zscore_5y"] = st_hs300["zscore"]
    df["term_spread_pct_5y"] = st_spread["pct"]
    return df


def classify_erp_temperature(pct: float | None) -> dict[str, str]:
    """将滚动 5 年 ERP 分位映射为五档市场估值温度计。"""
    if pct is None or not math.isfinite(pct):
        return {
            "band": "样本积累期",
            "code": "warming",
            "tone": "ok",
            "advice": "ERP 历史滚动窗口尚不足 252 个交易日，按核卫主锚 45% 中性权益配置。",
        }
    if pct >= 0.80:
        return {
            "band": "极度便宜",
            "code": "very_cheap",
            "tone": "ok",
            "advice": "全市场股债性价比处于近 5 年前 20% 极高区间，权益长期胜率极高，逆周期上调股票核权重至上限并由国债仓位让渡。",
        }
    if pct >= 0.60:
        return {
            "band": "偏便宜",
            "code": "cheap",
            "tone": "ok",
            "advice": "股市相对国债具备明确估值优势，温和超配 A 股基本面核心、同步略降国债仓位，黄金与美股保持固定对冲锚。",
        }
    if pct >= 0.40:
        return {
            "band": "中性",
            "code": "neutral",
            "tone": "ok",
            "advice": "股债性价比位于近 5 年中枢附近，贴近 45/20/15/20 核卫主锚持有，仅在偏离超 ±5% 时触发再平衡。",
        }
    if pct >= 0.20:
        return {
            "band": "偏贵",
            "code": "expensive",
            "tone": "warn",
            "advice": "权益风险溢价回落至近 5 年偏低区间，温和下调股票核仓位、增配五年国债锁定安全垫。",
        }
    return {
        "band": "极度昂贵",
        "code": "very_expensive",
        "tone": "alert",
        "advice": "全市场股债性价比跌入近 5 年最低 20% 拥挤区，逆周期将权益核压低至下限并大幅增配国债防守。",
    }


def _map_equity_linear(pct: float | None, lo: float, hi: float, fallback: float = 0.45) -> float:
    if pct is None or not math.isfinite(pct):
        return fallback
    return float(lo + (hi - lo) * min(max(pct, 0.0), 1.0))


def _map_equity_deadband(
    pct: float | None,
    lo: float = 0.35,
    hi: float = 0.55,
    mid: float = 0.45,
    dz_lo: float = 0.30,
    dz_hi: float = 0.70,
) -> float:
    if pct is None or not math.isfinite(pct):
        return mid
    p = min(max(float(pct), 0.0), 1.0)
    if p < dz_lo:
        return float(mid - (mid - lo) * ((dz_lo - p) / dz_lo))
    if p > dz_hi:
        return float(mid + (hi - mid) * ((p - dz_hi) / (1.0 - dz_hi)))
    return mid


def _split_asset_weights(eq_w: float, non_eq_mode: str = "bond_absorb") -> tuple[float, float, float, float, float]:
    """根据权益目标权重计算 [stock, gold(518880), ndx(513100), spx(513500), bond(511010)] 五元权重。

    - `bond_absorb`（默认，第一性原理股债跷跷板）：锁定 20% 黄金与 15% 美股（纳指/标普各 7.5%），
      权益相对 45% 的增减由五年国债（511010）镜像吸收；极端高权益（>60%）时国债保底 5%，余量按 20:15 分配给黄金与美股。
    - `pro_rata`（全资产按目标比例缩放）：其余资金按 20:15:20（黄金:美股:国债）等比分配。
    """
    eq_w = float(min(max(eq_w, 0.0), 0.90))
    if non_eq_mode == "bond_absorb":
        b_w = max(0.05, 1.0 - eq_w - 0.35)
        rem = max(0.0, 1.0 - eq_w - b_w)
        g_w = rem * (20.0 / 35.0)
        us_w = rem * (15.0 / 35.0)
        return eq_w, g_w, us_w * 0.5, us_w * 0.5, b_w
    rem = 1.0 - eq_w
    g_w = rem * (20.0 / 55.0)
    us_w = rem * (15.0 / 55.0)
    b_w = rem * (20.0 / 55.0)
    return eq_w, g_w, us_w * 0.5, us_w * 0.5, b_w


def _simulate_erp_band_portfolio(
    eq_close: pd.Series,
    eq_open: pd.Series,
    etf_close: pd.DataFrame,
    etf_open: pd.DataFrame,
    target_eq: pd.Series,
    band: float = DEFAULT_BAND,
    etf_cost: float = BASE_ETF_COST,
    stock_cost: float = BASE_ETF_COST,
    non_eq_mode: str = "bond_absorb",
    cooldown_days: int = 0,
) -> tuple[pd.Series, dict]:
    """严格次日开盘价撮合的 ERP 动态偏离带回测引擎（与 multi_year._simulate_core_band_rebal 口径完全一致）。

    机制：
    - T-1 日收盘基于当日严格 PIT ERP 分位计算目标权重，若任一大类（A股/黄金/美股/国债）偏离 >= band 且满足冷却期，挂出次日调仓单；
    - T 日先按旧持仓结算隔夜收益（open[T] / close[T-1]），开盘执行再平衡并按资产各自双边费率扣费，再吃日内收益（close[T] / open[T]）。
    """
    idx = eq_close.index
    df = pd.DataFrame({
        "stock": eq_close,
        "gold": etf_close["518880"].reindex(idx).ffill(),
        "ndx": etf_close["513100"].reindex(idx).ffill(),
        "spx": etf_close["513500"].reindex(idx).ffill(),
        "bond": etf_close["511010"].reindex(idx).ffill(),
    }).dropna()

    df_op = pd.DataFrame({
        "stock": eq_open.reindex(df.index).fillna(df["stock"]),
        "gold": etf_open["518880"].reindex(df.index).fillna(df["gold"]),
        "ndx": etf_open["513100"].reindex(df.index).fillna(df["ndx"]),
        "spx": etf_open["513500"].reindex(df.index).fillna(df["spx"]),
        "bond": etf_open["511010"].reindex(df.index).fillna(df["bond"]),
    })

    eq_tgt_arr = target_eq.reindex(df.index).fillna(0.45).to_numpy(dtype=np.float64)
    cl_mat = df.to_numpy(dtype=np.float64)
    op_mat = df_op.to_numpy(dtype=np.float64)
    overnight_r = np.zeros_like(cl_mat)
    intraday_r = np.zeros_like(cl_mat)
    overnight_r[1:] = op_mat[1:] / np.maximum(cl_mat[:-1], 1e-12) - 1.0
    intraday_r[1:] = cl_mat[1:] / np.maximum(op_mat[1:], 1e-12) - 1.0

    cost_vec = np.array([stock_cost, etf_cost, etf_cost, etf_cost, etf_cost], dtype=np.float64)
    n = len(df)
    nav = np.ones(n, dtype=np.float64)
    init_tgt = np.array(_split_asset_weights(float(eq_tgt_arr[0]), non_eq_mode), dtype=np.float64)
    holdings = init_tgt.copy()
    pending_target: np.ndarray | None = None

    rebal_count = 0
    total_turnover = 0.0
    stock_turnover = 0.0
    last_rebal_t = -10_000
    eq_w_hist = np.zeros(n, dtype=np.float64)
    eq_w_hist[0] = init_tgt[0]

    for t in range(1, n):
        holdings = holdings * (1.0 + overnight_r[t])
        if pending_target is not None:
            tot_pre = float(holdings.sum())
            new_h = tot_pre * pending_target
            diff_abs = np.abs(new_h - holdings)
            turnover = float(diff_abs.sum()) / max(tot_pre, 1e-12)
            fee_frac = float(np.sum(diff_abs * cost_vec)) / max(tot_pre, 1e-12)
            holdings = (tot_pre * (1.0 - fee_frac)) * pending_target
            total_turnover += turnover
            stock_turnover += float(diff_abs[0]) / max(tot_pre, 1e-12)
            rebal_count += 1
            last_rebal_t = t
            pending_target = None

        holdings = holdings * (1.0 + intraday_r[t])
        tot = float(holdings.sum())
        nav[t] = tot
        w_now = holdings / max(tot, 1e-12)
        eq_w_hist[t] = w_now[0]

        if t - last_rebal_t >= cooldown_days:
            tgt = np.array(_split_asset_weights(float(eq_tgt_arr[t]), non_eq_mode), dtype=np.float64)
            group_dev = max(
                abs(w_now[0] - tgt[0]),
                abs(w_now[1] - tgt[1]),
                abs((w_now[2] + w_now[3]) - (tgt[2] + tgt[3])),
                abs(w_now[4] - tgt[4]),
            )
            if group_dev >= band - 1e-12:
                pending_target = tgt

    years_span = max((df.index[-1] - df.index[0]).days / 365.25, 1.0)
    stats = {
        "rebal_count": int(rebal_count),
        "ann_rebal_freq": _clean_float(rebal_count / years_span, 2),
        "ann_turnover_twoway": _clean_float(total_turnover / years_span, 4),
        "ann_turnover_oneway": _clean_float((total_turnover * 0.5) / years_span, 4),
        "ann_stock_turnover": _clean_float(stock_turnover / years_span, 4),
        "avg_eq_weight": _clean_float(float(eq_w_hist.mean()), 4),
        "min_eq_weight": _clean_float(float(eq_w_hist.min()), 4),
        "max_eq_weight": _clean_float(float(eq_w_hist.max()), 4),
    }
    return pd.Series(nav / nav[0], index=df.index), stats


def _sharpe_diff_test(nav_a: pd.Series, nav_b: pd.Series, rf: float = RF_ANNUAL) -> dict:
    """Jobson–Korkie–Memmel (2003) 渐近夏普差检验（双侧 p 值）。"""
    common = nav_a.index.intersection(nav_b.index)
    ra = nav_a.loc[common].pct_change().dropna().to_numpy(dtype=np.float64)
    rb = nav_b.loc[common].pct_change().dropna().to_numpy(dtype=np.float64)
    if len(ra) < 60:
        return {"z_stat": None, "p_value": None}
    rf_d = rf / 252.0
    ea, eb = ra - rf_d, rb - rf_d
    sa, sb = float(np.std(ea, ddof=1)), float(np.std(eb, ddof=1))
    if sa < 1e-12 or sb < 1e-12:
        return {"z_stat": None, "p_value": None}
    rho = float(np.corrcoef(ea, eb)[0, 1])
    sra, srb = float(np.mean(ea)) / sa, float(np.mean(eb)) / sb
    theta = (1.0 / len(ea)) * (2.0 * (1.0 - rho) + 0.5 * (sra**2 + srb**2 - 2.0 * sra * srb * rho**2))
    z = (sra - srb) / math.sqrt(max(theta, 1e-16))
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"z_stat": _clean_float(z, 3), "p_value": _clean_float(p, 4)}


def _compute_quintile_forward_test(
    erp_panel: pd.DataFrame,
    hs300_nav: pd.Series,
    five_nav: pd.Series,
    bond_nav: pd.Series,
) -> dict:
    """检验严格 PIT 滚动 5 年 ERP 分位五档对未来 1 年（252 交易日）收益的单调预测力。"""
    out = {}
    for key, col in (("mcap_pit", "erp_pct_5y"), ("hs300_pit", "erp_hs300_pct_5y")):
        df_f = pd.DataFrame({
            "pct": erp_panel[col],
            "hs300_1y": hs300_nav.shift(-252) / hs300_nav - 1.0,
            "five_1y": five_nav.shift(-252) / five_nav - 1.0,
            "bond_1y": bond_nav.shift(-252) / bond_nav - 1.0,
        }).dropna(subset=["pct", "hs300_1y", "five_1y", "bond_1y"])
        bins = [0.0, 0.20, 0.40, 0.60, 0.80, 1.01]
        labels = [
            ("极度昂贵(<20%)", "very_expensive"),
            ("偏贵(20%-40%)", "expensive"),
            ("中性(40%-60%)", "neutral"),
            ("偏便宜(60%-80%)", "cheap"),
            ("极度便宜(>=80%)", "very_cheap"),
        ]
        df_f["bucket"] = pd.cut(df_f["pct"], bins=bins, labels=[x[1] for x in labels], include_lowest=True)
        rows = []
        for lbl, code in labels:
            g = df_f[df_f["bucket"] == code]
            if g.empty:
                continue
            sb = g["five_1y"] - g["bond_1y"]
            rows.append({
                "band": lbl,
                "code": code,
                "days": int(len(g)),
                "hs300_fwd_1y_mean": _clean_float(float(g["hs300_1y"].mean()), 5),
                "hs300_fwd_1y_win": _clean_float(float((g["hs300_1y"] > 0).mean()), 4),
                "five_core_fwd_1y_mean": _clean_float(float(g["five_1y"].mean()), 5),
                "five_core_fwd_1y_win": _clean_float(float((g["five_1y"] > 0).mean()), 4),
                "stock_minus_bond_1y_mean": _clean_float(float(sb.mean()), 5),
            })
        out[key] = rows
    return out


def _pack_strategy_result(
    sid: str,
    name: str,
    group: str,
    nav: pd.Series,
    eval_dates: list[str],
    bench_hs300_list: list[float | None],
    bench_core_nav: pd.Series,
    years: list[int],
    trade_stats: dict | None = None,
    desc: str = "",
) -> dict:
    s_aligned = nav.reindex(pd.to_datetime(eval_dates))
    valid = s_aligned.dropna()
    first_dt = valid.index[0]
    base_val = float(valid.iloc[0])
    s_norm = s_aligned.loc[first_dt:].ffill() / base_val
    nav_list: list[float | None] = []
    for dt_str in eval_dates:
        ts = pd.Timestamp(dt_str)
        if ts < first_dt or ts not in s_norm.index:
            nav_list.append(None)
        else:
            nav_list.append(_clean_float(float(s_norm.loc[ts]), 5))

    is_end_idx = next((i for i, d in enumerate(eval_dates) if d > "2020-12-31"), len(eval_dates)) - 1
    oos_start_idx = next((i for i, d in enumerate(eval_dates) if d >= "2021-01-01"), 0)

    m_full = my.compute_interval_metrics(eval_dates, nav_list, bench_hs300_list, 0, len(eval_dates) - 1, rf=RF_ANNUAL)
    m_is = my.compute_interval_metrics(eval_dates, nav_list, bench_hs300_list, 0, is_end_idx, rf=RF_ANNUAL)
    m_oos = my.compute_interval_metrics(eval_dates, nav_list, bench_hs300_list, oos_start_idx, len(eval_dates) - 1, rf=RF_ANNUAL)
    yearly, win_years = my.compute_yearly_returns(eval_dates, nav_list, years)
    roll_1y, roll_3y = my.compute_rolling_stats(nav_list)
    jk = _sharpe_diff_test(nav, bench_core_nav, rf=RF_ANNUAL)

    return {
        "id": sid,
        "name": name,
        "group": group,
        "desc": desc,
        "start_date": m_full["start_date"],
        "end_date": m_full["end_date"],
        "metrics_full": m_full,
        "metrics_is": m_is,
        "metrics_oos": m_oos,
        "yearly": yearly,
        "win_years": win_years,
        "roll_1y_win": roll_1y,
        "roll_3y_win": roll_3y,
        "vs_core_band_rebal": jk,
        "trade_stats": trade_stats or {},
        "nav": nav_list,
    }


def _row_to_live_state(dt_str: str, row: pd.Series, source: str) -> dict:
    pct = _clean_float(row.get("erp_pct_5y"), 4)
    temp = classify_erp_temperature(pct)
    eq_a2_2 = _map_equity_linear(pct, 0.35, 0.55)
    eq_a2_1 = _map_equity_linear(pct, 0.25, 0.65)
    erp_val = _clean_float(row.get("erp_mcap"), 6)
    ep_val = _clean_float(row.get("mcap_ep"), 6)
    y10_val = _clean_float(row.get("y10"), 6)
    y2_val = _clean_float(row.get("y2"), 6)
    ts_val = _clean_float(row.get("term_spread_10y_2y"), 6)
    return {
        "as_of": dt_str,
        "source": source,
        "erp": erp_val,
        "erp_pct_display": f"{erp_val * 100:+.2f}%" if erp_val is not None else "—",
        "ep_mcap": ep_val,
        "ep_mcap_nonfin": _clean_float(row.get("mcap_ep_nonfin"), 6),
        "ep_median": _clean_float(row.get("median_ep"), 6),
        "ep_ew": _clean_float(row.get("ew_ep"), 6),
        "ep_hs300": _clean_float(row.get("hs300_ep"), 6),
        "pe_mcap_implied": _clean_float(1.0 / ep_val, 2) if (ep_val is not None and ep_val > 0) else None,
        "pe_hs300": _clean_float(row.get("hs300_pe"), 2),
        "y10": y10_val,
        "y2": y2_val,
        "y2_source": str(row.get("y2_source") or "chinabond"),
        "term_spread_10y_2y": ts_val,
        "term_spread_pct_5y": _clean_float(row.get("term_spread_pct_5y"), 4),
        "valid_stock_count": int(row.get("valid_stock_count") or 0),
        "rolling_window_days": int(row.get("erp_window_days") or 0),
        "erp_percentile_5y": pct,
        "erp_mean_5y": _clean_float(row.get("erp_mean_5y"), 6),
        "erp_std_5y": _clean_float(row.get("erp_std_5y"), 6),
        "erp_zscore_5y": _clean_float(row.get("erp_zscore_5y"), 3),
        "erp_hs300": _clean_float(row.get("erp_hs300"), 6),
        "erp_hs300_percentile_5y": _clean_float(row.get("erp_hs300_pct_5y"), 4),
        "temperature_band": temp["band"],
        "temperature_code": temp["code"],
        "tone": temp["tone"],
        "suggested_equity_weight": _clean_float(eq_a2_2, 4),
        "suggested_equity_weight_a2_2": _clean_float(eq_a2_2, 4),
        "suggested_equity_weight_a2_1": _clean_float(eq_a2_1, 4),
        "advice": temp["advice"],
    }


def run_erp_allocation_research(save: bool = True) -> dict:
    """运行完整 A2 估值重力逆周期动态配置 11 年（+ 9 年双核）实证回测并落盘 JSON。"""
    end_day_str = my._latest_market_date()
    stock_panel = my._build_clean_stock_panel("2015-01-01", end_day_str)
    fin_panel = my._build_clean_financial_panels(
        stock_panel["days"],
        stock_panel["ids"],
        stock_panel["close"],
        stock_panel["industries"],
        codes=stock_panel["codes"],
        actions=stock_panel["actions"],
    )
    erp_panel = build_pit_erp_panel("2015-01-01", end_day_str, stock_panel=stock_panel, fin_panel=fin_panel)
    alpha_navs = my._compute_clean_alpha_navs(stock_panel, fin_panel)
    etf_panel = my._load_etf_adj_panel("2015-01-01", end_day_str)

    eval_days = stock_panel["days"][stock_panel["days"] >= my.AXIS_START]
    eval_dates = [d.strftime("%Y-%m-%d") for d in eval_days]
    years = sorted({int(d[:4]) for d in eval_dates})

    p0_close = alpha_navs["five_core_combo"].reindex(eval_days).ffill()
    p0_open = alpha_navs["five_core_combo_open"].reindex(eval_days).fillna(p0_close)
    etf_close = etf_panel["adj_close"]
    etf_open = pd.DataFrame(etf_panel["adj_open"], index=etf_panel["days"], columns=etf_panel["codes"]).fillna(etf_close)

    # 读取 multi_year 基准净值（确保与站内完全对齐）
    ca_navs = my._compute_clean_cross_asset_navs(p0_close, etf_panel, eval_days, p0_open=p0_open)
    bench_hs300_list, bench_end_date = my._load_real_hs300(eval_days)
    hs300_series = pd.Series(bench_hs300_list, index=eval_days, dtype=np.float64)

    # 1. 基准策略组
    base_1x_nav, base_1x_st = _simulate_erp_band_portfolio(
        p0_close, p0_open, etf_close, etf_open,
        pd.Series(0.45, index=eval_days),
        band=DEFAULT_BAND, etf_cost=BASE_ETF_COST, stock_cost=BASE_ETF_COST,
    )
    base_2x_nav, base_2x_st = _simulate_erp_band_portfolio(
        p0_close, p0_open, etf_close, etf_open,
        pd.Series(0.45, index=eval_days),
        band=DEFAULT_BAND, etf_cost=STRESS_2X_ETF_COST, stock_cost=STRESS_2X_ETF_COST,
    )

    pct_mcap = erp_panel["erp_pct_5y"]
    pct_hs300 = erp_panel["erp_hs300_pct_5y"]

    eq_a2_1 = pct_mcap.map(lambda p: _map_equity_linear(p, 0.25, 0.65))
    eq_a2_2 = pct_mcap.map(lambda p: _map_equity_linear(p, 0.35, 0.55))
    eq_a2_2_deadband = pct_mcap.map(lambda p: _map_equity_deadband(p, 0.35, 0.55))
    eq_a2_2_hs300 = pct_hs300.map(lambda p: _map_equity_linear(p, 0.35, 0.55))

    # 2. A2-1（25%–65% 逆周期连续映射）与 A2-2（35%–55% 核卫双锚融合）及费率压力测试
    sim_specs = [
        # (id, name, group, eq_series, non_eq_mode, band, etf_cost, stock_cost, cooldown, desc)
        ("erp_a2_1_gravity_bond", "A2-1｜ERP 估值重力连续映射（25–65% · 股债跷跷板 · 1x）", "a2_primary",
         eq_a2_1, "bond_absorb", 0.05, BASE_ETF_COST, BASE_ETF_COST, 0,
         "按滚动5年全市场PIT ERP分位将权益在25%–65%连续映射，黄金固定20%、美股固定15%、国债镜像吸收（保底5%），叠加±5%偏离带。"),
        ("erp_a2_1_gravity_bond_2x", "A2-1｜ERP 估值重力连续映射（25–65% · 股债跷跷板 · 2x压力）", "stress_2x",
         eq_a2_1, "bond_absorb", 0.05, STRESS_2X_ETF_COST, STRESS_2X_ETF_COST, 0,
         "A2-1 股债跷跷板双倍再平衡费率（10 bps）压力测试。"),
        ("erp_a2_1_gravity_prorata", "A2-1｜ERP 估值重力连续映射（25–65% · 等比缩放 · 1x）", "a2_variant",
         eq_a2_1, "pro_rata", 0.05, BASE_ETF_COST, BASE_ETF_COST, 0,
         "A2-1 对照口径：非权益仓位按 20:15:20 等比分配给黄金/美股/国债。"),
        ("erp_a2_1_gravity_prorata_2x", "A2-1｜ERP 估值重力连续映射（25–65% · 等比缩放 · 2x压力）", "stress_2x",
         eq_a2_1, "pro_rata", 0.05, STRESS_2X_ETF_COST, STRESS_2X_ETF_COST, 0,
         "A2-1 等比缩放双倍费率（10 bps）压力测试。"),
        ("erp_a2_2_core_tilt", "A2-2｜ERP 估值重力 × 核卫主锚（35–55% · 股债跷跷板 · 1x）", "a2_primary",
         eq_a2_2, "bond_absorb", 0.05, BASE_ETF_COST, BASE_ETF_COST, 0,
         "推荐增强版：在45/20/15/20核卫主锚基础上按滚动5年全市场PIT ERP分位将权益在35%–55%温和倾斜，国债10%–30%镜像吸收，±5%偏离带。"),
        ("erp_a2_2_core_tilt_2x", "A2-2｜ERP 估值重力 × 核卫主锚（35–55% · 2x压力）", "stress_2x",
         eq_a2_2, "bond_absorb", 0.05, STRESS_2X_ETF_COST, STRESS_2X_ETF_COST, 0,
         "A2-2 主推版双倍再平衡费率（10 bps）压力测试。"),
        ("erp_a2_2_core_tilt_real2x", "A2-2｜ERP 估值重力 × 核卫主锚（35–55% · 股票实盘双倍摩擦）", "stress_2x",
         eq_a2_2, "bond_absorb", 0.05, STRESS_2X_ETF_COST, REAL_STOCK_COST_2X, 0,
         "A2-2 主推版极端真实摩擦压力测试：股票端40 bps（双倍佣金印花税+冲击）、ETF端10 bps。"),
        ("erp_a2_2_core_tilt_cd20", "A2-2｜ERP 核卫温和倾斜（35–55% · 20日冷却低换手 · 1x）", "a2_variant",
         eq_a2_2, "bond_absorb", 0.05, BASE_ETF_COST, BASE_ETF_COST, 20,
         "A2-2 叠加 20 交易日调仓冷却期，进一步压低换手率。"),
        ("erp_a2_2_core_tilt_deadband", "A2-2｜ERP 核卫温和倾斜（30–70%中性死区 · 1x）", "a2_variant",
         eq_a2_2_deadband, "bond_absorb", 0.05, BASE_ETF_COST, BASE_ETF_COST, 0,
         "ERP 分位在 30%–70% 中性区间保持 45% 主锚不动，仅在偏便宜/偏贵端平滑倾斜至 35%–55%。"),
        ("erp_a2_2_hs300_tilt", "A2-2 对照｜沪深300 ERP × 核卫主锚（35–55% · 1x）", "a2_variant",
         eq_a2_2_hs300, "bond_absorb", 0.05, BASE_ETF_COST, BASE_ETF_COST, 0,
         "用 std/index_daily 沪深300 1/PE_TTM - 10Y 构建滚动5年ERP分位驱动核卫倾斜的独立对照。"),
    ]

    strategies_11y: list[dict] = [
        _pack_strategy_result(
            "core_band_rebal", "基准｜核卫固定权重 + 5% 偏离带（1x）", "benchmark",
            base_1x_nav, eval_dates, bench_hs300_list, base_1x_nav, years, base_1x_st,
            "现有实盘主锚：45%五项基本面 + 20%黄金 + 15%美股 + 20%五年国债，±5%偏离带。",
        ),
        _pack_strategy_result(
            "core_band_rebal_2x", "基准｜核卫固定权重 + 5% 偏离带（2x压力）", "stress_2x",
            base_2x_nav, eval_dates, bench_hs300_list, base_1x_nav, years, base_2x_st,
            "现有实盘主锚双倍再平衡费率（10 bps）压力测试。",
        ),
        _pack_strategy_result(
            "hmm_regime_adaptive", "基准｜三态高斯混合宏观择态（GMM）", "benchmark",
            ca_navs["hmm_regime_adaptive"], eval_dates, bench_hs300_list, base_1x_nav, years, {},
            "现有活态辅助对照（复用 multi_year.py 干净口径）。",
        ),
        _pack_strategy_result(
            "core_defensive_rp", "基准｜核卫稳健风险平价（60D逆波）", "benchmark",
            ca_navs["core_defensive_rp"], eval_dates, bench_hs300_list, base_1x_nav, years, {},
            "现有防守型风险平价对照（复用 multi_year.py 干净口径）。",
        ),
    ]

    for sid, name, grp, eq_s, nem, band, ec, sc, cd, desc in sim_specs:
        nav, st = _simulate_erp_band_portfolio(
            p0_close, p0_open, etf_close, etf_open, eq_s,
            band=band, etf_cost=ec, stock_cost=sc, non_eq_mode=nem, cooldown_days=cd,
        )
        strategies_11y.append(
            _pack_strategy_result(sid, name, grp, nav, eval_dates, bench_hs300_list, base_1x_nav, years, st, desc)
        )

    # 3. 9 年双核对照（2018-01-02 起，50% 五项基本面 + 50% 三小神经网络作为股票核）
    strategies_9y_dual: list[dict] = []
    dual_dates: list[str] = []
    ult_path = my.RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
    nn4_col = "NN4_三小神经网络(全市场)"
    if ult_path.exists():
        ult_df = pd.read_parquet(ult_path)
        if nn4_col in ult_df.columns and not ult_df[nn4_col].dropna().empty:
            nn4_s = ult_df[nn4_col].dropna()
            dual_start = max(pd.Timestamp("2018-01-02"), nn4_s.index[0])
            dual_idx = eval_days[eval_days >= dual_start]
            dual_dates = [d.strftime("%Y-%m-%d") for d in dual_idx]
            dual_years = sorted({int(d[:4]) for d in dual_dates})
            dual_hs300 = [
                bench_hs300_list[i] for i, d in enumerate(eval_dates) if d >= dual_dates[0]
            ]

            dual_eq_df = pd.DataFrame({
                "five": p0_close.reindex(dual_idx).ffill(),
                "nn4": nn4_s.reindex(dual_idx).ffill(),
            }).dropna()
            dual_eq_nav = my._combine_navs_fixed(dual_eq_df, {"five": 0.5, "nn4": 0.5}, rebal_step=20, cost=BASE_ETF_COST)
            dual_eq_open = dual_eq_nav.copy()

            dual_bench_mon = ca_navs["dual_core_nn_balanced"].reindex(dual_eq_nav.index).dropna()
            dual_band_nav, dual_band_st = _simulate_erp_band_portfolio(
                dual_eq_nav, dual_eq_open, etf_close, etf_open,
                pd.Series(0.45, index=dual_eq_nav.index),
                band=DEFAULT_BAND, etf_cost=BASE_ETF_COST, stock_cost=BASE_ETF_COST,
            )

            strategies_9y_dual.append(
                _pack_strategy_result(
                    "dual_core_nn_balanced", "9年基准｜静活双核核卫平衡（月度再平衡）", "dual_benchmark",
                    dual_bench_mon, dual_dates, dual_hs300, dual_bench_mon, dual_years, {},
                    "复用 multi_year.py 口径：22.5%五项基本面 + 22.5%三小神经 + 20%黄金 + 15%美股 + 20%国债。",
                )
            )
            strategies_9y_dual.append(
                _pack_strategy_result(
                    "dual_core_band_rebal", "9年基准｜静活双核 + 5%偏离带（45%固定）", "dual_benchmark",
                    dual_band_nav, dual_dates, dual_hs300, dual_bench_mon, dual_years, dual_band_st,
                    "与 A2 同执行框架（±5%偏离带、次日开盘成交）的双核静态对照。",
                )
            )
            for sid, name, grp, eq_s, ec, sc in (
                ("dual_core_a2_1", "9年双核 + A2-1（25–65% · 1x）", "dual_a2", eq_a2_1, BASE_ETF_COST, BASE_ETF_COST),
                ("dual_core_a2_1_2x", "9年双核 + A2-1（25–65% · 2x压力）", "dual_stress_2x", eq_a2_1, STRESS_2X_ETF_COST, STRESS_2X_ETF_COST),
                ("dual_core_a2_2", "9年双核 + A2-2（35–55% · 1x）", "dual_a2", eq_a2_2, BASE_ETF_COST, BASE_ETF_COST),
                ("dual_core_a2_2_2x", "9年双核 + A2-2（35–55% · 2x压力）", "dual_stress_2x", eq_a2_2, STRESS_2X_ETF_COST, STRESS_2X_ETF_COST),
            ):
                nv, st = _simulate_erp_band_portfolio(
                    dual_eq_nav, dual_eq_open, etf_close, etf_open, eq_s,
                    band=DEFAULT_BAND, etf_cost=ec, stock_cost=sc, non_eq_mode="bond_absorb",
                )
                strategies_9y_dual.append(
                    _pack_strategy_result(sid, name, grp, nv, dual_dates, dual_hs300, dual_bench_mon, dual_years, st)
                )

    # 4. E/P 核对相关性与五档前瞻单调性检验
    sub_ready = erp_panel[erp_panel["valid_stock_count"] >= MIN_VALID_STOCKS]
    blend_idx_ep = 0.6 * sub_ready["hs300_ep"] + 0.4 * sub_ready["zz500_ep"]
    ep_verification = {
        "full_market_ready_start": str(sub_ready.index[0].date()) if len(sub_ready) else None,
        "full_market_ready_days": int(len(sub_ready)),
        "corr_mcap_ep_vs_hs300_ep": _clean_float(float(sub_ready["mcap_ep"].corr(sub_ready["hs300_ep"])), 4),
        "corr_mcap_ep_vs_blend_idx_ep": _clean_float(float(sub_ready["mcap_ep"].corr(blend_idx_ep)), 4),
        "corr_erp_mcap_vs_erp_hs300": _clean_float(float(sub_ready["erp_mcap"].corr(sub_ready["erp_hs300"])), 4),
        "corr_erp_mcap_vs_erp_blend_idx": _clean_float(float(sub_ready["erp_mcap"].corr(blend_idx_ep - sub_ready["y10"])), 4),
        "corr_mcap_ep_vs_median_ep": _clean_float(float(sub_ready["mcap_ep"].corr(sub_ready["median_ep"])), 4),
        "corr_mcap_ep_vs_ew_ep": _clean_float(float(sub_ready["mcap_ep"].corr(sub_ready["ew_ep"])), 4),
        "mean_gap_mcap_minus_hs300_pp": _clean_float(float((sub_ready["mcap_ep"] - sub_ready["hs300_ep"]).mean() * 100.0), 3),
    }

    quintile_test = _compute_quintile_forward_test(
        erp_panel, hs300_series, p0_close, etf_close["511010"].reindex(eval_days).ffill()
    )

    # 5. 日频 ERP 序列（自 2015-01-05 起全量落盘，供实时查询与前端绘图）
    panel_dates = [d.strftime("%Y-%m-%d") for d in erp_panel.index]
    erp_series_payload = {
        "dates": panel_dates,
        "valid_stock_count": [int(x) for x in erp_panel["valid_stock_count"].to_numpy()],
        "mcap_ep": [_clean_float(x, 6) for x in erp_panel["mcap_ep"].to_numpy()],
        "mcap_ep_nonfin": [_clean_float(x, 6) for x in erp_panel["mcap_ep_nonfin"].to_numpy()],
        "median_ep": [_clean_float(x, 6) for x in erp_panel["median_ep"].to_numpy()],
        "ew_ep": [_clean_float(x, 6) for x in erp_panel["ew_ep"].to_numpy()],
        "hs300_ep": [_clean_float(x, 6) for x in erp_panel["hs300_ep"].to_numpy()],
        "zz500_ep": [_clean_float(x, 6) for x in erp_panel["zz500_ep"].to_numpy()],
        "hs300_pe": [_clean_float(x, 2) for x in erp_panel["hs300_pe"].to_numpy()],
        "y10": [_clean_float(x, 6) for x in erp_panel["y10"].to_numpy()],
        "y2": [_clean_float(x, 6) for x in erp_panel["y2"].to_numpy()],
        "y2_source": [str(x) for x in erp_panel["y2_source"].to_numpy()],
        "term_spread_10y_2y": [_clean_float(x, 6) for x in erp_panel["term_spread_10y_2y"].to_numpy()],
        "term_spread_pct_5y": [_clean_float(x, 4) for x in erp_panel["term_spread_pct_5y"].to_numpy()],
        "erp_mcap": [_clean_float(x, 6) for x in erp_panel["erp_mcap"].to_numpy()],
        "erp_median": [_clean_float(x, 6) for x in erp_panel["erp_median"].to_numpy()],
        "erp_ew": [_clean_float(x, 6) for x in erp_panel["erp_ew"].to_numpy()],
        "erp_hs300": [_clean_float(x, 6) for x in erp_panel["erp_hs300"].to_numpy()],
        "erp_pct_5y": [_clean_float(x, 4) for x in erp_panel["erp_pct_5y"].to_numpy()],
        "erp_mean_5y": [_clean_float(x, 6) for x in erp_panel["erp_mean_5y"].to_numpy()],
        "erp_std_5y": [_clean_float(x, 6) for x in erp_panel["erp_std_5y"].to_numpy()],
        "erp_zscore_5y": [_clean_float(x, 3) for x in erp_panel["erp_zscore_5y"].to_numpy()],
        "erp_window_days": [int(x) for x in erp_panel["erp_window_days"].to_numpy()],
        "erp_hs300_pct_5y": [_clean_float(x, 4) for x in erp_panel["erp_hs300_pct_5y"].to_numpy()],
    }

    latest_dt = panel_dates[-1]
    live_state = _row_to_live_state(latest_dt, erp_panel.iloc[-1], source="clean_pit_panel")
    live_weights_a2_2 = _build_weights_dict(live_state, mode="a2_2", non_eq_mode="bond_absorb", capital=None)
    live_weights_a2_1 = _build_weights_dict(live_state, mode="a2_1", non_eq_mode="bond_absorb", capital=None)

    now_bj = datetime.now(BJ).isoformat(timespec="seconds")
    payload = {
        "meta": {
            "task_id": "ERP-1",
            "title": "A2｜估值重力驱动的逆周期动态配置（股债性价比 ERP 锚）",
            "generated_at": now_bj,
            "data_cutoff": end_day_str,
            "benchmark_end_date": bench_end_date,
            "backtest_start": eval_dates[0],
            "backtest_end": eval_dates[-1],
            "trading_days": len(eval_dates),
            "years": years,
            "rf_annual": RF_ANNUAL,
            "rolling_window_days": ROLLING_WINDOW_DAYS,
            "min_periods_days": MIN_PERIODS_DAYS,
            "min_valid_stocks": MIN_VALID_STOCKS,
            "pit_rule": "严格 PIT 零前视：仅用当日可见过去滚动 5 年（1260 交易日、满 252 日起步）ERP 分布计算分位与 Z-Score，绝不使用全样本历史分位；次日开盘价成交。",
        },
        "ep_verification": ep_verification,
        "quintile_forward_1y_test": quintile_test,
        "live_erp_state": live_state,
        "live_weights_a2_2": live_weights_a2_2,
        "live_weights_a2_1": live_weights_a2_1,
        "erp_daily_series": erp_series_payload,
        "backtest_11y": {
            "dates": eval_dates,
            "strategies": strategies_11y,
        },
        "backtest_9y_dual_core": {
            "dates": dual_dates,
            "strategies": strategies_9y_dual,
        },
    }

    if save:
        MODEL_DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = ERP_MODEL_JSON_PATH.with_name(f".{ERP_MODEL_JSON_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        os.replace(tmp, ERP_MODEL_JSON_PATH)
        _JSON_CACHE["mtime"] = ERP_MODEL_JSON_PATH.stat().st_mtime
        _JSON_CACHE["payload"] = payload
    return payload


def _load_erp_model_json() -> dict | None:
    if not ERP_MODEL_JSON_PATH.exists():
        return None
    mtime = ERP_MODEL_JSON_PATH.stat().st_mtime
    if _JSON_CACHE["mtime"] == mtime and _JSON_CACHE["payload"] is not None:
        return _JSON_CACHE["payload"]  # type: ignore[return-value]
    data = json.loads(ERP_MODEL_JSON_PATH.read_text(encoding="utf-8"))
    _JSON_CACHE["mtime"] = mtime
    _JSON_CACHE["payload"] = data
    return data


def _extract_state_from_cache(data: dict, target_str: str | None) -> dict | None:
    series = data.get("erp_daily_series") or {}
    dates: list[str] = series.get("dates") or []
    if not dates:
        return None
    if target_str is None:
        idx = len(dates) - 1
    else:
        if target_str > dates[-1]:
            return None
        # 找到 <= target_str 的最后一个交易日
        lo, hi = 0, len(dates) - 1
        idx = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if dates[mid] <= target_str:
                idx = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if idx < 0:
            return None

    row = pd.Series({k: v[idx] for k, v in series.items() if k != "dates"})
    return _row_to_live_state(dates[idx], row, source="cached_pit_panel")


_LIVE_ERP_STATE_CACHE: dict[tuple[str, bool], dict] = {}


def compute_live_erp_state(
    as_of_day: date | datetime | str | None = None,
    *,
    allow_slow_rebuild: bool = False,
) -> dict:
    """返回指定交易日（默认最新交易日）的实时 ERP 状态，直接供 `/allocation` 估值温度计消费。

    严格 PIT 原则：
    - 若 `phase1_a2_erp_allocation.json` 已覆盖 `as_of_day`（含 `as_of_day=None` 且最新交易日一致），
      直接 O(log N) 读取当日可见切片返回；
    - 若行情刚推进到 JSON 截止日之后且 `allow_slow_rebuild=False`（在线 Web 默认），直接返回最近一次
      已落盘严格 PIT 快照（保留真实 `as_of` 日期绝不伪造当日），避免在线请求阻塞重算 11 年全市场面板；
    - 当 `allow_slow_rebuild=True` 或尚未构建 JSON 时，实时重算截至 `as_of_day` 的严格 PIT 面板并做进程缓存。
    """
    req_str = _as_date_str(as_of_day)
    latest_mkt = my._latest_market_date()
    effective_target = min(req_str, latest_mkt) if req_str is not None else latest_mkt

    cached = _load_erp_model_json()
    if cached is not None:
        cutoff = str((cached.get("meta") or {}).get("data_cutoff") or "")
        if cutoff >= effective_target:
            st = _extract_state_from_cache(cached, effective_target)
            if st is not None:
                return st
        elif not allow_slow_rebuild and cutoff:
            st = _extract_state_from_cache(cached, cutoff)
            if st is not None:
                return st

    cache_key = (effective_target, bool(allow_slow_rebuild))
    if cache_key in _LIVE_ERP_STATE_CACHE:
        return dict(_LIVE_ERP_STATE_CACHE[cache_key])

    panel = build_pit_erp_panel("2015-01-01", effective_target)
    if panel.empty:
        raise ValueError(f"无法计算截至 {effective_target} 的 PIT ERP 面板")
    last_dt = panel.index[-1].strftime("%Y-%m-%d")
    res = _row_to_live_state(last_dt, panel.iloc[-1], source="live_recomputed_pit")
    _LIVE_ERP_STATE_CACHE[cache_key] = dict(res)
    return res


def _build_weights_dict(
    state: dict,
    mode: str = "a2_2",
    non_eq_mode: str = "bond_absorb",
    capital: float | None = None,
) -> dict:
    mode_norm = str(mode or "a2_2").lower()
    pct = state.get("erp_percentile_5y")
    if mode_norm in ("a2_1", "continuous", "25_65"):
        eq_w = _map_equity_linear(pct, 0.25, 0.65)
        scheme_id = "erp_gravity_continuous"
        scheme_name = "ERP 估值重力逆周期连续映射（25%–65%）"
        eq_range = [0.25, 0.65]
    elif mode_norm in ("a2_2_deadband", "deadband"):
        eq_w = _map_equity_deadband(pct, 0.35, 0.55)
        scheme_id = "erp_gravity_deadband"
        scheme_name = "ERP 估值重力 × 核卫主锚（30%–70% 中性死区）"
        eq_range = [0.35, 0.55]
    else:
        eq_w = _map_equity_linear(pct, 0.35, 0.55)
        scheme_id = "erp_gravity_tilt"
        scheme_name = "ERP 估值重力 × 核卫主锚温和倾斜（35%–55%）"
        eq_range = [0.35, 0.55]

    stock_w, gold_w, ndx_w, spx_w, bond_w = _split_asset_weights(eq_w, non_eq_mode=non_eq_mode)
    us_w = ndx_w + spx_w

    pct_txt = f"{pct * 100:.1f}%" if pct is not None else "样本积累期"
    temp_band = state.get("temperature_band", "中性")
    stock_note = (
        f"ERP 温度计「{temp_band}」（近5年分位 {pct_txt}），权益核目标权重 {stock_w * 100:.1f}%"
        f"（区间 {int(eq_range[0]*100)}%–{int(eq_range[1]*100)}%，±5%偏离带触发）"
    )
    bond_note = (
        f"股债跷跷板镜像吸收仓（{bond_w * 100:.1f}%）：股市贵时加债防守，股市便宜时减债增股"
        if non_eq_mode == "bond_absorb"
        else f"按目标比例分配国债防守仓（{bond_w * 100:.1f}%）"
    )

    items = [
        ("五项基本面组合", "A股五项基本面组合引擎", "进攻核心", "STOCK_ALPHA", stock_w, True, stock_note),
        ("518880", "黄金ETF", "黄金避险", "GOLD", gold_w, False, "黄金避险锚（股债跷跷板下锁定 20% 跨周期对冲）"),
        ("513100", "纳指ETF", "美国科技", "GL_EQ", ndx_w, False, "美股科技出海分散锚（美股合计 15%）"),
        ("513500", "标普500ETF", "美国大盘", "GL_EQ", spx_w, False, "美股大盘出海分散锚（美股合计 15%）"),
        ("511010", "五年国债ETF", "利率债", "BOND", bond_w, False, bond_note),
    ]

    rows = []
    for code, name, role, grp, wt, is_stock, note in items:
        entry = {
            "code": code,
            "name": name,
            "role": role,
            "group": grp,
            "weight": _clean_float(wt, 6),
            "is_stock_sleeve": is_stock,
            "note": note,
        }
        if capital is not None:
            entry["target_amount"] = round(float(capital) * wt, 2)
        rows.append(entry)

    return {
        "scheme_id": scheme_id,
        "scheme_name": scheme_name,
        "as_of": state["as_of"],
        "mode": mode_norm,
        "non_eq_mode": non_eq_mode,
        "rebalance_band": DEFAULT_BAND,
        "equity_weight_range": eq_range,
        "stock_weight": _clean_float(stock_w, 6),
        "asset_class_weights": {
            "A股选股": _clean_float(stock_w, 6),
            "黄金": _clean_float(gold_w, 6),
            "美股": _clean_float(us_w, 6),
            "国债": _clean_float(bond_w, 6),
        },
        "target_weights": {
            "五项基本面组合": _clean_float(stock_w, 6),
            "518880": _clean_float(gold_w, 6),
            "513100": _clean_float(ndx_w, 6),
            "513500": _clean_float(spx_w, 6),
            "511010": _clean_float(bond_w, 6),
        },
        "etf_weights": {
            "518880": _clean_float(gold_w, 6),
            "513100": _clean_float(ndx_w, 6),
            "513500": _clean_float(spx_w, 6),
            "511010": _clean_float(bond_w, 6),
        },
        "rows": rows,
        "erp_state": state,
    }


def compute_erp_gravity_weights(
    as_of_day: date | datetime | str | None = None,
    mode: str = "a2_2",
    non_eq_mode: str = "bond_absorb",
    capital: float | None = None,
) -> dict:
    """输出可直接供 `/allocation` 与 `/rebalance` 消费的 ERP 估值重力动态配置目标权重。

    参数：
    - `as_of_day`: 目标交易日（默认最新交易日，严格 PIT 仅用截至该日可见历史）；
    - `mode`: `"a2_2"`（默认，35%–55% 核卫主锚温和倾斜）、`"a2_1"`（25%–65% 连续映射）或 `"a2_2_deadband"`（30%–70% 中性死区）；
    - `non_eq_mode`: `"bond_absorb"`（默认，黄金 20%/美股 15% 锁定、国债镜像吸收）或 `"pro_rata"`（20:15:20 等比缩放）；
    - `capital`: 可选总资金（元），传入时自动填充每行 `target_amount`。
    """
    state = compute_live_erp_state(as_of_day=as_of_day)
    return _build_weights_dict(state, mode=mode, non_eq_mode=non_eq_mode, capital=capital)


if __name__ == "__main__":
    res = run_erp_allocation_research(save=True)
    m = res["meta"]
    st_live = res["live_erp_state"]
    w_live = res["live_weights_a2_2"]
    print(f"Saved {ERP_MODEL_JSON_PATH} ({ERP_MODEL_JSON_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Window: {m['backtest_start']} .. {m['backtest_end']} ({m['trading_days']} days), cutoff={m['data_cutoff']}")
    print(
        f"Live ERP ({st_live['as_of']}): ERP={st_live['erp_pct_display']} "
        f"(E/P={st_live['ep_mcap']*100:.2f}% - 10Y={st_live['y10']*100:.2f}%), "
        f"5Y Pct={st_live['erp_percentile_5y']*100:.1f}%, Z={st_live['erp_zscore_5y']:+.2f}, "
        f"10Y-2Y={st_live['term_spread_10y_2y']*100:+.2f}%, Band={st_live['temperature_band']}, "
        f"A2-2 EqW={w_live['stock_weight']*100:.1f}%"
    )
    print("\n=== 11Y Strategies Summary ===")
    for s in res["backtest_11y"]["strategies"]:
        mf, mi, mo = s["metrics_full"], s["metrics_is"], s["metrics_oos"]
        ts = s["trade_stats"]
        jk = s["vs_core_band_rebal"]
        print(
            f"  {s['id']:30s} | CAGR={mf['cagr']*100:+6.2f}% Sh={mf['sharpe']:5.3f} DD={mf['max_dd']*100:+6.2f}% "
            f"Cal={mf['calmar']:4.2f} | IS_Sh={mi['sharpe']:5.3f} OOS_Sh={mo['sharpe']:5.3f} OOS_DD={mo['max_dd']*100:+6.2f}% "
            f"| Reb={ts.get('rebal_count','-')} 2wT={ts.get('ann_turnover_twoway','-')} z={jk.get('z_stat')}"
        )
    print("\n=== 9Y Dual-Core Summary ===")
    for s in res["backtest_9y_dual_core"]["strategies"]:
        mf, mo = s["metrics_full"], s["metrics_oos"]
        ts = s["trade_stats"]
        print(
            f"  {s['id']:26s} | CAGR={mf['cagr']*100:+6.2f}% Sh={mf['sharpe']:5.3f} DD={mf['max_dd']*100:+6.2f}% "
            f"| OOS_CAGR={mo['cagr']*100:+6.2f}% OOS_Sh={mo['sharpe']:5.3f} OOS_DD={mo['max_dd']*100:+6.2f}% "
            f"| Reb={ts.get('rebal_count','-')} 2wT={ts.get('ann_turnover_twoway','-')}"
        )
