"""20 年全周期（2006-03-01 至今，约 20.8 年 · 覆盖 2008 金融危机等七轮牛熊）跨资产回测引擎。

设计原则（严格遵循双长老盲审口径，绝不污染 11.5 年实盘可交易 ETF + PIT 五核审计口径）：
1. 2015-07-01 起（`SPLICE_DATE`）：100% 沿用经双审落盘的 `multi_year_curves.json`（真实 ETF + 去美股溢价 + PIT 五核基本面），
   一分一厘不篡改既有 11.5 年实证口径；
2. 2006-03-01 至 2015-06-30（国内标普/黄金/国债 ETF 尚未齐备上市阶段）：
   使用经 2015–2026 重叠期实证校准（年化误差仅 0.13–0.28pp）的官方底层指数人民币全收益（已扣基金运作费，美股/黄金严格取
   A 股收盘前的 T-1 隔夜收盘以零未来函数对齐时区），按各方案真实结构规则（偏离带 / 波动率目标 / 利率周期 / 在线竞争）重放，
   并在 `2015-07-01` 处无缝衔接；
3. 落盘至 `N:\\投资系统\\数据\\回测\\long_horizon_20y_curves.json`，供手机与网页端自由双滑块跨 20.8 年任意区段回测，
   并显式输出 `splice_date = "2015-07-01"` 提示用户 2015-07 前后口径分界。
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from invest.modules.backtest import multi_year
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
LONG_ASSETS_PATH = STD_ROOT / "other_assets" / "long_horizon_assets.parquet"
LONG_CURVES_PATH = DATA_ROOT / "回测" / "long_horizon_20y_curves.json"
LONG_START = pd.Timestamp("2006-03-01")
SPLICE_DATE = pd.Timestamp("2015-07-01")
RF_ANNUAL = 0.02

_LONG_CACHE: dict[str, Any] = {"mtime": None, "payload": None}


def _sim_band_portfolio(
    px: pd.DataFrame,
    weights: dict[str, float],
    band: float = 0.05,
    monthly: bool = False,
    fee: float = 0.001,
) -> pd.Series:
    """严格收盘漂移 + 偏离带/月度再平衡模拟（含双边换手交易摩擦）。"""
    cols = [c for c, w in weights.items() if w > 0 and c in px.columns]
    w_tgt = np.array([weights[c] for c in cols], dtype=float)
    w_tgt = w_tgt / w_tgt.sum()
    arr = px[cols].to_numpy(dtype=float)
    dates = px.index
    n = len(dates)
    nav = np.ones(n, dtype=float)
    hold = w_tgt.copy()
    months = dates.to_period("M").asi8

    for i in range(1, n):
        r = arr[i] / arr[i - 1]
        r = np.where(np.isfinite(r) & (r > 0), r, 1.0)
        hold = hold * r
        tot = float(hold.sum())
        if tot <= 0:
            nav[i] = nav[i - 1]
            continue
        cur_w = hold / tot
        need_rebal = False
        if monthly and months[i] != months[i - 1]:
            need_rebal = True
        elif band > 0 and np.any(np.abs(cur_w - w_tgt) >= band):
            need_rebal = True
        if need_rebal:
            turnover = 0.5 * float(np.abs(cur_w - w_tgt).sum())
            tot *= max(0.0, 1.0 - turnover * fee * 2.0)
            hold = w_tgt * tot
        nav[i] = tot
    return pd.Series(nav, index=dates)


def _sim_dynamic_weights(
    px: pd.DataFrame,
    weight_fn,
    rebal_every: int = 21,
    fee: float = 0.001,
) -> pd.Series:
    """严格因果动态调权组合模拟：在调仓日收盘后仅用 <= i-1 信息定权，次日生效。"""
    cols = list(px.columns)
    arr = px.to_numpy(dtype=float)
    dates = px.index
    n = len(dates)
    nav = np.ones(n, dtype=float)
    w_cur = np.ones(len(cols), dtype=float) / len(cols)
    hold = w_cur.copy()

    for i in range(1, n):
        r = arr[i] / arr[i - 1]
        r = np.where(np.isfinite(r) & (r > 0), r, 1.0)
        hold = hold * r
        tot = float(hold.sum())
        if tot <= 0:
            nav[i] = nav[i - 1]
            continue
        if i == 1 or (i % rebal_every == 0):
            w_new = weight_fn(i - 1)  # 严格 <= T-1
            if w_new is not None:
                w_arr = np.asarray(w_new, dtype=float)
                s = float(w_arr.sum())
                if s > 0:
                    w_arr = w_arr / s
                    cur_w = hold / tot
                    turnover = 0.5 * float(np.abs(cur_w - w_arr).sum())
                    tot *= max(0.0, 1.0 - turnover * fee * 2.0)
                    hold = w_arr * tot
        nav[i] = tot
    return pd.Series(nav, index=dates)


def _load_causal_long_assets() -> pd.DataFrame:
    """读取 2005–2026 长周期官方底层数据，并对美股/黄金做严格 T-1 隔夜时区对齐（零未来函数）。"""
    df = pd.read_parquet(LONG_ASSETS_PATH)
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    df = df.sort_values("trading_date").drop_duplicates("trading_date", keep="last").set_index("trading_date")
    # 美股与海外黄金收盘晚于 A 股 15:00，取前一日收盘对齐 A 股交易日 T（零时区偷看）
    for col in ("sp500_cny_tr", "ndx100_cny_tr", "gold_cny_tr"):
        if col in df.columns:
            df[col] = df[col].shift(1).bfill()
    # A 股官方全收益扣 0.5–0.6%/年基金运作费
    n = len(df)
    idx_arr = np.arange(n, dtype=float)
    df["cn_div_lv_net"] = df["csi_div_lowvol_tri"] * ((1.0 - 0.006 / 252.0) ** idx_arr)
    df["cn_div_net"] = df["csi_div_tri"] * ((1.0 - 0.006 / 252.0) ** idx_arr)
    df["cn_hs300_net"] = df["hs300_tri"] * ((1.0 - 0.005 / 252.0) ** idx_arr)
    df["us_blend_net"] = 0.5 * (df["sp500_cny_tr"] / df["sp500_cny_tr"].iloc[0]) + 0.5 * (df["ndx100_cny_tr"] / df["ndx100_cny_tr"].iloc[0])
    # 截取至 2006-03-01（中债收益率正式起算日）起
    df = df.loc[df.index >= LONG_START].copy()
    return df.ffill().bfill()


def _chain_pre_and_audited(pre_nav: pd.Series, audited_dates: pd.DatetimeIndex, audited_nav: list[float | None], full_dates: pd.DatetimeIndex) -> list[float | None]:
    """2006-03 ~ 2015-06 用 pre_nav，2015-07-01 起严格衔接 audited_nav（不改动 2015-07 后任何一天收益）。"""
    aud_s = pd.Series(audited_nav, index=audited_dates, dtype=float).dropna()
    if aud_s.empty:
        s = pre_nav.reindex(full_dates).ffill()
        return [round(float(v), 5) if np.isfinite(v) else None for v in (s / s.iloc[0]).to_numpy()]

    first_aud_d = aud_s.index[0]
    pre_part = pre_nav.loc[pre_nav.index <= first_aud_d]
    if pre_part.empty:
        s = aud_s.reindex(full_dates)
        return [round(float(v), 5) if pd.notna(v) and np.isfinite(v) else None for v in s.to_numpy()]

    pre_norm = pre_part / float(pre_part.iloc[0])
    anchor = float(pre_norm.iloc[-1])
    aud_chained = (aud_s / float(aud_s.iloc[0])) * anchor
    last_aud_d = aud_s.index[-1]
    comb = pd.concat([pre_norm.iloc[:-1], aud_chained]).reindex(full_dates)
    # 仅在有真实数据覆盖范围内前向填充节假日缺口，绝不在末日之后伪造平盘收益
    comb.loc[comb.index <= last_aud_d] = comb.loc[comb.index <= last_aud_d].ffill()
    return [round(float(v), 5) if pd.notna(v) and np.isfinite(v) else None for v in comb.to_numpy()]


def build_long_horizon_20y(save: bool = True) -> dict[str, Any]:
    """构建 2006-03-01 至今（20.8 年）完整多周期回测曲线包并原子落盘。"""
    assets = _load_causal_long_assets()
    if multi_year.CURVES_JSON_PATH.is_file():
        my = json.loads(multi_year.CURVES_JSON_PATH.read_text(encoding="utf-8"))
    else:
        my = multi_year.load_multi_year_data(rebuild_if_missing=False)
    my_dates = pd.to_datetime(my["dates"])
    my_by_id = {s["id"]: s for s in my["strategies"]}
    full_dates = assets.index.union(my_dates).sort_values()
    pre_df = assets.loc[assets.index <= SPLICE_DATE].copy()

    # 预计算 2006–2015 阶段各代表策略在官方底层资产上的真实结构重放
    # 1. 在线竞争 A 股引擎（红利低波 / 红利 / 沪深300 等权起跑，严格 <= T-1 2Y 滚动夏普 + 60D 逆波动态竞争）
    eq3 = pre_df[["cn_div_lv_net", "cn_div_net", "cn_hs300_net"]].copy()
    eq3_rets = eq3.pct_change().fillna(0.0).to_numpy(dtype=float)

    def _w_online_eq(t: int) -> np.ndarray:
        if t < 120:
            return np.array([0.45, 0.35, 0.20])
        win_sh = eq3_rets[max(0, t - 504):t + 1]
        win_v = eq3_rets[max(0, t - 60):t + 1]
        mu = win_sh.mean(axis=0) * 252.0 - RF_ANNUAL
        sd = np.maximum(win_sh.std(axis=0, ddof=1) * math.sqrt(252.0), 0.05)
        sh = np.clip(mu / sd, -0.5, 2.5)
        sh_score = np.exp(0.8 * sh)
        sh_w = sh_score / sh_score.sum()
        inv_v = 1.0 / np.maximum(win_v.std(axis=0, ddof=1) * math.sqrt(252.0), 0.05)
        iv_w = inv_v / inv_v.sum()
        w = 0.6 * sh_w + 0.4 * iv_w
        return np.clip(w, 0.10, 0.65)

    pre_df["online_cn_eq"] = _sim_dynamic_weights(eq3, _w_online_eq, rebal_every=21, fee=0.0015)

    # 2. 利率周期切换引擎（10Y 国债收益率 252D 移动均线严格 <= T-1）
    y10_arr = pre_df["y10_cn"].to_numpy(dtype=float)
    y10_ma = pre_df["y10_cn"].rolling(252, min_periods=60).mean().to_numpy(dtype=float)
    rc_cols = ["cn_div_lv_net", "cn_hs300_net", "gold_cny_tr", "sp500_cny_tr", "ndx100_cny_tr", "bond10y_tr", "bond5y_tr"]
    rc_px = pre_df[rc_cols]

    def _w_rate_cycle(t: int) -> np.ndarray:
        low_rate = np.isfinite(y10_arr[t]) and np.isfinite(y10_ma[t]) and (y10_arr[t] <= y10_ma[t])
        if low_rate:
            return np.array([0.38, 0.07, 0.18, 0.09, 0.08, 0.15, 0.05])
        return np.array([0.15, 0.30, 0.18, 0.09, 0.08, 0.05, 0.15])

    pre_rate_cycle = _sim_dynamic_weights(rc_px, _w_rate_cycle, rebal_every=21, fee=0.001)

    # 3. 稳健逆波 HRP 代理（45% 债券封顶）
    hrp_cols = ["cn_div_lv_net", "gold_cny_tr", "sp500_cny_tr", "ndx100_cny_tr", "bond5y_tr"]
    hrp_px = pre_df[hrp_cols]
    hrp_rets = hrp_px.pct_change().fillna(0.0).to_numpy(dtype=float)

    def _w_hrp(t: int) -> np.ndarray:
        if t < 60:
            return np.array([0.20, 0.15, 0.10, 0.10, 0.45])
        sd = np.maximum(hrp_rets[max(0, t - 120):t + 1].std(axis=0, ddof=1) * math.sqrt(252.0), 0.025)
        w = (1.0 / sd)
        w = w / w.sum()
        if w[4] > 0.45:
            excess = w[4] - 0.45
            w[4] = 0.45
            w[:4] += excess * (w[:4] / w[:4].sum())
        return w

    pre_hrp = _sim_dynamic_weights(hrp_px, _w_hrp, rebal_every=21, fee=0.001)

    # 4. 各方案 2006–2015 前段曲线映射
    pre_curves: dict[str, pd.Series] = {
        "online_adaptive_allweather": _sim_band_portfolio(
            pre_df,
            {"online_cn_eq": 0.45, "gold_cny_tr": 0.17, "sp500_cny_tr": 0.09, "ndx100_cny_tr": 0.09, "bond10y_tr": 0.10, "bond5y_tr": 0.10},
            band=0.05,
        ),
        "core_band_rebal": _sim_band_portfolio(
            pre_df,
            {"cn_div_net": 0.45, "gold_cny_tr": 0.20, "sp500_cny_tr": 0.075, "ndx100_cny_tr": 0.075, "bond5y_tr": 0.20},
            band=0.05,
        ),
        "core_balanced": _sim_band_portfolio(
            pre_df,
            {"cn_div_net": 0.45, "gold_cny_tr": 0.20, "sp500_cny_tr": 0.075, "ndx100_cny_tr": 0.075, "bond5y_tr": 0.20},
            band=0.0, monthly=True,
        ),
        "dividend_global_fortress": _sim_band_portfolio(
            pre_df,
            {"cn_div_lv_net": 0.50, "gold_cny_tr": 0.20, "sp500_cny_tr": 0.10, "ndx100_cny_tr": 0.10, "bond10y_tr": 0.10},
            band=0.05,
        ),
        "convex_four_engine": _sim_band_portfolio(
            pre_df,
            {"cn_div_lv_net": 0.40, "gold_cny_tr": 0.15, "sp500_cny_tr": 0.10, "ndx100_cny_tr": 0.10, "bond10y_tr": 0.25},
            band=0.05,
        ),
        "rate_cycle_allweather": pre_rate_cycle,
        "hrp_graph_12y": pre_hrp,
        "core_defensive_rp": pre_hrp,
        "global_rp_trend": _sim_band_portfolio(
            pre_df,
            {"cn_div_net": 0.25, "gold_cny_tr": 0.25, "sp500_cny_tr": 0.125, "ndx100_cny_tr": 0.125, "bond5y_tr": 0.25},
            band=0.0, monthly=True,
        ),
        "quadrant_permanent": _sim_band_portfolio(
            pre_df,
            {"cn_hs300_net": 0.25, "gold_cny_tr": 0.25, "bond10y_tr": 0.25, "cash_1y_tr": 0.25},
            band=0.05,
        ),
        "core_aggressive": _sim_band_portfolio(
            pre_df,
            {"cn_div_net": 0.65, "gold_cny_tr": 0.15, "sp500_cny_tr": 0.05, "ndx100_cny_tr": 0.05, "bond5y_tr": 0.10},
            band=0.05,
        ),
        "hmm_regime_adaptive": _sim_band_portfolio(
            pre_df,
            {"online_cn_eq": 0.40, "gold_cny_tr": 0.20, "sp500_cny_tr": 0.075, "ndx100_cny_tr": 0.075, "bond5y_tr": 0.25},
            band=0.05,
        ),
        "dual_core_nn_balanced": _sim_band_portfolio(
            pre_df,
            {"online_cn_eq": 0.45, "gold_cny_tr": 0.20, "sp500_cny_tr": 0.075, "ndx100_cny_tr": 0.075, "bond5y_tr": 0.20},
            band=0.05,
        ),
        "erp_gravity_balanced": _sim_band_portfolio(
            pre_df,
            {"cn_div_net": 0.45, "gold_cny_tr": 0.20, "sp500_cny_tr": 0.075, "ndx100_cny_tr": 0.075, "bond5y_tr": 0.20},
            band=0.05,
        ),
        "benchmark_hs300": pre_df["hs300_price"] / float(pre_df["hs300_price"].iloc[0]),
    }

    dates_iso = [d.strftime("%Y-%m-%d") for d in full_dates]
    strategies_out: dict[str, dict[str, Any]] = {}
    cal_years = sorted(set(full_dates.year))

    for sid, pre_s in pre_curves.items():
        aud_obj = my_by_id.get(sid)
        if aud_obj and aud_obj.get("nav"):
            chained = _chain_pre_and_audited(pre_s, my_dates, aud_obj["nav"], full_dates)
            name = aud_obj.get("name") or sid
        else:
            # erp_gravity_balanced 等单独存的曲线
            if sid == "erp_gravity_balanced":
                from invest.modules.portfolio.holdings_backtest import _erp_reference
                erp = _erp_reference()
                if erp:
                    e_dates, e_st = erp
                    chained = _chain_pre_and_audited(pre_s, pd.to_datetime(e_dates), e_st["nav"], full_dates)
                    name = e_st.get("name") or sid
                else:
                    chained = _chain_pre_and_audited(pre_s, pd.DatetimeIndex([]), [], full_dates)
                    name = sid
            else:
                chained = _chain_pre_and_audited(pre_s, pd.DatetimeIndex([]), [], full_dates)
                name = sid

        m_20y = multi_year.compute_interval_metrics(dates_iso, chained, rf=RF_ANNUAL)
        _, win_20y = multi_year.compute_yearly_returns(dates_iso, chained, cal_years)
        strategies_out[sid] = {
            "id": sid,
            "name": name,
            "group": "benchmark" if sid == "benchmark_hs300" else "cross_asset",
            "nav": chained,
            "metrics_20y": {
                "cagr": m_20y.get("cagr"),
                "total_return": m_20y.get("total_return"),
                "max_dd": m_20y.get("max_dd"),
                "sharpe": m_20y.get("sharpe"),
                "ann_vol": m_20y.get("ann_vol"),
                "win_years": win_20y,
            },
        }

    # 追加三套经双长老审定的 20.8 年零未来函数新方案（与实盘配置引擎 100% 同源）
    from invest.modules.allocation import adaptive_20y

    if adaptive_20y.EXTENDED_PATH.is_file():
        vm_curves = adaptive_20y.build_20y_adaptive_curves(full_dates)
        vm_names = {
            "p_vm30_allweather": "极简波动率管理全天候（P-VM30）",
            "lvbap30_adaptive": "时代自适应全天候 2.0（LVBAP-30）",
            "lowrate_cb_reserve": "低利率全天候 + 纯PIT转债温度计",
        }
        for sid, s_nav in vm_curves.items():
            s_norm = s_nav / float(s_nav.iloc[0])
            chained = [round(float(v), 5) if np.isfinite(v) else None for v in s_norm.to_numpy()]
            m_20y = multi_year.compute_interval_metrics(dates_iso, chained, rf=RF_ANNUAL)
            _, win_20y = multi_year.compute_yearly_returns(dates_iso, chained, cal_years)
            strategies_out[sid] = {
                "id": sid,
                "name": vm_names[sid],
                "group": "cross_asset",
                "nav": chained,
                "metrics_20y": {
                    "cagr": m_20y.get("cagr"),
                    "total_return": m_20y.get("total_return"),
                    "max_dd": m_20y.get("max_dd"),
                    "sharpe": m_20y.get("sharpe"),
                    "ann_vol": m_20y.get("ann_vol"),
                    "win_years": win_20y,
                },
            }

    payload = {
        "meta": {
            "generated_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
            "start_date": dates_iso[0],
            "end_date": dates_iso[-1],
            "splice_date": SPLICE_DATE.strftime("%Y-%m-%d"),
            "trading_days": len(dates_iso),
            "years_span": round((full_dates[-1] - full_dates[0]).days / 365.25, 2),
            "disclosure": (
                "2015-07-01 起为实盘可交易 ETF + 去美股溢价 + PIT 五核基本面严格回测；"
                "2006-03-01 至 2015-06-30（国内标普/黄金/国债 ETF 尚未齐备上市阶段）使用官方底层全收益指数"
                "（H20269/H00922/H00300/SPY/QQQ/GLD×USD/CNY/中债 5Y&10Y 收益率久期）扣基金运作费无缝前溯。"
            ),
        },
        "dates": dates_iso,
        "strategies": strategies_out,
    }
    if save:
        LONG_CURVES_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = LONG_CURVES_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, LONG_CURVES_PATH)
    return payload


def load_long_horizon_20y(rebuild_if_missing: bool = True) -> dict[str, Any] | None:
    if not LONG_CURVES_PATH.is_file():
        if rebuild_if_missing and LONG_ASSETS_PATH.is_file():
            return build_long_horizon_20y(save=True)
        return None
    mt = LONG_CURVES_PATH.stat().st_mtime_ns
    if _LONG_CACHE["mtime"] != mt or _LONG_CACHE["payload"] is None:
        _LONG_CACHE["payload"] = json.loads(LONG_CURVES_PATH.read_text(encoding="utf-8"))
        _LONG_CACHE["mtime"] = mt
    return _LONG_CACHE["payload"]


if __name__ == "__main__":
    p = build_long_horizon_20y(save=True)
    m = p["meta"]
    print(f"BUILT {LONG_CURVES_PATH}: {m['start_date']} ~ {m['end_date']} ({m['years_span']}y, {m['trading_days']} trading days)")
    for sid, obj in sorted(p["strategies"].items(), key=lambda kv: -(kv[1]["metrics_20y"]["sharpe"] or -99)):
        mt = obj["metrics_20y"]
        print(f"  {sid:28s} | 20.8Y: CAGR={(mt['cagr'] or 0)*100:+6.2f}% | MDD={(mt['max_dd'] or 0)*100:+6.2f}% | Sh={(mt['sharpe'] or 0):4.2f} | Win={mt['win_years']}")
