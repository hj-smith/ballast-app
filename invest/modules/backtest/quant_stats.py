"""回测统计审计与执行冲击度量（零防御精简版，仅依赖 numpy + scipy）。

参考与致谢：基于 MIT 开源项目 `51bodila/quant-trading-math`（Level 2 / 8 / 9 / 10）
提炼出 Ballast A 股研究与持仓回测原缺失的 5 组硬核公式：
  1. Lo (2002) 自相关校正夏普 t 值（Bartlett 核）；
  2. Bailey & López de Prado (2012/2014) 概率夏普比率 PSR、去噪夏普比率 DSR 与最短验证期 MinTRL；
  3. 经验厚尾历史 VaR / Expected Shortfall（适配 A 股涨跌停厚尾分布）；
  4. 最大回撤与最长水下煎熬期（longest underwater periods）；
  5. 平方根市场冲击成本 `Y * sigma * sqrt(Q / V)`（适配 100W–500W 调仓容量估算）。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe_t_stat_autocorr(returns: Sequence[float], risk_free_period: float = 0.0,
                           max_lag: int | None = None) -> float:
    """Lo (2002) Bartlett 核自相关校正夏普 t 值：消除趋势/波管策略序列相关引起的 t 值虚高。"""
    r = np.asarray(returns, dtype=float)
    ex = r - risk_free_period
    n = ex.size
    sd = float(np.std(ex, ddof=1))
    if n < 3 or sd == 0.0:
        return 0.0
    sr_p = float(np.mean(ex)) / sd
    q = max(1, int(round(n ** (1.0 / 3.0)))) if max_lag is None else int(max_lag)
    q = min(q, n - 2)
    centered = ex - np.mean(ex)
    denom = float(np.dot(centered, centered))
    if denom <= 0.0:
        return 0.0
    eta_sq = 1.0
    for k in range(1, q + 1):
        rho_k = float(np.dot(centered[k:], centered[:-k]) / denom)
        eta_sq += 2.0 * (1.0 - k / (q + 1.0)) * rho_k
    eta = math.sqrt(max(eta_sq, 1e-12))
    return float(sr_p * math.sqrt(n) / eta)


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """SR0：做 n_trials 次独立无边际试错后，运气最好者的期望最大周期夏普。"""
    if n_trials <= 1 or sr_std <= 0.0:
        return 0.0
    a = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    b = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return float(sr_std * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b))


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n_obs: int,
                               skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """PSR：计入收益偏度与峰度（raw kurtosis，正态=3）后，真实夏普高于基准的概率。"""
    var = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * (sr ** 2)
    if var <= 0.0:
        var = 1.0
    z = (sr - sr_benchmark) * math.sqrt(max(n_obs - 1, 1)) / math.sqrt(var)
    return float(stats.norm.cdf(z))


def deflated_sharpe_ratio(sr: float, n_trials: int, sr_std: float, n_obs: int,
                          skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """DSR：扣除 n_trials 次多重检验运气基准 SR0 后的概率夏普比率。"""
    sr0 = expected_max_sharpe(n_trials, sr_std)
    return probabilistic_sharpe_ratio(sr, sr0, n_obs, skew, kurtosis)


def min_track_record_length(sr: float, sr_benchmark: float = 0.0, skew: float = 0.0,
                            kurtosis: float = 3.0, confidence: float = 0.95) -> float | None:
    """MinTRL：在给定偏度、峰度与置信度下，证明真实夏普高于基准所需的最少期数。"""
    if sr <= sr_benchmark:
        return None
    var = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * (sr ** 2)
    if var <= 0.0:
        return None
    z = float(stats.norm.ppf(confidence))
    return float(1.0 + var * (z / (sr - sr_benchmark)) ** 2)


def historical_var_es(returns: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    """经验历史 VaR 与 Expected Shortfall（正数损失比例，适配 A 股厚尾左偏分布）。"""
    r = np.asarray(returns, dtype=float)
    var = float(max(0.0, -np.quantile(r, 1.0 - confidence)))
    tail = r[r <= -var] if var > 0.0 else r[:0]
    es = float(-tail.mean()) if tail.size else var
    return var, es


def drawdown_stats(returns: Sequence[float]) -> tuple[float, int]:
    """返回最大回撤（正数比例）与最长水下期数（未创新高的连续交易日数）。"""
    r = np.asarray(returns, dtype=float)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + r)))
    peaks = np.maximum.accumulate(equity)
    mdd = float(np.max((peaks - equity) / peaks))
    longest = run = 0
    for e, p in zip(equity[1:], peaks[1:]):
        run = run + 1 if e < p else 0
        if run > longest:
            longest = run
    return mdd, int(longest)


def sqrt_impact(daily_vol: float, order_amount: float, daily_amount: float, y: float = 1.0) -> float:
    """平方根市场冲击成本估算：dP/P = Y * sigma_daily * sqrt(Q / V)（返回价格冲击比例）。"""
    if order_amount <= 0.0 or daily_vol <= 0.0 or daily_amount <= 0.0:
        return 0.0
    return float(y * daily_vol * math.sqrt(order_amount / daily_amount))


def audit_return_series(
    returns: Sequence[float],
    *,
    periods_per_year: float = 252.0,
    n_trials: int = 1,
    trials_sharpe_std: float | None = None,
    risk_free: float = 0.02,
    confidence: float = 0.95,
) -> dict:
    """对策略或持仓周期收益序列执行一键防自欺统计体检（PSR/DSR/Lo-t/MinTRL/厚尾 ES/水下期）。"""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n < 10 or float(np.ptp(r)) == 0.0:
        return {
            "n_obs": n, "psr": None, "dsr": None, "lo_t_stat": None,
            "min_track_years": None, "hist_var_95": None, "hist_es_95": None,
            "longest_underwater_days": 0, "skew": None, "kurtosis": None,
        }
    rf_p = risk_free / periods_per_year
    sd = float(np.std(r, ddof=1))
    sr_p = float(np.mean(r) - rf_p) / sd
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    psr = probabilistic_sharpe_ratio(sr_p, 0.0, n, skew, kurt)
    dsr = None
    bench_p = 0.0
    if n_trials > 1:
        sd_p = (1.0 / math.sqrt(n - 1)) if trials_sharpe_std is None else (trials_sharpe_std / math.sqrt(periods_per_year))
        bench_p = expected_max_sharpe(n_trials, sd_p)
        dsr = deflated_sharpe_ratio(sr_p, n_trials, sd_p, n, skew, kurt)

    mintrl = min_track_record_length(sr_p, bench_p, skew, kurt, confidence)
    lo_t = sharpe_t_stat_autocorr(r, risk_free_period=rf_p)
    h_var, h_es = historical_var_es(r, confidence=confidence)
    _, underwater = drawdown_stats(r)

    return {
        "n_obs": n,
        "psr": round(psr, 4),
        "dsr": round(dsr, 4) if dsr is not None else None,
        "lo_t_stat": round(lo_t, 2),
        "min_track_years": round(mintrl / periods_per_year, 2) if mintrl is not None else None,
        "hist_var_95": round(h_var, 4),
        "hist_es_95": round(h_es, 4),
        "longest_underwater_days": underwater,
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 2),
    }
