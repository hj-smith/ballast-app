"""跨资产协方差实验室、事前风险校准诊断与组合净化交叉验证（CPCV / PBO）。

吸收 `skfolio` 与 `Riskfolio-Lib` 核心数学工具，纯 NumPy/SciPy 零额外重依赖：
1. `gerber_covariance`（Riskfolio-Lib Gerber Statistic 2）：过滤日常微幅噪音与单日离群尖刺，天然半正定、单次矩阵乘法；
2. `geodesic_shrinkage_covariance`（skfolio AIRM 测地收缩）：沿对称正定流形测地线几何插值特征值，精确压低条件数并严格保持正定；
3. `denoise_covariance_rmt`（Marchenko-Pastur 谱去噪）：区分信号特征值与随机矩阵噪音特征值并平滑压缩噪音谱；
4. `evaluate_covariance_forecast`（skfolio 事前风险校准诊断）：检验 Mahalanobis 校准比 (d²/n → 1)、对角方差比 (→ 1)、
   组合标准化收益偏差 B = std(r_p / σ̂_p) (→ 1) 与 QLIKE 损失；
5. `combinatorial_purged_cv_splits` & `probability_of_backtest_overfitting`（skfolio / López de Prado CPCV + PBO）：
   带 Purge + Embargo 的多路径净化交叉验证与策略过拟合概率计算，供双长老盲审直接复用。
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import scipy.linalg as scl


def nearest_spd(mat: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """投影至最近对称正定矩阵（特征值裁剪法，数值稳健）。"""
    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    out = (vecs * vals) @ vecs.T
    return 0.5 * (out + out.T)


def oas_covariance(returns: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Oracle Approximating Shrinkage (OAS) 线性收缩协方差。"""
    X = np.asarray(returns, dtype=np.float64)
    t_len, p = X.shape
    xc = X - np.mean(X, axis=0, keepdims=True)
    sample = (xc.T @ xc) / max(t_len - 1, 1)
    mu = float(np.trace(sample)) / max(p, 1)
    tr_s2 = float(np.sum(sample * sample))
    tr_s = float(np.trace(sample))
    num = (1.0 - 2.0 / max(p, 1)) * tr_s2 + tr_s * tr_s
    den = (t_len + 1.0 - 2.0 / max(p, 1)) * (tr_s2 - (tr_s * tr_s) / max(p, 1))
    rho = min(max(num / max(den, 1e-12), 0.05), 1.0)
    cov = (1.0 - rho) * sample + rho * (mu * np.eye(p))
    return nearest_spd(cov, min_eig=eps)


def gerber_covariance(returns: np.ndarray, threshold: float = 0.5, eps: float = 1e-8) -> np.ndarray:
    """Gerber Statistic 2 抗噪共同变动协方差矩阵（Gerber et al. 2021 / Riskfolio-Lib）。

    仅对超出 ±threshold*σ 的实质性涨跌记 +1 / -1，剔除微幅噪音和极端单点离群值，
    通过 H = S^T S 保证半正定，再按各资产样本波动率恢复协方差尺度。
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold 必须位于 (0, 1)，收到 {threshold}")
    X = np.asarray(returns, dtype=np.float64)
    sd = np.std(X, axis=0, ddof=1)
    thr = threshold * sd
    S = (X >= thr).astype(np.float64) - (X <= -thr).astype(np.float64)
    H = S.T @ S
    h = np.sqrt(np.maximum(np.diag(H), 0.0))
    scale = np.zeros_like(sd)
    np.divide(sd, h, out=scale, where=h > 0)
    cov = H * np.outer(scale, scale)
    return nearest_spd(cov, min_eig=eps)


def geodesic_shrinkage_covariance(
    cov: np.ndarray,
    alpha: float = 0.15,
    target: str = "scaled_identity",
    eps: float = 1e-8,
) -> np.ndarray:
    """SPD 仿射不变黎曼测地收缩协方差（Musolas et al. 2021 / skfolio）。

    Σ(α) = S^{1/2} (S^{-1/2} T S^{-1/2})^α S^{1/2}。
    当 target='scaled_identity' 时特征值几何插值为 λ_i^{1-α} μ^α，条件数精确压降至 κ(S)^{1-α}。
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha 必须位于 [0, 1]，收到 {alpha}")
    S = nearest_spd(cov, min_eig=eps)
    n = S.shape[0]
    if target == "scaled_identity":
        mu = float(np.trace(S)) / max(n, 1)
        vals, vecs = np.linalg.eigh(S)
        vals = np.maximum(vals, eps)
        shrunk_vals = (vals ** (1.0 - alpha)) * (max(mu, eps) ** alpha)
        out = (vecs * shrunk_vals) @ vecs.T
        return nearest_spd(out, min_eig=eps)
    if target == "diagonal":
        T = np.diag(np.maximum(np.diag(S), eps))
    else:
        raise ValueError(f"不支持的 target={target}")
    # 广义特征分解求解 S^{1/2} (S^{-1/2} T S^{-1/2})^α S^{1/2}
    w_s, v_s = np.linalg.eigh(S)
    w_s = np.maximum(w_s, eps)
    s_half = (v_s * np.sqrt(w_s)) @ v_s.T
    s_inv_half = (v_s * (1.0 / np.sqrt(w_s))) @ v_s.T
    mid = 0.5 * (s_inv_half @ T @ s_inv_half + (s_inv_half @ T @ s_inv_half).T)
    w_m, v_m = np.linalg.eigh(mid)
    w_m = np.maximum(w_m, eps)
    mid_pow = (v_m * (w_m ** alpha)) @ v_m.T
    out = s_half @ mid_pow @ s_half
    return nearest_spd(out, min_eig=eps)


def denoise_covariance_rmt(cov: np.ndarray, t_obs: int, eps: float = 1e-8) -> np.ndarray:
    """Marchenko-Pastur 随机矩阵谱去噪（López de Prado 2020 / skfolio）。"""
    S = nearest_spd(cov, min_eig=eps)
    n = S.shape[0]
    std = np.sqrt(np.maximum(np.diag(S), eps))
    corr = S / np.outer(std, std)
    corr = 0.5 * (corr + corr.T)
    vals, vecs = np.linalg.eigh(corr)
    q = max(float(t_obs) / max(float(n), 1.0), 1.05)
    lam_plus = (1.0 + 1.0 / math.sqrt(q)) ** 2
    noise_mask = vals <= lam_plus
    if np.any(noise_mask) and not np.all(noise_mask):
        vals_clean = vals.copy()
        vals_clean[noise_mask] = float(np.mean(vals[noise_mask]))
        corr_clean = (vecs * vals_clean) @ vecs.T
        d_inv = 1.0 / np.sqrt(np.maximum(np.diag(corr_clean), eps))
        corr_clean = corr_clean * np.outer(d_inv, d_inv)
    else:
        corr_clean = corr
    out = corr_clean * np.outer(std, std)
    return nearest_spd(out, min_eig=eps)


def evaluate_covariance_forecast(
    realized_windows: list[np.ndarray],
    forecast_covs: list[np.ndarray],
    portfolio_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """外样本协方差事前风险校准诊断（skfolio CovarianceForecastEvaluation）。

    realized_windows: 每个评估窗口的 (h, n_assets) 真实日收益矩阵列表
    forecast_covs: 对应每个窗口事前预测的 (n_assets, n_assets) 日频协方差矩阵列表
    portfolio_weights: 测试组合权重向量 (n_assets,)，默认等权
    """
    if len(realized_windows) != len(forecast_covs) or not realized_windows:
        return {"available": False, "n_windows": 0}

    n_assets = forecast_covs[0].shape[0]
    w = np.ones(n_assets, dtype=np.float64) / n_assets if portfolio_weights is None else np.asarray(portfolio_weights, dtype=np.float64)
    w = w / max(float(np.sum(np.abs(w))), 1e-12)

    maha_ratios: list[float] = []
    diag_ratios: list[float] = []
    std_rets: list[float] = []
    qlikes: list[float] = []

    for R_win, Sigma in zip(realized_windows, forecast_covs):
        R = np.asarray(R_win, dtype=np.float64)
        h = R.shape[0]
        if h < 2 or not np.all(np.isfinite(R)):
            continue
        S = nearest_spd(Sigma, min_eig=1e-10)
        R_agg = np.sum(R, axis=0)
        S_h = h * S
        try:
            sol = scl.solve(S_h, R_agg, assume_a="pos")
            d2 = float(R_agg @ sol)
            if np.isfinite(d2) and d2 >= 0:
                maha_ratios.append(d2 / n_assets)
        except Exception:
            pass

        diag_var = np.maximum(np.diag(S_h), 1e-12)
        diag_ratios.append(float(np.mean((R_agg ** 2) / diag_var)))

        rp_daily = R @ w
        rp_agg = float(np.sum(rp_daily))
        rv_port = float(np.sum(rp_daily ** 2))
        fv_port = max(float(w @ S_h @ w), 1e-12)
        std_rets.append(rp_agg / math.sqrt(fv_port))
        qlikes.append(math.log(fv_port) + rv_port / fv_port)

    if len(std_rets) < 3:
        return {"available": False, "n_windows": len(std_rets)}

    bias_stat = float(np.std(std_rets, ddof=1))
    maha_mean = float(np.mean(maha_ratios)) if maha_ratios else None
    diag_mean = float(np.mean(diag_ratios)) if diag_ratios else None
    qlike_mean = float(np.mean(qlikes))
    # 理想校准区间 B in [0.85, 1.15]
    if bias_stat > 1.25:
        verdict = "低估波动（风险偏紧）"
    elif bias_stat < 0.78:
        verdict = "高估波动（偏保守）"
    else:
        verdict = "校准良好"

    return {
        "available": True,
        "n_windows": len(std_rets),
        "mahalanobis_ratio": round(maha_mean, 3) if maha_mean is not None else None,
        "diagonal_ratio": round(diag_mean, 3) if diag_mean is not None else None,
        "bias_stat": round(bias_stat, 3),
        "qlike": round(qlike_mean, 4),
        "verdict": verdict,
    }


def combinatorial_purged_cv_splits(
    n_samples: int,
    *,
    n_folds: int = 6,
    n_test_folds: int = 2,
    purge_size: int = 2,
    embargo_size: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """组合净化交叉验证（CPCV, López de Prado 2018 / skfolio）。

    将 n_samples 顺序切为 n_folds 折，枚举全部 C(n_folds, n_test_folds) 种测试组合，
    在测试折边界严格切除前段 purge_size（标签重叠）与后段 purge_size + embargo_size（序列自相关）。
    """
    if n_folds < 3 or n_test_folds < 1 or n_test_folds >= n_folds:
        raise ValueError("需满足 n_folds >= 3 且 1 <= n_test_folds < n_folds")
    if n_samples < n_folds:
        raise ValueError("样本数不足以切分 n_folds 折")

    fold_bounds: list[tuple[int, int]] = []
    base_len = n_samples // n_folds
    for f in range(n_folds):
        s = f * base_len
        e = n_samples if f == n_folds - 1 else (f + 1) * base_len
        fold_bounds.append((s, e))

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for test_folds in itertools.combinations(range(n_folds), n_test_folds):
        test_mask = np.zeros(n_samples, dtype=bool)
        exclude_mask = np.zeros(n_samples, dtype=bool)
        for tf in test_folds:
            s, e = fold_bounds[tf]
            test_mask[s:e] = True
            p_start = max(0, s - purge_size)
            p_end = min(n_samples, e + purge_size + embargo_size)
            exclude_mask[p_start:p_end] = True
        train_idx = np.flatnonzero(~exclude_mask)
        test_idx = np.flatnonzero(test_mask)
        splits.append((train_idx, test_idx))
    return splits


def probability_of_backtest_overfitting(
    is_scores: np.ndarray,
    oos_scores: np.ndarray,
) -> dict[str, Any]:
    """计算回测过拟合概率 PBO（Bailey et al. 2017）：每个 CPCV 路径选出样本内最优臂，检验其样本外排名是否跌破中位数。

    is_scores, oos_scores: shape (n_splits, n_candidates)
    """
    IS = np.asarray(is_scores, dtype=np.float64)
    OOS = np.asarray(oos_scores, dtype=np.float64)
    if IS.shape != OOS.shape or IS.ndim != 2 or IS.shape[1] < 2:
        raise ValueError("is_scores 与 oos_scores 必须为同形状二维矩阵且候选臂 >= 2")

    n_splits, n_cand = IS.shape
    logits: list[float] = []
    below_median = 0
    for s in range(n_splits):
        best_c = int(np.argmax(IS[s]))
        oos_row = OOS[s]
        # 严格中位秩映射至 (0, 1)
        rank = float(np.sum(oos_row < oos_row[best_c]) + 0.5 * np.sum(oos_row == oos_row[best_c]))
        omega = min(max(rank / n_cand, 1e-4), 1.0 - 1e-4)
        if omega <= 0.5:
            below_median += 1
        logits.append(math.log(omega / (1.0 - omega)))

    pbo = below_median / max(n_splits, 1)
    return {
        "n_splits": int(n_splits),
        "n_candidates": int(n_cand),
        "pbo": round(pbo, 4),
        "median_logit": round(float(np.median(logits)), 4),
        "pass_strict": pbo < 0.35,
    }
