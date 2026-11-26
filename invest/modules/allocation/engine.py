"""跨资产配置实时引擎：基于本地标准日线计算 8 套静态与活态自适应跨资产配置方案今日目标权重。"""
from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from invest.app.kit import cached
from invest.platform.runtime import paths

ADAPTIVE_SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "screening" / "adaptive_ml_snapshot.json"

GLOBAL_ETFS = [
    ("510880", "红利ETF", "A股红利", "CN_EQ"),
    ("510300", "沪深300ETF", "A股大盘", "CN_EQ"),
    ("159920", "恒生ETF", "港股大盘", "CN_EQ"),
    ("513100", "纳指ETF", "美国科技", "GL_EQ"),
    ("513500", "标普500ETF", "美国大盘", "GL_EQ"),
    ("513030", "德国DAX ETF", "欧洲核心", "GL_EQ"),
    ("513520", "日经225 ETF", "日本核心", "GL_EQ"),
    ("518880", "黄金ETF", "黄金避险", "GOLD"),
    ("159985", "豆粕ETF", "农产品", "COMM"),
    ("159980", "有色ETF", "工业金属", "COMM"),
    ("159981", "能源化工ETF", "能源化工", "COMM"),
    ("511010", "五年国债ETF", "利率债", "BOND"),
    ("511260", "十年国债ETF", "长久期债", "BOND"),
    ("511220", "城投债ETF", "信用债", "BOND"),
    ("511380", "可转债ETF", "股债混合", "CB"),
    ("511880", "银华日利ETF", "现金锚", "CASH"),
]

HRP_ASSET_CODES = (
    "510300", "510880", "159920", "513100", "513500", "513030", "518880", "511010", "511220",
)
HRP_BOND_CODES = ("511010", "511220")
AR_ASSET_CODES = (
    "510300", "510880", "159920", "513100", "513500", "513030", "513520", "518880", "511010",
)

HMM_STATE_WEIGHTS = {
    "顺风态": np.array([0.55, 0.15, 0.20, 0.10], dtype=np.float64),
    "均衡态": np.array([0.45, 0.20, 0.15, 0.20], dtype=np.float64),
    "防守态": np.array([0.20, 0.28, 0.12, 0.40], dtype=np.float64),
}

SCHEMES = {
    "hmm_regime_adaptive": {
        "name": "隐马尔可夫宏观择态配置（活态总冠军）",
        "short": "隐马尔可夫宏观择态",
        "category": "活态自适应",
        "period_label": "11 年",
        "style": "活态总冠军 · 夏普 1.28",
        "desc": "基于近 2 年 A 股趋势与波动、黄金趋势及股债相关性 4 维宏观观测序列，在线拟合 3 态对角高斯混合模型，实时输出顺风态 / 均衡态 / 防守态概率并连续平滑混合目标权重。",
        "metrics_11y": {
            "cagr": 0.1045, "sharpe": 1.28, "calmar": 1.10, "max_dd": -0.0955,
            "win_years": "10/12", "roll_3y": 1.000, "is_cagr": 0.0961, "oos_cagr": 0.1128, "oos_dd": -0.091,
        },
    },
    "dual_core_nn_balanced": {
        "name": "静活双核核卫平衡（22.5% 五项基本面 + 22.5% 小神经网络 + 20% 黄金 + 15% 美股 + 20% 国债）",
        "short": "静活双核核卫平衡",
        "category": "活态自适应",
        "period_label": "9 年纯样本外",
        "style": "9 年纯样本外年化 +12.05%",
        "desc": "股票进攻核心由静态五项基本面组合与三小神经网络引擎各占一半（各 22.5%），利用静活约 0.58 的低相关性对冲风格轮动，再搭配 20% 黄金、15% 美股与 20% 国债作为跨周期防守底座。",
        "metrics_11y": {
            "cagr": 0.1205, "sharpe": 1.17, "calmar": 0.95, "max_dd": -0.1273,
            "win_years": "7/9", "roll_3y": 1.000, "is_cagr": None, "oos_cagr": 0.1154, "oos_dd": -0.127,
        },
    },
    "hrp_graph_12y": {
        "name": "图论层次风险平价（HRP，连续 12 年正收益）",
        "short": "图论层次风险平价",
        "category": "活态自适应",
        "period_label": "11 年",
        "style": "连续 12 年正收益 · OOS回撤仅4.7%",
        "desc": "对本地 9 类跨资产最近 120 日真实协方差与相关矩阵执行距离转换、Ward 层次聚类与递归二分逆方差配权（国债与城投债合计上限 45%），避开协方差求逆不稳定问题。",
        "metrics_11y": {
            "cagr": 0.0759, "sharpe": 1.23, "calmar": 0.85, "max_dd": -0.0898,
            "win_years": "12/12", "roll_3y": 1.000, "is_cagr": 0.0642, "oos_cagr": 0.0871, "oos_dd": -0.047,
        },
    },
    "core_balanced": {
        "name": "核卫平衡配置（45% 五项基本面组合 + 20% 黄金 + 15% 美股 + 20% 国债）",
        "short": "核卫平衡",
        "category": "静态经典",
        "period_label": "11 年",
        "style": "核心推荐 · 攻守兼备",
        "desc": "以 11 年全周期验证通过的 A 股五项基本面组合作为进攻核心，配比黄金、纳指标普与国债形成四维正交保护，每月再平衡一次，无需复杂择时。",
        "metrics_11y": {
            "cagr": 0.1000, "sharpe": 0.96, "calmar": 0.99, "max_dd": -0.1006,
            "win_years": "10/12", "roll_3y": 1.000, "is_cagr": 0.0901, "oos_cagr": 0.1094, "oos_dd": -0.094,
        },
    },
    "quadrant_permanent": {
        "name": "纯 ETF 四象限永久组合（25% 红利 + 25% 黄金 + 25% 美股 + 25% 国债）",
        "short": "四象限永久组合",
        "category": "静态经典",
        "period_label": "11 年",
        "style": "极简零参数 · 免挑个股",
        "desc": "完全使用场内高流动性 ETF，无需个股研究，覆盖繁荣、滞胀、通缩与汇率四象限，月度等权再平衡吸收资产间再平衡红利。",
        "metrics_11y": {
            "cagr": 0.0935, "sharpe": 0.87, "calmar": 0.86, "max_dd": -0.1084,
            "win_years": "9/12", "roll_3y": 1.000, "is_cagr": 0.0849, "oos_cagr": 0.1014, "oos_dd": -0.091,
        },
    },
    "global_rp_trend": {
        "name": "全球 16 资产风险平价 + 温和趋势防崩",
        "short": "全球16资产风险平价",
        "category": "静态经典",
        "period_label": "11 年",
        "style": "极致平滑 · 11/12年正收益",
        "desc": "覆盖 A 股、港股、美欧日权益、黄金、豆粕有色能化商品、国债信用债与可转债六大簇，先按大类逆波风险平价（债上限 35%），跌破 120 日均线权益温和减仓至 55% 转配债金。",
        "metrics_11y": {
            "cagr": 0.0740, "sharpe": 1.02, "calmar": 0.74, "max_dd": -0.1006,
            "win_years": "11/12", "roll_3y": 1.000, "is_cagr": 0.0832, "oos_cagr": 0.0650, "oos_dd": -0.081,
        },
    },
    "core_defensive_rp": {
        "name": "核卫稳健风险平价（五项基本面组合 + 黄金 + 国债 + 美欧逆波配权）",
        "short": "核卫稳健风险平价",
        "category": "静态经典",
        "period_label": "11 年",
        "style": "极低回撤 · OOS回撤仅5.4%",
        "desc": "将 A 股五项基本面组合与黄金、国债、纳指、德国 DAX 按 60 日波动率倒数动态平衡风险预算，单类上限 40%，适合低回撤稳健资金。",
        "metrics_11y": {
            "cagr": 0.0730, "sharpe": 0.98, "calmar": 0.67, "max_dd": -0.1097,
            "win_years": "10/12", "roll_3y": 1.000, "is_cagr": 0.0651, "oos_cagr": 0.0807, "oos_dd": -0.054,
        },
    },
    "core_aggressive": {
        "name": "核卫进取配置（55% 五项基本面组合 + 20% 黄金 + 15% 美股 + 10% 国债）",
        "short": "核卫进取",
        "category": "静态经典",
        "period_label": "11 年",
        "style": "高弹性 · 11年年化10.64%",
        "desc": "提高 A 股五项基本面组合权重至 55%，同时保留 45% 黄金、美股与国债作为跨周期安全垫。",
        "metrics_11y": {
            "cagr": 0.1064, "sharpe": 0.91, "calmar": 0.83, "max_dd": -0.1289,
            "win_years": "10/12", "roll_3y": 1.000, "is_cagr": 0.0944, "oos_cagr": 0.1179, "oos_dd": -0.105,
        },
    },
}


def _load_adaptive_snapshot() -> dict:
    return json.loads(ADAPTIVE_SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _fit_diag_gmm(
    z: np.ndarray,
    n_components: int = 3,
    n_init: int = 5,
    max_iter: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """纯 NumPy 精确实现 3 态对角协方差高斯混合 EM，零外部机器学习库依赖。"""
    n_samples, n_dim = z.shape
    log_2pi = float(np.log(2.0 * np.pi))
    best_ll = -np.inf
    best_params = None
    score_1d = z[:, 0] - 1.2 * z[:, 1]
    q_idx = [
        int(np.argsort(score_1d)[int(q * (n_samples - 1))])
        for q in (0.15, 0.50, 0.85)
    ]

    for init_i in range(n_init):
        if init_i == 0:
            means = z[q_idx].copy()
        else:
            rng = np.random.default_rng(seed + init_i * 17)
            pick = rng.choice(n_samples, size=n_components, replace=False)
            means = z[pick].copy()
        variances = np.ones((n_components, n_dim), dtype=np.float64)
        weights = np.full(n_components, 1.0 / n_components, dtype=np.float64)
        prev_ll = -np.inf

        for _ in range(max_iter):
            diff = z[:, None, :] - means[None, :, :]
            log_prob = (
                np.log(np.maximum(weights, 1e-12))[None, :]
                - 0.5 * (
                    n_dim * log_2pi
                    + np.sum(np.log(variances), axis=1)[None, :]
                    + np.sum((diff * diff) / variances[None, :, :], axis=2)
                )
            )
            max_lp = np.max(log_prob, axis=1, keepdims=True)
            log_norm = max_lp + np.log(np.sum(np.exp(log_prob - max_lp), axis=1, keepdims=True))
            ll = float(np.sum(log_norm))
            resp = np.exp(log_prob - log_norm)

            nk = np.sum(resp, axis=0) + 1e-10
            weights = nk / float(n_samples)
            means = (resp.T @ z) / nk[:, None]
            diff = z[:, None, :] - means[None, :, :]
            variances = np.maximum(
                np.sum(resp[:, :, None] * (diff * diff), axis=0) / nk[:, None],
                1e-3,
            )
            if abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll

        if prev_ll > best_ll:
            best_ll = prev_ll
            best_params = (weights.copy(), means.copy(), variances.copy())

    return best_params


def _predict_diag_gmm_proba(
    z_row: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    n_dim = z_row.shape[0]
    diff = z_row[None, :] - means
    log_prob = (
        np.log(np.maximum(weights, 1e-12))
        - 0.5 * (
            n_dim * np.log(2.0 * np.pi)
            + np.sum(np.log(variances), axis=1)
            + np.sum((diff * diff) / variances, axis=1)
        )
    )
    log_prob = log_prob - np.max(log_prob)
    probs = np.exp(log_prob)
    return probs / np.sum(probs)


def _compute_hmm_regime(piv: pd.DataFrame, as_of: str) -> dict:
    """基于本地近 2 年 4 维宏观观测序列实时拟合 3 态对角高斯混合模型并输出概率与目标权重。"""
    needed = ("510300", "510880", "518880", "513100", "513500", "511010")
    if all(c in piv.columns for c in needed):
        ret = piv[list(needed)].pct_change().dropna()
        eq_ret = 0.5 * ret["510300"] + 0.5 * ret["510880"]
        gold_ret = ret["518880"]
        bond_ret = ret["511010"]
        obs = pd.DataFrame(index=ret.index)
        obs["eq_tr"] = (1.0 + eq_ret).rolling(60).apply(lambda x: np.prod(x) - 1.0, raw=True)
        obs["eq_vol"] = eq_ret.rolling(40).std() * np.sqrt(252.0)
        obs["gold_tr"] = (1.0 + gold_ret).rolling(60).apply(lambda x: np.prod(x) - 1.0, raw=True)
        obs["sb_corr"] = eq_ret.rolling(60).corr(bond_ret)
        obs = obs.dropna().tail(504)
        if len(obs) >= 180:
            arr = obs.to_numpy(dtype=np.float64)
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0) + 1e-6
            z = (arr - mu) / sd
            weights, means, variances = _fit_diag_gmm(z, n_components=3, n_init=5, max_iter=120, seed=42)
            risk_score = means[:, 0] - 1.2 * means[:, 1]
            order = list(np.argsort(-risk_score))
            raw_probs = _predict_diag_gmm_proba(z[-1], weights, means, variances)
            ordered = np.array([raw_probs[order[0]], raw_probs[order[1]], raw_probs[order[2]]], dtype=np.float64)
            ordered = ordered / ordered.sum()
            p_bull, p_norm, p_bear = float(ordered[0]), float(ordered[1]), float(ordered[2])
            w_t = (
                p_bull * HMM_STATE_WEIGHTS["顺风态"]
                + p_norm * HMM_STATE_WEIGHTS["均衡态"]
                + p_bear * HMM_STATE_WEIGHTS["防守态"]
            )
            w_t = w_t / w_t.sum()
            state_names = ("顺风态", "均衡态", "防守态")
            dom_state = state_names[int(np.argmax(ordered))]
            latest_obs = obs.iloc[-1]
            return {
                "as_of": as_of,
                "source": "live_gmm_em",
                "sample_days": int(len(obs)),
                "state": dom_state,
                "probs": {"顺风态": p_bull, "均衡态": p_norm, "防守态": p_bear},
                "weights": {
                    "A股选股": float(w_t[0]),
                    "黄金": float(w_t[1]),
                    "美股": float(w_t[2]),
                    "国债": float(w_t[3]),
                },
                "obs": {
                    "eq_tr": float(latest_obs["eq_tr"]),
                    "eq_vol": float(latest_obs["eq_vol"]),
                    "gold_tr": float(latest_obs["gold_tr"]),
                    "sb_corr": float(latest_obs["sb_corr"]),
                },
            }

    fb = _load_adaptive_snapshot()["hmm_fallback"]
    probs = {k: float(v) for k, v in fb["probs"].items()}
    s_p = sum(probs.values()) or 1.0
    probs = {k: v / s_p for k, v in probs.items()}
    dom_state = max(probs.items(), key=lambda kv: kv[1])[0]
    w_t = (
        probs["顺风态"] * HMM_STATE_WEIGHTS["顺风态"]
        + probs["均衡态"] * HMM_STATE_WEIGHTS["均衡态"]
        + probs["防守态"] * HMM_STATE_WEIGHTS["防守态"]
    )
    w_t = w_t / w_t.sum()
    return {
        "as_of": fb["date"],
        "source": "snapshot",
        "sample_days": 0,
        "state": dom_state,
        "probs": probs,
        "weights": {
            "A股选股": float(w_t[0]),
            "黄金": float(w_t[1]),
            "美股": float(w_t[2]),
            "国债": float(w_t[3]),
        },
        "obs": None,
    }


def _hrp_weights(cov: np.ndarray, corr: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """图论层次风险平价（HRP）：相关距离矩阵 → Ward 层次聚类 → 准对角化 → 递归二分逆方差分配。"""
    n = cov.shape[0]
    corr_c = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr_c, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr_c), 0.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="ward")
    sort_ix = [int(i) for i in leaves_list(link)]

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            c0, c1 = cl[:mid], cl[mid:]

            def cluster_var(idx: list[int]) -> float:
                sub = cov[np.ix_(idx, idx)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-10)
                ivp /= ivp.sum()
                return float(ivp @ sub @ ivp)

            v0, v1 = cluster_var(c0), cluster_var(c1)
            alpha = 1.0 - v0 / max(v0 + v1, 1e-12)
            w[c0] *= alpha
            w[c1] *= (1.0 - alpha)
            if len(c0) > 1:
                next_clusters.append(c0)
            if len(c1) > 1:
                next_clusters.append(c1)
        clusters = next_clusters
    return w / w.sum(), sort_ix


def _compute_hrp_live(piv: pd.DataFrame, etfs: dict, as_of: str) -> dict:
    """对 9 类跨资产最近 120 日真实收益协方差矩阵实时运行图论 HRP（债券合计上限 45%）。"""
    cols = [c for c in HRP_ASSET_CODES if c in piv.columns]
    ret = piv[cols].pct_change().dropna().tail(120)
    sub = ret.to_numpy(dtype=np.float64)
    cov = np.cov(sub, rowvar=False) * 252.0
    corr = np.corrcoef(sub, rowvar=False)
    w, sort_ix = _hrp_weights(cov, corr)

    bond_idx = [i for i, c in enumerate(cols) if c in HRP_BOND_CODES]
    b_sum = float(w[bond_idx].sum()) if bond_idx else 0.0
    if b_sum > 0.45:
        w[bond_idx] *= 0.45 / b_sum
        other = [i for i in range(len(cols)) if i not in bond_idx]
        w[other] *= 0.55 / float(w[other].sum())
    w = w / float(w.sum())

    weights = {c: float(wt) for c, wt in zip(cols, w)}
    cluster_order = [etfs[cols[i]]["name"] for i in sort_ix if cols[i] in etfs]
    return {
        "as_of": as_of,
        "window_days": int(len(ret)),
        "weights": weights,
        "bond_total": float(sum(weights[c] for c in cols if c in HRP_BOND_CODES)),
        "cluster_order": cluster_order,
    }


def _compute_risk_gauge(piv: pd.DataFrame, as_of: str) -> dict:
    """随机矩阵吸收率系统风险仪表：9 类跨资产 120 日相关矩阵前 2 主特征值占比及 15 日 vs 252 日突跃。"""
    cols = [c for c in AR_ASSET_CODES if c in piv.columns]
    ret = piv[cols].pct_change().dropna()
    mat = ret.to_numpy(dtype=np.float64)
    ar_vals = []
    for i in range(120, len(mat) + 1):
        sub = mat[i - 120 : i]
        sd = sub.std(axis=0)
        ok = sd > 1e-7
        z = (sub[:, ok] - sub[:, ok].mean(axis=0)) / sd[ok]
        cmat = (z.T @ z) / float(len(z))
        eig = np.linalg.eigvalsh(cmat)
        ar_vals.append(float((eig[-1] + eig[-2]) / max(float(eig.sum()), 1e-8)))

    ar_arr = np.asarray(ar_vals, dtype=np.float64)
    ar_now = float(ar_arr[-1])
    ar_fast = float(ar_arr[-15:].mean())
    slow_win = ar_arr[-252:] if len(ar_arr) >= 252 else ar_arr
    ar_slow = float(slow_win.mean())
    ar_std = float(slow_win.std())
    ar_shift = float((ar_fast - ar_slow) / (ar_std + 1e-6))
    brake_ratio = float(np.clip((ar_shift - 0.8) / 1.8, 0.0, 1.0) * 0.45)

    if ar_shift >= 1.2:
        level, tone = "高耦合警戒", "alert"
        advice = "跨资产相关性显著收紧，建议降低权益弹性，增加国债与黄金对冲。"
    elif ar_shift >= 0.6:
        level, tone = "耦合升温", "warn"
        advice = "跨市场共振有所抬头，保持核卫平衡并控制单一风险资产敞口。"
    elif ar_shift <= -0.8:
        level, tone = "低耦合分散", "ok"
        advice = "跨资产走势分化充分、分散红利充足，按目标权重正常再平衡。"
    else:
        level, tone = "正常分散", "ok"
        advice = "系统耦合度位于近一年常态区间，按当前方案目标权重正常执行。"

    return {
        "as_of": as_of,
        "asset_count": len(cols),
        "ar_now": ar_now,
        "ar_fast_15d": ar_fast,
        "ar_slow_252d": ar_slow,
        "ar_shift": ar_shift,
        "brake_ratio": brake_ratio,
        "level": level,
        "tone": tone,
        "advice": advice,
    }


def _load_recent_etfs() -> dict:
    """从本地标准库读取 16 只跨资产 ETF 近 3 年日线，实时算收盘价、波动、趋势、HMM 状态、HRP 与吸收率。"""
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    codes = [c for c, _, _, _ in GLOBAL_ETFS]
    sub = sec[sec["code"].isin(codes) & sec["instrument_type"].eq("ETF")].set_index("code").reindex(codes)
    sid_to_code = dict(zip(sub["security_id"], sub.index))

    files = sorted(str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))[-3:]
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT security_id, trading_date, close, amount
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?))
               ORDER BY trading_date""",
            [files, list(sid_to_code.keys())],
        ).df()

    df["code"] = df["security_id"].map(sid_to_code)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    piv = df.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index().ffill()
    latest_day = str(piv.index[-1].date()) if len(piv) else ""

    snap = {}
    for code, name, role, grp in GLOBAL_ETFS:
        if code not in piv.columns:
            continue
        s = piv[code].dropna()
        if len(s) < 20:
            continue
        close = float(s.iloc[-1])
        ret20 = float(s.iloc[-1] / s.iloc[-21] - 1.0) if len(s) > 20 else 0.0
        ret60 = float(s.iloc[-1] / s.iloc[-61] - 1.0) if len(s) > 60 else 0.0
        vol60 = float(s.pct_change().tail(60).std())
        ann_vol = vol60 * np.sqrt(252)
        ma120 = float(s.tail(120).mean()) if len(s) >= 120 else float(s.mean())
        above_ma120 = close >= ma120
        snap[code] = {
            "code": code, "name": name, "role": role, "group": grp,
            "close": close, "ret20": ret20, "ret60": ret60,
            "vol60": vol60, "ann_vol": ann_vol, "ma120": ma120,
            "above_ma120": above_ma120,
        }

    hmm_regime = _compute_hmm_regime(piv, latest_day)
    hrp_live = _compute_hrp_live(piv, snap, latest_day)
    risk_gauge = _compute_risk_gauge(piv, latest_day)
    return {
        "as_of": latest_day,
        "etfs": snap,
        "hmm_regime": hmm_regime,
        "hrp_live": hrp_live,
        "risk_gauge": risk_gauge,
    }


def compute_live_allocation(scheme_id: str, capital: float = 1_000_000.0) -> dict:
    """计算指定方案今日各资产实时目标权重与参考买入金额/手数。"""
    if scheme_id not in SCHEMES:
        scheme_id = "core_balanced"
    market = cached("alloc-etf-snap", 300, _load_recent_etfs)
    etfs = market["etfs"]
    hmm_regime = market["hmm_regime"]
    hrp_live = market["hrp_live"]
    risk_gauge = market["risk_gauge"]
    rows = []

    def add_etf(code: str, weight: float, note: str = ""):
        info = etfs.get(code)
        if not info or weight <= 0:
            return
        amt = capital * weight
        shares = int((amt / info["close"]) // 100) * 100 if info["close"] > 0 else 0
        rows.append({
            "code": code, "name": info["name"], "role": info["role"], "group": info["group"],
            "weight": weight, "amount": amt, "close": info["close"], "shares": shares,
            "ann_vol": info["ann_vol"], "ret60": info["ret60"],
            "trend": "站上120日线" if info["above_ma120"] else "低于120日线",
            "note": note, "is_stock_sleeve": False, "href": None,
        })

    def add_stock_sleeve(
        weight: float,
        note: str,
        code: str = "五项基本面组合",
        name: str = "A股五项基本面组合引擎",
        ann_vol: float = 0.145,
        href: str = "/alpha-rules",
        trend: str = "前往实证选股页扫描",
    ):
        rows.append({
            "code": code, "name": name, "role": "进攻核心", "group": "STOCK_ALPHA",
            "weight": weight, "amount": capital * weight, "close": None, "shares": None,
            "ann_vol": ann_vol, "ret60": None, "trend": trend,
            "note": note, "is_stock_sleeve": True, "href": href,
        })

    if scheme_id == "hmm_regime_adaptive":
        hw = hmm_regime["weights"]
        probs = hmm_regime["probs"]
        state_note = (
            f"当前主态：{hmm_regime['state']}（顺风 {probs['顺风态']*100:.1f}% / "
            f"均衡 {probs['均衡态']*100:.1f}% / 防守 {probs['防守态']*100:.1f}%）"
        )
        add_stock_sleeve(
            hw["A股选股"],
            f"HMM 宏观概率平滑核定股票核心权重 · {state_note}",
            code="五项基本面组合",
            name="A股五项基本面组合（可替换为静活双核）",
            href="/alpha-rules",
        )
        add_etf("518880", hw["黄金"], "HMM 宏观择态动态黄金防守锚")
        add_etf("513100", hw["美股"] * 0.5, "HMM 宏观择态美股科技出海")
        add_etf("513500", hw["美股"] * 0.5, "HMM 宏观择态美股大盘出海")
        add_etf("511010", hw["国债"], "HMM 宏观择态利率债防守仓")
    elif scheme_id == "dual_core_nn_balanced":
        add_stock_sleeve(
            0.225,
            "股票核心静态一半：中大盘低波 + 低换手现金流红利 + 持续红利 + 毛利质量低应计 + F分价值",
            code="五项基本面组合",
            name="A股五项基本面组合（静态半核）",
            ann_vol=0.145,
            href="/alpha-rules#alpha-live",
            trend="前往实证选股页扫描",
        )
        add_stock_sleeve(
            0.225,
            "股票核心活态一半：残差门控 + 时序 1D-CNN + GRU 三小神经网络集成，与五项基本面相关性约 0.58",
            code="小神经网络选股",
            name="三小神经网络活态选股引擎（活态半核）",
            ann_vol=0.224,
            href="/alpha-rules#adaptive-ml",
            trend="查看最新 25 只候选名单",
        )
        add_etf("518880", 0.20, "滞胀与信用避险锚")
        add_etf("513100", 0.10, "全球科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        if "511260" in etfs:
            add_etf("511260", 0.10, "长久期国债防守")
            add_etf("511010", 0.10, "中久期国债防守")
        else:
            add_etf("511010", 0.20, "国债利率防守")
    elif scheme_id == "hrp_graph_12y":
        for code, wt in sorted(hrp_live["weights"].items(), key=lambda kv: -kv[1]):
            if code == "510300":
                tag = "Ward 层次聚类 + 递归二分（A股权益簇，可替换为五项基本面/双核选股）"
            elif code in HRP_BOND_CODES:
                tag = f"Ward 层次聚类 + 递归二分（债券合计上限 45%，当前 {hrp_live['bond_total']*100:.1f}%）"
            else:
                tag = "Ward 层次聚类 + 递归二分逆方差配权"
            add_etf(code, wt, tag)
    elif scheme_id == "core_balanced":
        add_stock_sleeve(0.45, "中大盘低波(25%)+低换手现金流红利(25%)+持续红利(15%)+毛利质量低应计(20%)+F分价值(15%)")
        add_etf("518880", 0.20, "滞胀与信用避险锚")
        add_etf("513100", 0.10, "全球科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        if "511260" in etfs:
            add_etf("511260", 0.10, "长久期国债防守")
            add_etf("511010", 0.10, "中久期国债防守")
        else:
            add_etf("511010", 0.20, "国债利率防守")
    elif scheme_id == "quadrant_permanent":
        add_etf("510880", 0.25, "A股高息价值象限")
        add_etf("518880", 0.25, "黄金避险象限")
        add_etf("513100", 0.125, "美国科技象限")
        add_etf("513500", 0.125, "美国大盘象限")
        add_etf("511010", 0.25, "国债利率防守象限")
    elif scheme_id == "core_aggressive":
        add_stock_sleeve(0.55, "A股五项基本面组合选股引擎")
        add_etf("518880", 0.20, "黄金避险锚")
        add_etf("513100", 0.10, "美国科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        add_etf("511010", 0.10, "国债安全垫")
    elif scheme_id == "core_defensive_rp":
        # 实时逆波风险平价（五项基本面组合估算年化波动 14.5% 对应日波 0.0091）
        items = [
            ("STOCK", 0.0091),
            ("518880", max(etfs["518880"]["vol60"], 0.0018)),
            ("511010", max(etfs["511010"]["vol60"], 0.0018)),
            ("513100", max(etfs["513100"]["vol60"], 0.0018)),
            ("513030", max(etfs["513030"]["vol60"], 0.0018)),
        ]
        inv = np.array([1.0 / v for _, v in items])
        w = inv / inv.sum()
        w = np.minimum(w, 0.40)
        w = w / w.sum()
        add_stock_sleeve(float(w[0]), "按60日波动倒数动态核定风险预算")
        add_etf("518880", float(w[1]), "逆波风险平价")
        add_etf("511010", float(w[2]), "逆波风险平价（上限40%）")
        add_etf("513100", float(w[3]), "逆波风险平价")
        add_etf("513030", float(w[4]), "逆波风险平价")
    elif scheme_id == "global_rp_trend":
        grp_order = ("CN_EQ", "GL_EQ", "GOLD", "COMM", "BOND", "CB")
        grp_vols, grp_members = {}, {}
        for grp in grp_order:
            members = [c for c, info in etfs.items() if info["group"] == grp]
            if not members:
                continue
            inv = np.array([1.0 / max(etfs[c]["vol60"], 0.0018) for c in members])
            inv = inv / inv.sum()
            grp_vols[grp] = max(float(sum(w_i * etfs[c]["vol60"] for c, w_i in zip(members, inv))), 0.0022)
            grp_members[grp] = list(zip(members, inv))
        g_inv = {g: 1.0 / v for g, v in grp_vols.items()}
        s_inv = sum(g_inv.values())
        g_w = {g: v / s_inv for g, v in g_inv.items()}
        if g_w.get("BOND", 0.0) > 0.35:
            ex = g_w["BOND"] - 0.35
            g_w["BOND"] = 0.35
            rest = [g for g in g_w if g != "BOND"]
            s_r = sum(g_w[g] for g in rest)
            for g in rest:
                g_w[g] += ex * (g_w[g] / s_r)
        raw_w = {}
        safe_extra = 0.0
        for g, gw in g_w.items():
            for c, w_i in grp_members[g]:
                bw = gw * float(w_i)
                if g in ("BOND", "GOLD"):
                    raw_w[c] = raw_w.get(c, 0.0) + bw
                else:
                    mult = 1.0 if etfs[c]["above_ma120"] else 0.55
                    raw_w[c] = raw_w.get(c, 0.0) + bw * mult
                    safe_extra += bw * (1.0 - mult)
        bonds = [c for c, _ in grp_members.get("BOND", [])]
        golds = [c for c, _ in grp_members.get("GOLD", [])]
        for c in bonds:
            raw_w[c] = raw_w.get(c, 0.0) + safe_extra * 0.70 / len(bonds)
        for c in golds:
            raw_w[c] = raw_w.get(c, 0.0) + safe_extra * 0.30 / len(golds)
        tot = sum(raw_w.values()) or 1.0
        for c, wt in sorted(raw_w.items(), key=lambda kv: -kv[1]):
            tag = "趋势正常" if etfs[c]["above_ma120"] else "破120日线温和减仓"
            if etfs[c]["group"] in ("BOND", "GOLD"):
                tag = "避险与再平衡底座"
            add_etf(c, wt / tot, tag)

    rows.sort(key=lambda r: -r["weight"])
    return {
        "scheme_id": scheme_id,
        "scheme": SCHEMES[scheme_id],
        "as_of": market["as_of"],
        "capital": capital,
        "rows": rows,
        "all_schemes": SCHEMES,
        "etf_count": len(etfs),
        "risk_gauge": risk_gauge,
        "hmm_regime": hmm_regime,
        "hrp_summary": {
            "as_of": hrp_live["as_of"],
            "window_days": hrp_live["window_days"],
            "bond_total": hrp_live["bond_total"],
            "cluster_order": hrp_live["cluster_order"],
        },
    }
