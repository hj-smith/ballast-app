# -*- coding: utf-8 -*-
r"""Ballast 生产级月度 AI 选股自动推理与半年/季度滚动重训主控模块（零未来函数）。

架构分工（充分利用本机双环境）：
  - 主控层（`.venv`）：严格 T−2 因果特征提取（38F + 12×5 序列 + 四支柱 + G6 图壳 + M7 微结构 + PA4 单季加速 +
    ValBoom_Eq3 景气共振 + Kronos 120D 因果窗口）、LightGBM + Ridge 季度重训/推理、公式集成、快照归档与增量库维护；
  - GPU 层（`G:\Claude\PANA_NA\env_ml\Scripts\python.exe`，可由 `BALLAST_ML_PYTHON` 覆盖）：
    在 RTX 3090 上执行 Kronos-small BF16 嵌入提取、AI6 五神经网络（38F）、多模态 63F（`r108a`）、
    四代 52F Kronos-MASTER 与 TabICLv2 三种子零梯度推理，季度到期自动滚动重训并落盘权重。
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import tempfile
import time
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from invest.modules.allocation import signal_history
from invest.modules.backtest import multi_year as my

STD_ROOT = Path(os.environ.get("BALLAST_STD_ROOT", r"N:\投资系统\数据\std"))
BACKTEST_ROOT = Path(os.environ.get("BALLAST_BACKTEST_ROOT", r"N:\投资系统\数据\回测"))
MODEL_ROOT = Path(os.environ.get("BALLAST_AI_MODEL_ROOT", r"N:\投资系统\数据\模型\ai_stock_pool"))
AI_POOL_PATH = BACKTEST_ROOT / "ai_stock_pool_monthly.parquet"

ALPHA_MAX_SNAP_PATH = BACKTEST_ROOT / "alpha_max_valboom_live_snapshot.json"
NN_V2_SNAP_PATH = BACKTEST_ROOT / "nn_v2_live_snapshot.json"
NN_V4_KM_SNAP_PATH = BACKTEST_ROOT / "nn_v4_km_live_snapshot.json"

TRAIN_BASE_ROOT = Path(os.environ.get("BALLAST_TRAIN_BASE_ROOT", r"N:\投资系统\数据\模型\训练底座"))
SCRATCH_V2_CACHE = Path(os.environ.get("BALLAST_V2_CACHE", str(TRAIN_BASE_ROOT / "nn_v2_opt")))
SCRATCH_V4_CACHE = Path(os.environ.get("BALLAST_V4_CACHE", str(TRAIN_BASE_ROOT / "nn_v4_e2e")))
KRONOS_REPO_PATH = Path(os.environ.get("BALLAST_KRONOS_REPO", str(TRAIN_BASE_ROOT / "kronos_repo")))
ML_PYTHON_PATH = Path(os.environ.get("BALLAST_ML_PYTHON", r"G:\Claude\PANA_NA\env_ml\Scripts\python.exe"))
GPU_RUNNER_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "run_ai_stock_gpu.py"
LONG_ASSETS_PATH = STD_ROOT / "other_assets" / "long_horizon_extended.parquet"

BJ = timezone(timedelta(hours=8))

CS34_NAMES = [
    "roe", "roa", "gpa", "delta_roe", "ocf_ni", "fcf_a", "accruals", "asset_growth",
    "leverage", "f_score", "ep", "bp", "fcf_yield", "div_12m", "div_3y", "div_blend",
    "div_streak", "ret_20d", "ret_60d", "ret_120d", "ret_240d_ex20", "vol_20d", "vol_60d",
    "vol_120d", "vol_ratio", "down_vol_60d", "skew_60d", "max_ret_20d", "turn_20d",
    "turn_ratio", "price_pos_240d", "path_eff_60d", "beta_120d", "idio_vol_60d",
]


# ---------------------------------------------------------------------------
# 1. 通用横截面排名与正交工具（100% 对齐封存实验）
# ---------------------------------------------------------------------------


def half_tag_for(d: date) -> str:
    """每半年（1月/7月）重训标签，与 19 年回测 `% 6 == 0` 节奏 100% 一致。"""
    return f"{d.year}H{1 if d.month <= 6 else 2}"


def quarter_tag_for(d: date) -> str:
    """每季度（1/4/7/10月）重拟合 Kronos 因果 PCA/探针标签。"""
    q = (d.month - 1) // 3 + 1
    return f"{d.year}Q{q}"


def rank_z_tiefix(arr: np.ndarray, min_valid: int = 20) -> np.ndarray:
    """100% 排列不变并列均秩标准化（与 Alpha-Max `ValBoom_TieFix_Eq3` 一致）。"""
    a = np.asarray(arr, dtype=np.float64)
    out = np.full(len(a), np.nan, dtype=np.float64)
    ok = np.isfinite(a)
    n = int(ok.sum())
    if n < min_valid:
        return out
    rk = rankdata(a[ok], method="average")
    pct = (rk - 0.5) / n
    z = (pct - 0.5) * 3.4641016151377544
    out[ok] = z
    return out


def _cs_rank_sym(x: np.ndarray, *, keep_nan: bool = False) -> np.ndarray:
    out = np.full_like(x, np.nan if keep_nan else 0.0, dtype=np.float32)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n < 20:
        return out
    vals = x[ok]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    out[ok] = ((ranks / max(n - 1, 1)) * 2.0 - 1.0).astype(np.float32)
    return out


def _cs_rank_z_f32(v: np.ndarray, min_valid: int = 5) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float32)
    fin = np.isfinite(v)
    n = int(fin.sum())
    if n < min_valid:
        return out
    rk = rankdata(v[fin], method="average")
    pct = (rk - 0.5) / n
    out[fin] = ((pct - 0.5) * 3.4641016).astype(np.float32)
    return out


def _orthogonalize_size_ind(y: np.ndarray, mcap_z: np.ndarray, ind_arr: np.ndarray) -> np.ndarray:
    out = np.full_like(y, np.nan, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(mcap_z)
    if int(ok.sum()) < 30:
        return out
    idx_ok = np.where(ok)[0]
    yv = y[idx_ok].astype(np.float64)
    mv = mcap_z[idx_ok].astype(np.float64)
    inds = ind_arr[idx_ok]
    uniq, counts = np.unique(inds, return_counts=True)
    cols = [np.ones(len(idx_ok), dtype=np.float64), mv - np.mean(mv)]
    for u, c in zip(uniq, counts):
        if c >= 5:
            cols.append((inds == u).astype(np.float64))
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    out[idx_ok] = yv - X @ coef
    return out


def _rolling_mean(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).mean().to_numpy(dtype=np.float64)


def _rolling_std(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).std().to_numpy(dtype=np.float64)


def _rolling_var(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).var().to_numpy(dtype=np.float64)


def _rolling_max(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).max().to_numpy(dtype=np.float64)


def _rolling_min(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).min().to_numpy(dtype=np.float64)


def _nan_wsum(pairs: list[tuple[float, np.ndarray]]) -> np.ndarray:
    num = np.zeros_like(pairs[0][1], dtype=np.float64)
    den = np.zeros_like(pairs[0][1], dtype=np.float64)
    for wt, arr in pairs:
        ok = np.isfinite(arr)
        num += np.where(ok, wt * arr, 0.0)
        den += np.where(ok, wt, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 1e-8, num / den, np.nan)


# ---------------------------------------------------------------------------
# 2. 持久化历史月度特征库引导 + 已到期 60 日标签自动回填
# ---------------------------------------------------------------------------


def history_features_path(model_root: Path | None = None) -> Path:
    return (model_root or MODEL_ROOT) / "history_monthly_features.npz"


def kronos_history_path(model_root: Path | None = None) -> Path:
    return (model_root or MODEL_ROOT) / "kronos_embeddings_recent.npz"


def ensure_history_features_store(model_root: Path | None = None) -> Path:
    """若持久化特征库不存在，一次性从已校验的 20 年研究缓存标准化引导为按日期/代码对齐的独立库。"""
    hp = history_features_path(model_root)
    if hp.is_file():
        return hp

    ds_p = SCRATCH_V2_CACHE / "dataset_20y.npz"
    kg_p = SCRATCH_V4_CACHE / "kronos_and_graph_features_20y.npz"
    m7_p = SCRATCH_V4_CACHE / "ohlcv_microstructure_7f_20y.npz"
    pa_p = SCRATCH_V4_CACHE / "pit_q_accel_4f_20y.npz"
    missing = [str(p) for p in (ds_p, kg_p, m7_p, pa_p) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"无法初始化历史特征库，缺少上游特征文件：{missing}")

    ds = np.load(ds_p, allow_pickle=True)
    kg = np.load(kg_p, allow_pickle=True)
    m7 = np.load(m7_p, allow_pickle=True)
    pa = np.load(pa_p, allow_pickle=True)

    day_idx = ds["day_idx"].astype(np.int32)
    sec_idx = ds["sec_idx"].astype(np.int32)
    end60 = ds["end60"].astype(np.int32)
    days_str = np.asarray([str(x) for x in ds["days_str"]], dtype="<U10")
    codes_all = np.asarray([str(x).zfill(6) for x in ds["codes"]], dtype="<U6")
    inds_all = np.asarray([str(x) for x in ds["industries"]], dtype="<U16")

    rebal_dates = days_str[day_idx]
    n_days_hist = len(days_str)
    end60_dates = np.where(end60 < n_days_hist, days_str[np.minimum(end60, n_days_hist - 1)], "9999-12-31").astype("<U10")
    row_codes = codes_all[sec_idx]
    row_inds = inds_all[sec_idx]

    # 对齐 Kronos(8F) + Graph(6F)
    kg_key = kg["day_idx"].astype(np.int64) * 100000 + kg["sec_idx"].astype(np.int64)
    m_key = day_idx.astype(np.int64) * 100000 + sec_idx.astype(np.int64)
    order = np.argsort(kg_key)
    kg_sorted = kg_key[order]
    pos = np.searchsorted(kg_sorted, m_key)
    pos_clip = np.minimum(pos, len(kg_sorted) - 1)
    hit = (pos < len(kg_sorted)) & (kg_sorted[pos_clip] == m_key)
    hit_idx = order[pos_clip]

    G6 = np.zeros((len(day_idx), 6), dtype=np.float32)
    K6 = np.zeros((len(day_idx), 6), dtype=np.float32)
    K_p20 = np.zeros(len(day_idx), dtype=np.float32)
    K_p60 = np.zeros(len(day_idx), dtype=np.float32)
    G6[hit] = np.nan_to_num(kg["G_feat"][hit_idx[hit]].astype(np.float32), nan=0.0)
    K6[hit] = np.nan_to_num(kg["K_pca"][hit_idx[hit]].astype(np.float32), nan=0.0)
    K_p20[hit] = np.nan_to_num(kg["K_probe_20"][hit_idx[hit]].astype(np.float32), nan=0.0)
    K_p60[hit] = np.nan_to_num(kg["K_probe_60"][hit_idx[hit]].astype(np.float32), nan=0.0)

    M7 = np.nan_to_num(m7["M7"].astype(np.float32), nan=0.0)
    PA4 = np.column_stack([
        np.nan_to_num(pa[k][day_idx, sec_idx].astype(np.float32), nan=0.0)
        for k in ("d2_rev_q", "d2_gm_q", "d2_ocfm_q", "d2_npm_q")
    ])

    hp.parent.mkdir(parents=True, exist_ok=True)
    tmp = hp.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        rebal_dates=rebal_dates,
        end60_dates=end60_dates,
        codes=row_codes,
        industries=row_inds,
        mcap_yi=ds["mcap_yi"].astype(np.float32),
        X38=np.nan_to_num(ds["X"].astype(np.float32), nan=0.0),
        S=np.nan_to_num(ds["S"].astype(np.float32), nan=0.0),
        G6=G6,
        K6=K6,
        K_p20=K_p20,
        K_p60=K_p60,
        M7=M7,
        PA4=PA4,
        y60_raw=ds["y60_raw"].astype(np.float32),
        y60_neut=ds["y60_neut"].astype(np.float32),
    )
    os.replace(tmp, hp)
    return hp


def _backfill_matured_labels(hp: Path, last_day: date) -> int:
    """自动回填历史库中尚未有 60 日标签但截至 `last_day` 已满 61 个交易日的月份（严格零泄漏）。"""
    with np.load(hp, allow_pickle=True) as z:
        data = {k: z[k].copy() for k in z.files}
    rebal_dates = data["rebal_dates"].astype(str)
    y60_neut = data["y60_neut"].astype(np.float32)

    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    cal_str = [d.strftime("%Y-%m-%d") for d in cal]
    cal_pos = {s: i for i, s in enumerate(cal_str)}
    last_str = last_day.isoformat()
    last_pos = int(cal.searchsorted(pd.Timestamp(last_day), side="right")) - 1

    # 补齐 y20_neut / end20_dates 字段（支持 20 日独立 Kronos 探针）
    n_tot = len(rebal_dates)
    if "y20_neut" not in data:
        data["y20_neut"] = np.full(n_tot, np.nan, dtype=np.float32)
    if "end20_dates" not in data:
        data["end20_dates"] = np.full(n_tot, "9999-12-31", dtype="<U10")
    y20_neut = data["y20_neut"]

    # 找出存在缺失 y60_neut（满 61 日）或缺失 y20_neut（满 21 日）的月份
    pending_dates = []
    for d_str in sorted(set(rebal_dates.tolist())):
        pos_d = cal_pos.get(d_str)
        if pos_d is None:
            continue
        m = rebal_dates == d_str
        need60 = (pos_d + 61 <= last_pos) and bool(np.all(~np.isfinite(y60_neut[m])))
        need20 = (pos_d + 21 <= last_pos) and bool(np.all(~np.isfinite(y20_neut[m])))
        if need60 or need20:
            pending_dates.append((d_str, pos_d, need60, need20))

    if not pending_dates:
        return 0

    min_d = cal_str[min(p for _, p, _, _ in pending_dates)]
    # 前推足够预热期（至少覆盖 60 日事前波动率与 _load_recent_stock_panel 120 交易日硬门槛，避免 2/3 月首期回填报错）
    panel_start = min(date.fromisoformat(min_d) - timedelta(days=110), last_day - timedelta(days=230))
    panel = _load_recent_stock_panel(panel_start, last_day)
    p_days = panel["days"]
    p_codes = [str(c).zfill(6) for c in panel["codes"]]
    code_to_j = {c: j for j, c in enumerate(p_codes)}
    p_day_pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(p_days)}
    adj_o = panel["adj_open"]
    adj_c = panel["adj_close"]
    ret1 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = adj_c[1:] / adj_c[:-1] - 1.0
    ret1 = np.where(np.abs(ret1) < 0.35, ret1, np.nan)
    vol60 = _rolling_std(ret1, 60)

    filled_months = 0
    for d_str, _, need60, need20 in pending_dates:
        ti = p_day_pos.get(d_str)
        if ti is None:
            continue
        t_buy = ti + 1
        row_ix = np.where(rebal_dates == d_str)[0]
        r_codes = data["codes"][row_ix].astype(str)
        r_inds = data["industries"][row_ix].astype(str)
        r_mcap = data["mcap_yi"][row_ix].astype(np.float64)
        mc_z = _cs_rank_sym(np.log(np.where(r_mcap > 0.1, r_mcap * 1e8, np.nan))).astype(np.float64)

        def _calc_horizon_y(h_days: int) -> tuple[np.ndarray, np.ndarray, str] | None:
            t_sell = ti + 1 + h_days
            if t_sell >= len(p_days):
                return None
            end_str = p_days[t_sell].strftime("%Y-%m-%d")
            if end_str > last_str:
                return None
            y_raw = np.full(len(row_ix), np.nan, dtype=np.float32)
            v60_vec = np.full(len(row_ix), 0.025, dtype=np.float64)
            for k, c in enumerate(r_codes):
                j = code_to_j.get(c)
                if j is None:
                    continue
                pb = adj_o[t_buy, j]
                ps = adj_o[t_sell, j]
                if not np.isfinite(ps):
                    sub = adj_c[t_buy : t_sell + 1, j]
                    ok_s = sub[np.isfinite(sub) & (sub > 0)]
                    ps = float(ok_s[-1]) if len(ok_s) > 0 else np.nan
                if np.isfinite(pb) and np.isfinite(ps) and pb > 0 and ps > 0:
                    y_raw[k] = np.float32(np.clip(ps / pb - 1.0, -0.85, 3.0))
                if np.isfinite(vol60[ti, j]):
                    v60_vec[k] = float(vol60[ti, j])
            if not np.any(np.isfinite(y_raw)):
                return None
            v_floor = np.maximum(v60_vec, 0.012)
            y_adj = (y_raw.astype(np.float64) - np.nanmedian(y_raw)) / v_floor
            y_orth = _orthogonalize_size_ind(y_adj, mc_z, r_inds)
            return y_raw, _cs_rank_sym(y_orth, keep_nan=True), end_str

        changed = False
        if need60:
            res60 = _calc_horizon_y(60)
            if res60 is not None:
                data["y60_raw"][row_ix] = res60[0]
                data["y60_neut"][row_ix] = res60[1]
                data["end60_dates"][row_ix] = res60[2]
                changed = True
        if need20:
            res20 = _calc_horizon_y(20)
            if res20 is not None:
                data["y20_neut"][row_ix] = res20[1]
                data["end20_dates"][row_ix] = res20[2]
                changed = True
        if changed:
            filled_months += 1

    if filled_months > 0:
        tmp = hp.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        os.replace(tmp, hp)
    return filled_months


def _append_month_to_history(
    hp: Path,
    rebal_date_str: str,
    codes: np.ndarray,
    industries: np.ndarray,
    mcap_yi: np.ndarray,
    X38: np.ndarray,
    S: np.ndarray,
    G6: np.ndarray,
    K6: np.ndarray,
    K_p20: np.ndarray,
    K_p60: np.ndarray,
    M7: np.ndarray,
    PA4: np.ndarray,
) -> bool:
    """幂等追加当月特征至持久化历史库（若该 `rebal_date_str` 已存在则跳过，避免重复）。"""
    with np.load(hp, allow_pickle=True) as z:
        if rebal_date_str in set(z["rebal_dates"].astype(str).tolist()):
            return False
        existing = {k: z[k].copy() for k in z.files}

    n = len(codes)
    new_chunk = {
        "rebal_dates": np.full(n, rebal_date_str, dtype="<U10"),
        "end60_dates": np.full(n, "9999-12-31", dtype="<U10"),
        "codes": codes.astype("<U6"),
        "industries": industries.astype("<U16"),
        "mcap_yi": mcap_yi.astype(np.float32),
        "X38": X38.astype(np.float32),
        "S": S.astype(np.float32),
        "G6": G6.astype(np.float32),
        "K6": K6.astype(np.float32),
        "K_p20": K_p20.astype(np.float32),
        "K_p60": K_p60.astype(np.float32),
        "M7": M7.astype(np.float32),
        "PA4": PA4.astype(np.float32),
        "y60_raw": np.full(n, np.nan, dtype=np.float32),
        "y60_neut": np.full(n, np.nan, dtype=np.float32),
        "end20_dates": np.full(n, "9999-12-31", dtype="<U10"),
        "y20_neut": np.full(n, np.nan, dtype=np.float32),
    }
    n_old = len(existing["rebal_dates"])
    if "end20_dates" not in existing:
        existing["end20_dates"] = np.full(n_old, "9999-12-31", dtype="<U10")
    if "y20_neut" not in existing:
        existing["y20_neut"] = np.full(n_old, np.nan, dtype=np.float32)
    merged = {k: np.concatenate([existing[k], new_chunk[k]], axis=0) for k in new_chunk}
    tmp = hp.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **merged)
    os.replace(tmp, hp)
    return True


def _append_kronos_embedding_history(
    khp: Path,
    rebal_date_str: str,
    H_cur: np.ndarray,
    hp: Path,
    max_months: int = 60,
) -> None:
    """增量累积最近 60 个月的 Kronos embedding（并同步对齐回填后的 `y60_neut` / `end60_dates`）。"""
    if H_cur.ndim != 2 or H_cur.shape[1] < 64:
        return
    with np.load(hp, allow_pickle=True) as hz:
        h_dates = hz["rebal_dates"].astype(str).copy()
        h_end60 = hz["end60_dates"].astype(str).copy()
        h_y60 = hz["y60_neut"].astype(np.float32).copy()
        h_end20 = hz["end20_dates"].astype(str).copy() if "end20_dates" in hz.files else np.full(len(h_dates), "9999-12-31", dtype="<U10")
        h_y20 = hz["y20_neut"].astype(np.float32).copy() if "y20_neut" in hz.files else np.full(len(h_dates), np.nan, dtype=np.float32)

    if khp.is_file():
        with np.load(khp, allow_pickle=True) as kz:
            old_dates = kz["rebal_dates"].astype(str).copy()
            old_H = kz["H"].copy()
        if rebal_date_str in set(old_dates.tolist()):
            H_all = old_H
            d_all = old_dates
        else:
            H_all = np.concatenate([old_H, H_cur.astype(np.float16)], axis=0)
            d_all = np.concatenate([old_dates, np.full(len(H_cur), rebal_date_str, dtype="<U10")], axis=0)
    else:
        H_all = H_cur.astype(np.float16)
        d_all = np.full(len(H_cur), rebal_date_str, dtype="<U10")

    uniq = sorted(set(d_all.tolist()))
    if len(uniq) > max_months:
        keep_set = set(uniq[-max_months:])
        km = np.isin(d_all, list(keep_set))
        H_all = H_all[km]
        d_all = d_all[km]

    # 同步每行的 end60_dates / y60_neut 与 end20_dates / y20_neut（按同月顺序严格对应）
    end60_out = np.full(len(d_all), "9999-12-31", dtype="<U10")
    y60_out = np.full(len(d_all), np.nan, dtype=np.float32)
    end20_out = np.full(len(d_all), "9999-12-31", dtype="<U10")
    y20_out = np.full(len(d_all), np.nan, dtype=np.float32)
    for d in sorted(set(d_all.tolist())):
        km = np.where(d_all == d)[0]
        hm = np.where(h_dates == d)[0]
        if len(km) == len(hm):
            end60_out[km] = h_end60[hm]
            y60_out[km] = h_y60[hm]
            end20_out[km] = h_end20[hm]
            y20_out[km] = h_y20[hm]

    khp.parent.mkdir(parents=True, exist_ok=True)
    tmp = khp.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        H=H_all,
        rebal_dates=d_all,
        end60_dates=end60_out,
        y60_neut=y60_out,
        end20_dates=end20_out,
        y20_neut=y20_out,
    )
    os.replace(tmp, khp)


# ---------------------------------------------------------------------------
# 3. 单月严格 T−2 因果特征面板构建（仅扫近 450 自然日，秒级完成）
# ---------------------------------------------------------------------------


def _load_recent_stock_panel(start_day: date, end_day: date) -> dict[str, Any]:
    """加载 `[start_day, end_day]` 全市场无幸存者偏差日线复权面板（复用 `multi_year` 口径）。"""
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    days = cal[(cal >= pd.Timestamp(start_day)) & (cal <= pd.Timestamp(end_day))]
    if len(days) < 120:
        raise RuntimeError(f"区间 {start_day}..{end_day} 有效交易日仅 {len(days)} 天，不足以计算特征")

    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec[
        sec["instrument_type"].eq("STOCK")
        & sec["exchange"].isin(["SSE", "SZSE"])
        & sec["board"].isin(["MAIN", "CHINEXT", "STAR"])
    ].sort_values("valid_from")
    ids = pd.Index(sorted(sec["security_id"].unique()), name="security_id")
    meta = sec.drop_duplicates("security_id", keep="last").set_index("security_id").reindex(ids)

    start_yr = str(start_day.year)
    bar_files = sorted(
        str(p) for p in (STD_ROOT / "daily_bars").glob("year=*/*.parquet")
        if p.parent.name.split("=")[-1] >= start_yr
    )
    with closing(duckdb.connect(config={"threads": 4})) as db:
        bars = db.execute(
            """SELECT security_id, trading_date, open, high, low, close, volume, amount
               FROM read_parquet(?)
               WHERE trading_date BETWEEN ? AND ?""",
            [bar_files, start_day.isoformat(), end_day.isoformat()],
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

    actions = my._load_actions()
    act_in = actions[actions["security_id"].isin(ids) & (actions["ex_date"] >= days[0]) & (actions["ex_date"] <= days[-1])]
    grouped = act_in.groupby(["ex_date", "security_id"])[["cash", "shares", "paid"]].sum().reset_index()
    ar = days.searchsorted(grouped["ex_date"])
    ac = ids.get_indexer(grouped["security_id"])
    valid_a = (ar >= 0) & (ar < len(days)) & (ac >= 0) & (days[np.clip(ar, 0, len(days) - 1)] == grouped["ex_date"].to_numpy())
    ar, ac, g = ar[valid_a], ac[valid_a], grouped.loc[valid_a]

    pre = prev_close[ar, ac]
    ref_p = (pre - g["cash"].to_numpy() + g["paid"].to_numpy()) / (1.0 + g["shares"].to_numpy())
    good = (pre > 0) & (ref_p > 0)
    jumps = np.ones(shape, dtype=np.float64)
    jumps[ar[good], ac[good]] = pre[good] / ref_p[good]
    cum_adj = np.cumprod(jumps, axis=0)
    adj_close = raw_close * cum_adj
    adj_open = np.where(tradable, open_p, np.nan) * cum_adj
    adj_high = np.where(seen, high_p, np.nan) * cum_adj
    adj_low = np.where(seen, low_p, np.nan) * cum_adj

    ind_map = {}
    if my.INDUSTRY_MAP_PATH.exists():
        sw = pd.read_csv(my.INDUSTRY_MAP_PATH, dtype=str)
        c_col = "证券代码" if "证券代码" in sw.columns else ("code" if "code" in sw.columns else sw.columns[0])
        i_col = "industry" if "industry" in sw.columns else sw.columns[1]
        ind_map = dict(zip(sw[c_col].str.zfill(6), sw[i_col]))
    industries = np.array([ind_map.get(str(c).zfill(6), "其他") for c in meta["code"]], dtype=object)

    div_12m, div_3y, div_streak = my._build_dividend_panels(actions, days, ids, raw_close)

    return {
        "days": days, "ids": ids, "codes": meta["code"].astype(str).str.zfill(6).to_numpy(),
        "names": meta["name"].astype(str).to_numpy(), "industries": industries, "actions": actions,
        "open": open_p, "high": high_p, "low": low_p, "close": raw_close,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "vol": vol, "amt": amt, "tradable": tradable, "eligible": eligible, "age": age,
        "div_12m": div_12m, "div_3y": div_3y, "div_streak": div_streak,
    }


def _load_pit_fin_df_recent(end_day: date, lookback_years: int = 4) -> pd.DataFrame:
    """加载近 `lookback_years` 年严格 PIT 财务长表（`scope = '合并'` 且 `available_at <= end_day 15:00+08:00`）。"""
    min_yr = end_day.year - lookback_years
    fin_files = sorted(
        str(p) for p in (STD_ROOT / "financials").rglob("*.parquet")
        if not p.parent.name.startswith("year=") or int(p.parent.name.split("=")[-1]) >= min_yr
    )
    if not fin_files:
        raise FileNotFoundError(f"未找到财务标准表：{STD_ROOT / 'financials'}")
    cutoff_ts = f"{end_day.isoformat()} 15:00:00+08:00"
    items = (
        "revenue", "cost_of_goods_sold", "net_income_parent", "operating_cash_flow",
        "capital_expenditure", "total_assets", "total_liabilities", "equity_parent",
        "share_capital_amount", "eps_basic",
    )
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            f"""SELECT security_id,
                       report_date,
                       available_at,
                       CAST(available_at AT TIME ZONE 'Asia/Shanghai' AS DATE) AS avail_day,
                       version_seen_at,
                       pit_evidence,
                       accounting_standard,
                       source,
                       std_item,
                       CAST(value AS DOUBLE) AS val,
                       asset_class
                FROM read_parquet(?)
                WHERE scope = '合并'
                  AND value IS NOT NULL
                  AND available_at IS NOT NULL
                  AND available_at <= CAST(? AS TIMESTAMPTZ)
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
            [fin_files, cutoff_ts],
        ).df()
    df["report_date"] = pd.to_datetime(df["report_date"]).dt.normalize()
    df["avail_day"] = pd.to_datetime(df["avail_day"]).dt.normalize()
    return df


def _compute_pit_q_accel_at_day(
    fin_df: pd.DataFrame,
    target_day: pd.Timestamp,
    ids: pd.Index,
    is_financial: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """严格按 Round #24 口径在 `target_day` 计算 4 项单季加速度 (`d2_rev_q, d2_gm_q, d2_ocfm_q, d2_npm_q`)。"""
    n_sec = len(ids)
    sid_to_j = {s: j for j, s in enumerate(ids)}
    need = ("revenue", "cost_of_goods_sold", "operating_cash_flow", "net_income_parent")
    sub = fin_df[fin_df["std_item"].isin(need) & (fin_df["avail_day"] < target_day)].copy()
    sub["j"] = sub["security_id"].map(sid_to_j)
    sub = sub.dropna(subset=["j"])
    sub["j"] = sub["j"].astype(np.int32)
    sub = sub.sort_values("avail_day").drop_duplicates(["j", "report_date", "std_item"], keep="first")
    sub = sub[sub["report_date"].dt.month.isin([3, 6, 9, 12])].copy()
    sub["q_num"] = (sub["report_date"].dt.month // 3).astype(np.int8)
    sub["q_idx"] = (sub["report_date"].dt.year * 4 + (sub["q_num"] - 1)).astype(np.int32)

    piv = sub.pivot(index=["j", "q_idx", "q_num"], columns="std_item", values="val").reset_index()
    piv = piv.sort_values(["j", "q_idx"]).reset_index(drop=True)
    if piv.empty:
        z = np.full(n_sec, np.nan, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy()

    j_arr = piv["j"].to_numpy(np.int32)
    q_arr = piv["q_idx"].to_numpy(np.int32)
    qn_arr = piv["q_num"].to_numpy(np.int8)
    key_to_row = {int(j) * 100000 + int(q): idx for idx, (j, q) in enumerate(zip(j_arr, q_arr))}

    def gcol(nm: str) -> np.ndarray:
        return piv[nm].to_numpy(np.float64) if nm in piv.columns else np.full(len(piv), np.nan)

    rev_y, cogs_y, ocf_y, ni_y = gcol("revenue"), gcol("cost_of_goods_sold"), gcol("operating_cash_flow"), gcol("net_income_parent")
    n_r = len(piv)
    rev_q = np.full(n_r, np.nan)
    cogs_q = np.full(n_r, np.nan)
    ocf_q = np.full(n_r, np.nan)
    ni_q = np.full(n_r, np.nan)

    for idx in range(n_r):
        if qn_arr[idx] == 1:
            rev_q[idx], cogs_q[idx], ocf_q[idx], ni_q[idx] = rev_y[idx], cogs_y[idx], ocf_y[idx], ni_y[idx]
        else:
            prev = key_to_row.get(int(j_arr[idx]) * 100000 + int(q_arr[idx] - 1))
            if prev is not None:
                rev_q[idx] = rev_y[idx] - rev_y[prev]
                cogs_q[idx] = cogs_y[idx] - cogs_y[prev]
                ocf_q[idx] = ocf_y[idx] - ocf_y[prev]
                ni_q[idx] = ni_y[idx] - ni_y[prev]

    with np.errstate(divide="ignore", invalid="ignore"):
        gm_q = np.where(rev_q > 1e6, (rev_q - cogs_q) / rev_q, np.nan)
        ocfm_q = np.where(rev_q > 1e6, ocf_q / rev_q, np.nan)
        npm_q = np.where(rev_q > 1e6, ni_q / rev_q, np.nan)

    d2_rev = np.full(n_sec, np.nan, dtype=np.float64)
    d2_gm = np.full(n_sec, np.nan, dtype=np.float64)
    d2_ocfm = np.full(n_sec, np.nan, dtype=np.float64)
    d2_npm = np.full(n_sec, np.nan, dtype=np.float64)

    # 每只股票取截至 target_day 已披露的最新一期季报
    latest_rows = piv.groupby("j", sort=False).tail(1)
    for idx in latest_rows.index:
        j = int(j_arr[idx])
        q = int(q_arr[idx])
        r1 = key_to_row.get(j * 100000 + (q - 1))
        r4 = key_to_row.get(j * 100000 + (q - 4))
        r5 = key_to_row.get(j * 100000 + (q - 5))
        if r1 is None or r4 is None or r5 is None:
            continue
        if np.isfinite(rev_q[idx]) and np.isfinite(rev_q[r4]) and rev_q[r4] > 1e6 and np.isfinite(rev_q[r1]) and np.isfinite(rev_q[r5]) and rev_q[r5] > 1e6:
            g0 = np.clip(rev_q[idx] / rev_q[r4] - 1.0, -0.9, 5.0)
            g1 = np.clip(rev_q[r1] / rev_q[r5] - 1.0, -0.9, 5.0)
            d2_rev[j] = g0 - g1
        if not bool(is_financial[j]):
            if np.all(np.isfinite([gm_q[idx], gm_q[r4], gm_q[r1], gm_q[r5]])):
                d2_gm[j] = (gm_q[idx] - gm_q[r4]) - (gm_q[r1] - gm_q[r5])
            if np.all(np.isfinite([ocfm_q[idx], ocfm_q[r4], ocfm_q[r1], ocfm_q[r5]])):
                d2_ocfm[j] = (ocfm_q[idx] - ocfm_q[r4]) - (ocfm_q[r1] - ocfm_q[r5])
        if np.all(np.isfinite([npm_q[idx], npm_q[r4], npm_q[r1], npm_q[r5]])):
            d2_npm[j] = (npm_q[idx] - npm_q[r4]) - (npm_q[r1] - npm_q[r5])
    return d2_rev, d2_gm, d2_ocfm, d2_npm


def _build_four_pillars_scores(p: dict[str, Any], fin: dict[str, Any]) -> np.ndarray:
    """精确复现 `round11_allsec_audit_rectify.build_scores`（无价格上限，ZERO-TQ）。"""
    adj = pd.DataFrame(p["adj_close"])
    ret = adj.pct_change(fill_method=None)
    amt_trad = np.where(p["tradable"], p["amt"], 0.0)
    amt20 = pd.DataFrame(amt_trad).rolling(20).mean().to_numpy()
    vol120 = ret.rolling(120).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        turn_daily = np.where(fin["shares_raw"] > 0, p["vol"] / fin["shares_raw"], np.nan)
    turn20 = pd.DataFrame(turn_daily).rolling(20).mean().to_numpy()

    non_fin = (~fin["is_financial"])[None, :]
    div_blend = 0.5 * p["div_12m"] + 0.5 * p["div_3y"]
    raw_base = p["eligible"] & (p["age"] >= 240) & (p["close"] >= 2.0) & (amt20 >= 5_000_000)
    amt_pct = my._cs_rank(amt20, raw_base)
    mcap_pct = my._cs_rank(fin["mktcap"], raw_base)
    univ_all = (
        raw_base & (amt_pct >= 0.30) & (mcap_pct >= 0.30) & (fin["ep"] > 0.0)
        & ((~non_fin) | ((fin["ocf_ni"] > 0.50) & (fin["leverage"] < 0.78)))
    )

    p1_val = _nan_wsum([
        (0.40, my._cs_rank_cash(div_blend, univ_all)),
        (0.35, my._cs_rank_cash(fin["fcf_yield"], univ_all)),
        (0.25, my._cs_rank_cash(fin["ep"], univ_all)),
    ])
    p2_qual = _nan_wsum([
        (0.40, my._cs_rank_cash(fin["gpa"], univ_all)),
        (0.30, my._cs_rank_cash(fin["fcf_a"], univ_all)),
        (0.30, my._cs_rank_cash(-fin["accruals"], univ_all)),
    ])
    p3_roe = _nan_wsum([
        (0.55, my._cs_rank_cash(fin["delta_roe"], univ_all)),
        (0.45, my._cs_rank_cash(fin["roe"], univ_all)),
    ])
    p4_lowr = _nan_wsum([
        (0.55, my._cs_rank_cash(-vol120, univ_all)),
        (0.45, my._cs_rank_cash(-turn20, univ_all)),
    ])
    return _nan_wsum([(0.30, p1_val), (0.25, p2_qual), (0.15, p3_roe), (0.30, p4_lowr)])


def build_live_month_features(last_day: date) -> dict[str, Any]:
    """在截断日 `last_day`（严格 `<= T−2`）计算全套 AI 选股所需特征包。"""
    start_day = last_day - timedelta(days=560)
    p = _load_recent_stock_panel(start_day, last_day)
    fin_df = _load_pit_fin_df_recent(last_day, lookback_years=4)

    # STRICT ZERO-TQ：绝不使用端尾腾讯股本快照
    orig_loader = my._load_tencent_shares_by_dt
    my._load_tencent_shares_by_dt = lambda as_of="": []
    try:
        fin = my._build_clean_financial_panels(
            p["days"], p["ids"], p["close"], p["industries"],
            codes=p["codes"], actions=p["actions"], fin_df=fin_df,
        )
    finally:
        my._load_tencent_shares_by_dt = orig_loader

    days: pd.DatetimeIndex = p["days"]
    t = len(days) - 1
    adj_c = p["adj_close"]
    adj_o = p["adj_open"]
    adj_h = p["adj_high"]
    adj_l = p["adj_low"]
    raw_c = p["close"]
    amt = np.where(p["tradable"], p["amt"], 0.0)
    vol_sh = p["vol"]
    eligible = p["eligible"]
    age = p["age"]
    ind_all = p["industries"].astype(str)
    non_fin = (~fin["is_financial"])[None, :]

    ret1 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = adj_c[1:] / adj_c[:-1] - 1.0
    ret1 = np.where(np.abs(ret1) < 0.35, ret1, np.nan)

    mkt_ret = np.nan_to_num(np.nanmedian(np.where(eligible, ret1, np.nan), axis=1), nan=0.0)
    mkt_nav = np.cumprod(1.0 + mkt_ret)

    def lag_ret(k: int) -> np.ndarray:
        out = np.full_like(adj_c, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k:] = adj_c[k:] / adj_c[:-k] - 1.0
        return out

    ret_5d = lag_ret(5)
    ret_20d = lag_ret(20)
    ret_60d = lag_ret(60)
    ret_120d = lag_ret(120)
    ret_240d_ex20 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_240d_ex20[240:] = adj_c[220:-20] / adj_c[:-240] - 1.0

    vol_20d = _rolling_std(ret1, 20)
    vol_60d = _rolling_std(ret1, 60)
    vol_120d = _rolling_std(ret1, 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = vol_20d / np.where(vol_120d > 1e-6, vol_120d, np.nan)

    neg_ret = np.where(ret1 < 0, ret1, 0.0)
    down_vol_60d = np.sqrt(_rolling_mean(neg_ret ** 2, 60))
    skew_60d = pd.DataFrame(ret1).rolling(60, min_periods=30).skew().to_numpy(dtype=np.float64)
    max_ret_20d = _rolling_max(ret1, 20)

    amt_20d = _rolling_mean(amt, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        turn_daily = np.where(fin["shares_raw"] > 0, vol_sh / fin["shares_raw"], np.nan)
    turn_20d = _rolling_mean(turn_daily, 20)
    turn_120d = _rolling_mean(turn_daily, 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        turn_ratio = turn_20d / np.where(turn_120d > 1e-6, turn_120d, np.nan)

    hi_240 = _rolling_max(adj_h, 240)
    lo_240 = _rolling_min(adj_l, 240)
    with np.errstate(divide="ignore", invalid="ignore"):
        price_pos_240d = (adj_c - lo_240) / np.where((hi_240 - lo_240) > 1e-6, hi_240 - lo_240, np.nan)

    abs_diff = np.abs(np.diff(adj_c, axis=0, prepend=np.nan))
    path_sum_60 = pd.DataFrame(abs_diff).rolling(60, min_periods=30).sum().to_numpy(dtype=np.float64)
    net_move_60 = np.full_like(adj_c, np.nan)
    net_move_60[60:] = np.abs(adj_c[60:] - adj_c[:-60])
    with np.errstate(divide="ignore", invalid="ignore"):
        path_eff_60d = net_move_60 / np.where(path_sum_60 > 1e-6, path_sum_60, np.nan)

    bm_m = pd.Series(mkt_ret).rolling(120, min_periods=60).mean().to_numpy()[:, None]
    bm_v = pd.Series(mkt_ret).rolling(120, min_periods=60).var().to_numpy()[:, None]
    r_m = _rolling_mean(ret1, 120)
    cov_rm = _rolling_mean((ret1 - r_m) * (mkt_ret[:, None] - bm_m), 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_120d = np.clip(cov_rm / np.where(bm_v > 1e-8, bm_v, np.nan), -1.0, 3.5)
    resid = ret1 - np.nan_to_num(beta_120d, nan=1.0) * mkt_ret[:, None]
    idio_vol_60d = _rolling_std(resid, 60)

    gpa_med = np.nanmedian(fin["gpa"], axis=1, keepdims=True)
    f_score = (
        (fin["roa"] > 0).astype(np.float64)
        + (fin["fcf_a"] > 0).astype(np.float64)
        + (fin["delta_roe"] > 0).astype(np.float64)
        + (fin["ocf_ni"] > 1.0).astype(np.float64)
        + (fin["leverage"] < 0.60).astype(np.float64)
        + (fin["asset_growth"] < 0.20).astype(np.float64)
        + (fin["gpa"] > gpa_med).astype(np.float64)
    )
    f_score = np.where(np.isfinite(fin["roa"]) & np.isfinite(fin["gpa"]), f_score, np.nan)
    div_blend = 0.5 * p["div_12m"] + 0.5 * p["div_3y"]

    mkt_vol_60d = pd.Series(mkt_ret).rolling(60, min_periods=20).std().to_numpy() * np.sqrt(252.0)
    mkt_trend_120d = pd.Series(mkt_nav).pct_change(120).to_numpy()
    mkt_dd_240d = mkt_nav / pd.Series(mkt_nav).rolling(240, min_periods=20).max().to_numpy() - 1.0
    cs_disp_20d = np.nanstd(np.where(eligible, ret_20d, np.nan), axis=1)

    feature_mats = {
        "roe": fin["roe"], "roa": fin["roa"], "gpa": fin["gpa"], "delta_roe": fin["delta_roe"],
        "ocf_ni": fin["ocf_ni"], "fcf_a": fin["fcf_a"], "accruals": fin["accruals"],
        "asset_growth": fin["asset_growth"], "leverage": fin["leverage"], "f_score": f_score,
        "ep": fin["ep"], "bp": fin["bp"], "fcf_yield": fin["fcf_yield"],
        "div_12m": p["div_12m"], "div_3y": p["div_3y"], "div_blend": div_blend,
        "div_streak": p["div_streak"].astype(np.float64),
        "ret_20d": ret_20d, "ret_60d": ret_60d, "ret_120d": ret_120d, "ret_240d_ex20": ret_240d_ex20,
        "vol_20d": vol_20d, "vol_60d": vol_60d, "vol_120d": vol_120d, "vol_ratio": vol_ratio,
        "down_vol_60d": down_vol_60d, "skew_60d": skew_60d, "max_ret_20d": max_ret_20d,
        "turn_20d": turn_20d, "turn_ratio": turn_ratio, "price_pos_240d": price_pos_240d,
        "path_eff_60d": path_eff_60d, "beta_120d": beta_120d, "idio_vol_60d": idio_vol_60d,
    }

    # ANTI-MICRO-CAP CLEAN POOL（与 build_dataset_20y.py 100% 同口径）
    raw_base = eligible & (age >= 240) & (raw_c >= 2.0) & np.isfinite(amt_20d) & (amt_20d >= 5_000_000.0) & np.isfinite(adj_c) & (adj_c > 0)
    mcap_pct = my._cs_rank(fin["mktcap"], raw_base)
    amt_pct = my._cs_rank(amt_20d, raw_base)
    clean_pool = (
        raw_base
        & (mcap_pct >= 0.40)
        & (amt_pct >= 0.35)
        & (fin["ep"] > 0.0)
        & ((~non_fin) | ((fin["ocf_ni"] > 0.35) & (fin["leverage"] < 0.80)))
    )
    sec_idx = np.where(clean_pool[t])[0]
    m = len(sec_idx)
    if m < 80:
        raise RuntimeError(f"截至 {last_day.isoformat()} 洁净反微盘候选池仅 {m} 只（要求 >= 80 只）")

    # 1) X38 & S(12, 5)
    X38 = np.zeros((m, 38), dtype=np.float32)
    for k, fn in enumerate(CS34_NAMES):
        X38[:, k] = _cs_rank_sym(feature_mats[fn][t, sec_idx])
    X38[:, 34] = np.float32(np.clip(np.nan_to_num(mkt_vol_60d[t], nan=0.22), 0.05, 0.80))
    X38[:, 35] = np.float32(np.clip(np.nan_to_num(mkt_trend_120d[t], nan=0.0), -0.60, 1.20))
    X38[:, 36] = np.float32(np.clip(np.nan_to_num(cs_disp_20d[t], nan=0.10), 0.02, 0.50))
    X38[:, 37] = np.float32(np.clip(np.nan_to_num(mkt_dd_240d[t], nan=0.0), -0.75, 0.0))

    S = np.zeros((m, 12, 5), dtype=np.float32)
    for step in range(12):
        tt = t - (11 - step) * 20
        if tt < 20:
            continue
        mkt_r20 = mkt_nav[tt] / max(mkt_nav[tt - 20], 1e-9) - 1.0
        S[:, step, 0] = _cs_rank_sym(ret_20d[tt, sec_idx])
        S[:, step, 1] = _cs_rank_sym(vol_20d[tt, sec_idx])
        S[:, step, 2] = _cs_rank_sym(turn_20d[tt, sec_idx])
        S[:, step, 3] = _cs_rank_sym(ret_20d[tt, sec_idx] - mkt_r20)
        S[:, step, 4] = _cs_rank_sym(price_pos_240d[tt, sec_idx])

    # 2) 四支柱基本面分
    sc_allsec = _build_four_pillars_scores(p, fin)
    a4_raw = sc_allsec[t, sec_idx]
    a4_z = rank_z_tiefix(a4_raw)

    # 3) 4 项严格 PIT 单季加速度 (PA4)
    d2_rev_all, d2_gm_all, d2_ocfm_all, d2_npm_all = _compute_pit_q_accel_at_day(
        fin_df, days[t], p["ids"], fin["is_financial"]
    )
    PA4 = np.column_stack([
        np.nan_to_num(d2_rev_all[sec_idx], nan=0.0),
        np.nan_to_num(d2_gm_all[sec_idx], nan=0.0),
        np.nan_to_num(d2_ocfm_all[sec_idx], nan=0.0),
        np.nan_to_num(d2_npm_all[sec_idx], nan=0.0),
    ]).astype(np.float32)

    # 4) 行业景气估值共振 ValBoom_Eq3（精确 1e-9 并列均秩）
    cut5 = max(t - 5, 0)
    r60_s5 = np.full(m, np.nan)
    r120_s5 = np.full(m, np.nan)
    if cut5 >= 60:
        r60_raw = adj_c[cut5, sec_idx] / np.where(adj_c[cut5 - 60, sec_idx] > 0, adj_c[cut5 - 60, sec_idx], np.nan) - 1.0
        r60_s5 = np.where(np.abs(r60_raw) < 5.0, r60_raw, np.nan)
    if cut5 >= 120:
        r120_raw = adj_c[cut5, sec_idx] / np.where(adj_c[cut5 - 120, sec_idx] > 0, adj_c[cut5 - 120, sec_idx], np.nan) - 1.0
        r120_s5 = np.where(np.abs(r120_raw) < 8.0, r120_raw, np.nan)
    qrev_v = d2_rev_all[sec_idx]
    ind_t = ind_all[sec_idx]
    u_inds = [u for u in np.unique(ind_t) if int((ind_t == u).sum()) >= 5]
    i_mom, i_val, i_rev = {}, {}, {}
    for u in u_inds:
        mu = ind_t == u
        i_mom[u] = float(np.nanmedian(0.5 * r60_s5[mu] + 0.5 * r120_s5[mu]))
        i_val[u] = float(np.nanmedian(a4_raw[mu]))
        i_rev[u] = float(np.nanmedian(qrev_v[mu]))
    ivb_eq = np.full(m, np.nan)
    latest_ind_scores: dict[str, dict[str, float]] = {}
    if len(u_inds) >= 5:
        zm = rank_z_tiefix(np.round(np.array([i_mom[u] for u in u_inds]), 9), min_valid=5)
        zv = rank_z_tiefix(np.round(np.array([i_val[u] for u in u_inds]), 9), min_valid=5)
        zr = rank_z_tiefix(np.round(np.array([i_rev[u] for u in u_inds]), 9), min_valid=5)
        for idx_u, u in enumerate(u_inds):
            mu = ind_t == u
            s_u = float(np.round((np.nan_to_num(zm[idx_u]) + np.nan_to_num(zv[idx_u]) + np.nan_to_num(zr[idx_u])) / 3.0, 9))
            ivb_eq[mu] = s_u
            latest_ind_scores[str(u)] = {
                "valboom_eq3": round(s_u, 3),
                "z_mom": round(float(np.nan_to_num(zm[idx_u])), 3),
                "z_val": round(float(np.nan_to_num(zv[idx_u])), 3),
                "z_rev": round(float(np.nan_to_num(zr[idx_u])), 3),
            }
    ind_vb_eq3 = rank_z_tiefix(np.round(ivb_eq, 9))

    # 5) 6 维行业龙头领涨 & 大类壳相关图特征 (G6) + 牛市单参数状态
    ma60 = _rolling_mean(adj_c, 60)
    above_ma60 = np.where(np.isfinite(ma60), (adj_c > ma60).astype(np.float64), np.nan)
    mc_yi = (fin["mktcap"][t, sec_idx] / 1e8).astype(np.float32)

    r20_cur = np.clip(ret_20d[t, sec_idx], -0.85, 4.0)
    r5_cur = np.clip(ret_5d[t, sec_idx], -0.85, 4.0)
    ab60_cur = above_ma60[t, sec_idx]
    lead20_gap = np.full(m, np.nan)
    lead5_gap = np.full(m, np.nan)
    ind_br = np.full(m, np.nan)
    for u in np.unique(ind_t):
        im = np.where(ind_t == u)[0]
        if len(im) < 3:
            continue
        top3 = im[np.argsort(-mc_yi[im])[:3]]
        lead20_gap[im] = float(np.nanmean(r20_cur[top3])) - r20_cur[im]
        lead5_gap[im] = float(np.nanmean(r5_cur[top3])) - r5_cur[im]
        ind_br[im] = float(np.nanmean(ab60_cur[im]))

    # 大类资产收益（优先读取带实时 ETF 尾段的大类面板，防原表停更后牛市标记永久冻结；海外资产已做 T-1 滞后对齐）
    c_gold = np.full(m, np.nan)
    c_us = np.full(m, np.nan)
    tb = np.full(m, np.nan)
    is_bull = False
    la = None
    try:
        from invest.modules.allocation import adaptive_20y as _a20
        la = _a20._load_extended_panel()["full"].copy()
    except Exception:
        la = None
    if la is None and LONG_ASSETS_PATH.is_file():
        la = pd.read_parquet(LONG_ASSETS_PATH)
        if "trading_date" in la.columns:
            la = la.set_index(pd.to_datetime(la["trading_date"]).dt.normalize())
        elif "date" in la.columns:
            la = la.set_index(pd.to_datetime(la["date"]).dt.normalize())
        else:
            la.index = pd.to_datetime(la.index).normalize()
        la = la[~la.index.duplicated(keep="last")].sort_index()
        for oc in ("sp500_cny_tr", "gold_cny_tr"):
            if oc in la.columns:
                la[oc] = la[oc].shift(1).bfill()
    if la is not None and not la.empty:
        la = la.loc[la.index <= pd.Timestamp(last_day)]
        aligned = la.reindex(days).ffill()
        r_gold = aligned["gold_cny_tr"].pct_change().to_numpy(dtype=np.float64) if "gold_cny_tr" in aligned else np.full(len(days), np.nan)
        r_us = aligned["sp500_cny_tr"].pct_change().to_numpy(dtype=np.float64) if "sp500_cny_tr" in aligned else np.full(len(days), np.nan)
        r_hs300 = aligned["hs300_tri"].pct_change().to_numpy(dtype=np.float64) if "hs300_tri" in aligned else mkt_ret

        t0_w = max(1, t - 119)
        R_win = ret1[t0_w : t + 1, sec_idx]
        g_win = r_gold[t0_w : t + 1]
        u_win = r_us[t0_w : t + 1]
        h_win = r_hs300[t0_w : t + 1]

        def _vcorr(R: np.ndarray, b: np.ndarray) -> np.ndarray:
            ok_b = np.isfinite(b)
            R_sub, b_sub = R[ok_b], b[ok_b]
            if len(b_sub) < 30:
                return np.full(R.shape[1], np.nan)
            valid = np.isfinite(R_sub)
            cnt = valid.sum(axis=0)
            R0 = np.where(valid, R_sub, 0.0)
            rm = R0.sum(axis=0) / np.maximum(cnt, 1)
            bm = (b_sub[:, None] * valid).sum(axis=0) / np.maximum(cnt, 1)
            dR = np.where(valid, R_sub - rm[None, :], 0.0)
            dB = np.where(valid, b_sub[:, None] - bm[None, :], 0.0)
            cov = (dR * dB).sum(axis=0)
            den = np.sqrt((dR * dR).sum(axis=0) * (dB * dB).sum(axis=0))
            return np.where((cnt >= 40) & (den > 1e-12), cov / np.maximum(den, 1e-12), np.nan)

        c_gold = _vcorr(R_win, g_win)
        c_us = _vcorr(R_win, u_win)
        dn = np.isfinite(h_win) & (h_win < -0.01)
        if int(dn.sum()) >= 8:
            R_dn, h_dn = R_win[dn], h_win[dn]
            val = np.isfinite(R_dn)
            cnt = val.sum(axis=0)
            num = np.where(val, R_dn * h_dn[:, None], 0.0).sum(axis=0)
            den = np.where(val, (h_dn * h_dn)[:, None], 0.0).sum(axis=0)
            tb = np.where((cnt >= 6) & (den > 1e-12), num / np.maximum(den, 1e-12), np.nan)

        if "hs300_tri" in aligned:
            hs_s = aligned["hs300_tri"].ffill().bfill()
            hs_ma60 = hs_s.rolling(60, min_periods=30).mean()
            hs_ma120 = hs_s.rolling(120, min_periods=60).mean()
            r300 = hs_s.pct_change().fillna(0.0)
            rv_p = (r300.clip(lower=0.0) ** 2).ewm(halflife=10).mean()
            rv_m = (r300.clip(upper=0.0) ** 2).ewm(halflife=10).mean()
            rsv = (rv_p - rv_m) / (rv_p + rv_m + 1e-12)
            bull_s = ((hs_s > hs_ma60) & (hs_s > hs_ma120) & (rsv > 0.10)).shift(1).fillna(False)
            is_bull = bool(bull_s.iloc[t])

    G6 = np.column_stack([
        _cs_rank_z_f32(lead20_gap),
        _cs_rank_z_f32(lead5_gap),
        _cs_rank_z_f32(ind_br),
        _cs_rank_z_f32(c_gold),
        _cs_rank_z_f32(c_us),
        _cs_rank_z_f32(tb),
    ]).astype(np.float32)

    # 牛市上行 Beta（120D，大盘上涨日回归斜率）
    t0_b = max(1, t - 119)
    R_b = ret1[t0_b : t + 1, sec_idx]
    m_b = mkt_ret[t0_b : t + 1]
    up = np.isfinite(m_b) & (m_b > 0.0)
    beta_up = np.full(m, np.nan)
    if int(up.sum()) >= 15:
        Ru, mu = R_b[up], m_b[up]
        val = np.isfinite(Ru)
        cnt = val.sum(axis=0)
        mv = np.where(val, mu[:, None], 0.0).sum(axis=0) / np.maximum(cnt, 1)
        rv = np.where(val, Ru, 0.0).sum(axis=0) / np.maximum(cnt, 1)
        dR = np.where(val, Ru - rv[None, :], 0.0)
        dM = np.where(val, mu[:, None] - mv[None, :], 0.0)
        den = (dM * dM).sum(axis=0)
        beta_up = np.where((cnt >= 15) & (den > 1e-10), (dR * dM).sum(axis=0) / np.maximum(den, 1e-10), np.nan)

    # 6) 7 维日内/隔夜 OHLCV 微结构特征 (M7)
    O, H, L, C = adj_o, adj_h, adj_l, adj_c
    V = np.where((vol_sh > 0) & np.isfinite(vol_sh), vol_sh, np.nan)
    valid_bar = np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (O > 0) & (C > 0) & (H > L) & np.isfinite(V)
    C_prev = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    valid_ret = valid_bar & np.isfinite(C_prev) & (C_prev > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_on = np.where(valid_ret, np.log(O / C_prev), np.nan)
        r_id = np.where(valid_bar, np.log(C / O), np.nan)
        r_on = np.where(np.abs(r_on) < 0.22, r_on, np.nan)
        r_id = np.where(np.abs(r_id) < 0.22, r_id, np.nan)
    diff_io = r_id - r_on
    f_tow = _rolling_mean(diff_io, 20)
    atow_d = np.where(np.isfinite(r_on) & np.isfinite(r_id), ((r_on < 0) & (r_id > 0)).astype(float) - ((r_on > 0) & (r_id < 0)).astype(float), np.nan)
    f_atow = _rolling_mean(atow_d, 20)
    v_on, v_id = _rolling_var(r_on, 20), _rolling_var(r_id, 20)
    f_ovs = -v_on / (v_on + v_id + 1e-8)
    hl = H - L
    with np.errstate(divide="ignore", invalid="ignore"):
        f_ier = _rolling_mean(np.where(valid_bar & (hl > 1e-8), (C - O) / hl, np.nan), 20)
        ln_c = np.where(valid_bar, np.log(C), np.nan)
        eta = np.where(valid_bar, 0.5 * (np.log(H) + np.log(L)), np.nan)
        ln_c_prev = np.vstack([np.full((1, C.shape[1]), np.nan), ln_c[:-1]])
        eta_prev = np.vstack([np.full((1, C.shape[1]), np.nan), eta[:-1]])
        ar_prod = (ln_c_prev - eta_prev) * (ln_c_prev - eta)
        f_ar = -_rolling_mean(np.where(np.isfinite(ar_prod), 2.0 * np.sqrt(np.maximum(ar_prod, 0.0)), np.nan), 20)
        v_ma20 = _rolling_mean(V, 20)
        vw_d = np.where(np.isfinite(diff_io) & np.isfinite(V) & (v_ma20 > 0), np.clip(V / v_ma20, 0.0, 5.0) * diff_io, np.nan)
        f_vw_iod = _rolling_mean(vw_d, 20)
        f_usr = _rolling_mean(np.where(valid_bar & (hl > 1e-8), ((np.minimum(O, C) - L) - (H - np.maximum(O, C))) / hl, np.nan), 20)

    M7 = np.column_stack([
        _cs_rank_z_f32(mat[t, sec_idx])
        for mat in (f_tow, f_atow, f_ovs, f_ier, f_ar, f_vw_iod, f_usr)
    ]).astype(np.float32)

    # 7) Kronos 120D 因果 K 线窗口（局地锚定 close[t]，零未来复权泄漏）
    win_len = 120
    t_st = max(0, t - win_len + 1)
    l_act = t - t_st + 1
    o_w = adj_o[t_st : t + 1, sec_idx].T.astype(np.float32)
    h_w = adj_h[t_st : t + 1, sec_idx].T.astype(np.float32)
    l_w = adj_l[t_st : t + 1, sec_idx].T.astype(np.float32)
    c_w = adj_c[t_st : t + 1, sec_idx].T.astype(np.float32)
    v_w = np.nan_to_num(vol_sh[t_st : t + 1, sec_idx].T.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    a_w = np.nan_to_num(amt[t_st : t + 1, sec_idx].T.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c_df = pd.DataFrame(c_w.T).ffill().bfill().fillna(1.0).to_numpy(dtype=np.float32).T
    o_w = np.where(np.isfinite(o_w) & (o_w > 0), o_w, c_df)
    h_w = np.where(np.isfinite(h_w) & (h_w > 0), h_w, c_df)
    l_w = np.where(np.isfinite(l_w) & (l_w > 0), l_w, c_df)
    c_w = np.where(np.isfinite(c_w) & (c_w > 0), c_w, c_df)
    anchor = np.maximum(c_w[:, -1:], 1e-6)
    kw = np.stack([o_w / anchor, h_w / anchor, l_w / anchor, c_w / anchor, v_w, a_w], axis=-1)

    stamp_all = np.zeros((len(days), 5), dtype=np.float32)
    stamp_all[:, 2] = days.weekday.to_numpy(dtype=np.float32)
    stamp_all[:, 3] = days.day.to_numpy(dtype=np.float32)
    stamp_all[:, 4] = days.month.to_numpy(dtype=np.float32)
    if l_act < win_len:
        pad_n = win_len - l_act
        kw = np.concatenate([np.repeat(kw[:, :1, :], pad_n, axis=1), kw], axis=1)
        st_win = np.concatenate([np.repeat(stamp_all[t_st : t_st + 1], pad_n, axis=0), stamp_all[t_st : t + 1]], axis=0)
    else:
        st_win = stamp_all[t_st : t + 1]
    mu_k = kw.mean(axis=1, keepdims=True)
    sd_k = kw.std(axis=1, keepdims=True)
    kronos_windows = np.clip((kw - mu_k) / (sd_k + 1e-5), -5.0, 5.0).astype(np.float32)

    return {
        "last_day": days[t].date().isoformat(),
        "sec_ids": p["ids"].to_numpy()[sec_idx].astype(str),
        "codes": p["codes"][sec_idx].astype(str),
        "names": p["names"][sec_idx].astype(str),
        "industries": ind_t.astype(str),
        "close": raw_c[t, sec_idx].astype(np.float64),
        "mcap_yi": mc_yi,
        "X38": X38,
        "S": S,
        "G6": G6,
        "M7": M7,
        "PA4": PA4,
        "a4_z": a4_z,
        "ind_vb_eq3": ind_vb_eq3,
        "beta_up": beta_up,
        "is_bull": is_bull,
        "latest_ind_scores": latest_ind_scores,
        "kronos_windows": kronos_windows,
        "kronos_stamps": st_win.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 4. LightGBM + Ridge（`.venv` 侧，严格 4 线程，季度落盘）
# ---------------------------------------------------------------------------


def _train_or_infer_lgbm_ridge(
    q_dir: Path,
    hp: Path,
    cutoff_date: str,
    X38_cur: np.ndarray,
    *,
    force_retrain: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    pkl_path = q_dir / "lgbm_ridge_38f.pkl"
    retrained = force_retrain or (not pkl_path.is_file())
    if retrained:
        hz = np.load(hp, allow_pickle=True)
        h_dates = hz["rebal_dates"].astype(str)
        h_end60 = hz["end60_dates"].astype(str)
        y = hz["y60_neut"].astype(np.float32)
        X = np.nan_to_num(hz["X38"].astype(np.float32), nan=0.0)
        ok = (h_dates < cutoff_date) & (h_end60 <= cutoff_date) & np.isfinite(y)
        idx = np.where(ok)[0]
        if len(idx) < 1000:
            raise RuntimeError(f"LightGBM 严格到期训练样本不足（仅 {len(idx)} 行，cutoff={cutoff_date}）")

        cut_ord = pd.Timestamp(cutoff_date).toordinal()
        age_days = np.array([max(cut_ord - pd.Timestamp(d).toordinal(), 0) for d in h_dates[idx]], dtype=np.float64)
        w = np.exp(-np.log(2.0) * age_days / (1260.0 * 365.25 / 252.0))
        w = (w / max(float(w.mean()), 1e-8)).astype(np.float32)

        m_rdg = Ridge(alpha=5000.0)
        m_rdg.fit(X[idx], y[idx], sample_weight=w)

        m_lgb = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=300,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=5.0,
            reg_lambda=20.0,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        m_lgb.fit(X[idx], y[idx], sample_weight=w)
        q_dir.mkdir(parents=True, exist_ok=True)
        tmp = pkl_path.with_suffix(".pkl.tmp")
        with tmp.open("wb") as f:
            pickle.dump({"lgbm": m_lgb, "ridge": m_rdg, "cutoff": cutoff_date}, f)
        os.replace(tmp, pkl_path)
    else:
        with pkl_path.open("rb") as f:
            bundle = pickle.load(f)
        m_lgb, m_rdg = bundle["lgbm"], bundle["ridge"]

    X_te = np.nan_to_num(X38_cur, nan=0.0).astype(np.float32)
    p_lgb = m_lgb.predict(X_te).astype(np.float64)
    p_rdg = m_rdg.predict(X_te).astype(np.float64)
    p_lgb = (p_lgb - p_lgb.mean()) / (p_lgb.std() + 1e-6)
    p_rdg = (p_rdg - p_rdg.mean()) / (p_rdg.std() + 1e-6)
    return p_lgb.astype(np.float32), p_rdg.astype(np.float32), retrained


# ---------------------------------------------------------------------------
# 5. 选股排序打包与 3 份实盘快照刷新
# ---------------------------------------------------------------------------


def _pack_ordered_list(
    scores: np.ndarray,
    feats: dict[str, Any],
    limit: int = 150,
) -> list[dict[str, Any]]:
    order = np.argsort(-np.nan_to_num(scores, nan=-1e9), kind="mergesort")
    out = []
    for i in order[:limit]:
        out.append({
            "sec_id": str(feats["sec_ids"][i]),
            "code": str(feats["codes"][i]),
            "name": str(feats["names"][i]),
            "industry": str(feats["industries"][i]),
            "mcap_yi": round(float(feats["mcap_yi"][i]), 1),
            "score": round(float(scores[i]), 4),
            "close": round(float(feats["close"][i]), 2) if np.isfinite(feats["close"][i]) else 0.0,
        })
    return out


def _pick_top_k_capped(ordered: list[dict[str, Any]], top_k: int, sector_cap: int = 4) -> list[dict[str, Any]]:
    picks = []
    sec_cnt: Counter[str] = Counter()
    for it in ordered:
        ind = it["industry"]
        if sec_cnt[ind] >= sector_cap:
            continue
        sec_cnt[ind] += 1
        picks.append({**it, "rank": len(picks) + 1})
        if len(picks) >= top_k:
            break
    return picks


def _refresh_live_snapshots(
    decision_day: date,
    last_day: date,
    feats: dict[str, Any],
    alpha_max_order: list[dict[str, Any]],
    dual_v2_order: list[dict[str, Any]],
    v4_km_order: list[dict[str, Any]],
    model_quarter: str,
    nn_v2_order: list[dict[str, Any]] | None = None,
) -> list[str]:
    """用最新 AI 选股篮子通过 `signal_history.save_snapshot` 刷新 3 份实盘快照（完整保留历史回测 metrics）。"""
    rebal_str = decision_day.isoformat()
    as_of_str = last_day.isoformat()
    refreshed: list[str] = []

    # 1) alpha_max_valboom_live_snapshot.json (Top-20, cap=4)
    am_top20 = _pick_top_k_capped(alpha_max_order, top_k=20, sector_cap=4)
    am_doc = json.loads(ALPHA_MAX_SNAP_PATH.read_text(encoding="utf-8")) if ALPHA_MAX_SNAP_PATH.is_file() else {}
    am_doc["as_of_rebal_date"] = rebal_str
    am_doc["model_quarter"] = model_quarter
    am_doc["top_industries_now"] = [
        {"industry": k, **v}
        for k, v in sorted(feats["latest_ind_scores"].items(), key=lambda x: -x[1]["valboom_eq3"])[:8]
    ]
    am_doc["picks"] = [
        {
            "code": it["code"],
            "name": it["name"],
            "industry": it["industry"],
            "weight_in_sleeve": round(1.0 / max(len(am_top20), 1), 4),
            "target_weight_total": round(0.565 / max(len(am_top20), 1), 4),
            "mcap_yi": it["mcap_yi"],
            "score": it["score"],
            "close": it["close"],
        }
        for it in am_top20
    ]
    signal_history.save_snapshot(ALPHA_MAX_SNAP_PATH, am_doc)
    refreshed.append(ALPHA_MAX_SNAP_PATH.name)

    # 2) nn_v2_live_snapshot.json (Dual_v2_Neut_Q Top-30, cap=4)
    dv2_top30 = _pick_top_k_capped(dual_v2_order, top_k=30, sector_cap=4)
    dv2_mc = float(np.median([x["mcap_yi"] for x in dv2_top30])) if dv2_top30 else 0.0
    v2_doc = json.loads(NN_V2_SNAP_PATH.read_text(encoding="utf-8")) if NN_V2_SNAP_PATH.is_file() else {"models": {}}
    v2_doc["as_of"] = as_of_str
    v2_doc["rebal_date"] = rebal_str
    v2_doc["model_quarter"] = model_quarter
    v2_doc.setdefault("models", {})["Dual_v2_Neut_Q"] = {
        **(v2_doc.get("models", {}).get("Dual_v2_Neut_Q") or {}),
        "top30_count": len(dv2_top30),
        "top30_median_mcap_yi": round(dv2_mc, 1),
        "top30": [
            {
                "rank": it["rank"],
                "sec_id": it["sec_id"],
                "code": it["code"],
                "name": it["name"],
                "industry": it["industry"],
                "weight": round(1.0 / max(len(dv2_top30), 1), 6),
                "score": it["score"],
                "mcap_yi": it["mcap_yi"],
                "close": it["close"],
            }
            for it in dv2_top30
        ],
    }
    if nn_v2_order:
        nn2_top30 = _pick_top_k_capped(nn_v2_order, top_k=30, sector_cap=4)
        nn2_mc = float(np.median([x["mcap_yi"] for x in nn2_top30])) if nn2_top30 else 0.0
        v2_doc.setdefault("models", {})["NNv2_Neut_Q"] = {
            **(v2_doc.get("models", {}).get("NNv2_Neut_Q") or {}),
            "top30_count": len(nn2_top30),
            "top30_median_mcap_yi": round(nn2_mc, 1),
            "top30": [
                {
                    "rank": it["rank"],
                    "sec_id": it["sec_id"],
                    "code": it["code"],
                    "name": it["name"],
                    "industry": it["industry"],
                    "weight": round(1.0 / max(len(nn2_top30), 1), 6),
                    "score": it["score"],
                    "mcap_yi": it["mcap_yi"],
                    "close": it["close"],
                }
                for it in nn2_top30
            ],
        }
    signal_history.save_snapshot(NN_V2_SNAP_PATH, v2_doc)
    refreshed.append(NN_V2_SNAP_PATH.name)

    # 3) nn_v4_km_live_snapshot.json (Dual_v4_KM_BullOnly05 Top-30, cap=4)
    v4_top30 = _pick_top_k_capped(v4_km_order, top_k=30, sector_cap=4)
    v4_mc = float(np.median([x["mcap_yi"] for x in v4_top30])) if v4_top30 else 0.0
    v4_doc = json.loads(NN_V4_KM_SNAP_PATH.read_text(encoding="utf-8")) if NN_V4_KM_SNAP_PATH.is_file() else {"models": {}}
    v4_doc["as_of"] = as_of_str
    v4_doc["rebal_date"] = rebal_str
    v4_doc["model_quarter"] = model_quarter
    v4_doc["regime"] = "BULL_UP_BETA_05" if feats["is_bull"] else "DEFENSE_BASE_V4_TAB50"
    v4_block = {
        "rebal_date": rebal_str,
        "top30_count": len(v4_top30),
        "top30_median_mcap_yi": round(v4_mc, 1),
        "is_bull_regime": bool(feats["is_bull"]),
        "picks": [
            {
                "rank": it["rank"],
                "code": it["code"],
                "name": it["name"],
                "industry": it["industry"],
                "mcap_yi": it["mcap_yi"],
                "score": it["score"],
                "weight": round(1.0 / max(len(v4_top30), 1), 5),
            }
            for it in v4_top30
        ],
    }
    v4_doc.setdefault("models", {})["Dual_v4_KM_BullOnly05"] = v4_block
    v4_doc["models"]["Dual_v4_KM_3SeedDet"] = v4_block
    v4_doc["models"]["Dual_v2_Live"] = {
        **(v4_doc.get("models", {}).get("Dual_v2_Live") or {}),
        "top30_count": len(dv2_top30),
        "top30_median_mcap_yi": round(dv2_mc, 1),
        "top30": v2_doc["models"]["Dual_v2_Neut_Q"]["top30"],
    }
    signal_history.save_snapshot(NN_V4_KM_SNAP_PATH, v4_doc)
    refreshed.append(NN_V4_KM_SNAP_PATH.name)
    return refreshed


# ---------------------------------------------------------------------------
# 6. 主入口：生成 / 读取当月 AI 选股底池
# ---------------------------------------------------------------------------


def load_ai_pool_row(decision_day: date, pool_path: Path | None = None) -> dict[str, Any] | None:
    """读取指定调仓月已落盘的 AI 选股底池记录；不存在返回 None。"""
    p = pool_path or AI_POOL_PATH
    if not p.is_file():
        return None
    df = pd.read_parquet(p)
    if df.empty:
        return None
    sub = df[df["decision_day"].astype(str) == decision_day.isoformat()]
    if sub.empty:
        return None
    row = sub.iloc[-1].to_dict()
    for col in (
        "alpha_max_order", "dual_v2_order", "v4_km_order",
        "r108a_alpha_order", "r108a_dual_order",
        "online_neural_scores", "online_tabular_scores", "top_industries_now",
    ):
        if isinstance(row.get(col), str):
            row[col] = json.loads(row[col])
    return row


def ensure_monthly_ai_pool(
    decision_day: date,
    last_day: date,
    *,
    force_retrain: bool = False,
    force_recompute: bool = False,
    dry_run: bool = False,
    refresh_snapshots: bool = True,
    pool_path: Path | None = None,
    model_root: Path | None = None,
    ml_python: Path | None = None,
) -> dict[str, Any]:
    """幂等执行当月 AI 选股推理（季度自动重训权重落盘），产出统一 AI 选股底池并刷新实盘快照。

    - 若 `ai_stock_pool_monthly.parquet` 已有 `decision_day` 记录且非 `force_recompute`，直接返回 `up_to_date`；
    - 严格因果约束：`last_day < decision_day`，训练样本仅使用 `end60_date <= last_day`；
    - `dry_run=True` 时不写入生产 `ai_stock_pool_monthly.parquet`、不改写生产历史库、不刷新 3 份线上快照。
    """
    if not (last_day < decision_day):
        raise ValueError(f"严格因果约束：last_day({last_day}) 必须早于 decision_day({decision_day})")

    out_pool = pool_path or AI_POOL_PATH
    m_root = model_root or MODEL_ROOT
    py_ml = ml_python or ML_PYTHON_PATH

    if (not force_recompute) and (not dry_run):
        existing = load_ai_pool_row(decision_day, out_pool)
        if existing is not None:
            return {
                "status": "up_to_date",
                "decision_day": decision_day.isoformat(),
                "last_day": last_day.isoformat(),
                "model_quarter": existing.get("model_quarter"),
                "retrained": False,
                "n_candidates": int(existing.get("n_candidates") or 0),
                "row": existing,
            }

    if not py_ml.is_file():
        raise FileNotFoundError(f"未找到 GPU ML Python 环境：{py_ml}")
    if not GPU_RUNNER_SCRIPT.is_file():
        raise FileNotFoundError(f"未找到 GPU 推理脚本：{GPU_RUNNER_SCRIPT}")

    t0 = time.time()
    h_tag = half_tag_for(decision_day)
    q_tag = quarter_tag_for(decision_day)
    h_dir = m_root / h_tag

    # 1) 历史特征库准备与已到期标签回填
    hp = ensure_history_features_store(m_root)
    khp = kronos_history_path(m_root)
    backfilled = 0 if dry_run else _backfill_matured_labels(hp, last_day)

    # 2) 构建当月严格 T−2 特征包
    t_feat = time.time()
    feats = build_live_month_features(last_day)
    sec_feat = round(time.time() - t_feat, 2)

    # 3) 调用 RTX 3090 子进程执行 Kronos + 5NN + 63F 多模态 + V4 MASTER + TabICLv2
    with tempfile.TemporaryDirectory(prefix="ballast_ai_roll_") as td:
        td_p = Path(td)
        payload_p = td_p / "payload.npz"
        gpu_out_p = td_p / "gpu_out.npz"
        eff_model_root = (td_p / "dry_models") if (dry_run and not (h_dir / "nn_v2_38f.pt").is_file()) else m_root
        eff_q_dir = eff_model_root / q_tag
        np.savez_compressed(
            payload_p,
            X38=feats["X38"],
            S=feats["S"],
            G6=feats["G6"],
            M7=feats["M7"],
            PA4=feats["PA4"],
            kronos_windows=feats["kronos_windows"],
            kronos_stamps=feats["kronos_stamps"],
        )

        cmd = [
            str(py_ml), "-X", "utf8", "-B", str(GPU_RUNNER_SCRIPT),
            "--payload", str(payload_p),
            "--history", str(hp),
            "--model-dir", str(eff_model_root),
            "--half-tag", h_tag,
            "--quarter-tag", q_tag,
            "--cutoff-date", last_day.isoformat(),
            "--kronos-repo", str(KRONOS_REPO_PATH),
            "--out", str(gpu_out_p),
        ]
        if khp.is_file():
            cmd.extend(["--kronos-history", str(khp)])
        if force_retrain:
            cmd.append("--force-retrain")

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
        if proc.returncode != 0:
            raise RuntimeError(
                f"RTX 3090 AI 推理子进程失败（exit={proc.returncode}）：\n"
                f"STDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-1200:]}"
            )
        with np.load(gpu_out_p, allow_pickle=True) as gz:
            gpu_res = {k: gz[k] for k in gz.files}
        gpu_meta = json.loads(str(gpu_res["meta_json"]))

        # 4) `.venv` 侧 LightGBM + Ridge 季度重训/推理（经 189 个 OOS 月实证：3m 相对 6m 的 IC 提升 t=+2.40~+3.02 且 ICIR 最高）
        t_lgb = time.time()
        p_lgbm, p_ridge, lgb_retrained = _train_or_infer_lgbm_ridge(
            eff_q_dir, hp, last_day.isoformat(), feats["X38"], force_retrain=force_retrain
        )
        sec_lgb = round(time.time() - t_lgb, 2)

    # 5) 按官方封存公式精确合成全部 5 路选股排序
    v2_vecs = [
        gpu_res["nn_v2_resgate"], gpu_res["nn_v2_cnn"], gpu_res["nn_v2_gru"],
        gpu_res["nn_v2_master"], gpu_res["nn_v2_tabm"], p_lgbm,
    ]
    ai6 = rank_z_tiefix(np.nanmean(np.vstack([rank_z_tiefix(v) for v in v2_vecs]), axis=0))
    a4 = feats["a4_z"]
    ind_vb = feats["ind_vb_eq3"]
    tab44 = rank_z_tiefix(gpu_res["tabicl_38f_6k"])
    tab50 = rank_z_tiefix(gpu_res["tabicl_50f"])

    def _comb(parts: list[tuple[np.ndarray, float]]) -> np.ndarray:
        acc = np.zeros(len(ai6), dtype=np.float64)
        for v, w in parts:
            acc += w * np.nan_to_num(rank_z_tiefix(v), nan=0.0)
        return rank_z_tiefix(acc)

    # 5a. Alpha-Max（进攻 20 股 / 错峰底池进攻侧）
    strict_ai = _comb([(ai6, 0.60), (tab44, 0.40)])
    score_alpha_max = _comb([(strict_ai, 0.50), (a4, 0.25), (ind_vb, 0.25)])

    # 5b. Dual_v2_Neut_Q（防御 30 股 / 错峰底池防御侧）与 NNv2_Neut_Q（纯三小神经 30 股）
    score_dual_v2 = _comb([(ai6, 0.50), (a4, 0.50)])
    score_nn_v2 = rank_z_tiefix(np.nanmean(np.vstack([rank_z_tiefix(v) for v in v2_vecs[:3]]), axis=0))

    # 5c. 四代 Kronos 双核 + 单参数牛市上行 Beta（Dual_v4_KM_BullOnly05）
    v4_vecs = [gpu_res["v4_fullmaster"], gpu_res["v4_resgate"], gpu_res["v4_gru"], gpu_res["v4_tabm"]]
    v4_part = rank_z_tiefix(np.nanmean(np.vstack([rank_z_tiefix(v) for v in v4_vecs]), axis=0))
    ai4_leg = _comb([(v4_part, 0.70), (tab50, 0.30)])
    s_v4 = _comb([(ai4_leg, 0.50), (a4, 0.50)])
    z_bu = np.nan_to_num(rank_z_tiefix(feats["beta_up"]), nan=0.0)
    score_v4_km = s_v4 + (0.05 * z_bu if feats["is_bull"] else 0.0)

    # 5d. 63F 多模态 12 股双侧（r108a：75% ai6 + 25% mm63_hl5y）
    mm63_vecs = [
        gpu_res["mm63_resgate"], gpu_res["mm63_cnn"], gpu_res["mm63_gru"],
        gpu_res["mm63_master"], gpu_res["mm63_tabm"],
    ]
    ens_mm63 = rank_z_tiefix(np.nanmean(np.vstack([rank_z_tiefix(v) for v in mm63_vecs]), axis=0))
    snn = _comb([(ai6, 0.75), (ens_mm63, 0.25)])
    ml_r108a = _comb([(snn, 0.60), (tab44, 0.40)])
    score_r108a_alpha = _comb([(ml_r108a, 0.50), (a4, 0.25), (ind_vb, 0.25)])
    score_r108a_dual = _comb([(snn, 0.50), (a4, 0.50)])

    # 5e. 在线双专家（神经时序族 vs 表格基础族）
    neural_fam = rank_z_tiefix(np.nanmean(np.vstack([rank_z_tiefix(v) for v in v2_vecs[:5]]), axis=0))
    tabular_fam = rank_z_tiefix(np.nanmean(np.vstack([rank_z_tiefix(p_lgbm), rank_z_tiefix(p_ridge), tab44]), axis=0))

    alpha_max_order = _pack_ordered_list(score_alpha_max, feats, limit=150)
    dual_v2_order = _pack_ordered_list(score_dual_v2, feats, limit=150)
    nn_v2_order = _pack_ordered_list(score_nn_v2, feats, limit=150)
    v4_km_order = _pack_ordered_list(score_v4_km, feats, limit=150)
    r108a_alpha_order = _pack_ordered_list(score_r108a_alpha, feats, limit=150)
    r108a_dual_order = _pack_ordered_list(score_r108a_dual, feats, limit=150)
    online_neural = {str(c): round(float(s), 4) for c, s in zip(feats["codes"], neural_fam) if np.isfinite(s)}
    online_tabular = {str(c): round(float(s), 4) for c, s in zip(feats["codes"], tabular_fam) if np.isfinite(s)}
    top_inds_now = [
        {"industry": k, **v}
        for k, v in sorted(feats["latest_ind_scores"].items(), key=lambda x: -x[1]["valboom_eq3"])[:8]
    ]

    retrained_flag = bool(gpu_meta.get("retrained") or lgb_retrained)
    model_version = f"{h_tag}/{q_tag}"
    row_dict = {
        "decision_day": decision_day.isoformat(),
        "last_day": last_day.isoformat(),
        "model_half": h_tag,
        "model_quarter": model_version,
        "retrained": retrained_flag,
        "device": gpu_meta.get("device", ""),
        "n_candidates": int(len(feats["codes"])),
        "is_bull_regime": bool(feats["is_bull"]),
        "alpha_max_order": alpha_max_order,
        "dual_v2_order": dual_v2_order,
        "v4_km_order": v4_km_order,
        "r108a_alpha_order": r108a_alpha_order,
        "r108a_dual_order": r108a_dual_order,
        "online_neural_scores": online_neural,
        "online_tabular_scores": online_tabular,
        "top_industries_now": top_inds_now,
        "generated_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
    }

    snapshots_refreshed: list[str] = []
    if not dry_run:
        # 追加当月特征与 Kronos embedding 至持久化增量库（以决策调仓日 decision_day 为键，对齐封存历史标签买入/卖出窗口）
        _append_month_to_history(
            hp, decision_day.isoformat(), feats["codes"], feats["industries"], feats["mcap_yi"],
            feats["X38"], feats["S"], feats["G6"], gpu_res["K6"], gpu_res["K_p20"], gpu_res["K_p60"],
            feats["M7"], feats["PA4"],
        )
        _append_kronos_embedding_history(khp, decision_day.isoformat(), gpu_res["H_cur"], hp)

        # 原子写入 ai_stock_pool_monthly.parquet
        store_row = {
            **row_dict,
            "alpha_max_order": json.dumps(alpha_max_order, ensure_ascii=False),
            "dual_v2_order": json.dumps(dual_v2_order, ensure_ascii=False),
            "v4_km_order": json.dumps(v4_km_order, ensure_ascii=False),
            "r108a_alpha_order": json.dumps(r108a_alpha_order, ensure_ascii=False),
            "r108a_dual_order": json.dumps(r108a_dual_order, ensure_ascii=False),
            "online_neural_scores": json.dumps(online_neural, ensure_ascii=False),
            "online_tabular_scores": json.dumps(online_tabular, ensure_ascii=False),
            "top_industries_now": json.dumps(top_inds_now, ensure_ascii=False),
        }
        new_df = pd.DataFrame([store_row])
        if out_pool.is_file():
            old_df = pd.read_parquet(out_pool)
            combined = pd.concat([old_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["decision_day"], keep="last").sort_values("decision_day")
        else:
            combined = new_df
        out_pool.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_pool.with_suffix(".parquet.tmp")
        combined.to_parquet(tmp, index=False)
        os.replace(tmp, out_pool)

        if refresh_snapshots:
            snapshots_refreshed = _refresh_live_snapshots(
                decision_day, last_day, feats, alpha_max_order, dual_v2_order, v4_km_order, model_version,
                nn_v2_order=nn_v2_order,
            )

    return {
        "status": "dry_run" if dry_run else "computed",
        "decision_day": decision_day.isoformat(),
        "last_day": last_day.isoformat(),
        "model_half": h_tag,
        "model_quarter": model_version,
        "retrained": retrained_flag,
        "device": gpu_meta.get("device"),
        "n_candidates": int(len(feats["codes"])),
        "backfilled_label_months": backfilled,
        "snapshots_refreshed": snapshots_refreshed,
        "timings_sec": {
            "features": sec_feat,
            "gpu": gpu_meta.get("timings_sec"),
            "lgbm_ridge": sec_lgb,
            "total": round(time.time() - t0, 2),
        },
        "row": row_dict,
    }
