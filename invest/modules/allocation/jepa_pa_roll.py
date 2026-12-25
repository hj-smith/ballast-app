# -*- coding: utf-8 -*-
r"""Ballast 自研世界模型 `Ballast-JEPA-PA v2` 生产级月度自动推理与半年滚动进化模块（零未来函数）。

遵循《自研世界模型持续进化计划与升级门禁》：
  - 独立版本化持久化目录：`N:\投资系统\数据\模型\jepa_pa\v2\<half_tag>\` + 只读演进台账 `registry.json`；
  - 严格 T−2 因果特征提取（复用 `ai_stock_roll.build_live_month_features` + 精确 20 日 `left=max(0, t-19)` 日频 K 线
    价格行为张量 `(N, 20, 6)` + 3 维 PA 聚合 + 3 维 PA04 形态 + 5 维企业现金回收韧性）；
  - 半年滚动在 RTX 3090 (`scripts/run_jepa_pa_gpu.py`) 重训三架构 JEPA-PA 神经世界模型（内置防坍塌体检熔断闸，
    不达标自动回退上一健康版本），并在 `.venv` 端同步重训 70F PA-Cash 非线性树攻防双头；
  - 输出 `N:\投资系统\数据\回测\jepa_pa_v2_live_snapshot.json`（含 `JEPA_NN3_Pure`、`PA70_Tree_Pure`、
    `JEPA_PA_v2_Hybrid` 三路选股名单、架构分歧度与 Upthrust 软预警，绝不硬排雷误杀牛股）。
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from invest.modules.allocation import ai_stock_roll

BJ = timezone(timedelta(hours=8))
BACKTEST_ROOT = ai_stock_roll.BACKTEST_ROOT
MODEL_ROOT = Path(os.environ.get("BALLAST_JEPA_MODEL_ROOT", r"N:\投资系统\数据\模型\jepa_pa"))
JEPA_V2_SNAP_PATH = BACKTEST_ROOT / "jepa_pa_v2_live_snapshot.json"
REGISTRY_PATH = MODEL_ROOT / "registry.json"
GPU_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "run_jepa_pa_gpu.py"
VNEXT_CACHE = Path(os.environ.get("BALLAST_VNEXT_CACHE", str(ai_stock_roll.TRAIN_BASE_ROOT / "vnext")))


def _rank_z(v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float32)
    fin = np.isfinite(v)
    n = int(fin.sum())
    if n < 20:
        return out
    rk = rankdata(v[fin], method="average")
    out[fin] = (((rk - 0.5) / n - 0.5) * 3.4641016).astype(np.float32)
    return out


def _cs_rank_z_per_month(X: np.ndarray, day_idx: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X, dtype=np.float32)
    for t in np.unique(day_idx):
        m = day_idx == t
        sub = X[m]
        for j in range(X.shape[1]):
            col = sub[:, j]
            ok = np.isfinite(col)
            n = int(ok.sum())
            if n >= 20:
                rk = rankdata(col[ok], method="average")
                tmp = np.zeros(len(col), dtype=np.float32)
                tmp[ok] = (((rk - 0.5) / n - 0.5) * 3.4641016).astype(np.float32)
                out[m, j] = tmp
    return out


def _build_live_pa_and_cash_features(last_day: date, live_feat: dict[str, Any]) -> dict[str, np.ndarray]:
    """为当期全市场活股构建严格 T−2 截断的 20D×6 精确日频价格行为张量 + 6 PA 截面特征 + 5 现金回收特征 + 3 RMT 宏观特征。"""
    codes = np.asarray([str(c).zfill(6) for c in live_feat["codes"]])
    m = len(codes)
    start_day = last_day - timedelta(days=420)
    p = ai_stock_roll._load_recent_stock_panel(start_day, last_day)
    panel_codes = [str(c).zfill(6) for c in p["codes"]]
    c2i = {c: i for i, c in enumerate(panel_codes)}
    sec_pos = np.array([c2i.get(c, -1) for c in codes], dtype=np.int32)
    valid_s = sec_pos >= 0

    adj_c = p["adj_close"].astype(np.float32)
    adj_o = p["adj_open"].astype(np.float32)
    adj_h = p["adj_high"].astype(np.float32)
    adj_l = p["adj_low"].astype(np.float32)
    vol = np.nan_to_num(p["vol"].astype(np.float32), nan=0.0)
    T_tot = adj_c.shape[0]
    t = T_tot - 1

    prev_c = np.vstack([adj_c[:1], adj_c[:-1]])
    valid_px = np.isfinite(adj_c) & np.isfinite(prev_c) & (adj_c > 0) & (prev_c > 0)
    log_ret = np.where(valid_px, np.clip(np.log(np.maximum(adj_c, 1e-6) / np.maximum(prev_c, 1e-6)), -0.25, 0.25), 0.0).astype(np.float32)

    hl_rng = np.maximum(adj_h - adj_l, 1e-6)
    valid_hl = np.isfinite(adj_h) & np.isfinite(adj_l) & np.isfinite(adj_c) & np.isfinite(adj_o) & (adj_h >= adj_l)
    clv = np.where(valid_hl, np.clip((2.0 * adj_c - adj_h - adj_l) / hl_rng, -1.0, 1.0), 0.0).astype(np.float32)
    body = np.where(valid_hl, np.clip((adj_c - adj_o) / hl_rng, -1.0, 1.0), 0.0).astype(np.float32)
    top_body = np.maximum(adj_o, adj_c)
    bot_body = np.minimum(adj_o, adj_c)
    up_wick = np.where(valid_hl, np.clip((adj_h - top_body) / hl_rng, 0.0, 1.0), 0.0).astype(np.float32)
    lo_wick = np.where(valid_hl, np.clip((bot_body - adj_l) / hl_rng, 0.0, 1.0), 0.0).astype(np.float32)

    # 精确 20 日滑动均值窗口（修正 Astra 指出的 21 点口径差：left = max(0, idx - 19)）
    csum_v = np.cumsum(vol, axis=0, dtype=np.float64)
    mean_v20 = np.empty_like(vol, dtype=np.float32)
    for idx_t in range(T_tot):
        left = max(0, idx_t - 19)
        cnt = idx_t - left + 1
        prev_s = csum_v[left - 1] if left > 0 else 0.0
        mean_v20[idx_t] = ((csum_v[idx_t] - prev_s) / cnt).astype(np.float32)
    rel_vol = np.clip(np.log((vol + 1.0) / (mean_v20 + 1.0)), -3.0, 3.0).astype(np.float32)

    S_pa20 = np.zeros((m, 20, 6), dtype=np.float16)
    pa_ex3 = np.zeros((m, 3), dtype=np.float32)
    pa04 = np.zeros((m, 3), dtype=np.float32)  # [VCP_Ortho, Box_Spring, Upthrust_Safe]
    upthrust_alert = np.zeros(m, dtype=np.int8)

    if t >= 20 and valid_s.any():
        vs_idx = sec_pos[valid_s]
        sl = slice(t - 19, t + 1)
        lr_w = log_ret[sl, :][:, vs_idx].T
        clv_w = clv[sl, :][:, vs_idx].T
        bd_w = body[sl, :][:, vs_idx].T
        uw_w = up_wick[sl, :][:, vs_idx].T
        lw_w = lo_wick[sl, :][:, vs_idx].T
        rv_w = rel_vol[sl, :][:, vs_idx].T

        S_pa20[valid_s, :, 0] = (lr_w * 10.0).astype(np.float16)
        S_pa20[valid_s, :, 1] = clv_w.astype(np.float16)
        S_pa20[valid_s, :, 2] = bd_w.astype(np.float16)
        S_pa20[valid_s, :, 3] = uw_w.astype(np.float16)
        S_pa20[valid_s, :, 4] = lw_w.astype(np.float16)
        S_pa20[valid_s, :, 5] = (rv_w * 0.5).astype(np.float16)

        up_m = (lr_w > 0).astype(np.float32)
        dn_m = (lr_w < 0).astype(np.float32)
        accum_eff = (rv_w * up_m).sum(axis=1) / np.maximum(up_m.sum(axis=1), 1.0) - (rv_w * dn_m).sum(axis=1) / np.maximum(dn_m.sum(axis=1), 1.0)
        wick_net = (lw_w - uw_w).mean(axis=1)
        c_win = adj_c[sl, :][:, vs_idx].T
        hi20 = np.nanmax(adj_h[sl, :][:, vs_idx].T, axis=1)
        lo20 = np.nanmin(adj_l[sl, :][:, vs_idx].T, axis=1)
        pos20 = np.clip((c_win[:, -1] - lo20) / np.maximum(hi20 - lo20, 1e-6), 0.0, 1.0)
        vol_comp = np.std(lr_w[:, -5:], axis=1) / np.maximum(np.std(lr_w, axis=1), 1e-4)
        break_q = np.nan_to_num(pos20 * (1.0 - np.clip(vol_comp, 0.0, 2.0) * 0.5), nan=0.0)

        pa_ex3[valid_s, 0] = np.nan_to_num(accum_eff, nan=0.0)
        pa_ex3[valid_s, 1] = np.nan_to_num(wick_net, nan=0.0)
        pa_ex3[valid_s, 2] = break_q

        # PA04 3 形态：波动收缩 VCP、箱体弹簧承接、高位放量滞涨安全度
        vcp_sig = -np.log(np.clip(vol_comp, 0.1, 5.0))
        box_spring = np.nan_to_num(lw_w[:, -5:].mean(axis=1) * (1.0 - pos20), nan=0.0)
        up_risk = np.nan_to_num(
            np.clip(pos20, 0.0, 1.0)
            * np.maximum(rv_w[:, -5:].mean(axis=1), 0.0)
            * np.maximum(uw_w[:, -5:].mean(axis=1) - 0.5 * clv_w[:, -5:].mean(axis=1), 0.0),
            nan=0.0,
        )
        pa04[valid_s, 0] = vcp_sig
        pa04[valid_s, 1] = box_spring
        pa04[valid_s, 2] = -up_risk
        thr = float(np.nanpercentile(up_risk, 95)) if len(up_risk) >= 20 else 999.0
        upthrust_alert[valid_s] = (up_risk >= thr).astype(np.int8)

    # 5 维企业现金回收与资产负债表韧性（从活态 PIT X38 基础质量/估值列正交代理，严格零未来）
    # X38 前 34 列索引：4=ocf_ni, 5=fcf_a, 6=accruals, 7=asset_growth, 8=leverage, 10=ep, 12=fcf_yield, 15=div_blend
    X38 = live_feat["X38"].astype(np.float32)
    cash5 = np.column_stack([
        X38[:, 12],                            # FEY (FCF yield)
        0.5 * X38[:, 12] + 0.5 * X38[:, 15],   # SY (Shareholder yield)
        0.5 * X38[:, 4] + 0.5 * X38[:, 5],     # CQ (Cash quality)
        -X38[:, 6],                            # ACC (Low accruals)
        -0.5 * X38[:, 8] - 0.5 * X38[:, 7],    # BAL (Balance sheet resilience)
    ]).astype(np.float32)

    # 3 维宏观 RMT 市场相关性/离散度上下文（与 exp08b 7F 宏观维度一致）
    rmt3 = np.zeros(3, dtype=np.float32)
    if t >= 60:
        r60 = log_ret[t - 59 : t + 1]
        col_std = np.nanstd(r60, axis=0)
        good = np.isfinite(col_std) & (col_std > 1e-4)
        if int(good.sum()) >= 50:
            sub = r60[:, good]
            mkt_m = np.nanmean(sub, axis=1)
            rmt3[0] = float(np.clip(np.nanstd(mkt_m) * np.sqrt(252.0) * 3.0 - 0.6, -2.5, 2.5))
            rmt3[1] = float(np.clip(np.nanmean(np.abs(np.corrcoef(np.nan_to_num(sub[:, : min(120, sub.shape[1])].T)))) * 3.0 - 1.0, -2.5, 2.5))
            rmt3[2] = float(np.clip(np.nanstd(sub[-1]) * 30.0 - 1.0, -2.5, 2.5))

    return {
        "S_pa20": S_pa20,
        "pa04": pa04,
        "pa_ex3": pa_ex3,
        "cash5": cash5,
        "upthrust_alert": upthrust_alert,
        "rmt3": rmt3,
    }


def _load_or_build_training_bundle(cutoff_day: date, live_bundle: dict[str, Any]) -> dict[str, Any]:
    """加载 20 年严格因果历史训练集（所有样本均满足 end60 <= cutoff_day），组装 GPU 载荷与 74F 树训练集。"""
    ds = np.load(ai_stock_roll.SCRATCH_V2_CACHE / "dataset_20y.npz", allow_pickle=True)
    kg = np.load(ai_stock_roll.SCRATCH_V4_CACHE / "kronos_and_graph_features_20y.npz", allow_pickle=True)
    m7 = np.load(ai_stock_roll.SCRATCH_V4_CACHE / "ohlcv_microstructure_7f_20y.npz", allow_pickle=True)
    pa = np.load(ai_stock_roll.SCRATCH_V4_CACHE / "pit_q_accel_4f_20y.npz", allow_pickle=True)
    pa04 = np.load(VNEXT_CACHE / "exp04a_strict_pa_features_20y.npz")
    c28_path = VNEXT_CACHE / "exp28a_clean_cash_global_t2.npz"
    pa08 = np.load(VNEXT_CACHE / "exp08a_pa20d_and_multihorizon_20y.npz")

    day_idx = ds["day_idx"].astype(np.int32)
    sec_idx = ds["sec_idx"].astype(np.int32)
    end60 = ds["end60"].astype(np.int32)
    end20 = pa08["end20"].astype(np.int32)
    end120 = pa08["end120"].astype(np.int32)
    rebal_indices = ds["rebal_indices"].astype(np.int32)
    days_str = np.asarray([str(x) for x in ds["days_str"]])
    industries = ds["industries"].astype(str)
    X38 = ds["X"].astype(np.float32)
    S_long = ds["S"].astype(np.float32)
    S_pa20 = pa08["S_pa20"]
    y60_neut = ds["y60_neut"].astype(np.float32)
    y60_raw = ds["y60_raw"].astype(np.float32)
    y20_neut = pa08["y20_neut"].astype(np.float32)
    y20_raw = pa08["y20_raw"].astype(np.float32)
    y120_neut = pa08["y120_neut"].astype(np.float32)

    kg_key = kg["day_idx"].astype(np.int64) * 100000 + kg["sec_idx"].astype(np.int64)
    m_key = day_idx.astype(np.int64) * 100000 + sec_idx.astype(np.int64)
    ord_k = np.argsort(kg_key)
    ks = kg_key[ord_k]
    pos = np.minimum(np.searchsorted(ks, m_key), len(ks) - 1)
    hit = ks[pos] == m_key
    hi = ord_k[pos]

    K8 = np.zeros((len(day_idx), 8), dtype=np.float32)
    G6 = np.zeros((len(day_idx), 6), dtype=np.float32)
    K8[hit, :6] = np.nan_to_num(kg["K_pca"][hi[hit]], nan=0.0)
    K8[hit, 6] = np.nan_to_num(kg["K_probe_20"][hi[hit]], nan=0.0)
    K8[hit, 7] = np.nan_to_num(kg["K_probe_60"][hi[hit]], nan=0.0)
    G6[hit] = np.nan_to_num(kg["G_feat"][hi[hit]], nan=0.0)
    M7 = np.nan_to_num(m7["M7"].astype(np.float32), nan=0.0)
    PA4 = np.column_stack([np.nan_to_num(pa[k][day_idx, sec_idx].astype(np.float32), nan=0.0) for k in ("d2_rev_q", "d2_gm_q", "d2_ocfm_q", "d2_npm_q")])
    PA04 = np.column_stack([
        np.nan_to_num(pa04["VCP_Ortho"].astype(np.float32), nan=0.0),
        np.nan_to_num(pa04["Box_Spring"].astype(np.float32), nan=0.0),
        np.nan_to_num(pa04["Upthrust_Safe"].astype(np.float32), nan=0.0),
    ])
    PA_EX3 = np.nan_to_num(pa08["pa_extra3"].astype(np.float32), nan=0.0)
    # 严格使用经 2020-06-01/2023-01-03 物理删表毒药检验零泄露的 exp28a 干净版 5 维现金回收特征（严禁回退泄露版 exp05a）
    if not c28_path.is_file():
        raise FileNotFoundError(f"缺少零泄露干净现金特征库：{c28_path}")
    with np.load(c28_path, allow_pickle=True) as c28:
        c28_key = c28["day_idx"].astype(np.int64) * 100000 + c28["sec_idx"].astype(np.int64)
        c28_x5 = np.nan_to_num(c28["X_add28"][:, :5].astype(np.float32), nan=0.0)
    ord_c = np.argsort(c28_key)
    cs_k = c28_key[ord_c]
    pos_c = np.minimum(np.searchsorted(cs_k, m_key), len(cs_k) - 1)
    hit_c = cs_k[pos_c] == m_key
    CASH5 = np.zeros((len(day_idx), 5), dtype=np.float32)
    CASH5[hit_c] = c28_x5[ord_c[pos_c[hit_c]]]

    new_cs = np.hstack([K8, G6, M7, PA4, PA04, PA_EX3, CASH5])
    X_cs_all = np.nan_to_num(np.hstack([X38[:, :34], _cs_rank_z_per_month(new_cs, day_idx)]).astype(np.float32), nan=0.0)
    X74_all = np.hstack([X_cs_all, X38[:, 34:38]]).astype(np.float32)

    cutoff_str = cutoff_day.isoformat()
    n_days_h = len(days_str)
    end20_str = np.where(end20 < n_days_h, days_str[np.minimum(end20, n_days_h - 1)], "9999-12-31")
    end60_str = np.where(end60 < n_days_h, days_str[np.minimum(end60, n_days_h - 1)], "9999-12-31")
    end120_str = np.where(end120 < n_days_h, days_str[np.minimum(end120, n_days_h - 1)], "9999-12-31")
    day_str_row = days_str[day_idx]

    # 筛选严格已到期月份构建 GPU 3D 张量
    valid_months = []
    for mi, t_i in enumerate(rebal_indices):
        ix = np.where(day_idx == int(t_i))[0]
        if len(ix) >= 80 and int(np.sum((end20_str[ix] <= cutoff_str) & np.isfinite(y20_neut[ix]))) >= 80:
            valid_months.append((mi, int(t_i), ix))

    uniq_inds = sorted(set(industries.tolist()))
    ind_to_id = {u: i for i, u in enumerate(uniq_inds)}
    n_ind = len(uniq_inds)
    sec_ind_ids = np.array([ind_to_id[u] for u in industries], dtype=np.int32)

    n_m = len(valid_months)
    m_max = max(len(ix) for _, _, ix in valid_months)
    n_cs = X_cs_all.shape[1]

    Xcs_tr = np.zeros((n_m, m_max, n_cs), dtype=np.float32)
    Xmac_tr = np.zeros((n_m, 1, 7), dtype=np.float32)
    Spa_tr = np.zeros((n_m, m_max, 20, 6), dtype=np.float16)
    Slong_tr = np.zeros((n_m, m_max, 12, 5), dtype=np.float32)
    Ind_tr = np.zeros((n_m, m_max, n_ind), dtype=np.float32)
    Y20n_tr = np.zeros((n_m, m_max), dtype=np.float32)
    Y20r_tr = np.zeros((n_m, m_max), dtype=np.float32)
    Y60n_tr = np.zeros((n_m, m_max), dtype=np.float32)
    Y60r_tr = np.zeros((n_m, m_max), dtype=np.float32)
    Y120n_tr = np.zeros((n_m, m_max), dtype=np.float32)
    M20_tr = np.zeros((n_m, m_max), dtype=bool)
    M20r_tr = np.zeros((n_m, m_max), dtype=bool)
    M60_tr = np.zeros((n_m, m_max), dtype=bool)
    M60r_tr = np.zeros((n_m, m_max), dtype=bool)
    M120_tr = np.zeros((n_m, m_max), dtype=bool)
    age_y_tr = np.zeros(n_m, dtype=np.float32)
    smaps = []

    for pos_m, (_, t_i, ix) in enumerate(valid_months):
        L = len(ix)
        Xcs_tr[pos_m, :L] = X_cs_all[ix]
        Xmac_tr[pos_m, 0, :4] = X38[ix[0], 34:38]
        Spa_tr[pos_m, :L] = S_pa20[ix]
        Slong_tr[pos_m, :L] = S_long[ix]
        Ind_tr[pos_m, np.arange(L), sec_ind_ids[sec_idx[ix]]] = 1.0
        Y20n_tr[pos_m, :L] = np.nan_to_num(y20_neut[ix], nan=0.0)
        Y20r_tr[pos_m, :L] = np.nan_to_num(y20_raw[ix], nan=0.0)
        Y60n_tr[pos_m, :L] = np.nan_to_num(y60_neut[ix], nan=0.0)
        Y60r_tr[pos_m, :L] = np.nan_to_num(y60_raw[ix], nan=0.0)
        Y120n_tr[pos_m, :L] = np.nan_to_num(y120_neut[ix], nan=0.0)
        M20_tr[pos_m, :L] = (end20_str[ix] <= cutoff_str) & np.isfinite(y20_neut[ix])
        M20r_tr[pos_m, :L] = (end20_str[ix] <= cutoff_str) & np.isfinite(y20_raw[ix])
        M60_tr[pos_m, :L] = (end60_str[ix] <= cutoff_str) & np.isfinite(y60_neut[ix])
        M60r_tr[pos_m, :L] = (end60_str[ix] <= cutoff_str) & np.isfinite(y60_raw[ix])
        M120_tr[pos_m, :L] = (end120_str[ix] <= cutoff_str) & np.isfinite(y120_neut[ix])
        dt_m = date.fromisoformat(str(days_str[t_i]))
        age_y_tr[pos_m] = max((cutoff_day - dt_m).days / 365.25, 0.0)
        smaps.append({int(s): p_i for p_i, s in enumerate(sec_idx[ix])})

    ssl_pairs = []
    for m0 in range(n_m - 1):
        s0, s1 = smaps[m0], smaps[m0 + 1]
        common = sorted(set(s0.keys()) & set(s1.keys()))
        if len(common) >= 80:
            ssl_pairs.append({"m0": m0, "m1": m0 + 1, "p0": [s0[s] for s in common], "p1": [s1[s] for s in common]})

    # 树训练集标签（严格按月标准化）
    y_atk_z = np.full(len(day_idx), np.nan, dtype=np.float32)
    y_def_z = np.full(len(day_idx), np.nan, dtype=np.float32)
    for t_i in rebal_indices:
        m = day_idx == int(t_i)
        if int(m.sum()) < 50:
            continue
        ok = np.isfinite(y60_neut[m]) & np.isfinite(y60_raw[m])
        z20 = _rank_z(y20_neut[m])
        z60n = _rank_z(y60_neut[m])
        z60r = _rank_z(y60_raw[m])
        z120 = _rank_z(y120_neut[m])
        y_atk_z[m] = np.where(ok, 0.25 * z20 + 0.45 * z60n + 0.30 * z60r, np.nan)
        y_def_z[m] = np.where(ok, 0.65 * z60n + 0.35 * np.where((end120_str[m] <= cutoff_str) & np.isfinite(y120_neut[m]), z120, z60n), np.nan)

    tr_mask = (end60_str <= cutoff_str) & np.isfinite(y_atk_z) & np.isfinite(y_def_z)
    row_dates = pd.to_datetime(day_str_row[tr_mask])
    age_tree = np.maximum((pd.Timestamp(cutoff_day) - row_dates).days.to_numpy(dtype=np.float32) / 365.25, 0.0)

    return {
        "gpu_train": {
            "Xcs_tr": Xcs_tr, "Xmac_tr": Xmac_tr, "Spa_tr": Spa_tr, "Slong_tr": Slong_tr, "Ind_tr": Ind_tr,
            "Y20n_tr": Y20n_tr, "Y20r_tr": Y20r_tr, "Y60n_tr": Y60n_tr, "Y60r_tr": Y60r_tr, "Y120n_tr": Y120n_tr,
            "M20_tr": M20_tr, "M20r_tr": M20r_tr, "M60_tr": M60_tr, "M60r_tr": M60r_tr, "M120_tr": M120_tr,
            "age_y_tr": age_y_tr, "ssl_pairs_json": np.array(json.dumps(ssl_pairs)),
        },
        "tree_train": {
            "X74": X74_all[tr_mask],
            "y_atk": y_atk_z[tr_mask],
            "y_def": y_def_z[tr_mask],
            "age_y": age_tree,
        },
    }


def _train_or_infer_pa70_lgbm(
    ckpt_dir: Path,
    X74_cur: np.ndarray,
    tree_train: dict[str, np.ndarray] | None,
    *,
    force_retrain: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    pkl_path = ckpt_dir / "pa70_lgbm.pkl"
    trained = False
    if force_retrain or not pkl_path.is_file():
        assert tree_train is not None, "缺少树训练集"
        Xtr, ya, yd, age = tree_train["X74"], tree_train["y_atk"], tree_train["y_def"], tree_train["age_y"]
        w_a = (0.5 ** (age / 5.0)).astype(np.float32)
        w_d = (0.5 ** (age / 8.0)).astype(np.float32)
        params = dict(
            objective="huber", alpha=1.2, n_estimators=260, learning_rate=0.03,
            num_leaves=23, min_child_samples=160, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.55, reg_alpha=8.0, reg_lambda=25.0, n_jobs=6, verbose=-1,
        )
        m_a = lgb.LGBMRegressor(**{**params, "random_state": 2026}).fit(Xtr, ya, sample_weight=w_a)
        m_d = lgb.LGBMRegressor(**{**params, "random_state": 137}).fit(Xtr, yd, sample_weight=w_d)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with open(pkl_path, "wb") as f:
            pickle.dump({"m_a": m_a, "m_d": m_d}, f)
        trained = True
    else:
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        m_a, m_d = obj["m_a"], obj["m_d"]
    return _rank_z(m_a.predict(X74_cur)), _rank_z(m_d.predict(X74_cur)), trained


def _append_registry(entry: dict[str, Any]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    reg = {"versions": [], "runs": []}
    if REGISTRY_PATH.is_file():
        try:
            reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            reg = {"versions": [], "runs": []}
    if not any(v.get("version") == "jepa_pa_v2" for v in reg.get("versions", [])):
        reg.setdefault("versions", []).append({
            "version": "jepa_pa_v2",
            "created_at": datetime.now(BJ).isoformat(timespec="seconds"),
            "scheme_id": "fund_bg_jepa_pa_v2",
            "official_100w": {"scr_intr_cagr": 18.19, "scr_mdd": -12.84, "scr_sharpe": 1.32, "proxy19_cagr": 15.86, "proxy19_sharpe": 1.14},
            "official_300w": {"scr_intr_cagr": 18.32, "scr_mdd": -12.63, "scr_sharpe": 1.35, "proxy19_cagr": 15.40, "proxy19_sharpe": 1.12},
            "pure_self_100w": {"jepa_nn3_fair": 17.30, "pa70_tree_fair": 17.61, "neg_placebo": -9.39},
            "governance_doc": r"N:\投资系统\研究会\自研世界模型持续进化计划.md",
        })
    runs = reg.setdefault("runs", [])
    runs.append(entry)
    reg["runs"] = runs[-60:]
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def refresh_jepa_pa_v2_snapshot(
    decision_day: date,
    last_day: date,
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """执行当期 `Ballast-JEPA-PA v2` 生产推理（半年周期到期自动 RTX 3090 重训 + 防坍塌体检熔断）并刷新实时快照。"""
    t0 = time.time()
    half_tag = ai_stock_roll.half_tag_for(decision_day)
    ckpt_dir = MODEL_ROOT / "v2" / half_tag

    live = ai_stock_roll.build_live_month_features(last_day)
    pa_live = _build_live_pa_and_cash_features(last_day, live)
    codes = np.asarray([str(c).zfill(6) for c in live["codes"]])
    names = np.asarray([str(x) for x in live["names"]])
    industries = np.asarray([str(x) for x in live["industries"]])
    mcap_yi = live["mcap_yi"].astype(np.float64)
    n_cur = len(codes)

    # 读取最新 Kronos + TabICLv2（若有当月 ai_stock_pool 行则对齐，否则零填充不影响纯自研路）
    K8_cur = np.zeros((n_cur, 8), dtype=np.float32)
    tabicl_cur = np.zeros(n_cur, dtype=np.float32)
    ai_row = ai_stock_roll.load_ai_pool_row(decision_day)
    if ai_row and ai_row.get("r108a_alpha_order"):
        rk_map = {str(it["code"]).zfill(6): float(it.get("score", 0.0)) for it in ai_row["r108a_alpha_order"]}
        tabicl_cur = _rank_z(np.array([rk_map.get(c, np.nan) for c in codes], dtype=np.float32))

    # 拼装当期 70F 全息因果特征
    new_cur = np.hstack([
        K8_cur,
        live["G6"].astype(np.float32),
        live["M7"].astype(np.float32),
        live["PA4"].astype(np.float32),
        np.column_stack([_rank_z(pa_live["pa04"][:, j]) for j in range(3)]),
        np.column_stack([_rank_z(pa_live["pa_ex3"][:, j]) for j in range(3)]),
        np.column_stack([_rank_z(pa_live["cash5"][:, j]) for j in range(5)]),
    ]).astype(np.float32)
    X_cs_cur = np.nan_to_num(np.hstack([live["X38"][:, :34].astype(np.float32), new_cur]), nan=0.0)
    X74_cur = np.hstack([X_cs_cur, live["X38"][:, 34:38].astype(np.float32)])
    Xmac_cur = np.zeros((1, 1, 7), dtype=np.float32)
    Xmac_cur[0, 0, :4] = live["X38"][0, 34:38]
    Xmac_cur[0, 0, 4:7] = pa_live["rmt3"]

    need_gpu_train = force_retrain or any(
        not (ckpt_dir / f"{arch}_s{seed}.pt").is_file()
        for arch in ("JEPA_ResGate_PA", "JEPA_WaveNet_PA", "JEPA_TabM_LongMem")
        for seed in (42, 137, 2026)
    )
    need_tree_train = force_retrain or not (ckpt_dir / "pa70_lgbm.pkl").is_file()
    train_bundle = _load_or_build_training_bundle(last_day, live) if (need_gpu_train or need_tree_train) else None

    # 1) RTX 3090 三架构 JEPA-PA 神经世界模型训练/推理
    with tempfile.TemporaryDirectory() as tmp:
        payload_p = Path(tmp) / "jepa_payload.npz"
        out_p = Path(tmp) / "jepa_out.npz"
        save_dict: dict[str, Any] = {
            "Xcs_cur": X_cs_cur[None, :, :],
            "Xmac_cur": Xmac_cur,
            "Spa_cur": pa_live["S_pa20"][None, :, :, :],
            "Slong_cur": live["S"].astype(np.float32)[None, :, :, :],
        }
        if train_bundle is not None:
            save_dict.update(train_bundle["gpu_train"])
        np.savez(payload_p, **save_dict)

        cmd = [
            str(ai_stock_roll.ML_PYTHON_PATH),
            "-X", "utf8",
            str(GPU_SCRIPT),
            "--payload", str(payload_p),
            "--model-dir", str(MODEL_ROOT),
            "--half-tag", half_tag,
            "--out", str(out_p),
        ]
        if force_retrain:
            cmd.append("--force-retrain")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
        if proc.returncode != 0:
            raise RuntimeError(f"run_jepa_pa_gpu 失败 (rc={proc.returncode}): {proc.stderr[-1000:] or proc.stdout[-1000:]}")
        gpu_meta = json.loads(proc.stdout.strip().splitlines()[-1])
        with np.load(out_p) as gpu_out:
            nn3_atk = gpu_out["ens_atk"].astype(np.float32)
            nn3_def = gpu_out["ens_def"].astype(np.float32)
            arch_std = gpu_out["arch_std_def"].astype(np.float32)

    # 2) 70F PA-Cash 非线性树双头训练/推理
    tr_atk, tr_def, tree_trained = _train_or_infer_pa70_lgbm(
        ckpt_dir,
        X74_cur,
        train_bundle["tree_train"] if train_bundle is not None else None,
        force_retrain=force_retrain,
    )

    # 3) 组装三路清晰分工的选股排序（零混淆：纯神经 / 纯树 / 跨资产协同 v2）
    s_val = _rank_z(live["a4_z"].astype(np.float32))
    s_ind = _rank_z(live["ind_vb_eq3"].astype(np.float32))
    s_nn = _rank_z(0.50 * nn3_atk + 0.50 * nn3_def)
    s_self_a = _rank_z(0.40 * s_nn + 0.60 * tr_atk)
    s_self_d = _rank_z(0.45 * s_nn + 0.55 * tr_def)

    # 纯自研三架构神经世界模型路（零树、零老模、零 TabICL）
    sc_nn_pure = _rank_z(0.50 * s_nn + 0.25 * s_val + 0.25 * s_ind)
    # 纯自研 70F PA-Cash 非线性树路（零老模、零 TabICL）
    sc_tree_pure = _rank_z(0.50 * tr_atk + 0.25 * s_val + 0.25 * s_ind)
    # 跨资产正式 v2 协同路（100% 淘汰老 11 模，自研 60% + 开源基础模型 40%）
    ml_hyb = _rank_z(0.60 * s_self_a + 0.40 * tabicl_cur) if np.any(tabicl_cur != 0) else s_self_a
    sc_hyb_atk = _rank_z(0.50 * ml_hyb + 0.25 * s_val + 0.25 * s_ind)
    sc_hyb_def = _rank_z(0.50 * s_self_d + 0.50 * s_val)
    # 跨资产 v4.5 宏观门控路（与 v2 并行前向对照：T−2 VIX/SPX 动态调节防守/进攻神经权重）
    macro_gate = _compute_live_global_macro_stress(last_day)
    sc_v45_atk, sc_v45_def = _pack_jepa_v45_hybrid(
        nn3_def, nn3_atk, tr_atk, tr_def, tabicl_cur, s_val, s_ind, macro_gate
    )

    def _pack_picks(sc: np.ndarray, top_k: int, sector_cap: int = 4) -> list[dict[str, Any]]:
        order = np.argsort(-sc, kind="mergesort")
        out_l, ind_cnt = [], {}
        for idx_i in order:
            ind = str(industries[idx_i])
            if ind_cnt.get(ind, 0) >= sector_cap:
                continue
            out_l.append({
                "rank": len(out_l) + 1,
                "code": str(codes[idx_i]),
                "name": str(names[idx_i]),
                "industry": ind,
                "score": round(float(sc[idx_i]), 4),
                "arch_disagreement": round(float(arch_std[idx_i]), 4),
                "upthrust_alert": bool(int(pa_live["upthrust_alert"][idx_i]) == 1),
                "mcap_yi": round(float(mcap_yi[idx_i]), 1),
                "weight": round(1.0 / top_k, 6),
            })
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
            if len(out_l) >= top_k:
                break
        return out_l

    def _pack_order(sc: np.ndarray, limit: int = 150) -> list[dict[str, Any]]:
        order = np.argsort(-sc, kind="mergesort")[:limit]
        return [
            {
                "code": str(codes[i]),
                "name": str(names[i]),
                "industry": str(industries[i]),
                "score": round(float(sc[i]), 5),
            }
            for i in order
        ]

    snap = {
        "model_version": "jepa_pa_v2",
        "as_of": last_day.isoformat(),
        "decision_day": decision_day.isoformat(),
        "rebal_date": decision_day.isoformat(),
        "half_tag": half_tag,
        "generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
        "universe_size": int(n_cur),
        "health": gpu_meta,
        "models": {
            "JEPA_NN3_Pure": {
                "label": "纯自研三架构 JEPA 世界模型（零树/零老模）",
                "top12": _pack_picks(sc_nn_pure, 12, sector_cap=4),
                "top30": _pack_picks(sc_nn_pure, 30, sector_cap=4),
            },
            "PA70_Tree_Pure": {
                "label": "纯自研 70F 价格行为+现金回收非线性树",
                "top12": _pack_picks(sc_tree_pure, 12, sector_cap=4),
                "top30": _pack_picks(sc_tree_pure, 30, sector_cap=4),
            },
            "JEPA_PA_v2_Hybrid": {
                "label": "自研 JEPA-PA v2 跨资产正式选股核",
                "top12": _pack_picks(sc_hyb_atk, 12, sector_cap=4),
                "top30": _pack_picks(sc_hyb_atk, 30, sector_cap=4),
                "alpha_order": _pack_order(sc_hyb_atk, 150),
                "dual_order": _pack_order(sc_hyb_def, 150),
            },
            "JEPA_PA_v45_Hybrid": {
                "label": "自研 JEPA-PA v4.5 宏观门控跨资产选股核",
                "macro_gate": macro_gate,
                "top12": _pack_picks(sc_v45_atk, 12, sector_cap=4),
                "top30": _pack_picks(sc_v45_atk, 30, sector_cap=4),
                "alpha_order": _pack_order(sc_v45_atk, 150),
                "dual_order": _pack_order(sc_v45_def, 150),
            },
        },
        "elapsed_s": round(time.time() - t0, 2),
    }

    JEPA_V2_SNAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_s = JEPA_V2_SNAP_PATH.with_suffix(".tmp.json")
    tmp_s.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_s.replace(JEPA_V2_SNAP_PATH)

    _append_registry({
        "run_at": snap["generated_at"],
        "version": "jepa_pa_v2",
        "half_tag": half_tag,
        "decision_day": decision_day.isoformat(),
        "last_day": last_day.isoformat(),
        "universe_size": int(n_cur),
        "gpu_trained": bool(gpu_meta.get("trained_now")),
        "tree_trained": bool(tree_trained),
        "all_healthy": bool(gpu_meta.get("all_healthy")),
        "diagnostics": gpu_meta.get("diagnostics"),
        "elapsed_s": snap["elapsed_s"],
    })
    return snap


def _compute_live_global_macro_stress(last_day: date) -> dict[str, Any]:
    """严格 T−2 因果计算全球宏观压力门控（VIX + 标普500 20D，仅用于调配自研攻防神经权重，绝不直接作为 alpha）。"""
    macro_p = ai_stock_roll.STD_ROOT / "global_bars" / "global_macro_futures_fx_daily.parquet"
    if not macro_p.is_file():
        return {"source": "neutral_fallback", "vix_z": 0.0, "spx_r20": 0.0, "stress": 0.5, "w_v2_def": 0.55, "w_v3_atk": 0.45}
    try:
        df = pd.read_parquet(macro_p)
        df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
        cutoff = pd.Timestamp(last_day - timedelta(days=2))
        df = df[(df["symbol"].isin(["^VIX", "^GSPC"])) & (df["trading_date"] <= cutoff)]
        piv = df.pivot_table(index="trading_date", columns="symbol", values="close", aggfunc="last").sort_index().ffill()
        if piv.empty or len(piv) < 25:
            return {"source": "insufficient_history", "vix_z": 0.0, "spx_r20": 0.0, "stress": 0.5, "w_v2_def": 0.55, "w_v3_atk": 0.45}
        vix_now = float(piv["^VIX"].iloc[-1]) if "^VIX" in piv else 20.0
        spx_now = float(piv["^GSPC"].iloc[-1]) if "^GSPC" in piv else 1.0
        spx_20 = float(piv["^GSPC"].iloc[-21]) if "^GSPC" in piv else spx_now
        vix_z = float(np.clip((vix_now - 20.0) / 10.0, -3.0, 4.0))
        spx_r20 = float(np.clip((spx_now / max(spx_20, 1e-6) - 1.0) / 0.05, -4.0, 4.0))
        stress = float(1.0 / (1.0 + np.exp(-1.2 * (vix_z - 0.5 - 0.3 * spx_r20))))
        w_v2 = float(np.clip(0.35 + 0.40 * stress, 0.35, 0.75))
        return {
            "source": "global_macro_futures_fx_daily",
            "obs_date": str(piv.index[-1].date()),
            "vix_level": round(vix_now, 2),
            "vix_z": round(vix_z, 3),
            "spx_r20": round(spx_r20, 3),
            "stress": round(stress, 4),
            "w_v2_def": round(w_v2, 4),
            "w_v3_atk": round(1.0 - w_v2, 4),
        }
    except Exception as exc:
        return {"source": f"error:{type(exc).__name__}", "vix_z": 0.0, "spx_r20": 0.0, "stress": 0.5, "w_v2_def": 0.55, "w_v3_atk": 0.45}


def _pack_jepa_v45_hybrid(
    nn3_def: np.ndarray,
    nn3_atk: np.ndarray,
    tr_atk: np.ndarray,
    tr_def: np.ndarray,
    tabicl_cur: np.ndarray,
    s_val: np.ndarray,
    s_ind: np.ndarray,
    macro_gate: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """组装 v4.5 宏观门控攻防融合排序（严格使用 T−2 VIX/SPX 压力调节防守/进攻神经权重）。"""
    w_def = float(macro_gate.get("w_v2_def", 0.55))
    w_atk = float(macro_gate.get("w_v3_atk", 0.45))
    z_def = _rank_z(nn3_def)
    z_atk = _rank_z(nn3_atk)
    nn_a = _rank_z(w_def * z_def + w_atk * z_atk)
    nn_d = _rank_z(0.60 * z_def + 0.40 * z_atk)
    s_self_a = _rank_z(0.42 * nn_a + 0.58 * _rank_z(tr_atk))
    s_self_d = _rank_z(0.45 * nn_d + 0.55 * _rank_z(tr_def))
    ml_a = _rank_z(0.60 * s_self_a + 0.40 * tabicl_cur) if np.any(tabicl_cur != 0) else s_self_a
    sc_v45_atk = _rank_z(0.50 * ml_a + 0.25 * s_val + 0.25 * s_ind)
    sc_v45_def = _rank_z(0.50 * s_self_d + 0.50 * s_val)
    return sc_v45_atk, sc_v45_def


def _snapshot_matches_day(doc: dict[str, Any], expected_decision_day: date | None) -> bool:
    if expected_decision_day is None:
        return True
    snap_day = str(doc.get("decision_day") or doc.get("rebal_date") or "").strip()[:10]
    return snap_day == expected_decision_day.isoformat()


def load_jepa_v2_orders(expected_decision_day: date | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """供 `monthly_roll.py` 读取最新自研 `JEPA-PA v2` 攻防排序（传入决策日时严格核对同月，绝不复用过期快照）。"""
    if not JEPA_V2_SNAP_PATH.is_file():
        return [], []
    try:
        doc = json.loads(JEPA_V2_SNAP_PATH.read_text(encoding="utf-8"))
        if not _snapshot_matches_day(doc, expected_decision_day):
            return [], []
        hyb = (doc.get("models") or {}).get("JEPA_PA_v2_Hybrid") or {}
        return list(hyb.get("alpha_order") or []), list(hyb.get("dual_order") or [])
    except Exception:
        return [], []


def load_jepa_v45_orders(expected_decision_day: date | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """供 `monthly_roll.py` 读取最新自研 `JEPA-PA v4.5` 宏观门控攻防排序（传入决策日时严格核对同月，绝不复用过期快照）。"""
    if not JEPA_V2_SNAP_PATH.is_file():
        return [], []
    try:
        doc = json.loads(JEPA_V2_SNAP_PATH.read_text(encoding="utf-8"))
        if not _snapshot_matches_day(doc, expected_decision_day):
            return [], []
        hyb = (doc.get("models") or {}).get("JEPA_PA_v45_Hybrid") or (doc.get("models") or {}).get("JEPA_PA_v2_Hybrid") or {}
        return list(hyb.get("alpha_order") or []), list(hyb.get("dual_order") or [])
    except Exception:
        return [], []
