# -*- coding: utf-8 -*-
r"""补建生产近 7 年（2020-01..2026-12）月度 Kronos-small 768D 历史嵌入库并对齐训练 PCA 符号与 20d/60d Ridge 探针（关闭 Opus 终审条件 1）。

产物：
  1. `N:\投资系统\数据\模型\ai_stock_pool\kronos_embeddings_recent.npz`
     字段：H (N, 768) float16, rebal_dates, end60_dates, y60_neut, end20_dates, y20_neut, codes, ref_V (768, 6)
  2. 重建 `N:\投资系统\数据\模型\ai_stock_pool\2026Q4\kronos_projector.npz`
  3. 现场验收：2026-12-01 线上投影 K6 与封存训练 K_pca 六列同向高正相关，且 K_p20 / K_p60 标准差非零 (~1.0)。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, r"N:\投资系统\scratch")
sys.path.insert(0, r"N:\投资系统\scratch\nn_v2_opt")

from round10_20y_stock_alpha_engines import build_20y_clean_stock_panel
from run_ai_stock_gpu import cs_rank_z_1d, fit_or_load_kronos_projector

TRAIN_BASE = Path(r"N:\投资系统\数据\模型\训练底座")
KRONOS_REPO = TRAIN_BASE / "kronos_repo"
MODEL_ROOT = Path(r"N:\投资系统\数据\模型\ai_stock_pool")
OUT_HIST = MODEL_ROOT / "kronos_embeddings_recent.npz"
Q4_DIR = MODEL_ROOT / "2026Q4"
WINDOW_LEN = 120
BATCH_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    print(f"=== Build Kronos 2020-2026 History Embeddings ({DEVICE}) ===", flush=True)

    ds = np.load(TRAIN_BASE / "nn_v2_opt" / "dataset_20y.npz", allow_pickle=True)
    kg = np.load(TRAIN_BASE / "nn_v4_e2e" / "kronos_and_graph_features_20y.npz", allow_pickle=True)
    pa08 = np.load(TRAIN_BASE / "vnext" / "exp08a_pa20d_and_multihorizon_20y.npz", allow_pickle=True)

    day_idx = ds["day_idx"].astype(np.int32)
    sec_idx = ds["sec_idx"].astype(np.int32)
    end60 = ds["end60"].astype(np.int32)
    end20 = pa08["end20"].astype(np.int32)
    y60_neut = ds["y60_neut"].astype(np.float32)
    y20_neut = pa08["y20_neut"].astype(np.float32)
    days_str = ds["days_str"].astype(str)
    codes_all = np.array([str(c)[:6].zfill(6) for c in ds["codes"]])
    rebal_indices = ds["rebal_indices"].astype(np.int32)

    # Select all monthly rebalance dates from 2020-01-01 onwards (~84 months)
    sel_rebals = [int(d) for d in rebal_indices if days_str[int(d)] >= "2020-01-01"]
    sel_mask = np.isin(day_idx, sel_rebals)
    sel_rows = np.flatnonzero(sel_mask)
    print(f"[1/4] Selected {len(sel_rebals)} months ({days_str[sel_rebals[0]]}..{days_str[sel_rebals[-1]]}), rows={len(sel_rows):,}", flush=True)

    panel = build_20y_clean_stock_panel("2019-01-01", "2026-12-10")
    p_days = pd.DatetimeIndex(panel["days"])
    p_day_map = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(p_days)}
    p_codes = [str(c)[:6].zfill(6) for c in panel["codes"]]
    p_code_map = {c: i for i, c in enumerate(p_codes)}

    adj_o = panel["adj_open"].astype(np.float32)
    adj_h = panel["adj_high"].astype(np.float32)
    adj_l = panel["adj_low"].astype(np.float32)
    adj_c = panel["adj_close"].astype(np.float32)
    vol = np.nan_to_num(panel["vol"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    amt = np.nan_to_num(panel["amt"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    stamp_all = np.zeros((len(p_days), 5), dtype=np.float32)
    stamp_all[:, 2] = p_days.weekday.to_numpy(dtype=np.float32)
    stamp_all[:, 3] = p_days.day.to_numpy(dtype=np.float32)
    stamp_all[:, 4] = p_days.month.to_numpy(dtype=np.float32)

    if str(KRONOS_REPO) not in sys.path:
        sys.path.insert(0, str(KRONOS_REPO))
    from model import Kronos, KronosTokenizer

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base", local_files_only=True).to(DEVICE).eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small", local_files_only=True).to(DEVICE).eval()
    emb_dim = int(model.d_model) * 3
    print(f"[2/4] Kronos-small loaded (emb_dim={emb_dim}) in {time.time()-t0:.1f}s", flush=True)

    H_list, rd_list, e60_list, y60_list, e20_list, y20_list, code_list, orig_row_list = [], [], [], [], [], [], [], []
    use_amp = DEVICE.type == "cuda"

    for mi, g_t in enumerate(sel_rebals, 1):
        dstr = str(days_str[g_t])
        p_t = p_day_map.get(dstr)
        if p_t is None:
            continue
        rows = np.flatnonzero(day_idx == g_t)
        valid_r, p_secs = [], []
        for r in rows:
            ps = p_code_map.get(codes_all[sec_idx[r]])
            if ps is not None:
                valid_r.append(r)
                p_secs.append(ps)
        if not valid_r:
            continue
        valid_r_arr = np.array(valid_r, dtype=np.int64)
        p_secs_arr = np.array(p_secs, dtype=np.int64)

        t_start = max(0, p_t - WINDOW_LEN + 1)
        L_actual = p_t - t_start + 1
        o_w = adj_o[t_start : p_t + 1, p_secs_arr].T
        h_w = adj_h[t_start : p_t + 1, p_secs_arr].T
        l_w = adj_l[t_start : p_t + 1, p_secs_arr].T
        c_w = adj_c[t_start : p_t + 1, p_secs_arr].T
        v_w = vol[t_start : p_t + 1, p_secs_arr].T
        a_w = amt[t_start : p_t + 1, p_secs_arr].T

        c_df = pd.DataFrame(c_w.T).ffill().bfill().fillna(1.0).to_numpy(dtype=np.float32).T
        o_w = np.where(np.isfinite(o_w) & (o_w > 0), o_w, c_df)
        h_w = np.where(np.isfinite(h_w) & (h_w > 0), h_w, c_df)
        l_w = np.where(np.isfinite(l_w) & (l_w > 0), l_w, c_df)
        c_w = np.where(np.isfinite(c_w) & (c_w > 0), c_w, c_df)

        anchor = np.maximum(c_w[:, -1:], 1e-6)
        X_raw = np.stack([o_w / anchor, h_w / anchor, l_w / anchor, c_w / anchor, v_w, a_w], axis=-1)
        if L_actual < WINDOW_LEN:
            pad_n = WINDOW_LEN - L_actual
            X_raw = np.concatenate([np.repeat(X_raw[:, :1, :], pad_n, axis=1), X_raw], axis=1)
            st_win = np.concatenate([np.repeat(stamp_all[t_start : t_start + 1], pad_n, axis=0), stamp_all[t_start : p_t + 1]], axis=0)
        else:
            st_win = stamp_all[t_start : p_t + 1]

        mu_w = X_raw.mean(axis=1, keepdims=True)
        sd_w = X_raw.std(axis=1, keepdims=True)
        X_norm = np.clip((X_raw - mu_w) / (sd_w + 1e-5), -5.0, 5.0).astype(np.float32)

        st_base = torch.from_numpy(st_win).to(DEVICE)
        chunks = []
        M = len(X_norm)
        for s in range(0, M, BATCH_SIZE):
            e = min(M, s + BATCH_SIZE)
            xb = torch.from_numpy(X_norm[s:e]).to(DEVICE, non_blocking=True)
            stb = st_base.unsqueeze(0).expand(e - s, -1, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_ids = tokenizer.encode(xb, half=True)
                _, ctx = model.decode_s1(z_ids[0], z_ids[1], stamp=stb)
                pooled = torch.cat([ctx[:, -1, :], ctx[:, -20:, :].mean(dim=1) - ctx.mean(dim=1), ctx[:, -20:, :].std(dim=1)], dim=-1)
            chunks.append(pooled.to(torch.float16).cpu().numpy())

        H_m = np.concatenate(chunks, axis=0)
        H_list.append(H_m)
        rd_list.append(np.full(M, dstr, dtype="<U10"))

        def _idx_to_date(arr_idx: np.ndarray) -> np.ndarray:
            out_d = np.full(len(arr_idx), "9999-12-31", dtype="<U10")
            ok = (arr_idx >= 0) & (arr_idx < len(days_str))
            out_d[ok] = days_str[arr_idx[ok]]
            return out_d

        e60_list.append(_idx_to_date(end60[valid_r_arr]))
        y60_list.append(y60_neut[valid_r_arr])
        e20_list.append(_idx_to_date(end20[valid_r_arr]))
        y20_list.append(y20_neut[valid_r_arr])
        code_list.append(codes_all[sec_idx[valid_r_arr]])
        orig_row_list.append(valid_r_arr)
        if mi % 20 == 0 or mi == len(sel_rebals):
            print(f"  [{mi}/{len(sel_rebals)}] {dstr} M={M} ({time.time()-t0:.1f}s)", flush=True)

    del model, tokenizer
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    H_all = np.concatenate(H_list, axis=0)
    rd_all = np.concatenate(rd_list, axis=0)
    e60_all = np.concatenate(e60_list, axis=0)
    y60_all = np.concatenate(y60_list, axis=0)
    e20_all = np.concatenate(e20_list, axis=0)
    y20_all = np.concatenate(y20_list, axis=0)
    codes_out = np.concatenate(code_list, axis=0)
    orig_rows_all = np.concatenate(orig_row_list, axis=0)

    # Compute reference PCA V over 2021-10..2026-09 and align signs against sealed training K_pca on 2026-12-01!
    pca_m = (rd_all >= "2021-10-01") & (rd_all < "2026-10-01")
    idx_p = np.where(pca_m)[0]
    step = max(1, len(idx_p) // 24000)
    H_sub = H_all[idx_p[::step]].astype(np.float32)
    mu_ref = H_sub.mean(axis=0, keepdims=True)
    Hc = H_sub - mu_ref
    cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
    _, eigvecs = np.linalg.eigh(cov)
    ref_V = eigvecs[:, -6:][:, ::-1].copy().astype(np.float32)

    # Match sealed K_pca on 2026-12-01 to align all 6 eigenvector signs!
    kg_key = kg["day_idx"].astype(np.int64) * 100000 + kg["sec_idx"].astype(np.int64)
    ord_k = np.argsort(kg_key)
    ks = kg_key[ord_k]

    dec_mask = rd_all == "2026-12-01"
    dec_orig = orig_rows_all[dec_mask]
    m_key = day_idx[dec_orig].astype(np.int64) * 100000 + sec_idx[dec_orig].astype(np.int64)
    pos = np.minimum(np.searchsorted(ks, m_key), len(ks) - 1)
    hit = ks[pos] == m_key
    hi = ord_k[pos[hit]]
    H_dec = H_all[dec_mask][hit].astype(np.float32)
    K_sealed = kg["K_pca"][hi].astype(np.float32)
    proj_dec = (H_dec - mu_ref) @ ref_V
    for k in range(6):
        c_raw = float(spearmanr(cs_rank_z_1d(proj_dec[:, k]), K_sealed[:, k]).statistic)
        if np.isfinite(c_raw) and c_raw < 0:
            ref_V[:, k] = -ref_V[:, k]

    # Atomic save kronos_embeddings_recent.npz
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_p = OUT_HIST.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_p,
        H=H_all,
        rebal_dates=rd_all,
        end60_dates=e60_all,
        y60_neut=y60_all,
        end20_dates=e20_all,
        y20_neut=y20_all,
        codes=codes_out,
        ref_V=ref_V,
    )
    os.replace(tmp_p, OUT_HIST)
    print(f"[3/4] Saved {OUT_HIST} ({OUT_HIST.stat().st_size/1e6:.1f} MB, N={len(H_all):,})", flush=True)

    # Rebuild 2026Q4 kronos_projector.npz and run Opus Condition-1 verification!
    Q4_DIR.mkdir(parents=True, exist_ok=True)
    K6_live, Kp20_live, Kp60_live = fit_or_load_kronos_projector(
        Q4_DIR,
        H_dec,
        OUT_HIST,
        cutoff_date="2026-11-27",
        force_retrain=True,
    )
    corrs = [round(float(spearmanr(K6_live[:, k], K_sealed[:, k]).statistic), 4) for k in range(6)]
    c_p20 = round(float(spearmanr(Kp20_live, kg["K_probe_20"][hi]).statistic), 4)
    c_p60 = round(float(spearmanr(Kp60_live, kg["K_probe_60"][hi]).statistic), 4)
    audit = {
        "n_rows_hist": int(len(H_all)),
        "date_range": [str(rd_all[0]), str(rd_all[-1])],
        "k6_spearman_vs_sealed_2026_12_01": corrs,
        "k_p20_std": round(float(np.std(Kp20_live)), 4),
        "k_p60_std": round(float(np.std(Kp60_live)), 4),
        "k_p20_spearman_vs_sealed": c_p20,
        "k_p60_spearman_vs_sealed": c_p60,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("[4/4] Opus Condition-1 Verification:", json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    assert all(c > 0.85 for c in corrs), f"K6 alignment too low: {corrs}"
    assert audit["k_p20_std"] > 0.5 and audit["k_p60_std"] > 0.5, f"Probe collapsed: {audit}"


if __name__ == "__main__":
    main()
