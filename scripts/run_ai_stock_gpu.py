# -*- coding: utf-8 -*-
"""Ballast 生产级 RTX 3090 AI 选股推理与季度滚动重训执行器（由 `env_ml` CUDA 环境子进程调用）。

职责（严格因果、零未来函数、每季度重训一次权重落盘、其余月份秒级加载前向推理）：
  1. Kronos-small (AAAI 2026) BF16 因果 K 线嵌入提取 + 因果 5 年 PCA(6) & 严格到期 Ridge 探针；
  2. AI6 的 5 个 3D 神经网络（ResGateV2 / TCNNV2 / GRUV2 / MASTERLite / TabMLite，3 种子）；
  3. 63F 多模态 3D 神经网络（`r108a`，hl=5y，Batched-CS-IC + TopK SoftSharpe，5 架构 × 3 种子）；
  4. 四代 52F Kronos-MASTER（FullMASTERBF16 / ResGate / GRU / TabM，3 种子）；
  5. TabICLv2 零梯度 3 种子 `[42, 137, 2026]` 6/12/24 月尾部上下文推理（`38F+6Kronos` 与 `50F` 两路）。

所有模型权重落盘于 `<model_dir>/<quarter_tag>/`，推理完毕自动清理显存。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TABICL_SEEDS = (42, 137, 2026)


# ---------------------------------------------------------------------------
# 1. 模型结构定义（与 19 年 OOS 封存实验 100% 一致，自包含不依赖 scratch 训练脚本）
# ---------------------------------------------------------------------------


class ResidualGatedRankNetV2(nn.Module):
    def __init__(self, n_feat: int = 38, n_cs: int = 34, d: int = 56, drop: float = 0.40):
        super().__init__()
        self.n_cs = n_cs
        self.macro_gate = nn.Sequential(nn.Linear(n_feat - n_cs, 20), nn.SiLU(), nn.Linear(20, n_cs))
        self.in_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.block2 = nn.Sequential(
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        cs = x[..., : self.n_cs]
        mac = x[..., self.n_cs :]
        gate = 2.0 * torch.sigmoid(self.macro_gate(mac))
        h = self.in_proj(torch.cat([cs * gate, mac], dim=-1))
        h = F.silu(h + self.block1(h))
        h = F.silu(h + self.block2(h))
        return self.head(h).squeeze(-1)


class TemporalCNNFusionNetV2(nn.Module):
    def __init__(self, n_feat: int = 38, seq_ch: int = 5, d_tab: int = 44, d_seq: int = 28, drop: float = 0.40):
        super().__init__()
        self.conv_short = nn.Conv1d(seq_ch, d_seq // 2, kernel_size=3, padding=1)
        self.conv_long = nn.Conv1d(seq_ch, d_seq // 2, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_seq, d_seq, kernel_size=3, padding=1)
        self.seq_norm = nn.LayerNorm(d_seq)
        self.attn_pool = nn.Linear(d_seq, 1)
        self.tab_net = nn.Sequential(
            nn.Linear(n_feat, d_tab), nn.LayerNorm(d_tab), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_tab, d_tab), nn.LayerNorm(d_tab), nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_tab + d_seq, 40), nn.LayerNorm(40), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(40, 1),
        )

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, M, T, C = s.shape
        st = s.reshape(B * M, T, C).transpose(1, 2)
        h_s = torch.cat([F.silu(self.conv_short(st)), F.silu(self.conv_long(st))], dim=1)
        h_s = F.silu(self.conv2(h_s) + h_s).transpose(1, 2)
        h_s = self.seq_norm(h_s)
        w = torch.softmax(self.attn_pool(h_s), dim=1)
        seq_vec = (h_s * w).sum(dim=1).reshape(B, M, -1)
        return self.fuse(torch.cat([self.tab_net(x), seq_vec], dim=-1)).squeeze(-1)


class TemporalGRUFusionNetV2(nn.Module):
    def __init__(self, n_feat: int = 38, seq_ch: int = 5, d_tab: int = 44, d_gru: int = 28, drop: float = 0.40):
        super().__init__()
        self.gru = nn.GRU(seq_ch, d_gru, num_layers=1, batch_first=True)
        self.gru_norm = nn.LayerNorm(d_gru)
        self.tab_net = nn.Sequential(
            nn.Linear(n_feat, d_tab), nn.LayerNorm(d_tab), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d_tab, d_tab), nn.LayerNorm(d_tab), nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_tab + d_gru, 40), nn.LayerNorm(40), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(40, 1),
        )

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, M, T, C = s.shape
        out, _ = self.gru(s.reshape(B * M, T, C))
        seq_vec = self.gru_norm(out[:, -1, :] * 0.6 + out.mean(dim=1) * 0.4).reshape(B, M, -1)
        return self.fuse(torch.cat([self.tab_net(x), seq_vec], dim=-1)).squeeze(-1)


class MASTERLiteStockTransformer(nn.Module):
    def __init__(self, n_feat: int = 38, n_cs: int = 34, seq_ch: int = 5, d: int = 48, n_heads: int = 4, n_latents: int = 16, drop: float = 0.35):
        super().__init__()
        self.n_cs = n_cs
        self.macro_gate = nn.Sequential(nn.Linear(n_feat - n_cs, 20), nn.SiLU(), nn.Linear(20, n_cs))
        self.seq_conv = nn.Conv1d(seq_ch, 16, kernel_size=3, padding=1)
        self.in_proj = nn.Sequential(nn.Linear(n_feat + 16, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop))
        self.latents = nn.Parameter(torch.randn(1, n_latents, d) * 0.05)
        self.attn_in = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.attn_out = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d * 2, d))
        self.norm3 = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, M, T, C = s.shape
        cs = x[..., : self.n_cs]
        mac = x[..., self.n_cs :]
        gate = 2.0 * torch.sigmoid(self.macro_gate(mac))
        st = s.reshape(B * M, T, C).transpose(1, 2)
        s_feat = F.silu(self.seq_conv(st)).mean(dim=-1).reshape(B, M, 16)
        h = self.in_proj(torch.cat([cs * gate, mac, s_feat], dim=-1))
        kpm = ~mask
        lat = self.latents.expand(B, -1, -1)
        z, _ = self.attn_in(lat, h, h, key_padding_mask=kpm, need_weights=False)
        z = self.norm1(lat + z)
        h_cross, _ = self.attn_out(h, z, z, need_weights=False)
        h = self.norm2(h + h_cross)
        h = self.norm3(h + self.ffn(h))
        return self.head(h).squeeze(-1)


class TabMLiteEnsemble(nn.Module):
    def __init__(self, n_feat: int = 38, k: int = 8, d: int = 64, drop: float = 0.35):
        super().__init__()
        self.k = k
        self.r1 = nn.Parameter(torch.ones(k, n_feat) + 0.1 * torch.randn(k, n_feat))
        self.s1 = nn.Parameter(torch.ones(k, d) + 0.1 * torch.randn(k, d))
        self.fc1 = nn.Linear(n_feat, d)
        self.ln1 = nn.LayerNorm(d)
        self.r2 = nn.Parameter(torch.ones(k, d) + 0.1 * torch.randn(k, d))
        self.s2 = nn.Parameter(torch.ones(k, d) + 0.1 * torch.randn(k, d))
        self.fc2 = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.heads = nn.Linear(d, k)

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xk = x.unsqueeze(2) * self.r1.view(1, 1, self.k, -1)
        h = self.fc1(xk) * self.s1.view(1, 1, self.k, -1)
        h = self.drop(F.silu(self.ln1(h)))
        h2 = self.fc2(h * self.r2.view(1, 1, self.k, -1)) * self.s2.view(1, 1, self.k, -1)
        h = F.silu(self.ln2(h + self.drop(h2)))
        out_k = (h * self.heads.weight.view(1, 1, self.k, -1)).sum(dim=-1) + self.heads.bias.view(1, 1, self.k)
        return out_k.mean(dim=-1)


class FullMASTERBF16Single(nn.Module):
    """四代 52F 完整跨股自注意力 MASTER（BF16 + PyTorch SDPA，单 60D 主头）。"""

    def __init__(self, n_feat: int = 52, d_model: int = 96, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.mkt_gate = nn.Sequential(
            nn.Linear(n_feat * 2, 64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, n_feat)
        )
        self.feat_proj = nn.Sequential(
            nn.Linear(n_feat, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout)
        )
        self.seq_gru = nn.GRU(input_size=5, hidden_size=32, num_layers=1, batch_first=True)
        self.seq_proj = nn.Linear(32, d_model)
        self.fuse_norm = nn.LayerNorm(d_model)
        self.qkv1 = nn.Linear(d_model, d_model * 3)
        self.o1 = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
        )
        self.qkv2 = nn.Linear(d_model, d_model * 3)
        self.o2 = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def _cs_attn(self, h: torch.Tensor, qkv_proj: nn.Linear, o_proj: nn.Linear, mask: torch.Tensor) -> torch.Tensor:
        B, M, D = h.shape
        qkv = qkv_proj(h).view(B, M, 3, self.n_heads, D // self.n_heads)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_mask = mask.unsqueeze(1).unsqueeze(2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.10 if self.training else 0.0)
        return o_proj(out.transpose(1, 2).contiguous().view(B, M, D))

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.float().unsqueeze(-1)
        cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_mean = (x * mf).sum(dim=1, keepdim=True) / cnt
        m_std = torch.sqrt(((x - m_mean).pow(2) * mf).sum(dim=1, keepdim=True) / cnt + 1e-5)
        gate = 2.0 * torch.sigmoid(self.mkt_gate(torch.cat([m_mean, m_std], dim=-1)))
        xg = x * gate
        B, M, L, C = s.shape
        _, h_seq = self.seq_gru(s.view(B * M, L, C))
        h_seq = self.seq_proj(h_seq[-1].view(B, M, -1))
        h = self.fuse_norm(self.feat_proj(xg) + 0.5 * h_seq)
        h = h + self._cs_attn(self.ln1(h), self.qkv1, self.o1, mask)
        h = h + self.ff1(h)
        h = h + self._cs_attn(self.ln2(h), self.qkv2, self.o2, mask)
        h = h + self.ff2(h)
        return self.head(self.out_norm(h)).squeeze(-1)


# ---------------------------------------------------------------------------
# 2. 损失函数与横截面工具
# ---------------------------------------------------------------------------


def batched_cs_ic_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w_month: torch.Tensor, top_w: float = 0.20) -> torch.Tensor:
    mf = mask.float()
    cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
    p_mean = (pred * mf).sum(dim=1, keepdim=True) / cnt
    y_mean = (target * mf).sum(dim=1, keepdim=True) / cnt
    p = (pred - p_mean) * mf
    y = (target - y_mean) * mf
    p_ss = (p * p).sum(dim=1)
    y_ss = (y * y).sum(dim=1)
    corr = (p * y).sum(dim=1) / torch.sqrt(p_ss * y_ss + 1e-8)
    p_std = torch.sqrt(p_ss / cnt.squeeze(1) + 1e-6).unsqueeze(1)
    y_std = torch.sqrt(y_ss / cnt.squeeze(1) + 1e-6).unsqueeze(1)
    ext_w = 1.0 + 1.2 * (target.abs() > 0.65).float()
    aux = (ext_w * ((p / p_std) - (y / y_std)) ** 2 * mf).sum(dim=1) / cnt.squeeze(1)
    loss_m = -corr + top_w * aux
    return (loss_m * w_month).sum() / w_month.sum().clamp(min=1e-6)


def batched_cs_ic_and_topk_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    tau: float = 0.22,
    w_topk: float = 0.30,
) -> torch.Tensor:
    mf = mask.float()
    cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
    pm = (pred * mf).sum(dim=1, keepdim=True) / cnt
    ym = (target * mf).sum(dim=1, keepdim=True) / cnt
    dp = (pred - pm) * mf
    dy = (target - ym) * mf
    p_std = torch.sqrt((dp * dp).sum(dim=1, keepdim=True) / cnt + 1e-6)
    y_std = torch.sqrt((dy * dy).sum(dim=1, keepdim=True) / cnt + 1e-6)
    cov = (dp * dy).sum(dim=1) / cnt.squeeze(1)
    ic = cov / (p_std.squeeze(1) * y_std.squeeze(1) + 1e-6)
    loss_ic = -(ic * weights).sum() / weights.sum().clamp_min(1e-6)
    p_z = dp / p_std
    logits = torch.where(mask, p_z / tau, torch.full_like(p_z, -1e9))
    w_soft = torch.softmax(logits, dim=1)
    y_z = dy / y_std
    topk_ret = (w_soft * y_z).sum(dim=1)
    loss_topk = -(topk_ret * weights).sum() / weights.sum().clamp_min(1e-6)
    return (1.0 - w_topk) * loss_ic + w_topk * loss_topk


def cs_rank_z_1d(v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float32)
    ok = np.isfinite(v)
    n = int(ok.sum())
    if n < 10:
        return out
    order = np.argsort(v[ok], kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32)
    out[ok] = (ranks / max(n - 1.0, 1.0) - 0.5) * 3.4641016
    return out


def cs_rank_z_2d(mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float32)
    for j in range(mat.shape[1]):
        out[:, j] = cs_rank_z_1d(mat[:, j])
    return out


def zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return ((v - np.mean(v)) / (np.std(v) + 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Kronos-small BF16 因果 K 线推理 + 因果 PCA/Probe 拟合与投影
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_kronos_batch(
    windows: np.ndarray,
    stamps: np.ndarray,
    kronos_repo: Path,
    batch_size: int = 512,
) -> np.ndarray:
    """对单月 (M, 120, 6) 因果 K 线窗口跑 Kronos-small BF16 推理，返回 (M, 3*d_model) float16。"""
    if str(kronos_repo) not in sys.path:
        sys.path.insert(0, str(kronos_repo))
    from model import Kronos, KronosTokenizer

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base", local_files_only=True).to(DEVICE).eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small", local_files_only=True).to(DEVICE).eval()

    M = len(windows)
    st_base = torch.from_numpy(stamps.astype(np.float32)).to(DEVICE)
    chunks = []
    use_amp = DEVICE.type == "cuda"
    for s in range(0, M, batch_size):
        e = min(M, s + batch_size)
        xb = torch.from_numpy(windows[s:e].astype(np.float32)).to(DEVICE, non_blocking=True)
        stb = st_base.unsqueeze(0).expand(e - s, -1, -1)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_ids = tokenizer.encode(xb, half=True)
                _, ctx = model.decode_s1(z_ids[0], z_ids[1], stamp=stb)
                pooled = torch.cat([ctx[:, -1, :], ctx[:, -20:, :].mean(dim=1) - ctx.mean(dim=1), ctx[:, -20:, :].std(dim=1)], dim=-1)
        else:
            z_ids = tokenizer.encode(xb, half=True)
            _, ctx = model.decode_s1(z_ids[0], z_ids[1], stamp=stb)
            pooled = torch.cat([ctx[:, -1, :], ctx[:, -20:, :].mean(dim=1) - ctx.mean(dim=1), ctx[:, -20:, :].std(dim=1)], dim=-1)
        chunks.append(pooled.to(torch.float16).cpu().numpy())

    del model, tokenizer
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0)


def fit_or_load_kronos_projector(
    q_dir: Path,
    h_cur: np.ndarray,
    hist_kronos_path: Path | None,
    cutoff_date: str,
    force_retrain: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用季度落盘的 Kronos PCA(6) + Ridge60 探针把当月 H_cur (M, 768) 投影为 K6 / K_p20 / K_p60。"""
    proj_path = q_dir / "kronos_projector.npz"
    if (not force_retrain) and proj_path.is_file():
        z = np.load(proj_path)
        mu = z["mu"].astype(np.float32)
        V = z["V"].astype(np.float32)
        w60 = z["w60"].astype(np.float32)
        b60 = float(z["b60"])
        w20 = z["w20"].astype(np.float32)
        b20 = float(z["b20"])
    elif hist_kronos_path is not None and hist_kronos_path.is_file():
        hz = np.load(hist_kronos_path, allow_pickle=True)
        H_all = hz["H"].astype(np.float32)
        dates_h = hz["rebal_dates"].astype(str)
        end60_h = hz["end60_dates"].astype(str)
        y60_h = hz["y60_neut"].astype(np.float32)
        pca_mask = dates_h < cutoff_date
        if int(pca_mask.sum()) >= 1000:
            idx_p = np.where(pca_mask)[0]
            step = max(1, len(idx_p) // 24000)
            H_sub = H_all[idx_p[::step]]
        else:
            H_sub = h_cur.astype(np.float32)
        mu = H_sub.mean(axis=0, keepdims=True)
        Hc = H_sub - mu
        cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
        _, eigvecs = np.linalg.eigh(cov)
        V = eigvecs[:, -6:][:, ::-1].copy().astype(np.float32)
        # 严格对齐 PCA 特征向量符号（优先对齐历史库中的训练参考基 ref_V，其次对齐上一季度投影基），杜绝跨季反号
        ref_V = None
        if "ref_V" in hz.files:
            ref_V = hz["ref_V"].astype(np.float32)
        else:
            prev_projs = sorted(p for p in q_dir.parent.glob("*/kronos_projector.npz") if p.parent.name < q_dir.name)
            if prev_projs:
                try:
                    ref_V = np.load(prev_projs[-1])["V"].astype(np.float32)
                except Exception:
                    ref_V = None
        if ref_V is not None and ref_V.shape == V.shape:
            for k in range(6):
                if float(np.dot(V[:, k], ref_V[:, k])) < 0.0:
                    V[:, k] = -V[:, k]

        tr_mask = (end60_h <= cutoff_date) & np.isfinite(y60_h)
        if tr_mask.sum() >= 1000:
            idx_r = np.where(tr_mask)[0]
            step = max(1, len(idx_r) // 45000)
            idx_rs = idx_r[::step]
            rdg = Ridge(alpha=5000.0, solver="cholesky")
            rdg.fit(H_all[idx_rs], y60_h[idx_rs])
            w60 = rdg.coef_.astype(np.float32)
            b60 = float(rdg.intercept_)
        else:
            w60 = np.zeros(h_cur.shape[1], dtype=np.float32)
            b60 = 0.0
        # 若历史库已回填独立 20 日中性化标签（end20_dates / y20_neut），独立拟合 20d 探针，绝不误把 60d 权重覆写给 20d
        if "end20_dates" in hz.files and "y20_neut" in hz.files:
            end20_h = hz["end20_dates"].astype(str)
            y20_h = hz["y20_neut"].astype(np.float32)
            tr20_mask = (end20_h <= cutoff_date) & np.isfinite(y20_h)
            if int(tr20_mask.sum()) >= 1000:
                idx20 = np.where(tr20_mask)[0]
                step20 = max(1, len(idx20) // 45000)
                rdg20 = Ridge(alpha=5000.0, solver="cholesky")
                rdg20.fit(H_all[idx20[::step20]], y20_h[idx20[::step20]])
                w20 = rdg20.coef_.astype(np.float32)
                b20 = float(rdg20.intercept_)
            else:
                w20 = np.zeros(h_cur.shape[1], dtype=np.float32)
                b20 = 0.0
        else:
            # 缺独立 20d 标签时明确停用 20d 探针（置零），绝不误把 60d 系数复制给 20d
            w20 = np.zeros(h_cur.shape[1], dtype=np.float32)
            b20 = 0.0
        np.savez_compressed(proj_path, mu=mu, V=V, w60=w60, b60=np.array(b60), w20=w20, b20=np.array(b20))
    else:
        # 仅当尚无任何历史 Kronos embedding 库时，用当月截面本身做无监督 PCA（零未来信息），探针置零
        H_sub = h_cur.astype(np.float32)
        mu = H_sub.mean(axis=0, keepdims=True)
        Hc = H_sub - mu
        cov = (Hc.T @ Hc) / max(len(Hc) - 1, 1)
        _, eigvecs = np.linalg.eigh(cov)
        V = eigvecs[:, -6:][:, ::-1].copy().astype(np.float32)
        # 严格对齐 PCA 特征向量符号（优先对齐历史库中的训练参考基 ref_V，其次对齐上一季度投影基），杜绝跨季反号
        ref_V = None
        if "ref_V" in hz.files:
            ref_V = hz["ref_V"].astype(np.float32)
        else:
            prev_projs = sorted(p for p in q_dir.parent.glob("*/kronos_projector.npz") if p.parent.name < q_dir.name)
            if prev_projs:
                try:
                    ref_V = np.load(prev_projs[-1])["V"].astype(np.float32)
                except Exception:
                    ref_V = None
        if ref_V is not None and ref_V.shape == V.shape:
            for k in range(6):
                if float(np.dot(V[:, k], ref_V[:, k])) < 0.0:
                    V[:, k] = -V[:, k]
        w60 = np.zeros(h_cur.shape[1], dtype=np.float32)
        b60 = 0.0
        w20, b20 = w60.copy(), 0.0
        np.savez_compressed(proj_path, mu=mu, V=V, w60=w60, b60=np.array(b60), w20=w20, b20=np.array(b20))

    Hf = h_cur.astype(np.float32)
    proj = (Hf - mu) @ V
    K6 = np.column_stack([cs_rank_z_1d(proj[:, k]) for k in range(6)]).astype(np.float32)
    p60 = Hf @ w60 + b60
    p20 = Hf @ w20 + b20
    K_p60 = cs_rank_z_1d(p60) if float(np.std(p60)) > 1e-8 else np.zeros(len(Hf), dtype=np.float32)
    K_p20 = cs_rank_z_1d(p20) if float(np.std(p20)) > 1e-8 else np.zeros(len(Hf), dtype=np.float32)
    return K6, K_p20, K_p60


# ---------------------------------------------------------------------------
# 4. 3D 批处理训练与前向推理辅助
# ---------------------------------------------------------------------------


def _pack_months_3d(
    X_flat: np.ndarray,
    S_flat: np.ndarray,
    y_flat: np.ndarray,
    month_ids: np.ndarray,
    month_dates: list[str],
    valid_month_indices: list[int],
    halflife_months: float = 60.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    slices = [np.where(month_ids == mi)[0] for mi in valid_month_indices]
    m_max = max(len(ix) for ix in slices)
    n_m = len(slices)
    n_feat = X_flat.shape[1]
    X_pad = np.zeros((n_m, m_max, n_feat), dtype=np.float32)
    S_pad = np.zeros((n_m, m_max, 12, 5), dtype=np.float32)
    Y_pad = np.zeros((n_m, m_max), dtype=np.float32)
    M_pad = np.zeros((n_m, m_max), dtype=bool)

    last_mi = valid_month_indices[-1]
    w_arr = np.empty(n_m, dtype=np.float32)
    for k, (mi, ix) in enumerate(zip(valid_month_indices, slices)):
        L = len(ix)
        X_pad[k, :L] = np.nan_to_num(X_flat[ix], nan=0.0)
        S_pad[k, :L] = np.nan_to_num(S_flat[ix], nan=0.0)
        yv = y_flat[ix]
        ok = np.isfinite(yv)
        Y_pad[k, :L] = np.where(ok, yv, 0.0)
        M_pad[k, :L] = ok
        age_m = max(last_mi - mi, 0)
        w_arr[k] = float(np.exp(-np.log(2.0) * age_m / halflife_months))
    w_arr /= max(float(w_arr.mean()), 1e-6)
    return (
        torch.from_numpy(X_pad).to(DEVICE),
        torch.from_numpy(S_pad).to(DEVICE),
        torch.from_numpy(Y_pad).to(DEVICE),
        torch.from_numpy(M_pad).to(DEVICE),
        torch.from_numpy(w_arr).to(DEVICE),
    )


def _train_or_infer_family(
    ckpt_path: Path,
    specs: list[tuple[str, type[nn.Module], dict]],
    loss_fn,
    X_tr_flat: np.ndarray,
    S_tr_flat: np.ndarray,
    y_tr_flat: np.ndarray,
    month_ids: np.ndarray,
    month_dates: list[str],
    valid_months: list[int],
    X_cur: np.ndarray,
    S_cur: np.ndarray,
    *,
    force_retrain: bool,
    n_seeds: int = 3,
    epochs: int = 24,
    batch_months: int = 24,
    lr: float = 2.8e-3,
    weight_decay: float = 3.5e-2,
    seed_base: int = 4200,
    use_bf16: bool = False,
) -> tuple[dict[str, np.ndarray], bool]:
    retrained = force_retrain or (not ckpt_path.is_file())
    state_bundle: dict[str, list[dict]] = {}

    if retrained:
        X_g, S_g, Y_g, M_g, W_g = _pack_months_3d(X_tr_flat, S_tr_flat, y_tr_flat, month_ids, month_dates, valid_months)
        n_m = X_g.shape[0]
        for arch_i, (name, cls, kwargs) in enumerate(specs):
            seeds_sd = []
            for s_i in range(n_seeds):
                torch.manual_seed(seed_base + arch_i * 100 + s_i)
                if DEVICE.type == "cuda":
                    torch.cuda.manual_seed_all(seed_base + arch_i * 100 + s_i)
                model = cls(**kwargs).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                model.train()
                for _ep in range(epochs):
                    perm = torch.randperm(n_m, device=DEVICE)
                    for b0 in range(0, n_m, batch_months):
                        sel = perm[b0 : b0 + batch_months]
                        opt.zero_grad(set_to_none=True)
                        if use_bf16 and DEVICE.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                out = model(X_g[sel], S_g[sel], M_g[sel])
                                loss = loss_fn(out.float(), Y_g[sel], M_g[sel], W_g[sel])
                        else:
                            out = model(X_g[sel], S_g[sel], M_g[sel])
                            loss = loss_fn(out, Y_g[sel], M_g[sel], W_g[sel])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                seeds_sd.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
                del model, opt, sched
            state_bundle[name] = seeds_sd
        del X_g, S_g, Y_g, M_g, W_g
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save(state_bundle, tmp)
        os.replace(tmp, ckpt_path)
    else:
        state_bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # 当前月前向推理
    x_te = torch.from_numpy(np.nan_to_num(X_cur, nan=0.0).astype(np.float32)).unsqueeze(0).to(DEVICE)
    s_te = torch.from_numpy(np.nan_to_num(S_cur, nan=0.0).astype(np.float32)).unsqueeze(0).to(DEVICE)
    m_te = torch.ones((1, len(X_cur)), dtype=torch.bool, device=DEVICE)

    preds: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, cls, kwargs in specs:
            seed_outs = []
            for sd in state_bundle[name]:
                model = cls(**kwargs).to(DEVICE)
                model.load_state_dict(sd)
                model.eval()
                if use_bf16 and DEVICE.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pr = model(x_te, s_te, m_te)[0].float().cpu().numpy()
                else:
                    pr = model(x_te, s_te, m_te)[0].cpu().numpy()
                seed_outs.append(zscore_1d(pr))
                del model
            preds[name] = zscore_1d(np.mean(seed_outs, axis=0))

    del x_te, s_te, m_te
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return preds, retrained


# ---------------------------------------------------------------------------
# 5. TabICLv2 零梯度 3 种子 6/12/24 月尾部上下文推理
# ---------------------------------------------------------------------------


def infer_tabicl_multiscale(
    X_hist: np.ndarray,
    y_hist: np.ndarray,
    month_ids: np.ndarray,
    valid_months: list[int],
    X_cur: np.ndarray,
) -> np.ndarray:
    from tabicl import TabICLClassifier

    tail_by_m: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for mi in valid_months:
        ix = np.where((month_ids == mi) & np.isfinite(y_hist))[0]
        if len(ix) < 80:
            continue
        yv = y_hist[ix]
        hi_cut = float(np.percentile(yv, 85))
        lo_cut = float(np.percentile(yv, 15))
        keep = (yv >= hi_cut) | (yv <= lo_cut)
        ix_k = ix[keep]
        lab = (yv[keep] >= hi_cut).astype(np.int64)
        tail_by_m[mi] = (ix_k, lab)

    avail = [mi for mi in valid_months if mi in tail_by_m]
    if len(avail) < 6:
        return np.zeros(len(X_cur), dtype=np.float32)

    X_te = np.nan_to_num(X_cur, nan=0.0).astype(np.float32)
    X_tr_all = np.nan_to_num(X_hist, nan=0.0).astype(np.float32)
    dev_str = "cuda" if DEVICE.type == "cuda" else "cpu"
    bs_icl = 4
    if dev_str == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < int(1.5 * 1024**3):
                dev_str = "cpu"
                bs_icl = 2
            elif free_b < int(3.5 * 1024**3):
                bs_icl = 1
        except Exception:
            pass

    seed_preds = []
    for sd in TABICL_SEEDS:
        clf = TabICLClassifier(device=dev_str, n_estimators=4, batch_size=bs_icl, random_state=sd, verbose=False)
        probs_bag = []
        for span_m in (6, 12, 24):
            use_ms = avail[-span_m:] if len(avail) >= span_m else avail
            ix_all = np.concatenate([tail_by_m[m][0] for m in use_ms])
            y_all = np.concatenate([tail_by_m[m][1] for m in use_ms])
            if len(ix_all) > 12000:
                ix_all = ix_all[-12000:]
                y_all = y_all[-12000:]
            clf.fit(X_tr_all[ix_all], y_all)
            pr = clf.predict_proba(X_te)[:, 1]
            probs_bag.append(zscore_1d(pr))
            if dev_str == "cuda":
                torch.cuda.empty_cache()
        seed_preds.append(zscore_1d(np.mean(probs_bag, axis=0)))
        del clf
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return zscore_1d(np.mean(seed_preds, axis=0))


# ---------------------------------------------------------------------------
# 6. CLI 入口
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Ballast RTX 3090 月度 AI 选股推理与季度滚动重训")
    parser.add_argument("--payload", required=True, help="输入特征包 .npz 路径")
    parser.add_argument("--history", required=True, help="历史月度特征库 .npz 路径")
    parser.add_argument("--kronos-history", default="", help="历史 Kronos embedding 库 .npz 路径（可选）")
    parser.add_argument("--model-dir", required=True, help="模型持久化根目录")
    parser.add_argument("--half-tag", required=True, help="神经网络/树半年重训标签，如 2027H1（1月/7月重训，与19年回测同频）")
    parser.add_argument("--quarter-tag", required=True, help="Kronos PCA/探针季度重拟合标签，如 2027Q1（1/4/7/10月）")
    parser.add_argument("--cutoff-date", required=True, help="严格因果截断日 YYYY-MM-DD（仅用 end60_date <= cutoff_date 样本）")
    parser.add_argument("--kronos-repo", default=r"N:\投资系统\数据\模型\训练底座\kronos_repo", help="Kronos 模型源码目录")
    parser.add_argument("--out", required=True, help="输出预测 .npz 路径")
    parser.add_argument("--force-retrain", action="store_true", help="强制当月执行全量季度重训")
    parser.add_argument("--skip-kronos", action="store_true", help="跳过 Kronos 推理（仅用于单测或已提供 K6 特征）")
    args = parser.parse_args()

    t0 = time.time()
    h_dir = Path(args.model_dir) / args.half_tag
    q_dir = Path(args.model_dir) / args.quarter_tag
    h_dir.mkdir(parents=True, exist_ok=True)
    q_dir.mkdir(parents=True, exist_ok=True)

    cur = np.load(args.payload, allow_pickle=True)
    hist = np.load(args.history, allow_pickle=True)

    X38_cur = cur["X38"].astype(np.float32)
    S_cur = cur["S"].astype(np.float32)
    G6_cur = cur["G6"].astype(np.float32)
    M7_cur = cur["M7"].astype(np.float32)
    PA4_cur = cur["PA4"].astype(np.float32)

    # 1) Kronos-small BF16 推理与投影
    t_k = time.time()
    if args.skip_kronos and "K6" in cur.files:
        K6_cur = cur["K6"].astype(np.float32)
        K_p20_cur = cur["K_p20"].astype(np.float32)
        K_p60_cur = cur["K_p60"].astype(np.float32)
        H_cur = np.zeros((len(X38_cur), 1), dtype=np.float16)
    else:
        H_cur = extract_kronos_batch(cur["kronos_windows"], cur["kronos_stamps"], Path(args.kronos_repo))
        hk_p = Path(args.kronos_history) if args.kronos_history else None
        K6_cur, K_p20_cur, K_p60_cur = fit_or_load_kronos_projector(
            q_dir, H_cur, hk_p, args.cutoff_date, args.force_retrain
        )
    sec_kronos = round(time.time() - t_k, 2)

    # 2) 组装历史严格到期训练集（end60_date <= cutoff_date 且 rebal_date < cutoff_date）
    h_dates = hist["rebal_dates"].astype(str)
    h_end60 = hist["end60_dates"].astype(str)
    h_y60 = hist["y60_neut"].astype(np.float32)
    uniq_dates = sorted(set(h_dates.tolist()))
    d_to_mi = {d: i for i, d in enumerate(uniq_dates)}
    h_mids = np.array([d_to_mi[d] for d in h_dates], dtype=np.int32)

    valid_months = []
    for mi, d in enumerate(uniq_dates):
        if d >= args.cutoff_date:
            continue
        m_row = (h_mids == mi) & (h_end60 <= args.cutoff_date) & np.isfinite(h_y60)
        if int(m_row.sum()) >= 100:
            valid_months.append(mi)
    if len(valid_months) < 12:
        raise RuntimeError(f"严格到期历史月份不足（仅 {len(valid_months)} 月，cutoff={args.cutoff_date}）")

    X38_h = hist["X38"].astype(np.float32)
    S_h = hist["S"].astype(np.float32)
    G6_h = np.nan_to_num(hist["G6"].astype(np.float32), nan=0.0)
    K6_h = np.nan_to_num(hist["K6"].astype(np.float32), nan=0.0)
    Kp20_h = np.nan_to_num(hist["K_p20"].astype(np.float32), nan=0.0)[:, None]
    Kp60_h = np.nan_to_num(hist["K_p60"].astype(np.float32), nan=0.0)[:, None]
    M7_h = np.nan_to_num(hist["M7"].astype(np.float32), nan=0.0)
    PA4_h = np.nan_to_num(hist["PA4"].astype(np.float32), nan=0.0)

    # 历史和当月 52F (V4 Kronos-MASTER) 与 63F (r108a 多模态) 与 44F/50F (TabICLv2)
    X52_h = np.concatenate([X38_h, G6_h, K6_h, Kp20_h, Kp60_h], axis=1)
    X52_cur = np.concatenate([X38_cur, G6_cur, K6_cur, K_p20_cur[:, None], K_p60_cur[:, None]], axis=1)

    new25_h = np.concatenate([K6_h, Kp20_h, Kp60_h, G6_h, M7_h, PA4_h], axis=1)
    new25_h_z = np.zeros_like(new25_h, dtype=np.float32)
    for mi in set(valid_months):
        mk = h_mids == mi
        new25_h_z[mk] = cs_rank_z_2d(new25_h[mk])
    X63_h = np.concatenate([X38_h[:, :34], new25_h_z, X38_h[:, 34:]], axis=1)

    new25_cur = np.concatenate([K6_cur, K_p20_cur[:, None], K_p60_cur[:, None], G6_cur, M7_cur, PA4_cur], axis=1)
    X63_cur = np.concatenate([X38_cur[:, :34], cs_rank_z_2d(new25_cur), X38_cur[:, 34:]], axis=1)

    X44_h = np.concatenate([X38_h, K6_h], axis=1)
    X44_cur = np.concatenate([X38_cur, K6_cur], axis=1)
    X50_h = np.concatenate([X38_h, G6_h, K6_h], axis=1)
    X50_cur = np.concatenate([X38_cur, G6_cur, K6_cur], axis=1)

    # 3) AI6 的 5 个 3D 神经网络（38F，每半年重训落盘）
    t_nn = time.time()
    specs_v2 = [
        ("resgate", ResidualGatedRankNetV2, {"n_feat": 38, "n_cs": 34}),
        ("cnn", TemporalCNNFusionNetV2, {"n_feat": 38}),
        ("gru", TemporalGRUFusionNetV2, {"n_feat": 38}),
        ("master", MASTERLiteStockTransformer, {"n_feat": 38, "n_cs": 34}),
        ("tabm", TabMLiteEnsemble, {"n_feat": 38}),
    ]
    nn_v2_preds, ret_v2 = _train_or_infer_family(
        h_dir / "nn_v2_38f.pt", specs_v2, batched_cs_ic_loss,
        X38_h, S_h, h_y60, h_mids, uniq_dates, valid_months, X38_cur, S_cur,
        force_retrain=args.force_retrain, n_seeds=3, epochs=24, seed_base=4200,
    )
    sec_v2 = round(time.time() - t_nn, 2)

    # 4) 63F 多模态 5 个 3D 神经网络（r108a，每半年重训落盘）
    t_mm = time.time()
    specs_mm63 = [
        ("resgate", ResidualGatedRankNetV2, {"n_feat": 63, "n_cs": 59, "d": 64}),
        ("cnn", TemporalCNNFusionNetV2, {"n_feat": 63, "d_tab": 52, "d_seq": 28}),
        ("gru", TemporalGRUFusionNetV2, {"n_feat": 63, "d_tab": 52, "d_gru": 28}),
        ("master", MASTERLiteStockTransformer, {"n_feat": 63, "n_cs": 59, "d": 56}),
        ("tabm", TabMLiteEnsemble, {"n_feat": 63, "d": 56}),
    ]
    mm63_preds, ret_mm63 = _train_or_infer_family(
        h_dir / "mm63_hl5y.pt", specs_mm63, batched_cs_ic_and_topk_loss,
        X63_h, S_h, h_y60, h_mids, uniq_dates, valid_months, X63_cur, S_cur,
        force_retrain=args.force_retrain, n_seeds=3, epochs=22, seed_base=9900,
    )
    sec_mm63 = round(time.time() - t_mm, 2)

    # 5) 四代 52F Kronos-MASTER（4 架构 × 3 种子，每半年重训落盘）
    t_v4 = time.time()
    specs_v4 = [
        ("fullmaster", FullMASTERBF16Single, {"n_feat": 52, "d_model": 96, "n_heads": 4}),
        ("resgate", ResidualGatedRankNetV2, {"n_feat": 52, "n_cs": 48, "d": 64}),
        ("gru", TemporalGRUFusionNetV2, {"n_feat": 52, "d_tab": 52, "d_gru": 28}),
        ("tabm", TabMLiteEnsemble, {"n_feat": 52, "d": 56}),
    ]
    v4_preds, ret_v4 = _train_or_infer_family(
        h_dir / "v4_master_52f.pt", specs_v4, batched_cs_ic_and_topk_loss,
        X52_h, S_h, h_y60, h_mids, uniq_dates, valid_months, X52_cur, S_cur,
        force_retrain=args.force_retrain, n_seeds=3, epochs=20, batch_months=16, seed_base=14200, use_bf16=True,
    )
    sec_v4 = round(time.time() - t_v4, 2)

    # 6) TabICLv2 零梯度 3 种子两路（38F+6Kronos 供 Alpha-Max/r108a，50F 供四代 Kronos 双核）
    t_tic = time.time()
    tabicl_44 = infer_tabicl_multiscale(X44_h, h_y60, h_mids, valid_months, X44_cur)
    tabicl_50 = infer_tabicl_multiscale(X50_h, h_y60, h_mids, valid_months, X50_cur)
    sec_tabicl = round(time.time() - t_tic, 2)

    retrained_any = bool(ret_v2 or ret_mm63 or ret_v4)
    meta = {
        "half_tag": args.half_tag,
        "quarter_tag": args.quarter_tag,
        "cutoff_date": args.cutoff_date,
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "train_months": len(valid_months),
        "train_last_month": uniq_dates[valid_months[-1]],
        "n_stocks": int(len(X38_cur)),
        "retrained": retrained_any,
        "timings_sec": {
            "kronos": sec_kronos,
            "nn_v2": sec_v2,
            "mm63": sec_mm63,
            "v4_master": sec_v4,
            "tabicl": sec_tabicl,
            "total": round(time.time() - t0, 2),
        },
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if retrained_any or not (h_dir / "manifest.json").is_file():
        (h_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_dict = {
        "K6": K6_cur,
        "K_p20": K_p20_cur,
        "K_p60": K_p60_cur,
        "H_cur": H_cur,
        "tabicl_38f_6k": tabicl_44,
        "tabicl_50f": tabicl_50,
        "meta_json": np.array(json.dumps(meta, ensure_ascii=False)),
    }
    for k, v in nn_v2_preds.items():
        out_dict[f"nn_v2_{k}"] = v
    for k, v in mm63_preds.items():
        out_dict[f"mm63_{k}"] = v
    for k, v in v4_preds.items():
        out_dict[f"v4_{k}"] = v

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out_dict)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
