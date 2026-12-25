# -*- coding: utf-8 -*-
"""Ballast 自研世界模型 `Ballast-JEPA-PA v2` 生产级 RTX 3090 训练与月度推理执行器（由 `env_ml` CUDA 子进程调用）。

设计遵循《自研世界模型持续进化计划与升级门禁》：
  - 独立版本化权重归档：`<model_dir>/v2/<half_tag>/`（永不覆盖历史版本）；
  - 严格两阶段解耦训练（纯 SSL MC-JEPA + SIGReg + FP32 SADL → 独立梯度双先验锚 → 编码器保护低学习率精调）；
  - 三架构互补异构家族（JEPA_ResGate_PA / JEPA_WaveNet_PA / JEPA_TabM_LongMem）× 3 确定性种子 [42, 137, 2026]；
  - 完整输出每只股票的三架构原始打分、攻防双头打分与架构分歧度（供二阶元融合与置信度集中度使用）；
  - 内置防坍塌体检熔断闸（erank_H / cos_H / std_z），若重训异常自动返回 unhealthy 状态供主控回退上一健康版本。
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

import sys
torch.set_num_threads(4)


def _select_device(min_free_gb: float = 6.0) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        free_bytes, _total = torch.cuda.mem_get_info()
        if free_bytes < int(min_free_gb * (1024 ** 3)):
            print(f"[run_jepa_pa_gpu] GPU 空闲显存仅 {free_bytes / (1024 ** 3):.2f} GB < {min_free_gb:.1f} GB，安全切 CPU 防止 OOM", file=sys.stderr)
            return torch.device("cpu")
    except Exception:
        return torch.device("cpu")
    return torch.device("cuda")


DEVICE = _select_device(6.0)
SEEDS = (42, 137, 2026)
ARCH_SPECS = (
    ("JEPA_ResGate_PA", 5.0),
    ("JEPA_WaveNet_PA", 5.0),
    ("JEPA_TabM_LongMem", 10.0),
)


# ---------------------------------------------------------------------------
# 1. SIGReg + FP32 SADL 防坍塌几何与诊断（严格对齐一线 arXiv 论文）
# ---------------------------------------------------------------------------


def sigreg_loss(z: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    z32 = z.float()
    N, D = z32.shape
    if N < 16:
        return torch.tensor(0.0, device=z.device)
    dirs = torch.randn(D, n_slices, device=z.device, dtype=torch.float32)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-6)
    proj = z32 @ dirs
    mean_p = proj.mean(dim=0, keepdim=True)
    std_p = proj.std(dim=0, keepdim=True).clamp_min(1e-4)
    p_norm = (proj - mean_p) / std_p
    t_grid = torch.linspace(-2.0, 2.0, 17, device=z.device, dtype=torch.float32)
    ang = p_norm.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cf_re = torch.cos(ang).mean(dim=0)
    cf_im = torch.sin(ang).mean(dim=0)
    target_re = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    w_t = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    cf_err = ((cf_re - target_re) ** 2 + cf_im ** 2) * w_t
    var_err = (std_p.squeeze(0) - 1.0) ** 2 + mean_p.squeeze(0) ** 2
    return cf_err.mean() + 0.25 * var_err.mean()


def sadl_supply_loss(h: torch.Tensor, z: torch.Tensor, l_sig: torch.Tensor) -> torch.Tensor:
    h32 = h.float()
    if h32.size(0) < 16:
        return torch.tensor(0.0, device=h.device)
    hc = h32 - h32.mean(dim=0, keepdim=True)
    cov_h = (hc.T @ hc) / max(h32.size(0) - 1, 1)
    diag = torch.diagonal(cov_h)
    off = cov_h - torch.diag(diag)
    l_cov = (off ** 2).mean() + ((diag - 1.0) ** 2).mean() * 0.25
    return l_cov + 0.05 * l_sig.detach()


@torch.no_grad()
def compute_collapse_diagnostics(h: torch.Tensor, z: torch.Tensor) -> tuple[float, float, float]:
    h32 = h.float()
    hc = h32 - h32.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(hc)
    p = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    hn = F.normalize(h32, dim=-1)
    idx = torch.randperm(hn.size(0), device=hn.device)[: min(256, hn.size(0))]
    sub = hn[idx]
    gram = sub @ sub.T
    mask = ~torch.eye(sub.size(0), device=hn.device, dtype=torch.bool)
    cos_m = float(gram[mask].abs().mean().item()) if mask.any() else 0.0
    std_z = float(z.float().std(dim=0).mean().item())
    return erank, cos_m, std_z


def cs_pearson_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w_m: torch.Tensor) -> torch.Tensor:
    mf = mask.float()
    cnt = mf.sum(dim=1, keepdim=True)
    valid_m = (cnt.squeeze(1) >= 30.0).float() * w_m
    if float(valid_m.sum().item()) <= 1e-8:
        return torch.tensor(0.0, device=pred.device)
    cnt_c = cnt.clamp_min(1.0)
    pm = (pred * mf).sum(dim=1, keepdim=True) / cnt_c
    ym = (target * mf).sum(dim=1, keepdim=True) / cnt_c
    dp = (pred - pm) * mf
    dy = (target - ym) * mf
    ps = torch.sqrt((dp * dp).sum(dim=1, keepdim=True) / cnt_c + 1e-6)
    ys = torch.sqrt((dy * dy).sum(dim=1, keepdim=True) / cnt_c + 1e-6)
    ic = ((dp * dy).sum(dim=1) / cnt_c.squeeze(1)) / (ps.squeeze(1) * ys.squeeze(1) + 1e-6)
    wn = valid_m / valid_m.sum().clamp_min(1e-8)
    return -(wn * ic).sum()


def topk_listnet_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    w_m: torch.Tensor,
    tau_p: float = 0.35,
    tau_y: float = 0.30,
) -> torch.Tensor:
    mf = mask.float()
    cnt = mf.sum(dim=1, keepdim=True)
    valid_m = (cnt.squeeze(1) >= 30.0).float() * w_m
    if float(valid_m.sum().item()) <= 1e-8:
        return torch.tensor(0.0, device=pred.device)
    cnt_c = cnt.clamp_min(1.0)
    pm = (pred * mf).sum(dim=1, keepdim=True) / cnt_c
    dp = (pred - pm) * mf
    ps = torch.sqrt((dp * dp).sum(dim=1, keepdim=True) / cnt_c + 1e-6)
    pz = torch.clamp(dp / ps, -4.0, 4.0)

    ym = (target * mf).sum(dim=1, keepdim=True) / cnt_c
    dy = (target - ym) * mf
    ys = torch.sqrt((dy * dy).sum(dim=1, keepdim=True) / cnt_c + 1e-6)
    yz = torch.clamp(dy / ys, -4.0, 4.0)

    neg_inf = torch.full_like(pz, -1e4)
    log_p = F.log_softmax(torch.where(mask, pz / tau_p, neg_inf), dim=1)
    q_y = F.softmax(torch.where(mask, yz / tau_y, neg_inf), dim=1).detach()
    ce = -(q_y * log_p).sum(dim=1)
    wn = valid_m / valid_m.sum().clamp_min(1e-8)
    return (wn * ce).sum()


# ---------------------------------------------------------------------------
# 2. 三架构结构受限 JEPA-PA 骨干网络（100% 对齐 Exp-08B）
# ---------------------------------------------------------------------------


class ResGateBlock(nn.Module):
    def __init__(self, d: int, drop: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc_v = nn.Linear(d, d)
        self.fc_g = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.fc_o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc_v(h) * torch.sigmoid(self.fc_g(h))
        return x + self.fc_o(self.drop(h))


class DilatedWaveBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, drop: float = 0.15):
        super().__init__()
        self.pad = (3 - 1) * dilation
        self.conv_f = nn.Conv1d(ch, ch, kernel_size=3, dilation=dilation)
        self.conv_g = nn.Conv1d(ch, ch, kernel_size=3, dilation=dilation)
        self.drop = nn.Dropout(drop)
        self.out = nn.Conv1d(ch, ch, kernel_size=1)
        self.norm = nn.GroupNorm(4, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (self.pad, 0))
        h = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
        return self.norm(x + self.out(self.drop(h)))


class PA20Encoder(nn.Module):
    def __init__(self, d_out: int, deep_wave: bool = False):
        super().__init__()
        ch = 32 if deep_wave else 24
        self.in_proj = nn.Conv1d(6, ch, kernel_size=1)
        if deep_wave:
            self.blocks = nn.Sequential(
                DilatedWaveBlock(ch, dilation=1),
                DilatedWaveBlock(ch, dilation=2),
                DilatedWaveBlock(ch, dilation=4),
            )
        else:
            self.blocks = nn.Sequential(
                DilatedWaveBlock(ch, dilation=1),
                DilatedWaveBlock(ch, dilation=2),
            )
        self.fc = nn.Linear(ch * 3, d_out)

    def forward(self, s_pa: torch.Tensor) -> torch.Tensor:
        B, M, L, C = s_pa.shape
        x = s_pa.to(dtype=self.in_proj.weight.dtype).reshape(B * M, L, C).transpose(1, 2)
        h = self.blocks(self.in_proj(x))
        feat = torch.cat([h[:, :, -1], h[:, :, -5:].mean(dim=-1), h.mean(dim=-1)], dim=-1)
        return self.fc(feat).reshape(B, M, -1)


class TabMSubLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, k_ens: int = 8, drop: float = 0.25):
        super().__init__()
        self.k_ens = k_ens
        self.linear = nn.Linear(d_in, d_out)
        self.r_in = nn.Parameter(torch.ones(k_ens, d_in) + 0.05 * torch.randn(k_ens, d_in))
        self.s_out = nn.Parameter(torch.ones(k_ens, d_out) + 0.05 * torch.randn(k_ens, d_out))
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x * self.r_in.view(1, 1, self.k_ens, -1))
        h = h * self.s_out.view(1, 1, self.k_ens, -1)
        return self.drop(F.silu(self.norm(h)))


class BallastJEPAPABase(nn.Module):
    def __init__(self, arch: str, n_cs: int, n_macro: int = 7, d_h: int = 80, d_z: int = 48, k_fac: int = 4, drop: float = 0.25):
        super().__init__()
        self.arch = arch
        self.d_h = d_h
        self.d_z = d_z
        self.long_conv = nn.Conv1d(5, 16, kernel_size=3, padding=1)
        self.long_proj = nn.Linear(32, d_h)
        self.film_g = nn.Sequential(nn.Linear(n_macro, 24), nn.SiLU(), nn.Linear(24, d_h))
        self.film_b = nn.Sequential(nn.Linear(n_macro, 24), nn.SiLU(), nn.Linear(24, d_h))
        self.h_norm = nn.LayerNorm(d_h)

        if arch == "JEPA_ResGate_PA":
            self.tab_in = nn.Sequential(nn.Linear(n_cs, d_h), nn.LayerNorm(d_h), nn.SiLU(), nn.Dropout(drop))
            self.blocks = nn.Sequential(ResGateBlock(d_h, drop), ResGateBlock(d_h, drop), ResGateBlock(d_h, drop))
            self.pa_enc = PA20Encoder(d_h, deep_wave=False)
            self.pa_gate = nn.Linear(d_h * 2, d_h)
        elif arch == "JEPA_WaveNet_PA":
            self.tab_in = nn.Sequential(nn.Linear(n_cs, d_h), nn.LayerNorm(d_h), nn.SiLU(), nn.Dropout(drop))
            self.blocks = nn.Sequential(ResGateBlock(d_h, drop), ResGateBlock(d_h, drop))
            self.pa_enc = PA20Encoder(d_h, deep_wave=True)
            self.pa_gate = nn.Linear(d_h * 2, d_h)
        elif arch == "JEPA_TabM_LongMem":
            self.k_ens = 8
            self.tabm1 = TabMSubLayer(n_cs, d_h, k_ens=self.k_ens, drop=drop)
            self.tabm2 = TabMSubLayer(d_h, d_h, k_ens=self.k_ens, drop=drop)
            self.pa_enc = PA20Encoder(d_h, deep_wave=False)
            self.pa_gate = nn.Linear(d_h * 2, d_h)
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.proj_lin = nn.Linear(d_h, d_z)
        self.proj_bn = nn.BatchNorm1d(d_z)
        self.proj_out = nn.Linear(d_z, d_z)
        self.mc_factor = nn.Sequential(nn.Linear(d_z * 2, k_fac), nn.Tanh(), nn.Linear(k_fac, d_z))
        self.mc_pred = nn.Sequential(nn.Linear(d_h + d_z, d_h), nn.LayerNorm(d_h), nn.SiLU(), nn.Linear(d_h, d_z))
        self.prior_atk = nn.Linear(n_cs, 1)
        self.prior_def = nn.Linear(n_cs, 1)
        self.head_atk = nn.Sequential(nn.Linear(d_h, 40), nn.SiLU(), nn.Dropout(0.15), nn.Linear(40, 1))
        self.head_def = nn.Sequential(nn.Linear(d_h, 40), nn.SiLU(), nn.Dropout(0.15), nn.Linear(40, 1))
        self.head_aux = nn.Linear(d_h, 3)

    def encode_h(self, x_cs: torch.Tensor, x_mac: torch.Tensor, s_pa: torch.Tensor, s_long: torch.Tensor) -> torch.Tensor:
        B, M, L, C = s_long.shape
        if self.arch == "JEPA_TabM_LongMem":
            x_rep = x_cs.unsqueeze(2).expand(-1, -1, self.k_ens, -1)
            ht = self.tabm2(self.tabm1(x_rep)).mean(dim=2)
        else:
            ht = self.blocks(self.tab_in(x_cs))
        h_pa = self.pa_enc(s_pa)
        gate_pa = torch.sigmoid(self.pa_gate(torch.cat([ht, h_pa], dim=-1)))
        pa_weight = 0.65 if self.arch == "JEPA_WaveNet_PA" else 0.45
        h_mix = ht + pa_weight * gate_pa * h_pa
        sl_in = s_long.reshape(B * M, L, C).transpose(1, 2)
        sl_h = F.silu(self.long_conv(sl_in))
        h_long = self.long_proj(torch.cat([sl_h[:, :, -1], sl_h.mean(dim=-1)], dim=-1)).reshape(B, M, -1)
        g = 1.0 + 0.30 * torch.tanh(self.film_g(x_mac))
        b = 0.30 * torch.tanh(self.film_b(x_mac))
        return self.h_norm(h_mix * g + b + 0.20 * h_long)

    def project_z(self, h_flat: torch.Tensor) -> torch.Tensor:
        u = self.proj_lin(h_flat)
        if h_flat.size(0) >= 8:
            u = self.proj_bn(u)
        return self.proj_out(F.silu(u))

    def forward_heads(self, h: torch.Tensor, x_cs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sc_atk = self.prior_atk(x_cs).squeeze(-1).detach() + self.head_atk(h).squeeze(-1)
        sc_def = self.prior_def(x_cs).squeeze(-1).detach() + self.head_def(h).squeeze(-1)
        aux = self.head_aux(h)
        return sc_atk, sc_def, aux


def compute_ssl_loss(
    mdl: BallastJEPAPABase,
    Xcs_g: torch.Tensor,
    Xmac_g: torch.Tensor,
    Spa_g: torch.Tensor,
    Slong_g: torch.Tensor,
    Ind_g: torch.Tensor,
    ssl_pairs: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    n_pairs: int = 4,
) -> tuple[torch.Tensor, float, float, float]:
    if not ssl_pairs:
        return torch.tensor(0.0, device=Xcs_g.device), 0.0, 0.0, 0.0
    if len(ssl_pairs) > n_pairs:
        pick = np.random.choice(len(ssl_pairs), size=n_pairs, replace=False)
        chosen = [ssl_pairs[i] for i in pick]
    else:
        chosen = ssl_pairs

    l_sig_list, l_sadl_list, l_mc_list = [], [], []
    h_diag, z_diag = None, None
    for m0, m1, p0, p1 in chosen:
        h0 = mdl.encode_h(Xcs_g[m0 : m0 + 1], Xmac_g[m0 : m0 + 1], Spa_g[m0 : m0 + 1].float(), Slong_g[m0 : m0 + 1])[0][p0]
        h1 = mdl.encode_h(Xcs_g[m1 : m1 + 1], Xmac_g[m1 : m1 + 1], Spa_g[m1 : m1 + 1].float(), Slong_g[m1 : m1 + 1])[0][p1]
        if h0.size(0) < 80:
            continue
        z0 = mdl.project_z(h0)
        z1 = mdl.project_z(h1)
        ls0 = sigreg_loss(z0, n_slices=32)
        ls1 = sigreg_loss(z1, n_slices=32)
        l_sig_list.append(0.5 * (ls0 + ls1))
        l_sadl_list.append(0.5 * (sadl_supply_loss(h0, z0, ls0) + sadl_supply_loss(h1, z1, ls1)))

        z1_d = z1.detach()
        N_al = z1_d.size(0)
        mkt_loo = (z1_d.sum(dim=0, keepdim=True) - z1_d) / max(N_al - 1, 1)
        ind1 = Ind_g[m1, p1]
        sec_cnt = ind1.sum(dim=0, keepdim=True)
        own_sum = ind1 @ (ind1.T @ z1_d)
        own_cnt = (ind1 @ sec_cnt.T).clamp_min(1.0)
        sec_loo = torch.where(own_cnt > 1.5, (own_sum - z1_d) / (own_cnt - 1.0).clamp_min(1.0), mkt_loo)
        cond_c = mdl.mc_factor(torch.cat([mkt_loo, sec_loo], dim=-1))
        z1_pred = mdl.mc_pred(torch.cat([h0, cond_c], dim=-1))
        l_mc_list.append(F.mse_loss(F.normalize(z1_pred, dim=-1), F.normalize(z1_d, dim=-1)))
        if h_diag is None:
            h_diag, z_diag = h0, z0

    if not l_sig_list:
        return torch.tensor(0.0, device=Xcs_g.device), 0.0, 0.0, 0.0
    tot = 0.025 * torch.stack(l_sig_list).mean() + 0.02 * torch.stack(l_sadl_list).mean() + 0.30 * torch.stack(l_mc_list).mean()
    er, cm, sz = compute_collapse_diagnostics(h_diag, z_diag)
    return tot, er, cm, sz


def _rank_z(v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float32)
    fin = np.isfinite(v)
    n = int(fin.sum())
    if n < 20:
        return out
    rk = rankdata(v[fin], method="average")
    out[fin] = (((rk - 0.5) / n - 0.5) * 3.4641016).astype(np.float32)
    return out


def run_train_and_infer(payload_npz: Path, model_dir: Path, half_tag: str, out_npz: Path, force_retrain: bool = False) -> dict:
    t0 = time.time()
    d = np.load(payload_npz, allow_pickle=True)
    Xcs_cur = d["Xcs_cur"].astype(np.float32)      # (1, N_cur, n_cs)
    Xmac_cur = d["Xmac_cur"].astype(np.float32)    # (1, 1, 7)
    Spa_cur = d["Spa_cur"].astype(np.float16)      # (1, N_cur, 20, 6)
    Slong_cur = d["Slong_cur"].astype(np.float32)  # (1, N_cur, 12, 5)
    n_cs = int(Xcs_cur.shape[-1])

    ckpt_dir = model_dir / "v2" / half_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    need_train = force_retrain or any(
        not (ckpt_dir / f"{arch}_s{seed}.pt").is_file()
        for arch, _ in ARCH_SPECS for seed in SEEDS
    )

    use_amp = DEVICE.type == "cuda"
    diagnostics: dict[str, dict] = {}
    trained_now = False

    if need_train:
        trained_now = True
        Xcs_g = torch.from_numpy(d["Xcs_tr"].astype(np.float32)).to(DEVICE)
        Xmac_g = torch.from_numpy(d["Xmac_tr"].astype(np.float32)).to(DEVICE)
        Spa_g = torch.from_numpy(d["Spa_tr"].astype(np.float16)).to(DEVICE)
        Slong_g = torch.from_numpy(d["Slong_tr"].astype(np.float32)).to(DEVICE)
        Ind_g = torch.from_numpy(d["Ind_tr"].astype(np.float32)).to(DEVICE)
        Y20n_g = torch.from_numpy(d["Y20n_tr"].astype(np.float32)).to(DEVICE)
        Y20r_g = torch.from_numpy(d["Y20r_tr"].astype(np.float32)).to(DEVICE)
        Y60n_g = torch.from_numpy(d["Y60n_tr"].astype(np.float32)).to(DEVICE)
        Y60r_g = torch.from_numpy(d["Y60r_tr"].astype(np.float32)).to(DEVICE)
        Y120n_g = torch.from_numpy(d["Y120n_tr"].astype(np.float32)).to(DEVICE)
        M20_g = torch.from_numpy(d["M20_tr"].astype(bool)).to(DEVICE)
        M20r_g = torch.from_numpy(d["M20r_tr"].astype(bool)).to(DEVICE)
        M60_g = torch.from_numpy(d["M60_tr"].astype(bool)).to(DEVICE)
        M60r_g = torch.from_numpy(d["M60r_tr"].astype(bool)).to(DEVICE)
        M120_g = torch.from_numpy(d["M120_tr"].astype(bool)).to(DEVICE)
        age_y = d["age_y_tr"].astype(np.float32)

        ssl_pairs: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        pair_meta = json.loads(str(d["ssl_pairs_json"].item()))
        for item in pair_meta:
            ssl_pairs.append((
                int(item["m0"]),
                int(item["m1"]),
                torch.tensor(item["p0"], device=DEVICE, dtype=torch.long),
                torch.tensor(item["p1"], device=DEVICE, dtype=torch.long),
            ))

        n_tr = Xcs_g.size(0)
        bsz = min(36, n_tr)
        for arch_name, half_life in ARCH_SPECS:
            w_m_np = (0.5 ** (age_y / half_life)).astype(np.float32)
            Wm_tr = torch.from_numpy(w_m_np).to(DEVICE)
            p_samp = w_m_np / w_m_np.sum()
            eranks, coss, stdzs = [], [], []
            for seed in SEEDS:
                torch.manual_seed(seed)
                np.random.seed(seed)
                mdl = BallastJEPAPABase(arch_name, n_cs=n_cs, n_macro=7, d_h=80, d_z=48, k_fac=4, drop=0.25).to(DEVICE)
                prior_params = list(mdl.prior_atk.parameters()) + list(mdl.prior_def.parameters())
                head_params = list(mdl.head_atk.parameters()) + list(mdl.head_def.parameters()) + list(mdl.head_aux.parameters())
                exclude_ids = {id(p) for p in prior_params + head_params}
                enc_ssl_params = [p for p in mdl.parameters() if id(p) not in exclude_ids]
                mdl.train()

                if ssl_pairs:
                    opt_ssl = torch.optim.AdamW(enc_ssl_params, lr=2.0e-3, weight_decay=2.0e-2)
                    sch_ssl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ssl, T_max=24, eta_min=2e-4)
                    for ep_s in range(24):
                        opt_ssl.zero_grad(set_to_none=True)
                        loss_ssl, er, cm, sz = compute_ssl_loss(mdl, Xcs_g, Xmac_g, Spa_g, Slong_g, Ind_g, ssl_pairs, n_pairs=4)
                        if loss_ssl.requires_grad:
                            loss_ssl.backward()
                            torch.nn.utils.clip_grad_norm_(enc_ssl_params, 1.5)
                            opt_ssl.step()
                        sch_ssl.step()
                        if ep_s == 23 and er > 0:
                            eranks.append(er); coss.append(cm); stdzs.append(sz)

                opt_prior = torch.optim.AdamW(prior_params, lr=4.0e-3, weight_decay=8.0e-2)
                for _ in range(25):
                    opt_prior.zero_grad(set_to_none=True)
                    pa_sc = mdl.prior_atk(Xcs_g).squeeze(-1)
                    pd_sc = mdl.prior_def(Xcs_g).squeeze(-1)
                    lp = (
                        0.35 * cs_pearson_loss(pa_sc, Y20n_g, M20_g, Wm_tr)
                        + 0.40 * cs_pearson_loss(pa_sc, Y60n_g, M60_g, Wm_tr)
                        + 0.25 * cs_pearson_loss(pa_sc, Y60r_g, M60r_g, Wm_tr)
                        + 0.60 * cs_pearson_loss(pd_sc, Y60n_g, M60_g, Wm_tr)
                        + 0.40 * cs_pearson_loss(pd_sc, Y120n_g, M120_g, Wm_tr)
                    )
                    lp.backward()
                    opt_prior.step()

                opt_ft = torch.optim.AdamW(
                    [
                        {"params": enc_ssl_params, "lr": 4.5e-4, "weight_decay": 2.5e-2},
                        {"params": head_params, "lr": 1.6e-3, "weight_decay": 2.0e-2},
                    ]
                )
                sch_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=64, eta_min=1e-4)
                for ep in range(64):
                    opt_ft.zero_grad(set_to_none=True)
                    if n_tr > bsz:
                        bt = torch.from_numpy(np.random.choice(n_tr, size=bsz, replace=False, p=p_samp)).to(DEVICE)
                        xcs_b, xmac_b, spa_b, sl_b = Xcs_g[bt], Xmac_g[bt], Spa_g[bt], Slong_g[bt]
                        y20n_b, y20r_b, y60n_b, y60r_b, y120n_b = Y20n_g[bt], Y20r_g[bt], Y60n_g[bt], Y60r_g[bt], Y120n_g[bt]
                        m20_b, m20r_b, m60_b, m60r_b, m120_b = M20_g[bt], M20r_g[bt], M60_g[bt], M60r_g[bt], M120_g[bt]
                        wm_b = torch.ones(bsz, device=DEVICE, dtype=torch.float32)
                    else:
                        xcs_b, xmac_b, spa_b, sl_b = Xcs_g, Xmac_g, Spa_g, Slong_g
                        y20n_b, y20r_b, y60n_b, y60r_b, y120n_b = Y20n_g, Y20r_g, Y60n_g, Y60r_g, Y120n_g
                        m20_b, m20r_b, m60_b, m60r_b, m120_b = M20_g, M20r_g, M60_g, M60r_g, M120_g
                        wm_b = Wm_tr

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        h_b = mdl.encode_h(xcs_b, xmac_b, spa_b.float(), sl_b)
                        sc_atk, sc_def, aux = mdl.forward_heads(h_b, xcs_b)

                    sa, sd, ax = sc_atk.float(), sc_def.float(), aux.float()
                    loss_atk = (
                        0.30 * cs_pearson_loss(sa, y20n_b, m20_b, wm_b)
                        + 0.50 * cs_pearson_loss(sa, y60n_b, m60_b, wm_b)
                        + 0.20 * cs_pearson_loss(sa, y60r_b, m60r_b, wm_b)
                        + 0.025 * topk_listnet_loss(sa, y60n_b, m60_b, wm_b, tau_p=0.40, tau_y=0.35)
                    )
                    loss_def = (
                        0.55 * cs_pearson_loss(sd, y60n_b, m60_b, wm_b)
                        + 0.35 * cs_pearson_loss(sd, y120n_b, m120_b, wm_b)
                        + 0.10 * cs_pearson_loss(sd, y20n_b, m20_b, wm_b)
                        + 0.025 * topk_listnet_loss(sd, y60n_b, m60_b, wm_b, tau_p=0.40, tau_y=0.35)
                    )
                    loss_aux = 0.20 * (
                        cs_pearson_loss(ax[:, :, 0], y20n_b, m20_b, wm_b)
                        + cs_pearson_loss(ax[:, :, 1], y60n_b, m60_b, wm_b)
                        + cs_pearson_loss(ax[:, :, 2], y120n_b, m120_b, wm_b)
                    )
                    loss = loss_atk + loss_def + loss_aux
                    if ssl_pairs and (ep % 4 == 0):
                        l_anchor, _, _, _ = compute_ssl_loss(mdl, Xcs_g, Xmac_g, Spa_g, Slong_g, Ind_g, ssl_pairs, n_pairs=2)
                        loss = loss + 0.15 * l_anchor
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(enc_ssl_params + head_params, 1.5)
                    opt_ft.step()
                    sch_ft.step()

                torch.save(mdl.state_dict(), ckpt_dir / f"{arch_name}_s{seed}.pt")

            er_m = float(np.mean(eranks)) if eranks else 0.0
            cm_m = float(np.mean(coss)) if coss else 1.0
            sz_m = float(np.mean(stdzs)) if stdzs else 0.0
            healthy = (er_m >= 10.0) and (cm_m <= 0.30) and (0.25 <= sz_m <= 1.50)
            diagnostics[arch_name] = {
                "erank_H": round(er_m, 2),
                "cos_H": round(cm_m, 4),
                "std_z": round(sz_m, 4),
                "healthy": bool(healthy),
            }
        (ckpt_dir / "health.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    elif (ckpt_dir / "health.json").is_file():
        diagnostics = json.loads((ckpt_dir / "health.json").read_text(encoding="utf-8"))

    # 前向推理当期全市场股票
    xcs_c = torch.from_numpy(Xcs_cur).to(DEVICE)
    xmac_c = torch.from_numpy(Xmac_cur).to(DEVICE)
    spa_c = torch.from_numpy(Spa_cur).to(DEVICE)
    slong_c = torch.from_numpy(Slong_cur).to(DEVICE)

    arch_atk: dict[str, np.ndarray] = {}
    arch_def: dict[str, np.ndarray] = {}
    seed_std_list = []

    for arch_name, _ in ARCH_SPECS:
        sa_seeds, sd_seeds = [], []
        for seed in SEEDS:
            mdl = BallastJEPAPABase(arch_name, n_cs=n_cs, n_macro=7, d_h=80, d_z=48, k_fac=4, drop=0.25).to(DEVICE)
            mdl.load_state_dict(torch.load(ckpt_dir / f"{arch_name}_s{seed}.pt", map_location=DEVICE, weights_only=True))
            mdl.eval()
            with torch.no_grad():
                h_c = mdl.encode_h(xcs_c, xmac_c, spa_c.float(), slong_c)
                sa_c, sd_c, _ = mdl.forward_heads(h_c, xcs_c)
                sa_seeds.append(_rank_z(sa_c[0].cpu().numpy()))
                sd_seeds.append(_rank_z(sd_c[0].cpu().numpy()))
        arch_atk[arch_name] = np.mean(sa_seeds, axis=0).astype(np.float32)
        arch_def[arch_name] = np.mean(sd_seeds, axis=0).astype(np.float32)
        seed_std_list.append(np.std(sa_seeds, axis=0).astype(np.float32))

    ens_atk = _rank_z(np.mean([arch_atk[a] for a, _ in ARCH_SPECS], axis=0))
    ens_def = _rank_z(np.mean([arch_def[a] for a, _ in ARCH_SPECS], axis=0))
    arch_std_atk = np.std([arch_atk[a] for a, _ in ARCH_SPECS], axis=0).astype(np.float32)
    arch_std_def = np.std([arch_def[a] for a, _ in ARCH_SPECS], axis=0).astype(np.float32)
    seed_std_atk = np.mean(seed_std_list, axis=0).astype(np.float32)

    all_healthy = all(v.get("healthy", True) for v in diagnostics.values()) if diagnostics else True
    np.savez_compressed(
        out_npz,
        ens_atk=ens_atk,
        ens_def=ens_def,
        arch_std_atk=arch_std_atk,
        arch_std_def=arch_std_def,
        seed_std_atk=seed_std_atk,
        **{f"{k}_atk": v for k, v in arch_atk.items()},
        **{f"{k}_def": v for k, v in arch_def.items()},
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "half_tag": half_tag,
        "trained_now": trained_now,
        "all_healthy": all_healthy,
        "diagnostics": diagnostics,
        "elapsed_s": round(time.time() - t0, 2),
        "device": str(DEVICE),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--half-tag", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()
    meta = run_train_and_infer(
        Path(args.payload),
        Path(args.model_dir),
        args.half_tag,
        Path(args.out),
        force_retrain=args.force_retrain,
    )
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
