"""产业链图谱与跨公司领先-滞后传导（B2：动态关系图、统计动量溢出、轻量化 GNN 与实时传导雷达）。

职责边界：
1. 动态公司关系图谱（2015–2026）：融合 31 个申万一级行业、`std/boards/industry` 细分板块、
   `业务.sqlite`（只读 mode=ro）5 条核心产业链 71 家公司上下游图谱，以及全市场过去 252 日
   剔除大盘共因子后的严格 PIT 滚动残差收益相关 Top-K 稀疏邻接矩阵 A_t；
2. B2-1 纯统计产业链动量溢出（2015–2026 11 年严格 PIT 回测）：检验大市值龙头近 5/10/20 日
   领涨向滞涨配套二线股的传导（含自身动量/反转对照与正交拆解、1×/2× 费率、涨跌停与退市股）；
3. B2-2 轻量化图神经网络（GraphSAGE / Residual-GAT，2018–2026 Purged Walk-Forward）：
   在 41 维干净 PIT 截面因子面板上，与完全同条件的岭回归、同结构去图版残差 MLP 同场比拼，
   精确测算图结构本身的纯增量 Rank IC、配对 t 统计量与样本外净夏普；
4. 工作台实时传导雷达接口：`compute_live_chain_spillover(as_of_day=None)`，对接 A1 负面排雷护盾，
   输出当日龙头异动与关联滞涨受益二线标的雷达，供 `/industry` 与 `/alpha-rules` 直接接入。

运行环境说明：
- 系统 `.venv`（无 torch）可直接 import 本模块并运行数据构建、B2-1 回测、实时雷达与结果评估；
- PyTorch 训练入口 `--train-gnn` 可在带 PyTorch 的 Python 中独立运行，执行前强制检查
  `torch.cuda.mem_get_info()`，若空闲显存 < 5 GB 一律自动切换 CPU 多核训练，绝不抢占显存。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = 0.02
PROJECT_ROOT = Path(r"N:\投资系统")
DATA_ROOT = PROJECT_ROOT / "数据"
STD_ROOT = DATA_ROOT / "std"
BUSINESS_DB = DATA_ROOT / "业务.sqlite"
MODEL_JSON_PATH = DATA_ROOT / "模型" / "phase2_b2_chain_gnn.json"
CURVES_JSON_PATH = DATA_ROOT / "回测" / "multi_year_curves.json"
TMP_DIR = PROJECT_ROOT / "scratch" / "tmp" / "phase2_b2"
TORCH_PYTHON_DEFAULT = Path(r"G:\AI\ComfyUI\python_embeded\python.exe")

GPU_MIN_FREE_GB = 5.0


def _bj_now_iso() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%dT%H:%M:%S+08:00")


def _clean_float(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _clean_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


# ===========================================================================
# 1. 产业链 / 行业 / 细分板块静态结构加载（严格只读 mode=ro）
# ===========================================================================

def load_core_chains_readonly() -> dict[str, Any]:
    """只读方式加载 5 条核心产业链（71 家公司、32 环节、41 条上下游边）。"""
    chains: dict[str, dict[str, Any]] = {}
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str]] = []
    company_nodes: list[dict[str, Any]] = []

    if BUSINESS_DB.exists():
        uri = f"file:{BUSINESS_DB.as_posix()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=10)) as con:
            con.row_factory = sqlite3.Row
            for r in con.execute("SELECT industry_id, name, note FROM ind_industry ORDER BY industry_id"):
                chains[r["industry_id"]] = {
                    "industry_id": r["industry_id"],
                    "name": r["name"],
                    "note": r["note"] or "",
                    "nodes": [],
                    "companies": [],
                    "edges": [],
                }
            for r in con.execute("SELECT node_id, industry_id, name, tier, depth, status FROM ind_node ORDER BY industry_id, depth, node_id"):
                nd = {
                    "node_id": r["node_id"],
                    "industry_id": r["industry_id"],
                    "name": r["name"],
                    "tier": r["tier"] or "midstream",
                    "depth": int(r["depth"]),
                    "status": r["status"] or "",
                }
                nodes[nd["node_id"]] = nd
                if nd["industry_id"] in chains:
                    chains[nd["industry_id"]]["nodes"].append(nd)
            for r in con.execute("SELECT src, dst FROM ind_edge"):
                src, dst = str(r["src"]), str(r["dst"])
                edges.append((src, dst))
                if src in nodes and nodes[src]["industry_id"] in chains:
                    chains[nodes[src]["industry_id"]]["edges"].append((src, dst))
            for r in con.execute("SELECT code, node_id, note FROM ind_company"):
                code = str(r["code"]).zfill(6)
                nid = str(r["node_id"])
                if nid not in nodes:
                    continue
                item = {
                    "code": code,
                    "node_id": nid,
                    "industry_id": nodes[nid]["industry_id"],
                    "node_name": nodes[nid]["name"],
                    "tier": nodes[nid]["tier"],
                    "depth": nodes[nid]["depth"],
                    "note": r["note"] or "",
                }
                company_nodes.append(item)
                chains[item["industry_id"]]["companies"].append(item)

    if not chains:
        from invest.modules.industry import store as ind_store
        raw_defs = [
            {
                "industry": ind_store.SEED_INDUSTRY,
                "nodes": ind_store.SEED_NODES,
                "companies": ind_store.SEED_COMPANIES,
                "edges": ind_store.SEED_EDGES,
            },
            *ind_store.EXTRA_CHAINS,
        ]
        for cfg in raw_defs:
            ind = cfg["industry"]
            cid = ind["industry_id"]
            chains[cid] = {
                "industry_id": cid,
                "name": ind["name"],
                "note": ind.get("note", ""),
                "nodes": [],
                "companies": [],
                "edges": list(cfg["edges"]),
            }
            for nid, nname, tier, depth, status, _ in cfg["nodes"]:
                nd = {"node_id": nid, "industry_id": cid, "name": nname, "tier": tier, "depth": int(depth), "status": status}
                nodes[nid] = nd
                chains[cid]["nodes"].append(nd)
            for src, dst in cfg["edges"]:
                edges.append((src, dst))
            for code, nid, note in cfg["companies"]:
                c6 = str(code).zfill(6)
                item = {
                    "code": c6,
                    "node_id": nid,
                    "industry_id": cid,
                    "node_name": nodes[nid]["name"],
                    "tier": nodes[nid]["tier"],
                    "depth": nodes[nid]["depth"],
                    "note": note,
                }
                company_nodes.append(item)
                chains[cid]["companies"].append(item)

    # 构建公司级有向/无向产业链关系表
    by_node: dict[str, list[str]] = {}
    code_chains: dict[str, list[dict[str, Any]]] = {}
    for item in company_nodes:
        by_node.setdefault(item["node_id"], []).append(item["code"])
        code_chains.setdefault(item["code"], []).append(item)

    # pair -> (weight, relation_label)
    # 1.0 = 上下游直连环节公司，0.6 = 同环节公司，0.35 = 同产业链跨层间接公司
    chain_pairs: dict[tuple[str, str], tuple[float, str]] = {}
    for nid, clist in by_node.items():
        for a in clist:
            for b in clist:
                if a != b:
                    chain_pairs[(a, b)] = (0.6, f"同环节:{nodes[nid]['name']}")
    for src_n, dst_n in edges:
        src_cs = by_node.get(src_n, [])
        dst_cs = by_node.get(dst_n, [])
        for a in src_cs:
            for b in dst_cs:
                if a != b:
                    chain_pairs[(a, b)] = (1.0, f"上游→下游:{nodes[src_n]['name']}→{nodes[dst_n]['name']}")
                    chain_pairs[(b, a)] = (1.0, f"下游→上游:{nodes[dst_n]['name']}→{nodes[src_n]['name']}")
    for cid, cinfo in chains.items():
        all_c = sorted({x["code"] for x in cinfo["companies"]})
        for a in all_c:
            for b in all_c:
                if a != b and (a, b) not in chain_pairs:
                    chain_pairs[(a, b)] = (0.35, f"同产业链:{cinfo['name']}")

    return {
        "chains": chains,
        "nodes": nodes,
        "edges": edges,
        "company_nodes": company_nodes,
        "code_chains": code_chains,
        "chain_pairs": chain_pairs,
        "stats": {
            "n_chains": len(chains),
            "n_nodes": len(nodes),
            "n_node_edges": len(edges),
            "n_company_links": len(company_nodes),
            "n_unique_companies": len(code_chains),
            "n_company_pairs_directed": len(chain_pairs),
        },
    }


def load_subboard_map() -> tuple[dict[str, str], dict[str, set[str]], dict[str, Any]]:
    """读取 std/boards/industry（细分行业板块）与 concept（概念板块）最新截面。"""
    import pandas as pd

    ind_files = sorted((STD_ROOT / "boards" / "industry").glob("day=*.parquet"))
    con_files = sorted((STD_ROOT / "boards" / "concept").glob("day=*.parquet"))
    sub_ind_by_code: dict[str, str] = {}
    concepts_by_code: dict[str, set[str]] = {}
    meta: dict[str, Any] = {}

    if ind_files:
        df_i = pd.read_parquet(ind_files[-1], columns=["code", "board_name", "trading_date"])
        df_i["code"] = df_i["code"].astype(str).str.zfill(6)
        sub_ind_by_code = dict(zip(df_i["code"], df_i["board_name"]))
        meta["industry_board_file"] = ind_files[-1].name
        meta["industry_board_count"] = int(df_i["board_name"].nunique())
        meta["industry_board_stocks"] = int(df_i["code"].nunique())

    if con_files:
        df_c = pd.read_parquet(con_files[-1], columns=["code", "board_name", "trading_date"])
        df_c["code"] = df_c["code"].astype(str).str.zfill(6)
        for c, b in zip(df_c["code"], df_c["board_name"]):
            concepts_by_code.setdefault(c, set()).add(str(b))
        meta["concept_board_file"] = con_files[-1].name
        meta["concept_board_count"] = int(df_c["board_name"].nunique())
        meta["concept_board_stocks"] = int(df_c["code"].nunique())

    return sub_ind_by_code, concepts_by_code, meta


# ===========================================================================
# 2. 动态稀疏公司关系图谱 A_t 构建（严格 PIT 252 日大盘残差相关 + 结构边）
# ===========================================================================

def compute_residual_corr_matrix(
    ret1: np.ndarray,
    bm_ret: np.ndarray,
    t: int,
    sec_idx: np.ndarray,
    lookback: int = 252,
    min_obs: int = 90,
) -> np.ndarray:
    """严格只用 [t - lookback + 1, t] 历史收益，剥离沪深 300 市场共因子后计算 m×m 残差相关矩阵。"""
    t0 = max(1, t - lookback + 1)
    R = ret1[t0 : t + 1, sec_idx]  # (W, m)
    rm = bm_ret[t0 : t + 1]        # (W,)
    W, m = R.shape

    valid = np.isfinite(R) & np.isfinite(rm)[:, None]
    cnt = valid.sum(axis=0)  # (m,)
    good_col = cnt >= min_obs

    Rm_masked = np.where(valid, rm[:, None], 0.0)
    R_masked = np.where(valid, R, 0.0)
    cnt_safe = np.maximum(cnt, 1).astype(np.float64)

    mu_r = R_masked.sum(axis=0) / cnt_safe
    mu_m = Rm_masked.sum(axis=0) / cnt_safe

    dr = np.where(valid, R - mu_r[None, :], 0.0)
    dm = np.where(valid, rm[:, None] - mu_m[None, :], 0.0)

    var_m = (dm * dm).sum(axis=0)
    cov_rm = (dr * dm).sum(axis=0)
    beta = np.where(var_m > 1e-10, cov_rm / np.maximum(var_m, 1e-10), 1.0)
    beta = np.clip(beta, -1.0, 3.5)

    # 市场残差矩阵（缺失日置 0，等价于保守向 0 收缩防小样本虚假高相关）
    E = np.where(valid, dr - beta[None, :] * dm, 0.0)
    # 再次中心化有效观测并 L2 归一
    norm = np.sqrt((E * E).sum(axis=0))
    ok = good_col & (norm > 1e-8)
    Z = np.zeros((W, m), dtype=np.float32)
    Z[:, ok] = (E[:, ok] / norm[None, ok]).astype(np.float32)

    C = Z.T @ Z  # (m, m) float32，对角线 ~1（有效列）或 0（无效列）
    np.fill_diagonal(C, 0.0)
    return C


def build_dynamic_sparse_graph_at_t(
    ret1: np.ndarray,
    bm_ret: np.ndarray,
    log_mktcap_t: np.ndarray,
    sw_ind_sub: np.ndarray,
    sub_board_sub: np.ndarray,
    codes_sub: np.ndarray,
    chain_pairs: dict[tuple[str, str], tuple[float, str]],
    t: int,
    sec_idx: np.ndarray,
    top_k_corr: int = 15,
    corr_thresh: float = 0.15,
    top_k_sw_leaders: int = 5,
    top_k_sub_peers: int = 4,
    lookback: int = 252,
) -> dict[str, Any]:
    """为截面 t（m 只股票）构建多关系稀疏有向图（边方向 src=邻居j -> dst=目标节点i）。

    每条边包含 5 维特征：
      [corr_ij, same_sw, same_sub, chain_w, cap_diff]
    以及布尔掩码 `is_corr_edge`（仅保留 100% 严格 PIT 的动态残差相关边，用于纯 PIT 消融）。
    """
    m = len(sec_idx)
    C = compute_residual_corr_matrix(ret1, bm_ret, t, sec_idx, lookback=lookback)
    lcap = np.nan_to_num(log_mktcap_t, nan=float(np.nanmedian(log_mktcap_t)) if np.any(np.isfinite(log_mktcap_t)) else 22.5)

    # 1. Layer 3（100% 严格 PIT）：每个目标节点 i 选残差相关最高 Top-K 邻居 j
    k_eff = min(top_k_corr, max(m - 1, 1))
    part = np.argpartition(-C, kth=k_eff, axis=1)[:, :k_eff]
    rows = np.repeat(np.arange(m, dtype=np.int32), k_eff)
    cols = part.reshape(-1).astype(np.int32)
    vals = C[rows, cols]
    keep = (vals >= corr_thresh) & (rows != cols)
    corr_dst = rows[keep]
    corr_src = cols[keep]

    # 用唯一整数键编码 (dst, src) 进行三层边去重合并
    edge_dict: dict[int, int] = {}  # key = dst * m + src -> flags bitmask (1=corr, 2=sw, 4=sub, 8=chain)
    for d, s in zip(corr_dst.tolist(), corr_src.tolist()):
        edge_dict[d * m + s] = 1

    # 2. Layer 1A：同申万一级行业大市值龙头 Top-K 连边（防止大行业全连接过平滑，同时精准建模龙头→二线）
    sw_groups: dict[str, list[int]] = {}
    for i, ind in enumerate(sw_ind_sub):
        if ind and ind != "其他":
            sw_groups.setdefault(str(ind), []).append(i)
    for ind, members in sw_groups.items():
        if len(members) < 2:
            continue
        mem_arr = np.array(members, dtype=np.int32)
        leaders = mem_arr[np.argsort(-lcap[mem_arr])[:top_k_sw_leaders]].tolist()
        for d in members:
            for s in leaders:
                if d != s:
                    k = d * m + s
                    edge_dict[k] = edge_dict.get(k, 0) | 2

    # 3. Layer 1B：同细分板块（std/boards/industry）残差相关最高 Top-K 同伴连边
    sub_groups: dict[str, list[int]] = {}
    for i, sb in enumerate(sub_board_sub):
        if sb:
            sub_groups.setdefault(str(sb), []).append(i)
    for sb, members in sub_groups.items():
        if len(members) < 2:
            continue
        mem_arr = np.array(members, dtype=np.int32)
        sub_C = C[np.ix_(mem_arr, mem_arr)]
        k_s = min(top_k_sub_peers, len(members) - 1)
        for loc_i, d in enumerate(members):
            row_c = sub_C[loc_i]
            top_loc = np.argsort(-row_c)
            added = 0
            for loc_j in top_loc:
                if loc_j == loc_i:
                    continue
                s = int(mem_arr[loc_j])
                k = d * m + s
                edge_dict[k] = edge_dict.get(k, 0) | 4
                added += 1
                if added >= k_s:
                    break

    # 4. Layer 2：5 条核心产业链上下游与同环节连边
    code_to_loc = {str(c): i for i, c in enumerate(codes_sub)}
    chain_w_map: dict[int, float] = {}
    for (c_src, c_dst), (cw, _) in chain_pairs.items():
        s = code_to_loc.get(c_src)
        d = code_to_loc.get(c_dst)
        if s is not None and d is not None and s != d:
            k = d * m + s
            edge_dict[k] = edge_dict.get(k, 0) | 8
            chain_w_map[k] = cw

    keys = np.fromiter(edge_dict.keys(), dtype=np.int64, count=len(edge_dict))
    flags = np.fromiter(edge_dict.values(), dtype=np.int8, count=len(edge_dict))
    dst = (keys // m).astype(np.int32)
    src = (keys % m).astype(np.int32)

    corr_v = np.clip(C[dst, src], 0.0, 1.0).astype(np.float32)
    same_sw = ((sw_ind_sub[dst] == sw_ind_sub[src]) & (sw_ind_sub[dst] != "其他")).astype(np.float32)
    same_sub = ((sub_board_sub[dst] != "") & (sub_board_sub[dst] == sub_board_sub[src])).astype(np.float32)
    chain_w = np.array([chain_w_map.get(int(k), 0.0) for k in keys], dtype=np.float32)
    cap_diff = np.tanh((lcap[src] - lcap[dst]) / 2.0).astype(np.float32)

    e_attr = np.stack([corr_v, same_sw, same_sub, chain_w, cap_diff], axis=1).astype(np.float32)
    is_corr = (flags & 1) != 0

    return {
        "n_nodes": m,
        "src": src,
        "dst": dst,
        "e_attr": e_attr,
        "is_corr_edge": is_corr,
        "corr_matrix": C,
        "n_corr_edges": int(is_corr.sum()),
        "n_total_edges": int(len(dst)),
        "avg_degree_corr": float(is_corr.sum() / max(m, 1)),
        "avg_degree_fused": float(len(dst) / max(m, 1)),
    }


# ===========================================================================
# 3. 通用回测与绩效评估辅助（复用 multi_year.py 口径）
# ===========================================================================

def _backtest_weights_with_turnover(
    panel: dict,
    target_weights: np.ndarray,
    buy_cost: float = 0.0012,
    sell_cost: float = 0.0023,
    delay: int = 1,
    eval_start_idx: int = 0,
):
    """T+1 开盘价撮合回测（涨跌停阻塞、退市股、真实费率）并同步返回年化单边换手率。"""
    import pandas as pd

    days = panel["days"]
    adj_open = panel["adj_open"]
    adj_close = panel["adj_close"]
    tradable = panel["tradable"]
    lim_up = panel["at_limit_up_open"]
    lim_dn = panel["at_limit_dn_open"]

    n_days, n_sec = adj_close.shape
    nav = np.ones(n_days, dtype=np.float64)
    shares = np.zeros(n_sec, dtype=np.float64)
    cash = 1.0
    last_price = np.full(n_sec, np.nan, dtype=np.float64)

    has_signal = np.any(np.isfinite(target_weights), axis=1)
    active_target = np.zeros(n_sec, dtype=np.float64)
    pending_mask = np.zeros(n_sec, dtype=bool)
    cum_one_way = 0.0

    for t in range(n_days):
        op_t = adj_open[t]
        cl_t = adj_close[t]
        tr_t = tradable[t]
        valid_cl = np.isfinite(cl_t) & (cl_t > 0)
        mark_open = np.where(tr_t & np.isfinite(op_t) & (op_t > 0), op_t, last_price)

        sig_idx = t - delay
        if sig_idx >= 0 and has_signal[sig_idx]:
            w = np.nan_to_num(target_weights[sig_idx], nan=0.0)
            w = np.clip(w, 0.0, 1.0)
            s_w = w.sum()
            if s_w > 1.0:
                w = w / s_w
            active_target = w
            pending_mask = (w > 1e-6) | (shares > 0)

        if np.any(pending_mask):
            held = shares > 0
            port_val = cash + (float(np.sum(shares[held] * mark_open[held])) if np.any(held) else 0.0)
            if port_val > 0:
                target_val = active_target * port_val
                curr_val = np.where(held, shares * mark_open, 0.0)
                diff_val = target_val - curr_val

                settled = pending_mask & (np.abs(diff_val) <= 1e-6) & (~((active_target == 0.0) & held))
                pending_mask[settled] = False

                any_sell_blocked = False
                sold_today = 0.0
                sell_idx = np.where(pending_mask & held & (diff_val < -1e-6))[0]
                for j in sell_idx:
                    if (not tr_t[j]) or lim_dn[t, j] or (not np.isfinite(op_t[j])) or op_t[j] <= 0:
                        any_sell_blocked = True
                        continue
                    sell_amt = min(-diff_val[j], shares[j] * op_t[j])
                    shares[j] = max(0.0, shares[j] - sell_amt / op_t[j])
                    if active_target[j] <= 1e-9 or shares[j] * op_t[j] < 1e-7:
                        shares[j] = 0.0
                    cash += sell_amt * (1.0 - sell_cost)
                    sold_today += sell_amt
                    pending_mask[j] = False

                bought_today = 0.0
                buy_idx = np.where(pending_mask & (diff_val > 1e-6))[0]
                if len(buy_idx) > 0 and cash > 1e-7:
                    executable = [
                        (j, diff_val[j]) for j in buy_idx
                        if tr_t[j] and (not lim_up[t, j]) and np.isfinite(op_t[j]) and op_t[j] > 0
                    ]
                    want_total = sum(v for _, v in executable)
                    if want_total > 0:
                        scale = min(1.0, cash / (want_total * (1.0 + buy_cost)))
                        for j, want_v in executable:
                            buy_amt = want_v * scale
                            if buy_amt > 1e-7:
                                shares[j] += buy_amt / op_t[j]
                                cash -= buy_amt * (1.0 + buy_cost)
                                bought_today += buy_amt
                            if (not any_sell_blocked) and scale >= 0.9999:
                                pending_mask[j] = False

                if t >= eval_start_idx:
                    cum_one_way += 0.5 * (sold_today + bought_today) / max(port_val, 1e-12)

        last_price = np.where(valid_cl, cl_t, last_price)
        held = shares > 0
        stock_val = float(np.sum(shares[held] * last_price[held])) if np.any(held) else 0.0
        nav[t] = cash + stock_val

    eval_n = max(n_days - eval_start_idx, 1)
    ann_turnover = cum_one_way * (252.0 / eval_n)
    return pd.Series(nav, index=days), float(ann_turnover)


def _pack_metrics(nav_s, eval_days, bench_nav_s, years: list[int], five_core_s=None) -> dict[str, Any]:
    from invest.modules.backtest import multi_year as my

    s = nav_s.reindex(eval_days)
    dates_str = [str(d.date()) for d in eval_days]
    nav_list = [float(v) if np.isfinite(v) else None for v in s.to_numpy()]
    b_list = [float(v) if np.isfinite(v) else None for v in bench_nav_s.reindex(eval_days).to_numpy()]

    full = my.compute_interval_metrics(dates_str, nav_list, b_list, 0, len(dates_str) - 1, rf=RF_ANNUAL)
    is_end_i = int(np.searchsorted(eval_days, my.IS_END, side="right")) - 1
    oos_start_i = int(np.searchsorted(eval_days, my.OOS_START, side="left"))
    is_m = my.compute_interval_metrics(dates_str, nav_list, b_list, 0, is_end_i, rf=RF_ANNUAL) if is_end_i > 20 else None
    oos_m = my.compute_interval_metrics(dates_str, nav_list, b_list, oos_start_i, len(dates_str) - 1, rf=RF_ANNUAL) if oos_start_i < len(dates_str) - 20 else None
    yearly, win_y = my.compute_yearly_returns(dates_str, nav_list, years)

    corr_five = None
    if five_core_s is not None:
        r_a = s.pct_change().dropna()
        r_b = five_core_s.reindex(eval_days).pct_change().dropna()
        common = r_a.index.intersection(r_b.index)
        if len(common) >= 60:
            corr_five = _clean_float(float(np.corrcoef(r_a.loc[common], r_b.loc[common])[0, 1]), 4)

    return {
        "cagr": full["cagr"],
        "total_return": full["total_return"],
        "ann_vol": full["ann_vol"],
        "sharpe": full["sharpe"],
        "max_dd": full["max_dd"],
        "calmar": full["calmar"],
        "excess_cagr_vs_hs300": full["excess_cagr"],
        "month_win_rate": full["month_win_rate"],
        "win_years": win_y,
        "is_2015_2020_cagr": is_m["cagr"] if is_m else None,
        "is_2015_2020_sharpe": is_m["sharpe"] if is_m else None,
        "oos_2021_2026_cagr": oos_m["cagr"] if oos_m else None,
        "oos_2021_2026_sharpe": oos_m["sharpe"] if oos_m else None,
        "oos_2021_2026_max_dd": oos_m["max_dd"] if oos_m else None,
        "corr_with_five_core": corr_five,
        "yearly": yearly,
    }


def _load_five_core_nav():
    """读取官方五项基本面组合（five_core_combo）净值曲线，用于相关性与混配增量评估。"""
    import pandas as pd

    if not CURVES_JSON_PATH.exists():
        return None
    cur = json.loads(CURVES_JSON_PATH.read_text(encoding="utf-8"))
    dates = pd.to_datetime(cur["dates"])
    for st in cur.get("strategies", []):
        if st.get("id") == "five_core_combo":
            vals = [np.nan if v is None else float(v) for v in st["nav"]]
            return pd.Series(vals, index=dates, name="five_core_combo")
    return None


def _spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 30:
        return np.nan
    ra = np.argsort(np.argsort(a[ok])).astype(np.float64)
    rb = np.argsort(np.argsort(b[ok])).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 1e-12 else np.nan


def _cs_rank_pct(v: np.ndarray) -> np.ndarray:
    out = np.full_like(v, np.nan, dtype=np.float64)
    ok = np.isfinite(v)
    n = int(ok.sum())
    if n < 10:
        return out
    order = np.argsort(v[ok], kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64) / max(n - 1, 1)
    out[ok] = ranks
    return out


def _cs_rank_sym(x: np.ndarray) -> np.ndarray:
    """横截面百分位标准化到 [-1, 1]（缺失值填 0）。"""
    out = np.zeros_like(x, dtype=np.float32)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n < 20:
        return out
    order = np.argsort(x[ok], kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    out[ok] = ((ranks / max(n - 1, 1)) * 2.0 - 1.0).astype(np.float32)
    return out


def _orth_residual(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """横截面 OLS 残差：将跨公司龙头信号 y 对个股自身收益 x 正交化，彻底剥离自身动量/反转。"""
    out = np.full_like(y, np.nan, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(x)
    if int(ok.sum()) < 30:
        return out
    yv = y[ok]
    xv = x[ok]
    xm = xv.mean()
    ym = yv.mean()
    vx = float(((xv - xm) ** 2).sum())
    beta = float(((xv - xm) * (yv - ym)).sum() / vx) if vx > 1e-12 else 0.0
    out[ok] = (yv - ym) - beta * (xv - xm)
    return out


def _build_top_k_weights(
    score_rows: dict[int, tuple[np.ndarray, np.ndarray]],
    n_days: int,
    n_sec: int,
    industries: np.ndarray,
    top_k: int = 30,
    buffer_mult: float = 1.5,
    sector_cap: int | None = 6,
) -> np.ndarray:
    weights = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    held: list[int] = []
    buf_rank = int(round(top_k * buffer_mult))

    for t in sorted(score_rows.keys()):
        sec_idx, sc = score_rows[t]
        ok = np.isfinite(sc)
        cand = sec_idx[ok]
        sc_ok = sc[ok]
        if len(cand) == 0:
            weights[t] = 0.0
            held = []
            continue
        order = cand[np.argsort(-sc_ok)]
        rank_of = {int(j): r + 1 for r, j in enumerate(order)}

        selected: list[int] = []
        sec_cnt: dict[str, int] = {}

        def can_add(j: int) -> bool:
            if sector_cap is None:
                return True
            ind = str(industries[j])
            return sec_cnt.get(ind, 0) < sector_cap

        def add(j: int) -> None:
            selected.append(j)
            ind = str(industries[j])
            sec_cnt[ind] = sec_cnt.get(ind, 0) + 1

        kept = [j for j in held if j in rank_of and rank_of[j] <= buf_rank]
        kept.sort(key=lambda j: rank_of[j])
        for j in kept:
            if len(selected) >= top_k:
                break
            if can_add(j):
                add(j)
        for j in order:
            jj = int(j)
            if len(selected) >= top_k:
                break
            if jj not in selected and can_add(jj):
                add(jj)

        held = selected
        row = np.zeros(n_sec, dtype=np.float64)
        if selected:
            row[selected] = 1.0 / len(selected)
        weights[t] = row
    return weights


# ===========================================================================
# 4. B2-1：纯统计产业链动量溢出（2015–2026 11 年严格 PIT 回测）
# ===========================================================================

def run_b2_1_statistical_spillover(
    panel: dict,
    fin: dict,
    chain_data: dict[str, Any],
    sub_ind_by_code: dict[str, str],
    five_core_nav=None,
) -> dict[str, Any]:
    """检验跨公司领先-滞后传导（5D / 10D / 20D）：纯溢出、正交纯溢出、滞涨补涨、质量护栏 vs 自身动量/反转。"""
    import pandas as pd
    from invest.modules.backtest import multi_year as my

    t0 = time.time()
    days: pd.DatetimeIndex = panel["days"]
    n_days, n_sec = panel["adj_close"].shape
    adj_c = panel["adj_close"]
    adj_o = panel["adj_open"]
    amt = panel["amt"]
    eligible = panel["eligible"]
    age = panel["age"]
    industries = panel["industries"]
    codes = np.array([str(c).zfill(6) for c in panel["codes"]], dtype=object)
    sub_boards = np.array([sub_ind_by_code.get(c, "") for c in codes], dtype=object)
    chain_pairs = chain_data["chain_pairs"]
    bm300 = panel["benchmarks"]["000300"].to_numpy(dtype=np.float64)

    ret1 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = adj_c[1:] / adj_c[:-1] - 1.0
    ret1 = np.where(np.abs(ret1) < 0.35, ret1, np.nan)
    bm_ret = np.full(n_days, np.nan)
    bm_ret[1:] = bm300[1:] / bm300[:-1] - 1.0

    amt20 = pd.DataFrame(np.where(panel["tradable"], amt, 0.0)).rolling(20, min_periods=10).mean().to_numpy()
    vol60 = pd.DataFrame(ret1).rolling(60, min_periods=30).std().to_numpy()
    mktcap = fin["mktcap"]
    log_cap = np.log(np.where(mktcap > 1e7, mktcap, np.nan))

    def lag_ret(L: int) -> np.ndarray:
        out = np.full_like(adj_c, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[L:] = adj_c[L:] / adj_c[:-L] - 1.0
        return np.where((out > -0.75) & (out < 3.0), out, np.nan)

    rets_L = {5: lag_ret(5), 10: lag_ret(10), 20: lag_ret(20)}

    # T+1 开盘到 T+1+H 开盘前向收益（含退市截断不丢弃）
    def fwd_open_ret_at(t: int, sec_idx: np.ndarray, H: int) -> np.ndarray:
        t_b = min(t + 1, n_days - 1)
        t_s = t + 1 + H
        if t_s >= n_days:
            return np.full(len(sec_idx), np.nan)
        pb = adj_o[t_b, sec_idx]
        ps = adj_o[t_s, sec_idx].copy()
        miss = ~np.isfinite(ps)
        if np.any(miss):
            sub_c = adj_c[t_b : t_s + 1, sec_idx[miss]]
            ps[miss] = pd.DataFrame(sub_c).ffill().iloc[-1].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where((pb > 0) & (ps > 0), ps / pb - 1.0, np.nan)
        return np.clip(r, -0.85, 2.5)

    # 合格股票池（上市>=120日、非ST、20日均成交>=3000万）
    pool_mat = eligible & (age >= 120) & np.isfinite(amt20) & (amt20 >= 30_000_000) & np.isfinite(adj_c) & (adj_c > 0)
    eval_start_i = int(days.searchsorted(my.AXIS_START))
    eval_days = days[eval_start_i:]
    bench_nav = pd.Series(bm300 / bm300[eval_start_i], index=days)
    years = sorted({int(d.year) for d in eval_days})

    # 预计算月度更新的 252 日残差相关图（每月首个交易日更新一次，全月使用 <= 当月首日信息，严格 PIT 且避免每日重算重复）
    ym = days.to_period("M")
    month_first_days: list[int] = []
    seen_ym = set()
    for t in range(eval_start_i, n_days):
        if ym[t] not in seen_ym:
            seen_ym.add(ym[t])
            month_first_days.append(t)

    # 每个调仓步长 H 独立评估，同时以每 5 日采样做完整统计 IC / Q5-Q1 检验
    factor_names = [
        "self_mom",
        "self_rev",
        "sw_leader_only",
        "sw_leader_orth",
        "sw_lead_lag_gap",
        "corr_graph_leader_only",
        "corr_graph_leader_orth",
        "corr_graph_gap",
        "fused_graph_gap",
        "spillover_value_lowvol",
    ]
    factor_labels = {
        "self_mom": "对照：个股自身动量 (+ret)",
        "self_rev": "对照：个股自身反转 (-ret)",
        "sw_leader_only": "申万行业Top20%龙头领涨（剔除自身）",
        "sw_leader_orth": "申万龙头纯跨公司溢出（对自身收益正交）",
        "sw_lead_lag_gap": "申万龙头领涨 − 个股滞涨补涨差",
        "corr_graph_leader_only": "动态残差相关图大市值邻居领涨（100% PIT）",
        "corr_graph_leader_orth": "动态图纯跨公司溢出（100% PIT 对自身正交）",
        "corr_graph_gap": "动态图大市值龙头 − 个股滞涨补涨差（100% PIT）",
        "fused_graph_gap": "融合图谱（动态相关+行业+产业链）龙头滞涨差",
        "spillover_value_lowvol": "龙头溢出 + 二线滞涨 + 低估低波质量护栏",
    }

    # 为每个月度截面缓存 252 日残差相关 Top-15 邻接表 (sec_idx -> global_idx 列表与权重)
    monthly_corr_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    graph_topo_stats: list[dict[str, Any]] = []
    prev_edge_set: set[tuple[int, int]] | None = None
    jaccards: list[float] = []

    for m_t in month_first_days:
        s_idx = np.where(pool_mat[m_t])[0]
        if len(s_idx) < 100:
            continue
        C = compute_residual_corr_matrix(ret1, bm_ret, m_t, s_idx, lookback=252, min_obs=90)
        k_eff = min(15, len(s_idx) - 1)
        part = np.argpartition(-C, kth=k_eff, axis=1)[:, :k_eff]
        nbr_global = s_idx[part]  # (m, k_eff)
        nbr_corr = np.take_along_axis(C, part, axis=1)
        nbr_corr = np.where(nbr_corr >= 0.15, nbr_corr, 0.0).astype(np.float32)
        monthly_corr_cache[m_t] = (s_idx, nbr_global, nbr_corr)

        # 网络拓扑演化统计（用全局股号边集算月度 Jaccard 稳定性）
        cur_edges: set[tuple[int, int]] = set()
        for loc_i, gi in enumerate(s_idx.tolist()):
            for k_i in range(k_eff):
                if nbr_corr[loc_i, k_i] > 0:
                    cur_edges.add((gi, int(nbr_global[loc_i, k_i])))
        jacc = None
        if prev_edge_set is not None and (len(cur_edges) + len(prev_edge_set)) > 0:
            inter = len(cur_edges & prev_edge_set)
            union = len(cur_edges | prev_edge_set)
            jacc = inter / max(union, 1)
            jaccards.append(jacc)
        prev_edge_set = cur_edges
        graph_topo_stats.append({
            "date": str(days[m_t].date()),
            "n_nodes": int(len(s_idx)),
            "n_corr_edges": int(len(cur_edges)),
            "avg_degree": _clean_float(len(cur_edges) / max(len(s_idx), 1), 3),
            "edge_jaccard_vs_prev_month": _clean_float(jacc, 4),
        })

    # 将任意交易日映射到 <= t 的最新月度残差相关图
    cached_m_days = np.array(sorted(monthly_corr_cache.keys()), dtype=np.int32)

    def compute_factors_at(t: int, L: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        s_idx = np.where(pool_mat[t])[0]
        m = len(s_idx)
        r_self = rets_L[L][t, s_idx]
        cap_t = mktcap[t, s_idx]
        lcap_t = log_cap[t, s_idx]
        ind_t = industries[s_idx]
        sub_t = sub_boards[s_idx]
        codes_t = codes[s_idx]

        # 1. 申万一级行业 Top 20% 市值龙头近 L 日市值加权收益（Leave-One-Out 剔除自身！）
        sw_lead = np.full(m, np.nan, dtype=np.float64)
        sw_grp: dict[str, list[int]] = {}
        for i, ind in enumerate(ind_t):
            if ind and ind != "其他":
                sw_grp.setdefault(str(ind), []).append(i)
        for ind, mem in sw_grp.items():
            if len(mem) < 4:
                continue
            mem_arr = np.array(mem, dtype=np.int32)
            mc = np.nan_to_num(cap_t[mem_arr], nan=-1.0)
            n_lead = max(2, int(math.ceil(len(mem) * 0.20)))
            lead_locs = mem_arr[np.argsort(-mc)[:n_lead]]
            lead_r = r_self[lead_locs]
            lead_w = np.where(np.isfinite(lead_r) & (cap_t[lead_locs] > 0), cap_t[lead_locs], 0.0)
            tot_w = float(lead_w.sum())
            tot_wr = float(np.nansum(lead_w * lead_r))
            if tot_w <= 0:
                continue
            lead_set = {int(loc): (float(w), float(r)) for loc, w, r in zip(lead_locs, lead_w, lead_r) if w > 0}
            for loc in mem:
                if loc in lead_set:
                    w_i, r_i = lead_set[loc]
                    rem_w = tot_w - w_i
                    if rem_w > 0:
                        sw_lead[loc] = (tot_wr - w_i * r_i) / rem_w
                else:
                    sw_lead[loc] = tot_wr / tot_w

        # 2. 动态 252 日残差相关图大市值邻居近 L 日收益（100% 严格 PIT，全向量化计算）
        pos_m = int(np.searchsorted(cached_m_days, t, side="right")) - 1
        corr_lead = np.full(m, np.nan, dtype=np.float64)
        if pos_m >= 0:
            m_t = int(cached_m_days[pos_m])
            m_sidx, m_nbr_g, m_nbr_c = monthly_corr_cache[m_t]
            pos_in_m = np.searchsorted(m_sidx, s_idx)
            in_b = pos_in_m < len(m_sidx)
            matched = np.zeros(m, dtype=bool)
            matched[in_b] = m_sidx[pos_in_m[in_b]] == s_idx[in_b]
            if np.any(matched):
                mlocs = pos_in_m[matched]
                ng = m_nbr_g[mlocs]  # (m_ok, K)
                nc = m_nbr_c[mlocs].astype(np.float64)
                r_v = rets_L[L][t][ng]
                cap_v = mktcap[t][ng]
                valid_n = (nc > 0) & np.isfinite(r_v) & np.isfinite(cap_v) & (cap_v > 0)
                cap_i = cap_t[matched][:, None]
                bigger = valid_n & np.isfinite(cap_i) & (cap_i > 0) & (cap_v > cap_i * 0.90)
                use_big = bigger.sum(axis=1, keepdims=True) >= 2
                eff_mask = np.where(use_big, bigger, valid_n)
                w_v = np.where(eff_mask, nc * np.sqrt(np.maximum(cap_v, 0.0)), 0.0)
                w_sum = w_v.sum(axis=1)
                wr_sum = np.where(eff_mask, w_v * np.nan_to_num(r_v, nan=0.0), 0.0).sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    corr_lead[matched] = np.where(w_sum > 0, wr_sum / w_sum, np.nan)

        # 3. 产业链与细分行业补充龙头信号（用于融合图谱）
        sub_lead = np.full(m, np.nan, dtype=np.float64)
        sub_grp: dict[str, list[int]] = {}
        for i, sb in enumerate(sub_t):
            if sb:
                sub_grp.setdefault(str(sb), []).append(i)
        for sb, mem in sub_grp.items():
            if len(mem) < 3:
                continue
            mem_arr = np.array(mem, dtype=np.int32)
            mc = np.nan_to_num(cap_t[mem_arr], nan=-1.0)
            n_lead = max(2, int(math.ceil(len(mem) * 0.25)))
            lead_locs = mem_arr[np.argsort(-mc)[:n_lead]]
            lead_r = r_self[lead_locs]
            lead_w = np.where(np.isfinite(lead_r) & (cap_t[lead_locs] > 0), cap_t[lead_locs], 0.0)
            tot_w = float(lead_w.sum())
            tot_wr = float(np.nansum(lead_w * lead_r))
            if tot_w <= 0:
                continue
            lead_set = {int(loc): (float(w), float(r)) for loc, w, r in zip(lead_locs, lead_w, lead_r) if w > 0}
            for loc in mem:
                if loc in lead_set:
                    w_i, r_i = lead_set[loc]
                    rem_w = tot_w - w_i
                    if rem_w > 0:
                        sub_lead[loc] = (tot_wr - w_i * r_i) / rem_w
                else:
                    sub_lead[loc] = tot_wr / tot_w

        # 5 条核心产业链上下游邻居收益
        code_to_loc = {str(c): i for i, c in enumerate(codes_t)}
        chain_lead = np.full(m, np.nan, dtype=np.float64)
        chain_acc_w = np.zeros(m, dtype=np.float64)
        chain_acc_wr = np.zeros(m, dtype=np.float64)
        for (c_src, c_dst), (cw, _) in chain_pairs.items():
            ls = code_to_loc.get(c_src)
            ld = code_to_loc.get(c_dst)
            if ls is not None and ld is not None and ls != ld and np.isfinite(r_self[ls]):
                w_e = cw * (math.sqrt(cap_t[ls]) if np.isfinite(cap_t[ls]) and cap_t[ls] > 0 else 1.0)
                chain_acc_w[ld] += w_e
                chain_acc_wr[ld] += w_e * r_self[ls]
        has_ch = chain_acc_w > 0
        chain_lead[has_ch] = chain_acc_wr[has_ch] / chain_acc_w[has_ch]

        # 融合龙头领先信号（动态残差相关 50% + 申万行业 30% + 细分/产业链 20%）
        r_sw = _cs_rank_pct(sw_lead)
        r_corr = _cs_rank_pct(corr_lead)
        r_sub = _cs_rank_pct(sub_lead)
        r_ch = _cs_rank_pct(chain_lead)
        r_self_rk = _cs_rank_pct(r_self)

        # 加权平均（自动忽略 NaN 分量）
        num_f = np.zeros(m, dtype=np.float64)
        den_f = np.zeros(m, dtype=np.float64)
        for comp, wt in ((r_corr, 0.50), (r_sw, 0.30), (r_sub, 0.15), (r_ch, 0.05)):
            ok_c = np.isfinite(comp)
            num_f[ok_c] += wt * comp[ok_c]
            den_f[ok_c] += wt
        fused_lead_rk = np.where(den_f > 0, num_f / np.maximum(den_f, 1e-12), np.nan)

        # 质量与低估低波安全垫（二线配套质量护栏：非头部前20%大市值过热股，且具低波+EP+ROE/OCF护栏）
        ep_t = fin["ep"][t, s_idx]
        roe_t = fin["roe"][t, s_idx]
        ocf_t = fin["ocf_ni"][t, s_idx]
        v60_t = vol60[t, s_idx]
        non_fin_t = ~fin["is_financial"][s_idx]
        # 二线配套：市值不在全市场前 15%，但具备基本流动性与盈利质量
        cap_rk = _cs_rank_pct(lcap_t)
        guard_ok = (
            non_fin_t
            & np.isfinite(ep_t) & (ep_t > 0.025)
            & np.isfinite(roe_t) & (roe_t > 0.05)
            & np.isfinite(ocf_t) & (ocf_t > 0.50)
            & np.isfinite(v60_t)
            & (cap_rk <= 0.85)
            & np.isfinite(fused_lead_rk)
            & (fused_lead_rk >= 0.55)  # 关联龙头近期相对强势
            & np.isfinite(r_self_rk)
            & (r_self_rk <= 0.70)      # 自身尚未过热追高
        )
        spill_val_lowvol = np.full(m, np.nan, dtype=np.float64)
        if int(guard_ok.sum()) >= 30:
            gap_g = fused_lead_rk - 0.65 * r_self_rk
            sc_g = (
                0.35 * _cs_rank_pct(np.where(guard_ok, gap_g, np.nan))
                + 0.25 * _cs_rank_pct(np.where(guard_ok, ep_t, np.nan))
                + 0.25 * _cs_rank_pct(np.where(guard_ok, -v60_t, np.nan))
                + 0.15 * _cs_rank_pct(np.where(guard_ok, roe_t, np.nan))
            )
            spill_val_lowvol = sc_g

        factors = {
            "self_mom": r_self,
            "self_rev": -r_self,
            "sw_leader_only": sw_lead,
            "sw_leader_orth": _orth_residual(sw_lead, r_self),
            "sw_lead_lag_gap": r_sw - r_self_rk,
            "corr_graph_leader_only": corr_lead,
            "corr_graph_leader_orth": _orth_residual(corr_lead, r_self),
            "corr_graph_gap": r_corr - r_self_rk,
            "fused_graph_gap": fused_lead_rk - r_self_rk,
            "spillover_value_lowvol": spill_val_lowvol,
        }
        return s_idx, factors

    # 多周期扫描：H = 5, 10, 20（回望窗口 L 与持有期 H 匹配，另外对 H=20 测试 L=5/10/20 全矩阵）
    horizons = [(5, 5), (10, 10), (20, 20), (5, 20), (10, 20)]
    ic_summary: dict[str, dict[str, Any]] = {}
    backtest_summary: dict[str, dict[str, Any]] = {}

    for L, H in horizons:
        tag = f"L{L}_H{H}"
        step_days = list(range(eval_start_i, n_days - H - 2, H))
        ics: dict[str, list[float]] = {fn: [] for fn in factor_names}
        ls_rets: dict[str, list[float]] = {fn: [] for fn in factor_names}
        q_rets: dict[str, list[list[float]]] = {fn: [[] for _ in range(5)] for fn in factor_names}
        score_rows: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {fn: {} for fn in factor_names}

        for t in step_days:
            s_idx, fdict = compute_factors_at(t, L)
            y_fwd = fwd_open_ret_at(t, s_idx, H)
            for fn in factor_names:
                fv = fdict[fn]
                score_rows[fn][t] = (s_idx, fv)
                ic = _spearman_1d(fv, y_fwd)
                if math.isfinite(ic):
                    ics[fn].append(ic)
                ok = np.isfinite(fv) & np.isfinite(y_fwd)
                if int(ok.sum()) >= 50:
                    f_ok = fv[ok]
                    y_ok = y_fwd[ok]
                    rk = np.argsort(np.argsort(f_ok))
                    n_ok = len(rk)
                    bins = np.minimum((rk * 5) // n_ok, 4)
                    q_means = [float(y_ok[bins == q].mean()) for q in range(5)]
                    for q in range(5):
                        q_rets[fn][q].append(q_means[q])
                    ls_rets[fn].append(q_means[4] - q_means[0])

        periods_per_year = 252.0 / H
        ic_summary[tag] = {}
        for fn in factor_names:
            arr = np.array(ics[fn], dtype=np.float64)
            ls_arr = np.array(ls_rets[fn], dtype=np.float64)
            if len(arr) >= 5:
                mean_ic = float(arr.mean())
                std_ic = float(arr.std(ddof=1))
                t_stat = mean_ic / (std_ic / math.sqrt(len(arr)) + 1e-12)
                icir = mean_ic / (std_ic + 1e-12) * math.sqrt(periods_per_year)
                ls_ann = float(ls_arr.mean() * periods_per_year) if len(ls_arr) else None
                ls_sharpe = float((ls_arr.mean() * periods_per_year) / (ls_arr.std(ddof=1) * math.sqrt(periods_per_year) + 1e-12)) if len(ls_arr) > 2 else None
                q_ann = [_clean_float(float(np.mean(q_rets[fn][q]) * periods_per_year), 4) for q in range(5)]
            else:
                mean_ic = std_ic = t_stat = icir = ls_ann = ls_sharpe = None
                q_ann = [None] * 5
            ic_summary[tag][fn] = {
                "label": factor_labels[fn],
                "n_periods": int(len(arr)),
                "mean_ic": _clean_float(mean_ic, 4),
                "ic_tstat": _clean_float(t_stat, 2),
                "ann_icir": _clean_float(icir, 3),
                "pos_ic_rate": _clean_float(float((arr > 0).mean()) if len(arr) else None, 4),
                "long_short_ann_ret": _clean_float(ls_ann, 4),
                "long_short_sharpe": _clean_float(ls_sharpe, 3),
                "quintile_ann_rets": q_ann,
            }

        # 对主周期 (5,5), (10,10), (20,20) 做 Top 30 真实撮合回测（1× & 2× 费率）
        if L == H:
            backtest_summary[tag] = {}
            for fn in factor_names:
                buf_m = 1.5 if H <= 10 else 2.0
                w_mat = _build_top_k_weights(score_rows[fn], n_days, n_sec, industries, top_k=30, buffer_mult=buf_m, sector_cap=6)
                n1, trn = _backtest_weights_with_turnover(panel, w_mat, buy_cost=0.0012, sell_cost=0.0023, delay=1, eval_start_idx=eval_start_i)
                n2, _ = _backtest_weights_with_turnover(panel, w_mat, buy_cost=0.0024, sell_cost=0.0046, delay=1, eval_start_idx=eval_start_i)
                backtest_summary[tag][fn] = {
                    "label": factor_labels[fn],
                    "top_k": 30,
                    "rebal_step_days": H,
                    "ann_one_way_turnover": _clean_float(trn, 3),
                    "fee_1x": _pack_metrics(n1, eval_days, bench_nav, years, five_core_nav),
                    "fee_2x": _pack_metrics(n2, eval_days, bench_nav, years, five_core_nav),
                }

    # 5 条核心产业链（71 家公司）定向龙头异动事件研究（2015–2026）
    code_to_gidx = {str(c): j for j, c in enumerate(codes)}
    chain_event_study: dict[str, Any] = {}
    for cid, cinfo in chain_data["chains"].items():
        c_codes = sorted({x["code"] for x in cinfo["companies"] if x["code"] in code_to_gidx})
        g_idx = np.array([code_to_gidx[c] for c in c_codes], dtype=np.int32)
        if len(g_idx) < 4:
            continue
        ev_recs = {5: [], 10: [], 20: []}
        # 每 10 个交易日检测一次产业链大市值龙头（前 25%）近 10 日跑赢沪深 300 > 5% 的事件
        for t in range(eval_start_i, n_days - 22, 10):
            act = eligible[t, g_idx] & np.isfinite(rets_L[10][t, g_idx]) & np.isfinite(mktcap[t, g_idx])
            if int(act.sum()) < 4:
                continue
            sub_g = g_idx[act]
            mc = mktcap[t, sub_g]
            n_ld = max(2, int(math.ceil(len(sub_g) * 0.25)))
            ord_c = np.argsort(-mc)
            ld_g = sub_g[ord_c[:n_ld]]
            fl_g = sub_g[ord_c[n_ld:]]
            bm10 = bm300[t] / bm300[t - 10] - 1.0
            ld_r10 = float(np.average(rets_L[10][t, ld_g], weights=mktcap[t, ld_g]))
            if ld_r10 - bm10 < 0.05:
                continue
            # 筛选相对龙头滞涨（近 10 日涨幅低于龙头至少 3pct）的配套二线
            fl_r10 = rets_L[10][t, fl_g]
            lag_g = fl_g[fl_r10 <= ld_r10 - 0.03]
            if len(lag_g) == 0:
                continue
            for H in (5, 10, 20):
                t_b = min(t + 1, n_days - 1)
                t_s = t + 1 + H
                if t_s >= n_days:
                    continue
                bm_f = bm300[t_s] / bm300[t_b] - 1.0
                r_f = fwd_open_ret_at(t, lag_g, H)
                ok_f = np.isfinite(r_f)
                if np.any(ok_f):
                    ev_recs[H].extend((r_f[ok_f] - bm_f).tolist())
        chain_event_study[cid] = {
            "name": cinfo["name"],
            "covered_stocks": len(g_idx),
            "horizons": {
                f"{H}D": {
                    "n_signals": len(ev_recs[H]),
                    "mean_excess_vs_hs300": _clean_float(float(np.mean(ev_recs[H])) if ev_recs[H] else None, 4),
                    "win_rate_vs_hs300": _clean_float(float(np.mean(np.array(ev_recs[H]) > 0)) if ev_recs[H] else None, 4),
                }
                for H in (5, 10, 20)
            },
        }

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "graph_topology_summary": {
            "n_monthly_graphs": len(graph_topo_stats),
            "avg_nodes_per_month": _clean_float(float(np.mean([x["n_nodes"] for x in graph_topo_stats])), 1),
            "avg_corr_edges_per_month": _clean_float(float(np.mean([x["n_corr_edges"] for x in graph_topo_stats])), 1),
            "avg_corr_degree": _clean_float(float(np.mean([x["avg_degree"] for x in graph_topo_stats])), 2),
            "mean_monthly_edge_jaccard": _clean_float(float(np.mean(jaccards)) if jaccards else None, 4),
            "sample_snapshots": graph_topo_stats[::12] + ([graph_topo_stats[-1]] if graph_topo_stats else []),
        },
        "ic_and_quintiles": ic_summary,
        "top30_backtests": backtest_summary,
        "core_5_chains_event_study": chain_event_study,
    }


# ===========================================================================
# 5. B2-2 数据打包（41 维干净 PIT 节点特征 + 月度动态稀疏图）
# ===========================================================================

def build_clean_gnn_dataset(
    panel: dict,
    fin: dict,
    chain_data: dict[str, Any],
    sub_ind_by_code: dict[str, str],
) -> dict[str, Any]:
    """用 multi_year 干净面板现场构建 41 维 PIT 节点特征 + 137 个月度动态稀疏图，零旧口径污染。"""
    import duckdb
    import pandas as pd
    from invest.modules.backtest import multi_year as my

    days: pd.DatetimeIndex = panel["days"]
    ids: pd.Index = panel["ids"]
    n_days, n_sec = panel["adj_close"].shape
    adj_c = panel["adj_close"]
    adj_o = panel["adj_open"]
    adj_h = panel["adj_high"]
    adj_l = panel["adj_low"]
    amt = panel["amt"]
    eligible = panel["eligible"]
    age = panel["age"]
    industries = panel["industries"]
    codes = np.array([str(c).zfill(6) for c in panel["codes"]], dtype=object)
    sub_boards = np.array([sub_ind_by_code.get(c, "") for c in codes], dtype=object)
    bm300 = panel["benchmarks"]["000300"].to_numpy(dtype=np.float64)

    bm_ret = np.full(n_days, np.nan)
    bm_ret[1:] = bm300[1:] / bm300[:-1] - 1.0
    ret1 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = adj_c[1:] / adj_c[:-1] - 1.0
    ret1 = np.where(np.abs(ret1) < 0.35, ret1, np.nan)

    def _rmean(a: np.ndarray, w: int) -> np.ndarray:
        return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).mean().to_numpy(dtype=np.float64)

    def _rstd(a: np.ndarray, w: int) -> np.ndarray:
        return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).std().to_numpy(dtype=np.float64)

    def _rmax(a: np.ndarray, w: int) -> np.ndarray:
        return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).max().to_numpy(dtype=np.float64)

    def _rmin(a: np.ndarray, w: int) -> np.ndarray:
        return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).min().to_numpy(dtype=np.float64)

    def _lag_ret(k: int) -> np.ndarray:
        out = np.full_like(adj_c, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k:] = adj_c[k:] / adj_c[:-k] - 1.0
        return out

    ret_20d = _lag_ret(20)
    ret_60d = _lag_ret(60)
    ret_120d = _lag_ret(120)
    ret_240d_ex20 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_240d_ex20[240:] = adj_c[220:-20] / adj_c[:-240] - 1.0

    vol_20d = _rstd(ret1, 20)
    vol_60d = _rstd(ret1, 60)
    vol_120d = _rstd(ret1, 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = vol_20d / np.where(vol_120d > 1e-6, vol_120d, np.nan)
    down_vol_60d = np.sqrt(_rmean(np.where(ret1 < 0, ret1, 0.0) ** 2, 60))
    skew_60d = pd.DataFrame(ret1).rolling(60, min_periods=30).skew().to_numpy(dtype=np.float64)
    max_ret_20d = _rmax(ret1, 20)

    with np.errstate(divide="ignore", invalid="ignore"):
        amihud_raw = np.abs(ret1) / np.where(amt > 1e5, amt / 1e8, np.nan)
    amihud_20d = _rmean(amihud_raw, 20)
    amt_20d = _rmean(amt, 20)
    amt_120d = _rmean(amt, 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        turn_proxy_20d = amt_20d / np.where(fin["mktcap"] > 1e7, fin["mktcap"], np.nan)
        turn_ratio = amt_20d / np.where(amt_120d > 1e5, amt_120d, np.nan)

    hi_240 = _rmax(adj_h, 240)
    lo_240 = _rmin(adj_l, 240)
    with np.errstate(divide="ignore", invalid="ignore"):
        price_pos_240d = (adj_c - lo_240) / np.where((hi_240 - lo_240) > 1e-6, hi_240 - lo_240, np.nan)

    abs_diff = np.abs(np.diff(adj_c, axis=0, prepend=np.nan))
    path_sum_60 = pd.DataFrame(abs_diff).rolling(60, min_periods=30).sum().to_numpy(dtype=np.float64)
    net_move_60 = np.full_like(adj_c, np.nan)
    net_move_60[60:] = np.abs(adj_c[60:] - adj_c[:-60])
    with np.errstate(divide="ignore", invalid="ignore"):
        path_eff_60d = net_move_60 / np.where(path_sum_60 > 1e-6, path_sum_60, np.nan)

    bm_m = pd.Series(bm_ret).rolling(120, min_periods=60).mean().to_numpy()[:, None]
    bm_v = pd.Series(bm_ret).rolling(120, min_periods=60).var().to_numpy()[:, None]
    r_m = _rmean(ret1, 120)
    cov_rm = _rmean((ret1 - r_m) * (bm_ret[:, None] - bm_m), 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_120d = np.clip(cov_rm / np.where(bm_v > 1e-8, bm_v, np.nan), -1.0, 3.5)
    resid = ret1 - np.nan_to_num(beta_120d, nan=1.0) * bm_ret[:, None]
    idio_vol_60d = _rstd(resid, 60)

    # 严格 PIT 的 ni_yoy（用已对齐公告日的 ni_ttm_raw 相对 252 交易日前变化）与研发占比 rd_rev
    ni_ttm = fin["ni_ttm_raw"]
    ni_yoy = np.full_like(ni_ttm, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        prev_ni = ni_ttm[:-252]
        ni_yoy[252:] = np.where(np.abs(prev_ni) > 1e6, (ni_ttm[252:] - prev_ni) / np.abs(prev_ni), np.nan)
    ni_yoy = np.clip(ni_yoy, -5.0, 10.0)

    # 补充 PIT rd_expense / revenue（如无则填 NaN，与既有 41 维完全对齐）
    rd_rev = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    with closing(duckdb.connect(config={"threads": 8})) as db:
        rdf = db.execute(
            """SELECT security_id, report_date, available_at, std_item, value::DOUBLE AS val
               FROM read_parquet(?)
               WHERE scope = '合并' AND value IS NOT NULL AND available_at IS NOT NULL
                 AND std_item IN ('rd_expense', 'revenue')
               QUALIFY row_number() OVER (
                   PARTITION BY security_id, report_date, std_item, available_at
                   ORDER BY CASE COALESCE(accounting_standard, 'CAS') WHEN 'CAS' THEN 0 ELSE 1 END,
                            CASE WHEN source = 'sina' THEN 0 ELSE 1 END,
                            version_seen_at DESC
               ) = 1""",
            [my._parquets("financials", "2014")],
        ).df()
    if not rdf.empty:
        rdf = rdf[rdf["security_id"].isin(ids)].copy()
        rdf["avail_day"] = pd.to_datetime(rdf["available_at"], utc=True).dt.tz_convert(BJ).dt.tz_localize(None).dt.normalize()
        rdf["report_date"] = pd.to_datetime(rdf["report_date"]).dt.normalize()
        rpiv = rdf.pivot_table(index=["security_id", "report_date", "avail_day"], columns="std_item", values="val", aggfunc="last").reset_index()
        if "rd_expense" in rpiv.columns and "revenue" in rpiv.columns:
            rpiv = rpiv.sort_values(["security_id", "avail_day", "report_date"]).drop_duplicates(["security_id", "avail_day"], keep="last")
            with np.errstate(divide="ignore", invalid="ignore"):
                rpiv["rd_rev"] = np.where((rpiv["revenue"] > 1e6) & (rpiv["rd_expense"] >= 0), rpiv["rd_expense"] / rpiv["revenue"], np.nan)
            dp = days.searchsorted(rpiv["avail_day"])
            ok_d = dp < n_days
            rpiv = rpiv.loc[ok_d]
            rr = dp[ok_d]
            cc = ids.get_indexer(rpiv["security_id"])
            tmp_rd = np.full((n_days, n_sec), np.nan, dtype=np.float64)
            tmp_rd[rr, cc] = rpiv["rd_rev"].to_numpy(dtype=np.float64)
            rd_rev = pd.DataFrame(tmp_rd).ffill().to_numpy(dtype=np.float64)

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

    mkt_vol_60d = pd.Series(bm_ret).rolling(60, min_periods=20).std().to_numpy() * math.sqrt(252.0)
    mkt_trend_120d = pd.Series(bm300).pct_change(120).to_numpy()
    cs_disp_20d = np.nanstd(ret_20d, axis=1)
    log_mktcap_mat = np.log(np.where(fin["mktcap"] > 1e7, fin["mktcap"], np.nan))

    feature_mats = {
        "roe": fin["roe"],
        "roa": fin["roa"],
        "gpa": fin["gpa"],
        "delta_roe": fin["delta_roe"],
        "ni_yoy": ni_yoy,
        "rd_rev": rd_rev,
        "ocf_ni": fin["ocf_ni"],
        "fcf_a": fin["fcf_a"],
        "accruals": fin["accruals"],
        "asset_growth": fin["asset_growth"],
        "leverage": fin["leverage"],
        "f_score": f_score,
        "ep": fin["ep"],
        "bp": fin["bp"],
        "fcf_yield": fin["fcf_yield"],
        "div_12m": panel["div_12m"],
        "div_3y": panel["div_3y"],
        "div_streak": panel["div_streak"].astype(np.float64),
        "log_mktcap": log_mktcap_mat,
        "ret_20d": ret_20d,
        "ret_60d": ret_60d,
        "ret_120d": ret_120d,
        "ret_240d_ex20": ret_240d_ex20,
        "vol_20d": vol_20d,
        "vol_60d": vol_60d,
        "vol_120d": vol_120d,
        "vol_ratio": vol_ratio,
        "down_vol_60d": down_vol_60d,
        "skew_60d": skew_60d,
        "max_ret_20d": max_ret_20d,
        "amihud_20d": amihud_20d,
        "turn_proxy_20d": turn_proxy_20d,
        "turn_ratio": turn_ratio,
        "price_pos_240d": price_pos_240d,
        "path_eff_60d": path_eff_60d,
        "beta_120d": beta_120d,
        "idio_vol_60d": idio_vol_60d,
    }
    cs_feat_names = list(feature_mats.keys())
    macro_feat_names = ["mkt_vol_60d", "mkt_trend_120d", "mkt_disp_20d", "log_age"]
    all_feat_names = cs_feat_names + macro_feat_names

    ym = days.to_period("M")
    rebal_indices: list[int] = []
    seen_ym = set()
    for i, p in enumerate(ym):
        if days[i] < my.AXIS_START:
            continue
        if p not in seen_ym:
            seen_ym.add(p)
            rebal_indices.append(i)
    rebal_arr = np.array(rebal_indices, dtype=np.int32)

    X_list, y20_rk_list, y60_rk_list, y20_raw_list, y60_raw_list = [], [], [], [], []
    day_idx_list, sec_idx_list, end20_list, end60_list = [], [], [], []
    # CSR 风格拼接月度稀疏图，便于单文件 npz 传递给 PyTorch 训练进程
    edge_src_list, edge_dst_list, edge_attr_list, edge_corr_mask_list = [], [], [], []
    node_offsets = [0]
    edge_offsets = [0]
    rebal_kept: list[int] = []

    for t in rebal_arr.tolist():
        pool = (
            eligible[t]
            & (age[t] >= 180)
            & np.isfinite(amt_20d[t])
            & (amt_20d[t] >= 20_000_000)
            & np.isfinite(adj_c[t])
            & (adj_c[t] > 0)
        )
        s_idx = np.where(pool)[0].astype(np.int32)
        m = len(s_idx)
        if m < 100:
            continue

        X_t = np.zeros((m, len(all_feat_names)), dtype=np.float32)
        for k, fn in enumerate(cs_feat_names):
            X_t[:, k] = _cs_rank_sym(feature_mats[fn][t, s_idx])
        X_t[:, len(cs_feat_names) + 0] = np.float32(np.nan_to_num(mkt_vol_60d[t], nan=0.20))
        X_t[:, len(cs_feat_names) + 1] = np.float32(np.nan_to_num(mkt_trend_120d[t], nan=0.0))
        X_t[:, len(cs_feat_names) + 2] = np.float32(np.nan_to_num(cs_disp_20d[t], nan=0.10))
        X_t[:, len(cs_feat_names) + 3] = _cs_rank_sym(np.log(np.maximum(age[t, s_idx], 1.0)))

        def _fwd_open(h_days: int) -> tuple[np.ndarray, int]:
            t_b = min(t + 1, n_days - 1)
            t_s = t + 1 + h_days
            if t_s >= n_days:
                return np.full(m, np.nan, dtype=np.float32), n_days + 999
            pb = adj_o[t_b, s_idx]
            ps = adj_o[t_s, s_idx].copy()
            miss = ~np.isfinite(ps)
            if np.any(miss):
                sub_c = adj_c[t_b : t_s + 1, s_idx[miss]]
                ps[miss] = pd.DataFrame(sub_c).ffill().iloc[-1].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where((pb > 0) & (ps > 0), ps / pb - 1.0, np.nan)
            return np.clip(r, -0.85, 3.0).astype(np.float32), t_s

        y20, e20 = _fwd_open(20)
        y60, e60 = _fwd_open(60)
        v_floor = np.maximum(np.nan_to_num(vol_60d[t, s_idx], nan=0.025), 0.012)
        y20_rk = _cs_rank_sym((y20 - np.nanmedian(y20)) / v_floor) if np.any(np.isfinite(y20)) else np.full(m, np.nan, dtype=np.float32)
        y60_rk = _cs_rank_sym((y60 - np.nanmedian(y60)) / v_floor) if np.any(np.isfinite(y60)) else np.full(m, np.nan, dtype=np.float32)
        y20_rk = np.where(np.isfinite(y20), y20_rk, np.nan).astype(np.float32)
        y60_rk = np.where(np.isfinite(y60), y60_rk, np.nan).astype(np.float32)

        g_t = build_dynamic_sparse_graph_at_t(
            ret1=ret1,
            bm_ret=bm_ret,
            log_mktcap_t=log_mktcap_mat[t, s_idx],
            sw_ind_sub=industries[s_idx],
            sub_board_sub=sub_boards[s_idx],
            codes_sub=codes[s_idx],
            chain_pairs=chain_data["chain_pairs"],
            t=t,
            sec_idx=s_idx,
            top_k_corr=15,
            corr_thresh=0.15,
            top_k_sw_leaders=5,
            top_k_sub_peers=4,
            lookback=252,
        )

        X_list.append(X_t)
        y20_raw_list.append(y20)
        y60_raw_list.append(y60)
        y20_rk_list.append(y20_rk)
        y60_rk_list.append(y60_rk)
        day_idx_list.append(np.full(m, t, dtype=np.int32))
        sec_idx_list.append(s_idx)
        end20_list.append(np.full(m, e20, dtype=np.int32))
        end60_list.append(np.full(m, e60, dtype=np.int32))

        edge_src_list.append(g_t["src"])
        edge_dst_list.append(g_t["dst"])
        edge_attr_list.append(g_t["e_attr"])
        edge_corr_mask_list.append(g_t["is_corr_edge"])
        node_offsets.append(node_offsets[-1] + m)
        edge_offsets.append(edge_offsets[-1] + g_t["n_total_edges"])
        rebal_kept.append(t)

    days_str = np.array([str(d.date()) for d in days])
    return {
        "X": np.concatenate(X_list, axis=0),
        "y20_raw": np.concatenate(y20_raw_list, axis=0),
        "y60_raw": np.concatenate(y60_raw_list, axis=0),
        "y20_rank": np.concatenate(y20_rk_list, axis=0),
        "y60_rank": np.concatenate(y60_rk_list, axis=0),
        "day_idx": np.concatenate(day_idx_list, axis=0),
        "sec_idx": np.concatenate(sec_idx_list, axis=0),
        "end20": np.concatenate(end20_list, axis=0),
        "end60": np.concatenate(end60_list, axis=0),
        "rebal_indices": np.array(rebal_kept, dtype=np.int32),
        "node_offsets": np.array(node_offsets, dtype=np.int32),
        "edge_offsets": np.array(edge_offsets, dtype=np.int32),
        "edge_src": np.concatenate(edge_src_list, axis=0),
        "edge_dst": np.concatenate(edge_dst_list, axis=0),
        "edge_attr": np.concatenate(edge_attr_list, axis=0),
        "edge_is_corr": np.concatenate(edge_corr_mask_list, axis=0),
        "days_str": days_str,
        "feature_names": np.array(all_feat_names),
    }


# ===========================================================================
# 6. B2-2 PyTorch 轻量化 GNN 与同结构去图 MLP 训练引擎（严格显存礼让）
# ===========================================================================

def select_torch_device() -> tuple[Any, dict[str, Any]]:
    """显卡礼让铁律：强制检查 torch.cuda.mem_get_info()，空闲显存 < 5 GB 一律切 CPU 多核。"""
    import torch

    cpu_cores = os.cpu_count() or 8
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_cores": int(cpu_cores),
        "gpu_free_gb": None,
        "gpu_total_gb": None,
        "selected_device": "cpu",
        "reason": "cuda_unavailable",
    }
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / (1024 ** 3)
        total_gb = total_b / (1024 ** 3)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_free_gb"] = round(free_gb, 3)
        info["gpu_total_gb"] = round(total_gb, 3)
        if free_gb >= GPU_MIN_FREE_GB:
            info["selected_device"] = "cuda"
            info["reason"] = f"gpu_free_{free_gb:.2f}GB_ge_{GPU_MIN_FREE_GB:.1f}GB"
            return torch.device("cuda"), info
        info["reason"] = f"gpu_free_{free_gb:.2f}GB_lt_{GPU_MIN_FREE_GB:.1f}GB_fallback_cpu"

    n_thr = min(12, max(4, cpu_cores))
    torch.set_num_threads(n_thr)
    info["cpu_threads_used"] = int(n_thr)
    return torch.device("cpu"), info


def _build_torch_models():
    """延迟定义 PyTorch 模型（定长 K 邻接全向量化 + 同底座 Zero-Init 残差图分支，彻底消除过平滑与原子争用）。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResMLPBackbone(nn.Module):
        """共享节点底座：MacroGate + InputProj + 2 层残差块（MLP 与所有 GNN 100% 同底座公平对照）。"""

        def __init__(self, n_feat: int = 41, n_cs: int = 37, d: int = 64, drop: float = 0.35):
            super().__init__()
            self.n_cs = n_cs
            self.macro_gate = nn.Sequential(nn.Linear(n_feat - n_cs, 24), nn.SiLU(), nn.Linear(24, n_cs))
            self.in_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.SiLU())
            self.block1 = nn.Sequential(
                nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d)
            )
            self.block2 = nn.Sequential(
                nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate = 2.0 * torch.sigmoid(self.macro_gate(x[:, self.n_cs :]))
            h = self.in_proj(torch.cat([x[:, : self.n_cs] * gate, x[:, self.n_cs :]], dim=-1))
            h = F.silu(h + self.block1(h))
            h = F.silu(h + self.block2(h))
            return h

    class BaselineResMLP(nn.Module):
        """同结构去图基线 Residual-MLP（参数量 21,078，无任何图邻域消息传递）。"""

        def __init__(self, n_feat: int = 41, n_cs: int = 37, d: int = 64, drop: float = 0.35):
            super().__init__()
            self.backbone = ResMLPBackbone(n_feat, n_cs, d=d, drop=drop)
            self.head = nn.Linear(d, 1)

        def forward(self, x: torch.Tensor, nbr_idx=None, nbr_w=None, nbr_eattr=None, nbr_mask=None) -> torch.Tensor:
            return self.head(self.backbone(x)).squeeze(-1)

    class ResidualGraphSAGENet(nn.Module):
        """同底座 + Zero-Init 残差门控 GraphSAGE：定长 K 邻域向量化龙头加权聚合 + (h - m) 滞涨差分。"""

        def __init__(self, n_feat: int = 41, n_cs: int = 37, d: int = 64, d_g: int = 32, drop: float = 0.35):
            super().__init__()
            self.backbone = ResMLPBackbone(n_feat, n_cs, d=d, drop=drop)
            self.proj_in = nn.Linear(d, d_g)
            self.msg_mlp = nn.Sequential(
                nn.Linear(d_g * 2, d_g),
                nn.LayerNorm(d_g),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(d_g, d),
                nn.LayerNorm(d),
            )
            # 零初始化残差系数：保证训练起点与 BaselineResMLP 严格等价，只学习正交跨公司增量
            self.res_scale = nn.Parameter(torch.zeros(d))
            self.head = nn.Linear(d, 1)

        def forward(
            self,
            x: torch.Tensor,
            nbr_idx: torch.Tensor,
            nbr_w: torch.Tensor,
            nbr_eattr: torch.Tensor,
            nbr_mask: torch.Tensor,
        ) -> torch.Tensor:
            h = self.backbone(x)                  # (N, d)
            z = self.proj_in(h)                   # (N, d_g)
            z_nbr = z[nbr_idx]                    # (N, K, d_g)
            agg = torch.einsum("nk,nkd->nd", nbr_w, z_nbr)
            has_n = nbr_mask.any(dim=1, keepdim=True).to(h.dtype)
            diff = (z - agg) * has_n
            delta = self.msg_mlp(torch.cat([agg, diff], dim=-1)) * has_n
            h_out = h + self.res_scale * delta
            return self.head(h_out).squeeze(-1)

    class ResidualGATNet(nn.Module):
        """同底座 + Zero-Init 多头边特征 Residual-GAT：全密集 (N, K) Warp Softmax，零原子争用。"""

        def __init__(self, n_feat: int = 41, n_cs: int = 37, d: int = 64, d_g: int = 32, n_heads: int = 2, e_dim: int = 5, drop: float = 0.35):
            super().__init__()
            assert d_g % n_heads == 0
            self.d_g = d_g
            self.n_heads = n_heads
            self.dk = d_g // n_heads
            self.backbone = ResMLPBackbone(n_feat, n_cs, d=d, drop=drop)
            self.q_lin = nn.Linear(d, d_g, bias=False)
            self.k_lin = nn.Linear(d, d_g, bias=False)
            self.v_lin = nn.Linear(d, d_g, bias=False)
            self.e_lin = nn.Linear(e_dim, n_heads)
            self.out_mlp = nn.Sequential(
                nn.Linear(d_g * 2, d_g),
                nn.LayerNorm(d_g),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(d_g, d),
                nn.LayerNorm(d),
            )
            self.res_scale = nn.Parameter(torch.zeros(d))
            self.drop = nn.Dropout(drop)
            self.head = nn.Linear(d, 1)

        def forward(
            self,
            x: torch.Tensor,
            nbr_idx: torch.Tensor,
            nbr_w: torch.Tensor,
            nbr_eattr: torch.Tensor,
            nbr_mask: torch.Tensor,
        ) -> torch.Tensor:
            h = self.backbone(x)                                 # (N, d)
            n = h.shape[0]
            q = self.q_lin(h).view(n, self.n_heads, self.dk)     # (N, H, dk)
            k = self.k_lin(h).view(n, self.n_heads, self.dk)     # (N, H, dk)
            v = self.v_lin(h).view(n, self.n_heads, self.dk)     # (N, H, dk)

            k_nbr = k[nbr_idx]                                   # (N, K, H, dk)
            v_nbr = v[nbr_idx]                                   # (N, K, H, dk)
            # 缩放点积注意力 + 5 维关系边偏置 [corr, same_sw, same_sub, chain_w, cap_diff]
            dots = (q.unsqueeze(1) * k_nbr).sum(dim=-1) / math.sqrt(self.dk)  # (N, K, H)
            e_bias = self.e_lin(nbr_eattr)                       # (N, K, H)
            logits = dots + e_bias
            logits = logits.masked_fill(~nbr_mask.unsqueeze(-1), -1e4)
            alpha = torch.softmax(logits, dim=1)                 # (N, K, H)
            alpha = self.drop(alpha) * nbr_mask.unsqueeze(-1).to(h.dtype)

            agg = (v_nbr * alpha.unsqueeze(-1)).sum(dim=1).reshape(n, self.d_g)
            self_v = v.reshape(n, self.d_g)
            has_n = nbr_mask.any(dim=1, keepdim=True).to(h.dtype)
            diff = (self_v - agg) * has_n
            delta = self.out_mlp(torch.cat([agg, diff], dim=-1)) * has_n
            h_out = h + self.res_scale * delta
            return self.head(h_out).squeeze(-1)

    def cs_ic_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask_f: torch.Tensor, top_weight: float = 0.25) -> torch.Tensor:
        cnt = valid_mask_f.sum().clamp(min=1.0)
        p_mean = (pred * valid_mask_f).sum() / cnt
        y_mean = (target * valid_mask_f).sum() / cnt
        p = (pred - p_mean) * valid_mask_f
        y = (target - y_mean) * valid_mask_f
        p2 = (p * p).sum()
        y2 = (y * y).sum()
        corr = (p * y).sum() / torch.sqrt(p2 * y2 + 1e-8)
        p_std = torch.sqrt(p2 / cnt + 1e-8)
        y_std = torch.sqrt(y2 / cnt + 1e-8)
        ext_w = (1.0 + 1.5 * (y.abs() > 0.6).to(pred.dtype)) * valid_mask_f
        aux = (ext_w * (p / p_std - y / y_std) ** 2).sum() / cnt
        return -corr + top_weight * aux

    return BaselineResMLP, ResidualGraphSAGENet, ResidualGATNet, cs_ic_loss


def _pack_fixed_k_neighbors(
    n_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    e_attr: np.ndarray,
    K: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将稀疏边表向量化规整为定长 (n_nodes, K) 邻居矩阵，彻底消除原子争用并支持多月批处理。"""
    nbr_idx = np.zeros((n_nodes, K), dtype=np.int32)
    nbr_w = np.zeros((n_nodes, K), dtype=np.float32)
    nbr_eattr = np.zeros((n_nodes, K, e_attr.shape[1]), dtype=np.float32)
    nbr_mask = np.zeros((n_nodes, K), dtype=bool)
    if len(dst) == 0:
        return nbr_idx, nbr_w, nbr_eattr, nbr_mask

    # 边优先级分数：残差相关度 + 产业链权重 + 大市值龙头加成（保留最具传导价值的 Top-K 边）
    sig_cap = 1.0 / (1.0 + np.exp(-(1.5 * e_attr[:, 4] + 0.3)))
    score = (np.clip(e_attr[:, 0], 0.05, 1.0) + 0.35 * e_attr[:, 3] + 0.10 * e_attr[:, 2] + 0.05 * e_attr[:, 1]) * sig_cap
    # 按 (dst 升序, score 降序) 一次性排序，取每个节点前 K 条边
    order = np.lexsort((-score, dst))
    dst_s = dst[order]
    src_s = src[order]
    att_s = e_attr[order]
    sc_s = score[order]

    # 计算每条边在其目标节点内的槽位 0, 1, 2, ...
    change = np.empty(len(dst_s), dtype=bool)
    change[0] = True
    change[1:] = dst_s[1:] != dst_s[:-1]
    starts = np.where(change)[0]
    counts = np.diff(np.append(starts, len(dst_s)))
    slot = np.arange(len(dst_s), dtype=np.int32) - np.repeat(starts, counts)

    keep = slot < K
    d_k = dst_s[keep]
    s_k = slot[keep]
    nbr_idx[d_k, s_k] = src_s[keep]
    nbr_eattr[d_k, s_k] = att_s[keep]
    nbr_mask[d_k, s_k] = True
    nbr_w[d_k, s_k] = sc_s[keep].astype(np.float32)
    w_sum = nbr_w.sum(axis=1, keepdims=True)
    nbr_w = np.where(w_sum > 1e-8, nbr_w / np.maximum(w_sum, 1e-8), 0.0).astype(np.float32)
    return nbr_idx, nbr_w, nbr_eattr, nbr_mask


def train_gnn_benchmark_from_npz(in_npz: Path, out_npz: Path) -> None:
    """独立 PyTorch 训练进程入口（定长 K=16 邻接批处理 + 半年度 Purged Expanding-Window + 严格显存礼让）。"""
    import torch

    t0 = time.time()
    device, dev_info = select_torch_device()
    use_amp = dev_info["selected_device"] == "cuda"
    print(f"[GNN-Train] PyTorch={dev_info['torch_version']} | Device={dev_info['selected_device']} | GPU_free={dev_info['gpu_free_gb']}GB | reason={dev_info['reason']}", flush=True)

    ds = np.load(in_npz, allow_pickle=True)
    X_all = np.nan_to_num(ds["X"], nan=0.0).astype(np.float32)
    y60_all = ds["y60_rank"].astype(np.float32)
    y20_all = ds["y20_rank"].astype(np.float32)
    end60_all = ds["end60"]
    end20_all = ds["end20"]
    rebal_indices = ds["rebal_indices"]
    node_offsets = ds["node_offsets"]
    edge_offsets = ds["edge_offsets"]
    edge_src_all = ds["edge_src"]
    edge_dst_all = ds["edge_dst"]
    edge_attr_all = ds["edge_attr"].astype(np.float32)
    edge_is_corr_all = ds["edge_is_corr"].astype(bool)
    days_str = ds["days_str"]

    n_all = len(X_all)
    n_months = len(rebal_indices)
    start_pos = int(np.searchsorted(days_str[rebal_indices], "2018-01-01"))
    K_NBR = 16
    print(f"[GNN-Train] 样本={n_all:,}, 月数={n_months}, OOS起点={days_str[rebal_indices[start_pos]]} (pos={start_pos})", flush=True)

    # 一次性将 137 个月度图规整为定长 K=16 全局连续邻接张量（按月不连通，支持整块多月合并 forward！）
    t_pk = time.time()
    nbr_idx_full = np.zeros((n_all, K_NBR), dtype=np.int32)
    nbr_w_full = np.zeros((n_all, K_NBR), dtype=np.float32)
    nbr_att_full = np.zeros((n_all, K_NBR, 5), dtype=np.float32)
    nbr_msk_full = np.zeros((n_all, K_NBR), dtype=bool)

    nbr_idx_pit = np.zeros((n_all, K_NBR), dtype=np.int32)
    nbr_w_pit = np.zeros((n_all, K_NBR), dtype=np.float32)
    nbr_att_pit = np.zeros((n_all, K_NBR, 5), dtype=np.float32)
    nbr_msk_pit = np.zeros((n_all, K_NBR), dtype=bool)

    month_meta = []
    for k in range(n_months):
        n0, n1 = int(node_offsets[k]), int(node_offsets[k + 1])
        e0, e1 = int(edge_offsets[k]), int(edge_offsets[k + 1])
        m = n1 - n0
        e_src = edge_src_all[e0:e1]
        e_dst = edge_dst_all[e0:e1]
        e_att = edge_attr_all[e0:e1]
        is_c = edge_is_corr_all[e0:e1]

        ni_f, nw_f, na_f, nm_f = _pack_fixed_k_neighbors(m, e_src, e_dst, e_att, K=K_NBR)
        nbr_idx_full[n0:n1] = ni_f + n0
        nbr_w_full[n0:n1] = nw_f
        nbr_att_full[n0:n1] = na_f
        nbr_msk_full[n0:n1] = nm_f

        e_att_p = e_att[is_c].copy()
        e_att_p[:, 1:4] = 0.0
        ni_p, nw_p, na_p, nm_p = _pack_fixed_k_neighbors(m, e_src[is_c], e_dst[is_c], e_att_p, K=K_NBR)
        nbr_idx_pit[n0:n1] = ni_p + n0
        nbr_w_pit[n0:n1] = nw_p
        nbr_att_pit[n0:n1] = na_p
        nbr_msk_pit[n0:n1] = nm_p

        y60_k = y60_all[n0:n1]
        y20_k = y20_all[n0:n1]
        month_meta.append({
            "t": int(rebal_indices[k]),
            "n0": n0,
            "n1": n1,
            "e60_max": int(end60_all[n0:n1].max()),
            "e20_max": int(end20_all[n0:n1].max()),
            "n_valid60": int(np.isfinite(y60_k).sum()),
            "n_valid20": int(np.isfinite(y20_k).sum()),
        })

    # 一次性常驻 GPU（全部张量总计仅 ~350 MB，零逐月搬运）
    X_dev = torch.from_numpy(X_all).to(device)
    y60_dev = torch.from_numpy(np.nan_to_num(y60_all, nan=0.0)).to(device)
    m60_dev = torch.from_numpy(np.isfinite(y60_all).astype(np.float32)).to(device)
    y20_dev = torch.from_numpy(np.nan_to_num(y20_all, nan=0.0)).to(device)
    m20_dev = torch.from_numpy(np.isfinite(y20_all).astype(np.float32)).to(device)

    graphs_dev = {
        "full": (
            torch.from_numpy(nbr_idx_full).to(device, dtype=torch.long),
            torch.from_numpy(nbr_w_full).to(device),
            torch.from_numpy(nbr_att_full).to(device),
            torch.from_numpy(nbr_msk_full).to(device),
        ),
        "pit": (
            torch.from_numpy(nbr_idx_pit).to(device, dtype=torch.long),
            torch.from_numpy(nbr_w_pit).to(device),
            torch.from_numpy(nbr_att_pit).to(device),
            torch.from_numpy(nbr_msk_pit).to(device),
        ),
    }
    print(f"[GNN-Train] 定长 K={K_NBR} 邻接打包并常驻 {dev_info['selected_device']} 完成 ({time.time() - t_pk:.1f}s)", flush=True)

    BaselineResMLP, ResidualGraphSAGENet, ResidualGATNet, cs_ic_loss = _build_torch_models()

    # 1. 岭回归基线（解析闭式解，严格 Purged Expanding-Window + 36 月半衰期权重）
    def run_ridge(horizon: str) -> np.ndarray:
        preds = np.full(n_all, np.nan, dtype=np.float64)
        y_src = y60_all if horizon == "60d" else y20_all
        end_src = end60_all if horizon == "60d" else end20_all
        n_f = X_all.shape[1]
        alpha_reg = 500.0
        for r_pos in range(start_pos, n_months):
            t = int(rebal_indices[r_pos])
            XtX = np.eye(n_f, dtype=np.float64) * alpha_reg
            Xty = np.zeros(n_f, dtype=np.float64)
            for k in range(r_pos):
                md = month_meta[k]
                n0, n1 = md["n0"], md["n1"]
                if end_src[n0] > t:
                    continue
                yk = y_src[n0:n1]
                ok = np.isfinite(yk) & (end_src[n0:n1] <= t)
                if int(ok.sum()) < 100:
                    continue
                wt = math.exp(-math.log(2.0) * max(t - md["t"], 0) / 730.0)
                Xk = X_all[n0:n1][ok].astype(np.float64)
                y_ok = yk[ok].astype(np.float64)
                XtX += wt * (Xk.T @ Xk) / len(y_ok)
                Xty += wt * (Xk.T @ y_ok) / len(y_ok)
            w = np.linalg.solve(XtX, Xty)
            te = month_meta[r_pos]
            p = X_all[te["n0"] : te["n1"]].astype(np.float64) @ w
            p = (p - p.mean()) / (p.std() + 1e-8)
            preds[te["n0"] : te["n1"]] = p
        return preds

    def run_torch_model(
        model_factory,
        graph_mode: str,
        horizon: str,
        retrain_every: int = 6,
        n_seeds: int = 3,
        epochs: int = 20,
        chunk_months: int = 12,
        lr: float = 2.5e-3,
        wd: float = 2e-2,
    ) -> tuple[np.ndarray, int]:
        preds = np.full(n_all, np.nan, dtype=np.float64)
        n_params = 0
        models_ens = None
        y_dev = y60_dev if horizon == "60d" else y20_dev
        m_dev = m60_dev if horizon == "60d" else m20_dev
        e_key = "e60_max" if horizon == "60d" else "e20_max"
        v_key = "n_valid60" if horizon == "60d" else "n_valid20"

        if graph_mode != "none":
            ni_all, nw_all, na_all, nm_all = graphs_dev[graph_mode]
        else:
            ni_all = nw_all = na_all = nm_all = None

        def _forward_slice(model, s0: int, s1: int) -> torch.Tensor:
            if graph_mode == "none":
                return model(X_dev[s0:s1])
            # 切片内的邻居下标原本为全局坐标 [s0, s1)，减去 s0 即为局部坐标，零越界且零拷贝！
            return model(X_dev[s0:s1], ni_all[s0:s1] - s0, nw_all[s0:s1], na_all[s0:s1], nm_all[s0:s1])

        for r_pos in range(start_pos, n_months):
            t = int(rebal_indices[r_pos])
            if (r_pos - start_pos) % retrain_every == 0 or models_ens is None:
                # 连续有效训练月列表（天然按时间连续，可直接按连续块一次性 forward！）
                tr_ks = [k for k in range(r_pos) if month_meta[k][e_key] <= t and month_meta[k][v_key] >= 200]
                tr_w = np.array([math.exp(-math.log(2.0) * max(t - month_meta[k]["t"], 0) / 730.0) for k in tr_ks], dtype=np.float64)
                tr_w /= tr_w.mean()

                # 把连续训练月划分为若干连续超级块（每块最多 chunk_months 个月）
                chunks = []
                i_c = 0
                while i_c < len(tr_ks):
                    k_start = tr_ks[i_c]
                    j_c = i_c + 1
                    while j_c < len(tr_ks) and (j_c - i_c) < chunk_months and tr_ks[j_c] == tr_ks[j_c - 1] + 1:
                        j_c += 1
                    sub_ks = tr_ks[i_c:j_c]
                    s0 = month_meta[sub_ks[0]]["n0"]
                    s1 = month_meta[sub_ks[-1]]["n1"]
                    sub_slices = [(month_meta[kk]["n0"] - s0, month_meta[kk]["n1"] - s0, float(tr_w[i_c + idx])) for idx, kk in enumerate(sub_ks)]
                    chunks.append((s0, s1, sub_slices))
                    i_c = j_c

                models_ens = []
                for seed_i in range(n_seeds):
                    torch.manual_seed(3000 + r_pos * 19 + seed_i)
                    model = model_factory().to(device)
                    if n_params == 0:
                        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                    model.train()
                    rng = np.random.default_rng(4000 + r_pos * 29 + seed_i)
                    n_ch = len(chunks)
                    for _ep in range(epochs):
                        perm = rng.permutation(n_ch)
                        for ci in perm:
                            s0, s1, sub_slices = chunks[int(ci)]
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                out_blk = _forward_slice(model, s0, s1).float()
                                loss_sum = 0.0
                                for a0, a1, wt in sub_slices:
                                    loss_sum = loss_sum + wt * cs_ic_loss(out_blk[a0:a1], y_dev[s0 + a0 : s0 + a1], m_dev[s0 + a0 : s0 + a1])
                                loss = loss_sum / len(sub_slices)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                        sched.step()
                    model.eval()
                    models_ens.append(model)

            te = month_meta[r_pos]
            s0, s1 = te["n0"], te["n1"]
            with torch.no_grad():
                f_preds = []
                for m_obj in models_ens:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        p = _forward_slice(m_obj, s0, s1).float().detach().cpu().numpy().astype(np.float64)
                    p = (p - p.mean()) / (p.std() + 1e-8)
                    f_preds.append(p)
                preds[s0:s1] = np.mean(f_preds, axis=0)
        return preds, n_params

    out_arrays: dict[str, np.ndarray] = {}
    meta_models: dict[str, Any] = {}

    specs = [
        ("baseline_mlp", "同结构去图基线 Residual-MLP", lambda: BaselineResMLP(41, 37, d=64, drop=0.35), "none"),
        ("gnn_graphsage_pit", "同底座 Zero-Init GraphSAGE（100% PIT 动态残差相关图）", lambda: ResidualGraphSAGENet(41, 37, d=64, d_g=32, drop=0.35), "pit"),
        ("gnn_resgat_pit", "同底座 Zero-Init Residual-GAT（100% PIT 动态残差相关图）", lambda: ResidualGATNet(41, 37, d=64, d_g=32, n_heads=2, e_dim=5, drop=0.35), "pit"),
        ("gnn_resgat_fused", "同底座 Zero-Init 多关系 Residual-GAT（动态相关+行业+产业链融合图）", lambda: ResidualGATNet(41, 37, d=64, d_g=32, n_heads=2, e_dim=5, drop=0.35), "full"),
    ]

    # 严格年度 Purged Expanding-Window（每 12 个月 1 折，2018–2026 共 9 折）+ 2 种子集成
    # chunk_m=6 控制显存峰值 < 2 GB，杜绝 WDDM 换页且不挤占 RTX 3090
    retrain_step = 12
    n_epochs = 15
    n_seeds = 2
    chunk_m = 6

    for horizon in ("60d", "20d"):
        y_eval = y60_all if horizon == "60d" else y20_all
        ts_r = time.time()
        pr_ridge = run_ridge(horizon)
        k_r = f"pred_{horizon}_baseline_ridge"
        out_arrays[k_r] = pr_ridge
        ics_r = []
        for r_pos in range(start_pos, n_months):
            n0, n1 = int(node_offsets[r_pos]), int(node_offsets[r_pos + 1])
            c = _spearman_1d(pr_ridge[n0:n1], y_eval[n0:n1])
            if math.isfinite(c):
                ics_r.append(c)
        meta_models[k_r] = {
            "model_key": "baseline_ridge",
            "horizon": horizon,
            "label": "线性岭回归基线（无图）",
            "params": int(X_all.shape[1]),
            "mean_ic": _clean_float(float(np.mean(ics_r)), 4),
            "elapsed_sec": round(time.time() - ts_r, 1),
        }
        print(f"  [{horizon}] baseline_ridge          | IC={np.mean(ics_r):+.4f} | {time.time() - ts_r:.1f}s", flush=True)

        # 60d 跑全套 4 个神经模型（含静态行业+细分+产业链融合消融），20d 跑核心 3 个神经模型
        h_specs = specs if horizon == "60d" else [sp for sp in specs if sp[0] != "gnn_resgat_fused"]
        for mkey, label, factory, gmode in h_specs:
            ts = time.time()
            pr, n_params = run_torch_model(
                factory, graph_mode=gmode, horizon=horizon,
                retrain_every=retrain_step, n_seeds=n_seeds, epochs=n_epochs, chunk_months=chunk_m,
            )
            arr_k = f"pred_{horizon}_{mkey}"
            out_arrays[arr_k] = pr
            ics = []
            for r_pos in range(start_pos, n_months):
                n0, n1 = int(node_offsets[r_pos]), int(node_offsets[r_pos + 1])
                c = _spearman_1d(pr[n0:n1], y_eval[n0:n1])
                if math.isfinite(c):
                    ics.append(c)
            ic_arr = np.array(ics)
            icir = float(ic_arr.mean() / (ic_arr.std(ddof=1) + 1e-8) * math.sqrt(12.0))
            meta_models[arr_k] = {
                "model_key": mkey,
                "horizon": horizon,
                "label": label,
                "graph_mode": gmode,
                "params": int(n_params),
                "retrain_every_months": int(retrain_step),
                "epochs": int(n_epochs),
                "n_seeds": int(n_seeds),
                "mean_ic": _clean_float(float(ic_arr.mean()), 4),
                "icir": _clean_float(icir, 3),
                "pos_ic_rate": _clean_float(float((ic_arr > 0).mean()), 4),
                "elapsed_sec": round(time.time() - ts, 1),
            }
            print(f"  [{horizon}] {mkey:22s} | params={n_params:,} | IC={ic_arr.mean():+.4f} (IR={icir:+.2f}) | {time.time() - ts:.1f}s", flush=True)

    meta_payload = {
        "device_info": dev_info,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "models": meta_models,
    }
    np.savez_compressed(out_npz, **out_arrays, meta_json=np.array(json.dumps(meta_payload, ensure_ascii=False)))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[GNN-Train] 全部完成，耗时 {time.time() - t0:.1f}s -> {out_npz}", flush=True)


# ===========================================================================
# 7. B2-2 样本外预测评估（配对 ΔIC 检验 + Top 30 真实撮合回测 + 五项组合混配）
# ===========================================================================

def evaluate_gnn_predictions(
    panel: dict,
    gnn_ds: dict[str, Any],
    preds_npz_path: Path,
    five_core_nav=None,
) -> dict[str, Any]:
    """同口径评估 5 个模型在 60D & 20D 上的纯增量 IC、配对 t 检验、Top 30 实盘净收益与五项组合混配。"""
    import pandas as pd
    from invest.modules.backtest import multi_year as my

    with np.load(preds_npz_path, allow_pickle=True) as _pr_raw:
        pr_ds = {k: _pr_raw[k] for k in _pr_raw.files}
    meta = json.loads(str(pr_ds["meta_json"]))

    days: pd.DatetimeIndex = panel["days"]
    n_days, n_sec = panel["adj_close"].shape
    industries = panel["industries"]
    bm300 = panel["benchmarks"]["000300"].to_numpy(dtype=np.float64)

    rebal_indices = gnn_ds["rebal_indices"]
    node_offsets = gnn_ds["node_offsets"]
    sec_idx_all = gnn_ds["sec_idx"]
    days_str = gnn_ds["days_str"]
    start_pos = int(np.searchsorted(days_str[rebal_indices], "2018-01-01"))
    oos_start_idx = int(rebal_indices[start_pos])
    eval_days = days[oos_start_idx:]
    bench_nav = pd.Series(bm300 / bm300[oos_start_idx], index=days)
    years = sorted({int(d.year) for d in eval_days})

    model_order = [
        "baseline_ridge",
        "baseline_mlp",
        "gnn_graphsage_pit",
        "gnn_resgat_pit",
        "gnn_resgat_fused",
    ]

    eval_by_horizon: dict[str, Any] = {}
    for horizon in ("60d", "20d"):
        y_rank = gnn_ds["y60_rank"] if horizon == "60d" else gnn_ds["y20_rank"]
        y_raw = gnn_ds["y60_raw"] if horizon == "60d" else gnn_ds["y20_raw"]

        monthly_ics: dict[str, dict[str, float]] = {}
        navs_1x: dict[str, pd.Series] = {}
        results_h: dict[str, Any] = {}

        active_models = [mk for mk in model_order if f"pred_{horizon}_{mk}" in pr_ds]
        for mkey in active_models:
            arr_k = f"pred_{horizon}_{mkey}"
            pr = pr_ds[arr_k]
            m_info = meta["models"][arr_k]

            ic_by_month: dict[str, float] = {}
            ic_by_year: dict[str, list[float]] = {}
            ic_raw_list: list[float] = []
            score_rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            for r_pos in range(start_pos, len(rebal_indices)):
                t = int(rebal_indices[r_pos])
                n0, n1 = int(node_offsets[r_pos]), int(node_offsets[r_pos + 1])
                p_k = pr[n0:n1]
                s_k = sec_idx_all[n0:n1]
                score_rows[t] = (s_k, p_k)

                d_str = str(days_str[t])
                ic_rk = _spearman_1d(p_k, y_rank[n0:n1])
                ic_rw = _spearman_1d(p_k, y_raw[n0:n1])
                if math.isfinite(ic_rk):
                    ic_by_month[d_str] = ic_rk
                    ic_by_year.setdefault(d_str[:4], []).append(ic_rk)
                if math.isfinite(ic_rw):
                    ic_raw_list.append(ic_rw)

            monthly_ics[mkey] = ic_by_month
            ic_vals = np.array(list(ic_by_month.values()), dtype=np.float64)
            ic_raw_arr = np.array(ic_raw_list, dtype=np.float64)
            ic_std = float(ic_vals.std(ddof=1)) if len(ic_vals) > 1 else 0.0
            ic_t = float(ic_vals.mean() / (ic_std / math.sqrt(len(ic_vals)) + 1e-12)) if len(ic_vals) > 1 else None

            # Top 30 缓冲调仓真实撮合回测（1× & 2× 费率）
            buf_m = 2.0 if horizon == "60d" else 1.5
            w_mat = _build_top_k_weights(score_rows, n_days, n_sec, industries, top_k=30, buffer_mult=buf_m, sector_cap=6)
            n1, trn = _backtest_weights_with_turnover(panel, w_mat, buy_cost=0.0012, sell_cost=0.0023, delay=1, eval_start_idx=oos_start_idx)
            n2, _ = _backtest_weights_with_turnover(panel, w_mat, buy_cost=0.0024, sell_cost=0.0046, delay=1, eval_start_idx=oos_start_idx)
            navs_1x[mkey] = n1

            # 相对同结构去图 MLP 的净增量 ΔIC（配对月度 t 检验）与 ΔSharpe
            results_h[mkey] = {
                "label": m_info["label"],
                "params": m_info["params"],
                "ic_metrics": {
                    "n_months": int(len(ic_vals)),
                    "mean_rank_ic_risk_adj": _clean_float(float(ic_vals.mean()), 4),
                    "mean_rank_ic_raw_ret": _clean_float(float(ic_raw_arr.mean()) if len(ic_raw_arr) else None, 4),
                    "ic_std": _clean_float(ic_std, 4),
                    "ic_tstat": _clean_float(ic_t, 2),
                    "ann_icir": _clean_float(float(ic_vals.mean() / (ic_std + 1e-8) * math.sqrt(12.0)), 3),
                    "pos_ic_rate": _clean_float(float((ic_vals > 0).mean()), 4),
                    "yearly_mean_ic": {yr: _clean_float(float(np.mean(vs)), 4) for yr, vs in sorted(ic_by_year.items())},
                },
                "ann_one_way_turnover": _clean_float(trn, 3),
                "fee_1x": _pack_metrics(n1, eval_days, bench_nav, years, five_core_nav),
                "fee_2x": _pack_metrics(n2, eval_days, bench_nav, years, five_core_nav),
            }

        # 精确计算每个 GNN 相对同结构无图 Baseline_MLP 的纯增量（配对 ΔIC、配对 t 值、p 值、ΔSharpe、ΔCAGR）
        mlp_ics = monthly_ics["baseline_mlp"]
        mlp_f1 = results_h["baseline_mlp"]["fee_1x"]
        mlp_f2 = results_h["baseline_mlp"]["fee_2x"]
        paired_vs_mlp: dict[str, Any] = {}
        for mkey in [mk for mk in ("gnn_graphsage_pit", "gnn_resgat_pit", "gnn_resgat_fused") if mk in active_models]:
            common_m = sorted(set(mlp_ics.keys()) & set(monthly_ics[mkey].keys()))
            diffs = np.array([monthly_ics[mkey][dm] - mlp_ics[dm] for dm in common_m], dtype=np.float64)
            t_res = sp_stats.ttest_1samp(diffs, 0.0)
            g_f1 = results_h[mkey]["fee_1x"]
            g_f2 = results_h[mkey]["fee_2x"]
            # 模型预测与 MLP 预测截面相关性
            pr_g = pr_ds[f"pred_{horizon}_{mkey}"]
            pr_m = pr_ds[f"pred_{horizon}_baseline_mlp"]
            ok_p = np.isfinite(pr_g) & np.isfinite(pr_m)
            pred_corr = float(np.corrcoef(pr_g[ok_p], pr_m[ok_p])[0, 1]) if int(ok_p.sum()) > 100 else None
            paired_vs_mlp[mkey] = {
                "label": results_h[mkey]["label"],
                "n_paired_months": len(common_m),
                "delta_mean_ic": _clean_float(float(diffs.mean()), 5),
                "delta_ic_std": _clean_float(float(diffs.std(ddof=1)), 5),
                "paired_tstat": _clean_float(float(t_res.statistic), 3),
                "paired_pvalue": _clean_float(float(t_res.pvalue), 4),
                "gnn_beats_mlp_month_rate": _clean_float(float((diffs > 0).mean()), 4),
                "delta_sharpe_1x": _clean_float((g_f1["sharpe"] or 0.0) - (mlp_f1["sharpe"] or 0.0), 4),
                "delta_cagr_1x": _clean_float((g_f1["cagr"] or 0.0) - (mlp_f1["cagr"] or 0.0), 4),
                "delta_sharpe_2x": _clean_float((g_f2["sharpe"] or 0.0) - (mlp_f2["sharpe"] or 0.0), 4),
                "delta_cagr_2x": _clean_float((g_f2["cagr"] or 0.0) - (mlp_f2["cagr"] or 0.0), 4),
                "delta_max_dd_1x": _clean_float((g_f1["max_dd"] or 0.0) - (mlp_f1["max_dd"] or 0.0), 4),
                "delta_turnover": _clean_float(results_h[mkey]["ann_one_way_turnover"] - results_h["baseline_mlp"]["ann_one_way_turnover"], 3),
                "pred_corr_with_mlp": _clean_float(pred_corr, 4),
            }

        # 与官方五项基本面组合（five_core_combo）混配测试（100%五项 vs 85/15 混配）
        blend_check: dict[str, Any] = {}
        if five_core_nav is not None:
            fc_s = five_core_nav.reindex(eval_days).dropna()
            if len(fc_s) > 200:
                fc_norm = fc_s / fc_s.iloc[0]
                blend_check["five_core_only"] = _pack_metrics(fc_norm, fc_s.index, bench_nav, years)
                for mkey in [mk for mk in ("baseline_mlp", "gnn_graphsage_pit", "gnn_resgat_pit", "gnn_resgat_fused") if mk in active_models]:
                    g_s = navs_1x[mkey].reindex(fc_s.index)
                    df_b = pd.DataFrame({"fc": fc_norm, "g": g_s / g_s.iloc[0]})
                    comb = my._combine_navs_fixed(df_b, {"fc": 0.85, "g": 0.15}, rebal_step=20, cost=0.0005)
                    blend_check[f"85pct_five_core_plus_15pct_{mkey}"] = _pack_metrics(comb, fc_s.index, bench_nav, years)

        eval_by_horizon[horizon] = {
            "oos_window": f"{str(eval_days[0].date())}..{str(eval_days[-1].date())}",
            "benchmark_hs300": _pack_metrics(bench_nav, eval_days, bench_nav, years),
            "models": results_h,
            "gnn_vs_mlp_pure_increment": paired_vs_mlp,
            "five_core_blend_85_15": blend_check,
        }

    return {
        "training_meta": meta,
        "horizons": eval_by_horizon,
    }


# ===========================================================================
# 8. 工作台实时传导雷达接口：compute_live_chain_spillover(as_of_day=None)
# ===========================================================================

def compute_live_chain_spillover(
    as_of_day: str | date | None = None,
    lookback_days: int = 20,
    top_industries: int = 10,
    top_candidates_per_group: int = 5,
    veto_shield: dict | None = None,
) -> dict[str, Any]:
    """工作台实时传导雷达（供 /industry 与 /alpha-rules 直接调用，零 torch 依赖）。

    输出截至 as_of_day 的「大市值龙头近期领涨 → 关联滞涨受益二线标的」传导雷达，
    覆盖 5 条核心产业链 + 31 申万一级行业 + 全市场 252 日动态残差相关图，
    并逐只接入 A1 负面排雷护盾（event_veto.compute_daily_veto_shield）校验。
    """
    import pandas as pd
    from invest.modules.backtest import multi_year as my
    from invest.modules.research import event_veto as ev_mod

    latest_str = my._latest_market_date()
    target_day = date.fromisoformat(as_of_day) if isinstance(as_of_day, str) else (as_of_day or date.fromisoformat(latest_str))
    target_str = min(target_day.isoformat(), latest_str)
    target_ts = pd.Timestamp(target_str)

    # 1. 加载近 300 交易日干净行情 + 财报面板（仅需 ~1.5 秒）
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    cal_le = cal[cal <= target_ts]
    start_ts = cal_le[max(0, len(cal_le) - 300)]

    panel = my._build_clean_stock_panel(str(start_ts.date()), target_str)
    fin = my._build_clean_financial_panels(
        panel["days"], panel["ids"], panel["close"], panel["industries"],
        codes=panel["codes"], actions=panel["actions"],
    )

    if veto_shield is None:
        veto_shield = ev_mod.compute_daily_veto_shield(target_str)
    veto_by_code = {x["code"]: x for x in veto_shield.get("vetoed_stocks", [])}

    chain_data = load_core_chains_readonly()
    sub_ind_by_code, _, _ = load_subboard_map()

    days = panel["days"]
    n_days, n_sec = panel["adj_close"].shape
    t = n_days - 1
    adj_c = panel["adj_close"]
    raw_c = panel["close"]
    amt = panel["amt"]
    eligible = panel["eligible"]
    age = panel["age"]
    industries = panel["industries"]
    codes = np.array([str(c).zfill(6) for c in panel["codes"]], dtype=object)
    names = np.array([str(x) for x in panel["names"]], dtype=object)
    sub_boards = np.array([sub_ind_by_code.get(c, "") for c in codes], dtype=object)
    bm300 = panel["benchmarks"]["000300"].to_numpy(dtype=np.float64)

    ret1 = np.full_like(adj_c, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = adj_c[1:] / adj_c[:-1] - 1.0
    ret1 = np.where(np.abs(ret1) < 0.35, ret1, np.nan)
    bm_ret = np.full(n_days, np.nan)
    bm_ret[1:] = bm300[1:] / bm300[:-1] - 1.0

    def _ret_end(L: int) -> np.ndarray:
        if t - L < 0:
            return np.full(n_sec, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((adj_c[t - L] > 0) & (adj_c[t] > 0), adj_c[t] / adj_c[t - L] - 1.0, np.nan)

    r5 = _ret_end(5)
    r10 = _ret_end(10)
    r20 = _ret_end(lookback_days)
    r_main = r20
    bm_r5 = float(bm300[t] / bm300[max(0, t - 5)] - 1.0)
    bm_r20 = float(bm300[t] / bm300[max(0, t - lookback_days)] - 1.0)

    amt20 = pd.DataFrame(np.where(panel["tradable"], amt, 0.0)).rolling(20, min_periods=10).mean().iloc[-1].to_numpy()
    vol60 = pd.DataFrame(ret1).rolling(60, min_periods=20).std().iloc[-1].to_numpy() * math.sqrt(252.0)
    mktcap = fin["mktcap"][t]
    ep = fin["ep"][t]
    bp = fin["bp"][t]
    roe = fin["roe"][t]
    ocf_ni = fin["ocf_ni"][t]
    div12 = panel["div_12m"][t]

    # 当日有效合格股票池（上市>=120日、非ST、20日均成交>=3000万）
    pool_mask = eligible[t] & (age[t] >= 120) & np.isfinite(amt20) & (amt20 >= 30_000_000) & np.isfinite(r_main)
    pool_idx = np.where(pool_mask)[0]
    C = compute_residual_corr_matrix(ret1, bm_ret, t, pool_idx, lookback=252, min_obs=90)
    g_to_ploc = {int(g): i for i, g in enumerate(pool_idx.tolist())}
    code_to_gidx = {str(c): j for j, c in enumerate(codes)}

    def _stock_card(g: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        c = str(codes[g])
        v_info = veto_by_code.get(c)
        pe_v = (1.0 / ep[g]) if (np.isfinite(ep[g]) and ep[g] > 1e-4) else None
        pb_v = (1.0 / bp[g]) if (np.isfinite(bp[g]) and bp[g] > 1e-4) else None
        safety_tags = []
        if pe_v is not None and pe_v <= 25.0:
            safety_tags.append("PE<=25")
        if np.isfinite(roe[g]) and roe[g] >= 0.08:
            safety_tags.append("ROE>=8%")
        if np.isfinite(ocf_ni[g]) and ocf_ni[g] >= 0.80:
            safety_tags.append("现金流足")
        if np.isfinite(div12[g]) and div12[g] >= 0.025:
            safety_tags.append("股息>=2.5%")
        if np.isfinite(vol60[g]) and vol60[g] <= 0.35:
            safety_tags.append("低波稳健")

        card = {
            "code": c,
            "name": str(names[g]),
            "industry": str(industries[g]),
            "sub_board": str(sub_boards[g]) or None,
            "close": _clean_float(raw_c[t, g], 2),
            "mkt_cap_bn": _clean_float(mktcap[g] / 1e8 if np.isfinite(mktcap[g]) else None, 1),
            "amt20_bn": _clean_float(amt20[g] / 1e8 if np.isfinite(amt20[g]) else None, 2),
            "r5": _clean_float(r5[g], 4),
            "r10": _clean_float(r10[g], 4),
            "r20": _clean_float(r20[g], 4),
            "ann_vol60": _clean_float(vol60[g], 4),
            "pe_ttm": _clean_float(pe_v, 1) if (pe_v is not None and pe_v < 500) else None,
            "pb": _clean_float(pb_v, 2) if (pb_v is not None and pb_v < 80) else None,
            "roe": _clean_float(roe[g], 4),
            "div_yield": _clean_float(div12[g], 4) if (np.isfinite(div12[g]) and 0 <= div12[g] < 0.30) else None,
            "safety_tags": safety_tags,
            "veto_passed": v_info is None,
            "veto_rules": v_info["triggered_rules"] if v_info else [],
            "veto_summary": (v_info["reasons"][0] if v_info and v_info.get("reasons") else None),
        }
        if extra:
            card.update(extra)
        return card

    # --- A. 5 条核心产业链传导雷达 ---
    core_chains_radar: list[dict[str, Any]] = []
    for cid, cinfo in chain_data["chains"].items():
        comp_meta = {x["code"]: x for x in cinfo["companies"]}
        valid_g = [code_to_gidx[c] for c in comp_meta if c in code_to_gidx and np.isfinite(r_main[code_to_gidx[c]])]
        if not valid_g:
            continue
        vg_arr = np.array(valid_g, dtype=np.int32)
        mc_arr = np.nan_to_num(mktcap[vg_arr], nan=-1.0)
        # 链内领涨龙头：按近 20 日涨幅排序取前 3（优先市值靠前且涨幅为正）
        lead_score = np.nan_to_num(r_main[vg_arr], nan=-9.0) + 0.02 * _cs_rank_pct(mc_arr)
        lead_g = vg_arr[np.argsort(-lead_score)[:3]]
        lead_r20_mean = float(np.nanmean(r20[lead_g]))
        lead_r5_mean = float(np.nanmean(r5[lead_g]))

        leaders_cards = [
            _stock_card(int(g), {
                "chain_node": comp_meta[str(codes[g])]["node_name"],
                "chain_tier": comp_meta[str(codes[g])]["tier"],
            })
            for g in lead_g
        ]

        # 滞涨配套标的：链内非领涨龙头 + 与领涨龙头在全市场残差相关最高的相关同伴
        lead_set = set(lead_g.tolist())
        laggard_rows = []
        for g in vg_arr.tolist():
            if g in lead_set:
                continue
            gap = lead_r20_mean - float(r20[g])
            if gap <= 0.01:
                continue
            corrs = []
            if g in g_to_ploc:
                pl_i = g_to_ploc[g]
                for lg in lead_g.tolist():
                    if lg in g_to_ploc:
                        corrs.append(float(C[pl_i, g_to_ploc[lg]]))
            avg_corr = float(np.mean(corrs)) if corrs else None
            c_str = str(codes[g])
            laggard_rows.append(_stock_card(g, {
                "chain_node": comp_meta[c_str]["node_name"],
                "chain_tier": comp_meta[c_str]["tier"],
                "lead_lag_gap_20d": _clean_float(gap, 4),
                "graph_corr_to_leaders": _clean_float(avg_corr, 3),
                "relation_source": "核心产业链图谱",
            }))
        laggard_rows.sort(key=lambda x: (0 if x["veto_passed"] else 1, -(x["lead_lag_gap_20d"] or 0.0)))

        core_chains_radar.append({
            "chain_id": cid,
            "chain_name": cinfo["name"],
            "stock_count": len(valid_g),
            "leaders_avg_r5": _clean_float(lead_r5_mean, 4),
            "leaders_avg_r20": _clean_float(lead_r20_mean, 4),
            "leaders": leaders_cards,
            "lagging_followers": laggard_rows[:top_candidates_per_group],
        })
    core_chains_radar.sort(key=lambda x: -(x["leaders_avg_r20"] or -9.0))

    # --- B. 31 申万一级行业龙头异动 → 滞涨二线传导雷达 ---
    sw_radar: list[dict[str, Any]] = []
    sw_groups: dict[str, list[int]] = {}
    for g in pool_idx.tolist():
        ind = str(industries[g])
        if ind and ind != "其他":
            sw_groups.setdefault(ind, []).append(g)

    all_spillover_candidates: list[dict[str, Any]] = []

    for ind, members in sw_groups.items():
        if len(members) < 8:
            continue
        mem_arr = np.array(members, dtype=np.int32)
        mc = np.nan_to_num(mktcap[mem_arr], nan=-1.0)
        n_ld = max(3, int(math.ceil(len(members) * 0.20)))
        ord_mc = np.argsort(-mc)
        ld_pool = mem_arr[ord_mc[:n_ld]]
        fl_pool = mem_arr[ord_mc[n_ld:]]

        # 行业市值前 20% 龙头的市值加权 5D/20D 收益
        w_ld = np.maximum(mktcap[ld_pool], 1.0)
        ind_ld_r5 = float(np.nansum(r5[ld_pool] * w_ld) / np.sum(w_ld))
        ind_ld_r20 = float(np.nansum(r20[ld_pool] * w_ld) / np.sum(w_ld))

        # 选出行业内近 20 日领涨最强的 3 只大市值龙头
        top_ld = ld_pool[np.argsort(-np.nan_to_num(r20[ld_pool], nan=-9.0))[:3]]
        top_ld_r20 = float(np.nanmean(r20[top_ld]))

        # 在二线股中找：与领涨龙头残差相关高、自身滞涨（r20 < top_ld_r20 - 5% 且未跌破极端崩盘）、有估值/低波护栏
        fl_cards = []
        for g in fl_pool.tolist():
            pl_i = g_to_ploc[g]
            corrs = [float(C[pl_i, g_to_ploc[lg]]) for lg in top_ld.tolist() if lg in g_to_ploc]
            best_corr = max(corrs) if corrs else 0.0
            mean_corr = float(np.mean(corrs)) if corrs else 0.0
            gap20 = ind_ld_r20 - float(r20[g])
            if best_corr < 0.18 or gap20 < 0.02 or float(r20[g]) < -0.25:
                continue
            # 综合传导雷达分（相关度 + 龙头涨幅 + 滞涨空间 + 低波与盈利安全垫）
            v_bonus = (0.15 if (np.isfinite(ep[g]) and ep[g] > 0.03) else 0.0) + (0.15 if (np.isfinite(roe[g]) and roe[g] > 0.08) else 0.0)
            lv_bonus = 0.15 if (np.isfinite(vol60[g]) and vol60[g] < 0.38) else 0.0
            radar_score = 0.35 * best_corr + 0.35 * min(max(ind_ld_r20, -0.2), 0.4) + 0.30 * min(max(gap20, 0.0), 0.3) + v_bonus + lv_bonus
            same_sub_leader = any(sub_boards[g] and sub_boards[g] == sub_boards[lg] for lg in top_ld.tolist())
            card = _stock_card(g, {
                "industry_leaders_r20": _clean_float(ind_ld_r20, 4),
                "lead_lag_gap_20d": _clean_float(gap20, 4),
                "graph_corr_max_leader": _clean_float(best_corr, 3),
                "graph_corr_mean_leaders": _clean_float(mean_corr, 3),
                "same_sub_board_with_leader": bool(same_sub_leader),
                "spillover_radar_score": _clean_float(radar_score, 4),
                "trigger_leaders": [f"{codes[lg]} {names[lg]}({r20[lg]*100:+.1f}%)" for lg in top_ld.tolist()],
            })
            fl_cards.append(card)
            if card["veto_passed"] and ind_ld_r20 > bm_r20 + 0.01:
                all_spillover_candidates.append(card)

        fl_cards.sort(key=lambda x: (0 if x["veto_passed"] else 1, -(x["spillover_radar_score"] or 0.0)))
        sw_radar.append({
            "industry": ind,
            "pool_count": len(members),
            "leaders_capw_r5": _clean_float(ind_ld_r5, 4),
            "leaders_capw_r20": _clean_float(ind_ld_r20, 4),
            "leaders_excess_r20_vs_hs300": _clean_float(ind_ld_r20 - bm_r20, 4),
            "top_leaders": [_stock_card(int(lg)) for lg in top_ld.tolist()],
            "lagging_followers": fl_cards[:top_candidates_per_group],
        })

    sw_radar.sort(key=lambda x: -(x["leaders_capw_r20"] or -9.0))
    all_spillover_candidates.sort(key=lambda x: -(x["spillover_radar_score"] or 0.0))

    return _clean_json({
        "as_of_day": target_str,
        "computed_at": _bj_now_iso(),
        "lookback_days": lookback_days,
        "benchmark_hs300": {"r5": _clean_float(bm_r5, 4), "r20": _clean_float(bm_r20, 4)},
        "summary": {
            "qualified_pool_size": int(len(pool_idx)),
            "core_chains_covered": len(core_chains_radar),
            "sw_industries_covered": len(sw_radar),
            "veto_shield_intercepted_market": int(veto_shield.get("vetoed_count", 0)),
            "live_spillover_passed_candidates": len(all_spillover_candidates),
            "top_leading_industries_20d": [
                {"industry": x["industry"], "leaders_r20": x["leaders_capw_r20"]}
                for x in sw_radar[:5]
            ],
        },
        "core_chains_radar": core_chains_radar,
        "sw_industries_radar": sw_radar[:top_industries],
        "top_live_spillover_candidates": all_spillover_candidates[:30],
    })


# ===========================================================================
# 9. 全流程实证编排并落盘 phase2_b2_chain_gnn.json
# ===========================================================================

def run_full_b2_research(torch_python: Path = TORCH_PYTHON_DEFAULT) -> dict[str, Any]:
    """端到端执行 B2 全部实证（动态图谱 + B2-1 11年溢出 + B2-2 GNN vs MLP + 实时传导雷达）并落盘 JSON。"""
    from invest.modules.backtest import multi_year as my

    t_all = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    latest_str = my._latest_market_date()
    print(f"[B2] 开始全量实证，数据截点={latest_str} ...", flush=True)

    panel = my._build_clean_stock_panel("2015-01-01", latest_str)
    fin = my._build_clean_financial_panels(
        panel["days"], panel["ids"], panel["close"], panel["industries"],
        codes=panel["codes"], actions=panel["actions"],
    )
    chain_data = load_core_chains_readonly()
    sub_ind_by_code, _, board_meta = load_subboard_map()
    five_core_nav = _load_five_core_nav()
    print(f"[B2] 干净面板加载完成: {panel['adj_close'].shape}, 核心产业链={chain_data['stats']}", flush=True)

    # 1. B2-1：11 年纯统计产业链动量溢出回测
    print("[B2] 运行 B2-1（2015–2026 11 年跨公司领先-滞后统计与 Top 30 实盘回测）...", flush=True)
    b2_1_res = run_b2_1_statistical_spillover(panel, fin, chain_data, sub_ind_by_code, five_core_nav)
    print(f"[B2] B2-1 完成，耗时 {b2_1_res['elapsed_sec']}s", flush=True)

    # 2. B2-2：构建（或复用同截点临时缓存）41 维干净 PIT 面板 + 月度动态稀疏图，调用 PyTorch 训练并评估
    in_npz = TMP_DIR / "gnn_dataset_pack.npz"
    out_npz = TMP_DIR / "gnn_preds_pack.npz"
    reuse_pack = False
    if in_npz.exists():
        with np.load(in_npz, allow_pickle=True) as tmp_ds:
            if str(tmp_ds["days_str"][-1]) == latest_str and tmp_ds["X"].shape[1] == 41:
                gnn_ds = {k: tmp_ds[k] for k in tmp_ds.files}
                reuse_pack = True
        if reuse_pack:
            print(f"[B2] 复用同截点临时数据包 {in_npz.name}, X={gnn_ds['X'].shape}, total_edges={len(gnn_ds['edge_src']):,}", flush=True)
    if not reuse_pack:
        print("[B2] 构建 B2-2 41 维干净 PIT 面板与 137 个月度动态稀疏图...", flush=True)
        t_ds = time.time()
        gnn_ds = build_clean_gnn_dataset(panel, fin, chain_data, sub_ind_by_code)
        np.savez_compressed(in_npz, **gnn_ds)
        print(f"[B2] 数据包已落盘至临时目录 ({time.time() - t_ds:.1f}s), X={gnn_ds['X'].shape}, total_edges={len(gnn_ds['edge_src']):,}", flush=True)

    # 调用带 PyTorch 的 Python 解释器运行训练（遵循显卡礼让铁律；若同截点预测包已存在则直接复用）
    if not (reuse_pack and out_npz.exists()):
        py_exe = str(torch_python) if torch_python.exists() else sys.executable
        cmd = [py_exe, "-X", "utf8", "-B", str(Path(__file__).resolve()), "--train-gnn", str(in_npz), str(out_npz)]
        print(f"[B2] 启动 PyTorch GNN 训练进程: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"PyTorch GNN 训练子进程失败，返回码 {proc.returncode}")
    else:
        print(f"[B2] 复用同截点 PyTorch 预测包 {out_npz.name}", flush=True)

    print("[B2] 评估 B2-2 样本外 ΔIC、配对 t 检验、Top 30 实盘净收益与五项组合混配...", flush=True)
    b2_2_res = evaluate_gnn_predictions(panel, gnn_ds, out_npz, five_core_nav)

    # 清理临时文件
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    # 3. 实时传导雷达
    print("[B2] 运行最新交易日实时传导雷达（含 A1 排雷护盾校验）...", flush=True)
    live_radar = compute_live_chain_spillover(as_of_day=latest_str)

    # 4. 综合客观裁决
    inc60 = b2_2_res["horizons"]["60d"]["gnn_vs_mlp_pure_increment"]
    inc20 = b2_2_res["horizons"]["20d"]["gnn_vs_mlp_pure_increment"]
    best_60_k = max(inc60.keys(), key=lambda k: inc60[k]["delta_mean_ic"] or -9.0)
    best_20_k = max(inc20.keys(), key=lambda k: inc20[k]["delta_mean_ic"] or -9.0)
    b60 = inc60[best_60_k]
    b20 = inc20[best_20_k]

    gnn_60_pos = (b60["delta_mean_ic"] or 0.0) > 0.002 and (b60["paired_pvalue"] or 1.0) < 0.10 and (b60["delta_sharpe_1x"] or 0.0) > 0.0
    gnn_20_pos = (b20["delta_mean_ic"] or 0.0) > 0.002 and (b20["paired_pvalue"] or 1.0) < 0.10 and (b20["delta_sharpe_1x"] or 0.0) > 0.0

    verdict = {
        "best_gnn_60d": best_60_k,
        "best_gnn_60d_delta_ic": b60["delta_mean_ic"],
        "best_gnn_60d_pvalue": b60["paired_pvalue"],
        "best_gnn_60d_delta_sharpe_1x": b60["delta_sharpe_1x"],
        "best_gnn_20d": best_20_k,
        "best_gnn_20d_delta_ic": b20["delta_mean_ic"],
        "best_gnn_20d_pvalue": b20["paired_pvalue"],
        "best_gnn_20d_delta_sharpe_1x": b20["delta_sharpe_1x"],
        "promote_gnn_to_main_book": bool(gnn_60_pos or gnn_20_pos),
        "deployment_recommendation": (
            "GNN 相对同结构去图 MLP 产生统计显著的正向纯增量 IC 与样本外夏普增厚，建议作为小权重卫星因子接入选股体系，并同步上线实时传导雷达。"
            if (gnn_60_pos or gnn_20_pos)
            else "GNN 相对同结构去图 MLP 未能带来稳定且显著的纯增量 IC 与净夏普增厚，严格遵守实证纪律不上选股主仓；仅将产业链龙头-二线传导雷达（对接 A1 排雷护盾）作为 `/industry` 与 `/alpha-rules` 辅助观察面板上线。"
        ),
    }

    payload = _clean_json({
        "schema_version": "phase2_b2_chain_gnn_v1",
        "generated_at": _bj_now_iso(),
        "data_cutoff": latest_str,
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "graph_sources": {
            "core_chains": chain_data["stats"],
            "sub_boards": board_meta,
            "sw_industry_count": int(len({str(x) for x in panel["industries"] if x and x != "其他"})),
            "rolling_corr_spec": {
                "lookback_trading_days": 252,
                "min_obs": 90,
                "factor_neutralization": "CAPM residual vs HS300 (000300)",
                "top_k": 15,
                "corr_threshold": 0.15,
                "strict_pit": True,
            },
        },
        "b2_1_statistical_spillover": b2_1_res,
        "b2_2_gnn_vs_mlp": b2_2_res,
        "live_chain_spillover_radar": live_radar,
        "verdict": verdict,
    })

    MODEL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[B2] 全部实证完成并落盘: {MODEL_JSON_PATH}（总耗时 {time.time() - t_all:.1f}s）", flush=True)
    return payload


def _cli() -> None:
    parser = argparse.ArgumentParser(description="B2 产业链图谱与轻量化 GNN 实证模块")
    parser.add_argument("--run-all", action="store_true", help="运行完整 B2-1 + B2-2 + 实时雷达并落盘 JSON")
    parser.add_argument("--train-gnn", nargs=2, metavar=("IN_NPZ", "OUT_NPZ"), help="仅运行 PyTorch GNN 训练（供带 torch 解释器调用）")
    parser.add_argument("--live-radar", action="store_true", help="仅运行当日实时传导雷达并打印摘要")
    parser.add_argument("--as-of", type=str, default=None, help="指定日期 YYYY-MM-DD")
    args = parser.parse_args()

    if args.train_gnn:
        train_gnn_benchmark_from_npz(Path(args.train_gnn[0]), Path(args.train_gnn[1]))
    elif args.live_radar:
        res = compute_live_chain_spillover(as_of_day=args.as_of)
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    elif args.run_all:
        run_full_b2_research()
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
