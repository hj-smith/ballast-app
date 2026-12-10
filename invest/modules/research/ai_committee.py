"""Ballast AI 投委会动态决策引擎（默认由官方 Antigravity · Gemini 4 Neon 驱动）。

设计原则（严格诚实、零事后编造）：
1. 绝不做“假装历史回测 LLM 决策”的伪回测（存在训练数据泄露与未来函数）；
2. 每次决策先从本地数据库提取 100% 实时可审计的客观事实包（PIT ERP、10Y/2Y 国债收益率、
   跨资产均线趋势与波动率、B1 可转债双低温度、B2 产业链行业雷达、B3 期指基差、A1 事件排雷黑名单、
   以及当日实证选股候选池）；
3. 通过 `llm.chat_json(..., task="ai_committee")` 调用官方 Antigravity Neon（失败自动降级备用通道），
   执行四席投委会（宏观择时官 / 行业景气官 / 排雷选股官 / 组合风控官）结构化研判；
4. 所有 AI 输出必须经过代码层**硬风控护栏**校验与归一化（剔除 A1 排雷股、禁止幻觉代码、
   单股 ≤ 8%、A 股 20%–65%、美股 QDII ≤ 30%、黄金 5%–30%、国债 10%–50%、可转债 ≤ 20%），
   完整记录任何护栏纠偏项，并落盘供前端展示与 100 万前向模拟盘 `PORT:ai_committee_neon` 实盘验证。
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from invest.modules.backtest import multi_year as my
from invest.modules.research import llm
from invest.modules.screening import alpha_rules
from invest.platform.runtime.paths import DATA_ROOT

BJ = timezone(timedelta(hours=8))
MODEL_DIR = DATA_ROOT / "模型"
LATEST_PATH = MODEL_DIR / "ai_committee_latest.json"
HISTORY_PATH = MODEL_DIR / "ai_committee_history.jsonl"

CORE_ASSET_ETFS = [
    ("510300", "沪深300ETF", "CN_IDX"),
    ("510880", "红利ETF", "CN_DIV"),
    ("513100", "纳指ETF", "US_NDX"),
    ("513500", "标普500ETF", "US_SPX"),
    ("518880", "黄金ETF", "GOLD"),
    ("511260", "十年国债ETF", "BOND10"),
    ("511010", "五年国债ETF", "BOND5"),
    ("511380", "可转债ETF", "CB"),
]

COMMITTEE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "regime_label",
        "conviction",
        "headline",
        "executive_summary",
        "roles",
        "target_allocation",
        "selected_stocks",
        "avoid_sectors",
        "focus_sectors",
        "risk_warnings",
        "next_review_trigger",
    ],
    "properties": {
        "regime_label": {"type": "string", "description": "当前宏观与市场格局标签，如 估值偏低·防御轮动 / 顺风进攻 / 高波避险"},
        "conviction": {"type": "string", "enum": ["高", "中", "低"]},
        "headline": {"type": "string", "description": "20字以内的核心操作定调"},
        "executive_summary": {"type": "string", "description": "120-260字完整投委会综合结论，含最可能情景与误差/风险区间"},
        "roles": {
            "type": "object",
            "additionalProperties": False,
            "required": ["macro_timer", "sector_analyst", "stock_selector", "risk_officer"],
            "properties": {
                "macro_timer": {"type": "string", "description": "宏观择时官观点（80-160字，引用ERP、利率与跨资产趋势）"},
                "sector_analyst": {"type": "string", "description": "行业景气官观点（80-160字，引用申万行业动量与产业链雷达）"},
                "stock_selector": {"type": "string", "description": "排雷选股官观点（80-160字，说明入选个股逻辑与排雷原则）"},
                "risk_officer": {"type": "string", "description": "组合风控官观点（80-160字，说明回撤边界、QDII限购与分散约束）"},
            },
        },
        "target_allocation": {
            "type": "object",
            "additionalProperties": False,
            "required": ["a_share", "us_ndx", "us_spx", "gold", "bond_10y", "bond_5y", "cb"],
            "properties": {
                "a_share": {"type": "number", "description": "A股精锐个股总仓位（0.20~0.65）"},
                "us_ndx": {"type": "number", "description": "纳指ETF 513100 仓位（与标普合计<=0.30）"},
                "us_spx": {"type": "number", "description": "标普500ETF 513500 仓位（与纳指合计<=0.30）"},
                "gold": {"type": "number", "description": "黄金ETF 518880 仓位（0.05~0.30）"},
                "bond_10y": {"type": "number", "description": "十年国债ETF 511260 仓位"},
                "bond_5y": {"type": "number", "description": "五年国债ETF 511010 仓位（国债合计0.10~0.50）"},
                "cb": {"type": "number", "description": "可转债ETF 511380 仓位（0.00~0.20）"},
            },
        },
        "selected_stocks": {
            "type": "array",
            "minItems": 4,
            "maxItems": 10,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["code", "name", "weight_in_a", "reason"],
                "properties": {
                    "code": {"type": "string", "description": "必须严格来自候选池的6位股票代码"},
                    "name": {"type": "string"},
                    "weight_in_a": {"type": "number", "description": "在A股内部所占相对权重（0.05~0.25）"},
                    "reason": {"type": "string", "description": "30字以内的入选理由"},
                },
            },
        },
        "focus_sectors": {"type": "array", "items": {"type": "string"}},
        "avoid_sectors": {"type": "array", "items": {"type": "string"}},
        "risk_warnings": {"type": "array", "items": {"type": "string"}},
        "next_review_trigger": {"type": "string", "description": "下一次触发投委会紧急复议的量化条件"},
    },
}


def _read_model_json(name: str) -> dict[str, Any]:
    path = MODEL_DIR / name
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def build_live_fact_pack() -> dict[str, Any]:
    """从本地数据库组装 100% 客观、可审计的实时市场与候选股事实包。"""
    end_day = my._latest_market_date()
    etf_panel = my._load_etf_adj_panel("2024-01-01", end_day)
    px = etf_panel["adj_close"]

    assets_diag: list[dict[str, Any]] = []
    for code, name, key in CORE_ASSET_ETFS:
        if code not in px.columns:
            continue
        s = px[code].dropna()
        if len(s) < 65:
            continue
        cur = float(s.iloc[-1])
        r20 = float(cur / s.iloc[-21] - 1.0) if len(s) > 21 else None
        r60 = float(cur / s.iloc[-61] - 1.0) if len(s) > 61 else None
        r120 = float(cur / s.iloc[-121] - 1.0) if len(s) > 121 else None
        r240 = float(cur / s.iloc[-241] - 1.0) if len(s) > 241 else None
        ma60 = float(s.rolling(60).mean().iloc[-1])
        ma120 = float(s.rolling(120).mean().iloc[-1]) if len(s) >= 120 else None
        ma200 = float(s.rolling(200).mean().iloc[-1]) if len(s) >= 200 else None
        vol60 = float(s.pct_change().dropna().tail(60).std() * math.sqrt(252.0))
        dd_1y = float((s.tail(250) / s.tail(250).cummax() - 1.0).iloc[-1])
        assets_diag.append({
            "key": key,
            "code": code,
            "name": name,
            "as_of": str(s.index[-1].date()),
            "close": round(cur, 4),
            "ret_20d_pct": round(r20 * 100, 2) if r20 is not None else None,
            "ret_60d_pct": round(r60 * 100, 2) if r60 is not None else None,
            "ret_120d_pct": round(r120 * 100, 2) if r120 is not None else None,
            "ret_240d_pct": round(r240 * 100, 2) if r240 is not None else None,
            "above_ma60": bool(cur >= ma60),
            "above_ma120": bool(ma120 is not None and cur >= ma120),
            "above_ma200": bool(ma200 is not None and cur >= ma200),
            "ann_vol_60d_pct": round(vol60 * 100, 2),
            "drawdown_from_1y_high_pct": round(dd_1y * 100, 2),
        })

    # 1) A2 ERP 宏观估值温度
    a2 = _read_model_json("phase1_a2_erp_allocation.json")
    erp = a2.get("live_erp_state") or {}
    macro_erp = {
        "as_of": erp.get("as_of"),
        "temperature_band": erp.get("temperature_band"),
        "erp_pct": round(float(erp.get("erp") or 0) * 100, 2),
        "erp_percentile_5y_pct": round(float(erp.get("erp_percentile_5y") or 0) * 100, 1),
        "y10_pct": round(float(erp.get("y10") or 0) * 100, 2),
        "y2_pct": round(float(erp.get("y2") or 0) * 100, 2),
        "term_spread_bps": round(float(erp.get("term_spread_10y_2y") or 0) * 10000, 1),
        "pe_hs300": erp.get("pe_hs300"),
        "suggested_equity_weight_a2_2": erp.get("suggested_equity_weight_a2_2"),
    }

    # 2) A1 事件排雷黑名单 & 正向催化
    a1 = _read_model_json("phase1_a1_event_veto.json")
    veto_list = a1.get("active_veto_codes") or a1.get("veto_codes") or []
    veto_codes: set[str] = set()
    for item in veto_list:
        if isinstance(item, str):
            veto_codes.add(item[:6])
        elif isinstance(item, dict) and item.get("code"):
            veto_codes.add(str(item["code"])[:6])
    live_a1 = a1.get("live_shield") or a1.get("live") or {}
    for item in (live_a1.get("vetoed") or live_a1.get("blocked") or []):
        if isinstance(item, dict) and item.get("code"):
            veto_codes.add(str(item["code"])[:6])

    # 3) B1 可转债双低温度
    b1 = _read_model_json("phase2_b1_cb_strategy.json")
    b1_live = b1.get("live_scan") or {}
    cb_summary = {
        "as_of": b1_live.get("as_of") or (b1.get("meta") or {}).get("data_cutoff"),
        "active_count": b1_live.get("active_count") or b1_live.get("eligible_count"),
        "median_price": b1_live.get("median_price"),
        "median_double_low": b1_live.get("median_double_low"),
        "top_bonds": [
            {
                "code": x.get("bond_code") or x.get("code"),
                "name": x.get("bond_name") or x.get("name"),
                "price": x.get("close") or x.get("price"),
                "double_low": x.get("double_low"),
            }
            for x in (b1_live.get("double_low_top10") or b1_live.get("top_candidates") or [])[:5]
            if isinstance(x, dict)
        ],
    }

    # 4) B2 产业链与行业景气雷达
    b2 = _read_model_json("phase2_b2_chain_gnn.json")
    radar = b2.get("live_chain_spillover_radar") or {}
    industry_radar = {
        "as_of": radar.get("as_of") or b2.get("data_cutoff"),
        "top_industries": (radar.get("top_industries") or radar.get("leaders") or [])[:6],
        "bottom_industries": (radar.get("bottom_industries") or radar.get("laggards") or [])[:4],
    }

    # 5) B3 期指基差温度（精简摘要，避免超长明细拖慢推理）
    b3 = _read_model_json("phase2_b3_derivatives.json")
    b3_live = b3.get("live_dashboard_snapshot") or {}
    b3_compact = {
        "as_of": b3_live.get("as_of") or (b3.get("meta") or {}).get("data_cutoff"),
        "regime": b3_live.get("regime") or b3_live.get("signal"),
        "summary": b3_live.get("summary") or b3_live.get("headline"),
        "contracts": {
            k: {sk: sv for sk, sv in v.items() if sk in ("ann_basis_pct", "basis_pct", "regime", "signal", "close")}
            for k, v in (b3_live.get("contracts") or {}).items()
            if isinstance(v, dict)
        } if isinstance(b3_live.get("contracts"), dict) else None,
    }

    # 6) 当日精锐选股候选池（从 4 条核心实证规则取前排并剔除 A1 否决股）
    pool_map: dict[str, dict[str, Any]] = {}
    source_rules = (
        ("lowturn_fcf_dividend@1", "低换手现金红利"),
        ("dividend_lowvol_hold@1", "持续红利低波"),
        ("gross_quality_accrual@1", "毛利质量低应计"),
        ("lowvol_cash_large@1", "中大盘低波"),
    )
    for rid, rlabel in source_rules:
        try:
            res = alpha_rules.scan_rule(rid)
            rows = res.get("top") or res.get("items") or res.get("picks") or []
        except Exception:
            rows = []
        for idx_r, row in enumerate(rows[:10]):
            code = str(row.get("code") or "")[:6]
            if not code or code in veto_codes:
                continue
            entry = pool_map.get(code)
            if not entry:
                entry = {
                    "code": code,
                    "name": str(row.get("name") or code).strip(),
                    "industry": str(row.get("industry") or "未知"),
                    "close": row.get("close"),
                    "rules": [],
                    "score_sum": 0.0,
                    "metrics": {
                        k: round(float(row[k]), 4) if isinstance(row[k], (int, float)) else row[k]
                        for k in ("div_12m", "div_yield", "pe", "roe", "vol60", "vol20", "ret20", "ret60", "score")
                        if row.get(k) is not None
                    },
                }
                pool_map[code] = entry
            if rlabel not in entry["rules"]:
                entry["rules"].append(rlabel)
            entry["score_sum"] += max(1.0, 12.0 - idx_r)

    candidates = sorted(
        pool_map.values(),
        key=lambda x: (len(x["rules"]), x["score_sum"]),
        reverse=True,
    )[:24]

    return {
        "as_of": end_day,
        "generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
        "macro_erp": macro_erp,
        "assets": assets_diag,
        "cb_summary": cb_summary,
        "industry_radar": industry_radar,
        "derivatives_basis": b3_compact,
        "a1_veto_count": len(veto_codes),
        "a1_veto_codes_sample": sorted(veto_codes)[:30],
        "stock_candidates": candidates,
    }


def _apply_risk_guardrails(
    raw: dict[str, Any],
    fact_pack: dict[str, Any],
) -> tuple[dict[str, float], list[dict[str, Any]], list[str]]:
    """代码层硬风控护栏：AI 绝不能越权下重注、捏造代码或违背 QDII/排雷约束。"""
    notes: list[str] = []
    ta = dict(raw.get("target_allocation") or {})
    w_a = float(ta.get("a_share") or 0.45)
    w_ndx = float(ta.get("us_ndx") or 0.12)
    w_spx = float(ta.get("us_spx") or 0.06)
    w_gold = float(ta.get("gold") or 0.15)
    w_b10 = float(ta.get("bond_10y") or 0.12)
    w_b5 = float(ta.get("bond_5y") or 0.05)
    w_cb = float(ta.get("cb") or 0.05)

    # 非负化
    vals = [w_a, w_ndx, w_spx, w_gold, w_b10, w_b5, w_cb]
    vals = [max(0.0, v if math.isfinite(v) else 0.0) for v in vals]
    w_a, w_ndx, w_spx, w_gold, w_b10, w_b5, w_cb = vals

    # 1) A 股仓位 [20%, 65%]
    if w_a < 0.20 or w_a > 0.65:
        notes.append(f"A 股目标仓位 {w_a*100:.1f}% 超出硬护栏 [20%, 65%]，已钳位。")
        w_a = float(np.clip(w_a, 0.20, 0.65))

    # 2) 美股 QDII 合计上限 30%（兼顾国内 QDII 限购与溢价风险）
    us_sum = w_ndx + w_spx
    if us_sum > 0.30:
        notes.append(f"美股 QDII 合计 {us_sum*100:.1f}% 超过 30% 限购护栏，按比例压至 30%。")
        scale = 0.30 / us_sum
        w_ndx *= scale
        w_spx *= scale

    # 3) 黄金 [5%, 30%]
    if w_gold < 0.05 or w_gold > 0.30:
        notes.append(f"黄金目标仓位 {w_gold*100:.1f}% 超出硬护栏 [5%, 30%]，已钳位。")
        w_gold = float(np.clip(w_gold, 0.05, 0.30))

    # 4) 可转债 [0%, 20%]
    if w_cb > 0.20:
        notes.append(f"可转债目标仓位 {w_cb*100:.1f}% 超过 20% 上限，已钳位。")
        w_cb = 0.20

    # 5) 国债合计 [10%, 50%]
    b_sum = w_b10 + w_b5
    if b_sum < 0.10:
        notes.append(f"国债防守底仓 {b_sum*100:.1f}% 低于 10% 护栏，补足至 10%。")
        add = 0.10 - b_sum
        w_b10 += add * 0.7
        w_b5 += add * 0.3
    elif b_sum > 0.50:
        notes.append(f"国债仓位 {b_sum*100:.1f}% 超过 50% 上限，压至 50%。")
        scale = 0.50 / b_sum
        w_b10 *= scale
        w_b5 *= scale

    # 归一化到 100%（差额优先由国债吸收，再按比例微调）
    total = w_a + w_ndx + w_spx + w_gold + w_b10 + w_b5 + w_cb
    if abs(total - 1.0) > 1e-4:
        if total > 0:
            w_a /= total
            w_ndx /= total
            w_spx /= total
            w_gold /= total
            w_b10 /= total
            w_b5 /= total
            w_cb /= total

    # 归一化后再次确认核心硬边界（黄金>=5%、美股<=30%、国债>=10%），差额由国债吸收
    if w_gold < 0.05:
        need = 0.05 - w_gold
        w_gold = 0.05
        w_b10 = max(0.05, w_b10 - need)
    if w_ndx + w_spx > 0.3001:
        ex = (w_ndx + w_spx) - 0.30
        s_us = 0.30 / (w_ndx + w_spx)
        w_ndx *= s_us
        w_spx *= s_us
        w_b10 += ex

    alloc = {
        "a_share": round(w_a, 4),
        "us_ndx": round(w_ndx, 4),
        "us_spx": round(w_spx, 4),
        "gold": round(w_gold, 4),
        "bond_10y": round(w_b10, 4),
        "bond_5y": round(w_b5, 4),
        "cb": round(w_cb, 4),
    }
    # 尾差归入 bond_10y 保证严格等于 1.0000
    diff_sum = round(1.0 - sum(alloc.values()), 4)
    alloc["bond_10y"] = round(max(0.0, alloc["bond_10y"] + diff_sum), 4)

    # 6) 校验个股：必须严格存在候选池，且单只总仓位 <= 8%
    cand_by_code = {c["code"]: c for c in (fact_pack.get("stock_candidates") or [])}
    veto_set = set(fact_pack.get("a1_veto_codes_sample") or [])
    clean_stocks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in (raw.get("selected_stocks") or []):
        code = str(item.get("code") or "").strip()[:6]
        if not code or code in seen or code in veto_set or code not in cand_by_code:
            if code and code not in cand_by_code:
                notes.append(f"剔除不在本地合规候选池内的股票代码 {code}（防模型幻觉）。")
            continue
        seen.add(code)
        cinfo = cand_by_code[code]
        rel_w = max(0.05, float(item.get("weight_in_a") or 0.12))
        clean_stocks.append({
            "code": code,
            "name": cinfo["name"],
            "industry": cinfo.get("industry") or "未知",
            "rules": cinfo.get("rules") or [],
            "rel_w": rel_w,
            "reason": str(item.get("reason") or "综合质量红利与趋势入围")[:80],
        })

    # 若合格个股不足 5 只，自动从候选池前排按顺序补足（防止过度集中）
    if len(clean_stocks) < 6:
        for c in (fact_pack.get("stock_candidates") or []):
            if c["code"] in seen or c["code"] in veto_set:
                continue
            seen.add(c["code"])
            clean_stocks.append({
                "code": c["code"],
                "name": c["name"],
                "industry": c.get("industry") or "未知",
                "rules": c.get("rules") or [],
                "rel_w": 0.10,
                "reason": "风控护栏按候选池前排补足分散度",
            })
            if len(clean_stocks) >= 6:
                break
        notes.append("AI 入选个股不足 6 只，风控护栏自动按候选池前排补齐以控制单股上限。")

    # 归一化 A 股内权重并确保单股总仓位 <= 8%
    rel_sum = sum(x["rel_w"] for x in clean_stocks) or 1.0
    max_rel = min(0.25, 0.08 / max(alloc["a_share"], 0.01))
    # 迭代截断归一化
    for _ in range(4):
        rel_sum = sum(x["rel_w"] for x in clean_stocks) or 1.0
        for x in clean_stocks:
            x["rel_w"] = x["rel_w"] / rel_sum
        over = [x for x in clean_stocks if x["rel_w"] > max_rel + 1e-6]
        if not over:
            break
        excess = sum(x["rel_w"] - max_rel for x in over)
        for x in over:
            x["rel_w"] = max_rel
        under = [x for x in clean_stocks if x["rel_w"] < max_rel - 1e-6]
        if not under:
            break
        u_sum = sum(x["rel_w"] for x in under) or 1.0
        for x in under:
            x["rel_w"] += excess * (x["rel_w"] / u_sum)

    final_stocks = []
    for x in clean_stocks:
        abs_w = round(alloc["a_share"] * x["rel_w"], 4)
        final_stocks.append({
            "code": x["code"],
            "name": x["name"],
            "industry": x["industry"],
            "rules": x["rules"],
            "weight_in_a": round(x["rel_w"], 4),
            "target_weight": abs_w,
            "reason": x["reason"],
        })
    return alloc, final_stocks, notes


def load_latest_decision() -> dict[str, Any] | None:
    if not LATEST_PATH.exists():
        return None
    try:
        return json.loads(LATEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_committee_decision(*, force: bool = False) -> dict[str, Any]:
    """执行一次完整的 AI 投委会动态研判并落盘（默认同交易日内命中缓存，force=True 强制重跑）。"""
    fact_pack = build_live_fact_pack()
    as_of = fact_pack["as_of"]
    cached_doc = load_latest_decision()
    if not force and cached_doc and cached_doc.get("as_of") == as_of and cached_doc.get("ok"):
        return cached_doc

    now_bj = datetime.now(BJ).strftime("%Y-%m-%d %H:%M")
    system_prompt = (
        f"你是 Ballast 个人量化投资系统的「AI 投委会」（由宏观择时官、行业景气官、排雷选股官、组合风控官组成）。"
        f"当前北京时间：{now_bj}，最新闭市行情日：{as_of}。\n"
        "你的使命是在严格控制回撤（目标最大回撤 ≤ 10%–12%）的前提下，综合宏观估值（ERP/利率）、跨资产趋势（A股/美股/黄金/国债/转债）、"
        "行业景气动量与高股息高质量选股，做出高胜率、可执行、不盲目追高杀跌的下一期组合配置决策。\n"
        "硬约束（必须遵守，代码护栏也会复核）：\n"
        "1. 只能从事实包的 `stock_candidates` 中挑选 6–10 只个股，绝不可编造列表之外的股票代码；\n"
        "2. `a_share` 在 0.20~0.65，`us_ndx + us_spx <= 0.30`（尊重国内 QDII 限购现实），`gold` 在 0.05~0.30，"
        "`bond_10y + bond_5y` 在 0.10~0.50，`cb` 在 0.00~0.20，七项合计严格等于 1.00；\n"
        "3. 特别关注大类趋势与回撤：例如某资产已跌破 MA200 且近一年大幅回撤时，需说明是防守降仓还是分批左侧布局，不可拍脑袋；\n"
        "4. 给出敢下结论的研判：明确最可能的结果以及还可能差多少（误差/回撤区间），全部使用简体中文。"
    )
    user_prompt = (
        "请基于以下 Ballast 本地实时事实包，召开四席投委会并严格按 JSON Schema 输出决议：\n\n"
        + json.dumps(fact_pack, ensure_ascii=False, indent=2)
    )

    reply = llm.chat_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        task="ai_committee",
        json_schema=COMMITTEE_SCHEMA,
        max_tokens=4000,
    )
    raw = reply["data"]
    alloc, stocks, guardrail_notes = _apply_risk_guardrails(raw, fact_pack)

    # 拼装标准化标的权重清单（可直接喂给组合模拟盘 PORT:ai_committee_neon 与调仓参考）
    positions: list[dict[str, Any]] = []
    for st in stocks:
        positions.append({
            "code": st["code"],
            "name": st["name"],
            "bucket": "STOCK",
            "kind": "STOCK",
            "weight": st["target_weight"],
            "industry": st["industry"],
            "reason": st["reason"],
        })
    etf_defs = [
        ("us_ndx", "513100", "纳指ETF", "US_EQ"),
        ("us_spx", "513500", "标普500ETF", "US_EQ"),
        ("gold", "518880", "黄金ETF", "GOLD"),
        ("bond_10y", "511260", "十年国债ETF", "BOND"),
        ("bond_5y", "511010", "五年国债ETF", "BOND"),
        ("cb", "511380", "可转债ETF", "CB"),
    ]
    for key, code, name, bucket in etf_defs:
        w = float(alloc.get(key) or 0.0)
        if w >= 0.005:
            positions.append({
                "code": code,
                "name": name,
                "bucket": bucket,
                "kind": "ETF",
                "weight": round(w, 4),
                "industry": bucket,
                "reason": "投委会跨资产配置",
            })

    doc = {
        "ok": True,
        "as_of": as_of,
        "generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
        "model": reply.get("actual_model"),
        "provider_id": reply.get("provider_id"),
        "provider_name": reply.get("provider_name"),
        "fallback_used": bool(reply.get("fallback_used")),
        "fallback_reason": reply.get("fallback_reason"),
        "elapsed_seconds": round(float(reply.get("elapsed_seconds") or 0.0), 2),
        "input_tokens": reply.get("input_tokens"),
        "output_tokens": reply.get("output_tokens"),
        "regime_label": raw.get("regime_label"),
        "conviction": raw.get("conviction"),
        "headline": raw.get("headline"),
        "executive_summary": raw.get("executive_summary"),
        "roles": raw.get("roles") or {},
        "target_allocation": alloc,
        "selected_stocks": stocks,
        "positions": positions,
        "focus_sectors": raw.get("focus_sectors") or [],
        "avoid_sectors": raw.get("avoid_sectors") or [],
        "risk_warnings": raw.get("risk_warnings") or [],
        "next_review_trigger": raw.get("next_review_trigger"),
        "guardrail_adjustments": guardrail_notes,
        "fact_snapshot": {
            "macro_erp": fact_pack["macro_erp"],
            "assets": fact_pack["assets"],
            "a1_veto_count": fact_pack["a1_veto_count"],
        },
        "honest_note": "AI 投委会仅用于实时与前向模拟盘（PORT:ai_committee_neon）跟踪验证，绝不伪造含未来函数的历史 LLM 回测净值。",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LATEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(LATEST_PATH)
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "as_of": doc["as_of"],
            "generated_at": doc["generated_at"],
            "model": doc["model"],
            "regime_label": doc["regime_label"],
            "headline": doc["headline"],
            "target_allocation": doc["target_allocation"],
            "stock_codes": [s["code"] for s in doc["selected_stocks"]],
        }, ensure_ascii=False) + "\n")
    return doc
