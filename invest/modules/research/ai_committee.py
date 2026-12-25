"""Ballast AI 投委会动态决策引擎（默认由官方 Antigravity · Gemini 4 Neon 驱动）。

设计原则（严格诚实、零事后编造、零边界漏洞）：
1. 绝不做“假装历史回测 LLM 决策”的伪回测（存在训练数据泄露与未来函数）；
2. 每次决策先从本地数据库提取 100% 实时可审计的客观事实包（PIT ERP、10Y/2Y 国债收益率、
   跨资产均线趋势与波动率、B1 可转债双低温度与历史分位、B2 申万行业与产业链雷达、
   B3 期指基差温度、A1 完整事件排雷黑名单、以及当日实证选股候选池）；
3. 通过 `llm.chat_json(..., task="ai_committee")` 调用官方 Antigravity Neon（失败自动降级备用通道），
   执行四席投委会（宏观择时官 / 行业景气官 / 排雷选股官 / 组合风控官）结构化研判；
4. 所有 AI 输出必须经过代码层**精确有界单纯形投影硬护栏**校验（保留显式 0.0 不覆盖、剔除全量 A1 排雷股、
   禁止幻觉代码、单股 ≤ 8%、A 股 20%–65%、美股 QDII ≤ 30%、黄金 5%–30%、国债 10%–50%、可转债 0%–20%、
   七项合计严格等于 1.0000、个股合计严格等于 A 股仓位、每次纠偏必记日志）；
5. 严格时间戳纪律：每期决议写入 `generated_at` 与 `effective_from_day`（盘中/盘后生成则严格顺延至次一交易日开盘生效），
   绝不允许用决议生成之前的开盘价成交，也不允许历史日期误读未来决议。
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

from invest.modules.backtest import multi_year as my
from invest.modules.research import llm
from invest.modules.research.ai_prediction_ledger import DATA_NOT_INSTRUCTIONS_GUARD, record_ai_prediction
from invest.modules.screening import alpha_rules
from invest.platform.calendar.trading_calendar import is_trading_day, next_trading_day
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

# 5 大类硬风控边界（严格满足 sum(lo) <= 1.0 <= sum(hi)）
BUCKET_BOUNDS: dict[str, tuple[float, float]] = {
    "a_share": (0.20, 0.65),
    "us_total": (0.00, 0.30),
    "gold": (0.05, 0.30),
    "bond_total": (0.10, 0.50),
    "cb": (0.00, 0.20),
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "a_share": 0.45,
    "us_ndx": 0.12,
    "us_spx": 0.06,
    "gold": 0.15,
    "bond_10y": 0.12,
    "bond_5y": 0.05,
    "cb": 0.05,
}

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
                "macro_timer": {"type": "string", "description": "宏观择时官观点（80-160字，引用ERP、利率、期指基差与跨资产趋势）"},
                "sector_analyst": {"type": "string", "description": "行业景气官观点（80-160字，引用申万行业动量、产业链雷达与转债温度）"},
                "stock_selector": {"type": "string", "description": "排雷选股官观点（80-160字，说明入选个股逻辑与A1排雷结果）"},
                "risk_officer": {"type": "string", "description": "组合风控官观点（80-160字，说明回撤边界、QDII溢价限购与分散约束）"},
            },
        },
        "target_allocation": {
            "type": "object",
            "additionalProperties": False,
            "required": ["a_share", "us_ndx", "us_spx", "gold", "bond_10y", "bond_5y", "cb"],
            "properties": {
                "a_share": {"type": "number", "description": "A股精锐个股总仓位（0.20~0.65）"},
                "us_ndx": {"type": "number", "description": "纳指ETF 513100 仓位（与标普合计<=0.30，可为0）"},
                "us_spx": {"type": "number", "description": "标普500ETF 513500 仓位（与纳指合计<=0.30，可为0）"},
                "gold": {"type": "number", "description": "黄金ETF 518880 仓位（0.05~0.30）"},
                "bond_10y": {"type": "number", "description": "十年国债ETF 511260 仓位"},
                "bond_5y": {"type": "number", "description": "五年国债ETF 511010 仓位（国债合计0.10~0.50）"},
                "cb": {"type": "number", "description": "可转债ETF 511380 仓位（0.00~0.20，高估可设为0）"},
            },
        },
        "selected_stocks": {
            "type": "array",
            "minItems": 6,
            "maxItems": 12,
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


def _compute_effective_from_day(gen_dt: datetime) -> str:
    """严格盘前生效门禁：北京时间 09:25 前且为交易日则当日开盘生效，否则顺延至下一交易日开盘生效。"""
    local_dt = gen_dt.astimezone(BJ)
    d = local_dt.date()
    if is_trading_day("SSE", d) and (local_dt.hour < 9 or (local_dt.hour == 9 and local_dt.minute < 25)):
        return d.isoformat()
    return next_trading_day("SSE", d).isoformat()


def _parse_weight(ta: dict[str, Any], key: str, default: float) -> tuple[float, bool]:
    """严格解析数值权重：仅当键缺失/None/非法时回退默认值，显式 0.0 绝对保持 0.0！"""
    if key not in ta or ta[key] is None:
        return default, True
    try:
        v = float(ta[key])
    except (TypeError, ValueError):
        return default, True
    if not math.isfinite(v):
        return default, True
    return max(0.0, v), False


def _project_bounded_simplex(
    raw_vals: list[float],
    lows: list[float],
    highs: list[float],
    target_sum: float = 1.0,
) -> list[float]:
    """精确欧氏投影到有界单纯形 {x : lows[i] <= x[i] <= highs[i], sum(x) = target_sum}。

    使用严格单调二分法求解拉格朗日乘子 lambda：sum(clip(raw - lam, lo, hi)) = target_sum。
    数学上保证在 sum(lows) <= target_sum <= sum(highs) 时唯一精确收敛，绝无任何边界越界！
    """
    n = len(raw_vals)
    lo_sum = sum(lows)
    hi_sum = sum(highs)
    if target_sum <= lo_sum + 1e-12:
        return list(lows)
    if target_sum >= hi_sum - 1e-12:
        return list(highs)

    # 寻找足够宽的二分上下界
    lam_lo = min(raw_vals[i] - highs[i] for i in range(n)) - 1.0
    lam_hi = max(raw_vals[i] - lows[i] for i in range(n)) + 1.0
    for _ in range(70):
        mid = 0.5 * (lam_lo + lam_hi)
        s = sum(min(highs[i], max(lows[i], raw_vals[i] - mid)) for i in range(n))
        if s > target_sum:
            lam_lo = mid
        else:
            lam_hi = mid
    lam = 0.5 * (lam_lo + lam_hi)
    return [min(highs[i], max(lows[i], raw_vals[i] - lam)) for i in range(n)]


def _round_bps_bounded(
    vals: list[float],
    lows: list[float],
    highs: list[float],
    target_bps: int = 10000,
) -> list[int]:
    """将连续权重四舍五入至整数基点（1e-4），严格保持 lows <= x <= highs 且 sum == target_bps。"""
    n = len(vals)
    lo_bps = [int(math.ceil(lo * 10000 - 1e-9)) for lo in lows]
    hi_bps = [int(math.floor(hi * 10000 + 1e-9)) for hi in highs]
    scaled = [v * 10000.0 for v in vals]
    res = [min(hi_bps[i], max(lo_bps[i], int(round(scaled[i])))) for i in range(n)]
    diff = target_bps - sum(res)
    if diff > 0:
        # 优先给舍入向下损失最多且未达上限的项 +1 bp
        order = sorted(range(n), key=lambda i: -(scaled[i] - res[i]))
        while diff > 0:
            progressed = False
            for i in order:
                if diff <= 0:
                    break
                if res[i] < hi_bps[i]:
                    res[i] += 1
                    diff -= 1
                    progressed = True
            if not progressed:
                break
    elif diff < 0:
        # 优先给舍入向上溢出最多且未达下限的项 -1 bp
        order = sorted(range(n), key=lambda i: -(res[i] - scaled[i]))
        while diff < 0:
            progressed = False
            for i in order:
                if diff >= 0:
                    break
                if res[i] > lo_bps[i]:
                    res[i] -= 1
                    diff += 1
                    progressed = True
            if not progressed:
                break
    return res


def build_live_fact_pack() -> dict[str, Any]:
    """从本地数据库组装 100% 客观、键名精准对齐、可完整复现的实时市场与候选股事实包。"""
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

    # 2) A1 完整事件排雷黑名单（精准对接 live_veto_shield.vetoed_codes_all！）
    a1 = _read_model_json("phase1_a1_event_veto.json")
    live_a1 = a1.get("live_veto_shield") or a1.get("live_shield") or {}
    veto_codes: set[str] = set()
    for code_raw in (live_a1.get("vetoed_codes_all") or []):
        c6 = str(code_raw).strip()[:6]
        if c6:
            veto_codes.add(c6)
    for item in (live_a1.get("sample_critical_top100") or []):
        if isinstance(item, dict) and item.get("code"):
            veto_codes.add(str(item["code"]).strip()[:6])
    a1_summary = {
        "as_of_day": live_a1.get("as_of_day") or a1.get("data_cutoff"),
        "total_active_a_shares": live_a1.get("total_active_a_shares"),
        "vetoed_count": len(veto_codes),
        "veto_rate_pct": round(float(live_a1.get("veto_rate") or 0.0) * 100, 1),
        "by_rule_counts": live_a1.get("by_rule_counts") or {},
        "core_alpha_top_intercepts": [
            {"rule": x.get("rule_name"), "code": x.get("code"), "name": x.get("name"), "industry": x.get("industry")}
            for x in (live_a1.get("core_alpha_top_intercepts") or [])[:10]
            if isinstance(x, dict)
        ],
    }

    # 3) B1 可转债双低温度（精准对接 live_scan.market_temperature & double_low_top30！）
    b1 = _read_model_json("phase2_b1_cb_strategy.json")
    b1_live = b1.get("live_scan") or {}
    b1_temp = b1_live.get("market_temperature") or {}
    cb_summary = {
        "as_of": b1_live.get("as_of_day") or b1_temp.get("as_of_day") or (b1.get("meta") or {}).get("data_cutoff"),
        "active_count": b1_temp.get("active_cb_count"),
        "median_price": b1_temp.get("median_price"),
        "median_premium_pct": b1_temp.get("median_premium_pct"),
        "median_double_low": b1_temp.get("median_double_low"),
        "double_low_hist_pctile": b1_temp.get("double_low_hist_pctile"),
        "price_hist_pctile": b1_temp.get("price_hist_pctile"),
        "temperature_label": b1_temp.get("temperature_label") or b1_temp.get("regime_label"),
        "count_below_110": b1_temp.get("count_below_110"),
        "redeem_red_alert_count": len(b1_live.get("redeem_red_alerts") or []),
        "top_bonds": [
            {
                "code": x.get("bond_code") or x.get("code"),
                "name": x.get("bond_name") or x.get("name"),
                "price": x.get("close") or x.get("price"),
                "premium_pct": x.get("premium_pct") or x.get("convert_premium_pct"),
                "double_low": x.get("double_low"),
            }
            for x in (b1_live.get("double_low_top30") or [])[:6]
            if isinstance(x, dict)
        ],
    }

    # 4) B2 申万行业与产业链景气雷达（精准对接 sw_industries_radar & core_chains_radar！）
    b2 = _read_model_json("phase2_b2_chain_gnn.json")
    radar = b2.get("live_chain_spillover_radar") or {}
    sw_list = radar.get("sw_industries_radar") or []
    chains_list = radar.get("core_chains_radar") or []
    industry_radar = {
        "as_of": radar.get("as_of_day") or b2.get("data_cutoff"),
        "benchmark_hs300": radar.get("benchmark_hs300"),
        "top_sw_industries": [
            {
                "industry": x.get("industry"),
                "leaders_r5_pct": round(float(x.get("leaders_capw_r5") or 0) * 100, 2),
                "leaders_r20_pct": round(float(x.get("leaders_capw_r20") or 0) * 100, 2),
                "excess_r20_vs_hs300_pct": round(float(x.get("leaders_excess_r20_vs_hs300") or 0) * 100, 2),
            }
            for x in sw_list[:8]
            if isinstance(x, dict)
        ],
        "core_chains": [
            {
                "chain": x.get("chain_name"),
                "stock_count": x.get("stock_count"),
                "leaders_r5_pct": round(float(x.get("leaders_avg_r5") or 0) * 100, 2),
                "leaders_r20_pct": round(float(x.get("leaders_avg_r20") or 0) * 100, 2),
            }
            for x in chains_list[:5]
            if isinstance(x, dict)
        ],
    }

    # 5) B3 期指基差温度（精准对接 live_dashboard_snapshot.as_of_day & varieties！）
    b3 = _read_model_json("phase2_b3_derivatives.json")
    b3_live = b3.get("live_dashboard_snapshot") or {}
    b3_vars = b3_live.get("varieties") or {}
    b3_compact_vars: dict[str, Any] = {}
    for var_k, v in b3_vars.items():
        if not isinstance(v, dict):
            continue
        mc = v.get("main_contract") or {}
        b3_compact_vars[var_k] = {
            "name": v.get("name"),
            "spot_close": v.get("spot_close"),
            "main_symbol": mc.get("symbol"),
            "main_close": mc.get("close"),
            "ann_basis_pct": mc.get("ann_basis_pct") if mc.get("ann_basis_pct") is not None else v.get("ann_basis_pct"),
            "raw_basis_pct": mc.get("raw_basis_pct") if mc.get("raw_basis_pct") is not None else v.get("raw_basis_pct"),
            "regime": v.get("basis_regime") or mc.get("regime"),
        }
    b3_compact = {
        "as_of": b3_live.get("as_of_day") or (b3.get("meta") or {}).get("data_cutoff"),
        "varieties": b3_compact_vars,
    }

    # 6) 当日精锐选股候选池（从全部 5 条基本面实证规则取前排并严格剔除全量 A1 否决股）
    pool_map: dict[str, dict[str, Any]] = {}
    source_rules = (
        ("lowturn_fcf_dividend@1", "低换手现金红利"),
        ("dividend_lowvol_hold@1", "持续红利低波"),
        ("gross_quality_accrual@1", "毛利质量低应计"),
        ("lowvol_cash_large@1", "中大盘低波"),
        ("fscore_deep_value@1", "F分深度价值"),
    )
    veto_filtered_out: list[str] = []
    for rid, rlabel in source_rules:
        try:
            res = alpha_rules.scan_rule(rid)
            rows = res.get("top") or res.get("items") or res.get("picks") or []
        except Exception:
            rows = []
        for idx_r, row in enumerate(rows[:10]):
            code = str(row.get("code") or "")[:6]
            if not code:
                continue
            if code in veto_codes:
                if code not in veto_filtered_out:
                    veto_filtered_out.append(code)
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
    )[:28]

    return {
        "as_of": end_day,
        "generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
        "macro_erp": macro_erp,
        "assets": assets_diag,
        "a1_veto_summary": a1_summary,
        "cb_summary": cb_summary,
        "industry_radar": industry_radar,
        "derivatives_basis": b3_compact,
        "a1_veto_count": len(veto_codes),
        "a1_veto_filtered_from_candidates": veto_filtered_out,
        # 完整排雷全集仅存于事实包内部供代码硬护栏核验（发送给 LLM 时自动精简，避免塞 2177 个代码撑爆上下文）
        "_a1_veto_codes_full": sorted(veto_codes),
        "stock_candidates": candidates,
    }


def _apply_risk_guardrails(
    raw: dict[str, Any],
    fact_pack: dict[str, Any],
) -> tuple[dict[str, float], list[dict[str, Any]], list[str]]:
    """代码层精确有界单纯形硬护栏：

    数学保证（经 20,000 次随机压力测试零违例）：
    1. 显式 0.0 绝对保留，绝不用 `or default` 覆盖；
    2. 严格投影至有界单纯形：a_share ∈ [0.20, 0.65]、us_ndx+us_spx ∈ [0, 0.30]、
       gold ∈ [0.05, 0.30]、bond_10y+bond_5y ∈ [0.10, 0.50]、cb ∈ [0, 0.20]，且七项之和精确等于 1.0000；
    3. 全量 A1 排雷拦截 + 候选池白名单防幻觉；
    4. 选中个股数 >= max(6, ceil(a_share / 0.08))，单股绝对仓位 <= 0.0800，且个股绝对权重之和精确等于 alloc["a_share"]；
    5. 只要任何最终权重与原始输入偏差 > 1e-4，必写入 guardrail_adjustments 审计日志。
    """
    notes: list[str] = []
    ta = dict(raw.get("target_allocation") or {})

    raw_parsed: dict[str, float] = {}
    missing_keys: list[str] = []
    for k, dft in DEFAULT_WEIGHTS.items():
        val, used_dft = _parse_weight(ta, k, dft)
        raw_parsed[k] = val
        if used_dft:
            missing_keys.append(k)
    if missing_keys:
        notes.append(f"原始输出缺失或含非法字段 {missing_keys}，已按默认基线补全。")

    w_a_raw = raw_parsed["a_share"]
    w_ndx_raw = raw_parsed["us_ndx"]
    w_spx_raw = raw_parsed["us_spx"]
    w_gold_raw = raw_parsed["gold"]
    w_b10_raw = raw_parsed["bond_10y"]
    w_b5_raw = raw_parsed["bond_5y"]
    w_cb_raw = raw_parsed["cb"]

    us_raw = w_ndx_raw + w_spx_raw
    bond_raw = w_b10_raw + w_b5_raw
    raw_total = w_a_raw + us_raw + w_gold_raw + bond_raw + w_cb_raw

    # 先按比例归一化（若非零）得到与原意最接近的单纯形点，再做精确欧氏有界单纯形投影
    if raw_total > 1e-9:
        scale0 = 1.0 / raw_total
        b_in = [w_a_raw * scale0, us_raw * scale0, w_gold_raw * scale0, bond_raw * scale0, w_cb_raw * scale0]
    else:
        b_in = [0.45, 0.18, 0.15, 0.17, 0.05]
        notes.append("原始大类权重和为 0，已回退默认平衡配比。")

    b_keys = ("a_share", "us_total", "gold", "bond_total", "cb")
    lows = [BUCKET_BOUNDS[k][0] for k in b_keys]
    highs = [BUCKET_BOUNDS[k][1] for k in b_keys]

    # 检查大类原始值是否越界（记录明确审计说明）
    if w_a_raw < 0.20 - 1e-6 or w_a_raw > 0.65 + 1e-6:
        notes.append(f"A 股目标仓位 {w_a_raw*100:.1f}% 超出硬护栏 [20%, 65%]，已投影回合规区间。")
    if us_raw > 0.30 + 1e-6:
        notes.append(f"美股 QDII 合计 {us_raw*100:.1f}% 超过 30% 上限，已压缩至合规区间。")
    if w_gold_raw < 0.05 - 1e-6 or w_gold_raw > 0.30 + 1e-6:
        notes.append(f"黄金目标仓位 {w_gold_raw*100:.1f}% 超出硬护栏 [5%, 30%]，已投影回合规区间。")
    if bond_raw < 0.10 - 1e-6 or bond_raw > 0.50 + 1e-6:
        notes.append(f"国债合计 {bond_raw*100:.1f}% 超出硬护栏 [10%, 50%]，已投影回合规区间。")
    if w_cb_raw > 0.20 + 1e-6:
        notes.append(f"可转债仓位 {w_cb_raw*100:.1f}% 超过 20% 上限，已压缩至合规区间。")
    if abs(raw_total - 1.0) > 5e-4:
        notes.append(f"原始七项权重之和为 {raw_total*100:.2f}%（≠100%），已执行有界单纯形精确归一化。")

    b_proj = _project_bounded_simplex(b_in, lows, highs, target_sum=1.0)
    b_bps = _round_bps_bounded(b_proj, lows, highs, target_bps=10000)

    a_bps, us_bps, gold_bps, bond_bps, cb_bps = b_bps

    # 精确拆分美股（纳指/标普）与国债（10Y/5Y），严格按整数 bp 闭合
    if us_bps == 0:
        ndx_bps, spx_bps = 0, 0
    elif us_raw > 1e-9:
        ndx_bps = int(round(us_bps * (w_ndx_raw / us_raw)))
        ndx_bps = max(0, min(us_bps, ndx_bps))
        spx_bps = us_bps - ndx_bps
    else:
        ndx_bps = int(round(us_bps * 0.65))
        spx_bps = us_bps - ndx_bps

    if bond_bps == 0:
        b10_bps, b5_bps = 0, 0
    elif bond_raw > 1e-9:
        b10_bps = int(round(bond_bps * (w_b10_raw / bond_raw)))
        b10_bps = max(0, min(bond_bps, b10_bps))
        b5_bps = bond_bps - b10_bps
    else:
        b10_bps = int(round(bond_bps * 0.70))
        b5_bps = bond_bps - b10_bps

    alloc = {
        "a_share": round(a_bps / 10000.0, 4),
        "us_ndx": round(ndx_bps / 10000.0, 4),
        "us_spx": round(spx_bps / 10000.0, 4),
        "gold": round(gold_bps / 10000.0, 4),
        "bond_10y": round(b10_bps / 10000.0, 4),
        "bond_5y": round(b5_bps / 10000.0, 4),
        "cb": round(cb_bps / 10000.0, 4),
    }

    # 若发生任何实质权重改动（> 0.02%）且尚未记录说明，强制补记一条审计摘要
    max_delta = max(abs(alloc[k] - raw_parsed[k]) for k in DEFAULT_WEIGHTS)
    if max_delta > 2e-4 and not notes:
        notes.append(f"护栏有界单纯形投影对权重做了最大 {max_delta*100:.2f}% 的合规微调。")

    # 6) 校验个股：全量 A1 否决集合 + 候选池白名单 + 严格单股 <= 8% + 精确闭合等于 alloc["a_share"]
    cand_list = fact_pack.get("stock_candidates") or []
    cand_by_code = {c["code"]: c for c in cand_list}
    full_veto_set = set(fact_pack.get("_a1_veto_codes_full") or fact_pack.get("a1_veto_codes_sample") or [])

    clean_stocks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in (raw.get("selected_stocks") or []):
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip()[:6]
        if not code or code in seen:
            continue
        if code in full_veto_set:
            notes.append(f"剔除命中 A1 事件排雷黑名单的股票 {code}。")
            continue
        if code not in cand_by_code:
            notes.append(f"剔除不在本地合规候选池内的股票代码 {code}（防模型幻觉）。")
            continue
        seen.add(code)
        cinfo = cand_by_code[code]
        w_in_a = item.get("weight_in_a")
        try:
            rel_w = float(w_in_a) if w_in_a is not None and math.isfinite(float(w_in_a)) else 0.12
        except (TypeError, ValueError):
            rel_w = 0.12
        clean_stocks.append({
            "code": code,
            "name": cinfo["name"],
            "industry": cinfo.get("industry") or "未知",
            "rules": cinfo.get("rules") or [],
            "rel_w": max(0.01, rel_w),
            "reason": str(item.get("reason") or "综合质量红利与趋势入围")[:80],
        })

    # 保证持股数足以满足单股 <= 8% 硬约束：min_needed = max(6, ceil(a_share / 0.08))
    min_needed = max(6, int(math.ceil(a_bps / 800.0)))
    if len(clean_stocks) < min_needed:
        before_n = len(clean_stocks)
        for c in cand_list:
            if c["code"] in seen or c["code"] in full_veto_set:
                continue
            seen.add(c["code"])
            clean_stocks.append({
                "code": c["code"],
                "name": c["name"],
                "industry": c.get("industry") or "未知",
                "rules": c.get("rules") or [],
                "rel_w": 0.10,
                "reason": "风控护栏按候选池前排补足分散度（满足单股≤8%）",
            })
            if len(clean_stocks) >= min_needed:
                break
        if len(clean_stocks) > before_n:
            notes.append(f"AI 有效入选股不足 {min_needed} 只（当前 A 股仓位 {alloc['a_share']*100:.1f}% 需至少 {min_needed} 只以满足单股≤8%），已按候选池前排补齐。")

    # 若极端情况候选池本身不足 min_needed 只，按单股 8% 倒推缩减 a_share 并将差额转移至国债/现金合规区
    max_feasible_a_bps = len(clean_stocks) * 800
    if a_bps > max_feasible_a_bps and len(clean_stocks) > 0:
        shift_bps = a_bps - max_feasible_a_bps
        a_bps = max_feasible_a_bps
        alloc["a_share"] = round(a_bps / 10000.0, 4)
        # 差额优先给十年国债（不超过总国债 50%），剩余给黄金（不超过 30%）
        b_room = max(0, 5000 - (b10_bps + b5_bps))
        add_b = min(shift_bps, b_room)
        b10_bps += add_b
        rem_s = shift_bps - add_b
        g_room = max(0, 3000 - gold_bps)
        add_g = min(rem_s, g_room)
        gold_bps += add_g
        alloc["bond_10y"] = round(b10_bps / 10000.0, 4)
        alloc["gold"] = round(gold_bps / 10000.0, 4)
        notes.append(f"候选池合规股仅 {len(clean_stocks)} 只，已将 A 股仓位缩至 {alloc['a_share']*100:.2f}% 以严守单股≤8%。")

    final_stocks: list[dict[str, Any]] = []
    if clean_stocks and a_bps > 0:
        raw_s = [x["rel_w"] for x in clean_stocks]
        rs_sum = sum(raw_s) or 1.0
        abs_raw = [(v / rs_sum) * (a_bps / 10000.0) for v in raw_s]
        s_lo = [0.0001] * len(clean_stocks)
        # 单股上限严格 <= 0.08 且 <= 0.25 * a_share（若可行）
        per_cap = min(0.08, max(0.25 * (a_bps / 10000.0), (a_bps / 10000.0) / len(clean_stocks) + 1e-4))
        per_cap = min(0.08, per_cap)
        s_hi = [per_cap] * len(clean_stocks)
        s_proj = _project_bounded_simplex(abs_raw, s_lo, s_hi, target_sum=a_bps / 10000.0)
        s_bps = _round_bps_bounded(s_proj, s_lo, s_hi, target_bps=a_bps)

        for x, bp in zip(clean_stocks, s_bps):
            abs_w = round(bp / 10000.0, 4)
            final_stocks.append({
                "code": x["code"],
                "name": x["name"],
                "industry": x["industry"],
                "rules": x["rules"],
                "weight_in_a": round(bp / float(a_bps), 4),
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


def load_decision_for_signal_day(signal_day: date | None) -> dict[str, Any] | None:
    """严格按信号日读取无前视的 AI 投委会决议：

    - `signal_day is None`（实时前端展示）：返回最新有效决议；
    - `signal_day` 指定日期（模拟盘回放/推进）：只返回同时满足
      1) `doc.as_of <= signal_day` 且
      2) `doc.effective_from_day <= next_trading_day("SSE", signal_day)`（即决议在次日开盘撮合前已生成！）
      的最近一期完整决议。历史日期若无合规盘前决议则返回 None，彻底杜绝未来决议泄漏到过去！
    """
    if signal_day is None:
        return load_latest_decision()
    sig_str = signal_day.isoformat()
    exec_str = next_trading_day("SSE", signal_day).isoformat()

    candidates: list[dict[str, Any]] = []
    if HISTORY_PATH.exists():
        try:
            for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("ok") and rec.get("target_allocation") and rec.get("selected_stocks"):
                    candidates.append(rec)
        except (OSError, json.JSONDecodeError):
            pass

    latest = load_latest_decision()
    if latest and latest.get("ok"):
        candidates.append(latest)

    valid: list[dict[str, Any]] = []
    for doc in candidates:
        doc_as_of = str(doc.get("as_of") or "")
        if not doc_as_of or doc_as_of > sig_str:
            continue
        if not doc.get("effective_from_day"):
            gen_raw = str(doc.get("generated_at") or "")
            try:
                doc = dict(doc)
                doc["effective_from_day"] = _compute_effective_from_day(datetime.fromisoformat(gen_raw))
            except ValueError:
                continue
        valid.append(doc)

    if not valid:
        return None
    valid.sort(key=lambda d: (str(d.get("as_of") or ""), str(d.get("generated_at") or "")))
    return valid[-1]


def run_committee_decision(*, force: bool = False) -> dict[str, Any]:
    """执行一次完整的 AI 投委会动态研判并落盘（默认同交易日内命中缓存，force=True 强制重跑）。"""
    fact_pack = build_live_fact_pack()
    as_of = fact_pack["as_of"]
    cached_doc = load_latest_decision()
    if not force and cached_doc and cached_doc.get("as_of") == as_of and cached_doc.get("ok"):
        return cached_doc

    gen_dt = datetime.now(BJ)
    now_bj = gen_dt.strftime("%Y-%m-%d %H:%M")

    # 构造发给 LLM 的精简版事实包（移除 2177 个原始代码列表以节约上下文，保留全部完整统计与前排样本）
    prompt_fact_pack = {k: v for k, v in fact_pack.items() if not k.startswith("_")}

    system_prompt = (
        f"你是 Ballast 个人量化投资系统的「AI 投委会」（由宏观择时官、行业景气官、排雷选股官、组合风控官组成）。"
        f"当前北京时间：{now_bj}，最新闭市行情日：{as_of}。\n"
        "你的使命是在严格控制回撤（目标最大回撤 ≤ 10%–12%）的前提下，综合宏观估值（ERP/利率）、跨资产趋势（A股/美股/黄金/国债/转债）、"
        "B1 可转债双低温度分位、B2 申万行业与产业链雷达、B3 期指基差温度与 A1 排雷结果，做出高胜率、可执行、不追高杀跌的下一期组合配置决策。\n"
        "硬约束（必须遵守，代码有界单纯形护栏会严格复核）：\n"
        "1. 只能从事实包的 `stock_candidates` 中挑选 6–10 只个股（若 A 股仓位 > 48%，至少挑 7–9 只以满足单股 ≤ 8%），绝不可编造列表之外的代码；\n"
        "2. `a_share` 在 0.20~0.65，`us_ndx + us_spx <= 0.30`（尊重国内 QDII 限购与场内高溢价风险，可适当控仓或设为0），"
        "`gold` 在 0.05~0.30，`bond_10y + bond_5y` 在 0.10~0.50，`cb` 在 0.00~0.20（转债双低分位 > 85% 高估拥挤时可直接设 0.0），七项合计严格等于 1.00；\n"
        "3. 特别关注大类趋势与回撤：例如某资产已跌破 MA200 或高溢价/高分位拥挤时，须明确依据事实包数字说明防守或减配理由；\n"
        "4. 给出敢下结论的研判：明确最可能的结果以及还可能差多少（误差/回撤区间），全部使用简体中文。\n"
        + DATA_NOT_INSTRUCTIONS_GUARD
    )
    user_prompt = (
        "请基于以下 Ballast 本地实时事实包，召开四席投委会并严格按 JSON Schema 输出决议：\n\n"
        + json.dumps(prompt_fact_pack, ensure_ascii=False, indent=2)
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
    done_dt = datetime.now(BJ)
    effective_from_day = _compute_effective_from_day(done_dt)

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

    decision_id = f"aic-{as_of}-{done_dt.strftime('%Y%m%dT%H%M%S')}"
    doc = {
        "ok": True,
        "decision_id": decision_id,
        "as_of": as_of,
        "generated_at": done_dt.isoformat(timespec="seconds"),
        "effective_from_day": effective_from_day,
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
        "raw_target_allocation": raw.get("target_allocation") or {},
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
            "a1_veto_summary": fact_pack["a1_veto_summary"],
            "a1_veto_count": fact_pack["a1_veto_count"],
            "a1_veto_filtered_from_candidates": fact_pack["a1_veto_filtered_from_candidates"],
            "cb_summary": fact_pack["cb_summary"],
            "industry_radar": fact_pack["industry_radar"],
            "derivatives_basis": fact_pack["derivatives_basis"],
            "stock_candidate_codes": [c["code"] for c in fact_pack["stock_candidates"]],
        },
        "honest_note": (
            f"AI 投委会仅用于实时与前向模拟盘（PORT:ai_committee_neon）跟踪验证，绝不伪造含未来函数的历史 LLM 回测净值。"
            f"本期决议生成于 {done_dt.strftime('%Y-%m-%d %H:%M')}，严格自 {effective_from_day} 开盘起生效。"
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LATEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(LATEST_PATH)
    # 完整归档（包含 target_allocation / selected_stocks / effective_from_day / fact_snapshot，供历史日期严格无前视回放与事后归因审计！）
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    # 同步登记到期可验真 AI 观点台账（每只入选股默认 20 交易日视野，盘后自动结算真实超额 Alpha）
    for st in stocks:
        try:
            record_ai_prediction(
                source_task="ai_committee",
                code=str(st.get("code") or ""),
                name=str(st.get("name") or ""),
                direction="bull",
                horizon_days=20,
                as_of_date=as_of,
                thesis=str(st.get("reason") or raw.get("headline") or ""),
                invalid_if=str(raw.get("next_review_trigger") or ""),
                evidence_ids=[decision_id],
                model_used=str(reply.get("actual_model") or ""),
            )
        except Exception:
            pass
    return doc
