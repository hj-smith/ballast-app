"""Ballast 轻量云端公告排雷与脱敏语义打标引擎（严格锁定 `gemini-4-hydrogen` · 零泄露五层脱敏 · 原文证据锚定）。

遵循用户指令（2026-12-11 00:33：「用hydrogen吧，carbon太贵」）与第 10/12 期外部前沿调研规范：
1. 固定路由至 `task="semantic_gate"`（`antigravity / gemini-4-hydrogen-low`，绝不调用 `gemini-4-carbon`）；
2. 五层强脱敏（公司全简称/高管/子品牌 -> `[主体]`；6位代码/公告文号 -> `[代码]`；绝对年份 -> `[YYYY年]`；
   省市前缀与子公司全称剥离；大额精确金额桶化；宏观年份触发词屏蔽），防止预训练记忆泄露；
3. 多股合批（每批 10~15 只标的打包为单次 JSON Schema 调用，均摊 <2 秒/股，极省额度）；
4. 8 条硬排雷一票否决（证监会立案/退市风险/审计非标/重大违规担保/控股股东清仓减持或高质押强平/
   重大资产减值亏损预告/香港老千合股折价供股/重大停牌核查）+ 3 维正交语义评分（股东回报、资本开支纪律、隐性风险）；
5. 强制逐字校验 `evidence_quote` 原文锚定；未命中原文或接口异常时自动降级 `LLM_GATE_DEGRADED`（绝不阻断实盘调仓）。
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from invest.modules.research import llm
from invest.modules.allocation.signal_history import cutoff_at, write_json
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT

BJ = timezone(timedelta(hours=8))
CACHE_PATH = DATA_ROOT / "模型" / "semantic_gate_latest.json"

_PROVINCE_CITIES = (
    "北京|上海|深圳|广州|天津|重庆|江苏|浙江|广东|福建|山东|四川|湖北|湖南|河南|河北|"
    "安徽|江西|陕西|山西|辽宁|吉林|黑龙江|云南|贵州|广西|海南|新疆|内蒙古|甘肃|青海|宁夏|西藏|"
    "杭州|南京|苏州|无锡|宁波|厦门|青岛|大连|成都|武汉|长沙|郑州|合肥|济南|福州|西安|珠海|佛山|东莞"
)
_MACRO_TRIGGERS = re.compile(
    r"新冠|疫情|封控|中美贸易战|贸易摩擦|股灾|熔断|俄乌冲突|红海危机|美联储激进加息|国九条|924行情|9·24",
    re.I,
)
_DATE_RE = re.compile(r"(?:19|20)\d{2}[-/.年]\d{1,2}(?:[-/.月]\d{1,2}日?)?")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}\s*年?")
_CODE_RE = re.compile(r"\b(?:00|30|60|68|83|87|43|92)\d{4}\b|\b0\d{4}\.HK\b", re.I)
_DOCNO_RE = re.compile(r"〔\s*(?:19|20)\d{2}\s*〕\s*\d+\s*号|公告编号[：:]\s*[A-Za-z0-9\-—]+")
_SUBSIDIARY_RE = re.compile(
    rf"(?:{_PROVINCE_CITIES})?[\u4e00-\u9fa5A-Za-z0-9]{{1,12}}(?:控股|集团|实业|科技|电子|医药|能源|港口|投资|财务)?(?:股份)?有限公司"
)


def _bucket_amount(match: re.Match) -> str:
    val = float(match.group(1).replace(",", ""))
    unit = match.group(2)
    yi = val if unit == "亿" else val / 10000.0
    if yi >= 100.0:
        return "[超百亿级]"
    if yi >= 10.0:
        return "[十亿级]"
    if yi >= 1.0:
        return "[亿级]"
    return "[千万级以下]"


_AMOUNT_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(万|亿)\s*元")


def desensitize_text(text: str, *, code: str = "", name: str = "", bucket_amounts: bool = True) -> str:
    """五层强脱敏：剥离主体名、代码/文号、省市/子公司名、绝对年份、精确金额与宏观年份触发词。"""
    s = str(text or "").strip()
    if not s:
        return ""
    if name:
        clean_name = re.sub(r"^\*?ST", "", name.strip(), flags=re.I)
        s = s.replace(name, "[主体]")
        if len(clean_name) >= 2:
            s = s.replace(clean_name, "[主体]")
        if len(clean_name) >= 4:
            s = s.replace(clean_name[:2], "[主体]")
    if code:
        c6 = re.sub(r"\D", "", code)
        if c6:
            s = s.replace(c6, "[代码]")
    s = _DOCNO_RE.sub("[文号]", s)
    s = _CODE_RE.sub("[代码]", s)
    s = _DATE_RE.sub("[日期]", s)
    s = _YEAR_RE.sub("[当期]", s)
    s = _MACRO_TRIGGERS.sub("[外部宏观扰动]", s)
    s = _SUBSIDIARY_RE.sub("[关联实体]", s)
    s = re.sub(rf"(?:{_PROVINCE_CITIES})(?=\[主体\]|\[关联实体\])", "", s)
    if bucket_amounts:
        s = _AMOUNT_RE.sub(_bucket_amount, s)
    s = re.sub(r"(\[主体\])+", "[主体]", s)
    return s.strip()


SEMANTIC_GATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "alias": {"type": "string"},
                    "hard_veto": {"type": "boolean"},
                    "veto_rule": {"type": "string"},
                    "payout_intent": {"type": "number"},
                    "capex_discipline": {"type": "number"},
                    "risk_alert": {"type": "number"},
                    "earnings_surprise": {"type": "number"},
                    "order_momentum": {"type": "number"},
                    "governance_quality": {"type": "number"},
                    "evidence_quote": {"type": "string"},
                },
                "required": [
                    "alias",
                    "hard_veto",
                    "veto_rule",
                    "payout_intent",
                    "capex_discipline",
                    "risk_alert",
                    "earnings_surprise",
                    "order_momentum",
                    "governance_quality",
                    "evidence_quote",
                ],
            },
        }
    },
    "required": ["results"],
}


def fetch_recent_announcements(codes: list[str], *, days_back: int = 30, max_per_stock: int = 8) -> dict[str, list[dict[str, str]]]:
    """从本地 `业务.sqlite` 的 `market_announcement` 表拉取指定标的近期公告标题。"""
    if not codes or not BUSINESS_DB.exists():
        return {}
    clean_codes = [re.sub(r"\D", "", str(c)) for c in codes if re.sub(r"\D", "", str(c))]
    if not clean_codes:
        return {}
    cutoff = (datetime.now(BJ) - timedelta(days=days_back)).strftime("%Y-%m-%d")
    out: dict[str, list[dict[str, str]]] = {c: [] for c in clean_codes}
    with sqlite3.connect(str(BUSINESS_DB)) as con:
        placeholders = ",".join("?" for _ in clean_codes)
        rows = con.execute(
            f"""
            SELECT code, name, trading_date, title, category
            FROM market_announcement
            WHERE code IN ({placeholders}) AND trading_date >= ?
            ORDER BY trading_date DESC
            """,
            (*clean_codes, cutoff),
        ).fetchall()
    for code, name, tdate, title, cat in rows:
        bucket = out.setdefault(code, [])
        if len(bucket) < max_per_stock:
            bucket.append({"code": code, "name": name or "", "date": tdate or "", "title": title or "", "category": cat or ""})
    return out


def score_batch_hydrogen(
    stocks: list[dict[str, Any]],
    *,
    batch_size: int = 12,
    bucket_amounts: bool = True,
) -> dict[str, Any]:
    """调用 `gemini-4-hydrogen`（task='semantic_gate'）对已脱敏公告批量执行 8 条硬排雷 + 3 维语义评分。

    stocks 元素格式: {"code": "600519", "name": "...", "titles": ["...", ...]}
    返回: {"ok": bool, "status": "OK"|"LLM_GATE_DEGRADED", "model": str, "grounding_rate": float, "items": {...}}
    """
    active = [s for s in stocks if s.get("titles")]
    if not active:
        return {"ok": True, "status": "NO_ANNOUNCEMENTS", "model": "antigravity/gemini-4-hydrogen", "grounding_rate": 1.0, "items": {}}

    all_items: dict[str, dict[str, Any]] = {}
    total_grounded = 0
    total_scored = 0
    actual_model = "antigravity/gemini-4-hydrogen"
    total_elapsed = 0.0
    errors: list[str] = []

    for b0 in range(0, len(active), batch_size):
        chunk = active[b0 : b0 + batch_size]
        payload_list = []
        alias_map: dict[str, tuple[dict[str, Any], list[str]]] = {}
        for idx, st in enumerate(chunk, 1):
            alias = f"S{idx:02d}"
            clean_titles = [
                desensitize_text(t, code=str(st.get("code") or ""), name=str(st.get("name") or ""), bucket_amounts=bucket_amounts)
                for t in st.get("titles") or []
                if str(t or "").strip()
            ][:8]
            if not clean_titles:
                continue
            payload_list.append({"alias": alias, "titles": clean_titles})
            alias_map[alias] = (st, clean_titles)
        if not payload_list:
            continue

        prompt = (
            "你是严格遵守客观证据约束的上市公司公告排雷与语义打标引擎。\n"
            "以下是若干家已完全脱敏上市公司的近期公告标题清单（无公司名/代码/年份/精确金额）。\n"
            "严禁猜测公司身份或预测股价涨跌，仅依据输入文本逐家输出：\n"
            "1. hard_veto (bool): 仅当明确触发以下 8 条硬红线之一时为 true，常规业务/关联财务协议/一般担保续期/普通波动均为 false：\n"
            "   [R1_立案处罚] 证监会/交易所立案调查或重大行政处罚；\n"
            "   [R2_退市ST] 退市风险警示/*ST/面值退市风险；\n"
            "   [R3_审计非标] 审计机构出具保留/否定/无法表示意见或内控否定；\n"
            "   [R4_违规担保占资] 违规对外担保、大股东资金占用或重大债务违约；\n"
            "   [R5_清仓减持强平] 控股股东/实控人清仓式减持、强制平仓或司法冻结拍卖控股权；\n"
            "   [R6_巨额减值首亏] 重大商誉/资产减值或业绩预告由盈转巨亏；\n"
            "   [R7_恶意摊薄老千] 港股合股/大幅折价供股或严重摊薄控股权再融资；\n"
            "   [R8_长期停牌核查] 重大事项停牌核查或财务造假更正。\n"
            "2. veto_rule (str): 未触发写 'NONE'，触发写上述规则标签（如 'R1_立案处罚'）。\n"
            "3. payout_intent (-1.0~+1.0): 分红/注销式回购/重回报(+1) vs 定增/转债/减持摊薄(-1)，无相关写 0。\n"
            "4. capex_discipline (-1.0~+1.0): 聚焦主业稳健治理(+1) vs 激进跨界并购/频繁变更募投/高额担保(-1)，无相关写 0。\n"
            "5. risk_alert (-1.0~+1.0): 清晰稳健无风险(+1) vs 问询/诉讼/减持/担保/质押压力(-1)，无相关写 0。\n"
            "6. earnings_surprise (-1.0~+1.0): 业绩预增/超预期/盈利改善(+1) vs 业绩预减/亏损/减值(-1)，无相关写 0。\n"
            "7. order_momentum (-1.0~+1.0): 重大中标/大额合同/产能放量(+1) vs 订单取消/停产收缩(-1)，无相关写 0。\n"
            "8. governance_quality (-1.0~+1.0): 股权激励/高管增持/规范治理(+1) vs 高管频繁离职/违规/内控缺陷(-1)，无相关写 0。\n"
            "9. evidence_quote (str): 必须逐字复制输入 titles 中最关键的一条完整标题或连续子串（不少于 8 字）。\n\n"
            + json.dumps(payload_list, ensure_ascii=False)
        )

        try:
            res = llm.chat_json(
                [{"role": "user", "content": prompt}],
                task="semantic_gate",
                json_schema=SEMANTIC_GATE_SCHEMA,
                max_tokens=3200,
            )
            actual_model = str(res.get("actual_model") or actual_model)
            total_elapsed += float(res.get("elapsed_seconds") or 0.0)
            raw_data = res.get("data")
            results = raw_data if isinstance(raw_data, list) else ((raw_data or {}).get("results") or [])
            for row in results:
                if not isinstance(row, dict):
                    continue
                al = str(row.get("alias") or "")
                if al not in alias_map:
                    continue
                st, clean_titles = alias_map[al]
                code = str(st.get("code") or "")
                quote = str(row.get("evidence_quote") or "").strip()
                grounded = bool(quote and len(quote) >= 6 and any((quote in t or t in quote) for t in clean_titles))
                total_scored += 1
                total_grounded += int(grounded)
                # Strict anti-hallucination guard: an ungrounded hard_veto is NEVER allowed to veto a stock!
                raw_veto = bool(row.get("hard_veto"))
                eff_veto = raw_veto and grounded
                p_int = max(-1.0, min(1.0, float(row.get("payout_intent") or 0.0)))
                c_dis = max(-1.0, min(1.0, float(row.get("capex_discipline") or 0.0)))
                r_alt = max(-1.0, min(1.0, float(row.get("risk_alert") or 0.0)))
                e_sur = max(-1.0, min(1.0, float(row.get("earnings_surprise") or 0.0)))
                o_mom = max(-1.0, min(1.0, float(row.get("order_momentum") or 0.0)))
                g_qua = max(-1.0, min(1.0, float(row.get("governance_quality") or 0.0)))
                # Composite semantic score bounded in [-1, +1] (downstream tilt bounded to <= ±10%!)
                sem_score = round(
                    0.25 * p_int + 0.15 * c_dis + 0.25 * r_alt + 0.15 * e_sur + 0.10 * o_mom + 0.10 * g_qua, 3
                ) if grounded else 0.0
                all_items[code] = {
                    "code": code,
                    "name": str(st.get("name") or ""),
                    "hard_veto": eff_veto,
                    "raw_veto": raw_veto,
                    "veto_rule": str(row.get("veto_rule") or "NONE") if eff_veto else "NONE",
                    "payout_intent": round(p_int, 2),
                    "capex_discipline": round(c_dis, 2),
                    "risk_alert": round(r_alt, 2),
                    "earnings_surprise": round(e_sur, 2),
                    "order_momentum": round(o_mom, 2),
                    "governance_quality": round(g_qua, 2),
                    "semantic_score": sem_score,
                    "grounded": grounded,
                    "evidence_quote": quote[:120],
                    "ann_count": len(clean_titles),
                }
        except Exception as exc:
            errors.append(f"batch_{b0}: {type(exc).__name__}: {str(exc)[:180]}")

    grounding_rate = round(total_grounded / max(total_scored, 1), 4) if total_scored else 1.0
    status = "OK" if (not errors and grounding_rate >= 0.90) else "LLM_GATE_DEGRADED"
    return {
        "ok": status == "OK",
        "status": status,
        "updated_at": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
        "model": actual_model,
        "elapsed_seconds": round(total_elapsed, 2),
        "scored_count": total_scored,
        "grounding_rate": grounding_rate,
        "veto_count": sum(1 for v in all_items.values() if v.get("hard_veto")),
        "errors": errors,
        "items": all_items,
    }


def _archive_forward_semantic_parquet(result: dict[str, Any]) -> str | None:
    """将当日零穿越前向 6 维云端大模型公告语义特征永久滚存至 `std/announcements_semantic/day=YYYY-MM-DD.parquet`，供 v6 文本多模态使用。"""
    items = result.get("items") or {}
    if not items:
        return None
    import pandas as pd
    today_str = datetime.now(BJ).strftime("%Y-%m-%d")
    out_dir = DATA_ROOT / "std" / "announcements_semantic"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"day={today_str}.parquet"
    rows = []
    for code, it in items.items():
        rows.append({
            "trading_date": today_str,
            "scored_at": str(result.get("updated_at") or ""),
            "model": str(result.get("model") or ""),
            "code": str(code).zfill(6),
            "name": str(it.get("name") or ""),
            "hard_veto": bool(it.get("hard_veto")),
            "veto_rule": str(it.get("veto_rule") or "NONE"),
            "payout_intent": float(it.get("payout_intent") or 0.0),
            "capex_discipline": float(it.get("capex_discipline") or 0.0),
            "risk_alert": float(it.get("risk_alert") or 0.0),
            "earnings_surprise": float(it.get("earnings_surprise") or 0.0),
            "order_momentum": float(it.get("order_momentum") or 0.0),
            "governance_quality": float(it.get("governance_quality") or 0.0),
            "semantic_score": float(it.get("semantic_score") or 0.0),
            "grounded": bool(it.get("grounded")),
            "ann_count": int(it.get("ann_count") or 0),
            "evidence_quote": str(it.get("evidence_quote") or ""),
        })
    pd.DataFrame(rows).to_parquet(out_p, index=False)
    return str(out_p)


def run_live_gate_for_dual_v2(*, days_back: int = 30, save: bool = True) -> dict[str, Any]:
    """对二代/四代 AI 双核与自研 `JEPA-PA v2` 全部 Top-30 候选标的联合运行云端大模型公告排雷并滚存前向语义库。"""
    snap_paths = [
        DATA_ROOT / "回测" / "nn_v2_live_snapshot.json",
        DATA_ROOT / "回测" / "nn_v4_km_live_snapshot.json",
        DATA_ROOT / "回测" / "jepa_pa_v2_live_snapshot.json",
    ]
    codes: list[str] = []
    names: dict[str, str] = {}
    for sp in snap_paths:
        if not sp.exists():
            continue
        snap = json.loads(sp.read_text(encoding="utf-8"))
        models = snap.get("models") or {}
        for mk in (
            "Dual_v2_Neut_Q", "Dual_v2_Neut", "Dual_v4_KM_3SeedDet", "Dual_v4_KM_BullOnly05",
            "JEPA_NN3_Pure", "PA70_Tree_Pure", "JEPA_PA_v2_Hybrid", "JEPA_PA_v45_Hybrid",
        ):
            cands = (models.get(mk) or {}).get("top30") or (models.get(mk) or {}).get("candidates") or []
            for c in cands:
                cd = str(c.get("code") or "")
                if cd and cd not in names:
                    codes.append(cd)
                    names[cd] = str(c.get("name") or "")
    if not codes:
        return {"ok": False, "status": "LLM_GATE_DEGRADED", "error": "未找到 AI 双核实盘冻结篮子", "items": {}}
    ann_map = fetch_recent_announcements(codes, days_back=days_back, max_per_stock=8)
    stocks = [
        {"code": c, "name": names.get(c, ""), "titles": [a["title"] for a in ann_map.get(c, [])]}
        for c in codes
        if ann_map.get(c)
    ]
    result = score_batch_hydrogen(stocks, batch_size=12, bucket_amounts=True)
    result["candidate_pool_size"] = len(codes)
    result["with_announcements"] = len(stocks)
    result["days_back"] = days_back
    if save:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        archive_gate(load_latest_gate())
        archive_gate(result)
        write_json(CACHE_PATH, result)
        try:
            result["forward_parquet"] = _archive_forward_semantic_parquet(result)
        except Exception as exc:
            logging.warning("前向公告语义库写盘失败: %s", exc)
    return result


def load_latest_gate() -> dict[str, Any] | None:
    if not CACHE_PATH.exists():
        return None
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def gate_time(doc):
    if not doc or doc.get("status") != "OK" or not doc.get("updated_at"):
        return None
    value = str(doc["updated_at"])
    if len(value) < 16:
        return None
    try:
        instant = datetime.fromisoformat(value)
    except ValueError:
        return None
    return instant.astimezone(BJ) if instant.tzinfo else instant.replace(tzinfo=BJ)


def archive_gate(doc):
    instant = gate_time(doc)
    if instant is None:
        return
    path = CACHE_PATH.parent / "semantic_gate_history" / f"{instant:%Y%m%d_%H%M%S_%f}.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        write_json(path, doc)


def gate_as_of(day: date | None):
    cutoff = cutoff_at(day)
    earliest = cutoff - timedelta(days=3)
    latest = load_latest_gate()
    instant = gate_time(latest)
    if instant and earliest <= instant <= cutoff:
        return latest
    folder = CACHE_PATH.parent / "semantic_gate_history"
    for offset in range(4):
        prefix = (cutoff - timedelta(days=offset)).strftime("%Y%m%d")
        for path in sorted(folder.glob(f"{prefix}_*.json"), reverse=True):
            try:
                doc = json.loads(path.read_text(encoding="utf8"))
            except (OSError, ValueError):
                logging.exception("无法读取历史公告评分 %s", path)
                continue
            instant = gate_time(doc)
            if instant and earliest <= instant <= cutoff:
                return doc
    return None
