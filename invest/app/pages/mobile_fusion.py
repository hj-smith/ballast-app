"""手机与桌面深度融合接口（参考 Praxis 融合架构）：
连上电脑后，手机直接调用电脑的 AI 投研大脑（含 9 项本地查库/计算工具与多模态看图）、
个股实时多空辩论与即时估值、跨资产配置中心、实盘调仓指令单和风险日历雷达。
"""
from __future__ import annotations

import base64
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from invest.app import kit
from invest.app.pages.mobile import _plain, device_from_request
from invest.app.pages.mobile_portfolio import _real_accounts
from invest.platform.runtime.paths import BUSINESS_DB

router = APIRouter()


# ---------- 持久化手机-桌面共享 AI 投研对话 ----------

def _ai_db():
    conn = sqlite3.connect(BUSINESS_DB)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS mobile_ai_chat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                has_image INTEGER DEFAULT 0,
                model TEXT,
                elapsed_seconds REAL,
                tool_trace TEXT
            )
        """)
    return conn


def _load_ai_history(limit: int = 40) -> list[dict]:
    with closing(_ai_db()) as conn:
        rows = conn.execute(
            "SELECT id, created_at, role, content, has_image, model, elapsed_seconds, tool_trace "
            "FROM mobile_ai_chat ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out = []
    for r in reversed(rows):
        trace = []
        if r["tool_trace"]:
            try:
                trace = json.loads(r["tool_trace"])
            except json.JSONDecodeError:
                trace = []
        out.append({
            "id": r["id"],
            "at": r["created_at"],
            "role": r["role"],
            "content": r["content"],
            "has_image": bool(r["has_image"]),
            "model": r["model"],
            "elapsed_seconds": r["elapsed_seconds"],
            "tool_trace": trace,
        })
    return out


def _append_ai_message(role: str, content: str, *, has_image: bool = False,
                       model: str | None = None, elapsed: float | None = None,
                       tool_trace: list | None = None) -> int:
    with closing(_ai_db()) as conn, conn:
        return conn.execute(
            "INSERT INTO mobile_ai_chat (created_at, role, content, has_image, model, elapsed_seconds, tool_trace) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(kit.BJ).isoformat(timespec="seconds"),
                role,
                content,
                1 if has_image else 0,
                model,
                round(elapsed, 2) if elapsed is not None else None,
                json.dumps(tool_trace, ensure_ascii=False) if tool_trace else None,
            ),
        ).lastrowid


def _portfolio_prompt_context() -> str:
    """把桌面实盘账户、持仓、现金与当前市场温度拼成简洁上下文，供桌面 AI 自动感知。"""
    from invest.app import server
    from invest.app.pages import mobile_research as mr
    from invest.modules.portfolio import checkup

    today = server._today()
    accts = _real_accounts()
    lines = []
    total_mv = Decimal(0)
    total_cash = Decimal(0)
    for a in accts:
        try:
            res = checkup(a["account_id"], today)
        except Exception:
            continue
        cash = res["totals"]["cash"] or Decimal(0)
        total_cash += cash
        for h in res["holdings"]:
            mv = h.market_value or Decimal(0)
            total_mv += mv
            cp = (h.cost_total / h.qty) if (h.cost_total is not None and h.qty) else None
            lines.append(
                f"- {h.name}（{h.code}，{a['name']}）：数量 {h.qty}，成本 {f'{cp:.3f}' if cp is not None else '未知'}，"
                f"现价 {h.price if h.price is not None else '未知'}，市值 {mv:,.0f} 元，"
                f"盈亏 {f'{h.pnl_pct * 100:+.1f}%' if h.pnl_pct is not None else '未知'}"
            )
    header = (
        f"用户电脑实盘持仓（截至 {today.isoformat()}，总市值 {total_mv:,.0f} 元，可用现金 {total_cash:,.0f} 元）：\n"
        + ("\n".join(lines) if lines else "（电脑账本暂无实盘持仓）")
    )
    try:
        a2 = mr._model_json("phase1_a2_erp_allocation.json")
        erp = a2.get("live_erp_state") or {}
        w = a2.get("live_weights_a2_2") or {}
        if erp:
            header += (
                f"\n当前市场温度（截至 {erp.get('as_of')}）：{erp.get('temperature_band')}，"
                f"股债利差 ERP={float(erp.get('erp') or 0) * 100:.2f}%，"
                f"5年分位 {float(erp.get('erp_percentile_5y') or 0) * 100:.0f}%，"
                f"建议股票仓位 {float(w.get('stock_weight') or 0) * 100:.0f}%。"
            )
    except Exception:
        pass
    return header


@router.get("/api/m/ai/history")
def ai_history(limit: int = 40, device: dict = Depends(device_from_request)):
    from invest.modules.research import llm, tools

    try:
        label = llm.task_label("ai_debate")
    except Exception:
        label = "桌面模型"
    return _plain({
        "model_label": label,
        "tools": [{"name": k, "label": v} for k, v in tools.TOOL_LABELS.items()],
        "messages": _load_ai_history(min(max(limit, 1), 100)),
    })


@router.delete("/api/m/ai/history")
def ai_history_clear(device: dict = Depends(device_from_request)):
    with closing(_ai_db()) as conn, conn:
        conn.execute("DELETE FROM mobile_ai_chat")
    return {"ok": True}


class MobileAiChatBody(BaseModel):
    message: str
    stock_code: str = ""
    context: str = ""
    image_base64: str = ""
    use_tools: bool = True


@router.post("/api/m/ai/chat")
def ai_chat(body: MobileAiChatBody, device: dict = Depends(device_from_request)):
    """手机端直接调用电脑的 AI 投研大脑（无需手机配 API Key），支持本地 9 项查库工具与附带截图提问。"""
    from invest.modules.imports.vision import _prepare_jpeg_data_url
    from invest.modules.research import llm, tools

    q = (body.message or "").strip()
    if not q and not body.image_base64:
        raise HTTPException(400, "请输入问题或附带一张截图")

    now_bj = datetime.now(kit.BJ).strftime("%Y-%m-%d %H:%M")
    sys_parts = [
        f"你是用户个人投资研究系统 Ballast 的电脑端 AI 投研助手。当前北京时间：{now_bj}。",
        "直接用简体中文给出清晰结论、具体数字、理由与风险，不要套话，不要推诿。",
        "你可以直接调用本地投研工具查询任意股票/ETF 的最新行情、历史财报、估值、公告、全市场筛选、实证选股规则、跨资产配置方案与组合模拟盘状态。",
        _portfolio_prompt_context(),
    ]
    if body.stock_code.strip():
        try:
            prof = tools.get_stock_profile(body.stock_code.strip(), recent_bars=5)
            sys_parts.append("用户正在查看的股票事实包：\n" + json.dumps(prof, ensure_ascii=False, default=str)[:4000])
        except Exception:
            pass
    if body.context.strip():
        sys_parts.append("页面附带的补充上下文：\n" + body.context.strip()[:3000])

    # 拼装最近 10 条历史作为多轮上下文
    history = _load_ai_history(10)
    messages: list[dict] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})

    has_img = bool(body.image_base64.strip())
    if has_img:
        b64 = body.image_base64.strip()
        if "," in b64 and b64.lstrip().startswith("data:"):
            b64 = b64.split(",", 1)[1]
        data_url = _prepare_jpeg_data_url(base64.b64decode(b64))
        user_content: str | list[dict] = [
            {"type": "text", "text": q or "请分析这张投资相关截图，给出关键数字与建议。"},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    else:
        user_content = q

    messages.append({"role": "user", "content": user_content})
    _append_ai_message("user", q or "（发送了一张图片）", has_image=has_img)

    try:
        if body.use_tools:
            reply = llm.chat_with_tools(
                messages, "ai_debate", tools.TOOL_SCHEMAS, tools.execute_tool,
                max_rounds=6, max_tokens=4000,
            )
        else:
            r = llm.chat(messages, "ai_debate", max_tokens=4000)
            reply = {**r, "tool_trace": [], "rounds": 1}
    except Exception as exc:
        raise HTTPException(502, f"电脑 AI 调用失败：{exc}") from exc

    answer = (reply.get("content") or "").strip() or "（模型未返回正文）"
    trace = [
        {"name": t.get("name"), "label": t.get("label"), "summary": t.get("summary"), "ok": t.get("ok", True)}
        for t in (reply.get("tool_trace") or [])
    ]
    _append_ai_message(
        "assistant", answer,
        model=reply.get("actual_model"),
        elapsed=reply.get("elapsed_seconds"),
        tool_trace=trace,
    )
    return _plain({
        "reply": answer,
        "model": reply.get("actual_model"),
        "elapsed_seconds": round(float(reply.get("elapsed_seconds") or 0), 2),
        "tool_trace": trace,
        "messages": _load_ai_history(40),
    })


# ---------- 个股深度：即时 AI 多空辩论、即时估值、财报摘要 ----------

class DebateBody(BaseModel):
    mode: str = "quick"


@router.post("/api/m/stock/{code}/debate")
def stock_debate_run(code: str, body: DebateBody, device: dict = Depends(device_from_request)):
    """手机端一键发起电脑 AI 多空辩论并入库。"""
    from invest.modules.research import multi_agent

    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    mode = "deep" if body.mode == "deep" else "quick"
    try:
        facts = multi_agent.build_fact_pack(sec)
        out = multi_agent.run_debate(facts, mode)
    except Exception as exc:
        raise HTTPException(502, f"AI 辩论失败：{exc}") from exc
    texts = lambda items: [i["text"] if isinstance(i, dict) else str(i) for i in (items or [])]
    return _plain({
        "at": datetime.now(kit.BJ).strftime("%Y-%m-%d %H:%M"),
        "verdict": out.get("verdict"),
        "reasons": texts(out.get("reasons")),
        "bull": texts(out.get("bull")),
        "bear": texts(out.get("bear")),
    })


@router.post("/api/m/stock/{code}/revalue")
def stock_revalue(code: str, device: dict = Depends(device_from_request)):
    """按最新估值模型参数（A股 ERP 6%）即时重算该股估值并返回结果。"""
    from invest.app.pages.mobile_research import _stock_valuation
    from invest.modules.valuation.company import value_company

    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    try:
        value_company(sec["security_id"], kit.today())
    except Exception as exc:
        raise HTTPException(500, f"重算估值失败：{exc}") from exc
    adjust = "none" if sec["instrument_type"] in kit.LISTED_FUND_DAILY else "qfq"
    bars = kit.daily_bars(sec["security_id"], adjust=adjust)
    close = float(bars["close"].iloc[-1]) if len(bars) else None
    return _plain({"valuation": _stock_valuation(sec, close)})


@router.get("/api/m/stock/{code}/financials")
def stock_financials(code: str, device: dict = Depends(device_from_request)):
    """个股核心财务与风险摘要（来自电脑本地财报库）。"""
    from invest.modules.research import tools

    try:
        prof = tools.get_stock_profile(code, recent_bars=0)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _plain({
        "security": prof.get("security"),
        "as_of": prof.get("as_of"),
        "market": prof.get("market"),
        "dividend_yield": prof.get("dividend_yield"),
        "financials": prof.get("financials"),
        "risk": prof.get("risk"),
    })


# ---------- 跨资产配置中心（与桌面 /allocation 同源） ----------

MOBILE_SCHEMES = (
    "core_band_rebal",
    "erp_gravity_balanced",
    "quadrant_permanent",
    "hrp_graph_12y",
    "core_aggressive",
)


@router.get("/api/m/allocation")
def mobile_allocation(
    scheme: str = "core_band_rebal",
    capital: float = 500000.0,
    mode: str = "etf",
    concise: str = "top5",
    device: dict = Depends(device_from_request),
):
    from invest.app.pages import allocation as alloc_page
    from invest.modules.allocation import engine as alloc

    scheme_id = scheme if scheme in alloc.SCHEMES else "core_band_rebal"
    cap = max(1000.0, float(capital or 500000.0))
    data = alloc_page._allocation(scheme_id, cap)
    concise_key = concise if concise in alloc_page.CONCISE_MODES else "top5"
    data = alloc_page._apply_concise(data, concise_key)
    feeders = alloc_page._etf_feeders(data.get("etf_rows") or [], "A") if mode == "otc" else {}

    schemes_list = []
    for sid in MOBILE_SCHEMES:
        info = alloc.SCHEMES.get(sid)
        if not info:
            continue
        schemes_list.append({
            "id": sid,
            "short": info.get("short") or info.get("name"),
            "category": info.get("category"),
            "forward_expect": info.get("forward_expect"),
        })

    etf_items = []
    for row in data.get("etf_rows") or []:
        f = feeders.get(row.get("code"))
        etf_items.append({
            "code": f["code"] if f else row.get("code"),
            "name": (f["name"] if f else None) or row.get("name"),
            "role": row.get("role") or row.get("bucket") or row.get("category"),
            "weight": row.get("weight"),
            "amount": row.get("target_amount") if row.get("target_amount") is not None else (
                cap * float(row.get("weight") or 0)
            ),
            "price": row.get("price") or row.get("close"),
            "shares": row.get("shares"),
            "feeder_label": f["label"] if f else None,
        })

    stock_items = []
    for row in (data.get("stock_picks") or [])[:15]:
        stock_items.append({
            "code": row.get("code"),
            "name": row.get("name"),
            "industry": row.get("industry"),
            "weight": row.get("weight"),
            "amount": row.get("target_amount") if row.get("target_amount") is not None else (
                cap * float(row.get("weight") or 0)
            ),
            "price": row.get("close") or row.get("price"),
            "shares": row.get("shares"),
            "rule": row.get("rule_label") or row.get("rule"),
        })

    sc = data.get("scheme") or {}
    return _plain({
        "scheme_id": scheme_id,
        "scheme": {
            "name": sc.get("name"),
            "short": sc.get("short"),
            "desc": sc.get("desc"),
            "forward_expect": sc.get("forward_expect"),
            "metrics_11y": sc.get("metrics_11y"),
        },
        "as_of": data.get("as_of"),
        "capital": cap,
        "mode": "otc" if mode == "otc" else "etf",
        "concise": concise_key,
        "stock_weight": data.get("stock_weight"),
        "schemes": schemes_list,
        "buckets": [
            {"name": r.get("name"), "role": r.get("role"), "weight": r.get("weight"),
             "amount": cap * float(r.get("weight") or 0), "note": r.get("note")}
            for r in (data.get("rows") or [])
        ],
        "etf_rows": etf_items,
        "stock_picks": stock_items,
        "erp_gravity": data.get("erp_gravity"),
        "risk_gauge": data.get("risk_gauge"),
    })


# ---------- 实盘差额调仓指令（与桌面 /rebalance 同源） ----------

@router.get("/api/m/portfolio/rebalance")
def mobile_rebalance(
    account: str = "",
    extra_cash: float = 0.0,
    scheme: str = "core_band_rebal",
    incremental_only: bool = False,
    rotate_stocks: bool = False,
    tranches: int = 1,
    device: dict = Depends(device_from_request),
):
    from invest.modules.portfolio import rebalance_diff as rd

    accts = _real_accounts()
    if not accts:
        return _plain({"has_real_account": False, "message": "电脑账本里还没有实盘持仓，先在「持仓」页导入后再生成调仓单。"})
    source_id = account if account and any(a["account_id"] == account for a in accts) else "ALL"
    try:
        plan = rd.generate_rebalance_plan(
            source_mode="real",
            source_id=source_id,
            strategy_key=f"alloc:{scheme}",
            extra_cash=float(extra_cash or 0.0),
            incremental_only=bool(incremental_only),
            rotate_stocks=bool(rotate_stocks),
            tranches=max(1, min(12, int(tranches or 1))),
        )
    except Exception as exc:
        raise HTTPException(500, f"生成调仓方案失败：{exc}") from exc

    def _norm_order(side: str, o: dict) -> dict:
        itype = str(o.get("instrument_type") or "")
        unit = "克" if itype == "GOLD_ACCUM" else ("份" if itype in ("ETF", "OTC_FUND") else "股")
        raw_qty = o.get("trade_qty")
        if raw_qty is not None:
            fq = float(raw_qty)
            qty_out = round(fq, 4) if itype == "GOLD_ACCUM" else (round(fq, 2) if itype == "OTC_FUND" else int(round(fq)))
        else:
            qty_out = None
        return {
            "side": side,
            "account": o.get("account_id"),
            "code": o.get("code"),
            "name": o.get("name"),
            "instrument_type": itype,
            "unit": unit,
            "qty": qty_out,
            "amount": round(float(o["trade_amount"]), 2) if o.get("trade_amount") is not None else None,
            "price": o.get("price"),
            "fee": o.get("fee"),
            "current_weight": o.get("current_weight"),
            "target_weight": o.get("target_weight"),
            "reason": o.get("reason") or o.get("source") or "",
        }

    sells = [_norm_order("SELL", o) for o in (plan.get("sell_orders") or [])]
    buys = [_norm_order("BUY", o) for o in (plan.get("buy_orders") or [])]
    orders = (sells + buys)[:160]

    meta = plan.get("strategy_meta") or {}
    return _plain({
        "has_real_account": True,
        "source_id": source_id,
        "source_label": plan.get("source_label"),
        "scheme": scheme,
        "scheme_name": meta.get("name") or meta.get("full_name") or scheme,
        "scheme_expect": meta.get("forward_expect"),
        "incremental_only": bool(plan.get("incremental_only")),
        "rotate_stocks": bool(rotate_stocks),
        "tranches": max(1, min(12, int(tranches or 1))),
        "tranche_info": plan.get("tranche_info"),
        "as_of": plan.get("as_of"),
        "exec_day": plan.get("exec_day"),
        "totals": plan.get("summary") or plan.get("totals"),
        "band_status": plan.get("band_status"),
        "bucket_diffs": plan.get("class_compare") or [],
        "sell_orders": sells[:80],
        "buy_orders": buys[:80],
        "orders": orders,
        "notes": (plan.get("warnings") or [])[:10],
    })


# ---------- 事件日历与风险雷达 ----------

@router.get("/api/m/radar")
def mobile_radar(device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.app.pages import mobile_research as mr, stock_events
    from invest.modules.portfolio import checkup

    today = server._today()
    accts = _real_accounts()
    held_codes: dict[str, str] = {}
    for a in accts:
        try:
            res = checkup(a["account_id"], today)
            for h in res["holdings"]:
                if h.code:
                    held_codes[h.code] = h.name
        except Exception:
            continue

    disclosures = kit.cached("research-disclosures", 300, stock_events._disclosure_index)
    since = today - timedelta(days=60)
    holding_alerts = []
    for code, name in held_codes.items():
        for r in disclosures.get(code, []):
            if r["day"] >= since and r["flags"]:
                holding_alerts.append({
                    "code": code, "name": name, "day": str(r["day"]),
                    "title": r["title"], "flags": r["flags"], "url": r["url"],
                })
    holding_alerts.sort(key=lambda x: x["day"], reverse=True)

    a1 = mr._model_json("phase1_a1_event_veto.json")
    shield = a1.get("live_veto_shield") or {}
    b1 = (mr._model_json("phase2_b1_cb_strategy.json").get("live_scan") or {})
    status = server._data_status()

    return _plain({
        "as_of": str(today),
        "holding_count": len(held_codes),
        "holding_alerts": holding_alerts[:20],
        "veto_shield": {
            "as_of": shield.get("as_of_day"),
            "vetoed": shield.get("vetoed_count"),
            "total": shield.get("total_active_a_shares"),
        },
        "cb_redeem_alerts": (b1.get("redeem_red_alerts") or [])[:10],
        "data_health": {
            "bars_last": status.get("bars_last"),
            "scan_last": status.get("scan_last"),
            "job_date": status.get("job_date"),
            "job_status_label": status.get("job_status_label"),
            "alerts": status.get("health_alerts") or [],
            "steps": status.get("research_steps") or [],
        },
    })
