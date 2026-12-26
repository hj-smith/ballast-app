"""手机与桌面深度融合接口（参考 Praxis 融合架构）：
连上电脑后，手机直接调用电脑的 AI 投研大脑（含 9 项本地查库/计算工具与多模态看图）、
个股实时多空辩论与即时估值、跨资产配置中心、实盘调仓指令单和风险日历雷达。
"""
from __future__ import annotations

import base64
import json
import queue
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from invest.app import kit
from invest.app.pages.mobile import _plain, device_from_request
from invest.app.pages.mobile_portfolio import _real_accounts
from invest.modules.allocation.engine import DEFAULT_SCHEME
from invest.modules.allocation.signal_history import SignalUnavailable
from invest.modules.data.etf_premium import etf_quote, last_closed_session
from invest.modules.portfolio import rebalance_diff as rd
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
    failed_accounts = []
    total_mv = Decimal(0)
    total_cash = Decimal(0)
    for a in accts:
        try:
            res = checkup(a["account_id"], today)
        except Exception as exc:
            failed_accounts.append(f"{a['name']}（{type(exc).__name__}: {exc}）")
            continue
        cash = res["totals"]["cash"] or Decimal(0)
        total_cash += cash
        for h in res["holdings"]:
            mv = h.market_value or Decimal(0)
            total_mv += mv
            cp = (h.cost_total / h.qty) if (h.cost_total is not None and h.qty) else None
            lines.append(
                f"- {h.name}（{h.code}，{a['name']}）：数量 {h.qty}，成本 {f'{cp:.3f}' if cp is not None else '未知'}，"
                f"现价 {h.price if h.price is not None else '未知'}，市值 {f'{mv:,.0f} 元' if h.market_value is not None else '缺价未知'}，"
                f"盈亏 {f'{h.pnl_pct * 100:+.1f}%' if h.pnl_pct is not None else '未知'}"
            )
    if failed_accounts:
        summary_line = (
            f"用户电脑实盘持仓（截至 {today.isoformat()}，已读取账户合计市值 {total_mv:,.0f} 元，可用现金 {total_cash:,.0f} 元；"
            f"注意以下账户读取失败未计入，不能视为空仓：{'；'.join(failed_accounts)}）：\n"
        )
    else:
        summary_line = (
            f"用户电脑实盘持仓（截至 {today.isoformat()}，总市值 {total_mv:,.0f} 元，可用现金 {total_cash:,.0f} 元）：\n"
        )
    body_text = "\n".join(lines) if lines else ("（存在未读取成功的账户，真实持仓未知）" if failed_accounts else "（电脑账本暂无实盘持仓）")
    header = summary_line + body_text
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
    from invest.modules.research.cli_sessions import DEFAULT_SESSION_STORE

    with closing(_ai_db()) as conn, conn:
        conn.execute("DELETE FROM mobile_ai_chat")
    DEFAULT_SESSION_STORE.delete("antigravity", "mobile_ai_chat")
    DEFAULT_SESSION_STORE.delete("claude-code", "mobile_ai_chat")
    return {"ok": True}


class MobileAiChatBody(BaseModel):
    message: str
    stock_code: str = ""
    context: str = ""
    image_base64: str = ""
    use_tools: bool = True


def _build_mobile_ai_messages(body: MobileAiChatBody) -> tuple[list[dict], str, bool]:
    from invest.modules.imports.vision import _prepare_jpeg_data_url
    from invest.modules.research import tools

    q = (body.message or "").strip()
    if not q and not body.image_base64:
        raise HTTPException(400, "请输入问题或附带一张截图")

    now_bj = datetime.now(kit.BJ).strftime("%Y-%m-%d %H:%M")
    sys_parts = [
        f"你是用户个人投资研究系统 Ballast 的电脑端 AI 投研助手。当前北京时间：{now_bj}。",
        "直接用简体中文给出清晰结论、具体数字、理由与风险，不要套话，不要推诿。",
        "你可以直接调用本地投研工具查询任意股票/ETF 的最新行情、历史财报、估值、公告、全市场筛选、实证选股规则、跨资产配置方案与组合模拟盘状态。",
        "如果上下文中已经附带了目标股票的事实包与体检摘要，请优先直接使用这些事实，仅在需要补充同行对比、选股规则状态或深层财务明细时再按需调用工具，避免重复查询已有基础信息。",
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
    return messages, q, has_img


@router.post("/api/m/ai/chat")
def ai_chat(body: MobileAiChatBody, device: dict = Depends(device_from_request)):
    """手机端直接调用电脑的 AI 投研大脑（无需手机配 API Key），支持本地 9 项查库工具与附带截图提问。"""
    from invest.modules.research import llm, tools

    messages, q, has_img = _build_mobile_ai_messages(body)
    _append_ai_message("user", q or "（发送了一张图片）", has_image=has_img)

    try:
        if body.use_tools:
            reply = llm.chat_with_tools(
                messages, "ai_debate", tools.TOOL_SCHEMAS, tools.execute_tool,
                max_rounds=6, max_tokens=4000, session_key="mobile_ai_chat",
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


@router.post("/api/m/ai/chat/stream")
def ai_chat_stream(body: MobileAiChatBody, device: dict = Depends(device_from_request)):
    """SSE 流式 AI 投研对话（对齐 Praxis 流式事件 + 心跳保活，避免长推理被反代或移动网络空闲断连）。"""
    from invest.modules.research import llm, tools

    messages, q, has_img = _build_mobile_ai_messages(body)
    _append_ai_message("user", q or "（发送了一张图片）", has_image=has_img)

    ev_queue: queue.Queue[dict | None] = queue.Queue()

    def _on_event(ev: dict) -> None:
        ev_queue.put(ev)

    def _worker() -> None:
        try:
            ev_queue.put({"type": "status", "message": "正在启动电脑 AI 投研引擎…"})
            if body.use_tools:
                reply = llm.chat_with_tools(
                    messages, "ai_debate", tools.TOOL_SCHEMAS, tools.execute_tool,
                    max_rounds=6, max_tokens=4000, session_key="mobile_ai_chat", on_event=_on_event,
                )
            else:
                r = llm.chat(messages, "ai_debate", max_tokens=4000)
                reply = {**r, "tool_trace": [], "rounds": 1}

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
            ev_queue.put({
                "type": "done",
                "payload": _plain({
                    "reply": answer,
                    "model": reply.get("actual_model"),
                    "elapsed_seconds": round(float(reply.get("elapsed_seconds") or 0), 2),
                    "tool_trace": trace,
                    "messages": _load_ai_history(40),
                }),
            })
        except Exception as exc:
            ev_queue.put({"type": "error", "message": f"电脑 AI 调用失败：{exc}"})
        finally:
            ev_queue.put(None)

    threading.Thread(target=_worker, name="ballast-ai-stream", daemon=True).start()

    def _sse():
        while True:
            try:
                item = ev_queue.get(timeout=8.0)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                break
            etype = item.get("type") or "message"
            yield f"event: {etype}\ndata: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------- 个股深度：即时 AI 多空辩论、即时估值、财报摘要 ----------

class DebateBody(BaseModel):
    mode: str = "quick"


@router.get("/api/m/ai/committee")
def ai_committee_latest(device: dict = Depends(device_from_request)):
    """获取最新一期 AI 投委会（默认官方 Antigravity Neon）动态决议与前向模拟盘状态。"""
    from invest.modules.research import ai_committee, llm
    from invest.modules.simulation import portfolio_paper

    doc = ai_committee.load_latest_decision()
    paper_summary = None
    try:
        items = portfolio_paper.list_portfolios()
        for it in items:
            if it.get("account_id") == "PORT:ai_committee_neon":
                paper_summary = it
                break
    except Exception:
        pass
    try:
        model_label = llm.task_label("ai_committee")
    except Exception:
        model_label = "Antigravity · gemini-4-neon"
    return _plain({
        "model_label": model_label,
        "has_decision": bool(doc and doc.get("ok")),
        "decision": doc,
        "paper_portfolio": paper_summary,
    })


@router.post("/api/m/ai/committee/run")
def ai_committee_run(force: bool = True, device: dict = Depends(device_from_request)):
    """立即召开一轮 AI 投委会（Antigravity Neon），基于本地最新数据重算目标仓位与代表股。"""
    from invest.modules.research import ai_committee

    try:
        doc = ai_committee.run_committee_decision(force=force)
    except Exception as exc:
        raise HTTPException(502, f"AI 投委会调用失败：{exc}") from exc
    return _plain({"ok": True, "decision": doc})


@router.post("/api/m/stock/{code}/debate")
def stock_debate_run(code: str, body: DebateBody, device: dict = Depends(device_from_request)):
    """手机端一键发起电脑 AI 多空辩论并入库。"""
    from invest.modules.research import multi_agent

    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    mode = "full" if body.mode in ("deep", "full") else "quick"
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
        "counter": out.get("counter") or "",
        "blind_spots": texts(out.get("blind_spots")),
        "change_mind": texts(out.get("change_mind")),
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
    raw_dy = prof.get("dividend_yield")
    dy_val = raw_dy.get("value") if isinstance(raw_dy, dict) else raw_dy
    return _plain({
        "security": prof.get("security"),
        "as_of": prof.get("as_of"),
        "market": prof.get("market"),
        "dividend_yield": dy_val,
        "dividend_yield_detail": raw_dy if isinstance(raw_dy, dict) else None,
        "financials": prof.get("financials"),
        "risk": prof.get("risk"),
    })


# ---------- 跨资产配置中心（与桌面 /allocation 同源） ----------

def _all_scheme_ids() -> list[str]:
    """单一真相源：所有移动端方案列表与排行榜均直接派生自 engine.SCHEMES，绝不另起硬编码清单。"""
    from invest.modules.allocation import engine as alloc
    return list(alloc.SCHEMES.keys())


def _scheme_display_meta(sid: str, sc: dict) -> tuple[str, str | None]:
    """根据单一真相源 SCHEMES 生成准确的年化口径标签与顶部横幅，避免前端硬编码错配。"""
    from invest.modules.allocation import fund_portfolios

    period = str(sc.get("period_label") or "")
    if sid in fund_portfolios.CATALOG or sc.get("category") == "双轨与风险预算":
        return period + "年化", sc.get("desc") or sc.get("description")
    if sid == "ballast_alpha_max":
        return (
            "10 年年化",
            "Alpha-Max 单独配置 A 股 56.5%、纳指 20%、标普 8.5%、黄金 15%。当前 A 股目标为一组 20 只，每个行业最多 4 只。",
        )
    if sid in ("dual_track_5050_vb4", "dual_track_7030_vb4"):
        ratio_txt = "50% 防御 + 50% 进取" if sid == "dual_track_5050_vb4" else "70% 防御 + 30% 进取"
        return (
            "10 年年化",
            f"【双长老放行 · 双轨 20 股全合单】{ratio_txt}（P-VM30[ValBoom4] × Alpha-Max），全账户自动跨轨轧差合并为 1 套 20 只大蓝筹 + 5 只 ETF（零对敲、免 100 万分篮碎股拖累），可直接用于「持仓回测对比」与「一键差额调仓」。",
        )
    if sid == "dual_track_5050_v2":
        return "10 年年化", sc["desc"]
    if sid == "p_vm30_dual_ai_v2":
        return (
            "11.4 年年化",
            "【19 年双审防御主力】保留 P-VM30 跨资产波管外壳（回撤 −10% 档），A 股核心腿由 50% 六模深度学习集成 + 50% 全行业四支柱中大盘 30 股构成（单行业≤4、零微盘）。",
        )
    if sid == "p_vm30_dual_ai_v4_km":
        return (
            "11.4 年年化",
            "【19 年双审平行前向】保留 P-VM30 波管外壳，A 股核心腿采用 52 特征 Kronos-small K 线嵌入 + 完整 MASTER + 3 种子 TabICLv2 + 四支柱 + 单参数牛市上行 Beta（+5%，防守态自动归零），483 亿蓝筹零微盘。",
        )
    if sid == "hk_connect_v2_lowbeta":
        return (
            "11.4 年税后",
            "【零 QDII 港股研究可选腿】港股通 2.0 双桶低 Beta（9 只 0% 税注销式回购成长 + 6 只高 FCF 红利，已实扣 H 股 20% / 红筹 28% 红利税，15 股实盘门槛约 35 万元），0 占用 30% QDII 红线。",
        )
    if sid in ("p_vm30_allsec30", "lvbap30_allsec30"):
        return (
            "20.6 年年化",
            "【20.6 年双盲审 ETF×个股融合】保留 P-VM30/LVBAP-30 跨资产波管风控外壳，A 股核心腿直连全行业四维多因子 30 股（AllSec-Int30，剔除后 30% 微盘壳股、申万行业内中性化、季频低换手）。",
        )
    if "20.8" in period:
        return ("20.8 年年化", None)
    if "20.6" in period or "20." in period:
        return ("20.6 年年化", None)
    if "19 年" in period:
        return ("19 年年化", None)
    if "11.4" in period:
        return ("11.4 年年化", None)
    return ("11 年年化", None)


def _yearly_from_series(dates: list[str], nav: list[float]) -> dict[int, float]:
    out: dict[int, float] = {}
    if not dates or len(dates) != len(nav):
        return out
    prev_end_nav: float | None = None
    cur_year: int | None = None
    first_nav_in_year: float | None = None
    last_nav_in_year: float | None = None
    for d, v in zip(dates, nav):
        if v is None or v <= 0:
            continue
        yr = int(d[:4])
        if cur_year is None:
            cur_year = yr
            first_nav_in_year = v
            last_nav_in_year = v
        elif yr != cur_year:
            base = prev_end_nav if (prev_end_nav and prev_end_nav > 0) else first_nav_in_year
            if base and base > 0 and last_nav_in_year is not None:
                out[cur_year] = round(last_nav_in_year / base - 1.0, 4)
            prev_end_nav = last_nav_in_year
            cur_year = yr
            first_nav_in_year = v
            last_nav_in_year = v
        else:
            last_nav_in_year = v
    if cur_year is not None and last_nav_in_year is not None:
        base = prev_end_nav if (prev_end_nav and prev_end_nav > 0) else first_nav_in_year
        if base and base > 0:
            out[cur_year] = round(last_nav_in_year / base - 1.0, 4)
    return out


def _allocation_backtest_pack(scheme_id: str, capital=1000000) -> tuple[dict | None, list[dict], list[dict]]:
    """曲线保留完整历史，排行分别按场内起点和最长历史重新归一。"""
    from invest.modules.allocation import engine as alloc
    from invest.modules.backtest import multi_year
    from invest.modules.portfolio import holdings_backtest as hb

    def _load():
        if not multi_year.CURVES_JSON_PATH.is_file():
            return None
        from invest.modules.backtest import long_horizon
        data = multi_year.for_capital(multi_year.load_multi_year_data(rebuild_if_missing=False), capital)
        erp = hb._erp_reference()
        lh = long_horizon.load_long_horizon_20y(rebuild_if_missing=False)
        return data, erp, lh

    sig = multi_year.backtest_cache_sig()
    packed = kit.cached(("mobile-alloc-my-curves-v6", alloc.fund_portfolios.tier(capital), sig), 300, _load)
    if not packed:
        return None, [], []
    data, erp, lh = packed
    dates_all = list(data.get("dates") or [])
    by_id = {s["id"]: s for s in (data.get("strategies") or [])}
    lh_dates = list(lh.get("dates") or []) if lh else []
    lh_strats = (lh.get("strategies") or {}) if lh else {}
    bench_id = (data.get("meta") or {}).get("benchmark_id") or "benchmark_hs300"
    bench = by_id.get(bench_id)
    if not bench or not dates_all:
        return None, [], []
    bench_map = dict(zip(dates_all, bench.get("nav") or []))

    def _get_series(sid: str) -> tuple[list[str], list[float], dict]:
        if sid == "erp_gravity_balanced" and erp is not None:
            e_dates, e_strat = erp
            return list(e_dates), list(e_strat.get("nav") or []), e_strat
        st = by_id.get(sid)
        if st:
            return dates_all, list(st.get("nav") or []), st
        lst = lh_strats.get(sid)
        if lst and lh_dates:
            return lh_dates, list(lst.get("nav") or []), lst
        return [], [], {}

    scheme_ids = _all_scheme_ids()

    def _build_compare(use_lh: bool) -> list[dict]:
        rows: list[dict] = []
        long_benchmark = dict(zip(lh_dates, (lh_strats.get("benchmark_hs300") or {}).get("nav") or []))
        splice = ((lh or {}).get("meta") or {}).get("splice_date") or "2015-07-01"
        for sid in scheme_ids:
            start = alloc.fund_portfolios.SWITCH if sid in alloc.fund_portfolios.CATALOG else splice
            extended = lh_strats.get(sid)
            if use_lh and extended and long_benchmark and len(extended.get("nav") or []) == len(lh_dates):
                s_dates, s_nav, st = lh_dates, extended["nav"], extended
                benchmark = long_benchmark
            else:
                s_dates, s_nav, st = _get_series(sid)
                benchmark = bench_map
            if len(s_dates) < 2 or len(s_nav) != len(s_dates):
                continue
            paired = [(d, float(value), float(benchmark[d])) for d, value in zip(s_dates, s_nav)
                      if (use_lh or d >= start) and value and benchmark.get(d)]
            if len(paired) < 2:
                continue
            p_dates = [x[0] for x in paired]
            p_nav = [x[1] / paired[0][1] for x in paired]
            p_bench = [x[2] / paired[0][2] for x in paired]
            m = multi_year.compute_interval_metrics(p_dates, p_nav, p_bench, rf=0.02)
            yrs = sorted({int(d[:4]) for d in p_dates})
            _, win_yrs = multi_year.compute_yearly_returns(p_dates, p_nav, yrs)
            info = alloc.SCHEMES.get(sid) or {}
            rows.append({
                "id": sid,
                "short": info.get("short") or st.get("name") or sid,
                "category": info.get("category") or "",
                "style": info.get("style") or "",
                "cagr": m.get("cagr"),
                "total_return": m.get("total_return"),
                "max_dd": m.get("max_dd"),
                "sharpe": m.get("sharpe"),
                "win_years": win_yrs,
                "start_date": p_dates[0],
                "end_date": p_dates[-1],
                "horizon_source": "proxy" if p_dates[0] < start else "history" if use_lh or p_dates[0] > start else "real",
            })
        return rows

    compare_rows_11y = _build_compare(False)
    compare_rows_20y = _build_compare(True)

    # 折线图优先使用 20.8 年全周期（2006-03 起，2015-07 后严格衔接实盘 ETF 口径），让手机端自由滑块可直达 2008 危机
    splice_date = None
    disclosure = None
    if lh and scheme_id in (lh.get("strategies") or {}) and "benchmark_hs300" in lh["strategies"]:
        s_dates = list(lh["dates"])
        s_nav = list(lh["strategies"][scheme_id]["nav"])
        b_map_use = dict(zip(s_dates, lh["strategies"]["benchmark_hs300"]["nav"]))
        splice_date = (lh.get("meta") or {}).get("splice_date")
        disclosure = (lh.get("meta") or {}).get("disclosure")
    else:
        s_dates, s_nav, st = _get_series(scheme_id)
        b_map_use = bench_map
        if scheme_id in alloc.fund_portfolios.CATALOG:
            splice_date = None if scheme_id in alloc.fund_portfolios.LEARNED else alloc.fund_portfolios.SWITCH
            disclosure = alloc.fund_portfolios.basis(scheme_id, capital)
    bt_out = None
    if len(s_dates) >= 2 and len(s_nav) == len(s_dates):
        paired = [(d, float(v), float(b_map_use[d])) for d, v in zip(s_dates, s_nav) if d in b_map_use and v and b_map_use[d]]
        if len(paired) >= 2:
            p_dates = [x[0] for x in paired]
            p_nav = [x[1] / paired[0][1] for x in paired]
            p_bench = [x[2] / paired[0][2] for x in paired]
            m_s = multi_year.compute_interval_metrics(p_dates, p_nav, p_bench, rf=0.02)
            m_b = multi_year.compute_interval_metrics(p_dates, p_bench, p_bench, rf=0.02)
            y_s = _yearly_from_series(p_dates, p_nav)
            y_b = _yearly_from_series(p_dates, p_bench)
            yrs = sorted(set(y_s.keys()) | set(y_b.keys()))
            _, win_s = multi_year.compute_yearly_returns(p_dates, p_nav, yrs)
            _, win_b = multi_year.compute_yearly_returns(p_dates, p_bench, yrs)
            bt_out = {
                "start_date": p_dates[0],
                "end_date": p_dates[-1],
                "splice_date": splice_date,
                "disclosure": disclosure,
                "dates": p_dates,
                "scheme_nav": [round(v, 4) for v in p_nav],
                "bench_nav": [round(v, 4) for v in p_bench],
                "scheme_metrics": {
                    "cagr": m_s.get("cagr"), "total_return": m_s.get("total_return"),
                    "max_dd": m_s.get("max_dd"), "sharpe": m_s.get("sharpe"),
                    "calmar": m_s.get("calmar"), "ann_vol": m_s.get("ann_vol"),
                    "win_years": win_s,
                },
                "bench_metrics": {
                    "cagr": m_b.get("cagr"), "total_return": m_b.get("total_return"),
                    "max_dd": m_b.get("max_dd"), "sharpe": m_b.get("sharpe"),
                    "win_years": win_b,
                },
                "yearly": [{"year": y, "scheme": y_s.get(y), "bench": y_b.get(y)} for y in yrs],
            }
    return bt_out, compare_rows_11y, compare_rows_20y


@router.get("/api/m/allocation")
def mobile_allocation(
    scheme: str = DEFAULT_SCHEME,
    capital: float = 500000.0,
    mode: str = "etf",
    concise: str = "",
    device: dict = Depends(device_from_request),
    share_class: str = "A",
    account: str = "",
):
    from invest.app.pages import allocation as alloc_page
    from invest.modules.allocation import engine as alloc

    scheme_id = scheme if scheme in alloc.SCHEMES else DEFAULT_SCHEME
    cap = float(capital)
    if account and scheme_id in alloc.fund_portfolios.CATALOG:
        account = _rebalance_source(_real_accounts(), account, scheme_id)
    try:
        data = alloc_page._allocation(scheme_id, cap, account=account)
    except SignalUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    default_mode = alloc_page._default_concise(scheme_id)
    concise_key = concise if concise in alloc_page.CONCISE_MODES else default_mode
    if scheme_id == "hk_connect_v2_lowbeta":
        concise_key = "full"
    data = alloc_page._list_view(data, concise_key, mode)
    plan = alloc_page.otc_funds.build_otc_allocation_plan(data, share_class) if mode == "otc" else None

    schemes_list = _mobile_schemes_meta(only_ids=set(_all_scheme_ids()))

    etf_items = []
    for row in plan["rows"] if plan else data.get("etf_rows") or []:
        item_code = row.get("code")
        item_type = "OTC_FUND" if plan else ("GOLD_ACCUM" if str(item_code or "").upper().startswith("AU") else "ETF")
        etf_items.append({
            "code": item_code,
            "name": row.get("name"),
            "instrument_type": item_type,
            "role": row.get("role") or row.get("bucket") or row.get("category"),
            "weight": row.get("weight"),
            "amount": row.get("target_amount") if row.get("target_amount") is not None else (
                cap * float(row.get("weight") or 0)
            ),
            "price": row.get("unit_nav") if plan else row.get("price") or row.get("close"),
            "shares": None if plan else row.get("shares"),
            "reference_shares": row.get("reference_shares"),
            "price_date": row.get("price_date"),
            "pending_quote": row.get("pending_quote"),
            "actual_amount": row.get("actual_amount"),
            "feeder_label": row.get("source_label") if plan else None,
            "nav_date": row.get("nav_date"),
            "order_amount": row.get("order_amount"),
            "unallocated_amount": row.get("unallocated_amount"),
            "purchase_status": row.get("purchase_status"),
            "daily_limit_text": row.get("daily_limit_text"),
            "share_class": row.get("share_class"),
            "days_needed": row.get("days_needed"),
            "limit_warning": row.get("limit_warning"),
            "note": row.get("note") if plan or row.get("pending_quote") else None,
            "purchase_updated_at": row.get("purchase_updated_at"),
            "fee_label": row.get("fee_label"),
            "redeem_fee_desc": row.get("redeem_fee_desc"),
            "annual_hold_fee": row.get("annual_hold_fee"),
            "est_buy_fee": row.get("est_buy_fee"),
            "is_money": row.get("is_money"),
        })

    stock_items = []
    for row in [] if plan else data.get("stock_picks") or []:
        w_val = row.get("total_weight") if row.get("total_weight") is not None else row.get("weight")
        stock_items.append({
            "code": row.get("code"),
            "name": row.get("name"),
            "industry": row.get("industry"),
            "weight": w_val,
            "amount": row.get("target_amount") if row.get("target_amount") is not None else (
                cap * float(w_val or 0)
            ),
            "price": row.get("close") or row.get("price"),
            "price_date": row.get("price_date"),
            "lot_size": row.get("lot_size"),
            "lot_step": row.get("lot_step"),
            "lot_status": row.get("lot_status"),
            "min_lot_amount": row.get("min_lot_amount"),
            "shortfall": row.get("shortfall"),
            "actual_amount": row.get("actual_amount"),
            "unallocated_amount": row.get("unallocated_amount"),
            "note": row.get("note"),
            "shares": row.get("shares"),
            "rule": row.get("rule_label") or row.get("rule") or row.get("reason"),
        })

    sc = data.get("scheme") or {}
    cagr_label, banner_text = _scheme_display_meta(scheme_id, sc)
    if data.get("equity_note"):
        banner_text = data["equity_note"]
    if scheme_id in alloc.fund_portfolios.CATALOG:
        banner_text = data["gate_note"].rstrip("。") + "。" + sc["raw_note"]
    buckets = [
        {"name": row.get("name"), "role": row.get("role"), "weight": row["weight"],
         "amount": cap * row["weight"], "note": row.get("note")}
        for row in (data.get("rows") or [])
    ]
    if plan:
        banner_text = plan["description"]
        if (scheme_id in alloc.fund_portfolios.ROTATIONS
                or scheme_id in alloc.fund_portfolios.MAINLINE_OBS
                or scheme_id in alloc.fund_portfolios.V2_FAMILY_OBS
                or scheme_id in alloc.fund_portfolios.R124_OBS):
            banner_text = data["gate_note"] + "\n" + banner_text
        buckets = [{"name": row["name"], "weight": row["weight"], "amount": row["target_amount"]}
                   for row in plan["rows"] + plan["unmapped"]]
    if data.get("default_reason"):
        banner_text = "\n".join(part for part in (data["default_reason"], data.get("equity_note"), banner_text) if part)
    reserve = plan["reserved_cash"] if plan else round(max(0., cap - sum(row["amount"] for row in buckets)), 2)
    apex_plan = data.get("apex_cta_plan")
    if apex_plan and cap > 0:
        fut_cash = min(float(apex_plan.get("futures_cash") or 0.0), reserve)
        if fut_cash > 0:
            buckets.append({
                "name": "期货保证金现金（衍生品腿）",
                "role": "国债期货 + 商品CTA实划保证金",
                "weight": fut_cash / cap,
                "amount": fut_cash,
            })
        rem_cash = round(max(0.0, reserve - fut_cash), 2)
        if rem_cash > 1.0:
            buckets.append({"name": "证券留现", "weight": rem_cash / cap, "amount": rem_cash})
    elif reserve:
        buckets.append({"name": "策略留现", "weight": reserve / cap, "amount": reserve})
    bt_pack, scheme_compare_11y, scheme_compare_20y = kit.cached(
        ("mobile-alloc-bt-pack-v1", scheme_id, alloc.fund_portfolios.tier(cap)),
        300,
        lambda: _allocation_backtest_pack(scheme_id, cap),
    )
    return _plain({
        "scheme_id": scheme_id,
        "rotation_choices": data.get("rotation_choices", []),
        "mainline_choices": data.get("mainline_choices", []),
        "v2_family_choices": data.get("v2_family_choices", []),
        "scheme": {
            "name": sc.get("name"),
            "short": sc.get("short"),
            "category": sc.get("category"),
            "style": sc.get("style"),
            "desc": sc.get("desc"),
            "period_label": sc.get("period_label"),
            "cagr_label": cagr_label,
            "banner_text": banner_text,
            "forward_expect": sc.get("forward_expect"),
            "raw_note": sc.get("raw_note"),
            "metrics_11y": sc.get("metrics_11y"),
        },
        "as_of": data.get("as_of"),
        "capital": cap,
        "mode": "otc" if mode == "otc" else "etf",
        "concise": concise_key,
        "gate_note": None if plan else data.get("gate_note"),
        "stock_as_of": (data.get("execution_summary") or {}).get("stock_as_of"),
        "execution_summary": None if plan else data.get("execution_summary"),
        "stock_modes": data.get("stock_modes", []) if not plan else [],
        "a_share_leg_mode": "otc" if plan else data.get("a_share_leg_mode") or ("stocks" if stock_items else "etf"),
        "supports_stock_toggle": bool(data.get("supports_stock_toggle")),
        "full_stock_count": 0 if plan else int(data.get("full_stock_count") or 0),
        "stock_weight": 0 if plan else data.get("stock_weight"),
        "otc_plan": {key: value for key, value in plan.items() if key != "rows"} if plan else None,
        "schemes": schemes_list,
        "buckets": buckets,
        "etf_rows": etf_items,
        "stock_picks": stock_items,
        "erp_gravity": data.get("erp_gravity"),
        "vm_diag": data.get("vm_diag"),
        "risk_gauge": data.get("risk_gauge"),
        "apex_cta_plan": data.get("apex_cta_plan"),
        "vanguard_boost": data.get("vanguard_boost"),
        "futures_paper": data.get("futures_paper"),
        "tax_cliff_advisory": None if plan else data.get("tax_cliff_advisory"),
        "backtest": bt_pack,
        "cash_entries": data.get("cash_entries"),
        "scheme_compare": scheme_compare_11y,
        "scheme_compare_20y": scheme_compare_20y,
    })


# ---------- 实盘差额调仓指令（与桌面 /rebalance 同源） ----------

def _mobile_schemes_meta(only_ids: set[str] | None = None) -> list[dict]:
    from invest.modules.allocation import engine as alloc
    from invest.modules.simulation.portfolio_paper import scheme_rule

    out = []
    for sid, info in alloc.portfolio_schemes().items():
        if only_ids is not None and sid not in only_ids:
            continue
        if not info:
            continue
        out.append({
            "id": sid,
            "short": info.get("short") or info.get("name"),
            "paper_rule": scheme_rule(sid),
            "name": info.get("name") or info.get("short") or sid,
            "category": info.get("category"),
            "style": info.get("style"),
            "desc": info.get("desc"),
            "period_label": info.get("period_label"),
            "forward_expect": info.get("forward_expect"),
            "raw_note": info.get("raw_note"),
        })
    return out


def _rebalance_source(accounts: list[dict], account: str, scheme: str) -> str:
    from invest.modules.allocation import engine as alloc
    if scheme not in alloc.portfolio_schemes():
        raise HTTPException(422, "所选方案不可用，请重新选择。")
    if not account or account == "ALL":
        return "ALL"
    matches = [item["account_id"] for item in accounts if account in (item["account_id"], item["name"])]
    if len(matches) != 1:
        raise HTTPException(422, "无法唯一确定所选账户，请刷新持仓后重新选择。")
    return matches[0]


@router.get("/api/m/portfolio/rebalance")
def mobile_rebalance(
    account: str = "",
    extra_cash: float = 0.0,
    scheme: str = DEFAULT_SCHEME,
    incremental_only: bool = False,
    rotate_stocks: bool = rd.DEFAULT_ROTATE_STOCKS,
    tranches: int = rd.DEFAULT_TRANCHES,
    keep_cap: float = rd.DEFAULT_KEEP_CAP,
    max_stocks: int = rd.DEFAULT_MAX_STOCKS,
    explicit_choices: bool | None = None,
    device: dict = Depends(device_from_request),
    request: Request = None,
    concise: str = "",
    reserve_ratio: float = 0.0,
    cb_sleeve_mode: str = rd.DEFAULT_CB_SLEEVE_MODE,
):
    if not 0 <= reserve_ratio <= 1:
        raise HTTPException(422, "预留比例应在 0% 到 100% 之间")
    cb_mode = str(cb_sleeve_mode or rd.DEFAULT_CB_SLEEVE_MODE).strip().lower()
    if cb_mode not in rd.CB_SLEEVE_MODES:
        raise HTTPException(422, "可转债独立仓模式无效")
    legacy_bundle = request is not None and {"rotate_stocks", "tranches", "keep_cap", "max_stocks",
                                              "account", "scheme", "extra_cash", "incremental_only"} <= request.query_params.keys()
    if (explicit_choices is None and legacy_bundle and rotate_stocks
            and (keep_cap == .4 or max_stocks == 15 or tranches == 4)):
        raise HTTPException(422, "旧版调仓页无法区分预填和手选。请在更新记录检查更新，重启后再生成调仓单。")
    if explicit_choices is False:
        rotate_stocks, tranches = rd.DEFAULT_ROTATE_STOCKS, rd.DEFAULT_TRANCHES
        keep_cap, max_stocks = rd.DEFAULT_KEEP_CAP, rd.DEFAULT_MAX_STOCKS
    accts = _real_accounts()
    if not accts:
        return _plain({"has_real_account": False, "message": "电脑账本里还没有实盘持仓，先在「持仓」页导入后再生成调仓单。"})
    source_id = _rebalance_source(accts, account, scheme)
    eff_keep = max(0.0, min(0.80, float(keep_cap))) if rotate_stocks else 0.0
    eff_max_stocks = max(0, min(50, int(max_stocks))) if rotate_stocks else 0
    try:
        plan = rd.generate_rebalance_plan(
            source_mode="real",
            source_id=source_id,
            strategy_key=f"alloc:{scheme}",
            extra_cash=float(extra_cash or 0.0),
            incremental_only=bool(incremental_only),
            rotate_stocks=bool(rotate_stocks),
            tranches=max(1, min(12, int(tranches or 1))),
            keep_cap=eff_keep,
            max_stocks=eff_max_stocks,
            concise=concise,
            reserve_ratio=reserve_ratio,
            cb_sleeve_mode=cb_mode,
        )
    except SignalUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"生成调仓方案失败：{exc}") from exc

    def _norm_order(side: str, o: dict) -> dict:
        itype = str(o.get("instrument_type") or "")
        unit = "克" if itype == "GOLD_ACCUM" else ("张" if itype == "CB" else ("份" if itype in ("ETF", "OTC_FUND") else "股"))
        raw_qty = o.get("trade_qty")
        if itype == "OTC_FUND" and side == "BUY":
            unit = "元"
            qty_out = round(float(o["trade_amount"]), 2)
        elif raw_qty is not None:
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
            "price_date": o.get("price_date"),
            "is_cross_border": o.get("is_cross_border", False),
            "fee": o.get("fee"),
            "pending_funding": o.get("pending_funding", False),
            "pending_quote": o.get("pending_quote", False),
            "cash_covered": o.get("cash_covered"),
            "premium": o.get("premium"),
            "premium_basis": o.get("premium_basis"),
            "historical_premium": o.get("historical_premium"),
            "nav_date": o.get("nav_date"),
            "funding_status": o.get("funding_status"),
            "current_weight": o.get("current_weight"),
            "target_weight": o.get("target_weight"),
            "reason": o.get("reason") or o.get("source") or "",
        }

    sells = [_norm_order("SELL", o) for o in (plan.get("sell_orders") or [])]
    buys = [_norm_order("BUY", o) for o in (plan.get("buy_orders") or [])]
    orders = sells + buys

    totals = plan.get("summary") or plan.get("totals") or {}
    cur_cash = float(totals.get("current_cash") or 0.0)
    otc_sells = [o for o in sells if o.get("instrument_type") == "OTC_FUND"]
    otc_sell_amt = round(sum(float(o.get("amount") or 0.0) for o in otc_sells), 2)
    settlement = plan["settlement"]
    buy_amt = totals["buy_total_cost"]
    settlement_guide = None
    if otc_sells or settlement["gold_net_expected"] or settlement["pending_buy_count"]:
        settlement_guide = {
            "current_cash": round(cur_cash, 2),
            "in_transit_otc_sell": otc_sell_amt,
            **settlement,
            "step1": (f"账面现金 {cur_cash:,.2f} 元。场外预计净回款 {settlement['otc_net_expected']:,.2f} 元，积存金预计回款 {settlement['gold_net_expected']:,.2f} 元。"
                      "到账前不可用。常规赎回费未核实，请以实际净到账为准。"),
            "step2": (f"计划买入含费 {buy_amt:,.2f} 元，{settlement['pending_buy_count']} 笔待确认。"
                      f"假设场内卖款和新增资金均已可用，合计仍缺 {settlement['redemption_gap']:,.2f} 元。请逐户确认划转和到账后重算。"),
            "watch_alert": None,
        }

    meta = plan.get("strategy_meta") or {}
    return _plain({
        "has_real_account": True,
        "source_id": source_id,
        "source_label": plan.get("source_label"),
        "scheme": scheme,
        "scheme_name": meta.get("name") or meta.get("full_name") or scheme,
        "scheme_expect": meta.get("forward_expect"),
        "schemes": _mobile_schemes_meta(),
        "incremental_only": bool(plan.get("incremental_only")),
        "rotate_stocks": bool(rotate_stocks),
        "tranches": plan["tranches"],
        "keep_cap": eff_keep,
        "max_stocks": eff_max_stocks,
        "concise": plan.get("concise", ""),
        "target_codes": [row["code"] for row in plan.get("target_assets", [])],
        "tranche_info": plan.get("tranche_info"),
        "settlement_guide": settlement_guide,
        "as_of": plan.get("as_of"),
        "exec_day": plan.get("exec_day"),
        "totals": totals,
        "reserve_ratio": plan["reserve_ratio"],
        "reserve_amount": plan["reserve_amount"],
        "reserve_shortfall": plan.get("reserve_shortfall", 0.),
        "band_status": plan.get("band_status"),
        "bucket_diffs": plan.get("class_compare") or [],
        "sell_orders": sells,
        "buy_orders": buys,
        "quote_previews": plan.get("quote_previews", []),
        "orders": orders,
        "notes": plan.get("warnings") or [],
        "cb_sleeve_mode": plan.get("cb_sleeve_mode", rd.DEFAULT_CB_SLEEVE_MODE),
        "cb_sleeve": plan.get("cb_sleeve"),
        "intraday_clock": plan.get("intraday_clock") or rd.INTRADAY_CLOCK_GUIDE,
        "us_parking_guide": plan.get("us_parking_guide"),
        "vanguard_boost": plan.get("vanguard_boost"),
        "apex_cta_plan": plan.get("apex_cta_plan"),
    })


@router.get("/api/m/portfolio/cash-release")
def mobile_cash_release(
    account: str = "",
    fraction: float | None = None,
    amount: float | None = None,
    device: dict = Depends(device_from_request),
    min5: bool = False,
    allow_excess: bool = True,
):
    from invest.modules.portfolio import cash_release

    source = _rebalance_source(_real_accounts(), account, DEFAULT_SCHEME)
    try:
        return _plain(cash_release.plan(source, fraction=fraction, amount=amount, min5=min5, allow_excess=allow_excess))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/api/m/portfolio/staged-rebalance")
def mobile_staged_rebalance(
    account: str = "",
    scheme: str = DEFAULT_SCHEME,
    stages: int = 6,
    monthly_cash: float = 0.0,
    max_turnover_per_stage: float = 0.125,
    incremental_only: bool = False,
    optimizer: str = "convex",
    device: dict = Depends(device_from_request),
    concise: str = "",
    reserve_ratio: float = 0.0,
    cb_sleeve_mode: str = rd.DEFAULT_CB_SLEEVE_MODE,
):
    from invest.app.pages.rebalance import _staged_results

    if not 0 <= reserve_ratio <= 1:
        raise HTTPException(422, "预留比例应在 0% 到 100% 之间")
    cb_mode = str(cb_sleeve_mode or rd.DEFAULT_CB_SLEEVE_MODE).strip().lower()
    if cb_mode not in rd.CB_SLEEVE_MODES:
        raise HTTPException(422, "可转债独立仓模式无效")
    accts = _real_accounts()
    if not accts:
        return _plain({"has_real_account": False, "message": "电脑账本里还没有实盘持仓，先在「持仓」页导入后再生成分期调仓计划。"})
    source_id = _rebalance_source(accts, account, scheme)
    try:
        plan = rd.generate_rebalance_plan(
            source_mode="real",
            source_id=source_id,
            strategy_key=f"alloc:{scheme}",
            extra_cash=0.0,
            separate_accounts=True,
            incremental_only=bool(incremental_only),
            concise=concise,
            reserve_ratio=reserve_ratio,
            cb_sleeve_mode=cb_mode,
        )
        results = _staged_results(
            plan, max(1, min(12, int(stages))), max(0.0, monthly_cash), incremental_only,
            max_turnover_per_stage=max_turnover_per_stage, optimizer=optimizer,
        )
    except HTTPException:
        raise
    except SignalUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"生成分期凸优化调仓方案失败：{exc}") from exc

    meta = plan.get("strategy_meta") or {}
    return _plain({
        "has_real_account": True,
        "source_id": source_id,
        "scheme": scheme,
        "scheme_name": meta.get("name") or scheme,
        "concise": plan.get("concise", ""),
        "target_codes": [row["code"] for row in plan.get("target_assets", [])],
        "notes": plan.get("warnings") or [],
        "schemes": _mobile_schemes_meta(),
        "as_of": plan["as_of"],
        "optimizer": results[0]["optimizer"] if len(results) == 1 else {"mode":"分户计算"},
        "sleeve_summary": results[0]["sleeve_summary"] if len(results) == 1 else None,
        "stages": sorted([dict(row, account=item["account"]) for item in results for row in item["stages"]],
                         key=lambda row: row["stage"]),
        "stage_count": max(1, min(12, int(stages))),
        "reserve_ratio": plan["reserve_ratio"],
        "reserve_amount": plan["reserve_amount"],
        "max_turnover_per_stage": max_turnover_per_stage,
        "cb_sleeve_mode": plan.get("cb_sleeve_mode", rd.DEFAULT_CB_SLEEVE_MODE),
        "cb_sleeve": plan.get("cb_sleeve"),
        "intraday_clock": plan.get("intraday_clock") or rd.INTRADAY_CLOCK_GUIDE,
        "us_parking_guide": plan.get("us_parking_guide"),
        "vanguard_boost": plan.get("vanguard_boost"),
        "apex_cta_plan": plan.get("apex_cta_plan"),
    })


# ---------- 当前真实持仓历史回测（同窗对比目标方案与沪深 300） ----------

@router.get("/api/m/portfolio/backtest")
def mobile_portfolio_backtest(
    account: str = "",
    scheme: str = DEFAULT_SCHEME,
    years: int = 21,
    rebal_freq: str = "NONE",
    device: dict = Depends(device_from_request),
):
    from invest.app import server
    from invest.modules.allocation import engine as alloc
    from invest.modules.portfolio import holdings_backtest as hb
    from invest.modules.portfolio.checkup import batch_checkup

    accts = _real_accounts()
    if not accts:
        return _plain({"has_real_account": False, "message": "电脑账本里还没有实盘持仓，先在「持仓」页导入后再跑历史回测。"})

    source = _rebalance_source(accts, "" if account == "全部" else account, scheme)
    chosen = [item for item in accts if source == "ALL" or item["account_id"] == source]
    today = server._today()
    checked = batch_checkup([a["account_id"] for a in chosen], today, include_dividend=False)
    holdings = []
    cash_total = 0.0
    for a in chosen:
        res = checked[a["account_id"]]
        cash_total += float((res.get("totals") or {}).get("cash") or res.get("cash") or 0.0)
        for h in res["holdings"]:
            mv = float(h.market_value or 0.0)
            if mv > 0:
                holdings.append({
                    "security_id": h.security_id,
                    "code": h.code,
                    "name": h.name,
                    "instrument_type": h.instrument_type,
                    "market_value": mv,
                })
    if not holdings and cash_total <= 0:
        return _plain({"has_real_account": False, "message": "所选账户暂无有效估值持仓。"})

    yrs = max(1, min(25, int(years or 21)))
    freq = rebal_freq if rebal_freq in ("NONE", "Q", "BAND5") else "NONE"
    avail = hb.available_target_schemes()
    if scheme not in avail:
        raise HTTPException(422, "所选方案没有可用的历史净值，请重新选择。")
    scheme_id = scheme
    sig = tuple(sorted((h["code"], round(h["market_value"], 0)) for h in holdings))

    def _compute():
        return hb.run_holdings_backtest(
            holdings,
            target_scheme=scheme_id,
            years=yrs,
            rebal_freq=freq,
            cash_amount=cash_total,
            mc_years=10,
            monthly_dca=0.0,
        )

    try:
        bt = kit.cached(("mobile-hold-bt-v8", scheme_id, yrs, freq, round(cash_total, 0), sig), 90, _compute)
    except Exception as exc:
        raise HTTPException(500, f"持仓回测失败：{exc}") from exc

    dates = bt["dates"]
    raw_scheme_navs = bt.get("scheme_navs") or {}
    scheme_curves = {
        sid: [round(float(v), 4) if v is not None else None for v in arr]
        for sid, arr in raw_scheme_navs.items()
        if len(arr) == len(dates)
    }
    y_u = _yearly_from_series(dates, bt["user_nav"])
    y_t = _yearly_from_series(dates, bt["target_nav"])
    y_b = _yearly_from_series(dates, bt["bench_nav"])
    cal_years = sorted(set(y_u.keys()) | set(y_t.keys()) | set(y_b.keys()))

    mc = bt.get("monte_carlo") or {}
    mc_end = {}
    for k in ("user", "target", "bench"):
        amt = (mc.get(k) or {}).get("amount") or {}
        if amt.get("p50"):
            mc_end[k] = {
                "p10": round(float(amt["p10"][-1]), 0),
                "p50": round(float(amt["p50"][-1]), 0),
                "p90": round(float(amt["p90"][-1]), 0),
            }

    cov = bt.get("coverage") or []
    sc_info = alloc.portfolio_schemes()[scheme_id]
    schemes_list = _mobile_schemes_meta(only_ids=avail)
    return _plain({
        "has_real_account": True,
        "account_label": chosen[0]["account_id"] if len(chosen) == 1 else f"全部 {len(chosen)} 个实盘账户",
        "capital": round(sum(h["market_value"] for h in holdings) + cash_total, 2),
        "scheme": scheme_id,
        "scheme_name": sc_info.get("short") or sc_info.get("name") or scheme_id,
        "schemes": schemes_list,
        "all_schemes_compare": bt.get("all_schemes_compare") or [],
        "years": yrs,
        "rebal_freq": freq,
        "start_date": dates[0] if dates else "",
        "end_date": dates[-1] if dates else "",
        "splice_date": bt.get("splice_date"),
        "disclosure": bt.get("disclosure"),
        "dates": dates,
        "user_nav": [round(float(v), 4) for v in bt["user_nav"]],
        "target_nav": [round(float(v), 4) for v in bt["target_nav"]],
        "bench_nav": [round(float(v), 4) for v in bt["bench_nav"]],
        "scheme_curves": scheme_curves,
        "metrics": bt.get("metrics"),
        "yearly": [{"year": y, "user": y_u.get(y), "target": y_t.get(y), "bench": y_b.get(y)} for y in cal_years],
        "monte_carlo": {
            "years": mc.get("years", 10),
            "initial_amount": mc.get("initial_amount"),
            "end": mc_end,
        },
        "coverage": {
            "total": len(cov),
            "direct": sum(1 for x in cov if not x.get("proxy")),
            "proxy": sum(1 for x in cov if x.get("proxy")),
        },
    })


# ---------- 事件日历与风险雷达 ----------

@router.get("/api/m/radar")
def mobile_radar(device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.app.pages import mobile_research as mr, stock_events
    from invest.modules.portfolio.checkup import batch_checkup

    today = server._today()
    accts = _real_accounts()
    held_codes: dict[str, str] = {}
    checked = batch_checkup([a["account_id"] for a in accts], today, include_dividend=False, include_prices=False)
    for a in accts:
        res = checked.get(a["account_id"])
        if not res:
            continue
        for h in res["holdings"]:
            if h.code and h.instrument_type == "STOCK":
                held_codes[h.code] = h.name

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

    from invest.modules.data import live_risk_radars as lr
    from invest.modules.research import ai_prediction_ledger as apl

    held_picks = [{"code": c, "name": n} for c, n in sorted(held_codes.items())]
    live_radars = kit.cached(
        ("mobile-live-radars", tuple(sorted(held_codes.keys()))),
        120,
        lambda: lr.build_all_live_radars(picks=held_picks or None),
    )
    ai_ledger = kit.cached("mobile-ai-ledger", 120, apl.summarize_ai_ledger)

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
        "live_radars": live_radars,
        "ai_ledger": ai_ledger,
        "data_health": {
            "bars_last": status.get("bars_last"),
            "scan_last": status.get("scan_last"),
            "job_date": status.get("job_date"),
            "job_status_label": status.get("job_status_label"),
            "alerts": status.get("health_alerts") or [],
            "steps": status.get("research_steps") or [],
        },
    })


# ---------- 统一全资产行情与走势详情（股票 / ETF / 场外基金 / 积存金 / 可转债） ----------

_ASSET_LABELS = {
    "STOCK": "A 股",
    "ETF": "场内 ETF",
    "LOF": "场内 LOF",
    "REIT": "公募 REIT",
    "OTC_FUND": "场外基金",
    "GOLD_ACCUM": "现货黄金 / 积存金",
    "CB": "可转债",
    "INDEX": "市场指数",
}


def _interval_return(vals: list[float], days: int) -> float | None:
    if len(vals) < 2:
        return None
    idx = max(0, len(vals) - 1 - days)
    if vals[idx] <= 0:
        return None
    return round(vals[-1] / vals[idx] - 1.0, 4)


def _interval_max_dd(vals: list[float], days: int) -> float | None:
    sub = vals[-days:] if len(vals) > days else vals
    if len(sub) < 2:
        return None
    peak = sub[0]
    mdd = 0.0
    for v in sub:
        if v > peak:
            peak = v
        elif peak > 0:
            dd = v / peak - 1.0
            if dd < mdd:
                mdd = dd
    return round(mdd, 4)


@router.get("/api/m/asset/{code}")
def mobile_asset_detail(
    code: str,
    kind: str = "",
    name: str = "",
    device: dict = Depends(device_from_request),
):
    """任意持仓或方案资产（股票、ETF、场外基金、黄金 AU9999、可转债等）统一行情与历史走势接口。"""
    from invest.modules.portfolio import rebalance_diff as rd

    raw_code = (code or "").strip()
    clean_code = raw_code
    for pfx in ("sh", "sz", "bj", "hk", "us", "SH", "SZ", "BJ", "HK", "US"):
        if clean_code.startswith(pfx) and len(clean_code) > len(pfx) + 2:
            clean_code = clean_code[len(pfx):]
            break

    want_kind = (kind or "").strip()
    want_otc = want_kind.lower() in ("fund", "otc", "otc_fund")
    want_gold = want_kind.lower() in ("gold", "gold_accum") or clean_code.upper().startswith("AU")

    sec = kit.find_security(clean_code, "GOLD_ACCUM" if want_gold else (want_kind or None))
    if (sec is None or (want_otc and sec["instrument_type"] != "OTC_FUND")) and clean_code.isdigit() and len(clean_code) == 6:
        try:
            from invest.modules.data import ensure_otc_fund, search_otc_fund
            if search_otc_fund(clean_code, 1):
                ensure_otc_fund(clean_code)
                sec = kit.find_security(clean_code, "OTC_FUND")
        except Exception:
            pass

    if sec is None:
        raise HTTPException(404, f"本地库未找到资产 {raw_code}")

    itype = str(sec.get("instrument_type") or "STOCK")
    sec_code = str(sec.get("code") or clean_code)
    sec_name = str(sec.get("name") or name or sec_code)
    adjust = "none" if itype in kit.LISTED_FUND_DAILY or itype in ("OTC_FUND", "GOLD_ACCUM") else "qfq"

    bars = kit.cached(
        ("m-asset-bars", sec["security_id"], adjust),
        180,
        lambda: kit.daily_bars(sec["security_id"], adjust=adjust),
    )

    dates: list[str] = []
    closes: list[float] = []
    if bars is not None and not bars.empty:
        df = bars.dropna(subset=["close"]).sort_values("trading_date")
        dates = [str(d)[:10] for d in df["trading_date"].tolist()]
        closes = [round(float(v), 4) for v in df["close"].tolist()]

    # 若本地序列为场外基金且最新日期滞后，顺手叠加上实时最新净值与申购限额
    fund_meta = None
    etf_meta = None
    price = closes[-1] if closes else None
    prev_close = closes[-2] if len(closes) >= 2 else price
    price_date = dates[-1] if dates else ""

    if itype == "OTC_FUND" and sec_code.isdigit() and len(sec_code) == 6:
        try:
            lim_map = rd.fetch_fund_realtime_limits([sec_code])
            info = lim_map.get(sec_code)
            if info:
                if itype == "OTC_FUND":
                    rt_nav = info.get("unit_nav")
                    rt_date = info.get("nav_date") or ""
                    if rt_nav and rt_date and (not price_date or rt_date > price_date):
                        prev_close = price if price is not None else rt_nav
                        price = round(float(rt_nav), 4)
                        price_date = rt_date
                        dates.append(rt_date)
                        closes.append(price)
                    max_buy = info.get("max_buy")
                    if max_buy is None or max_buy >= 1e8:
                        max_buy = None
                        lim_txt = "不限额"
                    elif max_buy <= 0:
                        lim_txt = "暂停申购"
                    elif max_buy >= 10000:
                        lim_txt = f"单日限购 {max_buy / 10000:.2g} 万"
                    else:
                        lim_txt = f"单日限购 {int(max_buy):,} 元"
                    fund_meta = {
                        "purchase_status": info.get("sgzt") or "未知",
                        "redeem_status": info.get("shzt") or "未知",
                        "daily_limit": max_buy,
                        "daily_limit_text": lim_txt,
                        "buy_fee_rate": info.get("rate") or "",
                        "nav_date": rt_date or price_date,
                    }
        except Exception:
            pass

    if itype == "ETF" and price:
        session = last_closed_session()
        try:
            snapshot = rd.fetch_market_snapshots([sec_code])[0].get(sec_code, {})
        except (OSError, rd.duckdb.Error, rd.sqlite3.Error):
            snapshot = {}
        quote = etf_quote(dict(snapshot, code=sec_code), session)
        aligned = price_date == quote.get("price_date") and price == round(quote.get("close") or 0., 4)
        premium = quote["premium"] if aligned else None
        pending_reason = None
        if premium is None:
            if not session:
                pending_reason = "交易日历需更新"
            elif snapshot.get("is_suspended"):
                pending_reason = "停牌或当日无有效成交"
            elif not aligned:
                pending_reason = "收盘价与详情页尚未同步"
            else:
                pending_reason = "缺少同日收盘价或单位净值"
        etf_meta = {
            "unit_nav": quote.get("unit_nav"),
            "nav_date": quote.get("nav_date") or "",
            "iopv": quote.get("iopv"),
            "iopv_date": quote.get("iopv_date") or "",
            "premium_pct": premium,
            "premium_session": session, "premium_pending": premium is None,
            "pending_reason": pending_reason,
            "buy_blocked": quote["is_cross_border"] and (not quote["current_price"] or not aligned or
                            (premium is not None and premium > rd.CROSS_BORDER_PREMIUM_BLOCK)),
            "premium_basis": quote.get("premium_basis") if aligned else None,
            "historical_premium": quote.get("historical_premium"),
            "historical_warning": quote["historical_warning"],
            "premium_warning": aligned and quote["premium_warning"],
            "is_high_premium": aligned and quote["premium_alert"],
        }

    official_price = price
    official_price_date = price_date
    price_is_estimated = False
    price_est_basis = None
    price_est_tag = None
    if itype == "OTC_FUND" and price is not None and price_date:
        try:
            from datetime import date as _date
            from invest.modules.data.qdii_estimate import estimate_qdii_nav
            est = estimate_qdii_nav(sec_code, sec_name, price, _date.fromisoformat(price_date[:10]))
            if est is not None:
                official_price = price
                official_price_date = price_date
                price = round(float(est.est_nav), 4)
                prev_close = round(float(est.prev_nav), 4)
                price_date = est.est_date.isoformat()
                price_is_estimated = True
                price_est_basis = est.basis_text
                price_est_tag = est.short_tag
        except ValueError:
            pass

    change = round(price - prev_close, 4) if (price is not None and prev_close is not None) else None
    pct = round(price / prev_close - 1.0, 4) if (price is not None and prev_close and prev_close > 0) else None
    tail_1y = closes[-250:] if len(closes) > 250 else closes

    # 返回最多 1500 个交易日（约 6 年）的日线序列，足够 3M/6M/1Y/3Y/全部 切换
    max_pts = 1500
    if len(dates) > max_pts:
        s_dates = dates[-max_pts:]
        s_vals = closes[-max_pts:]
    else:
        s_dates = dates
        s_vals = closes

    return _plain({
        "code": sec_code,
        "name": sec_name,
        "security_id": sec.get("security_id"),
        "instrument_type": itype,
        "asset_label": _ASSET_LABELS.get(itype, itype),
        "unit_label": "元/克" if itype == "GOLD_ACCUM" else "元",
        "price": price,
        "prev_close": prev_close,
        "change": change,
        "pct": pct,
        "price_date": price_date,
        "price_is_estimated": price_is_estimated,
        "price_est_basis": price_est_basis,
        "price_est_tag": price_est_tag,
        "official_price": official_price,
        "official_price_date": official_price_date,
        "high_52w": round(max(tail_1y), 4) if tail_1y else None,
        "low_52w": round(min(tail_1y), 4) if tail_1y else None,
        "ret_3m": _interval_return(closes, 63),
        "ret_6m": _interval_return(closes, 126),
        "ret_1y": _interval_return(closes, 250),
        "ret_3y": _interval_return(closes, 750),
        "max_dd_1y": _interval_max_dd(closes, 250),
        "max_dd_3y": _interval_max_dd(closes, 750),
        "fund_meta": fund_meta,
        "etf_meta": etf_meta,
        "series": {
            "dates": s_dates,
            "values": s_vals,
            "total_days": len(closes),
        },
    })


@router.get("/api/m/backtest-20y")
def mobile_backtest_20y(device: dict = Depends(device_from_request),
                        capital: Annotated[float, Query(ge=0, allow_inf_nan=False)] = 1000000):
    """手机端 20.8 年全规则滚动回测接口（35 条策略，涵盖 2006–2026 全部新旧跨资产、选股、经典短线与沪深300基准）。"""
    from invest.modules.allocation.fund_portfolios import tier
    from invest.modules.backtest import fund_study, multi_year

    def _build():
        data = multi_year.for_capital(multi_year.load_multi_year_data(), capital)
        dates = data["dates"]
        n = len(dates)
        items = []
        for st in data["strategies"]:
            mf = st.get("metrics_full") or {}
            items.append({
                "id": st["id"],
                "name": st["name"],
                "short": st["short"],
                "group": st["group"],
                "group_label": st["group_label"],
                "color": st["color"],
                "default_visible": bool(st.get("default_visible")),
                "start_date": st.get("start_date"),
                "end_date": st.get("end_date"),
                "sealed_end_date": st.get("sealed_end_date"),
                "live_paper_stitch_from": st.get("live_paper_stitch_from"),
                "available": st.get("available", True),
                "status_note": st.get("status_note"),
                "desc": st.get("desc") or "",
                "win_years": st.get("win_years") or "—",
                "cagr": mf.get("cagr"),
                "sharpe": mf.get("sharpe"),
                "max_dd": mf.get("max_dd"),
                "total_return": mf.get("total_return"),
                "nav": [round(float(value), 8) if value is not None else None for value in st["nav"]],
            })
        return _plain({
            "meta": {
                "start_date": data["meta"]["start_date"],
                "end_date": data["meta"]["end_date"],
                "trading_days": n,
                "strategy_count": len(items),
                "fund_capital": tier(capital),
                "benchmark_id": data["meta"]["benchmark_id"],
                "groups": data["meta"]["groups"],
                "execution_note": data["meta"].get("execution_note") or "",
            },
            "dates": dates,
            "strategies": items,
            "fund_study": fund_study.load(),
        })

    sig = (*multi_year.backtest_cache_sig(), *(kit.file_sig(path) for path in (fund_study.SUMMARY,
                fund_study.INTRADAY, fund_study.ALTERNATIVES, fund_study.FOCUS, fund_study.PEERS, fund_study.ORDERS,
                fund_study.MARKET, fund_study.SHARED, fund_study.WEIGHTED, fund_study.MATCHED, fund_study.ROTATION,
                fund_study.MAINLINE, fund_study.V2_FAMILY, fund_study.HIGH52, fund_study.R124_STUDY)))
    return kit.cached_sig(("mobile-backtest-20y-v2", tier(capital)), sig, _build)


@router.get("/api/m/allocation/dual-track")
def mobile_allocation_dual_track(
    w_def: float = 0.5,
    capital: float = 1_000_000.0,
    def_scheme: str = "p_vm30_dual_ai_v2",
    device: dict = Depends(device_from_request),
):
    from invest.app.pages import allocation as alloc_page
    return _plain(alloc_page.compute_dual_track_cockpit(w_def=w_def, capital=capital, def_scheme=def_scheme))


@router.get("/api/m/allocation/live-radars")
def mobile_allocation_live_radars(
    device: dict = Depends(device_from_request),
):
    from invest.modules.data import live_risk_radars
    data = kit.cached_sig(
        "alloc-live-radars",
        live_risk_radars.radar_signature(kit.files_sig),
        live_risk_radars.build_all_live_radars,
    )
    return _plain(data)
