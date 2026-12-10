"""网页端 AI 投委会专属页面（默认由本机官方 Antigravity · Gemini 4 Neon 驱动）。"""
from __future__ import annotations

import json
from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

from invest.app.kit import page
from invest.modules.research import ai_committee, llm
from invest.modules.simulation import portfolio_paper

router = APIRouter()

NAV = [
    {
        "group": "研究",
        "section": "ai_committee",
        "path": "/ai-committee",
        "title": "AI 投委会",
        "order": 32,
        "icon": '<path d="M8 2l1.6 3.7L13.5 7 9.6 8.3 8 12l-1.6-3.7L2.5 7l3.9-1.3z"/>',
    }
]


def _load_history(limit: int = 8) -> list[dict]:
    if not ai_committee.HISTORY_PATH.exists():
        return []
    rows = []
    try:
        for line in ai_committee.HISTORY_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return list(reversed(rows[-limit:]))


@router.get("/ai-committee")
def ai_committee_view(request: Request, account: str = "", done: str = "", error: str = ""):
    doc = ai_committee.load_latest_decision()
    paper = None
    try:
        for it in portfolio_paper.list_portfolios():
            if it.get("account_id") == "PORT:ai_committee_neon":
                paper = it
                break
    except Exception:
        paper = None
    try:
        model_label = llm.task_label("ai_committee")
    except Exception:
        model_label = "Antigravity · gemini-4-neon"
    return page(
        request,
        "ai_committee.html",
        account=account or None,
        section="ai_committee",
        doc=doc,
        paper=paper,
        model_label=model_label,
        history=_load_history(8),
        done=done,
        error=error,
    )


@router.post("/ai-committee/run")
def ai_committee_trigger(account: str = Form(default="")):
    from urllib.parse import quote

    q_acct = f"&account={quote(account)}" if account else ""
    try:
        doc = ai_committee.run_committee_decision(force=True)
        msg = quote(f"已完成新一轮四席 AI 投委会推演（{doc.get('model')}，耗时 {doc.get('elapsed_seconds')} 秒）")
        return RedirectResponse(f"/ai-committee?done={msg}{q_acct}", status_code=303)
    except Exception as exc:
        err = quote(f"召开投委会失败：{exc}")
        return RedirectResponse(f"/ai-committee?error={err}{q_acct}", status_code=303)
