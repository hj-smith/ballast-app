"""组合分析插件与 HTML 表单。"""
from __future__ import annotations

import json
from decimal import Decimal

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from invest.app import kit
from invest.modules.portfolio import advanced

router = APIRouter()
NAV = [dict(group="线 1 · 持仓", title="组合分析", path="/portfolio", section="portfolio_pro", order=50,
            icon='<path d="M8 8V2a6 6 0 1 1-6 6h6zM5 2.7A6 6 0 0 0 2.7 5H5z"/>')]


def _selection(account):
    real, simulated = advanced.list_accounts()
    options = [("", "全部真实账户")] + [(row[0], row[0]) for row in real] if real else [
        (advanced.DEMO, "内置演示")] + [(row[0], f"{row[0]}（模拟）") for row in simulated]
    ids = [row[0] for row in (real or simulated)]
    selected = account if account in ids else ("" if real else advanced.DEMO)
    return real, simulated, options, selected, (selected,) if selected else tuple(ids)


def _render(request, account, *, fragment=False, action=None, form=None):
    real, simulated, options, selected, identities = _selection(account)
    context = dict(real=real, simulated=simulated, options=options, selected=selected,
                   day=kit.today(), model=None, fragment=fragment, plan=None, saved=False)
    if fragment or action:
        day = context["day"]
        db = advanced.ACCOUNTS_DB
        revision = db.stat().st_mtime_ns if db.exists() else None
        model = kit.cached(("portfolio-pro-model", db, revision, identities, day), 60,
                           lambda: advanced.analyze(identities, day))
        demo = identities == (advanced.DEMO,)
        scope = None if demo else json.dumps(identities, ensure_ascii=False)
        defaults = advanced.load_targets(scope)
        targets = {h["sid"]: defaults.get(h["sid"], h["nav_weight"]) for h in model["holdings"]}
        cash_change = Decimal(0)
        custom = Decimal("-10")
        if action == "rebalance":
            targets = {sid: Decimal(form.get(f"target:{sid}") or "0") / 100 for sid in targets}
            cash_change = Decimal(form.get("cash_change") or "0")
            plan = advanced.rebalance(model, targets, cash_change)
            context["plan"] = plan
            if form.get("mode") == "save" and scope is not None and not plan["reason"]:
                advanced.save_targets(scope, targets)
                context["saved"] = True
        if action == "stress":
            custom = Decimal(form.get("shock") or "-10")
        rows, missing = advanced.stress(model["holdings"], model["equity"], model["risk"]["betas"], float(custom / 100))
        context.update(model=model, targets=targets, cash_change=cash_change, custom=custom, demo=demo,
                       stresses=rows, stress_missing=missing)
    if fragment:
        return kit.fragment(request, "portfolio_pro.html", **context)
    visible_accounts = real or [row for row in simulated if not row[0].startswith("SIM:")]
    context["accounts"] = [dict(account_id=identity, account_type=kind) for identity, kind, _ in visible_accounts]
    return kit.page(request, "portfolio_pro.html", selected if selected != advanced.DEMO else None, **context)


@router.get("/portfolio", response_class=HTMLResponse)
def portfolio(request: Request, account: str = "", detail: bool = False):
    return _render(request, account, fragment=detail)


@router.post("/portfolio/rebalance", response_class=HTMLResponse)
async def rebalance(request: Request):
    form = await request.form()
    return await run_in_threadpool(_render, request, form.get("account", ""), action="rebalance", form=form)


@router.post("/portfolio/stress", response_class=HTMLResponse)
async def stress(request: Request):
    form = await request.form()
    return await run_in_threadpool(_render, request, form.get("account", ""), action="stress", form=form)
