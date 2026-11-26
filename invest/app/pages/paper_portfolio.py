"""OPS-1 全量 18+ 模拟盘插件路由：提供 API、HTML 片段、一键新建、启停与手动推进。

遵循插件自动挂载机制（`NAV = []`，不重复追加侧栏菜单），同时向 `server.templates.env.globals`
注册同步上下文加载函数，使 `/paper` 首次打开即可完整服务端直出全部 18 个新模拟盘与 4 个早期短线盘。
"""
from __future__ import annotations

from datetime import date
from html import escape
from urllib.parse import urlencode

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from invest.modules.allocation import engine as alloc_engine
from invest.modules.screening import alpha_rules
from invest.modules.simulation import portfolio_paper as pp

router = APIRouter()
NAV: list[dict] = []

STRATEGY_COLOR = "#b55432"
BENCH_COLOR = "#2b6cb0"

GROUP_ORDER = (
    ("跨资产配置", "跨资产与自适应配置模拟盘", "复用跨资产配置引擎穿透到 ETF 与个股整手权重，覆盖实盘主锚、活态辅助与静态经典"),
    ("实证选股", "实证选股单规则模拟盘", "覆盖全部 7 条 11 年全周期正收益基本面规则，按各自实证持仓周期与缓冲保留区调仓"),
    ("合成与影子盘", "核心合成与小神经网络影子盘", "五项基本面等权纯股组合与三小神经网络 Top 25 12 个月真实前向影子盘"),
)


def _nav_svg(series: list[dict]) -> str | None:
    pts = [p for p in series if p.get("normalized_nav") is not None]
    if len(pts) < 2:
        return None
    w, h, pad_l, pad_r, pad_t = 640, 190, 46, 76, 12
    values = [p["normalized_nav"] for p in pts] + [
        p["benchmark_normalized"] for p in pts if p.get("benchmark_normalized") is not None
    ]
    lo, hi = min(values + [1.0]), max(values + [1.0])
    span = (hi - lo) or 1.0
    xs = lambda i: pad_l + i * (w - pad_l - pad_r) / max(len(pts) - 1, 1)
    ys = lambda v: pad_t + (hi - v) / span * (h - pad_t - 22)
    line = lambda key: " ".join(f"{xs(i):.1f},{ys(p[key]):.1f}" for i, p in enumerate(pts) if p.get(key) is not None)
    nd = 2 if span >= 0.05 else 3 if span >= 0.005 else 4
    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="组合净值与沪深 300">',
        f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{ys(1.0):.1f}" y2="{ys(1.0):.1f}" stroke="var(--line)" stroke-dasharray="3 3"/>',
    ]
    for v in sorted({lo, 1.0, hi}):
        parts.append(
            f'<text x="{pad_l - 6}" y="{ys(v) + 4:.1f}" font-size="11" text-anchor="end" fill="var(--ink-3)">{v:.{nd}f}</text>'
        )
    bench_pts = line("benchmark_normalized")
    if bench_pts:
        parts.append(f'<polyline points="{bench_pts}" fill="none" stroke="{BENCH_COLOR}" stroke-width="2"/>')
    parts.append(f'<polyline points="{line("normalized_nav")}" fill="none" stroke="{STRATEGY_COLOR}" stroke-width="2.2"/>')
    last = pts[-1]
    parts.append(
        f'<text x="{w - pad_r + 6}" y="{ys(last["normalized_nav"]) + 4:.1f}" font-size="11" fill="var(--ink-2)">组合 {last["normalized_nav"]:.{nd}f}</text>'
    )
    if last.get("benchmark_normalized") is not None:
        parts.append(
            f'<text x="{w - pad_r + 6}" y="{ys(last["benchmark_normalized"]) + 4:.1f}" font-size="11" fill="var(--ink-2)">沪深300 {last["benchmark_normalized"]:.{nd}f}</text>'
        )
    step = (w - pad_l - pad_r) / max(len(pts) - 1, 1)
    for i, p in enumerate(pts):
        bench = "—" if p.get("benchmark_normalized") is None else f'{p["benchmark_normalized"]:.3f}'
        parts.append(
            f'<rect class="hit" x="{xs(i) - step / 2:.1f}" y="{pad_t}" width="{step:.1f}" height="{h - pad_t - 22}">'
            f'<title>{p["date"]}　组合 {p["normalized_nav"]:.3f}　沪深300 {bench}</title></rect>'
        )
    parts.append(f'<text x="{pad_l}" y="{h - 4}" font-size="11" fill="var(--ink-3)">{pts[0]["date"]}</text>')
    parts.append(f'<text x="{w - pad_r}" y="{h - 4}" font-size="11" text-anchor="end" fill="var(--ink-3)">{pts[-1]["date"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _rebal_label(acct: dict) -> str:
    days = int(acct.get("rebalance_days") or 0)
    band = acct.get("band_threshold")
    if band is not None and float(band) > 0 and days > 0:
        if acct.get("strategy_ref") == "core_band_rebal":
            return f"大类 ±{float(band) * 100:.0f}% 偏离带 · 股票每 {days} 日轮动"
        return f"每 {days} 交易日或偏离 ±{float(band) * 100:.0f}%"
    if band is not None and float(band) > 0:
        return f"±{float(band) * 100:.0f}% 偏离带触发"
    return f"每 {days} 交易日再平衡"


def build_portfolio_context(port: str = "", msg: str = "", account: str = "") -> dict:
    """构建 `/paper` 顶部全量新模拟盘上下文，供模板同步直出与片段接口共用。"""
    portfolios = pp.list_portfolios()
    groups = []
    default_items = [p for p in portfolios if p["is_default"]]
    custom_items = [p for p in portfolios if not p["is_default"]]

    for key, title, desc in GROUP_ORDER:
        items = [p for p in default_items if p["category"] == key]
        for item in items:
            item["rebal_label"] = _rebal_label(item)
        groups.append({"key": key, "title": title, "desc": desc, "cards": items})

    if custom_items:
        for item in custom_items:
            item["rebal_label"] = _rebal_label(item)
        groups.append({
            "key": "自定义模拟盘",
            "title": "用户自定义模拟盘",
            "desc": "通过本页自定义策略与初始资金创建的前向模拟账户",
            "cards": custom_items,
        })

    selected_id = port if any(p["account_id"] == port for p in portfolios) else (
        portfolios[0]["account_id"] if portfolios else ""
    )
    detail = pp.portfolio_detail(selected_id) if selected_id else None
    if detail:
        detail["nav_svg"] = _nav_svg(detail["nav_series"])
        detail["rebal_label"] = _rebal_label(detail["account"])

    running_count = sum(1 for p in portfolios if p["status"] == "RUNNING")
    total_pending = sum(p["pending_count"] for p in portfolios)
    latest_day = max((p["current_day"] or p["start_day"] for p in portfolios), default="")

    return {
        "portfolios": portfolios,
        "groups": groups,
        "selected_id": selected_id,
        "detail": detail,
        "msg": msg,
        "account": account,
        "total_count": len(portfolios),
        "running_count": running_count,
        "paused_count": len(portfolios) - running_count,
        "total_pending": total_pending,
        "latest_day": latest_day,
        "alloc_schemes": alloc_engine.SCHEMES,
        "alpha_rules": alpha_rules.ALPHA_RULES,
    }


def _register_template_globals() -> None:
    from invest.app import server
    server.templates.env.globals["load_port_paper_context"] = build_portfolio_context


_register_template_globals()


def _redirect_paper(account: str = "", port: str = "", msg: str = "") -> RedirectResponse:
    params = {k: v for k, v in (("account", account), ("port", port), ("msg", msg)) if v}
    url = "/paper" + ("?" + urlencode(params) if params else "") + ("#port-detail" if port else "")
    return RedirectResponse(url, status_code=303)


def _render_fragment_html(ctx: dict) -> str:
    """渲染轻量 HTML 片段，供 `/paper/portfolios-fragment` 独立加载或异步刷新使用。"""
    account = escape(ctx["account"] or "")
    parts = ['<div class="pp-fragment">']
    for grp in ctx["groups"]:
        parts.append(
            f'<div class="pp-group-head"><h3>{escape(grp["title"])} '
            f'<span class="hint">{len(grp["cards"])} 个</span></h3>'
            f'<span class="sub">{escape(grp["desc"])}</span></div>'
        )
        parts.append('<div class="pp-grid">')
        for p in grp["cards"]:
            active = " lead" if p["account_id"] == ctx["selected_id"] else ""
            ret = p["total_return"] * 100
            cls = "up" if ret > 0 else "down" if ret < 0 else ""
            href = "/paper?" + urlencode(
                {k: v for k, v in (("account", ctx["account"]), ("port", p["account_id"])) if v}
            ) + "#port-detail"
            status_text = "运行中" if p["status"] == "RUNNING" else "已暂停"
            parts.append(
                f'<a class="kpi pick pp-card{active}" href="{escape(href)}">'
                f'<div class="pp-card-top"><span class="k">{escape(p["name"])}</span>'
                f'<span class="pp-pill {p["status"].lower()}">{status_text}</span></div>'
                f'<div class="v">{p["ending_nav"]:,.2f}</div>'
                f'<div class="n">累计 <span class="{cls}">{ret:+.2f}%</span> · 持仓 {p["position_count"]} 只 · '
                f'待执行 {p["pending_count"]} 笔 · {escape(p["rebal_label"])}</div>'
                f'</a>'
            )
        parts.append("</div>")

    detail = ctx["detail"]
    if detail:
        acct = detail["account"]
        parts.append('<div class="panel pp-detail-box" style="margin-top:16px">')
        parts.append(
            f'<h3>{escape(acct["name"])} <span class="hint">{escape(acct["category"])} · '
            f'{escape(detail["rebal_label"])} · 起始 {escape(acct["start_day"])}</span></h3>'
        )
        parts.append(
            f'<p class="muted">总净值 <b>{detail["ending_nav"]:,.2f}</b> 元 · '
            f'累计收益 <b>{detail["total_return"] * 100:+.2f}%</b> · '
            f'持仓 <b>{len(detail["holdings"])}</b> 只（{detail["market_value"]:,.2f} 元） · '
            f'明日待执行 <b>{len(detail["pending_orders"])}</b> 笔</p>'
        )
        if detail["pending_orders"]:
            parts.append("<table><thead><tr><th class='l'>方向</th><th class='l'>代码</th><th class='l'>名称</th>"
                         "<th>整手股数</th><th class='l'>执行日</th><th class='l'>原因</th></tr></thead><tbody>")
            for o in detail["pending_orders"]:
                side_cn = "买入" if o["side"] == "BUY" else "卖出"
                parts.append(
                    f"<tr><td class='l'>{side_cn}</td><td class='l'>{escape(o['code'])}</td>"
                    f"<td class='l'>{escape(o['name'])}</td><td class='num'>{int(o['qty']):,}</td>"
                    f"<td class='l'>{escape(o['exec_day'])}</td><td class='l wrap'>{escape(o['reason'])}</td></tr>"
                )
            parts.append("</tbody></table>")
        if detail["partial_orders"]:
            parts.append("<p class='muted' style='margin-top:12px'>部分成交（余量已撤）</p><table><thead><tr>"
                         "<th class='l'>方向</th><th class='l'>代码</th><th>委托</th><th>已成</th><th>余量</th>"
                         "<th class='l'>执行日</th><th class='l'>原因</th></tr></thead><tbody>")
            for o in detail["partial_orders"]:
                side_cn = "买入" if o["side"] == "BUY" else "卖出"
                parts.append(
                    f"<tr><td class='l'>{side_cn}</td><td class='l'>{escape(o['code'])}</td>"
                    f"<td class='num'>{int(o['qty']):,}</td><td class='num'>{int(o['filled_qty']):,}</td>"
                    f"<td class='num'>{int(o['qty']) - int(o['filled_qty']):,}</td>"
                    f"<td class='l'>{escape(o['exec_day'])}</td><td class='l wrap'>{escape(o['reason'])}</td></tr>"
                )
            parts.append("</tbody></table>")
        if detail["corp_actions"]:
            parts.append("<p class='muted' style='margin-top:12px'>除权除息入账</p><table><thead><tr>"
                         "<th class='l'>除权日</th><th class='l'>代码</th><th>持股</th><th>每股现金</th>"
                         "<th>入账现金</th><th>送转股</th></tr></thead><tbody>")
            for a in detail["corp_actions"]:
                parts.append(
                    f"<tr><td class='l'>{escape(a['ex_date'])}</td><td class='l'>{escape(a['code'])}</td>"
                    f"<td class='num'>{int(a['qty_before']):,}</td><td class='num'>{a['cash_per_share']:.4f}</td>"
                    f"<td class='num'>{a['cash_amount']:,.2f}</td><td class='num'>{int(a['shares_added']):,}</td></tr>"
                )
            parts.append("</tbody></table>")
        parts.append("</div>")
    parts.append("</div>")
    return "".join(parts)


@router.get("/api/paper/portfolios")
def api_paper_portfolios(account_id: str = ""):
    portfolios = pp.list_portfolios()
    selected = account_id or (portfolios[0]["account_id"] if portfolios else "")
    detail = pp.portfolio_detail(selected) if selected else None
    return {
        "count": len(portfolios),
        "portfolios": portfolios,
        "selected_id": selected,
        "detail": detail,
    }


@router.get("/paper/portfolios-fragment", response_class=HTMLResponse)
def paper_portfolios_fragment(request: Request, port: str = "", account: str = "", msg: str = ""):
    ctx = build_portfolio_context(port=port, msg=msg, account=account)
    return HTMLResponse(_render_fragment_html(ctx))


@router.post("/paper/portfolio/create")
def paper_portfolio_create(
    strategy: str = Form(...),
    capital: float = Form(1_000_000.0),
    name: str = Form(""),
    account: str = Form(""),
):
    strategy_kind, strategy_ref = strategy.split(":", 1)
    res = pp.create_custom_portfolio(
        strategy_kind=strategy_kind,
        strategy_ref=strategy_ref,
        opening_cash=capital,
        name=name,
    )
    label = res.get("name") or strategy_ref
    msg = f"已创建新模拟盘「{label}」，并挂好 {res['orders_queued']} 笔次日开盘整手建仓委托。"
    return _redirect_paper(account=account, port=res["account_id"], msg=msg)


@router.post("/paper/portfolio/toggle")
def paper_portfolio_toggle(
    account_id: str = Form(...),
    account: str = Form(""),
):
    new_status = pp.toggle_portfolio(account_id)
    detail = pp.portfolio_detail(account_id)
    acct_name = detail["account"]["name"] if detail else "该模拟盘"
    label = "已恢复运行" if new_status == "RUNNING" else "已暂停推进"
    return _redirect_paper(account=account, port=account_id, msg=f"「{acct_name}」{label}。")


@router.post("/paper/portfolio/step")
def paper_portfolio_step(
    account_id: str = Form("ALL"),
    day: str = Form(""),
    account: str = Form(""),
):
    target_day = date.fromisoformat(day) if day.strip() else pp.latest_bar_date()
    if account_id == "ALL":
        results = pp.step_all_portfolios(target_day)
        counts: dict[str, int] = {}
        for r in results:
            counts[r.get("status")] = counts.get(r.get("status"), 0) + 1
        if counts.get("NO_MARKET_DATA"):
            blocked_day = next(r["trading_date"] for r in results if r.get("status") == "NO_MARKET_DATA")
            msg = (f"{blocked_day} 全市场日线尚未落盘，{counts['NO_MARKET_DATA']} 个模拟盘未推进"
                   f"（未撮合、未写净值，委托仍按原执行日等待）；本次已推进 {counts.get('OK', 0)} 个。")
        else:
            msg = (f"全部模拟盘已核验至 {target_day.isoformat()}（本次新推进 {counts.get('OK', 0)} 个，"
                   f"已推进跳过 {counts.get('ALREADY_STEPPED', 0)} 个）。")
        return _redirect_paper(account=account, msg=msg)
    res = pp.step_portfolio(account_id, target_day)
    detail = pp.portfolio_detail(account_id)
    acct_name = detail["account"]["name"] if detail else "该模拟盘"
    status = res.get("status")
    if status == "OK":
        days = res["stepped_days"]
        span = f"{days[0]} 至 {days[-1]}（补算 {len(days)} 个交易日）" if len(days) > 1 else target_day.isoformat()
        extra = f"、部分成交 {res['partial']} 笔" if res["partial"] else ""
        extra += f"、除息入账 {res['dividend_cash']:,.2f} 元" if res["dividend_cash"] else ""
        msg = (
            f"「{acct_name}」已推进至 {span}：买成 {res['filled_buys']} 笔、"
            f"卖成 {res['filled_sells']} 笔{extra}、净值 {res['nav']:,.2f} 元。"
        )
    elif status == "ALREADY_STEPPED":
        msg = f"「{acct_name}」已完成 {target_day.isoformat()} 盘后估值（净值 {res['nav']:,.2f} 元），无需重复推进。"
    elif status == "NO_MARKET_DATA":
        msg = f"「{acct_name}」：{res['message']}。"
    else:
        msg = f"「{acct_name}」在 {target_day.isoformat()} 状态：{status}。"
    return _redirect_paper(account=account, port=account_id, msg=msg)
