"""组合模拟盘列表、明细、新建、启停与手动推进。"""
from __future__ import annotations

import math
from datetime import date
from uuid import uuid4
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import RedirectResponse

from invest.modules.allocation import engine as alloc_engine
from invest.modules.screening import alpha_rules
from invest.modules.simulation import derivatives_paper as dp
from invest.modules.simulation import hk_paper
from invest.modules.simulation import portfolio_paper as pp

router = APIRouter()
NAV: list[dict] = []

STRATEGY_COLOR = "#1f5f8b"
BENCH_COLOR = "#2b6cb0"

GROUP_ORDER = (
    ("主力旗舰（不借钱）", "主力旗舰（不借钱）", "现役默认、双核纯现货 1.0x 与自研新版双池旗舰，零杠杆稳健复利主力。"),
    ("两融与期指增压", "两融与期指增压（1.5倍高攻）", "基于双核铁底盘的顺风 1.5 倍两融、常驻 1.5 倍两融与 300 万+ 期指免息 1.5 倍。"),
    ("全天候多引擎（+商品多空）", "全天候多引擎（+30品种商品多空）", "85%～88% 证券底盘 + 12%～15% 期货保证金现金（对应 30 品种商品多空与国债/期指贴水）。"),
    ("自研世界模型演进", "自研世界模型演进", "自研 JEPA-PA v4.5 宏观门控与 v2 稳健底座，及独立纯股模拟盘。"),
    ("进攻门控与海外对照", "进攻门控与海外隐波对照", "12 股无隐波基准、多模态 12 股、平滑护盾、半年逆向与美股黄金隐波点数对照。"),
    ("经典底盘与历史研究", "经典底盘与历史研究（含 20 年双审 / 跨资产 / 选股 / AI 影子）", "主线前沿、20.8 年双审主力、时代自适应与 AI 投委会、经典跨资产、实证选股单规则与小神经影子盘。"),
)

_GROUP_CATEGORY_MAP: dict[str, set[str]] = {
    "主力旗舰（不借钱）": {"主力旗舰（不借钱）", "当前预填"},
    "两融与期指增压": {"两融与期指增压"},
    "全天候多引擎（+商品多空）": {"全天候多引擎（+商品多空）"},
    "自研世界模型演进": {"自研世界模型演进", "自研世界模型前向"},
    "进攻门控与海外对照": {"进攻门控与海外对照"},
    "经典底盘与历史研究": {
        "经典底盘与历史研究", "20.8年双审主力", "20.8年双审旗舰", "低利率破局增强",
        "20.6年选股融合", "20.6年双审选股", "16年AI前向验证", "19年AI平行前向", "进攻复利旗舰",
        "时代自适应旗舰", "前向对照", "AI 前向实盘", "实验对照",
        "跨资产配置", "实证选股", "合成与影子盘",
    },
}


def _nav_svg(series: list[dict]) -> str | None:
    pts = [p for p in series if p.get("normalized_nav") is not None]
    if len(pts) < 2:
        return None
    w, h, pad_l, pad_r, pad_t = 640, 190, 52, 105, 12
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
        label_y = ys(last["benchmark_normalized"])
        if abs(label_y - ys(last["normalized_nav"])) < 15:
            label_y = ys(last["normalized_nav"]) + (15 if label_y < h / 2 else -15)
        parts.append(
            f'<text x="{w - pad_r + 6}" y="{label_y + 4:.1f}" font-size="11" fill="var(--ink-2)">沪深300 {last["benchmark_normalized"]:.{nd}f}</text>'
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
    return pp.rebalance_label(acct)


def build_portfolio_context(port: str = "", msg: str = "", account: str = "") -> dict:
    """构建 `/paper` 顶部全量新模拟盘上下文，供模板同步直出与片段接口共用。"""
    portfolios = pp.list_portfolios()
    # 对含真实期货腿的模拟盘（APEX 全天候系列 + 猛将增压期指版），把期货腿盈亏并入列表卡片全口径净值与收益率
    _fut_refs = set(alloc_engine.fund_portfolios.APEX_CTA_SPECS) | {alloc_engine.fund_portfolios.VANGUARD_FUT15}
    for _p in portfolios:
        if _p.get("strategy_ref") in _fut_refs and _p.get("ending_nav") and _p.get("opening_cash"):
            _fp = dp.get_futures_paper_summary(
                _p["strategy_ref"],
                include_live=False,
                spot_ending_nav=_p["ending_nav"],
                spot_opening_cash=_p["opening_cash"],
            )
            _cb = (_fp or {}).get("combined_with_spot")
            if _cb:
                _p["spot_ending_nav"] = _p["ending_nav"]
                _p["ending_nav"] = _cb["combined_nav"]
                _p["total_pnl"] = round(_cb["combined_nav"] - float(_p["opening_cash"]), 2)
                _p["total_return"] = round(_cb["combined_return_pct"] / 100.0, 6)
                if _p.get("observation_return") is not None and _p.get("observation_days"):
                    _p["observation_pnl"] = round(float(_p.get("observation_pnl") or 0.0) + float(_cb["futures_pnl_scaled_rmb"]), 2)
                    _p["observation_return"] = round(_p["observation_pnl"] / max(float(_p["opening_cash"]), 1.0), 6)
                _p["futures_pnl_rmb"] = _cb["futures_pnl_scaled_rmb"]
    groups = []
    default_items = [p for p in portfolios if p["is_default"]]
    custom_items = [p for p in portfolios if not p["is_default"]]

    seen_default_ids: set[str] = set()
    for key, title, desc in GROUP_ORDER:
        cats = _GROUP_CATEGORY_MAP.get(key) or {key}
        items = [p for p in default_items if p["category"] in cats and p["account_id"] not in seen_default_ids]
        if key == "主力旗舰（不借钱）":
            _flag_order = {"PORT:fund_bg_pub12_iv20": 0, "PORT:fund_bg_dual_core_1x": 1, "PORT:fund_bg_jepa_pa_v5": 2}
            items.sort(key=lambda x: (_flag_order.get(x["account_id"], 99), x["account_id"]))
        for item in items:
            seen_default_ids.add(item["account_id"])
            item["rebal_label"] = _rebal_label(item)
        if items:
            groups.append({"key": key, "title": title, "desc": desc, "cards": items})

    leftover = [p for p in default_items if p["account_id"] not in seen_default_ids]
    if leftover:
        for item in leftover:
            item["rebal_label"] = _rebal_label(item)
        groups.append({"key": "其他策略", "title": "其他默认前向模拟盘", "desc": "其余策略前向模拟盘", "cards": leftover})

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
    detail = pp.portfolio_detail(selected_id, include_history=True) if selected_id else None
    if detail:
        detail["nav_svg"] = _nav_svg(detail["observation_series"])
        detail["rebal_label"] = _rebal_label(detail["account"])
        ref = detail["account"].get("strategy_ref") or ""
        if ref in alloc_engine.fund_portfolios.APEX_CTA_SPECS or ref == alloc_engine.fund_portfolios.VANGUARD_FUT15:
            detail["futures_paper"] = dp.get_futures_paper_summary(
                ref,
                spot_ending_nav=detail.get("ending_nav"),
                spot_opening_cash=detail["account"].get("opening_cash"),
            )
        # 两融杠杆模拟盘单独拆出融资余额、估算维持担保比例与实际累计 6% 年息明细，并从 other_pnl 中剥离以免重复计入
        cash_end = float(detail.get("cash") or detail["account"].get("cash") or 0.0)
        mv_end = float(detail.get("market_value") or 0.0)
        if cash_end < -1.0:
            borrowed = round(-cash_end, 2)
            collat_pct = round(mv_end / borrowed * 100.0, 1) if borrowed > 0 else None
            nav_rows = detail.get("nav_series") or []
            _, _, borrow_rate = pp._boost_leverage(ref, date.fromisoformat(str(detail["account"].get("current_day") or detail["account"].get("start_day"))))
            if borrow_rate <= 0.0:
                borrow_rate = 0.06
            accrued_int = 0.0
            for prev_row, cur_row in zip(nav_rows, nav_rows[1:]):
                prev_cash = float(prev_row.get("cash") or 0.0)
                if prev_cash < 0.0:
                    d0 = date.fromisoformat(str(prev_row["date"]))
                    d1 = date.fromisoformat(str(cur_row["date"]))
                    cal_days = max(1, (d1 - d0).days)
                    accrued_int = round(accrued_int + round(abs(prev_cash) * borrow_rate * cal_days / 365.0, 2), 2)
            detail["margin_summary"] = {
                "borrowed": borrowed,
                "collateral_pct": collat_pct,
                "est_interest_rmb": accrued_int,
                "annual_rate_pct": round(borrow_rate * 100.0, 2),
            }
            if detail.get("other_pnl") is not None:
                detail["other_pnl_ex_interest"] = round(float(detail["other_pnl"]) + accrued_int, 2) + 0.0

    running_count = sum(1 for p in portfolios if p["status"] == "RUNNING")
    total_pending = sum(p["pending_count"] for p in portfolios)
    latest_day = max((p["current_day"] or p["start_day"] for p in portfolios), default="")

    return {
        "portfolios": portfolios,
        "coverage": pp.allocation_coverage(portfolios),
        "signals": pp.model_status(date.fromisoformat(latest_day), latest=True) if latest_day else None,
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
        "alloc_schemes": {key: alloc_engine.SCHEMES[key] for key in pp.ALLOCATION_POLICIES},
        "alpha_rules": alpha_rules.ALPHA_RULES,
        "hk_portfolios": hk_paper.list_hk_portfolios(),
        "futures_portfolios": dp.list_all_futures_paper_summaries(),
    }


def _register_template_globals() -> None:
    from invest.app import server
    server.templates.env.globals["load_port_paper_context"] = build_portfolio_context


_register_template_globals()


def _redirect_paper(account: str = "", port: str = "", msg: str = "") -> RedirectResponse:
    params = {k: v for k, v in (("account", account), ("port", port), ("msg", msg)) if v}
    url = "/paper" + ("?" + urlencode(params) if params else "") + ("#port-detail" if port else "")
    return RedirectResponse(url, status_code=303)


@router.get("/api/paper/portfolios")
def api_paper_portfolios(account_id: str = ""):
    portfolios = pp.list_portfolios()
    selected = account_id or (portfolios[0]["account_id"] if portfolios else "")
    detail = pp.portfolio_detail(selected) if selected else None
    return {
        "count": len(portfolios),
        "coverage": pp.allocation_coverage(portfolios),
        "portfolios": portfolios,
        "selected_id": selected,
        "detail": detail,
    }


@router.get("/api/paper/signals")
def api_paper_signals():
    return pp.model_status(pp.latest_bar_date(), latest=True)


@router.post("/paper/portfolio/create")
def paper_portfolio_create(
    strategy: str = Form(...),
    capital: float = Form(1_000_000.0),
    name: str = Form(""),
    account: str = Form(""),
):
    strategy_kind, _, strategy_ref = strategy.partition(":")
    if not math.isfinite(capital) or capital <= 0:
        raise HTTPException(422, "初始资金须为正数")
    if strategy_kind == "allocation" and strategy_ref in alloc_engine.SCHEMES:
        auto_name = alloc_engine.SCHEMES[strategy_ref]["short"]
        if strategy_ref not in pp.ALLOCATION_POLICIES:
            raise HTTPException(422, alloc_engine.SCHEMES[strategy_ref]["paper_unavailable"])
        spec = pp.ALLOCATION_POLICIES[strategy_ref]
        category, rebalance_days, band = spec["category"], spec["rebalance_days"], spec["band_threshold"]
    elif strategy_kind == "alpha_rule" and strategy_ref in alpha_rules.ALPHA_RULES:
        rule = alpha_rules.ALPHA_RULES[strategy_ref]
        auto_name, category, band = rule["name"], "实证选股", None
        rebalance_days = int(rule["defaults"].get("hold", 15))
    else:
        spec = next((item for item in pp.DEFAULT_PORTFOLIOS
                     if item["strategy_kind"] == strategy_kind and item["strategy_ref"] == strategy_ref
                     and strategy_kind in ("five_core", "nn_shadow", "ai_stock_shadow")), None)
        if spec is None:
            raise HTTPException(422, f"未知模拟盘策略：{strategy}")
        auto_name, category = spec["name"], spec["category"]
        rebalance_days, band = spec["rebalance_days"], spec["band_threshold"]
    res = pp.create_portfolio(
        account_id=f"PORT:custom:{strategy_ref}:{uuid4().hex}",
        name=name.strip() or f"{auto_name}（自定义 {capital:,.2f} 元）",
        category=category,
        strategy_kind=strategy_kind,
        strategy_ref=strategy_ref,
        opening_cash=capital,
        rebalance_days=rebalance_days,
        band_threshold=band,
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
    try:
        dp.step_derivatives_paper_ledger()
    except Exception:
        pass
    if account_id == "ALL":
        results = pp.step_all_portfolios(target_day)
        if not results:
            return _redirect_paper(account=account, msg="非交易日或无运行账户")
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
