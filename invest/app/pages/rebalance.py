"""实盘差额调仓指令单插件页面：GET /rebalance、POST /rebalance/plan、GET|POST /rebalance/export.csv。"""
from __future__ import annotations

import csv
import io
from datetime import date
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from invest.app.kit import page, today
from invest.modules.allocation.stock_concise import CONCISE_MODES
from invest.modules.portfolio import rebalance_diff as rd
from invest.modules.portfolio.staged_rebalance import build_staged_rebalance_plan, export_staged_csv
from invest.platform.calendar import next_trading_day

router = APIRouter()


NAV = [dict(
    group="线 1 · 持仓",
    title="实盘调仓指令",
    path="/rebalance",
    section="rebalance",
    order=55,
    icon='<path d="M2.5 5h11M10.5 2.5 13.5 5l-3 2.5M13.5 11h-11M5.5 8.5 2.5 11l3 2.5"/>',
)]

MIN_TRADE_OPTIONS = (
    (0.0, "0%（精确对齐每一手）"),
    (0.005, "±0.5%（省去微调零头）"),
    (0.01, "±1.0%（稳健低换手）"),
    (0.02, "±2.0%（极简低换手）"),
    (0.05, "±5.0%（仅限单只证券）"),
)

CASH_POLICY_OPTIONS = (
    ("invest_all", "现有可用现金与新增资金一并投入配齐"),
    ("residual_keep", "现有现金视作整手残留备用金，仅配置新增资金（与模拟盘同口径）"),
)

QUICK_EXTRA_CASH = (
    (0, "不追加"),
    (10_000, "+1万"),
    (20_000, "+2万"),
    (50_000, "+5万"),
    (100_000, "+10万"),
)


def _as_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "on", "yes")


def _as_float(value: str | float | int | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _resolve_rotate_stocks(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value or "").strip().lower()
    if s in ("", "auto"):
        return rd.DEFAULT_ROTATE_STOCKS
    return s in ("1", "true", "on", "yes")


def _resolve_page_source(account, mode, source):
    if mode == "manual":
        return mode, ""
    sources = rd.list_account_sources()
    if mode == "sim":
        candidates = sources["sim_accounts"]
        if not candidates or (source and source not in {item["source_id"] for item in candidates}):
            raise HTTPException(422, "所选模拟账户不可用，请重新选择。")
        return mode, source
    if mode not in ("auto", "real"):
        raise HTTPException(422, "持仓来源无效，请重新选择。")
    accounts = sources["real_accounts"]
    if not (account or source):
        if accounts and all(item.get("account_type") == "PAPER" for item in accounts):
            return "real", accounts[0]["source_id"]
        return mode, source
    if not account and source.startswith("ledger:"):
        account = source.removeprefix("ledger:")
    elif not account:
        account = source
    if account in ("ALL", "ALL_REAL"):
        if not any(item.get("account_type") == "REAL" for item in accounts):
            raise HTTPException(422, "尚无可合并的实盘账户，请单独选择账户。")
        selected = "ALL"
    else:
        matches = [item for item in accounts if item["account_id"] == account]
        if not matches:
            matches = [item for item in accounts if item.get("name") == account]
        if len(matches) != 1:
            raise HTTPException(422, "无法唯一确定所选账户，请重新选择。")
        selected = matches[0]["source_id"]
    canonical = "ALL" if source == "ALL_REAL" else source.removeprefix("ledger:")
    if source and canonical != selected.removeprefix("ledger:"):
        raise HTTPException(422, "所选账户与持仓来源不一致，请重新选择。")
    return "real", selected


def _generate_plan(*, extra_cash, **options):
    if options["strategy_key"] not in rd.list_strategy_catalog()["by_key"]:
        raise HTTPException(422, "所选方案不可用，请重新选择。")
    concise = options.get("concise", "")
    if concise and (concise not in CONCISE_MODES or not options["strategy_key"].startswith("alloc:")):
        raise HTTPException(422, "当前策略不支持所选个股清单。")
    cb_mode = str(options.get("cb_sleeve_mode") or rd.DEFAULT_CB_SLEEVE_MODE).strip().lower()
    if cb_mode not in rd.CB_SLEEVE_MODES:
        raise HTTPException(422, "所选可转债独立仓模式无效，请重新选择。")
    options["cb_sleeve_mode"] = cb_mode
    rot = _resolve_rotate_stocks(options.get("rotate_stocks"))
    options["rotate_stocks"] = rot
    if extra_cash >= 0:
        return rd.generate_rebalance_plan(extra_cash=extra_cash, **options)

    # 提现视为调仓前从一个账户预留资金。调仓引擎继续按分户余额计算。
    withdrawal = round(-extra_cash, 2)
    sources = rd.list_account_sources()
    mode, source_id = options["source_mode"], options["source_id"]
    holdings_text, manual_cash = options["manual_holdings"], options["manual_cash"]
    demo = False
    if mode == "auto":
        mode, source_id = ("real", "ALL") if sources["real_accounts"] else ("manual", "")
    if mode == "real" and not sources["real_accounts"]:
        mode, source_id = "manual", ""
    if mode == "manual" and options["source_mode"] != "manual" and not holdings_text.strip():
        holdings_text, manual_cash, demo = rd.DEFAULT_MANUAL_HOLDINGS, rd.DEFAULT_MANUAL_CASH, True
    if mode == "sim" and not source_id and sources["sim_accounts"]:
        accounts = sources["sim_accounts"]
        source_id = next((row for row in accounts if row["position_count"] > 0), accounts[0])["source_id"]

    if mode == "manual":
        holdings, warnings = rd.parse_manual_holdings(holdings_text)
        label = "手工快录持仓（示例预填，可直接修改）" if demo else "手工快录持仓"
        accounts = [{"account_id": "手工快录账户", "cash": round(manual_cash, 2), "holdings": holdings}]
    else:
        _, market_day = rd.fetch_market_snapshots(["518880"])
        basis = date.fromisoformat(market_day) if market_day else today()
        loaded = rd.load_account_holdings_by_account(mode, source_id, next_trading_day("SSE", basis).isoformat())
        accounts, label, warnings = loaded["accounts"], loaded["label"], loaded["warnings"]
        if not accounts:
            raise HTTPException(422, "找不到用于提现的账户")
    source = max(accounts, key=lambda row: row["cash"])
    if source["cash"] < withdrawal:
        raise HTTPException(422, f"账户 {source['account_id']} 可用现金 {source['cash']:,.2f} 元，"
                                f"不足以预留提现 {withdrawal:,.2f} 元")
    source["cash"] = round(source["cash"] - withdrawal, 2)

    cash_policy = options["cash_policy"]
    if cash_policy not in ("invest_all", "residual_keep"):
        cash_policy = "residual_keep" if any(row.get("is_band_sim") for row in accounts) else "invest_all"
    codes = {code for row in accounts for code in row["holdings"]}
    held_quotes, _ = rd.fetch_market_snapshots(sorted(codes))
    equity = sum(row["cash"] + sum(rd.position_value(qty, held_quotes.get(code, {}).get("close") or 0)
                                    for code, qty in row["holdings"].items()) for row in accounts)
    target = rd.build_target_weights(options["strategy_key"], capital=equity, held_codes=codes, concise=concise)
    target, cb_sleeve_info = rd.apply_cb_sleeve_to_targets(target, cb_mode, capital=equity)
    if cb_sleeve_info and cb_sleeve_info.get("note"):
        warnings.append(cb_sleeve_info["note"])
    quotes, market_day = rd.fetch_market_snapshots(sorted(codes | target["targets"].keys()))
    for code, asset in target["targets"].items():
        if asset.get("instrument_type") == "CB" and code not in quotes and asset.get("close"):
            quotes[code] = {
                "code": code, "close": float(asset["close"]), "price_date": str(asset.get("price_date") or ""),
                "is_suspended": False, "is_missing_price": False,
            }
    plan = rd.compute_multi_account_rebalance_plan(
        accounts=accounts, target_items=target["targets"], market_snapshots=quotes,
        separate_accounts=options.get("separate_accounts", False),
        as_of=max(market_day, target["as_of"]), cash_policy=cash_policy, source_label=label,
        incremental_only=options["incremental_only"], min_trade_pct=options["min_trade_pct"],
        rotate_stocks=rot,
        warnings=warnings, **{k: target[k] for k in ("strategy_meta", "strategy_key", "strategy_note",
                                                      "is_band_scheme", "band_pct")},
    )
    selected = plan["account_plans"][0 if plan.get("pooled_accounts") else accounts.index(source)]
    for summary in (plan["summary"], selected):
        summary["extra_cash"] = -withdrawal
        summary["current_cash"] = round(summary["current_cash"] + withdrawal, 2)
        summary["current_total_assets"] = round(summary["current_total_assets"] + withdrawal, 2)
    for sleeve in plan["class_compare"]:
        if sleeve["key"] == "CASH":
            sleeve["before_amount"] = round(sleeve["before_amount"] + withdrawal, 2)
        sleeve["before_weight"] = sleeve["before_amount"] / plan["summary"]["current_total_assets"]
        sleeve["before_drift"] = sleeve["before_weight"] - sleeve["target_weight"]
    plan.update(resolved_source_mode=mode, resolved_source_id=source_id, manual_holdings_text=holdings_text,
                manual_cash=manual_cash, used_demo_fallback=demo, account_sources=sources,
                strategy_catalog=rd.list_strategy_catalog(), rotate_stocks=rot, concise=concise,
                cb_sleeve_mode=cb_mode, cb_sleeve=cb_sleeve_info, intraday_clock=dict(rd.INTRADAY_CLOCK_GUIDE),
                tranches=rd.DEFAULT_TRANCHES, keep_cap=rd.DEFAULT_KEEP_CAP, max_stocks=rd.DEFAULT_MAX_STOCKS)
    rd.mark_buy_funding(plan, accounts)
    return plan


def _staged_results(
    plan: dict,
    stages: int,
    monthly_cash: float,
    incremental: bool,
    *,
    max_turnover_per_stage: float = 0.125,
    optimizer: str = "convex",
) -> list[dict]:
    accounts = plan.get("account_plans", [])
    if not accounts:
        return []
    funded = max(range(len(accounts)), key=lambda index: accounts[index]["current_cash"])
    portfolios = [[] for _ in accounts]
    for row in plan["current_holdings"]:
        portfolios[row.get("account_index", 0)].append(row)
    budgets = [None] * len(accounts)
    if len(accounts) > 1 and plan["strategy_key"].startswith("alloc:") and any(
        row["instrument_type"] in rd.FRACTIONAL_TYPES for row in plan["current_holdings"]
    ):
        targets = {}
        for asset in plan["target_assets"]:
            sleeve = asset["sleeve"]
            targets[sleeve] = targets.get(sleeve, 0.0) + asset["weight"]
        capitals = [max(0.0, a["current_total_assets"] + (monthly_cash * stages if idx == funded else 0.0))
                    for idx, a in enumerate(accounts)]
        valued = [[row for row in rows if row["market_value"] is not None] for rows in portfolios]
        budgets = rd.allocate_sleeve_budgets(valued, capitals, targets, account_ids=[a["account_id"] for a in accounts])
    if not 0 <= max_turnover_per_stage <= 1:
        raise HTTPException(422, "单期换手上限应在 0% 到 100% 之间。")
    eff_opt = "linear" if str(optimizer or "convex").lower() == "linear" else "convex"
    results = []
    for index, account in enumerate(accounts):
        acct_targets = plan["target_assets"]
        acct_budget = budgets[index]
        if not rd._is_brokerage_account(account["account_id"]):
            acct_targets = [asset for asset in acct_targets if asset.get("instrument_type") != "CB"]
            if acct_budget is not None and acct_budget.get("CB"):
                acct_budget = {**acct_budget, "CB": 0.0}
        result = build_staged_rebalance_plan(
            portfolios[index], account["current_cash"], target_scheme=plan["strategy_key"], stages=stages,
            monthly_cash=monthly_cash if index == funded else 0.0,
            max_turnover_per_stage=max_turnover_per_stage,
            incremental_only=incremental,
            # 只买不卖：账户里原有的闲置现金和每期新增资金都可以分期投进去，只是不卖出现有持仓
            target_assets=acct_targets, sleeve_budgets=acct_budget, new_cash_only=False,
            optimizer=eff_opt,
            reserve_ratio=plan.get("reserve_ratio", 0.0),
        )
        for stage in result["stages"]:
            stage["stock_list"] = CONCISE_MODES.get(plan.get("concise"), "原方案")
        results.append({"account": account["account_id"], **result})
    return results


def _build_csv_response(plan: dict) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf)
    s = plan["summary"]
    meta = plan["strategy_meta"]

    writer.writerow([
        "执行阶段", "所属账户", "方向", "代码", "名称", "板块/类别",
        "现持仓数量", "目标持仓数量", "下单数量", "参考价(元)", "价格日期",
        "预计交易金额(元)", "免五佣金或赎回费(元)", "预计印花税(元)", "最低5元口径费(元)", "现金变动/市值(元)",
        "当前权重(%)", "目标权重(%)", "风控标记", "调仓原因", "持仓单位", "下单单位",
    ])

    for o in plan["sell_orders"]:
        unit = rd.HOLDING_UNITS[o["instrument_type"]]
        writer.writerow([
            "第一步·先卖", o.get("account_id", ""), "卖出", o["code"], o["name"], o["board_label"],
            o["held_qty"], o["target_qty"], o["trade_qty"], str(o["price"]), o.get("price_date", ""),
            f"{o['trade_amount']:.2f}", f"{o['commission']:.2f}", f"{o['stamp_duty']:.2f}",
            f"{o['fee_min5']:.2f}", f"+{o['cash_impact']:.2f}",
            f"{o['current_weight'] * 100:.2f}", f"{o['target_weight'] * 100:.2f}",
            "、".join(o.get("risk_tags") or []), o["reason"], unit, unit,
        ])

    for o in plan["buy_orders"]:
        unit = rd.HOLDING_UNITS[o["instrument_type"]]
        otc = o["instrument_type"] == "OTC_FUND"
        writer.writerow([
            o["funding_status"], o.get("account_id", ""), "待核价" if o.get("pending_quote") else "待重算" if o["pending_funding"] else "买入", o["code"], o["name"], o["board_label"],
            o["held_qty"], o["target_qty"], "" if o["pending_funding"] else o["trade_amount"] if otc else o["trade_qty"], str(o["price"]), o.get("price_date", ""),
            f"{o['trade_amount']:.2f}", f"{o['commission']:.2f}", "0.00",
            f"{o['fee_min5']:.2f}", "" if o["pending_funding"] else f"-{o['cash_impact']:.2f}",
            f"{o['current_weight'] * 100:.2f}", f"{o['target_weight'] * 100:.2f}",
            "、".join(o.get("risk_tags") or []), o["reason"], unit, "元" if otc else unit,
        ])

    for item in plan.get("quote_previews", []):
        writer.writerow([
            "目标缺口·不下单", item["account_id"], "待核价", item["code"], item["name"], "ETF",
            *[""] * 12, item["reason"], f"缺口 {item['target_gap']:.2f} 元，未计入买单与资金需求", "", "",
        ])
    for h in plan["hold_items"]:
        writer.writerow([
            "第三步·保留不动", h.get("account_id", ""), "保留", h["code"], h["name"], h["board_label"],
            h["held_qty"], h["target_qty"], 0, str(h["price"]), h.get("price_date", ""),
            "0.00", "0.00", "0.00", "0.00", f"{h['market_value']:.2f}",
            f"{h['current_weight'] * 100:.2f}", f"{h['target_weight'] * 100:.2f}",
            "", h["reason"], rd.HOLDING_UNITS[h["instrument_type"]], "",
        ])

    for u in plan.get("unexecutable_items", []):
        writer.writerow([
            "冻结/不可执行", u.get("account_id", ""), u["status"], u["code"], u["name"], u["board_label"],
            u["held_qty"], 0, 0, "" if u["price"] is None else str(u["price"]), u.get("price_date", ""),
            "0.00", "0.00", "0.00", "0.00",
            "" if u["market_value"] is None else f"{u['market_value']:.2f}",
            "", "", u["status"], u["reason"], rd.HOLDING_UNITS.get(u["instrument_type"], ""), "",
        ])

    writer.writerow([])
    writer.writerow([
        "汇总核对",
        plan["source_label"],
        "定投不卖模式" if plan["incremental_only"] else "先卖后买再平衡",
        plan["strategy_key"],
        meta.get("name", "") + (" · " + CONCISE_MODES[plan["concise"]] if plan.get("concise") else ""),
        plan["cash_policy"],
        "", "", "", "", plan["as_of"],
        f"卖 {s['sell_gross']:.2f} / 买 {s['buy_gross']:.2f}",
        f"{s['total_commission']:.2f}",
        f"{s['total_stamp_duty']:.2f}",
        f"{s['total_fees_min5']:.2f}",
        f"留存现金 {s['ending_cash']:.2f}",
        f"换手 {s['turnover_one_way'] * 100:.2f}%",
        f"资金守恒={'通过' if s['cash_conserved'] else '异常'}",
        "",
        (
            f"当前总资产 {s['current_total_assets']:,.2f} "
            f"{'− 提取' if s['extra_cash'] < 0 else '+ 新增'} {abs(s['extra_cash']):,.2f} "
            f"= 调仓后市值 {s['ending_market_value']:,.2f} + 留存现金 {s['ending_cash']:,.2f} "
            f"+ 免五费用 {s['total_fees']:,.2f}（传统最低5元口径 {s['total_fees_min5']:,.2f}，执行日 {plan['exec_day']}）"
        ),
    ])

    safe_ref = plan["strategy_key"].replace(":", "_").replace("@", "_")
    filename = f"rebalance_order_{safe_ref}_{plan['as_of']}.csv"
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _export_query_url(plan: dict, **stage_options) -> str:
    params = {
        "source_mode": plan["resolved_source_mode"],
        "source_id": plan["resolved_source_id"],
        "strategy": plan["strategy_key"],
        "concise": plan.get("concise", ""),
        "extra_cash": f"{plan['summary']['extra_cash']:.2f}",
        "incremental_only": "1" if plan["incremental_only"] else "0",
        "rotate_stocks": "1" if plan.get("rotate_stocks") else "0",
        "min_trade_pct": str(plan["min_trade_pct"]),
        "cash_policy": plan["cash_policy"],
        "cb_sleeve_mode": plan.get("cb_sleeve_mode", rd.DEFAULT_CB_SLEEVE_MODE),
    }
    if plan["resolved_source_mode"] == "manual":
        params["manual_holdings"] = plan["manual_holdings_text"]
        params["manual_cash"] = f"{plan['manual_cash']:.2f}"
    return "/rebalance/export.csv?" + urlencode({**params, **stage_options})


def _render_plan_page(request: Request, account: str, plan: dict, *,
                      staged=False, stages=6, monthly_cash=0.0, staged_incremental=False,
                      max_turnover_per_stage=0.125, optimizer="convex") -> HTMLResponse:
    source = plan["resolved_source_id"]
    if plan["resolved_source_mode"] == "real" and source in ("", "ALL"):
        real = [item for item in plan["account_sources"]["real_accounts"] if item.get("account_type") == "REAL"]
        account = real[0]["account_id"] if len(real) == 1 else "ALL_REAL"
    elif plan["resolved_source_mode"] == "real" and source.startswith("ledger:"):
        account = source.removeprefix("ledger:")
    stage_options = {
        "stages": stages,
        "monthly_cash": monthly_cash,
        "staged_incremental": int(staged_incremental),
        "max_turnover_per_stage": max_turnover_per_stage,
        "optimizer": optimizer,
    }
    return page(
        request,
        "rebalance.html",
        account=account,
        plan=plan,
        catalog=plan["strategy_catalog"],
        concise_label=CONCISE_MODES.get(plan.get("concise", "")),
        sources=plan["account_sources"],
        min_trade_options=MIN_TRADE_OPTIONS,
        cash_policy_options=CASH_POLICY_OPTIONS,
        quick_extra_cash=QUICK_EXTRA_CASH,
        holding_units=rd.HOLDING_UNITS,
        class_labels=rd.CLASS_LABELS,
        staged=staged,
        stage_options=stage_options,
        cb_sleeve=plan.get("cb_sleeve") or rd.load_cb_sleeve_signal(),
        cb_sleeve_options=list(rd.CB_SLEEVE_MODES.items()),
        intraday_clock=plan.get("intraday_clock") or rd.INTRADAY_CLOCK_GUIDE,
        vanguard_boost=plan.get("vanguard_boost"),
        apex_cta_plan=plan.get("apex_cta_plan"),
        staged_results=_staged_results(
            plan, stages, monthly_cash, staged_incremental,
            max_turnover_per_stage=max_turnover_per_stage, optimizer=optimizer,
        ) if staged else [],
        export_csv_url=_export_query_url(plan, **stage_options) if staged else _export_query_url(plan),
    )


@router.get("/rebalance", response_class=HTMLResponse)
def rebalance_page(
    request: Request,
    account: str = "",
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    concise: str = "",
    extra_cash: float = 0.0,
    incremental_only: str = "0",
    rotate_stocks: str = "auto",
    min_trade_pct: float = rd.DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    cb_sleeve_mode: str = rd.DEFAULT_CB_SLEEVE_MODE,
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
):
    source_mode, source_id = _resolve_page_source(account, source_mode, source_id)
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        concise=concise,
        extra_cash=extra_cash,
        incremental_only=_as_bool(incremental_only),
        rotate_stocks=rotate_stocks,
        min_trade_pct=min_trade_pct,
        cash_policy=cash_policy,
        cb_sleeve_mode=cb_sleeve_mode,
    )
    return _render_plan_page(request, account, plan)


@router.post("/rebalance/plan", response_class=HTMLResponse)
def rebalance_plan_post(
    request: Request,
    account: str = Form(""),
    source_mode: str = Form("auto"),
    source_id: str = Form(""),
    strategy: str = Form(rd.DEFAULT_STRATEGY),
    concise: str = Form(""),
    concise_for: str = Form(""),
    extra_cash: str = Form("0"),
    incremental_only: str = Form("0"),
    rotate_stocks: str = Form("auto"),
    min_trade_pct: str = Form(str(rd.DEFAULT_MIN_TRADE_PCT)),
    cash_policy: str = Form("auto"),
    cb_sleeve_mode: str = Form(rd.DEFAULT_CB_SLEEVE_MODE),
    manual_holdings: str = Form(""),
    manual_cash: str = Form(str(rd.DEFAULT_MANUAL_CASH)),
    plan_mode: str = Form("single"),
    stages: int = Form(6, ge=1, le=12),
    monthly_cash: float = Form(0.0, ge=0),
    staged_incremental: str = Form("0"),
    max_turnover_per_stage: float = Form(0.125, ge=0, le=1.0),
    optimizer: str = Form("convex"),
):
    staged = plan_mode == "staged"
    source_mode, source_id = _resolve_page_source(account, source_mode, source_id)
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=_as_float(manual_cash, 0.0),
        strategy_key=strategy,
        concise=concise if not concise_for or concise_for == strategy else "",
        extra_cash=0.0 if staged else _as_float(extra_cash, 0.0),
        separate_accounts=staged,
        incremental_only=_as_bool(incremental_only),
        rotate_stocks=rotate_stocks,
        min_trade_pct=_as_float(min_trade_pct, rd.DEFAULT_MIN_TRADE_PCT),
        cash_policy=cash_policy,
        cb_sleeve_mode=cb_sleeve_mode,
    )
    return _render_plan_page(request, account, plan, staged=staged, stages=stages,
                             monthly_cash=monthly_cash, staged_incremental=_as_bool(staged_incremental),
                             max_turnover_per_stage=max_turnover_per_stage, optimizer=optimizer)


@router.get("/rebalance/export.csv")
def rebalance_export_csv_get(
    account: str = "",
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    concise: str = "",
    extra_cash: float = 0.0,
    incremental_only: str = "0",
    rotate_stocks: str = "auto",
    min_trade_pct: float = rd.DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    cb_sleeve_mode: str = rd.DEFAULT_CB_SLEEVE_MODE,
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
    stages: int = 0,
    monthly_cash: float = 0.0,
    staged_incremental: str = "0",
    max_turnover_per_stage: float = 0.125,
    optimizer: str = "convex",
):
    source_mode, source_id = _resolve_page_source(account, source_mode, source_id)
    plan = _generate_plan(
        source_mode=source_mode,
        separate_accounts=bool(stages),
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        concise=concise,
        extra_cash=0.0 if stages else extra_cash,
        incremental_only=_as_bool(incremental_only),
        rotate_stocks=rotate_stocks,
        min_trade_pct=min_trade_pct,
        cash_policy=cash_policy,
        cb_sleeve_mode=cb_sleeve_mode,
    )
    if stages:
        results = _staged_results(
            plan, stages, monthly_cash, _as_bool(staged_incremental),
            max_turnover_per_stage=max_turnover_per_stage, optimizer=optimizer,
        )
        stage_rows = [{**stage, "account": result["account"]} for result in results for stage in result["stages"]]
        stage_rows.sort(key=lambda row: row["stage"])
        return Response(
            content=export_staged_csv({"stages": stage_rows}), media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="staged_rebalance_{plan["as_of"]}.csv"'},
        )
    return _build_csv_response(plan)


@router.post("/rebalance/export.csv")
def rebalance_export_csv_post(
    account: str = Form(""),
    source_mode: str = Form("auto"),
    source_id: str = Form(""),
    strategy: str = Form(rd.DEFAULT_STRATEGY),
    concise: str = Form(""),
    concise_for: str = Form(""),
    extra_cash: str = Form("0"),
    incremental_only: str = Form("0"),
    rotate_stocks: str = Form("auto"),
    min_trade_pct: str = Form(str(rd.DEFAULT_MIN_TRADE_PCT)),
    cash_policy: str = Form("auto"),
    cb_sleeve_mode: str = Form(rd.DEFAULT_CB_SLEEVE_MODE),
    manual_holdings: str = Form(""),
    manual_cash: str = Form(str(rd.DEFAULT_MANUAL_CASH)),
):
    source_mode, source_id = _resolve_page_source(account, source_mode, source_id)
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=_as_float(manual_cash, 0.0),
        strategy_key=strategy,
        concise=concise if not concise_for or concise_for == strategy else "",
        extra_cash=_as_float(extra_cash, 0.0),
        incremental_only=_as_bool(incremental_only),
        rotate_stocks=rotate_stocks,
        min_trade_pct=_as_float(min_trade_pct, rd.DEFAULT_MIN_TRADE_PCT),
        cash_policy=cash_policy,
        cb_sleeve_mode=cb_sleeve_mode,
    )
    return _build_csv_response(plan)


@router.get("/api/rebalance/plan")
def rebalance_plan_api(
    account: str = "",
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    concise: str = "",
    extra_cash: float = 0.0,
    incremental_only: str = "0",
    rotate_stocks: str = "auto",
    min_trade_pct: float = rd.DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    cb_sleeve_mode: str = rd.DEFAULT_CB_SLEEVE_MODE,
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
):
    source_mode, source_id = _resolve_page_source(account, source_mode, source_id)
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        concise=concise,
        extra_cash=extra_cash,
        incremental_only=_as_bool(incremental_only),
        rotate_stocks=rotate_stocks,
        min_trade_pct=min_trade_pct,
        cash_policy=cash_policy,
        cb_sleeve_mode=cb_sleeve_mode,
    )
    return {
        k: v for k, v in plan.items()
        if k not in ("account_sources", "strategy_catalog")
    }


@router.get("/api/rebalance/staged")
def rebalance_staged_api(
    account: str = "",
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    concise: str = "",
    stages: int = 6,
    monthly_cash: float = 0.0,
    incremental_only: str = "0",
    max_turnover_per_stage: float = 0.125,
    optimizer: str = "convex",
    cb_sleeve_mode: str = rd.DEFAULT_CB_SLEEVE_MODE,
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
):
    source_mode, source_id = _resolve_page_source(account, source_mode, source_id)
    plan = _generate_plan(
        source_mode=source_mode,
        separate_accounts=True,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        concise=concise,
        extra_cash=0.0,
        incremental_only=_as_bool(incremental_only),
        min_trade_pct=rd.DEFAULT_MIN_TRADE_PCT,
        cash_policy="auto",
        cb_sleeve_mode=cb_sleeve_mode,
    )
    results = _staged_results(
        plan,
        max(1, min(12, int(stages))),
        max(0.0, float(monthly_cash)),
        _as_bool(incremental_only),
        max_turnover_per_stage=max_turnover_per_stage,
        optimizer=optimizer,
    )
    return {
        "strategy_key": plan["strategy_key"],
        "concise": plan.get("concise", ""),
        "target_codes": [asset["code"] for asset in plan["target_assets"]],
        "strategy_name": (plan.get("strategy_meta") or {}).get("name") or plan["strategy_key"],
        "as_of": plan["as_of"],
        "stages": max(1, min(12, int(stages))),
        "max_turnover_per_stage": max_turnover_per_stage,
        "optimizer": optimizer,
        "results": results,
    }
