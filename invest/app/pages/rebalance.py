"""实盘差额调仓指令单插件页面：GET /rebalance、POST /rebalance/plan、GET|POST /rebalance/export.csv。"""
from __future__ import annotations

import csv
import io
from datetime import date
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from invest.app.kit import page, today
from invest.modules.portfolio import rebalance_diff as rd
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
    (0.005, "±0.5%（默认推荐，省去微调零头）"),
    (0.01, "±1.0%（稳健低换手）"),
    (0.02, "±2.0%（极简低换手）"),
    (0.05, "±5.0%（大类偏离带口径）"),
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


def _generate_plan(*, extra_cash, **options):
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
    equity = sum(row["cash"] + sum(qty * (held_quotes.get(code, {}).get("close") or 0)
                                    for code, qty in row["holdings"].items()) for row in accounts)
    target = rd.build_target_weights(options["strategy_key"], capital=equity, held_codes=codes)
    quotes, market_day = rd.fetch_market_snapshots(sorted(codes | target["targets"].keys()))
    plan = rd.compute_multi_account_rebalance_plan(
        accounts=accounts, target_items=target["targets"], market_snapshots=quotes,
        as_of=max(market_day, target["as_of"]), cash_policy=cash_policy, source_label=label,
        incremental_only=options["incremental_only"], min_trade_pct=options["min_trade_pct"],
        warnings=warnings, **{k: target[k] for k in ("strategy_meta", "strategy_key", "strategy_note",
                                                      "is_band_scheme", "band_pct")},
    )
    selected = next(row for row in plan["account_plans"] if row["account_id"] == source["account_id"])
    for summary in (plan["summary"], selected):
        summary["extra_cash"] = -withdrawal
        summary["current_cash"] = round(summary["current_cash"] + withdrawal, 2)
        summary["current_total_assets"] = round(summary["current_total_assets"] + withdrawal, 2)
    plan.update(resolved_source_mode=mode, resolved_source_id=source_id, manual_holdings_text=holdings_text,
                manual_cash=manual_cash, used_demo_fallback=demo, account_sources=sources,
                strategy_catalog=rd.list_strategy_catalog())
    return plan


def _build_csv_response(plan: dict) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf)
    s = plan["summary"]
    meta = plan["strategy_meta"]

    writer.writerow([
        "执行阶段", "所属账户", "方向", "代码", "名称", "板块/类别",
        "现持仓(股)", "目标股数(股)", "委托整手(股)", "参考收盘价(元)", "价格日期",
        "预计交易金额(元)", "免五佣金(元)", "预计印花税(元)", "最低5元口径费(元)", "现金变动/市值(元)",
        "当前权重(%)", "目标权重(%)", "风控标记", "调仓原因",
    ])

    for o in plan["sell_orders"]:
        writer.writerow([
            "第一步·先卖", o.get("account_id", ""), "卖出", o["code"], o["name"], o["board_label"],
            o["held_qty"], o["target_qty"], o["trade_qty"], f"{o['price']:.3f}", o.get("price_date", ""),
            f"{o['trade_amount']:.2f}", f"{o['commission']:.2f}", f"{o['stamp_duty']:.2f}",
            f"{o['fee_min5']:.2f}", f"+{o['cash_impact']:.2f}",
            f"{o['current_weight'] * 100:.2f}", f"{o['target_weight'] * 100:.2f}",
            "、".join(o.get("risk_tags") or []), o["reason"],
        ])

    for o in plan["buy_orders"]:
        writer.writerow([
            "第二步·后买", o.get("account_id", ""), "买入", o["code"], o["name"], o["board_label"],
            o["held_qty"], o["target_qty"], o["trade_qty"], f"{o['price']:.3f}", o.get("price_date", ""),
            f"{o['trade_amount']:.2f}", f"{o['commission']:.2f}", "0.00",
            f"{o['fee_min5']:.2f}", f"-{o['cash_impact']:.2f}",
            f"{o['current_weight'] * 100:.2f}", f"{o['target_weight'] * 100:.2f}",
            "、".join(o.get("risk_tags") or []), o["reason"],
        ])

    for h in plan["hold_items"]:
        writer.writerow([
            "第三步·保留不动", h.get("account_id", ""), "保留", h["code"], h["name"], h["board_label"],
            h["held_qty"], h["target_qty"], 0, f"{h['price']:.3f}", h.get("price_date", ""),
            "0.00", "0.00", "0.00", "0.00", f"{h['market_value']:.2f}",
            f"{h['current_weight'] * 100:.2f}", f"{h['target_weight'] * 100:.2f}",
            "", h["reason"],
        ])

    for u in plan.get("unexecutable_items", []):
        writer.writerow([
            "冻结/不可执行", u.get("account_id", ""), u["status"], u["code"], u["name"], u["board_label"],
            u["held_qty"], 0, 0, "" if u["price"] is None else f"{u['price']:.3f}", u.get("price_date", ""),
            "0.00", "0.00", "0.00", "0.00",
            "" if u["market_value"] is None else f"{u['market_value']:.2f}",
            "", "", u["status"], u["reason"],
        ])

    writer.writerow([])
    writer.writerow([
        "汇总核对",
        plan["source_label"],
        "定投不卖模式" if plan["incremental_only"] else "先卖后买再平衡",
        plan["strategy_key"],
        meta.get("name", ""),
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


def _export_query_url(plan: dict) -> str:
    params = {
        "source_mode": plan["resolved_source_mode"],
        "source_id": plan["resolved_source_id"],
        "strategy": plan["strategy_key"],
        "extra_cash": f"{plan['summary']['extra_cash']:.2f}",
        "incremental_only": "1" if plan["incremental_only"] else "0",
        "min_trade_pct": str(plan["min_trade_pct"]),
        "cash_policy": plan["cash_policy"],
    }
    if plan["resolved_source_mode"] == "manual":
        params["manual_holdings"] = plan["manual_holdings_text"]
        params["manual_cash"] = f"{plan['manual_cash']:.2f}"
    return "/rebalance/export.csv?" + urlencode(params)


def _render_plan_page(request: Request, account: str, plan: dict) -> HTMLResponse:
    return page(
        request,
        "rebalance.html",
        account=account,
        plan=plan,
        catalog=plan["strategy_catalog"],
        sources=plan["account_sources"],
        min_trade_options=MIN_TRADE_OPTIONS,
        cash_policy_options=CASH_POLICY_OPTIONS,
        quick_extra_cash=QUICK_EXTRA_CASH,
        export_csv_url=_export_query_url(plan),
    )


@router.get("/rebalance", response_class=HTMLResponse)
def rebalance_page(
    request: Request,
    account: str = "",
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    extra_cash: float = 0.0,
    incremental_only: str = "0",
    min_trade_pct: float = rd.DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
):
    if source_mode == "auto" and account and not source_id:
        sources = rd.list_account_sources()
        if any(a["account_id"] == account for a in sources["real_accounts"]):
            source_mode = "real"
            source_id = f"ledger:{account}"

    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        extra_cash=extra_cash,
        incremental_only=_as_bool(incremental_only),
        min_trade_pct=min_trade_pct,
        cash_policy=cash_policy,
    )
    return _render_plan_page(request, account, plan)


@router.post("/rebalance/plan", response_class=HTMLResponse)
def rebalance_plan_post(
    request: Request,
    account: str = Form(""),
    source_mode: str = Form("auto"),
    source_id: str = Form(""),
    strategy: str = Form(rd.DEFAULT_STRATEGY),
    extra_cash: str = Form("0"),
    incremental_only: str = Form("0"),
    min_trade_pct: str = Form(str(rd.DEFAULT_MIN_TRADE_PCT)),
    cash_policy: str = Form("auto"),
    manual_holdings: str = Form(""),
    manual_cash: str = Form(str(rd.DEFAULT_MANUAL_CASH)),
):
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=_as_float(manual_cash, 0.0),
        strategy_key=strategy,
        extra_cash=_as_float(extra_cash, 0.0),
        incremental_only=_as_bool(incremental_only),
        min_trade_pct=_as_float(min_trade_pct, rd.DEFAULT_MIN_TRADE_PCT),
        cash_policy=cash_policy,
    )
    return _render_plan_page(request, account, plan)


@router.get("/rebalance/export.csv")
def rebalance_export_csv_get(
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    extra_cash: float = 0.0,
    incremental_only: str = "0",
    min_trade_pct: float = rd.DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
):
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        extra_cash=extra_cash,
        incremental_only=_as_bool(incremental_only),
        min_trade_pct=min_trade_pct,
        cash_policy=cash_policy,
    )
    return _build_csv_response(plan)


@router.post("/rebalance/export.csv")
def rebalance_export_csv_post(
    source_mode: str = Form("auto"),
    source_id: str = Form(""),
    strategy: str = Form(rd.DEFAULT_STRATEGY),
    extra_cash: str = Form("0"),
    incremental_only: str = Form("0"),
    min_trade_pct: str = Form(str(rd.DEFAULT_MIN_TRADE_PCT)),
    cash_policy: str = Form("auto"),
    manual_holdings: str = Form(""),
    manual_cash: str = Form(str(rd.DEFAULT_MANUAL_CASH)),
):
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=_as_float(manual_cash, 0.0),
        strategy_key=strategy,
        extra_cash=_as_float(extra_cash, 0.0),
        incremental_only=_as_bool(incremental_only),
        min_trade_pct=_as_float(min_trade_pct, rd.DEFAULT_MIN_TRADE_PCT),
        cash_policy=cash_policy,
    )
    return _build_csv_response(plan)


@router.get("/api/rebalance/plan")
def rebalance_plan_api(
    source_mode: str = "auto",
    source_id: str = "",
    strategy: str = rd.DEFAULT_STRATEGY,
    extra_cash: float = 0.0,
    incremental_only: str = "0",
    min_trade_pct: float = rd.DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    manual_holdings: str = "",
    manual_cash: float = rd.DEFAULT_MANUAL_CASH,
):
    plan = _generate_plan(
        source_mode=source_mode,
        source_id=source_id,
        manual_holdings=manual_holdings,
        manual_cash=manual_cash,
        strategy_key=strategy,
        extra_cash=extra_cash,
        incremental_only=_as_bool(incremental_only),
        min_trade_pct=min_trade_pct,
        cash_policy=cash_policy,
    )
    return {
        k: v for k, v in plan.items()
        if k not in ("account_sources", "strategy_catalog")
    }
