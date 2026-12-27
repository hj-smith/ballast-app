"""组合分析插件与 HTML 表单。

修复内置演示资金守恒（现金非负、权重和 100%）、接入全部 18 套 PORT:* 组合模拟盘（含行业集中度、
个股权重、回撤与风险归因）、中文映射 SIM:* 策略账户名。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import FiniteFloat

from invest.app import kit
from invest.modules.allocation.engine import DEFAULT_SCHEME, portfolio_schemes
from invest.modules.data.rates import treasury_yield
from invest.modules.ledger import Account, AccountState, Fill, apply_fill
from invest.modules.ledger.core import apply_cash_dividend
from invest.modules.simulation import portfolio_paper
from invest.modules.portfolio import advanced, holdings_backtest
from invest.platform import calendar
from invest.platform.runtime.paths import BUSINESS_DB, RAW_ROOT, SYSTEM_ROOT

router = APIRouter()
NAV = [
    dict(group="线 1 · 持仓", title="持仓回测", path="/holdings-backtest", section="holdings_backtest", order=45,
         icon='<path d="M2 12.5 5.5 8.5 8.5 10.5 14 4"/><path d="M10.5 4H14v3.5"/>'),
    dict(group="线 1 · 持仓", title="组合分析", path="/portfolio", section="portfolio_pro", order=50,
         icon='<path d="M8 8V2a6 6 0 1 1-6 6h6zM5 2.7A6 6 0 0 0 2.7 5H5z"/>'),
]
ZERO = Decimal(0)
DEMO_OPENING_CASH = Decimal("200000")
REBALANCE_MODES = {"NONE": "不额外调仓", "Q": "每季恢复初始权重", "BAND5": "单只偏离超过 5 个百分点时再平衡"}
COMPARISON_SERIES = (("user", "现有持仓"), ("target", "目标方案"), ("bench", "沪深 300"))


def _sw_industry_map() -> dict[str, str]:
    """读取申万一级行业映射：以 sw_industry_map.csv 为全量底表，叠加本地最新 raw/sw 成分。"""
    def build():
        mapping: dict[str, str] = {}
        csv_path = SYSTEM_ROOT / "invest" / "modules" / "screening" / "sw_industry_map.csv"
        if csv_path.exists():
            df_csv = pd.read_csv(csv_path, dtype=str)
            for r in df_csv.itertuples(index=False):
                code = str(getattr(r, "证券代码", "")).strip().zfill(6)
                ind = str(getattr(r, "industry", "")).strip()
                if code and ind:
                    mapping[code] = ind
        info_dir = RAW_ROOT / "sw" / "index_level_1_info"
        cons_dir = RAW_ROOT / "sw" / "index_level_1_cons"
        if not info_dir.exists() or not cons_dir.exists():
            return mapping
        info_days = sorted(info_dir.glob("dt=*"))
        cons_days = sorted(cons_dir.glob("dt=*"))
        if not info_days or not cons_days:
            return mapping
        info_files = sorted(info_days[-1].glob("*.parquet"))
        code_to_ind: dict[str, str] = {}
        if info_files:
            info_df = pd.read_parquet(info_files[-1])
            for r in info_df.itertuples(index=False):
                ind_code = str(getattr(r, "行业代码", "")).split(".")[0]
                ind_name = str(getattr(r, "行业名称", "")).strip()
                if ind_code and ind_name:
                    code_to_ind[ind_code] = ind_name
        for f in sorted(cons_days[-1].glob("*.parquet")):
            stem = f.stem
            ind_code = stem.split("_")[0] if "_" in stem else stem
            ind_name = code_to_ind.get(ind_code)
            if not ind_name:
                meta_path = f.with_suffix(".parquet.meta.json")
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    sym = str((meta.get("params") or {}).get("symbol", "")).split(".")[0]
                    ind_name = code_to_ind.get(sym, "")
            if not ind_name:
                continue
            df = pd.read_parquet(f)
            col = "证券代码" if "证券代码" in df.columns else df.columns[1]
            for c in df[col].astype(str):
                mapping[c.zfill(6)] = ind_name
        return mapping
    return kit.cached("portfolio-sw-l1-map-v2", 3600, build)


def _sim_and_port_catalog() -> tuple[dict[str, str], list[dict]]:
    sim_names: dict[str, str] = {}
    port_rows: list[dict] = []
    if BUSINESS_DB.exists():
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "strategy_account" in tables:
                for r in conn.execute("SELECT account_id, name FROM strategy_account"):
                    sim_names[r["account_id"]] = r["name"]
            if "port_paper_account" in tables:
                for r in conn.execute(
                    "SELECT account_id, name, category, cash, opening_cash, current_day, start_day "
                    "FROM port_paper_account ORDER BY rowid"
                ):
                    port_rows.append(dict(r))
    return sim_names, port_rows


def _selection(account: str):
    real, simulated = advanced.list_accounts()
    sim_names, port_rows = _sim_and_port_catalog()
    labels: dict[str, str] = {advanced.DEMO: "内置演示组合（资金守恒版）"}
    for aid, _, _, name in real:
        labels[aid] = name
    for aid, _, _, _ in simulated:
        labels[aid] = sim_names.get(aid) or "短线策略模拟盘"
    for p in port_rows:
        labels[p["account_id"]] = f"{p['name']}（{p['category']}）"

    options: list[tuple[str, str]] = []
    if real:
        options.append(("", "全部自建账户"))
        options.extend((row[0], row[3]) for row in real)
    else:
        options.append((advanced.DEMO, "内置演示组合（资金守恒版）"))
    for p in port_rows:
        options.append((p["account_id"], f"{p['name']}（{p['category']}）"))
    for row in simulated:
        options.append((row[0], f"{labels[row[0]]}（短线模拟）"))

    option_groups: list[tuple[str, list[tuple[str, str]]]] = []
    if real:
        real_opts = [("", "全部自建实盘账户（合并）")] + [(row[0], row[3]) for row in real]
        option_groups.append(("实盘账户", real_opts))
    else:
        option_groups.append(("演示账户", [(advanced.DEMO, "内置演示组合（资金守恒版）")]))

    _port_cat_order = [
        ("主力旗舰（不借钱）", {"主力旗舰（不借钱）", "当前预填"}),
        ("两融与期指增压", {"两融与期指增压"}),
        ("全天候多引擎（+商品多空）", {"全天候多引擎（+商品多空）"}),
        ("自研世界模型演进", {"自研世界模型演进", "自研世界模型前向"}),
        ("进攻门控与海外对照", {"进攻门控与海外对照"}),
    ]
    _flag_rank = {"PORT:fund_bg_pub12_iv20": 0, "PORT:fund_bg_dual_core_1x": 1, "PORT:fund_bg_jepa_pa_v5": 2}
    _seen_port: set[str] = set()
    for grp_name, cat_set in _port_cat_order:
        grp_rows = [p for p in port_rows if p["category"] in cat_set and p["account_id"] not in _seen_port]
        if grp_name == "主力旗舰（不借钱）":
            grp_rows.sort(key=lambda x: (_flag_rank.get(x["account_id"], 99), x["account_id"]))
        if grp_rows:
            option_groups.append((grp_name, [(p["account_id"], p["name"]) for p in grp_rows]))
            _seen_port.update(p["account_id"] for p in grp_rows)
    _rest_ports = [p for p in port_rows if p["account_id"] not in _seen_port]
    if _rest_ports:
        option_groups.append(("经典底盘与历史研究模拟盘", [(p["account_id"], f"{p['name']}（{p['category']}）") for p in _rest_ports]))
    if simulated:
        option_groups.append(("旧版短线模拟盘（已归档停用）", [(row[0], f"{labels[row[0]]}（已归档）") for row in simulated]))

    valid_ids = [row[0] for row in real] + [p["account_id"] for p in port_rows] + [row[0] for row in simulated]
    if not real:
        valid_ids.append(advanced.DEMO)
    if account == "ALL_REAL":
        account = ""
    selected = account if account in valid_ids else ("" if real else advanced.DEMO)
    return real, simulated, port_rows, options, option_groups, selected, (selected,) if selected else tuple(row[0] for row in real), labels


def _industry_concentration(holdings: list[dict], equity: Decimal | None, value: Decimal | None) -> tuple[list[dict], float | None]:
    if not holdings:
        return [], None
    sw_map = _sw_industry_map()
    buckets: dict[str, dict] = {}
    for h in holdings:
        sec = h.get("security") or {}
        if h.get("fractional") or h.get("sleeve") in {"GOLD", "US_EQ", "BOND", "CB", "CASH", "OTHER"}:
            ind = advanced.SLEEVE_LABELS.get(h["sleeve"], str(h.get("sleeve") or "其他"))
        elif sec.get("instrument_type") == "ETF":
            ind = "ETF / 指数工具"
        else:
            ind = sw_map.get(h["code"]) or h.get("group") or "未分类行业"
        h["industry"] = ind
        b = buckets.setdefault(ind, {"industry": ind, "count": 0, "value": ZERO})
        b["count"] += 1
        if h.get("value") is not None:
            b["value"] += h["value"]
    rows = []
    hhi = 0.0
    for ind, b in buckets.items():
        w = float(b["value"] / value) if value and value > 0 else None
        nw = float(b["value"] / equity) if equity and equity > 0 else None
        if w is not None:
            hhi += w * w
        rows.append({"industry": ind, "count": b["count"], "value": b["value"], "weight": w, "nav_weight": nw})
    rows.sort(key=lambda r: (-(float(r["value"])), r["industry"]))
    return rows, (hhi if value and value > 0 else None)


def _demo_model(end: date) -> dict:
    """资金守恒的内置演示组合：20 万起始本金买 1,000 股招行 + 1,000 股中移动，现金结余为正、权重和 100%。"""
    rules = advanced._rules()
    market_start = end - timedelta(days=380)
    securities = kit.securities().set_index("security_id").to_dict("index")
    ids = {sid for sid, item in securities.items() if item["code"] in ("600036", "600941") and item["exchange"] == "SSE"}
    start = market_start - timedelta(days=30)
    raw, adjusted, actions, index, action_coverage = advanced._market(ids, start, end)

    sorted_ids = sorted(ids)
    states = []
    if len(sorted_ids) == 2:
        common = sorted(set(raw[sorted_ids[0]].index) & set(raw[sorted_ids[1]].index))
        open_day = common[0] if common else end
        state = AccountState(Account(advanced.DEMO, "PAPER", opening_cash=DEMO_OPENING_CASH, opening_as_of=open_day), rules=rules)
        if len(common) >= 3:
            for i, sid in enumerate(sorted_ids):
                day = common[i + 1]
                fill = Fill(f"演示{i}", None, sid, "SSE", "MAIN", "STOCK", "BUY", 1000,
                            Decimal(str(raw[sid].loc[day])), day,
                            datetime.combine(day, datetime.min.time(), kit.BJ), "PAPER")
                apply_fill(state, fill, [], calendar)
                for action in actions[sid]:
                    if action["action_type"] == advanced.CASH_ACTION and action["ex_date"] > day and action["cash_per_share"]:
                        apply_cash_dividend(state, sid, action["cash_per_share"], action["ex_date"],
                                            action["pay_date"] or action["ex_date"])
        states = [state.advance_to(end)]

    sessions = advanced._sessions(start, end)
    prices = advanced._prices(raw, sessions)
    accounts, holdings = [], []
    cash = receivable = ZERO
    for state in states:
        holdings = advanced._account_holdings(state, securities, raw, prices, end)
        receivable = sum((item.amount for item in state.receivables if not item.settled and item.ex_date <= end), ZERO)
        value, equity = advanced._exposure(holdings, state.cash, receivable)
        cash = state.cash
        accounts.append(dict(identity="内置演示组合", cash=cash, receivable=receivable,
                             value=value, equity=equity, holdings=holdings))
    holdings = sorted(holdings, key=lambda row: (row["value"] is None, -(row["value"] or ZERO), row["code"]))
    value, equity = advanced._exposure(holdings, cash, receivable)
    dividend_rows, unknown, unbooked, remaining_net = advanced.dividends(states, actions, securities, end)
    unknown |= {h["code"] for h in holdings if not action_coverage or not actions[h["sid"]]}
    for h in holdings:
        h["weight"] = h["value"] / value if value else None
        h["nav_weight"] = h["value"] / equity if h["value"] is not None and equity is not None and equity > 0 else None
        h["original_basis"] = h["cost"] / h["qty"] if h["cost"] is not None else None
        h["net_basis"] = ((h["cost"] - remaining_net[h["sid"]]) / h["qty"]
                          if h["cost"] is not None and h["code"] not in unknown else None)
    weights = [h["weight"] for h in holdings] if value else []
    risk_start = end - timedelta(days=365)
    recent = [d for d in sessions if d >= risk_start]
    prefix = [d for d in sessions if d < risk_start][-1:]
    rate = treasury_yield(end)["value"] if holdings else None
    risk_data = advanced.risk(holdings, adjusted, index, prefix + recent, equity if value is not None else None,
                              float(rate) if rate is not None else None)
    performance = advanced.returns(states, prices, index, sessions, end, unbooked) if states else dict(
        twr=None, twr_annual=None, xirr=None, max_drawdown=None, curve=[], reason="本地行情没有可用的演示标的")
    industries, ind_hhi = _industry_concentration(holdings, equity, value)
    return dict(
        accounts=accounts, holdings=holdings, industries=industries, industry_hhi=ind_hhi,
        cash=cash, receivable=receivable, value=value, equity=equity,
        end=end, risk_start=risk_start, hhi=sum(w * w for w in weights) if weights else None,
        top5=sum(weights[:5]) if weights else None, risk=risk_data, rate=rate, performance=performance,
        attribution=advanced.attribution(holdings, adjusted, index, recent), dividend_rows=dividend_rows,
        dividend_unknown=sorted(unknown), unbooked=sorted(unbooked), rules=rules,
        pending_preview=False, pending_count=0,
    )


def _port_paper_model(account_id: str, end: date) -> dict:
    """为 18 套 PORT:* 组合模拟盘构建完整组合分析模型（持仓、行业集中度、个股权重、回撤与风险归因）。

    若组合刚初始化、当前已持仓为 0 但已有次日开盘待执行建仓委托，则保留真实账面净值与现金，
    同时基于待执行委托 + 最新收盘价透视拟建仓个股权重、行业集中度与风险暴露。
    """
    rules = advanced._rules()
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        conn.row_factory = sqlite3.Row
        acct = conn.execute("SELECT * FROM port_paper_account WHERE account_id=?", (account_id,)).fetchone()
        if not acct:
            raise KeyError(f"未找到组合模拟盘 {account_id}")
        positions = [dict(r) for r in conn.execute(
            "SELECT * FROM port_paper_position WHERE account_id=? AND qty>0 ORDER BY market_value DESC, code",
            (account_id,))]
        portfolio_paper.restore_position_costs(conn, account_id, positions)
        pending_orders = [dict(r) for r in conn.execute(
            "SELECT * FROM port_paper_order WHERE account_id=? AND status='PENDING' ORDER BY code",
            (account_id,))]
        nav_rows = portfolio_paper._performance(conn, account_id).get(account_id, [])

    securities_df = kit.securities()
    listed = securities_df[securities_df["instrument_type"].isin(["STOCK", "ETF"])]
    by_code = listed.set_index("code").to_dict("index")

    pending_preview = not positions and bool(pending_orders)
    source_rows = positions if positions else [
        {"code": o["code"], "name": o["name"], "qty": int(o["qty"]), "avg_cost": None}
        for o in pending_orders if o["side"] == "BUY"
    ]
    ids = {by_code[r["code"]]["security_id"] for r in source_rows if r["code"] in by_code}
    market_start = end - timedelta(days=380)
    start_day = date.fromisoformat(acct["start_day"])
    start = min(market_start, start_day) - timedelta(days=30)

    raw, adjusted, _, index, _ = advanced._market(ids, start, end)
    sessions = advanced._sessions(start, end)
    prices = advanced._prices(raw, sessions)

    holdings = []
    for r in source_rows:
        code = str(r["code"])
        sec = by_code.get(code)
        if not sec:
            continue
        sid = sec["security_id"]
        qty = int(r["qty"])
        recent = prices[sid].iloc[-1] if sid in prices and len(prices[sid]) else np.nan
        price = None if pd.isna(recent) else Decimal(str(recent))
        type_ = sec["instrument_type"]
        board = sec["board"]
        board_label = {"MAIN": "主板", "STAR": "科创板", "CHINEXT": "创业板", "BSE": "北交所"}.get(board, board)
        group = f"股票 · {board_label}" if type_ == "STOCK" else "ETF"
        val = None if price is None else qty * price
        avg_cost = Decimal(str(r["avg_cost"])) if r.get("avg_cost") is not None else price
        holdings.append(dict(
            sid=sid, code=code, name=sec["name"], group=group, security=sec,
            qty=qty, raw=raw.get(sid, pd.Series(dtype=float)), price=price,
            price_date=raw[sid].index[-1] if sid in raw and not raw[sid].empty else None,
            sellable=qty, value=val,
            cost=(avg_cost * qty) if avg_cost is not None else None,
            sellable_unknown=0,
        ))
    holdings.sort(key=lambda row: (row["value"] is None, -(row["value"] or ZERO), row["code"]))

    opening = Decimal(str(acct["opening_cash"]))
    last_nav = nav_rows[-1] if nav_rows else None
    actual_cash = Decimal(str(last_nav["cash"])) if last_nav else Decimal(str(acct["cash"]))
    actual_mv = Decimal(str(last_nav["market_value"])) if last_nav else ZERO
    actual_equity = Decimal(str(last_nav["nav"])) if last_nav else actual_cash
    actual_receivable = Decimal(str(last_nav["receivable_cash"])) if last_nav else ZERO

    preview_mv = sum((h["value"] for h in holdings if h["value"] is not None), ZERO)
    if pending_preview:
        basis_equity = actual_equity if actual_equity > 0 else opening
        basis_value = preview_mv
        reason_note = f"当前账面持仓尚未撮合（共有 {len(pending_orders)} 笔待执行建仓委托），下表按待执行委托与最新收盘价透视拟建仓权重、行业集中度与风险归因"
    else:
        basis_equity = actual_equity
        basis_value = sum((h["value"] for h in holdings if h["value"] is not None), ZERO) if holdings else ZERO
        reason_note = None

    for h in holdings:
        h["weight"] = h["value"] / basis_value if basis_value and h["value"] is not None else None
        h["nav_weight"] = h["value"] / basis_equity if basis_equity and h["value"] is not None else None
        h["original_basis"] = h["cost"] / h["qty"] if h["cost"] is not None else None
        h["net_basis"] = h["original_basis"]

    weights = [h["weight"] for h in holdings if h["weight"] is not None]
    risk_start = end - timedelta(days=365)
    recent = [d for d in sessions if d >= risk_start]
    prefix = [d for d in sessions if d < risk_start][-1:]
    rate = treasury_yield(end)["value"] if holdings else None
    risk_data = advanced.risk(holdings, adjusted, index, prefix + recent,
                              basis_equity if basis_value > 0 else None,
                              float(rate) if rate is not None else None)
    industries, ind_hhi = _industry_concentration(holdings, basis_equity, basis_value if basis_value > 0 else None)

    # 净值与回撤曲线
    curve = []
    peak = 1.0
    max_dd = 0.0
    observed, benchmark_start = portfolio_paper.observation_series(nav_rows)
    for point in observed:
        u = point["normalized_nav"]
        peak = max(peak, u)
        max_dd = max(max_dd, 1.0 - u / peak)
        curve.append([point["date"], u, point["benchmark_normalized"]])

    twr = curve[-1][1] - 1 if len(curve) >= 2 else None
    elapsed = (date.fromisoformat(curve[-1][0]) - date.fromisoformat(curve[0][0])).days if curve else 0
    twr_annual = (1 + twr) ** (365 / elapsed) - 1 if elapsed >= 365 else None
    performance = dict(
        twr=twr, twr_annual=twr_annual, xirr=None, max_drawdown=max_dd if elapsed else None,
        curve=curve, paper=True, benchmark_start=benchmark_start,
        replay_count=sum(row["replay"] for row in nav_rows),
        reason="观察期不足一年，不展示年化" if elapsed < 365 else None,
    )
    accounts = [dict(identity=acct["name"], cash=actual_cash, receivable=actual_receivable,
                     value=actual_mv, equity=actual_equity, holdings=holdings)]
    return dict(
        accounts=accounts, holdings=holdings, industries=industries, industry_hhi=ind_hhi,
        cash=actual_cash, receivable=actual_receivable, value=actual_mv, equity=actual_equity,
        preview_value=preview_mv, pending_preview=pending_preview, pending_count=len(pending_orders),
        pending_note=reason_note,
        end=end, risk_start=risk_start,
        hhi=sum(w * w for w in weights) if weights else None,
        top5=sum(weights[:5]) if weights else None,
        risk=risk_data, rate=rate, performance=performance,
        attribution=advanced.attribution(holdings, adjusted, index, recent),
        dividend_rows=[], dividend_unknown=[], unbooked=[], rules=rules,
    )


def _portfolio_model(identities, day):
    if identities == (advanced.DEMO,):
        return kit.cached(("portfolio-pro-demo-v2", day), 60, lambda: _demo_model(day))
    if len(identities) == 1 and identities[0].startswith("PORT:"):
        sig = (kit.db_sig(BUSINESS_DB), identities[0], day)
        return kit.cached_sig("portfolio-pro-port", sig, lambda: _port_paper_model(identities[0], day))

    def build():
        model = advanced.analyze(identities, day)
        industries, ind_hhi = _industry_concentration(model["holdings"], model["equity"], model["value"])
        return {**model, "industries": industries, "industry_hhi": ind_hhi,
                "pending_preview": False, "pending_count": 0}

    db = advanced.ACCOUNTS_DB
    return kit.cached_sig("portfolio-pro-model", (db, kit.db_sig(db), identities, day), build)


def _render(request, account, *, fragment=False, action=None, form=None, focus_backtest=False, target_scheme=""):
    real, simulated, port_rows, options, option_groups, selected, identities, labels = _selection(account)
    context = dict(
        real=real, simulated=simulated, port_rows=port_rows, options=options, option_groups=option_groups,
        selected=selected, selected_label=labels.get(selected, selected or "全部实盘 · 合并总账"),
        labels=labels, day=kit.today(), model=None, fragment=fragment, plan=None, saved=False,
        focus_backtest=focus_backtest,
    )
    if not fragment:
        ready = holdings_backtest.available_target_schemes()
        avail = {key: scheme for key, scheme in portfolio_schemes().items() if key in ready}
        if target_scheme == "nn4_all" and target_scheme not in avail:
            raise HTTPException(422, "三小神经历史原件缺失，暂不可比较。")
        default_scheme = (
            target_scheme if target_scheme in avail
            else (DEFAULT_SCHEME if DEFAULT_SCHEME in avail else next(iter(avail), ""))
        )
        scheme_metas = {
            key: {
                "name": str(s.get("name") or s.get("short") or key),
                "short": str(s.get("short") or key),
                "category": str(s.get("category") or ""),
                "period_label": str(s.get("period_label") or ""),
                "paper_rule": portfolio_paper.scheme_rule(key),
                "style": str(s.get("style") or ""),
                "desc": str(s.get("desc") or ""),
                "forward_expect": str(s.get("forward_expect") or ""),
                "raw_note": str(s.get("raw_note") or ""),
            }
            for key, s in avail.items()
        }
        context.update(
            schemes=avail,
            default_scheme=default_scheme,
            scheme_metas=scheme_metas,
            rebalance_modes=REBALANCE_MODES,
        )
    if fragment or action:
        model = _portfolio_model(identities, context["day"])
        demo = identities == (advanced.DEMO,)
        is_port = len(identities) == 1 and identities[0].startswith("PORT:")
        scope = None if (demo or is_port) else json.dumps(identities, ensure_ascii=False)
        defaults = advanced.load_targets(scope)
        targets = {h["sid"]: defaults.get(h["sid"], h["nav_weight"]) for h in model["holdings"]}
        cash_change = Decimal(0)
        custom = Decimal("-10")
        if action == "rebalance":
            targets = {sid: Decimal(form.get(f"target:{sid}") or "0") / 100 for sid in targets}
            cash_change = Decimal(form.get("cash_change") or "0")
            plan = advanced.rebalance(model, targets, cash_change)
            context["plan"] = plan
            if form.get("mode") == "save" and scope is not None:
                advanced.save_targets(scope, targets)
                context["saved"] = True
        if action == "stress":
            custom = Decimal(form.get("shock") or "-10")
        stress_equity = model["equity"]
        rows, missing = advanced.stress(model["holdings"], stress_equity, model["risk"]["betas"], float(custom / 100))
        context.update(model=model, targets=targets, cash_change=cash_change, custom=custom,
                       demo=demo, is_port=is_port, stresses=rows, stress_missing=missing)
    if fragment:
        return kit.fragment(request, "portfolio_pro.html", **context)
    sidebar_acct = "ALL_REAL" if (not selected and real) else (selected if selected != advanced.DEMO else None)
    sec = "holdings_backtest" if focus_backtest else "portfolio_pro"
    return kit.page(request, "portfolio_pro.html", sidebar_acct, section=sec, **context)


@router.get("/holdings-backtest", response_class=HTMLResponse)
def holdings_backtest_page(request: Request, account: str = "", target_scheme: str = ""):
    return _render(request, account, focus_backtest=True, target_scheme=target_scheme)


@router.get("/portfolio", response_class=HTMLResponse)
def portfolio(request: Request, account: str = "", detail: bool = False):
    return _render(request, account, fragment=detail)


@router.get("/portfolio/backtest", response_class=HTMLResponse)
def portfolio_backtest(
    request: Request,
    account: str = "",
    target_scheme: str = DEFAULT_SCHEME,
    years: Literal["1", "3", "5", "10", "11", "21"] = "21",
    rebal_freq: Literal["NONE", "Q", "BAND5"] = "NONE",
    mc_years: Literal["5", "10"] = "5",
    monthly_dca: FiniteFloat = Query(0, ge=0),
):
    if target_scheme not in portfolio_schemes() or target_scheme not in holdings_backtest.available_target_schemes():
        raise HTTPException(422, "所选方案没有可用的历史净值")
    real, _, _, _, _, selected, identities, _ = _selection(account)
    model = _portfolio_model(identities, kit.today())
    missing = [h["code"] for h in model["holdings"] if h["value"] is None]
    if missing:
        raise HTTPException(422, f"缺少最新估值：{'、'.join(missing)}。取得行情后可回测。")
    if model["cash"] < 0 or model["cash"] + model["value"] <= 0:
        raise HTTPException(422, "回测需要非负账本现金和正的期初本金。")
    names = {h["sid"]: h["name"] for h in model["holdings"]}
    holdings = [{**h["security"], "security_id": h["sid"], "market_value": h["value"]}
                for h in model["holdings"]]
    try:
        result = holdings_backtest.run_holdings_backtest(
            holdings, target_scheme=target_scheme, years=int(years), rebal_freq=rebal_freq,
            cash_amount=float(model["cash"]), mc_years=int(mc_years), monthly_dca=monthly_dca,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    for row in result["coverage"]:
        row["name"] = names[row["security_id"]]
    return kit.fragment(
        request, "portfolio_pro.html", fragment=True, comparison=result,
        comparison_series=COMPARISON_SERIES, scheme=portfolio_schemes()[target_scheme]["short"],
        scheme_id=target_scheme,
        rebal_label=REBALANCE_MODES[rebal_freq],
        rebalance_url=kit.page_url("/rebalance", account=selected, strategy=f"alloc:{target_scheme}")
        if real and (not selected or any(row[0] == selected for row in real)) else None,
    )


@router.post("/portfolio/rebalance", response_class=HTMLResponse)
async def rebalance(request: Request):
    form = await request.form()
    return await run_in_threadpool(_render, request, form.get("account", ""), action="rebalance", form=form)


@router.post("/portfolio/stress", response_class=HTMLResponse)
async def stress(request: Request):
    form = await request.form()
    return await run_in_threadpool(_render, request, form.get("account", ""), action="stress", form=form)
