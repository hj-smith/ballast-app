"""按净目标缺口编排每月调仓，逐期核算卖出、买入、费用和现金。"""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP
from time import perf_counter

import numpy as np
import pandas as pd

from invest.modules.data.etf_premium import is_cross_border_etf, last_closed_session
from invest.modules.portfolio.holdings_backtest import _allocation, _allocation_row_sleeve, _asset_prices, _sleeve
from invest.modules.portfolio.rebalance_diff import (
    CROSS_BORDER_PREMIUM_BLOCK, DEFAULT_STRATEGY, ETF_FEE_RATE, FRACTIONAL_TYPES, STOCK_BUY_COMMISSION_RATE,
    STOCK_SELL_TOTAL_RATE, fetch_market_snapshots, is_star_stock,
)
from invest.platform.calendar import CalendarCoverageError, add_trading_days

_ZERO = Decimal(0)
_CENT = Decimal("0.01")
_BJ = timezone(timedelta(hours=8))

# 各大类风险权重（O(1) 归一先验，用于 cvxpy 凸轨迹优化：优先压降高波动集中风险，同时保证期末收敛）
_SLEEVE_RISK_WEIGHT = {
    "STOCK": 2.2,
    "US_EQ": 1.8,
    "GOLD": 1.4,
    "OTHER": 1.4,
    "CB": 1.2,
    "BOND": 1.0,
    "CASH": 0.8,
}


def _solve_convex_sleeve_trajectory(
    groups: list[str],
    init_values: dict[str, Decimal],
    target_weights: dict[str, Decimal],
    stages: int,
    contribution: Decimal,
    max_turnover_per_stage: float,
    incremental_only: bool,
    sleeve_sell_fee: dict[str, float],
    sleeve_buy_fee: dict[str, float],
    max_qdii_weight: float | None = 0.30,
) -> tuple[list[dict[str, float]] | None, dict]:
    """用开源 cvxpy + Clarabel（Apache-2.0）求解多期凸平滑过渡轨迹。

    最小化全周期「风险加权跟踪误差 + 真实费率成本 + 二次择时平滑冲击」，
    同时在每一期硬约束：非负权重、资金守恒、单期单边换手 <= max_turnover_per_stage、
    以及可选的每期海外 QDII（US_EQ）<= max_qdii_weight。
    """
    t0 = perf_counter()
    if stages < 2 or "CASH" not in groups:
        return None, {"mode": "linear", "reason": "single_stage_or_no_cash"}
    try:
        import cvxpy as cp
    except Exception as exc:
        return None, {"mode": "linear_fallback", "reason": f"cvxpy_unavailable: {exc}"}

    c0 = float(sum(init_values.values(), _ZERO))
    dc = float(contribution)
    if c0 + dc * stages <= 0:
        return None, {"mode": "linear", "reason": "non_positive_capital"}

    k = len(groups)
    g_idx = {g: i for i, g in enumerate(groups)}
    cash_i = g_idx["CASH"]
    non_cash = [i for i in range(k) if i != cash_i]

    w_init = np.array([float(init_values.get(g, _ZERO)) / c0 if c0 > 0 else (1.0 if g == "CASH" else 0.0) for g in groups], dtype=float)
    w_tgt = np.array([float(target_weights.get(g, _ZERO)) for g in groups], dtype=float)
    if w_tgt.sum() > 0:
        w_tgt = w_tgt / w_tgt.sum()

    risk_diag = np.array([_SLEEVE_RISK_WEIGHT.get(g, 1.2) for g in groups], dtype=float)
    c_sell = np.array([float(sleeve_sell_fee.get(g, 0.001)) for g in groups], dtype=float)
    c_buy = np.array([float(sleeve_buy_fee.get(g, 0.0005)) for g in groups], dtype=float)

    w = cp.Variable((stages, k), nonneg=True)
    u_buy = cp.Variable((stages, k), nonneg=True)
    u_sell = cp.Variable((stages, k), nonneg=True)

    constraints = []
    obj_terms = []
    e_cash = np.zeros(k)
    e_cash[cash_i] = 1.0

    # 二次择时平滑权重与期末高收敛权重平衡：既压降择时冲击，又确保终期贴近目标不留闲置现金
    stage_track_w = 1.0
    terminal_bonus = 20.0
    smooth_lambda = 0.25
    fee_lambda = 0.12

    for t in range(stages):
        c_prev = c0 + t * dc
        c_now = c0 + (t + 1) * dc
        rho = c_prev / c_now if c_now > 0 else 1.0
        gamma = dc / c_now if c_now > 0 else 0.0
        w_prev = w_init if t == 0 else w[t - 1]
        w_pre = rho * w_prev + gamma * e_cash

        # 非现金大类权重演化 + 现金精确自融资守恒
        for i in non_cash:
            constraints.append(w[t, i] == w_pre[i] + u_buy[t, i] - u_sell[t, i])
        constraints.append(
            w[t, cash_i] == w_pre[cash_i] - cp.sum(u_buy[t, non_cash]) + cp.sum(u_sell[t, non_cash])
        )
        constraints.append(u_buy[t, cash_i] == 0)
        constraints.append(u_sell[t, cash_i] == 0)

        # 单期换手率硬上限（买卖单边均 <= max_turnover_per_stage）
        constraints.append(cp.sum(u_buy[t, non_cash]) <= max_turnover_per_stage)
        constraints.append(cp.sum(u_sell[t, non_cash]) <= max_turnover_per_stage)
        if incremental_only:
            constraints.append(u_sell[t, non_cash] == 0)

        # 海外 QDII 硬上限（每一期不突破 30%；若初始超标则严格单调压降）
        if max_qdii_weight is not None and "US_EQ" in g_idx:
            ui = g_idx["US_EQ"]
            if w_init[ui] <= max_qdii_weight + 1e-6 and w_tgt[ui] <= max_qdii_weight + 1e-6:
                constraints.append(w[t, ui] <= max_qdii_weight)
            elif w_tgt[ui] <= max_qdii_weight + 1e-6:
                prev_u = w_init[ui] if t == 0 else w[t - 1, ui]
                constraints.append(w[t, ui] <= prev_u)

        # 目标：风险加权偏离 + 真实交易费用 + 二次平滑冲击
        weight_mult = terminal_bonus if t == stages - 1 else stage_track_w
        diff = w[t] - w_tgt
        obj_terms.append(weight_mult * cp.sum(cp.multiply(risk_diag, cp.square(diff))))
        obj_terms.append(fee_lambda * (c_buy @ u_buy[t] + c_sell @ u_sell[t]))
        obj_terms.append(smooth_lambda * cp.sum_squares(u_buy[t, non_cash] - u_sell[t, non_cash]))

    prob = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)
    solver_used = "CLARABEL"
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except Exception:
        solver_used = "OSQP"
        prob.solve(solver=cp.OSQP, verbose=False)

    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        return None, {"mode": "linear_fallback", "solver": solver_used, "status": str(prob.status), "elapsed_ms": elapsed_ms}

    w_sol = np.clip(np.asarray(w.value, dtype=float), 0.0, 1.0)
    w_sol = w_sol / np.maximum(w_sol.sum(axis=1, keepdims=True), 1e-12)
    traj = [{groups[i]: float(w_sol[t, i]) for i in range(k)} for t in range(stages)]
    meta = {
        "mode": "cvxpy_clarabel" if solver_used == "CLARABEL" else f"cvxpy_{solver_used.lower()}",
        "solver": solver_used,
        "status": str(prob.status),
        "elapsed_ms": elapsed_ms,
        "max_turnover_per_stage": float(max_turnover_per_stage),
        "max_qdii_weight": float(max_qdii_weight) if max_qdii_weight is not None else None,
        "stage_target_weights": [{g: round(v, 5) for g, v in row.items()} for row in traj],
    }
    return traj, meta


def _dec(value) -> Decimal:
    return Decimal(str(value))


def _money(value: Decimal, rounding=ROUND_HALF_UP) -> Decimal:
    return value.quantize(_CENT, rounding=rounding)


def _floor_step(qty: Decimal, step: Decimal) -> Decimal:
    return (qty // step) * step


def _quantity_step(asset: dict) -> Decimal:
    kind = asset["instrument_type"]
    if kind == "OTC_FUND":
        return _dec(asset.get("qty_step", "0.01"))
    if kind == "GOLD_ACCUM":
        return _dec(asset.get("qty_step", "0.0001"))
    if kind == "CB":
        return Decimal(10)
    if is_star_stock(asset["code"], kind):
        return Decimal(1)
    return Decimal(100)


def _price(holding: dict, today) -> Decimal | None:
    explicit = next((holding[key] for key in ("price", "latest_price", "close") if holding.get(key)), None)
    if explicit is not None:
        return _dec(explicit)
    qty = holding.get("qty")
    if qty and holding["market_value"]:
        return _dec(holding["market_value"]) / _dec(qty)
    raw, _, _, _ = _asset_prices(holding, today - timedelta(days=20), today, allow_gold_proxy=False)
    return _dec(raw.iloc[-1]) if not raw.empty else None


def _targets(allocation: dict) -> tuple[dict, list[dict]]:
    weights = defaultdict(Decimal)
    assets = []
    for row in allocation["rows"]:
        weight = _dec(row["weight"])
        sleeve = _allocation_row_sleeve(row)
        weights[sleeve] += weight
        if not row["is_stock_sleeve"]:
            assets.append({
                "code": row["code"], "name": row["name"], "instrument_type": "ETF",
                "sleeve": sleeve, "price": _dec(row["close"]) if row.get("close") else None, "weight": weight,
                "price_date": row.get("price_date"), "is_suspended": bool(row.get("is_suspended")),
                "pending_quote": bool(row.get("pending_quote") and not row.get("premium_blocked")),
            })
    for row in allocation["stock_picks"]:
        assets.append({
            "code": row["code"], "name": row["name"], "instrument_type": "STOCK",
            "sleeve": "STOCK", "price": _dec(row["close"]) if row.get("close") else None,
            "price_date": row.get("price_date"), "is_suspended": bool(row.get("is_suspended")),
            "pending_quote": bool(row.get("pending_quote")), "weight": _dec(row["total_weight"]),
            "reason": str(row.get("reason") or row.get("note") or ""),
        })
    foreign = [item for item in assets if item["instrument_type"] == "ETF" and is_cross_border_etf(item["code"], item)]
    if foreign:
        snaps, _ = fetch_market_snapshots([item["code"] for item in foreign])
        for item in foreign:
            snap = snaps.get(item["code"], {})
            item.update(nav_date=snap.get("nav_date"), premium=snap.get("premium"))
            item["quote_ready"] = bool(item["price"] and snap.get("current_price") and not snap.get("is_suspended")
                                       and snap.get("price_date") == allocation.get("as_of")
                                       and (snap["premium"] is None or snap["premium"] <= CROSS_BORDER_PREMIUM_BLOCK)
                                       and round(snap["close"], 4) == round(float(item["price"]), 4))
            if item["quote_ready"]:
                item["price_date"] = snap["price_date"]
    total = sum(weights.values(), _ZERO)
    if total > 1:
        weights = {key: value / total for key, value in weights.items()}
    else:
        weights["CASH"] += 1 - total
    return dict(weights), assets


def _target_mix(assets: list[dict]) -> tuple[dict, list[dict]]:
    weights = defaultdict(Decimal)
    converted = []
    for asset in assets:
        weight = _dec(asset["weight"])
        weights[asset["sleeve"]] += weight
        if weight > 0:
            converted.append({**asset, "price": _dec(asset["price"]) if asset["price"] else None, "weight": weight})
    total = sum(weights.values(), _ZERO)
    if total > 1:
        weights = {key: value / total for key, value in weights.items()}
    else:
        weights["CASH"] += 1 - total
    return dict(weights), converted


def _fee_rate(asset: dict, side: str, stage_date) -> tuple[Decimal, bool]:
    kind = asset["instrument_type"]
    short = False
    acquired = asset.get("acquired_date")
    if kind == "OTC_FUND" and side == "SELL" and acquired:
        short = 0 <= (stage_date - pd.Timestamp(acquired).date()).days < 7
    if kind == "STOCK":
        rate = STOCK_SELL_TOTAL_RATE if side == "SELL" else STOCK_BUY_COMMISSION_RATE
    elif kind == "ETF":
        rate = ETF_FEE_RATE
    elif kind == "CB":
        rate = Decimal("0.0001")
    else:
        rate = 0
    rate = _dec(asset.get(f"{side.lower()}_fee_rate", rate))
    if not 0 <= rate < 1:
        raise ValueError(f"无效费用比例：{asset['code']} {rate}")
    return max(rate, Decimal("0.015")) if short else rate, short


def _locked_qty(asset, stage_date):
    day = stage_date.isoformat()
    return sum((_dec(lot["qty"]) for lot in asset.get("lots", ())
                if not lot["sellable_from"] or lot["sellable_from"] > day), _ZERO)


def _available_qty(asset, stage_date):
    return max(_ZERO, asset["qty"] - asset.get("undated_lock", _ZERO) - _locked_qty(asset, stage_date))


def _order(asset: dict, side: str, limit: Decimal, stage_date, cash: Decimal | None = None) -> dict | None:
    price = asset["price"]
    if price is None or price <= 0 or limit < _CENT or asset.get("is_suspended"):
        return None
    rate, short = _fee_rate(asset, side, stage_date)
    affordable = cash / (1 + rate) if cash is not None else limit
    amount_limit = min(limit, affordable)
    kind = asset["instrument_type"]
    step = _quantity_step(asset)
    if side == "BUY" and kind == "OTC_FUND":
        # 申购单只下金额。净值用于估算份额，正式确认以基金净值为准。
        amount = _money(amount_limit, ROUND_DOWN)
        qty = amount / price
        order_unit = "元"
    else:
        qty_cap = amount_limit / price
        if side == "SELL":
            qty_cap = min(qty_cap, _available_qty(asset, stage_date))
        qty = _floor_step(qty_cap, step)
        if side == "SELL" and kind in FRACTIONAL_TYPES and qty_cap == asset["qty"]:
            qty = qty_cap
        amount = _money(qty * price)
        order_unit = {"STOCK": "股", "GOLD_ACCUM": "克", "CB": "张"}.get(kind, "份")

    fee = _money(amount * rate)
    if cash is not None and amount + fee > cash:
        if kind == "OTC_FUND":
            amount -= _CENT
            qty = amount / price
        else:
            qty -= step
            amount = _money(qty * price)
        fee = _money(amount * rate)
    if qty <= 0 or amount <= 0 or (is_star_stock(asset["code"], kind) and qty < 200):
        return None
    return {
        "side": side, "code": asset["code"], "name": asset.get("name", asset["code"]),
        "security_id": asset.get("security_id"), "instrument_type": kind, "sleeve": asset["sleeve"],
        "unit": order_unit, "quantity": qty, "order_quantity": amount if order_unit == "元" else qty,
        "price": price, "amount": amount, "est_fee": fee,
        "cash_flow": amount - fee if side == "SELL" else -(amount + fee),
        "short_hold_fee_warning": short,
    }


def _pack(row: dict) -> dict:
    return {key: float(value) if isinstance(value, Decimal) else value for key, value in row.items()}


def _sleeve_amounts(positions: list[dict], cash: Decimal) -> dict:
    amounts = dict.fromkeys(("STOCK", "GOLD", "US_EQ", "BOND", "CB", "CASH", "OTHER"), _ZERO)
    amounts["CASH"] = cash
    for asset in positions:
        amounts[asset["sleeve"]] += asset["value"]
    return amounts


def _instrument(asset):
    return asset["instrument_type"], asset["code"]


def _dated_instrument(asset):
    kind = asset.get("instrument_type")
    if not kind:
        asset = {**asset, "instrument_type": "UNKNOWN", "pending_quote": True, "quote_reason": "证券类型待核，保留目标金额"}
    if asset.get("price_date") is not None:
        stamp = pd.to_datetime(str(asset["price_date"]), errors="coerce")
        if pd.notna(stamp) and stamp.tzinfo is not None:
            stamp = stamp.tz_convert(_BJ)
        asset = {**asset, "price_date": stamp.date().isoformat() if pd.notna(stamp) else None}
    return asset


def _merge_stock_targets(assets):
    result, stocks = [], {}
    for item in assets:
        asset = _dated_instrument(item)
        if asset["sleeve"] != "STOCK":
            result.append(asset)
            continue
        key = _instrument(asset)
        if key not in stocks:
            stocks[key] = dict(asset)
            result.append(stocks[key])
            continue
        first = stocks[key]
        first["weight"] += asset["weight"]
        if (first["price"] != asset["price"] or first.get("price_date") != asset.get("price_date")
                or asset.get("pending_quote") or asset.get("is_suspended")):
            first["pending_quote"] = True
        if "quote_ready" in asset and not asset["quote_ready"]:
            first["quote_ready"] = False
    return result


def _stock_alignment(assets, positions, target_amount, unknown, partial):
    weights = defaultdict(Decimal)
    amounts = defaultdict(Decimal)
    names = {}
    pending = set()
    minimum = {}
    for asset in assets:
        if asset["sleeve"] != "STOCK" or asset["weight"] <= 0:
            continue
        key = _instrument(asset)
        weights[key] += asset["weight"]
        names[key] = asset.get("name") or key[1]
        if not asset["price"] or asset.get("pending_quote") or asset.get("is_suspended"):
            pending.add(key)
        elif asset["instrument_type"] in ("STOCK", "ETF"):
            minimum[key] = _money(asset["price"] * (200 if is_star_stock(asset["code"], asset["instrument_type"]) else 100))
    for position in positions:
        if position["sleeve"] != "STOCK" or not position["value"]:
            continue
        key = _instrument(position)
        if position["instrument_type"] == "UNKNOWN":
            pending.add(key)
        names.setdefault(key, position.get("name") or key[1])
        amounts[key] += position["value"]
    if not names and not unknown:
        return None
    if target_amount and not weights:
        return None
    total = sum(weights.values(), _ZERO)
    assigned = running = short = excess = _ZERO
    rows = []
    for key in sorted(set(names) | set(unknown)):
        running += weights[key]
        cumulative = _money(target_amount * running / total) if total else _ZERO
        target = cumulative - assigned
        assigned = cumulative
        value = amounts[key] if key not in unknown else None
        difference = target - value if value is not None else None
        if difference == 0:
            continue
        if difference is not None:
            short += max(_ZERO, difference)
            excess += max(_ZERO, -difference)
        reason = ""
        if difference is not None and _ZERO < difference < minimum.get(key, _ZERO):
            reason = f"差额不足一手，买入起点 {minimum[key]:,.2f} 元（未含费）"
        rows.append(_pack(dict(code=key[1], instrument_type=key[0], name=names.get(key, key[1]), reason=reason,
                               target=target, value=value, difference=difference, pending=key in pending or key in unknown)))
    rows.sort(key=lambda row: -abs(row["difference"] or 0))
    return _pack(dict(shortfall=short, excess=excess, offset=min(short, excess), partial=partial, rows=rows))


def _holding_lots(holding, first_date):
    undated = _ZERO
    if holding.get("sellable_qty") is not None and holding.get("qty"):
        undated = max(_ZERO, _dec(holding["qty"]) - _dec(holding["sellable_qty"]) - _locked_qty(holding, first_date))
    if holding["instrument_type"] != "OTC_FUND" or not holding.get("lots") or holding["market_value"] is None:
        return [dict(holding, undated_lock=undated)]
    price = _dec(holding["price"])
    position_value = _dec(holding["market_value"])
    qty_so_far, assigned = _ZERO, _ZERO
    positions = []
    for index, lot in enumerate(holding["lots"], 1):
        qty_so_far += _dec(lot["qty"])
        cumulative = position_value if index == len(holding["lots"]) else min(position_value, _money(qty_so_far * price))
        extra = min(undated, _dec(lot["qty"])) if lot["sellable_from"] and lot["sellable_from"] <= first_date.isoformat() else _ZERO
        positions.append({**holding, "qty": lot["qty"], "market_value": cumulative - assigned,
                          "acquired_date": lot["acquired_date"], "lots": [lot], "undated_lock": extra})
        undated -= extra
        assigned = cumulative
    return positions


def _stage_purchases(deltas, eligible, by_group, keep_same_sleeve, trade_cap, stage_date, liquid=None):
    budgets = {group: amount for group, amount in deltas.items() if amount > 0 and eligible[group]}
    total = sum(budgets.values(), _ZERO)
    if not total:
        return
    scale = min(total, trade_cap, liquid if liquid is not None else total) / total
    gross = _ZERO
    for group, budget in budgets.items():
        wanted = budget * scale
        existing = [pos for pos in by_group[group] if keep_same_sleeve and group == "GOLD"
                    and pos["instrument_type"] == "GOLD_ACCUM" and pos["value"] > 0
                    and pos["price"] and not pos.get("is_suspended")]
        candidates = ([max(existing, key=lambda pos: pos["value"])] if existing
                      else sorted(eligible[group], key=lambda asset: -asset["weight"]))
        field = "value" if existing else "weight"
        weight = sum((asset[field] for asset in candidates), _ZERO)
        left = wanted
        for asset in candidates:
            share = wanted * asset[field] / weight
            lot = asset["price"] * (200 if is_star_stock(asset["code"], asset["instrument_type"]) else _quantity_step(asset))
            limit = _money(min(max(share, lot), left, trade_cap - gross, asset.get("buy_limit", wanted)), ROUND_DOWN)
            order = _order(asset, "BUY", limit, stage_date, liquid)
            if order:
                left -= order["amount"]
                gross += order["amount"]
                if liquid is not None:
                    liquid += order["cash_flow"]
                yield group, asset, order, bool(existing)


def _stage_date(today, index):
    planned = (pd.Timestamp(today) + pd.DateOffset(months=index)).date()
    try:
        return add_trading_days("SSE", planned, 0), True
    except CalendarCoverageError:
        return planned, False


def build_staged_rebalance_plan(
    holdings: list[dict],
    cash: float,
    target_scheme: str = DEFAULT_STRATEGY,
    stages: int = 3,
    monthly_cash: float = 0.0,
    keep_same_sleeve: bool = True,
    max_turnover_per_stage: float = 0.25,
    incremental_only: bool = False,
    *,
    target_assets: list[dict] | None = None,
    sleeve_budgets: dict[str, float] | None = None,
    new_cash_only: bool = False,
    optimizer: str = "convex",
    max_qdii_weight: float | None = 0.30,
    reserve_ratio: float = 0.0,
) -> dict:
    """第一期从今天开始，每月一期，买单在卖出净回款到账后执行。

    换手率取买卖较大的一边除以该期入金后资产。未来各期沿用当前估值快照。
    """
    if stages < 1 or monthly_cash < 0 or not 0 <= max_turnover_per_stage <= 1:
        raise ValueError("期数须为正，每期入金须为非负，换手率上限须在 0 到 1 之间")
    today = datetime.now(_BJ).date()
    scheme = target_scheme.removeprefix("alloc:")
    opening_cash = _money(_dec(cash))
    contribution = _money(_dec(monthly_cash))
    positions, unpriced, valued_from_target = [], [], []
    unknown_stocks, unknown = set(), set()
    if target_assets is not None:
        target_sleeves, assets = _target_mix(target_assets)
        assets = _merge_stock_targets(assets)
    elif any(holding["market_value"] is None and holding.get("qty") for holding in holdings):
        known = sum((_dec(holding["market_value"]) for holding in holdings if holding["market_value"] is not None), _ZERO)
        _, preliminary = _targets(_allocation(scheme, float(opening_cash + known + contribution * stages)))
        assets = _merge_stock_targets(preliminary)
    else:
        assets = []
    quotes = {_instrument(asset): asset for asset in assets if asset["instrument_type"] in ("STOCK", "ETF", "CB")}
    first_date, _ = _stage_date(today, 0)
    for holding in (position for item in holdings for position in _holding_lots(_dated_instrument(item), first_date)):
        if holding["market_value"] is None and holding.get("qty"):
            quote = quotes.get(_instrument(holding))
            if (quote and quote.get("price") and quote["price"] > 0 and not quote.get("pending_quote")
                    and not quote.get("is_suspended") and quote.get("price_date")
                    and str(quote["price_date"]) == last_closed_session()):
                holding = {**holding, "price": quote["price"],
                           "market_value": _money(_dec(holding["qty"]) * _dec(quote["price"]))}
                valued_from_target.append(holding["code"])
        if holding["market_value"] is None:
            unpriced.append(holding["code"])
            unknown.add(_instrument(holding))
            if _sleeve(holding) == "STOCK":
                unknown_stocks.add(_instrument(holding))
            continue
        value = _money(_dec(holding["market_value"]))
        if value < 0:
            raise ValueError(f"持仓市值须为非负：{holding['code']}")
        if holding["instrument_type"] == "CASH":
            opening_cash += value
        elif value:
            price = _price(holding, today)
            qty = holding.get("qty")
            qty = _dec(qty) if qty is not None else value / price if price else _ZERO
            positions.append({**holding, "sleeve": _sleeve(holding), "value": value, "price": price, "qty": qty})
            if price is None or price <= 0:
                unpriced.append(holding["code"])
    opening_values = _sleeve_amounts(positions, opening_cash)
    opening_total = sum(opening_values.values(), _ZERO)
    if target_assets is None:
        allocation = _allocation(scheme, float(opening_total + contribution * stages))
        target_sleeves, assets = _targets(allocation)
        assets = _merge_stock_targets(assets)
    planned_capital = opening_total + contribution * stages
    ambiguous = {code for kind, code in unknown if kind == "UNKNOWN"}
    ambiguous.update(item["code"] for item in [*assets, *positions] if item["instrument_type"] == "UNKNOWN")
    for item in [*assets, *positions]:
        if item["code"] in ambiguous:
            item.update(is_suspended=True, pending_quote=True, quote_reason="证券类型待核，暂不买卖同码证券")
    if sleeve_budgets is not None and planned_capital > 0:
        target_sleeves = {sleeve: _dec(amount) / planned_capital for sleeve, amount in sleeve_budgets.items()}
    key = "sleeve" if keep_same_sleeve else "code"
    target_weights = defaultdict(Decimal)
    for asset in assets:
        target_weights[asset[key]] += asset["weight"]
    if keep_same_sleeve:
        target_weights.update(target_sleeves)
    else:
        target_weights["CASH"] = target_sleeves.get("CASH", _ZERO)

    by_group, buy_candidates = defaultdict(list), defaultdict(list)
    for pos in positions:
        by_group[pos[key]].append(pos)
    for asset in assets:
        buy_candidates[asset[key]].append(asset)
    groups = list(dict.fromkeys([*target_weights, *by_group]))
    convex_traj: list[dict[str, float]] | None = None
    optimizer_meta: dict = {"mode": "linear", "max_turnover_per_stage": float(max_turnover_per_stage)}
    if optimizer == "convex" and keep_same_sleeve and stages >= 2 and not new_cash_only:
        all_groups = list(dict.fromkeys([*groups, "CASH"]))
        sleeve_sell_fee, sleeve_buy_fee = {}, {}
        for g in all_groups:
            held = by_group.get(g, [])
            if held:
                rates = [float(_fee_rate(p, "SELL", today)[0]) for p in held]
                sleeve_sell_fee[g] = sum(rates) / len(rates)
            else:
                sleeve_sell_fee[g] = 0.001
            cands = buy_candidates.get(g, [])
            if cands:
                rates = [float(_fee_rate(a, "BUY", today)[0]) for a in cands]
                sleeve_buy_fee[g] = sum(rates) / len(rates)
            else:
                sleeve_buy_fee[g] = 0.0005
        init_g_vals = {
            g: opening_cash + sum((p["value"] for p in by_group[g]), _ZERO) if g == "CASH"
            else sum((p["value"] for p in by_group[g]), _ZERO)
            for g in all_groups
        }
        convex_traj, optimizer_meta = _solve_convex_sleeve_trajectory(
            groups=all_groups,
            init_values=init_g_vals,
            target_weights={g: target_weights.get(g, _ZERO) for g in all_groups},
            stages=stages,
            contribution=contribution,
            max_turnover_per_stage=max_turnover_per_stage,
            incremental_only=incremental_only,
            sleeve_sell_fee=sleeve_sell_fee,
            sleeve_buy_fee=sleeve_buy_fee,
            max_qdii_weight=max_qdii_weight,
        )

    cash_now, stage_rows = opening_cash, []
    for index in range(stages):
        remaining = stages - index
        stage_date, date_confirmed = _stage_date(today, index)
        cash_start = cash_now
        cash_now += contribution
        capital = cash_now + sum((p["value"] for p in positions), _ZERO)
        trade_cap = max(_ZERO, capital) * _dec(max_turnover_per_stage)
        target_capital = planned_capital if sleeve_budgets is not None else capital
        if convex_traj is not None:
            stage_tgt_w = convex_traj[index]
            deltas = {
                g: (_dec(f"{stage_tgt_w.get(g, 0.0):.8f}") * capital - sum((p["value"] for p in by_group[g]), _ZERO))
                for g in groups
            }
        else:
            deltas = {
                g: (target_weights[g] * target_capital - sum((p["value"] for p in by_group[g]), _ZERO)) / remaining
                for g in groups
            }
        if keep_same_sleeve and "CASH" in deltas:
            # 现金直接用于其他大类调仓。只有现金类基金本身超配，才赎回。
            deltas["CASH"] = min(_ZERO, deltas["CASH"])

        eligible = defaultdict(list)
        previews = []
        stock_limits = defaultdict(Decimal)
        stock_frozen = set(unknown_stocks)
        if keep_same_sleeve:
            stock_assets = buy_candidates.get("STOCK", [])
            stock_total = sum((asset["weight"] for asset in stock_assets), _ZERO)
            for asset in stock_assets:
                if asset["weight"] > 0:
                    stock_limits[_instrument(asset)] += target_weights["STOCK"] * target_capital * asset["weight"] / stock_total
                if asset.get("is_suspended") or asset.get("pending_quote") or not asset["price"]:
                    stock_frozen.add(_instrument(asset))
        stock_values = defaultdict(Decimal)
        for position in by_group.get("STOCK", []):
            stock_values[_instrument(position)] += position["value"]
        for group, candidates in buy_candidates.items():
            current = sum((pos["value"] for pos in by_group[group]), _ZERO)
            if deltas.get(group, _ZERO) <= 0 and target_weights[group] * target_capital <= current:
                continue
            total = sum((asset["weight"] for asset in candidates), _ZERO)
            excluded = _ZERO
            gaps = {}
            held_by_code = defaultdict(Decimal)
            for position in by_group[group]:
                held_by_code[_instrument(position)] += position["value"]
            for asset in candidates:
                target = target_weights[group] * target_capital * asset["weight"] / total
                gap = max(_ZERO, target - held_by_code[_instrument(asset)])
                gaps[_instrument(asset)] = gap
                cross = asset["instrument_type"] == "ETF" and is_cross_border_etf(asset["code"], asset)
                if asset["code"] in ambiguous:
                    reason = asset["quote_reason"]
                elif _instrument(asset) in unknown:
                    reason = "已有持仓市值待核，暂不追加同一证券"
                elif asset.get("pending_quote"):
                    reason = asset.get("quote_reason") or "报价待核，保留目标金额"
                elif not asset["price"] or asset.get("is_suspended"):
                    reason = "停牌或缺价"
                elif cross and not asset.get("quote_ready"):
                    reason = "缺有效市价或同日溢价超过 5%"
                    if asset.get("price_date") and not asset.get("is_suspended") and asset["price"] > 0:
                        quantity = _floor_step(gap / asset["price"], _dec(100))
                        reason += f"。全部目标差额 {gap:,.2f} 元，按参考价 {asset['price']:.3f} 元折合 {quantity:,.0f} 份，未扣费"
                else:
                    eligible[group].append(asset)
                    continue
                if gap >= _CENT:
                    excluded += gap
                    previews.append({"code": asset["code"], "name": asset.get("name", asset["code"]), "reason": reason})
            if (group == "STOCK" or len(eligible[group]) < len(candidates)) and deltas.get(group, _ZERO) > 0:
                eligible[group] = [dict(asset, weight=gaps[_instrument(asset)], buy_limit=gaps[_instrument(asset)])
                                   for asset in eligible[group] if gaps[_instrument(asset)] >= _CENT]
                ready = sum((asset["buy_limit"] for asset in eligible[group]), _ZERO)
                deltas[group] = min(ready, deltas[group] * ready / (ready + excluded)) if ready else _ZERO

        sell_budgets = {g: -delta for g, delta in deltas.items() if delta < 0}
        cash_target = target_sleeves.get("CASH", _ZERO) * target_capital
        if keep_same_sleeve:
            cash_target -= sum((p["value"] for p in by_group["CASH"]), _ZERO)
        reserved = _money(_dec(reserve_ratio) * target_capital)
        cash_target = max(cash_target, reserved)
        required_cash = None
        if previews:
            tentative = _stage_purchases(deltas, eligible, by_group, keep_same_sleeve, trade_cap, stage_date)
            required_cash = max(_ZERO, cash_target) + sum((-order["cash_flow"] for _, _, order, _ in tentative), _ZERO)
            sell_budgets = dict(sorted(sell_budgets.items(), key=lambda item: target_weights[item[0]] > 0))
        sell_total = sum(sell_budgets.values(), _ZERO)
        sell_scale = min(Decimal(1), trade_cap / sell_total) if sell_total and not previews else Decimal(1)
        sells, buys = [], []
        sell_left = trade_cap
        if not incremental_only:
            for group, sell_budget in sell_budgets.items():
                budget = sell_budget * sell_scale
                # 先动可替代的场内持仓，最后动同类场外基金或积存金。
                ranked = sorted(by_group[group], key=lambda p: (
                    group == "STOCK" and _instrument(p) in stock_limits,
                    p["instrument_type"] in FRACTIONAL_TYPES,
                    str(p.get("acquired_date") or ""),
                    -p["value"],
                ))
                for asset in ranked:
                    limit = _money(min(budget, asset["value"], sell_left), ROUND_DOWN)
                    if group == "STOCK":
                        instrument = _instrument(asset)
                        if instrument in stock_frozen:
                            continue
                        surplus = stock_values[instrument] - stock_limits[instrument]
                        if surplus < _CENT:
                            continue
                        limit = min(limit, _money(surplus, ROUND_DOWN))
                    if required_cash is not None and target_weights[group] > 0 and asset["price"]:
                        if cash_now >= required_cash:
                            break
                        rate, _ = _fee_rate(asset, "SELL", stage_date)
                        lot = asset["price"] * _quantity_step(asset)
                        lots = ((required_cash - cash_now) / (1 - rate) / lot).to_integral_value(rounding=ROUND_CEILING)
                        limit = min(limit, _money(lots * lot, ROUND_CEILING))
                    order = _order(asset, "SELL", limit, stage_date)
                    if order:
                        budget -= order["amount"]
                        sell_left -= order["amount"]
                        asset["qty"] -= order["quantity"]
                        asset["value"] -= order["amount"]
                        if group == "STOCK":
                            stock_values[instrument] -= order["amount"]
                        cash_now += order["cash_flow"]
                        sells.append(order)

        # 先留足目标现金权重，再按各组的正缺口分配可用现金。
        liquid = max(_ZERO, cash_now - max(_ZERO, _money(cash_target, ROUND_DOWN)))
        if incremental_only and new_cash_only:
            liquid = min(liquid, max(_ZERO, cash_now - max(_ZERO, opening_cash)))
        for group, asset, order, existing in _stage_purchases(
            deltas, eligible, by_group, keep_same_sleeve, trade_cap, stage_date, liquid
        ):
            if asset["instrument_type"] == "ETF" and is_cross_border_etf(asset["code"], asset):
                premium = asset.get("premium")
                spread = "当日溢价未知，无法判断是否超过 5%" if premium is None else f"同日溢价 {premium:+.2%}"
                order["reason"] = (f"按 {asset.get('price_date') or '当前'} 市价估算，净值日 {asset.get('nav_date') or '暂无'}，"
                                   f"{spread}" + ("。未来各期沿用本次价格测算" if index > 0 else ""))
            else:
                raw_r = str(asset.get("reason") or asset.get("quote_reason") or "")
                if "仅港股模拟盘换H" in raw_r or "AH折价换H" in raw_r:
                    idx_tag = raw_r.find("【仅港股模拟盘换H】")
                    if idx_tag < 0:
                        idx_tag = raw_r.find("【AH折价换H】")
                    tail = raw_r[idx_tag:] if idx_tag >= 0 else raw_r
                    end_dot = tail.find("。")
                    order["reason"] = tail[: end_dot + 1] if end_dot >= 0 else tail
            if asset["instrument_type"] == "OTC_FUND":
                matched = {**asset, "value": _ZERO, "qty": _ZERO, "acquired_date": stage_date, "lots": []}
                positions.append(matched)
                by_group[group].append(matched)
            elif existing:
                matched = asset
            else:
                matched = next((pos for pos in by_group[group] if _instrument(pos) == _instrument(asset)), None)
                if matched is None:
                    matched = {**asset, "value": _ZERO, "qty": _ZERO}
                    positions.append(matched)
                    by_group[group].append(matched)
            matched["value"] += order["amount"]
            matched["qty"] += order["quantity"]
            cash_now += order["cash_flow"]
            buys.append(order)

        ending = _sleeve_amounts(positions, cash_now)
        end_total = sum(ending.values(), _ZERO)
        cash_goal = _money(target_sleeves.get("CASH", _ZERO) * end_total)
        gaps = {group: max(_ZERO, end_total * target_sleeves.get(group, _ZERO) - amount)
                for group, amount in ending.items() if group != "CASH"}
        shortfall = _money(sum(gaps.values(), _ZERO))
        rounded = {group: _money(value, ROUND_DOWN) for group, value in gaps.items()}
        pennies = int((shortfall - sum(rounded.values(), _ZERO)) / _CENT)
        for group in sorted(gaps, key=lambda key: gaps[key] - rounded[key], reverse=True)[:pennies]:
            rounded[group] += _CENT
        sell_gross = sum((o["amount"] for o in sells), _ZERO)
        buy_gross = sum((o["amount"] for o in buys), _ZERO)
        stage_rows.append({
            "stage": index + 1, "date": stage_date.isoformat(),
            "date_confirmed": date_confirmed,
            "cash_start": float(cash_start), "cash_added": float(contribution), "cash_end": float(cash_now),
            "cash_target": float(cash_goal), "cash_equivalents": float(ending["CASH"] - cash_now),
            "reserve_amount": float(reserved), "reserve_shortfall": float(max(_ZERO, reserved - cash_now)),
            "noncash_gap": float(shortfall),
            "stock_alignment": _stock_alignment(assets, positions, end_total * target_sleeves.get("STOCK", _ZERO),
                                                unknown_stocks, bool(unknown)),
            "valued_from_target": list(dict.fromkeys(valued_from_target)),
            "sleeve_gaps": {group: float(gap) for group, gap in rounded.items() if gap > 0},
            "max_turnover_per_stage": float(max_turnover_per_stage),
            "sell_proceeds": float(sum((o["cash_flow"] for o in sells), _ZERO)),
            "buy_spend": float(-sum((o["cash_flow"] for o in buys), _ZERO)),
            "sells": [_pack(o) for o in sells], "buys": [_pack(o) for o in buys],
            "quote_previews": previews,
            "end_sleeve_weights": {g: float(v / end_total) if end_total else 0.0 for g, v in ending.items()},
            "est_fee": float(sum((o["est_fee"] for o in sells + buys), _ZERO)),
            "turnover": float(max(sell_gross, buy_gross) / capital) if capital else 0.0,
        })

    final = _sleeve_amounts(positions, cash_now)
    summary = {
        sleeve: {
            "current_amount": float(value), "current_weight": float(value / opening_total) if opening_total else 0.0,
            "target_weight": float(target_sleeves.get(sleeve, _ZERO)), "end_amount": float(final[sleeve]),
            "end_weight": stage_rows[-1]["end_sleeve_weights"][sleeve],
        }
        for sleeve, value in opening_values.items()
    }
    return {"target_scheme": target_scheme if ":" in target_scheme else f"alloc:{scheme}", "as_of": today.isoformat(),
            "keep_same_sleeve": keep_same_sleeve, "incremental_only": incremental_only,
            "optimizer": optimizer_meta,
            "unpriced": unpriced, "sleeve_summary": summary, "stages": stage_rows}


def export_staged_csv(plan: dict) -> str:
    """返回带 UTF-8 BOM 的 CSV 文本，可直接以 UTF-8 保存供 Excel 打开。"""
    output = io.StringIO()
    output.write("\ufeff")
    stage_fields = ("stage", "date", "cash_start", "cash_added", "cash_end", "turnover", "date_confirmed",
                    "cash_target", "cash_equivalents", "noncash_gap", "max_turnover_per_stage",
                    "buy_spend", "sell_proceeds", "stock_list")
    account_fields = ("account",) if any("account" in stage for stage in plan["stages"]) else ()
    order_fields = ("side", "code", "name", "security_id", "instrument_type", "sleeve",
                    "unit", "quantity", "order_quantity", "price", "amount", "est_fee", "cash_flow", "short_hold_fee_warning",
                    "reason")
    alignment_fields = ("stock_shortfall", "stock_excess", "stock_offset", "stock_partial", "stock_comparison",
                        "valued_from_target")
    writer = csv.DictWriter(output, fieldnames=stage_fields + account_fields + ("stage_fee",) + order_fields + alignment_fields)
    writer.writeheader()
    for stage in plan["stages"]:
        summary = {key: stage.get(key) for key in stage_fields + account_fields}
        summary["stage_fee"] = stage["est_fee"]
        summary["valued_from_target"] = "、".join(stage.get("valued_from_target", []))
        alignment = stage.get("stock_alignment")
        if alignment:
            details = []
            for row in alignment["rows"]:
                gap = f"{row['difference']:+.2f}" if row["difference"] is not None else "市值未知"
                status = " 待核" if row["pending"] else ""
                reason = f" {row['reason']}" if row.get("reason") else ""
                details.append(f"{row['instrument_type']} {row['code']} 目标{row['target']:.2f} 差{gap}{status}{reason}")
            summary.update(stock_shortfall=alignment["shortfall"], stock_excess=alignment["excess"],
                           stock_offset=alignment["offset"], stock_partial=alignment["partial"],
                           stock_comparison=" | ".join(details))
        orders = stage["sells"] + stage["buys"]
        if not orders and not stage.get("quote_previews"):
            writer.writerow(summary)
        for order in orders:
            writer.writerow({**summary, **order})
        for preview in stage.get("quote_previews", []):
            writer.writerow({**summary, "side": "待核价", **preview})
    return output.getvalue()

