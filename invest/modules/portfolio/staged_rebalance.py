"""按净目标缺口编排每月调仓，逐期核算卖出、买入、费用和现金。"""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

import pandas as pd

from invest.modules.portfolio.holdings_backtest import _allocation, _allocation_row_sleeve, _asset_prices, _sleeve
from invest.modules.portfolio.rebalance_diff import (
    ETF_FEE_RATE, FRACTIONAL_TYPES, STOCK_BUY_COMMISSION_RATE, STOCK_SELL_TOTAL_RATE, is_star_stock,
)

_ZERO = Decimal(0)
_CENT = Decimal("0.01")
_BJ = timezone(timedelta(hours=8))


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
                "sleeve": sleeve, "price": _dec(row["close"]), "weight": weight,
            })
    for row in allocation["stock_picks"]:
        assets.append({
            "code": row["code"], "name": row["name"], "instrument_type": "STOCK",
            "sleeve": "STOCK", "price": _dec(row["close"]), "weight": _dec(row["total_weight"]),
        })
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
        if asset["price"] and not asset.get("is_suspended") and weight > 0:
            converted.append({**asset, "price": _dec(asset["price"]), "weight": weight})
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
    else:
        rate = 0
    rate = _dec(asset.get(f"{side.lower()}_fee_rate", rate))
    if not 0 <= rate < 1:
        raise ValueError(f"无效费用比例：{asset['code']} {rate}")
    return max(rate, Decimal("0.015")) if short else rate, short


def _available_qty(asset, stage_date):
    day = stage_date.isoformat()
    locked = sum((_dec(lot["qty"]) for lot in asset.get("lots", ())
                  if not lot["sellable_from"] or lot["sellable_from"] > day), _ZERO)
    return max(_ZERO, asset["qty"] - locked)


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
        order_unit = {"STOCK": "股", "GOLD_ACCUM": "克"}.get(kind, "份")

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


def _holding_lots(holding):
    if holding["instrument_type"] != "OTC_FUND" or not holding.get("lots") or holding["market_value"] is None:
        return [holding]
    price = _dec(holding["price"])
    position_value = _dec(holding["market_value"])
    qty_so_far, assigned = _ZERO, _ZERO
    positions = []
    for index, lot in enumerate(holding["lots"], 1):
        qty_so_far += _dec(lot["qty"])
        cumulative = position_value if index == len(holding["lots"]) else min(position_value, _money(qty_so_far * price))
        positions.append({**holding, "qty": lot["qty"], "market_value": cumulative - assigned,
                          "acquired_date": lot["acquired_date"], "lots": [lot]})
        assigned = cumulative
    return positions


def build_staged_rebalance_plan(
    holdings: list[dict],
    cash: float,
    target_scheme: str = "alloc:core_band_rebal",
    stages: int = 3,
    monthly_cash: float = 0.0,
    keep_same_sleeve: bool = True,
    max_turnover_per_stage: float = 0.25,
    incremental_only: bool = False,
    *,
    target_assets: list[dict] | None = None,
    sleeve_budgets: dict[str, float] | None = None,
    new_cash_only: bool = False,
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
    positions, unpriced = [], []
    for holding in (position for h in holdings for position in _holding_lots(h)):
        if holding["market_value"] is None:
            unpriced.append(holding["code"])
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
    else:
        target_sleeves, assets = _target_mix(target_assets)
    planned_capital = opening_total + contribution * stages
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
    cash_now, stage_rows = opening_cash, []
    for index in range(stages):
        remaining = stages - index
        stage_date = (pd.Timestamp(today) + pd.DateOffset(months=index)).date()
        cash_start = cash_now
        cash_now += contribution
        capital = cash_now + sum((p["value"] for p in positions), _ZERO)
        trade_cap = max(_ZERO, capital) * _dec(max_turnover_per_stage)
        target_capital = planned_capital if sleeve_budgets is not None else capital
        deltas = {
            g: (target_weights[g] * target_capital - sum((p["value"] for p in by_group[g]), _ZERO)) / remaining
            for g in groups
        }
        if keep_same_sleeve and "CASH" in deltas:
            # 现金直接用于其他大类调仓。只有现金类基金本身超配，才赎回。
            deltas["CASH"] = min(_ZERO, deltas["CASH"])

        sell_budgets = {g: -delta for g, delta in deltas.items() if delta < 0}
        sell_scale = min(Decimal(1), trade_cap / sum(sell_budgets.values())) if sell_budgets else _ZERO
        sells, buys = [], []
        if not incremental_only:
            for group, sell_budget in sell_budgets.items():
                budget = sell_budget * sell_scale
                # 先动可替代的场内持仓，最后动同类场外基金或积存金。
                ranked = sorted(by_group[group], key=lambda p: (
                    p["instrument_type"] in FRACTIONAL_TYPES,
                    str(p.get("acquired_date") or ""),
                    -p["value"],
                ))
                for asset in ranked:
                    limit = _money(min(budget, asset["value"]), ROUND_DOWN)
                    order = _order(asset, "SELL", limit, stage_date)
                    if order:
                        budget -= order["amount"]
                        asset["qty"] -= order["quantity"]
                        asset["value"] -= order["amount"]
                        cash_now += order["cash_flow"]
                        sells.append(order)

        # 先留足目标现金权重，再按各组的正缺口分配可用现金。
        cash_target = target_sleeves.get("CASH", _ZERO) * target_capital
        if keep_same_sleeve:
            cash_target -= sum((p["value"] for p in by_group["CASH"]), _ZERO)
        liquid = max(_ZERO, cash_now - max(_ZERO, _money(cash_target, ROUND_DOWN)))
        if incremental_only and new_cash_only:
            liquid = min(liquid, max(_ZERO, cash_now - max(_ZERO, opening_cash)))
        cash_for_orders = liquid
        buy_budgets = {
            g: delta for g, delta in deltas.items() if delta > 0 and (g != "CASH" or buy_candidates[g])
        }
        buy_scale = min(Decimal(1), trade_cap / sum(buy_budgets.values()),
                        liquid / sum(buy_budgets.values())) if buy_budgets else _ZERO
        buy_gross = _ZERO
        for group, buy_budget in buy_budgets.items():
            wanted = buy_budget * buy_scale
            existing = [
                p for p in by_group[group]
                if p["value"] > 0 and p["price"] and not p.get("is_suspended")
                and p["instrument_type"] in FRACTIONAL_TYPES
            ]
            if keep_same_sleeve and existing:
                candidates = [max(existing, key=lambda p: p["value"])]
                total_weight = candidates[0]["value"]
            else:
                # 权重大的先买；按份额分到的钱不够一手时，至少买一手，没花掉的钱顺给下一只。
                # 否则几十只个股各分几百元、谁都买不起一手，几期下来现金一直闲着、大类永远补不上。
                candidates = sorted(buy_candidates[group], key=lambda a: -a["weight"])
                total_weight = sum((a["weight"] for a in candidates), _ZERO)
            group_left = wanted
            for asset in candidates:
                splittable = asset["value"] if keep_same_sleeve and existing else asset["weight"]
                share = wanted * splittable / total_weight
                lot = (asset["price"] or _ZERO) * (200 if is_star_stock(asset["code"], asset["instrument_type"])
                                                   else _quantity_step(asset))
                limit = _money(min(max(share, lot), group_left, trade_cap - buy_gross), ROUND_DOWN)
                order = _order(asset, "BUY", limit, stage_date, cash_for_orders)
                if order:
                    group_left -= order["amount"]
                if not order:
                    continue
                if asset["instrument_type"] == "OTC_FUND":
                    # 新申购独立记批次，后续赎回时用各自的申购日期判断短持费。
                    matched = {**asset, "value": _ZERO, "qty": _ZERO, "acquired_date": stage_date, "lots": []}
                    positions.append(matched)
                    by_group[group].append(matched)
                elif keep_same_sleeve and existing:
                    matched = asset
                else:
                    matched = next((p for p in by_group[group] if p["code"] == asset["code"]), None)
                    if matched is None:
                        matched = {**asset, "value": _ZERO, "qty": _ZERO}
                        positions.append(matched)
                        by_group[group].append(matched)
                matched["value"] += order["amount"]
                matched["qty"] += order["quantity"]
                cash_now += order["cash_flow"]
                cash_for_orders += order["cash_flow"]
                buy_gross += order["amount"]
                buys.append(order)

        ending = _sleeve_amounts(positions, cash_now)
        end_total = sum(ending.values(), _ZERO)
        sell_gross = sum((o["amount"] for o in sells), _ZERO)
        stage_rows.append({
            "stage": index + 1, "date": stage_date.isoformat(),
            "cash_start": float(cash_start), "cash_added": float(contribution), "cash_end": float(cash_now),
            "sell_proceeds": float(sum((o["cash_flow"] for o in sells), _ZERO)),
            "buy_spend": float(-sum((o["cash_flow"] for o in buys), _ZERO)),
            "sells": [_pack(o) for o in sells], "buys": [_pack(o) for o in buys],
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
            "unpriced": unpriced, "sleeve_summary": summary, "stages": stage_rows}


def export_staged_csv(plan: dict) -> str:
    """返回带 UTF-8 BOM 的 CSV 文本，可直接以 UTF-8 保存供 Excel 打开。"""
    output = io.StringIO()
    output.write("\ufeff")
    stage_fields = ("stage", "date", "cash_start", "cash_added", "cash_end", "turnover")
    account_fields = ("account",) if any("account" in stage for stage in plan["stages"]) else ()
    order_fields = ("side", "code", "name", "security_id", "instrument_type", "sleeve",
                    "unit", "quantity", "order_quantity", "price", "amount", "est_fee", "cash_flow", "short_hold_fee_warning")
    writer = csv.DictWriter(output, fieldnames=stage_fields + account_fields + ("stage_fee",) + order_fields)
    writer.writeheader()
    for stage in plan["stages"]:
        summary = {key: stage[key] for key in stage_fields + account_fields}
        summary["stage_fee"] = stage["est_fee"]
        orders = stage["sells"] + stage["buys"]
        if not orders:
            writer.writerow(summary)
        for order in orders:
            writer.writerow({**summary, **order})
    return output.getvalue()

