"""按持仓比例或计划取现金额计算逐户卖出参考。"""
from bisect import bisect_left, bisect_right
from datetime import date
from decimal import Decimal
from itertools import chain
from math import ceil, isfinite

from invest.modules.portfolio import rebalance_diff as rd


def _sale(row, quantity, execution):
    if quantity <= 0:
        return None
    account, asset, lots = row
    held, available = asset["held_qty"], asset["sellable_qty"]
    order = dict(asset, trade_qty=quantity, risk_tags=[])
    return next(rd._account_sales(order, [(account, held, available, lots)], execution), None)


def _fraction(row, fraction, execution):
    asset = row[1]
    held, available = asset["held_qty"], asset["sellable_qty"]
    desired = min(Decimal(str(available)), Decimal(str(held)) * Decimal(str(fraction)))
    kind = asset["instrument_type"]
    if desired == available:
        quantity = available
    elif kind in rd.FRACTIONAL_TYPES:
        quantity = rd._fractional_qty(kind, desired)
    else:
        quantity = rd.calc_sell_qty(asset["position_key"], kind, available, available - int(desired))
    return _sale(row, quantity, execution)


def _lot_combinations(rows, needed, execution, allow_excess):
    menus = []
    for index, (account, asset, lots) in enumerate(rows):
        kind, code = asset["instrument_type"], asset["position_key"]
        available = asset["sellable_qty"]
        holder = (account, asset["held_qty"], available, lots)
        limit = rd._sale_for_net(code, kind, asset["price"], available, needed, [holder], execution,
                                 min5=asset["min5"])
        if kind in rd.FRACTIONAL_TYPES:
            step = Decimal("0.0001" if kind=="GOLD_ACCUM" else "0.01")
            start = 1
        else:
            start, step = (200, 1) if rd.is_star_stock(code, kind) else (1, 100)
        regular = range(start, ceil(limit/step))
        menus.append((len(regular)+2, index, regular, step, limit))
    groups = [[], []]
    sizes = [1, 1]
    for count, index, regular, step, limit in sorted(menus, reverse=True):
        side = int(sizes[0] > sizes[1])
        sizes[side] *= count
        if sizes[side] > 50000:
            return None
        groups[side].append((index, regular, step, limit))
    goal = round(needed*100)

    def subtotals(group):
        states = {0: ()}
        for index, regular, step, limit in group:
            choices = []
            for quantity in chain((units*step for units in regular), (limit,)):
                item = _sale(rows[index], quantity, execution)
                if item and item["cash_impact"] > 0:
                    choices.append((round(item["cash_impact"]*100),item))
            updated = states.copy()
            for subtotal, existing in states.items():
                if subtotal >= goal:
                    continue
                for gain, item in choices:
                    total = subtotal+gain
                    if not allow_excess and total > goal:
                        break
                    if total not in updated or len(existing)+1 < len(updated[total]):
                        updated[total] = (*existing,item)
            states = updated
        return states

    left,right = map(subtotals,groups)
    totals = sorted(right)
    candidates = []
    for subtotal, batch in left.items():
        remainder = goal-subtotal
        position = bisect_left(totals, remainder) if allow_excess else bisect_right(totals, remainder)-1
        if 0 <= position < len(totals):
            other = totals[position]
            candidates.append((abs(other-remainder),len(batch)+len(right[other]),subtotal,other))
    if not candidates:
        return None
    _,_,first,second = min(candidates)
    return sorted((*left[first],*right[second]),key=lambda item:(item["account_id"],item["code"]))


def _raise_cash(rows, needed, execution, allow_excess):
    if needed <= 0:
        return [], True
    full = [_sale(row, row[1]["sellable_qty"], execution) for row in rows]
    capacity = round(sum(item["cash_impact"] for item in full), 2)
    if capacity <= needed:
        return full, True
    if len(rows)==1:
        account, asset, lots = rows[0]
        holder = (account,asset["held_qty"],asset["sellable_qty"],lots)
        choices = [(holder,dict(asset,risk_tags=[]),None)]
        result = rd._net_sale_additions(needed,choices,execution,allow_excess=allow_excess)
        return list(result.values()), True
    optimal = _lot_combinations(rows,needed,execution,allow_excess)
    if optimal is not None:
        return optimal, True

    def complete(planned):
        gap = round(needed - sum(item["cash_impact"] for item in planned if item), 2)
        choices = [((account, asset["held_qty"], asset["sellable_qty"], lots), dict(asset, risk_tags=[]), current)
                   for (account, asset, lots), current in zip(rows, planned)]
        for index, order in rd._net_sale_additions(gap, choices, execution, allow_excess=allow_excess).items():
            planned[index] = order
        return [item for item in planned if item]

    def score(orders):
        excess = round(sum(item["cash_impact"] for item in orders) - needed, 2)
        delayed = sum(item["cash_impact"] for item in orders if item["instrument_type"] in rd.FRACTIONAL_TYPES)
        return excess > 0 and not allow_excess, excess < 0, abs(excess), delayed, len(orders)

    proportional = [_fraction(row, needed / capacity * float(row[1]["sellable_qty"]) / float(row[1]["held_qty"]), execution)
                    for row in rows]
    proportional = [item if item and item["cash_impact"] > 0 else None for item in proportional]
    candidates = [complete(proportional)]
    if any(proportional):
        candidates.append(complete([None] * len(rows)))
    best = min(candidates, key=score)
    return best, score(best)[2]==0


def _account_cash(detail):
    debt = round(sum(max(0., -item["cash_after"]) for item in detail.values()), 2)
    remaining = debt
    for item in sorted(detail.values(), key=lambda row: -row["cash_after"]):
        balance = item["cash_after"]
        contribution = min(max(0., balance), remaining)
        remaining = round(remaining - contribution, 2)
        item["cover_other"] = contribution
        item["cover_needed"] = max(0., -balance)
        item["available_after_cover"] = round(max(0., balance - contribution), 2)
    return debt


def preview(accounts, snapshots, metadata, session, execution, *, fraction=None, amount=None, min5=False, allow_excess=True):
    if (fraction is None) == (amount is None):
        raise ValueError("请选择按持仓比例或按取现金额试算")
    if fraction is not None and not 0 < fraction <= 1:
        raise ValueError("减仓比例应大于 0 且至多 100%")
    if amount is not None and (not isfinite(amount) or round(amount, 2) <= 0):
        raise ValueError("计划取现金额须至少为 0.01 元")
    rows, skipped, detail = [], [], {}
    for account in accounts:
        name = account["account_id"]
        detail[name] = dict(account=name, cash=round(float(account["cash"]), 2), market=0., sale_net=0., unsettled=0.)
        skipped.extend(dict(account=name, code=item["code"], name=item["name"], held=item["held_qty"],
                            reason=item["reason"]) for item in account.get("unmatched_items", []))
        sellable = account.get("sellable_holdings")
        for key, held in account["holdings"].items():
            if held <= 0:
                continue
            meta, quote = metadata.get(key, {}), snapshots.get(key, {})
            kind = meta.get("instrument_type")
            price = quote.get("close")
            stamp = quote.get("price_date")
            available = held if sellable is None else min(held, max(0, sellable.get(key, 0)))
            lots = (account.get("lots_by_code") or {}).get(key, [])
            if kind in rd.FRACTIONAL_TYPES:
                held, available = Decimal(str(held)), Decimal(str(available))
                lots = [dict(lot, qty=Decimal(str(lot["qty"]))) for lot in lots]
            current = dict(account=name, code=meta.get("code", key), name=meta.get("name", key),
                           held=held, price=price, price_date=stamp)
            if not price or not isfinite(price) or price <= 0 or quote.get("is_missing_price"):
                skipped.append(dict(current, reason="缺估值价，保留数量"))
                continue
            value = round(rd.position_value(held, price), 2)
            detail[name]["market"] += value
            reason = ""
            if kind not in {"ETF", "STOCK", *rd.FRACTIONAL_TYPES}:
                reason = "证券类型待核"
            elif quote.get("is_suspended") or quote.get("no_volume") or stamp != session:
                reason = "停牌、无成交或估值日期与行情日不同，仅计参考市值"
            elif not available:
                reason = (account.get("restricted_reasons") or {}).get(key) or "暂无可卖数量"
            if reason:
                skipped.append(dict(current, market_value=value, reason=reason))
                continue
            if available < held:
                skipped.append(dict(current, held=held-available, market_value=rd.position_value(held-available, price),
                                    reason="部分份额受限，已单列"))
            asset = dict(current, position_key=key, instrument_type=kind, held_qty=held, sellable_qty=available, min5=min5,
                         min_sale_gross=round(min(rd.position_value(available, price), rd._min_lot_amount(key, kind, price)), 2),
                         unit="克" if kind=="GOLD_ACCUM" else "股" if kind=="STOCK" else "份")
            row = (name, asset, lots)
            if amount is not None and _sale(row, available, execution)["cash_impact"] <= 0:
                skipped.append(dict(asset, reason="扣费后净回款为零或负数", market_value=rd.position_value(available, price)))
                continue
            rows.append(row)
    cash = round(sum(item["cash"] for item in detail.values()), 2)
    exhaustive = True
    if fraction is not None:
        orders = []
        for row in rows:
            item = _fraction(row, fraction, execution)
            if item and item["cash_impact"] > 0:
                orders.append(item)
            else:
                skipped.append(dict(row[1], reason="扣费后净回款为零或负数" if item else "按比例减仓后不足最小卖出单位"))
    else:
        amount = round(amount, 2)
        orders, exhaustive = _raise_cash(rows, round(amount - cash, 2), execution, allow_excess)
    for order in orders:
        item = detail[order["account_id"]]
        item["sale_net"] += order["cash_impact"]
        if order["instrument_type"] in rd.FRACTIONAL_TYPES:
            item["unsettled"] += order["cash_impact"]
    for item in detail.values():
        for key in ("market","sale_net","unsettled"):
            item[key] = round(item[key], 2)
        item["cash_after"] = round(item["cash"] + item["sale_net"], 2)
    debt = _account_cash(detail)
    fees = round(sum(item["fee"] for item in orders), 2)
    fees_min5 = round(sum(item["fee_min5"] for item in orders), 2)
    gross = round(sum(item["trade_amount"] for item in orders), 2)
    market = round(sum(item["market"] for item in detail.values()), 2)
    projected = round(cash + gross - fees, 2)
    need = round(max(0., amount - cash), 2) if amount is not None else 0.
    unsettled = round(sum(item["unsettled"] for item in detail.values()), 2)
    return dict(as_of=session, exec_day=execution, fraction=fraction, amount=amount, cash=cash, market=market,
                gross=gross, fees=fees, net=round(gross-fees, 2), cash_after=projected, market_after=round(market-gross, 2),
                fees_min5=fees_min5, debt=debt, sale_needed=need, min5=min5, allow_excess=allow_excess,
                closest_net=exhaustive,
                sale_excess=round(max(0., gross-fees-need), 2) if amount is not None else 0.,
                unsettled=unsettled, exchange_net=round(gross-fees-unsettled, 2),
                before_redemption_gap=round(max(0., amount-projected+unsettled), 2) if amount is not None else 0.,
                shortfall=round(max(0., amount-projected), 2) if amount is not None else 0.,
                accounts=list(detail.values()), orders=orders, skipped=skipped)


def plan(source_id, *, fraction=None, amount=None, min5=False, allow_excess=True):
    session = rd.last_closed_session()
    execution = rd.next_trading_day("SSE", date.fromisoformat(session)).isoformat()
    loaded = rd.load_account_holdings_by_account("real", source_id, exec_day=execution)
    if not loaded["accounts"]:
        raise ValueError("找不到所选账户，请刷新持仓")
    names = {key for account in loaded["accounts"] for key in account["holdings"]}
    snapshots, _ = rd.fetch_market_snapshots(sorted(names))
    result = preview(loaded["accounts"], snapshots, rd._load_security_maps()[0], session, execution,
                     fraction=fraction, amount=amount, min5=min5, allow_excess=allow_excess)
    return dict(result, source=loaded["label"], notes=loaded["warnings"])
