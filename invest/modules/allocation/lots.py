from decimal import Decimal
from math import isfinite


def reference_qty(price: float | None, amount: float, minimum: int, step: int) -> int:
    if not price or not isfinite(price) or price <= 0 or amount <= 0:
        return 0
    budget = Decimal(str(round(amount, 8)))
    quantity = int(budget // (Decimal(str(price)) * step)) * step
    return quantity if quantity >= minimum else 0


def domestic_qty(code: str, kind: str, price: float | None, amount: float) -> int:
    if kind == "CB":
        return reference_qty(price, amount, 10, 10)
    star = kind == "STOCK" and code.startswith(("688", "689"))
    return reference_qty(price, amount, 200 if star else 100, 1 if star else 100)


def sell_qty(code: str, kind: str, held: int, target: int) -> int:
    if held <= target or held <= 0:
        return 0
    if target <= 0:
        return held
    difference = held - target
    if kind == "CB":
        return (difference // 10) * 10
    if kind == "STOCK" and code.startswith(("688", "689")):
        if difference < 200:
            return 0
        return difference
    return (difference // 100) * 100


def stock_reference(row: dict, session: str | None) -> None:
    code = str(row["code"])
    price = row.get("close")
    target = row["target_amount"]
    hong_kong = row.get("is_hk") or len(code) == 5
    star = not hong_kong and code.startswith(("688", "689"))
    minimum = int(row.get("lot_size") or 0) if hong_kong else (200 if star else 100)
    step = 1 if star else minimum
    quoted = bool(price and isfinite(price) and price > 0)
    price_date = row.get("price_date")
    reason = row.get("selection_note", "")
    first = round(minimum * price, 2) if minimum and quoted else None
    shares = 0
    if not quoted:
        status, note = "quote", "缺少收盘价，保留目标金额"
    elif session and (not price_date or (price_date != session and not hong_kong)):
        status, note = "quote", "缺当日收盘价，旧价仅供核对" if price_date else "报价日期待核"
    elif row.get("no_volume"):
        status, note = "volume", "当日无成交量，保留目标金额"
    elif not minimum:
        status, note = "unit", "每手股数待核，保留目标金额"
    elif not target:
        status, note = "zero", "目标金额为零"
    else:
        shares = reference_qty(price, target, minimum, step)
        if shares:
            status = "ready"
            note = f"每手 {minimum} 股，按人民币折算" if hong_kong else ("科创板 200 股起，逐股递增" if star else "")
        else:
            shortfall = max(0., round(minimum * price - target, 2))
            gap = f"{shortfall:,.2f} 元" if shortfall else "不到 0.01 元"
            status, note = "short", f"目标不足 {minimum} 股，差 {gap}"
    if hong_kong and price_date and price_date != session:
        note = f"{price_date} 港股收盘价折算，仅作历史估值。{note}"
    actual = round(shares * price, 2) if shares else 0.
    pending = status in ("quote", "unit", "volume")
    row.update(shares=shares, actual_amount=actual, lot_size=minimum or None, lot_step=step or None,
               lot_status=status, pending_quote=pending, min_lot_amount=None if pending else first,
               shortfall=shortfall if status == "short" else None,
               unallocated_amount=round(target - actual, 2), note="；".join(filter(None, (note, reason))))


def _stock_concentration(stocks, capital, field):
    amounts = {}
    for row in stocks:
        amount = row[field]
        if amount > 0:
            code = str(row["code"])
            amounts[code] = amounts.get(code, 0.) + amount
    if not amounts or capital <= 0:
        return None
    ordered = sorted(amounts, key=lambda code: (-round(amounts[code], 2), code))
    total = sum(amounts.values())
    largest = amounts[ordered[0]]
    top = sum(amounts[code] for code in ordered[:5])
    return dict(
        count=len(ordered), largest_code=ordered[0], largest_amount=round(largest, 2),
        tied=sum(round(value, 2) == round(largest, 2) for value in amounts.values()),
        largest_weight=largest / capital, top_five_amount=round(top, 2), top_five_weight=top / capital,
        effective_count=total ** 2 / sum(value ** 2 for value in amounts.values()),
    )


def execution_summary(capital, etfs, stocks, stock_as_of, session, stock_weight):
    for row in stocks:
        row["quote_session"] = session
        stock_reference(row, session)
    stock_target = sum(row["target_amount"] for row in stocks)
    stock_actual = round(sum(row["actual_amount"] for row in stocks), 2)
    etf_target = sum(row["target_amount"] for row in etfs)
    etf_actual = round(sum(row["actual_amount"] for row in etfs), 2)
    actual = round(stock_actual + etf_actual, 2)
    pending = [row for row in stocks if row["pending_quote"]]
    stock_pending = round(sum(row["target_amount"] for row in pending), 2)
    etf_pending = round(sum(row["target_amount"] for row in etfs if row.get("pending_quote")), 2)
    unassigned = round(max(0., capital * stock_weight - stock_target), 2)
    strategic = round(capital - etf_target - stock_target - unassigned, 2)
    rounding = round(capital - actual - strategic - unassigned - stock_pending - etf_pending, 2)
    stock_rounding = min(rounding, round(stock_target - stock_actual - stock_pending, 2))
    return dict(
        total_capital=capital, total_actual_amount=actual, cash_residual=round(capital - actual, 2),
        strategic_cash=strategic,
        etf_target_amount=etf_target, etf_actual_amount=etf_actual,
        etf_count_total=len(etfs), etf_count_used=sum(row["shares"] > 0 for row in etfs),
        etf_pending_amount=etf_pending, etf_rounding=round(rounding - stock_rounding, 2),
        stock_target_amount=stock_target, stock_actual_amount=stock_actual, stock_as_of=stock_as_of,
        stock_count_total=len(stocks), stock_count_used=sum(row["shares"] > 0 for row in stocks),
        stock_short_count=sum(row["lot_status"] == "short" for row in stocks),
        stock_pending_count=len(pending), stock_pending_amount=stock_pending,
        stock_unassigned=unassigned, stock_rounding=stock_rounding,
        stock_concentration=dict(target=_stock_concentration(stocks, capital, "target_amount"),
                                 reference=_stock_concentration(stocks, capital, "actual_amount")),
    )
