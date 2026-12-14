from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from itertools import groupby
from math import isfinite

from invest.modules.allocation.fund_portfolios import EXPOSURES
from invest.modules.data.etf_actions import ETF_ACTIONS_PATH, load_etf_actions
from invest.modules.data.etf_premium import CROSS_BORDER_ETFS
from invest.modules.portfolio.rebalance_diff import fetch_market_snapshots


def _amount(quantity, change):
    return (quantity * change).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def fill_review(conn, fills, close_day, load_bars):
    batches = {}
    for row in fills:
        if not row["replay"] and row["code"] in CROSS_BORDER_ETFS:
            batches.setdefault(row["trading_date"], []).append(row)
    if not batches:
        return ""
    navs = {}
    closed = [day for day in batches if day <= close_day]
    if closed and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='etf_nav'").fetchone():
        rows = conn.execute("SELECT as_of, code, unit_nav FROM etf_nav WHERE as_of BETWEEN ? AND ? AND unit_nav>0",
                            (min(closed), max(closed)))
        navs = {(day, code): value for day, code, value in rows}
    explain_day = max(closed, default=None)
    reviews = []
    for day in sorted(batches, reverse=True):
        batch = batches[day]
        bars = load_bars({row["code"] for row in batch}, date.fromisoformat(day)) if day <= close_day else None
        reviews.append(_day_review(day, batch, bars, navs, explain=day == explain_day))
    return "\n\n".join(reviews)


def _day_review(day, batch, bars, navs, *, explain):
    lines = [f"{day} 跨境模拟成交（不含开盘补算）"]
    if bars is None:
        lines.append("等待当日收盘和单位净值，届时分别比较扣费后的成交金额。")
    elif explain:
        lines.append("正数表示扣费后买得更低或卖得更高。收盘价和净值两项差额分开看，不重复入账。"
                     "同日净值可能包含成交后的海外行情，不能用净值差额判断成交时的溢价。")
    for row in batch:
        code, quantity = row["code"], row["qty"]
        buy = row["side"] == "BUY"
        side = "买入" if buy else "卖出"
        fee = Decimal(str(row["fee"]))
        amount = _amount(quantity, Decimal(str(row["price"]))) + (fee if buy else -fee)
        text = f"{code} {side} {quantity:,} 份，费用 {fee:,.2f} 元，含费每份 {amount / quantity:.5f} 元"
        if bars is not None:
            bar = bars.get(code, {})
            close = bar.get("close") if (bar.get("volume") or 0) > 0 else None
            for label, price, digits in (("当日收盘价", close, 3), ("当日单位净值", navs.get((day, code)), 4)):
                if price and isfinite(price) and price > 0:
                    difference = _amount(quantity, Decimal(str(price))) - amount
                    text += f"，较{label} {price:.{digits}f} 元 {difference if buy else -difference:+,.2f} 元"
                else:
                    text += f"，{label}待补"
        lines.append(text + "。")
    return "\n".join(lines)


def _impact(quantity, change):
    if quantity is None:
        return "份额待定"
    if quantity == 0:
        return "0 份"
    return f"{quantity:,} 份（{_amount(quantity, change):+,.2f} 元）"


def _split_factors(codes, quotes, dates):
    factors = {code: Decimal(1) for code in codes}
    if not ETF_ACTIONS_PATH.is_file():
        return factors
    events = load_etf_actions()
    for event in events[events.code.isin(codes) & events.split_ratio.gt(0) & events.split_ratio.ne(1)].itertuples():
        day = quotes.get(event.code, {}).get("nav_date")
        units_day = dates[event.code]
        if day and units_day:
            split = str(event.ex_date)[:10]
            if day < split <= units_day:
                factors[event.code] *= Decimal(str(event.split_ratio))
            elif units_day < split <= day:
                factors[event.code] /= Decimal(str(event.split_ratio))
    return factors


def _order_note(order):
    filled = order["projected_qty"]
    if filled is None:
        return ""
    side = "买" if order["side"] == "BUY" else "卖"
    notes = []
    if filled < order["qty"]:
        notes.append(f"委托{side} {order['qty']:,} 份，预计可{side} {filled:,} 份")
    cash = order.get("cash_only_qty")
    if cash is not None and cash < filled:
        notes.append(f"若卖款未到账，预计可买 {cash:,} 份")
    return "，".join(notes)


def _index_comparison(held, benchmarks, quotes, factors):
    lines = []
    for code, (anchor, index) in sorted(benchmarks.items()):
        actual = quotes.get(code, {})
        reference = quotes.get(anchor, {})
        day = actual.get("nav_date")
        field = "premium" if actual.get("premium") is not None else "historical_premium"
        price_key = "close" if field == "premium" else "historical_close"
        if not day or day != reference.get("nav_date") or actual.get(field) is None or reference.get(field) is None:
            lines.append(f"{index} 实持 {code} 与回测标的 {anchor} 缺少同日折溢价，暂不比较。")
            continue
        price = Decimal(str(actual[price_key]))
        unit = Decimal(str(actual["unit_nav"]))
        ratio = Decimal(str(reference[price_key])) / Decimal(str(reference["unit_nav"]))
        difference = _amount(held[code], (price - unit * ratio) / factors[code])
        lines.append(f"{day} {index}，实持 {code} {actual[field]:+.2%}，回测标的 {anchor} {reference[field]:+.2%}，"
                     f"相差 {(price / unit - ratio) * 100:+.2f} 个百分点（{difference:+,.2f} 元）。")
    if lines:
        lines.insert(0, "同指数收盘折溢价对照（实持减回测标的，按现持份额对应的相同净值金额试算，不计入盈亏）")
    return lines


def premium_review(positions, pending_orders, db_path=None, *, close_day="", gaps=()) -> str:
    held = {row["code"]: int(row["qty"]) for row in positions}
    codes = CROSS_BORDER_ETFS.intersection(held.keys() | {row["code"] for row in pending_orders})
    waiting = sorted(CROSS_BORDER_ETFS.intersection(gaps))
    pending = f"{'、'.join(waiting)} 等待行情或溢价恢复，待定目标份额未纳入试算。" if waiting else ""
    if not codes:
        return pending
    benchmarks = {code: (anchor, index) for anchor, (index, choices) in EXPOSURES.items()
                  for code in choices if code in codes and held.get(code, 0) > 0 and code != anchor}
    quotes, market_day = fetch_market_snapshots(codes | {anchor for anchor, _ in benchmarks.values()}, db_path=db_path)
    updated = {row["code"]: row.get("updated_day") for row in positions}
    dates = {code: updated.get(code) or close_day or market_day for code in codes}
    factors = _split_factors(codes, quotes, dates)
    has_orders = any(row["code"] in codes for row in pending_orders)
    lines = []
    impacts = []
    for code in sorted(codes):
        quote = quotes.get(code, {})
        day = quote.get("nav_date")
        premium = quote.get("premium")
        close = quote.get("close")
        prefix = ""
        if premium is None:
            premium = quote.get("historical_premium")
            close = quote.get("historical_close")
            if premium is None:
                lines.append(f"{code} 缺少同日收盘价或单位净值，折溢价未知。")
                continue
            latest = market_day if market_day and market_day > day else "最新"
            prefix = f"{latest} 折溢价未知，历史参考为 "
        price = Decimal(str(close))
        change = Decimal(str(quote["unit_nav"])) - price
        spread = f"溢价 {premium:.2%}" if premium > 0 else f"折价 {-premium:.2%}" if premium < 0 else "平价"
        description = f"{code} {prefix}{day} 收盘{spread}，回到净值的价格变化 {change / price:+.2%}。"
        if factors[code] != 1:
            change /= factors[code]
            description += f"已按 {dates[code]} 的拆分或合份比例换算。"
        quantity = held.get(code, 0)
        amounts = [f"现持 {_impact(quantity, change)}"]
        orders = [row for row in pending_orders if row["code"] == code]
        for exec_day, batch in groupby(orders, key=lambda row: row["exec_day"]):
            for order in batch:
                filled = order["projected_qty"]
                if filled is None:
                    quantity = None
                    break
                quantity += filled if order["side"] == "BUY" else -filled
                note = _order_note(order)
                if note:
                    amounts.append(note)
            amounts.append(f"{exec_day} 待单预计成交后 {_impact(quantity, change)}")
            if quantity is None:
                break
        if quantity is not None:
            impacts.append((day, _amount(held.get(code, 0), change), _amount(quantity, change)))
        lines.append(description + "，".join(amounts) + "。")
    if len(impacts) == len(codes) > 1 and len({item[0] for item in impacts}) == 1:
        total = f"按 {impacts[0][0]} 收盘试算，现持合计 {sum(item[1] for item in impacts):+,.2f} 元"
        if has_orders:
            total += f"，待单预计成交后合计 {sum(item[2] for item in impacts):+,.2f} 元"
        lines.insert(0, total + "。")
    title = "跨境基金从收盘价回到同日单位净值的市值变化（未扣费，不计入模拟盈亏）"
    if has_orders and close_day:
        title += f"\n待单份额按 {close_day} 收盘价及可用资金估算。"
    lines.extend(_index_comparison(held, benchmarks, quotes, factors))
    return "\n".join(filter(None, (title, pending, *lines)))
