from datetime import date
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from fractions import Fraction
from itertools import groupby
from math import isfinite
from numbers import Real

from invest.modules.allocation.fund_portfolios import EXPOSURES
from invest.modules.data.etf_actions import ETF_ACTIONS_PATH, apply_etf_split_shares, load_etf_actions
from invest.modules.data.etf_premium import CROSS_BORDER_ETFS, last_closed_session
from invest.modules.portfolio.rebalance_diff import CROSS_BORDER_PREMIUM_BLOCK, fetch_market_snapshots


REVIEW_DAYS = 10


def _amount(quantity, change):
    return (Decimal(str(quantity)) * change).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _positive(value):
    return isinstance(value, (Real, Decimal)) and not isinstance(value, bool) and isfinite(float(value)) and value > 0


def _non_negative(value):
    return isinstance(value, (Real, Decimal)) and not isinstance(value, bool) and isfinite(float(value)) and value >= 0


def _round_fraction_cents(value: Fraction) -> Decimal:
    scaled = value * 100
    q, r = divmod(scaled.numerator, scaled.denominator)
    if r * 2 >= scaled.denominator:
        q += 1
    return Decimal(q) / Decimal(100)


def fill_review(conn, fills, close_day, load_bars, *, history=None):
    batches = {}
    for row in fills:
        if not row["replay"] and row["code"] in CROSS_BORDER_ETFS:
            batches.setdefault(row["trading_date"], []).append(row)
    if not batches:
        return ""
    days = sorted(batches, reverse=True)
    visible = days if history is not None else days[:REVIEW_DAYS]
    closed = [day for day in visible if day <= close_day]
    navs, prices = {}, {}
    if closed:
        codes = {row["code"] for day in closed for row in batches[day]}
        prices = load_bars(codes, date.fromisoformat(closed[-1]), date.fromisoformat(closed[0]))
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='etf_nav'").fetchone():
            rows = conn.execute("SELECT as_of, code, unit_nav FROM etf_nav WHERE as_of BETWEEN ? AND ? AND unit_nav>0",
                                (closed[-1], closed[0]))
            navs = {(day, code): value for day, code, value in rows}
    explain_day = max(closed, default=None)
    reviews = []
    for day in visible:
        bars = prices.get(day, {}) if day <= close_day else None
        reviews.append(_day_review(day, batches[day], bars, navs, explain=day == explain_day))
    if len(days) > REVIEW_DAYS:
        if history is not None:
            history.extend(reviews[REVIEW_DAYS:])
        reviews = reviews[:REVIEW_DAYS]
        reviews.append(f"已列最近 {REVIEW_DAYS} 个成交日，更早的 {len(days) - REVIEW_DAYS} 日可在网页模拟盘展开查看。")
    return "\n\n".join(reviews)


def _daily_vwap(bar):
    if not all(_positive(bar.get(key)) for key in ("amount", "volume", "low", "high")):
        return None
    low, high = Decimal(str(bar["low"])), Decimal(str(bar["high"]))
    if low > high:
        return None
    price = Decimal(str(bar["amount"])) / Decimal(str(bar["volume"]))
    tol = Decimal("0.00001")
    if low - tol <= price <= high + tol:
        return price
    return None


def _vwap_reference_amount(quantity, bar) -> Decimal:
    exact = Fraction(Decimal(str(bar["amount"])) * Decimal(str(quantity))) / Fraction(Decimal(str(bar["volume"])))
    return _round_fraction_cents(exact)


def _day_review(day, batch, bars, navs, *, explain):
    lines = [f"{day} 跨境模拟成交（不含开盘补算）"]
    fees = Decimal(0)
    invalid_fees = 0
    cash_flows = []
    differences = {"成交均价": [], "收盘价": [], "单位净值": []}
    if bars is None:
        lines.append("等待当日收盘和单位净值，届时分别比较扣费后的成交金额。")
    elif explain:
        lines.append("正数表示扣费后买得更低或卖得更高。成交均价按全天成交额除以成交份额计算，盘后才可知。"
                     "各项差额独立比较，不相加、不入账。"
                     "同日净值可能包含成交后的海外行情，不能用净值差额判断成交时的溢价。")
    for row in batch:
        code, quantity = row["code"], row["qty"]
        side_code = row["side"]
        side_ok = side_code in ("BUY", "SELL")
        buy = side_code == "BUY"
        side = "买入" if buy else "卖出" if side_code == "SELL" else "未知方向"
        fee_raw = row["fee"]
        fee_ok = _non_negative(fee_raw)
        if fee_ok:
            fee = Decimal(str(fee_raw))
            fees += fee
            fee_text = f"费用 {fee:,.2f} 元"
        else:
            invalid_fees += 1
            fee_text = "费用待核"
        qty_ok = _positive(quantity)
        price_ok = _positive(row["price"])
        if not (side_ok and qty_ok and price_ok and fee_ok):
            reasons = []
            if not side_ok:
                reasons.append("方向无效")
            if not qty_ok or not price_ok:
                reasons.append("份额或成交价无效")
            if not fee_ok:
                reasons.append("费用无效")
            lines.append(f"{code} {side}成交待核，{'、'.join(reasons)}，{fee_text}，暂不比较。")
            continue
        qty_dec = Decimal(str(quantity))
        amount = _amount(quantity, Decimal(str(row["price"]))) + (fee if buy else -fee)
        cash_flows.append(-amount if buy else amount)
        text = f"{code} {side} {quantity:,} 份，费用 {fee:,.2f} 元，含费每份 {amount / qty_dec:.5f} 元"
        text += f"，{'含费支出' if buy else '扣费到账'} {amount:,.2f} 元"
        if bars is not None:
            bar = bars.get(code, {})
            close = bar.get("close") if _positive(bar.get("volume")) else None
            vwap = _daily_vwap(bar)
            for label, price, digits in (("成交均价", vwap, 6), ("收盘价", close, 3),
                                         ("单位净值", navs.get((day, code)), 4)):
                if _positive(price):
                    ref_amount = (_vwap_reference_amount(quantity, bar) if label == "成交均价"
                                  else _amount(quantity, Decimal(str(price))))
                    difference = ref_amount - amount
                    if not buy:
                        difference = -difference
                    differences[label].append(difference)
                    text += f"，较当日{label} {price:.{digits}f} 元 {difference:+,.2f} 元"
                else:
                    text += f"，当日{label}待补"
        lines.append(text + "。")
    if len(batch) > 1:
        fee_summary = (f"共 {len(batch)} 笔，费用合计 {fees:,.2f} 元" if invalid_fees == 0
                       else f"共 {len(batch)} 笔，已核费用 {fees:,.2f} 元，{invalid_fees} 笔费用待核")
        summary = [fee_summary]
        complete = len(cash_flows) == len(batch)
        if not complete:
            summary.append(f"{len(batch) - len(cash_flows)} 笔成交待核，现金和差额暂不合计")
        elif bars is not None:
            for label, values in differences.items():
                if len(values) == len(batch):
                    summary.append(f"扣费后较{label}合计 {sum(values):+,.2f} 元")
                else:
                    summary.append(f"{label}还缺 {len(batch) - len(values)} 笔，暂不合计")
        lines.insert(1, "，".join(summary) + "。")
        if complete:
            net = sum(cash_flows)
            direction = "净流入" if net > 0 else "净流出" if net < 0 else "净额"
            lines.insert(2, f"跨境成交现金{direction} {abs(net):,.2f} 元（已扣费）。")
    return "\n".join(lines)


def _impact(quantity, change):
    if quantity is None:
        return "份额待定"
    if quantity == 0:
        return "0 份"
    if change is None:
        return f"{quantity:,} 份（份额日期缺失，金额待核）"
    return f"{quantity:,} 份（{_amount(quantity, change):+,.2f} 元）"


def split_events(codes):
    if not codes or not ETF_ACTIONS_PATH.is_file():
        return {}
    events = load_etf_actions()
    result = {}
    for event in events[events.code.isin(codes) & events.split_ratio.gt(0) & events.split_ratio.ne(1)].itertuples():
        result.setdefault(event.code, []).append((str(event.ex_date)[:10], Decimal(str(event.split_ratio)),
                                                  getattr(event, "rounding_mode", "floor")))
    return result


def split_factor(events, start, end):
    if events and (not start or not end):
        return None
    factor = Decimal(1)
    for day, ratio, _ in events:
        if start < day <= end:
            factor *= ratio
        elif end < day <= start:
            factor /= ratio
    return factor


def split_quantity(events, quantity, start, end):
    for day, ratio, mode in events:
        if start < day <= end:
            quantity = apply_etf_split_shares(quantity, ratio, mode)
    return quantity


def _order_note(order):
    filled = order["projected_qty"]
    if filled is None:
        return ""
    side = "买" if order["side"] == "BUY" else "卖"
    notes = []
    if filled < order["qty"]:
        notes.append(f"委托{side} {order['qty']:,} 份，预计可{side} {filled:,} 份")
    cash = order.get("cash_only_qty")
    if order["side"] == "BUY" and cash is not None:
        if not isfinite(cash) or cash < 0:
            notes.append("仅用现金时可买份额待核")
        elif cash < filled:
            notes.append(f"若卖款未到账，预计可买 {cash:,} 份")
    return "，".join(notes)


def _project_orders(orders, events, quantity, units_day):
    if any(not order.get("exec_day") for order in orders):
        yield "执行日待定", None, []
        return
    for exec_day, batch in groupby(
        sorted(orders, key=lambda row: (row["exec_day"], 0 if row.get("side") == "SELL" else 1)),
        key=lambda row: row["exec_day"],
    ):
        notes = []
        if quantity:
            factor = split_factor(events, units_day, exec_day)
            if factor is None:
                yield exec_day, None, ["持仓日期缺失，拆合份待核"]
                return
            adjusted = split_quantity(events, quantity, units_day, exec_day)
            if adjusted != quantity or factor != 1:
                notes.append(f"{exec_day} 拆合份后、成交前 {adjusted:,} 份")
            quantity = adjusted
        units_day = exec_day
        for order in batch:
            filled = order["projected_qty"]
            if filled is None or not isfinite(filled) or filled < 0 or (order["side"] == "SELL" and filled > quantity):
                quantity = None
                break
            quantity += filled if order["side"] == "BUY" else -filled
            note = _order_note(order)
            if note:
                notes.append(note)
        yield exec_day, quantity, notes
        if quantity is None:
            break


def _common_prices(conn, load_bars, code, anchor, actual, reference):
    day = actual.get("nav_date")
    if day and day == reference.get("nav_date"):
        for field, key in (("premium", "close"), ("historical_premium", "historical_close")):
            if all(quote.get(field) is not None and _positive(quote.get(key)) and _positive(quote.get("unit_nav"))
                   for quote in (actual, reference)):
                return day, actual[key], actual["unit_nav"], reference[key], reference["unit_nav"]
    if conn is None or load_bars is None or not day or not reference.get("nav_date"):
        return None
    last = min(day, reference["nav_date"], last_closed_session())
    dates = conn.execute(
        """SELECT held.as_of, held.unit_nav, benchmark.unit_nav
           FROM etf_nav held JOIN etf_nav benchmark ON held.as_of=benchmark.as_of
           WHERE held.code=? AND benchmark.code=? AND held.as_of<=?
             AND held.unit_nav>0 AND benchmark.unit_nav>0 ORDER BY held.as_of DESC LIMIT 30""",
        (code, anchor, last),
    ).fetchall()
    if not dates:
        return None
    latest, held_nav, benchmark_nav = dates[0]
    price = actual.get("close_by_date", {}).get(latest)
    benchmark = reference.get("close_by_date", {}).get(latest)
    if all(_positive(value) for value in (price, held_nav, benchmark, benchmark_nav)):
        return latest, price, held_nav, benchmark, benchmark_nav
    bars = load_bars({code, anchor}, date.fromisoformat(dates[-1][0]), date.fromisoformat(dates[0][0]))
    for stamp, unit, benchmark in dates:
        pair = bars.get(stamp, {})
        if _positive(unit) and _positive(benchmark) and all(
                _positive(pair.get(symbol, {}).get("volume")) and _positive(pair[symbol].get("close"))
                for symbol in (code, anchor)):
            return stamp, pair[code]["close"], unit, pair[anchor]["close"], benchmark
    return None


def _index_comparison(held, projected, benchmarks, quotes, splits, dates, conn, load_bars):
    lines = []
    for code, (anchor, index) in sorted(benchmarks.items()):
        quantity = held.get(code, 0)
        label = "实持" if quantity else "待买"
        pair = _common_prices(conn, load_bars, code, anchor, quotes.get(code, {}), quotes.get(anchor, {}))
        if not pair:
            lines.append(f"{index} {label} {code} 与回测标的 {anchor} 缺少同日折溢价，暂不比较。")
            continue
        day = pair[0]
        price, unit, benchmark, nav = (Decimal(str(value)) for value in pair[1:])
        ratio = benchmark / nav
        difference = price - unit * ratio
        events = splits.get(code, ())
        text = (f"{day} {index}，{label} {code} {price / unit - 1:+.2%}，回测标的 {anchor} {ratio - 1:+.2%}，"
                f"相差 {(price / unit - ratio) * 100:+.2f} 个百分点")
        if quantity:
            factor = split_factor(events, day, dates[code])
            if factor is None:
                text += "（份额日期缺失，金额待核）"
            else:
                text += f"（{_amount(quantity, difference / factor):+,.2f} 元）"
        if code in projected:
            exec_day, after = projected[code]
            change = difference / split_factor(events, day, exec_day) if after is not None else None
            text += f"，{exec_day} 待单预计成交后 {_impact(after, change)}"
        lines.append(text + "。")
    if lines:
        lines.insert(0, "同指数收盘折溢价对照（取最近共同日，负数表示实持或待买基金的溢价更低。"
                        "按相同净值金额试算价差，未扣费，不计入盈亏）")
    return lines


def _pending_nav_review(codes, quotes, order_codes):
    limit = Decimal(str(CROSS_BORDER_PREMIUM_BLOCK))
    lines = []
    pending = False
    for code in sorted(codes):
        quote = quotes.get(code, {})
        if quote.get("current_price") and _positive(quote.get("close")) and quote.get("premium") is None:
            price = Decimal(str(quote["close"]))
            minimum = (price / (1 + limit)).quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
            lines.append(f"{code} {quote['price_date']} 收盘 {price:.3f} 元，同日单位净值至少需 {minimum:.4f} 元。")
            pending = pending or code in order_codes
    if lines:
        note = "，待单不变" if pending else ""
        lines.insert(0, f"溢价不超过 {limit:.0%} 需要多少净值（按四位小数核对，实际净值待公布{note}）")
    return lines


def premium_review(positions, pending_orders, db_path=None, *, close_day="", gaps=(), conn=None, load_bars=None) -> str:
    held = {row["code"]: int(row["qty"]) for row in positions}
    order_codes = CROSS_BORDER_ETFS.intersection(row["code"] for row in pending_orders)
    codes = CROSS_BORDER_ETFS.intersection(held) | order_codes
    waiting = sorted(CROSS_BORDER_ETFS.intersection(gaps))
    pending = f"{'、'.join(waiting)} 等待行情或溢价恢复，待定目标份额未纳入试算。" if waiting else ""
    if not codes:
        return pending
    buying = {row["code"] for row in pending_orders
              if row["code"] in codes and row["side"] == "BUY" and _positive(row["projected_qty"])}
    benchmarks = {code: (anchor, index) for anchor, (index, choices) in EXPOSURES.items()
                  for code in choices if code in codes and code != anchor and (held.get(code, 0) > 0 or code in buying)}
    quotes, market_day = fetch_market_snapshots(codes | {anchor for anchor, _ in benchmarks.values()}, db_path=db_path)
    updated = {row["code"]: row.get("updated_day") for row in positions}
    dates = {code: updated.get(code) or close_day or market_day for code in codes}
    splits = split_events(codes)
    lines = []
    impacts = []
    projected = {}
    for code in sorted(codes):
        events = splits.get(code, ())
        quantity = held.get(code, 0)
        orders = [row for row in pending_orders if row["code"] == code]
        projections = list(_project_orders(orders, events, quantity, dates[code]))
        if projections:
            projected[code] = projections[-1][:2]
        quote = quotes.get(code, {})
        day = quote.get("nav_date")
        premium = quote.get("premium")
        close = quote.get("close")
        prefix = ""
        if premium is None:
            premium = quote.get("historical_premium")
            close = quote.get("historical_close")
        if not day or premium is None or not _positive(close) or not _positive(quote.get("unit_nav")):
            lines.append(f"{code} 缺少同日收盘价或单位净值，折溢价未知。")
            continue
        if quote.get("premium") is None:
            latest = market_day if market_day and market_day > day else "最新"
            prefix = f"{latest} 折溢价未知，历史参考为 "
        price = Decimal(str(close))
        spread_per_unit = Decimal(str(quote["unit_nav"])) - price
        spread = f"溢价 {premium:.2%}" if premium > 0 else f"折价 {-premium:.2%}" if premium < 0 else "平价"
        description = f"{code} {prefix}{day} 收盘{spread}，回到净值的价格变化 {spread_per_unit / price:+.2%}。"
        factor = split_factor(events, day, dates[code]) if quantity else Decimal(1)
        change = spread_per_unit / factor if factor is not None else None
        if factor is not None and factor != 1:
            description += f"已按 {dates[code]} 的拆分或合份比例换算。"
        current = _amount(quantity, change) if change is not None else None
        amounts = [f"现持 {_impact(quantity, change)}"]
        for exec_day, quantity, notes in projections:
            amounts.extend(notes)
            change = spread_per_unit / split_factor(events, day, exec_day) if quantity is not None else None
            amounts.append(f"{exec_day} 待单预计成交后 {_impact(quantity, change)}")
        if current is not None and quantity is not None:
            impacts.append((day, current, _amount(quantity, change)))
        lines.append(description + "，".join(amounts) + "。")
    if len(impacts) == len(codes) > 1 and len({item[0] for item in impacts}) == 1:
        total = f"按 {impacts[0][0]} 收盘试算，现持合计 {sum(item[1] for item in impacts):+,.2f} 元"
        if order_codes:
            total += f"，待单预计成交后合计 {sum(item[2] for item in impacts):+,.2f} 元"
        lines.insert(0, total + "。")
    title = "跨境基金从收盘价回到同日单位净值的市值变化（未扣费，不计入模拟盈亏）"
    if order_codes and close_day:
        title += f"\n待单份额按 {close_day} 收盘价及可用资金估算。"
    lines.extend(_index_comparison(held, projected, benchmarks, quotes, splits, dates, conn, load_bars))
    sections = [_pending_nav_review(codes, quotes, order_codes), [title, pending, *lines]]
    return "\n\n".join("\n".join(filter(None, section)) for section in sections if section)
