from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import sqlite3

from invest.app import kit
from invest.modules.data import get_security
from invest.modules.data.index_bars import load_index_daily
from invest.modules.data.bars import LISTED_FUND_DAILY
from invest.modules.data.multi_asset_nav import _last_market_day, _price_frame
from invest.modules.data.qdii_estimate import classify_qdii_proxy, estimate_qdii_batch, fetch_market_snapshot
from invest.modules.ledger import load_state
from invest.modules.portfolio import advanced
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB


ZERO = Decimal(0)
PERIODS = {"day": "最近一日", "week": "本周", "month": "本月", "year": "今年", "all": "可核算以来"}


class UnknownAccount(ValueError):
    pass


def money(value):
    return None if value is None else float(Decimal(value).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def total(values):
    values = list(values)
    return None if None in values else sum(values, ZERO)


def _parse_utc(stamp):
    if not stamp:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    if isinstance(stamp, str):
        stamp = datetime.fromisoformat(stamp)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=kit.BJ)
    return stamp.astimezone(timezone.utc)


def _start(state, imports):
    start = state.account.opening_as_of
    for lot in state.lots:
        if lot.origin == "OPENING":
            reference = lot.lot_id.removesuffix(":次日可卖")
            start = max(start, imports.get(reference) or lot.acquired_trading_date or state.account.opening_as_of)
    return start


def _read(accounts, end):
    with closing(sqlite3.connect(f"{ACCOUNTS_DB.as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        states = [load_state(conn, identity, advanced._rules()) for identity in accounts]
        imports = {}
        corrections = []
        # 保留每次已生效持仓快照的完整时间轴，支持用户反复截图导入/修改持仓而不重置历史收益
        snapshot_timeline = defaultdict(list)  # account_id -> [(day, utc_ts, row_id, sid, qty)]
        snapshot_sids = set()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='imports_row'").fetchone():
            for identity in accounts:
                for row_id, ref, raw, received in conn.execute(
                    "SELECT r.row_id, r.target_fact_ref, r.normalized_fields, b.received_at "
                    "FROM imports_row r JOIN imports_batch b USING(batch_id) "
                    "WHERE b.account_id=? AND b.statement_kind='POSITION_SNAPSHOT' AND r.row_status='APPLIED' "
                    "ORDER BY b.received_at, r.row_id",
                    (identity,),
                ):
                    fields = json.loads(raw)
                    ts_utc = _parse_utc(received)
                    day_str = fields.get("statement_as_of") or fields.get("trading_date")
                    snap_day = date.fromisoformat(day_str) if day_str else ts_utc.astimezone(kit.BJ).date()
                    imports[ref] = snap_day
                    if fields.get("position_edit"):
                        corrections.append(snap_day)
                    sid = fields.get("security_id")
                    if sid and fields.get("qty") is not None:
                        snapshot_timeline[identity].append((snap_day, ts_utc, row_id, sid, Decimal(str(fields["qty"]))))
                        snapshot_sids.add(sid)

    if snapshot_timeline:
        acct_firsts = {}
        for state in states:
            aid = state.account.account_id
            days_for_acct = [item[0] for item in snapshot_timeline.get(aid, ())]
            days_for_acct.extend(fill.trading_date for fill in state.fills)
            if days_for_acct:
                acct_firsts[aid] = min(days_for_acct)
            elif state.account.opening_cash or state.cash_movements or state.lots:
                acct_firsts[aid] = state.account.opening_as_of
        start = min(acct_firsts.values(), default=end)
        acct_starts = acct_firsts
    else:
        snapshot_dates = [_start(state, imports) for state in states if any(lot.origin == "OPENING" for lot in state.lots)]
        active_dates = [state.account.opening_as_of for state in states
                        if state.account.opening_cash or state.fills or state.cash_movements or state.lots]
        start = max(snapshot_dates + corrections) if snapshot_dates or corrections else min(active_dates, default=end)
        acct_starts = {state.account.account_id: _start(state, imports) for state in states}

    first = min(start, end) - timedelta(days=35)
    sessions = list(calendar.trading_days_between("SSE", first, end))
    ids = {lot.security_id for state in states for lot in state.lots}
    ids.update(fill.security_id for state in states for fill in state.fills)
    ids.update(item.security_id for state in states for item in state.receivables)
    ids.update(snapshot_sids)
    securities = {}
    quotes = {}
    for sid in sorted(ids):
        security = get_security(sid, end)
        securities[sid] = security
        kind = security["instrument_type"]
        if kind not in advanced.FRACTIONAL_TYPES and kind not in LISTED_FUND_DAILY and not kind.startswith("ETF") and kind != "STOCK":
            quotes[sid] = {}
            continue
        frame, column = _price_frame(security, first, end)
        quotes[sid] = {
            day: (Decimal(str(price)), bool("source" in frame and frame.at[day, "source"] == "ETF_518880_PROXY"))
            for day, price in frame[column].dropna().items() if price > 0
        }
    index = load_index_daily("000300", first, end)
    bench = {row.trading_date: float(row.close) for row in index.itertuples() if row.close > 0}
    return states, start, sessions, securities, quotes, bench, acct_starts, dict(snapshot_timeline)


def _period_start(sessions, start, period):
    end = sessions[-1]
    if period == "all":
        return start
    cutoff = {"day": end, "week": end - timedelta(days=end.weekday()), "month": end.replace(day=1),
              "year": end.replace(month=1, day=1)}[period]
    return max(start, sessions[max(0, bisect_right(sessions, cutoff - timedelta(days=1)) - 1)])


def _bonus_day(lot):
    return lot.acquired_trading_date or date.fromisoformat(lot.lot_id.split(":", 2)[1])


def _bonus_costs(state, fees):
    adjusted, sold = {}, {}
    for sid in {lot.security_id for lot in state.lots if lot.origin == "BONUS"}:
        lots = [lot for lot in state.lots if lot.security_id == sid]
        opening = {lot.lot_id for lot in lots if lot.origin == "OPENING"}
        released = [sale for sale in state.lot_close_allocations if sale.lot_id in opening]
        qty = sum(lot.qty_remaining for lot in lots if lot.lot_id in opening) + sum(sale.qty for sale in released)
        basis = total([lot.cost_basis if lot.basis_status == "CONFIRMED" else None
                       for lot in lots if lot.lot_id in opening] + [sale.cost_released for sale in released])
        actions = [(_bonus_day(lot), 0, lot) for lot in lots if lot.origin == "BONUS"]
        actions.extend((fill.trading_date, 1, fill) for fill in state.fills if fill.security_id == sid)
        for _, trade, item in sorted(actions, key=lambda action: action[:2]):
            if not trade:
                qty += item.qty_remaining + sum(sale.qty for sale in state.lot_close_allocations if sale.lot_id == item.lot_id)
            elif item.side == "BUY":
                qty += item.qty
                if basis is not None:
                    basis += item.price * item.qty + fees[item.fill_id]
            else:
                cost = basis * item.qty / qty if basis is not None and qty >= item.qty > 0 else None
                sold[item.fill_id] = cost
                qty -= item.qty
                basis = ZERO if not qty else basis - cost if cost is not None else None
        adjusted[sid] = basis
    return adjusted, sold


def _ledger(states):
    positions, costs, cash_changes, outside, income, charges, realized = (Counter() for _ in range(7))
    events = defaultdict(Counter)
    cost_events = defaultdict(dict)
    by_asset = defaultdict(Counter)
    problems = set()
    pending = Counter()
    sales = Counter()
    estimated = set()
    deposits = Counter()
    trade_days = Counter()
    for state in states:
        identity = state.account.account_id
        if any(fill.trading_date < state.account.opening_as_of for fill in state.fills):
            problems.add("存在早于建账日期的成交，请核对建账时间")
        cash_changes[state.account.opening_as_of] += state.account.opening_cash
        outside[state.account.opening_as_of] += state.account.opening_cash
        deposits[state.account.opening_as_of] += max(ZERO, state.account.opening_cash)
        released = defaultdict(list)
        closed = Counter()
        for sale in state.lot_close_allocations:
            released[sale.fill_id].append(sale.cost_released)
            closed[sale.lot_id] += sale.qty
        for lot in state.lots:
            key = (identity, lot.security_id)
            positions[key] += lot.qty_remaining
            if lot.qty_remaining:
                if lot.basis_status != "CONFIRMED" or lot.cost_basis is None:
                    costs[key] = None
                elif costs[key] is not None:
                    costs[key] += lot.cost_basis
            if lot.origin == "BONUS":
                bday = _bonus_day(lot)
                events[bday][key] += lot.qty_remaining + closed[lot.lot_id]
                cost_events[bday][key] = None
        fees = Counter()
        for reference, fee in state.fee_items:
            fees[reference] += fee.amount
            if fee.amount_kind == "ESTIMATED":
                estimated.add((identity, reference))
        adjusted, sold = _bonus_costs(state, fees)
        for sid, basis in adjusted.items():
            costs[identity, sid] = basis
        for fill in state.fills:
            key = (identity, fill.security_id)
            day = fill.trading_date
            trade_days[day] += 1
            quantity = fill.qty if fill.side == "BUY" else -fill.qty
            events[day][key] += quantity
            by_asset[day][key] -= quantity * fill.price + fees[fill.fill_id]
            if fill.side == "BUY":
                delta_c = fill.qty * fill.price + fees[fill.fill_id]
                prev_c = cost_events[day].get(key, ZERO)
                cost_events[day][key] = None if prev_c is None else prev_c + delta_c
            if fill.side == "SELL":
                sales[day] += 1
                basis = total(released[fill.fill_id]) if released[fill.fill_id] else None
                basis = sold.get(fill.fill_id, basis)
                if basis is None:
                    realized[day] = None
                    cost_events[day][key] = None
                else:
                    if realized[day] is not None:
                        realized[day] += fill.qty * fill.price - fees[fill.fill_id] - basis
                    prev_c = cost_events[day].get(key, ZERO)
                    cost_events[day][key] = None if prev_c is None else prev_c - basis
        refs = {item.ref: item for item in state.receivables}
        assets = {fill.fill_id: fill.security_id for fill in state.fills}
        assets.update({ref: item.security_id for ref, item in refs.items()})
        assets.update({lot.security_id: lot.security_id for lot in state.lots})
        settled = set()
        for item in state.receivables:
            pending[item.ex_date] += item.amount
            income[item.ex_date] += item.amount
            by_asset[item.ex_date][identity, item.security_id] += item.amount
        for movement in state.cash_movements:
            day, amount, kind = movement.effective_date, movement.signed_amount, movement.movement_type
            cash_changes[day] += amount
            if kind in advanced.EXTERNAL:
                outside[day] += amount
                deposits[day] += max(ZERO, amount)
            elif kind in ("DIVIDEND", "DIVIDEND_TAX"):
                if kind == "DIVIDEND" and movement.ref in refs and movement.ref not in settled:
                    pending[day] -= refs[movement.ref].amount
                    amount -= refs[movement.ref].amount
                    settled.add(movement.ref)
                income[day] += amount
                if movement.ref in assets:
                    by_asset[day][identity, assets[movement.ref]] += amount
            elif kind == "FEE":
                charges[day] -= amount
            elif kind not in advanced.INTERNAL:
                problems.add("有未分类资金变动")
        if state.account.opening_cash + sum((item.signed_amount for item in state.cash_movements), ZERO) != state.cash:
            problems.add("账本余额与现金流水不一致")
        if any(item.settled and not any(move.ref == item.ref and move.movement_type == "DIVIDEND"
                                        for move in state.cash_movements) for item in state.receivables):
            problems.add("有已结算分红未找到到账流水")
    return (positions, costs, cash_changes, outside, income, charges, realized, events, cost_events, by_asset, pending,
            sales, estimated, sorted(problems), deposits, trade_days)


def calculate(states, start, sessions, securities, quotes, bench, names, period="all", acct_starts=None,
              snapshot_timeline=None):
    end = sessions[-1]
    timeline_by_acct = snapshot_timeline or {}
    has_timeline = bool(timeline_by_acct)
    snapshot = has_timeline or any(lot.origin == "OPENING" for state in states for lot in state.lots) or any(
        start > state.account.opening_as_of for state in states if state.lots or state.fills)
    initial = sessions[bisect_right(sessions, start) - 1] if sessions[0] <= start <= end else None
    if initial is None:
        if acct_starts and len(states) > 1:
            late = [names.get(aid, aid) for aid, dt in acct_starts.items() if dt > end]
            ready = [names.get(aid, aid) for aid, dt in acct_starts.items() if dt <= end]
            if late and ready:
                return {
                    "reason": (f"{'、'.join(late)} 在 {start} 有最新持仓快照或修正，尚无当日收盘价，合并收益需等今日收盘后核算；"
                               f"可先点上方切换查看 {'、'.join(ready)} 截至 {end} 的已收盘收益。"),
                    "end": end,
                }
        return {"reason": f"最新持仓快照日（{start}）尚无对应收盘价（当前最新收盘 {end}），请在今日收盘后查看。", "end": end}
    if not snapshot:
        start = min((state.account.opening_as_of for state in states if state.account.opening_cash
                     or state.fills or state.cash_movements or state.lots), default=start)
        initial = next(day for day in sessions if day >= start)
        initial = sessions[max(0, sessions.index(initial) - 1)]
    first = _period_start(sessions, initial, period)
    (positions, costs, cash_changes, outside, income, charges, realized, events, cost_events, by_asset, pending,
     sales, estimated, problems, deposits, trade_days) = _ledger(states)
    if problems:
        return {"reason": "；".join(problems), "end": end}

    # 为有持仓快照时间轴的账户构建按真实时间戳排序的事件流（SNAP / FILL / BONUS），实现快照连续不断流
    timeline_accts = {state.account.account_id for state in states if timeline_by_acct.get(state.account.account_id)}
    replay_events = defaultdict(list)  # day -> [(utc_ts, prio, seq, kind, key, val)]
    post_end_snaps = 0
    post_end_snap_keys = set()
    for state in states:
        aid = state.account.account_id
        if aid not in timeline_accts:
            continue
        for snap_day, ts_utc, row_id, sid, qty in timeline_by_acct[aid]:
            key = (aid, sid)
            replay_events[snap_day].append((ts_utc, 0, row_id, "SNAP", key, qty))
            if snap_day > end:
                post_end_snaps += 1
                post_end_snap_keys.add(key)
        for idx, fill in enumerate(state.fills):
            ts_utc = _parse_utc(fill.executed_at)
            delta = fill.qty if fill.side == "BUY" else -fill.qty
            replay_events[fill.trading_date].append((ts_utc, 1, idx, "FILL", (aid, fill.security_id), delta))
        closed_bonus = Counter()
        for sale in state.lot_close_allocations:
            closed_bonus[sale.lot_id] += sale.qty
        for idx, lot in enumerate(state.lots):
            if lot.origin == "BONUS":
                bday = _bonus_day(lot)
                replay_events[bday].append((datetime.combine(bday, datetime.min.time(), tzinfo=timezone.utc),
                                            0, idx, "FILL", (aid, lot.security_id),
                                            lot.qty_remaining + closed_bonus[lot.lot_id]))

    keys = (set(positions)
            | {key for changes in events.values() for key in changes}
            | {key for changes in by_asset.values() for key in changes}
            | {item[4] for items in replay_events.values() for item in items})
    quantities = Counter()
    for key, qty in positions.items():
        if key[0] not in timeline_accts:
            quantities[key] = qty
    for day, changes in events.items():
        if day > first:
            for key, delta in changes.items():
                if key[0] not in timeline_accts:
                    quantities[key] -= delta
    for day in sorted(replay_events):
        if day <= first:
            for _, _, _, kind, key, val in sorted(replay_events[day]):
                if kind == "SNAP":
                    quantities[key] = val
                else:
                    quantities[key] += val

    # 精确回溯 end 之后（例如今天盘中）成交对持仓成本的影响，不再因今天卖出把昨日收盘成本整户置空
    for day, c_changes in cost_events.items():
        if day > end:
            for key, delta_c in c_changes.items():
                base_c = costs[key] if key in costs else ZERO
                if delta_c is None or base_c is None:
                    costs[key] = None
                else:
                    costs[key] = base_c - delta_c
    for key in post_end_snap_keys:
        costs[key] = None
    pending_today_trades = sum(cnt for day, cnt in trade_days.items() if day > end) + post_end_snaps
    stamps = {sid: sorted(prices) for sid, prices in quotes.items()}
    ex_dates = defaultdict(list)
    for state in states:
        for lot in state.lots:
            if lot.origin == "BONUS":
                ex_dates[lot.security_id].append(_bonus_day(lot))
        for item in state.receivables:
            ex_dates[item.security_id].append(item.ex_date)
    def mark(sid, day):
        pos = bisect_right(stamps[sid], day) - 1
        if pos < 0:
            return None, None, False
        stamp = stamps[sid][pos]
        value, proxy = quotes[sid][stamp]
        if bisect_right(sessions, day) - bisect_right(sessions, stamp) > 10 or any(stamp < ex <= day for ex in ex_dates[sid]):
            value = None
        return value, stamp, proxy

    cash = sum((value for day, value in cash_changes.items() if day <= first), ZERO)
    due = sum((value for day, value in pending.items() if day <= first), ZERO)
    previous = None
    prior_values = {}
    contribution = Counter()
    touched = set()
    path = []
    unit, peak, drawdown = 1., 1., 0.
    anchor = bench.get(first)
    previous_day = first
    total_flow = ZERO
    missing = set()
    for day in sessions[sessions.index(first):]:
        flow = ZERO
        deposit = ZERO
        trades = Counter()
        snap_deltas = Counter()
        for offset in range(1, (day - previous_day).days + 1):
            event_day = previous_day + timedelta(days=offset)
            cash += cash_changes[event_day]
            due += pending[event_day]
            flow += outside[event_day]
            deposit += deposits[event_day]
            for key, delta in events.get(event_day, {}).items():
                if key[0] not in timeline_accts:
                    quantities[key] += delta
            for _, _, _, kind, key, val in sorted(replay_events.get(event_day, ())):
                if kind == "SNAP":
                    snap_deltas[key] += val - quantities[key]
                    quantities[key] = val
                else:
                    quantities[key] += val
            trades.update(by_asset.get(event_day, {}))
        values, marks = {}, {}
        stale = set()
        snap_flow = ZERO
        snap_flow_by_key = Counter()
        for key in keys:
            price, stamp, proxy = mark(key[1], day)
            marks[key] = price, stamp, proxy
            qty = quantities[key]
            if qty < 0:
                return {"reason": "持仓批次与历史成交数量不一致，暂不能核算。", "end": end}
            if qty and price is None:
                missing.add(securities[key[1]]["code"])
            if qty and (stamp != day or proxy):
                stale.add(key)
            values[key] = qty * price if qty and price is not None else ZERO if not qty else None
            dq_snap = snap_deltas[key]
            if dq_snap:
                if price is None:
                    missing.add(securities[key[1]]["code"])
                else:
                    sf = dq_snap * price
                    snap_flow += sf
                    snap_flow_by_key[key] += sf
        day_flow = flow + snap_flow
        total_flow += day_flow
        market = total(values.values())
        equity = cash + due + market if market is not None else None
        profit = equity - previous - day_flow if previous is not None and equity is not None else None
        base = (previous or ZERO) + (max(ZERO, day_flow) if snap_deltas else deposit)
        rate = float(profit / base) if profit is not None and base > 0 else None
        if rate is not None and rate < -1:
            rate = None
        if day != first:
            if rate is not None and unit is not None and unit > 0:
                unit *= 1 + rate
                peak = max(peak, unit)
                drawdown = max(drawdown, 1 - unit / peak)
            elif profit != ZERO:
                unit = None
        daily = {}
        for key, value in values.items():
            if quantities[key] or key in trades or snap_deltas[key]:
                touched.add(key)
            if day != first and value is not None and prior_values[key] is not None:
                change = value - prior_values[key] + trades[key] - snap_flow_by_key[key]
                contribution[key] += change
                if key not in stale:
                    daily[key] = change
        if day == first:
            opening = equity
        cumulative = equity - opening - total_flow if equity is not None and opening is not None else None
        unpriced_day = stale and not daily and not profit and not any(
            value for key, value in values.items() if key not in stale)
        path.append(dict(day=day, equity=money(equity), flow=money(day_flow),
                         profit=None if unpriced_day else money(profit), rate=None if unpriced_day else rate,
                         cumulative=money(cumulative), twr=unit-1 if unit is not None else None,
                         benchmark=bench[day]/anchor-1 if anchor and day in bench else None, delayed=len(stale)))
        previous, previous_day, prior_values = equity, day, values
    rows = []
    observed = len(path) > 1
    for key in sorted(touched):
        identity, sid = key
        sec = securities[sid]
        value, cost = values[key], costs[key]
        price, stamp, proxy = marks[key]
        floating = value - cost if cost is not None and value is not None and quantities[key] else None
        rows.append(dict(account=names[identity], account_id=identity, sid=sid, code=sec["code"], name=sec["name"],
                         kind=sec["instrument_type"], qty=float(quantities[key]), price=float(price) if price else None,
                         price_day=stamp, proxy=proxy, delayed=key in stale, value=money(value), cost=money(cost),
                         floating=money(floating), floating_rate=float(floating/cost) if floating is not None and cost>0 else None,
                         daily=money(daily.get(key)), daily_estimated=False, est_nav=None, est_tag=None, est_basis=None,
                         contribution=money(contribution[key]) if observed and not missing
                         and (not quantities[key] or stamp > first or contribution[key]) else None))

    # 对净值滞后的场外海外 QDII 基金叠加隔夜指数+汇率估算，补齐“最近一日”参考盈亏（避免整列空白 —）
    qdii_inputs = [
        (r["code"], r["name"], r["price"], r["price_day"])
        for r in rows
        if r["kind"] == "OTC_FUND" and r["delayed"] and r["qty"] > 0 and r["price"] is not None and r["price_day"] is not None
    ]
    qdii_est_map = {}
    if qdii_inputs:
        try:
            qdii_est_map = estimate_qdii_batch(qdii_inputs)
        except Exception:
            qdii_est_map = {}
    qdii_est_daily_sum = 0.0
    qdii_estimated_count = 0
    fx_series = None
    for r in rows:
        if r["kind"] == "OTC_FUND" and r["delayed"] and r["qty"] > 0 and r["price_day"] is not None:
            est = qdii_est_map.get((r["code"], r["price_day"]))
            if est is not None:
                est_daily_pnl = round(float(est.est_nav - est.prev_nav) * r["qty"], 2)
                r["daily"] = est_daily_pnl
                r["daily_estimated"] = True
                r["est_nav"] = round(float(est.est_nav), 4)
                r["est_tag"] = est.short_tag
                r["est_basis"] = est.basis_text
                qdii_est_daily_sum += est_daily_pnl
                qdii_estimated_count += 1
            else:
                spec = classify_qdii_proxy(r["code"], r["name"])
                if spec is not None and r["price"] is not None:
                    # 海外休市日（如圣诞/感恩节）：海外指数无新收盘，仅按汇率变动或休市持平给出明确参考估算
                    fx_ret = 0.0
                    if spec.fx_symbol:
                        if fx_series is None:
                            try:
                                fx_series = fetch_market_snapshot({spec.fx_symbol}).get(spec.fx_symbol, {})
                            except Exception:
                                fx_series = {}
                        fx_prev = fx_series.get(r["price_day"])
                        fx_end = fx_series.get(end)
                        if fx_prev and fx_end and fx_prev > 0:
                            fx_ret = (fx_end / fx_prev - 1.0) * (-1.0 if spec.fx_invert else 1.0)
                    est_daily_pnl = round(float(r["price"]) * float(r["qty"]) * fx_ret, 2)
                    r["daily"] = est_daily_pnl
                    r["daily_estimated"] = True
                    r["est_nav"] = round(float(r["price"]) * (1.0 + fx_ret), 4)
                    mmdd = end.strftime("%m-%d")
                    if abs(fx_ret) > 1e-6:
                        r["est_tag"] = f"估 {mmdd} · 海外休市/仅计汇率"
                        r["est_basis"] = f"{mmdd} 海外股市休市，仅按人民币汇率变动（{fx_ret:+.2%}）参考估算"
                    else:
                        r["est_tag"] = f"{mmdd} 海外休市 · 净值持平"
                        r["est_basis"] = f"{mmdd} 海外股市休市，沿用 {r['price_day']} 净值"
                    qdii_est_daily_sum += est_daily_pnl
                    qdii_estimated_count += 1
    qdii_est_daily_sum = round(qdii_est_daily_sum, 2)
    base_daily = path[-1]["profit"]
    daily_with_est = round(float(base_daily or 0.0) + qdii_est_daily_sum, 2) if qdii_estimated_count else base_daily
    daily_rate_with_est = path[-1]["rate"]
    equity_with_est = money(equity)
    profit_with_est = money(cumulative) if (observed and cumulative is not None and not missing) else None
    twr_with_est = path[-1]["twr"] if (observed and cumulative is not None and not missing) else None
    if qdii_estimated_count and len(path) >= 2:
        prev_eq = float(path[-2].get("equity") or 0.0)
        flow_today = float(path[-1].get("flow") or 0.0)
        # 用上一交易日已确认总资产 + 今日净转入 + 今日含 QDII 暂估盈亏，保证同表相邻两行加减严丝合缝
        equity_with_est = round(prev_eq + flow_today + float(daily_with_est or 0.0), 2)
        prev_cum = path[-2].get("cumulative")
        if prev_cum is not None and daily_with_est is not None:
            profit_with_est = round(float(prev_cum) + float(daily_with_est), 2)
        elif path[-1].get("cumulative") is not None:
            profit_with_est = round(float(path[-1]["cumulative"]) + qdii_est_daily_sum, 2)
        denom = prev_eq + max(0.0, flow_today)
        if denom > 0 and daily_with_est is not None:
            daily_rate_with_est = round(daily_with_est / denom, 6)
            prev_twr = path[-2].get("twr")
            if prev_twr is not None:
                twr_with_est = round((1.0 + float(prev_twr)) * (1.0 + daily_rate_with_est) - 1.0, 6)
        path[-1]["profit_with_est"] = daily_with_est
        path[-1]["rate_with_est"] = daily_rate_with_est
        path[-1]["equity_with_est"] = equity_with_est
        path[-1]["cumulative_with_est"] = profit_with_est
        path[-1]["twr_with_est"] = twr_with_est
        path[-1]["qdii_est_sum"] = qdii_est_daily_sum

    rows.sort(key=lambda item: -abs(item["contribution"] or item["floating"] or 0))
    basis = total(costs[key] for key in keys if quantities[key])
    floating = market - basis if market is not None and basis is not None else None
    def interval(entries):
        return total(value for day, value in entries.items() if first < day <= end)

    has_observation = observed and cumulative is not None and not missing and any(
        point["profit"] is not None for point in path[1:])
    return dict(start=first, end=end, since=initial, snapshot=snapshot, period=period, history=path,
                opening=money(opening), equity=money(equity), equity_with_est=equity_with_est,
                market=money(market), cash=money(cash), due=money(due),
                cost=money(basis), floating=money(floating), floating_rate=float(floating/basis) if floating is not None and basis>0 else None,
                daily=path[-1]["profit"], daily_rate=daily_rate_with_est if qdii_estimated_count else path[-1]["rate"],
                qdii_estimated_count=qdii_estimated_count,
                qdii_est_daily_sum=qdii_est_daily_sum if qdii_estimated_count else None,
                daily_with_est=daily_with_est,
                profit=money(cumulative) if has_observation else None,
                profit_with_est=profit_with_est if has_observation else None,
                twr=path[-1]["twr"] if has_observation else None,
                twr_with_est=twr_with_est if has_observation else None,
                benchmark=path[-1]["benchmark"] if observed else None,
                drawdown=drawdown if has_observation and unit is not None else None, flows=money(total_flow),
                realized=money(interval(realized)) if observed else None, sales=int(interval(sales)), fees=money(interval(charges)),
                income=money(interval(income)), estimated=bool(estimated), delayed=len(stale), missing=sorted(missing),
                count=sum(qty>0 for qty in quantities.values()), rows=rows,
                other=money(cumulative-sum(contribution.values(), ZERO)) if has_observation else None,
                partial=any(point["delayed"] for point in path),
                pending_today_trades=int(pending_today_trades))


def _build_gap_attribution(res: dict) -> dict | None:
    """对比实盘与现役默认主力模拟盘（PORT:fund_bg_pub12_iv20）的重叠期收益，拆解差距来源。"""
    history = res.get("history") or []
    rows = res.get("rows") or []
    if not history or not BUSINESS_DB.exists():
        return None
    try:
        with closing(sqlite3.connect(f"{BUSINESS_DB.as_uri()}?mode=ro", uri=True)) as conn:
            p_rows = conn.execute(
                "SELECT trading_date, nav FROM port_paper_nav "
                "WHERE account_id='PORT:fund_bg_pub12_iv20' ORDER BY trading_date"
            ).fetchall()
    except Exception:
        return None
    if len(p_rows) < 2:
        return None

    paper_map = {str(d): float(v) for d, v in p_rows if v and float(v) > 0}
    real_map = {str(pt["day"]): pt.get("twr") for pt in history if pt.get("twr") is not None}
    overlap_days = sorted(d for d in real_map if d in paper_map)
    overlap_start = overlap_days[0] if len(overlap_days) >= 2 else None
    overlap_end = overlap_days[-1] if len(overlap_days) >= 2 else None
    paper_ret = None
    real_ret = None
    gap_pp = None
    if overlap_start and overlap_end:
        p0, p1 = paper_map[overlap_start], paper_map[overlap_end]
        r0, r1 = real_map[overlap_start], real_map[overlap_end]
        if p0 > 0 and r0 is not None and r1 is not None and (1.0 + r0) > 0:
            paper_ret = p1 / p0 - 1.0
            real_ret = (1.0 + r1) / (1.0 + r0) - 1.0
            gap_pp = round((real_ret - paper_ret) * 100.0, 2)

    equity = float(res.get("equity") or 0.0)
    cash = float(res.get("cash") or 0.0)
    cash_pct = round(cash / equity * 100.0, 1) if equity > 0 else 0.0
    otc_mv = sum(float(r.get("value") or 0.0) for r in rows if r.get("kind") == "OTC_FUND" and r.get("qty"))
    gold_mv = sum(float(r.get("value") or 0.0) for r in rows if r.get("kind") == "GOLD_ACCUM" and r.get("qty"))
    etf_stock_mv = sum(float(r.get("value") or 0.0) for r in rows if r.get("kind") in ("STOCK", "ETF") and r.get("qty"))

    # 成本拖累 Top 3（建账前已形成的持仓浮亏，与区间净收益分开说明）
    cost_drags = sorted(
        [r for r in rows if r.get("floating") is not None and float(r["floating"]) < 0 and r.get("qty")],
        key=lambda x: float(x["floating"]),
    )[:3]
    top_pos = sorted(
        [r for r in rows if r.get("contribution") is not None and float(r["contribution"]) > 0],
        key=lambda x: -float(x["contribution"]),
    )[:3]
    top_neg = sorted(
        [r for r in rows if r.get("contribution") is not None and float(r["contribution"]) < 0],
        key=lambda x: float(x["contribution"]),
    )[:3]

    reasons: list[str] = []
    if equity > 0 and otc_mv / equity >= 0.15:
        reasons.append(f"场外基金占总资产 {otc_mv / equity * 100:.1f}%（净值普遍晚 1～2 天，且含 486002 / 021277 / 006373 等历史遗留主动 QDII，未按目标方案清仓换仓）")
    if equity > 0 and cash_pct >= 10.0:
        reasons.append(f"现金占比 {cash_pct:.1f}%（含海外美股 ETF 溢价超过 5% 门禁暂停买入的待配预算，牛市阶段相对满仓回测会拉低仓位弹性）")
    if cost_drags:
        drag_txt = "、".join(f"{r['name']}（浮亏 {r['floating']:+,.0f} 元）" for r in cost_drags[:2])
        reasons.append(f"历史持仓成本拖累集中在 {drag_txt}，该部分为建账前浮亏，不代表近期调仓跑输")
    reasons.append("相对长期历史回测的差异主要来自三项：实盘保留既有场外老仓、海外 ETF 溢价超 5% 门禁暂缓补仓留现、以及小资金整手取整与分批调仓节奏")

    return {
        "paper_name": "默认主力模拟盘（进攻门控 · 隐波20精选12）",
        "overlap_start": overlap_start,
        "overlap_end": overlap_end,
        "overlap_days": len(overlap_days),
        "paper_ret": paper_ret,
        "real_ret": real_ret,
        "gap_pp": gap_pp,
        "cash_pct": cash_pct,
        "otc_pct": round(otc_mv / equity * 100.0, 1) if equity > 0 else 0.0,
        "gold_pct": round(gold_mv / equity * 100.0, 1) if equity > 0 else 0.0,
        "stock_etf_pct": round(etf_stock_mv / equity * 100.0, 1) if equity > 0 else 0.0,
        "cost_drags": [{"code": r["code"], "name": r["name"], "floating": r["floating"], "floating_rate": r["floating_rate"]} for r in cost_drags],
        "top_pos": [{"code": r["code"], "name": r["name"], "contribution": r["contribution"]} for r in top_pos],
        "top_neg": [{"code": r["code"], "name": r["name"], "contribution": r["contribution"]} for r in top_neg],
        "reasons": reasons,
    }


def report(account, period):
    accounts = {identity: name for identity, kind, _, name in advanced.list_accounts()[0] if kind == "REAL"}
    scope = account or "ALL_REAL"
    if scope != "ALL_REAL" and scope not in accounts:
        raise UnknownAccount(scope)
    counts = Counter(accounts.values())
    accounts = {identity: name if counts[name] == 1 else f"{name} · {identity}" for identity, name in accounts.items()}
    options = [{"id": identity, "name": name} for identity, name in accounts.items()]
    if not accounts:
        return dict(options=[], account=scope, reason="还没有实盘账户。导入持仓后可查看收益。")
    selected = tuple(accounts) if scope == "ALL_REAL" else (scope,)
    now = datetime.now(kit.BJ)
    end = _last_market_day("SSE", now)
    signature = (kit.db_sig(ACCOUNTS_DB), selected, end, int(now.timestamp()//60))
    inputs = kit.cached_sig(("live-returns-v3", scope), signature, lambda: _read(selected, end))
    states, start, sessions, securities, quotes, bench, acct_starts, snapshot_timeline = inputs
    res = calculate(
        states, start, sessions, securities, quotes, bench, accounts, period,
        acct_starts=acct_starts, snapshot_timeline=snapshot_timeline,
    )
    if "reason" not in res:
        res["gap_attribution"] = _build_gap_attribution(res)
    return dict(options=options, account=scope, **res)
