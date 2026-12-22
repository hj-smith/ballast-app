"""策略执行沙盘、计划和参考提醒。"""
from calendar import monthrange
from contextlib import closing, contextmanager
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from functools import lru_cache
from math import exp, expm1
import json
import operator
import sqlite3
from uuid import uuid4

import numpy as np
import pandas as pd

from invest.app import kit
from invest.modules.data import risk_status_on
from invest.modules.data.bars import load_daily
from invest.modules.data.financials import load_financials
from invest.modules.data.index_bars import load_index_daily
from invest.modules.ledger import BrokerProfile, Fill, compute_fees, sellable_qty
from invest.modules.ledger.store import load_state
from invest.modules.screening.features import _wilder_rsi, ex_date_factors
from invest.platform import calendar as exchange_calendar
from invest.platform.runtime.paths import ACCOUNTS_DB
from . import store
from .matcher import _delisting_day
from .strategy import Policy, _rulebook, paper_create

RULE_IDS = (
    "trend_breakout@1", "support_pullback@1", "turtle_breakout@1", "main_wave@1",
    "bottom_first_limit@1", "dragon_pullback@1", "oversold_reversal@1", "value_dip@1",
)
TABLES = {
    "conditions": "exec_condition_order", "grids": "exec_grid_plan", "dca": "exec_dca_plan",
    "ipo": "exec_ipo_reminder", "alerts": "exec_multi_alert",
}


@contextmanager
def database():
    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn, conn:
        for table in TABLES.values():
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, payload TEXT NOT NULL, deleted_at TEXT)")
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if "deleted_at" not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN deleted_at TEXT")
        conn.execute("""CREATE TABLE IF NOT EXISTS exec_alert_log (
            alert_id TEXT NOT NULL, security_id TEXT NOT NULL, trading_day TEXT NOT NULL,
            payload TEXT NOT NULL, PRIMARY KEY (alert_id, security_id, trading_day))""")
        yield conn


def save(kind, payload, identity=None):
    identity = identity or uuid4().hex
    with database() as conn:
        conn.execute(
            f"INSERT INTO {TABLES[kind]} (id, payload, deleted_at) VALUES (?,?,NULL) ON CONFLICT(id) "
            "DO UPDATE SET payload=excluded.payload, deleted_at=NULL",
            (identity, store.to_json(payload)),
        )
    return {**payload, "id": identity}


def records(kind, identity=None, *, include_deleted=False):
    with database() as conn:
        table = TABLES[kind]
        if identity:
            where = "WHERE id=?" if include_deleted else "WHERE id=? AND deleted_at IS NULL"
            rows = conn.execute(f"SELECT id,payload,deleted_at FROM {table} {where}", (identity,))
        else:
            where = "" if include_deleted else "WHERE deleted_at IS NULL"
            rows = conn.execute(f"SELECT id,payload,deleted_at FROM {table} {where} ORDER BY rowid DESC")
        out = []
        for key, payload, deleted_at in rows:
            item = {**json.loads(payload), "id": key}
            if deleted_at is not None:
                item["deleted_at"] = deleted_at
            out.append(item)
        return out


def remove(kind, identity):
    now_iso = datetime.now(kit.BJ).isoformat(timespec="seconds")
    with database() as conn:
        conn.execute(f"UPDATE {TABLES[kind]} SET deleted_at=? WHERE id=?", (now_iso, identity))


def restore(kind, identity):
    with database() as conn:
        conn.execute(f"UPDATE {TABLES[kind]} SET deleted_at=NULL WHERE id=?", (identity,))


def create_account(name, cash, day):
    return {"account_id": paper_create(name, Policy(opening_cash=cash), RULE_IDS, day), "rule_ids": RULE_IDS}


def sandbox_order(account_id, sec, side, price, qty, day, bars):
    with closing(store.connect()) as conn:
        row = conn.execute("SELECT account_type FROM ledger_account WHERE account_id=?", (account_id,)).fetchone()
        if not row or row[0] != "PAPER":
            return {"status": "REJECTED", "reason": "请选择模拟账户"}
        state = load_state(conn, account_id, _rulebook())

    def reject(reason):
        return {"status": "REJECTED", "reason": reason, "trading_date": day}

    if qty < 100 or qty % 100:
        return reject("沙盘每笔须为 100 股或 100 份的整数倍")
    if day < state.as_of:
        return reject(f"账户快照日期为 {state.as_of}，不能用该快照回推更早的订单")
    if bars.empty or bars.iloc[-1].trading_date != day or bars.iloc[-1].volume <= 0:
        return reject("当日没有可交易日线")
    sid, exchange, board = (sec[k] for k in ("security_id", "exchange", "board"))
    rules = state.rules
    instrument = rules.rule_instrument_type(sid, exchange, sec["code"], sec["instrument_type"], day)
    quantity = rules.quantity_rule(exchange, board, instrument, day)
    if quantity is None:
        return reject("缺少申报数量和报价档位规则")
    prefix = side.lower()
    minimum, step = quantity[f"{prefix}_min_qty"], quantity[f"{prefix}_step_qty"]
    if minimum is None or not step or qty < minimum or (qty - minimum) % step:
        return reject("数量不符合该证券申报起点或步长")
    if quantity["max_order_qty"] and qty > quantity["max_order_qty"]:
        return reject("数量超过单笔申报上限")
    tick = quantity["price_tick"]
    if price % tick:
        return reject(f"价格须按最小变动单位 {tick} 报价")
    listed = sec["list_date"]
    listing_session = (len(exchange_calendar.trading_days_between(exchange, listed.date(), day))
                       if pd.notna(listed) and (day - listed.date()).days < 20 else None)
    risk = risk_status_on(sid, day)
    band = rules.limit_band(exchange, board, instrument, risk or "NORMAL", day, listing_session,
                            limit_20pct=instrument == "ETF_20PCT_LIST", delisting_day=_delisting_day(sid, day, exchange))
    bar = bars.iloc[-1]
    if band["status"] == "UNKNOWN":
        return reject("缺少当日涨跌停规则")
    if band["status"] == "LIMITED":
        if len(bars) < 2:
            return reject("缺少昨收或除权参考价")
        reference = Decimal(str(bar.reference))
        upper = max(reference + tick, _tick(reference * (1 + band["up_ratio"]), tick))
        lower = max(tick, min(reference - tick, _tick(reference * (1 - band["down_ratio"]), tick)))
        if not lower <= price <= upper:
            return reject(f"委托价超出当日涨跌停区间 {lower}–{upper} 元")
        if (side == "BUY" and Decimal(str(bar.low)) >= upper) or (side == "SELL" and Decimal(str(bar.high)) <= lower):
            return reject("一字涨跌停，缺少对手盘")
    if not Decimal(str(bar.low)) <= price <= Decimal(str(bar.high)):
        return reject("委托价未进入当日成交价格区间")
    available = sellable_qty(state, sid, day)
    if side == "SELL" and qty > available:
        return reject(f"可卖 {available} 股或份，按批次检查 T+1 等可卖规则")
    fill = Fill(uuid4().hex, None, sid, exchange, board, instrument, side, qty, price,
                day, exchange_calendar.session_close_utc(exchange, day), "PAPER")
    fees = sum(fee.amount for fee in compute_fees(fill, state, BrokerProfile(), rules))
    change = qty * price * (1 if side == "SELL" else -1) - fees
    if state.cash + change < 0:
        return reject(f"可用现金 {state.cash} 元，含费需 {-change} 元")
    return {"status": "FILLED", "reason": "日线沙盘成交，账户账本保持原状", "trading_date": day,
            "price": price, "qty": qty, "fees": fees, "cash_after": state.cash + change,
            "sellable_before": available, "risk_history": risk}


def _tick(price, tick):
    return (price / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * tick


def market_bars(sec, start, end):
    """原价、当日可用的除权参考价与因果后复权价格，共用一份日线缓存。"""
    sid = sec["security_id"]

    def build():
        frame = load_daily(sid, start, end)
        for field in ("open", "high", "low", "close", "volume"):
            frame[field] = frame[field].astype(float)
        frame["reference"] = frame.close.shift(1).astype(object)
        steps = np.ones(len(frame))
        actions = kit.cached(("execution.actions", sid), 300, lambda: kit.actions_of(sid))
        for item in ex_date_factors(list(frame.trading_date), frame.close.to_numpy(), actions):
            steps[item["position"]] *= item["price_k"]
            frame.loc[item["position"], "reference"] = _tick(Decimal(str(item["reference"])),
                                                             Decimal("0.001" if sec["instrument_type"].startswith("ETF") else "0.01"))
        frame["reference"] = frame.reference.astype(float)
        frame["factor"] = np.cumprod(steps)
        return frame[frame.volume > 0].reset_index(drop=True)

    return kit.cached(("execution.bars", sid, start, end), 300, build)


def coverage(bars, start, end):
    window = bars[bars.trading_date.between(start, end)]
    expected = len(exchange_calendar.trading_days_between("SSE", start, end))
    return {"bars": len(window), "first_day": None if window.empty else window.trading_date.iloc[0],
            "last_day": None if window.empty else window.trading_date.iloc[-1],
            "missing_sessions": max(0, expected - len(window))}


def condition_result(bars, order, start, end, latest):
    close = bars.close * bars.factor
    prior_high = (bars.high * bars.factor).shift(1).rolling(order["lookback"]).max()
    kind = order["kind"]
    if kind in ("above", "below"):
        level = float(order["threshold"])
        # 用当日复权因子换算前收，使除权跳变不被误判为固定价位突破。
        previous = close.shift(1) / bars.factor
        hit = ((previous <= level) & (bars.close > level) if kind == "above"
               else (previous >= level) & (bars.close < level))
        ready = previous.notna()
    elif kind == "high":
        hit, ready = close > prior_high, prior_high.notna()
    else:
        previous = close.shift(1) / bars.factor
        lower, upper = float(order["lower"]), float(order["upper"])
        hit = previous.between(lower, upper) & ((bars.close < lower) | (bars.close > upper))
        ready = previous.notna()
    window = bars[bars.trading_date.between(start, end)]
    candidates = window.tail(1) if latest else window
    found = candidates.index[hit.loc[candidates.index]]
    info = coverage(bars, start, end)
    expected = exchange_calendar.trading_days_between("SSE", start, end)
    expected_day = expected[-1] if expected else None
    status = "无可用信号数据" if not ready.loc[candidates.index].any() else "未触发"
    result = {"status": status, "trigger_day": None, "trigger_close": None, "fill_day": None,
              "simulated_price": None, "fill_status": None, "coverage": info}
    if latest and info["last_day"] != expected_day:
        result["status"] = "最新交易日日线未覆盖"
        return result
    if len(found) == 0:
        return result
    index = found[0]
    result.update(status="已触发", trigger_day=bars.at[index, "trading_date"], trigger_close=bars.at[index, "close"],
                  fill_status="待下一交易日开盘")
    if index + 1 < len(bars):
        day, price = bars.loc[index + 1, ["trading_date", "open"]]
        limit = float(order["order_price"])
        if day == exchange_calendar.next_trading_day("SSE", result["trigger_day"]):
            marketable = price <= limit if order["side"] == "BUY" else price >= limit
            result.update(fill_status="次日开盘价未满足委托限价")
            if marketable:
                result.update(fill_day=day, simulated_price=price, fill_status="次日开盘限价模拟成交")
        else:
            result.update(fill_status="缺少下一交易日日线")
    return result


def atr_wilder(bars, window):
    high, low = bars.high * bars.factor, bars.low * bars.factor
    previous = (bars.close * bars.factor).shift(1)
    values = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    output = pd.Series(np.nan, index=values.index)
    if len(values) >= window:
        output.iloc[window - 1] = values.iloc[:window].mean()
        for i in range(window, len(values)):
            output.iloc[i] = (output.iloc[i - 1] * (window - 1) + values.iloc[i]) / window
    return output


def trail(bars, buy_day, end, price, activation, drawdown, hard, atr_multiple):
    info = coverage(bars, buy_day, end)
    window = bars[bars.trading_date.between(buy_day, end)]
    result = {"coverage": info, "trigger_day": None, "exit_day": None, "exit_price": None,
              "exit_return": None, "hold_return": None, "reason": None, "curve": []}
    if window.empty or window.iloc[0].trading_date != buy_day:
        return {**result, "reason": "买入日缺少交易日线"}
    anchor = window.iloc[0].factor
    peak = price
    trailing = None
    hard_line = price * (1 - hard)
    atr = atr_wilder(bars, 14) / anchor if atr_multiple else None
    for row in window.itertuples():
        scale = row.factor / anchor
        close = row.close * scale
        # 日线不能知道买入前的日内高点，持仓建立时用买入价，之后用收盘水位。
        if result["trigger_day"] is None:
            peak = max(peak, close)
            if peak >= price * (1 + activation):
                distance = atr.iloc[row.Index] * atr_multiple if atr is not None else peak * drawdown
                if pd.notna(distance):
                    trailing = max(trailing if trailing is not None else hard_line, peak - distance)
            if row.trading_date > buy_day and close <= max(hard_line, trailing or hard_line):
                result.update(trigger_day=row.trading_date, reason="硬止损" if close <= hard_line else "移动止损")
        elif result["exit_day"] is None:
            result.update(exit_day=row.trading_date, exit_price=row.open,
                          exit_return=row.open * scale / price - 1)
        result["curve"].append({"day": row.trading_date, "close": close, "hard": hard_line,
                                "trailing": trailing if result["exit_day"] is None else None})
    last = window.iloc[-1]
    result["hold_return"] = last.close * last.factor / anchor / price - 1
    if result["trigger_day"] is None:
        result["reason"] = "未触发，按期末持有显示"
        result["exit_return"] = result["hold_return"]
    elif result["exit_day"] is None:
        result["reason"] += "，等待下一可交易日开盘"
    return result


def grid(bars, start, end, lower, upper, count, spacing, qty, locked_ratio, tick):
    raw_levels = np.geomspace(lower, upper, count + 1) if spacing == "ratio" else np.linspace(lower, upper, count + 1)
    levels = [float(_tick(Decimal(str(level)), tick)) for level in raw_levels]
    if len(set(levels)) != count + 1:
        raise ValueError("网格间距小于该证券的报价档位，请减少网格数量或扩大区间")
    lower, upper = levels[0], levels[-1]
    window = bars[bars.trading_date.between(start, end)]
    info = coverage(bars, start, end)
    if window.empty:
        return {"coverage": info, "levels": levels, "fills": [], "paired_profit": None,
                "peak_capital": None, "base_change": None, "risk": "无可用日线"}
    first = window.iloc[0]
    # 一格持一批，买挂下边界、卖挂上边界。高于起点的卖单由初始可交易仓供给。
    lots = {i: (first.trading_date, first.open) for i in range(count) if levels[i + 1] > first.open}
    tradable = len(lots) * qty
    # 锁仓比例按开盘持股计算，向上取整至整手，不进入任何卖单。
    locked = int((Decimal(tradable or qty) * locked_ratio / (1 - locked_ratio) / 100)
                 .to_integral_value(rounding=ROUND_CEILING)) * 100
    initial = (tradable + locked) * first.open
    used = peak_capital = initial
    realized = 0.0
    fills = []
    for row in window.iloc[1:].itertuples():
        # 每格在开盘前只挂一侧。今日成交的对手单从下个交易日才开始生效。
        # 日线不提供成交先后，先计买款再计卖款，资金需求取较保守的上界。
        inventory = set(lots)
        for i in sorted(set(range(count)) - inventory, reverse=True):
            level = levels[i]
            if row.low > level:
                continue
            price = min(row.open, level)
            lots[i] = (row.trading_date, price)
            used += price * qty
            peak_capital = max(peak_capital, used)
            fills.append({"day": row.trading_date, "side": "BUY", "price": price, "qty": qty, "level": level})
        for i in sorted(inventory):
            level = levels[i + 1]
            if row.high < level:
                continue
            _, entry_price = lots.pop(i)
            price = max(row.open, level)
            profit = (price - entry_price) * qty
            realized += profit
            used -= price * qty
            fills.append({"day": row.trading_date, "side": "SELL", "price": price, "qty": qty,
                          "level": level, "paired_profit": profit})
    previous = window.iloc[-1].close
    below, above = int((window.close < lower).sum()), int((window.close > upper).sum())
    return {"coverage": info, "levels": levels, "fills": fills, "trade_count": len(fills),
            "paired_profit": realized, "peak_capital": peak_capital, "locked_qty": locked,
            "base_initial_value": locked * first.open, "base_final_value": locked * previous,
            "base_change": locked * (previous - first.open), "below_days": below, "above_days": above,
            "risk": "截至期末跌破下沿" if previous < lower else "截至期末突破上沿" if previous > upper
                    else "历史曾出网" if below or above else "日线收盘未出网"}


def _eps_ttm(frame, stamp):
    """同一来源的基本 EPS 累计值，只有当时已观察的版本才可用于历史信号。"""
    seen = frame[(frame.available_at <= stamp) & (frame.version_seen_at <= stamp)]
    if seen.empty:
        return None
    newest = max(seen.report_date)
    dates = [newest] if newest.month == 12 else [newest, date(newest.year - 1, 12, 31),
                                                date(newest.year - 1, newest.month, newest.day)]
    for source in ("sina", "eastmoney"):
        revisions = seen[(seen.source == source) & seen.report_date.isin(dates)]
        values = revisions.sort_values("version_seen_at").drop_duplicates("report_date", keep="last").set_index("report_date").value
        if all(day in values and pd.notna(values[day]) for day in dates):
            eps = values[dates[0]] if len(dates) == 1 else values[dates[0]] + values[dates[1]] - values[dates[2]]
            return float(eps) if eps > 0 else None
    return None


ETF_INDEX = {"510300": "000300", "159919": "000300", "510500": "000905", "512100": "000852"}


def _pe_history(sec, bars):
    sid, exchange = sec["security_id"], sec["exchange"]
    index_code = ETF_INDEX.get(sec["code"]) if sec["instrument_type"].startswith("ETF") else None

    def build():
        if index_code and not bars.empty:
            index = load_index_daily(index_code, bars.trading_date.iloc[0], bars.trading_date.iloc[-1])
            valid = index[index.pe_ttm.notna() & (index.pe_ttm > 0)].copy()
            valid = valid[valid.available_at <= valid.trading_date.map(lambda day: exchange_calendar.session_close_utc(exchange, day))]
            values = valid.sort_values("available_at").drop_duplicates("trading_date", keep="last").set_index("trading_date").pe_ttm
            return bars.trading_date.map(values).astype(float)
        frame = load_financials(sid)
        frame = frame[(frame.std_item == "eps_basic") & (frame.scope == "合并")]
        eps = None
        previous = pd.Timestamp.min.tz_localize("UTC")
        points = []
        for row in bars.itertuples():
            stamp = exchange_calendar.session_close_utc(exchange, row.trading_date)
            if not frame.empty:
                became_visible = (frame.available_at <= stamp) & (frame.version_seen_at <= stamp)
                if (became_visible & ((frame.available_at > previous) | (frame.version_seen_at > previous))).any():
                    eps = _eps_ttm(frame, stamp)
            points.append(row.close / eps if eps else np.nan)
            previous = stamp
        return pd.Series(points, index=bars.index, dtype=float)

    return kit.cached(("execution.pe", sid, tuple(bars.trading_date)), 300, build)


def xirr(contributions, terminal_day, terminal_value):
    """对只有定投支出和期末回收的现金流，终值方程在 log(1+r) 上严格单调。"""
    elapsed = [(amount, (terminal_day - day).days / 365) for day, amount in contributions]
    same_day = sum(amount for amount, years in elapsed if not years)
    earlier = [(amount, years) for amount, years in elapsed if years]
    target = terminal_value - same_day
    if not earlier or target <= 0:
        return None

    def future(log_rate):
        return sum(amount * exp(min(700, log_rate * years)) for amount, years in earlier)

    lo, hi = -1.0, 1.0
    while future(lo) > target:
        lo *= 2
    while future(hi) < target:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if future(mid) < target:
            lo = mid
        else:
            hi = mid
    rate = (lo + hi) / 2
    return expm1(rate) if rate < 709 else None


def _schedule(start, end, period):
    index = 0
    target = start
    while target <= end:
        yield target
        index += 1
        if period == "month":
            year, month = divmod(start.year * 12 + start.month - 1 + index, 12)
            target = date(year, month + 1, min(start.day, monthrange(year, month + 1)[1]))
        else:
            target = start + timedelta(days=index * (7 if period == "week" else 14))


def dca(sec, bars, start, end, budget, period, mode, low_factor, high_factor, window, low, high):
    info = coverage(bars, start, end)
    prices = bars.close * bars.factor
    source = "均线偏离"
    if mode == "pe":
        pe = _pe_history(sec, bars)
        metric = pe.rolling(window, min_periods=window).rank(pct=True).shift(1)
        index = ETF_INDEX.get(sec["code"]) if sec["instrument_type"].startswith("ETF") else None
        source = f"跟踪指数 {index} 市盈率 TTM" if index else "证券基本每股收益 TTM"
    else:
        metric = (prices / prices.rolling(window).mean() - 1).shift(1)
    scheduled = {exchange_calendar.add_trading_days(sec["exchange"], day, 0) for day in _schedule(start, end, period)}
    scheduled = {day for day in scheduled if day <= end}
    units = [0.0, 0.0]
    paid = [0.0, 0.0]
    flows = [[], []]
    curve, purchases = [], []
    for row in bars[bars.trading_date.between(start, end)].itertuples():
        if row.trading_date in scheduled:
            signal = metric.iloc[row.Index]
            factor = (low_factor if signal <= low else high_factor if signal >= high else 1.0) if pd.notna(signal) else 1.0
            for i, amount in enumerate((budget * factor, budget)):
                if amount > 0:
                    units[i] += amount / (row.open * row.factor)
                    paid[i] += amount
                    flows[i].append((row.trading_date, amount))
            purchases.append({"day": row.trading_date, "signal": None if pd.isna(signal) else signal,
                              "smart_cash": budget * factor, "fixed_cash": budget})
        values = [unit * row.close * row.factor for unit in units]
        curve.append({"day": row.trading_date, "smart_value": values[0] if paid[0] else None,
                      "fixed_value": values[1] if paid[1] else None, "smart_paid": paid[0], "fixed_paid": paid[1]})
    summaries = {}
    for i, name in enumerate(("smart", "fixed")):
        value = curve[-1][f"{name}_value"] if curve else None
        summaries[name] = {"contributed": paid[i], "value": value, "return": None if value is None else value / paid[i] - 1,
                           "xirr": None if value is None else xirr(flows[i], curve[-1]["day"], value)}
    return {**summaries, "curve": curve, "purchases": purchases, "coverage": info, "signal_source": source,
            "missing_signal_periods": sum(row["signal"] is None for row in purchases),
            "missing_purchase_days": sorted(scheduled - {row["day"] for row in purchases})}


REPO_FEES = {1: "0.00001", 2: "0.00002", 3: "0.00003", 4: "0.00004", 7: "0.00005"}


def repo(exchange, term, cash, annual_rate, day):
    if not exchange_calendar.is_trading_day(exchange, day):
        return {"status": "下单日为非交易日", "net_interest": None}
    principal = (cash // 1000) * 1000
    if principal == 0:
        return {"status": "资金不足 1000 元", "net_interest": None}
    start = exchange_calendar.next_trading_day(exchange, day)
    maturity = exchange_calendar.add_trading_days(exchange, day + timedelta(days=term), 0)
    settlement = exchange_calendar.next_trading_day(exchange, maturity)
    days = (settlement - start).days
    gross = principal * annual_rate * days / 365
    fee = principal * Decimal(REPO_FEES[term])
    return {"status": "已测算", "principal": principal, "cash_left": cash - principal,
            "interest_start": start, "cash_available_day": maturity, "interest_end_exclusive": settlement,
            "interest_days": days, "gross_interest": gross, "fee": fee, "net_interest": gross - fee}


def ipo_rows(today):
    until = today + timedelta(days=3)
    rows = records("ipo")
    for row in rows:
        row["upcoming"] = [label for field, label in (("subscribe_day", "申购"), ("pay_day", "中签缴款"))
                           if row[field] and today <= date.fromisoformat(row[field]) <= until]
    return sorted(rows, key=lambda row: (not row["upcoming"], row["subscribe_day"]))


def split(basket, day, slot_count):
    # 早、尾盘权重较高，午休不计。等距成交时段从 09:30 到 14:59。
    minutes = [i * 240 // slot_count for i in range(slot_count)]
    stamps = [(datetime.combine(day, time(9, 30)) + timedelta(minutes=m + (90 if m >= 120 else 0))).strftime("%H:%M")
              for m in minutes]
    weights = [1 + 2 * (2 * (i + 0.5) / slot_count - 1) ** 2 for i in range(slot_count)]
    rows, targets = [], []
    for item in basket:
        price, requested_qty = item["price"], item["qty"]
        if requested_qty is None and price is None:
            targets.append({**item, "rounded_qty": None, "remainder": None, "note": "缺少换算价格"})
            continue
        requested = Decimal(requested_qty) if requested_qty is not None else item["amount"] / price
        lots = int(abs(requested) // 100)
        side = "BUY" if requested >= 0 else "SELL"
        rounded_qty = lots * 100 * (1 if side == "BUY" else -1)
        targets.append({**item, "rounded_qty": rounded_qty, "remainder": requested - rounded_qty,
                        "note": "不足一手" if not lots else "按整手向零取整" if requested != rounded_qty else "整手"})
        for method, shares in (("TWAP", [1] * slot_count), ("VWAP", weights)):
            quotas = [weight / sum(shares) * lots for weight in shares]
            parts = [int(quota) for quota in quotas]
            rank = sorted(range(slot_count), key=lambda i: (-(quotas[i] - parts[i]), i))
            for i in rank[:lots - sum(parts)]:
                parts[i] += 1
            rows.extend({"code": item["code"], "method": method, "time": stamp, "side": side,
                         "qty": part * 100, "weight": weight / sum(shares)}
                        for stamp, part, weight in zip(stamps, parts, shares))
    return {"day": day, "targets": targets, "rows": rows, "note": "仅作人工执行参考，绝不自动下单"}


def pool_ids(pool, account_id):
    if pool == "watch":
        # 共用关注池业务表。该插件也可在关注池页面首次启用前独立运行。
        with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
            found = conn.execute("SELECT name FROM sqlite_master WHERE name='invest_watchlist'").fetchone()
            if not found:
                return []
            return [r[0] for r in conn.execute("SELECT security_id FROM invest_watchlist WHERE account=? ORDER BY created_at DESC", (account_id,))]
    with closing(store.connect()) as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT security_id FROM ledger_position_lot "
                                           "WHERE account_id=? AND qty_remaining>0 ORDER BY security_id", (account_id,))]


COMPARE = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def alert_result(sec, bars, day, alert):
    last = None if bars.empty else bars.trading_date.iloc[-1]
    if last is None:
        return {"day": None, "triggered": None, "reason": "缺少日线", "conditions": []}
    days = exchange_calendar.trading_days_between(sec["exchange"], day - timedelta(days=14), day)
    adjusted = bars.copy()
    adjusted["close"] = adjusted.close * adjusted.factor / adjusted.factor.iloc[-1]
    weeks = kit.resample(adjusted, "W")
    if not weeks.empty:
        latest = weeks.trading_date.iloc[-1]
        friday = latest + timedelta(days=4 - latest.weekday())
        if latest < exchange_calendar.trading_days_between(sec["exchange"], latest, friday)[-1]:
            weeks = weeks.iloc[:-1]
    checks = []
    for condition in alert["conditions"]:
        frame = adjusted if condition["period"] == "D" else weeks
        n, kind = condition["window"], condition["kind"]
        left = right = None
        if kind == "close_ma" and len(frame) >= n:
            left, right = frame.close.iloc[-1], frame.close.tail(n).mean() * condition["value"]
        elif kind == "rsi" and len(frame) > n:
            left, right = _wilder_rsi(frame.close.to_numpy(), n)[-1], condition["value"]
        elif kind == "volume_ma" and len(frame) > n:
            left, right = frame.volume.iloc[-1], frame.volume.iloc[-n - 1:-1].mean() * condition["value"]
        elif kind == "close_price" and len(frame):
            left, right = bars.set_index("trading_date").at[frame.trading_date.iloc[-1], "close"], condition["value"]
        passed = None if left is None or right is None else bool(COMPARE[condition["operator"]](left, right))
        checks.append({**condition, "day": None if frame.empty else frame.trading_date.iloc[-1],
                       "left": left, "right": right, "passed": passed})
    values = [row["passed"] for row in checks]
    if alert["logic"] == "AND":
        verdict = False if False in values else None if None in values else True
    else:
        verdict = True if True in values else None if None in values else False
    stale = not days or last != days[-1]
    return {"day": last, "triggered": None if stale else verdict, "conditions": checks,
            "reason": "最新交易日日线未覆盖" if stale else "指标历史不足" if verdict is None else None}


def log_alert(alert_id, result):
    with database() as conn:
        conn.executemany("INSERT OR IGNORE INTO exec_alert_log VALUES (?,?,?,?)", [
            (alert_id, row["security_id"], row["day"].isoformat(), store.to_json(row))
            for row in result if row["triggered"]])


def alert_history(alert_id):
    with database() as conn:
        rows = conn.execute("SELECT payload FROM exec_alert_log WHERE alert_id=? ORDER BY trading_day DESC, security_id", (alert_id,))
        return [json.loads(row[0]) for row in rows]
