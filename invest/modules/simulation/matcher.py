"""单线程日线撮合；调用者按预先固定顺序传入委托，共享事件容量。"""
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache

from invest.modules.data import risk_status_on
from invest.modules.ledger import (
    AccountState, BrokerProfile, Fill, apply_fill, compute_fees, sellable_qty,
)
from invest.modules.screening.filters import name_index
from invest.platform import calendar as trading_calendar
from .model import (
    Attempt, DailyBar, Event, EventCapacity, MarketEvent, Order, OrderStatus,
    Scenario, SimulationParams,
)
from .timeline import accept_order, target_event

ZERO = Decimal("0")
TERMINAL = {OrderStatus.FILLED, OrderStatus.CANCELLED,
            OrderStatus.REJECTED, OrderStatus.EXPIRED}


@lru_cache(maxsize=None)
def _risk_on(security_id: str, trading_date: date) -> str | None:
    """当日风险警示状态取名称历史；同一（证券, 交易日）只查一次（撮合逐事件重复判定）。"""
    return risk_status_on(security_id, trading_date)


@lru_cache(maxsize=None)
def _delisting_day(security_id: str, trading_date: date, exchange: str) -> int | None:
    """该日是退市整理期的第几个交易日（1 = 首个交易日）；不在整理期返回 None。

    整理期区间取名称历史的 `delisting_period` 段（左闭右开），序号按交易所交易日历数，
    与 `limit_band(delisting_day=...)` 对应；同一（证券, 交易日）只算一次。
    """
    entry = name_index().get(security_id)
    if entry is None:
        return None
    ordinal = trading_date.toordinal()
    for position, start in enumerate(entry["start"]):
        end = entry["end"][position]
        if entry["delisting"][position] and ordinal >= start and (not end or ordinal < end):
            return len(trading_calendar.trading_days_between(
                exchange, date.fromordinal(int(start)), trading_date))
    return None


def adv20(exchange, trading_date, history: list[DailyBar],
          calendar=trading_calendar) -> Decimal | None:
    """只用 D 之前恰好 20 个交易日；缺任一日则流动性未知，不缩短窗口。"""
    # add_trading_days 不提供负偏移，用日历区间取严格在 D 前的末 20 日。
    days = calendar.trading_days_between(exchange, trading_date - timedelta(days=60),
                                         trading_date - timedelta(days=1))[-20:]
    volumes = {bar.trading_date: bar.volume for bar in history if bar.trading_date < trading_date}
    if len(days) < 20 or any(day not in volumes for day in days):
        return None
    return sum((Decimal(volumes[day]) for day in days), ZERO) / 20


def _round_qty(qty, rule, side, sellable):
    minimum = rule[f"{side.lower()}_min_qty"]
    step = rule[f"{side.lower()}_step_qty"]
    if minimum is None or step is None:
        return 0
    if side == "SELL" and 0 < sellable < minimum and qty >= sellable:
        return sellable
    if qty < minimum:
        if side == "SELL" and step is not None and rule["odd_lot_policy"]:
            odd = sellable % step
            return odd if odd and qty >= odd else 0
        return 0
    result = minimum + (qty - minimum) // step * step
    if side == "SELL" and rule["odd_lot_policy"]:
        odd = sellable % step
        if odd and qty >= minimum + odd:
            result = max(result, minimum + odd + (qty - minimum - odd) // step * step)
    return result


def _fill(order, event, qty, price):
    security = order.security
    return Fill(f"{order.run_id}:{order.order_id}:{order.filled_qty + qty}",
                f"{order.run_id}:{order.order_id}", security.security_id, security.exchange,
                security.board, security.instrument_type, order.side, qty, price,
                event.trading_date, event.at, order.source)


def _cash_qty(order, event, price, upper, state, broker):
    """对整数数量二分，之后按合法申报格点取整；费用预估不改变账本。"""
    low, high = 0, upper
    while low < high:
        middle = (low + high + 1) // 2
        trade = _fill(order, event, middle, price)
        fees = compute_fees(trade, state, broker, state.rules)
        cost = middle * price + sum((item.amount for item in fees), ZERO)
        if cost <= state.cash:
            low = middle
        else:
            high = middle - 1
    return low


def match_order(order: Order, event: MarketEvent, scenario: Scenario,
                bar: DailyBar | None, previous_close: Decimal | None,
                state: AccountState, capacity: EventCapacity,
                average_volume: Decimal | None = None,
                params: SimulationParams | None = None,
                broker: BrokerProfile | None = None,
                calendar=trading_calendar) -> Attempt | None:
    """返回一次判定；尚不可参与/已终结的委托不判定，返回 None。到期由 expire_orders 处理。"""
    params = params or SimulationParams()
    broker = broker or BrokerProfile()
    if order.status in TERMINAL:
        return None
    if order.status == OrderStatus.PENDING:
        accept_order(order, scenario, calendar)
    first = order.eligible_from
    if (event.event != target_event(order, scenario)
            or (event.trading_date, event.event_seq) < (first.trading_date, first.event_seq)
            or event.trading_date != first.trading_date):
        return None
    security = order.security
    key = (order.run_id, scenario, security.security_id, event.trading_date, event.event)
    if event.event == Event.DAY:
        total_capacity = int(params.day_participation * bar.volume) if bar else 0
    else:
        participation = (params.open_participation if event.event == Event.OPEN
                         else params.close_participation)
        total_capacity = int(participation * average_volume) if average_volume is not None else 0
    remaining_capacity = max(0, total_capacity - capacity.used.get(key, 0))
    # 当日是不是 ST 取名称历史（INV-019）；没有历史覆盖的日子按 SIM-1 旧做法当 NORMAL，
    # 并在 attempt 里标出这个缺口，不拿主数据当前属性回填。
    risk = _risk_on(security.security_id, event.trading_date)
    attempt = Attempt(order.order_id, event.trading_date, event.event, scenario,
                      "NO_BAR", None, total_capacity, remaining_capacity,
                      st_history="UNAVAILABLE" if risk is None else "NAME_HISTORY")
    if risk is None:
        risk = "NORMAL"
    if bar is None:
        return attempt
    if bar.volume == 0:
        attempt.reason = "SUSPENDED"
        return attempt
    proxy = {Event.OPEN: bar.open, Event.DAY: bar.amount / bar.volume,
             Event.CLOSE: bar.close}[event.event]
    attempt.price_proxy = proxy
    listing_session = None
    if security.list_date is not None:
        listing_session = len(calendar.trading_days_between(
            security.exchange, security.list_date, event.trading_date))
    band = state.rules.limit_band(security.exchange, security.board, security.instrument_type,
                                 risk, event.trading_date, listing_session,
                                 limit_20pct=security.limit_20pct,
                                 delisting_day=_delisting_day(security.security_id,
                                                              event.trading_date,
                                                              security.exchange))
    attempt.limit_rule_id = band["rule_id"]
    quantity = state.rules.quantity_rule(security.exchange, security.board,
                                         security.instrument_type, event.trading_date)
    upper = lower = None
    if band["status"] == "LIMITED":
        if previous_close is None or quantity is None:
            attempt.reason = "LIMIT_UNKNOWN"
            return attempt
        tick = quantity["price_tick"]
        def rounded(price):
            return (price / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * tick
        upper = max(previous_close + tick, rounded(previous_close * (1 + band["up_ratio"])))
        lower = max(tick, min(previous_close - tick,
                              rounded(previous_close * (1 - band["down_ratio"]))))
        locked_price = (bar.low if order.side == "BUY" else bar.high) if event.event == Event.DAY else proxy
        if ((order.side == "BUY" and locked_price >= upper)
                or (order.side == "SELL" and locked_price <= lower)):
            attempt.reason = "LIMIT_LOCKED"
            return attempt
    if band["status"] == "UNKNOWN":
        attempt.reason = "LIMIT_UNKNOWN"
        return attempt
    def exceeds_limit(price):
        return order.limit_price is not None and (
            price > order.limit_price if order.side == "BUY" else price < order.limit_price)
    if exceeds_limit(proxy):
        attempt.reason = "PRICE_LIMIT"
        return attempt
    if quantity is None:
        attempt.reason = "LOT_RULE"
        return attempt
    attempt.quantity_rule_id = quantity["rule_id"]
    tick = quantity["price_tick"]
    sign = 1 if order.side == "BUY" else -1
    price = proxy * (1 + sign * params.slippage_bps / 10000)
    price = (price / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * tick
    if exceeds_limit(price) or (upper is not None and (price > upper or price < lower)):
        attempt.reason = "PRICE_LIMIT"
        return attempt
    if remaining_capacity == 0:
        attempt.reason = "CAPACITY"
        return attempt
    qty = min(order.remaining_qty, remaining_capacity)
    sellable = 0
    binding = "CAPACITY" if remaining_capacity < order.remaining_qty else "LOT_RULE"
    if order.side == "SELL":
        sellable = sellable_qty(state, security.security_id, event.trading_date)
        if sellable < qty:
            qty, binding = sellable, "SELLABLE"
    else:
        affordable = _cash_qty(order, event, price, qty, state, broker)
        if affordable < qty:
            qty, binding = affordable, "CASH"
    rounded_qty = _round_qty(qty, quantity, order.side, sellable)
    if rounded_qty == 0:
        attempt.reason = binding
        return attempt
    trade = _fill(order, event, rounded_qty, price)
    fees = compute_fees(trade, state, broker, state.rules)
    apply_fill(state, trade, fees, calendar)
    capacity.used[key] = capacity.used.get(key, 0) + rounded_qty
    order.filled_qty += rounded_qty
    order.status = (OrderStatus.FILLED if order.remaining_qty == 0
                    else OrderStatus.PARTIALLY_FILLED)
    attempt.reason = "FILLED"
    attempt.filled_qty, attempt.fill, attempt.fees = rounded_qty, trade, fees
    return attempt


def expire_orders(orders: list[Order], event: MarketEvent, scenario: Scenario) -> list[Attempt]:
    """DAY 时效：最后一个可参与事件后余量到期，并为到期单留一条记录。"""
    attempts = []
    for order in orders:
        if (order.status not in TERMINAL and order.eligible_from is not None
                and event.trading_date >= order.eligible_from.trading_date
                and event.event_seq >= order.eligible_from.event_seq):
            order.status = OrderStatus.EXPIRED
            attempts.append(Attempt(order.order_id, event.trading_date, event.event, scenario,
                                    "EXPIRED", None, 0, 0))
    return attempts


def match_event(orders: list[Order], event: MarketEvent, scenario: Scenario,
                bars: dict[str, DailyBar], previous_closes: dict[str, Decimal],
                state: AccountState, capacity: EventCapacity,
                average_volumes: dict[str, Decimal] | None = None,
                params: SimulationParams | None = None,
                broker: BrokerProfile | None = None,
                calendar=trading_calendar) -> list[Attempt]:
    """逐单判定并关闭本事件到期余单；列表顺序就是申报优先级。"""
    attempts = []
    average_volumes = average_volumes or {}
    for order in orders:
        security_id = order.security.security_id
        attempt = match_order(order, event, scenario, bars.get(security_id),
                              previous_closes.get(security_id), state, capacity,
                              average_volumes.get(security_id), params, broker, calendar)
        if attempt is not None:
            attempts.append(attempt)
    attempts.extend(expire_orders(orders, event, scenario))
    return attempts
