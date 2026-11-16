"""撮合事件的 UTC 时刻与严格晚于生效时刻的参与资格。"""
from datetime import timezone
from zoneinfo import ZoneInfo

from invest.platform import calendar as trading_calendar
from invest.platform.calendar import session_for
from .model import Event, MarketEvent, Order, OrderStatus, Scenario, SimulationParams


def events_for_day(exchange, trading_date, calendar=trading_calendar) -> list[MarketEvent]:
    opened = calendar.session_open_utc(exchange, trading_date)
    closed = calendar.session_close_utc(exchange, trading_date)
    return [MarketEvent(trading_date, Event.OPEN, opened, 1),
            MarketEvent(trading_date, Event.DAY, closed, 2),
            MarketEvent(trading_date, Event.CLOSE, closed, 3)]


def target_event(order: Order, scenario: Scenario) -> Event:
    if order.at_close:
        return Event.CLOSE
    return Event.OPEN if scenario == Scenario.OPEN_SCENARIO else Event.DAY


def first_eligible_event(order: Order, scenario: Scenario,
                         calendar=trading_calendar) -> MarketEvent:
    exchange = order.security.exchange
    # 交易日的日期必须用交易所当地时区，而非 UTC 日期。
    day = order.effective_at.astimezone(ZoneInfo(session_for(exchange).tz)).date()
    day = calendar.add_trading_days(exchange, day, 0)
    wanted = target_event(order, scenario)
    while True:
        event = next(item for item in events_for_day(exchange, day, calendar)
                     if item.event == wanted)
        mapped_open = (order.visible_mapped_to_open and event.event == Event.OPEN
                       and event.at == order.visible_at)
        if event.at > order.effective_at and not mapped_open:
            return event
        day = calendar.next_trading_day(exchange, day)


def make_order(order_id, run_id, security, side, qty, visible_at,
               params: SimulationParams | None = None, **kwargs) -> Order:
    """历史回放用声明的延迟产生计算、提交、生效时刻；前向可直接构造 Order。"""
    params = params or SimulationParams()
    visible_at = visible_at.astimezone(timezone.utc)
    computed_at = visible_at + params.compute_delay
    submitted_at = computed_at + params.submit_delay
    return Order(order_id, run_id, security, side, qty, visible_at, computed_at,
                 submitted_at, submitted_at, **kwargs)


def accept_order(order: Order, scenario: Scenario,
                 calendar=trading_calendar) -> MarketEvent:
    order.eligible_from = first_eligible_event(order, scenario, calendar)
    order.status = OrderStatus.ACCEPTED
    return order.eligible_from


def cancel_order(order: Order) -> None:
    order.status = OrderStatus.CANCELLED
