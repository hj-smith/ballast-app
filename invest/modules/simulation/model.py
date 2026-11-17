"""日线模拟的内存模型；价格为元、数量为股/份、时刻为 UTC。"""
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Literal

from invest.modules.ledger import FeeItem, Fill


class Scenario(str, Enum):
    OPEN_SCENARIO = "OPEN_SCENARIO"
    DAY_SCENARIO = "DAY_SCENARIO"


class Event(str, Enum):
    PRE_OPEN = "PRE_OPEN"
    OPEN = "OPEN"
    DAY = "DAY"
    CLOSE = "CLOSE"
    POST_CLOSE = "POST_CLOSE"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


@dataclass
class SimulationParams:
    open_participation: Decimal = Decimal("0.01")
    day_participation: Decimal = Decimal("0.05")
    close_participation: Decimal = Decimal("0.01")
    slippage_bps: Decimal = Decimal("0")
    compute_delay: timedelta = timedelta(0)
    submit_delay: timedelta = timedelta(0)
    st_history: str = "UNAVAILABLE"
    corporate_actions: str = "NOT_APPLIED"


@dataclass(frozen=True)
class MarketEvent:
    trading_date: date
    event: Event
    at: datetime
    event_seq: int


@dataclass
class Security:
    security_id: str
    exchange: str
    board: str
    instrument_type: str = "STOCK"
    risk_status: str = "NORMAL"
    risk_observed_from: date | None = None
    list_date: date | None = None
    limit_20pct: bool | None = False


@dataclass(frozen=True)
class DailyBar:
    trading_date: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    amount: Decimal


@dataclass
class Order:
    order_id: str
    run_id: str
    security: Security
    side: Literal["BUY", "SELL"]
    qty: int
    visible_at: datetime
    computed_at: datetime
    submitted_at: datetime
    effective_at: datetime
    limit_price: Decimal | None = None
    at_close: bool = False
    visible_mapped_to_open: bool = False
    time_in_force: Literal["DAY"] = "DAY"
    source: Literal["BACKTEST", "PAPER"] = "BACKTEST"
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: int = 0
    eligible_from: MarketEvent | None = None

    @property
    def remaining_qty(self) -> int:
        return self.qty - self.filled_qty


@dataclass
class Attempt:
    order_id: str
    trading_date: date
    event: Event
    scenario: Scenario
    reason: str
    price_proxy: Decimal | None
    capacity: int
    capacity_remaining: int
    filled_qty: int = 0
    fill: Fill | None = None
    fees: list[FeeItem] = field(default_factory=list)
    st_history: str = "UNAVAILABLE"
    limit_rule_id: str | None = None
    quantity_rule_id: str | None = None


@dataclass
class EventCapacity:
    """调用者在同一事件按固定顺序共享此对象；情景、证券、日期、事件各自计量。"""
    used: dict[tuple, int] = field(default_factory=dict)
