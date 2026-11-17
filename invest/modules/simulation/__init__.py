"""日线撮合公开接口；逐日推进和持久化由后续 runner 负责。"""
from .model import (
    Attempt, DailyBar, Event, EventCapacity, MarketEvent, Order, OrderStatus,
    Scenario, Security, SimulationParams,
)
from .timeline import (
    accept_order, cancel_order, events_for_day, first_eligible_event, make_order, target_event,
)
from .matcher import adv20, expire_orders, match_event, match_order

__all__ = [
    "Attempt", "DailyBar", "Event", "EventCapacity", "MarketEvent", "Order", "OrderStatus",
    "Scenario", "Security", "SimulationParams", "accept_order", "cancel_order",
    "events_for_day", "first_eligible_event", "make_order", "target_event", "adv20",
    "expire_orders", "match_event", "match_order",
]

from .runner import AccountSpec, Intent, run, run_pair
from .store import Nav, compare, load_nav, load_outcomes, load_run, save_outcomes

__all__ += ["AccountSpec", "Intent", "run", "run_pair", "Nav", "compare", "load_nav",
            "load_outcomes", "save_outcomes"]

from .candidates import (
    CALC_VERSION, DEFAULT_CASH, HORIZONS, MAX_ATTEMPTS, TURTLE_LOW10, Candidate,
    CandidateOutcome, CandidateState, Market, compare_rule, evaluate, evaluate_candidates,
    format_report, load_signals, use_bulk_risk_status,
)

__all__ += ["CALC_VERSION", "DEFAULT_CASH", "HORIZONS", "MAX_ATTEMPTS", "TURTLE_LOW10",
            "Candidate", "CandidateOutcome", "CandidateState", "Market", "compare_rule",
            "evaluate", "evaluate_candidates", "format_report", "load_signals",
            "use_bulk_risk_status"]

from .strategy import (
    Policy, StepResult, account_report, backtest, format_account_report, paper_create,
    paper_step,
)

__all__ += ["Policy", "StepResult", "account_report", "backtest", "format_account_report",
            "paper_create", "paper_step"]
