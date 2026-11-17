"""逐交易日回放；撮合复用 SIM-1，现金、批次与费用复用统一账本。"""
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from uuid import uuid4

import pandas as pd

from invest.modules.data import get_security, load_daily, universe
from invest.modules.ledger import (
    Account, AccountState, BrokerProfile, init_schema as init_ledger,
    save_state, value,
)
from invest.platform import calendar as trading_calendar
from invest.platform.runtime.paths import SEED_ROOT
from .model import DailyBar, EventCapacity, Scenario, Security, SimulationParams
from .timeline import accept_order, events_for_day, make_order
from .matcher import adv20, match_event
from . import store

ZERO = Decimal(0)


@dataclass(frozen=True)
class Intent:
    day: date
    security_id: str
    side: str
    visible_at: datetime
    qty: int | None = None
    target_value: Decimal | None = None
    limit_price: Decimal | None = None
    at_close: bool = False


@dataclass
class AccountSpec:
    opening_cash: Decimal
    currency: str = "CNY"
    broker: BrokerProfile = field(default_factory=BrokerProfile)


def _load_inputs(intents, start, end, calendar):
    securities, bars, codes = {}, {}, {}
    first = min([start, *(intent.day for intent in intents)])
    for security_id in dict.fromkeys(intent.security_id for intent in intents):
        metadata = get_security(security_id, end)
        security = Security(security_id, metadata["exchange"], metadata["board"],
                            metadata["instrument_type"], metadata["risk_status"],
                            metadata["fetched_at"].astimezone(timezone(timedelta(hours=8))).date(),
                            metadata["list_date"], metadata.get("limit_20pct"))
        codes[security_id] = metadata["code"]
        securities[security_id] = security
        prior = calendar.trading_days_between(
            security.exchange, first - timedelta(days=60), first - timedelta(days=1))[-20:]
        frame = load_daily(security_id, prior[0], end)
        bars[security_id] = [DailyBar(
            row.trading_date,
            *(None if pd.isna(getattr(row, name)) else Decimal(str(getattr(row, name)))
              for name in ("open", "high", "low", "close")),
            int(row.volume), Decimal(str(row.amount))) for row in frame.itertuples()]
    return securities, bars, codes


def _quantity(intent, security, history, calendar):
    if intent.qty is not None:
        return intent.qty
    # 金额是本次委托预算，不是账户目标持仓；只用信息可见时已收盘的价格。
    visible_closes = [bar for bar in history if bar.trading_date <= intent.day
                      and calendar.session_close_utc(security.exchange, bar.trading_date)
                      <= intent.visible_at and bar.close is not None]
    return int(intent.target_value / visible_closes[-1].close)


def _valuation(run_id, state, prices, day):
    held = {lot.security_id for lot in state.lots if lot.qty_remaining}
    missing = len(held - prices.keys())
    if missing:
        receivable = sum((item.amount for item in state.receivables if not item.settled), ZERO)
        return store.Nav(run_id, day, state.cash, None, receivable, None, missing)
    valued = value(state, prices, day)
    return store.Nav(run_id, day, valued.cash, valued.stock_value,
                     valued.receivable, valued.nav, 0)


def run(intents, account_spec, scenario, start, end, params=None, *,
        securities=None, bars=None, security_codes=None, calendar=trading_calendar) -> str:
    """返回新 run_id；bars/securities 可传入内存行情，供手算小样使用。

    target_value 按 visible_at 时已知收盘价换成整数股，合法申报格点由撮合器处理。
    不复权，不自动执行公司行动；缺当日持仓收盘价时整日 NAV 未知。
    """
    params = params or SimulationParams()
    scenario = Scenario(scenario)
    intents = [intent for intent in intents if intent.day <= end]
    if bars is None:
        securities, bars, security_codes = _load_inputs(intents, start, end, calendar)
    security_codes = security_codes or {}
    run_id = uuid4().hex
    state = AccountState(Account(f"SIM:{run_id}", "BACKTEST", account_spec.currency,
                                 opening_cash=account_spec.opening_cash, opening_as_of=start))
    index = {identity: {bar.trading_date: bar for bar in history}
             for identity, history in bars.items()}
    exchanges = {security.exchange for security in securities.values()} or {"SSE"}
    exchange_days = {exchange: calendar.trading_days_between(exchange, start, end)
                     for exchange in exchanges}
    days = sorted(set(day for items in exchange_days.values() for day in items))
    orders = []
    for seq, intent in enumerate(intents):
        security = securities[intent.security_id]
        order = make_order(f"{run_id}:O{seq}", run_id, security, intent.side,
                           _quantity(intent, security, bars[intent.security_id], calendar),
                           intent.visible_at, params, limit_price=intent.limit_price,
                           at_close=intent.at_close)
        accept_order(order, scenario, calendar)
        orders.append(order)
    recorded_params = {
        **asdict(params), "corporate_actions": "NOT_APPLIED",
        "account_spec": asdict(account_spec), "rule_seed_version": sha256(
            (SEED_ROOT / "A股交易规则种子.csv").read_bytes()).hexdigest(),
        "data_cutoff": end, "data_version": sha256(store.to_json(
            {identity: [asdict(bar) for bar in history] for identity, history in bars.items()}
        ).encode("utf-8")).hexdigest(),
        "target_value_basis": "VISIBLE_CLOSE_ORDER_BUDGET",
        "securities": {identity: asdict(security) for identity, security in securities.items()},
        "security_codes": security_codes, "rule_instrument_types": {},
        "intents": [asdict(intent) for intent in intents],
    }
    with store.connect() as conn:
        store.init_schema(conn)
        init_ledger(conn)
        store.save_run(conn, run_id, scenario, recorded_params, start, end)
        store.save_orders(conn, orders)
        save_state(conn, state)
        seq = 0
        for day in days:
            # PRE_OPEN：按交易日推进可卖和到期应收；本卡不生成任何公司行动。
            state.advance_to(day)
            mapped = {}
            etf_metadata = ({row["security_id"]: row for row in universe(day, ("ETF",)).to_dict("records")}
                            if any(sec.instrument_type == "ETF" for sec in securities.values()) else {})
            for identity, security in securities.items():
                metadata = etf_metadata.get(identity, {})
                kind = state.rules.rule_instrument_type(
                    identity, security.exchange, security_codes.get(identity, ""),
                    security.instrument_type, day, security=metadata)
                limit = metadata.get("limit_20pct", security.limit_20pct)
                mapped[identity] = replace(security, instrument_type=kind, limit_20pct=limit)
                changes = recorded_params["rule_instrument_types"].setdefault(identity, [])
                if (not changes or changes[-1]["instrument_type"] != kind
                        or changes[-1]["limit_20pct"] != limit):
                    changes.append({"from": day, "instrument_type": kind, "limit_20pct": limit})
            capacity = EventCapacity()
            for exchange in sorted(exchanges):
                if day not in exchange_days[exchange]:
                    continue
                active = [order for order in orders if order.security.exchange == exchange
                          and order.eligible_from.trading_date <= day]
                for order in active:
                    order.security = mapped[order.security.security_id]
                today = {identity: by_day[day] for identity, by_day in index.items()
                         if day in by_day}
                previous_day = calendar.trading_days_between(
                    exchange, day - timedelta(days=60), day - timedelta(days=1))[-1]
                previous = {identity: by_day[previous_day].close
                            for identity, by_day in index.items()
                            if previous_day in by_day and by_day[previous_day].close is not None}
                averages = {identity: adv20(exchange, day, bars[identity], calendar)
                            for identity in securities if securities[identity].exchange == exchange}
                for event in events_for_day(exchange, day, calendar):
                    attempts = match_event(active, event, scenario, today, previous,
                                           state, capacity, averages, params,
                                           account_spec.broker, calendar)
                    seq = store.save_attempts(conn, run_id, seq, attempts)
            # POST_CLOSE：缺价标不可估，既不补零，也不沿用前收。
            prices = {identity: by_day[day].close for identity, by_day in index.items()
                      if day in by_day and by_day[day].close is not None}
            store.save_nav(conn, _valuation(run_id, state, prices, day))
            store.save_orders(conn, orders)
            save_state(conn, state)
        with conn:
            conn.execute("UPDATE sim_run SET status='COMPLETED', params_json=? WHERE run_id=?",
                         (store.to_json(recorded_params), run_id))
    return run_id


def run_pair(intents, account_spec, start, end, params=None, **kwargs):
    """相同意图和内存行情分别运行，账户与容量互相独立。"""
    intents = list(intents)
    if "bars" not in kwargs:
        securities, bars, codes = _load_inputs(intents, start, end,
                                               kwargs.get("calendar", trading_calendar))
        kwargs = {**kwargs, "securities": securities, "bars": bars, "security_codes": codes}
    return tuple(run(intents, account_spec, scenario, start, end, params, **kwargs)
                 for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO))
