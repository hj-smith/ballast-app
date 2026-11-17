"""规则账户回测与每日模拟交易（设计说明 v0.4 §6.4 第二类评价"账户回测/模拟"；卡 SIM-4）。

口径（照卡与设计 §4.3 / §4.4 / §6.4）：
- **一个账户**：共享现金（默认 1,000,000 元）、最多持仓 N 只（默认 5）、整手、税费照
  `ledger.compute_fees`；规则每天出的候选 → 委托 → 撮合 → 成交 → 账本，出费用后净值、回撤、换手。
- **单只目标金额 = 下单时 NAV ÷ 最多持仓数**；参考价用下单前最后一个已知收盘价，数量按申报
  量规则的步长向下取整；`q×P + 买费(q) ≤ 可用现金`。每天新开仓数不超过空位数；候选按
  "规则在账户里的顺序 + 证券代码"排（`scan_candidate` 现无 rank / score 列，已在提问文件写明）。
  已持有的不重复买（`HELD`），同一证券还有活着的买委托也不再下（`PENDING`），没空位记
  `NO_SLOT`，一手都买不起记 `NO_CASH`（detail 区分目标金额不够一手 / 现金不够一手）。
- **入场**：信号收盘后得到，最早参加下一可参与事件（OPEN 情景走次日 OPEN、DAY 情景走次日
  DAY，与 SIM-3 同一 `accept_order`）；没成交的委托次日重新申报、最多 6 次（每次新开委托、
  重算数量与费用），期间占着空位；6 次都不成交就放弃、空位释放。部分成交停追，按已成交数量持有。
- **退出**：固定观察期 = E 之后第 N 个交易日（N ≥ 1，默认取 `candidates.HORIZONS`），海龟
  用 10 日低点退出（收盘 < 此前 10 个交易日最低价的最小值）；卖出在下单后的下一可参与事件，
  卖不出次日再试，不强平、不删仓、不返本金。
- **记账**：复用 SIM-2 的 `save_state` / `sim_nav` 逐日推进与账本（T+1、费用、印花税、过户费、
  整手），公司行动按 `NOT_APPLIED` 并写进参数。
- **基准**：默认沪深 300 价格指数（中证官网 000300，不含分红），账户参数里的 `benchmark`
  记下用哪个代码（`510300` 为 ETF 原价旧口径对照）；报告里写明基准名称。
- **逐日 = 批量**：`paper_step(account, day)` 从库里读回状态前进一步；`backtest()` 用同一套
  逐日逻辑在内存里连续推进。两者共用 `_Run.step`，因此同参数同区间的逐日结果与批量回测
  到分一致；同一天重跑 `paper_step` 直接返回首次结果，不重复记账。
- 公司行动本轮 `NOT_APPLIED`；这些是执行假设下的账户模拟，不构成规则有效性判断。
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from invest.modules.ledger import (
    Account, AccountState, BrokerProfile, Fill, compute_fees, init_schema as init_ledger,
    load_state, save_state, total_qty,
)
from invest.platform import calendar as trading_calendar
from invest.platform.runtime.paths import BUSINESS_DB, SEED_ROOT
from . import store
from .candidates import (
    BENCHMARK_CODE, CachedRuleBook, HORIZON_EXIT, MAX_ATTEMPTS, TURTLE_EXIT_WINDOW, TURTLE_LOW10,
    Candidate, Market, load_signals, use_bulk_risk_status,
)
from .matcher import match_event
from .model import (
    Event, EventCapacity, MarketEvent, Order, OrderStatus, Scenario, Security,
    SimulationParams,
)
from .runner import _valuation
from .timeline import accept_order, cancel_order, events_for_day, make_order

ZERO = Decimal("0")
TERMINAL = {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED,
            OrderStatus.EXPIRED}
ORDER_SOURCE = "PAPER"
ACCOUNT_STATUS_RUNNING = "RUNNING"
LIVE, DONE, ABANDONED = "LIVE", "DONE", "ABANDONED"
DISCLAIMER = ("执行假设下的账户回测 / 模拟，不构成规则有效性判断；"
              "第一次宣称有效前须过关口 2。")


@dataclass(frozen=True)
class Policy:
    """账户参数（可改默认值，建账户时整份存进 run 参数）。"""

    opening_cash: Decimal = Decimal("1000000")
    max_positions: int = 5
    max_attempts: int = MAX_ATTEMPTS
    exit_mode: str | None = None            # None = 按规则默认（海龟 10 日低点，其余观察期）
    stop_loss: Decimal | None = None        # 默认不设；以后可开
    turtle_window: int = TURTLE_EXIT_WINDOW
    scenario: Scenario = Scenario.OPEN_SCENARIO
    benchmark: str = BENCHMARK_CODE          # 基准代码：默认沪深300价格指数 000300
    params: SimulationParams = field(default_factory=SimulationParams)
    broker: BrokerProfile = field(default_factory=BrokerProfile)

    def row(self) -> dict:
        return {
            "opening_cash": self.opening_cash, "max_positions": self.max_positions,
            "max_attempts": self.max_attempts, "exit_mode": self.exit_mode,
            "stop_loss": self.stop_loss, "turtle_window": self.turtle_window,
            "scenario": self.scenario, "params": asdict(self.params),
            "broker": asdict(self.broker), "benchmark": self.benchmark,
        }


def _policy(row: dict) -> Policy:
    params = row["params"]
    broker = row["broker"]
    return Policy(
        opening_cash=Decimal(row["opening_cash"]), max_positions=row["max_positions"],
        max_attempts=row["max_attempts"], exit_mode=row["exit_mode"],
        stop_loss=None if row["stop_loss"] is None else Decimal(row["stop_loss"]),
        turtle_window=row["turtle_window"], scenario=Scenario(row["scenario"]),
        benchmark=row["benchmark"], params=SimulationParams(
            open_participation=Decimal(params["open_participation"]),
            day_participation=Decimal(params["day_participation"]),
            close_participation=Decimal(params["close_participation"]),
            slippage_bps=Decimal(params["slippage_bps"]),
            compute_delay=timedelta(seconds=params["compute_delay"]),
            submit_delay=timedelta(seconds=params["submit_delay"]),
            corporate_actions=params["corporate_actions"]),
        broker=BrokerProfile(
            commission_rate=Decimal(broker["commission_rate"]),
            min_commission=Decimal(broker["min_commission"]),
            rounding=Decimal(broker["rounding"]),
            included_components=tuple(broker["included_components"])))


@dataclass(frozen=True)
class StepResult:
    """一个交易日的推进结果；重复推进同一天时原样返回首次结果。"""

    account_id: str
    trading_date: date
    nav: Decimal | None
    entries: int
    exits: int
    orders_created: int
    skipped: tuple = ()
    note: str | None = None


_RULES: CachedRuleBook | None = None


def _rulebook() -> CachedRuleBook:
    global _RULES
    if _RULES is None:
        from invest.modules.ledger import load_seed
        _RULES = CachedRuleBook(load_seed(SEED_ROOT / "A股交易规则种子.csv").rows)
    return _RULES


def _optional_date(text):
    return None if text is None else date.fromisoformat(text)


def _order_from_detail(detail: dict) -> Order:
    """把 `sim_order.detail_json` 还原成委托（前向模拟次日续跑用同一条记录）。"""
    raw = detail["security"]
    security = Security(raw["security_id"], raw["exchange"], raw["board"],
                        raw["instrument_type"], raw["risk_status"],
                        _optional_date(raw["st_observed_from"]),
                        _optional_date(raw["list_date"]), raw["limit_20pct"])
    eligible = detail["eligible_from"]
    return Order(
        detail["order_id"], detail["run_id"], security, detail["side"], detail["qty"],
        datetime.fromisoformat(detail["visible_at"]),
        datetime.fromisoformat(detail["computed_at"]),
        datetime.fromisoformat(detail["submitted_at"]),
        datetime.fromisoformat(detail["effective_at"]),
        limit_price=(None if detail["limit_price"] is None
                     else Decimal(detail["limit_price"])),
        at_close=detail["at_close"],
        visible_mapped_to_open=detail["visible_mapped_to_open"],
        time_in_force=detail["time_in_force"], source=detail["source"],
        status=OrderStatus(detail["status"]), filled_qty=detail["filled_qty"],
        eligible_from=(None if eligible is None else MarketEvent(
            date.fromisoformat(eligible["trading_date"]), Event(eligible["event"]),
            datetime.fromisoformat(eligible["at"]), eligible["event_seq"])))


class _Run:
    """一个账户的逐日推进：撮合、成交落账、顺延 / 放弃、到期退出、新开仓、估值。"""

    def __init__(self, conn, row, market: Market, calendar=trading_calendar):
        self.conn = conn
        self.calendar = calendar
        self.account = row["account_id"]
        self.run_id = row["run_id"]
        self.policy = _policy(row["policy_json"])
        self.rule_ids = row["rule_ids"]
        self.rules = _rulebook()
        self.market = market
        self.state = load_state(conn, self.account, self.rules)
        self.positions = {item["position_id"]: item
                          for item in store.load_positions(conn, self.account)}
        self.metas = {item["order_id"]: item
                      for item in store.load_strategy_orders(conn, self.account)}
        details = {item["order_id"]: item["detail"]
                   for item in store.load_order_details(conn, self.run_id)}
        self.orders, self.order_rank = {}, {}
        for order_id, meta in self.metas.items():
            if meta["status"] != LIVE:
                continue
            self.orders[order_id] = _order_from_detail(details[order_id])
            self.order_rank[order_id] = int(order_id.rsplit(":O", 1)[1])
        self.order_index = store.next_order_index(conn, self.run_id)
        self.position_index = len(self.positions)
        self.seq = store.next_attempt_seq(conn, self.run_id)
        self.skip_seq = store.next_skip_seq(conn, self.account)
        self.capacity = EventCapacity()
        self.orders_to_save, self.metas_to_save = {}, {}
        self.positions_to_save, self.skips = {}, []
        self.attempts_today, self.attempt_reason = [], {}
        self.entries = self.exits = self.created = 0
        self.day = None

    # ---------------------------------------------------------------- 一天
    def step(self, day: date, signals) -> store.Nav:
        self.attempts_today, self.attempt_reason = [], {}
        self.entries = self.exits = self.created = 0
        self.skips = []
        prices = self._prices(day)
        self.state.advance_to(day)
        self._match(day)
        self._open_fills()
        self._advance_orders(day)
        self._exits_due(day)
        self._entries(day, signals)
        return self._value(day, prices)

    def _prices(self, day: date) -> dict:
        return {security_id: history[day].close
                for security_id, history in self.market.bars.items()
                if day in history and history[day].close is not None}

    def _match(self, day: date) -> None:
        exchanges = sorted({order.security.exchange for order in self.orders.values()})
        for exchange in exchanges:
            if not self.calendar.trading_days_between(exchange, day, day):
                continue
            active = sorted((order for order in self.orders.values()
                             if order.security.exchange == exchange
                             and order.eligible_from.trading_date <= day),
                            key=lambda order: self.order_rank[order.order_id])
            if not active:
                continue
            wanted = {order.security.security_id for order in active}
            for order in active:
                order.security = self.market.securities[order.security.security_id]
            today = {item: self.market.bars[item][day] for item in wanted
                     if day in self.market.bars.get(item, {})}
            previous_day = self.calendar.trading_days_between(
                exchange, day - timedelta(days=60), day - timedelta(days=1))[-1]
            previous = {item: self.market.bars[item][previous_day].close for item in wanted
                        if previous_day in self.market.bars.get(item, {})
                        and self.market.bars[item][previous_day].close is not None}
            averages = {item: self.market.adv20(item, day) for item in wanted}
            for event in events_for_day(exchange, day, self.calendar):
                batch = match_event(active, event, self.policy.scenario, today, previous,
                                    self.state, self.capacity, averages, self.policy.params,
                                    self.policy.broker, self.calendar)
                self.seq = store.save_attempts(self.conn, self.run_id, self.seq, batch)
                for attempt in batch:
                    self.attempts_today.append(attempt)
                    if attempt.reason != "EXPIRED":
                        self.attempt_reason[attempt.order_id] = attempt.reason
                    self._touch_order(attempt.order_id)

    def _touch_order(self, order_id: str) -> None:
        self.orders_to_save[order_id] = self.orders[order_id]
        self.metas_to_save[order_id] = self.metas[order_id]

    def _open_fills(self) -> None:
        for attempt in self.attempts_today:
            if not attempt.filled_qty:
                continue
            meta = self.metas[attempt.order_id]
            if meta["kind"] == "ENTRY":
                self._open_position(attempt, meta)
            else:
                self._close_position(attempt, meta)

    def _open_position(self, attempt, meta) -> None:
        position_id = f"{self.run_id}:P{self.position_index}"
        self.position_index += 1
        security = self.orders[meta["order_id"]].security
        due = None
        if meta["exit_mode"] == HORIZON_EXIT:
            due = self.calendar.add_trading_days(security.exchange, attempt.trading_date,
                                                 meta["horizon"])
        self.positions[position_id] = {
            "position_id": position_id, "account_id": self.account,
            "security_id": meta["security_id"], "rule_ids": meta["rule_ids"],
            "entry_day": attempt.trading_date, "entry_order_id": meta["order_id"],
            "entry_qty": attempt.filled_qty, "qty": attempt.filled_qty,
            "entry_price": attempt.fill.price,
            "entry_fees": sum((item.amount for item in attempt.fees), ZERO),
            "exit_mode": meta["exit_mode"], "horizon": meta["horizon"],
            "exit_due_day": due, "exit_order_id": None, "exit_day": None,
            "exit_price": None, "exit_fees": ZERO, "exit_gross": ZERO,
            "status": "OPEN", "realized_pnl": None,
        }
        self.positions_to_save[position_id] = self.positions[position_id]
        meta["position_id"] = position_id
        self.entries += 1

    def _close_position(self, attempt, meta) -> None:
        position = self.positions[meta["position_id"]]
        fees = sum((item.amount for item in attempt.fees), ZERO)
        position["qty"] -= attempt.filled_qty
        position["exit_day"] = attempt.trading_date
        position["exit_price"] = attempt.fill.price
        position["exit_fees"] += fees
        position["exit_gross"] += attempt.filled_qty * attempt.fill.price
        if position["qty"] <= 0:
            position["status"] = "CLOSED"
            position["realized_pnl"] = (position["exit_gross"]
                                        - position["entry_qty"] * position["entry_price"]
                                        - position["entry_fees"] - position["exit_fees"])
            self.exits += 1
        self.positions_to_save[position["position_id"]] = position

    def _advance_orders(self, day: date) -> None:
        """今天参加过撮合的委托：成交的收尾，零成交的次日重新申报或放弃。"""
        attempted = {attempt.order_id for attempt in self.attempts_today
                     if attempt.reason != "EXPIRED"}
        for order_id in sorted(attempted, key=lambda item: self.order_rank[item]):
            meta, order = self.metas[order_id], self.orders[order_id]
            if meta["status"] != LIVE:
                continue
            if order.filled_qty:
                if order.remaining_qty:
                    cancel_order(order)
                    meta["note"] = "PARTIAL_STOP"
                meta["status"] = DONE
                self._touch_order(order_id)
                continue
            attempt = meta["attempt"] + 1
            if attempt >= self.policy.max_attempts:
                meta["status"] = ABANDONED
                meta["note"] = self.attempt_reason.get(order_id)
                self._touch_order(order_id)
                continue
            meta["status"] = DONE
            self._touch_order(order_id)
            self._resubmit(meta, attempt, day)

    def _resubmit(self, meta, attempt, day: date) -> None:
        security_id = meta["security_id"]
        if meta["kind"] == "ENTRY":
            qty, _ = self._entry_quantity(security_id, day)
            if qty == 0:
                meta["status"] = ABANDONED
                meta["note"] = "NO_CASH"
                self._touch_order(meta["order_id"])
                self._skip(day, security_id, meta["rule_ids"], "NO_CASH", "RETRY")
                return
        else:
            qty = total_qty(self.state, security_id)
            if qty == 0:
                return
        self._submit(meta, meta["kind"], security_id, qty, day, attempt)

    def _submit(self, meta: dict, kind: str, security_id: str, qty: int, day: date,
                attempt: int = 0) -> Order:
        security = self.market.securities[security_id]
        side = "BUY" if kind == "ENTRY" else "SELL"
        order = make_order(f"{self.run_id}:O{self.order_index}", self.run_id, security,
                           side, qty,
                           self.calendar.session_close_utc(security.exchange, day),
                           self.policy.params, source=ORDER_SOURCE)
        accept_order(order, self.policy.scenario, self.calendar)
        self.order_index += 1
        self.order_rank[order.order_id] = self.order_index - 1
        meta = {**meta, "order_id": order.order_id, "account_id": self.account,
                "kind": kind, "security_id": security_id, "attempt": attempt,
                "signal_day": day, "status": LIVE}
        self.metas[order.order_id] = meta
        self.orders[order.order_id] = order
        self.orders_to_save[order.order_id] = order
        self.metas_to_save[order.order_id] = meta
        self.created += 1
        return order

    def _exits_due(self, day: date) -> None:
        for position in self.positions.values():
            if position["status"] != "OPEN":
                continue
            security_id = position["security_id"]
            if (position["exit_mode"] == TURTLE_LOW10 and position["exit_due_day"] is None
                    and day > position["entry_day"] and self._turtle_hit(security_id, day)):
                position["exit_due_day"] = day
                self.positions_to_save[position["position_id"]] = position
            if position["exit_due_day"] != day:
                continue
            if any(meta["status"] == LIVE and meta["position_id"] == position["position_id"]
                   for meta in self.metas.values()):
                continue
            qty = total_qty(self.state, security_id)
            if qty == 0:
                continue
            order = self._submit({"kind": "EXIT", "rule_id": position["rule_ids"][0],
                                  "rule_ids": position["rule_ids"],
                                  "position_id": position["position_id"],
                                  "exit_mode": position["exit_mode"],
                                  "horizon": position["horizon"],
                                  "exit_due_day": position["exit_due_day"],
                                  "note": None},
                                 "EXIT", security_id, qty, day)
            position["exit_order_id"] = order.order_id
            self.positions_to_save[position["position_id"]] = position

    def _turtle_hit(self, security_id: str, day: date) -> bool:
        window = self.policy.turtle_window
        history = self.market.bars.get(security_id, {})
        index = self.market.index_of[day]
        earlier = self.market.days[max(0, index - window):index]
        lows = [history[item].low for item in earlier
                if item in history and history[item].low is not None]
        bar = history.get(day)
        return (len(lows) == window and bar is not None and bar.close is not None
                and bar.close < min(lows))

    def _entries(self, day: date, signals) -> None:
        groups: dict[str, list[Candidate]] = {}
        for candidate in signals:
            groups.setdefault(candidate.security_id, []).append(candidate)
        held = {item["security_id"] for item in self.positions.values()
                if item["status"] == "OPEN"}
        pending = {meta["security_id"] for meta in self.metas.values()
                   if meta["status"] == LIVE and meta["kind"] == "ENTRY"}
        free = self.policy.max_positions - len(held) - len(pending)
        for security_id in self._ranked(groups):
            candidates = groups[security_id]
            rules = [candidate.rule_id for candidate in candidates]
            if security_id in held:
                self._skip(day, security_id, rules, "HELD")
                continue
            if security_id in pending:
                self._skip(day, security_id, rules, "PENDING")
                continue
            if free <= 0:
                self._skip(day, security_id, rules, "NO_SLOT")
                continue
            qty, reason = self._entry_quantity(security_id, day)
            if qty == 0:
                self._skip(day, security_id, rules, "NO_CASH", reason)
                continue
            primary = candidates[0]
            self._submit({"kind": "ENTRY", "rule_id": primary.rule_id, "rule_ids": rules,
                          "position_id": None,
                          "exit_mode": self.policy.exit_mode or primary.exit_mode,
                          "horizon": primary.horizon,
                          "exit_due_day": None, "note": None},
                         "ENTRY", security_id, qty, day)
            free -= 1

    def _ranked(self, groups: dict[str, list[Candidate]]) -> list[str]:
        def key(item):
            candidates = item[1]
            return (min(self.rule_ids.index(candidate.rule_id) for candidate in candidates),
                    item[0])
        return [security_id for security_id, _ in sorted(groups.items(), key=key)]

    def _reference(self, security_id: str, day: date) -> Decimal | None:
        """下单前最后一个已知收盘价（含当日收盘，信号在收盘后算出）。"""
        history = self.market.bars.get(security_id, {})
        for item in reversed(self.market.days[:self.market.index_of[day] + 1]):
            bar = history.get(item)
            if bar is not None and bar.close is not None:
                return bar.close
        return None

    def _nav(self, day: date) -> Decimal:
        holding = ZERO
        for position in self.positions.values():
            if position["qty"] <= 0:
                continue
            reference = self._reference(position["security_id"], day)
            holding += position["qty"] * (reference or ZERO)
        return self.state.cash + holding

    def _entry_quantity(self, security_id: str, day: date) -> tuple[int, str | None]:
        security = self.market.securities[security_id]
        reference = self._reference(security_id, day)
        if reference is None:
            return 0, "NO_REFERENCE_CLOSE"
        rule = self.rules.quantity_rule(security.exchange, security.board,
                                        security.instrument_type, day)
        minimum, step = rule["buy_min_qty"], rule["buy_step_qty"]
        if minimum is None or step is None:
            return 0, "LOT_RULE"
        target = self._nav(day) / self.policy.max_positions
        qty = int(target / reference)
        qty = 0 if qty < minimum else minimum + (qty - minimum) // step * step
        if qty == 0:
            return 0, "TARGET_BELOW_ONE_LOT"
        while qty > 0 and self._cost(security, qty, reference, day) > self.state.cash:
            qty = 0 if qty <= minimum else qty - step
        return qty, (None if qty else "CASH_BELOW_ONE_LOT")

    def _cost(self, security: Security, qty: int, reference: Decimal, day: date) -> Decimal:
        fill = Fill(f"{self.run_id}:QUOTE:{qty}", None, security.security_id,
                    security.exchange, security.board, security.instrument_type, "BUY",
                    qty, reference, day,
                    self.calendar.session_close_utc(security.exchange, day), ORDER_SOURCE)
        fees = compute_fees(fill, self.state, self.policy.broker, self.rules)
        return qty * reference + sum((item.amount for item in fees), ZERO)

    def _skip(self, day: date, security_id: str, rule_ids, reason: str,
              detail: str | None = None) -> None:
        self.skips.append({"account_id": self.account, "seq": self.skip_seq,
                           "trading_date": day, "security_id": security_id,
                           "rule_id": rule_ids[0] if rule_ids else None,
                           "reason": reason, "detail": detail})
        self.skip_seq += 1

    def _value(self, day: date, prices: dict) -> store.Nav:
        held = {item for item in (position["security_id"]
                                  for position in self.positions.values()
                                  if position["qty"] > 0)}
        return _valuation(self.run_id, self.state,
                          {item: prices[item] for item in held if item in prices}, day)

    # ---------------------------------------------------------------- 落库
    def flush(self) -> None:
        store.save_orders(self.conn, list(self.orders_to_save.values()))
        store.save_strategy_orders(self.conn, list(self.metas_to_save.values()))
        store.save_positions(self.conn, list(self.positions_to_save.values()))
        store.save_skips(self.conn, self.skips)
        self.orders_to_save, self.metas_to_save, self.positions_to_save = {}, {}, {}
        self.skips = []


# ---------------------------------------------------------------- 建账户与推进


def _load_signals(rule_ids, start: date, end: date) -> list[Candidate]:
    """读扫描候选；扫描是成批跑的，账户只挂其中一条时按那次扫描的规则集读、再按账户规则筛。"""
    wanted = sorted(rule_ids)
    with sqlite3.connect(BUSINESS_DB) as conn:
        sets = [json.loads(row[0]) for row in conn.execute(
            "SELECT DISTINCT rule_ids FROM scan_run WHERE mode='RANGE' "
            "AND trading_date BETWEEN ? AND ?", (start.isoformat(), end.isoformat()))]
    sets = [item for item in sets if set(wanted) <= set(item)]
    chosen = next((item for item in sets if sorted(item) == wanted),
                  min(sets, key=len) if sets else wanted)
    return [candidate for candidate in load_signals(sorted(chosen), start, end)
            if candidate.rule_id in wanted]


def paper_create(name, policy: Policy, rule_ids, start_day: date,
                 calendar=trading_calendar) -> str:
    """建一个前向模拟账户（一个账户 = 一个 run × 一个执行情景），返回 account_id。"""
    rule_ids = sorted(rule_ids)
    run_id = uuid4().hex
    account_id = f"SIM:{run_id}"
    state = AccountState(Account(account_id, "PAPER", "CNY",
                                 opening_cash=policy.opening_cash,
                                 opening_as_of=start_day), rules=_rulebook())
    params = {**policy.row(), "rule_ids": rule_ids,
              "corporate_actions": policy.params.corporate_actions,
              "account_type": "PAPER",
              "signal_rank": "RULE_ORDER_THEN_SECURITY_CODE"}
    with store.connect() as conn:
        store.init_schema(conn)
        init_ledger(conn)
        store.save_run(conn, run_id, policy.scenario, params, start_day, start_day)
        save_state(conn, state)
        store.save_account(conn, {
            "account_id": account_id, "name": name, "run_id": run_id,
            "scenario": policy.scenario.value,
            "policy_json": {**policy.row(), "signal_rank": "RULE_ORDER_THEN_SECURITY_CODE"},
            "rule_ids": rule_ids, "start_day": start_day,
            "current_day": None, "status": ACCOUNT_STATUS_RUNNING,
            "created_at": datetime.now(timezone.utc).isoformat()})
    return account_id


def _record(conn, run: _Run, day: date, nav: store.Nav, note: str | None) -> StepResult:
    skipped = tuple((row["security_id"], row["reason"]) for row in run.skips)
    entries, exits, created = run.entries, run.exits, run.created
    run.flush()
    store.save_nav(conn, nav)
    save_state(conn, run.state)
    store.save_step(conn, {
        "account_id": run.account, "trading_date": day, "nav": nav.nav, "cash": nav.cash,
        "stock_value": nav.stock_value, "receivable": nav.receivable,
        "entries": entries, "exits": exits, "orders_created": created,
        "note": note, "completed_at": datetime.now(timezone.utc)})
    store.update_account(conn, run.account, day, day, ACCOUNT_STATUS_RUNNING)
    return StepResult(run.account, day, nav.nav, entries, exits, created, skipped, note)


def paper_step(account, day: date, *, market: Market | None = None, signals=None,
               calendar=trading_calendar) -> StepResult:
    """前进一个交易日：先撮合昨天及以前挂着的委托和到期退出，再用当天扫描结果生成明天的委托。

    同一天重跑直接返回首次结果，既不重复记账也不改账。
    """
    use_bulk_risk_status()
    with store.connect() as conn:
        store.init_schema(conn)
        init_ledger(conn)
        row = store.load_account(conn, account)
        done = store.get_step(conn, account, day)
        if done is not None:
            skips = [item for item in store.load_skips(conn, account)
                     if item["trading_date"] == day]
            return StepResult(account, day, done["nav"], done["entries"], done["exits"],
                              done["orders_created"],
                              tuple((item["security_id"], item["reason"]) for item in skips),
                              "ALREADY_COMPLETED")
        if row["current_day"] is not None and day <= row["current_day"]:
            raise ValueError(f"paper_step 只能前进：{account} 已到 "
                             f"{row['current_day']}，请求 {day}")
        today_signals = (_load_signals(row["rule_ids"], day, day)
                         if signals is None else list(signals))
        if market is None:
            needed = ({item["security_id"] for item in store.load_positions(conn, account)
                       if item["qty"] > 0}
                      | {item["security_id"] for item in store.load_strategy_orders(conn, account)
                         if item["status"] == LIVE}
                      | {candidate.security_id for candidate in today_signals})
            market = Market.load(sorted(needed), day - timedelta(days=90), day,
                                 calendar=calendar)
        run = _Run(conn, row, market, calendar)
        nav = run.step(day, today_signals)
        return _record(conn, run, day, nav, None)


def backtest(name, policy: Policy, rule_ids, start: date, end: date, *,
             calendar=trading_calendar) -> str:
    """同参数、同区间的批量回测：建账户后在内存里逐日推进（与 `paper_step` 同一 `_Run.step`）。"""
    rule_ids = sorted(rule_ids)
    account = paper_create(name, policy, rule_ids, start, calendar)
    signals = _load_signals(rule_ids, start, end)
    market = Market.load(sorted({candidate.security_id for candidate in signals}),
                         start - timedelta(days=90), end, calendar=calendar)
    by_day: dict[date, list[Candidate]] = {}
    for candidate in signals:
        by_day.setdefault(candidate.signal_day, []).append(candidate)
    with store.connect() as conn:
        store.init_schema(conn)
        init_ledger(conn)
        row = store.load_account(conn, account)
        run = _Run(conn, row, market, calendar)
        last = start
        for day in calendar.trading_days_between("SSE", start, end):
            nav = run.step(day, by_day.get(day, []))
            _record(conn, run, day, nav, None)
            last = day
        with conn:
            conn.execute("UPDATE sim_run SET status='COMPLETED' WHERE run_id=?", (row["run_id"],))
        store.update_account(conn, account, last, end, "COMPLETED")
    return row["run_id"]


# ---------------------------------------------------------------- 报告


def _percent(value) -> str:
    return "—" if value is None else f"{float(value) * 100:+.2f}%"


def _ratio(value) -> str:
    return "—" if value is None else f"{float(value) * 100:.2f}%"


def _counts(values: dict) -> str:
    return " ".join(f"{key}={count}" for key, count in sorted(values.items())) or "无"


_BENCHMARKS: dict[tuple[date, date, str], tuple] = {}


def _benchmark(first: date, last: date, benchmark: str = BENCHMARK_CODE,
               calendar=trading_calendar):
    key = (first, last, benchmark)
    if key not in _BENCHMARKS:
        market = Market.load([], first, last, benchmark_code=benchmark, calendar=calendar)
        _BENCHMARKS[key] = (*market.benchmark_return(first, last), market.benchmark_label)
    return _BENCHMARKS[key]


def account_report(run, calendar=trading_calendar) -> dict:
    """一个账户（一个情景）的费用后净值、回撤、换手、费用、胜率、受阻与基准。"""
    with store.connect() as conn:
        account = next(row for row in store.load_accounts(conn) if row["run_id"] == run)
        curve = store.load_nav(run)
        positions = store.load_positions(conn, account["account_id"])
        skips = store.load_skips(conn, account["account_id"])
        blocked = dict(conn.execute(
            "SELECT reason, COUNT(*) FROM sim_attempt WHERE run_id=? AND reason != 'FILLED' "
            "GROUP BY reason", (run,)))
        fills = conn.execute("SELECT side, qty, price, trading_date FROM ledger_fill "
                             "WHERE account_id=? ORDER BY seq",
                             (account["account_id"],)).fetchall()
        fees = sum((Decimal(row[0]) for row in conn.execute(
            "SELECT amount FROM ledger_fee_item WHERE account_id=?",
            (account["account_id"],))), ZERO)
        failed_sells = dict(conn.execute(
            "SELECT o.position_id, COUNT(*) FROM sim_attempt a JOIN strategy_order o "
            "ON a.order_id = o.order_id WHERE o.account_id=? AND o.kind='EXIT' "
            "AND a.reason NOT IN ('FILLED', 'EXPIRED') GROUP BY o.position_id",
            (account["account_id"],)))
    policy = account["policy_json"]
    opening = Decimal(policy["opening_cash"])
    navs = [(item.trading_date, item.nav) for item in curve]
    valued = [(day, nav) for day, nav in navs if nav is not None]
    ending = navs[-1][1] if navs else None
    total = None if ending is None else ending / opening - 1
    days = len(navs)
    annual = None
    if total is not None and days > 1:
        annual = Decimal(str((1 + float(total)) ** (252 / days) - 1))
    returns = [float(current[1] / previous[1] - 1)
               for previous, current in zip(valued, valued[1:]) if previous[1]]
    volatility = (Decimal(str(_stdev(returns) * math.sqrt(252))) if len(returns) > 1
                  else None)
    peak, peak_day, drawdown, interval = opening, None, ZERO, (None, None)
    for day, nav in valued:
        peak_day = day if peak_day is None else peak_day
        if peak and (peak - nav) / peak > drawdown:
            drawdown, interval = (peak - nav) / peak, (peak_day, day)
        if nav > peak:
            peak, peak_day = nav, day
    amounts = sum((Decimal(row[1]) * Decimal(row[2]) for row in fills), ZERO)
    mean_nav = (sum((nav for _, nav in valued), ZERO) / len(valued)) if valued else None
    turnover = (amounts / mean_nav / (Decimal(days) / 252)
                if mean_nav and days else None)
    closed = [item for item in positions if item["status"] == "CLOSED"]
    wins = sum(1 for item in closed if (item["realized_pnl"] or ZERO) > 0)
    holding = [len(calendar.trading_days_between("SSE", item["entry_day"], item["exit_day"])) - 1
               for item in closed]
    occupancy = [item.stock_value / item.nav for item in curve
                 if item.nav is not None and item.stock_value is not None]
    occupied = (sum(occupancy, ZERO) / len(occupancy)) if occupancy else None
    benchmark, benchmark_status, benchmark_label = _benchmark(
        navs[0][0], navs[-1][0], policy["benchmark"], calendar)
    skip_counts: dict[str, int] = {}
    for item in skips:
        skip_counts[item["reason"]] = skip_counts.get(item["reason"], 0) + 1
    position_of = {day: position for position, (day, _) in enumerate(navs)}
    delayed = []
    for item in positions:
        if item["exit_due_day"] not in position_of:
            continue
        start = position_of[item["exit_due_day"]]
        end = position_of.get(item["exit_day"], len(navs) - 1)
        extra, failed = end - start - 1, failed_sells.get(item["position_id"], 0)
        if extra > 0 or failed:
            delayed.append((extra, failed, item["security_id"], item["exit_due_day"],
                            item["exit_day"]))
    delayed.sort(key=lambda row: (-row[0], -row[1], row[2]))
    return {
        "run_id": run, "name": account["name"], "scenario": account["scenario"],
        "rule_ids": account["rule_ids"], "start_day": navs[0][0], "end_day": navs[-1][0],
        "trading_days": days, "opening_cash": opening, "ending_nav": ending,
        "total_return": total, "annualized": annual, "max_drawdown": drawdown,
        "drawdown_interval": interval, "volatility": volatility, "turnover": turnover,
        "fees": fees, "fees_ratio": fees / opening, "fill_count": len(fills),
        "closed_positions": len(closed), "open_positions": len(positions) - len(closed),
        "win_rate": (Decimal(wins) / len(closed)) if closed else None,
        "average_holding_days": (Decimal(sum(holding)) / len(holding)) if holding else None,
        "average_position_occupancy": occupied, "blocked": blocked,
        "skips": skip_counts, "blocked_exits": delayed[:5],
        "signal_rank": policy.get("signal_rank", "RULE_ORDER_THEN_SECURITY_CODE"),
        "benchmark": benchmark, "benchmark_status": benchmark_status,
        "benchmark_code": policy["benchmark"],
        "benchmark_label": benchmark_label, "positions": positions,
        "unvalued_days": sum(1 for _, nav in navs if nav is None),
        "disclaimer": DISCLAIMER,
    }


def _stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


_ROWS = (
    ("期末费用后净值", "ending_nav"), ("总收益", "total_return"),
    ("年化收益（252 日）", "annualized"), ("最大回撤", "max_drawdown"),
    ("最大回撤区间", "drawdown_interval"), ("年化波动", "volatility"),
    ("换手率（年化）", "turnover"), ("费用合计", "fees"),
    ("费用占初始资金", "fees_ratio"), ("成交笔数", "fill_count"),
    ("已平仓笔数", "closed_positions"), ("未平仓笔数", "open_positions"),
    ("胜率", "win_rate"), ("平均持有天数", "average_holding_days"),
    ("平均仓位占用", "average_position_occupancy"), ("缺估值天数", "unvalued_days"),
)


def format_account_report(reports) -> list[str]:
    """把一到两个情景的账户报告并排打印（金额单位元，比例一律小数）。"""
    reports = list(reports)
    head = reports[0]
    lines = [f"账户 {head['name']} ｜ 规则 {', '.join(head['rule_ids'])} ｜ "
             f"{head['start_day']}—{head['end_day']} ｜ 交易日 {head['trading_days']} ｜ "
             f"初始资金 {head['opening_cash']}",
             "指标 ｜ " + " ｜ ".join(report["scenario"] for report in reports)]
    for label, key in _ROWS:
        cells = []
        for report in reports:
            value = report[key]
            if key in ("ending_nav", "fees"):
                cells.append("—" if value is None else f"{value:.2f}")
            elif key == "drawdown_interval":
                cells.append("无" if value[0] is None else
                             f"{value[0]}→{value[1]}")
            elif key in ("total_return", "annualized"):
                cells.append(_percent(value))
            elif key in ("max_drawdown", "volatility"):
                cells.append(_ratio(value))
            elif key in ("turnover", "fees_ratio", "win_rate", "average_position_occupancy"):
                cells.append(_ratio(value))
            elif key == "average_holding_days":
                cells.append("—" if value is None else f"{value:.2f}")
            else:
                cells.append("—" if value is None else str(value))
        lines.append(f"{label} ｜ " + " ｜ ".join(cells))
    lines.append("委托受阻（尝试数）｜ " + " ｜ ".join(_counts(report["blocked"])
                                                    for report in reports))
    lines.append("跳过（信号数）｜ " + " ｜ ".join(_counts(report["skips"])
                                                 for report in reports))
    lines.append("卖不出最长（到期后多等的交易日 / 未成交卖委托次数）｜ " + " ｜ ".join(
        "；".join(f"{item[2]} 多等 {item[0]} 日/失败 {item[1]} 次"
                 + ("（数据末仍未平仓）" if item[4] is None else "")
                 for item in report["blocked_exits"]) or "无"
        for report in reports))
    lines.append("信号排序：规则在账户 rule_ids 里的顺序 + 证券代码"
                 "（scan_candidate 无 rank / score，未按信号强度排序）")
    lines.append("基准（" + head["benchmark_label"] + "）｜ " + " ｜ ".join(
        "—（" + report["benchmark_status"] + "）" if report["benchmark"] is None
        else f"{_percent(report['benchmark'])}（{report['benchmark_status']}）"
        for report in reports))
    lines.append(DISCLAIMER)
    return lines
