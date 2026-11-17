"""候选状态机与候选研究口径（设计说明 v0.4 §6.4；关口 1 判定"必须改 2"；卡 SIM-3）。

口径（照卡与设计）：
- **每个候选独立**：独立虚拟资金（默认 100000 元）、独立撮合容量，闲置现金保留；不与其他候选
  共享现金或容量。数量按"信息可见时已知的最后收盘价"折成整数股，撮合器再按申报格点与
  `q×P+买费(q) ≤ 现金` 收口（含费不超支）。
- **入场**：信号收盘后算出，最早取"下一可参与事件"（`OPEN_SCENARIO` 走次日 `OPEN`，
  `DAY_SCENARIO` 走次日 `DAY`）。首次尝试 a0 起最多顺延 a1…a5，共 6 次；每次**新开委托**、
  重算数量与费用；当日有成交即停止追买，按首笔成交日与成交价定 E。6 次零成交 → `NOT_ENTERED`，
  交易收益不定义。
- **持有与退出**：N 为 E 之后第 N 个交易日（N ≥ 1），默认取规则文档的建议观察期；海龟另跑
  规则自带的 10 日低点退出（`TURTLE_LOW10`），并另报固定 horizon。到期用"到期后下一可参与
  事件"卖出，**不回填 E+N 当日收盘价**；退出同样 a0 起最多 6 次。数据内 6 次都卖不出 →
  `OPEN_AT_END`，按最后可用收盘价估值、保留风险，不删仓、不返本金。
- **数据截止 ≠ 受阻**：需要的事件日落在已落盘行情最后一个交易日之后时，**不算一次尝试、
  不定终态**——没入场的留 `WAITING_ENTRY`，已入场但到期退出事件在数据末之后的留
  `WAITING_EXIT`（按最后收盘估值，R 是"浮动·观察期未结束"）。`NOT_ENTERED` 只表示数据内
  6 次真实尝试都零成交，`OPEN_AT_END` 只表示数据内 6 次退出都卖不出；数据内的停牌 / 缺行情
  （`NO_BAR`）照旧算一次尝试。
- **收益**：全部已入场候选统一 `R = (期末现金 + 证券市值 + 应收 − 应付 − 100000) / 100000`；
  另列"已投资本金收益"（分母是实际投入的本金含买入费用），两者不混。应付一律 0（无融资融券）。
- 公司行动本轮 `corporate_actions = "NOT_APPLIED"`（等账本公司行动接进模拟后再改）。
- **基准**：默认沪深300**价格指数**（中证官网 000300 收盘，不含分红）；`benchmark` 参数可换
  `510300`（ETF 原价，旧口径对照）或其他已入库指数代码。缺数据时列状态、不补零。同时列
  "实际持有区间"和"固定信号期限"两种基准，报告里写明用的是哪一个；给了对照就两行并列。
- 报告按规则 × 情景给信号数、入场受阻（按原因）、未入场、已完成、未完成、缺数据、完成交易
  R 分布、全部已入场的 R 均值、MFE/MAE、基准。**完成组均值不是总体**（反例见 §6.4）。
- 这些是执行假设下的候选研究统计，不构成规则有效性判断；第一次宣称有效前须过关口 2。
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum

import numpy as np
import pandas as pd

from invest.modules.data import STD_SECURITIES_PATH
from invest.modules.data.index_bars import load_index_daily
from invest.modules.ledger import (
    Account, AccountState, BrokerProfile, RuleBook, load_seed, total_qty,
)
from invest.modules.screening import filters
from invest.modules.screening.features import load_bars
from invest.platform import calendar as trading_calendar
from invest.platform.runtime.paths import BUSINESS_DB, SEED_ROOT
from . import matcher as matcher_module
from . import store
from .matcher import match_order
from .model import DailyBar, EventCapacity, Scenario, Security, SimulationParams
from .timeline import accept_order, make_order

ZERO = Decimal("0")
DEFAULT_CASH = Decimal("100000")
MAX_ATTEMPTS = 6
CALC_VERSION = "SIM3-v2"
TURTLE_EXIT_WINDOW = 10
TURTLE_LOW10 = "TURTLE_LOW10"
HORIZON_EXIT = "HORIZON"

# 规则文档《线2规则_v1》§0 的建议观察期（候选后评的默认 horizon，可改）。
HORIZONS = {
    "trend_breakout@1": 20,
    "support_pullback@1": 5,
    "bottom_first_limit@1": 3,
    "dragon_pullback@1": 5,
    "oversold_reversal@1": 5,
    "turtle_breakout@1": 20,
    "main_wave@1": 20,
    "value_dip@1": 10,
}
TURTLE_RULES = ("turtle_breakout@1",)

BENCHMARK_CODE = "000300"
BENCHMARK_LABELS = {"000300": "沪深 300 价格指数（中证官网，不含分红）"}
BENCHMARK_LABEL = BENCHMARK_LABELS[BENCHMARK_CODE]
BENCHMARK_COMPARE_CODE = "510300"
BENCHMARK_COMPARE_LABEL = "沪深300ETF 510300 原价（旧口径对照，不含分红，非指数本身）"
BENCHMARK_OK = "OK"
BENCHMARK_MISSING = "NO_BENCHMARK_BARS"


class CandidateState(str, Enum):
    WAITING_ENTRY = "WAITING_ENTRY"
    ENTERED = "ENTERED"
    WAITING_EXIT = "WAITING_EXIT"
    CLOSED = "CLOSED"
    NOT_ENTERED = "NOT_ENTERED"
    OPEN_AT_END = "OPEN_AT_END"
    NO_DATA = "NO_DATA"


ENTERED_STATES = (CandidateState.CLOSED.value, CandidateState.OPEN_AT_END.value,
                  CandidateState.WAITING_EXIT.value)
# 观察期未走完（到期事件日在已落盘行情之后）：R 是浮动估值，不是完成交易收益。
FLOATING_NOTE = "FLOATING_HOLDING_PERIOD_NOT_FINISHED"


# ---------------------------------------------------------------- 候选与结果


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    rule_id: str
    security_id: str
    signal_day: date
    signal_at: datetime
    horizon: int
    exit_mode: str = HORIZON_EXIT
    scan_run_id: str | None = None


@dataclass
class CandidateOutcome:
    """一个候选 × 一个情景 × 一种退出方式的结果；字段名与 `store.CANDIDATE_COLUMNS` 对齐。"""

    candidate_id: str
    scan_run_id: str | None
    rule_id: str
    security_id: str
    signal_day: date
    signal_at: datetime
    scenario: str
    exit_mode: str
    horizon: int
    calc_version: str
    state: str
    entry_day: date | None = None
    entry_event: str | None = None
    entry_price: Decimal | None = None
    entry_qty: int = 0
    entry_fees: Decimal = ZERO
    exit_day: date | None = None
    exit_event: str | None = None
    exit_price: Decimal | None = None
    exit_qty: int = 0
    exit_fees: Decimal = ZERO
    valuation_day: date | None = None
    valuation_price: Decimal | None = None
    cash: Decimal | None = None
    stock_value: Decimal | None = None
    receivable: Decimal = ZERO
    payable: Decimal = ZERO
    entry_attempts: int = 0
    exit_attempts: int = 0
    first_buy_reason: str | None = None
    blocked_buy: dict = None
    blocked_sell: dict = None
    r: Decimal | None = None
    invested_r: Decimal | None = None
    invested_cost: Decimal | None = None
    mfe: Decimal | None = None
    mae: Decimal | None = None
    benchmark_r: Decimal | None = None
    benchmark_fixed_r: Decimal | None = None
    benchmark_status: str = BENCHMARK_OK
    gross_r: Decimal | None = None
    detail: list = None
    computed_at: datetime = None

    @property
    def outcome_id(self) -> str:
        return (f"{self.candidate_id}:{self.scenario}:{self.exit_mode}:"
                f"{self.calc_version}")

    def row(self) -> dict:
        """按 `candidate_outcome` 的列名给出 Python 值（Decimal/date/字典由 store 编码）。"""
        values = {
            "outcome_id": self.outcome_id,
            "candidate_id": self.candidate_id,
            "scan_run_id": self.scan_run_id,
            "rule_id": self.rule_id,
            "security_id": self.security_id,
            "signal_day": self.signal_day,
            "signal_at": self.signal_at,
            "scenario": self.scenario,
            "exit_mode": self.exit_mode,
            "horizon": self.horizon,
            "calc_version": self.calc_version,
            "state": self.state,
            "entry_day": self.entry_day,
            "entry_event": self.entry_event,
            "entry_price": self.entry_price,
            "entry_qty": self.entry_qty,
            "entry_fees": self.entry_fees,
            "exit_day": self.exit_day,
            "exit_event": self.exit_event,
            "exit_price": self.exit_price,
            "exit_qty": self.exit_qty,
            "exit_fees": self.exit_fees,
            "valuation_day": self.valuation_day,
            "valuation_price": self.valuation_price,
            "cash": self.cash,
            "stock_value": self.stock_value,
            "receivable": self.receivable,
            "payable": self.payable,
            "entry_attempts": self.entry_attempts,
            "exit_attempts": self.exit_attempts,
            "first_buy_reason": self.first_buy_reason,
            "blocked_buy_json": self.blocked_buy or {},
            "blocked_sell_json": self.blocked_sell or {},
            "r": self.r,
            "invested_r": self.invested_r,
            "invested_cost": self.invested_cost,
            "mfe": self.mfe,
            "mae": self.mae,
            "benchmark_r": self.benchmark_r,
            "benchmark_fixed_r": self.benchmark_fixed_r,
            "benchmark_status": self.benchmark_status,
            "computed_at": self.computed_at,
            "detail_json": self.detail or [],
            "gross_r": self.gross_r,
        }
        return {column: values[column] for column in store.CANDIDATE_COLUMNS}


# ---------------------------------------------------------------- 行情与规则


class CachedRuleBook(RuleBook):
    """逐候选撮合会反复问同（板块, 品种, 风险档, 交易日）的限幅、申报与费率；按参数记忆。

    只在内存里缓存，返回的仍是种子表里的同一条规则（不去重、不改口径）。
    """

    def __init__(self, rows):
        super().__init__(rows)
        self._limit, self._quantity, self._fee, self._resale = {}, {}, {}, {}

    def limit_band(self, exchange, board, instrument_type, risk_status, trading_date,
                   listing_session=None, limit_20pct=False, delisting_day=None):
        key = (exchange, board, instrument_type, risk_status, trading_date,
               listing_session, limit_20pct, delisting_day)
        if key not in self._limit:
            self._limit[key] = super().limit_band(
                exchange, board, instrument_type, risk_status, trading_date,
                listing_session, limit_20pct, delisting_day)
        return self._limit[key]

    def quantity_rule(self, exchange, board, instrument_type, trading_date):
        key = (exchange, board, instrument_type, trading_date)
        if key not in self._quantity:
            self._quantity[key] = super().quantity_rule(
                exchange, board, instrument_type, trading_date)
        return self._quantity[key]

    def fee_rules(self, exchange, instrument_type, side, trading_date):
        key = (exchange, instrument_type, side, trading_date)
        if key not in self._fee:
            self._fee[key] = super().fee_rules(exchange, instrument_type, side, trading_date)
        return self._fee[key]

    def resale_delay(self, exchange, board, instrument_type, trading_date):
        key = (exchange, board, instrument_type, trading_date)
        if key not in self._resale:
            self._resale[key] = super().resale_delay(
                exchange, board, instrument_type, trading_date)
        return self._resale[key]


_RISK_INDEX: dict[str, dict] | None = None


def _bulk_risk_on(security_id: str, trading_date: date) -> str | None:
    """批量版 `data.risk_status_on`：同一份名称历史（`filters.name_index` 只读一次盘），口径相同。"""
    entry = _RISK_INDEX.get(security_id)
    if entry is None:
        return None
    ordinal = trading_date.toordinal()
    position = int(np.searchsorted(entry["start"], ordinal, side="right")) - 1
    if position < 0:
        return None
    if entry["end"][position] and ordinal >= entry["end"][position]:
        return None
    value = entry["risk"][position]
    return None if value is None else str(value)


def use_bulk_risk_status() -> None:
    """把 SIM-1 撮合里的逐日风险档查询换成批量版，口径不变、读盘从数十万次降到一次。

    `matcher._risk_on` 每次新（证券, 交易日）都重读整份名称历史 parquet；全市场候选后评要
    几万个（证券, 交易日）组合，不换会把时间全花在重复读盘上。
    """
    global _RISK_INDEX
    _RISK_INDEX = filters.name_index()
    matcher_module._risk_on = _bulk_risk_on


class Market:
    """一次读入所需证券日线；逐候选撮合只查内存。`benchmark` 是基准收盘价（指数日线或 ETF 原价）。"""

    def __init__(self, securities: dict[str, Security], bars: dict[str, dict[str, DailyBar]],
                 days: list[date], benchmark: dict[date, Decimal] | None = None,
                 benchmark_label: str = BENCHMARK_LABEL, rules: RuleBook | None = None,
                 benchmark_code: str | None = BENCHMARK_CODE):
        self.securities = securities
        self.bars = bars
        self.days = list(days)
        self.index_of = {day: i for i, day in enumerate(self.days)}
        self.benchmark = benchmark or {}
        self.benchmark_label = benchmark_label
        self.benchmark_code = benchmark_code
        self.rules = rules or CachedRuleBook(load_seed(SEED_ROOT / "A股交易规则种子.csv").rows)
        self._adv20: dict[tuple[str, date], Decimal | None] = {}
        self._previous: dict[tuple[str, date], Decimal | None] = {}

    @classmethod
    def load(cls, security_ids, start: date, end: date, *,
             benchmark_code: str = BENCHMARK_CODE, calendar=trading_calendar,
             rules: RuleBook | None = None) -> "Market":
        """`benchmark_code` 是指数代码（中证官网指数日线）或 ETF 代码（证券日线原价）。"""
        identity = sorted(set(security_ids))
        std = pd.read_parquet(STD_SECURITIES_PATH)
        versions = std[(std["security_id"].isin(identity))
                       & (pd.to_datetime(std["valid_from"]) <= pd.Timestamp(end))]
        versions = versions.sort_values("valid_from").drop_duplicates("security_id", keep="last")
        names = filters.name_index()
        securities = {}
        for row in versions.to_dict("records"):
            entry = names.get(row["security_id"])
            observed = (date.fromordinal(int(entry["start"].min()))
                        if entry is not None and len(entry["start"]) else None)
            securities[row["security_id"]] = Security(
                row["security_id"], row["exchange"], row["board"], row["instrument_type"],
                row["risk_status"], observed,
                None if pd.isna(row["list_date"]) else row["list_date"].date(),
                row.get("limit_20pct"))
        days = calendar.trading_days_between("SSE", start, end)
        # ETF 代码（510300）走证券日线原价作旧口径对照；其余一律按指数日线，不与深市股票代码混淆。
        found = std[(std["code"] == benchmark_code) & (std["instrument_type"] == "ETF")]
        benchmark_id = None if found.empty else found.iloc[0]["security_id"]
        frame = load_bars(start, end, set(identity) | ({benchmark_id} if benchmark_id else set()))
        bars: dict[str, dict[str, DailyBar]] = {}
        for row in frame.itertuples():
            bars.setdefault(row.security_id, {})[row.trading_date] = DailyBar(
                row.trading_date, Decimal(str(row.open)), Decimal(str(row.high)),
                Decimal(str(row.low)), Decimal(str(row.close)), int(row.volume),
                Decimal(str(row.amount)))
        if benchmark_id:
            benchmark = {day: bar.close for day, bar in bars.get(benchmark_id, {}).items()
                         if bar.close is not None}
            label = (BENCHMARK_COMPARE_LABEL if benchmark_code == BENCHMARK_COMPARE_CODE
                     else f"{benchmark_code} ETF 原价（旧口径对照，不含分红）")
        else:
            index = load_index_daily(benchmark_code, start, end)
            benchmark = {row.trading_date: Decimal(str(row.close))
                         for row in index.itertuples() if not pd.isna(row.close)}
            label = BENCHMARK_LABELS.get(benchmark_code,
                                         f"指数 {benchmark_code} 收盘（中证官网，不含分红）")
        return cls(securities, bars, days, benchmark, label, rules, benchmark_code)

    def previous_close(self, security_id: str, day: date) -> Decimal | None:
        key = (security_id, day)
        if key not in self._previous:
            index = self.index_of[day]
            bar = self.bars.get(security_id, {}).get(self.days[index - 1]) if index else None
            self._previous[key] = None if bar is None else bar.close
        return self._previous[key]

    def adv20(self, security_id: str, day: date) -> Decimal | None:
        key = (security_id, day)
        if key not in self._adv20:
            history = self.bars.get(security_id, {})
            index = self.index_of[day]
            total, found = 0, index >= 20
            if found:
                for previous in self.days[index - 20:index]:
                    bar = history.get(previous)
                    if bar is None or bar.volume <= 0:
                        found = False
                        break
                    total += bar.volume
            self._adv20[key] = Decimal(total) / 20 if found else None
        return self._adv20[key]

    def last_close_before(self, security_id: str, day: date) -> Decimal | None:
        """该交易日之前最后一根有收盘价的日线（信息在本次事件前已可见）。"""
        history = self.bars.get(security_id, {})
        for previous in reversed(self.days[:self.index_of[day]]):
            bar = history.get(previous)
            if bar is not None and bar.close is not None:
                return bar.close
        return None

    def last_bar(self, security_id: str) -> tuple[date, Decimal] | None:
        history = self.bars.get(security_id, {})
        for day in reversed(self.days):
            bar = history.get(day)
            if bar is not None and bar.close is not None:
                return day, bar.close
        return None

    def add_days(self, day: date, count: int) -> date | None:
        """数据窗口内 day 之后第 count 个交易日；超出窗口返回 None（不外推）。"""
        index = self.index_of.get(day)
        if index is None or index + count >= len(self.days):
            return None
        return self.days[index + count]

    def turtle_exit_day(self, security_id: str, entry_day: date,
                        window: int = TURTLE_EXIT_WINDOW) -> date | None:
        """持仓后首个"收盘 < 此前 window 个交易日最低价的最小值"的交易日。"""
        history = self.bars.get(security_id, {})
        index = self.index_of[entry_day]
        for position in range(index + 1, len(self.days)):
            day = self.days[position]
            earlier = self.days[position - window:position]
            if len(earlier) < window:
                continue
            lows = [history[item].low for item in earlier
                    if item in history and history[item].low is not None]
            bar = history.get(day)
            if len(lows) < window or bar is None or bar.close is None:
                continue
            if bar.close < min(lows):
                return day
        return None

    def benchmark_return(self, start_day: date | None,
                         end_day: date | None) -> tuple[Decimal | None, str]:
        if not self.benchmark:
            return None, BENCHMARK_MISSING
        first = self._benchmark_close(start_day)
        last = self._benchmark_close(end_day)
        if first is None or last is None or not first:
            return None, BENCHMARK_MISSING
        return (last - first) / first, BENCHMARK_OK

    def _benchmark_close(self, day: date | None) -> Decimal | None:
        if day is None:
            return None
        for item in reversed(self.days[:self.index_of.get(day, 0) + 1]):
            if item in self.benchmark:
                return self.benchmark[item]
        return None


# ---------------------------------------------------------------- 状态机


def _attempt_record(index: int, attempt) -> dict:
    return {
        "attempt": index,
        "day": attempt.trading_date.isoformat(),
        "event": attempt.event.value,
        "reason": attempt.reason,
        "filled_qty": attempt.filled_qty,
        "price": None if attempt.price_proxy is None else str(attempt.price_proxy),
    }


def evaluate(candidate: Candidate, scenario: Scenario, market: Market, *,
             cash: Decimal = DEFAULT_CASH, params: SimulationParams | None = None,
             broker: BrokerProfile | None = None, calendar=trading_calendar) -> CandidateOutcome:
    """跑一个候选的入场、持有、退出，返回候选研究口径的结果。"""
    scenario = Scenario(scenario)
    params = params or SimulationParams()
    broker = broker or BrokerProfile()
    security = market.securities[candidate.security_id]
    history = market.bars.get(candidate.security_id, {})
    run_id = f"SIMC:{candidate.candidate_id}:{scenario.value}:{candidate.exit_mode}"
    state = AccountState(Account(run_id, "BACKTEST", "CNY", opening_cash=cash,
                                 opening_as_of=candidate.signal_day), rules=market.rules)
    state.advance_to(candidate.signal_day)
    capacity = EventCapacity()
    entry_attempts, exit_attempts = [], []
    blocked_buy: Counter = Counter()
    blocked_sell: Counter = Counter()
    first_buy_reason = None
    entry = None
    data_cutoff = False
    common = dict(candidate_id=candidate.candidate_id, scan_run_id=candidate.scan_run_id,
                  rule_id=candidate.rule_id, security_id=candidate.security_id,
                  signal_day=candidate.signal_day, signal_at=candidate.signal_at,
                  scenario=scenario.value, exit_mode=candidate.exit_mode,
                  horizon=candidate.horizon, calc_version=CALC_VERSION)

    if not history:
        return CandidateOutcome(state=CandidateState.NO_DATA.value,
                                computed_at=datetime.now(timezone.utc), **common)

    previous_effective = candidate.signal_at
    for index in range(MAX_ATTEMPTS):
        order = make_order(f"{run_id}:E{index}", run_id, security, "BUY", 0,
                           previous_effective, params)
        event = accept_order(order, scenario, calendar)
        day = event.trading_date
        if day not in market.index_of:
            # 需要的事件日在已落盘行情之后：不算一次尝试、不定终态（数据截止 ≠ 受阻）。
            data_cutoff = True
            break
        reference = market.last_close_before(candidate.security_id, day)
        if reference is None:
            blocked_buy["NO_REFERENCE_CLOSE"] += 1
            break
        order.qty = int(cash / reference)
        attempt = match_order(order, event, scenario, history.get(day),
                              market.previous_close(candidate.security_id, day), state,
                              capacity, market.adv20(candidate.security_id, day),
                              params, broker, calendar)
        entry_attempts.append(_attempt_record(index, attempt))
        if attempt.reason != "FILLED":
            blocked_buy[attempt.reason] += 1
            if first_buy_reason is None:
                first_buy_reason = attempt.reason
        if attempt.filled_qty:
            entry = attempt
            break
        previous_effective = calendar.session_close_utc(security.exchange, day)

    if entry is None:
        # 数据内 6 次真实尝试都零成交才是未入场；数据截止只记"等待入场"。
        return CandidateOutcome(
            state=(CandidateState.WAITING_ENTRY.value if data_cutoff
                   else CandidateState.NOT_ENTERED.value),
            entry_attempts=len(entry_attempts), first_buy_reason=first_buy_reason,
            blocked_buy=dict(blocked_buy),
            detail={"entry": entry_attempts, "exit": [], "note": "数据截止" if data_cutoff else None},
            computed_at=datetime.now(timezone.utc), **common)

    entry_day = entry.trading_date
    entry_price = entry.fill.price
    entry_qty = entry.filled_qty
    entry_fees = sum((item.amount for item in entry.fees), ZERO)
    state.advance_to(entry_day)

    if candidate.exit_mode == TURTLE_LOW10:
        exit_signal_day = market.turtle_exit_day(candidate.security_id, entry_day)
    else:
        exit_signal_day = market.add_days(entry_day, candidate.horizon)
    exit_day = exit_event = exit_price = None
    exit_qty = 0
    exit_gross = exit_fees = ZERO
    if exit_signal_day is None:
        # 到期日（或海龟的 10 日低点信号）在已落盘行情之后：观察期还没走完。
        data_cutoff = True
    if exit_signal_day is not None:
        previous_effective = calendar.session_close_utc(security.exchange, exit_signal_day)
        for index in range(MAX_ATTEMPTS):
            held = total_qty(state, candidate.security_id)
            if held == 0:
                break
            order = make_order(f"{run_id}:X{index}", run_id, security, "SELL", held,
                               previous_effective, params)
            event = accept_order(order, scenario, calendar)
            if event.trading_date not in market.index_of:
                data_cutoff = True          # 下一可参与事件在数据末之后：不算一次尝试
                break
            attempt = match_order(order, event, scenario, history.get(event.trading_date),
                                  market.previous_close(candidate.security_id,
                                                        event.trading_date), state,
                                  capacity, market.adv20(candidate.security_id,
                                                         event.trading_date),
                                  params, broker, calendar)
            exit_attempts.append(_attempt_record(index, attempt))
            if attempt.reason != "FILLED":
                blocked_sell[attempt.reason] += 1
            if attempt.filled_qty:
                exit_day, exit_event = attempt.trading_date, attempt.event.value
                exit_price = attempt.fill.price
                exit_qty += attempt.filled_qty
                exit_gross += attempt.filled_qty * attempt.fill.price
                exit_fees += sum((item.amount for item in attempt.fees), ZERO)
            previous_effective = calendar.session_close_utc(security.exchange,
                                                           event.trading_date)

    held = total_qty(state, candidate.security_id)
    if held == 0:
        state_name = CandidateState.CLOSED.value
        valuation_day, valuation_price = exit_day, exit_price
        stock_value = ZERO
    else:
        # 数据内 6 次退出都卖不出才是未完成；观察期没走完只记"观察期未结束"。
        state_name = (CandidateState.WAITING_EXIT.value
                      if data_cutoff or len(exit_attempts) < MAX_ATTEMPTS
                      else CandidateState.OPEN_AT_END.value)
        last = market.last_bar(candidate.security_id)
        if last is None:
            return CandidateOutcome(
                state=CandidateState.NO_DATA.value, entry_day=entry_day,
                entry_event=entry.event.value, entry_price=entry_price,
                entry_qty=entry_qty, entry_fees=entry_fees,
                entry_attempts=len(entry_attempts), first_buy_reason=first_buy_reason,
                blocked_buy=dict(blocked_buy), exit_attempts=len(exit_attempts),
                blocked_sell=dict(blocked_sell), detail={"entry": entry_attempts,
                                                         "exit": exit_attempts},
                computed_at=datetime.now(timezone.utc), **common)
        valuation_day, valuation_price = last
        stock_value = held * valuation_price
    state.advance_to(valuation_day)
    receivable = sum((item.amount for item in state.receivables if not item.settled), ZERO)
    payable = ZERO
    r = (state.cash + stock_value + receivable - payable - cash) / cash
    gross_r = ((state.cash + stock_value + receivable - payable - cash
                + entry_fees + exit_fees) / cash)
    invested_cost = entry_qty * entry_price + entry_fees
    final_value = (exit_gross - exit_fees + stock_value) if exit_qty else stock_value
    invested_r = (final_value - invested_cost) / invested_cost if invested_cost else None
    mfe, mae = _excursions(market, candidate.security_id, entry_day, valuation_day, entry_price)
    benchmark_r, benchmark_status = market.benchmark_return(entry_day, valuation_day)
    fixed_end = market.add_days(candidate.signal_day, candidate.horizon)
    benchmark_fixed_r, fixed_status = market.benchmark_return(candidate.signal_day, fixed_end)
    if benchmark_status != BENCHMARK_OK or fixed_status != BENCHMARK_OK:
        benchmark_status = BENCHMARK_MISSING if not market.benchmark else "WINDOW_MISSING"
    return CandidateOutcome(
        state=state_name,
        entry_day=entry_day, entry_event=entry.event.value, entry_price=entry_price,
        entry_qty=entry_qty, entry_fees=entry_fees,
        exit_day=exit_day, exit_event=exit_event, exit_price=exit_price,
        exit_qty=exit_qty, exit_fees=exit_fees,
        valuation_day=valuation_day, valuation_price=valuation_price,
        cash=state.cash, stock_value=stock_value, receivable=receivable, payable=payable,
        entry_attempts=len(entry_attempts), exit_attempts=len(exit_attempts),
        first_buy_reason=first_buy_reason, blocked_buy=dict(blocked_buy),
        blocked_sell=dict(blocked_sell),
        r=r, gross_r=gross_r, invested_r=invested_r, invested_cost=invested_cost,
        mfe=mfe, mae=mae,
        benchmark_r=benchmark_r, benchmark_fixed_r=benchmark_fixed_r,
        benchmark_status=benchmark_status,
        detail={"entry": entry_attempts, "exit": exit_attempts,
                "note": FLOATING_NOTE if state_name == CandidateState.WAITING_EXIT.value
                else None},
        computed_at=datetime.now(timezone.utc), **common)


def _excursions(market: Market, security_id: str, entry_day: date, end_day: date,
                entry_price: Decimal) -> tuple[Decimal | None, Decimal | None]:
    """持仓区间内（含入场日与估值日）收盘价的相对最大值与最小值，相对入场成交价。"""
    history = market.bars.get(security_id, {})
    closes = [history[day].close for day in market.days[market.index_of[entry_day]:
                                                         market.index_of[end_day] + 1]
              if day in history and history[day].close is not None]
    if not closes:
        return None, None
    return max(closes) / entry_price - 1, min(closes) / entry_price - 1


def evaluate_candidates(candidates, market: Market, *,
                        scenarios=(Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO),
                        cash: Decimal = DEFAULT_CASH, params: SimulationParams | None = None,
                        broker: BrokerProfile | None = None) -> list[dict]:
    """两种执行情景分开跑；返回按 `candidate_outcome` 列组织的行。"""
    rows = []
    for candidate in candidates:
        for scenario in scenarios:
            outcome = evaluate(candidate, scenario, market, cash=cash, params=params,
                               broker=broker)
            rows.append(outcome.row())
    return rows


# ---------------------------------------------------------------- 读取扫描候选


def load_signals(rule_ids, start: date, end: date) -> list[Candidate]:
    """从业务库读扫描候选（`scan_candidate`），每个交易日取规则集完全一致的最新一次 run。

    海龟信号额外生成一条 `TURTLE_LOW10`（规则自带的 10 日低点退出）；固定 horizon 那条照常。
    """
    wanted = sorted(rule_ids)
    with sqlite3.connect(BUSINESS_DB) as conn:
        runs = conn.execute(
            "SELECT run_id, trading_date, rule_ids, started_at FROM scan_run "
            "WHERE mode='RANGE' AND trading_date BETWEEN ? AND ? "
            "ORDER BY trading_date, started_at", (start.isoformat(), end.isoformat())
        ).fetchall()
        chosen = {}
        for run_id, trading_date, rule_ids_json, started_at in runs:
            if sorted(json.loads(rule_ids_json)) == wanted:
                chosen[trading_date] = run_id
        candidates = []
        for trading_date, run_id in sorted(chosen.items()):
            for (candidate_id, security_id, rule_id, signal_at) in conn.execute(
                    "SELECT candidate_id, security_id, rule_id, signal_at FROM scan_candidate "
                    "WHERE run_id=? ORDER BY rule_id, security_id", (run_id,)):
                day = date.fromisoformat(trading_date)
                horizon = HORIZONS[rule_id]
                common = dict(candidate_id=candidate_id, rule_id=rule_id,
                              security_id=security_id, signal_day=day,
                              signal_at=datetime.fromisoformat(signal_at),
                              horizon=horizon, scan_run_id=run_id)
                if rule_id in TURTLE_RULES:
                    candidates.append(Candidate(exit_mode=TURTLE_LOW10, **common))
                candidates.append(Candidate(**common))
    return candidates


# ---------------------------------------------------------------- 候选研究口径报告


def _quantile(values: list[Decimal], fraction: float) -> Decimal:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = Decimal(str(position - low))
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _stats(values) -> dict | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "mean": sum(values, ZERO) / len(values),
        "median": _quantile(values, 0.5),
        "p05": _quantile(values, 0.05),
        "p25": _quantile(values, 0.25),
        "p75": _quantile(values, 0.75),
        "p95": _quantile(values, 0.95),
        "min": min(values),
        "max": max(values),
        "win_rate": Decimal(sum(1 for value in values if value > 0)) / len(values),
    }


def _summarise(rows: list[dict], compare_market: Market | None = None) -> dict:
    entered = [row for row in rows if row["state"] in ENTERED_STATES]
    closed = [row for row in rows if row["state"] == CandidateState.CLOSED.value]
    open_end = [row for row in rows if row["state"] == CandidateState.OPEN_AT_END.value]
    waiting_exit = [row for row in rows
                    if row["state"] == CandidateState.WAITING_EXIT.value]
    observed = [row for row in entered if row["state"] != CandidateState.WAITING_EXIT.value]
    blocked_buy, blocked_sell, first = Counter(), Counter(), Counter()
    for row in rows:
        blocked_buy.update(row["blocked_buy_json"] or {})
        blocked_sell.update(row["blocked_sell_json"] or {})
        if row["first_buy_reason"]:
            first[row["first_buy_reason"]] += 1
    all_r = [row["r"] for row in entered]
    report = {
        "signals": len(rows),
        "entered": len(entered),
        "not_entered": sum(1 for row in rows
                           if row["state"] == CandidateState.NOT_ENTERED.value),
        "waiting_entry": sum(1 for row in rows
                             if row["state"] == CandidateState.WAITING_ENTRY.value),
        "no_data": sum(1 for row in rows if row["state"] == CandidateState.NO_DATA.value),
        "closed": len(closed),
        "open_at_end": len(open_end),
        "waiting_exit": len(waiting_exit),
        "observed_entered": len(observed),
        "missing_valuation": sum(1 for row in entered if row["r"] is None),
        "entry_blocked_attempts": dict(blocked_buy),
        "exit_blocked_attempts": dict(blocked_sell),
        "first_attempt_blocked": dict(first),
        "closed_r": _stats([row["r"] for row in closed]),
        "gross_r": _stats([row["gross_r"] for row in closed]),
        "fees": _stats([(row["entry_fees"] or ZERO) + (row["exit_fees"] or ZERO)
                        for row in entered]),
        "all_entered_r": _stats(all_r),
        "observed_r": _stats([row["r"] for row in observed]),
        "open_at_end_r": _stats([row["r"] for row in open_end]),
        "waiting_exit_r": _stats([row["r"] for row in waiting_exit]),
        "not_entered_excluded": True,
        "invested_r": _stats([row["invested_r"] for row in entered]),
        "mfe": _stats([row["mfe"] for row in entered]),
        "mae": _stats([row["mae"] for row in entered]),
        "benchmark_actual": _stats([row["benchmark_r"] for row in entered]),
        "benchmark_fixed": _stats([row["benchmark_fixed_r"] for row in entered]),
        "benchmark_status": dict(Counter(row["benchmark_status"] for row in rows)),
    }
    if compare_market is not None:
        report["benchmark_compare_label"] = compare_market.benchmark_label
        report["benchmark_actual_compare"] = _stats([
            compare_market.benchmark_return(row["entry_day"], row["valuation_day"])[0]
            for row in entered])
        report["benchmark_fixed_compare"] = _stats([
            compare_market.benchmark_return(
                row["signal_day"], compare_market.add_days(row["signal_day"], row["horizon"]))[0]
            for row in entered])
    return report


def compare_rule(outcomes, *, group_by=("rule_id", "scenario", "exit_mode", "horizon"),
                 market: Market | None = None, compare_market: Market | None = None):
    """按规则 × 情景 × 退出方式分组给候选研究口径的统计；完成组与全部已入场分开列。

    `market` 提供基准口径的名称，`compare_market` 另给一份对照基准（如 510300 原价）。
    """
    groups: dict[tuple, list[dict]] = {}
    for row in outcomes:
        groups.setdefault(tuple(row[key] for key in group_by), []).append(row)
    reports = []
    for key, rows in groups.items():
        report = dict(zip(group_by, key))
        report.update(_summarise(rows, compare_market))
        report["benchmark_label"] = (market.benchmark_label if market is not None
                                     else "未指定基准来源")
        reports.append(report)
    return reports


def _percent(value: Decimal | None) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:+.2f}%"


def _distribution(stats: dict | None) -> str:
    if stats is None:
        return "样本 0"
    return (f"均值 {_percent(stats['mean'])} 中位 {_percent(stats['median'])} "
            f"p05 {_percent(stats['p05'])} p25 {_percent(stats['p25'])} "
            f"p75 {_percent(stats['p75'])} p95 {_percent(stats['p95'])} "
            f"胜率 {float(stats['win_rate']) * 100:.1f}% 样本 {stats['n']}")


def _counts(values: dict) -> str:
    return " ".join(f"{key}={count}" for key, count in sorted(values.items())) or "无"


def format_report(reports) -> list[str]:
    """把候选研究口径的统计排成可打印的行（金额一律按候选本金 100000 元的比例报）。"""
    lines = []
    for report in reports:
        lines.append(f"规则 {report['rule_id']} ｜ {report['scenario']} ｜ 退出 "
                     f"{report['exit_mode']} ｜ horizon={report['horizon']}")
        lines.append(f"  信号 {report['signals']} ｜ 已入场 {report['entered']} ｜ "
                     f"未入场（6 次受阻） {report['not_entered']} ｜ 等待入场（数据截止） "
                     f"{report['waiting_entry']} ｜ 缺数据 {report['no_data']}")
        lines.append(f"  入场受阻（尝试数）: {_counts(report['entry_blocked_attempts'])}")
        lines.append(f"  首次尝试受阻: {_counts(report['first_attempt_blocked'])}")
        lines.append(f"  已完成 {report['closed']} ｜ 6 次卖不出 {report['open_at_end']} ｜ "
                     f"观察期未结束（数据截止） {report['waiting_exit']} ｜ 缺估值 "
                     f"{report['missing_valuation']}")
        lines.append(f"  出场受阻（尝试数）: {_counts(report['exit_blocked_attempts'])}")
        lines.append(f"  完成交易 R（样本 {report['closed']} / 信号 {report['signals']}）: "
                     f"{_distribution(report['closed_r'])}")
        lines.append(f"  完成交易 R（未扣费）: {_distribution(report['gross_r'])}")
        lines.append(f"  平均费用（入场+出场）: "
                     f"{'—' if report['fees'] is None else format(report['fees']['mean'], '.2f') + ' 元'}")
        lines.append(f"  全部已入场 R（含 6 次卖不出与观察期未结束估值；样本 "
                     f"{report['entered']} / 信号 {report['signals']}）: "
                     f"{_distribution(report['all_entered_r'])}")
        lines.append(f"  全部已入场 R（不含观察期未结束；样本 {report['observed_entered']} / "
                     f"已入场 {report['entered']}）: {_distribution(report['observed_r'])}")
        lines.append(f"  6 次卖不出 R（样本 {report['open_at_end']}）: "
                     f"{_distribution(report['open_at_end_r'])}")
        lines.append(f"  观察期未结束 R（浮动·数据截止；样本 {report['waiting_exit']}）: "
                     f"{_distribution(report['waiting_exit_r'])}")
        lines.append(f"  已投资本金收益（样本 {report['entered']}）: "
                     f"{_distribution(report['invested_r'])}")
        lines.append(f"  MFE {_percent(None if report['mfe'] is None else report['mfe']['mean'])} ｜ "
                     f"MAE {_percent(None if report['mae'] is None else report['mae']['mean'])}")
        lines.append(f"  基准（实际持有区间；{report['benchmark_label']}）: "
                     f"{_distribution(report['benchmark_actual'])}")
        lines.append(f"  基准（固定信号期限；{report['benchmark_label']}）: "
                     f"{_distribution(report['benchmark_fixed'])}")
        if "benchmark_actual_compare" in report:
            lines.append(f"  基准对照（实际持有区间；{report['benchmark_compare_label']}）: "
                         f"{_distribution(report['benchmark_actual_compare'])}")
            lines.append(f"  基准对照（固定信号期限；{report['benchmark_compare_label']}）: "
                         f"{_distribution(report['benchmark_fixed_compare'])}")
        lines.append(f"  基准状态: {_counts(report['benchmark_status'])}")
    return lines
