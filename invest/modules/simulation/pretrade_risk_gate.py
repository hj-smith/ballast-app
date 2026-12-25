"""盘前风控硬闸机（借鉴 NautilusTrader `crates/risk/src/engine` 与 AI-Exchange 反向开仓保护）。

置于“目标仓位 / 调仓指令”与“模拟或未来实盘执行”之间的唯一确定性风控关口：
1. 全局交易状态机：`ACTIVE`（正常开平仓）、`REDUCING`（只允许减仓/平仓，禁止新开或加仓）、`HALTED`（全部拦截）；
2. 硬校验规则：
   - 价格与数量必须有限且为正；
   - A 股买卖必须为 100 股整数倍（卖出零股清仓除外），期货必须为整数手；
   - 禁止持有多仓时直接卖空 / 持有空仓时直接买多（必须先平掉反向仓位，防账本穿透）；
   - 单笔名义金额硬上限（按品种或全局 `max_notional_per_order`）；
   - 现金/保证金安全垫硬上限（期货保证金占比不得超过 `max_margin_ratio`）；
3. 滑动窗口下单速率节流器（`max_orders_per_window`），防止异常脚本循环刷单。
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TradingState(str, Enum):
    ACTIVE = "ACTIVE"
    REDUCING = "REDUCING"
    HALTED = "HALTED"


@dataclass(frozen=True)
class PreTradeRiskConfig:
    trading_state: TradingState = TradingState.ACTIVE
    max_notional_per_order: float = 5_000_000.0
    per_instrument_max_notional: dict[str, float] = field(default_factory=dict)
    max_margin_ratio: float = 0.25  # 期货组合保证金占总资金硬上限（默认 25%）
    max_orders_per_window: int = 120
    rate_window_seconds: float = 60.0
    enforce_no_opposite_open: bool = True


@dataclass(frozen=True)
class OrderIntent:
    symbol: str
    market: str          # "cn_stock" | "hk_stock" | "futures" | "etf"
    side: str            # "buy" | "sell" | "short" | "cover"
    quantity: float      # 股数或期货手数（正数）
    price: float
    multiplier: float = 1.0
    current_signed_qty: float = 0.0   # 当前持仓（多头为正，空头为负）
    margin_rate: float = 0.0          # 期货保证金率（现货为 0）


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    notional: float
    checks_passed: tuple[str, ...] = ()


class PreTradeRiskGate:
    """确定性盘前风控闸机（零外部依赖，支持全天候期货模拟盘与未来实盘报单）。"""

    def __init__(self, config: PreTradeRiskConfig | None = None) -> None:
        self.config = config or PreTradeRiskConfig()
        self._state = self.config.trading_state
        self._order_timestamps: deque[float] = deque()

    @property
    def trading_state(self) -> TradingState:
        return self._state

    def set_trading_state(self, state: TradingState) -> None:
        self._state = state

    def _is_reducing(self, intent: OrderIntent) -> bool:
        cur = float(intent.current_signed_qty)
        qty = float(intent.quantity)
        if intent.side == "sell":
            return cur > 0 and qty <= cur + 1e-9
        if intent.side == "cover":
            return cur < 0 and qty <= abs(cur) + 1e-9
        return False

    def validate(
        self,
        intent: OrderIntent,
        *,
        total_equity: float = 0.0,
        current_margin_used: float = 0.0,
        now_monotonic: float | None = None,
    ) -> RiskDecision:
        passed: list[str] = []

        # 1. 基础数值合法性
        if not (math.isfinite(intent.price) and intent.price > 0):
            return RiskDecision(False, f"价格非法: {intent.price}", 0.0)
        if not (math.isfinite(intent.quantity) and intent.quantity > 0):
            return RiskDecision(False, f"数量非法: {intent.quantity}", 0.0)
        if not (math.isfinite(intent.multiplier) and intent.multiplier > 0):
            return RiskDecision(False, f"合约乘数非法: {intent.multiplier}", 0.0)
        side = str(intent.side or "").lower().strip()
        if side not in ("buy", "sell", "short", "cover"):
            return RiskDecision(False, f"未知方向: {intent.side}", 0.0)
        notional = float(intent.price) * float(intent.quantity) * float(intent.multiplier)
        passed.append("finite_positive")

        # 2. 全局交易状态机
        if self._state == TradingState.HALTED:
            return RiskDecision(False, "全局风控处于 HALTED 熔断状态，拒绝全部委托", notional, tuple(passed))
        if self._state == TradingState.REDUCING and not self._is_reducing(intent):
            return RiskDecision(False, "全局风控处于 REDUCING 只减不加状态，拒绝新开/加仓", notional, tuple(passed))
        passed.append(f"state_{self._state.value}")

        # 3. 最小交易单位（A 股 100 股一手，期货整数手）
        if intent.market == "futures":
            if abs(intent.quantity - round(intent.quantity)) > 1e-9:
                return RiskDecision(False, f"期货下单必须为整数手: {intent.quantity}", notional, tuple(passed))
        elif intent.market == "cn_stock":
            is_full_close = (side == "sell" and abs(intent.quantity - intent.current_signed_qty) <= 1e-9 and intent.current_signed_qty > 0)
            if not is_full_close and (abs(intent.quantity - round(intent.quantity)) > 1e-9 or int(round(intent.quantity)) % 100 != 0):
                return RiskDecision(False, f"A股委托需为100股整数倍: {intent.quantity}", notional, tuple(passed))
        passed.append("lot_size")

        # 4. 禁止反向穿透开仓（必须先平已有反向仓位）
        if self.config.enforce_no_opposite_open:
            cur = float(intent.current_signed_qty)
            if side == "buy" and cur < -1e-9:
                return RiskDecision(False, f"{intent.symbol} 持有空仓({cur})时禁止直接 buy，请先 cover 平空", notional, tuple(passed))
            if side == "short" and cur > 1e-9:
                return RiskDecision(False, f"{intent.symbol} 持有多仓({cur})时禁止直接 short，请先 sell 平多", notional, tuple(passed))
            if side == "sell" and intent.quantity > max(cur, 0.0) + 1e-9:
                return RiskDecision(False, f"{intent.symbol} 卖出数量({intent.quantity})超过当前多仓({cur})", notional, tuple(passed))
            if side == "cover" and intent.quantity > max(-cur, 0.0) + 1e-9:
                return RiskDecision(False, f"{intent.symbol} 平空数量({intent.quantity})超过当前空仓({abs(cur)})", notional, tuple(passed))
        passed.append("no_opposite_open")

        # 5. 单笔名义金额硬上限（减仓平仓放行，避免被限额卡死无法止损）
        if not self._is_reducing(intent):
            sym_cap = self.config.per_instrument_max_notional.get(intent.symbol.upper(), self.config.max_notional_per_order)
            if sym_cap > 0 and notional > sym_cap + 1e-6:
                return RiskDecision(False, f"{intent.symbol} 单笔名义金额 {notional:,.0f} 超出上限 {sym_cap:,.0f}", notional, tuple(passed))
        passed.append("notional_cap")

        # 6. 期货保证金上限（仅对新开/加仓检查）
        if intent.market == "futures" and not self._is_reducing(intent) and total_equity > 0 and intent.margin_rate > 0:
            projected_margin = current_margin_used + notional * float(intent.margin_rate)
            ratio = projected_margin / total_equity
            if ratio > self.config.max_margin_ratio + 1e-9:
                return RiskDecision(
                    False,
                    f"预计期货保证金占比 {ratio * 100:.2f}% 超出硬上限 {self.config.max_margin_ratio * 100:.1f}%",
                    notional,
                    tuple(passed),
                )
        passed.append("margin_ceiling")

        # 7. 滑动窗口下单速率节流
        now_t = time.monotonic() if now_monotonic is None else float(now_monotonic)
        cutoff = now_t - self.config.rate_window_seconds
        while self._order_timestamps and self._order_timestamps[0] < cutoff:
            self._order_timestamps.popleft()
        if len(self._order_timestamps) >= self.config.max_orders_per_window:
            return RiskDecision(
                False,
                f"触发速率节流：{self.config.rate_window_seconds:.0f}s 内已达 {self.config.max_orders_per_window} 笔上限",
                notional,
                tuple(passed),
            )
        self._order_timestamps.append(now_t)
        passed.append("rate_limit")

        return RiskDecision(True, "ok", notional, tuple(passed))
