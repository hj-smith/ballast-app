"""成交驱动的统一账本；按业务事件顺序调用，直接更新并返回状态。"""
from datetime import date
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP

from .model import (
    AccountState, CashMovement, DividendReceivable, FeeItem, Fill,
    Lot, LotCloseAllocation, Qty, Valuation,
)
from .rules import BrokerProfile, RuleBook

ZERO = Decimal("0")


def _order_key(fill: Fill) -> tuple[str, str]:
    return ("ORDER", fill.order_id) if fill.order_id is not None else ("FILL", fill.fill_id)


def compute_fees(fill: Fill, state: AccountState, broker: BrokerProfile, rules: RuleBook) -> list[FeeItem]:
    """只计算、不入账；佣金累计在 apply_fill 时更新。返回费用均为估算。"""
    if fill.qty == 0:
        return []
    gross = fill.qty * fill.price
    key = _order_key(fill)
    cumulative = state.order_gross_amounts.get(key, ZERO) + gross
    commission = max(broker.min_commission, cumulative * broker.commission_rate)
    commission = commission.quantize(broker.rounding, rounding=ROUND_HALF_UP)
    commission -= state.order_commissions.get(key, ZERO)
    result = [FeeItem("COMMISSION", commission, "BROKER_PROFILE", "ESTIMATED")]
    for rule in rules.fee_rules(fill.exchange, fill.instrument_type, fill.side, fill.trading_date):
        if rule.fee_type in broker.included_components:
            continue
        if rule.assessment_basis == "FACE_VALUE":
            if fill.security_id not in state.face_values:
                raise LookupError(f"缺少每股面值：security_id={fill.security_id}, rule_id={rule.rule_id}, trading_date={fill.trading_date}")
            basis = fill.qty * state.face_values[fill.security_id]
        else:
            # 种子只在旧沪市过户费使用面值，其余费用的 assessment_scope 明确为成交金额。
            basis = gross
        amount = (basis * rule.rate).quantize(broker.rounding, rounding=ROUND_HALF_UP)
        fee_type = "OTHER" if rule.fee_type == "REGULATORY" else rule.fee_type
        result.append(FeeItem(fee_type, amount, rule.rule_id, "ESTIMATED"))
    return result


def sellable_qty(state: AccountState, security_id: str, trading_date: date) -> Qty:
    return sum(lot.qty_remaining for lot in state.lots
               if lot.security_id == security_id and lot.sellable_from is not None
               and lot.sellable_from <= trading_date)


def total_qty(state: AccountState, security_id: str) -> Qty:
    return sum(lot.qty_remaining for lot in state.lots if lot.security_id == security_id)


def apply_fill(state: AccountState, fill: Fill, fees: list[FeeItem], calendar) -> AccountState:
    if fill.qty == 0:
        return state
    gross = fill.qty * fill.price
    fee_total = sum((fee.amount for fee in fees), ZERO)
    if fill.side == "BUY":
        delay = state.rules.resale_delay(fill.exchange, fill.board, fill.instrument_type, fill.trading_date)
        exchange = "SSE" if fill.exchange in ("OTC", "SGE") else fill.exchange
        sellable_from = calendar.add_trading_days(exchange, fill.trading_date, delay)
    else:
        available = sellable_qty(state, fill.security_id, fill.trading_date)
        if available < fill.qty:
            raise ValueError(f"可卖数量不足：security_id={fill.security_id}, trading_date={fill.trading_date}, requested={fill.qty}, sellable={available}")
    state.advance_to(fill.trading_date)
    if fill.side == "BUY":
        state.lots.append(Lot(
            f"BUY:{fill.fill_id}", fill.security_id, "BUY", fill.trading_date,
            sellable_from, fill.qty, gross + fee_total, "CONFIRMED",
        ))
        principal = -gross
        movement_type = "BUY_PRINCIPAL"
    else:
        remaining = fill.qty
        eligible = sorted(
            (lot for lot in state.lots if lot.security_id == fill.security_id
             and lot.qty_remaining and lot.sellable_from is not None
             and lot.sellable_from <= fill.trading_date),
            key=lambda lot: lot.acquired_trading_date or date.min,
        )
        for lot in eligible:
            qty = min(remaining, lot.qty_remaining)
            released = None if lot.cost_basis is None else lot.cost_basis * qty / lot.qty_remaining
            state.lot_close_allocations.append(LotCloseAllocation(fill.fill_id, lot.lot_id, qty, released))
            lot.qty_remaining -= qty
            if released is not None:
                lot.cost_basis -= released
            remaining -= qty
            if remaining == 0:
                break
        principal = gross
        movement_type = "SELL_PROCEEDS"
    state.cash += principal - fee_total
    state.cash_movements.append(CashMovement(movement_type, principal, fill.trading_date, fill.fill_id))
    state.cash_movements.extend(CashMovement("FEE", -fee.amount, fill.trading_date,
                                            f"{fill.fill_id}:{fee.rule_id}") for fee in fees)
    key = _order_key(fill)
    state.order_gross_amounts[key] = state.order_gross_amounts.get(key, ZERO) + gross
    state.order_commissions[key] = state.order_commissions.get(key, ZERO) + sum(
        (fee.amount for fee in fees if fee.fee_type == "COMMISSION"), ZERO,
    )
    state.fills.append(fill)
    state.fee_items.extend((fill.fill_id, fee) for fee in fees)
    return state


def apply_cash_dividend(state: AccountState, security_id: str, per_share: Decimal,
                        ex_date: date, pay_date: date) -> AccountState:
    """除息日持股固定权益，到账由 advance_to / apply_fill / value 推进；暂不扣红利税。"""
    state.advance_to(ex_date)
    ref = f"DIVIDEND:{security_id}:{ex_date}:{pay_date}:{len(state.receivables)}"
    state.receivables.append(DividendReceivable(
        security_id, total_qty(state, security_id) * per_share, ex_date, pay_date, ref,
    ))
    return state.advance_to(ex_date)


def apply_bonus_shares(state: AccountState, security_id: str, ratio: Decimal,
                       ex_date: date, listing_date: date) -> AccountState:
    """账户总量向下取整后按持股分摊，新增零成本、上市日起可卖的批次。"""
    state.advance_to(ex_date)
    lots = [lot for lot in state.lots
            if lot.security_id == security_id and lot.qty_remaining]
    holding = sum(lot.qty_remaining for lot in lots)
    entitlement = int((holding * ratio).to_integral_value(rounding=ROUND_FLOOR))
    allocations = [int(entitlement * lot.qty_remaining // holding) for lot in lots]
    remainder = entitlement - sum(allocations)
    for index in sorted(range(len(lots)), key=lambda i: lots[i].qty_remaining,
                        reverse=True)[:remainder]:
        allocations[index] += 1
    for lot, qty in zip(lots, allocations):
        if qty:
            state.lots.append(Lot(
                f"BONUS:{ex_date}:{lot.lot_id}", security_id, "BONUS", ex_date,
                listing_date, qty, ZERO, "CONFIRMED",
            ))
    return state


def value(state: AccountState, prices: dict[str, Decimal], trading_date: date) -> Valuation:
    """估值前结转到期应收；缺价格直接报错，零持仓不要求价格。"""
    state.advance_to(trading_date)
    stock_value = sum((lot.qty_remaining * prices[lot.security_id]
                       for lot in state.lots if lot.qty_remaining), ZERO)
    receivable = sum((item.amount for item in state.receivables if not item.settled), ZERO)
    return Valuation(trading_date, state.cash, stock_value, receivable,
                     state.cash + stock_value + receivable)
