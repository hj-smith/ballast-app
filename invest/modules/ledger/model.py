"""账户、成交与批次的内存业务模型；金额单位为元，数量单位为股/份/克。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from invest.platform.runtime.paths import SEED_ROOT
from .rules import RuleBook, load_seed


Qty = int | Decimal


@dataclass
class Account:
    account_id: str
    account_type: Literal["REAL", "PAPER", "BACKTEST"]
    currency: str = "CNY"
    opening_cash: Decimal = field(kw_only=True)
    opening_as_of: date = field(kw_only=True)


@dataclass
class Lot:
    lot_id: str
    security_id: str
    origin: Literal["BUY", "OPENING", "BONUS"]
    acquired_trading_date: date | None
    sellable_from: date | None
    qty_remaining: Qty
    cost_basis: Decimal | None
    basis_status: Literal["CONFIRMED", "PENDING"]


@dataclass
class Fill:
    fill_id: str
    order_id: str | None
    security_id: str
    exchange: str
    board: str
    instrument_type: str
    side: Literal["BUY", "SELL"]
    qty: Qty
    price: Decimal
    trading_date: date
    executed_at: datetime
    source: Literal["BACKTEST", "PAPER", "BROKER", "IMPORT"]


@dataclass
class FeeItem:
    fee_type: Literal["COMMISSION", "STAMP", "TRANSFER", "HANDLING", "OTHER"]
    amount: Decimal
    rule_id: str
    amount_kind: Literal["ESTIMATED", "ACTUAL"]


@dataclass
class CashMovement:
    movement_type: str
    signed_amount: Decimal
    effective_date: date
    ref: str


@dataclass
class Valuation:
    trading_date: date
    cash: Decimal
    stock_value: Decimal
    receivable: Decimal
    nav: Decimal


@dataclass
class DividendReceivable:
    security_id: str
    amount: Decimal
    ex_date: date
    pay_date: date
    ref: str
    settled: bool = False


@dataclass
class LotCloseAllocation:
    fill_id: str
    lot_id: str
    qty: Qty
    cost_released: Decimal | None


@dataclass
class AccountState:
    account: Account
    lots: list[Lot] = field(default_factory=list)
    cash: Decimal = field(init=False)
    cash_movements: list[CashMovement] = field(default_factory=list)
    receivables: list[DividendReceivable] = field(default_factory=list)
    order_gross_amounts: dict[tuple[str, str], Decimal] = field(default_factory=dict)
    order_commissions: dict[tuple[str, str], Decimal] = field(default_factory=dict)
    rules: RuleBook = field(default_factory=lambda: load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    face_values: dict[str, Decimal] = field(default_factory=dict)
    lot_close_allocations: list[LotCloseAllocation] = field(default_factory=list)
    as_of: date = field(init=False)
    fills: list[Fill] = field(default_factory=list)
    fee_items: list[tuple[str, FeeItem]] = field(default_factory=list)

    def __post_init__(self):
        self.cash = self.account.opening_cash
        self.as_of = self.account.opening_as_of

    def advance_to(self, trading_date: date) -> AccountState:
        """顺序推进业务日期，按已固定权益到账；历史日期须从历史状态重放。"""
        for item in self.receivables:
            if not item.settled and item.pay_date <= trading_date:
                self.cash += item.amount
                self.cash_movements.append(CashMovement("DIVIDEND", item.amount, item.pay_date, item.ref))
                item.settled = True
        self.as_of = trading_date
        return self
