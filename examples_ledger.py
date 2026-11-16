"""INV-001 黄金算例。列表日历仅作桩子，不依赖 INV-002。"""
from datetime import date, datetime, timezone
from decimal import Decimal

from invest.modules.ledger import (
    Account, AccountState, BrokerProfile, Fill, Lot, apply_bonus_shares,
    apply_cash_dividend, apply_fill, compute_fees, load_seed, sellable_qty,
    total_qty, value,
)
from invest.platform.runtime.paths import SEED_ROOT

D = Decimal
DAY = date(2026, 11, 16)
NEXT = date(2026, 11, 17)
STOCK = "SEC00000001"  # 示例映射：SSE:600036
ETF = "SEC00000002"  # 示例映射：SSE:513650
RULES = load_seed(SEED_ROOT / "A股交易规则种子.csv")
BROKER = BrokerProfile()


class ListCalendar:
    def __init__(self, days):
        self.days = days

    def add_trading_days(self, exchange, d, n):
        days = self.days[exchange]
        return days[days.index(d) + n]


CALENDAR = ListCalendar({"SSE": [date(2026, 11, 13), DAY, NEXT, date(2026, 11, 18)]})


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def account(cash="10000", opening=DAY, kind="BACKTEST"):
    return AccountState(Account("示例账户", kind, opening_cash=D(cash), opening_as_of=opening), rules=RULES)


def opening_lot(qty, security=STOCK, acquired=date(2026, 11, 13), basis=None):
    return Lot("期初", security, "OPENING", acquired, acquired, qty,
               D(basis) if basis is not None else None,
               "CONFIRMED" if basis is not None else "PENDING")


def fill(identity, side, qty, price, day=DAY, order=None, security=STOCK,
         instrument="STOCK", source="BACKTEST"):
    return Fill(identity, order, security, "SSE", "MAIN" if instrument == "STOCK" else "FUND",
                instrument, side, qty, D(price), day,
                datetime(day.year, day.month, day.day, 2, tzinfo=timezone.utc), source)


def book(state, trade):
    fees = compute_fees(trade, state, BROKER, RULES)
    apply_fill(state, trade, fees, CALENDAR)
    return fees


def fee_amount(fees, kind):
    return sum((item.amount for item in fees if item.fee_type == kind), D("0"))


def main():
    print("例 1：T+1 和 FIFO（600036）")
    state = account()
    state.lots.append(opening_lot(100, basis="1000"))
    book(state, fill("买200", "BUY", 200, "10"))
    check("买入当日可卖", sellable_qty(state, STOCK, DAY), 100)
    book(state, fill("卖30", "SELL", 30, "10"))
    check("总股数 / 当日可卖 / 次日可卖",
          (total_qty(state, STOCK), sellable_qty(state, STOCK, DAY), sellable_qty(state, STOCK, NEXT)),
          (270, 70, 270))
    check("FIFO 期初剩余成本", state.lots[0].cost_basis, D("700"))

    print("例 2：费用和净值")
    state = account()
    fees = book(state, fill("买100", "BUY", 100, "10"))
    check("买入佣金 / 过户费 / 印花税",
          tuple(fee_amount(fees, k) for k in ("COMMISSION", "TRANSFER", "STAMP")),
          (D("5.00"), D("0.01"), D("0.00")))
    check("买入现金 / 净值", (state.cash, value(state, {STOCK: D("10")}, DAY).nav),
          (D("8994.99"), D("9994.99")))
    fees = book(state, fill("次日卖100", "SELL", 100, "11", NEXT))
    check("卖出佣金 / 印花税 / 过户费",
          tuple(fee_amount(fees, k) for k in ("COMMISSION", "STAMP", "TRANSFER")),
          (D("5.00"), D("0.55"), D("0.01")))
    check("卖出现金 / 股数", (state.cash, total_qty(state, STOCK)), (D("10089.43"), 0))
    check("现金变动重算", state.account.opening_cash + sum((m.signed_amount for m in state.cash_movements), D("0")), state.cash)

    print("例 3：同一委托累计最低佣金")
    state = account()
    state.lots.append(opening_lot(3200))
    commissions = []
    for i, qty in enumerate((800, 800, 1600)):
        trade = fill(f"分笔{i}", "SELL", qty, "10", order="同一委托")
        fees = compute_fees(trade, state, BROKER, RULES)
        check(f"第{i + 1}笔预估不修改状态", compute_fees(trade, state, BROKER, RULES), fees)
        apply_fill(state, trade, fees, CALENDAR)
        commissions.append(fee_amount(fees, "COMMISSION"))
    check("佣金增量", commissions, [D("5.00"), D("0.00"), D("3.00")])
    check("累计佣金", sum(commissions), D("8.00"))

    print("例 4：513650 合资格跨境 ETF T+0")
    state = account()
    trade = fill("ETF买入", "BUY", 1000, "1", security=ETF, instrument="ETF_CROSS_BORDER_513650")
    fees = book(state, trade)
    check("当日可卖", sellable_qty(state, ETF, DAY), 1000)
    check("买入印花税", fee_amount(fees, "STAMP"), D("0.00"))
    fees = compute_fees(fill("ETF卖出", "SELL", 1000, "1", security=ETF,
                             instrument="ETF_CROSS_BORDER_513650"), state, BROKER, RULES)
    check("卖出印花税", fee_amount(fees, "STAMP"), D("0.00"))
    print("说明：ETF 过户费种子为低可信，未作为 0 元规则使用；本例不核定 ETF 全部费用。")

    print("例 5：现金分红、应收和到账")
    ex_date, pay_date = date(2026, 6, 20), date(2026, 6, 25)
    state = account(opening=date(2026, 6, 19))
    state.lots.append(opening_lot(1000, acquired=date(2026, 6, 18)))
    previous = value(state, {STOCK: D("10.5")}, date(2026, 6, 19))
    apply_cash_dividend(state, STOCK, D("0.5"), ex_date, pay_date)
    ex_value = value(state, {STOCK: D("10")}, ex_date)
    check("除息日应收 / 现金", (ex_value.receivable, state.cash), (D("500"), D("10000")))
    check("除息前后净值", ex_value.nav, previous.nav)
    paid = value(state, {STOCK: D("10")}, pay_date)
    check("到账现金 / 应收", (paid.cash, paid.receivable), (D("10500"), D("0")))
    check("重复估值不重复到账", value(state, {STOCK: D("10")}, pay_date).cash, D("10500"))

    print("补核：送股上市、历史税率、业务异常、事实来源")
    state = account()
    state.lots.append(opening_lot(105, basis="1050"))
    apply_bonus_shares(state, STOCK, D("0.1"), DAY, NEXT)
    check("逐批次零碎股向下取整 / 上市前可卖 / 上市后可卖",
          (total_qty(state, STOCK), sellable_qty(state, STOCK, DAY), sellable_qty(state, STOCK, NEXT)),
          (115, 105, 115))
    check("送股零成本", state.lots[-1].cost_basis, D("0"))
    for day, expected in ((date(2023, 8, 25), "1.00"), (date(2023, 8, 28), "0.50")):
        fees = compute_fees(fill("历史", "SELL", 100, "10", day), state, BROKER, RULES)
        check(f"{day} 印花税", fee_amount(fees, "STAMP"), D(expected))
    check("跨周末交易日", CALENDAR.add_trading_days("SSE", date(2026, 11, 13), 1), DAY)
    check("零成交费用", compute_fees(fill("零成交", "BUY", 0, "10"), state, BROKER, RULES), [])
    try:
        apply_fill(state, fill("超可卖", "SELL", 106, "10"), [], CALENDAR)
    except ValueError as error:
        check("可卖不足异常", str(error),
              f"可卖数量不足：security_id={STOCK}, trading_date={DAY}, requested=106, sellable=105")
    else:
        raise AssertionError("可卖不足应抛异常")
    try:
        RULES.resale_delay("BSE", "BSE", "STOCK", DAY)
    except LookupError as error:
        check("低可信规则不使用", str(error),
              f"无适用再卖出规则：exchange=BSE, board=BSE, instrument_type=STOCK, trading_date={DAY}")
    else:
        raise AssertionError("北交所低可信规则不应使用")
    outputs = []
    for kind, source in (("REAL", "BROKER"), ("PAPER", "PAPER"), ("BACKTEST", "BACKTEST")):
        state = account(kind=kind)
        book(state, fill("同一事实", "BUY", 100, "10", source=source))
        outputs.append((state.cash, total_qty(state, STOCK), value(state, {STOCK: D("10")}, DAY).nav))
    check("三种账户相同事实", outputs, [(D("8994.99"), 100, D("9994.99"))] * 3)
    print("验收通过：五个例子与补核全部实际 = 期望。")


if __name__ == "__main__":
    main()
