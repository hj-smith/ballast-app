"""SIM-1：声明执行假设，打印实际/期望；真实行情只读，不写真实账本。"""
from datetime import date, timedelta
from decimal import Decimal

from invest.modules.data import get_security, load_daily, observed_from, resolve
from invest.modules.ledger import (
    Account, AccountState, BrokerProfile, Lot, load_seed, value,
)
from invest.modules.simulation import (
    DailyBar, Event, EventCapacity, OrderStatus, Scenario, Security, SimulationParams,
    adv20, cancel_order, events_for_day, expire_orders, first_eligible_event,
    make_order, match_event, match_order,
)
from invest.platform import calendar
from invest.platform.runtime.paths import SEED_ROOT

D = Decimal
DAY = date(2026, 11, 16)
NEXT = date(2026, 11, 17)
RULES = load_seed(SEED_ROOT / "A股交易规则种子.csv")
STOCK = Security("示例证券", "SSE", "MAIN")
OPEN = Scenario.OPEN_SCENARIO
DAILY = Scenario.DAY_SCENARIO
PARAMS = SimulationParams()


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def account(cash="100000", security=STOCK, holding=0):
    state = AccountState(Account("模拟示例", "BACKTEST", opening_cash=D(cash),
                                 opening_as_of=DAY), rules=RULES)
    if holding:
        state.lots.append(Lot("期初", security.security_id, "OPENING", date(2026, 11, 13),
                              date(2026, 11, 13), holding, None, "PENDING"))
    return state


def order(identity="委托", qty=100, side="BUY", day=DAY, security=STOCK, **kwargs):
    return make_order(identity, "示例运行", security, side, qty,
                      calendar.session_open_utc(security.exchange, day) - timedelta(minutes=1),
                      **kwargs)


def bar(opened="10", high="10.5", low="9.5", close="10", volume=100000,
        average="10", day=DAY):
    return DailyBar(day, D(opened), D(high), D(low), D(close), volume, D(average) * volume)


def event(kind=Event.OPEN, day=DAY):
    return next(item for item in events_for_day("SSE", day) if item.event == kind)


def execute(trade=None, daily=None, state=None, scenario=OPEN, previous="10",
            average_volume="100000", kind=None, params=None, capacity=None, broker=None):
    trade = trade or order()
    state = state or account()
    kind = kind or (Event.CLOSE if trade.at_close else Event.OPEN if scenario == OPEN else Event.DAY)
    return match_order(trade, event(kind, daily.trading_date if daily else DAY), scenario,
                       daily, D(previous) if previous else None, state,
                       capacity if capacity is not None else EventCapacity(),
                       D(average_volume) if average_volume else None, params, broker)


def commission(attempt):
    return sum((fee.amount for fee in attempt.fees if fee.fee_type == "COMMISSION"), D("0"))


def main():
    print("执行假设：OPEN 用 open 与事前 ADV20；DAY 用 amount/volume 与当日量；默认参与率 1%/5%/1%。")
    print("例 1：设计黄金算例与实际账本费项分别核对")
    state = account("10000")
    inclusive = BrokerProfile(included_components=("HANDLING", "REGULATORY", "TRANSFER"))
    result = execute(daily=bar(), state=state, broker=inclusive)
    check("买 100×10、总费 5：现金/市值/NAV",
          (state.cash, value(state, {STOCK.security_id: D("10")}, DAY).stock_value,
           value(state, {STOCK.security_id: D("10")}, DAY).nav),
          (D("8995"), D("1000"), D("9995")))
    sold = execute(order("次日卖", side="SELL", day=NEXT),
                   bar("11", "11", "10", "11", day=NEXT), state, previous="11")
    check("次日卖费/现金：8995+1100-5.56",
          (sum(f.amount for f in sold.fees), state.cash), (D("5.56"), D("10089.44")))
    state = account("10000")
    execute(daily=bar(), state=state)
    execute(order("实际次日卖", side="SELL", day=NEXT),
            bar("11", "11", "10", "11", day=NEXT), state, previous="11")
    check("默认买费含过户 0.01，与 examples_ledger 一致", state.cash, D("10089.43"))
    state = account(holding=3200)
    trade = order("同一委托", 3200, "SELL")
    capacity = EventCapacity()
    results = []
    # 同一事件增量释放容量：800、800、1600，累计佣金 5/0/3。
    for cumulative in (800, 1600, 3200):
        results.append(execute(trade, bar(), state, average_volume=str(cumulative * 100),
                               capacity=capacity))
    check("同委托三笔佣金", [commission(item) for item in results],
          [D("5"), D("0"), D("3")])

    print("例 2：开盘封板/全天封板/反向交易")
    up = bar("11", "11", "10", "10.5", average="10.5")
    check("开盘涨停买不进", execute(daily=up).reason, "LIMIT_LOCKED")
    check("同一天非全天涨停，DAY 买入", execute(daily=up, scenario=DAILY).filled_qty, 100)
    check("全天涨停买不进", execute(daily=bar("11", "11", "11", "11"), scenario=DAILY).reason,
          "LIMIT_LOCKED")
    down = bar("9", "10", "9", "9.5", average="9.5")
    check("开盘跌停卖不出", execute(order(side="SELL"), down, account(holding=100)).reason,
          "LIMIT_LOCKED")
    check("非全天跌停，DAY 可卖", execute(order(side="SELL"), down, account(holding=100), DAILY).filled_qty, 100)
    check("全天跌停卖不出", execute(order(side="SELL"), bar("9", "9", "9", "9"),
                                  account(holding=100), DAILY).reason, "LIMIT_LOCKED")
    check("涨停日反向卖出", execute(order(side="SELL"), bar("11", "11", "11", "11"),
                                  account(holding=100)).filled_qty, 100)
    check("收盘涨停买不进", execute(order(at_close=True), bar("10", "11", "10", "11")).reason,
          "LIMIT_LOCKED")

    print("例 3：ADV20 容量、共享增量和 DAY 到期")
    days = calendar.trading_days_between("SSE", DAY - timedelta(days=60), DAY - timedelta(days=1))[-20:]
    history = [bar(volume=100000, day=day) for day in days]
    history.append(bar(volume=999999999))
    check("ADV20 排除 D 当日", adv20("SSE", DAY, history), D("100000"))
    check("ADV20 少一天保持未知", adv20("SSE", DAY, history[1:]), None)
    trade = order(qty=3000)
    result = execute(trade, bar(), average_volume=str(adv20("SSE", DAY, history)))
    check("1%×100000 = 1000，部分成交/余量/状态",
          (result.filled_qty, trade.remaining_qty, trade.status),
          (1000, 2000, OrderStatus.PARTIALLY_FILLED))
    expiration = expire_orders([trade], event(), OPEN)
    check("最后可参与事件后余量到期", (trade.status, expiration[0].reason),
          (OrderStatus.EXPIRED, "EXPIRED"))
    capacity = EventCapacity()
    trades = [order("第一单", 800), order("第二单", 800), order("第三单", 100)]
    attempts = match_event(trades, event(), OPEN, {STOCK.security_id: bar()},
                           {STOCK.security_id: D("10")}, account(), capacity,
                           {STOCK.security_id: D("100000")})
    check("固定优先级共享容量", [a.filled_qty for a in attempts if a.reason == "FILLED"], [800, 200])
    check("第三单容量耗尽", [a.reason for a in attempts if a.order_id == "第三单"], ["CAPACITY", "EXPIRED"])

    print("例 4：现金含费与取整")
    state = account("5000")
    result = execute(order(qty=1000), bar(), state)
    check("5000 元只能买 400 股", (result.filled_qty, state.cash), (400, D("994.96")))
    print("手算：500×10+5+0.05=5005.05>5000；400×10+5+0.04=4005.04≤5000。")
    check("现金连一手也不够", execute(daily=bar(), state=account("1000")).reason, "CASH")
    state = account("5000")
    result = execute(order(qty=1000), bar(), state,
                     params=SimulationParams(slippage_bps=D("30")))
    check("滑点后按实际价重新约束现金", (result.fill.price, state.cash), (D("10.03"), D("982.96")))

    print("例 5：申报规则与历史档位")
    star = Security("科创示例", "SSE", "STAR")
    check("主板 201 股向下取整", execute(order(qty=201), bar()).filled_qty, 200)
    check("科创板 201 股可成交", execute(order(qty=201, security=star), bar()).filled_qty, 201)
    check("科创板不足 200", execute(order(qty=199, security=star), bar()).reason, "LOT_RULE")
    check("沪市零股一次清卖", execute(order(qty=50, side="SELL"), bar(), account(holding=50)).filled_qty, 50)
    check("零股部分可单独一次卖出", execute(order(qty=50, side="SELL"), bar(), account(holding=150)).filled_qty, 50)
    check("沪市 ETF 卖步长来自种子", RULES.quantity_rule("SSE", "ETF", "ETF_DOMESTIC_EQUITY", DAY)["sell_step_qty"], 100)
    check("ST 历史规则切换", [RULES.limit_band("SSE", "MAIN", "STOCK", "ST", day)["up_ratio"]
                              for day in (date(2026, 7, 3), date(2026, 7, 6))], [D("0.05"), D("0.10")])
    check("创业板改革日期切换", [RULES.limit_band("SZSE", "CHINEXT", "STOCK", "NORMAL", day)["up_ratio"]
                                 for day in (date(2020, 8, 21), date(2020, 8, 24))], [D("0.10"), D("0.20")])
    check("明确 IPO 前五日无限幅", RULES.limit_band("SSE", "STAR", "STOCK", "NORMAL", DAY, 1)["status"], "UNLIMITED")
    check("旧 IPO 申报带不冒充日限幅", RULES.limit_band("SSE", "MAIN", "STOCK", "NORMAL", date(2020, 1, 2), 1)["status"], "UNKNOWN")
    check("沪市早期 ETF20 规则缺口保持未知",
          RULES.limit_band("SSE", "ETF", "ETF_20PCT_LIST", "NORMAL", date(2021, 1, 4))["status"], "UNKNOWN")
    check("ETF 明确 20% 名单优先", RULES.limit_band("SSE", "ETF", "ETF_20PCT_LIST", "NORMAL", DAY)["up_ratio"], D("0.20"))

    print("例 6：公告映射、延迟、收盘竞价和收盘后信号")
    visible = calendar.available_at("SSE", date(2026, 11, 13))
    mapped = make_order("只有日期", "示例运行", STOCK, "BUY", 100, visible,
                        visible_mapped_to_open=True)
    check("公告可见时刻映射到 D 开盘", visible, calendar.session_open_utc("SSE", DAY))
    check("开盘情景最早次日开盘", first_eligible_event(mapped, OPEN), event(Event.OPEN, NEXT))
    check("DAY 情景最早当日 DAY", first_eligible_event(mapped, DAILY), event(Event.DAY))
    check("不可回填 D 日开盘", execute(mapped, bar()), None)
    close_order = order(at_close=True)
    check("at_close 两情景均只走 CLOSE", [first_eligible_event(close_order, s).event for s in (OPEN, DAILY)],
          [Event.CLOSE, Event.CLOSE])
    check("普通单不能借用 CLOSE", execute(order(), bar(), kind=Event.CLOSE), None)
    after_close = make_order("日线收盘信号", "示例运行", STOCK, "BUY", 100,
                            calendar.session_close_utc("SSE", DAY))
    check("收盘后日线信号最早次日", [first_eligible_event(after_close, s).trading_date for s in (OPEN, DAILY)], [NEXT, NEXT])
    delayed = order(params=SimulationParams(compute_delay=timedelta(minutes=1), submit_delay=timedelta(minutes=1)))
    check("计算/提交延迟各一分钟", (delayed.computed_at-delayed.visible_at, delayed.effective_at-delayed.computed_at),
          (timedelta(minutes=1), timedelta(minutes=1)))
    cancel_order(close_order)
    check("已撤单不再撮合", execute(close_order, bar()), None)

    print("例 7：数据和交易约束原因")
    check("缺 bar", execute().reason, "NO_BAR")
    check("停牌", execute(daily=bar(volume=0)).reason, "SUSPENDED")
    unknown = Security("北交所未核", "BSE", "BSE")
    check("低可信限幅不使用", execute(order(security=unknown), bar()).reason, "LIMIT_UNKNOWN")
    check("无持仓可卖", execute(order(side="SELL"), bar()).reason, "SELLABLE")
    check("价格代理超过买限价", execute(order(limit_price=D("9.99")), bar()).reason, "PRICE_LIMIT")
    check("滑点后超过买限价", execute(order(limit_price=D("10")), bar(),
         params=SimulationParams(slippage_bps=D("10"))).reason, "PRICE_LIMIT")
    check("滑点后超过涨停价", execute(daily=bar("10.99", "11", "10", "10.99"),
         params=SimulationParams(slippage_bps=D("30"))).reason, "PRICE_LIMIT")
    check("未知 ADV20 不借当日容量", execute(daily=bar(), average_volume=None).reason, "CAPACITY")
    check("名称历史缺口不回填当前 ST 属性",
          execute(order(security=Security("无历史证券", "SSE", "MAIN", risk_status="ST",
                                          st_observed_from=NEXT)), bar()).limit_rule_id, "L_MAIN10")
    history_st = resolve("SZSE", "000070", DAY)
    st_day = date(2024, 8, 1)
    st_security = Security(history_st, "SZSE", "MAIN", st_observed_from=observed_from(history_st))
    in_cap = execute(order("戴帽期", security=st_security, day=st_day), bar(day=st_day))
    check("名称历史里 2024-08-01 是 ST：当日档位", in_cap.limit_rule_id, "L_MAINST5")
    check("有名称覆盖的日子记 NAME_HISTORY", in_cap.st_history, "NAME_HISTORY")
    check("attempt 显式记录 ST 历史缺口", execute(daily=bar()).st_history, "UNAVAILABLE")

    print("例 8：600036 2026-11-16 真实日线，两种情景各买 1000 股")
    security_id = resolve("SSE", "600036", DAY)
    metadata = get_security(security_id, DAY)
    security = Security(security_id, metadata["exchange"], metadata["board"], metadata["instrument_type"],
                        metadata["risk_status"], observed_from(security_id),
                        metadata["list_date"])
    data = load_daily(security_id, DAY - timedelta(days=90), DAY)
    history = [DailyBar(row.trading_date, *(D(str(getattr(row, field))) for field in ("open", "high", "low", "close")),
                        int(row.volume), D(str(row.amount))) for row in data.itertuples()]
    actual_bar = next(item for item in history if item.trading_date == DAY)
    previous = [item for item in history if item.trading_date < DAY][-1].close
    average = adv20("SSE", DAY, history)
    for scenario in (OPEN, DAILY):
        state = account()
        trade = order(scenario.value, 1000, security=security)
        result = execute(trade, actual_bar, state, scenario, str(previous), str(average))
        proxy = actual_bar.open if scenario == OPEN else actual_bar.amount / actual_bar.volume
        expected_price = (proxy / D("0.01")).quantize(D("1"), rounding="ROUND_HALF_UP") * D("0.01")
        check(f"{scenario.value} 价格代理/成交价/成交量", (result.price_proxy, result.fill.price, result.filled_qty),
              (proxy, expected_price, 1000))
        gross = 1000 * expected_price
        expected_fees = max(D("5"), gross * D("0.00025")).quantize(D("0.01"), rounding="ROUND_HALF_UP")
        expected_fees += (gross * D("0.00001")).quantize(D("0.01"), rounding="ROUND_HALF_UP")
        check(f"{scenario.value} 费用/现金变化", (sum(f.amount for f in result.fees), state.cash-D("100000")),
              (expected_fees, -gross-expected_fees))
        print(f"{scenario.value}：ADV20={average}；容量={result.capacity}；费项={[(f.fee_type, str(f.amount)) for f in result.fees]}")
    print("验收通过：八个例子与补核全部实际 = 期望。")


if __name__ == "__main__":
    main()
