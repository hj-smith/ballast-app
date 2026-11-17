"""SIM-3 验收：候选状态机（一字板、部分成交、跌停到期未平、数据截止）与候选研究口径。"""
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP

from invest.modules.data.index_bars import load_index_daily
from invest.modules.simulation import (
    CALC_VERSION, Candidate, CandidateOutcome, CandidateState, DailyBar, DEFAULT_CASH,
    HORIZONS, Market, Scenario, Security, TURTLE_LOW10, compare_rule, evaluate,
    evaluate_candidates, format_report, load_outcomes, load_signals, save_outcomes,
    use_bulk_risk_status,
)
from invest.modules.simulation.candidates import (
    BENCHMARK_CODE, BENCHMARK_COMPARE_CODE, BENCHMARK_COMPARE_LABEL,
)
from invest.modules.simulation.store import connect, init_schema
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB

D = Decimal
TICK = D("0.01")
SYNTHETIC = Security("SIM3合成证券", "SSE", "MAIN", "STOCK", "NORMAL", None, date(2000, 1, 1), False)
SCR1_RULES = ("trend_breakout@1", "support_pullback@1", "turtle_breakout@1", "main_wave@1")
def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def limit_price(previous, ratio=D("1.1")):
    """与撮合器同一算式：前收×(1±限幅) 按 tick 四舍五入，且至少动一个 tick。"""
    price = (previous * ratio / TICK).quantize(D("1"), rounding=ROUND_HALF_UP) * TICK
    if ratio >= 1:
        return max(previous + TICK, price)
    return min(previous - TICK, max(TICK, price))


def bar(day, opened, high, low, close, volume=1_000_000):
    amount = ((opened + high + low + close) / 4 * volume).quantize(TICK)
    return DailyBar(day, opened, high, low, close, volume, amount)


def flat_bars(days, price=D("10"), volume=1_000_000):
    return {day: bar(day, price, price, price, price, volume) for day in days}


def run_market(history, first_day, benchmark=None):
    days = sorted(history)
    return Market({SYNTHETIC.security_id: SYNTHETIC}, {SYNTHETIC.security_id: history},
                  days[max(0, days.index(first_day) - 30):], benchmark=benchmark)


def signal(day, horizon=20, exit_mode="HORIZON", candidate_id="SIM3-候选"):
    return Candidate(candidate_id, "trend_breakout@1", SYNTHETIC.security_id, day,
                     calendar.session_close_utc("SSE", day), horizon, exit_mode)


def one_word_entry():
    """例 1a：一字涨停连续 6 天 → 6 次入场全受阻、NOT_ENTERED。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))
    history = flat_bars(days[:30])
    price = D("10")
    for offset in range(8):                                  # 信号之后 8 天全是一字涨停
        price = limit_price(price)
        history[days[30 + offset]] = bar(days[30 + offset], price, price, price, price, 120_000)
    market = run_market(history, days[29])
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        outcome = evaluate(signal(days[29]), scenario, market)
        print(f"例 1a {scenario.value}：状态 {outcome.state} ｜ 尝试 {outcome.entry_attempts} ｜ "
              f"入场受阻 {outcome.blocked_buy}")
        check(f"例 1a {scenario.value} 状态", outcome.state, CandidateState.NOT_ENTERED.value)
        check(f"例 1a {scenario.value} 尝试次数", outcome.entry_attempts, 6)
        check(f"例 1a {scenario.value} 阻断原因", outcome.blocked_buy, {"LIMIT_LOCKED": 6})
        check(f"例 1a {scenario.value} 收益不定义", outcome.r, None)
        check(f"例 1a {scenario.value} 无入场日", outcome.entry_day, None)


def open_on_third():
    """例 1b：前两次一字板受阻，第 3 天打开 → 第 3 次入场成交。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))
    history = flat_bars(days[:30])
    first, second = limit_price(D("10")), limit_price(limit_price(D("10")))
    history[days[30]] = bar(days[30], first, first, first, first, 120_000)
    history[days[31]] = bar(days[31], second, second, second, second, 120_000)
    third_limit = limit_price(second)
    history[days[32]] = bar(days[32], second, third_limit, second, D("12.50"), 1_000_000)
    for offset in range(3, 40):
        history[days[32 + offset]] = bar(days[32 + offset], D("12.50"), D("12.80"),
                                         D("12.20"), D("12.50"))
    market = run_market(history, days[29])
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        outcome = evaluate(signal(days[29]), scenario, market)
        print(f"例 1b {scenario.value}：入场日 {outcome.entry_day} ｜ 尝试 {outcome.entry_attempts} ｜ "
              f"股数 {outcome.entry_qty} ｜ 首次受阻 {outcome.first_buy_reason} ｜ "
              f"入场事件 {outcome.entry_event} ｜ 状态 {outcome.state}")
        check(f"例 1b {scenario.value} 入场日", outcome.entry_day, days[32])
        check(f"例 1b {scenario.value} 尝试次数", outcome.entry_attempts, 3)
        check(f"例 1b {scenario.value} 前两次受阻", outcome.blocked_buy, {"LIMIT_LOCKED": 2})
        check(f"例 1b {scenario.value} 已入场", outcome.state in (CandidateState.CLOSED.value,
                                                               CandidateState.OPEN_AT_END.value), True)
        check(f"例 1b {scenario.value} 数量为正", outcome.entry_qty > 0, True)


def partial_fill():
    """例 2：容量不足的部分成交 → 当日停止追买，E = 首笔日，余量不再追。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))
    history = flat_bars(days[:30], volume=100_000)           # ADV20 = 10 万股 → 开盘容量 1000 股
    first, second = limit_price(D("10")), limit_price(limit_price(D("10")))
    history[days[30]] = bar(days[30], first, first, first, first, 120_000)
    history[days[31]] = bar(days[31], second, second, second, second, 120_000)
    history[days[32]] = bar(days[32], second, limit_price(second), second, D("12.50"), 120_000)
    for offset in range(3, 40):
        history[days[32 + offset]] = bar(days[32 + offset], D("12.50"), D("12.80"),
                                         D("12.20"), D("12.50"), 120_000)
    market = run_market(history, days[29])
    expected_qty = {Scenario.OPEN_SCENARIO: 1000,      # 1% × ADV20 10 万股
                    Scenario.DAY_SCENARIO: 6000}       # 5% × 当日量 12 万股
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        outcome = evaluate(signal(days[29]), scenario, market)
        wanted = int(DEFAULT_CASH / D("10"))                 # 按信号日收盘价能申报 1 万股
        print(f"例 2 {scenario.value}：申报 {wanted} 股 ｜ 成交 {outcome.entry_qty} 股 ｜ "
              f"尝试 {outcome.entry_attempts} ｜ E {outcome.entry_day}")
        check(f"例 2 {scenario.value} 部分成交量", outcome.entry_qty, expected_qty[scenario])
        check(f"例 2 {scenario.value} 不再追余量", outcome.entry_attempts, 3)
        check(f"例 2 {scenario.value} 部分成交 < 申报", outcome.entry_qty < wanted, True)


def limit_down_exit():
    """例 3：持有到期遇跌停连续 6 天 → OPEN_AT_END，按最后收盘估值，R 为负并保留。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))
    history = flat_bars(days[:30])
    history[days[30]] = bar(days[30], D("10"), D("10.10"), D("9.90"), D("10"), 1_000_000)
    history[days[31]] = bar(days[31], D("10"), D("10.05"), D("9.95"), D("9.98"), 1_000_000)
    price = D("9.98")
    for offset in range(6):                                  # 到期后 6 天连续一字跌停
        price = limit_price(price, D("0.9"))
        history[days[32 + offset]] = bar(days[32 + offset], price, price, price, price, 100_000)
    market = run_market(history, days[29])
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        outcome = evaluate(signal(days[29], horizon=1), scenario, market)
        identity = (outcome.cash + outcome.stock_value + outcome.receivable
                    - outcome.payable - DEFAULT_CASH) / DEFAULT_CASH
        print(f"例 3 {scenario.value}：状态 {outcome.state} ｜ 出场尝试 {outcome.exit_attempts} ｜ "
              f"出场受阻 {outcome.blocked_sell} ｜ 估值日 {outcome.valuation_day} ｜ "
              f"持仓 {outcome.entry_qty} 股 ｜ R {outcome.r}")
        check(f"例 3 {scenario.value} 状态", outcome.state, CandidateState.OPEN_AT_END.value)
        check(f"例 3 {scenario.value} 出场尝试次数", outcome.exit_attempts, 6)
        check(f"例 3 {scenario.value} 出场受阻原因", outcome.blocked_sell, {"LIMIT_LOCKED": 6})
        check(f"例 3 {scenario.value} 没有成交出场", outcome.exit_day, None)
        check(f"例 3 {scenario.value} 未平仓仍估值", outcome.stock_value, outcome.entry_qty * price)
        check(f"例 3 {scenario.value} R 为负并等于恒等式", outcome.r, identity)
        check(f"例 3 {scenario.value} R < 0", outcome.r < 0, True)


def design_counterexample():
    """例 4：50 笔入场，25 笔完成各 +10%、25 笔未完成估值各 −30%（设计 §6.4 反例）。"""
    rows = []
    for index in range(50):
        closed = index < 25
        outcome = CandidateOutcome(
            candidate_id=f"SIM3-反例-{index}", scan_run_id=None, rule_id="反例@1",
            security_id=SYNTHETIC.security_id, signal_day=date(2026, 5, 4),
            signal_at=calendar.session_close_utc("SSE", date(2026, 5, 4)),
            scenario=Scenario.OPEN_SCENARIO.value, exit_mode="HORIZON", horizon=20,
            calc_version=CALC_VERSION,
            state=(CandidateState.CLOSED.value if closed else CandidateState.OPEN_AT_END.value),
            r=(D("0.10") if closed else D("-0.30")),
            computed_at=datetime.now())
        rows.append(outcome.row())
    report, = compare_rule(rows)
    closed_mean = report["closed_r"]["mean"]
    overall_mean = report["all_entered_r"]["mean"]
    print(f"例 4：完成组均值 {closed_mean}（{closed_mean * 100}%）｜ 全部已入场均值 "
          f"{overall_mean}（{overall_mean * 100}%）｜ 完成 {report['closed']} 笔 ｜ 未完成 "
          f"{report['open_at_end']} 笔 ｜ 未完成组均值 {report['open_at_end_r']['mean']}")
    check("例 4 完成组均值", closed_mean, D("0.10"))
    check("例 4 全部已入场均值", overall_mean, D("-0.10"))
    check("例 4 两个分母不混", closed_mean != overall_mean, True)
    print("  → 只拿完成组 +10% 当总体是错的；总体是 −10%（未完成仍估值、保留风险）。")


def real_candidates():
    """例 5：SCR-1 四条规则一年的真实候选，两种执行情景各跑一遍；基准 = 沪深 300 价格指数。"""
    start, end = date(2025, 11, 17), date(2026, 11, 16)
    signals = load_signals(SCR1_RULES, start, end)
    print(f"例 5：真实候选 {len(signals)} 条（含海龟的 10 日低点退出另算），区间 {start}—{end}")
    security_ids = sorted({item.security_id for item in signals})
    load_start = calendar.trading_days_between("SSE", date(2025, 1, 1), start)[-21]
    use_bulk_risk_status()
    market = Market.load(security_ids, load_start, end)
    compare = Market.load([], start, end, benchmark_code=BENCHMARK_COMPARE_CODE)
    print(f"  证券 {len(security_ids)} 只 ｜ 行情 {len(market.bars)} 只 ｜ 交易日 "
          f"{len(market.days)} 天 ｜ 基准 {market.benchmark_label}")
    index = load_index_daily(BENCHMARK_CODE, start, end)
    first, last = Decimal(str(index.close.iloc[0])), Decimal(str(index.close.iloc[-1]))
    expected = (last - first) / first
    print(f"  手算基准：{BENCHMARK_CODE} {index.trading_date.iloc[0]} 收盘 {first} → "
          f"{index.trading_date.iloc[-1]} 收盘 {last} = {expected * 100:+.2f}%")
    check("例 5 基准代码", market.benchmark_code, BENCHMARK_CODE)
    check("例 5 基准等于指数日线手算", market.benchmark_return(start, end), (expected, "OK"))
    check("例 5 对照为 510300 原价", compare.benchmark_label, BENCHMARK_COMPARE_LABEL)
    print(f"  对照 {compare.benchmark_label} 同期 "
          f"{compare.benchmark_return(start, end)[0] * 100:+.2f}%")
    rows = evaluate_candidates(signals, market)
    conn = connect()
    init_schema(conn)
    save_outcomes(conn, rows)
    runs = {item.scan_run_id for item in signals}
    restored = sum(1 for row in load_outcomes(calc_version=CALC_VERSION)
                   if row["scan_run_id"] in runs)
    print(f"  结果 {len(rows)} 行已写 candidate_outcome（{ACCOUNTS_DB.name}）；本次扫描 run 读回 "
          f"{restored} 行（旧 scan_run 的历史结果保留，不覆盖）")
    check("例 5 写读行数一致", restored, len(rows))
    check("例 5 情景各自成行", len({row["scenario"] for row in rows}), 2)
    print("执行假设：每候选独立 10 万元；参与率 开盘 1% / 全日 5% / 收盘 1%；滑点 0；"
          "入场与出场各 6 次尝试；公司行动 NOT_APPLIED。")
    for line in format_report(compare_rule(rows, market=market, compare_market=compare)):
        print(line)
    print("以上为执行假设下的候选研究统计，不构成规则有效性判断；第一次宣称有效前须过关口 2。")


def turtle_exit_variant():
    """海龟信号同时给规则自带的 10 日低点退出与固定 horizon 两行（例 5 已含，此处核对分组）。"""
    start, end = date(2025, 11, 17), date(2026, 11, 16)
    signals = [item for item in load_signals(SCR1_RULES, start, end)
               if item.exit_mode == TURTLE_LOW10]
    modes = {item.exit_mode for item in signals}
    check("海龟候选带 10 日低点退出", modes, {TURTLE_LOW10})
    print(f"海龟 10 日低点退出候选 {len(signals)} 条；固定 horizon 由同批 HORIZON 行另报，"
          f"turtle horizon = {HORIZONS['turtle_breakout@1']}")


def data_cutoff_states():
    """例 7：数据截止 ≠ 受阻——等待入场与观察期未结束两种状态（不算尝试、不定终态）。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))
    window = days[:40]                                  # 已落盘行情到 window[-1]
    # 7a：信号在数据末前 2 个交易日，此后两天都是一字涨停 → 2 次真尝试后数据用完
    history = flat_bars(window[:38])
    price = D("10")
    for day in window[38:]:
        price = limit_price(price)
        history[day] = bar(day, price, price, price, price, 120_000)
    market = Market({SYNTHETIC.security_id: SYNTHETIC}, {SYNTHETIC.security_id: history}, window)
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        outcome = evaluate(signal(window[37]), scenario, market)
        print(f"例 7a {scenario.value}：状态 {outcome.state} ｜ 数据内尝试 {outcome.entry_attempts} ｜ "
              f"入场受阻 {outcome.blocked_buy} ｜ 入场日 {outcome.entry_day} ｜ R {outcome.r}")
        check(f"例 7a {scenario.value} 状态", outcome.state, CandidateState.WAITING_ENTRY.value)
        check(f"例 7a {scenario.value} 只算数据内的尝试", outcome.entry_attempts, 2)
        check(f"例 7a {scenario.value} 受阻原因", outcome.blocked_buy, {"LIMIT_LOCKED": 2})
        check(f"例 7a {scenario.value} 未入场但不是终态", outcome.entry_day, None)
        check(f"例 7a {scenario.value} 收益不定义", outcome.r, None)
    # 7b：入场后观察期未走完数据就结束 → 观察期未结束（按最后收盘浮动估值）
    history = flat_bars(window[:38])
    for day in window[38:]:
        history[day] = bar(day, D("10"), D("10.40"), D("9.90"), D("10.30"), 1_000_000)
    market = Market({SYNTHETIC.security_id: SYNTHETIC}, {SYNTHETIC.security_id: history}, window)
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        outcome = evaluate(signal(window[36], horizon=5), scenario, market)
        identity = (outcome.cash + outcome.stock_value + outcome.receivable
                    - outcome.payable - DEFAULT_CASH) / DEFAULT_CASH
        print(f"例 7b {scenario.value}：状态 {outcome.state} ｜ 入场日 {outcome.entry_day} ｜ "
              f"出场尝试 {outcome.exit_attempts} ｜ 估值日 {outcome.valuation_day} ｜ "
              f"浮动 R {outcome.r} ｜ 备注 {None if outcome.detail is None else outcome.detail['note']}")
        check(f"例 7b {scenario.value} 状态", outcome.state, CandidateState.WAITING_EXIT.value)
        check(f"例 7b {scenario.value} 到期日在数据末之后不算尝试", outcome.exit_attempts, 0)
        check(f"例 7b {scenario.value} 没有成交出场", outcome.exit_day, None)
        check(f"例 7b {scenario.value} 仍持仓估值", outcome.stock_value,
              outcome.entry_qty * D("10.30"))
        check(f"例 7b {scenario.value} 浮动 R 等于恒等式", outcome.r, identity)
        check(f"例 7b {scenario.value} 标注观察期未结束", outcome.detail["note"],
              "FLOATING_HOLDING_PERIOD_NOT_FINISHED")


def main():
    print(f"示例账本：{ACCOUNTS_DB}")
    one_word_entry()
    open_on_third()
    partial_fill()
    limit_down_exit()
    design_counterexample()
    data_cutoff_states()
    turtle_exit_variant()
    started = datetime.now()
    real_candidates()
    print(f"例 5 用时：{(datetime.now() - started).total_seconds():.1f} 秒")
    print("验收通过：一字板、部分成交、跌停到期、数据截止、反例算术与真实候选全部实际 = 期望。")


if __name__ == "__main__":
    main()
