"""SIM-4 验收：规则账户回测与每日模拟交易（共享现金、整手、持仓上限、税费、逐日 = 批量）。"""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from invest.modules.ledger import load_seed, load_state, sellable_qty
from invest.modules.data.index_bars import load_index_daily
from invest.modules.simulation import (
    Candidate, DailyBar, Market, Policy, Scenario, Security, account_report, backtest,
    format_account_report, paper_create, paper_step,
)
from invest.modules.simulation.candidates import BENCHMARK_CODE, BENCHMARK_COMPARE_CODE
from invest.modules.simulation.store import (
    connect, load_account, load_account_by_run, load_nav, load_positions, load_run, load_skips,
    load_steps,
)
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT

D = Decimal
TICK = D("0.01")
SCR1_RULES = ("trend_breakout@1", "support_pullback@1", "turtle_breakout@1", "main_wave@1")


def check(label, actual, expected):
    shown = f"{actual}" if len(f"{actual}") <= 120 else f"{type(actual).__name__}[{len(actual)}] {list(actual)[:2]}…"
    print(f"{label}：实际 {shown} / 期望 {expected if len(f'{expected}') <= 60 else '<同上>'}"
          f"；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def security(identity, list_date=date(2000, 1, 1)):
    return Security(identity, "SSE", "MAIN", "STOCK", "NORMAL", None, list_date, False)


def bar(day, opened, high, low, close, volume=4_000_000):
    amount = ((opened + high + low + close) / 4 * volume).quantize(TICK)
    return DailyBar(day, opened, high, low, close, volume, amount)


def flat(days, price=D("10"), volume=4_000_000):
    return {day: bar(day, price, price, price, price, volume) for day in days}


def limit_price(previous, ratio=D("1.1")):
    price = (previous * ratio / TICK).quantize(D("1"), rounding=ROUND_HALF_UP) * TICK
    return max(previous + TICK, price) if ratio >= 1 else min(previous - TICK, max(TICK, price))


def signal(day, identity, rule_id="trend_breakout@1", horizon=3, exit_mode="HORIZON"):
    return Candidate(f"SIM4-{identity}-{day}-{rule_id}", rule_id, identity, day,
                     calendar.session_close_utc("SSE", day), horizon, exit_mode)


def synthetic(securities, histories, days):
    return Market(securities, histories, days)


def run_forward(policy, rule_ids, days, market, signals_by_day, name="SIM-4 合成账户"):
    account = paper_create(name, policy, rule_ids, days[0])
    for day in days:
        paper_step(account, day, market=market, signals=signals_by_day.get(day, []))
    return account


def positions_of(account):
    with connect() as conn:
        return load_positions(conn, account)


def skipped(account):
    with connect() as conn:
        return [(item["security_id"], item["reason"]) for item in load_skips(conn, account)]


def verify_days(account):
    """每天恒等式：NAV = 现金 + 证券市值 + 应收；现金变动 = 成交额差额 − 费用。"""
    with connect() as conn:
        steps = load_steps(conn, account)
        fills = [row for row in conn.execute(
            "SELECT trading_date, side, qty, price, fill_id FROM ledger_fill "
            "WHERE account_id=? ORDER BY seq", (account,))]
        fees = {}
        for fill_id, amount in conn.execute(
                "SELECT fill_id, amount FROM ledger_fee_item WHERE account_id=?", (account,)):
            fees[fill_id] = fees.get(fill_id, D(0)) + D(amount)
    previous, bad_nav, bad_cash = steps[0]["cash"], 0, 0
    for item in steps:
        if item["nav"] is not None:
            bad_nav += item["nav"] != item["cash"] + item["stock_value"] + item["receivable"]
        day_fills = [row for row in fills if row[0] == item["trading_date"].isoformat()]
        signed = sum((D(row[2]) * D(row[3]) * (1 if row[1] == "SELL" else -1)
                      for row in day_fills), D(0))
        paid = sum((fees[row[4]] for row in day_fills), D(0))
        bad_cash += item["cash"] - previous != signed - paid
        previous = item["cash"]
    check(f"{account} NAV 恒等式不一致天数", bad_nav, 0)
    check(f"{account} 现金恒等式不一致天数", bad_cash, 0)


def one_slot():
    """例 1：最多持仓 1，同日两只候选只买排名第一；卖出后空位能被下一只候选用上。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))[:40]
    first, second = "SIM4合成证券A", "SIM4合成证券B"
    securities = {identity: security(identity) for identity in (first, second)}
    histories = {identity: flat(days) for identity in (first, second)}
    market = synthetic(securities, histories, days)
    signals = {days[30]: [signal(days[30], first, horizon=3),
                          signal(days[30], second, horizon=3)],
               days[35]: [signal(days[35], second, horizon=3)]}
    policy = Policy(opening_cash=D(100000), max_positions=1)
    account = run_forward(policy, ["trend_breakout@1"], days, market, signals)
    positions = positions_of(account)
    check("例 1 持仓笔数", len(positions), 2)
    check("例 1 先买排名第一", (positions[0]["security_id"], positions[0]["status"]),
          (first, "CLOSED"))
    check("例 1 入场日", positions[0]["entry_day"], days[31])
    check("例 1 数量（含费不超支）", positions[0]["entry_qty"], 9900)
    check("例 1 到期日 E+3", positions[0]["exit_due_day"], days[34])
    check("例 1 卖出日（下一可参与事件）", positions[0]["exit_day"], days[35])
    check("例 1 第二只当日记 NO_SLOT", (second, "NO_SLOT") in skipped(account), True)
    check("例 1 空位释放后买第二只",
          (positions[1]["security_id"], positions[1]["entry_day"], positions[1]["status"]),
          (second, days[36], "OPEN"))
    check("例 1 已平仓盈亏", positions[0]["realized_pnl"] < 0, True)
    verify_days(account)
    print(f"  例 1 明细：{positions}")


def shared_cash():
    """例 2：共享现金——三只候选只够两只的整手，第三只 NO_CASH；T+1 买入当天不能卖。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))[:40]
    cheap_a, cheap_b, pricey = "SIM4合成证券A", "SIM4合成证券B", "SIM4合成证券C"
    securities = {identity: security(identity)
                  for identity in (cheap_a, cheap_b, pricey)}
    histories = {cheap_a: flat(days), cheap_b: flat(days),
                 pricey: flat(days, D("400"))}
    market = synthetic(securities, histories, days)
    signals = {days[30]: [signal(days[30], cheap_a, horizon=30),
                          signal(days[30], cheap_b, horizon=30),
                          signal(days[30], pricey, horizon=30)]}
    policy = Policy(opening_cash=D(100000), max_positions=5)
    account = run_forward(policy, ["trend_breakout@1"], days, market, signals, "SIM-4 共享现金")
    positions = positions_of(account)
    check("例 2 成交只数", [item["security_id"] for item in positions], [cheap_a, cheap_b])
    check("例 2 第一只整手数量", positions[0]["entry_qty"], 2000)
    check("例 2 第二只整手数量（同日委托共用下单时 NAV）", positions[1]["entry_qty"], 2000)
    check("例 2 第三只记 NO_CASH（一手 40000 超过单只目标）",
          (pricey, "NO_CASH") in skipped(account), True)
    with connect() as conn:
        state = load_state(conn, account, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    check("例 2 T+1 买入当天可卖", sellable_qty(state, cheap_a, days[31]), 0)
    check("例 2 T+1 次日可卖", sellable_qty(state, cheap_a, days[32]), 2000)
    check("例 2 现金流为正", state.cash > 0, True)
    verify_days(account)
    print(f"  例 2 期末现金 {state.cash} 元；明细 {positions}")


def one_word_six_days():
    """例 3：一字涨停 6 天的候选占着空位 6 天后放弃，空位当天就能给下一只候选用。"""
    days = calendar.trading_days_between("SSE", date(2026, 3, 2), date(2026, 6, 30))[:45]
    locked, fresh = "SIM4合成证券A", "SIM4合成证券B"
    securities = {identity: security(identity) for identity in (locked, fresh)}
    history = flat(days[:31])
    price = D("10")
    for offset in range(6):
        price = limit_price(price)
        history[days[31 + offset]] = bar(days[31 + offset], price, price, price, price, 120_000)
    histories = {locked: history, fresh: flat(days)}
    market = synthetic(securities, histories, days)
    signals = {days[30]: [signal(days[30], locked)], days[36]: [signal(days[36], fresh)]}
    policy = Policy(opening_cash=D(100000), max_positions=1)
    account = run_forward(policy, ["trend_breakout@1"], days, market, signals, "SIM-4 一字板")
    with connect() as conn:
        attempts = conn.execute(
            "SELECT trading_date, reason FROM sim_attempt WHERE run_id=(SELECT run_id FROM "
            "strategy_account WHERE account_id=?) ORDER BY seq", (account,)).fetchall()
        orders = conn.execute(
            "SELECT COUNT(*) FROM strategy_order WHERE account_id=? AND kind='ENTRY' "
            "AND security_id=?", (account, locked)).fetchone()[0]
        last = conn.execute(
            "SELECT status, note FROM strategy_order WHERE account_id=? AND kind='ENTRY' "
            "AND security_id=? ORDER BY rowid DESC LIMIT 1", (account, locked)).fetchone()
    positions = positions_of(account)
    check("例 3 入场尝试 6 次", sum(1 for day, reason in attempts if reason == "LIMIT_LOCKED"), 6)
    check("例 3 买委托也是 6 张（每张重算）", orders, 6)
    check("例 3 第 6 次仍未成交，委托记放弃", tuple(last), ("ABANDONED", "LIMIT_LOCKED"))
    check("例 3 一字板那一段没有建仓", [item["security_id"] for item in positions], [fresh])
    check("例 3 空位释放后下一只次日成交", positions[0]["entry_day"], days[37])
    verify_days(account)
    print(f"  例 3 尝试：{[reason for day, reason in attempts]}")


def _ledger_view(conn, account_id, run_id):
    """把批量与逐日两个账户的同构视图取出来比到分：净值、委托、成交、每次判定。"""
    nav = [(item.trading_date, item.nav, item.cash, item.stock_value)
           for item in load_nav(run_id)]
    orders = [(row[0], row[1], row[2], row[3], row[4]) for row in conn.execute(
        "SELECT json_extract(eligible_from, '$.trading_date'), json_extract(eligible_from, "
        "'$.event'), side, security_id, qty FROM sim_order WHERE run_id=? ORDER BY rowid",
        (run_id,))]
    orders_filled = [(row[0], row[1], row[2]) for row in conn.execute(
        "SELECT security_id, qty, filled_qty FROM sim_order WHERE run_id=? ORDER BY rowid",
        (run_id,))]
    fills = [(row[0], row[1], row[2], row[3], row[4]) for row in conn.execute(
        "SELECT trading_date, security_id, side, qty, price FROM ledger_fill "
        "WHERE account_id=? ORDER BY seq", (account_id,))]
    attempts = [(row[0], row[1], row[2], row[3], row[4]) for row in conn.execute(
        "SELECT trading_date, event, reason, filled_qty, price_proxy FROM sim_attempt "
        "WHERE run_id=? ORDER BY seq", (run_id,))]
    steps = [(item["trading_date"], item["nav"], item["entries"], item["exits"])
             for item in load_steps(conn, account_id)]
    return nav, orders, orders_filled, fills, attempts, steps


def stepwise_equals_batch():
    """例 4：逐日 paper_step = 批量回测（两情景），且同一天重跑不重复记账。"""
    start, end = date(2026, 10, 8), date(2026, 11, 16)
    days = calendar.trading_days_between("SSE", start, end)
    print(f"例 4 区间 {start}—{end}，交易日 {len(days)} 天；两情景分开比。")
    reports = []
    for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
        policy = Policy(opening_cash=D(1000000), max_positions=5, scenario=scenario)
        batch_run = backtest(f"SIM-4 批量 {scenario.value}", policy, SCR1_RULES, start, end)
        forward = paper_create(f"SIM-4 逐日 {scenario.value}", policy, SCR1_RULES, start)
        with connect() as conn:
            forward_run = load_account(conn, forward)["run_id"]
        for day in days:
            paper_step(forward, day)
        with connect() as conn:
            batch = _ledger_view(conn, load_account_by_run(conn, batch_run)["account_id"],
                                 batch_run)
            stepwise = _ledger_view(conn, forward, forward_run)
            before = (len(load_steps(conn, forward)),
                      conn.execute("SELECT COUNT(*) FROM sim_order WHERE run_id=?",
                                   (forward_run,)).fetchone()[0],
                      conn.execute("SELECT COUNT(*) FROM ledger_fill WHERE account_id=?",
                                   (forward,)).fetchone()[0],
                      conn.execute("SELECT COUNT(*) FROM sim_attempt WHERE run_id=?",
                                   (forward_run,)).fetchone()[0])
        names = ("逐日 NAV", "委托", "委托成交量", "成交", "每次判定", "逐日步")
        for label, left, right in zip(names, batch, stepwise):
            check(f"例 4 {scenario.value} {label}到分一致", left, right)
        again = paper_step(forward, days[-1])
        with connect() as conn:
            after = (len(load_steps(conn, forward)),
                     conn.execute("SELECT COUNT(*) FROM sim_order WHERE run_id=?",
                                  (forward_run,)).fetchone()[0],
                     conn.execute("SELECT COUNT(*) FROM ledger_fill WHERE account_id=?",
                                  (forward,)).fetchone()[0],
                     conn.execute("SELECT COUNT(*) FROM sim_attempt WHERE run_id=?",
                                  (forward_run,)).fetchone()[0])
        check(f"例 4 {scenario.value} 同日重跑不重复记账", after, before)
        check(f"例 4 {scenario.value} 同日重跑返回原结果", again.note, "ALREADY_COMPLETED")
        reports.append(account_report(batch_run))
        print(f"  {scenario.value}：批量 {batch_run[:8]} ｜ 逐日 {forward_run[:8]} ｜ "
              f"成交 {len(stepwise[3])} 笔 ｜ 期末净值 {stepwise[0][-1][1]}")
    print("  " + "\n  ".join(format_account_report(reports)))


def real_accounts():
    """例 5：SCR-1 四条规则各一个账户、两情景；海龟另跑固定观察期做对照。基准 = 沪深 300 指数。"""
    start, end = date(2025, 11, 17), date(2026, 11, 16)
    market = Market.load([], start, end)
    compare = Market.load([], start, end, benchmark_code=BENCHMARK_COMPARE_CODE)
    index = load_index_daily(BENCHMARK_CODE, start, end)
    first, last = Decimal(str(index.close.iloc[0])), Decimal(str(index.close.iloc[-1]))
    expected = (last - first) / first
    print(f"\n例 5 基准：{market.benchmark_label} ｜ {start} 收盘 {first} → {end} 收盘 "
          f"{last} = {expected * 100:+.2f}%（手算）")
    check("例 5 基准代码", market.benchmark_code, BENCHMARK_CODE)
    check("例 5 基准等于指数日线手算", market.benchmark_return(start, end), (expected, "OK"))
    print(f"例 5 对照：{compare.benchmark_label} ｜ 同期 "
          f"{compare.benchmark_return(start, end)[0] * 100:+.2f}%")
    plans = [(rule_id, None) for rule_id in SCR1_RULES]
    plans.append(("turtle_breakout@1", "HORIZON"))
    for rule_id, exit_mode in plans:
        reports = []
        for scenario in (Scenario.OPEN_SCENARIO, Scenario.DAY_SCENARIO):
            policy = Policy(opening_cash=D(1000000), max_positions=5, scenario=scenario,
                            exit_mode=exit_mode)
            label = f"{rule_id} {exit_mode or '规则默认退出'} {scenario.value}"
            run_id = backtest(f"SIM-4 {label}", policy, [rule_id], start, end)
            report = account_report(run_id)
            reports.append(report)
            check(f"例 5 {label} 基准", (report["benchmark_code"], report["benchmark_label"]),
                  (BENCHMARK_CODE, market.benchmark_label))
            check(f"例 5 {label} run 参数记基准", load_run(run_id)["params"]["benchmark"],
                  BENCHMARK_CODE)
        print("")
        for line in format_account_report(reports):
            print(line)
    print("今晚公司行动全市场回补前复权因子多数为 1，上面十张表的收益只说明机器跑通；"
          "回补后需重跑。")


def regressions():
    """例 6：SIM-1 / SIM-2 / SIM-3 的验收例子全过（同一环境、同一提交）。"""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent
    for name in ("examples_simulation.py", "examples_simulation_run.py",
                 "examples_candidates.py"):
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(root / name)],
                                capture_output=True, text=True, encoding="utf-8")
        tail = (result.stdout or "").strip().splitlines()[-1:] or ["（无输出）"]
        print(f"例 6 {name} 退出码 {result.returncode} ｜ 末行 {tail[0]}")
        check(f"例 6 回归 {name} 退出码", result.returncode, 0)


def main():
    print(f"示例账本：{ACCOUNTS_DB}")
    one_slot()
    shared_cash()
    one_word_six_days()
    stepwise_equals_batch()
    real_accounts()
    regressions()
    print("验收通过：账户共享现金、空位、NO_SLOT / NO_CASH、一字板放弃、逐日 = 批量、"
          "真实四条规则与回归例子全部实际 = 期望。")


if __name__ == "__main__":
    main()
