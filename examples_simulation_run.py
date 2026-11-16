"""SIM-2 验收：手算、逐日恒等式、真实篮子与旧接口回归另行运行。"""
from datetime import date, timedelta
from decimal import Decimal
import sqlite3

from invest.modules.data import load_daily, resolve
from invest.modules.ledger import load_seed, load_state
from invest.modules.simulation import (
    AccountSpec, DailyBar, Intent, Security, compare, load_nav, load_run, run_pair,
)
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT

D = Decimal
RULES = load_seed(SEED_ROOT / "A股交易规则种子.csv")


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def verify_daily(run_id):
    curve = load_nav(run_id)
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        state = load_state(conn, f"SIM:{run_id}", RULES)
    previous = state.account.opening_cash
    bad_nav = bad_cash = 0
    for item in curve:
        if item.nav is not None:
            bad_nav += item.nav != item.cash + item.stock_value + item.receivable
        fills = [fill for fill in state.fills if fill.trading_date == item.trading_date]
        fill_ids = {fill.fill_id for fill in fills}
        signed = sum((fill.qty * fill.price * (1 if fill.side == "SELL" else -1)
                      for fill in fills), D(0))
        fees = sum((fee.amount for fill_id, fee in state.fee_items if fill_id in fill_ids), D(0))
        bad_cash += item.cash - previous != signed - fees
        previous = item.cash
    check(f"{run_id} NAV 恒等式不一致天数", bad_nav, 0)
    check(f"{run_id} 现金恒等式不一致天数", bad_cash, 0)
    return state


def synthetic():
    check("专属ETF子类（生效日）", RULES.rule_instrument_type(
        "内部稳定键", "SSE", "513650", "ETF", date(2023, 4, 4)), "ETF_CROSS_BORDER_513650")
    check("专属ETF子类（生效前）", RULES.rule_instrument_type(
        "内部稳定键", "SSE", "513650", "ETF", date(2023, 4, 3)), "ETF")
    check("不猜ETF前缀", RULES.rule_instrument_type(
        "内部稳定键", "SSE", "513999", "ETF", date(2026, 11, 16)), "ETF")
    days = calendar.trading_days_between("SSE", date(2026, 11, 12), date(2026, 11, 16))
    prior = calendar.trading_days_between("SSE", days[0]-timedelta(days=60),
                                         days[0]-timedelta(days=1))[-20:]
    security = Security("SIM2合成证券", "SSE", "MAIN")
    history = [DailyBar(day, D(10), D(11), D(9), D(10), 1000000, D(10000000))
               for day in prior]
    # 三天：OPEN 买10卖10.8；DAY 买10.2卖10.6；收盘10.5、10.7、10.7。
    history += [DailyBar(days[0], D("10"), D("10.8"), D("9.9"), D("10.5"),
                         1000000, D("10200000")),
                DailyBar(days[1], D("10.8"), D("10.9"), D("10.4"), D("10.7"),
                         1000000, D("10600000")),
                DailyBar(days[2], D("10.7"), D("10.9"), D("10.4"), D("10.7"),
                         1000000, D("10700000"))]
    intents = [Intent(prior[-1], security.security_id, "BUY",
                      calendar.session_close_utc("SSE", prior[-1]), qty=1000),
               Intent(days[0], security.security_id, "SELL",
                      calendar.session_close_utc("SSE", days[0]), qty=1000)]
    args = dict(securities={security.security_id: security}, bars={security.security_id: history})
    pair = run_pair(intents, AccountSpec(D(100000)), days[0], days[-1], **args)
    stats = compare(*pair)
    # 手算：佣金各5；过户费分别0.10/0.11；卖方印花税5.40或5.30。
    for identity, cash, fee in zip(pair, (D("100784.39"), D("100384.49")),
                                   (D("15.61"), D("15.51"))):
        state = verify_daily(identity)
        check("手算期末现金/费用/成交笔数",
              (state.cash, stats[identity]["total_fees"], stats[identity]["fill_count"]),
              (cash, fee, 2))
        check("手算净值天数", len(load_nav(identity)), 3)
        check("手算最大回撤", stats[identity]["max_drawdown"], D(0))
        check("公司行动参数", load_run(identity)["params"]["corporate_actions"], "NOT_APPLIED")
        check("账户独立类型", (state.account.account_id, state.account.account_type),
              (f"SIM:{identity}", "BACKTEST"))
    old = (load_run(pair[0]), load_nav(pair[0]))
    rerun = run_pair(intents, AccountSpec(D(100000)), days[0], days[-1], **args)
    check("相同参数新 run_id", len(set((*pair, *rerun))), 4)
    check("旧 run 保留", (load_run(pair[0]), load_nav(pair[0])) == old, True)
    check("重跑参数相同", load_run(pair[0])["params"] == load_run(rerun[0])["params"], True)
    check("重跑费用后净值相同", [item.nav for item in load_nav(pair[0])],
          [item.nav for item in load_nav(rerun[0])])

    # 缺价必须持有证券才触发：买入后不卖，第二天整根 bar 缺失。
    missing = {security.security_id: [bar for bar in history if bar.trading_date != days[1]]}
    pair_missing = run_pair(intents[:1], AccountSpec(D(100000)), days[0], days[-1],
                            securities=args["securities"], bars=missing)
    for identity in pair_missing:
        item = load_nav(identity)[1]
        check("缺收盘价标不可估", (item.stock_value, item.nav, item.unvalued_count), (None, None, 1))
        check("缺估值不补回撤", compare(*pair_missing)[identity]["max_drawdown"], None)

    # 一个共享容量事件：先到的20000股单成交10000、余量到期，后单容量不足。
    shared_intents = [Intent(prior[-1], security.security_id, "BUY",
                             calendar.session_close_utc("SSE", prior[-1]), qty=qty)
                      for qty in (20000, 100)]
    constrained = run_pair(shared_intents, AccountSpec(D(1000000)), days[0], days[-1], **args)
    first_stats = compare(*constrained)[constrained[0]]
    check("落库容量不足与到期原因", first_stats["unfilled_reasons"], {"CAPACITY": 1, "EXPIRED": 2})
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        records = conn.execute("SELECT reason, filled_qty FROM sim_attempt WHERE run_id=? ORDER BY seq",
                               (constrained[0],)).fetchall()
    check("每次判定逐行保存", records, [("FILLED", 10000), ("CAPACITY", 0), ("EXPIRED", 0), ("EXPIRED", 0)])

    # 目标金额只用信号日收盘10元，不能用翌日open10或DAY10.2倒推股数。
    budget = [Intent(prior[-1], security.security_id, "BUY",
                     calendar.session_close_utc("SSE", prior[-1]), target_value=D(10000))]
    budget_pair = run_pair(budget, AccountSpec(D(100000)), days[0], days[-1], **args)
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        check("两情景目标金额同股数", [conn.execute("SELECT qty FROM sim_order WHERE run_id=?", (r,)).fetchone()[0]
                                     for r in budget_pair], [1000, 1000])
    print("手算与补核通过。")


def real_history():
    start, end = date(2025, 11, 17), date(2026, 11, 16)
    days = calendar.trading_days_between("SSE", start, end)
    basket = [("SSE", "600036"), ("SSE", "600941"), ("SSE", "600019"),
              ("SZSE", "002643"), ("SZSE", "300054"), ("SSE", "513650")]
    intents = []
    for exchange, code in basket:
        security_id = resolve(exchange, code, end)
        frame = load_daily(security_id, start, end)
        prices = {row.trading_date: D(str(row.close)) for row in frame.itertuples()}
        month_days = calendar.trading_days_between(exchange, start.replace(day=1), end)
        first_month_days = [day for i, day in enumerate(month_days)
                            if day >= start and (i == 0 or (day.year, day.month) !=
                                                 (month_days[i-1].year, month_days[i-1].month))]
        check(f"{code} 月首信号收盘价齐全", sum(day in prices for day in first_month_days), len(first_month_days))
        for day in first_month_days:
            visible = calendar.session_close_utc(exchange, day)
            intents.append(Intent(day, security_id, "BUY", visible, target_value=D(10000)))
            # 买入在信号后第1日，卖出在信号后第11日，相隔10个交易日。
            sell_index = days.index(day) + 10
            if sell_index < len(days):
                sell_day = days[sell_index]
                intents.append(Intent(sell_day, security_id, "SELL",
                                      calendar.session_close_utc(exchange, sell_day),
                                      qty=int(D(10000) / prices[day])))
    intents.sort(key=lambda intent: (intent.day, intent.security_id))
    pair = run_pair(intents, AccountSpec(D(100000)), start, end)
    stats = compare(*pair)
    print("真实区间：执行假设、不构成收益判断；初始现金10万元，参与率1%/5%/1%，滑点0。")
    print("信号严格取每月第一个交易日；买入预算按信号收盘价换股数；持有10个交易日。")
    for identity in pair:
        verify_daily(identity)
        check("真实区间净值天数", len(load_nav(identity)), len(days))
        check("真实区间不可估天数", sum(item.nav is None for item in load_nav(identity)), 0)
        check("真实区间运行状态", load_run(identity)["status"], "COMPLETED")
        summary = {key: val for key, val in stats[identity].items() if key != "nav"}
        print(f"{identity}：{summary}")
    print(f"两情景期末 NAV 差（OPEN-DAY）：{stats[pair[0]]['ending_nav'] - stats[pair[1]]['ending_nav']}")
    print("费用后净值曲线并排（元）：交易日 / OPEN / DAY")
    for opened, daily in zip(stats[pair[0]]["nav"], stats[pair[1]]["nav"]):
        print(f"{opened.trading_date} / {opened.nav} / {daily.nav}")


def main():
    print(f"示例账本：{ACCOUNTS_DB}")
    synthetic()
    real_history()
    print("验收通过：逐日恒等式、手算小样、真实区间、重跑保留和补核全部实际 = 期望。")


if __name__ == "__main__":
    main()
