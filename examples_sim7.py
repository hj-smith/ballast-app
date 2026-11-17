"""SIM-7：示例库的两个账户逐日推进、总览与同参数批量回测对账。"""
from datetime import date
from decimal import Decimal
from unittest.mock import patch

from invest.modules.data.index_bars import load_index_daily
from invest.modules.simulation import paper as paper_module
from invest.modules.simulation import store
from invest.modules.simulation.candidates import TURTLE_LOW10
from invest.modules.simulation.paper import paper_accounts, paper_overview, step_all
from invest.modules.simulation.strategy import Policy, backtest, paper_create
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def main():
    print(f"账户库：{ACCOUNTS_DB}")
    start, end = date(2026, 10, 8), date(2026, 11, 16)
    days = calendar.trading_days_between("SSE", start, end)
    plans = (("示例模拟·趋势突破", "trend_breakout@1", Policy()),
             ("示例模拟·海龟通道", "turtle_breakout@1", Policy(exit_mode=TURTLE_LOW10)))
    ids = [paper_create(name, policy, [rule_id], start) for name, rule_id, policy in plans]
    accounts = [row for row in paper_accounts() if row["account_id"] in ids]
    check("本次新建两个示例账户", len(accounts), 2)
    empty = paper_overview(ids[0])
    check("未推进账户总览", (empty["ending_nav"], empty["nav_series"], empty["holdings"],
                             empty["pending_orders"]), (Decimal("1000000"), [], [], []))

    # 示例库有其他卡片的合成账户；只替换枚举范围，推进仍走真实扫描、行情和账本。
    with patch.object(paper_module, "paper_accounts", return_value=accounts):
        for day in days:
            results = step_all(day)
            assert len(results) == 2
            assert all(row.note is None for row in results), results
            if day == start:
                pending = paper_overview(ids[0])["pending_orders"]
                check("首日收盘挂着5张买单", len(pending), 5)
                check("首日买单方向、尝试次数与原因",
                      {(row["side"], row["attempt_number"], row["reason"]) for row in pending},
                      {("BUY", 1, "规则信号")})
                print(f"首日挂单：{pending}")
            if day == date(2026, 11, 6):
                pending = paper_overview(ids[0])["pending_orders"]
                sells = [row for row in pending if row["side"] == "SELL"]
                check("观察期到期挂着卖单", len(sells) > 0, True)
                check("到期卖单原因", {row["reason"] for row in sells}, {"HORIZON"})
                print(f"到期卖单：{sells}")
        check("真实区间逐日推进天数", len(days), 28)
        with store.connect() as conn:
            before = [len(store.load_steps(conn, identity)) for identity in ids]
        results = step_all(end)
        check("同日重跑复用结果", [row.note for row in results], ["ALREADY_COMPLETED"] * 2)
        with store.connect() as conn:
            check("同日重跑不重复写步", [len(store.load_steps(conn, identity)) for identity in ids],
                  before)
        # 真实业务库没有这个未来日的扫描；不触碰行情、委托或账户推进日期。
        results = step_all(date(2099, 1, 5))
        check("当天无扫描的返回说明", [row.note for row in results], ["当天无扫描"] * 2)
        check("当天无扫描不建委托", [row.orders_created for row in results], [0, 0])
        with store.connect() as conn:
            check("当天无扫描不写已完成步",
                  [store.get_step(conn, identity, date(2099, 1, 5)) for identity in ids], [None, None])
            check("当天无扫描不推进账户",
                  [store.load_account(conn, identity)["current_day"] for identity in ids], [end, end])

    index = load_index_daily("000300", start, end)
    closes = {row.trading_date: Decimal(str(row.close)) for row in index.itertuples()}
    for identity, (name, rule_id, policy) in zip(ids, plans):
        overview = paper_overview(identity)
        batch_run = backtest(f"SIM-7 批量对照·{name}", policy, [rule_id], start, end)
        batch = store.load_nav(batch_run)
        curve = overview["nav_series"]
        print(f"\n{name} ｜ {start}—{end} ｜ 期末净值 {overview['ending_nav']:.2f}")
        check("逐日净值序列逐位等于批量", [(row["trading_date"], row["nav"]) for row in curve],
              [(row.trading_date, row.nav) for row in batch])
        check("期末费用后净值等于批量", overview["ending_nav"], batch[-1].nav)
        check("基准全序列按首日收盘归一",
              [row["benchmark_nav"] for row in curve],
              [closes[day] / closes[start] for day in days])
        check("累计收益", overview["total_return"], batch[-1].nav / policy.opening_cash - 1)
        check("基准累计收益", overview["benchmark_return"], closes[end] / closes[start] - 1)
        check("超额累计收益", overview["excess_return"],
              overview["total_return"] - overview["benchmark_return"])
        with store.connect() as conn:
            check("持仓数量取账本数量", sorted((row["security_id"], row["qty"])
                                                   for row in overview["holdings"]),
                  list(conn.execute("SELECT security_id, SUM(qty_remaining) FROM ledger_position_lot "
                                    "WHERE account_id=? AND qty_remaining>0 "
                                    "GROUP BY security_id ORDER BY security_id", (identity,))))
            # 独立求剩余批次的含费总成本，和总览每股成本 × 数量核对。
            lot_cost = sum((Decimal(cost) for cost, in conn.execute(
                "SELECT cost_basis FROM ledger_position_lot WHERE account_id=? AND qty_remaining>0",
                (identity,))), Decimal("0"))
            shown_cost = sum((row["cost"] * row["qty"] for row in overview["holdings"]), Decimal("0"))
            check("持仓含费成本等于账本剩余批次成本（到分）", shown_cost.quantize(Decimal("0.01")),
                  lot_cost.quantize(Decimal("0.01")))
            check("当前市值等于末日净值分项",
                  sum((row["current_price"] * row["qty"] for row in overview["holdings"]), Decimal("0")),
                  store.load_steps(conn, identity)[-1]["stock_value"])
            check("浮盈等于市值减账本成本（到分）",
                  sum((row["unrealized_pnl"] for row in overview["holdings"]), Decimal("0"))
                  .quantize(Decimal("0.01")),
                  (store.load_steps(conn, identity)[-1]["stock_value"] - lot_cost)
                  .quantize(Decimal("0.01")))
            check("最近成交取最后20笔的倒序",
                  [row["fill_id"] for row in overview["recent_fills"]],
                  [row[0] for row in conn.execute(
                      "SELECT fill_id FROM ledger_fill WHERE account_id=? ORDER BY seq DESC LIMIT 20",
                      (identity,))])
            check("挂单为全部活跃委托", {row["order_id"] for row in overview["pending_orders"]},
                  {row["order_id"] for row in store.load_strategy_orders(conn, identity)
                   if row["status"] == "LIVE"})
            check("跳过仅显示空位与资金原因", {row["reason"] for row in overview["skips"]}
                  <= {"NO_SLOT", "NO_CASH"}, True)
        for row in overview["holdings"]:
            print(f"持仓：证券 {row['security_id']} ｜ 数量 {row['qty']} ｜ 成本 {row['cost']} ｜ "
                  f"现价 {row['current_price']} ｜ 浮盈 {row['unrealized_pnl']} ｜ "
                  f"买入日 {row['entry_day']} ｜ 来源 {row['rule_ids']} ｜ "
                  f"预计退出日 {row['exit_due_day']} ｜ 退出方式 {row['exit_mode']}")
        print(f"期末挂单：{len(overview['pending_orders'])} 张")
        for row in overview["pending_orders"]:
            print(f"挂单：{row['side']} {row['security_id']} {row['qty']} 股 ｜ "
                  f"第 {row['attempt_number']} 次尝试 ｜ 原因 {row['reason']}")
        print(f"最近成交：{overview['recent_fills']}")
        print(f"资金/空位跳过 {len(overview['skips'])} 条 ｜ "
              f"累计收益 {overview['total_return']:.6%} ｜ "
              f"000300 {overview['benchmark_return']:.6%} ｜ "
              f"超额 {overview['excess_return']:.6%}")
    print("\n验收通过：两个示例账户逐日 = 批量，总览与账本对上，无扫描不建委托，同日重跑不重复。")


if __name__ == "__main__":
    main()
