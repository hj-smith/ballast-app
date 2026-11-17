"""模拟交易账户、工作台总览与每日统一推进；选库沿用 runtime.paths。"""
from datetime import date
from decimal import Decimal
import json
import sqlite3

from invest.platform.runtime.paths import BUSINESS_DB
from . import store
from .candidates import Market
from .strategy import ACCOUNT_STATUS_RUNNING, LIVE, StepResult, paper_step


def paper_accounts() -> list[dict]:
    """全部规则模拟账户，含 name / rule_ids / start_day / current_day。

    常规入口读取正式库；examples_ 入口按项目约定读取示例库。
    policy_json、run_id、status 同时返回，供每日作业与工作台使用。
    """
    with store.connect() as conn:
        store.init_schema(conn)
        return store.load_accounts(conn)


def paper_overview(account_id: str) -> dict:
    """返回净值、持仓、挂单、最近 20 笔成交、资金跳过及累计收益。

    nav 为费用后资产金额（元），unit_nav 为 nav / 初始资金；benchmark_nav
    为同日起点归一到 1 的基准。金额用 Decimal、日期用 date，缺行情保持 None。
    持仓 cost 为含买入费用的每股成本，unrealized_pnl 为剩余数量的浮盈（元）。
    """
    with store.connect() as conn:
        account = store.load_account(conn, account_id)
        positions = [row for row in store.load_positions(conn, account_id) if row["qty"] > 0]
        orders = store.load_strategy_orders(conn, account_id)
        details = {row["order_id"]: row["detail"]
                   for row in store.load_order_details(conn, account["run_id"])}
        skips = [row for row in store.load_skips(conn, account_id)
                 if row["reason"] in ("NO_SLOT", "NO_CASH")]
        fills = [{"fill_id": identity, "order_id": order, "security_id": security,
                  "side": side, "qty": qty, "price": Decimal(price),
                  "trading_date": date.fromisoformat(day), "executed_at": executed}
                 for identity, order, security, side, qty, price, day, executed
                 in conn.execute(
                     "SELECT fill_id, order_id, security_id, side, qty, price, trading_date, "
                     "executed_at FROM ledger_fill WHERE account_id=? ORDER BY seq DESC LIMIT 20",
                     (account_id,))]
        blocked = dict(conn.execute(
            "SELECT o.security_id, a.reason FROM sim_attempt a JOIN sim_order o "
            "ON o.order_id=a.order_id WHERE a.run_id=? AND a.reason NOT IN ('FILLED', 'EXPIRED') "
            "ORDER BY a.seq", (account["run_id"],)))
    curve = store.load_nav(account["run_id"])
    opening = Decimal(account["policy_json"]["opening_cash"])
    last_day = account["current_day"]
    benchmark_code = account["policy_json"]["benchmark"]
    market = Market.load([row["security_id"] for row in positions], account["start_day"],
                         last_day or account["start_day"], benchmark_code=benchmark_code)
    first_close = market.benchmark.get(account["start_day"])
    nav_series = []
    for row in curve:
        close = market.benchmark.get(row.trading_date)
        nav_series.append({
            "trading_date": row.trading_date, "nav": row.nav,
            "unit_nav": None if row.nav is None else row.nav / opening,
            "benchmark_nav": None if first_close is None or close is None
                             else close / first_close,
        })
    holdings = []
    for row in positions:
        bar = market.bars.get(row["security_id"], {}).get(last_day)
        price = None if bar is None else bar.close
        remaining_cost = (row["entry_price"] * row["qty"]
                          + row["entry_fees"] * row["qty"] / row["entry_qty"])
        cost = remaining_cost / row["qty"]
        holdings.append({
            "position_id": row["position_id"], "security_id": row["security_id"],
            "qty": row["qty"], "cost": cost, "current_price": price,
            "unrealized_pnl": None if price is None else price * row["qty"] - remaining_cost,
            "entry_day": row["entry_day"], "rule_ids": row["rule_ids"],
            "exit_mode": row["exit_mode"], "exit_due_day": row["exit_due_day"],
        })
    pending = []
    for row in orders:
        if row["status"] != LIVE:
            continue
        detail = details[row["order_id"]]
        reason = ("规则信号" if row["kind"] == "ENTRY" else row["exit_mode"])
        pending.append({
            **row, "side": detail["side"], "qty": detail["qty"],
            "attempt_number": row["attempt"] + 1,
            "reason": (blocked.get(row["security_id"], reason)
                       if row["attempt"] else reason),
            "eligible_from": detail["eligible_from"],
        })
    ending = curve[-1].nav if curve else opening
    total_return = None if ending is None else ending / opening - 1
    benchmark_nav = nav_series[-1]["benchmark_nav"] if nav_series else None
    benchmark_return = None if benchmark_nav is None else benchmark_nav - 1
    return {
        "account": account, "nav_series": nav_series, "holdings": holdings,
        "pending_orders": pending, "recent_fills": fills, "skips": skips,
        "ending_nav": ending, "total_return": total_return,
        "benchmark_code": benchmark_code, "benchmark_label": market.benchmark_label,
        "benchmark_return": benchmark_return,
        "excess_return": None if total_return is None or benchmark_return is None
                         else total_return - benchmark_return,
    }


def step_all(day: date) -> list[StepResult]:
    """推进所有运行中且已到起始日的账户，逐账户返回结果。

    RANGE 扫描存在但零命中仍正常推进。没有包含账户规则的当日扫描时，返回
    note='当天无扫描'，不推进、不建委托、不写已完成步，供每日作业记录并补扫重跑。
    """
    with sqlite3.connect(BUSINESS_DB) as conn:
        scanned = [set(json.loads(row[0])) for row in conn.execute(
            "SELECT rule_ids FROM scan_run WHERE mode='RANGE' AND trading_date=?",
            (day.isoformat(),))]
    results = []
    for account in paper_accounts():
        if account["status"] != ACCOUNT_STATUS_RUNNING or day < account["start_day"]:
            continue
        if not any(set(account["rule_ids"]) <= rules for rules in scanned):
            results.append(StepResult(account["account_id"], day, None, 0, 0, 0,
                                      note="当天无扫描"))
        else:
            results.append(paper_step(account["account_id"], day))
    return results
