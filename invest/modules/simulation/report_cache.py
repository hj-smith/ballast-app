"""SIM-6：读取已落库的候选研究与账户结果，生成工作台规则回测 JSON。"""
from __future__ import annotations

import json
import math
import sqlite3
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path

from invest.modules.data.index_bars import load_index_daily
from invest.platform import calendar
from . import store
from .candidates import BENCHMARK_CODE, BENCHMARK_LABEL, CALC_VERSION, compare_rule
from .strategy import _policy, _stdev

ZERO = Decimal("0")
RULE_NAMES = {
    "trend_breakout@1": "趋势突破",
    "support_pullback@1": "缩量回踩支撑",
    "turtle_breakout@1": "海龟通道突破",
    "main_wave@1": "主升浪",
    "bottom_first_limit@1": "底部首板",
    "dragon_pullback@1": "龙回头",
    "oversold_reversal@1": "超跌反转",
    "value_dip@1": "价值低吸",
}


def _encode(value):
    """JSON 金额与比例用数值；库中计算仍保留 Decimal 原精度。"""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"无法序列化：{type(value).__name__}")


def _load_outcomes(conn):
    """同一交易日、规则取最近计算的扫描批次，不混入旧批次和旧计算版本。"""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "WITH batches AS ("
        "SELECT signal_day, rule_id, scan_run_id, MAX(computed_at) AS computed_at "
        "FROM candidate_outcome WHERE calc_version=? "
        "GROUP BY signal_day, rule_id, scan_run_id), latest AS ("
        "SELECT *, ROW_NUMBER() OVER (PARTITION BY signal_day, rule_id "
        "ORDER BY computed_at DESC, scan_run_id DESC) AS rank FROM batches) "
        "SELECT o.* FROM candidate_outcome o JOIN latest b "
        "ON o.signal_day=b.signal_day AND o.rule_id=b.rule_id "
        "AND o.scan_run_id IS b.scan_run_id "
        "WHERE b.rank=1 AND o.calc_version=? "
        "ORDER BY o.rule_id, o.scenario, o.exit_mode, o.signal_day, o.security_id",
        (CALC_VERSION, CALC_VERSION)).fetchall()
    conn.row_factory = None
    return [store._decode_outcome(dict(row)) for row in rows]


def _histogram(rows):
    """左闭右开；小于 -30% 与大于等于 +30% 分别汇入两端。"""
    edges = [Decimal(value) / 100 for value in range(-30, 31, 2)]
    counts = [0] * (len(edges) + 1)
    for row in rows:
        if row["state"] == "CLOSED" and row["r"] is not None:
            counts[bisect_right(edges, row["r"])] += 1
    bounds = [None, *edges, None]
    return [{"lower": bounds[i], "upper": bounds[i + 1], "count": count}
            for i, count in enumerate(counts)]


def _select_accounts(conn, start, end):
    """同区间、规则、情景、退出方式取最新完成的 000300 账户。"""
    chosen = {}
    runs = conn.execute(
        "SELECT r.run_id, r.params_json FROM sim_run r JOIN strategy_account a "
        "ON r.run_id=a.run_id WHERE r.status='COMPLETED' "
        "AND r.start=? AND r.end=? AND json_array_length(a.rule_ids)=1 "
        "AND json_extract(r.params_json, '$.benchmark')=? "
        "ORDER BY r.created_at, r.rowid", (start.isoformat(), end.isoformat(),
                                         BENCHMARK_CODE)).fetchall()
    for run_id, raw in runs:
        account = store.load_account_by_run(conn, run_id)
        rule_id = account["rule_ids"][0]
        policy = account["policy_json"]
        exit_mode = policy["exit_mode"] or (
            "TURTLE_LOW10" if rule_id == "turtle_breakout@1" else "HORIZON")
        chosen[rule_id, account["scenario"], exit_mode] = (account, json.loads(raw))
    return chosen


def _account_report(conn, account, run_params, index):
    """照 strategy.account_report 的口径汇总，所有账户数据均读传入库。

    原接口内部固定使用 store.connect()；此处接收连接，避免更改全局库路径。
    缺估值日的 NAV 保持 null，与已有报告一样不参与回撤与波动。
    """
    run = account["run_id"]
    curve = [(date.fromisoformat(day), None if nav is None else Decimal(nav),
              None if stock is None else Decimal(stock))
             for day, nav, stock in conn.execute(
                 "SELECT trading_date, nav, stock_value FROM sim_nav "
                 "WHERE run_id=? ORDER BY trading_date", (run,))]
    positions = store.load_positions(conn, account["account_id"])
    fills = conn.execute("SELECT qty, price FROM ledger_fill WHERE account_id=? ORDER BY seq",
                         (account["account_id"],)).fetchall()
    fees = sum((Decimal(row[0]) for row in conn.execute(
        "SELECT amount FROM ledger_fee_item WHERE account_id=?",
        (account["account_id"],))), ZERO)
    opening = Decimal(account["policy_json"]["opening_cash"])
    valued = [(day, nav) for day, nav, stock in curve if nav is not None]
    ending = curve[-1][1]
    total = None if ending is None else ending / opening - 1
    days = len(curve)
    annual = (Decimal(str((1 + float(total)) ** (252 / days) - 1))
              if total is not None and days > 1 else None)
    returns = [float(current[1] / previous[1] - 1)
               for previous, current in zip(valued, valued[1:]) if previous[1]]
    volatility = (Decimal(str(_stdev(returns) * math.sqrt(252)))
                  if len(returns) > 1 else None)
    peak, peak_day, drawdown, interval = opening, None, ZERO, (None, None)
    for day, nav in valued:
        peak_day = day if peak_day is None else peak_day
        if peak and (peak - nav) / peak > drawdown:
            drawdown, interval = (peak - nav) / peak, (peak_day, day)
        if nav > peak:
            peak, peak_day = nav, day
    amounts = sum((Decimal(qty) * Decimal(price) for qty, price in fills), ZERO)
    mean_nav = sum((nav for _, nav in valued), ZERO) / len(valued) if valued else None
    turnover = amounts / mean_nav / (Decimal(days) / 252) if mean_nav and days else None
    closed = [item for item in positions if item["status"] == "CLOSED"]
    wins = sum(1 for item in closed if (item["realized_pnl"] or ZERO) > 0)
    holding = [len(calendar.trading_days_between(
        "SSE", item["entry_day"], item["exit_day"])) - 1 for item in closed]
    occupancy = [stock / nav for _, nav, stock in curve
                 if nav is not None and stock is not None]
    first_close = index.get(curve[0][0])
    nav_series = [{"date": day, "nav": nav,
                   "normalized_nav": None if nav is None else nav / opening,
                   "benchmark_normalized": (index[day] / first_close
                                            if first_close is not None and day in index
                                            else None)}
                  for day, nav, stock in curve]
    last_benchmark = nav_series[-1]["benchmark_normalized"]
    return {
        "run_id": run, "account_id": account["account_id"], "name": account["name"],
        "scenario": account["scenario"],
        "exit_mode": account["policy_json"]["exit_mode"] or (
            "TURTLE_LOW10" if account["rule_ids"] == ["turtle_breakout@1"] else "HORIZON"),
        "run_parameters": {**run_params, **_policy(account["policy_json"]).row()},
        "start_day": curve[0][0], "end_day": curve[-1][0], "trading_days": days,
        "opening_cash": opening, "ending_nav": ending, "total_return": total,
        "annualized": annual, "max_drawdown": drawdown, "drawdown_interval": interval,
        "volatility": volatility, "turnover": turnover, "fees": fees,
        "fees_ratio": fees / opening, "fill_count": len(fills),
        "closed_positions": len(closed), "open_positions": len(positions) - len(closed),
        "win_rate": Decimal(wins) / len(closed) if closed else None,
        "average_holding_days": Decimal(sum(holding)) / len(holding) if holding else None,
        "average_position_occupancy": sum(occupancy, ZERO) / len(occupancy) if occupancy else None,
        "unvalued_days": days - len(valued), "benchmark_code": BENCHMARK_CODE,
        "benchmark_label": BENCHMARK_LABEL,
        "benchmark": None if last_benchmark is None else last_benchmark - 1,
        "nav_series": nav_series,
    }


def build_rule_backtest(db_path, out_path):
    """从已有 SIM3-v2 / SIM-4 结果生成缓存并返回同一 JSON 字典，不重跑回测。

    比例为小数，金额为元，持有期为交易日；未定义统计为 null。
    candidate_research 每行是情景 × 退出方式 × 观察期；海龟两种退出单列。
    account_backtest 每行是对应情景 × 退出方式的最新完成账户。
    """
    with sqlite3.connect(db_path) as conn:
        outcomes = _load_outcomes(conn)
        start = min(row["signal_day"] for row in outcomes)
        end = max(row["signal_day"] for row in outcomes)
        index_frame = load_index_daily(BENCHMARK_CODE, start, end)
        index = {row.trading_date: Decimal(str(row.close))
                 for row in index_frame.itertuples() if not math.isnan(row.close)}
        accounts = _select_accounts(conn, start, end)
        reports = compare_rule(outcomes)
        grouped = {}
        for row in outcomes:
            key = (row["rule_id"], row["scenario"], row["exit_mode"], row["horizon"])
            grouped.setdefault(key, []).append(row)
        rules = {}
        for report in reports:
            rule_id = report.pop("rule_id")
            rule = rules.setdefault(rule_id, {
                "rule_id": rule_id, "name": RULE_NAMES[rule_id],
                "candidate_research": [], "account_backtest": []})
            report["benchmark_label"] = BENCHMARK_LABEL
            report["benchmark_code"] = BENCHMARK_CODE
            report["closed_r_histogram"] = _histogram(grouped[
                rule_id, report["scenario"], report["exit_mode"], report["horizon"]])
            rule["candidate_research"].append(report)
        for key, (account, params) in sorted(accounts.items()):
            rules[key[0]]["account_backtest"].append(_account_report(conn, account, params, index))
    payload = {
        "meta": {
            "start_day": start, "end_day": end,
            "source_db": str(Path(db_path).resolve()),
            "generated_at": datetime.now(timezone(timedelta(hours=8))),
            "calculation_version": {"candidate_research": CALC_VERSION,
                                    "account_backtest": "SIM-4"},
            "account_runs": [{"run_id": item["run_id"], "parameters": item["run_parameters"]}
                             for rule in rules.values() for item in rule["account_backtest"]],
            "benchmark_code": BENCHMARK_CODE, "benchmark_name": BENCHMARK_LABEL,
            "execution_assumptions": "执行假设：开盘 / 全日均价两种情景，滑点 0，复权因子回补前",
            "units": {"returns": "小数比例", "money": "元", "holding_days": "交易日"},
            "candidate_selection": "SIM3-v2，同交易日、规则取最近计算的扫描批次",
            "account_selection": "同区间、规则、情景、退出方式取最新完成的 000300 账户",
            "benchmark_window": "候选分别列实际持有区间与固定信号期限；账户从首日收盘归一为 1",
            "histogram_intervals": "左闭右开，每 2% 一档；小于 -30% 与大于等于 +30% 分列两端",
            "missing_values": "未定义统计与缺估值日为 null；缺估值日不参与账户回撤与波动",
        },
        "rules": list(rules.values()),
    }
    text = json.dumps(payload, default=_encode, ensure_ascii=False, indent=2, allow_nan=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text + "\n", encoding="utf-8")
    return json.loads(text)
