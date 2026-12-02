"""用真实历史行情和示例仓位验收回测、分期计划及 CSV。"""
from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime, timezone, timedelta
from time import perf_counter

from invest.modules.data.securities import resolve
from invest.modules.portfolio.holdings_backtest import run_holdings_backtest
from invest.modules.portfolio.staged_rebalance import build_staged_rebalance_plan, export_staged_csv


def _sample_holdings() -> list[dict]:
    today = datetime.now(timezone(timedelta(hours=8))).date()
    records = [
        ("600036", "招商银行", "STOCK", "SSE", 120_000, "STOCK", None),
        ("510300", "沪深300ETF", "ETF", "SSE", 150_000, "STOCK", None),
        ("000216", "华安黄金ETF联接A", "OTC_FUND", "OTC", 25_000, "GOLD", None),
        ("001512", "易方达中债3-5年国债联接A", "OTC_FUND", "OTC", 50_000, "BOND", None),
        ("AU9999", "积存金", "GOLD_ACCUM", "SGE", 35_000, "GOLD", 50),
    ]
    return [{
        "security_id": resolve(exchange, code, today) if exchange == "SSE" else f"{exchange}:{code}",
        "code": code, "name": name, "instrument_type": kind, "exchange": exchange,
        "market_value": value, "sleeve": sleeve, "qty": qty,
    } for code, name, kind, exchange, value, sleeve, qty in records]


def _verify_plan(plan: dict) -> None:
    targets = {key: row["target_weight"] for key, row in plan["sleeve_summary"].items()}
    initial = {key: row["current_weight"] for key, row in plan["sleeve_summary"].items()}

    def distance(weights):
        return sum(abs(weights[key] - targets[key]) for key in targets)

    balances = [distance(initial)]
    csv_text = export_staged_csv(plan)
    assert csv_text.encode("utf-8").startswith(b"\xef\xbb\xbf")
    csv_rows = list(csv.DictReader(io.StringIO(csv_text.removeprefix("\ufeff"))))
    assert {row["stage"] for row in csv_rows} == {"1", "2", "3"}
    assert len(csv_rows) == sum(max(1, len(s["sells"]) + len(s["buys"])) for s in plan["stages"])
    print(f"分期方案 incremental_only={plan['incremental_only']}｜期初大类总偏差={balances[0]:.2%}")
    gold_codes = {"000216", "AU9999"}
    for stage in plan["stages"]:
        assert len(plan["stages"]) == 3
        assert stage["turnover"] <= 0.25
        assert stage["cash_end"] >= 0
        residual = stage["cash_start"] + stage["cash_added"] + stage["sell_proceeds"] - stage["buy_spend"]
        assert math.isclose(stage["cash_end"], residual, abs_tol=1e-8)
        assert math.isclose(sum(stage["end_sleeve_weights"].values()), 1.0)
        assert all(order["code"] not in gold_codes for order in stage["sells"])
        assert all(order["code"] != "518880" for order in stage["buys"])
        assert all(order["quantity"] % 100 == 0 for order in stage["sells"] + stage["buys"]
                   if order["instrument_type"] == "ETF" or
                   (order["instrument_type"] == "STOCK" and not order["code"].startswith(("688", "689"))))
        if plan["incremental_only"]:
            assert not stage["sells"]
        balances.append(distance(stage["end_sleeve_weights"]))
        print(f"  第{stage['stage']}期｜卖{len(stage['sells'])}笔 买{len(stage['buys'])}笔"
              f"｜现金 {stage['cash_start']:,.2f} + {stage['cash_added']:,.2f}"
              f" + {stage['sell_proceeds']:,.2f} - {stage['buy_spend']:,.2f} = {stage['cash_end']:,.2f}"
              f"｜费用 {stage['est_fee']:,.2f}｜换手 {stage['turnover']:.2%}｜大类总偏差 {balances[-1]:.2%}")
    assert all(after < before for before, after in zip(balances, balances[1:]))
    assert gold_codes.isdisjoint(plan["unpriced"])
    print(f"  黄金联接、积存金均保留｜现金守恒｜CSV {len(csv_rows)}行（含阶段字段，UTF-8 BOM）")


def main() -> None:
    holdings = _sample_holdings()
    cash, dca = 45_000.0, 30_000.0
    start = perf_counter()
    result = run_holdings_backtest(holdings, cash_amount=cash, monthly_dca=1000.0)
    elapsed = perf_counter() - start
    dates = result["dates"]
    assert all(result[key][0] == 1 for key in ("user_nav", "target_nav", "bench_nav"))
    assert len(dates) > 1000
    by_code = {row["code"]: row for row in result["coverage"]}
    for code in ("000216", "001512"):
        row = by_code[code]
        expected = sum(row["start_date"] <= day <= row["end_date"] for day in dates)
        assert row["valid_days"] == expected
    assert all(row["valid_days"] > 0 for row in by_code.values())
    print(f"5年历史回测｜{dates[0]} 至 {dates[-1]}｜{len(dates)}个交易日｜{elapsed:.3f}s")
    for row in by_code.values():
        print(f"  {row['code']} {row['start_date']} 至 {row['end_date']}｜{row['source']}"
              f"{'｜代理 ' + row['proxy'] if row['proxy'] else ''}")
    for label, key in (("现有持仓", "user"), ("目标方案", "target"), ("沪深300", "bench")):
        row = result["metrics"][key]
        assert all(math.isfinite(row[field]) for field in
                   ("cagr", "total_return", "max_dd", "volatility", "sharpe", "calmar", "corr_to_target", "excess_vs_target"))
        print(f"  {label} CAGR={row['cagr']:.2%} 累计={row['total_return']:.2%} 回撤={row['max_dd']:.2%}"
              f" 波动={row['volatility']:.2%} 夏普={row['sharpe']:.3f} 卡玛={row['calmar']:.3f}"
              f" 正收益年份={row['win_years']} 相关={row['corr_to_target']:.3f} 年化超额={row['excess_vs_target']:+.2%}")
    mc = result["monte_carlo"]
    assert mc["years"] == 10 and mc["paths"] == 1000 and mc["seed"] == 42
    print(f"10年蒙特卡洛｜1000路径｜每月投入 1,000 元｜{mc['elapsed_ms']:.1f}ms")
    for key in ("user", "target", "bench"):
        values = [series[-1] for series in mc[key]["amount"].values()]
        assert values == sorted(values) and values[0] > 0
        assert len(mc[key]["nav"]["p50"]) == 121
        print(f"  {key} 期末金额 P10/P25/P50/P75/P90 = " + " / ".join(f"{v:,.0f}" for v in values))
    json.dumps(result, allow_nan=False)
    assert elapsed < 1.5 and mc["elapsed_ms"] < 50

    for incremental in (False, True):
        plan = build_staged_rebalance_plan(holdings, cash, monthly_cash=dca, incremental_only=incremental)
        _verify_plan(plan)
        json.dumps(plan, allow_nan=False)
    print("验收通过")


if __name__ == "__main__":
    main()

