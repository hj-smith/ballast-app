"""SIM-6 验收：只读已有真实行情结果，不调用候选后评或账户回测。"""
import json
import sqlite3
from decimal import Decimal
from time import perf_counter

from invest.modules.data.index_bars import load_index_daily
from invest.modules.simulation.report_cache import build_rule_backtest, _encode, _histogram
from invest.modules.simulation.strategy import account_report
from invest.platform.runtime.paths import DATA_ROOT

# 来源：SIM-3 返修交回及 scratch/SIM-3/examples_candidates.log；比例在这里
# 按报告显示精度核对。SIM-5 仅更换基准，这五项候选/账户核心收益数字不变。
# (规则, 情景, 退出方式, 完成 R 均值%, 胜率%, 全部已入场 R%, 账户总收益%, 最大回撤%)
GOLDEN = [
    ("trend_breakout@1", "OPEN_SCENARIO", "HORIZON", -0.79, 38.4, -0.74, -14.31, 43.84),
    ("trend_breakout@1", "DAY_SCENARIO", "HORIZON", -0.76, 39.0, -0.71, -14.68, 42.48),
    ("support_pullback@1", "OPEN_SCENARIO", "HORIZON", -0.46, 41.5, -0.49, -26.41, 26.62),
    ("support_pullback@1", "DAY_SCENARIO", "HORIZON", -0.32, 41.5, -0.34, -21.27, 22.96),
    ("turtle_breakout@1", "OPEN_SCENARIO", "TURTLE_LOW10", -2.00, 25.1, -1.85, -13.56, 33.02),
    ("turtle_breakout@1", "DAY_SCENARIO", "TURTLE_LOW10", -1.96, 24.9, -1.79, -18.94, 41.16),
    ("main_wave@1", "OPEN_SCENARIO", "HORIZON", 1.53, 37.7, 1.53, -1.95, 29.32),
    ("main_wave@1", "DAY_SCENARIO", "HORIZON", 1.37, 39.3, 1.37, 2.36, 31.01),
    ("turtle_breakout@1", "OPEN_SCENARIO", "HORIZON", -1.24, 39.4, -1.39, -41.52, 44.18),
    ("turtle_breakout@1", "DAY_SCENARIO", "HORIZON", -1.19, 39.3, -1.26, -45.87, 49.01),
]


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def main():
    db_path = DATA_ROOT / "示例业务.sqlite"
    out_path = DATA_ROOT / "报告缓存" / "规则回测.json"
    started = perf_counter()
    payload = build_rule_backtest(db_path, out_path)
    elapsed = perf_counter() - started
    check("JSON 写入后读回一致", json.loads(out_path.read_text(encoding="utf-8")) == payload, True)
    print(f"区间 {payload['meta']['start_day']}—{payload['meta']['end_day']}；"
          f"生成时间 {payload['meta']['generated_at']}；基准 {payload['meta']['benchmark_name']}")
    rules = {rule["rule_id"]: rule for rule in payload["rules"]}
    check("规则数 / 候选分组数 / 账户数",
          (len(rules), sum(len(rule["candidate_research"]) for rule in rules.values()),
           sum(len(rule["account_backtest"]) for rule in rules.values())), (4, 10, 10))
    for rule_id, scenario, exit_mode, *expected in GOLDEN:
        rule = rules[rule_id]
        research = next(row for row in rule["candidate_research"]
                        if (row["scenario"], row["exit_mode"]) == (scenario, exit_mode))
        account = next(row for row in rule["account_backtest"]
                       if (row["scenario"], row["exit_mode"]) == (scenario, exit_mode))
        core = [round(research["closed_r"]["mean"] * 100, 2),
                round(research["closed_r"]["win_rate"] * 100, 1),
                round(research["all_entered_r"]["mean"] * 100, 2),
                round(account["total_return"] * 100, 2),
                round(account["max_drawdown"] * 100, 2)]
        check(f"{rule['name']} {scenario} {exit_mode} "
              "[完成R%, 胜率%, 全部已入场R%, 账户总收益%, 最大回撤%]", core, expected)
        check(f"{rule['name']} {scenario} {exit_mode} 直方图样本数",
              sum(item["count"] for item in research["closed_r_histogram"]),
              research["closed_r"]["n"])
        # 全部账户指标与原 account_report 对到 JSON 数值精度，避免仅核对显示值。
        reference = account_report(account["run_id"])
        fields = ("ending_nav", "total_return", "annualized", "max_drawdown",
                  "drawdown_interval", "volatility", "turnover", "fees", "fees_ratio",
                  "fill_count", "closed_positions", "open_positions", "win_rate",
                  "average_holding_days", "average_position_occupancy", "unvalued_days",
                  "benchmark", "benchmark_code", "benchmark_label")
        expected_metrics = json.loads(json.dumps(
            {field: reference[field] for field in fields}, default=_encode, ensure_ascii=False))
        check(f"{rule['name']} {scenario} {exit_mode} 全部账户指标与 SIM-4 一致",
              {field: account[field] for field in fields} == expected_metrics, True)
        with sqlite3.connect(db_path) as conn:
            source_curve = conn.execute("SELECT trading_date, nav FROM sim_nav "
                                        "WHERE run_id=? ORDER BY trading_date",
                                        (account["run_id"],)).fetchall()
        check(f"{rule['name']} {scenario} {exit_mode} 每日 NAV 与库一致（{len(source_curve)}日）",
              [(row["date"], row["nav"]) for row in account["nav_series"]] ==
              [(day, None if nav is None else float(Decimal(nav))) for day, nav in source_curve], True)
        index = load_index_daily("000300", reference["start_day"], reference["end_day"])
        first = Decimal(str(index.close.iloc[0]))
        index_values = {row.trading_date.isoformat(): float(Decimal(str(row.close)) / first)
                        for row in index.itertuples()}
        check(f"{rule['name']} {scenario} {exit_mode} 每日 000300 归一值一致",
              all(row["benchmark_normalized"] == index_values[row["date"]]
                  for row in account["nav_series"]), True)
    # 边界属于右侧档，尾部不丢样本。
    histogram = _histogram([{"state": "CLOSED", "r": Decimal(value)}
                            for value in ("-0.31", "-0.30", "-0.28", "0.299", "0.30", "0.80")])
    check("直方图 -30% / -28% / +30% 边界及两端合并",
          [histogram[i]["count"] for i in (0, 1, 2, 30, 31)], [1, 1, 1, 1, 2])
    print(f"JSON：{out_path}；大小 {out_path.stat().st_size:,} 字节；生成耗时 {elapsed:.3f} 秒")
    print("验收通过：四条规则、十组候选与账户、分布直方图、逐日净值和 000300 基准全部对上；未重跑回测。")


if __name__ == "__main__":
    main()
