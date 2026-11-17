"""VAL-3 验收：默认跑本地市场参数例子及 VAL-1、日线原有回归。

仅检查本卡时：examples_val3.py --market-only
指数缺口为掌门 2026-11-17 授权延后补齐；本例不会向中证发请求。
"""
from __future__ import annotations

import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from invest.modules.data.erp import ROOT as ERP_ROOT, equity_risk_premium
from invest.modules.data.index_bars import CHECK_ROOT, CONFIG, load_index_daily
from invest.modules.data.rates import ROOT as RATE_ROOT, _load, treasury_yield
from invest.modules.data.securities import resolve
from invest.modules.valuation import DEFAULT_PARAMS, beta, discount_inputs, industry_beta
from invest.platform.calendar import available_at, trading_days_between

START = date(2015, 1, 1)
BJ = timezone(timedelta(hours=8))
COUNT = 0


def check(label, actual, expected):
    global COUNT
    print(f"{label}：实际 {actual} / 期望 {expected}", flush=True)
    assert actual == expected, label
    COUNT += 1


def main():
    now = datetime.now(BJ)
    end = now.date()
    print("验收时点（北京时间）", now.isoformat(), flush=True)
    rates = _load(RATE_ROOT, START, end)
    primary = rates[(rates.source == "chinabond") & (rates.tenor == "10Y")].sort_values("trading_date")
    print("国债 10 年覆盖", primary.trading_date.min(), primary.trading_date.max(), "行数", len(primary))
    latest = treasury_yield(now)
    print("当时可见最近中债值", latest)
    check("国债返回 Decimal", isinstance(latest["value"], Decimal), True)
    check("中债全八期限", set(rates.loc[rates.source == "chinabond", "tenor"]),
          {"3M", "6M", "1Y", "3Y", "5Y", "7Y", "10Y", "30Y"})
    comparison = primary.merge(rates[(rates.source == "eastmoney") & (rates.tenor == "10Y")],
                               on="trading_date", suffixes=("_cb", "_em"))
    sample = comparison.sample(n=20, random_state=3).sort_values("trading_date")
    sample["difference_bp"] = (sample.value_cb - sample.value_em) * 10000
    print("随机 20 日中债减东财（基点，保留差异，不强行修正）")
    print(sample[["trading_date", "value_cb", "value_em", "difference_bp"]].to_string(index=False))
    check("两源随机对照样本", len(sample), 20)
    monday = date(2026, 11, 16)
    monday_value = treasury_yield(monday)
    check("周一 as_of（日期表示当日开盘）取上周五", monday_value["trading_date"], date(2026, 11, 13))
    before_open = treasury_yield(datetime(2026, 11, 16, 9, 29, tzinfo=BJ))
    check("B1 开盘前尚不可见周五数", before_open["trading_date"] < date(2026, 11, 13), True)
    check("日期级可见时间", monday_value["available_at"], available_at("SSE", date(2026, 11, 13)))

    print("\nDamodaran 各文件中国行（原值，不重复叠加 CRP）")
    erps = _load(ERP_ROOT, START, end).sort_values("data_date")
    fields = ["data_date", "rating", "default_spread", "crp", "value", "mature_market_erp",
              "available_at", "available_at_basis", "source_url"]
    print(erps[fields].to_string(index=False))
    check("2015—2026 每年均有表内中国行", set(erps.data_date.map(lambda d: d.year)), set(range(2015, 2027)))
    for row in erps.itertuples():
        error = abs(row.value - row.mature_market_erp - row.crp)
        check(f"{row.data_date} 总ERP=成熟市场ERP+CRP，绝对差 {error}", error < Decimal("1e-14"), True)
    erp = equity_risk_premium(now)
    print("今天使用", erp)
    check("ERP 返回 Decimal", isinstance(erp["value"], Decimal), True)
    check("2015 年 1 月不能提前使用 2 月才可见的归档表", equity_risk_premium(date(2015, 1, 30))["value"], None)

    print("\n八个指数覆盖（中证 403 后掌门授权保留部分缺口）")
    for code in CONFIG.indexes:
        bars = load_index_daily(code, START, end)
        print(code, "行数", len(bars), "起止",
              None if bars.empty else (bars.trading_date.min(), bars.trading_date.max()), flush=True)
    bars = load_index_daily("000300", START, end)
    check("沪深300自2015起", bars.trading_date.min().year, 2015)
    last = bars.iloc[-1]
    print("沪深300最新收盘", last.trading_date, last.close, "滚动PE", last.pe_ttm)
    checks = _load(CHECK_ROOT, START, end)
    for code in ("000300", "000905", "000852", "399006"):
        part = checks[checks.code == code]
        official = load_index_daily(code, START, end)
        joined = official.merge(part[["trading_date", "close"]], on="trading_date", suffixes=("", "_sina"))
        check(f"{code} 新浪仅二十日对照", len(joined), 20)
        diff = float((joined.close - joined.close_sina).abs().max())
        print(code, "最新新浪对照", joined.iloc[-1].close_sina, "最大收盘差（点）", diff)
        check(f"{code} 对照精度（官方两位、新浪三位）", diff <= 0.005000001, True)
    if pd.notna(last.pe_ttm):
        spread = Decimal(1) / Decimal(str(last.pe_ttm)) - latest["value"]
        print("股债利差=1/PE−10年国债", spread)

    print("\n四只已补公司行动的 104 周 β（后复权，不抬高 β）")
    for code in ("600036", "601318", "600519", "601088"):
        sid = resolve("SSE", code, end)
        result = beta(sid, now)
        check(f"{code} β状态", result.status, "SOLVED")
        returns = result.intermediates["returns"]
        coefficients, covariance = np.polyfit(returns.benchmark, returns.stock, 1, cov=True)
        error = abs(float(result.value) - coefficients[0])
        print(code, "β", result.value, "R²", result.intermediates["r_squared"],
              "n", result.intermediates["n"], "标准误", result.intermediates["standard_error"],
              "起止", result.intermediates["start"], result.intermediates["end"],
              "Blume", result.intermediates["blume"], "polyfit斜率", coefficients[0], flush=True)
        check(f"{code} polyfit 斜率误差 {error} < 1e-10", error < 1e-10, True)
        check(f"{code} OLS标准误与polyfit协方差", abs(result.intermediates["standard_error"] - np.sqrt(covariance[0, 0])) < 1e-10, True)
        check(f"{code} R²与相关系数平方", abs(result.intermediates["r_squared"] - np.corrcoef(returns.benchmark, returns.stock)[0, 1] ** 2) < 1e-10, True)
        check(f"{code} Blume", result.intermediates["blume"], Decimal("0.67") * result.value + Decimal("0.33"))
    sid = resolve("SSE", "600036", end)
    short = beta(sid, now, window=26)
    check("少于52周的状态", short.status, "MISSING_INPUT")
    check("少于52周的理由", short.reason, "可交易周数不足")
    banking = industry_beta("801780", now)
    print("银行业当前成分 β中位数", banking.value, "成分数", banking.intermediates["constituent_count"],
          "有效数", banking.intermediates["valid_count"], "快照", banking.sources, flush=True)
    ordered = sorted(m["beta"] for m in banking.intermediates["members"] if m["beta"] is not None)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    check("行业中位数手算", banking.value, median)
    for choice in ("ONE", "REGRESSION", "INDUSTRY"):
        result = discount_inputs(sid, now, choice)
        chosen_beta = result.input_refs["beta"]
        manual = latest["value"] + chosen_beta * erp["value"]
        print(choice, "CoE", result.value, "手算", manual, "三情景", result.intermediates["coe_scenarios"], flush=True)
        check(f"{choice} CoE手算", result.value, manual)
        check(f"{choice} 参数原样带出", result.assumptions["params"], DEFAULT_PARAMS)
    print("说明：今晚公司行动全市场回补前，多数股票复权因子不全；行业β只作为机器跑通证据，回补后重跑。")
    print("本卡数值与时点检查通过", COUNT, "项", flush=True)

    if "--market-only" not in sys.argv:
        for filename in ("examples_valuation.py", "examples_bars.py"):
            print("\n原有回归", filename, flush=True)
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(Path(__file__).with_name(filename))],
                                    capture_output=True, text=True, encoding="utf-8")
            print(result.stdout, flush=True)
            print(result.stderr, end="", flush=True)
            result.check_returncode()
            check(filename + " 无不符项", "[不符]" not in result.stdout, True)
            if filename == "examples_bars.py":
                check("日线三源全部成功", result.stdout.count("失败 0"), 3)
    print("VAL-3 验收完成", flush=True)


if __name__ == "__main__":
    main()
