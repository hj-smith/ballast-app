"""DATA-1 真数据验收：全量回补、50 只对账、幂等补缺及既有回归。"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date

import pandas as pd

from invest.modules.data import (DAILY_ROOT, backfill_history, history_sample,
                                 history_universe, latest_history_day, load_daily,
                                 reconcile_history, resolve)
from invest.modules.data.history_backfill import (START, _cached_raw, _unified,
                                                 delisted_history_summary)
from invest.platform.runtime.paths import SYSTEM_ROOT

SCRATCH = SYSTEM_ROOT / "scratch" / "DATA-1"


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected} [{'对上' if actual == expected else '不符'}]", flush=True)
    return actual == expected


def read_std():
    return pd.concat([pd.read_parquet(path) for path in sorted(DAILY_ROOT.glob("year=*/part-000.parquet"))],
                     ignore_index=True).sort_values(["security_id", "trading_date"]).reset_index(drop=True)


def save(name, result):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    (SCRATCH / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main():
    end = latest_history_day()
    before = read_std()
    basket = [("SSE", "600036"), ("SZSE", "300054"), ("SSE", "513650"),
              ("SSE", "600019"), ("SZSE", "002643"), ("SSE", "600941")]
    basket_ids = [resolve(exchange, code, end) for exchange, code in basket]
    original_sina = before[(before.security_id.isin(basket_ids)) & (before.source == "sina")]
    result = backfill_history(START, end, only_missing=True)
    save("backfill.json", result)
    print("1) 全量覆盖与来源", json.dumps({key: value for key, value in result.items()
                                              if key != "by_security"}, ensure_ascii=False, default=str), flush=True)
    after = read_std()
    checks = []
    checks.append(check("写入行数与 std 增量", len(after) - len(before), result["rows_written"]))
    checks.append(check("业务键无重复", int(after.duplicated(["security_id", "trading_date"]).sum()), 0))
    print("按年实际分布", after.groupby(after.trading_date.map(lambda day: day.year)).size().to_dict(), flush=True)
    original_keys = pd.MultiIndex.from_frame(before[["security_id", "trading_date"]])
    retained = after[pd.MultiIndex.from_frame(after[["security_id", "trading_date"]]).isin(original_keys)]
    pd.testing.assert_frame_equal(retained.reset_index(drop=True), before, check_dtype=False)
    checks.append(check("全部已有行值与 source 原样保留", len(retained), len(before)))
    retained_sina = retained[(retained.security_id.isin(basket_ids)) & (retained.source == "sina")]
    checks.append(check("测试篮子新浪原有行数与 source 保留", len(retained_sina), len(original_sina)))

    securities = history_universe(START, end)
    sample = history_sample(securities, 50)
    sample_result = reconcile_history(sample, START, end)
    save("reconcile.json", sample_result)
    pd.DataFrame(sample_result["mismatch"]).to_csv(SCRATCH / "reconcile_mismatch.csv", index=False, encoding="utf-8-sig")
    print("4) 50 只抽样三源对账", json.dumps({key: value for key, value in sample_result.items()
                                                  if key != "mismatch"}, ensure_ascii=False, default=str), flush=True)
    checks.append(check("实际抽样证券数", sample_result["samples"], 50))
    # 一致率和每条不一致均如实交回；缺源不伪造为一致。
    print("不一致明细（security_id / 日期 / 字段 / 新浪 / 腾讯 / 通达信）", flush=True)
    for row in sample_result["mismatch"]:
        print(row, flush=True)

    sid = resolve("SSE", "600036", end)
    security = next(row for row in securities.itertuples() if row.security_id == sid)
    tdx_frame = _unified(pd.read_parquet(_cached_raw(START, end)[sid]), security, START, end)
    target = date(2024, 7, 10)
    raw_row = tdx_frame[tdx_frame.trading_date == target].iloc[0]
    std_row = load_daily(sid, target, target).iloc[0]
    checks.append(check("2) 600036 除息日通达信原价 OHLC 与新浪主值",
                        [round(float(raw_row[field]), 6) for field in ("open", "high", "low", "close")],
                        [round(float(std_row[field]), 6) for field in ("open", "high", "low", "close")]))
    checks.append(check("除息日原有新浪 source", std_row.source, "sina"))

    terminal = delisted_history_summary(securities, START, end)
    save("delisted_last_bars.json", terminal)
    print("3) 期间退市股票末根与新浪逐只核对", terminal["rows"], flush=True)
    print("退市交易日间隔：分布", terminal["distribution"], "最大", terminal["maximum"], "中位数", terminal["median"],
          "超过 20 个交易日", terminal["over_20"], flush=True)
    checks.append(check("有历史的退市股末根 = 新浪末根且不晚于退市日", terminal["mismatch"], []))
    checks.append(check("至少一只退市股票有可核对日线",
                        terminal["stocks"] > len(terminal["missing"]), True))
    print("仍缺证券（代码、退市日）", result["empty"], flush=True)

    again = backfill_history(START, end, only_missing=True)
    save("only_missing.json", again)
    checks.append(check("5) 第二次 --only-missing 新增行数", again["rows_written"], 0))
    for script in ("examples_bars.py", "examples_checkup.py"):
        print(f"6) 回归 {script}", flush=True)
        regression = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SYSTEM_ROOT / script)],
                                    cwd=SYSTEM_ROOT, capture_output=True, text=True, encoding="utf-8")
        print(regression.stdout, flush=True)
        print(regression.stderr, flush=True)
        regression.check_returncode()
        checks.append(check(f"{script} 无实际 / 期望不符", "[不符]" in regression.stdout, False))
    save("acceptance.json", {"checks": checks, "passed": all(checks),
                             "missing": result["empty"], "sina_errors": result["sina_errors"]})
    assert all(checks), "有实际 / 期望不符，见 scratch/DATA-1 与上述原文，不提交"
    print("验收通过：DATA-1 所有例子与回归已完成；来源缺口及对账差异见逐项输出。", flush=True)


if __name__ == "__main__":
    main()
