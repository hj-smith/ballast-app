"""RUN-1 验收：今天（2026-11-17）采集完成后真跑一次每日研究作业，读回 runlog，
扫描当天命中条数与工作台“今日候选”页核对（读同一张 scan_candidate 表），再跑一次确认已成功的步骤被跳过。

跑法：`.venv\\Scripts\\python.exe -X utf8 -B examples_run1.py`
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))
DAY = date(2026, 11, 17)
SCRIPT = SYSTEM_ROOT / "run_daily_research.py"
RUNLOG = DATA_ROOT / "runlog" / f"research_{DAY.isoformat()}.json"
# 新披露财报的三表走新浪：18:00 起夜间回补在用新浪，这一步今天跳过，明天白天重跑。
SKIP = ("disclosures",)


def run_script(*args):
    began = datetime.now(BJ)
    print(f"\n=== 北京时间 {began:%Y-%m-%d %H:%M:%S} 跑 run_daily_research.py {' '.join(args)} ===",
          flush=True)
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(SCRIPT), "--day", DAY.isoformat(), *args],
        cwd=SYSTEM_ROOT, capture_output=True, text=True, encoding="utf-8")
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    print(f"退出码 {result.returncode}；用时 {(datetime.now(BJ) - began).total_seconds():.0f} 秒",
          flush=True)
    return result


def board_counts():
    """工作台“今日候选”页的口径：每条规则取当天最近一次成功扫描，读 scan_candidate。"""
    conn = sqlite3.connect(BUSINESS_DB)
    chosen = {}
    for run_id, rule_ids in conn.execute(
            "SELECT run_id, rule_ids FROM scan_run WHERE trading_date=? AND status='成功' "
            "ORDER BY finished_at DESC", (str(DAY),)):
        for rule in json.loads(rule_ids):
            chosen.setdefault(rule, run_id)
    counts = {rule: conn.execute(
        "SELECT COUNT(*) FROM scan_candidate WHERE run_id=? AND rule_id=?",
        (run_id, rule)).fetchone()[0] for rule, run_id in chosen.items()}
    conn.close()
    return chosen, counts


def main():
    print(f"交易日 {DAY}；runlog {RUNLOG}；--skip {SKIP}（新浪 18:00 起归夜间回补）", flush=True)
    first = run_script("--skip", *SKIP)
    assert first.returncode == 0, "第一次运行有步骤失败，错误原文见上面输出"
    record = json.loads(RUNLOG.read_text(encoding="utf-8"))
    print("\n=== runlog 内容 ===")
    print(json.dumps(record, ensure_ascii=False, indent=2, default=str))

    scan_step = next(step for step in record["steps"] if step["step"] == "scan")
    chosen, counts = board_counts()
    print("\n=== 扫描当天命中条数 vs 工作台今日候选（同一条 scan_candidate 表）===")
    for rule, mine in scan_step["detail"]["每规则命中"].items():
        print(f"{rule}：runlog {mine} 条 / 工作台 {counts.get(rule, 0)} 条")
        assert mine == counts.get(rule, 0), f"{rule} 命中条数与工作台不一致"
    print(f"扫描 run：{scan_step['detail']['run_id']}；"
          f"工作台选中的 run：{sorted(set(chosen.values()))}")

    second = run_script("--skip", *SKIP)
    assert second.returncode == 0, "重跑有步骤失败，错误原文见上面输出"
    again = json.loads(RUNLOG.read_text(encoding="utf-8"))
    kept = [step["名称"] for step in record["steps"] if step["status"] == "成功"]
    for step in record["steps"]:
        if step["status"] != "成功":
            continue
        match = next(one for one in again["steps"] if one["step"] == step["step"])
        assert match["status"] == "成功", f"{step['名称']} 重跑时没有沿用成功记录"
        assert (match["started_at"], match["detail"]) == (step["started_at"], step["detail"]), \
            f"{step['名称']} 重跑时重做了"
    print(f"\n=== 重跑 ===\n第二次跳过并沿用原记录：{kept}")
    print("验收通过：已成功的步骤全部跳过且未重做")


if __name__ == "__main__":
    main()
