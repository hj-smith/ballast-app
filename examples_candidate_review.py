"""LLM-3 真实验收：四条量价规则各取前5只，逐只一次，读回一致。"""
from collections import Counter
from datetime import date
import sqlite3
import time

from invest.modules.research.candidate_review import review_candidates, load_candidate_reviews
from invest.modules.research.store import dumps
from invest.platform.runtime.paths import BUSINESS_DB

DAY = date(2026, 11, 16)
RULES = ("trend_breakout@1", "support_pullback@1", "turtle_breakout@1", "main_wave@1")


def main():
    start = time.perf_counter()
    print("日期：2026-11-16；四条量价规则各取前5只；thinking disabled；单只max_tokens=4000", flush=True)
    rows = review_candidates(DAY, rules=RULES, top_n=5)
    loaded = {row["candidate_id"]: row for row in load_candidate_reviews(DAY)}
    counts = Counter()
    for row in rows:
        facts, output = row["fact_sheet"], row["output"]
        counts[output.get("rating", "失败")] += 1
        print(f"\n规则：{row['rule_id']}；证券：{row['security_id']}；扫描：{row['scan_run_id']}")
        print("完整事实表：" + dumps(facts))
        print("完整评级：" + dumps(output))
        if output.get("status") != "FAILED":
            print(f"评级：{output['rating']}；理由：{'；'.join(output['reasons'])}；"
                  f"风险：{output['risk']}；观察期：{output['holding_days']}交易日；止损：{output['stop']}")
            assert output["rating"] in ("值得买", "观望", "剔除")
            assert len(output["reasons"]) <= 3
            assert all(key in output for key in ("confidence", "risk", "holding_days", "stop", "refs", "unverified_numbers"))
            assert facts["rule_prior"]["status"] == "OK"
        saved = loaded[row["candidate_id"]]
        assert json_equal(saved["output"], output)
        assert json_equal(saved["fact_sheet"], facts)
        assert all(saved[key] == row[key] for key in (
            "id", "scan_run_id", "security_id", "rule_id", "model", "actual_model", "input_tokens", "output_tokens"))
        print("落库读回一致；实际模型：" + str(row["actual_model"]), flush=True)
    with sqlite3.connect(BUSINESS_DB) as conn:
        for rule_id in RULES:
            group = [row for row in rows if row["rule_id"] == rule_id]
            # 独立从扫描库重算最新批次与成交额排序，避免旧扫描零命中时被回退。
            import json
            runs = conn.execute("SELECT run_id,rule_ids FROM scan_run WHERE trading_date=? "
                                "ORDER BY started_at DESC,finished_at DESC,run_id DESC", (str(DAY),)).fetchall()
            run_id = next(run[0] for run in runs if rule_id in json.loads(run[1]))
            candidates = conn.execute("SELECT candidate_id,security_id,feature_snapshot FROM scan_candidate "
                                      "WHERE run_id=? AND rule_id=?", (run_id, rule_id)).fetchall()
            ranked = sorted(candidates, key=lambda item: (
                json.loads(item[2])["features"]["amount_ma20"]["value"] is None,
                -(json.loads(item[2])["features"]["amount_ma20"]["value"] or 0), item[1]))[:5]
            assert [row["candidate_id"] for row in group] == [item[0] for item in ranked]
            print(f"{rule_id}：最新扫描={run_id}；候选={len(candidates)}；评级={len(group)}；成交额排序一致")
    summary = {"调用候选数": len(rows), "评级汇总": dict(counts),
               "token入": sum(row["input_tokens"] or 0 for row in rows),
               "token出": sum(row["output_tokens"] or 0 for row in rows),
               "用量未知条数": sum(row["input_tokens"] is None for row in rows),
               "逐只耗时合计秒": sum(row["elapsed_seconds"] for row in rows),
               "总耗时秒": time.perf_counter() - start}
    print("汇总：" + dumps(summary), flush=True)
    assert counts["失败"] == 0, "失败原文已落库，上述输出可查"
    print("验收通过：最新扫描、每规则前5、逐只评级、正式业务库落库和读回一致。", flush=True)


def json_equal(left, right):
    import json
    return json.loads(dumps(left)) == json.loads(dumps(right))


if __name__ == "__main__":
    main()
