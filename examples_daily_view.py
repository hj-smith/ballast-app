"""LLM-1 验收；只用示例库编造账户，连续两轮验证追加及最新读回。"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import date

from invest.modules.research.daily_view import (
    NOTICE, PORTFOLIO_SCHEMA, STOCK_SCHEMA, daily_view, unverified_numbers,
)
from invest.modules.research.store import dumps, load_daily_views
from invest.platform.runtime.paths import ACCOUNTS_DB

ACCOUNT = "预览-估值（编造）"
DAY = date(2026, 11, 16)


def main():
    print(NOTICE, flush=True)
    print(f"示例库：{ACCOUNTS_DB.name}；编造账户：{ACCOUNT}；分析日：{DAY}", flush=True)
    print("请求参数：单只max_tokens=4000，组合max_tokens=6000，thinking={type: disabled}", flush=True)
    assert ACCOUNTS_DB.name == "示例业务.sqlite"
    # 四舍五入、百分比、金额单位与建议阈值的业务核对样本。
    assert unverified_numbers({"理由": "价格12.35元，股息率4.17%，收入1.23亿，99元"},
                              {"价格": 12.345, "股息率": 0.0416667, "收入": 123000000}) == ["99"]
    assert unverified_numbers({"理由": "现价43.40 元，股息率4.65%，一年高位附近93%",
                               "change_mind": "建议阈值：每股分红1.80元、股息率3.5%",
                               "suggested_thresholds": ["每股分红1.80元", "股息率3.5%"],
                               "refs": ["market.return_20d"]},
                              {"价格": "43.4", "股息率": "0.04645", "位置": "0.9301"}) == []
    assert unverified_numbers({"today": "11月16日，当天；前一交易日11月13日"},
                              {"day": "2026-11-16", "previous": "2026-11-13"}) == []
    assert unverified_numbers({"理由": "归母净利同比降8.74%，营收降4.04%，主力资金净流入3.20亿元；货运量8.1%的同比下滑"},
                              {"净利同比": "-0.0873800620469", "营收同比": "-0.0404397013435",
                               "主力资金净流入元": "319664300", "货运同比": "-0.081"}) == []
    all_rows, previous_ids = [], set()
    for run in (1, 2):
        print(f"\n第{run}轮开始：5只单只 + 1次组合调用", flush=True)
        rows = daily_view(ACCOUNT, DAY)
        assert len(rows) == 6
        for row in rows:
            facts, output = row["fact_sheet"], row["output"]
            failed = output.get("status") == "FAILED"
            schema = PORTFOLIO_SCHEMA if row["security_id"] == "组合" else STOCK_SCHEMA
            if not failed:
                assert set(schema["required"]).issubset(output)
                assert output["confidence"] in ("高", "中", "低")
                assert isinstance(output["refs"], list) and isinstance(output["suggested_thresholds"], list)
                body = dumps({key: value for key, value in output.items() if key != "refs"})
                assert not re.search(r"\b(?:market|valuation|financials|holding|dividend|metrics)\b", body), "正文混入字段名"
            if row["security_id"] != "组合":
                if not failed:
                    assert output["verdict"] in ("加仓", "持有", "减仓", "观望")
                    assert len(output["reasons"]) <= 3 and 1 <= len(output["watch"]) <= 2
                print("\n事实表摘要：" + dumps({"证券": facts["security"], "行情": facts["market"],
                      "持仓": facts["holding"], "估值": {key: facts["valuation"].get(key) for key in
                      ("status", "value_low", "value_high", "price_date", "created_at", "pe", "pb", "dividend_yield")},
                      "公告条数": len(facts["announcements"]), "新闻条数": len(facts["news"])}), flush=True)
            print(f"{row['security_id']} 完整结论：\n" + json.dumps(output, ensure_ascii=False, indent=2), flush=True)
            print(f"实际模型={row['actual_model']}；token入={row['input_tokens']}；token出={row['output_tokens']}；"
                  f"耗时={row['elapsed_seconds']:.3f}秒；未核实数字={len(output['unverified_numbers'])}条", flush=True)
            print("建议阈值：" + dumps(output.get("suggested_thresholds", [])), flush=True)
            if failed:
                print("该只失败，已保留原文并继续下一只：" + output["error"], flush=True)
            if row["actual_model"] is None:
                assert row["input_tokens"] is None and row["output_tokens"] is None
            else:
                assert row["input_tokens"] > 0 and row["output_tokens"] > 0
        loaded = load_daily_views(ACCOUNT, DAY)
        assert loaded == json.loads(dumps(rows)), "落库读回不一致"
        current_ids = {row["id"] for row in loaded}
        assert current_ids.isdisjoint(previous_ids)
        if previous_ids:
            with sqlite3.connect(ACCOUNTS_DB) as conn:
                placeholders = ",".join("?" for _ in previous_ids)
                assert conn.execute(f"SELECT COUNT(*) FROM llm_daily_view WHERE id IN ({placeholders})",
                                    tuple(previous_ids)).fetchone()[0] == len(previous_ids)
        previous_ids = current_ids
        all_rows.extend(rows)
        failed_count = sum(row["output"].get("status") == "FAILED" for row in rows)
        print(f"第{run}轮：成功={len(rows)-failed_count}，失败={failed_count}，落库读回一致；本轮行号={sorted(current_ids)}", flush=True)
    failed_count = sum(row["output"].get("status") == "FAILED" for row in all_rows)
    print("\n全部调用合计：" + dumps({"调用次数": len(all_rows), "成功": len(all_rows)-failed_count, "失败": failed_count,
          "token入": sum(row["input_tokens"] or 0 for row in all_rows),
          "token出": sum(row["output_tokens"] or 0 for row in all_rows),
          "网关耗时秒": sum(row["elapsed_seconds"] for row in all_rows),
          "unverified_numbers条数": sum(len(row["output"]["unverified_numbers"]) for row in all_rows)}), flush=True)
    print("超时请求的用量未知，不计入已知token合计。", flush=True)
    assert failed_count == 0, "两轮执行完毕，但有调用失败；未通过完整验收"
    print("验收通过：两轮均完成；旧行保留，读回取最新；正文无字段名，refs与建议阈值单列。", flush=True)


if __name__ == "__main__":
    main()
