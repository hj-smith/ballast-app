"""LLM-1 验收；只用示例库编造账户，连续两轮验证追加及最新读回。"""
from __future__ import annotations

import json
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
    assert ACCOUNTS_DB.name == "示例业务.sqlite"
    # 四舍五入、百分比及亿单位的核对样本，建议的新阈值只标注。
    assert unverified_numbers({"理由": "价格12.35元，股息率4.17%，收入1.23亿，建议阈值99元"},
                              {"价格": 12.345, "股息率": 0.0416667, "收入": 123000000}) == ["99"]
    all_rows, previous_ids = [], set()
    for run in (1, 2):
        print(f"\n第{run}轮开始：5只单只 + 1次组合调用", flush=True)
        rows = daily_view(ACCOUNT, DAY)
        assert len(rows) == 6
        for row in rows:
            facts, output = row["fact_sheet"], row["output"]
            schema = PORTFOLIO_SCHEMA if row["security_id"] == "组合" else STOCK_SCHEMA
            assert set(schema["required"]).issubset(output)
            assert output["confidence"] in ("高", "中", "低")
            if row["security_id"] != "组合":
                assert output["verdict"] in ("加仓", "持有", "减仓", "观望")
                assert len(output["reasons"]) <= 3 and 1 <= len(output["watch"]) <= 2
                print("\n事实表摘要：" + dumps({"证券": facts["security"], "行情": facts["market"],
                      "持仓": facts["holding"], "估值": {key: facts["valuation"].get(key) for key in
                      ("status", "value_low", "value_high", "price_date", "created_at", "pe", "pb", "dividend_yield")},
                      "公告条数": len(facts["announcements"]), "新闻条数": len(facts["news"])}), flush=True)
            print(f"{row['security_id']} 完整结论：\n" + json.dumps(output, ensure_ascii=False, indent=2), flush=True)
            print(f"实际模型={row['actual_model']}；token入={row['input_tokens']}；token出={row['output_tokens']}；"
                  f"耗时={row['elapsed_seconds']:.3f}秒；未核实数字={len(output['unverified_numbers'])}条", flush=True)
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
        print(f"第{run}轮：6条结构齐全、token有数、落库读回一致；本轮行号={sorted(current_ids)}", flush=True)
    print("\n全部调用合计：" + dumps({"调用次数": len(all_rows),
          "token入": sum(row["input_tokens"] for row in all_rows),
          "token出": sum(row["output_tokens"] for row in all_rows),
          "网关耗时秒": sum(row["elapsed_seconds"] for row in all_rows),
          "unverified_numbers条数": sum(len(row["output"]["unverified_numbers"]) for row in all_rows)}), flush=True)
    print("验收通过：两轮均完成；旧行保留，读回取最新。", flush=True)


if __name__ == "__main__":
    main()
