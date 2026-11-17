"""LLM-2 验收：真实模型输出条件，内存合成次日事实，代码核查并重新生成结论。"""
from __future__ import annotations

import copy
import importlib
import json
from datetime import date
from decimal import Decimal
from unittest.mock import patch

from invest.modules.research.store import dumps, load_daily_views, load_trigger_checks
from invest.platform.runtime.paths import ACCOUNTS_DB

research = importlib.import_module("invest.modules.research.daily_view")
ACCOUNT = "预览-估值（编造）"
DAY = date(2026, 11, 16)
NEXT_DAY = date(2026, 11, 17)


def main():
    print(research.NOTICE, flush=True)
    print(f"编造账户：{ACCOUNT}；示例库：{ACCOUNTS_DB.name}", flush=True)
    print("Magpie；thinking={type: disabled}；次日事实只在内存合成，不改行情与财报源数据。", flush=True)
    print("为使触发演示可复现，首日向真实模型指定示例建议阈值；模型返回不作人工改写。", flush=True)
    original_chat = research.llm.chat

    def example_chat(messages, *args, **kwargs):
        facts = json.loads(messages[-1]["content"])
        if facts.get("security_id"):
            code = facts["security"]["code"]
            if code == "600036":
                triggers = [{"field": "dividend.dividend_yield", "op": "<", "value": 0.035,
                             "action": "减仓", "text": "建议阈值：股息率低于3.5%时考虑减仓"},
                            {"field": "financials.net_income_parent.yoy", "op": "<", "value": 0,
                             "action": "复核", "text": "建议阈值：归母净利TTM同比转负时复核"}]
            else:
                low = Decimal(str(facts["market"]["year_low"]))
                threshold = low if code == "600519" else min(low, Decimal(str(facts["market"]["close"]))) * Decimal("0.9")
                triggers = [{"field": "market.close", "op": "<", "value": float(threshold),
                             "action": "加仓", "text": f"建议阈值：收盘价低于{threshold}元时重新评估加仓机会"}]
            messages = copy.deepcopy(messages)
            messages[0]["content"] += ("\n本次为编造账户的受控示例。triggers 请严格输出以下建议条件，"
                                       "change_mind 与 suggested_thresholds 与之对应；其余研究结论自行判断："
                                       + dumps(triggers))
        return original_chat(messages, *args, **kwargs)

    with patch.object(research.llm, "chat", side_effect=example_chat):
        first = research.daily_view(ACCOUNT, DAY)
    stocks = [row for row in first if row["security_id"] != "组合"]
    assert len(stocks) == 5
    for row in first:
        assert row["output"].get("status") != "FAILED", dumps(row["output"])
        assert "triggers" in row["output"] and "trigger_response" in row["output"]
        if row["security_id"] != "组合":
            assert not row["output"]["dropped_triggers"], dumps(row["output"]["dropped_triggers"])
        elif row["output"]["dropped_triggers"]:
            print("组合中不存在的条件字段已丢弃并记录：" + dumps(row["output"]["dropped_triggers"]), flush=True)
        fields = research._fields(row["fact_sheet"])
        for trigger in row["output"]["triggers"]:
            assert set(trigger) == {"field", "op", "value", "action", "text"}
            assert trigger["field"] in fields
            assert trigger["op"] in ("<", "<=", ">", ">=")
            assert trigger["action"] in ("加仓", "减仓", "复核")
            assert isinstance(trigger["value"], (int, float))
        print(f"\n首日 {row['security_id']}，结论id={row['id']}，triggers：" + dumps(row["output"]["triggers"]), flush=True)
    assert load_daily_views(ACCOUNT, DAY) == json.loads(dumps(first))

    sheets = {row["security_id"]: copy.deepcopy(row["fact_sheet"]) for row in stocks}
    bank = next(row for row in stocks if row["fact_sheet"]["security"]["code"] == "600036")
    moutai = next(row for row in stocks if row["fact_sheet"]["security"]["code"] == "600519")
    for facts in sheets.values():
        facts["day"] = str(NEXT_DAY)
    sheets[bank["security_id"]]["dividend"]["dividend_yield"] = 0.03
    sheets[moutai["security_id"]]["market"]["close"] = str(
        Decimal(str(moutai["fact_sheet"]["market"]["year_low"])) * Decimal("0.99"))
    print("\n合成次日：招商银行股息率=3%；贵州茅台收盘价=首日一年低位×99%；其余事实值沿用首日。", flush=True)

    def synthetic_facts(account_id, security_id, day, portfolio):
        assert account_id == ACCOUNT and day == NEXT_DAY
        return copy.deepcopy(sheets[security_id])

    with patch.object(research, "_fact_sheet", side_effect=synthetic_facts):
        checks = research.check_triggers(ACCOUNT, NEXT_DAY)
        for check in checks:
            state = "触发" if check["triggered"] else "未触发" if check["triggered"] is False else "未知"
            print(f"{check['security_id']} 来源结论={check['source_view_id']} "
                  f"{check['trigger']['text']}：当时值={check['old_value']}，新值={check['new_value']} → {state}", flush=True)
        triggered = [check for check in checks if check["triggered"]]
        assert {(check["security_id"], check["trigger"]["field"]) for check in triggered} == {
            (bank["security_id"], "dividend.dividend_yield"), (moutai["security_id"], "market.close")}
        assert all(check["triggered"] is False for check in checks if check not in triggered)
        assert all(check["source_view_id"] in {row["id"] for row in stocks} for check in checks)
        print("\n带触发条件生成次日结论（全部持仓及组合，验证每日入口接入）。", flush=True)
        second = research.daily_view(ACCOUNT, NEXT_DAY)
        # 次日已经有新结论后再核查，仍必须取严格早于次日的首日结论。
        repeated = research.check_triggers(ACCOUNT, NEXT_DAY)
        assert [{key: value for key, value in row.items() if key != "id"} for row in repeated] == [
            {key: value for key, value in row.items() if key != "id"} for row in checks]
    loaded = load_daily_views(ACCOUNT, NEXT_DAY)
    assert loaded == json.loads(dumps(second))
    assert load_trigger_checks(ACCOUNT, NEXT_DAY) == repeated
    for row in second:
        assert row["output"].get("status") != "FAILED", dumps(row["output"])
        expected = [check for check in repeated if check["triggered"] and (
            row["security_id"] == "组合" or check["security_id"] == row["security_id"])]
        assert row["fact_sheet"]["triggered"] == expected
        assert row["trigger_checks"] == [check for check in repeated if (
            row["security_id"] == "组合" or check["security_id"] == row["security_id"])]
    new_bank = next(row for row in second if row["security_id"] == bank["security_id"])
    print("\n招商银行模型对触发条件的处理：" + new_bank["output"]["trigger_response"], flush=True)
    print("招商银行新结论：\n" + json.dumps(new_bank["output"], ensure_ascii=False, indent=2), flush=True)
    all_rows = first + second
    input_tokens = sum(row["input_tokens"] for row in all_rows)
    output_tokens = sum(row["output_tokens"] for row in all_rows)
    print("\n模型用量：" + dumps({"调用次数": len(all_rows), "输入token": input_tokens,
          "输出token": output_tokens, "token合计": input_tokens + output_tokens,
          "实际模型": sorted({row["actual_model"] for row in all_rows}),
          "网关耗时秒": sum(row["elapsed_seconds"] for row in all_rows)}), flush=True)
    print(f"验收通过：{len(checks)}条条件中恰好2条触发；重复核查不重复累积；"
          "同日新结论未被当作前次来源；触发结果已供模型处理且随最新结论读回。", flush=True)


if __name__ == "__main__":
    main()
