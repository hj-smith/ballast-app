from __future__ import annotations

from datetime import date
import unittest

from invest.modules.portfolio.dividends import dividend_view
from invest.modules.research import multi_agent


class DividendsAndDebateRegressionTests(unittest.TestCase):
    def test_etf_without_cash_dividend_does_not_null_portfolio_yield(self) -> None:
        dv = dividend_view("同花顺", date.today())
        self.assertEqual(dv["totals"]["missing_ttm_codes"], [])
        self.assertIsNotNone(dv["totals"]["dividend_yield"])
        self.assertGreater(float(dv["totals"]["dividend_yield"]), 0.0)

    def test_normalize_debate_output_handles_cli_alias_keys(self) -> None:
        raw_clash = {
            "rating": "中性观望",
            "summary": {"text": "估值高位但高股息托底", "refs": ["as_of"]},
            "key_evidence": [{"text": "股息率10.29%", "refs": ["dividend_yield.value"]}],
            "red_blue_clash": [
                {
                    "topic": "高股息与盈利覆盖",
                    "red": "红方：现金流充沛",
                    "blue": "蓝方：派息率偏高",
                    "refs": ["dividend_yield.value"],
                }
            ],
            "strongest_counter": {"text": "谨防杀估值", "refs": ["valuation.pe.value"]},
            "blind_spots": [{"text": "缺少同行对照", "refs": []}],
            "change_conditions": [{"text": "缩量站上MA20", "refs": []}],
        }
        norm = multi_agent._normalize_debate_output(raw_clash)
        self.assertEqual(norm["verdict"], "观望")
        self.assertEqual(norm["reasons"][0]["text"], "股息率10.29%")
        self.assertEqual(norm["bull"][0]["text"], "高股息与盈利覆盖：现金流充沛")
        self.assertEqual(norm["bear"][0]["text"], "高股息与盈利覆盖：派息率偏高")
        self.assertEqual(norm["counter"], "谨防杀估值")
        self.assertEqual(norm["blind_spots"], ["缺少同行对照"])
        self.assertEqual(norm["change_mind"], ["缩量站上MA20"])

    def test_normalize_debate_output_handles_red_blue_debate_dict(self) -> None:
        raw_dict = {
            "rating": "观望",
            "key_points": [{"text": "现金流充沛", "refs": []}],
            "red_blue_debate": {
                "red_side": [{"text": "基本面稳健", "refs": []}],
                "blue_side": [{"text": "估值处高位", "refs": []}],
            },
            "strongest_counterargument": {"text": "高派息托底"},
            "blind_spots": ["缺少同比增速"],
            "change_conditions": ["回落至低估区间"],
        }
        norm = multi_agent._normalize_debate_output(raw_dict)
        self.assertEqual(norm["verdict"], "观望")
        self.assertEqual(norm["reasons"][0]["text"], "现金流充沛")
        self.assertEqual(norm["bull"][0]["text"], "基本面稳健")
        self.assertEqual(norm["bear"][0]["text"], "估值处高位")
        self.assertEqual(norm["counter"], "高派息托底")

    def test_existing_hlzj_debate_reports_render_populated(self) -> None:
        rows = multi_agent.debates("SEC00000298", 2)
        if not rows:
            self.skipTest("no existing SEC00000298 debates")
        out = rows[0]["output"]
        self.assertIn(out["verdict"], ("加仓", "持有", "观望", "减仓"))
        self.assertGreater(len(out["reasons"]), 0)
        self.assertGreater(len(out["bull"]), 0)
        self.assertGreater(len(out["bear"]), 0)
        self.assertTrue(bool(out["counter"]))


if __name__ == "__main__":
    unittest.main()
