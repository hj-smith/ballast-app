from __future__ import annotations

from datetime import date
import unittest

import pandas as pd

from invest.modules.data.etf_actions import (
    CORE_ETF_CODES,
    ETF_ACTIONS_PATH,
    build_etf_total_return_series,
    load_etf_actions,
)


class EtfActionsSiblingCoverageTests(unittest.TestCase):
    def test_sibling_etfs_in_core_codes(self) -> None:
        required = {
            "159941", "513110", "513300", "513650", "159612", "159655",
            "159934", "159937", "518800", "511090", "511130", "511360",
        }
        self.assertTrue(required.issubset(set(CORE_ETF_CODES)))

    def test_159941_split_and_511090_dividends_present_and_accurate(self) -> None:
        if not ETF_ACTIONS_PATH.exists():
            self.skipTest("actions.parquet not present")
        act_159941 = load_etf_actions(code="159941")
        splits = act_159941[
            (act_159941["event_type"] == "SPLIT")
            & (act_159941["ex_date"] == date(2022, 7, 5))
        ]
        self.assertEqual(len(splits), 1)
        self.assertAlmostEqual(float(splits.iloc[0]["split_ratio"]), 4.0, places=6)

        bars = pd.DataFrame({
            "trading_date": [date(2022, 7, 4), date(2022, 7, 5)],
            "close": [2.384, 0.604],
        })
        tr = build_etf_total_return_series("159941", bars, act_159941)
        expected_ret = (4.0 * 0.604) / 2.384 - 1.0
        self.assertAlmostEqual(float(tr.iloc[1]["daily_return"]), expected_ret, places=6)

        act_511090 = load_etf_actions(code="511090")
        divs = act_511090[act_511090["event_type"] == "DIVIDEND"]
        self.assertGreaterEqual(len(divs), 5)
        self.assertIn(date(2024, 4, 24), set(divs["ex_date"]))

        act_159934 = load_etf_actions(code="159934")
        self.assertIn(date(2025, 9, 22), set(act_159934[act_159934["event_type"] == "SPLIT"]["ex_date"]))


if __name__ == "__main__":
    unittest.main()
