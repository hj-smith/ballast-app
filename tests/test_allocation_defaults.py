import inspect
import unittest

import pandas as pd

from invest.app.pages import allocation, mobile_fusion, portfolio_pro, rebalance
from invest.modules.allocation import fund_portfolios
from invest.modules.allocation.engine import DEFAULT_SCHEME, SCHEMES
from invest.modules.portfolio import rebalance_diff


class AllocationDefaultsTest(unittest.TestCase):
    def test_unparameterized_allocation_uses_comparable_net_return_winner(self):
        self.assertEqual(DEFAULT_SCHEME, "fund_public_core")
        self.assertIn(DEFAULT_SCHEME, SCHEMES)
        for endpoint in (allocation.allocation_page, allocation.allocation_api,
                         allocation.allocation_export_csv, mobile_fusion.mobile_allocation,
                         mobile_fusion.mobile_rebalance, mobile_fusion.mobile_staged_rebalance,
                         mobile_fusion.mobile_portfolio_backtest):
            with self.subTest(endpoint=endpoint.__name__):
                self.assertEqual(inspect.signature(endpoint).parameters["scheme"].default, DEFAULT_SCHEME)
        self.assertEqual(allocation.DcaPlanRequest().scheme, DEFAULT_SCHEME)
        self.assertEqual(allocation.DcaPlanRequest(scheme="core_band_rebal").scheme, "core_band_rebal")
        self.assertEqual(allocation.DcaPlanRequest(scheme="dual_track_5050_v2").scheme, "dual_track_5050_v2")
        self.assertNotIn("默认", SCHEMES["dual_track_5050_v2"]["short"])
        self.assertEqual(rebalance_diff.DEFAULT_STRATEGY, "alloc:" + DEFAULT_SCHEME)
        self.assertEqual(inspect.signature(rebalance.rebalance_plan_api).parameters["strategy"].default, rebalance_diff.DEFAULT_STRATEGY)
        self.assertEqual(inspect.signature(portfolio_pro.portfolio_backtest).parameters["target_scheme"].default, DEFAULT_SCHEME)
        self.assertEqual(allocation._default_concise(DEFAULT_SCHEME), "full")

    def test_default_comparison_checks_both_tiers_before_ranking(self):
        curves = pd.DataFrame(index=pd.to_datetime(["2023-01-03", "2024-01-03", "2025-01-03"]))
        names = ["fund_reference", "first", "second"]
        for amount in (1000000, 3000000):
            curves[f"fund_reference_{amount}"] = [1., .8, 1.2]
            curves[f"first_{amount}"] = [1., .8, 1.4]
            curves[f"second_{amount}"] = [1., .9, 1.3]
        scores = fund_portfolios._rank_defaults(curves, names)
        self.assertEqual(scores[1000000].at["first", "place"], 1)
        curves["first_3000000"] = [1., .79, 1.5]
        scores = fund_portfolios._rank_defaults(curves, names)
        for stats in scores.values():
            self.assertTrue(pd.isna(stats.at["first", "place"]))
            self.assertEqual(stats.at["second", "place"], 1)
        curves["second_1000000"] = [1., None, 1.3]
        self.assertEqual(fund_portfolios._rank_defaults(curves, names)[3000000].at["fund_reference", "place"], 1)
