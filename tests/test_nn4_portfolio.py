from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import engine
from invest.modules.backtest import multi_year
from invest.modules.portfolio import holdings_backtest, rebalance_diff, staged_rebalance
from invest.modules.simulation import portfolio_paper


class NeuralPortfolioTests(TestCase):
    def test_ranked_curve_does_not_substitute_the_retention_curve(self):
        dates = pd.bdate_range("2018-01-02", "2026-11-26")
        dates = dates[:2158].append(dates[-1:])
        raw = pd.DataFrame({holdings_backtest._NN4_COLUMN: [1.]*2158+[2.]}, index=dates)
        with TemporaryDirectory() as folder, patch.object(holdings_backtest, "_NN4_PATH", Path(folder)/"nav.parquet"):
            self.assertIsNone(holdings_backtest._nn4_reference())
            raw.to_parquet(holdings_backtest._NN4_PATH)
            observed, values = holdings_backtest._nn4_reference()
            self.assertEqual((observed[0], observed[-1], values[-1]), ("2018-01-02","2026-11-26",2.))
            raw.iloc[1:].to_parquet(holdings_backtest._NN4_PATH)
            self.assertIsNone(holdings_backtest._nn4_reference())

    def test_no_extension_or_summary_drift(self):
        dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        record = dict(id="nn4_all", nav=[1, 1, 2, 2])
        data = dict(meta=dict(benchmark_id="index"), dates=dates, strategies=[record, dict(id="index", nav=[1]*4)])
        with TemporaryDirectory() as folder, patch.object(multi_year, "RESEARCH_ADAPTIVE_OUT", Path(folder)):
            path = Path(folder) / "ultimate_winner_navs.parquet"
            pd.DataFrame({"NN4_三小神经网络(全市场)": [4., 8.]}, index=pd.to_datetime(dates[1:3])).to_parquet(path)
            multi_year._restore_nn4_history(data)
            self.assertEqual(record["nav"], [None, 1., 2., None])
            self.assertEqual(record["metrics_full"]["end_date"], dates[2])
            self.assertEqual(record["metrics_full"]["trading_days"], 2)
            self.assertEqual(record["end_date"], dates[2])
            pd.DataFrame({"other": [1, 2]}).to_parquet(path)
            multi_year._restore_nn4_history(data)
            self.assertFalse(record["available"])

    def test_selection_and_quote_dates(self):
        picks = [dict(code=str(600000 + index), rank=index + 1, name="测试") for index in range(25)]
        snapshot = dict(as_of_rebal="2026-11-02", as_of_close="2026-11-26", latest_picks={"nn4_all": picks})
        def quotes(codes, day, stamps):
            stamps.update(dict.fromkeys(codes, day.isoformat()))
            return dict.fromkeys(codes, 10)

        with patch.object(engine, "_load_adaptive_snapshot", return_value=snapshot), \
                patch.object(engine, "_lookup_asof_close", side_effect=quotes), \
                patch("invest.modules.data.multi_asset_nav._last_market_day", return_value=date(2026, 12, 11)) as market:
            result = rebalance_diff.build_target_weights("alloc:nn4_all", 1_000_000)
            self.assertEqual(len(result["targets"]), 25)
            self.assertTrue(all(item["weight"] == 0.04 for item in result["targets"].values()))
            self.assertNotEqual(rebalance_diff.DEFAULT_STRATEGY, result["strategy_key"])
            market.return_value = date(2026, 12, 15)
            with self.assertRaises(engine.SignalUnavailable):
                engine.nn4_preview(1_000_000)
            market.return_value = date(2026, 11, 25)
            with self.assertRaises(engine.SignalUnavailable):
                engine.nn4_preview(1_000_000)
            market.return_value = date(2026, 12, 11)
            picks.pop()
            with self.assertRaises(engine.SignalUnavailable):
                engine.nn4_preview(1_000_000)

    def test_stale_paper_does_not_issue_new_basket(self):
        with patch.object(portfolio_paper, "_nn_signal_ready", return_value=False):
            with self.assertRaisesRegex(ValueError, "等待新名单"):
                portfolio_paper.compute_target_basket("nn_shadow", "nn4_all", 1_000_000, date(2026, 12, 15), set())

    def test_staged_stock_switch_from_overweight_overseas(self):
        stages, meta = staged_rebalance._solve_convex_sleeve_trajectory(
            ["STOCK", "US_EQ", "CASH"], {"US_EQ": Decimal(75), "CASH": Decimal(25)},
            {"STOCK": Decimal(1)}, 6, Decimal(0), 0.125, False, {}, {})
        self.assertIsNotNone(stages, meta)
        prior = 0.75
        for stage in stages:
            self.assertAlmostEqual(sum(stage.values()), 1)
            self.assertLessEqual(stage["US_EQ"], prior + 1e-6)
            self.assertLessEqual(prior - stage["US_EQ"], 0.125001)
            prior = stage["US_EQ"]
