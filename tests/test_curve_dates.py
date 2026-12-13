import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.backtest import multi_year


class CurveDatesTest(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        folder = Path(stack.enter_context(TemporaryDirectory()))
        self.days = ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
        for key in ("CURVES_JSON_PATH", "LONG_HORIZON_20Y_PATH", "LONG_HORIZON_20Y_RULES_PATH", "TRADING_CALENDAR_PATH",
                    "ROUND11B_AI_NAVS_PATH", "ROUND11B_AI_19Y_NAVS_PATH", "ROUND16_V4_KM_19Y_NAVS_PATH",
                    "ROUND21_V4_BULL05_19Y_NAVS_PATH", "ALPHA_MAX_19Y_NAVS_PATH", "DUAL_TRACK_19Y_NAVS_PATH",
                    "ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH"):
            stack.enter_context(patch.object(multi_year, key, folder / key))
        stack.enter_context(patch.object(multi_year, "RESEARCH_ADAPTIVE_OUT", folder))
        stack.enter_context(patch.object(multi_year, "_CACHE", {"mtime": None, "payload": None}))
        benchmark = dict(id="benchmark_hs300", name="市场", short="市场", group="benchmark",
                         group_label="市场", color="#123456", link="/", desc="", nav=[1., 1.01, 1.02, 1.03, 1.04])
        payload = dict(meta={"benchmark_id": benchmark["id"]}, dates=self.days, strategies=[benchmark])
        multi_year.CURVES_JSON_PATH.write_text(json.dumps(payload), encoding="utf8")
        multi_year.LONG_HORIZON_20Y_PATH.write_text(json.dumps(dict(dates=self.days, strategies={benchmark["id"]: benchmark})), encoding="utf8")
        self.write_series([1., None, 1.05])

    def write_series(self, values):
        pd.DataFrame({"STK19_Dual_v4_KM_BullOnly05": values},
                     index=pd.to_datetime(self.days[:len(values)])).to_parquet(multi_year.ROUND21_V4_BULL05_19Y_NAVS_PATH)

    def selected(self, **kwargs):
        response = multi_year.query_multi_year(**kwargs)
        return next(item for item in response["strategies"] if item["id"] == "ai_v4_km_stock")

    def test_missing_observations_are_not_returns(self):
        row = self.selected()
        self.assertEqual(row["nav"], [1., None, 1.05, None, None])
        self.assertEqual(row["end_date"], self.days[2])
        self.assertIn(self.days[2], row["status_note"])
        self.assertEqual(row["metrics"]["trading_days"], 2)
        self.assertAlmostEqual(row["metrics"]["excess_total"], .03)
        self.assertTrue(self.selected(start=self.days[2])["metrics"]["insufficient_sample"])
        self.assertIsNone(self.selected(start=self.days[3])["metrics"]["total_return"])

    def test_new_data_refreshes_both_caches_and_keeps_real_flat_days(self):
        from invest.app.pages import backtest_rolling

        earlier = backtest_rolling._backtest_sig()
        self.assertEqual(self.selected()["end_date"], self.days[2])
        self.write_series([1., None, 1.05, 1.05, 1.05])
        self.assertNotEqual(earlier, backtest_rolling._backtest_sig())
        row = self.selected(include_nav=False)
        self.assertNotIn("nav", row)
        self.assertIsNone(row["status_note"])
        self.assertEqual(row["metrics"]["trading_days"], 4)
        self.assertEqual(row["end_date"], self.days[-1])

    def add_neural(self):
        raw = json.loads(multi_year.CURVES_JSON_PATH.read_text(encoding="utf8"))
        benchmark = raw["strategies"][0]
        raw["strategies"].extend([
            {**benchmark, "id": "nn4_all", "nav": [1., 1.1, 1.2, 1.2, 1.2]},
            {**benchmark, "id": "dual_core_nn_balanced", "nav": [1., 1.04, 1.05, 1.06, 1.08]},
        ])
        multi_year.CURVES_JSON_PATH.write_text(json.dumps(raw), encoding="utf8")
        proxy = {"dual_core_nn_balanced": {"nav": [1., 1.9, 2., 3., 4.]}, benchmark["id"]: benchmark}
        multi_year.LONG_HORIZON_20Y_PATH.write_text(json.dumps(dict(dates=self.days, strategies=proxy)), encoding="utf8")

    def test_combination_needs_matching_observations_and_new_ledger(self):
        self.add_neural()
        source = multi_year.RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet"
        for values in ([1., None, 1.2], [1., None, 1.2, 1.4, 1.2]):
            pd.DataFrame({"NN4_三小神经网络(全市场)": values},
                         index=pd.to_datetime(self.days[:len(values)])).to_parquet(source)
            rows = {item["id"]: item for item in multi_year.query_multi_year()["strategies"]}
            self.assertEqual(rows["nn4_all"]["nav"][:len(values)], values)
            combined = rows["dual_core_nn_balanced"]
            self.assertEqual(combined["nav"], [1., None, 1.05, None, None])
            self.assertEqual(combined["metrics"]["trading_days"], 2)
            self.assertAlmostEqual(combined["metrics"]["total_return"], .05)
            self.assertEqual(combined["end_date"], self.days[2])

    def test_absent_neural_file_disables_both_series(self):
        self.add_neural()
        rows = {item["id"]: item for item in multi_year.query_multi_year()["strategies"]}
        for name in ("dual_core_nn_balanced", "nn4_all"):
            self.assertFalse(rows[name]["available"])
            self.assertEqual(rows[name]["nav"], [None] * len(self.days))
            self.assertIsNone(rows[name]["end_date"])

    def test_only_adjacent_sessions_supply_daily_risk(self):
        metrics = multi_year.compute_interval_metrics(self.days, [1., None, 1.02, 1.0098, None])
        self.assertIsNone(metrics["sharpe"])
        self.assertIsNone(metrics["ann_vol"])
        self.assertAlmostEqual(metrics["cagr"], 1.0098 ** (252 / 3) - 1, places=5)
        self.assertAlmostEqual(metrics["total_return"], .0098)
        for position, count in ((0, 1), (1, 0), (3, 0)):
            day = self.days[position]
            result = self.selected(start=day, end=day)["metrics"]
            self.assertEqual(result["trading_days"], count)
            self.assertEqual(result["start_date"], day if count else None)
            self.assertTrue(result["insufficient_sample"])
        self.assertEqual(self.selected(start=self.days[1], end=self.days[2])["metrics"]["trading_days"], 1)

    def test_shared_anchor_for_archived_neural_leg(self):
        self.add_neural()
        series = pd.DataFrame({"NN4_三小神经网络(全市场)": [1., 1.1, 1.21, 1.32]},
                              index=pd.to_datetime(["2026-12-04", *self.days[:3]]))
        series.to_parquet(multi_year.RESEARCH_ADAPTIVE_OUT / "ultimate_winner_navs.parquet")
        combined = next(row for row in multi_year.query_multi_year()["strategies"] if row["id"] == "dual_core_nn_balanced")
        self.assertEqual(combined["nav"], [1., 1.04, 1.05, None, None])

    def test_trading_calendar_replaces_non_session_points(self):
        calendar = [self.days[0], *self.days[2:]]
        pd.DataFrame({"trading_date": pd.to_datetime(calendar)}).to_parquet(multi_year.TRADING_CALENDAR_PATH)
        self.assertEqual(multi_year.query_multi_year()["dates"], calendar)

    def test_mobile_sampling_preserves_both_sides_of_gaps(self):
        from invest.app.pages import mobile_fusion

        dates = pd.bdate_range("2020-01-01", periods=1001).strftime("%Y-%m-%d").tolist()
        nav = [1.] * len(dates)
        nav[9] = None
        nav[-3:] = [None] * 3
        entry = dict(id="curve", name="策略", short="策略", color="#111111", group="group",
                     group_label="组合", end_date=dates[-4], nav=nav, status_note="提前截止")
        payload = dict(dates=dates, meta=dict(start_date=dates[0], end_date=dates[-1], benchmark_id="market", groups=[]),
                       strategies=[entry])
        with patch.object(multi_year, "load_multi_year_data", return_value=payload), \
                patch.object(mobile_fusion.kit, "cached_sig", side_effect=lambda name, signature, build: build()):
            result = mobile_fusion.mobile_backtest_20y({})
        displayed = dict(zip(result["dates"], result["strategies"][0]["nav"]))
        for position in (8, 9, 10, -4, -3, -1):
            self.assertEqual(displayed[dates[position]], nav[position])

    def test_portfolio_tier_uses_distinct_curves_and_cache(self):
        from invest.app import kit
        from invest.app.pages import backtest_rolling, mobile_fusion
        from invest.modules.allocation import fund_portfolios

        paths = pd.DataFrame({"fund_core_1000000": [1., 1.01, 1.05, 1.02, 1.2],
                              "fund_core_3000000": [1., 1.03, 1.07, 1.09, 1.3]}, index=pd.to_datetime(self.days))
        with patch.object(fund_portfolios, "history", return_value=paths), \
                patch.object(fund_portfolios, "CATALOG", {"fund_core": ("只调 A 股", "测试", "#123456")}), \
                patch.object(backtest_rolling.fund_study, "load", return_value=None), \
                patch.object(kit, "_SIG_CACHE", {}):
            tags = {}
            for capital, tier, final in [(1000000,1000000,1.2),(2700000,3000000,1.3),
                                         (2000000,1000000,1.2),(3000000,3000000,1.3)]:
                body, _, tag = backtest_rolling.default_curve_response(capital)
                data = json.loads(body)
                mobile = mobile_fusion.mobile_backtest_20y({}, capital=capital)
                for reply in (data, mobile):
                    series = next(row for row in reply["strategies"] if row["id"] == "fund_core")
                    self.assertEqual(reply["meta"]["fund_capital"], tier)
                    self.assertAlmostEqual(series["nav"][-1], final)
                self.assertEqual(tags.setdefault(tier, tag), tag)
                subset = backtest_rolling.api_backtest_multi_year_summary(start=self.days[1], capital=capital)
                row = next(item for item in subset["strategies"] if item["id"] == "fund_core")
                self.assertEqual(row["metrics"]["total_return"], round(final / series["nav"][1] - 1, 6))
            self.assertNotEqual(tags[1000000], tags[3000000])

    def test_refresh_checks_raw_calendar(self):
        from datetime import date
        import run_daily_research

        raw = json.loads(multi_year.CURVES_JSON_PATH.read_text(encoding="utf8"))
        raw["dates"] = self.days[:-1]
        multi_year.CURVES_JSON_PATH.write_text(json.dumps(raw), encoding="utf8")
        with patch.object(run_daily_research, "is_trading_day", return_value=True), \
                patch.object(multi_year, "recompute_clean_11y", return_value=raw) as refresh:
            run_daily_research.step_multi_year_refresh(date.fromisoformat(self.days[-1]), None)
            refresh.assert_called_once_with(save=True)
