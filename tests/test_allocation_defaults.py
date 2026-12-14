import inspect
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.app.pages import allocation, mobile_fusion, portfolio_pro, rebalance
from invest.modules.allocation import fund_portfolios
from invest.modules.allocation.engine import DEFAULT_SCHEME, SCHEMES
from invest.modules.portfolio import rebalance_diff


class AllocationDefaultsTest(unittest.TestCase):
    def test_drawdowns_are_optional_and_match_the_history_independently(self):
        with TemporaryDirectory() as directory, patch.object(fund_portfolios, "ENTRY_WINDOWS", Path(directory)):
            original = Path(directory) / "fund_public_core_1000000.json"
            row = dict(start="2020-01-02", end="2020-01-09", dd=-.01)
            raw = dict(scheme="fund_public_core", capital=1000000, windows={"real": {"0": [row]}})
            original.write_text(json.dumps(raw), encoding="utf8")
            detail = original.parent / "drawdowns" / original.name
            detail.parent.mkdir()
            windows = {"real": {"0": [dict(peak="2020-01-02", trough="2020-01-03", recovery=None, days=7, loss_cents=4250)]}}
            detail.write_text(json.dumps(dict(source_sha256=sha256(original.read_bytes()).hexdigest(), windows=windows)), encoding="utf8")
            entry = fund_portfolios.cash_entries("fund_public_core", 1000000, with_details=True)
            self.assertEqual(entry["drawdowns"], {"windows": windows})
            self.assertNotIn("contributions", entry)
            self.assertEqual(fund_portfolios.cash_entries("fund_public_core", 1000000), raw)
            original.write_text(json.dumps(dict(raw, end="2026-12-11")), encoding="utf8")
            with self.assertLogs(fund_portfolios.logger, "WARNING"):
                self.assertNotIn("drawdowns", fund_portfolios.cash_entries("fund_public_core", 1000000, with_details=True))

    def test_contribution_rows_belong_to_the_exact_history_version(self):
        with TemporaryDirectory() as directory, patch.object(fund_portfolios, "ENTRY_WINDOWS", Path(directory)):
            original = Path(directory) / "fund_public_core_1000000.json"
            detail = original.parent / "contributions" / original.name
            detail.parent.mkdir()
            row = dict(start="2020-01-02", final=1001229.56, fees=5)
            raw = dict(scheme="fund_public_core", capital=1000000, windows={"real": {"0": [row]}})
            original.write_text(json.dumps(raw), encoding="utf8")
            def current():
                return fund_portfolios.cash_entries("fund_public_core", 1000000, with_details=True)

            self.assertNotIn("contributions", current())
            values = dict(labels=fund_portfolios.ENTRY_LABELS, windows={"real": {"0": [[123456, 0, 0, 0, 0, 0, 0, -500]]}})
            detail.write_text(json.dumps(dict(values, source_sha256=sha256(original.read_bytes()).hexdigest())), encoding="utf8")
            self.assertEqual(current()["contributions"], values)
            self.assertEqual(fund_portfolios.cash_entries("fund_public_core", 1000000), raw)
            original.write_text(json.dumps(dict(raw, end="2026-12-11")), encoding="utf8")
            with self.assertLogs(fund_portfolios.logger, "WARNING"):
                self.assertNotIn("contributions", current())
            self.assertIn("comparisons", current())

    def test_damaged_details_do_not_hide_returns_or_other_rows(self):
        with TemporaryDirectory() as directory, patch.object(fund_portfolios, "ENTRY_WINDOWS", Path(directory)):
            path = Path(directory) / "fund_public_core_1000000.json"
            detail = path.parent / "contributions" / path.name
            detail.parent.mkdir()
            rows = [dict(start=date, final=1000001, fees=5) for date in ("2020-01-02", "2020-02-03")]
            path.write_text(json.dumps(dict(scheme="fund_public_core", capital=1000000, windows={"real": {"0": rows}})), encoding="utf8")
            detail.write_text("{", encoding="utf8")

            def current():
                return fund_portfolios.cash_entries("fund_public_core", 1000000, with_details=True)

            with self.assertLogs(fund_portfolios.logger, "WARNING"):
                self.assertEqual(current()["windows"]["real"]["0"], rows)
            valid = [596, 0, 0, 0, 0, 0, 0, -500]
            invalid = [595, 0, 0, 0, 0, 0, 0, -500]
            detail.write_text(json.dumps(dict(source_sha256=sha256(path.read_bytes()).hexdigest(),
                                              labels=fund_portfolios.ENTRY_LABELS, windows={"real": {"0": [valid, invalid]}})), encoding="utf8")
            with self.assertLogs(fund_portfolios.logger, "WARNING"):
                self.assertEqual(current()["contributions"]["windows"]["real"]["0"], [valid, None])
            with patch.object(Path, "read_bytes", autospec=True, return_value=path.read_bytes()) as reads:
                self.assertEqual(current()["windows"]["real"]["0"], rows)
                reads.assert_called_once_with(path)

    def test_entry_comparisons_pair_each_origin_and_preserve_ties(self):
        rows = [
            dict(start="2019-01-02", net=.30, dd=-.13, reference=.10, reference_dd=-.12),
            dict(start="2019-02-01", net=.20, dd=-.09, reference=.11, reference_dd=-.09),
            dict(start="2019-03-01", net=.05, dd=-.08, reference=.05, reference_dd=-.11),
            dict(start="2019-04-01", net=.06, dd=-.15, reference=.07, reference_dd=-.09),
        ]
        stats = fund_portfolios.cash_entry_comparisons({"real": {"36": rows, "0": rows}, "proxy": {"1": rows[2:3]}})
        self.assertEqual(stats["real"], {"36": dict(better=2, better_within_drawdown=1, deeper=2,
                                                    best="2019-01-02", worst="2019-03-01", deepest="2019-04-01")})
        self.assertEqual(stats["proxy"]["1"]["better"], 0)

    def test_entry_comparisons_use_first_tied_start_and_skip_empty_periods(self):
        entries = [dict(start=day, net=-.04, dd=-.12, reference=-.05, reference_dd=-.13)
                   for day in ("2020-01-02", "2020-02-03")]
        summary = fund_portfolios.cash_entry_comparisons({"real": {"1": entries, "60": []}})["real"]
        self.assertEqual(set(summary), {"1"})
        self.assertEqual(summary["1"]["better_within_drawdown"], 2)
        self.assertEqual({summary["1"][field] for field in ("best", "worst", "deepest")}, {"2020-01-02"})

    def test_cash_entries_match_scheme_and_backtest_capital(self):
        with TemporaryDirectory() as directory, patch.object(fund_portfolios, "ENTRY_WINDOWS", Path(directory)):
            path = Path(directory) / "fund_public_core_1000000.json"
            payload = {"scheme": "fund_public_core", "capital": 1000000, "windows": {}}
            path.write_text(json.dumps(payload), encoding="utf8")
            self.assertEqual(fund_portfolios.cash_entries("fund_public_core", 2000000), payload)
            self.assertIsNone(fund_portfolios.cash_entries("fund_public_core", 2000001))
            self.assertIsNone(fund_portfolios.cash_entries("fund_reference", 1000000))
            self.assertIsNone(fund_portfolios.cash_entries("unknown", 1000000))
            for fields in ({"scheme": "fund_reference"}, {"capital": 3000000}):
                path.write_text(json.dumps({**payload, **fields}), encoding="utf8")
                self.assertIsNone(fund_portfolios.cash_entries("fund_public_core", 1000000))

    def test_mobile_comparison_rebases_each_scheme_on_its_real_start(self):
        dates = ["2008-01-02", "2015-06-01", "2015-07-01", "2017-01-03", "2020-01-02", "2026-12-09"]
        names = ["fund_joint_three", "p_vm30_allweather", "short_history"]
        series = [1., 2., 1.5, 1.7, 2., 3.]
        packed = dict(dates=dates, strategies=[
            dict(id="benchmark_hs300", nav=[1., 2., 3., 4., 5., 6.]),
            dict(id=names[0], nav=series), dict(id=names[1], nav=series),
            dict(id=names[2], nav=[None, None, None, 1.7, 2., 3.]),
        ])
        with patch.object(mobile_fusion.kit, "cached", return_value=(packed, None, None)), \
                patch.object(mobile_fusion, "_all_scheme_ids", return_value=names):
            _, recent, long = mobile_fusion._allocation_backtest_pack(names[1])
        self.assertEqual([item["start_date"] for item in recent], dates[1:4])
        self.assertEqual([item["horizon_source"] for item in long], ["proxy", "proxy", "history"])
        self.assertEqual(recent[0]["total_return"], .5)
        self.assertEqual(recent[1]["total_return"], 1.)
        self.assertEqual(long[0]["total_return"], 2.)
        self.assertEqual(recent[2], long[2])

    def test_unparameterized_allocation_uses_comparable_net_return_winner(self):
        self.assertEqual(DEFAULT_SCHEME, "fund_bg_pub12_iv20")
        self.assertIn(DEFAULT_SCHEME, SCHEMES)
        self.assertIn("fund_iv20", SCHEMES)
        self.assertIn("fund_public_core", SCHEMES)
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
