import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

import run_daily_research as daily
from invest.modules.backtest import multi_year
from invest.modules.jobs import phase12_live_refresh as refresh
from invest.modules.research import erp_allocation as erp


class Phase12RefreshTest(TestCase):
    def test_stale_derivatives_snapshot_can_retry_without_overwriting_prior_record(self):
        with TemporaryDirectory() as folder, \
                patch.object(refresh.derivatives_hedging, "MODEL_JSON_PATH", Path(folder) / "model.json") as path, \
                patch.object(refresh.strategy_sources, "update_derivatives_sources", return_value={}), \
                patch.object(refresh.derivatives_hedging, "compute_live_derivatives_dashboard",
                             side_effect=[{"as_of_day": "2026-12-11"}, {"as_of_day": "2026-12-14"}]):
            prior = b'{"live_dashboard_snapshot":{"as_of_day":"2026-12-11"}}'
            path.write_bytes(prior)
            delayed = refresh._refresh_b3("2026-12-14")
            self.assertFalse(delayed["ok"])
            self.assertIn("2026-12-11", delayed["error"])
            self.assertEqual(path.read_bytes(), prior)
            self.assertTrue(refresh._refresh_b3("2026-12-14")["ok"])
            self.assertEqual(json.loads(path.read_bytes())["live_dashboard_snapshot"]["as_of_day"], "2026-12-14")

    def test_same_day_replaces_only_latest_row_and_does_not_duplicate_dates(self):
        dates = ["2026-12-11", "2026-12-14"]
        row = dict(valid_stock_count=4971, mcap_ep=.050505, mcap_ep_nonfin=.033743,
                   median_ep=.015192, ew_ep=.008319, hs300_ep=.075815, zz500_ep=.046751,
                   hs300_pe=13.19, y10=.015077, y2=.011076, y2_source="chinabond_1y3y_interp",
                   term_spread_10y_2y=.004001, erp_mcap=.035428, erp_median=.000115,
                   erp_ew=-.006758, erp_hs300=.060738)
        series = {key: [value, value] for key, value in row.items()}
        series.update(dates=dates, y10=[.015173] * 2, hs300_pe=[13.07] * 2, erp_mcap=[.035332] * 2)
        for key in ("erp_pct_5y", "erp_mean_5y", "erp_std_5y", "erp_zscore_5y", "erp_window_days",
                    "erp_hs300_pct_5y", "term_spread_pct_5y"):
            series[key] = [None, None]
        panel = pd.DataFrame([row, row, row], index=pd.to_datetime([*dates, "2026-12-15"]))
        with TemporaryDirectory() as folder, patch.object(erp, "build_pit_erp_panel", return_value=panel) as build, \
                patch.object(erp, "ERP_MODEL_JSON_PATH", Path(folder) / "model.json") as path:
            refresh.atomic_write_json(path, dict(meta={"data_cutoff": dates[-1]}, erp_daily_series=series))
            refresh._refresh_a2(dates[0])
            build.assert_not_called()
            result = refresh._refresh_a2(dates[-1])
            self.assertEqual(result["summary"]["appended_days"], 0)
            self.assertEqual(result["summary"]["action"], "refresh_latest")
            saved = json.loads(path.read_bytes())
            updated = saved["erp_daily_series"]
            self.assertEqual(updated["dates"], dates)
            self.assertEqual(updated["y10"], [.015173, .015077])
            self.assertEqual(updated["hs300_pe"], [13.07, 13.19])
            self.assertEqual(saved["live_erp_state"]["erp"], .035428)
            for key, values in updated.items():
                self.assertEqual(values[:-1], series[key][:-1])
            with patch.object(refresh, "atomic_write_json") as write:
                refresh._refresh_a2(dates[-1])
                write.assert_not_called()
            self.assertEqual(refresh._refresh_a2("2026-12-15")["summary"]["appended_days"], 1)
            appended = json.loads(path.read_bytes())["erp_daily_series"]
            self.assertEqual(appended["dates"], [*dates, "2026-12-15"])
            for key, values in appended.items():
                self.assertEqual(values[:-1], updated[key])

    def test_late_inputs_invalidate_snapshot_after_curves_refresh(self):
        keys = [step[0] for step in daily.STEPS]
        self.assertLess(keys.index("multi_year_refresh"), keys.index("phase12_live_refresh"))
        day = date(2026, 12, 14)
        with TemporaryDirectory() as folder, patch.object(daily, "STD_ROOT", Path(folder)), \
                patch.object(multi_year, "CURVES_JSON_PATH", Path(folder) / "curves.json"), \
                patch.object(daily.portfolio_paper, "market_day_rows", return_value=6000), \
                patch.object(daily, "load_index_daily", return_value=pd.DataFrame()):
            def stamp():
                return daily.step_fingerprint("phase12_live_refresh", daily.step_phase12_live_refresh, day)

            stamps = [stamp()]
            for data in ("treasury_yield", "index_daily"):
                path = Path(folder) / data / "year=2026" / "part-000.parquet"
                path.parent.mkdir(parents=True)
                path.touch()
                stamps.append(stamp())
            multi_year.CURVES_JSON_PATH.touch()
            stamps.append(stamp())
            self.assertEqual(len(set(stamps)), 4)
            self.assertEqual(stamp(), stamps[-1])
