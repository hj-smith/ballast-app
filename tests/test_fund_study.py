from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation.engine import DEFAULT_SCHEME, SCHEMES
from invest.modules.backtest import fund_study


class FundStudyTest(TestCase):
    def test_unverified_summary_does_not_supply_figures(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.parquet"
            with patch.object(fund_study, "SUMMARY", path):
                self.assertIsNone(fund_study.load())
                path.write_bytes(b"partial")
                self.assertIsNone(fund_study.load())

    def test_both_capitals_and_all_cases_use_separate_rows(self):
        rows = []
        for capital in (1000000, 3000000):
            for index, case in enumerate(fund_study.CASES):
                for method in fund_study.METHODS:
                    rows.append(dict(book=f"{capital}_{case}_{method}", cagr=capital / 1e7, drawdown=-.12,
                                     worst12=-.034, longest=73, recent3=-.02, recent12=.05, vol=.01 * index,
                                     start=pd.Timestamp("2023-08-01"), end=pd.Timestamp("2026-12-09")))
        buffer = BytesIO()
        pd.DataFrame(rows[::-1]).to_parquet(buffer, index=False)
        content = buffer.getvalue()
        with patch.object(fund_study.SUMMARY.__class__, "read_bytes", return_value=content), \
                patch.object(fund_study, "VERIFIED", sha256(content).hexdigest()):
            groups = fund_study.load()["groups"]
        self.assertEqual(len(groups), 2 * len(fund_study.CASES))
        for index, group in enumerate(groups):
            self.assertEqual(len(group["rows"]), len(fund_study.METHODS))
            self.assertEqual(group["rows"][0]["annual"], "10.00%" if group["capital"] == "100 万" else "30.00%")
            daily_vol = (index % len(fund_study.CASES)) / 100 / 242**.5
            self.assertEqual(group["rows"][0]["vol"], f"{daily_vol * 252**.5:.2%}")
            self.assertEqual(group["rows"][0]["below_peak"], "73 日")
            self.assertEqual(group["rows"][0]["worst_year"], "-3.40%")
            self.assertEqual(group["period"], "2023-08-01 至 2026-12-09")

    def test_archive_years_and_default_period_are_separate(self):
        self.assertEqual(SCHEMES[DEFAULT_SCHEME]["period_label"], "2008–2026 拼接")
        scheme = SCHEMES["dual_track_5050_v2"]
        self.assertEqual(scheme["period_label"], "10 年归档")
        self.assertIsNone(scheme["metrics_11y"]["oos_cagr"])
        self.assertIsNone(scheme["metrics_11y"]["oos_dd"])
        self.assertIn("38.6%", scheme["desc"])
        self.assertTrue(set(fund_study.METHODS).isdisjoint(SCHEMES))

    def test_intraday_baselines_only_appear_when_replayed(self):
        rows = []
        for capital in (1000000, 3000000):
            for case in fund_study.INTRADAY_CASES:
                methods = list(fund_study.INTRADAY_METHODS)
                if case == "normal":
                    methods.extend(["relay", "reserve"])
                for method in methods:
                    rows.append(dict(book=f"{capital}_{case}_{method}", cagr=.1, drawdown=-.12,
                                     worst12=-.05, longest=57, recent3=-.01, recent12=.08, vol=.1,
                                     start=pd.Timestamp("2015-06-01"), end=pd.Timestamp("2026-12-09")))
        groups = fund_study._groups(pd.DataFrame(rows).set_index("book"), fund_study.INTRADAY_CASES,
                                    fund_study.INTRADAY_METHODS, intraday=True)
        self.assertEqual(len(groups), 12)
        for group in groups:
            self.assertEqual(len(group["rows"]), 11 if group["case"] == "盘中抽样" else 9)
            self.assertEqual("14 日" in group["note"], group["case"] != "全日均价")
