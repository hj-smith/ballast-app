from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import fund_portfolios as portfolios
from invest.modules.data import strategy_sources as sources
from invest.modules.data.etf_premium import is_cross_border_etf
from invest.modules.research import derivatives_hedging as hedging


class PortfolioTests(unittest.TestCase):
    def test_tier_and_carry(self):
        rows = pd.DataFrame([
            dict(scheme="fund_blend", capital=amount, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), equity=weight, cash=1-weight,
                 funds='{"511090": 1e-16}', stocks='{"600036": 1.0}')
            for amount, weight in [(1000000, .36), (3000000, .35)]
        ]).set_index(["scheme", "capital", "date"])
        with patch.object(portfolios, "table", return_value=rows):
            self.assertEqual(portfolios.target("fund_blend", "2026-12-11", 3000000)["equity"], .35)
            plan = portfolios.target("fund_blend", "2027-01-04", 1000000)
            self.assertTrue(plan["carried"])
            self.assertEqual(plan["equity"], .36)
            self.assertFalse(plan["funds"])
            with self.assertRaises(portfolios.SignalUnavailable):
                portfolios.target("fund_blend", "2026-11-27")

    def test_replaces_and_retains_by_exposure(self):
        day = "2026-12-11"
        regular = dict(price_date=day, nav_date=day, close=1., premium=.02, amt20=2000)
        quotes = {"513500": regular, "513650": dict(regular, premium=.01),
                  "159655": dict(regular, price_date="2026-12-10", premium=-.03)}
        self.assertEqual(portfolios.choose_funds({"513500":.1}, quotes, day)[0]["code"], "513650")
        self.assertEqual(portfolios.choose_funds({"513500":.1}, quotes, day, {"513500"})[0]["code"], "513500")
        quotes["513500"] = dict(regular, premium=.18)
        quotes["513650"] = dict(regular, nav_date="2026-12-10", historical_premium=.002)
        chosen = portfolios.choose_funds({"513500":.1}, quotes, day)[0]
        self.assertEqual(chosen["code"], "513650")
        self.assertTrue(chosen["choices"][0]["ready"])
        self.assertIsNone(chosen["choices"][0]["premium"])
        self.assertTrue(is_cross_border_etf("160216", {}))
        lof = portfolios.choose_funds({"160216":.1}, {"160216": dict(regular, premium=None)}, day)[0]
        self.assertTrue(lof["choices"][0]["ready"])
        elevated = portfolios.choose_funds({"160216":.1}, {"160216": dict(regular, premium=.12)}, day)[0]
        self.assertFalse(elevated["choices"][0]["ready"])

    def test_no_historical_splice_jump(self):
        history = pd.DataFrame({"fund_core_1000000":[1., .9, 2.]}, index=pd.to_datetime(["2008-01-02","2015-06-01","2017-01-03"]))
        actual = pd.DataFrame({"fund_core_1000000":[1.,1.2]}, index=history.index[1:])
        with patch.object(portfolios, "table", side_effect=[actual,history]), patch.object(portfolios, "LEARNED", set()):
            result = portfolios.history()
        self.assertEqual(len(result),3)
        self.assertAlmostEqual(result.iloc[-1,0],.9*1.2)


class OptionDatesTests(unittest.TestCase):
    def setUp(self):
        self.sample = pd.DataFrame([dict(exchange="SSE", contract_id=str(index), bid=.01, ask=.02,
                                    snapshot_time_bj=stamp, underlying_code="510050", option_type="call",
                                    expiry_date="2027-01-27", strike=3.)
                                    for index,stamp in enumerate(["2026-12-11 14:55:00","2026-12-12 04:07:18",
                                                                 None,"2026-12-10 15:00:00"])])

    def test_mixed_quotes_and_duplicate_archive(self):
        with TemporaryDirectory() as temp, patch.object(sources, "OPTION_CHAIN_DAILY_HISTORY_PATH", Path(temp)/"chain.parquet"):
            self.assertEqual(sources.append_option_chain_daily_history(self.sample, "2026-12-12"), 0)
            for repeat in range(2):
                self.assertEqual(sources.append_option_chain_daily_history(self.sample, "2026-12-11"), 1)
            rows = pd.read_parquet(sources.OPTION_CHAIN_DAILY_HISTORY_PATH)
            self.assertEqual(rows.contract_id.tolist(), ["0"])
            self.assertTrue(sources.sse_option_session(rows.assign(trading_date="2026-12-10")).empty)

    def test_basis_needs_same_date_spot_and_quotes(self):
        with TemporaryDirectory() as temp, patch.object(sources, "PIT_VOL_PATH", Path(temp)/"vol.parquet"):
            pd.DataFrame([dict(underlying_code="510050", trading_date="2026-12-10", close=3.)]).to_parquet(sources.PIT_VOL_PATH)
            with patch.object(hedging, "_build_option_term_structure") as build:
                self.assertEqual(sources.append_option_basis_history(self.sample, "2026-12-11"), 0)
                build.assert_not_called()

    def test_old_quotes_are_inactive(self):
        with patch("invest.modules.data.etf_premium.last_closed_session",return_value="2026-12-11"):
            self.assertTrue(hedging._current_option_chain(date(2026,12,10)).empty)
