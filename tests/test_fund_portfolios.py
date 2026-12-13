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
    def test_weighted_paths_distinguish_report_availability_and_holdings(self):
        stamp = pd.Timestamp("2026-12-01")
        plan = dict(date="2026-12-01", tier=3000000, stocks={"000001": 1.})
        rows = pd.DataFrame([
            dict(scheme="fund_" + variant + "_boost", capital=plan["tier"], date=stamp,
                 code="000001", observed=pd.Timestamp("2026-11-27"), sessions=21, isolated=.15,
                 existing=True, pool=1, taken=1, place=1, promoted=False, changed=True, previous="000002",
                 shared=True, factor=4., capped=False, reports=0, latest=pd.NaT, fund_count=0,
                 window=width, momentum=.035, count_group=3, rank_trend=1, seats=1)
            for variant, width in (("public", 21), ("w126", 126), ("w147", 147))
        ]).set_index(["scheme", "capital", "date"])
        with patch.object(portfolios, "table", return_value=rows):
            for scheme, width in (("fund_public_boost", 21), ("fund_w126_boost", 126), ("fund_w147_boost", 147)):
                summary, notes = portfolios.selection_notes(scheme, plan)
                self.assertIn("较21 日趋势均分版多选 000001", summary)
                self.assertIn("各自模型原持仓", summary)
                self.assertEqual("无符合规则的样本报告" in summary, width == 21)
                self.assertIn(f"{width} 日涨幅 3.50%", notes["000001"])
                self.assertNotIn("只样本基金重仓", notes["000001"])
            rows["reports"], rows["latest"], rows["fund_count"] = 20, pd.Timestamp("2026-04-23"), 2
            summary, notes = portfolios.selection_notes("fund_public_boost", plan)
            self.assertIn("20 份样本报告", summary)
            self.assertIn("2 只样本基金重仓", notes["000001"])
        self.assertNotIn("fund_w147_core", portfolios.CATALOG)
        self.assertNotIn("fund_public_reference", portfolios.CATALOG)

    def test_selection_uses_model_month_and_separates_list_changes(self):
        scheme = "fund_peer_three"
        rows = pd.DataFrame([
            dict(scheme=scheme, capital=amount, date=pd.Timestamp("2026-12-01"),
                 observed=pd.Timestamp("2026-11-27"), code=code, existing=True, sessions=days,
                 isolated=amount/10000000, pool=4, taken=2, place=rank, promoted=rank==1,
                 changed=rank==2, previous="000003")
            for amount in (1000000, 3000000)
            for code, rank, days in (("000001", 1, 21), ("000002", 2, 18))
        ]).set_index(["scheme", "capital", "date"])
        plan = dict(date="2026-12-01", tier=3000000, stocks={"000001": .5, "000002": .5})
        with patch.object(portfolios, "table", return_value=rows):
            summary, notes = portfolios.selection_notes(scheme, plan)
            self.assertIn("多选 000002，少选 000003", summary)
            self.assertIn("0.300", notes["000001"])
            self.assertIn("会落选", notes["000001"])
            self.assertNotIn("原版未入选", notes["000001"])
            self.assertIn("原版未入选", notes["000002"])
            self.assertNotIn("会落选", notes["000002"])
            self.assertIn("有效成交 18/21 日", notes["000002"])
            self.assertIn("缺失按零计", notes["000002"])
            rows.loc[rows.code=="000002", ["taken","sessions"]] = [4, 0]
            _, updated = portfolios.selection_notes(scheme, plan)
            self.assertIn("优先保留模型持仓", updated["000002"])
            self.assertIn("无需比较分值", updated["000002"])
            self.assertIn("不能判断同跌程度", updated["000002"])
            self.assertEqual(portfolios.selection_notes("fund_three", plan), ("", {}))
            for changed in (dict(date="2027-01-04"), dict(stocks={"000003": 1.})):
                notice, empty = portfolios.selection_notes(scheme, {**plan, **changed})
                self.assertIn("待核", notice)
                self.assertEqual(empty, {})
        with patch.object(portfolios, "table", side_effect=portfolios.SignalUnavailable("缺文件")):
            summary, empty = portfolios.selection_notes(scheme, plan)
            self.assertIn("仍按已发布的月度目标换算", summary)
            self.assertEqual(empty, {})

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
