from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

from fastapi import HTTPException

from invest.app.pages import mobile_fusion
from invest.modules.portfolio import cash_release


class ReleasePlanTest(TestCase):
    def setUp(self):
        self.session = "2026-12-11"
        self.accounts = [
            dict(account_id="甲", cash=1000., holdings={"600000": 1000, "510300": 2000}),
            dict(account_id="乙", cash=500., holdings={"600000": 800}, sellable_holdings={"600000": 300}),
        ]
        self.assets = {"600000": ("浦发", "STOCK", 10.), "510300": ("沪深", "ETF", 5.),
                       "688111": ("科创", "STOCK", 20.), "F": ("基金", "OTC_FUND", 1.2)}

    def preview(self, **kwargs):
        quotes = {code: dict(close=value[2], price_date=self.session) for code, value in self.assets.items()}
        metadata = {code: dict(code=code, name=value[0], instrument_type=value[1]) for code, value in self.assets.items()}
        result = cash_release.preview(self.accounts, quotes, metadata, "2026-12-11", "2026-12-14", **kwargs)
        self.assertAlmostEqual(result["market"] + result["cash"],
                               result["market_after"] + result["cash_after"] + result["fees"], places=2)
        self.assertAlmostEqual(sum(item["cash_after"] for item in result["accounts"]), result["cash_after"], places=2)
        for row in result["orders"]:
            self.assertLessEqual(row["trade_qty"], row["sellable_qty"])
            self.assertEqual(row["after_qty"], row["held_qty"] - row["trade_qty"])
        return result

    def test_proportion_is_per_holding_and_per_account(self):
        result = self.preview(fraction=.5)
        self.assertEqual([row["trade_qty"] for row in result["orders"]], [500, 1000, 300])
        self.assertEqual(result["gross"], 13000.)
        self.assertEqual(result["skipped"][0]["held"], 500)
        self.assertEqual(self.accounts[0]["holdings"]["600000"], 1000)

    def test_amount_uses_cash_then_sells_and_reports_gap(self):
        self.assertEqual(self.preview(amount=1500.)["orders"], [])
        small = self.preview(amount=1501.)
        self.assertEqual([row["trade_qty"] for row in small["orders"]], [100])
        self.assertEqual(small["orders"][0]["code"], "510300")
        for amount in (4300., 7600., 18000.):
            result = self.preview(amount=amount)
            self.assertLessEqual(amount, result["cash_after"])
            self.assertLess(result["cash_after"] - amount, 1000.)
        all_assets = self.preview(amount=50000.)
        self.assertGreater(all_assets["shortfall"], 0)
        self.assertEqual(all_assets["gross"], 23000.)

    def test_partial_and_full_sales_obey_lots_and_fee(self):
        self.accounts = [dict(account_id="甲", cash=0., holdings={"688111": 625, "F": Decimal("1000.50")},
                              lots_by_code={"F": [dict(acquired_date="2026-12-10", sellable_from="2026-12-11",
                                                       qty=Decimal("1000.50"))]})]
        half = self.preview(fraction=.5)
        self.assertEqual(half["orders"][0]["trade_qty"], 312)
        self.assertEqual(half["orders"][1]["trade_qty"], Decimal("500.25"))
        self.assertEqual(half["orders"][1]["fee"], 9.)
        self.assertEqual(half["unsettled"], 591.3)
        self.assertGreaterEqual(self.preview(amount=12000.)["cash_after"], 12000.)
        self.assertEqual(self.preview(fraction=1)["market_after"], 0)

    def test_two_small_lots_cover_gap_without_a_large_sale(self):
        self.assets["600000"] = ("高价股", "STOCK", 1000.)
        self.assets["510500"] = ("中证", "ETF", 5.)
        self.accounts = [dict(account_id="甲", cash=0., holdings={"600000":100, "510300":100, "510500":100})]
        result = self.preview(amount=999.80)
        self.assertEqual([item["code"] for item in result["orders"]], ["510300", "510500"])
        self.assertEqual(result["net"], 999.8)
        self.assertEqual(result["sale_excess"], 0.)
        self.assertEqual(result["fees_min5"], 10.)

    def test_high_minimum_reports_net_excess_and_shortfall_separately(self):
        self.assets["600000"] = ("高价股", "STOCK", 1500.)
        self.accounts = [dict(account_id="甲", cash=10000., holdings={"600000":200})]
        result = self.preview(amount=12000.)
        self.assertEqual(result["sale_needed"], 2000.)
        self.assertEqual(result["sale_excess"], 147880.)
        self.assertEqual(result["orders"][0]["min_sale_gross"], 150000.)
        self.assertEqual(result["shortfall"], 0.)

    def test_deficits_are_explicit_in_each_account(self):
        self.accounts[0]["cash"] = -20000.
        self.accounts[1]["cash"] = 30000.
        result = self.preview(amount=30000.)
        first, second = result["accounts"]
        self.assertEqual(first["cover_needed"], second["cover_other"])
        self.assertEqual(first["available_after_cover"], 0.)
        self.assertEqual(second["available_after_cover"], result["cash_after"])

    def test_stale_fund_keeps_value_and_units_outside_cash(self):
        self.session = "2026-10-01"
        self.accounts = [dict(account_id="甲", cash=0., holdings={"F":Decimal("15000.50")})]
        result = self.preview(amount=10000.)
        self.assertEqual(result["orders"], [])
        self.assertEqual(result["shortfall"], 10000.)
        self.assertEqual(result["skipped"][0]["market_value"], 18000.60)
        self.assertEqual(result["skipped"][0]["held"], Decimal("15000.50"))

    def test_stale_price_kept_for_valuation_only(self):
        self.session = "2026-12-10"
        result = self.preview(amount=10000.)
        self.assertEqual(result["orders"], [])
        self.assertEqual(result["shortfall"], 8500.)
        self.assertEqual(result["market"], 28000.)
        self.assertEqual(len(result["skipped"]), 3)

    def test_single_account_route_and_invalid_inputs(self):
        with patch.object(mobile_fusion, "_real_accounts", return_value=[dict(account_id="A", name="甲")]), \
                patch.object(cash_release, "plan", return_value={"orders":[]}) as simulate:
            mobile_fusion.mobile_cash_release(account="甲", amount=15000., device={})
            simulate.assert_called_once_with("A", fraction=None, amount=15000.)
            with self.assertRaises(HTTPException):
                mobile_fusion.mobile_cash_release(account="失效账户", amount=15000., device={})
        for args in ({}, {"fraction":0}, {"fraction":1.1}, {"amount":-10}, {"amount":1,"fraction":.1}):
            with self.assertRaises(ValueError):
                self.preview(**args)
