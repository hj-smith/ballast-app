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
        limited = self.preview(amount=12000., allow_excess=False)
        self.assertEqual(limited["orders"], [])
        self.assertEqual(limited["shortfall"], 2000.)

    def test_commission_selection_changes_the_search_for_a_covering_lot(self):
        self.accounts = [dict(account_id="甲", cash=0., holdings={"510300":500})]
        proportional = self.preview(amount=499.90)
        covered = self.preview(amount=499.90, min5=True)
        capped = self.preview(amount=499.90, min5=True, allow_excess=False)
        self.assertEqual([item["orders"][0]["trade_qty"] for item in (proportional,covered,capped)], [100,200,100])
        self.assertEqual([item["net"] for item in (proportional,covered,capped)], [499.90,995.,495.])
        self.assertEqual((covered["fees"],covered["sale_excess"],capped["shortfall"]), (5.,495.1,4.9))
        self.assertEqual(self.preview(amount=995., min5=True, allow_excess=False)["shortfall"], 0.)

    def test_minimum_commission_is_per_account_and_excludes_tax(self):
        self.accounts = [dict(account_id=name,cash=0.,holdings={"600000":100,"510300":100}) for name in ("甲","乙")]
        result = self.preview(fraction=1, min5=True)
        self.assertEqual(result["fees"], 21.)
        self.assertEqual(result["net"], 2979.)
        self.assertEqual([item["commission"] for item in result["orders"]], [5.]*4)
        self.assertEqual([item["stamp_duty"] for item in result["orders"]], [.5,0.,.5,0.])
        limited = self.preview(amount=999.80, min5=True, allow_excess=False)
        self.assertLessEqual(limited["net"], 999.80)
        self.assertEqual(limited["sale_excess"], 0.)

    def test_combines_two_smaller_lots_instead_of_committing_the_largest(self):
        self.assets["510300"] = ("甲基金", "ETF", 6.05)
        self.assets["510500"] = ("乙基金", "ETF", 5.05)
        self.assets["510880"] = ("丙基金", "ETF", 5.05)
        for holdings in ([{"510300":100,"510500":100,"510880":100}], [{"510300":100,"510500":100},{"510880":100}]):
            self.accounts = [dict(account_id=str(index),cash=0.,holdings=group) for index,group in enumerate(holdings)]
            for allow in (False,True):
                result = self.preview(amount=1000.,min5=True,allow_excess=allow)
                self.assertEqual(result["net"],1000.)
                self.assertEqual(result["fees"],10.)
                self.assertTrue(result["closest_net"])
                self.assertEqual({order["code"] for order in result["orders"]},{"510500","510880"})

    def test_capped_net_uses_multiple_lots_of_the_same_stock(self):
        self.assets["600000"] = ("股票", "STOCK", 300.31)
        self.assets["510300"] = ("基金", "ETF", 369.828)
        self.accounts = [dict(account_id="甲",cash=0.,holdings={"510300":1000,"600000":200})]
        capped = self.preview(amount=100021.32, allow_excess=False)
        self.assertEqual(capped["shortfall"],3031.97)
        self.assertEqual({order["code"]:order["trade_qty"] for order in capped["orders"]},
                         {"600000":200,"510300":100})

    def test_minimum_never_applies_to_a_fund_or_forces_a_negative_sale(self):
        self.accounts = [dict(account_id="甲",cash=0.,holdings={"510300":1,"F":Decimal("30.25")})]
        for options in (dict(fraction=1),dict(amount=500)):
            result = self.preview(min5=True,**options)
            self.assertEqual(result["net"], 36.3)
            self.assertEqual(result["fees"], 0.)
            self.assertEqual(result["skipped"][0]["code"], "510300")
            self.assertEqual(len(result["orders"]), 1)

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

    def test_decimal_and_numeric_fund_lots_have_the_same_estimate(self):
        for units in (1000.5,Decimal("1000.50")):
            self.accounts = [dict(account_id="甲",cash=Decimal("0.00"),holdings={"F":units},
                                  lots_by_code={"F":[dict(qty=units,acquired_date="2026-12-10",sellable_from="2026-12-11")]})]
            self.assertEqual(self.preview(fraction=.5,min5=True)["net"],591.3)
            capped = self.preview(amount=500.,allow_excess=False,min5=True)
            self.assertLessEqual(capped["net"],500.)
            self.assertLess(capped["shortfall"],.02)

    def test_gold_and_fund_fractional_lots_can_fill_a_gap_together(self):
        self.assets["G"] = ("积存金","GOLD_ACCUM",600.)
        self.assets["F"] = ("场外基金","OTC_FUND",10.)
        self.accounts = [dict(account_id="甲",cash=0.,holdings={"G":.01,"F":1.})]
        for allow in (False,True):
            result = self.preview(amount=.34,allow_excess=allow)
            self.assertEqual(result["net"],.34)
            self.assertEqual(result["exchange_net"],0.)
            self.assertEqual(result["unsettled"],.34)
            self.assertEqual(result["before_redemption_gap"],.34)
            self.assertEqual(result["shortfall"],0.)
            self.assertEqual({row["code"]:row["trade_qty"] for row in result["orders"]},
                             {"G":Decimal(".0004"),"F":Decimal(".01")})

    def test_pending_redemption_is_separate_from_settled_market_sales(self):
        self.assets["F"] = ("场外基金","OTC_FUND",2.)
        self.accounts = [dict(account_id="甲",cash=120.,holdings={"F":100.}),
                         dict(account_id="乙",cash=-20.,holdings={"510300":100})]
        result = self.preview(amount=650.)
        self.assertEqual(result["sale_needed"],550.)
        self.assertEqual(result["exchange_net"],499.9)
        self.assertEqual(result["before_redemption_gap"],50.1)
        self.assertEqual(result["shortfall"],0.)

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
            simulate.assert_called_once_with("A", fraction=None, amount=15000., min5=False, allow_excess=True)
            mobile_fusion.mobile_cash_release(account="甲", amount=15000., device={}, min5=True, allow_excess=False)
            simulate.assert_called_with("A", fraction=None, amount=15000., min5=True, allow_excess=False)
            with self.assertRaises(HTTPException):
                mobile_fusion.mobile_cash_release(account="失效账户", amount=15000., device={})
        for args in ({}, {"fraction":0}, {"fraction":1.1}, {"amount":-10}, {"amount":1,"fraction":.1}):
            with self.assertRaises(ValueError):
                self.preview(**args)
