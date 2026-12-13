from datetime import date
from unittest import TestCase
from unittest.mock import patch

from invest.modules.allocation import engine, stock_concise
from invest.modules.allocation.lots import execution_summary
from invest.modules.portfolio import rebalance_diff
from invest.modules.simulation import portfolio_paper


class AllocationLotsTest(TestCase):
    def test_exact_threshold_and_cent_below(self):
        for code, price, target, qty in [
            ("600000", 1.09, 109., 100), ("600000", 1.09, 108.99, 0),
            ("688001", 1.01, 202., 200), ("688001", 1.01, 201.99, 0),
            ("689009", 1.01, 203.01, 201), ("600000", 293.9, 25459.88, 0),
        ]:
            with self.subTest(code=code, target=target):
                self.assertEqual(engine._calc_stock_lots(code, price, target)[:2], (qty, round(qty * price, 2)))
                self.assertEqual(rebalance_diff.calc_target_qty(code, "STOCK", price, target), qty)
                self.assertEqual(portfolio_paper.calc_buy_lots(code, "STOCK", price, target), qty)
        self.assertEqual(engine._calc_stock_lots("688001", None, 1000.)[:2], (0, 0.))
        self.assertEqual(rebalance_diff.calc_buy_qty_for_cash("600000", "STOCK", 1.09, 100, 109.), 0)

    def sample(self):
        day = "2026-12-11"
        def quotes(codes, cutoff, dates, no_volume):
            dates.update({code: day for code in codes if code != "688003"})
            dates["600002"] = "2026-12-10"
            no_volume.add("600004")
            return {"600001": 1.09, "600002": 2., "600004": 3., "600005": 7.}

        items = [dict(code=code, weight=0.2) for code in ("600001", "600002", "688003", "600004", "600005")]
        with patch.object(engine, "_lookup_asof_close", quotes):
            stocks, stamp, _, _ = engine._penetrate_stock_picks(.5, 0., 5000., date.fromisoformat(day), explicit_picks=items)
        summary = execution_summary(5000., [], stocks, stamp, day, .5)
        return dict(as_of=day, stock_weight=.5, stock_picks=stocks, etf_rows=[], rows=[], capital=5000.,
                    execution_summary=summary, has_nn_sleeve=False)

    def test_quote_and_rounding_survive_resize_and_condense(self):
        data = self.sample()
        self.assertEqual({row["target_amount"] for row in data["stock_picks"]}, {500.})
        rows = {row["code"]:row for row in data["stock_picks"]}
        self.assertEqual(rows["600005"]["shortfall"], 200.)
        self.assertEqual(rows["600001"]["unallocated_amount"], 64.)
        self.assertEqual(rows["600004"]["lot_status"], "volume")
        self.assertEqual(rows["600002"]["price_date"], "2026-12-10")
        self.assertIsNone(rows["688003"]["min_lot_amount"])
        self.assertEqual(data["execution_summary"]["stock_short_count"], 1)
        resized = stock_concise.resize_live_allocation(data, 10000.)
        self.assertEqual(resized["execution_summary"]["stock_short_count"], 0)
        for sample in (data, resized, stock_concise.apply_concise_mode_to_allocation(resized, "top5")):
            summary = sample["execution_summary"]
            self.assertEqual(summary["stock_pending_count"], 3)
            self.assertEqual(summary["stock_pending_amount"], sample["capital"] * .3)
            self.assertTrue(all(row["shares"] == 0 for row in sample["stock_picks"] if row["pending_quote"]))
            self.assertEqual(summary["strategic_cash"] + summary["stock_pending_amount"] + summary["stock_rounding"],
                             summary["cash_residual"])

    def test_concentration_counts_only_priced_lots_and_preserves_targets(self):
        sample = self.sample()
        spread = sample["execution_summary"]["stock_concentration"]
        self.assertEqual(spread["target"]["tied"], 5)
        self.assertEqual(spread["target"]["top_five_weight"], .5)
        self.assertEqual(spread["target"]["effective_count"], 5)
        self.assertEqual(spread["reference"]["largest_code"], "600001")
        self.assertEqual(spread["reference"]["effective_count"], 1)
        self.assertEqual(spread["reference"]["largest_amount"], 436.)
        self.assertEqual(spread["reference"]["top_five_weight"], 436. / 5000.)
        small = stock_concise.resize_live_allocation(sample, 100.)
        self.assertIsNone(small["execution_summary"]["stock_concentration"]["reference"])
        self.assertEqual(small["execution_summary"]["stock_concentration"]["target"]["count"], 5)

    def test_concentration_combines_codes_and_reorders_after_rounding(self):
        rows = [dict(code=code, close=price, target_amount=amount, price_date="2026-12-11")
                for code, price, amount in [("600001", 4., 470.), ("600001", 4., 70.), ("600002", 5., 510.),
                                            ("600003", 1., 105.), ("600004", 1., 108.), ("600005", 1., 109.),
                                            ("600006", 1., 60.)]]
        spread = execution_summary(2000., [], rows, None, "2026-12-11", .716)["stock_concentration"]
        self.assertEqual(spread["target"]["largest_code"], "600001")
        self.assertEqual(spread["target"]["count"], 6)
        self.assertEqual(spread["target"]["top_five_amount"], 1372.)
        self.assertEqual(spread["reference"]["largest_code"], "600002")
        self.assertAlmostEqual(spread["reference"]["effective_count"], 1200**2 / 440000)

    def test_pending_positions_keep_their_own_budget(self):
        with patch.object(engine, "compute_live_allocation", return_value=self.sample()):
            basket = portfolio_paper.compute_target_basket("allocation", engine.DEFAULT_SCHEME, 5000., date(2026, 12, 11))
        self.assertEqual(basket["pending_codes"], ["600002", "600004", "688003"])
        self.assertLessEqual(sum(row["qty"] * row["close"] for row in basket["items"]), 1000.)
        self.assertFalse(set(basket["pending_codes"]) & {row["code"] for row in basket["items"]})

    def test_sell_difference_keeps_small_orders_out_of_both_plans(self):
        for code in ("688001", "689009"):
            for held, target, expected in [(201, 200, 0), (300, 250, 0), (350, 180, 0),
                                           (400, 200, 200), (401, 200, 201), (199, 0, 199), (250, 50, 200)]:
                self.assertEqual(portfolio_paper.calc_sell_diff_lots(code, "STOCK", held, target), expected)
                self.assertEqual(rebalance_diff.calc_sell_qty(code, "STOCK", held, target), expected)

    def test_quote_recheck_keeps_valuation_without_reactivating_orders(self):
        day = "2026-12-11"
        target = {"600002": dict(name="测试", instrument_type="STOCK", weight=.5, close=2.,
                                 pending_quote=True, price_date="2026-12-10", quote_reason="旧价待核"),
                  "600001": dict(name="样例", instrument_type="STOCK", weight=.5, close=2., price_date=day)}
        snaps = {code: dict(close=2., is_suspended=False, price_date=row["price_date"]) for code, row in target.items()}
        for qty in (0, 100, 5000):
            plan = rebalance_diff.compute_rebalance_plan(
                holdings={"600002": qty}, current_cash=10000., target_items=target,
                market_snapshots=snaps, meta_map=target, as_of=day,
            )
            self.assertFalse(any(order["code"]=="600002" for order in plan["buy_orders"] + plan["sell_orders"]))
            self.assertEqual(plan["unexecutable_items"][0]["market_value"], qty * 2.)
            self.assertLessEqual(sum(order["trade_amount"] for order in plan["buy_orders"]), (10000. + 2*qty) * .5)

    def test_hong_kong_calendar_and_zero_target(self):
        stocks = [dict(code="00001", lot_size=500, target_amount=5000., price_date="2026-12-24", close=10.)]
        result = execution_summary(5000., [], stocks, "2026-12-24", "2026-12-25", 1.)
        self.assertEqual(result["stock_actual_amount"], 5000.)
        self.assertIn("历史估值", stocks[0]["note"])
        self.assertEqual(engine._calc_stock_lots("688001", None, 0.)[0], 0)

    def test_frozen_value_above_sleeve_blocks_further_purchases(self):
        day = "2026-12-11"
        targets = {code: dict(code=code, name=code, instrument_type="STOCK", weight=.25, total_weight=.25,
                              close=2., pending_quote=code=="600002", price_date=day, sources=[], shares=3700)
                   for code in ("600001", "600002")}
        data = dict(stock_weight=.5, stock_picks=list(targets.values()), etf_rows=[], has_nn_sleeve=False)
        with patch.object(engine, "compute_live_allocation", return_value=data):
            basket = portfolio_paper.compute_target_basket("allocation", engine.DEFAULT_SCHEME, 30000.,
                                                          date.fromisoformat(day), {"600002"}, {"600002":20000.})
        self.assertFalse(basket["items"])
        for rotate in (False, True):
            plan = rebalance_diff.compute_rebalance_plan(
                holdings={"600002":10000}, current_cash=10000., target_items=targets, rotate_stocks=rotate,
                market_snapshots=targets, meta_map=targets, as_of=day,
            )
            self.assertFalse(plan["buy_orders"] or plan["sell_orders"])
