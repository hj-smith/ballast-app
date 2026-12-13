import csv
import io
import unittest
from decimal import Decimal
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from invest.app.pages import mobile_fusion, rebalance
from invest.modules.portfolio import rebalance_diff as engine
from invest.modules.portfolio import staged_rebalance as staged


class RebalanceDefaultsTest(unittest.TestCase):
    def setUp(self):
        accounts = [{"account_id": "A", "name": "账户甲"}]
        self.enterContext(patch.object(mobile_fusion, "_real_accounts", return_value=accounts))
        self.enterContext(patch.object(engine, "list_account_sources", return_value={
            "real_accounts": accounts, "sim_accounts": [],
        }))
        self.enterContext(patch.object(engine, "load_account_holdings_by_account", return_value={
            "accounts": [{"account_id": "A", "cash": 1000000, "holdings": {}}],
            "warnings": [], "label": "测试账户",
        }))
        codes = [str(600000 + index) for index in range(20)]
        items = {code: dict(name=code, code=code, weight=.05, instrument_type="STOCK", close=10.)
                 for code in codes}
        self.enterContext(patch.object(engine, "build_target_weights", return_value={
            "targets": items, "as_of": "2026-12-11", "strategy_meta": {"name": "测试"},
            "strategy_key": engine.DEFAULT_STRATEGY, "strategy_note": "", "is_band_scheme": False,
            "band_pct": None,
        }))
        self.enterContext(patch.object(engine, "fetch_market_snapshots", return_value=(
            {code: {"close": 10.} for code in codes}, "2026-12-11")))
        self.enterContext(patch.object(engine, "_load_security_maps", return_value=(items, {}, {})))
        self.enterContext(patch.object(engine, "fetch_fund_realtime_limits", return_value={}))
        self.enterContext(patch.object(engine, "next_trading_day", return_value=engine.date(2026, 12, 14)))

    def test_no_choice_uses_same_full_target(self):
        for plan in (engine.generate_rebalance_plan(), rebalance.rebalance_plan_api(),
                     mobile_fusion.mobile_rebalance(device={})):
            self.assertTrue(plan["rotate_stocks"])
            self.assertEqual((plan["tranches"], plan["keep_cap"], plan["max_stocks"]), (1, 0, 0))
            self.assertIsNone(plan["tranche_info"])
            self.assertEqual(len(plan["buy_orders"]), 20)

    def test_manual_options_apply_independently(self):
        single = mobile_fusion.mobile_rebalance(account="账户甲", max_stocks=15, device={})
        self.assertEqual(single["source_id"], "A")
        self.assertEqual(len(single["buy_orders"]), 15)
        self.assertEqual(single["tranches"], 1)
        split = mobile_fusion.mobile_rebalance(keep_cap=.4, tranches=4, device={})
        self.assertEqual(split["tranche_info"]["tranches"], 4)
        self.assertEqual(split["keep_cap"], .4)
        self.assertEqual(split["max_stocks"], 0)
        keep = mobile_fusion.mobile_rebalance(rotate_stocks=False, device={})
        self.assertFalse(keep["rotate_stocks"])
        incremental = mobile_fusion.mobile_rebalance(incremental_only=True, extra_cash=10000, tranches=4, device={})
        self.assertEqual(incremental["tranches"], 1)
        self.assertFalse(incremental["sell_orders"])

    def test_cash_reserve_applies_to_single_incremental_and_split_plans(self):
        for options in ({}, {"tranches": 3}, {"incremental_only": True, "extra_cash": 10000.}):
            result = mobile_fusion.mobile_rebalance(reserve_ratio=.25, device={}, **options)
            summary = result["totals"]
            self.assertEqual(result["reserve_amount"], summary["post_deposit_assets"] * .25)
            self.assertGreaterEqual(summary["ending_cash"], result["reserve_amount"])
            self.assertEqual(result["reserve_shortfall"], 0)
            self.assertTrue(summary["cash_conserved"])
        self.assertEqual(mobile_fusion.mobile_rebalance(reserve_ratio=1, device={})["buy_orders"], [])
        self.assertEqual(mobile_fusion.mobile_rebalance(device={})["reserve_amount"], 0)
        with self.assertRaises(HTTPException):
            mobile_fusion.mobile_rebalance(reserve_ratio=1.2, device={})

    def test_cash_reserve_retains_scheme_cash_and_applies_each_stage(self):
        target = engine.build_target_weights.return_value
        for asset in target["targets"].values():
            asset["weight"] = .04
        plan = mobile_fusion.mobile_rebalance(reserve_ratio=.25, device={})
        self.assertGreaterEqual(plan["totals"]["ending_cash"], 400000)
        for optimizer in ("linear","convex"):
            staged_plan = mobile_fusion.mobile_staged_rebalance(
                reserve_ratio=.25, device={}, stages=3, monthly_cash=2000, max_turnover_per_stage=.8, optimizer=optimizer)
            self.assertEqual(staged_plan["reserve_ratio"], .25)
            self.assertEqual(staged_plan["stages"][0]["reserve_amount"], 250500.)
            for stage in staged_plan["stages"]:
                self.assertGreaterEqual(stage["cash_end"], stage["reserve_amount"])

    def test_reserve_uses_the_net_of_fees_without_rebuying(self):
        assets = {"510300":dict(code="510300", name="沪深", instrument_type="ETF", sleeve="STOCK", close=4., weight=.6),
                  "511010":dict(code="511010", name="国债", instrument_type="ETF", sleeve="BOND", close=100., weight=.4)}
        engine.build_target_weights.return_value["targets"] = assets
        engine._load_security_maps.return_value = (assets, {}, {})
        engine.fetch_market_snapshots.return_value = ({code:{"close":item["close"]} for code,item in assets.items()}, "2026-12-11")
        account = dict(account_id="A", cash=0., holdings={"510300":15000, "511010":400})
        engine.load_account_holdings_by_account.return_value["accounts"] = [account]
        result = engine.generate_rebalance_plan(reserve_ratio=.3)
        summary = result["summary"]
        self.assertTrue(summary["cash_conserved"])
        self.assertEqual(result["reserve_shortfall"], 0.)
        self.assertGreaterEqual(summary["ending_cash"], 30000.)
        self.assertLess(summary["ending_cash"], 30400.)
        self.assertFalse(result["buy_orders"])
        self.assertEqual(len({item["code"] for item in result["sell_orders"]}), len(result["sell_orders"]))
        self.assertAlmostEqual(summary["ending_cash"], sum(item["cash_impact"] for item in result["sell_orders"]))

    def test_stages_respect_locked_shares_in_single_and_multiple_accounts(self):
        for asset in engine.build_target_weights.return_value["targets"].values():
            asset["weight"] = .04
        locked = dict(account_id="B", cash=0., holdings={"600000":10000}, sellable_holdings={"600000":0})
        for accounts in ([locked], [dict(account_id="A", cash=10000., holdings={}), locked]):
            engine.load_account_holdings_by_account.return_value["accounts"] = accounts
            for optimizer in ("linear", "convex"):
                result = mobile_fusion.mobile_staged_rebalance(
                    device={}, stages=3, reserve_ratio=.25, optimizer=optimizer)
                stages = [stage for stage in result["stages"] if stage["account"] == "B"]
                self.assertEqual(len(stages), 3)
                for stage in stages:
                    self.assertEqual(stage["sells"], [])
                    self.assertEqual(stage["cash_end"], 0.)
                    self.assertEqual(stage["reserve_shortfall"], 25000.)

    def test_stages_release_only_dated_lots_once(self):
        first = engine.date(2026, 12, 14)
        account = dict(qty=1000, sellable_qty=200, instrument_type="STOCK",
                       lots=[dict(qty=300, sellable_from="2027-01-11")])
        position, = staged._holding_lots(account, first)
        self.assertEqual(staged._available_qty(position, first), 200)
        position["qty"] -= 200
        self.assertEqual(staged._available_qty(position, first), 0)
        self.assertEqual(staged._available_qty(position, engine.date(2027, 1, 12)), 300)

    def test_unknown_source_or_strategy_does_not_change_target(self):
        for options in ({"account": "未知"}, {"scheme": "missing"}):
            with self.assertRaises(HTTPException) as caught:
                mobile_fusion.mobile_rebalance(**options, device={})
            self.assertEqual(caught.exception.status_code, 422)
        with self.assertRaises(HTTPException):
            rebalance.rebalance_plan_api(strategy="missing")

    def test_small_account_uses_requested_limit_if_round_lots_fit(self):
        with patch.object(engine, "load_account_holdings_by_account", return_value={
            "accounts": [{"account_id": "A", "cash": 60000, "holdings": {}}],
            "warnings": [], "label": "测试账户",
        }):
            plan = mobile_fusion.mobile_rebalance(account="账户甲", max_stocks=15, device={})
        self.assertEqual(len(plan["buy_orders"]), 15)
        self.assertTrue(all(order["qty"] >= 100 for order in plan["buy_orders"]))

    def test_selection_survives_api_and_export(self):
        with self.assertRaises(HTTPException) as invalid:
            rebalance.rebalance_plan_api(concise="missing")
        self.assertEqual(invalid.exception.status_code, 422)
        plan = rebalance.rebalance_plan_api(concise="top8")
        self.assertEqual(plan["concise"], "top8")
        self.assertIn("concise=top8", rebalance._export_query_url(plan))
        self.assertIn("精选 8 股", rebalance._build_csv_response(plan).body.decode("utf-8-sig"))
        self.assertEqual(engine.build_target_weights.call_args.kwargs["concise"], "top8")
        self.assertEqual(mobile_fusion.mobile_rebalance(concise="top8", device={})["concise"], "top8")
        self.assertEqual(engine.build_target_weights.call_args.kwargs["concise"], "top8")

    def test_stages_keep_requested_budget_and_cash(self):
        for limit in (0., .02, .125, .5):
            result = rebalance.rebalance_staged_api(source_mode="manual", manual_cash=1000000.,
                max_turnover_per_stage=limit, stages=3, optimizer="linear", concise="top8")
            account, = result["results"]
            cash = 1000000.
            for stage in account["stages"]:
                self.assertEqual(stage["cash_start"], cash)
                self.assertLessEqual(stage["turnover"], limit)
                cash = round(cash + stage["sell_proceeds"] - stage["buy_spend"], 2)
                self.assertEqual(stage["cash_end"], cash)
                self.assertEqual(stage["stock_list"], "精选 8 股")
                self.assertAlmostEqual(sum(stage["sleeve_gaps"].values()), stage["noncash_gap"])
                self.assertEqual(stage["noncash_gap"], cash)
            if not limit:
                self.assertEqual(cash, 1000000.)
            if limit == .125:
                self.assertGreater(cash, 620000.)

    def test_stock_alignment_without_sleeve_gap(self):
        first = dict(code="600001", name="旧股", instrument_type="STOCK", sleeve="STOCK", price=10.)
        second = dict(first, code="600002", name="新股")
        plan = staged.build_staged_rebalance_plan(
            [dict(first, qty=3500, market_value=35000), dict(first, qty=1500, market_value=15000)],
            50000, target_assets=[dict(first, weight=.25), dict(second, weight=.25)],
            stages=3, optimizer="linear", incremental_only=True)
        for stage in plan["stages"]:
            self.assertEqual(stage["noncash_gap"], 0.)
            self.assertFalse(stage["buys"] or stage["sells"])
            match = stage["stock_alignment"]
            self.assertEqual((match["shortfall"], match["excess"], match["offset"]), (25000., 25000., 25000.))
            self.assertEqual({row["code"]: row["difference"] for row in match["rows"]},
                             {"600001": -25000., "600002": 25000.})
        exported = list(csv.DictReader(io.StringIO(staged.export_staged_csv(plan).lstrip("\ufeff"))))
        self.assertEqual(len(exported), 3)
        self.assertEqual(exported[0]["stock_offset"], "25000.0")
        self.assertIn("600002 目标25000.00 差+25000.00", exported[0]["stock_comparison"])

    def test_stock_alignment_uses_account_budget_and_cents(self):
        assets = [dict(code=str(600001+index), instrument_type="STOCK", sleeve="STOCK", price=10., weight=.25)
                  for index in range(3)]
        plan = staged.build_staged_rebalance_plan(
            [], 100000, target_assets=assets, sleeve_budgets={"STOCK": 10000., "CASH": 90000.},
            max_turnover_per_stage=0, stages=1, optimizer="linear")
        match = plan["stages"][0]["stock_alignment"]
        self.assertEqual(match["shortfall"], 10000.)
        self.assertEqual(match["offset"], 0.)
        self.assertEqual(sorted(row["target"] for row in match["rows"]), [3333.33, 3333.33, 3333.34])

    def test_stock_alignment_keeps_missing_values_distinct_from_zero(self):
        asset = dict(code="600001", instrument_type="STOCK", name="缺行情", sleeve="STOCK", weight=.4, price=None)
        second = dict(asset, code="600002", price=10., pending_quote=True)
        plan = staged.build_staged_rebalance_plan([dict(asset, qty=2000, market_value=None)], 100000,
            target_assets=[asset, second], stages=1, optimizer="linear")
        stage = plan["stages"][0]
        self.assertFalse(stage["buys"])
        match = stage["stock_alignment"]
        self.assertTrue(match["partial"])
        rows = {row["code"]: row for row in match["rows"]}
        self.assertTrue(all(row["pending"] for row in rows.values()))
        self.assertIsNone(rows["600001"]["value"])
        self.assertIsNone(rows["600001"]["difference"])
        self.assertEqual(rows["600002"]["target"], 40000.)
        self.assertEqual(match["shortfall"], 40000.)

    def test_stock_alignment_retains_unquoted_target_from_allocation(self):
        sample = dict(rows=[dict(weight=.5, group="CN_EQ", is_stock_sleeve=True)],
                      stock_picks=[dict(code="600001", name="待核", close=None, total_weight=.5)])
        with patch.object(staged, "_allocation", return_value=sample):
            plan = staged.build_staged_rebalance_plan([], 20000., stages=1, optimizer="linear")
        stage = plan["stages"][0]
        self.assertFalse(stage["buys"])
        self.assertEqual(stage["stock_alignment"]["shortfall"], 10000.)
        self.assertTrue(stage["stock_alignment"]["rows"][0]["pending"])

    def test_staged_stock_valuation_requires_same_day(self):
        asset = dict(code="600001", name="甲", instrument_type="STOCK", sleeve="STOCK", price=10., weight=.2)
        position = dict(asset, market_value=None, qty=2000)
        for date, expected in [(None, False), ("2026-12-10", False), ("2026-12-11", True)]:
            with patch.object(staged, "last_closed_session", return_value="2026-12-11"):
                plan = staged.build_staged_rebalance_plan([position], 80000., target_assets=[dict(asset,price_date=date)],
                                                          stages=1, optimizer="linear")
            stage = plan["stages"][0]
            self.assertFalse(stage["buys"] or stage["sells"])
            self.assertEqual(stage["valued_from_target"], ["600001"] if expected else [])
            self.assertEqual(stage["stock_alignment"]["partial"], not expected)
            self.assertEqual(bool(stage["quote_previews"]), not expected)

    def test_staged_direct_allocation_values_known_quantity_before_sizing(self):
        asset = dict(code="600001", name="甲", price_date="2026-12-11", close=10., total_weight=.2)
        sample = dict(rows=[dict(weight=.4, group="CN_EQ", is_stock_sleeve=True)],
                      stock_picks=[asset, dict(asset, code="600002", close=301.)])
        holding = dict(code="600001", instrument_type="STOCK", qty=2000, market_value=None)
        with patch.object(staged, "_allocation", return_value=sample) as compute, \
                patch.object(staged, "last_closed_session", return_value="2026-12-11"):
            plan = staged.build_staged_rebalance_plan([holding], 80000., stages=1, optimizer="linear")
        self.assertEqual(compute.call_args.args[1], 100000.)
        stage = plan["stages"][0]
        self.assertEqual(stage["valued_from_target"], ["600001"])
        self.assertFalse(stage["buys"])
        row, = stage["stock_alignment"]["rows"]
        self.assertEqual(row["target"], 20000.)
        self.assertIn("30,100.00", row["reason"])
        self.assertIn("不足一手", staged.export_staged_csv(plan))

    def test_staged_estimates_normalize_quote_dates_and_flag_unknown_instruments(self):
        asset = dict(code="600001", name="甲", instrument_type="STOCK", sleeve="STOCK", price=10., weight=.2)
        position = dict(asset, qty=2000, market_value=None)
        with patch.object(staged, "last_closed_session", return_value="2026-12-11"):
            for day in ("20261211", staged.pd.Timestamp("2026-12-11"), "2026-12-10T17:00:00Z"):
                plan = staged.build_staged_rebalance_plan([position], 80000., target_assets=[dict(asset, price_date=day)],
                                                           stages=1, optimizer="linear")
                self.assertEqual(plan["stages"][0]["valued_from_target"], ["600001"])
        undefined = {key: value for key, value in asset.items() if key != "instrument_type"}
        for targets,held in [([undefined], []), ([asset], [dict(position, instrument_type=None)])]:
            plan = staged.build_staged_rebalance_plan(held, 80000., target_assets=targets, stages=1, optimizer="linear")
            stage = plan["stages"][0]
            self.assertFalse(stage["buys"])
            self.assertTrue(stage["stock_alignment"]["rows"][0]["pending"])
            self.assertIn("类型待核", stage["quote_previews"][0]["reason"])

    def test_staged_same_stock_target_merges_before_buys(self):
        first = dict(code="600001", name="甲", instrument_type="STOCK", sleeve="STOCK", price=10., weight=.2)
        second = dict(first, code="600002")
        holding = dict(first, qty=500, market_value=5000.)
        def preview(assets):
            return staged.build_staged_rebalance_plan([holding], 95000., target_assets=assets,
                                                       stages=3, optimizer="linear")["stages"]
        split = [dict(first, weight=.1), second, dict(first, weight=.1)]
        self.assertEqual(preview(split), preview([first, second]))
        split[-1]["price"] = 11.
        for stage in preview(split):
            self.assertNotIn("600001", [order["code"] for order in stage["buys"]])

    def test_staged_stock_buys_only_fill_remaining_gaps(self):
        first = dict(code="600001", name="甲", instrument_type="STOCK", sleeve="STOCK", price=10., weight=.2)
        second = dict(first, code="600002", name="乙")
        plan = staged.build_staged_rebalance_plan([dict(first, market_value=30000, qty=3000)], 70000.,
                                                  target_assets=[first,second], stages=1, optimizer="linear")
        stage = plan["stages"][0]
        self.assertEqual([row["code"] for row in stage["buys"]], ["600002"])
        self.assertEqual(stage["buys"][0]["amount"], 9000.)
        differences = {row["code"]: row["difference"] for row in stage["stock_alignment"]["rows"]}
        self.assertEqual(differences, {"600001": -10000.54, "600002": 10999.46})

    def test_staged_stock_sales_prioritize_excluded_then_surplus(self):
        first = dict(code="600001", name="甲", instrument_type="STOCK", sleeve="STOCK", price=10., weight=.2)
        second = dict(first, code="600002", name="乙")
        outside = dict(first, code="600003", name="丙", market_value=25000, qty=2500)
        plan = staged.build_staged_rebalance_plan([dict(first, market_value=30000, qty=3000), outside], 45000.,
                                                  target_assets=[first,second], stages=1, optimizer="linear")
        self.assertEqual([(row["code"], row["amount"]) for row in plan["stages"][0]["sells"]], [("600003",15000.)])
        frozen = staged.build_staged_rebalance_plan(
            [dict(first, market_value=30000, qty=3000), dict(outside,is_suspended=True)], 45000.,
            target_assets=[first,second], stages=1, optimizer="linear")
        self.assertEqual([(row["code"], row["amount"]) for row in frozen["stages"][0]["sells"]], [("600001",10000.)])

    def test_stock_limit_preserves_selection_order(self):
        selected = engine.build_target_weights.return_value["targets"]
        for rank, item in enumerate(reversed(list(selected.values()))):
            item["selection_rank"] = rank
        limited = mobile_fusion.mobile_rebalance(account="账户甲", concise="top30", max_stocks=15, device={})
        self.assertEqual({item["code"] for item in limited["buy_orders"]}, set(list(selected)[-15:]))

    def test_mobile_legacy_prefill_requires_disambiguation(self):
        query = b"account=&scheme=dual_track_5050_v2&extra_cash=0&incremental_only=false&rotate_stocks=true&tranches=4&keep_cap=0.4&max_stocks=15"
        options = dict(device={"id":"phone"}, tranches=4, keep_cap=.4, max_stocks=15,
                       request=Request({"type":"http", "query_string":query}))
        with self.assertRaises(HTTPException) as caught:
            mobile_fusion.mobile_rebalance(**options)
        self.assertEqual(caught.exception.status_code, 422)
        manual = mobile_fusion.mobile_rebalance(device={"id":"phone"}, tranches=4,
                                                request=Request({"type":"http", "query_string":b"tranches=4"}))
        self.assertEqual(manual["tranches"], 4)
        for explicit, expected in ((True, (4,.4,15)), (False, (1,0,0))):
            plan = mobile_fusion.mobile_rebalance(**options, explicit_choices=explicit)
            self.assertEqual((plan["tranches"], plan["keep_cap"], plan["max_stocks"]), expected)

    def test_pooled_withdrawal_uses_cash_rich_account_once(self):
        accounts = [dict(account_id="A", cash=100, holdings={}), dict(account_id="B", cash=10000, holdings={})]
        with patch.object(engine, "load_account_holdings_by_account", return_value={
                "accounts":accounts, "warnings":[], "label":"测试"}):
            plan = rebalance.rebalance_plan_api(extra_cash=-2000)
        self.assertEqual(plan["summary"]["current_cash"], 10100)
        self.assertEqual(plan["settlement"]["cash_before_sales"], 8100)
        self.assertEqual([item["opening_cash"] for item in plan["settlement"]["account_cash"]], [100, 8000])

    def test_short_holding_fee_is_assessed_on_actual_selling_account(self):
        accounts = []
        for name, amount, acquired in (("A", 60000, "2026-12-11"), ("B", 40000, "2026-11-01")):
            lots = [dict(acquired_date=acquired, sellable_from=acquired, qty=Decimal(amount))]
            accounts.append(dict(account_id=name, cash=0, holdings={"110001":Decimal(amount)},
                                 lots_by_code={"110001":lots}))
        stock = dict(code="600000", name="股票", weight=1., instrument_type="STOCK", close=1.)
        fund = dict(code="110001", name="股票基金", instrument_type="OTC_FUND", sleeve="STOCK", board_label="场外基金")
        for cap, expected in ((.4,[59100]), (0,[59100,40000])):
            plan = engine.compute_multi_account_rebalance_plan(
                accounts=accounts, target_items={"600000":stock}, meta_map={"600000":stock, "110001":fund},
                market_snapshots={"600000":{"close":1.},"110001":{"close":1.}}, as_of="2026-12-11",
                rotate_stocks=True, keep_cap=cap)
            engine.mark_buy_funding(plan, accounts)
            self.assertEqual([item["cash_impact"] for item in plan["sell_orders"]], expected)
            self.assertEqual(plan["summary"]["sell_fee"], 900)
            self.assertLessEqual(plan["summary"]["buy_total_cost"], sum(expected))
            self.assertTrue(plan["summary"]["cash_conserved"])
            self.assertTrue(plan["buy_orders"])
            self.assertTrue(all(item["pending_funding"] for item in plan["buy_orders"]))
            self.assertEqual(plan["settlement"]["cash_before_redemption"], 0)

    def test_same_cash_is_not_spent_twice_and_transfer_is_pending(self):
        orders = [dict(account_id="跨户统筹", trade_amount=value, fee=1) for value in (800, 400, 150)]
        plan = dict(pooled_accounts=True, buy_orders=orders, sell_orders=[],
                    summary=dict(current_cash=1300, extra_cash=1000, sell_net_proceeds=0, buy_total_cost=1353))
        engine.mark_buy_funding(plan, [{"account_id":"A","cash":1000}, {"account_id":"B","cash":300}])
        self.assertEqual([order["pending_funding"] for order in orders], [False,True,False])
        self.assertEqual([item["remaining_cash"] for item in plan["settlement"]["account_cash"]], [199,149])

    def test_form_omission_and_unchecked_are_distinct(self):
        app = FastAPI()
        app.include_router(rebalance.router)
        with TestClient(app) as client, patch.object(rebalance, "_render_plan_page",
                                                      side_effect=lambda request, account, plan, **options: str(plan["rotate_stocks"])), \
                patch.object(rebalance, "_build_csv_response", side_effect=lambda plan: plan["rotate_stocks"]):
            for endpoint in ("/rebalance/plan", "/rebalance/export.csv"):
                for form, expected in (({}, True), ({"rotate_stocks":"0"}, False), ({"rotate_stocks":["0","1"]}, True)):
                    with self.subTest(endpoint=endpoint, form=form):
                        response = client.post(endpoint, data=form)
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.text.lower(), str(expected).lower())
