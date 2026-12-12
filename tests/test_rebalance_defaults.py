import unittest
from decimal import Decimal
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from invest.app.pages import mobile_fusion, rebalance
from invest.modules.portfolio import rebalance_diff as engine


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
