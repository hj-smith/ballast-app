import csv
from datetime import datetime
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.app import kit
from invest.app.pages import allocation, mobile_fusion, rebalance
from invest.modules.data.etf_premium import closing_premium, last_closed_session
from invest.modules.industry import etf
from invest.modules.portfolio import rebalance_diff as rd, staged_rebalance as staged


class PremiumDatesTest(TestCase):
    day = "2026-12-11"
    earlier = "2026-12-10"
    code = "513100"

    def setUp(self):
        self.enterContext(patch.object(rd, "last_closed_session", return_value=self.day))
        self.enterContext(patch.object(mobile_fusion, "last_closed_session", return_value=self.day))
        self.online = self.enterContext(patch.object(rd, "fetch_fund_realtime_limits", return_value={}))

    def snapshot(self, nav, date):
        return dict(close=1.2, price_date=self.day, nav_date=date, unit_nav=nav, is_cross_border=True)

    def plan(self, snapshots, holdings=None, incremental=False, **kwargs):
        targets = {code: dict(code=code, name=code, instrument_type="ETF", weight=.5/len(snapshots),
                              price_date=self.day, close=1.2, asset_class="US_EQ") for code in snapshots}
        plan = rd.compute_rebalance_plan(holdings=holdings or {}, current_cash=100000, target_items=targets,
                                         incremental_only=incremental, market_snapshots=snapshots, meta_map=targets,
                                         as_of=self.day, account_id="A", **kwargs)
        rd.mark_buy_funding(plan, [dict(account_id="A", cash=100000)])
        return plan

    def test_last_closed_before_and_after_close_and_on_weekend(self):
        for instant, expected in (("2026-12-11T06:59:00+00:00", self.earlier), ("2026-12-11T07:00:00+00:00", self.day),
                                  ("2026-12-12T11:12:00+00:00", self.day)):
            self.assertEqual(last_closed_session(datetime.fromisoformat(instant)), expected)

    def test_mismatched_stale_future_or_unavailable(self):
        for date, price_day in ((self.earlier, self.day), (self.day, self.earlier),
                                (self.earlier, self.earlier), ("2026-12-14", self.day)):
            self.assertIsNone(closing_premium(1.2, price_day, 1., date, self.day))
        for value in (None, 0., -1., float("nan"), float("inf")):
            self.assertIsNone(closing_premium(1.2, self.day, value, self.day, self.day))
        self.assertAlmostEqual(closing_premium(1.2, self.day, 1., self.day, self.day), .2)

    def test_prior_price_and_nav_do_not_override_current_price(self):
        stale = dict(self.snapshot(1., self.earlier), iopv=1., premium=.08, close_by_date={self.earlier:1.08})
        quote = rd.etf_quote(stale, self.day)
        self.assertIsNone(quote["premium"])
        self.assertFalse(quote["premium_alert"])
        self.assertAlmostEqual(rd.etf_quote(stale, "")["historical_premium"], .08)
        updated = rd.etf_quote(dict(stale, unit_nav=1.2, nav_date=self.day), self.day)
        self.assertEqual(updated["premium"], 0.)
        self.assertEqual(updated["nav_date"], self.day)
        self.assertIsNone(rd.etf_quote(dict(updated, is_suspended=True), self.day)["premium"])
        self.assertIsNone(rd.etf_quote(dict(updated, unit_nav=None), self.day)["premium"])

    def test_pending_target_is_not_redistributed(self):
        for incremental in (False, True):
            for suspended in (False, True):
                quote = dict(self.snapshot(1., self.earlier), price_date=self.earlier, is_suspended=suspended)
                plan = self.plan({self.code: quote, "513500": self.snapshot(1.2, self.day)}, incremental=incremental)
                orders = {row["code"]: row for row in plan["buy_orders"]}
                self.assertLessEqual(orders["513500"]["trade_amount"], 25000.)
                self.assertFalse(orders["513500"]["pending_funding"])
                if suspended:
                    self.assertNotIn(self.code, orders)
                else:
                    self.assertNotIn(self.code, orders)
                    self.assertEqual(plan["quote_previews"][0]["target_gap"], 25000.)
                    text = rebalance._build_csv_response(plan).body.decode("utf-8-sig")
                    preview = next(row for row in csv.DictReader(text.splitlines()) if row["代码"] == self.code)
                    self.assertEqual(preview["方向"], "待核价")
                    self.assertEqual(preview["下单数量"], "")
                    self.assertEqual(preview["现金变动/市值(元)"], "")

    def test_same_session_limits_and_stale_holdings(self):
        snapshots = {self.code: self.snapshot(1.2, self.earlier)}
        stale = self.plan(snapshots, {self.code: 1000})
        self.assertFalse(stale["sell_orders"])
        self.assertEqual(stale["settlement"]["pending_quote_count"], 0)
        self.assertGreater(stale["buy_orders"][0]["trade_qty"], 0)
        self.assertIsNone(stale["buy_orders"][0]["premium"])
        self.assertIn("当日溢价未知", "".join(stale["warnings"]))
        self.assertTrue(self.plan(snapshots, {self.code: 100000})["sell_orders"])
        self.assertFalse(self.plan({self.code: self.snapshot(1., self.day)})["buy_orders"])
        self.assertEqual(self.plan({self.code: self.snapshot(1.2, self.day)})["buy_orders"][0]["premium"], 0.)
        self.online.assert_not_called()

    def test_overridden_or_unverified_reference_does_not_clear_order(self):
        snapshots = {self.code: self.snapshot(1.2, self.day)}
        plan = self.plan(snapshots, price_map={self.code: 1.5})
        self.assertFalse(plan["buy_orders"])
        self.assertIsNone(plan["quote_previews"][0]["premium"])
        direct = self.plan({self.code: self.snapshot(1.2, self.earlier)}, strategy_key="manual")
        self.assertTrue(direct["buy_orders"][0]["trade_qty"])
        self.assertFalse(direct["buy_orders"][0]["pending_quote"])
        self.assertTrue(direct["summary"]["cash_conserved"])
        self.assertEqual(closing_premium(1.05, self.day, 1., self.day, self.day), .05)

    def test_portfolio_display_requires_same_session(self):
        self.enterContext(patch.object(allocation, "last_closed_session", return_value=self.day))
        self.enterContext(patch.object(rd, "fetch_market_snapshots", return_value=(
            {self.code:dict(self.snapshot(1., self.earlier), close_by_date={self.earlier:1.08})}, self.day)))
        info = allocation._etf_premiums([dict(code=self.code, close=1.2), dict(code="513500", close=1.)], self.day)
        result = info[self.code]
        self.assertIsNone(result["premium"])
        self.assertTrue(result["stale"])
        self.assertTrue(info["513500"]["stale"])
        self.assertAlmostEqual(result["historical_premium"], .08)
        self.assertTrue(result["historical_warning"])

    def test_monitor_separates_history_and_phone_metadata(self):
        self.enterContext(patch.object(etf, "last_closed_session", return_value=self.day))
        self.enterContext(patch.object(etf, "_cached", side_effect=lambda key, seconds, fn: fn()))
        self.enterContext(patch.object(etf.store, "navs", return_value=[
            dict(code=self.code, unit_nav=1., as_of=self.earlier, iopv=1.)]))
        self.enterContext(patch.object(kit, "find_security", return_value=dict(
            name="测试", code=self.code, security_id="dummy", instrument_type="ETF")))
        bars = pd.DataFrame(dict(trading_date=[self.earlier, self.day], close=[1.08, 1.2], volume=[100, 100]))
        self.enterContext(patch.object(kit, "daily_bars", return_value=bars))
        self.enterContext(patch.object(kit, "cached", side_effect=lambda key, ttl, fn: fn()))
        row = etf.premium_monitor([self.code])["rows"][0]
        self.assertAlmostEqual(row["historical_premium"], .08)
        self.assertIsNone(row["premium"])
        self.assertIsNone(row["iopv_premium"])
        self.assertFalse(row["warning"])
        snaps = {self.code: self.snapshot(1., self.earlier)}
        self.enterContext(patch.object(rd, "fetch_market_snapshots", return_value=(snaps, self.day)))
        result = mobile_fusion.mobile_asset_detail(self.code, device={})["etf_meta"]
        self.assertIsNone(result["premium_pct"])
        self.assertTrue(result["premium_pending"])
        self.assertFalse(result["is_high_premium"])
        snaps[self.code] = self.snapshot(1., self.day)
        current = mobile_fusion.mobile_asset_detail(self.code, device={})["etf_meta"]
        self.assertAlmostEqual(current["premium_pct"], .2)
        self.assertTrue(current["is_high_premium"])
        self.online.assert_not_called()

    def test_exact_limit_and_no_transfer_on_breach(self):
        exact = dict(self.snapshot(1., self.day), close=1.05)
        for strategy in ("manual", rd.DEFAULT_STRATEGY):
            plan = self.plan({self.code: exact}, strategy_key=strategy)
            self.assertEqual(plan["buy_orders"][0]["premium"], .05)
            quotes = {self.code: dict(exact, close=1.051), "513500": self.snapshot(1.2, self.day)}
            plan = self.plan(quotes, strategy_key=strategy)
            self.assertEqual([row["code"] for row in plan["buy_orders"]], ["513500"])
            self.assertLessEqual(plan["buy_orders"][0]["trade_amount"], 25000.)
            self.assertEqual(plan["settlement"]["account_cash"][0]["allocated_cash"], plan["summary"]["buy_total_cost"])

    def test_small_deposit_and_no_sale_for_unconfirmed_target(self):
        for mode in ("manual", rd.DEFAULT_STRATEGY):
            for state in ("old", "high", "halt"):
                targets = {code: dict(code=code, name=code, instrument_type="ETF", weight=weight, sleeve=sleeve)
                           for code, weight, sleeve in (("510300", .5, "STOCK"), ("511010", .2, "BOND"), (self.code, .3, "US_EQ"))}
                snaps = {code: dict(price_date=self.day, close=1.) for code in targets}
                snaps[self.code].update(unit_nav=.8, nav_date=self.day if state == "high" else self.earlier,
                                        price_date=self.earlier if state == "old" else self.day,
                                        is_suspended=state == "halt")
                def compute(holdings, extra, incremental):
                    return rd.compute_rebalance_plan(holdings=holdings, current_cash=0., extra_cash=extra,
                        incremental_only=incremental, target_items=targets, market_snapshots=snaps, meta_map=targets,
                        strategy_key=mode, as_of=self.day, account_id="A")
                saved = compute({"510300": 80000, "511010": 20000}, 0., False)
                self.assertFalse(saved["sell_orders"], (mode, state))
                self.assertFalse(saved["buy_orders"])
                deposit = compute({"510300": 100000}, 1000., True)
                self.assertFalse(deposit["sell_orders"])
                self.assertEqual([order["code"] for order in deposit["buy_orders"]], ["511010"])
                self.assertLessEqual(deposit["summary"]["buy_total_cost"], 1000.)
                self.assertTrue(deposit["summary"]["cash_conserved"])

    def test_future_foreign_order_is_only_a_projection(self):
        asset = dict(code=self.code, name=self.code, instrument_type="ETF", sleeve="US_EQ", price=1., weight=.3)
        local = dict(asset, code="510300", name="沪深300", sleeve="STOCK", weight=.7)
        holding = dict(local, qty=100000, market_value=100000)
        for optimizer in ("linear", "convex"):
            result = staged.build_staged_rebalance_plan([holding], 0, target_assets=[asset, local], stages=3, optimizer=optimizer)
            for stage in result["stages"]:
                self.assertFalse(stage["sells"] or stage["buys"])
                self.assertEqual(stage["quote_previews"][0]["code"], self.code)
                self.assertEqual(stage["cash_end"], 0)
                self.assertEqual(stage["est_fee"], 0)
            text = staged.export_staged_csv(result)
            for row in csv.DictReader(text.lstrip("\ufeff").splitlines()):
                self.assertEqual(row["side"], "待核价")
                for field in ("order_quantity", "quantity", "amount", "cash_flow"):
                    self.assertEqual(row[field], "")
        result = staged.build_staged_rebalance_plan([], 100000, stages=2, optimizer="linear",
            target_assets=[dict(asset, quote_ready=True, weight=.15), dict(asset, code="513500", weight=.15, is_suspended=True), local])
        self.assertLessEqual(sum(row["amount"] for row in result["stages"][0]["buys"] if row["code"] == self.code), 7500.)
        projected = result["stages"][1]["buys"]
        self.assertFalse(any(row["code"] == "513500" for row in projected))
        self.assertTrue(any(row["code"] == self.code and "未来各期" in row["reason"] for row in projected))
        self.assertIn("未来各期", staged.export_staged_csv(result))
        self.assertLessEqual(sum(row["amount"] for stage in result["stages"] for row in stage["buys"]
                                 if row["code"] == self.code), 15000.)

    def test_premium_preview_uses_exact_board_lots(self):
        target = dict(code=self.code, name="纳指", instrument_type="ETF", weight=1., sleeve="US_EQ")
        plan = rd.compute_rebalance_plan(holdings={}, current_cash=1070, target_items={self.code:target},
            market_snapshots={self.code:dict(self.snapshot(1., self.day), close=1.07)},
            meta_map={self.code:target}, as_of=self.day, account_id="A")
        self.assertEqual(plan["quote_previews"][0]["reference_qty"], 1000)

    def test_strategy_exit_survives_a_blocked_purchase(self):
        target = dict(code=self.code, name=self.code, instrument_type="ETF", weight=1., sleeve="US_EQ")
        other = dict(target, code="510300", name="沪深300", sleeve="STOCK", board_label="场内ETF")
        plan = rd.compute_rebalance_plan(holdings={"510300": 10000}, current_cash=0, target_items={self.code:target},
            market_snapshots={self.code:self.snapshot(1., self.day), "510300":dict(close=1., price_date=self.day)},
            meta_map={self.code:target, "510300":other}, as_of=self.day, account_id="A", strategy_key="manual")
        self.assertEqual(plan["sell_orders"][0]["trade_qty"], 10000)
        self.assertFalse(plan["buy_orders"])
        self.assertTrue(plan["summary"]["cash_conserved"])

    def test_second_pass_never_adds_to_an_unverified_position_at_target(self):
        targets = {code: dict(code=code, name=code, sleeve="US_EQ", instrument_type="ETF", weight=weight)
                   for code, weight in ((self.code, .7), ("513500", .3))}
        snaps = {self.code:dict(self.snapshot(1., self.earlier), close=1.),
                 "513500":dict(self.snapshot(5., self.day), close=5.)}
        plan = rd.compute_rebalance_plan(holdings={self.code:700}, current_cash=0., extra_cash=300.,
            target_items=targets, market_snapshots=snaps, meta_map=targets, as_of=self.day, strategy_key="manual")
        self.assertFalse(plan["buy_orders"])
        self.assertEqual(plan["summary"]["ending_cash"], 300.)

    def test_short_redemption_fee_and_lot_sizes_are_in_net_funding(self):
        lots = [dict(acquired_date="2026-12-10", sellable_from=self.day, qty=Decimal("50000"))]
        holders = [("A", Decimal("50000"), Decimal("50000"), lots)]
        amount = rd._sale_for_net("000001", "OTC_FUND", 1., Decimal("50000"), 20004., holders, self.day)
        self.assertEqual(amount, Decimal("20308.63"))
        shares = rd._sale_for_net("000001", "STOCK", 2., 400000, 500000., [("A",400000,400000,[])], self.day)
        for quantity, covered in ((shares, True), (shares - 100, False)):
            self.assertEqual(quantity*2 - rd.calc_fee_detail("STOCK","SELL",quantity*2).total >= 500000., covered)

    def test_staged_sells_use_actual_exits_and_affordable_lots(self):
        local = dict(code="510300", name="沪深300", sleeve="STOCK", instrument_type="ETF", weight=.5, price=1.)
        foreign = dict(local, code=self.code, name="纳指", sleeve="US_EQ", weight=.3)
        bond = dict(local, code="511010", name="国债", sleeve="BOND", weight=.2)
        locked = dict(local, code="518880", name="黄金", sleeve="GOLD", qty=20000, market_value=20000,
                      lots=[dict(qty=20000, sellable_from="2099-01-01")])
        result = staged.build_staged_rebalance_plan([dict(local,qty=80000,market_value=80000),locked], 0,
            target_assets=[local,foreign,bond], stages=3, optimizer="linear")
        self.assertGreater(result["sleeve_summary"]["BOND"]["end_amount"], 19000)
        for stage in result["stages"]:
            self.assertFalse(any(order["code"]=="518880" for order in stage["sells"]))
            self.assertAlmostEqual(stage["cash_start"] + stage["sell_proceeds"] - stage["buy_spend"], stage["cash_end"])
        result = staged.build_staged_rebalance_plan([dict(local,qty=100000,market_value=100000)], 0, stages=3,
            target_assets=[dict(local,weight=.6),foreign,dict(bond,weight=.1,price=110.)], optimizer="linear")
        self.assertFalse(any(stage["sells"] or stage["buys"] for stage in result["stages"]))

    def test_staged_does_not_overbuy_the_verified_fund(self):
        ready = dict(code=self.code, name="纳指", instrument_type="ETF", sleeve="US_EQ",
                     weight=.15, price=1., quote_ready=True)
        pending = dict(ready, code="513500", name="标普500", quote_ready=False)
        result = staged.build_staged_rebalance_plan([dict(ready,qty=20000,market_value=20000)], 80000,
            target_assets=[ready,pending], stages=3, optimizer="linear")
        self.assertFalse(any(stage["buys"] for stage in result["stages"]))
        result = staged.build_staged_rebalance_plan([dict(pending,qty=15000,market_value=15000)], 85000,
            target_assets=[ready,dict(pending,is_suspended=True)], stages=1, optimizer="linear")
        self.assertEqual(result["stages"][0]["buys"][0]["amount"], 14900.)
        self.assertEqual(result["stages"][0]["est_fee"], 2.98)
        self.assertEqual(result["stages"][0]["cash_end"], 70097.02)

    def test_same_day_iopv_computes_qdii_premium_and_triggers_5pct_block(self):
        from invest.modules.allocation import fund_portfolios as fp

        # 官宣净值滞后（T-1），但同日交易所 IOPV 已到（close=2.09, iopv=1.7329 => +20.61% > 5%）
        qdii_high = dict(self.snapshot(1.7581, self.earlier), close=2.09, iopv=1.7329, iopv_date=self.day,
                         amt20=1.4e8, close_by_date={self.earlier: 2.05})
        q_high = rd.etf_quote(qdii_high, self.day)
        self.assertEqual(q_high["premium_basis"], "same_date_iopv")
        self.assertAlmostEqual(q_high["premium"], 2.09 / 1.7329 - 1.0, places=6)
        self.assertTrue(q_high["premium_alert"])
        self.assertTrue(q_high["premium_date_matched"])

        # choose_funds 必须凭同日 IOPV 真实触发 >5% 拦截（不再因官宣净值 T+2 滞后而形同虚设）
        picked, = fp.choose_funds({"513100": 0.15}, {"513100": q_high}, self.day)
        self.assertFalse(picked["choices"][0]["ready"])
        self.assertIn("IOPV", picked["reason"])
        self.assertIn("超过 5%", picked["reason"])

        # 若同日 IOPV 溢价 <= 5%，应正常放行并标注 IOPV 口径
        qdii_ok = dict(self.snapshot(1.7581, self.earlier), close=1.80, iopv=1.75, iopv_date=self.day, amt20=1.4e8)
        q_ok = rd.etf_quote(qdii_ok, self.day)
        self.assertAlmostEqual(q_ok["premium"], 1.80 / 1.75 - 1.0, places=6)
        picked_ok, = fp.choose_funds({"513100": 0.15}, {"513100": q_ok}, self.day)
        self.assertTrue(picked_ok["choices"][0]["ready"])
        self.assertIn("IOPV", picked_ok["reason"])

        # 若仅有昨日过期 IOPV（iopv_date != session），依然严格判 None 不跨日错配
        qdii_stale = dict(self.snapshot(1.7581, self.earlier), close=2.09, iopv=1.7329, iopv_date=self.earlier)
        self.assertIsNone(rd.etf_quote(qdii_stale, self.day)["premium"])
