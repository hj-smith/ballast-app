from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.simulation import portfolio_paper as paper
from invest.modules.simulation.opening_auction import first_buy_review
from invest.modules.data.collect import jobs


class PaperPerformanceTest(TestCase):
    def test_first_buy_review_matches_execution_date_price_and_combined_quantity(self):
        day = "2026-12-11"
        buy = dict(trading_date=day, side="BUY", code="512890", price=1.243, qty=200)
        sell = dict(buy, side="SELL", trading_date="2026-12-10")
        later = dict(buy, trading_date="2026-12-14", qty=5000)
        rows = [sell, later, buy, buy, dict(buy, code="513110", qty=100)]
        archive = self.path.parent / "opening_auction"
        (archive / "pending").mkdir(parents=True)
        tick = dict(day=day, source="tdx", code="512890", time="09:25", price=1.243, auction_lots=3)
        with patch.object(paper.paths, "STD_ROOT", self.path.parent):
            self.assertEqual(first_buy_review([sell]), "")
            self.assertIn("2 只缺有效记录，涉及 621.50 元", first_buy_review(rows))
            pd.DataFrame([tick]).to_parquet(archive / f"{day}.parquet")
            late = dict(tick, code="513110", time="10:30", auction_lots=None)
            pd.DataFrame([tick, late]).to_parquet(archive / "pending" / f"{day}.parquet")
            review = first_buy_review(rows)
            self.assertIn("2026-12-11 首日模拟买入 2 只", review)
            self.assertIn("1 只超量，超出显示量的部分合计 124.30 元", review)
            self.assertIn("模拟买入 400，竞价显示 300，多 100", review)
            self.assertIn("513110 首笔记录在 10:30", review)
            self.assertIn("核对 0 只", first_buy_review([dict(buy, price=1.244)]))
            self.assertIn("核对 0 只", first_buy_review([buy, dict(buy, price=1.244)]))
            self.assertIn("均未超过显示量", first_buy_review([dict(buy, qty=300)]))
            pd.DataFrame([dict(tick, auction_lots=4)]).to_parquet(archive / f"{day}.parquet")
            self.assertIn("竞价记录冲突", first_buy_review([buy]))

    def test_allocation_first_buy_review_uses_fills_and_reaches_phone_once(self):
        from invest.app.pages.mobile import paper_detail

        self.create()
        self.assertEqual(paper.portfolio_detail("test", self.path)["nn_auction_warning"], "")
        self.close_day()
        archive = self.path.parent / "opening_auction"
        archive.mkdir()
        tick = dict(code="512890", day=str(self.day), price=1.243, time="09:25", source="tdx", auction_lots=3471)
        pd.DataFrame([tick]).to_parquet(archive / f"{self.day}.parquet")
        with patch.object(paper.paths, "STD_ROOT", self.path.parent), patch.object(paper, "load_index_daily", return_value=pd.DataFrame()):
            detail = paper.portfolio_detail("test", self.path)
        review = detail["nn_auction_warning"]
        self.assertIn("2026-12-11 首日模拟买入 1 只", review)
        self.assertIn("超出显示量的部分合计 124.30 元", review)
        with patch.object(paper, "portfolio_detail", return_value=detail):
            phone = paper_detail("test", {})
        self.assertEqual(phone["nn_stale_warning"], review)
        self.assertEqual(phone["ending_nav"], detail["ending_nav"])

    def test_pending_auction_reference_checks_day_source_price_and_duplicates(self):
        root = self.path.parent
        archive = root / "opening_auction"
        (archive / "pending").mkdir(parents=True)
        def row(code, lots, **changes):
            return dict(dict(code=code, day="2026-12-11", time="09:25", price=1.234, source="tdx", auction_lots=lots), **changes)
        prior = [row("510001", 5), row("510002", 7), row("510003", 1, price=1.2341)]
        current = [row("510001", 5), row("510002", 10), row("510004", None, time="10:30"),
                   row("510005", 5, source="other"), row("510006", 0), row("510007", 2, day="2026-12-14"),
                   row("510008", 10), row("510009", 1.5), row("510004", None, time="10:31")]
        pd.DataFrame(prior).to_parquet(archive / "2026-12-11.parquet")
        pd.DataFrame(current).to_parquet(archive / "pending/2026-12-11.parquet")
        quotes = {item["code"]: {"close": 1.25, "open": 1.234} for item in prior + current}
        orders = [dict(code=code, side="BUY", instrument_type="ETF", qty=1000, exec_day="2026-12-14") for code in quotes]
        with patch.object(paper.paths, "STD_ROOT", root), patch.object(paper, "load_bars_for_day", return_value=quotes):
            batch, = paper._pending_estimates(orders, [], 20000, "2026-12-11")
            self.assertEqual((batch["auction_checked"], batch["auction_missing"], batch["auction_exceeded"]), (2, 7, 1))
            self.assertEqual((orders[0]["reference_shares"], orders[0]["reference_fraction"]), (500, 2.))
            self.assertEqual(orders[7]["reference_fraction"], 1.)
            self.assertIsNone(orders[1]["reference_fraction"])
            self.assertEqual(orders[1]["reference_issue"], "竞价记录冲突")
            self.assertEqual(orders[2]["reference_issue"], "竞价与日线开盘价有差异")
            self.assertEqual(orders[8]["reference_issue"], "竞价手数待核")
            self.assertEqual(orders[3]["reference_first"], "10:30")
            self.assertEqual(batch["auction_first_times"], [{"time": "10:30", "count": 1}])
            self.assertIsNone(orders[3]["reference_shares"])
            self.assertEqual((batch["missing"], batch["buys"], batch["fees"]), (0, 11250, 2.25))
            self.assertEqual((batch["auction_checked_amount"], batch["auction_missing_amount"], batch["auction_excess_amount"]),
                             (2500, 8750, 625))
            for date_string in ("2026-12-10", "2026-12-14"):
                self.assertEqual(paper._pending_estimates(orders, [], 20000, date_string)[0]["auction_checked"], 0)
            orders[0]["exec_day"] = "2026-12-11"
            paper._pending_estimates(orders, [], 20000, "2026-12-11")
            self.assertIsNone(orders[0]["reference_shares"])

    def test_pending_auction_and_cash_can_be_verified_independently(self):
        order = dict(exec_day="2026-12-14", side="SELL", code="000001", instrument_type="STOCK", qty=300)
        with patch.object(paper, "_reference_auction", return_value=({"000001": 200}, {}, {})), \
                patch.object(paper, "load_bars_for_day", return_value={"000001": {"close": None}}):
            batch, = paper._pending_estimates([order], [{"code": "000001", "qty": 100}], 500, "2026-12-11")
            self.assertEqual((batch["auction_exceeded"], batch["missing"]), (1, 1))
            self.assertEqual((order["reference_fraction"], order["estimate_qty"]), (1.5, 100))
            self.assertEqual(order["reference_excess_qty"], 100)
            self.assertIsNone(order["reference_excess_amount"])
            self.assertIsNone(batch["auction_checked_amount"])
            self.assertIsNone(batch["auction_excess_amount"])
            self.assertIsNone(batch["balance"])

    def test_pending_auction_values_use_original_size_and_only_priced_orders_per_day(self):
        orders = [dict(exec_day="2026-12-14", side=side, code=code, instrument_type="STOCK", qty=qty)
                  for side, code, qty in [("SELL", "000001", 300), ("BUY", "000002", 100),
                                          ("BUY", "000003", 200), ("BUY", "000004", 400)]]
        orders.append(dict(orders[1], exec_day="2026-12-15"))
        quotes = {"000001": {"close": 5.23}, "000002": {"close": 8.01}, "000003": {"close": 4.89},
                  "000004": {"close": pd.NA}}
        volume = {"000001": 200, "000002": 100, "000004": 100}
        with patch.object(paper, "_reference_auction", return_value=(volume, {}, {})), \
                patch.object(paper, "load_bars_for_day", return_value=quotes):
            first, second = paper._pending_estimates(orders, [{"code": "000001", "qty": 100}], 500, "2026-12-11")
        self.assertEqual((first["sells"], first["missing"], first["auction_exceeded"]), (523, 1, 2))
        self.assertEqual(first["auction_excess_priced"], 1)
        self.assertEqual((first["auction_checked_amount"], first["auction_missing_amount"], first["auction_excess_amount"]),
                         (2370, 978, 523))
        self.assertEqual((orders[3]["reference_excess_qty"], orders[3]["reference_excess_amount"]), (300, None))
        self.assertEqual((second["auction_checked_amount"], second["auction_missing_amount"], second["auction_excess_amount"]),
                         (801, None, None))

    def test_portfolio_execution_disclosure_distinguishes_opening_models(self):
        funds = paper.alloc_engine.fund_portfolios
        for scheme in ("fund_public_core", "fund_joint_three", "fund_public_three", "fund_public_boost",
                       "fund_w147_boost", "fund_reference"):
            self.assertIn(scheme, funds.CATALOG)
            self.assertIn("全天最高价低于限价", funds.basis(scheme))
            self.assertIn("按开盘价先卖后买", funds.basis(scheme))
        self.assertNotIn("全天最高价", funds.basis("fund_static"))

    def test_pending_budget_uses_available_shares_and_cash_separately(self):
        orders = [
            dict(exec_day="2026-12-14", side="SELL", code="000001", instrument_type="STOCK", qty=300),
            dict(exec_day="2026-12-14", side="BUY", code="510300", instrument_type="ETF", qty=300),
            dict(exec_day="2026-12-15", side="BUY", code="688001", instrument_type="STOCK", qty=200),
        ]
        quotes = {"000001": {"close": 10}, "510300": {"close": 5}, "688001": {"close": 10}}
        with patch.object(paper, "load_bars_for_day", return_value=quotes) as loader:
            first, second = paper._pending_estimates(orders, [{"code": "000001", "qty": 200}], 501, "2026-12-11")
        loader.assert_called_once_with(set(quotes), date(2026, 12, 11))
        self.assertEqual((first["sells"], first["buys"], first["fees"], first["balance"]), (2000, 1500, 1.90, 999.10))
        self.assertEqual(orders[0]["estimate_qty"], 200)
        self.assertEqual(orders[1]["cash_only_qty"], 0)
        self.assertEqual(first["cash_only_balance"], 501)
        self.assertEqual(first["cash_only_reduced"], 1)
        self.assertEqual(orders[2]["cash_only_qty"], 0)
        self.assertEqual((second["starting_cash"], second["balance"]), (999.10, -1001.50))

    def test_blocked_sale_defers_entire_order_before_smaller_buys(self):
        orders = [dict(exec_day="2026-12-14", side=side, code=code, instrument_type="STOCK", qty=qty)
                  for side, code, qty in [("SELL", "000001", 200), ("BUY", "000002", 200), ("BUY", "000003", 100)]]
        quotes = {item["code"]: {"close": 10} for item in orders}
        with patch.object(paper, "load_bars_for_day", return_value=quotes):
            batch, = paper._pending_estimates(orders, [{"code": "000001", "qty": 200}], 1500, "2026-12-11")
            self.assertEqual([item["cash_only_qty"] for item in orders], [None, 0, 100])
            self.assertEqual((batch["cash_only_balance"], batch["cash_only_reduced"]), (499.70, 1))
            buys, = paper._pending_estimates(orders[1:], [], 1500, "2026-12-11")
            self.assertEqual([item["cash_only_qty"] for item in orders[1:]], [100, 0])
            self.assertEqual(buys["balance"], -1500.90)

    def test_funded_purchase_becomes_sellable_the_next_day(self):
        orders = [dict(exec_day=day, side=side, code="000001", instrument_type="STOCK", qty=100)
                  for day, side in [("2026-12-14", "BUY"), ("2026-12-15", "SELL")]]
        with patch.object(paper, "load_bars_for_day", return_value={"000001": {"close": 10}}):
            first, second = paper._pending_estimates(orders, [], 2000, "2026-12-11")
            self.assertEqual((first["balance"], second["sells"], second["balance"]), (999.7, 1000., 1998.9))
            unfunded, later = paper._pending_estimates(orders, [], 800, "2026-12-11")
            self.assertLess(unfunded["balance"], 0)
            self.assertEqual(later["sells"], 0)
            self.assertEqual(later["balance"], 800)
            orders[0]["qty"] = 200
            bought, sold = paper._pending_estimates(orders, [], 1500, "2026-12-11")
            self.assertEqual((bought["balance"], bought["projected_balance"]), (-500.60, 499.70))
            self.assertEqual(orders[0]["projected_qty"], 100)
            self.assertEqual((sold["starting_cash"], sold["sells"], sold["balance"]), (499.70, 1000., 1498.90))

    def test_known_buys_carry_over_when_a_later_price_is_missing(self):
        orders = [dict(exec_day="2026-12-14", side="BUY", code=code, instrument_type="STOCK", qty=200)
                  for code in ("000001", "000002")]
        orders.append(dict(orders[0], exec_day="2026-12-15", side="SELL"))
        with patch.object(paper, "load_bars_for_day", return_value={"000001": {"close": 10}}):
            bought, sold = paper._pending_estimates(orders, [], 1500, "2026-12-11")
        self.assertEqual((bought["missing"], orders[0]["projected_qty"], orders[2]["estimate_qty"]), (1, 100, 100))
        self.assertEqual((sold["starting_cash"], sold["sells"], sold["balance"]), (None, 1000., None))

    def test_unpriced_sell_without_holdings_preserves_buying_power(self):
        orders = [dict(exec_day=day, side=side, code=code, instrument_type="STOCK", qty=200)
                  for day, side, code in [("2026-12-14", "SELL", "000002"), ("2026-12-14", "BUY", "000001"),
                                          ("2026-12-15", "SELL", "000001")]]
        with patch.object(paper, "load_bars_for_day", return_value={"000001": {"close": 10}}):
            bought, sold = paper._pending_estimates(orders, [], 1500, "2026-12-11")
        self.assertEqual((orders[0]["estimate_amount"], orders[0]["estimate_fee"], orders[0]["projected_qty"]), (0, 0, 0))
        self.assertEqual((bought["auction_unpriced"], bought["missing"], bought["projected_balance"]), (1, 0, 499.70))
        self.assertEqual((orders[1]["projected_qty"], orders[2]["estimate_qty"], sold["balance"]), (100, 100, 1498.90))

    def test_missing_close_keeps_priced_orders_without_inventing_final_cash(self):
        orders = [dict(exec_day="2026-12-14", side="BUY", code=code, instrument_type="STOCK", qty=100)
                  for code in ["000001", "000002", "000003"]]
        quotes = {"000001": {"close": 10}, "000002": {"prev_close": 11}, "000003": {"close": 12}}
        with patch.object(paper, "load_bars_for_day", return_value=quotes):
            batch, = paper._pending_estimates(orders, [], 3000, "2026-12-11")
        self.assertEqual((batch["buys"], batch["fees"], batch["missing"]), (2200, .66, 1))
        self.assertIsNone(batch["balance"])
        self.assertIsNone(orders[1]["estimate_price"])
        self.assertIsNone(orders[2]["cash_only_qty"])
        self.assertEqual(orders[2]["estimate_amount"], 1200)
        with patch.object(paper, "load_bars_for_day") as loader:
            self.assertEqual(paper._pending_estimates([], [], 3000, "2026-12-11"), [])
            self.assertEqual(paper._pending_estimates(orders, [], 3000, "")[0]["missing"], 3)
            loader.assert_not_called()

    def test_previous_month_freeze_does_not_trigger_dual_rebalance(self):
        with patch.object(paper.alloc_engine, "snapshot_as_of", return_value={"as_of_rebal_date": "2026-11-02"}), \
                patch.object(paper.alloc_engine, "compute_live_allocation") as compute:
            with self.assertRaises(paper.alloc_engine.SignalUnavailable):
                paper.compute_target_basket("allocation", "dual_track_5050_v2", 1e6, self.day)
        compute.assert_not_called()

    def test_model_status_checks_month_capital_and_signal_date(self):
        monthly = paper.alloc_engine.fund_portfolios
        index = pd.MultiIndex.from_tuples([
            ("sample", 1000000, pd.Timestamp("2026-12-01")),
            ("sample", 3000000, pd.Timestamp("2026-11-02")),
            ("sample", 3000000, pd.Timestamp("2026-12-14")),
        ], names=["scheme", "capital", "date"])
        table = pd.DataFrame({"last": pd.to_datetime(["2026-11-27", "2026-10-29", "2026-12-10"])}, index=index)
        with patch.object(monthly, "CATALOG", {"sample": None}), patch.object(monthly, "table", return_value=table), \
                patch.object(paper.alloc_engine, "snapshot_as_of", return_value=None), \
                patch.object(paper, "ADAPTIVE_ML_SNAPSHOT_PATH", self.path):
            report = paper.model_status(self.day)
            self.assertEqual(report["targets"], 1)
            self.assertEqual(report["latest_target"], "2026-12-01")
            self.assertEqual(report["missing"], [("sample", 3000000)])
            table.iloc[0, 0] = pd.Timestamp("2026-12-01")
            self.assertEqual(paper.model_status(self.day)["targets"], 0)

    def test_allocation_registry_and_native_periods(self):
        refs = paper.ALLOCATION_POLICIES
        self.assertEqual(set(refs), {key for key, scheme in paper.alloc_engine.SCHEMES.items()
                                     if not scheme.get("paper_unavailable")})
        self.assertEqual(len(paper.DEFAULT_PORTFOLIOS), len(paper.DEFAULT_ORDER_INDEX))
        self.assertEqual(paper.DEFAULT_PORTFOLIOS[0]["strategy_ref"], paper.alloc_engine.DEFAULT_SCHEME)
        for key in paper.MONTHLY_ALLOCATIONS:
            self.assertEqual(refs[key]["rebalance_days"], 0)
            self.assertIsNone(refs[key]["band_threshold"])
            self.assertIn("每月", paper.scheme_rule(key))
        self.assertEqual(refs["erp_gravity_balanced"]["band_threshold"], .05)
        self.assertEqual(refs["quadrant_permanent"]["rebalance_days"], 60)

    def test_monthly_signal_retry_without_duplicate_valuation(self):
        spec = paper.ALLOCATION_POLICIES["fund_public_core"]
        prior = date(2026, 11, 30)
        current = date(2026, 12, 1)
        target = {"items": [{"code": "512890", "qty": 100, "instrument_type": "ETF", "name": "样例", "note": ""}]}
        def delayed(*args):
            raise paper.alloc_engine.SignalUnavailable("未更新")
        with patch.object(paper, "_now_iso", return_value="2026-11-30T16:40:00+08:00"):
            paper.create_portfolio(**spec, start_day=prior, db_path=self.path, target_provider=lambda *args: {"items": []})
        def advance(provider):
            return paper.step_portfolio(spec["account_id"], current, db_path=self.path, ready_provider=lambda day: True,
                                        bars_provider=lambda codes, day: {}, target_provider=provider)
        with patch.object(paper, "_now_iso", return_value="2026-12-01T18:20:00+08:00"):
            self.assertTrue(advance(delayed)["waiting_signal"])
            self.assertTrue(paper.list_portfolios(self.path)[0]["waiting_signal"])
            self.assertEqual(advance(lambda *args: target)["rebal_orders"], 1)
            self.assertEqual(advance(delayed)["status"], "ALREADY_STEPPED")
        detail = paper.portfolio_detail(spec["account_id"], self.path)
        self.assertEqual(len(detail["nav_series"]), 2)
        self.assertEqual(len(detail["pending_orders"]), 1)
        self.assertEqual(detail["pending_orders"][0]["exec_day"], "2026-12-02")
        self.assertFalse(paper.list_portfolios(self.path)[0]["waiting_signal"])
        self.assertEqual(detail["account"]["last_rebal_day"], "2026-12-01")

    def test_no_monthly_order_after_twenty_sessions_in_same_month(self):
        spec = paper.ALLOCATION_POLICIES["dual_track_5050_v2"]
        prior = date(2026, 12, 1)
        account = dict(spec, last_rebal_day=str(prior))
        self.assertFalse(paper._monthly_due(account, date(2026, 12, 31)))
        self.assertFalse(paper._should_rebalance(account, {}, 1e6, date(2026, 12, 31), None)[0])
        self.assertTrue(paper._monthly_due(account, date(2027, 1, 4)))

    def test_shadow_waits_for_release_then_retries_missing_prices(self):
        spec = paper.DEFAULT_PORTFOLIOS[paper.DEFAULT_ORDER_INDEX["PORT:nn_shadow_12m"]]
        self.assertEqual(spec["rebalance_days"], 0)
        self.assertIn("每月", paper.scheme_rule("nn4_all"))
        self.assertEqual(paper.ALLOCATION_POLICIES["dual_core_nn_balanced"]["rebalance_days"], 20)
        prior = date(2026, 11, 30)
        picks = [dict(rank=index + 1, code=str(600000 + index), name="样例", latest_close=4.) for index in range(25)]
        doc = dict(as_of_rebal="2026-11-02", as_of_close="2026-11-26", latest_picks={"nn4_all": picks})
        self.assertFalse(paper._nn_signal_ready(date(2026, 12, 1), doc))
        bars = {item["code"]: {"close": 10., "volume": 12000} for item in picks}
        bars["600001"]["volume"] = 0
        with patch.object(paper, "_now_iso", return_value="2026-11-30T16:00:00+08:00"):
            paper.create_portfolio(**spec, start_day=prior, db_path=self.path, target_provider=lambda *args: {"items": []})
        def advance():
            return paper.step_portfolio(spec["account_id"], date(2026, 12, 1), db_path=self.path,
                                        ready_provider=lambda day: True, bars_provider=lambda codes, day: {})
        with patch.object(paper, "_now_iso", return_value="2026-12-02T10:00:00+08:00"), \
                patch.object(paper, "latest_bar_date", return_value=date(2026, 12, 1)), \
                patch.object(paper.alloc_engine, "_load_adaptive_snapshot", return_value=doc), \
                patch.object(paper, "load_bars_for_day", return_value=bars):
            self.assertTrue(advance()["waiting_signal"])
            doc.update(as_of_rebal="2026-12-01", as_of_close="2026-12-01", published_bj="2026-12-02 09:45")
            first = advance()
            self.assertTrue(first["waiting_signal"])
            self.assertEqual(first["rebal_orders"], 24)
            self.assertEqual(advance()["rebal_orders"], 0)
            bars["600001"]["volume"] = 10000
            self.assertEqual(advance()["rebal_orders"], 1)
            self.assertEqual(advance()["status"], "ALREADY_STEPPED")
        detail = paper.portfolio_detail(spec["account_id"], self.path)
        self.assertEqual(len(detail["nav_series"]), 2)
        self.assertEqual(len(detail["pending_orders"]), 25)
        self.assertTrue(all(order["exec_day"] == "2026-12-03" and order["qty"] == 4000
                            and "2026-12-02 09:45" in order["reason"] for order in detail["pending_orders"]))
        self.assertFalse(paper._monthly_due(detail["account"], date(2026, 12, 31)))
        self.assertTrue(paper._monthly_due(detail["account"], date(2027, 1, 4)))

    def test_shadow_release_separates_price_day_from_publication(self):
        update = dict(as_of_rebal="2026-12-01", as_of_close="2026-12-11", published_bj="2026-12-13 16:00")
        def latest(path, day):
            return update if day is None else None
        with patch.object(paper.alloc_engine, "snapshot_as_of", side_effect=latest):
            self.assertEqual(paper.alloc_engine._load_adaptive_snapshot(self.day)["as_of_rebal"], "2026-11-02")
            self.assertEqual(paper.alloc_engine._load_adaptive_snapshot()["as_of_rebal"], "2026-12-01")

    def test_shadow_retry_only_trades_the_missing_symbol(self):
        spec = paper.DEFAULT_PORTFOLIOS[paper.DEFAULT_ORDER_INDEX["PORT:nn_shadow_12m"]]
        prior = date(2026, 12, 1)
        current = date(2026, 12, 2)
        item = dict(code="600001", name="甲", instrument_type="STOCK", qty=100, note="")
        first = dict(items=[item], pending_codes=["600002"])
        with patch.object(paper, "_now_iso", return_value="2026-12-01T16:40:00+08:00"):
            paper.create_portfolio(**spec, start_day=prior, db_path=self.path, target_provider=lambda *args: first)
        self.assertTrue(paper.list_portfolios(self.path)[0]["waiting_signal"])
        second = dict(items=[dict(item, qty=200), dict(item, code="600002", name="乙")])
        def bars(codes, day):
            return {"600001": dict(self.bar, code="600001", instrument_type="STOCK", name="甲")}
        with patch.object(paper, "_now_iso", return_value="2026-12-02T16:40:00+08:00"):
            result = paper.step_portfolio(spec["account_id"], current, db_path=self.path,
                                          ready_provider=lambda day: True, bars_provider=bars,
                                          actions_provider=lambda codes, day: {}, target_provider=lambda *args: second)
        self.assertEqual(result["filled_buys"], 1)
        self.assertFalse(result["waiting_signal"])
        detail = paper.portfolio_detail(spec["account_id"], self.path)
        self.assertEqual([order["code"] for order in detail["pending_orders"]], ["600002"])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "simulation.db"
        self.day = date(2026, 12, 11)
        self.bar = {"code": "512890", "instrument_type": "ETF", "prev_close": 1.24,
                    "open": 1.243, "close": 1.245, "volume": 1000000}

    def create(self, timestamp="2026-12-10T18:00:00+08:00"):
        target = {"items": [{"code": "512890", "qty": 347200, "name": "测试", "note": "测试"}]}
        with patch.object(paper, "_now_iso", return_value=timestamp):
            paper.create_portfolio("test", "测试", "测试", "allocation", "test", db_path=self.path,
                                   start_day=date(2026, 12, 10), target_provider=lambda *args: target)

    def close_day(self, events=None):
        return paper.step_portfolio("test", self.day, db_path=self.path, ready_provider=lambda day: True,
                                    bars_provider=lambda codes, day: {"512890": self.bar},
                                    actions_provider=lambda codes, day: events or {})

    def test_late_creation_skips_open_and_no_first_day_return(self):
        self.create("2026-12-11T13:51:45+08:00")
        detail = paper.portfolio_detail("test", self.path)
        self.assertIsNone(detail["daily_return"])
        self.assertEqual(detail["pending_orders"][0]["exec_day"], "2026-12-14")
        self.close_day()
        self.assertFalse(paper.portfolio_detail("test", self.path)["holdings"])
        self.assertEqual(paper._executable_open("2026-12-11", "2026-12-11T09:24:59+08:00"), "2026-12-11")
        self.assertEqual(paper._executable_open("2026-12-11", "2026-12-11T09:25:00+08:00"), "2026-12-14")

    def test_open_review_uses_the_same_order_clock_as_observation(self):
        from invest.app.pages.mobile import paper_detail

        self.create()
        self.close_day()
        stamps = [("2026-12-11T01:24:59+00:00", 0), ("2026-12-11T09:25:00+08:00", 1),
                  ("2026-12-10T17:59:59+08:00", 1), ("无时间", 1)]
        for timestamp, replay in stamps:
            with self.subTest(timestamp=timestamp):
                with closing(paper._connect(self.path)) as conn, conn:
                    conn.execute("UPDATE port_paper_order SET created_at=?", (timestamp,))
                detail = paper.portfolio_detail("test", self.path)
                notice = detail["nn_auction_warning"]
                self.assertEqual(detail["replay_count"], replay)
                fill, = detail["recent_fills"]
                self.assertIs(fill["replay"], bool(replay))
                self.assertEqual(fill["requested_qty"], fill["qty"])
                self.assertNotIn("partial_note", fill)
                self.assertEqual(fill["net_cash"], -431655.91)
                self.assertEqual(fill["price"], 1.243)
                self.assertNotIn("sequence", fill)
                if not replay:
                    self.assertEqual(fill["order_time_bj"], "2026-12-11 09:24:59")
                self.assertEqual("首日模拟买入" in notice, not replay)
                self.assertEqual("已从竞价核对中排除" in notice, bool(replay))
                self.assertEqual(detail["total_pnl"], 608.09)
                with patch.object(paper, "portfolio_detail", return_value=detail):
                    phone = paper_detail("test", {})
                    self.assertEqual(phone["nn_stale_warning"], notice)
                    self.assertEqual(phone["recent_fills"], [fill])
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("DELETE FROM port_paper_order")
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["replay_count"], 1)
        self.assertIsNone(detail["recent_fills"][0]["order_time_bj"])
        self.assertIsNone(detail["recent_fills"][0]["requested_qty"])
        self.assertNotIn("partial_note", detail["recent_fills"][0])
        self.assertTrue(detail["recent_fills"][0]["replay"])
        self.assertNotIn("首日模拟买入", detail["nn_auction_warning"])

    def test_partial_open_and_close_report_only_booked_cash_and_no_pending_remainder(self):
        from invest.app.pages.mobile import paper_detail

        self.create()
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("UPDATE port_paper_order SET qty=1000")
            conn.execute("UPDATE port_paper_account SET cash=1000")
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"512890": self.bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["partial"], 1)
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 0)
        detail = paper.portfolio_detail("test", self.path)
        buy, = detail["recent_fills"]
        self.assertEqual((buy["requested_qty"], buy["qty"], buy["unfilled_qty"]), (1000, 800, 200))
        self.assertEqual((buy["order_status"], buy["net_cash"]), ("PARTIAL", -994.60))
        self.assertIn("可用现金不足，余 200 份不再挂单", buy["partial_note"])
        self.assertIn("248.60 元，未计入收支", buy["partial_note"])
        self.assertFalse(detail["pending_orders"])
        with patch.object(paper, "portfolio_detail", return_value=detail):
            phone = paper_detail("test", {})
        self.assertEqual(phone["recent_fills"], [buy])
        self.assertEqual(phone["account"]["cash"], 5.40)
        self.close_day()
        self.day = date(2026, 12, 14)
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("""INSERT INTO port_paper_order VALUES
                         ('sell', 'test', '2026-12-11', '2026-12-14', '512890', '测试', 'SELL', 900,
                          'PENDING', '测试', '2026-12-11T17:00:00+08:00', 0)""")
        self.close_day()
        closed = paper.portfolio_detail("test", self.path)
        sale, earlier = closed["recent_fills"]
        self.assertEqual(earlier, buy)
        self.assertEqual((sale["unfilled_qty"], sale["net_cash"]), (100, 994.20))
        self.assertIn("可卖持仓不足，余 100 份不再挂单", sale["partial_note"])
        self.assertEqual(closed["cash"], 999.60)
        self.assertFalse(closed["pending_orders"])

    def test_cost_replay_and_same_open_benchmark(self):
        self.create()
        self.close_day()
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("UPDATE port_paper_position SET avg_cost=1.2432")
        index = pd.DataFrame([{"trading_date": self.day, "open": 100, "close": 101}])
        with patch.object(paper, "load_index_daily", return_value=index):
            detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["floating_pnl"], 608.09)
        self.assertEqual(detail["total_pnl"], 608.09)
        attribution = detail["pnl_by_security"]
        self.assertEqual(attribution["total"], detail["total_pnl"])
        self.assertEqual(attribution["difference"], 0.)
        self.assertEqual(attribution["rows"][0]["fees"], detail["total_fees"])
        self.assertAlmostEqual(detail["observation_benchmark_return"], 0.01)
        self.assertEqual(detail["daily_pnl"], paper.list_portfolios(self.path)[0]["daily_pnl"])
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("UPDATE port_paper_order SET created_at='2026-12-11T13:51:45+08:00'")
        detail = paper.portfolio_detail("test", self.path)
        self.assertIsNone(detail["observation_return"])
        self.assertEqual(detail["replay_count"], 1)
        self.assertEqual(detail["total_pnl"], 608.09)

    def test_ex_date_new_buy_not_entitled(self):
        self.create()
        event = {"512890": {"cash_per_share": .01, "share_ratio": 0., "pay_date": "2026-12-14"}}
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"512890": self.bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value=event):
            status = paper.fill_pending_orders_at_morning_open(self.day)
        self.assertEqual(status["deferred"], 1)
        self.close_day(event)
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["receivable_cash"], 0)
        self.assertEqual(detail["floating_pnl"], 608.09)
        self.assertFalse(detail["corp_actions"])

    def test_late_dividend_preserves_close_and_settles_once(self):
        self.create()
        self.close_day()
        self.day = date(2026, 12, 14)
        self.close_day()
        before = paper.portfolio_detail("test", self.path)
        with closing(paper._connect(self.path)) as conn, conn:
            raw = [tuple(item) for item in conn.execute("SELECT * FROM port_paper_nav")]
            event = ("512890", "2026-12-11", "2026-12-14", "2026-12-15", .01)
            self.assertEqual(paper.post_missing_dividend(conn, *event)[0]["amount"], 3472.)
            self.assertEqual(paper.post_missing_dividend(conn, *event), [])
            self.assertEqual(raw, [tuple(item) for item in conn.execute("SELECT * FROM port_paper_nav")])
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["cash"], before["cash"])
        self.assertEqual(detail["receivable_cash"], 3472.)
        self.assertAlmostEqual(detail["ending_nav"] - before["ending_nav"], 3472.)
        self.assertAlmostEqual(detail["daily_pnl"] - before["daily_pnl"], 3472.)
        self.assertEqual(detail["dividend_income"], 3472.)
        self.assertFalse(detail["dividends"][0]["paid"])
        self.assertEqual(detail["pnl_by_security"]["rows"][0]["dividend"], 3472.)
        self.assertEqual(detail["pnl_by_security"]["difference"], 0.)
        self.assertEqual(paper.list_portfolios(self.path)[0]["total_pnl"], detail["total_pnl"])
        self.assertEqual(paper.step_portfolio("test", self.day, db_path=self.path)["nav"], detail["ending_nav"])
        self.day = date(2026, 12, 15)
        self.close_day()
        settled = paper.portfolio_detail("test", self.path)
        self.assertEqual(settled["receivable_cash"], 0.)
        self.assertAlmostEqual(settled["cash"] - before["cash"], 3472.)
        self.assertEqual(settled["ending_nav"], detail["ending_nav"])
        self.assertTrue(settled["dividends"][0]["paid"])
        self.assertEqual(settled["pnl_by_security"], detail["pnl_by_security"])

    def test_security_results_include_earlier_fills_and_reopened_positions(self):
        fills = [dict(code="600000", name="样例", side="BUY", qty=100, price=8., fee=.24) for _ in range(31)]
        fills.extend([dict(code="600000", name="样例", side="SELL", qty=3100, price=9., fee=22.32),
                      dict(code="600000", name="样例", side="BUY", qty=100, price=10., fee=.30),
                      dict(code="512890", name="样例基金", side="BUY", qty=100, price=2., fee=.04),
                      dict(code="512890", name="样例基金", side="SELL", qty=100, price=1.5, fee=.03)])
        positions = [dict(code="600000", name="样例", qty=100, market_value=950.)]
        dividends = [dict(code="512890", cash_amount=12.)]
        result = paper._pnl_by_security(positions, fills, dividends, 2981.87)
        self.assertEqual(result["closed_count"], 1)
        self.assertEqual(result["closed_pnl"], -38.07)
        self.assertEqual(result["rows"][0]["trades"], 33)
        self.assertEqual(result["rows"][0]["pnl"], 3019.94)
        self.assertEqual(result["difference"], 0.)

    def test_morning_trade_before_first_close_with_and_without_initial_snapshot(self):
        from invest.app.pages.mobile import paper_detail

        self.create()
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"512890": self.bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 1)
        for valuation in ("2026-12-10", None):
            if valuation is None:
                with closing(paper._connect(self.path)) as conn, conn:
                    conn.execute("DELETE FROM port_paper_nav WHERE account_id='test'")
            detail = paper.portfolio_detail("test", self.path)
            card = paper.list_portfolios(self.path)[0]
            self.assertEqual(detail["valuation_day"], valuation)
            self.assertEqual(detail["intraday_day"], "2026-12-11")
            for result in (card, detail):
                self.assertEqual((result["unsettled_count"], result["unsettled_fees"]), (1, 86.31))
            self.assertIn("盘中成交后，模拟账户现金为 568,344.09 元", detail["nn_auction_warning"])
            self.assertIn("现金、累计费用和净值将在收盘结算后更新", detail["nn_auction_warning"])
            with patch.object(paper, "portfolio_detail", return_value=detail):
                phone = paper_detail("test", {})
                self.assertEqual(phone["nn_stale_warning"], detail["nn_auction_warning"])
                self.assertEqual((phone["unsettled_count"], phone["unsettled_fees"]), (1, 86.31))
            self.assertIn("买入支出 431,655.91 元", detail["nn_auction_warning"])
            self.assertIn("已计费用 86.31 元", detail["nn_auction_warning"])
            self.assertEqual(detail["total_fees"], 0.)
            self.assertEqual(detail["pnl_by_security"]["total"], 608.09)
            self.assertEqual(detail["pnl_by_security"]["difference"], 0.)
            self.assertEqual(detail["ending_nav"], 1000000.)
            for field in ("valuation_day", "ending_nav", "cash", "total_pnl", "daily_pnl", "total_fees"):
                self.assertEqual(detail[field], card[field])
        self.close_day()
        closed = paper.portfolio_detail("test", self.path)
        self.assertIsNone(closed["intraday_day"])
        self.assertEqual((closed["unsettled_count"], closed["unsettled_fees"], closed["total_fees"]), (0, 0., 86.31))
        self.assertNotIn("盘中成交后", closed["nn_auction_warning"])
        self.assertEqual(closed["nn_auction_warning"], detail["nn_auction_warning"].split("\n", 1)[1])
        self.assertEqual(closed["cash"], 568344.09)
        self.assertEqual(closed["total_fees"], 86.31)
        self.assertEqual(closed["total_pnl"], 608.09)
        self.assertEqual(closed["pnl_by_security"]["total"], closed["total_pnl"])

    def test_unpriced_open_cannot_create_free_etf_positions(self):
        target = {"items": [{"code": "513110", "qty": 109400, "name": "纳指", "note": "模拟"}]}
        with patch.object(paper, "_now_iso", return_value="2026-12-10T18:00:00+08:00"):
            paper.create_portfolio("test", "测试", "测试", "allocation", "test", db_path=self.path,
                                   start_day=date(2026, 12, 10), target_provider=lambda *args: target)
        bar = dict(self.bar, code="513110", prev_close=2.26, close=2.26, open=0.)
        for price in (0., -1., float("nan"), float("inf"), None):
            with self.subTest(price=price):
                self.assertTrue(paper._check_limit_blocked("BUY", dict(bar, open=price)))
                self.assertTrue(paper._check_limit_blocked("SELL", dict(bar, open=price)))
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"513110": bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 0)
        self.assertEqual(paper.portfolio_detail("test", self.path)["pending_orders"][0]["exec_day"], "2026-12-11")
        paper.step_portfolio("test", self.day, db_path=self.path, ready_provider=lambda day: True,
                             bars_provider=lambda codes, day: {"513110": bar}, actions_provider=lambda codes, day: {})
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["ending_nav"], 1000000.)
        self.assertEqual(detail["cash"], 1000000.)
        self.assertFalse(detail["holdings"])
        self.assertFalse(detail["recent_fills"])
        self.assertEqual(detail["pending_orders"][0]["exec_day"], "2026-12-14")

    def test_half_cent_fee_uses_the_same_precision_for_pending_and_filled_buys(self):
        order = dict(code="600887", instrument_type="STOCK", qty=1500, side="BUY", exec_day="2026-12-14")
        with patch.object(paper, "load_bars_for_day", return_value={"600887": {"close": 34.70}}):
            result, = paper._pending_estimates([order], [], 52065.62, "2026-12-11")
        self.assertEqual(order["estimate_amount"], 52050.)
        self.assertEqual(order["estimate_fee"], 15.62)
        self.assertEqual(paper.calc_fee("STOCK", "BUY", 52050.), 15.62)
        self.assertEqual((result["balance"], result["projected_balance"]), (0., 0.))
        self.assertEqual(paper._affordable_buy_qty("600887", "STOCK", 34.70, 1500, 52065.61), 1400)

    def test_odd_etf_sale_matches_estimate_settlement_pnl_and_receipt(self):
        self.create()
        self.bar = dict(self.bar, open=1.245, close=1.245)
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("UPDATE port_paper_account SET opening_cash=10250.30,cash=10000")
            conn.execute("UPDATE port_paper_nav SET nav=10250.25,cash=10000,market_value=250.25")
            conn.execute("INSERT INTO port_paper_position VALUES ('test','512890','测试','ETF',201,?,1.245,250.25,'2026-12-10')",
                         (250.30 / 201,))
            conn.execute("UPDATE port_paper_order SET side='SELL',qty=201")
            conn.execute("""INSERT INTO port_paper_fill VALUES
                ('initial','test','2026-12-10','512890','测试','BUY',201,1.245,.05,'期初')""")
        with patch.object(paper, "load_bars_for_day", return_value={"512890": self.bar}):
            estimate, = paper.portfolio_detail("test", self.path)["pending_estimates"]
        self.assertEqual((estimate["sells"], estimate["fees"]), (250.25, .05))
        self.assertEqual((estimate["balance"], estimate["projected_balance"]), (10250.20, 10250.20))
        self.close_day()
        result = paper.portfolio_detail("test", self.path)
        self.assertEqual(result["cash"], 10250.20)
        self.assertEqual(result["ending_nav"], 10250.20)
        self.assertEqual([item["net_cash"] for item in result["recent_fills"]], [250.20, -250.30])
        self.assertIn("卖出到账 250.20 元，交易现金净额 +250.20 元", result["nn_auction_warning"])
        self.assertIn("不含上述补算", result["nn_auction_warning"])
        self.assertEqual(result["pnl_by_security"]["rows"][0]["sold"], 250.25)
        self.assertEqual(result["pnl_by_security"]["difference"], 0.)

    def test_zero_volume_at_morning_check_allows_a_later_open_on_the_same_day(self):
        self.create()
        quotes = {"512890": dict(self.bar, volume=0)}
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "_now_iso", return_value="2026-12-11T09:35:12+08:00") as clock, \
                patch.object(paper, "fetch_live_morning_open_bars", return_value=quotes), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["deferred"], 1)
            pending = paper.portfolio_detail("test", self.path)
            self.assertEqual(pending["pending_orders"][0]["exec_day"], self.day.isoformat())
            self.assertFalse(pending["recent_fills"])
            self.assertEqual(pending["account"]["cash"], 1000000.)
            clock.return_value = "2026-12-11T10:35:14+08:00"
            quotes["512890"] = self.bar
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 1)
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 0)
        self.close_day()
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(len(detail["recent_fills"]), 1)
        fill, = detail["recent_fills"]
        self.assertEqual(fill["order_time_bj"], "2026-12-10 18:00:00")
        self.assertIn("按开盘价模拟，处理时间 2026-12-11 10:35:14 北京时间", fill["reason"])
        self.assertNotIn("09:35", fill["reason"])
        self.assertFalse(fill["replay"])
        with closing(paper._connect(self.path)) as conn:
            self.assertEqual(conn.execute("SELECT reason FROM port_paper_order").fetchone()[0], fill["reason"])
        self.assertEqual(detail["total_fees"], 86.31)
        self.assertFalse(detail["pending_orders"])

    def test_blocked_sale_defers_the_dependent_buy_across_retries(self):
        self.create()
        self.close_day()
        self.day = date(2026, 12, 14)
        with closing(paper._connect(self.path)) as conn, conn:
            conn.executemany("""INSERT INTO port_paper_order VALUES
                (?, 'test', '2026-12-11', '2026-12-14', ?, '测试', ?, ?, 'PENDING', '月度目标',
                 '2026-12-11T17:00:00+08:00', 0)""",
                [("buy", "510300", "BUY", 700000), ("sell", "512890", "SELL", 347200)])
        quotes = {"510300": dict(self.bar, code="510300")}
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value=quotes), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 0)
            quotes["512890"] = dict(self.bar, volume=0)
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["deferred"], 2)
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_buys"], 0)
        orders = paper.portfolio_detail("test", self.path)["pending_orders"]
        self.assertEqual([order["exec_day"] for order in orders], ["2026-12-14", "2026-12-14"])
        self.bar = quotes["512890"]
        self.close_day()
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual([item["side"] for item in detail["pending_orders"]], ["SELL", "BUY"])
        self.assertTrue(all(item["exec_day"] == "2026-12-15" and "月度目标" in item["reason"]
                            for item in detail["pending_orders"]))

    def test_publication_after_morning_sale_uses_previous_close(self):
        self.create()
        self.close_day()
        self.day = date(2026, 12, 14)
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("""INSERT INTO port_paper_order VALUES
                         ('sell','test','2026-12-11','2026-12-14','512890','测试','SELL',347200,'PENDING','测试',
                          '2026-12-11T17:00:00+08:00',0)""")
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"512890": self.bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_sells"], 1)
        intraday = paper.portfolio_detail("test", self.path)
        self.assertEqual(intraday["intraday_day"], "2026-12-14")
        sale, buy = intraday["recent_fills"]
        self.assertEqual(sale["net_cash"], 431483.29)
        self.assertAlmostEqual(sale["net_cash"] + buy["net_cash"], intraday["account"]["cash"] - 1_000_000)
        self.assertIn("模拟账户现金为 999,827.38 元", intraday["nn_auction_warning"])
        self.assertEqual(intraday["cash"], 568344.09)
        self.assertIn("卖出到账 431,483.29 元，交易现金净额 +431,483.29 元", intraday["nn_auction_warning"])
        self.assertIn("2026-12-14 最近一次模拟卖出 1 只", intraday["nn_auction_warning"])
        self.assertEqual(intraday["total_pnl"], 608.09)
        self.assertEqual(intraday["pnl_by_security"]["closed_count"], 1)
        self.assertEqual(intraday["pnl_by_security"]["difference"], 0.)
        self.assertNotEqual(intraday["pnl_by_security"]["total"], intraday["total_pnl"])
        self.close_day({"512890": {"cash_per_share": .01, "share_ratio": 0., "pay_date": "2026-12-14"}})
        detail = paper.portfolio_detail("test", self.path)
        self.assertFalse(detail["holdings"])
        self.assertEqual(detail["dividend_income"], 3472.)
        self.assertEqual(detail["dividends"][0]["qty_before"], 347200)
        self.assertTrue(detail["dividends"][0]["paid"])
        self.assertEqual(detail["pnl_by_security"]["closed_pnl"], detail["total_pnl"])
        self.assertEqual(detail["pnl_by_security"]["rows"][0]["trades"], 2)
        self.assertEqual(detail["pnl_by_security"]["rows"][0]["dividend"], 3472.)

    def test_paper_candidates_use_implemented_distributions_only(self):
        self.create()
        stocks = pd.DataFrame([dict(code="512890", name="样例", security_id="sample"),
                               dict(code="600000", name="其他", security_id="unheld")])
        ctx = SimpleNamespace(trade_date=self.day, sample=None, item=lambda key, src, name, work, params:work())
        raw = pd.DataFrame([{"代码": "512890", "股权登记日": "2026-12-11", "方案进度": "实施分配"}])
        with patch.object(jobs, "BUSINESS_DB", self.path), patch.object(jobs, "STD_ROOT", self.path.parent), \
                patch.object(jobs.ak, "stock_fhps_em", return_value=raw) as fetch:
            held = jobs._paper_buys(ctx)
            self.assertEqual(held, {"512890": "2026-12-11"})
            self.assertEqual(jobs._paper_dividend_ids(ctx, stocks, held), {"sample"})
            self.assertEqual([call.kwargs["date"] for call in fetch.call_args_list],
                             ["20260930", "20260630", "20260331", "20251231"])
            self.close_day()
            self.assertEqual(jobs._paper_buys(ctx), held)
            raw.at[0,"方案进度"] = "预案"
            self.assertEqual(jobs._paper_dividend_ids(ctx, stocks, held), set())
            raw.at[0,"方案进度"] = "实施分配"
            raw.at[0,"股权登记日"] = "2026-12-10"
            self.assertEqual(jobs._paper_dividend_ids(ctx, stocks, held), set())
            stocks.at[0,"name"] = "XD样例"
            self.assertEqual(jobs._paper_dividend_ids(ctx, stocks, held), {"sample"})

    def test_late_split_after_morning_sell_restores_remaining_shares(self):
        self.create()
        self.close_day()
        self.day = date(2026, 12, 14)
        self.bar.update(prev_close=.622, open=.62, close=.62)
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("""INSERT INTO port_paper_order VALUES
                         ('sell','test','2026-12-11','2026-12-14','512890','测试','SELL',347200,'PENDING','测试',
                          '2026-12-11T17:00:00+08:00',0)""")
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"512890": self.bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value={}):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_sells"], 1)
        self.bar.update(prev_close=1.245)
        self.close_day({"512890": {"cash_per_share": .005, "share_ratio": 1., "pay_date": "2026-12-15"}})
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["holdings"][0]["qty"], 347200)
        self.assertAlmostEqual(detail["holdings"][0]["avg_cost"], 431655.91 / 694400)
        self.assertEqual(detail["receivable_cash"], 1736)

    def test_paper_etf_updates_keep_earlier_distributions(self):
        module = jobs.etf_actions
        path = self.path.parent / "actions.parquet"
        base = dict(code="512890", event_type="DIVIDEND", record_date=self.day, ex_date=self.day,
                    cash_div=.01, split_ratio=1., rounding_mode="floor", source="sina")
        old = pd.DataFrame([base, dict(base, code="510300")], columns=module.ACTION_COLUMNS)
        fresh = pd.DataFrame([dict(base, cash_div=.02), dict(base, ex_date=date(2026, 12, 15))],
                             columns=module.ACTION_COLUMNS)
        module._atomic_write_actions(old, path)
        with patch.object(module, "ETF_ACTIONS_PATH", path), \
                patch.object(module, "fetch_etf_actions_from_sina", return_value=fresh):
            jobs._refresh_paper_etfs(["512890"])
            jobs._refresh_paper_etfs(["512890"])
        records = module.load_etf_actions(path=path)
        self.assertEqual(records.code.tolist(), ["510300", "512890", "512890"])
        self.assertEqual(records.cash_div.tolist(), [.01, .02, .01])

    def test_distribution_uses_explicit_pay_date_when_sources_overlap(self):
        directory = self.path.parent / "corporate_actions"
        directory.mkdir()
        values = dict(security_id="sample", action_type="CASH_DIVIDEND", ex_date=self.day,
                      plan_status="实施", cash_per_share=.55, ratio_per_share=0.)
        pd.DataFrame([dict(values, source="sina", pay_date=None),
                      dict(values, source="cninfo", pay_date=self.day)]).to_parquet(
                          directory / "corporate_actions.parquet", index=False)
        with patch.object(paper.paths, "STD_ROOT", self.path.parent), \
                patch.object(paper, "_security_meta_by_code", return_value={"600000":{"security_id":"sample"}}), \
                patch.object(paper, "_load_etf_action_table", return_value=pd.DataFrame()):
            event = paper.load_corporate_actions_for_day(["600000"], self.day)["600000"]
        self.assertEqual(event["cash_per_share"], .55)
        self.assertEqual(event["pay_date"], self.day.isoformat())

    def test_sell_after_split_keeps_previous_holders_dividend(self):
        self.create()
        self.close_day()
        self.day = date(2026, 12, 14)
        self.bar.update(prev_close=1.245, open=.62, close=.62)
        event = {"512890": {"cash_per_share": .005, "share_ratio": 1., "pay_date": "2026-12-15"}}
        with closing(paper._connect(self.path)) as conn, conn:
            conn.execute("""INSERT INTO port_paper_order VALUES
                         ('sell','test','2026-12-11','2026-12-14','512890','测试','SELL',347200,'PENDING','测试',
                          '2026-12-11T17:00:00+08:00',0)""")
        with patch.object(paper.paths, "BUSINESS_DB", self.path), \
                patch.object(paper, "fetch_live_morning_open_bars", return_value={"512890": self.bar}), \
                patch.object(paper, "load_corporate_actions_for_day", return_value=event):
            self.assertEqual(paper.fill_pending_orders_at_morning_open(self.day)["filled_sells"], 0)
        self.close_day(event)
        detail = paper.portfolio_detail("test", self.path)
        self.assertEqual(detail["receivable_cash"], 1736)
        self.assertEqual(detail["holdings"][0]["qty"], 347200)
        self.assertAlmostEqual(detail["holdings"][0]["avg_cost"], 431655.91 / 694400)
        self.assertEqual(detail["daily_pnl"], -43.05)
