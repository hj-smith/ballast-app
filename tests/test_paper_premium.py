from contextlib import closing
from copy import deepcopy
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from invest.modules.data.etf_premium import etf_quote
from invest.modules.portfolio import rebalance_diff
from invest.modules.simulation import paper_premium, portfolio_paper


def quote(code, price, nav, day="2026-12-10", session="2026-12-11"):
    return etf_quote(dict(code=code, price_date=session, close=price if day == session else 2.26,
                          nav_date=day, unit_nav=nav, close_by_date={day: price}), session)


def order(code, quantity, side="BUY", day="2026-12-14"):
    return dict(code=code, side=side, qty=quantity, exec_day=day, instrument_type="ETF", projected_qty=quantity)


class PaperPremiumTest(TestCase):
    def test_pending_nav_uses_current_close_and_rounds_minimum_up(self):
        quotes = {"513110": etf_quote(dict(code="513110", price_date="2026-12-14", close=2.306), "2026-12-14"),
                  "513650": etf_quote(dict(code="513650", price_date="2026-12-14", close=1.9), "2026-12-14"),
                  "513500": etf_quote(dict(code="513500", price_date="2026-12-11", close=1.05), "2026-12-14")}
        orders = [order("513650", 200), order("513500", 100)]
        positions = [dict(code="513110", qty=100)]
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-14")):
            review = paper_premium.premium_review(positions, orders)
            self.assertEqual(review.count("溢价不超过 5%"), 1)
            self.assertIn("513110 2026-12-14 收盘 2.306 元，同日单位净值至少需 2.1962 元", review)
            self.assertIn("513650 2026-12-14 收盘 1.900 元，同日单位净值至少需 1.8096 元", review)
            self.assertEqual(review.count("同日单位净值至少需"), 2)
            self.assertIn("实际净值待公布，待单不变", review)
            quotes["513650"] = etf_quote(dict(code="513650", price_date="2026-12-14", close=2.1), "2026-12-14")
            self.assertIn("至少需 2.0000 元", paper_premium.premium_review([], orders))
            quotes["513650"] = quote("513650", 2.1, 2., "2026-12-14", "2026-12-14")
            self.assertNotIn("至少需", paper_premium.premium_review([], orders))

    def test_pending_nav_does_not_reuse_a_pre_split_price_or_suspended_quote(self):
        inputs = dict(code="513110", price_date="2026-12-14", close=1.153, unit_nav=1.993,
                      nav_date="2026-12-10", close_by_date={"2026-12-10": 2.338})
        quotes = {"513110": etf_quote(inputs, "2026-12-14")}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-14")), \
                patch.object(paper_premium, "split_events", return_value={"513110": [("2026-12-11", 2, "floor")]}):
            positions = [dict(code="513110", qty=200, updated_day="2026-12-14")]
            text = paper_premium.premium_review(positions, [])
            self.assertIn("至少需 1.0981 元", text)
            self.assertIn("实际净值待公布）", text)
            self.assertNotIn("待单", text)
            self.assertNotIn("待单不变", paper_premium.premium_review(positions, [order("513500", 100)]))
            self.assertIn("现持 200 份（-34.50 元）", text)
            for flag in ("is_suspended", "is_missing_price"):
                quotes["513110"] = etf_quote({**inputs, flag: True}, "2026-12-14")
                self.assertNotIn("至少需", paper_premium.premium_review(positions, []))

    def test_common_prices_only_loads_thirty_joint_days_and_needs_a_loader(self):
        dates = pd.date_range("2026-10-01", periods=45)
        actual = {"nav_date": str(dates[-1].date())}
        reference = {"nav_date": str(dates[-2].date())}
        lookup = Mock(return_value={})
        with closing(portfolio_paper._connect(":memory:")) as conn, \
                patch.object(paper_premium, "last_closed_session", return_value="2026-12-14"):
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            conn.executemany("INSERT INTO etf_nav VALUES (?,?,?)", [
                (code, str(stamp.date()), 1.) for code in ("513110", "513100") for stamp in dates])
            for loader in (None, lookup):
                self.assertIsNone(paper_premium._common_prices(conn, loader, "513110", "513100", actual, reference))
            lookup.assert_called_once_with({"513110", "513100"}, dates[-31].date(), dates[-2].date())

    def test_index_comparison_uses_held_units_and_equal_nav_amount(self):
        positions = [dict(code="513110", qty=1000), dict(code="513650", qty=2000)]
        orders = [order("513110", 800, "SELL")]
        quotes = {"513110": quote("513110", 2.2, 2.), "513100": quote("513100", 1.15, 1.),
                  "513650": quote("513650", 1.98, 2.), "513500": quote("513500", 3.92, 4.)}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")) as fetch:
            result = paper_premium.premium_review(positions, orders)
        fetch.assert_called_once_with(set(quotes), db_path=None)
        self.assertIn("2026-12-10 纳斯达克100，实持 513110 +10.00%，回测标的 513100 +15.00%，相差 -5.00 个百分点（-100.00 元）", result)
        self.assertIn("标普500，实持 513650 -1.00%，回测标的 513500 -2.00%，相差 +1.00 个百分点（+40.00 元）", result)
        self.assertIn("负数表示实持或待买基金的溢价更低", result)
        self.assertIn("（-100.00 元），2026-12-14 待单预计成交后 200 份（-20.00 元）", result)
        self.assertIn("现持合计 -160.00 元，待单预计成交后合计 +0.00 元", result)
        self.assertNotIn("513100 2026", result)

    def test_index_comparison_requires_same_day_and_excludes_unfilled_orders(self):
        positions = [dict(code="513300", qty=200)]
        quotes = {"513300": quote("513300", 2.20, 2., "2026-12-11"),
                  "513100": quote("513100", 1.18, 1.), "513650": quote("513650", 3., 3.)}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")) as fetch:
            result = paper_premium.premium_review(positions, [dict(order("513650", 100), projected_qty=0)])
            fetch.assert_called_once_with(set(quotes), db_path=None)
            self.assertIn("实持 513300 与回测标的 513100 缺少同日折溢价", result)
            self.assertNotIn("个百分点", result)
            self.assertNotIn("513500", result)
            quotes["513100"] = quote("513100", 1.18, 1., "2026-12-11")
            self.assertIn("相差 -8.00 个百分点（-32.00 元）", paper_premium.premium_review(positions, []))
            self.assertNotIn("同指数", paper_premium.premium_review([dict(code="513100", qty=100)], []))
            del quotes["513100"]
            self.assertIn("暂不比较", paper_premium.premium_review(positions, []))

    def test_new_account_compares_only_projected_buys_with_their_benchmarks(self):
        orders = [dict(order("513110", 1000), projected_qty=400), dict(order("513650", 500), projected_qty=None)]
        quotes = {"513110": quote("513110", 2.2, 2.), "513100": quote("513100", 1.15, 1.),
                  "513650": quote("513650", 1.98, 2.)}
        before = deepcopy(orders)
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")) as fetch:
            result = paper_premium.premium_review([], orders)
            fetch.assert_called_once_with(set(quotes), db_path=None)
            self.assertIn("2026-12-10 纳斯达克100，待买 513110 +10.00%，回测标的 513100 +15.00%，"
                          "相差 -5.00 个百分点，2026-12-14 待单预计成交后 400 份（-40.00 元）", result)
            self.assertNotIn("实持 513110", result)
            self.assertNotIn("标普500", result)
            del quotes["513100"]
            self.assertIn("待买 513110 与回测标的 513100 缺少同日折溢价", paper_premium.premium_review([], orders))
        self.assertEqual(orders, before)

    def test_invalid_projected_buys_and_zero_quotes_do_not_create_comparisons(self):
        quotes = {"513110": quote("513110", 2.2, 2.), "513100": quote("513100", 1.15, 1.)}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")):
            invalid = dict(order("513110", 200), projected_qty=-100)
            review = paper_premium.premium_review([], [invalid])
            self.assertIn("待单预计成交后 份额待定", review)
            self.assertNotIn("待买 513110", review)
            for field in ("historical_close", "unit_nav"):
                with patch.dict(quotes["513110"], {field: 0}):
                    review = paper_premium.premium_review([dict(code="513110", qty=100)], [])
                    self.assertIn("折溢价未知", review)
                    self.assertIn("暂不比较", review)
                    self.assertNotIn("个百分点", review)

    def test_comparison_projects_in_date_order_through_split_and_sale(self):
        orders = [order("513110", 200, "SELL", "2026-12-15"), order("513110", 100)]
        quotes = {"513110": quote("513110", 2.2, 2.), "513100": quote("513100", 1.15, 1.)}
        holdings = [dict(code="513110", qty=100, updated_day="2026-12-11")]
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")), \
                patch.object(paper_premium, "split_events", return_value={"513110": [("2026-12-15", 2, "floor")]}):
            review = paper_premium.premium_review(holdings, orders)
            self.assertIn("（-10.00 元），2026-12-15 待单预计成交后 200 份（-10.00 元）", review)
            orders[0]["projected_qty"] = None
            self.assertIn("（-10.00 元），2026-12-15 待单预计成交后 份额待定",
                          paper_premium.premium_review(holdings, orders))

    def test_index_comparison_converts_splits_before_rounding(self):
        positions = [dict(code="513110", qty=2000, updated_day="2026-12-11")]
        quotes = {"513110": quote("513110", 2.338, 1.993), "513100": quote("513100", 1.23, 1.1)}
        events = pd.DataFrame([dict(code="513110", ex_date="2026-12-11", split_ratio=2)])
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")), \
                patch.object(paper_premium, "ETF_ACTIONS_PATH") as path, \
                patch.object(paper_premium, "load_etf_actions", return_value=events):
            path.is_file.return_value = True
            result = paper_premium.premium_review(positions, [])
        self.assertIn("现持 2,000 份（-345.00 元）", result)
        self.assertIn("相差 +5.49 个百分点（+109.46 元）", result)

    def test_common_session_requires_two_valid_closes_and_converts_the_earlier_units(self):
        holdings = [dict(code="513110", qty=2000, updated_day="2026-12-11")]
        quotes = {"513110": quote("513110", 1.12, 1., "2026-12-11"),
                  "513100": quote("513100", 1.21, 1., "2026-12-10")}
        events = pd.DataFrame([dict(code="513110", ex_date="2026-12-11", split_ratio=2)])
        bars = {"2026-12-10": {"513110": dict(close=2.4, volume=0), "513100": dict(close=1.21, volume=10)},
                "2026-12-09": {"513110": dict(close=2.2, volume=100), "513100": dict(close=1.15, volume=120)}}
        lookup = Mock(return_value=bars)
        with closing(portfolio_paper._connect(":memory:")) as conn, \
                patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")), \
                patch.object(paper_premium, "last_closed_session", return_value="2026-12-11"), \
                patch.object(paper_premium, "ETF_ACTIONS_PATH") as path, \
                patch.object(paper_premium, "load_etf_actions", return_value=events):
            path.is_file.return_value = True
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            conn.executemany("INSERT INTO etf_nav VALUES (?,?,?)", [
                ("513110", "2026-12-11", 1.), ("513110", "2026-12-10", 2.), ("513100", "2026-12-10", 1.),
                ("513110", "2026-12-09", 2.), ("513100", "2026-12-09", 1.)])
            review = paper_premium.premium_review(holdings, [], conn=conn, load_bars=lookup)
            lookup.assert_called_once_with(set(quotes), date(2026, 12, 9), date(2026, 12, 10))
            self.assertIn("2026-12-09 纳斯达克100，实持 513110 +10.00%", review)
            self.assertIn("相差 -5.00 个百分点（-100.00 元）", review)
            self.assertIn("现持 2,000 份（-240.00 元）", review)
            for invalid in (-2.2, 0, float("nan"), float("inf")):
                with patch.dict(quotes["513110"]["close_by_date"], {"2026-12-10": invalid}):
                    self.assertEqual(paper_premium.premium_review(holdings, [], conn=conn, load_bars=lookup), review)
            with patch.dict(bars["2026-12-10"]["513110"], close=float("inf"), volume=100):
                self.assertEqual(paper_premium.premium_review(holdings, [], conn=conn, load_bars=lookup), review)
            quotes["513110"]["premium"] = None
            review = paper_premium.premium_review([], [order("513110", 200)], close_day="2026-12-11",
                                                  conn=conn, load_bars=lookup)
            self.assertIn("2026-12-09 纳斯达克100，待买 513110", review)
            self.assertIn("相差 -5.00 个百分点，2026-12-14 待单预计成交后 200 份（-10.00 元）", review)
            del bars["2026-12-09"]["513100"]
            self.assertIn("暂不比较", paper_premium.premium_review(holdings, [], conn=conn, load_bars=lookup))

    def test_late_nav_in_wal_reaches_both_reviews_immediately(self):
        day = "2026-12-11"
        fill = dict(code="513100", side="BUY", trading_date=day, qty=100, price=2.0, fee=.04, replay=False)
        meta = {"513100": dict(instrument_type="ETF", security_id="ETF.SSE.513100")}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "daily_bars/year=2026"
            data.mkdir(parents=True)
            pd.DataFrame([dict(security_id="ETF.SSE.513100", trading_date=date(2026, 12, 11),
                               close=2.1, volume=20000, amount=42000)]).to_parquet(data / "part-000.parquet")
            path = root / "trial.db"
            with closing(portfolio_paper._connect(path)) as conn, patch.object(rebalance_diff.paths, "STD_ROOT", root), \
                    patch.object(rebalance_diff, "last_closed_session", return_value=day), \
                    patch.object(rebalance_diff, "_load_security_maps", return_value=(meta, {}, {})):
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL, iopv REAL)")
                conn.commit()
                held = [dict(code="513100", qty=100)]
                loader = Mock(return_value={day: {"513100": dict(close=2.1, volume=20000)}})
                self.assertIn("折溢价未知", paper_premium.premium_review(held, [], path))
                self.assertIn("至少需 2.0000 元", paper_premium.premium_review(held, [], path))
                self.assertIn("单位净值待补", paper_premium.fill_review(conn, [fill], day, loader))
                conn.execute("INSERT INTO etf_nav VALUES ('513100',?,2.0,NULL)", (day,))
                conn.commit()
                self.assertIn("收盘溢价 5.00%", paper_premium.premium_review(held, [], path))
                self.assertNotIn("至少需", paper_premium.premium_review(held, [], path))
                self.assertIn("当日单位净值 2.0000 元 -0.04 元", paper_premium.fill_review(conn, [fill], day, loader))

    def test_cross_border_fill_waits_for_close_and_matching_nav_then_updates_without_rebooking(self):
        from invest.app.pages.mobile import paper_detail

        with TemporaryDirectory() as folder:
            path = Path(folder) / "trial.db"
            target = {"items": [dict(code="513110", qty=200, name="纳指", note="测试")]}
            with patch.object(portfolio_paper, "_now_iso", return_value="2026-12-10T17:00:00+08:00"):
                portfolio_paper.create_portfolio("test", "观察", "测试", "allocation", "test", db_path=path,
                    start_day=date(2026, 12, 10), target_provider=lambda *args: target)
            with closing(portfolio_paper._connect(path)) as conn, conn:
                conn.execute("UPDATE port_paper_account SET cash=250, opening_cash=250")
            day = date(2026, 12, 11)
            bar = dict(code="513110", instrument_type="ETF", prev_close=2., open=2.014, close=2.025, volume=20000)
            quotes = {"513110": quote("513110", 2., 1.9)}
            with patch.object(portfolio_paper.paths, "BUSINESS_DB", path), \
                    patch.object(portfolio_paper, "fetch_live_morning_open_bars", return_value={"513110": bar}), \
                    patch.object(portfolio_paper, "load_corporate_actions_for_day", return_value={}), \
                    patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, day.isoformat())):
                self.assertEqual(portfolio_paper.fill_pending_orders_at_morning_open(day)["partial"], 1)
                with patch.object(portfolio_paper, "load_bars_for_day") as lookup:
                    opening = portfolio_paper.portfolio_detail("test", path)
                    lookup.assert_not_called()
                text = opening["premium_review"]
                self.assertIn("2026-12-11 跨境模拟成交", text)
                self.assertIn("513110 买入 100 份，费用 0.04 元，含费每份 2.01440 元", text)
                self.assertIn("等待当日收盘和单位净值", text)
                self.assertNotIn("较当日收盘价", text)
                portfolio_paper.step_portfolio("test", day, db_path=path, ready_provider=lambda day: True,
                                              bars_provider=lambda codes, day: {"513110": bar})
                with patch.object(portfolio_paper, "load_review_bars", return_value={day.isoformat(): {"513110": bar}}):
                    prior = portfolio_paper.portfolio_detail("test", path)
                    self.assertIn("较当日收盘价 2.025 元 +1.06 元", prior["premium_review"])
                    self.assertIn("当日单位净值待补", prior["premium_review"])
                    with closing(portfolio_paper._connect(path)) as conn, conn:
                        conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
                        conn.executemany("INSERT INTO etf_nav VALUES ('513110',?,?)",
                                         [("2026-12-10", 1.9), ("2026-12-14", 2.1)])
                    self.assertEqual(portfolio_paper.portfolio_detail("test", path)["premium_review"], prior["premium_review"])
                    with closing(portfolio_paper._connect(path)) as conn, conn:
                        conn.execute("INSERT INTO etf_nav VALUES ('513110','2026-12-11',2.0025)")
                    final = portfolio_paper.portfolio_detail("test", path)
                    self.assertIn("较当日单位净值 2.0025 元 -1.19 元", final["premium_review"])
                    for key in ("account", "holdings", "recent_fills", "ending_nav", "total_fees", "pending_orders"):
                        self.assertEqual(prior[key], final[key])
                    with patch.object(portfolio_paper, "portfolio_detail", return_value=final):
                        self.assertEqual(paper_detail("test", {})["nn_stale_warning"].count(final["premium_review"]), 1)
                        phone = paper_detail("test", {}, separate_reviews=True)
                        self.assertEqual(phone["premium_review"], final["premium_review"])
                        self.assertEqual(phone["nn_auction_warning"], final["nn_auction_warning"])
                        self.assertFalse(phone["nn_stale_warning"])

    def test_phone_separates_signal_auction_and_all_premium_days_without_changing_old_clients(self):
        from invest.app.pages.mobile import paper_detail

        review = "2026-12-09 跨境模拟成交\n300 份\n\n2026-11-27 跨境模拟成交\n110,400 份"
        for stale in ("", "请核对最新信号。"):
            for auction in ("", "首日模拟买入 5 只。"):
                for premium in ("", review):
                    detail = dict(account={"strategy_ref": "test"}, nn_stale_warning=stale,
                                  nn_auction_warning=auction, premium_review=premium)
                    with self.subTest(stale=stale, auction=auction, premium=premium), \
                            patch.object(portfolio_paper, "portfolio_detail", return_value=detail):
                        phone = paper_detail("test", {}, separate_reviews=True)
                        legacy = paper_detail("test", {})
                        self.assertEqual(phone.pop("premium_review"), premium)
                        self.assertEqual(phone.pop("nn_auction_warning"), auction)
                        self.assertEqual(phone.pop("nn_stale_warning"), stale)
                        expected = f"{stale} {auction}".strip()
                        self.assertEqual(legacy.pop("nn_stale_warning"), f"{expected}\n{premium}".strip())
                        self.assertEqual(phone, legacy)

    def test_sale_uses_received_cash_excludes_replays_and_never_uses_stale_prices(self):
        fill = dict(code="513100", side="SELL", trading_date="2026-12-10", qty=1000, price=2.101,
                    fee=.42, replay=False)
        rows = [dict(fill, trading_date="2026-12-11", replay=True), dict(fill, code="518880"),
                fill, dict(fill, trading_date="2026-12-09", qty=7000)]
        with closing(portfolio_paper._connect(":memory:")) as conn:
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            conn.execute("INSERT INTO etf_nav VALUES ('513100','2026-12-10',2.0)")

            def load(codes, start, end):
                self.assertEqual(set(codes), {"513100"})
                self.assertEqual((start, end), (date(2026, 12, 9), date(2026, 12, 10)))
                return {"2026-12-09": {"513100": dict(close=2.2, volume=0)}}

            text = paper_premium.fill_review(conn, rows, "2026-12-11", load)
            self.assertIn("2026-12-10 跨境模拟成交", text)
            self.assertIn("513100 卖出 1,000 份，费用 0.42 元，含费每份 2.10058 元", text)
            self.assertIn("当日收盘价待补", text)
            self.assertIn("较当日单位净值 2.0000 元 +100.58 元", text)
            self.assertIn("7,000 份", text)
            self.assertIn("当日单位净值待补", text.split("2026-12-09 跨境模拟成交")[1])
            self.assertNotIn("518880", text)
            self.assertEqual(paper_premium.fill_review(conn, rows[:2], "2026-12-11", load), "")

    def test_oversold_projection_stops_at_first_unfunded_sale(self):
        quotes = {"513110": quote("513110", 2.2, 2.), "513100": quote("513100", 1.15, 1.)}
        orders = [order("513110", 200, "SELL"), order("513110", 100, day="2026-12-15")]
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")):
            review = paper_premium.premium_review([dict(code="513110", qty=100)], orders)
        self.assertEqual(review.count("待单预计成交后 份额待定"), 2)
        self.assertNotIn("-100 份", review)
        self.assertNotIn("2026-12-15", review)
        self.assertIn("现持 100 份（-20.00 元）", review)

    def test_invalid_fills_do_not_create_cash_or_price_totals(self):
        day = "2026-12-14"
        buy = dict(code="513650", side="BUY", qty=26000, price=1.894, fee=9.85)
        other = dict(code="513110", side="BUY", qty=49600, price=2.304, fee=22.86)
        bars = {"513650": dict(close=1.9, volume=500), "513110": dict(close=2.306, volume=float("inf"))}
        navs = {(day, "513650"): 1.8, (day, "513110"): 2.1}
        review = paper_premium._day_review(day, [buy, other], bars, navs, explain=True)
        self.assertIn("跨境成交现金净流出 163,555.11 元", review)
        self.assertIn("收盘价还缺 1 笔", review)
        self.assertIn("扣费后较单位净值合计", review)
        self.assertNotIn("扣费后较收盘价合计", review)
        bars["513110"]["volume"] = 100
        for bad in [dict(price=-1), dict(price=float("inf")), dict(qty=0), dict(qty=float("inf")), dict(price=None)]:
            text = paper_premium._day_review(day, [buy, {**other, **bad}], bars, navs, explain=True)
            self.assertIn("费用合计 32.71 元", text)
            self.assertIn("成交待核", text)
            self.assertIn("较当日收盘价 1.900 元 +146.15 元", text)
            self.assertNotIn("扣费后较", text)
            self.assertNotIn("现金净流出", text)
        complete = paper_premium._day_review(day, [buy, other], bars, navs, explain=True)
        self.assertIn("扣费后较收盘价合计 +222.49 元", complete)
        sales = paper_premium._day_review(day, [dict(buy, side="SELL"), dict(other, side="SELL")],
                                         bars, navs, explain=True)
        self.assertIn("跨境成交现金净流入 163,489.69 元", sales)

    def test_review_uses_full_precision_daily_vwap_independently_of_close_and_nav(self):
        day = date(2026, 12, 14)
        frame = pd.DataFrame([
            dict(d=day, code="513650", close=1.900, volume=171447400, amount=324965535, low=1.887, high=1.907),
            dict(d=day, code="513110", close=2.306, volume=110807600, amount=255279059, low=2.289, high=2.317),
        ])
        with patch.object(portfolio_paper, "_bar_frame", return_value=frame), \
                patch.object(portfolio_paper, "_security_meta_by_code", return_value={}):
            bars = portfolio_paper.load_review_bars(set(frame.code), day, day)[day.isoformat()]
        batch = [dict(code="513650", side="BUY", qty=26000, price=1.894, fee=9.85),
                 dict(code="513110", side="BUY", qty=49600, price=2.304, fee=22.86)]
        text = paper_premium._day_review(day.isoformat(), batch, bars, {}, explain=True)
        self.assertIn("较当日成交均价 1.895424 元 +27.18 元", text)
        self.assertIn("较当日成交均价 2.303805 元 -32.55 元", text)
        self.assertIn("扣费后较成交均价合计 -5.37 元", text)
        self.assertIn("扣费后较收盘价合计 +222.49 元", text)
        self.assertIn("跨境成交现金净流出 163,555.11 元", text)
        self.assertIn("单位净值还缺 2 笔", text)
        for invalid in [dict(amount=0), dict(amount=None), dict(amount=float("inf")), dict(low=2),
                        dict(high=1.8), dict(amount=32496553500), dict(high=float("nan"))]:
            altered = {**bars, "513650": {**bars["513650"], **invalid}}
            partial = paper_premium._day_review(day.isoformat(), batch, altered, {}, explain=False)
            self.assertIn("成交均价还缺 1 笔", partial)
            self.assertNotIn("扣费后较成交均价合计", partial)
            self.assertIn("扣费后较收盘价合计 +222.49 元", partial)
        bars["513650"]["close"] = None
        sale = paper_premium._day_review(day.isoformat(), [dict(batch[0], side="SELL")], bars, {}, explain=True)
        self.assertIn("较当日成交均价 1.895424 元 -46.88 元", sale)
        self.assertIn("当日收盘价待补", sale)

    def test_daily_comparison_nets_buys_and_sales_and_waits_for_each_complete_price_set(self):
        buy = dict(code="513500", side="BUY", trading_date="2026-12-09", qty=300, price=2.5,
                   fee=.15, replay=False)
        sell = dict(buy, code="513100", side="SELL", qty=100, price=2.123, fee=.04)
        rows = [buy, sell, dict(buy, replay=True), dict(sell, code="518880")]
        bars = {"513500": dict(close=2.51, volume=500, amount=1252, low=2.49, high=2.52),
                "513100": dict(close=2.10, volume=0, amount=422, low=2.10, high=2.13)}
        loader = Mock(return_value={"2026-12-09": bars})
        with closing(portfolio_paper._connect(":memory:")) as conn:
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            conn.execute("INSERT INTO etf_nav VALUES ('513100','2026-12-09',1.7939)")
            intraday = paper_premium.fill_review(conn, rows, "2026-12-08", loader)
            loader.assert_not_called()
            self.assertIn("共 2 笔，费用合计 0.19 元。", intraday)
            self.assertIn("跨境成交现金净流出 537.89 元", intraday)
            self.assertIn("含费支出 750.15 元", intraday)
            self.assertIn("扣费到账 212.26 元", intraday)
            self.assertNotIn("扣费后较", intraday)
            self.assertNotIn("成交均价", intraday)
            partial = paper_premium.fill_review(conn, rows, "2026-12-09", loader)
            self.assertIn("收盘价还缺 1 笔，暂不合计，单位净值还缺 1 笔，暂不合计", partial)
            self.assertNotIn("扣费后较", partial)
            bars["513100"]["volume"] = 200
            closed = paper_premium.fill_review(conn, rows, "2026-12-09", loader)
            self.assertIn("扣费后较成交均价合计 +2.31 元", closed)
            self.assertIn("扣费后较收盘价合计 +5.11 元，单位净值还缺 1 笔，暂不合计", closed)
            conn.execute("INSERT INTO etf_nav VALUES ('513500','2026-12-09',2.3021)")
            complete = paper_premium.fill_review(conn, rows, "2026-12-09", loader)
            self.assertIn("扣费后较收盘价合计 +5.11 元，扣费后较单位净值合计 -26.65 元", complete)
            self.assertNotIn("暂不合计", complete)

    def test_earlier_large_purchases_remain_visible_after_later_small_sales(self):
        buy = dict(trading_date="2026-11-27", side="BUY", replay=False)
        sell = dict(trading_date="2026-12-09", side="SELL", replay=False)
        rows = [dict(buy, code="513500", qty=50200, price=2.505, fee=25.15),
                dict(sell, code="513100", qty=100, price=2.123, fee=.04),
                dict(buy, code="513100", qty=60200, price=2.1, fee=25.28),
                dict(sell, code="513500", qty=200, price=2.555, fee=.10)]
        with closing(portfolio_paper._connect(":memory:")) as conn:
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            conn.executemany("INSERT INTO etf_nav VALUES (?,?,?)", [
                ("513100", "2026-12-09", 1.7939), ("513500", "2026-12-09", 2.3021)])
            loader = Mock(return_value={})
            before = paper_premium.fill_review(conn, rows, "2026-12-11", loader)
            self.assertEqual(before.count("当日单位净值待补"), 2)
            conn.executemany("INSERT INTO etf_nav VALUES (?,?,?)", [
                ("513500", "2026-11-27", 2.3144), ("513100", "2026-11-27", 1.7852)])
            text = paper_premium.fill_review(conn, rows, "2026-12-11", loader)
            self.assertEqual(text.count("同日净值可能包含成交后的海外行情"), 1)
            self.assertIn("不能用净值差额判断成交时的溢价", text)
            recent, earlier = text.split("\n\n")
            self.assertEqual(recent, before.split("\n\n")[0])
            for line in ("2026-12-09", "+50.48 元", "+32.87 元"):
                self.assertIn(line, recent)
            self.assertIn("收盘价还缺 2 笔，暂不合计，扣费后较单位净值合计 +83.35 元", recent)
            self.assertIn("费用合计 50.43 元", earlier)
            self.assertIn("扣费后较单位净值合计 -28,569.51 元", earlier)
            for line in ("2026-11-27", "50,200 份", "60,200 份", "-9,593.27 元", "-18,976.24 元"):
                self.assertIn(line, earlier)

    def test_late_nav_is_shown_for_older_fills_even_during_a_new_trade_day(self):
        old = dict(code="513500", side="BUY", trading_date="2026-11-27", qty=50200, price=2.505,
                   fee=25.15, replay=False)
        recent = dict(old, trading_date="2026-12-14", qty=300)
        fills = [old, recent, dict(old, code="513100", qty=60200, price=2.1, fee=25.28)]
        with closing(portfolio_paper._connect(":memory:")) as conn:
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            conn.execute("INSERT INTO etf_nav VALUES ('513500','2026-11-27',2.0)")
            loader = Mock(return_value={"2026-11-27": {"513500": dict(close=2.51, volume=500)}})
            text = paper_premium.fill_review(conn, fills, "2026-12-11", loader)
            loader.assert_called_once_with({"513100", "513500"}, date(2026, 11, 27), date(2026, 11, 27))
            self.assertEqual(text.count("跨境模拟成交"), 2)
            latest, earlier = text.split("\n\n")
            self.assertIn("等待当日收盘", latest)
            self.assertNotIn("较当日", latest)
            self.assertIn("2026-11-27 跨境模拟成交", earlier)
            self.assertIn("当日单位净值 2.0000 元 -25,376.15 元", earlier)
            self.assertIn("当日单位净值待补", earlier)
            conn.execute("INSERT INTO etf_nav VALUES ('513100','2026-11-27',1.9)")
            updated = paper_premium.fill_review(conn, fills, "2026-12-11", loader)
            self.assertIn("当日单位净值 1.9000 元 -12,065.28 元", updated)
            self.assertEqual(latest, updated.split("\n\n")[0])

    def test_ten_recent_days_share_one_query_and_web_can_expand_late_nav(self):
        days = pd.bdate_range(end="2026-12-11", periods=246).strftime("%Y-%m-%d")
        fills = [dict(code="513100", side="BUY", trading_date=day, qty=100, price=1.8, fee=.04, replay=False)
                 for day in days]
        fills.append(dict(fills[-1], qty=200))
        fills.append(dict(fills[0], replay=True))
        prices = {day: {"513100": dict(close=1.9, volume=200)} for day in days}
        load = Mock(return_value=prices)
        with closing(portfolio_paper._connect(":memory:")) as conn:
            conn.execute("CREATE TABLE etf_nav (code TEXT, as_of TEXT, unit_nav REAL)")
            brief = paper_premium.fill_review(conn, fills, days[-1], load)
            load.assert_called_once_with({"513100"}, date.fromisoformat(days[-10]), date.fromisoformat(days[-1]))
            self.assertEqual(brief.count("含费每份"), 11)
            self.assertIn("更早的 236 日", brief)
            self.assertNotIn(days[0], brief)
            conn.execute("INSERT INTO etf_nav VALUES ('513100',?,2.0)", (days[0],))
            load.reset_mock()
            history = []
            self.assertEqual(brief, paper_premium.fill_review(conn, fills, days[-1], load, history=history))
            load.assert_called_once_with({"513100"}, date.fromisoformat(days[0]), date.fromisoformat(days[-1]))
            self.assertEqual(len(history), 236)
            self.assertTrue(history[-1].startswith(days[0]))
            self.assertIn("当日单位净值 2.0000 元 +19.96 元", history[-1])
            self.assertEqual(history[-1].count("含费每份"), 1)

    def test_price_and_nav_share_a_date_and_existing_cash_limits_fills(self):
        orders = [order("513110", 200000), order("513650", 22900)]
        quotes = {"513110": quote("513110", 2.338, 1.993), "513650": quote("513650", 1.911, 1.7029)}
        bars = {"513110": {"close": 2.26}, "513650": {"close": 1.873}}
        with patch.object(portfolio_paper, "load_bars_for_day", return_value=bars), \
                patch.object(portfolio_paper, "_reference_auction", return_value=({}, {}, {})):
            portfolio_paper._pending_estimates(orders, [], 247300., "2026-12-11")
        self.assertEqual([row["projected_qty"] for row in orders], [109400, 0])
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")):
            review = paper_premium.premium_review([], orders)
            self.assertIn("2026-12-11 折溢价未知", review)
            self.assertIn("2026-12-10 收盘溢价 17.31%", review)
            self.assertIn("价格变化 -14.76%", review)
            self.assertIn("109,400 份（-37,743.00 元）", review)
            self.assertIn("委托买 200,000 份，预计可买 109,400 份", review)
            self.assertIn("待单预计成交后合计 -37,743.00 元", review)
            orders[1]["projected_qty"] = 22900
            before = deepcopy(orders)
            self.assertIn("待单预计成交后合计 -42,508.49 元", paper_premium.premium_review([], orders))
            self.assertEqual(orders, before)

    def test_sales_and_partial_buys_are_cumulative_by_execution_day(self):
        positions = [dict(code="513110", qty=100)]
        pending = [order("513110", 100, "SELL"), order("513110", 200, day="2026-12-15")]
        prices = {"513110": quote("513110", 1.2, 1., "2026-12-11")}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")):
            review = paper_premium.premium_review(positions, pending)
        self.assertIn("现持 100 份（-20.00 元）", review)
        self.assertIn("2026-12-14 待单预计成交后 0 份", review)
        self.assertIn("2026-12-15 待单预计成交后 200 份（-40.00 元）", review)
        self.assertNotIn("未知", review)

    def test_discount_and_incomplete_data_never_create_an_aggregate(self):
        prices = {"513110": quote("513110", 1.8, 2.0), "513650": quote("513650", 2., 2., "2026-12-11")}
        orders = [order("513110", 100), order("513650", 100)]
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")):
            text = paper_premium.premium_review([], orders)
            self.assertIn("折价 10.00%", text)
            self.assertIn("100 份（+20.00 元）", text)
            self.assertIn("收盘平价", text)
            self.assertNotIn("合计", text)
            prices["513650"] = quote("513650", 2., 1.8)
            orders[1]["projected_qty"] = None
            text = paper_premium.premium_review([], orders)
            self.assertIn("份额待定", text)
            self.assertNotIn("合计", text)
            prices["513650"] = quote("513650", None, 1.8)
            text = paper_premium.premium_review([], orders)
            self.assertIn("513650 缺少同日收盘价或单位净值", text)
            self.assertNotIn("合计", text)

    def test_local_funds_skip_cross_border_prices(self):
        with patch.object(paper_premium, "fetch_market_snapshots") as fetch:
            self.assertEqual(paper_premium.premium_review([], [order("518880", 100)]), "")
            fetch.assert_not_called()

    def test_pending_projection_reaches_mobile_without_a_fill(self):
        from invest.app.pages.mobile import paper_detail

        target = {"items": [dict(code="513110", qty=109400, name="纳指", note="试算")]}
        prices = {"513110": quote("513110", 2.338, 1.993), "513100": quote("513100", 1.1, 1.)}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            with patch.object(portfolio_paper, "_now_iso", return_value="2026-12-11T17:00:00+08:00"):
                portfolio_paper.create_portfolio("test", "试算", "试算", "allocation", "test", db_path=path,
                    start_day=date(2026, 12, 11), target_provider=lambda *args: target)
            with patch.object(portfolio_paper, "load_bars_for_day", return_value={"513110": {"close": 2.26}}), \
                    patch.object(portfolio_paper, "_reference_auction", return_value=({}, {}, {})), \
                    patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")) as fetch:
                detail = portfolio_paper.portfolio_detail("test", path)
                fetch.assert_called_once_with({"513110", "513100"}, db_path=path)
        with patch.object(portfolio_paper, "portfolio_detail", return_value=detail):
            phone = paper_detail("test", {})
            separate = paper_detail("test", {}, separate_reviews=True)
        self.assertIn("-37,743.00 元", detail["premium_review"])
        self.assertIn("待买 513110", separate["premium_review"])
        self.assertIn("109,400 份（+15,939.58 元）", separate["premium_review"])
        self.assertEqual(phone["nn_stale_warning"], detail["premium_review"])
        self.assertEqual(separate["premium_review"], detail["premium_review"])
        self.assertFalse(separate["nn_stale_warning"])
        self.assertFalse(separate["nn_auction_warning"])
        self.assertFalse(detail["nn_auction_warning"])
        self.assertEqual(phone["total_fees"], 0.)
        self.assertFalse(phone["recent_fills"])
        self.assertEqual(phone["cash"], detail["account"]["opening_cash"])
        self.assertIn("待单份额按 2026-12-11 收盘价", detail["premium_review"])

    def test_split_and_consolidation_between_nav_and_holding_dates(self):
        prices = {"513110": quote("513110", 2.338, 1.993)}
        events = pd.DataFrame([dict(code="513110", ex_date=day, split_ratio=ratio)
                               for day, ratio in [("2026-12-10", 3), ("2026-12-11", 2),
                                                  ("2026-12-14", .25), ("2026-12-15", 4)]])
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")), \
                patch.object(paper_premium, "ETF_ACTIONS_PATH") as path, \
                patch.object(paper_premium, "load_etf_actions", return_value=events):
            path.is_file.return_value = True
            for day, quantity in [("2026-12-10", 1000), ("2026-12-11", 2000), ("2026-12-14", 500)]:
                position = dict(code="513110", qty=quantity, updated_day=day)
                text = paper_premium.premium_review([position], [])
                self.assertIn("（-345.00 元）", text)
                self.assertIn("价格变化 -14.76%", text)
            text = paper_premium.premium_review([], [order("513110", 2000)], close_day="2026-12-11")
            self.assertIn("2,000 份（-1,380.00 元）", text)

    def test_pending_multiday_splits_use_execution_units_for_price_inventory_and_cash(self):
        quotes = {"513110": quote("513110", 2.2, 2., "2026-12-11"),
                  "513650": quote("513650", 2., 2., "2026-12-11")}
        events = pd.DataFrame([dict(code="513110", ex_date="2026-12-14", split_ratio=.5, rounding_mode="ceil"),
                               dict(code="513110", ex_date="2026-12-15", split_ratio=2, rounding_mode="floor")])
        positions = [dict(code="513110", qty=1001, updated_day="2026-12-11"), dict(code="513650", qty=200)]
        orders = [order("513110", 100, "SELL"), order("513110", 200), order("513110", 100, day="2026-12-15")]
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(quotes, "2026-12-11")), \
                patch.object(paper_premium, "ETF_ACTIONS_PATH") as path, \
                patch.object(paper_premium, "load_etf_actions", return_value=events), \
                patch.object(portfolio_paper, "load_bars_for_day", return_value={"513110": {"close": 2.2}}), \
                patch.object(portfolio_paper, "_reference_auction", return_value=({"513110": 800}, {}, {})):
            path.is_file.return_value = True
            portfolio_paper._pending_estimates(orders, positions, 300., "2026-12-11")
            self.assertEqual([row["estimate_price"] for row in orders], [4.4, 4.4, 2.2])
            self.assertEqual([row["projected_qty"] for row in orders], [100, 100, 100])
            self.assertEqual([row["reference_shares"] for row in orders], [400, 400, 800])
            review = paper_premium.premium_review(positions, orders, close_day="2026-12-11")
            self.assertIn("现持 1,001 份（-200.20 元）", review)
            self.assertIn("2026-12-14 待单预计成交后 501 份（-200.40 元）", review)
            self.assertIn("2026-12-15 待单预计成交后 1,102 份（-220.40 元）", review)
            self.assertIn("现持合计 -200.20 元，待单预计成交后合计 -220.40 元", review)
            sales = [order("513110", 1001, "SELL")]
            portfolio_paper._pending_estimates(sales, positions, 0., "2026-12-11")
            self.assertEqual(sales[0]["projected_qty"], 501)
            self.assertEqual(positions[0]["qty"], 1001)

    def test_waiting_target_and_unavailable_sale_proceeds(self):
        pending = dict(order("513110", 500), cash_only_qty=100)
        prices = {"513110": quote("513110", 2.338, 1.993)}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")):
            text = paper_premium.premium_review([], [pending], gaps={"513650"})
            self.assertIn("若卖款未到账，预计可买 100 份", text)
            self.assertIn("513650 等待行情或溢价恢复", text)
            self.assertIn("500 份（-172.50 元）", text)
        self.assertIn("待定目标份额未纳入试算", paper_premium.premium_review([], [], gaps={"513650"}))

    def test_invalid_cash_only_is_not_a_negative_buy_or_a_zero_fill(self):
        pending = dict(order("513110", 500), projected_qty=300)
        prices = {"513110": quote("513110", 2.2, 2., "2026-12-11")}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")):
            for cash in (-100, float("-inf"), float("inf"), float("nan")):
                review = paper_premium.premium_review([], [dict(pending, cash_only_qty=cash)])
                self.assertIn("仅用现金时可买份额待核", review)
                self.assertNotIn("若卖款未到账，预计可买", review)
                self.assertIn("待单预计成交后 300 份（-60.00 元）", review)
            zero = paper_premium.premium_review([], [dict(pending, cash_only_qty=0)])
            self.assertIn("若卖款未到账，预计可买 0 份", zero)

    def test_missing_split_boundary_keeps_known_holdings_and_unaffected_funds(self):
        events = [("2026-12-14", Decimal(".5"), "floor")]
        self.assertIsNone(paper_premium.split_factor(events, "2026-12-11", None))
        self.assertIsNone(paper_premium.split_factor(events, "", "2026-12-14"))
        self.assertEqual(paper_premium.split_factor([], None, ""), 1)
        prices = {"513110": quote("513110", 2.2, 2., "2026-12-11"),
                  "513100": quote("513100", 1.15, 1., "2026-12-11")}
        holdings = [dict(code="513110", qty=200), dict(code="513100", qty=100)]
        with patch.object(paper_premium, "split_events", return_value={"513110": events}):
            for day in ("", None):
                with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, day)):
                    review = paper_premium.premium_review(holdings, [order("513110", 100, "SELL")])
                    self.assertIn("现持 200 份（份额日期缺失，金额待核）", review)
                    self.assertIn("相差 -5.00 个百分点（份额日期缺失，金额待核）", review)
                    self.assertIn("现持 100 份（-15.00 元）", review)
                    self.assertIn("待单预计成交后 份额待定", review)
                    self.assertNotIn("现持合计", review)
                    self.assertNotIn("拆合份后、成交前", review)
                    buy = paper_premium.premium_review([], [order("513110", 100)])
                    self.assertIn("待单预计成交后 100 份（-40.00 元）", buy)

    def test_oversale_after_consolidation_and_missing_order_date(self):
        events = [("2026-12-14", Decimal(".5"), "floor")]
        prices = {"513110": quote("513110", 2.2, 2., "2026-12-11")}
        holdings = [dict(code="513110", qty=200, updated_day="2026-12-11")]
        with patch.object(paper_premium, "split_events", return_value={"513110": events}), \
                patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")):
            sale = paper_premium.premium_review(holdings, [order("513110", 200, "SELL")])
            self.assertIn("拆合份后、成交前 100 份", sale)
            self.assertIn("待单预计成交后 份额待定", sale)
            self.assertNotIn("-100 份", sale)
            undated = paper_premium.premium_review(holdings, [order("513110", 100, day=None), order("513110", 100)])
            self.assertIn("执行日待定", undated)
            self.assertIn("现持 200 份（-40.00 元）", undated)
            self.assertNotIn("None", undated)

    def test_abnormal_side_fee_float_qty_and_portfolio_detail_end_to_end(self):
        day = "2026-12-14"
        buy = dict(code="513650", side="BUY", qty=26000, price=1.894, fee=9.85)
        other = dict(code="513110", side="BUY", qty=100, price=2.0, fee=0.05)
        bars = {"513650": dict(close=1.9, volume=500), "513110": dict(close=2.05, volume=500)}
        navs = {(day, "513650"): 1.8, (day, "513110"): 2.0}
        for bad_fee in (float("inf"), float("nan"), None, -1.0):
            text = paper_premium._day_review(day, [buy, {**other, "fee": bad_fee}], bars, navs, explain=True)
            self.assertIn("费用待核", text)
            self.assertIn("已核费用 9.85 元，1 笔费用待核", text)
            self.assertIn("较当日收盘价 1.900 元 +146.15 元", text)
            self.assertNotIn("Infinity", text)
            self.assertNotIn("nan", text.lower())
            self.assertNotIn("现金净", text)
        hold_text = paper_premium._day_review(day, [buy, {**other, "side": "HOLD"}], bars, navs, explain=True)
        self.assertIn("未知方向成交待核，方向无效", hold_text)
        self.assertNotIn("卖出", hold_text)
        self.assertNotIn("扣费到账", hold_text)
        self.assertNotIn("现金净", hold_text)
        frac_text = paper_premium._day_review(day, [{**other, "qty": 0.5}], bars, navs, explain=False)
        self.assertIn("513110 买入 0.5 份，费用 0.05 元", frac_text)
        self.assertIn("含费支出 1.05 元", frac_text)

        # Same-day unsorted BUY before SELL in _project_orders still executes SELL first.
        steps = list(paper_premium._project_orders(
            [order("513110", 50, "BUY"), order("513110", 100, "SELL")], [], 100, "2026-12-11"
        ))
        self.assertEqual(steps[0][1], 50)

        # End-to-end portfolio_detail must not crash on +inf price / NaN fee / HOLD side.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad_fill.db"
            with patch.object(portfolio_paper, "_now_iso", return_value="2026-12-10T17:00:00+08:00"):
                portfolio_paper.create_portfolio(
                    "bad_acct", "异常成交测试", "异常成交测试", "allocation", "test", db_path=path,
                    start_day=date(2026, 12, 10), target_provider=lambda *args: {"items": []}
                )
            with closing(portfolio_paper._connect(path)) as conn, conn:
                conn.executemany(
                    """INSERT INTO port_paper_fill
                       (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                       VALUES (?, 'bad_acct', '2026-12-11', ?, ?, ?, ?, ?, ?, 'test')""",
                    [
                        ("FILL:O1:2026-12-11", "513650", "标普ETF", "BUY", 100, 2.0, 0.05),
                        ("FILL:O2:2026-12-11", "513110", "纳指ETF", "BUY", 100, float("inf"), 0.05),
                        ("FILL:O3:2026-12-11", "513110", "纳指ETF", "HOLD", 100, 2.0, 0.05),
                        ("FILL:O4:2026-12-11", "513110", "纳指ETF", "SELL", 100, 2.0, float("inf")),
                    ],
                )
                conn.executemany(
                    """INSERT INTO port_paper_order
                       (order_id, account_id, created_at, signal_day, exec_day, code, name, side, qty, status, reason)
                       VALUES (?, 'bad_acct', '2026-12-10T18:00:00+08:00', '2026-12-10', '2026-12-11', ?, ?, ?, 100, 'FILLED', 'test')""",
                    [
                        ("O1", "513650", "标普ETF", "BUY"),
                        ("O2", "513110", "纳指ETF", "BUY"),
                        ("O3", "513110", "纳指ETF", "HOLD"),
                        ("O4", "513110", "纳指ETF", "SELL"),
                    ],
                )
            with patch.object(portfolio_paper, "load_review_bars", return_value={}), \
                    patch.object(paper_premium, "fetch_market_snapshots", return_value=({}, "2026-12-11")):
                detail = portfolio_paper.portfolio_detail("bad_acct", path)
        by_id = {f["fill_id"]: f for f in detail["recent_fills"]}
        self.assertEqual(by_id["FILL:O1:2026-12-11"]["net_cash"], -200.05)
        self.assertIsNone(by_id["FILL:O2:2026-12-11"]["net_cash"])
        self.assertIsNone(by_id["FILL:O3:2026-12-11"]["net_cash"])
        self.assertIsNone(by_id["FILL:O4:2026-12-11"]["net_cash"])
        self.assertEqual(detail["unsettled_fees"], 0.15)
        self.assertIn("513650 买入 100 份", detail["premium_review"])
        self.assertIn("未知方向成交待核", detail["premium_review"])
        self.assertIn("费用待核", detail["premium_review"])
        self.assertNotIn("Infinity", detail["premium_review"])
        nan_detail = portfolio_paper._fill_detail(dict(
            sequence=1, replay=0, code="513110", side="BUY", qty=100, price=2.0,
            fee=float("nan"), order_status="FILLED", requested_qty=100,
        ))
        self.assertIsNone(nan_detail["net_cash"])

    def test_vwap_exact_half_cent_rounding_and_flat_limit_day_tolerance(self):
        day = "2026-12-14"
        # Exact half-cent rational: 1,134,050 / 600,000 * 300 = 567.025 -> 567.03 (not 567.02)
        buy_half = dict(code="513650", side="BUY", qty=300, price=1.894, fee=0.11)
        sell_half = dict(code="513650", side="SELL", qty=300, price=1.894, fee=0.11)
        other = dict(code="513110", side="BUY", qty=49600, price=2.304, fee=22.86)
        bars = {
            "513650": dict(close=1.9, volume=600000, amount=1134050.0, low=1.88, high=1.91),
            "513110": dict(close=2.306, volume=100000000, amount=230380464.0, low=2.29, high=2.32),
        }
        review_buy = paper_premium._day_review(day, [buy_half, other], bars, {}, explain=True)
        self.assertIn("较当日成交均价 1.890083 元 -1.28 元", review_buy)
        self.assertIn("扣费后较成交均价合计 -33.83 元", review_buy)
        review_sell = paper_premium._day_review(day, [sell_half], bars, {}, explain=False)
        self.assertIn("较当日成交均价 1.890083 元 +1.06 元", review_sell)
        # Flat limit-down/up day with tiny float rounding drift (~8e-9) should pass; 100x / out-of-range rejected
        flat_ok = dict(close=1.150, volume=1000000, amount=1150000.008, low=1.150, high=1.150)
        flat_bad = dict(close=1.150, volume=1000000, amount=1160000.0, low=1.150, high=1.150)
        self.assertIsNotNone(paper_premium._daily_vwap(flat_ok))
        self.assertIsNone(paper_premium._daily_vwap(flat_bad))

    def test_load_review_bars_handles_nullable_na_and_numpy_int64(self):
        import numpy as np
        frame = pd.DataFrame({
            "d": [date(2026, 12, 14), date(2026, 12, 14)],
            "code": ["513650", "513110"],
            "close": [1.9, 2.306],
            "volume": pd.array([pd.NA, np.int64(110807600)], dtype="Int64"),
            "amount": [None, 255278000.0],
            "low": [1.88, 2.29],
            "high": [1.91, 2.32],
        })
        with patch.object(portfolio_paper, "_security_meta_by_code", return_value={}), \
                patch.object(portfolio_paper, "_bar_frame", return_value=frame):
            loaded = portfolio_paper.load_review_bars({"513650", "513110"}, date(2026, 12, 14), date(2026, 12, 14))
        self.assertNotIn("513650", loaded["2026-12-14"])
        self.assertEqual(loaded["2026-12-14"]["513110"]["volume"], 110807600)
        self.assertTrue(paper_premium._positive(np.int64(110807600)))
        self.assertFalse(paper_premium._positive(pd.NA))

    def test_abnormal_fees_string_negative_inf_never_crash_or_taint_portfolio_detail_json(self):
        import json
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad_fees.db"
            with patch.object(portfolio_paper, "_now_iso", return_value="2026-12-10T17:00:00+08:00"):
                portfolio_paper.create_portfolio(
                    "fee_acct", "异常费用测试", "异常费用测试", "allocation", "test", db_path=path,
                    start_day=date(2026, 12, 10), target_provider=lambda *args: {"items": []}
                )
            with closing(portfolio_paper._connect(path)) as conn, conn:
                conn.execute(
                    """INSERT INTO port_paper_nav
                       (account_id, trading_date, cash, market_value, nav, unit_nav)
                       VALUES ('fee_acct', '2026-12-11', 999799.95, 200.0, 999999.95, 0.99999995)"""
                )
                conn.execute(
                    """INSERT INTO port_paper_position
                       (account_id, code, name, instrument_type, qty, avg_cost, last_price, market_value, updated_day)
                       VALUES ('fee_acct', '513650', '标普ETF', 'ETF', 100, 2.0005, 2.0, 200.0, '2026-12-11')"""
                )
                conn.executemany(
                    """INSERT INTO port_paper_fill
                       (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                       VALUES (?, 'fee_acct', '2026-12-11', ?, ?, 'BUY', 100, 2.0, ?, 'test')""",
                    [
                        ("FILL:F1:2026-12-11", "513650", "标普ETF", 9.85),
                        ("FILL:F2:2026-12-11", "513650", "标普ETF", "bad"),
                        ("FILL:F3:2026-12-11", "513650", "标普ETF", float("inf")),
                        ("FILL:F4:2026-12-11", "513650", "标普ETF", -1.0),
                    ],
                )
            with patch.object(portfolio_paper, "load_review_bars", return_value={}), \
                    patch.object(paper_premium, "fetch_market_snapshots", return_value=({}, "2026-12-11")):
                detail = portfolio_paper.portfolio_detail("fee_acct", path)
        self.assertEqual(detail["total_fees"], 9.85)
        self.assertEqual(detail["holdings"][0]["avg_cost"], 2.0005)
        serialized = json.dumps(detail, allow_nan=False)
        self.assertNotIn("Infinity", serialized)
