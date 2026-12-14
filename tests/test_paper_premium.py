from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.data.etf_premium import etf_quote
from invest.modules.simulation import paper_premium, portfolio_paper


def quote(code, price, nav, day="2026-12-10", session="2026-12-11"):
    return etf_quote(dict(code=code, price_date=session, close=price if day == session else 2.26,
                          nav_date=day, unit_nav=nav, close_by_date={day: price}), session)


def order(code, quantity, side="BUY", day="2026-12-14"):
    return dict(code=code, side=side, qty=quantity, exec_day=day, instrument_type="ETF", projected_qty=quantity)


class PaperPremiumTest(TestCase):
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
        prices = {"513110": quote("513110", 2.338, 1.993)}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            with patch.object(portfolio_paper, "_now_iso", return_value="2026-12-11T17:00:00+08:00"):
                portfolio_paper.create_portfolio("test", "试算", "试算", "allocation", "test", db_path=path,
                    start_day=date(2026, 12, 11), target_provider=lambda *args: target)
            with patch.object(portfolio_paper, "load_bars_for_day", return_value={"513110": {"close": 2.26}}), \
                    patch.object(portfolio_paper, "_reference_auction", return_value=({}, {}, {})), \
                    patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")) as fetch:
                detail = portfolio_paper.portfolio_detail("test", path)
                fetch.assert_called_once_with({"513110"}, db_path=path)
        with patch.object(portfolio_paper, "portfolio_detail", return_value=detail):
            phone = paper_detail("test", {})
        self.assertIn("-37,743.00 元", detail["premium_review"])
        self.assertEqual(phone["nn_stale_warning"], detail["premium_review"])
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
            self.assertIn("2,000 份（-345.00 元）", text)

    def test_waiting_target_and_unavailable_sale_proceeds(self):
        pending = dict(order("513110", 500), cash_only_qty=100)
        prices = {"513110": quote("513110", 2.338, 1.993)}
        with patch.object(paper_premium, "fetch_market_snapshots", return_value=(prices, "2026-12-11")):
            text = paper_premium.premium_review([], [pending], gaps={"513650"})
            self.assertIn("若卖款未到账，预计可买 100 份", text)
            self.assertIn("513650 等待行情或溢价恢复", text)
            self.assertIn("500 份（-172.50 元）", text)
        self.assertIn("待定目标份额未纳入试算", paper_premium.premium_review([], [], gaps={"513650"}))
