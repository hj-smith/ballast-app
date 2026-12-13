from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.simulation import opening_auction as auction


class BuyCoverageTest(TestCase):
    day = "2026-12-10"
    latest = "2026-12-14"

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.enterContext(patch.object(auction.paths, "STD_ROOT", root))
        self.archive = root / "opening_auction"
        (self.archive / "pending").mkdir(parents=True)

    def buy(self, code, qty, price, day=None):
        return dict(trading_date=day or self.day, code=code, qty=qty, price=price, side="BUY")

    def tape(self, day, *rows, pending=False):
        folder = self.archive / "pending" if pending else self.archive
        pd.DataFrame([dict(day=day, code=code, time=clock, price=price, auction_lots=lots, source="tdx")
                      for code, clock, price, lots in rows]).to_parquet(folder / f"{day}.parquet")

    def test_first_and_latest_use_separate_dates_and_amounts(self):
        self.tape(self.day, ("688193", "09:25", 34.81, 2))
        self.tape(self.latest, ("688193", "09:25", 35., 3), pending=True)
        recent = self.buy("688193", 300, 35., self.latest)
        first = self.buy("688193", 270, 34.81)
        missing = self.buy("513110", 100, 6.013)
        text = auction.first_buy_review([recent, self.buy("688193", 500, 31., "2026-12-11"),
                                         first, missing, dict(recent, side="SELL", trading_date="2026-12-15")])
        self.assertIn("2026-12-10 首日模拟买入 2 只", text)
        self.assertIn("买入额 10,000.00 元，同价记录覆盖 9,398.70 元（93.99%）", text)
        self.assertIn("2,436.70 元", text)
        self.assertIn("科创板差额不足一手", text)
        self.assertIn("2026-12-14 最近一次模拟买入 1 只", text)
        self.assertIn("覆盖 10,500.00 元（100.00%）", text)
        self.assertNotIn("2026-12-11", text)
        self.assertEqual(text.count("显示量不代表可买量"), 1)
        self.assertNotIn("最近一次", auction.first_buy_review([first]))

    def test_no_archive_differs_from_late_and_mismatched_records(self):
        rows = [self.buy("513110", 100, 1.501), self.buy("518880", 200, 6.)]
        self.assertIn("当天没有竞价分笔文件", auction.first_buy_review(rows))
        self.tape(self.day, ("513110", "09:25", 1.5, 1), ("518880", "10:30", 6., None))
        text = auction.first_buy_review(rows)
        self.assertIn("同价记录覆盖 0.00 元（0.00%）", text)
        self.assertIn("其中金额最大的是 518880 首笔记录在 10:30", text)
        self.assertNotIn("没有竞价分笔文件", text)
        self.assertIn("竞价与模拟成交价有差异", auction.first_buy_review([rows[0]]))
        issues = auction.reference_auction(self.day, {"513110": {"open": 1.501}})[2]
        self.assertEqual(issues["513110"], "竞价与日线开盘价有差异")

    def test_all_fills_must_match_the_quote_and_each_other(self):
        self.tape(self.day, ("513110", "09:25", 1.234, 2))
        first = self.buy("513110", 100, 1.234)
        for prices, reason in [([1.23400000001], "核对 1 只"), ([1.2341], "同日模拟成交价不一致"),
                               ([1.23394, 1.23406], "同日模拟成交价不一致"),
                               ([1.23409, 1.23415], "同日模拟成交价不一致")]:
            with self.subTest(prices=prices):
                rows = [first, *[dict(first, price=price) for price in prices]]
                self.assertIn(reason, auction.first_buy_review(rows))
                self.assertIn(reason, auction.first_buy_review(list(reversed(rows))))
        self.assertIn("竞价与模拟成交价有差异", auction.first_buy_review([dict(first, price=1.2341)]))

    def test_excess_rounded_by_security_and_coverage_is_not_fillability(self):
        self.tape(self.day, ("688001", "09:25", 1.234, 2), ("688002", "09:25", 1.234, 2))
        rows = [self.buy(code, 201, 1.234) for code in ("688001", "688002")]
        text = auction.first_buy_review(rows)
        self.assertIn("2 只超量，超出显示量的部分合计 2.46 元", text)
        self.assertIn("（100.00%）", text)
        tiny = self.buy("513000", 100, .1)
        large = self.buy("688001", 1000000, 1.234)
        self.assertIn("超过 99.99%", auction.first_buy_review([large, tiny]))
        self.assertIn("不足 0.01%", auction.first_buy_review([rows[0], dict(tiny, price=100000.)]))

    def test_execution_separates_replayed_and_timely_fills_on_the_same_day(self):
        self.tape(self.day, ("512890", "09:25", 1.25, 3), ("600001", "09:25", 10., 1))
        buy = dict(self.buy("512890", 300, 1.25), replay=0, fee=.08)
        replay = dict(buy, qty=100, fee=.03, replay=1)
        sale = dict(self.buy("600001", 100, 10.), side="SELL", replay=0, fee=.8)
        text = auction.execution_review([replay, sale, buy, sale])
        self.assertIn("1 笔开盘补算，成交额 125.00 元，费用 0.03 元", text)
        self.assertIn("买入支出 375.08 元，卖出到账 1,998.40 元，交易现金净额 +1,623.32 元。已计费用 1.68 元", text)
        self.assertIn("买入额 375.00 元，同价记录覆盖 375.00 元", text)
        self.assertIn("最近一次模拟卖出 1 只", text)
        self.assertIn("卖出额 2,000.00 元，同价记录覆盖 2,000.00 元", text)
        self.assertIn("模拟卖出 200，竞价显示 100，多 100", text)
        self.assertEqual(text.count("只超量"), 1)
        self.assertNotIn("同价记录覆盖", auction.execution_review([replay]))
        self.assertEqual(auction.execution_review([]), "")

    def test_last_sale_uses_its_own_day_and_an_unrelated_buy_does_not_offset_it(self):
        sale = dict(self.buy("511010", 100, 110.), side="SELL", replay=0, fee=2.20)
        buy = dict(self.buy("518880", 100, 6., self.latest), replay=0, fee=.12)
        text = auction.execution_review([sale, buy])
        self.assertIn("买入支出 600.12 元，卖出到账 0.00 元，交易现金净额 -600.12 元", text)
        self.assertIn(f"{self.day} 卖出扣费后到账 10,997.80 元", text)
        self.assertIn(f"{self.latest} 首日模拟买入", text)
        self.assertIn(f"{self.day} 最近一次模拟卖出", text)
        self.assertNotIn("模拟买入", auction.execution_review([sale]))

    def test_amounts_round_each_fill_before_adding_cash_and_auction_coverage(self):
        self.tape(self.day, ("688001", "09:25", 1.234, 5))
        buy = dict(self.buy("688001", 201, 1.234), replay=0, fee=.07)
        sale = dict(buy, side="SELL", fee=.20)
        replay = dict(buy, replay=1)
        text = auction.execution_review([buy, sale, replay] * 2, intraday_cash=0.)
        self.assertIn("模拟账户现金为 0.00 元", text)
        self.assertIn("成交额 496.06 元，费用 0.14 元", text)
        self.assertIn("买入支出 496.20 元，卖出到账 495.66 元，交易现金净额 -0.54 元", text)
        self.assertEqual(text.count("额 496.06 元，同价记录覆盖 496.06 元"), 2)
        later = dict(buy, trading_date=self.latest)
        self.assertIn("卖出扣费后到账 495.66 元", auction.execution_review([sale, sale, later]))

    def test_smaller_star_board_excess_visible_beside_larger_main_board_trade(self):
        self.tape(self.day, ("600001", "09:25", 25., 1), ("688001", "09:25", 1.2, 2),
                  ("689001", "09:25", 3., 2), ("688002", "09:25", 8., 2))
        rows = [self.buy("600001", 500, 25.), self.buy("688001", 215, 1.2),
                self.buy("689001", 270, 3.), self.buy("688002", 300, 8.)]
        text = auction.first_buy_review(rows)
        self.assertIn("600001 按股或份计", text)
        self.assertIn("科创板差额不足一手的有 688001、689001。", text)
        self.assertNotIn("688002", text)

    def test_price_distance_compares_the_decimal_boundary_without_rounding(self):
        self.tape(self.day, ("513110", "09:25", 1.2, 3))
        for price, expected in [(1.20009999999, 1), (1.2001, 0), (1.1999, 0), (1.19990000001, 1)]:
            with self.subTest(price=price):
                text = auction.first_buy_review([self.buy("513110", 100, price)])
                self.assertIn(f"核对 {expected} 只", text)
                quotes = {"513110": {"open": price}}
                self.assertEqual(len(auction.reference_auction(self.day, quotes)[0]), expected)
