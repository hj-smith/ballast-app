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
