from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.simulation import portfolio_paper as paper


class PaperPerformanceTest(TestCase):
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
