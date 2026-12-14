"""港股通每日增量模块与原生港股模拟盘（手数、双边印花税、汇率、20%/28%红利税、双市场日历）单测。"""
from __future__ import annotations

import json
import sqlite3
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from invest.modules.simulation import hk_paper


class HkPaperNativeTests(unittest.TestCase):
    def test_lot_size_fx_fees_and_ex_dividend_tax_with_dual_calendar(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "test.sqlite"
            snap_path = root / "snap.json"

            # 2 stocks: 00023 (lot=200, 20% H-share tax) and 00941 (lot=500, 28% red-chip tax)
            snap_path.write_text(json.dumps({
                "as_of": "2026-12-01",
                "model": "HK2_9G6V_BAB15",
                "top15": [
                    {"rank": 1, "bucket": "免税回购成长腿", "code": "00023", "name": "东亚银行", "div_tax_rate": 0.20},
                    {"rank": 2, "bucket": "高FCF红利腿", "code": "00941", "name": "中国移动", "div_tax_rate": 0.28},
                ],
            }, ensure_ascii=False), encoding="utf-8")

            pd.DataFrame([
                {"code": "00023", "lot_size": 200, "div_tax_rate": 0.20},
                {"code": "00941", "lot_size": 500, "div_tax_rate": 0.28},
            ]).to_parquet(root / "hk_meta.parquet", index=False)

            # Trading days: Dec 10 (start), Dec 11 (fill), Dec 14 (ex-dividend on 00941!)
            pd.DataFrame([
                {"date": "2026-12-10", "code": "00023", "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.0, "volume": 1e6, "amount": 1e7},
                {"date": "2026-12-10", "code": "00941", "open": 70.0, "high": 71.0, "low": 69.5, "close": 70.0, "volume": 1e6, "amount": 7e7},
                {"date": "2026-12-11", "code": "00023", "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2, "volume": 1e6, "amount": 1e7},
                {"date": "2026-12-11", "code": "00941", "open": 70.0, "high": 71.0, "low": 69.8, "close": 70.5, "volume": 1e6, "amount": 7e7},
                {"date": "2026-12-14", "code": "00023", "open": 10.2, "high": 10.6, "low": 10.0, "close": 10.4, "volume": 1e6, "amount": 1e7},
                {"date": "2026-12-14", "code": "00941", "open": 68.5, "high": 69.0, "low": 68.0, "close": 68.5, "volume": 1e6, "amount": 7e7},
            ]).to_parquet(root / "hk_daily_raw.parquet", index=False)

            pd.DataFrame([
                {"trading_date": "2026-12-10", "buy_fx": 0.90, "sell_fx": 0.898, "mid_fx": 0.899, "currency": "HKD"},
                {"trading_date": "2026-12-11", "buy_fx": 0.90, "sell_fx": 0.898, "mid_fx": 0.899, "currency": "HKD"},
                {"trading_date": "2026-12-14", "buy_fx": 0.90, "sell_fx": 0.898, "mid_fx": 0.899, "currency": "HKD"},
            ]).to_parquet(root / "sgt_fx.parquet", index=False)

            pd.DataFrame([
                {"code": "00941", "除净日": "2026-12-14", "分红方案": "每股派港币2.00元"},
            ]).to_parquet(root / "hk_dividends.parquet", index=False)

            created = hk_paper.ensure_hk_paper_account(
                start_day=date(2026, 12, 10), db_path=db_path, root=root, snapshot_path=snap_path
            )
            self.assertTrue(created["created"])
            self.assertEqual(created["orders_queued"], 2)

            # Verify orders honor custom HK lot_size (multiples of 200 and 500, NOT 100!)
            conn = sqlite3.connect(db_path)
            ods = conn.execute("SELECT code, qty, lot_size FROM hk_paper_order ORDER BY code").fetchall()
            conn.close()
            self.assertEqual(ods[0][2], 200)
            self.assertEqual(ods[0][1] % 200, 0)
            self.assertEqual(ods[1][2], 500)
            self.assertEqual(ods[1][1] % 500, 0)

            res = hk_paper.step_hk_portfolios(
                date(2026, 12, 14), db_path=db_path, root=root, snapshot_path=snap_path
            )
            self.assertEqual(res[0]["stepped_days"], ["2026-12-11", "2026-12-14"])

            conn = sqlite3.connect(db_path)
            fills = conn.execute("SELECT code, qty, fee_cny FROM hk_paper_fill ORDER BY code").fetchall()
            nav14 = conn.execute("SELECT nav_cny, dividend_net_cny FROM hk_paper_nav WHERE trading_date='2026-12-14'").fetchone()
            conn.close()
            self.assertEqual(len(fills), 2)
            self.assertGreater(fills[0][2], 500.0)  # stamp duty + levies + comm charged
            # Verify 28% red-chip dividend tax deducted on 00941 ex-date!
            expected_div_cny = round(ods[1][1] * 2.0 * (1.0 - 0.28) * 0.899, 2)
            self.assertAlmostEqual(nav14[1], expected_div_cny, places=2)

            listed = hk_paper.list_hk_portfolios(db_path=db_path)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["positions_count"], 2)
            self.assertEqual(listed[0]["pending_count"], 0)

    def test_paper_return_summary_computes_drawdown_sharpe_and_excess(self):
        from invest.modules.simulation import portfolio_paper as pp

        history = [
            {"trading_date": "2026-12-01", "nav": 1000000.0, "opening_cash": 1000000.0, "fees": 0.0, "replay": 0},
            {"trading_date": "2026-12-02", "nav": 1020000.0, "opening_cash": 1000000.0, "fees": 100.0, "replay": 0},
            {"trading_date": "2026-12-03", "nav": 999600.0, "opening_cash": 1000000.0, "fees": 0.0, "replay": 0},
            {"trading_date": "2026-12-04", "nav": 1010000.0, "opening_cash": 1000000.0, "fees": 0.0, "replay": 0},
            {"trading_date": "2026-12-07", "nav": 1030000.0, "opening_cash": 1000000.0, "fees": 0.0, "replay": 0},
            {"trading_date": "2026-12-08", "nav": 1040000.0, "opening_cash": 1000000.0, "fees": 0.0, "replay": 0},
        ]
        idx = {"2026-12-01": 4000.0, "2026-12-08": 4040.0}
        s = pp._return_summary(history, "2026-12-01", index_prices=idx)
        self.assertAlmostEqual(s["observation_return"], 0.04, places=6)
        self.assertAlmostEqual(s["max_drawdown"], 999600.0 / 1020000.0 - 1.0, places=6)
        self.assertAlmostEqual(s["current_drawdown"], 0.0, places=6)
        self.assertAlmostEqual(s["ret_5d"], 0.04, places=6)
        self.assertAlmostEqual(s["win_rate"], 0.8, places=4)
        self.assertIsNotNone(s["sharpe"])
        self.assertIsNotNone(s["return_over_dd"])
        self.assertAlmostEqual(s["excess_return"], 0.03, places=6)


if __name__ == "__main__":
    unittest.main()
