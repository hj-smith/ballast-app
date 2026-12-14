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

    def test_hybrid_ah30_account_fills_cn_etf_cn_stock_and_swapped_hk_share(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "hybrid.sqlite"

            # Legacy DB without 'market' column to verify safe schema migration
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE hk_paper_account (
                    account_id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                    strategy_ref TEXT NOT NULL, opening_cash REAL NOT NULL, cash_cny REAL NOT NULL,
                    rebalance_days INTEGER NOT NULL DEFAULT 63, status TEXT NOT NULL DEFAULT 'RUNNING',
                    start_day TEXT NOT NULL, current_day TEXT NOT NULL, last_rebal_day TEXT, created_at TEXT NOT NULL
                );
                CREATE TABLE hk_paper_position (
                    account_id TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL,
                    qty INTEGER NOT NULL, lot_size INTEGER NOT NULL, avg_cost_cny REAL NOT NULL,
                    div_tax_rate REAL NOT NULL DEFAULT 0.20, PRIMARY KEY (account_id, code)
                );
                CREATE TABLE hk_paper_order (
                    order_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, signal_day TEXT NOT NULL,
                    exec_day TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL, side TEXT NOT NULL,
                    qty INTEGER NOT NULL, lot_size INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT, created_at TEXT NOT NULL
                );
                CREATE TABLE hk_paper_fill (
                    fill_id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, account_id TEXT NOT NULL,
                    trading_date TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL, side TEXT NOT NULL,
                    qty INTEGER NOT NULL, price_hkd REAL NOT NULL, fx_rate REAL NOT NULL,
                    amount_cny REAL NOT NULL, fee_cny REAL NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE hk_paper_nav (
                    account_id TEXT NOT NULL, trading_date TEXT NOT NULL, nav_cny REAL NOT NULL,
                    cash_cny REAL NOT NULL, market_value_cny REAL NOT NULL, unit_nav REAL NOT NULL,
                    fx_mid REAL NOT NULL, dividend_net_cny REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (account_id, trading_date)
                );
                """
            )
            conn.commit()
            conn.close()

            pd.DataFrame([{"code": "06936", "lot_size": 200, "div_tax_rate": 0.20}]).to_parquet(root / "hk_meta.parquet", index=False)
            pd.DataFrame([
                {"date": "2026-12-10", "code": "06936", "open": 35.0, "high": 36.0, "low": 34.5, "close": 35.0, "volume": 1e6, "amount": 3.5e7},
                {"date": "2026-12-11", "code": "06936", "open": 35.0, "high": 36.0, "low": 34.8, "close": 36.0, "volume": 1e6, "amount": 3.5e7},
                {"date": "2026-12-14", "code": "06936", "open": 35.0, "high": 36.0, "low": 34.8, "close": 35.5, "volume": 1e6, "amount": 3.5e7},
            ]).to_parquet(root / "hk_daily_raw.parquet", index=False)
            pd.DataFrame([
                {"trading_date": "2026-12-10", "buy_fx": 0.85, "sell_fx": 0.848, "mid_fx": 0.849, "currency": "HKD"},
                {"trading_date": "2026-12-11", "buy_fx": 0.85, "sell_fx": 0.848, "mid_fx": 0.849, "currency": "HKD"},
                {"trading_date": "2026-12-14", "buy_fx": 0.85, "sell_fx": 0.848, "mid_fx": 0.849, "currency": "HKD"},
            ]).to_parquet(root / "sgt_fx.parquet", index=False)
            pd.DataFrame([
                {"code": "06936", "除净日": "2026-12-14", "分红方案": "每股派港币1.00元"},
            ]).to_parquet(root / "hk_dividends.parquet", index=False)

            def fake_plan(_day, _budget, _held=None):
                return {
                    "date": "2026-12-01",
                    "carried": False,
                    "equity": 0.60,
                    "funds": {"513110": (0.40, "纳指ETF")},
                    "stocks": {"600000": 0.50, "002352": 0.50},
                    "ah_swaps": {
                        "002352": {"hk_code": "06936", "hk_name": "顺丰控股", "prem": 0.3168, "lot_size": 200, "div_tax": 0.20}
                    },
                }

            def fake_cn_bars(codes, d):
                px_map = {
                    date(2026, 12, 10): {"513110": (2.0, 2.0, "纳指ETF"), "600000": (10.0, 10.0, "浦发银行")},
                    date(2026, 12, 11): {"513110": (2.0, 2.05, "纳指ETF"), "600000": (10.0, 10.2, "浦发银行")},
                    date(2026, 12, 14): {"513110": (2.05, 2.10, "纳指ETF"), "600000": (10.2, 10.1, "浦发银行")},
                }[d]
                return {
                    c: {"open": px_map[c][0], "close": px_map[c][1], "prev_close": px_map[c][0], "name": px_map[c][2]}
                    for c in codes if c in px_map
                }

            def fake_cn_actions(codes, d):
                if d == date(2026, 12, 14) and "600000" in codes:
                    return {"600000": {"cash_per_share": 0.50, "share_ratio": 0.0, "split_ratio": 0.0}}
                return {}

            created = hk_paper.ensure_ah30_paper_account(
                start_day=date(2026, 12, 10), db_path=db_path, root=root,
                plan_provider=fake_plan, cn_bars_provider=fake_cn_bars,
            )
            self.assertTrue(created["created"])
            self.assertEqual((created["cn_etf_orders"], created["cn_stock_orders"], created["hk_orders"]), (1, 1, 1))

            res = hk_paper.step_hk_portfolios(
                date(2026, 12, 14), db_path=db_path, root=root,
                plan_provider=fake_plan, cn_bars_provider=fake_cn_bars, cn_actions_provider=fake_cn_actions,
            )
            self.assertEqual(res[0]["stepped_days"], ["2026-12-11", "2026-12-14"])

            conn = sqlite3.connect(db_path)
            pos = {r[0]: (r[1], r[2], r[3]) for r in conn.execute("SELECT code, qty, lot_size, market FROM hk_paper_position")}
            fills = {r[0]: (r[1], r[2], r[3]) for r in conn.execute("SELECT code, fx_rate, fee_cny, market FROM hk_paper_fill")}
            nav14 = conn.execute("SELECT nav_cny, dividend_net_cny FROM hk_paper_nav WHERE trading_date='2026-12-14'").fetchone()
            conn.close()

            self.assertEqual(set(pos.keys()), {"513110", "600000", "06936"})
            self.assertEqual(pos["513110"][2], "CN_ETF")
            self.assertEqual(pos["600000"][2], "CN_STOCK")
            self.assertEqual(pos["06936"][2], "HK")
            self.assertEqual(pos["06936"][1], 200)
            self.assertEqual(pos["06936"][0] % 200, 0)
            self.assertAlmostEqual(fills["513110"][0], 1.0, places=6)
            self.assertAlmostEqual(fills["600000"][0], 1.0, places=6)
            self.assertAlmostEqual(fills["06936"][0], 0.85, places=6)
            expected_div = round(pos["06936"][0] * 1.0 * (1.0 - 0.20) * 0.849, 2) + round(pos["600000"][0] * 0.50, 2)
            self.assertAlmostEqual(nav14[1], expected_div, places=2)

            listed = hk_paper.list_hk_portfolios(db_path=db_path)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["account_id"], "HK_PORT:fund_bg_pub12_iv20_ah30")
            self.assertEqual(listed[0]["positions_count"], 3)
            self.assertEqual(listed[0]["hk_positions_count"], 1)
            self.assertIn("A+H混合原生账本", listed[0]["rebal_label"])


if __name__ == "__main__":
    unittest.main()
