"""验证 3 户纯股 AI 影子研究模拟盘建户、目标选股与整手挂单闭环。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from invest.modules.simulation import portfolio_paper as pp


class TestAiStockShadowPaper(unittest.TestCase):
    def test_three_pure_stock_shadow_accounts_registered_and_build_orders(self):
        refs = ("ai_deep_v2_stock", "ai_v4_km_stock", "alpha_max_valboom_stock")
        by_ref = {p["strategy_ref"]: p for p in pp.DEFAULT_PORTFOLIOS}
        for ref in refs:
            self.assertIn(ref, by_ref)
            self.assertEqual(by_ref[ref]["account_id"], f"PORT:{ref}")
            self.assertEqual(by_ref[ref]["strategy_kind"], "ai_stock_shadow")

        day = pp.latest_bar_date()
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "paper.sqlite"
            for ref in refs:
                spec = by_ref[ref]
                res = pp.create_portfolio(**spec, start_day=day, db_path=db)
                self.assertTrue(res["created"])
                self.assertGreaterEqual(res["orders_queued"], 15, f"{ref} 应生成至少 15 笔整手建仓买单")


if __name__ == "__main__":
    unittest.main()
