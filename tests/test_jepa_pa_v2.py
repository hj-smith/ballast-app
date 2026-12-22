"""验证自研世界模型 `Ballast-JEPA-PA v2` 全链路：回测表 SHA256、调仓建议方案、3 户每日模拟盘建户与整手挂单闭环。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from invest.modules.allocation import engine as alloc_engine
from invest.modules.allocation import fund_portfolios
from invest.modules.simulation import portfolio_paper as pp


class TestJepaPaV2FullIntegration(unittest.TestCase):
    def test_scheme_registered_in_catalog_and_side_tables_valid(self):
        self.assertIn(fund_portfolios.JEPA_PA_V2, fund_portfolios.CATALOG)
        self.assertIn(fund_portfolios.JEPA_PA_V2, fund_portfolios.R124_SCHEMES)
        self.assertIn(fund_portfolios.JEPA_PA_V2, fund_portfolios.IV_OBSERVATIONS)
        # 验证 4 张扩展表已通过 SHA256 校验并可加载
        curves = fund_portfolios.table(fund_portfolios.CURVES)
        self.assertIn(f"{fund_portfolios.JEPA_PA_V2}_1000000", curves.columns)
        self.assertIn(f"{fund_portfolios.JEPA_PA_V2}_3000000", curves.columns)
        targets = fund_portfolios.table(fund_portfolios.TARGETS)
        self.assertIn(fund_portfolios.JEPA_PA_V2, targets.index.get_level_values(0))

    def test_live_snapshot_and_three_paper_accounts_build_orders(self):
        snap_p = alloc_engine.JEPA_V2_LIVE_SNAPSHOT_PATH
        self.assertTrue(snap_p.is_file(), f"缺少实时选股快照: {snap_p}")
        doc = json.loads(snap_p.read_text(encoding="utf-8"))
        self.assertEqual(doc.get("model_version"), "jepa_pa_v2")
        for mkey in ("JEPA_NN3_Pure", "PA70_Tree_Pure", "JEPA_PA_v2_Hybrid"):
            picks = (doc.get("models") or {}).get(mkey, {}).get("top12") or []
            self.assertEqual(len(picks), 12, f"{mkey} 应返回 12 只精选股")

        by_ref = {p["strategy_ref"]: p for p in pp.DEFAULT_PORTFOLIOS}
        for ref, min_orders in (
            ("fund_bg_jepa_pa_v2", 8),
            ("jepa_pa_v2_nn_stock", 10),
            ("jepa_pa_v2_tree_stock", 10),
        ):
            self.assertIn(ref, by_ref, f"模拟盘目录缺少 {ref}")
            self.assertEqual(by_ref[ref]["account_id"], f"PORT:{ref}")

        day = pp.latest_bar_date()
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "paper.sqlite"
            for ref, min_orders in (
                ("fund_bg_jepa_pa_v2", 8),
                ("jepa_pa_v2_nn_stock", 10),
                ("jepa_pa_v2_tree_stock", 10),
            ):
                spec = by_ref[ref]
                res = pp.create_portfolio(**spec, start_day=day, db_path=db)
                self.assertTrue(res["created"])
                self.assertGreaterEqual(res["orders_queued"], min_orders, f"{ref} 建仓委托不足")


if __name__ == "__main__":
    unittest.main()
