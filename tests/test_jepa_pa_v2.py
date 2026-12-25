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
        for scheme in (
            fund_portfolios.JEPA_PA_V2,
            fund_portfolios.JEPA_PA_V45,
            fund_portfolios.JEPA_PA_V5,
            fund_portfolios.VANGUARD_ADAP15,
            fund_portfolios.VANGUARD_FIX15,
            fund_portfolios.VANGUARD_FUT15,
            fund_portfolios.DUAL_CORE_1X,
            fund_portfolios.APEX_T_CTA1X,
            fund_portfolios.APEX_CTA1X,
            fund_portfolios.APEX_CTA15,
            fund_portfolios.APEX_FUT15,
        ):
            self.assertIn(scheme, fund_portfolios.CATALOG)
            self.assertIn(scheme, fund_portfolios.R124_SCHEMES)
            self.assertIn(scheme, fund_portfolios.IV_OBSERVATIONS)
            # 验证扩展表已通过 SHA256 校验并可加载
            curves = fund_portfolios.table(fund_portfolios.CURVES)
            self.assertIn(f"{scheme}_1000000", curves.columns)
            self.assertIn(f"{scheme}_3000000", curves.columns)
            targets = fund_portfolios.table(fund_portfolios.TARGETS)
            self.assertIn(scheme, targets.index.get_level_values(0))
            last_row = targets.loc[scheme].iloc[-1]
            tot_w = float(last_row["equity"]) + sum(json.loads(last_row["funds"]).values()) + float(last_row["cash"])
            self.assertAlmostEqual(tot_w, 1.0, places=5, msg=f"{scheme} 大类目标权重未守恒至 100%: {tot_w}")
            stk_sum = sum(json.loads(last_row["stocks"]).values())
            self.assertAlmostEqual(stk_sum, 1.0, places=4, msg=f"{scheme} 股内相对权重未归一化至 100%: {stk_sum}")

    def test_live_snapshot_and_four_paper_accounts_build_orders(self):
        snap_p = alloc_engine.JEPA_V2_LIVE_SNAPSHOT_PATH
        self.assertTrue(snap_p.is_file(), f"缺少实时选股快照: {snap_p}")
        doc = json.loads(snap_p.read_text(encoding="utf-8"))
        self.assertEqual(doc.get("model_version"), "jepa_pa_v2")
        for mkey in ("JEPA_NN3_Pure", "PA70_Tree_Pure", "JEPA_PA_v2_Hybrid", "JEPA_PA_v45_Hybrid"):
            picks = (doc.get("models") or {}).get(mkey, {}).get("top12") or []
            self.assertEqual(len(picks), 12, f"{mkey} 应返回 12 只精选股")
        mg = (doc.get("models") or {}).get("JEPA_PA_v45_Hybrid", {}).get("macro_gate") or {}
        self.assertIn("stress", mg)
        self.assertIn("w_v2_def", mg)

        by_ref = {p["strategy_ref"]: p for p in pp.DEFAULT_PORTFOLIOS}
        for ref, min_orders in (
            ("fund_bg_jepa_pa_v2", 8),
            ("fund_bg_jepa_pa_v45", 8),
            ("fund_bg_jepa_pa_v5", 8),
            ("fund_bg_vanguard_adap15", 8),
            ("fund_bg_vanguard_fix15", 8),
            ("fund_bg_vanguard_fut15", 8),
            ("fund_bg_dual_core_1x", 8),
            ("fund_bg_apex_t_cta1x", 8),
            ("fund_bg_apex_cta1x", 8),
            ("fund_bg_apex_cta15", 8),
            ("fund_bg_apex_fut15", 8),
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
                ("fund_bg_jepa_pa_v45", 8),
                ("fund_bg_jepa_pa_v5", 8),
                ("fund_bg_vanguard_adap15", 8),
                ("fund_bg_vanguard_fix15", 8),
                ("fund_bg_vanguard_fut15", 8),
                ("fund_bg_dual_core_1x", 8),
                ("fund_bg_apex_cta1x", 8),
                ("fund_bg_apex_cta15", 8),
                ("fund_bg_apex_fut15", 8),
                ("jepa_pa_v2_nn_stock", 10),
                ("jepa_pa_v2_tree_stock", 10),
            ):
                spec = by_ref[ref]
                res = pp.create_portfolio(**spec, start_day=day, db_path=db)
                self.assertTrue(res["created"])
                self.assertGreaterEqual(res["orders_queued"], min_orders, f"{ref} 建仓委托不足")

    def test_vanguard_boost_status_and_300w_futures_guide(self):
        for ref, exp_rate in (
            (fund_portfolios.VANGUARD_ADAP15, 6.0),
            (fund_portfolios.VANGUARD_FIX15, 6.0),
            (fund_portfolios.VANGUARD_FUT15, 0.0),
        ):
            st100 = fund_portfolios.vanguard_boost_status(ref, capital=1_000_000.0)
            self.assertIsNotNone(st100)
            self.assertEqual(st100["annual_borrow_rate_pct"], exp_rate)
            self.assertIn(st100["active_leverage"], (1.0, 1.5))
            st300 = fund_portfolios.vanguard_boost_status(ref, capital=3_000_000.0)
            self.assertIsNotNone(st300)
            if st300["active_leverage"] > 1.0:
                self.assertTrue(st300["futures_ready"])
                self.assertGreaterEqual(st300["futures_lots_est"], 1)

    def test_apex_cta_allocator_spot_futures_split(self):
        for ref in (fund_portfolios.APEX_T_CTA1X, fund_portfolios.APEX_CTA1X, fund_portfolios.APEX_CTA15, fund_portfolios.APEX_FUT15):
            p300 = fund_portfolios.apex_cta_execution_plan(ref, capital=3_000_000.0)
            self.assertIsNotNone(p300)
            self.assertTrue(p300["meets_threshold"])
            self.assertAlmostEqual(p300["spot_own"] + p300["futures_cash"], 3_000_000.0, places=1)
            self.assertGreater(p300["margin_safe_mult"], 1.0)
            self.assertGreaterEqual(p300["total_gross_exposure_pct"], 100.0)
            p100 = fund_portfolios.apex_cta_execution_plan(ref, capital=1_000_000.0)
            self.assertFalse(p100["meets_threshold"])
        p15 = fund_portfolios.apex_cta_execution_plan(fund_portfolios.APEX_CTA15, capital=3_000_000.0)
        self.assertAlmostEqual(p15["total_gross_exposure_pct"], 182.0, places=1)


if __name__ == "__main__":
    unittest.main()
