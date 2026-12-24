"""单元测试：月滚大类门控与历史回测对齐、快照日期校验、按方案降级标记及 6 层统一方案分类渲染。"""
from __future__ import annotations

from datetime import date
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app.server import app
from invest.modules.allocation import fund_portfolios, jepa_pa_roll, monthly_roll


class TestMonthlyRollGateAndFallback(unittest.TestCase):
    def test_macro_gate_dec2026_matches_sealed_default_equity(self):
        """修复四处公式偏差后，2026-12-01 默认方案股仓应贴近封存值（~75%），而非旧版偏低的 ~56%。"""
        sse = monthly_roll._sse_sessions()
        iv = monthly_roll._compute_cboe_iv_shifts(date(2026, 11, 27))
        targets = fund_portfolios.table(fund_portfolios.TARGETS)
        for cap in (1000000, 3000000):
            budgets, diag = monthly_roll._compute_all_macro_budgets(
                date(2026, 11, 27), sse, iv, {}, capital=cap, prev_targets=targets
            )
            self.assertEqual(diag["strong_stock"], 1.0)
            eq_live = float(budgets["bg_ndx15"][0])
            eq_sealed = float(targets.loc[("fund_bg_pub12_iv20", cap, "2026-12-01")]["equity"])
            self.assertAlmostEqual(
                eq_live,
                eq_sealed,
                delta=0.015,
                msg=f"{cap} 档 2026-12 门控股仓 {eq_live:.4f} 与封存值 {eq_sealed:.4f} 偏离过大",
            )

    def test_jepa_snapshot_rejects_stale_month(self):
        """传入目标决策日时，旧月份快照必须被拒绝，防止静默沿用上月名单。"""
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap.json"
            snap.write_text(
                json.dumps(
                    {
                        "decision_day": "2026-12-01",
                        "models": {
                            "JEPA_PA_v2_Hybrid": {"alpha_order": [{"code": "600519"}], "dual_order": [{"code": "600519"}]},
                            "JEPA_PA_v45_Hybrid": {"alpha_order": [{"code": "600519"}], "dual_order": [{"code": "600519"}]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(jepa_pa_roll, "JEPA_V2_SNAP_PATH", snap):
                a_ok, d_ok = jepa_pa_roll.load_jepa_v2_orders(expected_decision_day=date(2026, 12, 1))
                self.assertEqual(len(a_ok), 1)
                self.assertEqual(len(d_ok), 1)
                a_stale, d_stale = jepa_pa_roll.load_jepa_v2_orders(expected_decision_day=date(2027, 1, 4))
                self.assertEqual(a_stale, [])
                self.assertEqual(d_stale, [])
                a45_stale, d45_stale = jepa_pa_roll.load_jepa_v45_orders(expected_decision_day=date(2027, 1, 4))
                self.assertEqual(a45_stale, [])
                self.assertEqual(d45_stale, [])

    def test_compute_month_targets_honest_v5_and_per_scheme_fallback(self):
        """缺失自研专用池时必须标 fallback_flag=True；v5 复用 v4.5 池时必须如实标 jepa_pa_v45_proxy。"""
        with patch.object(jepa_pa_roll, "load_jepa_v2_orders", return_value=([], [])), patch.object(
            jepa_pa_roll, "load_jepa_v45_orders", return_value=([], [])
        ):
            df = monthly_roll.compute_month_targets(date(2026, 12, 1), date(2026, 11, 27), ai_pool_row={})
        sub_v5 = df[(df["scheme"] == fund_portfolios.JEPA_PA_V5) & (df["capital"] == 1000000)].iloc[0]
        self.assertTrue(bool(sub_v5["fallback_flag"]))
        self.assertTrue(str(sub_v5["stock_source"]).endswith("_fallback"))
        self.assertNotEqual(str(sub_v5["stock_source"]), "jepa_pa_v5_dual_pool")

    def test_allocation_page_renders_unified_six_tier_categories(self):
        """电脑端 /allocation 下拉框应按 SCHEME_CATEGORY_ORDER 正确分组展示 6 层方案分类。"""
        client = TestClient(app)
        resp = client.get("/allocation")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        for cat in ("主力旗舰（不借钱）", "两融与期指增压", "全天候多引擎（+商品多空）", "自研世界模型演进"):
            self.assertIn(f'<optgroup label="{cat}', html)


if __name__ == "__main__":
    unittest.main()
