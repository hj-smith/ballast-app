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
        """传入目标决策日时，旧月份快照必须被拒绝；同时兼容 refresh_jepa_pa_v2_snapshot 真实输出的 rebal_date 字段。"""
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap.json"
            # 模拟 refresh_jepa_pa_v2_snapshot 真实 schema（仅写 rebal_date 也能识别同月）
            snap.write_text(
                json.dumps(
                    {
                        "rebal_date": "2026-12-01",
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
                a45_ok, d45_ok = jepa_pa_roll.load_jepa_v45_orders(expected_decision_day=date(2026, 12, 1))
                self.assertEqual(len(a45_ok), 1)
                self.assertEqual(len(d45_ok), 1)
                a_stale, d_stale = jepa_pa_roll.load_jepa_v2_orders(expected_decision_day=date(2027, 1, 4))
                self.assertEqual(a_stale, [])
                self.assertEqual(d_stale, [])
                a45_stale, d45_stale = jepa_pa_roll.load_jepa_v45_orders(expected_decision_day=date(2027, 1, 4))
                self.assertEqual(a45_stale, [])
                self.assertEqual(d45_stale, [])

    def test_compute_month_targets_honest_v5_and_within_sleeve_stock_sum(self):
        """缺失自研专用池时必须标 fallback_flag=True；所有方案 stocks 字典须与封存表一致（sum == 1.0）。"""
        with patch.object(jepa_pa_roll, "load_jepa_v2_orders", return_value=([], [])), patch.object(
            jepa_pa_roll, "load_jepa_v45_orders", return_value=([], [])
        ):
            df = monthly_roll.compute_month_targets(date(2026, 12, 1), date(2026, 11, 27), ai_pool_row={})
        self.assertEqual(len(df), len(fund_portfolios.CATALOG) * 2)
        sub_v5 = df[(df["scheme"] == fund_portfolios.JEPA_PA_V5) & (df["capital"] == 1000000)].iloc[0]
        self.assertTrue(bool(sub_v5["fallback_flag"]))
        self.assertTrue(str(sub_v5["stock_source"]).endswith("_fallback"))
        self.assertNotEqual(str(sub_v5["stock_source"]), "jepa_pa_v5_dual_pool")
        for row in df.itertuples(index=False):
            stks = json.loads(row.stocks)
            fnds = json.loads(row.funds)
            if float(row.equity) > 1e-6:
                self.assertAlmostEqual(sum(stks.values()), 1.0, places=5, msg=f"{row.scheme} stocks sum != 1.0")
            self.assertAlmostEqual(float(row.equity) + sum(fnds.values()) + float(row.cash), 1.0, places=5)

    def test_official_2027_calendar_and_signal_files(self):
        """2027 年官方沪深交易日补齐逻辑与模拟盘 signal_files 监控清单核验。"""
        from invest.modules.simulation import portfolio_paper
        from invest.platform.calendar import trading_calendar

        days_2027 = set(trading_calendar._official_supplement_days(2026))
        self.assertIn(date(2027, 1, 4), days_2027)
        self.assertNotIn(date(2027, 1, 1), days_2027)
        self.assertNotIn(date(2027, 2, 5), days_2027)
        self.assertNotIn(date(2027, 2, 12), days_2027)
        self.assertIn(date(2027, 2, 15), days_2027)
        self.assertNotIn(date(2027, 10, 1), days_2027)
        self.assertIn(date(2027, 10, 8), days_2027)
        self.assertEqual(trading_calendar._official_supplement_days(2027), [])

        sf_names = {p.name for p in portfolio_paper.signal_files()}
        self.assertIn("apex_t_cta_verified_targets.parquet", sf_names)
        self.assertIn("jepa_pa_v5_verified_targets.parquet", sf_names)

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
