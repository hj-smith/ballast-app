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

        days_2027 = set(trading_calendar._official_supplement_days([date(2026, 12, 31)]))
        self.assertIn(date(2027, 1, 4), days_2027)
        self.assertNotIn(date(2027, 1, 1), days_2027)
        self.assertNotIn(date(2027, 2, 5), days_2027)
        self.assertNotIn(date(2027, 2, 12), days_2027)
        self.assertIn(date(2027, 2, 15), days_2027)
        self.assertNotIn(date(2027, 10, 1), days_2027)
        self.assertIn(date(2027, 10, 8), days_2027)
        # 若新浪仅返回 2027 年 1 天，仍须补齐全年；若已含 >=200 天才跳过
        self.assertEqual(len(trading_calendar._official_supplement_days([date(2027, 1, 4)])), 243)
        self.assertEqual(trading_calendar._official_supplement_days(sorted(days_2027)), [])

        sf_names = {p.name for p in portfolio_paper.signal_files()}
        self.assertIn("apex_t_cta_verified_targets.parquet", sf_names)
        self.assertIn("jepa_pa_v5_verified_targets.parquet", sf_names)

    def test_windows_npz_append_no_self_lock(self):
        """回归 P0-01：Windows 上连续追加历史特征库与 Kronos 嵌入库不得出现 [WinError 5] 句柄自锁。"""
        import numpy as np
        from invest.modules.allocation import ai_stock_roll

        with tempfile.TemporaryDirectory() as tmp:
            hp = Path(tmp) / "hist.npz"
            khp = Path(tmp) / "kronos.npz"
            n = 4
            np.savez_compressed(
                hp,
                rebal_dates=np.full(n, "2026-12-01", dtype="<U10"),
                end60_dates=np.full(n, "9999-12-31", dtype="<U10"),
                codes=np.array(["000001", "000002", "600000", "600519"], dtype="<U6"),
                industries=np.full(n, "银行", dtype="<U16"),
                mcap_yi=np.full(n, 100.0, dtype=np.float32),
                X38=np.zeros((n, 38), dtype=np.float32),
                S=np.zeros((n, 12, 5), dtype=np.float32),
                G6=np.zeros((n, 6), dtype=np.float32),
                K6=np.zeros((n, 6), dtype=np.float32),
                K_p20=np.zeros(n, dtype=np.float32),
                K_p60=np.zeros(n, dtype=np.float32),
                M7=np.zeros((n, 7), dtype=np.float32),
                PA4=np.zeros((n, 4), dtype=np.float32),
                y60_raw=np.full(n, np.nan, dtype=np.float32),
                y60_neut=np.full(n, np.nan, dtype=np.float32),
            )
            ok1 = ai_stock_roll._append_month_to_history(
                hp, "2026-12-30",
                np.array(["000001", "000002", "600000", "600519"], dtype="<U6"),
                np.full(n, "银行", dtype="<U16"),
                np.full(n, 100.0, dtype=np.float32),
                np.zeros((n, 38), dtype=np.float32), np.zeros((n, 12, 5), dtype=np.float32),
                np.zeros((n, 6), dtype=np.float32), np.zeros((n, 6), dtype=np.float32),
                np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32),
                np.zeros((n, 7), dtype=np.float32), np.zeros((n, 4), dtype=np.float32),
            )
            self.assertTrue(ok1)
            self.assertFalse(ai_stock_roll._append_month_to_history(
                hp, "2026-12-30",
                np.array(["000001", "000002", "600000", "600519"], dtype="<U6"),
                np.full(n, "银行", dtype="<U16"),
                np.full(n, 100.0, dtype=np.float32),
                np.zeros((n, 38), dtype=np.float32), np.zeros((n, 12, 5), dtype=np.float32),
                np.zeros((n, 6), dtype=np.float32), np.zeros((n, 6), dtype=np.float32),
                np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32),
                np.zeros((n, 7), dtype=np.float32), np.zeros((n, 4), dtype=np.float32),
            ))
            ai_stock_roll._append_kronos_embedding_history(khp, "2026-12-01", np.zeros((n, 64), dtype=np.float32), hp)
            ai_stock_roll._append_kronos_embedding_history(khp, "2026-12-30", np.zeros((n, 64), dtype=np.float32), hp)
            with np.load(khp, allow_pickle=True) as kz:
                self.assertEqual(len(kz["rebal_dates"]), 8)

    def test_ai_committee_missing_decision_raises_not_liquidates(self):
        """回归 P0-16：AI 投委会指定历史交易日缺决议时必须抛 SignalUnavailable，严禁返回空篮子清仓。"""
        from invest.modules.allocation import engine as alloc_engine
        from invest.modules.allocation.signal_history import SignalUnavailable
        from invest.modules.research import ai_committee

        with patch.object(ai_committee, "load_decision_for_signal_day", return_value=None):
            with self.assertRaises(SignalUnavailable):
                alloc_engine.compute_live_allocation("ai_committee_neon", capital=1_000_000.0, as_of_day=date(2026, 12, 24))

    def test_core_steps_precede_cloud_llm_steps(self):
        """回归 P1-11：所有零云端大模型核心步骤须排在云端文本研究步骤之前。"""
        import run_daily_research as rdr

        keys = [k for k, _, _ in rdr.STEPS]
        first_llm = min(keys.index(k) for k in rdr.CLOUD_LLM_STEPS)
        for core_k in ("monthly_targets", "paper", "hk_connect", "multi_year_refresh", "phase12_live_refresh"):
            self.assertLess(keys.index(core_k), first_llm, f"{core_k} 不得排在云端大模型步骤之后")

    def test_train_base_paths_migrated_out_of_scratch(self):
        """回归 Stage-2：生产推理与半年重训底座必须全部指向永久目录 `训练底座`，彻底脱离 scratch/。"""
        from invest.modules.allocation import ai_stock_roll, jepa_pa_roll

        for p in (
            ai_stock_roll.SCRATCH_V2_CACHE,
            ai_stock_roll.SCRATCH_V4_CACHE,
            ai_stock_roll.KRONOS_REPO_PATH,
            jepa_pa_roll.VNEXT_CACHE,
        ):
            self.assertNotIn("scratch", str(p).lower(), f"生产默认路径仍依赖 scratch: {p}")
            self.assertTrue(p.exists(), f"永久训练底座路径不存在: {p}")

    def test_vanguard_boost_splices_live_nav_beyond_sealed(self):
        """回归 Stage-2：猛将增压风控档位须衔接模拟盘前向净值，不得永久冻结在封存末日 2026-12-09。"""
        from invest.modules.allocation import fund_portfolios

        vb = fund_portfolios.vanguard_boost_status("fund_bg_vanguard_adap15", as_of_day=date(2026, 12, 24))
        self.assertIsNotNone(vb)
        self.assertGreater(vb["as_of_day"], "2026-12-09")

    def test_adaptive_20y_splices_real_yields_and_fx(self):
        """回归 Stage-2：长周期扩展面板尾段须衔接真实每日中债收益率与 USD/CNY 汇率，不平推冻结。"""
        from invest.modules.allocation import adaptive_20y

        adaptive_20y._PANEL_CACHE["sig"] = None
        full = adaptive_20y._load_extended_panel()["full"]
        tail = full.loc["2026-12-10":]
        self.assertGreater(len(tail), 0)
        self.assertGreater(tail["y10_cn"].nunique(), 1, "y10_cn 在尾段未随中债曲线更新")
        self.assertGreater(tail["usdcny"].nunique(), 1, "usdcny 在尾段未随真实汇率更新")

    def test_cta_allocate_capped_lots_enforces_top12_and_margin(self):
        """回归 Stage-2：商品 CTA 整数手分配必须严格守住 <=12 品种与 <=22% 子账户保证金上限。"""
        import numpy as np
        from invest.modules.allocation import cta_futures_roll

        prods = sorted(cta_futures_roll.UNIVERSE_30.keys())
        w_vec = np.linspace(0.25, -0.25, len(prods))
        px_vec = np.full(len(prods), 3000.0)
        sub_cap = 900_000.0
        lots = cta_futures_roll._allocate_capped_lots(prods, w_vec, px_vec, sub_cap, max_products=12, max_margin_ratio=0.22)
        active = [p for p, l in lots.items() if l != 0]
        self.assertLessEqual(len(active), 12)
        mgn = sum(abs(lots[p]) * px_vec[i] * cta_futures_roll.UNIVERSE_30[p][0] * cta_futures_roll.UNIVERSE_30[p][1] for i, p in enumerate(prods))
        self.assertLessEqual(mgn, 0.22 * sub_cap + 1e-3)

    def test_public_feeds_registers_global_macro_refresh(self):
        """回归 Stage-2：public_feeds 须内置 ^VIX/^GSPC/CNY=X 全球宏观增量刷新能力。"""
        from invest.modules.data import public_feeds

        self.assertTrue(callable(public_feeds.refresh_global_macro_bars))
        for sym in ("^VIX", "^GSPC", "CNY=X"):
            self.assertIn(sym, public_feeds.CORE_GLOBAL_MACRO_TICKERS)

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
