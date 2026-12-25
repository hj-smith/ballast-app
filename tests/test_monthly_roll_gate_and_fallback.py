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
                        "health": {"all_healthy": True},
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
            # 体检不健康或仅存 v2 缺 v4.5 时，严禁放行或静默借用
            snap.write_text(
                json.dumps(
                    {
                        "rebal_date": "2026-12-01",
                        "health": {"all_healthy": False},
                        "models": {
                            "JEPA_PA_v2_Hybrid": {"alpha_order": [{"code": "600519"}], "dual_order": [{"code": "600519"}]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(jepa_pa_roll, "JEPA_V2_SNAP_PATH", snap):
                self.assertEqual(jepa_pa_roll.load_jepa_v2_orders(expected_decision_day=date(2026, 12, 1)), ([], []))
                self.assertEqual(jepa_pa_roll.load_jepa_v45_orders(expected_decision_day=date(2026, 12, 1)), ([], []))
            snap.write_text(
                json.dumps(
                    {
                        "rebal_date": "2026-12-01",
                        "health": {"all_healthy": True},
                        "models": {
                            "JEPA_PA_v2_Hybrid": {"alpha_order": [{"code": "600519"}], "dual_order": [{"code": "600519"}]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(jepa_pa_roll, "JEPA_V2_SNAP_PATH", snap):
                self.assertEqual(len(jepa_pa_roll.load_jepa_v2_orders(expected_decision_day=date(2026, 12, 1))[0]), 1)
                self.assertEqual(jepa_pa_roll.load_jepa_v45_orders(expected_decision_day=date(2026, 12, 1)), ([], []))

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
        from invest.modules.allocation import engine as alloc_engine

        latest_as_of = alloc_engine._load_recent_etfs()["as_of"]
        client = TestClient(app)
        with patch("invest.modules.data.etf_premium.last_closed_session", return_value=latest_as_of):
            resp = client.get("/allocation")
        self.assertEqual(resp.status_code, 200)
        html = resp.text
        for cat in ("主力旗舰（不借钱）", "两融与期指增压", "全天候多引擎（+商品多空）", "自研世界模型演进"):
            self.assertIn(f'<optgroup label="{cat}', html)

    def test_stage3_allweather_spot_scaled_to_87pct_no_double_allocation(self):
        """回归 Stage-3（Opus/Astra P0）：全天候含期货方案现货目标必须按 (1-reserve_ratio)=87% 缩放，严禁 100%现货+13%期货双计。"""
        from invest.modules.allocation import engine as alloc_engine
        from invest.modules.portfolio import rebalance_diff

        latest_as_of = alloc_engine._load_recent_etfs()["as_of"]
        with patch("invest.modules.data.etf_premium.last_closed_session", return_value=latest_as_of):
            res = rebalance_diff.generate_rebalance_plan(
                strategy_key="alloc:fund_bg_apex_t_cta1x",
                extra_cash=200_000.0,
            )
        t_assets = res.get("target_assets") or []
        spot_pct_sum = sum(float(it.get("weight") or 0.0) for it in t_assets)
        self.assertAlmostEqual(
            spot_pct_sum, 0.87, delta=0.02,
            msg=f"现货目标权重和 {spot_pct_sum:.4f} 未按 87% 缩放（可能发生 100%现货+13%期货双计）",
        )
        apex_plan = res.get("apex_cta_plan") or {}
        self.assertGreater(float(apex_plan.get("treasury_t_lot_notional") or 0.0), 1_050_000.0)
        self.assertTrue(str(apex_plan.get("treasury_t_contract") or "").startswith("T"))
        self.assertEqual(float(apex_plan.get("spot_pct") or 0.0), 87.0)
        summary = res.get("summary") or {}
        expected_tot = float(summary.get("current_market_value", 0.0)) + float(summary.get("current_cash", 0.0)) + 200_000.0
        self.assertAlmostEqual(float(apex_plan.get("total_capital") or 0.0), expected_tot, delta=5.0)

    def test_stage3_ai_failure_isolated_does_not_block_default_monthly_roll(self):
        """回归 Stage-3（Opus P0）：AI 选股底池异常时必须隔离降级，绝不阻断默认/规则方案生成月度目标。"""
        from invest.modules.allocation import ai_stock_roll

        sealed_full = fund_portfolios.table(fund_portfolios.TARGETS)
        sealed_pre_dec = sealed_full.loc[sealed_full.index.get_level_values(2) < "2026-12-01"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_live = Path(tmp) / "live_monthly_targets.parquet"
            with patch.object(fund_portfolios, "table", return_value=sealed_pre_dec), \
                 patch.object(ai_stock_roll, "ensure_monthly_ai_pool", side_effect=RuntimeError("mock GPU offline")), \
                 patch.object(jepa_pa_roll, "refresh_jepa_pa_v2_snapshot", side_effect=RuntimeError("mock JEPA offline")), \
                 patch.object(jepa_pa_roll, "load_jepa_v2_orders", return_value=([], [])), \
                 patch.object(jepa_pa_roll, "load_jepa_v45_orders", return_value=([], [])):
                res = monthly_roll.ensure_monthly_targets(
                    date(2026, 12, 1), refresh_cboe=False, live_path=tmp_live, run_ai_pool=True
                )
            self.assertEqual(res.get("status"), "rolled")
            self.assertIn("mock GPU offline", str((res.get("ai_pool") or {}).get("ai_pool_error") or ""))
            self.assertIn("mock JEPA offline", str((res.get("ai_pool") or {}).get("jepa_pa_v2_error") or ""))
            self.assertTrue(tmp_live.is_file())
            self.assertEqual(res.get("rows_added"), len(fund_portfolios.CATALOG) * 2)

    def test_stage3_riemann_spd_exact_dec2026_parity(self):
        """回归 Stage-3（Opus P1）：8 资产黎曼 SPD 护盾与 8pp 滞后带联合后，2026-12 `bg_ndx15_spd` 精确对齐封存 65.49%。"""
        sse = monthly_roll._sse_sessions()
        iv = monthly_roll._compute_cboe_iv_shifts(date(2026, 11, 27))
        targets = fund_portfolios.table(fund_portfolios.TARGETS)
        prev_eq = {"fund_bg_r108a12_spd": float(targets.loc[("fund_bg_r108a12_spd", 1000000, "2026-11-02")]["equity"])}
        budgets, _ = monthly_roll._compute_all_macro_budgets(
            date(2026, 11, 27), sse, iv, prev_eq, capital=1000000, prev_targets=targets
        )
        eq_spd = float(budgets["bg_ndx15_spd"][0])
        eq_sealed = float(targets.loc[("fund_bg_r108a12_spd", 1000000, "2026-12-01")]["equity"])
        self.assertAlmostEqual(eq_spd, eq_sealed, delta=0.002)

    def test_stage3_public_fund_counts_exclude_q3_and_auto_refresher_windows(self):
        """回归 Stage-3（Opus P1）：公募重仓仅认 Q1/Q4 严格对齐 R124，且自动刷新器仅在 Q4/Q1 披露窗触发。"""
        from invest.modules.data import public_fund_holdings

        # Dec 2026 (last_day=2026-11-27) 不得混入 round73_q3_holdings.parquet 的 09-30 季报
        cnt_dec = monthly_roll._load_public_fund_counts(date(2026, 11, 27))
        self.assertEqual(cnt_dec, {})
        self.assertEqual(public_fund_holdings.target_report_period_for_day(date(2027, 1, 22)), ("2026", "2026-12-31"))
        self.assertEqual(public_fund_holdings.target_report_period_for_day(date(2027, 4, 22)), ("2027", "2027-03-31"))
        self.assertIsNone(public_fund_holdings.target_report_period_for_day(date(2026, 12, 25)))

    def test_stage3_cta_live_t2_clock_and_freshness_and_templates(self):
        """回归 Stage-3（Astra/Opus P0/P1）：CTA 信号 T-2 截断、品种鲜度检查、/derivatives 与 /rebalance 完整渲染。"""
        from invest.modules.allocation import cta_futures_roll

        snap = json.loads(cta_futures_roll.CTA_LIVE_JSON.read_text(encoding="utf-8"))
        self.assertIn("signal_obs_day", snap)
        self.assertLess(snap["signal_obs_day"], snap["as_of"])
        self.assertEqual(snap.get("stale_products"), [])
        self.assertEqual(snap.get("fresh_products"), 30)
        self.assertTrue(str((snap.get("treasury_t_live") or {}).get("symbol", "")).startswith("T"))

        from invest.modules.allocation import engine as alloc_engine

        latest_as_of = alloc_engine._load_recent_etfs()["as_of"]
        client = TestClient(app)
        r_der = client.get("/derivatives")
        self.assertEqual(r_der.status_code, 200)
        self.assertNotIn("full_ex_cagr", r_der.text)
        with patch("invest.modules.data.etf_premium.last_closed_session", return_value=latest_as_of):
            r_reb = client.get("/rebalance?strategy=alloc:fund_bg_apex_t_cta1x")
        self.assertEqual(r_reb.status_code, 200)
        self.assertIn(snap["treasury_t_live"]["symbol"], r_reb.text)

    def test_stage3_target_exposes_fallback_flag_and_vanguard_gap_guard(self):
        """回归 Stage-3（Astra P1）：target() 须透出 stock_source/fallback_flag 且猛将增压严格使用 T-2 观测日。"""
        vb = fund_portfolios.vanguard_boost_status("fund_bg_vanguard_adap15", as_of_day=date(2026, 12, 24))
        self.assertIsNotNone(vb)
        self.assertLess(vb["as_of_day"], "2026-12-24")
        self.assertGreater(vb["as_of_day"], "2026-12-15")
        note_fb = fund_portfolios.rotation_note({
            "date": "2027-01-04", "last": "2026-12-30", "gold_shift": 0.0,
            "funds": {"518880": 0.1, "513100": 0.15, "513500": 0.05},
            "fallback_flag": True, "stock_source": "rule_fallback",
        })
        self.assertIn("降级提示", note_fb)

    def test_stage4_cta_single_pass_continuous_weights_and_bj_clock(self):
        """回归 Stage-4：CTA 信号须输出连续权重 target_weight，期货计划按北京时间校验 0<=age<=10 并一次性整手且守住单品种25%上限。"""
        from invest.modules.allocation import cta_futures_roll

        snap = json.loads(cta_futures_roll.CTA_LIVE_JSON.read_text(encoding="utf-8"))
        sigs = snap.get("signals") or []
        self.assertTrue(any("target_weight" in s for s in sigs), "CTA 信号缺少连续权重 target_weight")
        plan = fund_portfolios.apex_cta_execution_plan("fund_bg_apex_t_cta1x", 3_000_000.0)
        self.assertIsNotNone(plan)
        self.assertLessEqual(plan["cta_order_count"], 12)
        self.assertLessEqual(plan["cta_margin_sum"] + plan["treasury_t_margin"], plan["futures_cash"] * 0.85 + 1.0)
        for o in plan["cta_orders"]:
            self.assertLessEqual(float(o["notional_rmb"]), plan["cta_subacct"] * 0.25 + 1.0)

    def test_stage4_paper_buy_respects_13pct_futures_cash_reserve(self):
        """回归 Stage-4：全天候多引擎模拟盘 active_lev=0.87 时，撮合买单购买力必须扣除 13% 期货保留现金。"""
        from invest.modules.simulation import portfolio_paper

        lev, _, _ = portfolio_paper._boost_leverage("fund_bg_apex_t_cta1x", date(2026, 12, 24))
        self.assertAlmostEqual(lev, 0.87, places=4)
        # 100 万全现金账户预留 13% = 13 万，最大可用现货购买力 87 万；高开 5% 也不得挪用预留期货现金
        qty_cap = portfolio_paper._affordable_buy_qty("510300", "ETF", 4.0, 250000, 870_000.0)
        self.assertLessEqual(qty_cap * 4.0, 870_000.0)

    def test_stage5_allweather_reserve_plus_futures_cash_conservation(self):
        """回归 Stage-5（Astra P0-1）：400万账户留10%+全天候13%期货划款须共用扣除留存后的360万本金，成交后两笔现金均足且零缺口。"""
        from invest.modules.portfolio import rebalance_diff

        fake_accounts = [{"account_id": "TEST", "holdings": {}, "cash": 3_000_000.0, "sellable": {}, "lots": {}}]
        fake_targets = {
            "strategy_key": "alloc:fund_bg_apex_t_cta1x",
            "strategy_note": "test",
            "strategy_meta": {},
            "as_of": "2026-12-24",
            "is_band_scheme": False,
            "band_pct": 0.0,
            "targets": {
                "600000": {
                    "code": "600000", "name": "浦发银行", "instrument_type": "STOCK",
                    "board": "MAIN", "board_label": "主板", "sleeve": "EQUITY", "weight": 1.0,
                }
            },
        }
        fake_snaps = {"600000": {"code": "600000", "close": 10.0, "price_date": "2026-12-24", "is_suspended": False, "is_missing_price": False}}

        with patch.object(rebalance_diff, "build_target_weights", return_value=fake_targets), \
             patch.object(rebalance_diff, "fetch_market_snapshots", return_value=(fake_snaps, "2026-12-24")):
            # Case A: 400W (300W + 100W extra), 10% user reserve -> 40W user + 46.8W futures = 86.8W total reserve
            p10 = rebalance_diff.generate_rebalance_plan(
                source_mode="manual",
                manual_holdings="",
                manual_cash=3_000_000.0,
                strategy_key="alloc:fund_bg_apex_t_cta1x",
                extra_cash=1_000_000.0,
                reserve_ratio=0.10,
                min_trade_pct=0.0,
                tranches=1,
            )
            self.assertAlmostEqual(p10["reserve_amount"], 400_000.0, places=2)
            self.assertAlmostEqual(p10["futures_cash_reserve"], 468_000.0, places=2)
            self.assertAlmostEqual(p10["total_cash_reserve"], 868_000.0, places=2)
            self.assertGreaterEqual(p10["summary"]["ending_cash"], 868_000.0 - 0.01)
            self.assertEqual(p10["reserve_shortfall"], 0.0)

            # Case B: 400W, 0% user reserve -> 52W futures reserve must NOT be eroded by buy fees
            p0 = rebalance_diff.generate_rebalance_plan(
                source_mode="manual",
                manual_holdings="",
                manual_cash=3_000_000.0,
                strategy_key="alloc:fund_bg_apex_t_cta1x",
                extra_cash=1_000_000.0,
                reserve_ratio=0.0,
                min_trade_pct=0.0,
                tranches=1,
            )
            self.assertAlmostEqual(p0["futures_cash_reserve"], 520_000.0, places=2)
            self.assertGreaterEqual(p0["summary"]["ending_cash"], 520_000.0 - 0.01)
            self.assertEqual(p0["reserve_shortfall"], 0.0)

    def test_stage5_treasury_t_missing_zero_lots_and_cta_sector_cap(self):
        """回归 Stage-5（Astra P0-2/3）：缺国债 T 行情或信号文件缺失时严禁凭 110 万占位价出手数；商品整手后须守住单板块 40% 保证金上限。"""
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Missing signal file -> 0 T lots, t_stale=True
            with patch.object(fund_portfolios, "DATA_ROOT", Path(tmp)):
                p_miss = fund_portfolios.apex_cta_execution_plan("fund_bg_apex_t_cta1x", 3_000_000.0)
                self.assertEqual(p_miss["treasury_t_lots"], 0)
                self.assertTrue(p_miss["treasury_t_stale"])
            # 2) Missing treasury_t_live + 3-product chemical sector exceeding 22%*40% = 118,800 after rounding
            bt_dir = Path(tmp) / "回测"
            bt_dir.mkdir(parents=True, exist_ok=True)
            today_iso = date.today().isoformat()
            sig_doc = {
                "as_of": today_iso,
                "treasury_t_live": {},
                "signals": [
                    {"product": "MA", "name": "甲醇", "sector": "化工", "dominant_contract": "MA2605", "sig_combined": 0.90, "target_weight": 0.2309, "lot_notional_rmb": 29000.0, "lot_margin_rmb": 3480.0},
                    {"product": "PP", "name": "聚丙烯", "sector": "化工", "dominant_contract": "PP2605", "sig_combined": 0.85, "target_weight": 0.2309, "lot_notional_rmb": 44000.0, "lot_margin_rmb": 5280.0},
                    {"product": "EG", "name": "乙二醇", "sector": "化工", "dominant_contract": "EG2605", "sig_combined": 0.80, "target_weight": 0.2309, "lot_notional_rmb": 46000.0, "lot_margin_rmb": 6624.0},
                ],
            }
            (bt_dir / "cta_full30_live_signals.json").write_text(json.dumps(sig_doc, ensure_ascii=False), encoding="utf-8")
            with patch.object(fund_portfolios, "DATA_ROOT", Path(tmp)):
                p_chem = fund_portfolios.apex_cta_execution_plan("fund_bg_apex_t_cta1x", 3_000_000.0)
                self.assertEqual(p_chem["treasury_t_lots"], 0)
                self.assertTrue(p_chem["treasury_t_stale"])
                chem_mgn = sum(float(o["margin_rmb"]) for o in p_chem["cta_orders"] if o["sector"] == "化工")
                self.assertLessEqual(chem_mgn, p_chem["cta_subacct"] * 0.22 * 0.40 + 1.0)

    def test_stage5_ai_damaged_pool_not_reread_when_none_passed(self):
        """回归 Stage-5（Astra P0-4）：隔离异常传 ai_pool_row=None 时不得二次读取损坏月池抛错。"""
        from invest.modules.allocation import ai_stock_roll

        with patch.object(ai_stock_roll, "load_ai_pool_row", side_effect=ValueError("TEST pool damaged")), \
             patch.object(jepa_pa_roll, "load_jepa_v2_orders", return_value=([], [])), \
             patch.object(jepa_pa_roll, "load_jepa_v45_orders", return_value=([], [])):
            df = monthly_roll.compute_month_targets(date(2026, 12, 1), date(2026, 11, 27), ai_pool_row=None)
            self.assertEqual(len(df), len(fund_portfolios.CATALOG) * 2)
            self.assertEqual(df.attrs.get("stock_source"), "rule_fallback")

    def test_stage5_vanguard_boost_empty_and_stale_tail_drops_to_1x(self):
        """回归 Stage-5（Astra P0-6）：猛将增压实盘净值为空或尾段停更超 10 天时必须保守退回 1.00 倍。"""
        import pandas as pd

        # 1) 尾段停更至 2026-12-24，查询日推进至 2027-01-15 -> 必须退回 1.0 倍
        vb_stale = fund_portfolios.vanguard_boost_status("fund_bg_vanguard_adap15", as_of_day=date(2027, 1, 15))
        self.assertIsNotNone(vb_stale)
        self.assertEqual(vb_stale["active_leverage"], 1.0)
        # 2) 实盘尾段为空，查询 2026-12-25（距封存日 12-09 已 16 天） -> 必须退回 1.0 倍
        with patch.object(fund_portfolios, "_load_live_dual_core_returns", return_value=pd.Series(dtype=float)):
            vb_empty = fund_portfolios.vanguard_boost_status("fund_bg_vanguard_adap15", as_of_day=date(2026, 12, 25))
            self.assertIsNotNone(vb_empty)
            self.assertEqual(vb_empty["active_leverage"], 1.0)

    def test_stage5_morning_open_fill_double_error_writes_ok_false(self):
        """回归 Stage-5（Astra P1-3）：晨间撮合连续两次行情失败后，顶层 runlog 必须写入 ok=False。"""
        from scripts import run_morning_open_fill as mof

        fail_res = {"accounts": 1, "error": "实时开盘行情暂未获取到当日数据，保持PENDING等盘后撮合"}
        with tempfile.TemporaryDirectory() as tmp:
            log_p = Path(tmp) / "morning_open_fill_latest.json"
            with patch.object(mof, "RUNLOG_PATH", log_p), \
                 patch.object(mof.pp, "fill_pending_orders_at_morning_open", return_value=fail_res), \
                 patch("time.sleep", return_value=None), \
                 patch("scripts.refresh_otc_navs.run_refresh", return_value={"updated_at_bj": "2026-12-25", "held_multi_assets": {"updated": []}, "otc_catalog": {"as_of": "2026-12-24"}, "errors": []}):
                mof.main()
            doc = json.loads(log_p.read_text(encoding="utf-8"))
            self.assertFalse(doc["ok"])
            self.assertEqual(doc["status"], "deferred_quote_unavailable")
            self.assertIn("暂未获取到当日数据", doc["error"])

    def test_stage5_public_fund_hk_code_collision_blocked(self):
        """回归 Stage-5（Opus 条件 2）：公募抓取器遇到 5 位港股代码（如腾讯 00700）绝不得 zfill(6) 撞成 A 股 000700。"""
        import pandas as pd
        from invest.modules.data import public_fund_holdings as pfh

        fake_em = pd.DataFrame([
            {"季度": "2026年1季度股票投资明细", "股票代码": "00700", "占净值比例": "8.5"},
            {"季度": "2026年1季度股票投资明细", "股票代码": "00883", "占净值比例": "5.2"},
            {"季度": "2026年1季度股票投资明细", "股票代码": "600519", "占净值比例": "9.1"},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "pub.parquet"
            with patch.object(pfh, "OUT_PATH", out_p), \
                 patch.object(pfh, "_seed_fund_codes", return_value=["000001"]), \
                 patch("akshare.fund_portfolio_hold_em", return_value=fake_em):
                res = pfh.refresh_public_fund_holdings_pit(day=date(2026, 4, 25))
            self.assertFalse(res["skipped"])
            df = pd.read_parquet(out_p)
            self.assertEqual(df["code"].tolist(), ["600519"])


if __name__ == "__main__":
    unittest.main()
