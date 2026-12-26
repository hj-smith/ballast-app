"""单元测试：开源量化最佳实践吸收模块（covariance_lab / ai_prediction_ledger / pretrade_risk_gate / llm length自救）。"""
from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from invest.modules.data.live_risk_radars import build_covariance_calibration_radar
from invest.modules.research import llm
from invest.modules.research.ai_prediction_ledger import (
    DATA_NOT_INSTRUCTIONS_GUARD,
    build_anti_hindsight_lesson_prompt,
    record_ai_prediction,
    settle_matured_predictions,
    summarize_ai_ledger,
)
from invest.modules.research.covariance_lab import (
    combinatorial_purged_cv_splits,
    denoise_covariance_rmt,
    evaluate_covariance_forecast,
    geodesic_shrinkage_covariance,
    gerber_covariance,
    oas_covariance,
    probability_of_backtest_overfitting,
)
from invest.modules.simulation import derivatives_paper as dp
from invest.modules.simulation.pretrade_risk_gate import (
    OrderIntent,
    PreTradeRiskConfig,
    PreTradeRiskGate,
    TradingState,
)


class TestOssUpgrades(unittest.TestCase):
    def test_covariance_lab_gerber_geodesic_rmt_and_calibration(self):
        rng = np.random.default_rng(42)
        n_assets = 6
        factor = rng.normal(0.0, 0.012, size=(240, 1))
        idio = rng.normal(0.0, 0.008, size=(240, n_assets))
        rets = factor * np.array([[1.0, 0.9, 0.6, -0.3, 0.2, 0.8]]) + idio

        c_oas = oas_covariance(rets)
        c_geo = geodesic_shrinkage_covariance(c_oas, alpha=0.20, target="scaled_identity")
        c_geo_diag = geodesic_shrinkage_covariance(c_oas, alpha=0.20, target="diagonal")
        c_ger = gerber_covariance(rets, threshold=0.5)
        c_rmt = denoise_covariance_rmt(c_oas, t_obs=len(rets))

        for mat in (c_oas, c_geo, c_geo_diag, c_ger, c_rmt):
            self.assertEqual(mat.shape, (n_assets, n_assets))
            self.assertTrue(np.allclose(mat, mat.T, atol=1e-10))
            self.assertGreater(float(np.min(np.linalg.eigvalsh(mat))), 0.0)

        # 测地收缩严格压缩条件数
        self.assertLess(np.linalg.cond(c_geo), np.linalg.cond(c_oas))

        # Gerber 抗离群单日尖刺：注入一对反向极端尖刺，Pearson 相关性剧烈扭曲而 Gerber 保持稳健
        rets_spike = rets.copy()
        rets_spike[0, 0] = 0.40
        rets_spike[0, 1] = -0.40
        corr_p_clean = np.corrcoef(rets[:, 0], rets[:, 1])[0, 1]
        corr_p_spike = np.corrcoef(rets_spike[:, 0], rets_spike[:, 1])[0, 1]
        g_clean = gerber_covariance(rets, threshold=0.5)
        g_spike = gerber_covariance(rets_spike, threshold=0.5)
        corr_g_clean = g_clean[0, 1] / np.sqrt(g_clean[0, 0] * g_clean[1, 1])
        corr_g_spike = g_spike[0, 1] / np.sqrt(g_spike[0, 0] * g_spike[1, 1])
        self.assertLess(abs(corr_g_spike - corr_g_clean), abs(corr_p_spike - corr_p_clean))

        # 外样本协方差校准诊断：真实协方差应判校准良好，严重低估应判低估波动
        true_cov = np.diag([0.0002] * n_assets)
        L = np.linalg.cholesky(true_cov)
        wins = [rng.normal(0.0, 1.0, size=(20, n_assets)) @ L.T for _ in range(30)]
        res_good = evaluate_covariance_forecast(wins, [true_cov] * 30)
        self.assertTrue(res_good["available"])
        self.assertGreaterEqual(res_good["bias_stat"], 0.75)
        self.assertLessEqual(res_good["bias_stat"], 1.25)
        self.assertEqual(res_good["verdict"], "校准良好")

        res_under = evaluate_covariance_forecast(wins, [true_cov * 0.25] * 30)
        self.assertGreater(res_under["bias_stat"], 1.5)
        self.assertIn("低估", res_under["verdict"])

    def test_cpcv_purge_embargo_and_pbo(self):
        splits = combinatorial_purged_cv_splits(120, n_folds=6, n_test_folds=2, purge_size=2, embargo_size=1)
        self.assertEqual(len(splits), 15)
        for tr, te in splits:
            self.assertEqual(len(np.intersect1d(tr, te)), 0)
            te_set = set(int(i) for i in te)
            tr_set = set(int(i) for i in tr)
            for idx in te_set:
                if idx - 1 not in te_set:
                    for k in range(1, 3):
                        self.assertNotIn(idx - k, tr_set)
                if idx + 1 not in te_set:
                    for k in range(1, 4):
                        self.assertNotIn(idx + k, tr_set)

        is_good = np.tile(np.array([0.2, 0.5, 1.8, 0.3]), (15, 1))
        oos_good = np.tile(np.array([0.1, 0.4, 1.5, 0.2]), (15, 1))
        pbo_good = probability_of_backtest_overfitting(is_good, oos_good)
        self.assertEqual(pbo_good["pbo"], 0.0)
        self.assertTrue(pbo_good["pass_strict"])

        is_overfit = np.tile(np.array([2.0, 0.5, 0.4, 0.3]), (15, 1))
        oos_overfit = np.tile(np.array([-0.5, 0.5, 0.4, 0.3]), (15, 1))
        pbo_bad = probability_of_backtest_overfitting(is_overfit, oos_overfit)
        self.assertEqual(pbo_bad["pbo"], 1.0)
        self.assertFalse(pbo_bad["pass_strict"])

    def test_ai_prediction_ledger_record_settle_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ai_ledger_test.sqlite"
            id1 = record_ai_prediction(
                source_task="ai_debate",
                code="600519",
                name="贵州茅台",
                direction="加仓",
                horizon_days=20,
                as_of_date=date(2026, 10, 1),
                entry_price=1500.0,
                thesis="现金流稳健、股息率具保护",
                invalid_if="批价跌破 2000 元",
                evidence_ids=["debate:1"],
                model_used="gemini-4-neon",
                db_path=db,
            )
            id1_dup = record_ai_prediction(
                source_task="ai_debate",
                code="600519.SH",
                name="贵州茅台",
                direction="看多",
                horizon_days=20,
                as_of_date=date(2026, 10, 1),
                thesis="现金流稳健、股息率具保护（修订）",
                invalid_if="批价跌破 2000 元",
                db_path=db,
            )
            self.assertEqual(id1, id1_dup)

            record_ai_prediction(
                source_task="daily_view",
                code="000858",
                name="五粮液",
                direction="减仓",
                horizon_days=10,
                as_of_date=date(2026, 10, 1),
                entry_price=140.0,
                thesis="估值弹性偏弱",
                invalid_if="动销超预期",
                db_path=db,
            )

            prices = {
                ("600519", date(2026, 10, 1)): 1500.0,
                ("600519", date(2026, 10, 30)): 1650.0,
                ("000858", date(2026, 10, 1)): 140.0,
                ("000858", date(2026, 10, 15)): 126.0,
                ("000300", date(2026, 10, 1)): 4000.0,
                ("000300", date(2026, 10, 15)): 4040.0,
                ("000300", date(2026, 10, 30)): 4080.0,
            }
            res = settle_matured_predictions(
                as_of_date=date(2026, 11, 5),
                price_lookup=lambda c, d: prices.get((c, d)),
                db_path=db,
            )
            self.assertEqual(res["settled"], 2)
            self.assertEqual(res["skipped_no_price"], 0)

            summary = summarize_ai_ledger(db_path=db)
            self.assertEqual(summary["total_predictions"], 2)
            self.assertEqual(summary["settled_count"], 2)
            self.assertEqual(summary["by_task"]["ai_debate"]["hit_rate_pct"], 100.0)
            self.assertEqual(summary["by_task"]["daily_view"]["hit_rate_pct"], 100.0)

            prompt = build_anti_hindsight_lesson_prompt(summary["recent"][0])
            self.assertIn("禁止事后诸葛亮", prompt)
            self.assertIn("预设证伪条件", prompt)
            self.assertIn("待权衡的客观信息", DATA_NOT_INSTRUCTIONS_GUARD)

    def test_pretrade_risk_gate_and_derivatives_paper_wiring(self):
        gate = PreTradeRiskGate(
            PreTradeRiskConfig(
                trading_state=TradingState.ACTIVE,
                max_notional_per_order=2_000_000.0,
                max_margin_ratio=0.25,
                max_orders_per_window=3,
                rate_window_seconds=60.0,
            )
        )

        self.assertFalse(gate.validate(OrderIntent("600519", "cn_stock", "buy", 150, 100.0), now_monotonic=10.0).allowed)
        self.assertTrue(gate.validate(OrderIntent("600519", "cn_stock", "sell", 50, 100.0, current_signed_qty=50), now_monotonic=10.0).allowed)

        self.assertFalse(gate.validate(OrderIntent("T2703", "futures", "buy", 1.5, 108.0, multiplier=10000), now_monotonic=11.0).allowed)
        self.assertFalse(gate.validate(OrderIntent("T2703", "futures", "short", 1, 108.0, multiplier=10000, current_signed_qty=1), now_monotonic=11.0).allowed)

        d_mgn = gate.validate(
            OrderIntent("AU2706", "futures", "buy", 2, 700.0, multiplier=1000, margin_rate=0.14),
            total_equity=1_000_000.0,
            current_margin_used=100_000.0,
            now_monotonic=12.0,
        )
        self.assertFalse(d_mgn.allowed)
        self.assertIn("保证金占比", d_mgn.reason)

        gate.set_trading_state(TradingState.REDUCING)
        self.assertFalse(gate.validate(OrderIntent("T2703", "futures", "buy", 1, 108.0, multiplier=10000), now_monotonic=13.0).allowed)
        self.assertTrue(gate.validate(OrderIntent("T2703", "futures", "sell", 1, 108.0, multiplier=10000, current_signed_qty=1), now_monotonic=13.0).allowed)
        gate.set_trading_state(TradingState.HALTED)
        self.assertFalse(gate.validate(OrderIntent("T2703", "futures", "sell", 1, 108.0, multiplier=10000, current_signed_qty=1), now_monotonic=14.0).allowed)

        gate_fast = PreTradeRiskGate(PreTradeRiskConfig(max_orders_per_window=2, rate_window_seconds=60.0))
        ok_intent = OrderIntent("T2703", "futures", "buy", 1, 108.0, multiplier=10000, margin_rate=0.025)
        self.assertTrue(gate_fast.validate(ok_intent, total_equity=3_000_000.0, now_monotonic=100.0).allowed)
        self.assertTrue(gate_fast.validate(ok_intent, total_equity=3_000_000.0, now_monotonic=101.0).allowed)
        throttled = gate_fast.validate(ok_intent, total_equity=3_000_000.0, now_monotonic=102.0)
        self.assertFalse(throttled.allowed)
        self.assertIn("速率节流", throttled.reason)

        acct = {
            "total_capital": 1_000_000.0,
            "opening_futures_cash": 130_000.0,
            "cash_balance": 130_000.0,
            "positions": {},
            "trades": [],
        }
        targets = {
            "T2703": {
                "contract": "T2703", "product": "T", "name": "10年期国债期货",
                "kind": "treasury", "sector": "rates", "lots": 1,
                "multiplier": 10000.0, "margin_rate": 0.025, "tick_size": 0.005,
                "commission_per_lot": 4.0, "ref_price": 108.0,
            },
            "AU2706": {
                "contract": "AU2706", "product": "AU", "name": "沪金",
                "kind": "commodity", "sector": "metals", "lots": 3,
                "multiplier": 1000.0, "margin_rate": 0.14, "tick_size": 0.02,
                "commission_per_lot": 6.0, "ref_price": 700.0,
            },
        }
        dp._rebalance_account(
            acct, "2026-12-25", "2026-12-25", targets,
            {("2026-12-25", "T2703"): 108.0, ("2026-12-25", "AU2706"): 700.0}, {},
        )
        self.assertIn("T2703", acct["positions"])
        self.assertNotIn("AU2706", acct["positions"])
        self.assertEqual(acct["risk_gate_summary"]["allowed"], 1)
        self.assertEqual(acct["risk_gate_summary"]["rejected"], 1)

    def test_llm_post_chat_regenerates_once_on_empty_length_finish(self):
        p = {"id": "magpie", "name": "Magpie", "base_url": "http://127.0.0.1:3425/v1", "api_key": "", "json_mode": "schema"}
        opts = {"max_output": 2000, "limit_output": 8000, "context": 128000, "reasoning": "high", "timeout": 30, "tools_enabled": False}

        resp1 = MagicMock()
        resp1.raise_for_status.return_value = None
        resp1.json.return_value = {
            "model": "codex/gpt-6.3-astra",
            "choices": [{"message": {"content": "", "tool_calls": []}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2000},
        }
        resp2 = MagicMock()
        resp2.raise_for_status.return_value = None
        resp2.json.return_value = {
            "model": "codex/gpt-6.3-astra",
            "choices": [{"message": {"content": "完整结论正文", "tool_calls": []}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2400},
        }

        with patch("invest.modules.research.llm.requests.post", side_effect=[resp1, resp2]) as mock_post:
            out = llm._post_chat(p, "codex/gpt-6.3-astra", [{"role": "user", "content": "测试"}], max_tokens=2000, opts=opts)
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(mock_post.call_args_list[1].kwargs["json"]["max_tokens"], 4000)
        self.assertEqual(out["content"], "完整结论正文")
        self.assertEqual(out["finish_reason"], "stop")
        self.assertTrue(out["regenerated_on_length"])

    def test_live_covariance_calibration_radar(self):
        radar = build_covariance_calibration_radar()
        self.assertTrue(radar["available"])
        self.assertEqual(len(radar["estimators"]), 3)
        self.assertLessEqual(radar["cond_geodesic"], radar["cond_oas"])
        self.assertGreater(radar["ar_pearson_pct"], 0.0)
        self.assertGreater(radar["ar_gerber_pct"], 0.0)

    def test_hithink_qdii_quota_overlay_in_otc_catalog(self):
        from invest.modules.data import otc_funds

        ov = otc_funds.load_hithink_qdii_quota_overlay()
        if ov["by_code"]:
            cat = otc_funds.load_otc_catalog()
            matched = [f for f in cat.get("funds") or [] if f.get("hithink_quota_as_of")]
            self.assertGreater(len(matched), 0)
            q_as_of = str(ov.get("as_of") or "")
            for f in matched:
                self.assertIn("hithink_daily_quota_rmb", f)
                existing_day = str(f.get("purchase_updated_at") or "")[:10]
                if not existing_day or q_as_of >= existing_day:
                    self.assertIn("同花顺扶摇", str(f.get("daily_limit_text") or ""))

    def test_alphapilot_etf_flow_and_earnings_reschedule_radars(self):
        from invest.modules.data import live_risk_radars as lr

        ef = lr.build_etf_flow_radar()
        if lr.ALPHAPILOT_SHARES_PQ.is_file():
            self.assertTrue(ef["available"])
            self.assertGreaterEqual(len(ef["rows"]), 4)
        er = lr.build_earnings_reschedule_radar(picks=[{"code": "600519", "name": "贵州茅台"}])
        if lr.ALPHAPILOT_EARNINGS_PQ.is_file():
            self.assertTrue(er["available"])
            self.assertEqual(er["checked_picks"], 1)


if __name__ == "__main__":
    unittest.main()
