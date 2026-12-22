# -*- coding: utf-8 -*-
"""单元测试：月度 AI 选股推理、半年/季度滚动重训标签、快照同步与 monthly_roll 接线。"""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from invest.modules.allocation import ai_stock_roll, monthly_roll


class TestAiStockRoll(unittest.TestCase):
    def test_half_and_quarter_tags_match_19y_schedule(self):
        # 神经/树每半年（1月/7月），Kronos 探针每季度（1/4/7/10月）
        self.assertEqual(ai_stock_roll.half_tag_for(date(2026, 12, 1)), "2026H2")
        self.assertEqual(ai_stock_roll.half_tag_for(date(2027, 1, 4)), "2027H1")
        self.assertEqual(ai_stock_roll.half_tag_for(date(2027, 6, 1)), "2027H1")
        self.assertEqual(ai_stock_roll.half_tag_for(date(2027, 7, 1)), "2027H2")
        self.assertEqual(ai_stock_roll.quarter_tag_for(date(2027, 1, 4)), "2027Q1")
        self.assertEqual(ai_stock_roll.quarter_tag_for(date(2027, 4, 1)), "2027Q2")
        self.assertEqual(ai_stock_roll.quarter_tag_for(date(2027, 10, 8)), "2027Q4")

    def test_causal_guard_rejects_future_last_day(self):
        with self.assertRaises(ValueError):
            ai_stock_roll.ensure_monthly_ai_pool(date(2027, 1, 4), date(2027, 1, 4), dry_run=True)

    def test_build_ai_60_pool_respects_sector_cap_and_stagger(self):
        codes = [f"60{i:04d}" for i in range(1, 51)]
        inds = [f"行业{i % 8}" for i in range(50)]
        feat = pd.DataFrame({
            "close": np.full(50, 10.0),
            "def_score": np.linspace(1.0, 0.1, 50),
            "off_score": np.linspace(1.0, 0.1, 50),
            "amt20": np.full(50, 1e8),
        }, index=codes)

        # 刻意把前 10 名全塞同一行业，验证单行业上限 <= 4
        off_order = [{"code": c, "industry": ("银行" if i < 10 else inds[i])} for i, c in enumerate(codes)]
        def_order = [{"code": c, "industry": inds[i]} for i, c in enumerate(codes[:35])]

        prev_df = pd.DataFrame(columns=["stocks"])
        pool, shared, def_hits = monthly_roll._build_ai_60_pool(
            off_order, def_order, feat, prev_df, off_size=20, def_size=30, sector_cap=4
        )
        self.assertEqual(len(pool), 20)
        self.assertAlmostEqual(sum(pool.values()), 1.0, places=6)
        bank_cnt = sum(1 for c in pool if c in codes[:10])
        self.assertLessEqual(bank_cnt, 4)
        self.assertGreaterEqual(len(shared), 4)
        self.assertTrue(any(v > 0 for v in def_hits.values()))

    def test_refresh_live_snapshots_preserves_metrics_and_archives_history(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            am_p = root / "alpha_max_valboom_live_snapshot.json"
            v2_p = root / "nn_v2_live_snapshot.json"
            v4_p = root / "nn_v4_km_live_snapshot.json"

            # 预置封存历史 metrics，验证刷新后一字不丢
            am_p.write_text(json.dumps({
                "scheme_key": "ballast_alpha_max",
                "as_of_rebal_date": "2026-12-01",
                "metrics": {"cagr_19y": 13.46, "lot100w_10y": 17.53},
                "picks": [],
            }), encoding="utf-8")
            v2_p.write_text(json.dumps({"rebal_date": "2026-12-01", "models": {}}), encoding="utf-8")
            v4_p.write_text(json.dumps({"rebal_date": "2026-12-01", "hashes": {"keep": "ok"}, "models": {}}), encoding="utf-8")

            sample_order = [
                {
                    "sec_id": f"SEC{i:06d}", "code": f"60{i:04d}", "name": f"标的{i}",
                    "industry": f"行业{i % 10}", "mcap_yi": 200.0 + i, "score": round(2.0 - i * 0.02, 4), "close": 12.5,
                }
                for i in range(40)
            ]
            feats = {
                "is_bull": True,
                "latest_ind_scores": {"银行": {"valboom_eq3": 1.2, "z_mom": 1.1, "z_val": 1.3, "z_rev": 1.2}},
            }

            with (
                patch.object(ai_stock_roll, "ALPHA_MAX_SNAP_PATH", am_p),
                patch.object(ai_stock_roll, "NN_V2_SNAP_PATH", v2_p),
                patch.object(ai_stock_roll, "NN_V4_KM_SNAP_PATH", v4_p),
            ):
                refreshed = ai_stock_roll._refresh_live_snapshots(
                    date(2027, 1, 4), date(2026, 12, 30), feats,
                    sample_order, sample_order, sample_order, "2027H1/2027Q1",
                )
            self.assertEqual(len(refreshed), 3)
            am_new = json.loads(am_p.read_text(encoding="utf-8"))
            self.assertEqual(am_new["as_of_rebal_date"], "2027-01-04")
            self.assertEqual(am_new["metrics"]["cagr_19y"], 13.46)
            self.assertEqual(len(am_new["picks"]), 20)

            v2_new = json.loads(v2_p.read_text(encoding="utf-8"))
            self.assertEqual(v2_new["rebal_date"], "2027-01-04")
            self.assertEqual(len(v2_new["models"]["Dual_v2_Neut_Q"]["top30"]), 30)

            v4_new = json.loads(v4_p.read_text(encoding="utf-8"))
            self.assertEqual(v4_new["hashes"]["keep"], "ok")
            self.assertEqual(v4_new["models"]["Dual_v4_KM_BullOnly05"]["rebal_date"], "2027-01-04")
            self.assertTrue((root / "signal_history" / "alpha_max_valboom_live_snapshot").is_dir())

    def test_load_ai_pool_row_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ai_pool.parquet"
            pd.DataFrame([{
                "decision_day": "2027-01-04",
                "last_day": "2026-12-30",
                "model_quarter": "2027H1/2027Q1",
                "alpha_max_order": json.dumps([{"code": "600519", "industry": "食品饮料"}]),
                "dual_v2_order": json.dumps([{"code": "600938", "industry": "石油石化"}]),
            }]).to_parquet(p, index=False)
            row = ai_stock_roll.load_ai_pool_row(date(2027, 1, 4), pool_path=p)
            self.assertIsNotNone(row)
            self.assertEqual(row["alpha_max_order"][0]["code"], "600519")
            self.assertIsNone(ai_stock_roll.load_ai_pool_row(date(2027, 2, 1), pool_path=p))

    def test_target_columns_include_anti_drift_and_risk_audit_fields(self):
        for col in (
            "stock_source", "model_version", "fallback_flag",
            "qdii_weight", "max_stock_weight", "max_sector_weight", "effective_n", "top5_weight",
        ):
            self.assertIn(col, monthly_roll.TARGET_COLUMNS)


if __name__ == "__main__":
    unittest.main()
