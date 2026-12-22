"""可转债非对称独立仓接入调仓建议引擎、网页与手机端 API 的回归测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app.server import app
from invest.modules.portfolio import rebalance_diff as rd


def _sample_cb_signal(median_dl: float) -> dict:
    adaptive = 0.25 if median_dl < 118 else (0.18 if median_dl < 126 else (0.10 if median_dl < 138 else 0.0))
    return {
        "as_of_day": "2026-12-22",
        "median_double_low": median_dl,
        "median_price": 112.5,
        "regime_label": "明显便宜区" if median_dl < 126 else "高估拥挤区",
        "adaptive_weight": adaptive,
        "weight_pct": int(round(adaptive * 100)),
        "tone": "ok" if adaptive >= 0.18 else ("warn" if adaptive > 0 else "muted"),
        "action": "测试动作说明",
        "candidate_count": 12,
        "candidates": [
            {
                "code": f"1180{10 + i}",
                "name": f"测试转债{i}",
                "close": 102.5 + i * 0.5,
                "price_date": "2026-12-22",
                "double_low": 114.0 + i,
                "convert_premium_pct": 11.5 + i * 0.5,
                "rating": "AA+",
                "remain_years": 2.5,
                "avg_amount_5d_wan": 5000.0,
                "rank": i + 1,
            }
            for i in range(12)
        ],
    }


class TestCbSleeveRebalance(unittest.TestCase):
    def test_load_cb_sleeve_signal_filters_redeem_and_credit_veto(self):
        payload = {
            "live_scan": {
                "as_of_day": "2026-12-22",
                "market_temperature": {
                    "as_of_day": "2026-12-22",
                    "median_double_low": 121.4,
                    "median_price": 108.2,
                    "regime_label": "低估机会区",
                },
                "double_low_top30": [
                    {"bond_code": "118034", "bond_name": "晶能转债", "close": 100.001, "double_low": 114.2, "rating": "AA+", "avg_amount_5d_wan": 9000, "rank": 1},
                    {"bond_code": "113615", "bond_name": "金诚转债", "close": 425.0, "double_low": 426.9, "rating": "AA", "avg_amount_5d_wan": 8000, "rank": 2},
                    {"bond_code": "118027", "bond_name": "宏图转债", "close": 51.7, "double_low": 224.1, "rating": "CC", "avg_amount_5d_wan": 5000, "rank": 3},
                    {"bond_code": "127099", "bond_name": "极冷转债", "close": 101.0, "double_low": 116.0, "rating": "AA", "avg_amount_5d_wan": 120, "rank": 4},
                ],
                "redeem_red_alerts": [
                    {"bond_code": "113615", "alert_level": "RED_IMMEDIATE", "jsl_redeem_status": "已公告强赎"},
                ],
                "credit_veto_excluded": [
                    {"bond_code": "118027"},
                ],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cb.json"
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            sig = rd.load_cb_sleeve_signal(p)
            self.assertIsNotNone(sig)
            self.assertEqual(sig["weight_pct"], 18)
            self.assertEqual([c["code"] for c in sig["candidates"]], ["118034"])

    def test_cb_sleeve_high_temp_adaptive_allocates_zero(self):
        plan_off = rd.generate_rebalance_plan(
            source_mode="manual",
            manual_holdings="",
            manual_cash=1_000_000.0,
            strategy_key="alloc:fund_bg_pub12_iv20",
            cb_sleeve_mode="off",
            cb_signal=_sample_cb_signal(183.6),
        )
        plan_adapt = rd.generate_rebalance_plan(
            source_mode="manual",
            manual_holdings="",
            manual_cash=1_000_000.0,
            strategy_key="alloc:fund_bg_pub12_iv20",
            cb_sleeve_mode="temp_adaptive",
            cb_signal=_sample_cb_signal(183.6),
        )
        self.assertEqual(plan_adapt["cb_sleeve"]["applied_pct"], 0)
        self.assertEqual([o for o in plan_adapt["buy_orders"] if o["instrument_type"] == "CB"], [])
        self.assertTrue(plan_adapt["summary"]["cash_conserved"])
        self.assertEqual(len(plan_adapt["buy_orders"]), len(plan_off["buy_orders"]))

    def test_cb_sleeve_low_temp_adaptive_and_fixed_15_generate_10_lot_orders(self):
        plan_low = rd.generate_rebalance_plan(
            source_mode="manual",
            manual_holdings="",
            manual_cash=1_000_000.0,
            strategy_key="alloc:fund_bg_pub12_iv20",
            cb_sleeve_mode="temp_adaptive",
            cb_signal=_sample_cb_signal(122.0),
        )
        self.assertEqual(plan_low["cb_sleeve"]["applied_pct"], 18)
        cb_buys = [o for o in plan_low["buy_orders"] if o["instrument_type"] == "CB"]
        self.assertEqual(len(cb_buys), 12)
        self.assertTrue(all(o["trade_qty"] >= 10 and o["trade_qty"] % 10 == 0 for o in cb_buys))
        self.assertTrue(all(o["stamp_duty"] == 0.0 for o in cb_buys))
        self.assertTrue(plan_low["summary"]["cash_conserved"])
        cb_bucket = next(b for b in plan_low["class_compare"] if b["key"] == "CB")
        self.assertGreaterEqual(cb_bucket["after_weight"], 0.16)
        self.assertLessEqual(cb_bucket["after_weight"], 0.20)

        plan_fixed = rd.generate_rebalance_plan(
            source_mode="manual",
            manual_holdings="",
            manual_cash=1_000_000.0,
            strategy_key="alloc:fund_bg_pub12_iv20",
            cb_sleeve_mode="fixed_15",
            cb_signal=_sample_cb_signal(183.6),
        )
        self.assertEqual(plan_fixed["cb_sleeve"]["applied_pct"], 15)
        cb_buys_fixed = [o for o in plan_fixed["buy_orders"] if o["instrument_type"] == "CB"]
        self.assertEqual(len(cb_buys_fixed), 12)
        self.assertTrue(plan_fixed["summary"]["cash_conserved"])

    def test_rebalance_web_and_csv_support_cb_sleeve_mode(self):
        client = TestClient(app)
        with patch.object(rd, "load_cb_sleeve_signal", return_value=_sample_cb_signal(183.6)):
            r = client.post(
                "/rebalance/plan",
                data={
                    "source_mode": "manual",
                    "manual_holdings": "",
                    "manual_cash": "500000",
                    "strategy": "alloc:fund_bg_pub12_iv20",
                    "cb_sleeve_mode": "fixed_15",
                },
            )
            self.assertEqual(r.status_code, 200)
            self.assertIn("测试转债0", r.text)
            self.assertIn("张", r.text)

            csv_r = client.get(
                "/rebalance/export.csv",
                params={
                    "source_mode": "manual",
                    "manual_holdings": "",
                    "manual_cash": "500000",
                    "strategy": "alloc:fund_bg_pub12_iv20",
                    "cb_sleeve_mode": "fixed_15",
                },
            )
            self.assertEqual(csv_r.status_code, 200)
            self.assertIn("测试转债0", csv_r.text)
            self.assertIn(",张,张", csv_r.text)


if __name__ == "__main__":
    unittest.main()
