"""可转债非对称独立仓全链路闭环（严选排雷/强赎强制卖出/防抖/逐只10张浓缩/平台隔离/高溢价泊车）回归测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app.server import app
from invest.modules.data import lookup_convertible_bond
from invest.modules.portfolio import rebalance_diff as rd


def _sample_cb_signal(median_dl: float, *, count: int = 12, redeem_alerts: dict | None = None) -> dict:
    adaptive = 0.25 if median_dl < 118 else (0.18 if median_dl < 126 else (0.10 if median_dl < 135 else 0.0))
    return {
        "as_of_day": "2026-12-22",
        "median_double_low": median_dl,
        "median_price": 112.5,
        "double_low_hist_pctile": 0.8787 if median_dl >= 138 else 0.20,
        "regime_label": "明显便宜区" if median_dl < 126 else "高估拥挤区",
        "adaptive_weight": adaptive,
        "weight_pct": int(round(adaptive * 100)),
        "tone": "ok" if adaptive >= 0.18 else ("warn" if adaptive > 0 else "muted"),
        "action": "测试动作说明",
        "candidate_count": count,
        "redeem_alerts": redeem_alerts or {},
        "candidates": [
            {
                "code": f"1180{10 + i}",
                "name": f"测试转债{i}",
                "close": 102.5 + i * 0.5,
                "price_date": "2026-12-22",
                "double_low": 114.0 + i,
                "convert_premium_pct": 11.5 + i * 0.5,
                "pure_bond_premium_pct": 1.2,
                "rating": "AA+",
                "remain_years": 2.5,
                "avg_amount_5d_wan": 5000.0,
                "rank": i + 1,
            }
            for i in range(count)
        ],
    }


class TestCbSleeveRebalance(unittest.TestCase):
    def test_load_cb_sleeve_signal_strict_filters(self):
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
                    {"bond_code": "118034", "bond_name": "晶能转债", "close": 100.001, "double_low": 114.2, "convert_premium_pct": 14.2, "pure_bond_premium_pct": -6.3, "remain_years": 2.3, "rating": "AA+", "avg_amount_5d_wan": 9000, "rank": 1},
                    {"bond_code": "127040", "bond_name": "临期转债", "close": 111.7, "double_low": 116.3, "convert_premium_pct": 4.7, "pure_bond_premium_pct": 4.2, "remain_years": 0.54, "rating": "AA+", "avg_amount_5d_wan": 4100, "rank": 2},
                    {"bond_code": "127089", "bond_name": "深折信用债", "close": 84.0, "double_low": 118.0, "convert_premium_pct": 34.0, "pure_bond_premium_pct": -20.8, "remain_years": 3.0, "rating": "AA", "avg_amount_5d_wan": 6000, "rank": 3},
                    {"bond_code": "113062", "bond_name": "纯股性转债", "close": 122.1, "double_low": 122.1, "convert_premium_pct": 0.03, "pure_bond_premium_pct": 12.0, "remain_years": 3.0, "rating": "AA+", "avg_amount_5d_wan": 7000, "rank": 4},
                    {"bond_code": "113615", "bond_name": "金诚转债", "close": 425.0, "double_low": 426.9, "convert_premium_pct": 1.4, "pure_bond_premium_pct": 200.0, "remain_years": 2.0, "rating": "AA", "avg_amount_5d_wan": 8000, "rank": 5},
                    {"bond_code": "118027", "bond_name": "宏图转债", "close": 51.7, "double_low": 224.1, "convert_premium_pct": 172.0, "pure_bond_premium_pct": 6.0, "remain_years": 1.9, "rating": "CC", "avg_amount_5d_wan": 5000, "rank": 6},
                    {"bond_code": "127099", "bond_name": "极冷转债", "close": 101.0, "double_low": 116.0, "convert_premium_pct": 15.0, "pure_bond_premium_pct": 1.0, "remain_years": 2.0, "rating": "AA", "avg_amount_5d_wan": 120, "rank": 7},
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
            self.assertEqual(sig["filtered_counts"]["short_maturity"], 1)
            self.assertEqual(sig["filtered_counts"]["deep_discount_credit"], 1)
            self.assertEqual(sig["filtered_counts"]["pure_equity_like"], 1)

    def test_hysteresis_band_and_missing_signal_and_min_5_diversify(self):
        base_pack = {"as_of": "2026-12-22", "targets": {"518880": {"code": "518880", "weight": 1.0}}, "strategy_note": ""}
        # 防抖带 138：空仓配 0%，已持仓继续保持 10%
        _, info_empty = rd.apply_cb_sleeve_to_targets(base_pack, "temp_adaptive", capital=500_000, cb_signal=_sample_cb_signal(138.0), has_existing_cb=False)
        _, info_held = rd.apply_cb_sleeve_to_targets(base_pack, "temp_adaptive", capital=500_000, cb_signal=_sample_cb_signal(138.0), has_existing_cb=True)
        self.assertEqual(info_empty["applied_pct"], 0)
        self.assertEqual(info_held["applied_pct"], 10)

        # 小资金不足分散买满 5 只各 1 手 -> 不单押单券，安全退回 0%
        _, info_tiny = rd.apply_cb_sleeve_to_targets(base_pack, "fixed_15", capital=20_000, cb_signal=_sample_cb_signal(120.0))
        self.assertEqual(info_tiny["applied_pct"], 0)
        self.assertIn("5 只", info_tiny["note"])

        # 信号缺失显式报错不静默
        with patch.object(rd, "load_cb_sleeve_signal", return_value=None):
            _, info_missing = rd.apply_cb_sleeve_to_targets(base_pack, "fixed_15", capital=500_000)
            self.assertIsNotNone(info_missing)
            self.assertIn("缺失", info_missing["note"])

    def test_cb_sleeve_high_temp_fixed15_warning_and_10_lot_orders(self):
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

        plan_fixed = rd.generate_rebalance_plan(
            source_mode="manual",
            manual_holdings="",
            manual_cash=1_000_000.0,
            strategy_key="alloc:fund_bg_pub12_iv20",
            cb_sleeve_mode="fixed_15",
            cb_signal=_sample_cb_signal(183.6),
        )
        self.assertEqual(plan_fixed["cb_sleeve"]["applied_pct"], 15)
        self.assertIn("高估区提醒", plan_fixed["cb_sleeve"]["warning"])
        self.assertTrue(plan_fixed["summary"]["cash_conserved"])

    def test_redeem_alert_forces_sell_of_held_cb(self):
        # 真实存续转债 118034 晶能转债，模拟触发强赎红灯时即使开启 fixed_15 也必须强制卖出
        cb_hit = lookup_convertible_bond(code="118034")
        self.assertIsNotNone(cb_hit)
        sig = _sample_cb_signal(120.0, redeem_alerts={"118034": "已公告强赎（测试）"})
        plan = rd.generate_rebalance_plan(
            source_mode="manual",
            manual_holdings="118034 200",
            manual_cash=500_000.0,
            strategy_key="alloc:fund_bg_pub12_iv20",
            cb_sleeve_mode="fixed_15",
            cb_signal=sig,
        )
        sold_codes = {o["code"] for o in plan["sell_orders"]}
        self.assertIn("118034", sold_codes)
        self.assertTrue(any("强赎预警" in w for w in plan["warnings"]))

    def test_non_brokerage_account_never_gets_cb_budget(self):
        budgets = rd.allocate_sleeve_budgets(
            portfolios=[
                [{"sleeve": "STOCK", "instrument_type": "STOCK", "market_value": 500_000.0}],
                [{"sleeve": "US_EQ", "instrument_type": "OTC_FUND", "market_value": 100_000.0}],
            ],
            capitals=[800_000.0, 200_000.0],
            target_weights={"STOCK": 0.60, "US_EQ": 0.15, "CB": 0.15, "GOLD": 0.10},
            account_ids=["实盘 · 同花顺", "实盘 · 京东金融"],
        )
        self.assertGreater(budgets[0]["CB"], 100_000.0)
        self.assertEqual(budgets[1]["CB"], 0.0)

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
            self.assertIn("高估区提醒", r.text)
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
