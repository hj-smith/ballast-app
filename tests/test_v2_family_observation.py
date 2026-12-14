"""全家族 2.0 研究观察 7 套方案全链路接线、30 年国债封顶、回测与模拟盘注册单测。"""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from invest.app.server import app
from invest.modules.allocation import engine as alloc_engine
from invest.modules.allocation import fund_portfolios as fp
from invest.modules.backtest import fund_study
from invest.modules.simulation import portfolio_paper as pp


class V2FamilyObservationTest(unittest.TestCase):
    def test_catalog_default_and_separate_ranking(self):
        self.assertEqual(alloc_engine.DEFAULT_SCHEME, "fund_bg_pub12_iv20")
        self.assertEqual(len(fp.V2_FAMILY_OBS), 7)
        for sid in fp.V2_FAMILY_OBS:
            self.assertIn(sid, fp.CATALOG)
            self.assertIn("2.0", fp.CATALOG[sid][0])
            self.assertIn("研究观察", fp.CATALOG[sid][1])

        scores, combined = fp._default_standings(fp.CURVES, fp.CURVES.stat().st_mtime_ns)
        for cap in (1000000, 3000000):
            self.assertEqual(len(scores[cap]), 67)
            observations = (set(fp.ROTATIONS) - {fp.PROMOTED_ROTATION}) | set(fp.MAINLINE_OBS) | set(fp.V2_FAMILY_OBS) | set(fp.R124_OBS)
            self.assertEqual(set(combined[cap].index) - set(scores[cap].index), observations)
            self.assertEqual(int(scores[cap].at["fund_bg_pub12_iv20", "place"]), 1)
            for sid in fp.V2_FAMILY_OBS:
                self.assertNotIn(sid, scores[cap].index)
                self.assertIn(sid, combined[cap].index)

        reason = fp.default_reason("fund_bg_pub12_iv20", 1000000)
        self.assertIn("两档分别排第 1、第 1", reason)
        self.assertIn(f"共 {len(combined[1000000])} 套", reason)

    def test_targets_bond_cap_study_and_cash_entries(self):
        study = fund_study.load()
        self.assertIsNotNone(study)
        titles = [g["case"] for g in study["groups"]]
        self.assertIn("全家族 2.0 · 研究观察", titles)
        self.assertIn("主线前沿 · 研究观察", titles)
        self.assertIn("美股与黄金 · 隐波观察", titles)

        for sid in fp.V2_FAMILY_OBS:
            for cap in (1000000, 3000000):
                plan = fp.target(sid, "2026-12-11", cap)
                self.assertLess(plan["last"], plan["date"])
                self.assertAlmostEqual(sum(plan["stocks"].values()), 1.0, places=9)
                self.assertAlmostEqual(
                    sum(plan["funds"].values()) + plan["equity"] + plan["cash"], 1.0, places=9
                )
                b30 = plan["funds"].get("511090", 0.0)
                cap_limit = 0.225 if sid == "fund_v2_reserve" else 0.205
                self.assertLessEqual(b30, cap_limit, f"30Y bond exceeded cap for {sid} {cap}: {b30}")
                note = fp.mainline_note(sid, plan)
                self.assertIn("全家族 2.0 研究观察", note)
                entries = fp.cash_entries(sid, cap, with_details=True)
                self.assertIsNotNone(entries, f"Missing cash_entries for {sid}_{cap}")
                self.assertIn("contributions", entries)
                self.assertIn("drawdowns", entries)

    def test_paper_registration_and_routes(self):
        by_ref = {p["strategy_ref"]: p for p in pp.DEFAULT_PORTFOLIOS}
        for sid in fp.V2_FAMILY_OBS:
            spec = by_ref[sid]
            self.assertEqual(spec["account_id"], f"PORT:{sid}")
            self.assertEqual(spec["category"], "全家族 2.0 · 观察")
            self.assertEqual(spec["rebalance_days"], 0)
            self.assertIsNone(spec["band_threshold"])

        client = TestClient(app)
        r = client.get("/allocation?scheme=fund_v2_reserve&capital=1000000")
        self.assertEqual(r.status_code, 200)
        self.assertIn("全家族 2.0 · 观察", r.text)
        self.assertIn("全家族 2.0 研究观察", r.text)

        r_otc = client.get("/allocation?scheme=fund_v2_core&capital=3000000&mode=otc")
        self.assertEqual(r_otc.status_code, 200)
        self.assertIn("全家族 2.0 研究观察", r_otc.text)

        r_def = client.get("/allocation?scheme=fund_public_core&capital=1000000")
        self.assertEqual(r_def.status_code, 200)
        self.assertIn("美股与黄金 · 观察", r_def.text)
        self.assertIn("主线前沿 · 观察", r_def.text)
        self.assertIn("全家族 2.0 · 观察", r_def.text)


if __name__ == "__main__":
    unittest.main()
