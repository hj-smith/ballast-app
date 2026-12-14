"""Unit tests for the Round #109 8-asset SPD Riemannian Manifold regime radar."""
from __future__ import annotations

import unittest

from invest.modules.data import live_risk_radars


class SpdManifoldRadarTests(unittest.TestCase):
    def test_spd_manifold_radar_returns_valid_metrics(self) -> None:
        res = live_risk_radars.build_spd_manifold_regime_radar()
        self.assertTrue(res["available"], res.get("note"))
        self.assertGreater(res["d_ai"], 0.0)
        self.assertGreater(res["d_le"], 0.0)
        self.assertGreaterEqual(res["pct_2y"], 0.0)
        self.assertLessEqual(res["pct_2y"], 100.0)
        self.assertIn(res["level"], ("ok", "live", "warn"))
        self.assertIn("as_of", res)

    def test_all_live_radars_includes_spd_manifold(self) -> None:
        payload = live_risk_radars.build_all_live_radars()
        self.assertIn("spd_manifold", payload)
        self.assertTrue(payload["spd_manifold"]["available"])


if __name__ == "__main__":
    unittest.main()
