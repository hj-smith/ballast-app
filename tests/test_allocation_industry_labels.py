# -*- coding: utf-8 -*-
import unittest

from invest.modules.allocation.engine import compute_live_allocation


class TestAllocationIndustryLabels(unittest.TestCase):
    def test_fund_public_core_stock_picks_have_real_sw_industry(self):
        res = compute_live_allocation(scheme_id="fund_public_core", capital=1_000_000.0)
        picks = res.get("stock_picks") or []
        self.assertGreater(len(picks), 0)
        unknown = [p["code"] for p in picks if not p.get("industry") or p["industry"] == "未知"]
        self.assertEqual(unknown, [], f"Unexpected unknown industry for picks: {unknown}")


if __name__ == "__main__":
    unittest.main()
