# -*- coding: utf-8 -*-
"""Regression tests for batched mobile holdings / check / radar / allocation fast paths."""
from __future__ import annotations

import importlib
import unittest

from invest.app import server
from invest.app.pages import mobile_fusion, mobile_portfolio, mobile_research

ck = importlib.import_module("invest.modules.portfolio.checkup")


class MobilePerformanceFastTests(unittest.TestCase):
    def test_batch_checkup_matches_individual_checkup_exactly(self):
        accts = [a["account_id"] for a in mobile_portfolio._real_accounts()]
        if not accts:
            self.skipTest("No real accounts in DB")
        today = server._today()
        batched = ck.batch_checkup(accts, today, include_dividend=False)
        for aid in accts:
            ref = ck.checkup(aid, today, include_dividend=False)
            self.assertEqual(batched[aid]["totals"], ref["totals"])
            self.assertEqual(batched[aid]["holdings"], ref["holdings"])
            self.assertNotIn("dividend", batched[aid])

    def test_batch_checkup_without_prices_returns_held_codes(self):
        accts = [a["account_id"] for a in mobile_portfolio._real_accounts()]
        if not accts:
            self.skipTest("No real accounts in DB")
        today = server._today()
        no_px = ck.batch_checkup(accts, today, include_dividend=False, include_prices=False)
        with_px = ck.batch_checkup(accts, today, include_dividend=False, include_prices=True)
        for aid in accts:
            self.assertEqual(
                [(h.security_id, h.code, h.qty) for h in no_px[aid]["holdings"]],
                [(h.security_id, h.code, h.qty) for h in with_px[aid]["holdings"]],
            )
            for h in no_px[aid]["holdings"]:
                self.assertIsNone(h.price)

    def test_mobile_holdings_check_and_radar_return_valid_payloads(self):
        dev = {"id": "test-perf"}
        h = mobile_portfolio.holdings(account="", device=dev)
        self.assertIn("positions", h)
        codes = sorted({p["code"] for p in h["positions"] if p.get("code")})
        if codes:
            chk = mobile_research.holdings_check(mobile_research.HoldingsBody(codes=codes[:5]), device=dev)
            self.assertIn("rows", chk)
        rad = mobile_fusion.mobile_radar(device=dev)
        self.assertIn("holding_count", rad)


if __name__ == "__main__":
    unittest.main()
