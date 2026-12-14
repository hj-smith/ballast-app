import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import fund_portfolios as funds
from invest.modules.data import refresh_risk_radars as radars


class CboeFallbackTests(unittest.TestCase):
    def test_cboe_retries_before_succeeding(self):
        dates = pd.bdate_range("2025-01-02", periods=255).strftime("%m/%d/%Y")
        calls = {"VIX3M": 0, "GVZ": 0}

        def flaky_fetch(source, symbol, _url):
            self.assertEqual(source, "cboe")
            calls[symbol] += 1
            if symbol == "VIX3M" and calls[symbol] < 2:
                raise TimeoutError("simulated transient Cboe timeout")
            if symbol == "VIX3M":
                body = "DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(f"{d},15,16,14,15.5\n" for d in dates)
            else:
                body = "DATE,GVZ\n" + "".join(f"{d},18.2\n" for d in dates)
            return body.encode("utf8"), None

        with TemporaryDirectory() as directory, \
                patch.object(radars, "fetch", side_effect=flaky_fetch), \
                patch.object(radars, "CBOE_RETRY_DELAY", 0.0), \
                patch.object(radars, "latest_close", return_value=None), \
                patch.object(radars, "CBOE_PAIRS", Path(directory) / "cboe_rotation.parquet"):
            result = radars.refresh_cboe()
            self.assertEqual(calls["VIX3M"], 2)
            self.assertEqual(calls["GVZ"], 1)
            self.assertEqual(result["sources"], {"VIX3M": "cboe", "GVZ": "cboe"})
            self.assertEqual(result["added"], 255)

    def test_cboe_falls_back_to_fred_after_exhausting_retries(self):
        dates = pd.bdate_range("2025-01-02", periods=256).strftime("%Y-%m-%d")
        cboe_attempts = {"VIX3M": 0, "GVZ": 0}
        fred_calls = []

        def fallback_fetch(source, symbol, _url):
            if source == "cboe":
                cboe_attempts[symbol] += 1
                raise OSError("Cboe CDN unreachable")
            self.assertEqual(source, "fred")
            fred_calls.append(symbol)
            val = "16.25" if symbol == "VXVCLS" else "19.10"
            rows = [f"{d},{val}\n" for d in dates]
            rows.insert(10, "2025-01-20,.\n")
            body = f"observation_date,{symbol}\n" + "".join(rows)
            return body.encode("utf8"), None

        with TemporaryDirectory() as directory, \
                patch.object(radars, "fetch", side_effect=fallback_fetch), \
                patch.object(radars, "CBOE_RETRY_DELAY", 0.0), \
                patch.object(radars, "latest_close", return_value=None), \
                patch.object(radars, "CBOE_PAIRS", Path(directory) / "cboe_rotation.parquet"):
            result = radars.refresh_cboe()
            self.assertEqual(cboe_attempts, {"VIX3M": radars.CBOE_RETRIES, "GVZ": radars.CBOE_RETRIES})
            self.assertEqual(fred_calls, ["VXVCLS", "GVZCLS"])
            self.assertEqual(result["sources"], {"VIX3M": "fred_fallback", "GVZ": "fred_fallback"})
            self.assertEqual(result["added"], 256)
            saved = pd.read_parquet(radars.CBOE_PAIRS)
            self.assertEqual(len(saved), 256)
            self.assertAlmostEqual(float(saved["VIX3M"].iloc[-1]), 16.25)
            self.assertAlmostEqual(float(saved["GVZ"].iloc[-1]), 19.10)

    def test_fund_iv20_degrades_gracefully_to_public_core_when_cboe_stale(self):
        rows = pd.DataFrame([
            dict(scheme="fund_public_core", capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.NaT, shift=float("nan"),
                 equity=.565, cash=0., funds=json.dumps({"513500": .085, "513100": .20, "518880": .15}),
                 stocks='{"600000":1}'),
            dict(scheme="fund_iv20", capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-10"), shift=-.01,
                 equity=.565, cash=0., funds=json.dumps({"513500": .095, "513100": .20, "518880": .14}),
                 stocks='{"600000":1}'),
        ]).set_index(["scheme", "capital", "date"]).sort_index()
        with patch.object(funds, "table", return_value=rows):
            plan = funds.target("fund_iv20", "2026-12-11")
            self.assertTrue(plan["degraded"])
            self.assertEqual(plan["gold_shift"], 0.0)
            self.assertIsNone(plan["us_day"])
            self.assertAlmostEqual(plan["funds"]["518880"], 0.15)
            self.assertAlmostEqual(plan["funds"]["513500"], 0.085)
            note = funds.rotation_note(plan)
            self.assertIn("自动按公募原方案比例执行", note)
            self.assertIn("黄金 15.00%", note)

    def test_fund_iv20_is_promoted_default_with_honest_disclosure(self):
        from invest.modules.allocation import engine
        self.assertEqual(engine.DEFAULT_SCHEME, "fund_iv20")
        self.assertIn("fund_public_core", funds.CATALOG)
        self.assertEqual(funds.CATALOG["fund_iv20"][0], "美股黄金隐波 20 点")
        reason_100 = funds.default_reason("fund_iv20", 1000000)
        reason_300 = funds.default_reason("fund_iv20", 3000000)
        for text in (reason_100, reason_300):
            self.assertIn("分别排第 1、第 1", text)
            self.assertIn("0.2–0.4 个百分点/年", text)
            self.assertIn("未达统计显著", text)
            self.assertIn("永久保留可选", text)


if __name__ == "__main__":
    unittest.main()
