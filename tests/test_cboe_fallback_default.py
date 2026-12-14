import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import fund_portfolios as funds
from invest.modules.data import refresh_risk_radars as radars
from invest.modules.simulation import portfolio_paper as paper


class CboeFallbackTests(unittest.TestCase):
    def rotation_rows(self):
        rows = []
        for capital in (1000000, 3000000):
            for scheme in ("fund_bg_pub12_iv20", "fund_bg_pub12_base", "fund_iv10"):
                rows.append(dict(scheme=scheme, capital=capital, date=pd.Timestamp("2026-12-01"),
                                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-19"),
                                 shift=.01, equity=.75, cash=0., funds='{"518880":0.08,"513100":0.17}',
                                 stocks='{"600001":1}' if scheme == "fund_bg_pub12_base" else '{"600002":1}'))
        rows.append(dict(rows[1], date=pd.Timestamp("2026-11-02"), last=pd.Timestamp("2026-10-29")))
        return pd.DataFrame(rows).set_index(["scheme", "capital", "date"]).sort_index()

    def test_unavailable_rotation_never_takes_a_different_public_date_or_tier(self):
        rows = self.rotation_rows()
        same = ("fund_bg_pub12_base", 1000000, pd.Timestamp("2026-12-01"))
        for invalid in (rows.drop(index=same), pd.concat([rows, rows.loc[[same]]]).sort_index()):
            with patch.object(funds, "table", return_value=invalid):
                with self.assertRaises(funds.SignalUnavailable):
                    funds.target("fund_bg_pub12_iv20", "2026-12-11")
        rows.loc[same, "last"] = same[-1]
        with patch.object(funds, "table", return_value=rows):
            with self.assertRaises(funds.SignalUnavailable):
                funds.target("fund_bg_pub12_iv20", "2026-12-11")
            with self.assertRaises(funds.SignalUnavailable):
                funds.target("fund_iv10", "2026-12-11", 3000000)
            self.assertEqual(funds.target("fund_bg_pub12_iv20", "2026-12-11", 3000000)["stocks"], {"600001": 1})

    def test_rotation_preview_identifies_previous_month_and_never_prints_empty_dates(self):
        from invest.modules.allocation import engine

        rows = self.rotation_rows()
        rows.loc[("fund_bg_pub12_iv20", 3000000, pd.Timestamp("2026-12-01")), "us_day"] = pd.Timestamp("2026-11-25")
        with patch.object(funds, "table", return_value=rows):
            for session in ("2026-12-11", "2027-01-05"):
                for amount in (1000000, 3000000):
                    with self.subTest(session=session, amount=amount):
                        plan = funds.target("fund_bg_pub12_iv20", session, amount)
                        text = engine._monthly_target_note(plan, session) + funds.rotation_note(plan)
                        self.assertNotIn("None", text)
                        self.assertIn(f"按 {session} 收盘价换算", text)
                        self.assertEqual("同日同档零隐波母目标" in text, amount == 1000000)
                        self.assertEqual("海外隐波截至 2026-11-25" in text, amount == 3000000)
                        self.assertEqual("仅预览" in text, session == "2027-01-05")
                        if plan["carried"]:
                            self.assertIn("2027-01 尚无新目标", text)
                            self.assertIn("仅预览 2026-12-01", text)
                            self.assertIn("模拟盘等待当月目标发布", text)
                            self.assertNotIn("本月目标", text)
                            self.assertNotIn("自动按同底仓零隐波母目标比例执行", text)

    def test_premium_boundary_and_missing_nav_only_affect_disclosure(self):
        session = "2026-12-11"
        for nav_date, premium, ready in [(session, .05, True), (session, .0501, False),
                                         ("2026-12-10", .12, True), (None, .12, True)]:
            quote = dict(price_date=session, close=2.3, nav_date=nav_date, premium=premium, historical_premium=.12)
            picked, = funds.choose_funds({"513100": .2}, {"513110": quote}, session)
            self.assertEqual(picked["choices"][0]["ready"], ready)
            self.assertEqual(picked["weight"], .2)
            self.assertEqual("暂停新增买入" in picked["reason"], not ready)
            self.assertNotIn("None", picked["reason"])
            if nav_date != session:
                self.assertIn("当日溢价未知", picked["reason"])
                self.assertIn("+12.00%", picked["reason"])
                self.assertIn(nav_date or "日期待核", picked["reason"])

    def test_signal_report_distinguishes_same_day_fallback_from_missing_and_valid(self):
        rows = self.rotation_rows()
        rows.loc[("fund_bg_pub12_iv20", 3000000, pd.Timestamp("2026-12-01")), "us_day"] = pd.Timestamp("2026-11-20")
        with patch.object(funds, "table", return_value=rows), \
                patch.object(funds, "CATALOG", {key: funds.CATALOG[key] for key in rows.index.levels[0]}), \
                patch.object(paper.alloc_engine, "snapshot_as_of", return_value=None), \
                patch.object(paper, "ADAPTIVE_ML_SNAPSHOT_PATH", Path("absent.json")):
            status = paper.model_status(date(2026, 12, 11))
            self.assertEqual(status["targets"], 4)
            self.assertEqual(status["missing"], [("fund_iv10", 1000000), ("fund_iv10", 3000000)])
            self.assertEqual(status["fallbacks"], [("fund_bg_pub12_iv20", 1000000, "2026-12-01")])
            self.assertTrue(any("100 万元档" in line and "零隐波母目标" in line for line in status["alerts"]))
            self.assertFalse(funds.target("fund_bg_pub12_iv20", "2026-12-11", 3000000)["degraded"])
            self.assertTrue(funds.target("fund_bg_pub12_iv20", "2027-01-04")["carried"])
            without_same_day = rows.drop(index=("fund_bg_pub12_base", 1000000, pd.Timestamp("2026-12-01")))
            with patch.object(funds, "table", return_value=without_same_day):
                status = paper.model_status(date(2026, 12, 11))
            self.assertEqual(status["targets"], 2)
            self.assertIn(("fund_bg_pub12_iv20", 1000000), status["missing"])
            self.assertFalse(status["fallbacks"])

    def test_promoted_scheme_and_hand_selected_observation_have_distinct_basis(self):
        self.assertNotIn("观察方案", funds.basis("fund_bg_pub12_iv20"))
        self.assertIn("观察方案", funds.basis("fund_iv10"))
        self.assertIn("观察方案", funds.basis("fund_iv20"))

    def test_standard_paper_label_respects_account_identity_and_custom_names(self):
        current = funds.CATALOG["fund_bg_pub12_iv20"][0]
        original = dict(account_id="PORT:fund_bg_pub12_iv20", strategy_ref="fund_bg_pub12_iv20",
                        name=current + " · 观察", category="进攻门控 · 观察")
        self.assertEqual(paper._portfolio_labels(original), dict(name=current, category="当前预填"))
        self.assertEqual(original["name"], current + " · 观察")
        custom = dict(original, account_id="custom")
        self.assertEqual(paper._portfolio_labels(custom), dict(name=custom["name"], category=custom["category"]))
        self.assertEqual(paper._portfolio_labels(dict(original, name="我的方案"))["name"], "我的方案")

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

    def test_cboe_falls_back_to_yahoo_after_cboe_and_fred_fail_and_drops_intraday(self):
        dates = pd.bdate_range("2025-01-02", periods=256)
        timestamps = [int((pd.Timestamp(d, tz="America/New_York") + pd.Timedelta(hours=16)).timestamp()) for d in dates]
        intraday_ts = timestamps[-1] + 86400
        calls = {"cboe": 0, "fred": 0, "yahoo": 0}

        def yahoo_fallback_fetch(source, symbol, _url):
            calls[source] += 1
            if source == "cboe":
                raise OSError("Cboe CDN unreachable")
            if source == "fred":
                raise OSError("FRED unreachable")
            self.assertEqual(source, "yahoo")
            val = 17.3400001 if symbol == "VIX3M" else 20.5600002
            payload = {
                "chart": {
                    "result": [{
                        "meta": {
                            "currentTradingPeriod": {
                                "regular": {"start": intraday_ts - 3600, "end": intraday_ts + 10800}
                            }
                        },
                        "timestamp": [*timestamps, intraday_ts],
                        "indicators": {"quote": [{"close": [val] * len(timestamps) + [99.99]}]},
                    }]
                }
            }
            return json.dumps(payload).encode("utf8"), None

        from datetime import datetime, timezone
        fixed_now = datetime.fromtimestamp(intraday_ts + 60, tz=timezone.utc)
        orig_yahoo = radars.yahoo_history
        with TemporaryDirectory() as directory, \
                patch.object(radars, "fetch", side_effect=yahoo_fallback_fetch), \
                patch.object(radars, "CBOE_RETRY_DELAY", 0.0), \
                patch.object(radars, "latest_close", return_value=None), \
                patch.object(radars, "yahoo_history", side_effect=lambda raw, sym: orig_yahoo(raw, sym, now_utc=fixed_now)), \
                patch.object(radars, "CBOE_PAIRS", Path(directory) / "cboe_rotation.parquet"):
            result = radars.refresh_cboe()
            self.assertEqual(calls, {"cboe": radars.CBOE_RETRIES * 2, "fred": 2, "yahoo": 2})
            self.assertEqual(result["sources"], {"VIX3M": "yahoo_fallback", "GVZ": "yahoo_fallback"})
            self.assertEqual(result["added"], 256)
            saved = pd.read_parquet(radars.CBOE_PAIRS)
            self.assertEqual(len(saved), 256)
            self.assertAlmostEqual(float(saved["VIX3M"].iloc[-1]), 17.34)
            self.assertAlmostEqual(float(saved["GVZ"].iloc[-1]), 20.56)

    def test_promoted_default_degrades_gracefully_to_same_budget_base_when_cboe_stale(self):
        rows = pd.DataFrame([
            dict(scheme="fund_bg_pub12_base", capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.NaT, shift=float("nan"),
                 equity=.75, cash=0., funds=json.dumps({"513500": .024, "513100": .14, "518880": .086}),
                 stocks='{"002352":1}'),
            dict(scheme="fund_bg_pub12_iv20", capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-10"), shift=-.003,
                 equity=.75, cash=0., funds=json.dumps({"513500": .025, "513100": .142, "518880": .083}),
                 stocks='{"002352":1}'),
        ]).set_index(["scheme", "capital", "date"]).sort_index()
        with patch.object(funds, "table", return_value=rows):
            plan = funds.target("fund_bg_pub12_iv20", "2026-12-11")
            self.assertTrue(plan["degraded"])
            self.assertEqual(plan["gold_shift"], 0.0)
            self.assertIsNone(plan["us_day"])
            self.assertAlmostEqual(plan["equity"], 0.75)
            self.assertAlmostEqual(plan["funds"]["518880"], 0.086)
            self.assertAlmostEqual(plan["funds"]["513500"], 0.024)
            note = funds.rotation_note(plan)
            self.assertIn("自动按同底仓零隐波母目标比例执行", note)
            self.assertIn("黄金 8.60%", note)

    def test_promoted_default_has_honest_disclosure_and_top_rank(self):
        from invest.modules.allocation import engine
        self.assertEqual(engine.DEFAULT_SCHEME, "fund_bg_pub12_iv20")
        self.assertIn("fund_iv20", funds.CATALOG)
        self.assertIn("fund_public_core", funds.CATALOG)
        self.assertIn("fund_bg_pub12_base", funds.CATALOG)
        self.assertEqual(funds.CATALOG["fund_bg_pub12_iv20"][0], "进攻门控 · 隐波20精选12")
        reason_100 = funds.default_reason("fund_bg_pub12_iv20", 1000000)
        reason_300 = funds.default_reason("fund_bg_pub12_iv20", 3000000)
        for text in (funds.CATALOG["fund_bg_pub12_iv20"][1], reason_100, reason_300):
            self.assertIn("已知同日溢价超过 5% 时暂停新增买入", text)
            self.assertIn("溢价未知，仍按市价估算", text)
            self.assertIn("最近一次已知溢价和日期", text)
            self.assertIn("同日同档零隐波母目标", text)
            self.assertIn("调仓目标单股上限 12%", text)
        for text in (reason_100, reason_300):
            self.assertIn("分别排第 1、第 1", text)
            self.assertIn("0.8–0.9 个百分点/年", text)
            self.assertIn("永久保留可选", text)

    def test_target_raises_signal_unavailable_on_duplicate_rows_or_missing_tier(self):
        dup_rows = pd.DataFrame([
            dict(scheme="fund_bg_pub12_iv20", capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-26"), shift=0.01,
                 equity=.75, cash=0., funds=json.dumps({"513500": .02, "513100": .14, "518880": .09}),
                 stocks='{"002352":1}'),
            dict(scheme="fund_bg_pub12_iv20", capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-26"), shift=-0.02,
                 equity=.75, cash=0., funds=json.dumps({"513500": .03, "513100": .14, "518880": .08}),
                 stocks='{"002352":1}'),
        ]).set_index(["scheme", "capital", "date"]).sort_index()
        with patch.object(funds, "table", return_value=dup_rows):
            with self.assertRaises(funds.SignalUnavailable):
                funds.target("fund_bg_pub12_iv20", "2026-12-11", 1000000)
            with self.assertRaises(funds.SignalUnavailable):
                funds.target("fund_bg_pub12_iv20", "2026-12-11", 3000000)


if __name__ == "__main__":
    unittest.main()
