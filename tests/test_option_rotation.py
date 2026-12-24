from contextlib import closing
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import engine, fund_portfolios as funds
from invest.modules.data import refresh_risk_radars as radars
from invest.modules.simulation import portfolio_paper as paper


class RotationTests(unittest.TestCase):
    def test_optional_curve_loss_and_recovery_do_not_poison_default_rankings(self):
        with TemporaryDirectory() as directory:
            base, current, optional = [Path(directory) / name for name in ("base", "current", "optional")]

            def curve(scheme, final):
                return pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2025-01-01"]),
                                     **{f"{scheme}_{amount}": [1., final] for amount in (1000000, 3000000)}}).to_parquet()

            base.write_bytes(curve("fund_reference", 1.1))
            current.write_bytes(curve(funds.PROMOTED_ROTATION, 1.2))
            sample = curve(funds.HIGH52, 1.3)
            with patch.dict(funds.FINGERPRINTS, {base: sha256(base.read_bytes()).hexdigest()}), \
                    patch.dict(funds.R124_TABLES, {base: (current.name, sha256(current.read_bytes()).hexdigest())}), \
                    patch.dict(funds.HIGH52_TABLES, {base: (optional.name, sha256(sample).hexdigest())}):
                def standings():
                    return funds._default_standings(base, funds._table_signature(base))[1][1000000]

                with self.assertLogs(funds.logger, level="WARNING"):
                    self.assertEqual(standings().at[funds.PROMOTED_ROTATION, "place"], 1)
                optional.write_bytes(sample)
                self.assertEqual(standings().at[funds.PROMOTED_ROTATION, "place"], 2)
                optional.write_bytes(b"invalid")
                with self.assertLogs(funds.logger, level="WARNING"):
                    self.assertNotIn(funds.HIGH52, standings().index)
                optional.write_bytes(sample)
                self.assertEqual(standings().at[funds.HIGH52, "place"], 1)
                current.write_bytes(b"invalid")
                with self.assertRaises(funds.SignalUnavailable):
                    funds.table(base)

    def test_observation_rankings_remain_visible_alongside_the_default_pool(self):
        schemes = ["fund_reference", "fund_public_core", "fund_iv25"]
        curves = pd.DataFrame(index=pd.to_datetime(["2024-01-02", "2025-01-02"]))
        for amount in (1000000, 3000000):
            for index, scheme in enumerate(schemes):
                curves[f"{scheme}_{amount}"] = [1., 1.1 + index / 10]
        with patch.object(funds, "CATALOG", {key: funds.CATALOG[key] for key in schemes}), \
                patch.object(funds, "_read", return_value=curves):
            active, combined = funds._default_standings(Path("sample"), 0)
        for amount in (1000000, 3000000):
            self.assertNotIn("fund_iv25", active[amount].index)
            self.assertEqual(active[amount].at["fund_public_core", "place"], 1)
            self.assertEqual(combined[amount].at["fund_public_core", "place"], 2)
            self.assertEqual(combined[amount].at["fund_iv25", "place"], 1)

    def test_options_have_monthly_accounts_and_do_not_override_defaults(self):
        shortcuts = [entry["id"] for entry in funds.ROTATION_CHOICES]
        self.assertEqual(shortcuts, ["fund_public_core", *funds.ROTATIONS, *funds.R124_OBS])
        self.assertEqual(engine.DEFAULT_SCHEME, funds.PROMOTED_ROTATION)
        for scheme in funds.ROTATIONS:
            if scheme == funds.PROMOTED_ROTATION:
                self.assertNotIn("观察", engine.SCHEMES[scheme]["short"])
            else:
                self.assertIn("观察", engine.SCHEMES[scheme]["short"])
            self.assertEqual(funds.WEIGHTED[scheme], "public")
            account = paper.ALLOCATION_POLICIES[scheme]
            self.assertEqual(account["account_id"], "PORT:" + scheme)
            self.assertEqual(account["opening_cash"], 1000000)
            self.assertIn("每月首个交易日", paper.rebalance_label(account))
            current = dict(account, last_rebal_day="2026-12-11")
            self.assertFalse(paper._monthly_due(current, date(2026, 12, 14)))
            self.assertTrue(paper._monthly_due(current, date(2027, 1, 4)))

    def test_peak_observations_keep_the_base_sleeves_and_distinguish_february(self):
        rows = pd.DataFrame([
            dict(scheme=scheme, capital=capital, date=pd.Timestamp(day), last=pd.Timestamp(last),
                 us_day=pd.Timestamp(us_day), shift=.01, equity=.5, cash=.05,
                 funds='{"513500":0.15,"518880":0.3}', stocks='{"600000":0.6,"600001":0.4}')
            for scheme in (funds.HIGH52, funds.HIGH52_FEB)
            for capital in (1000000, 3000000)
            for day, last, us_day in (("2026-02-02", "2026-01-29", "2026-01-28"),
                                      ("2026-03-02", "2026-02-26", "2026-02-25"))
        ]).set_index(["scheme", "capital", "date"]).sort_index()
        with patch.object(funds, "table", return_value=rows):
            for scheme in (funds.HIGH52, funds.HIGH52_FEB):
                self.assertNotEqual(scheme, engine.DEFAULT_SCHEME)
                self.assertIn("手选研究观察方案", funds.basis(scheme))
                for amount in (1000000, 3000000):
                    feb = funds.target(scheme, "2026-02-09", amount)
                    march = funds.target(scheme, "2026-03-06", amount)
                    self.assertEqual(feb["tier"], amount)
                    self.assertEqual(feb["equity"], march["equity"])
                    self.assertEqual(feb["funds"], march["funds"])
                    self.assertEqual("二月沿用" in funds.rotation_note(feb), scheme == funds.HIGH52_FEB)
                    self.assertIn("52 周高点", funds.rotation_note(march))
                    self.assertIn("研究观察", funds.rotation_note(march))
                    self.assertFalse(march["promoted"])
            rows["us_day"] = rows["last"]
            with self.assertRaises(funds.SignalUnavailable):
                funds.target(funds.HIGH52_FEB, "2026-02-09")

    def test_nasdaq_tilt_uses_the_us_budget_and_keeps_the_rotation_clock(self):
        scheme = funds.NASDAQ_TILT
        rows = pd.DataFrame([
            dict(scheme=scheme, capital=1000000, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-25"), shift=-.00529100529100527,
                 equity=.565, cash=0., funds=json.dumps({"513500": .043034368328227976, "513100": .24725663696277728,
                                                       "518880": .14470899470899473}),
                 stocks='{"600000":1}')
        ]).set_index(["scheme", "capital", "date"])
        with patch.object(funds, "table", return_value=rows):
            plan = funds.target(scheme, "2026-12-11")
            note = funds.rotation_note(plan)
            self.assertIn("纳指占美股预算的 85.18%", note)
            self.assertIn("按整个账户计算，纳指占 24.73%，标普占 4.30%", note)
            self.assertIn("向纳指转移 4.35 个百分点", note)
            self.assertIn("黄金较无隐波母目标减少 0.529 个百分点", note)
            self.assertTrue(funds.target(scheme, "2027-01-04")["carried"])
            rows["us_day"] = rows["last"]
            with self.assertRaises(funds.SignalUnavailable):
                funds.target(scheme, "2026-12-11")

    def test_signal_cutoff_and_preview_respect_the_account_tier(self):
        scheme = "fund_iv10"
        rows = pd.DataFrame([
            dict(scheme=scheme, capital=capital, date=pd.Timestamp("2026-12-01"),
                 last=pd.Timestamp("2026-11-27"), us_day=pd.Timestamp("2026-11-25"), shift=delta,
                 equity=.5, cash=.1, funds=json.dumps({"513500": .25-delta, "518880": .15+delta}), stocks='{"600000":1}')
            for capital, delta in [(1000000, -.01), (3000000, .02)]
        ]).set_index(["scheme", "capital", "date"])
        with patch.object(funds, "table", return_value=rows):
            first = funds.target(scheme, "2026-12-11", 2000000)
            second = funds.target(scheme, "2026-12-11", 2000001)
            self.assertIn("减少 1.000 个百分点", funds.rotation_note(first))
            self.assertIn("增加 2.000 个百分点", funds.rotation_note(second))
            self.assertAlmostEqual(funds.sleeve_weights(first)["GOLD"], .14)
            self.assertFalse(first["carried"])
            self.assertTrue(funds.target(scheme, "2027-01-04")["carried"])
            for invalid in ("2026-11-27", "2026-12-02", "2026-11-19", None):
                rows["us_day"] = pd.Timestamp(invalid) if invalid else pd.NaT
                with self.assertRaises(funds.SignalUnavailable):
                    funds.target(scheme, "2026-12-11")

    def test_previous_premium_is_dated_and_does_not_block_a_current_price(self):
        latest = "2026-12-11"
        quote = dict(price_date=latest, close=2.26, nav_date="2026-12-10", historical_premium=.173105870547)
        result, = funds.choose_funds({"513100": .247}, {"513110": quote}, latest)
        self.assertTrue(result["choices"][0]["ready"])
        self.assertIsNone(result["choices"][0]["premium"])
        self.assertIn("2026-12-11 市价估算，当日溢价未知", result["reason"])
        self.assertIn("2026-12-10 收盘价与同日净值相比为 +17.31%", result["reason"])
        quoted = dict(quote, nav_date=latest, premium=.06)
        current, = funds.choose_funds({"513100": .247}, {"513110": quoted}, latest)
        self.assertFalse(current["choices"][0]["ready"])
        self.assertIn("同日溢价超过 5%", current["reason"])
        self.assertNotIn("17.31%", current["reason"])

    def test_new_account_retries_only_unpriced_items_even_on_same_day(self):
        spec = paper.ALLOCATION_POLICIES["fund_iv10"]
        day = date(2026, 12, 11)
        priced = dict(code="600001", instrument_type="STOCK", qty=100, name="甲", note="")
        missing = dict(priced, code="600002", name="乙")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.sqlite"
            first = dict(items=[priced, missing], pending_codes=[missing["code"]])
            paper.create_portfolio(**spec, start_day=day, db_path=path, target_provider=lambda *args: first)
            row, = paper.list_portfolios(path)
            self.assertTrue(row["waiting_signal"])
            self.assertEqual(row["waiting_codes"], ["600002"])
            self.assertEqual(row["pending_count"], 1)
            updated = dict(items=[dict(priced, qty=200), missing])
            result = paper.step_portfolio(spec["account_id"], day, db_path=path, target_provider=lambda *args: updated)
            self.assertFalse(result["waiting_signal"])
            self.assertEqual(result["rebal_orders"], 1)
            row, = paper.list_portfolios(path)
            self.assertEqual(row["waiting_codes"], [])
            self.assertFalse(row["waiting_signal"])
            with closing(paper._connect(path)) as connection:
                orders = dict(connection.execute("SELECT code,qty FROM port_paper_order"))
                self.assertEqual(orders, {"600001": 100, "600002": 100})

    def test_end_of_day_registration_leaves_the_tilt_for_explicit_creation(self):
        spec = paper.ALLOCATION_POLICIES[funds.NASDAQ_TILT]
        with TemporaryDirectory() as directory, patch.object(paper, "DEFAULT_PORTFOLIOS", (spec,)):
            path = Path(directory) / "paper.sqlite"
            with closing(paper._connect(path)) as connection:
                paper.init_schema(connection)
            self.assertEqual(paper.ensure_default_portfolios(date(2026, 12, 11), db_path=path,
                                                             include_batch_only=False), [])
            self.assertFalse(paper.list_portfolios(path))

    def test_partial_month_protects_fund_peers_and_only_retries_the_missing_exposure(self):
        spec = paper.ALLOCATION_POLICIES["fund_iv20"]
        stock = dict(code="600001", instrument_type="STOCK", qty=100, name="甲", note="")
        held = dict(code="513650", instrument_type="ETF", qty=500, name="原持仓", note="")
        positions = {held["code"]: held}
        with closing(paper._connect(":memory:")) as connection:
            paper.init_schema(connection)
            connection.execute("""INSERT INTO port_paper_account
                (account_id,name,category,strategy_kind,strategy_ref,opening_cash,cash,rebalance_days,
                 status,start_day,last_rebal_day,created_at) VALUES (?,?,?,?,?,1000000,1000000,0,
                 'RUNNING','2026-11-02','2026-11-02','2026-11-02')""",
                [spec[key] for key in ("account_id", "name", "category", "strategy_kind", "strategy_ref")])

            def advance(day, basket):
                account = connection.execute("SELECT * FROM port_paper_account").fetchone()
                return paper._monthly_orders(connection, account, day, 1e6, positions, lambda *args: basket)

            first = advance(date(2026, 12, 1), dict(items=[stock], pending_codes=["513500"]))
            self.assertEqual(first["rebal_orders"], 1)
            self.assertTrue(first["waiting_signal"])
            self.assertEqual(connection.execute("SELECT last_rebal_day FROM port_paper_account").fetchone()[0],
                             "2026-11-02")
            connection.execute("UPDATE port_paper_order SET status='FILLED'")
            second = advance(date(2026, 12, 2), dict(items=[stock], pending_codes=["159612", "600003"]))
            self.assertTrue(second["waiting_signal"])
            self.assertEqual(second["rebal_orders"], 0)
            self.assertEqual(paper._quote_gaps(connection, spec["account_id"], date(2026, 12, 2)), {"159612"})
            third = advance(date(2026, 12, 3), dict(items=[dict(stock, qty=300), dict(held, qty=700)]))
            self.assertEqual(third["rebal_orders"], 1)
            self.assertFalse(third["waiting_signal"])
            self.assertEqual(dict(connection.execute("SELECT code,qty FROM port_paper_order WHERE status='PENDING'")),
                             {"513650": 200})
            self.assertEqual(connection.execute("SELECT last_rebal_day FROM port_paper_account").fetchone()[0],
                             "2026-12-03")

    def test_archive_only_adds_common_days_and_preserves_first_print(self):
        dates = pd.bdate_range("2020-01-02", periods=254).strftime("%m/%d/%Y")

        def source(_source, symbol, _url):
            if symbol == "VIX3M":
                return ("DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(
                    f"{day},11,12,10,{close}\n" for day in dates)).encode(), None
            return ("DATE,GVZ\n" + "".join(f"{day},22\n" for day in dates[:limit])).encode(), None

        with TemporaryDirectory() as directory, patch.object(radars, "fetch", side_effect=source), \
                patch.object(radars, "latest_close", return_value=None), \
                patch.object(radars, "CBOE_PAIRS", Path(directory) / "archive.parquet"):
            close, limit = 11, 252
            self.assertEqual(radars.refresh_cboe()["added"], 252)
            initial = pd.read_parquet(radars.CBOE_PAIRS)
            close, limit = 12, 253
            result = radars.refresh_cboe()
            self.assertEqual((result["added"], result["revisions"]), (1, 252))
            updated = pd.read_parquet(radars.CBOE_PAIRS)
            pd.testing.assert_frame_equal(updated.iloc[:252], initial)
            self.assertEqual(updated.VIX3M.iat[-1], 12)
            self.assertEqual(len(updated), 253)
            self.assertTrue(result["stale"])
            with self.assertRaises(ValueError):
                radars.cboe_history(b"DATE,GVZ\n01/01/2026,5\n01/01/2026,6\n", "GVZ")

    def test_monthly_input_excludes_late_backfills_and_the_cutoff_day(self):
        dates = pd.bdate_range("2024-01-02", "2026-12-11")
        pairs = pd.DataFrame(dict(VIX3M=range(1, len(dates)+1), GVZ=range(len(dates), 0, -1),
                                  first_seen=dates.tz_localize(radars.BJ)), index=dates)
        days = list(dates[-90:].date)
        with patch.object(radars, "trading_days_between", return_value=days):
            report = radars.monthly_rotation_input(pairs, days[-1])
            self.assertEqual(report["decision"], date(2026, 12, 1))
            self.assertEqual(report["observations"][-1]["us_day"], date(2026, 11, 26))
            self.assertAlmostEqual(report["pair_mean"], 1 - 1 / 252)
            pairs.loc["2026-11-26", "first_seen"] = pd.Timestamp("2026-12-01 15:01", tz=radars.BJ)
            self.assertEqual(radars.monthly_rotation_input(pairs, days[-1])["observations"][-1]["us_day"],
                             date(2026, 11, 25))
            pairs["first_seen"] = pd.Timestamp("2026-12-02", tz=radars.BJ)
            self.assertFalse(radars.monthly_rotation_input(pairs, days[-1])["available"])

    def test_cash_windows_do_not_share_mutable_rows_or_invalid_drawdowns(self):
        with TemporaryDirectory() as directory, patch.object(funds, "ENTRY_WINDOWS", Path(directory)):
            path = Path(directory) / "fund_iv10_1000000.json"
            detail = path.parent / "drawdowns" / path.name
            detail.parent.mkdir()
            raw = dict(scheme="fund_iv10", capital=1000000)

            def read():
                return funds.cash_entries("fund_iv10", 1000000, with_details=True)

            for windows in ([], {"real": []}, {"real": {"36": []}}):
                path.write_text(json.dumps(dict(raw, windows=windows)), encoding="utf8")
                with self.assertLogs(funds.logger, "WARNING"):
                    self.assertIsNone(read())
            row = dict(start="2024-02-28", end="2024-03-01", dd=-.02)
            path.write_text(json.dumps(dict(raw, windows={"real": {"0": [row]}})), encoding="utf8")
            episode = dict(peak=row["start"], trough=row["end"], recovery=None, loss_cents=10000, days=2)
            for change in (dict(days=1), dict(days=2.), dict(loss_cents=True)):
                payload = dict(source_sha256=sha256(path.read_bytes()).hexdigest(),
                               windows={"real": {"0": [dict(episode, **change)]}})
                detail.write_text(json.dumps(payload), encoding="utf8")
                funds._entry_history.cache_clear()
                with self.assertLogs(funds.logger, "WARNING"):
                    self.assertNotIn("drawdowns", read())
            detail.unlink()
            read()["windows"]["real"]["0"].clear()
            self.assertEqual(read()["windows"]["real"]["0"], [row])

    def test_transient_oserror_does_not_poison_optional_high52_cache(self):
        with TemporaryDirectory() as directory:
            base, current, optional = [Path(directory) / name for name in ("base", "current", "optional")]

            def curve(scheme, final):
                return pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2025-01-01"]),
                                     **{f"{scheme}_{amount}": [1., final] for amount in (1000000, 3000000)}}).to_parquet()

            base.write_bytes(curve("fund_reference", 1.1))
            current.write_bytes(curve(funds.PROMOTED_ROTATION, 1.2))
            sample = curve(funds.HIGH52, 1.3)
            optional.write_bytes(sample)
            orig_verified = funds._verified_table
            calls = {"n": 0}

            def flaky_verified(path, fingerprint):
                if path == optional and calls["n"] < 2:
                    calls["n"] += 1
                    raise PermissionError("temporary file lock") if calls["n"] == 1 else FileNotFoundError("transient replace")
                return orig_verified(path, fingerprint)

            with patch.dict(funds.FINGERPRINTS, {base: sha256(base.read_bytes()).hexdigest()}), \
                    patch.dict(funds.R124_TABLES, {base: (current.name, sha256(current.read_bytes()).hexdigest())}), \
                    patch.dict(funds.HIGH52_TABLES, {base: (optional.name, sha256(sample).hexdigest())}), \
                    patch.object(funds, "_verified_table", side_effect=flaky_verified):
                sig = funds._table_signature(base)
                with self.assertLogs(funds.logger, level="WARNING"):
                    standings_first = funds._default_standings(base, sig)[1][1000000]
                self.assertNotIn(funds.HIGH52, standings_first.index)
                with self.assertLogs(funds.logger, level="WARNING"):
                    standings_race = funds._default_standings(base, sig)[1][1000000]
                self.assertNotIn(funds.HIGH52, standings_race.index)
                # Same stat signature after transient lock/unlink clears must immediately recover HIGH52
                standings_second = funds._default_standings(base, sig)[1][1000000]
                self.assertEqual(standings_second.at[funds.HIGH52, "place"], 1)

    def test_partial_high52_sibling_corruption_hides_high52_uniformly(self):
        orig_verified = funds._verified_bytes
        bad_target = funds.TARGETS.with_name(funds.HIGH52_TABLES[funds.TARGETS][0])

        def corrupt_targets_only(path, fingerprint):
            if path == bad_target:
                raise funds.SignalUnavailable("corrupt sibling")
            return orig_verified(path, fingerprint)

        funds._READ_CACHE.clear()
        funds._STANDINGS_CACHE.clear()
        try:
            with patch.object(funds, "_verified_bytes", side_effect=corrupt_targets_only):
                with self.assertLogs(funds.logger, level="WARNING"):
                    curves = funds.table(funds.CURVES)
                self.assertNotIn(f"{funds.HIGH52}_1000000", curves.columns)
        finally:
            funds._READ_CACHE.clear()
            funds._STANDINGS_CACHE.clear()
        # Recovers cleanly once sibling is healthy
        self.assertIn(f"{funds.HIGH52}_1000000", funds.table(funds.CURVES).columns)

    def test_signal_files_includes_side_tables(self):
        names = {path.name for path in paper.signal_files()}
        self.assertIn("r124_verified_targets.parquet", names)
        self.assertIn("r124_portfolio_selection.parquet", names)
        self.assertIn("high52_portfolio_curves.parquet", names)
        self.assertIn("high52_portfolio_proxy.parquet", names)
        self.assertIn("high52_portfolio_targets.parquet", names)
        self.assertIn("high52_portfolio_selection.parquet", names)
        self.assertIn("r130_portfolio_curves.parquet", names)
        self.assertIn("r130_portfolio_proxy.parquet", names)
        self.assertIn("r130_verified_targets.parquet", names)
        self.assertIn("r130_portfolio_selection.parquet", names)
        self.assertIn("r132_portfolio_curves.parquet", names)
        self.assertIn("r132_portfolio_proxy.parquet", names)
        self.assertIn("r132_verified_targets.parquet", names)
        self.assertIn("r132_portfolio_selection.parquet", names)

    def test_r130_contrarian_observation_isolation_and_disclosure(self):
        sid = funds.R130_CONTRARIAN
        self.assertIn(sid, funds.R124_OBS)
        self.assertIn(sid, funds.IV_OBSERVATIONS)
        self.assertIn(sid, funds.R124_SCHEMES)
        self.assertIn("2020", funds.CATALOG[sid][1])
        self.assertIn("19 年", funds.CATALOG[sid][1])
        self.assertIn("观察", funds.CATALOG[sid][0])
        self.assertEqual(engine.DEFAULT_SCHEME, funds.PROMOTED_ROTATION)

        for cap in (1000000, 3000000):
            plan = funds.target(sid, "2026-12-14", cap)
            self.assertLess(plan["last"], plan["date"])
            self.assertLessEqual(plan["sr_obs_day"], plan["last"])
            self.assertFalse(plan["sr_degraded"])
            self.assertTrue(plan["contrarian_c126"])
            self.assertAlmostEqual(sum(plan["stocks"].values()), 1.0, places=9)
            self.assertAlmostEqual(sum(plan["funds"].values()) + plan["equity"] + plan["cash"], 1.0, places=9)
            note = funds.rotation_note(plan)
            self.assertIn("126 日指数加权夏普", note)
            self.assertIn("2020", note)

        account = paper.ALLOCATION_POLICIES[sid]
        self.assertEqual(account["account_id"], f"PORT:{sid}")
        self.assertEqual(account["category"], "进攻门控与海外对照")
        self.assertEqual(account["opening_cash"], 1000000)

        # Corrupting a sibling r130 file hides only R130_CONTRARIAN and leaves PROMOTED_ROTATION intact
        orig_verified = funds._verified_bytes
        bad_target = funds.TARGETS.with_name(funds.R130_TABLES[funds.TARGETS][0])

        def corrupt_r130_targets(path, fingerprint):
            if path == bad_target:
                raise funds.SignalUnavailable("corrupt r130 sibling")
            return orig_verified(path, fingerprint)

        funds._READ_CACHE.clear()
        funds._STANDINGS_CACHE.clear()
        try:
            with patch.object(funds, "_verified_bytes", side_effect=corrupt_r130_targets):
                with self.assertLogs(funds.logger, level="WARNING"):
                    curves = funds.table(funds.CURVES)
                self.assertNotIn(f"{sid}_1000000", curves.columns)
                self.assertIn(f"{funds.PROMOTED_ROTATION}_1000000", curves.columns)
        finally:
            funds._READ_CACHE.clear()
            funds._STANDINGS_CACHE.clear()
        self.assertIn(f"{sid}_1000000", funds.table(funds.CURVES).columns)

    def test_r132_ah30_observation_isolated_from_default_and_a_share_paper(self):
        sid = funds.R132_AH30
        self.assertIn(sid, funds.R124_OBS)
        self.assertIn(sid, funds.IV_OBSERVATIONS)
        self.assertIn(sid, funds.R124_SCHEMES)
        self.assertIn("观察", funds.CATALOG[sid][0])
        self.assertEqual(engine.DEFAULT_SCHEME, funds.PROMOTED_ROTATION)
        self.assertNotIn(sid, paper.ALLOCATION_POLICIES)

        scheme_meta = funds.schemes()[sid]
        self.assertTrue(scheme_meta.get("paper_unavailable"))

        for cap in (1000000, 3000000):
            plan = funds.target(sid, "2026-12-14", cap)
            self.assertLess(plan["last"], plan["date"])
            self.assertIn("002352", plan["ah_swaps"])
            self.assertEqual(plan["ah_swaps"]["002352"]["hk_code"], "06936")
            self.assertAlmostEqual(sum(plan["stocks"].values()), 1.0, places=9)
            self.assertAlmostEqual(sum(plan["funds"].values()) + plan["equity"] + plan["cash"], 1.0, places=9)
            note = funds.rotation_note(plan)
            self.assertIn("06936", note)
            self.assertIn("A/H 折价换 H 股", note)
            summary, notes = funds.selection_notes(sid, plan)
            self.assertIn("06936", notes["002352"])

        # Corrupting a sibling r132 file hides only R132_AH30 and leaves PROMOTED_ROTATION intact
        orig_verified = funds._verified_bytes
        bad_target = funds.TARGETS.with_name(funds.R132_TABLES[funds.TARGETS][0])

        def corrupt_r132_targets(path, fingerprint):
            if path == bad_target:
                raise funds.SignalUnavailable("corrupt r132 sibling")
            return orig_verified(path, fingerprint)

        funds._READ_CACHE.clear()
        funds._STANDINGS_CACHE.clear()
        try:
            with patch.object(funds, "_verified_bytes", side_effect=corrupt_r132_targets):
                with self.assertLogs(funds.logger, level="WARNING"):
                    curves = funds.table(funds.CURVES)
                self.assertNotIn(f"{sid}_1000000", curves.columns)
                self.assertIn(f"{funds.PROMOTED_ROTATION}_1000000", curves.columns)
        finally:
            funds._READ_CACHE.clear()
            funds._STANDINGS_CACHE.clear()
        self.assertIn(f"{sid}_1000000", funds.table(funds.CURVES).columns)
