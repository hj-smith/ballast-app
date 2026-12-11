import json
import os
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import engine, signal_history
from invest.modules.portfolio import rebalance_diff
from invest.modules.research import semantic_gate as gate
from invest.modules.simulation import portfolio_paper


class AllocationVisibilityTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        location = patch.object(gate, "CACHE_PATH", self.root / "latest.json")
        location.start()
        self.addCleanup(location.stop)

    def test_later_gate_cannot_change_history(self):
        source = self.root / "nn.json"
        rows = [{"code": "000001", "name": "一"}, {"code": "000002", "name": "二"}]
        source.write_text(json.dumps({"as_of": "2025-04-10", "rebal_date": "2025-04-01",
                                      "models": {"Dual_v2_Neut_Q": {"top30": rows}}}), encoding="utf8")
        cutoff = date(2025, 4, 10)
        stamp = datetime.fromisoformat("2025-04-10T13:00:00+08:00").timestamp()
        os.utime(source, (stamp, stamp))
        def read(day):
            return engine._load_nn_v2_live_picks(as_of_day=day, snap_path=source)
        self.assertFalse(read(date(2025, 4, 9))[0])
        before = read(cutoff)
        doc = {"status": "OK", "updated_at": "2025-04-10 15:00:01", "scored_count": 21,
               "items": {"000001": {"grounded": True, "hard_veto": True}}}
        gate.CACHE_PATH.write_text(json.dumps(doc), encoding="utf8")
        self.assertEqual(before, read(cutoff))
        rows, info = read(date(2025, 4, 11))
        self.assertEqual([row["code"] for row in rows], ["000002"])
        self.assertEqual(info["semantic_gate_scored"], 1)
        self.assertEqual(read(date(2025, 4, 14)), before)

    def test_archive_cutoff_inclusive_and_missing_timestamp_excluded(self):
        visible = {"status": "OK", "updated_at": "2025-04-07T07:00:00Z"}
        for doc in (visible, visible, {"status": "OK", "updated_at": "2025-04-10T15:00:01+08:00"}):
            gate.archive_gate(doc)
        gate.CACHE_PATH.write_text('{"status":"OK","updated_at":"2025-04-12 00:00:00"}', encoding="utf8")
        self.assertEqual(len(list((self.root / "semantic_gate_history").glob("*.json"))), 2)
        self.assertEqual(gate.gate_as_of(date(2025, 4, 10)), visible)
        self.assertEqual(gate.gate_as_of(date(2025, 4, 14))["updated_at"], "2025-04-12 00:00:00")
        self.assertIsNone(gate.gate_as_of(date(2025, 4, 15)))
        self.assertIsNone(gate.gate_as_of(None))
        self.assertIsNone(gate.gate_time({"status": "OK", "updated_at": "2025-04-10"}))
        self.assertIsNone(gate.gate_time({"status": "LLM_GATE_DEGRADED", "updated_at": "2025-04-10 10:00:00"}))

    def test_rebalance_label_does_not_override_generation_time(self):
        document = {"as_of_rebal_date": "2025-04-01", "generated_at_utc": "2025-04-10T07:00:01Z"}
        self.assertFalse(signal_history.snapshot_visible(document, date(2025, 4, 10)))
        self.assertTrue(signal_history.snapshot_visible(document, date(2025, 4, 11)))
        self.assertFalse(signal_history.snapshot_visible({"as_of": "2025-04-01"}, date(2025, 4, 10)))

    def test_archive_preserves_visible_version_after_refresh(self):
        path = self.root / "legacy.json"
        path.write_text('{"as_of":"2025-04-01","picks":["old"]}', encoding="utf8")
        stamp = datetime.fromisoformat("2025-04-10T23:40:00+08:00").timestamp()
        os.utime(path, (stamp, stamp))
        before = signal_history.snapshot_as_of(path, date(2025, 4, 11))
        signal_history.save_snapshot(path, {"as_of":"2025-04-12","picks":["new"]})
        self.assertFalse(signal_history.snapshot_as_of(path, date(2025, 4, 10)))
        self.assertEqual(before, signal_history.snapshot_as_of(path, date(2025, 4, 11)))
        self.assertEqual(signal_history.snapshot_as_of(path, None)["picks"], ["new"])

    def test_bad_archive_does_not_erase_valid_gate(self):
        doc = {"status":"OK", "updated_at":"2025-04-10 14:15:00"}
        gate.archive_gate(doc)
        (self.root / "semantic_gate_history/20250410_143000_000000.json").write_text("{", encoding="utf8")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(gate.gate_as_of(date(2025, 4, 10)), doc)

    def test_gmm_no_later_fallback(self):
        fallback = {"date": "2025-04-11", "probs": {"顺风态": 0., "均衡态": 1., "防守态": 0.}}
        with patch.object(engine, "_load_adaptive_snapshot", return_value={"hmm_fallback": fallback}):
            self.assertEqual(engine._compute_hmm_regime(pd.DataFrame(), "2025-04-10")["source"], "unavailable")
            self.assertEqual(engine._compute_hmm_regime(pd.DataFrame(), "2025-04-11")["source"], "snapshot")

    def test_hk_close_and_rate_must_both_be_available(self):
        folder = self.root / "hk_connect"
        folder.mkdir()
        days = [date(2025, 4, 9), date(2025, 4, 10), date(2025, 4, 11)]
        pd.DataFrame({"date": days, "close": [10., 20., 99.], "code": "00001"}).to_parquet(folder / "hk_daily_raw.parquet")
        pd.DataFrame({"trading_date": days, "mid_fx": [.9, .91, .95], "currency": "HKD"}).to_parquet(folder / "sgt_fx.parquet")
        with patch.object(engine.paths, "STD_ROOT", self.root):
            self.assertEqual(engine._hk_prices_in_cny(["00001"], days[1]), {"00001": 9.})
            self.assertEqual(engine._hk_prices_in_cny(["00001"], days[2]), {"00001": 18.2})
            self.assertFalse(engine._hk_prices_in_cny(["00001"], days[0]))

    def test_hk_lot_amounts_and_unavailable_historical_lots(self):
        folder = self.root / "hk_connect"
        folder.mkdir()
        pd.DataFrame({"code": ["00001"], "lot_size": [500]}).to_parquet(folder / "hk_meta.parquet")
        picks = [{"code": "00001", "name": "测试", "is_hk": True, "weight": 1.}]
        with patch.object(engine.paths, "STD_ROOT", self.root), \
                patch.object(engine, "_lookup_asof_close", return_value={}), \
                patch.object(engine, "_hk_prices_in_cny", return_value={"00001": 10.}):
            for budget, cutoff, quantity in ((9999, None, 500), (4999, None, 0), (9999, date(2025, 4, 10), 0)):
                row = engine._penetrate_stock_picks(1., 0., budget, cutoff, explicit_picks=picks)[0][0]
                self.assertEqual(row["shares"], quantity)
                self.assertEqual(row["actual_amount"], quantity * 10.)

    def test_hk_research_basket_never_becomes_a_share_orders(self):
        scheme = "hk_connect_v2_lowbeta"
        with self.assertRaises(engine.SignalUnavailable):
            portfolio_paper.compute_target_basket("allocation", scheme, 1000000, date(2025, 4, 10))
        catalog = {"by_key": {"alloc:" + scheme: {"kind": "alloc", "ref": scheme}}}
        with patch.object(rebalance_diff, "list_strategy_catalog", return_value=catalog), \
                self.assertRaises(engine.SignalUnavailable):
            rebalance_diff.build_target_weights("alloc:" + scheme, 1000000)
