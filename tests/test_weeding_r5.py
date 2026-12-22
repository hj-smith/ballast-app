import json
import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.modules.data import public_feeds
from invest.modules.jobs import auto_heal
from invest.modules.portfolio import otc_dca
from invest.modules.simulation import execution


class WeedingRound5Test(unittest.TestCase):
    def test_otc_dca_soft_delete_restore_and_month_day_31(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "biz.sqlite"
            plan = otc_dca.upsert_plan(
                account_id="A1",
                code="016532",
                security_id="OTC.016532",
                name="测试场外",
                amount=0.5,
                fee_rate=0.0,
                schedule_type="monthly",
                month_day=31,
                start_date="2026-12-01",
                db_path=db,
            )
            self.assertEqual(plan["month_day"], 31)
            otc_dca._record_run(
                plan["plan_id"], "2026-12-31", "2026-12-31", "APPLIED",
                Decimal("0.50"), Decimal("0"), Decimal("1.0"), "2026-12-31",
                Decimal("0.50"), Decimal("0"), Decimal("0.50"), "ok", db_path=db,
            )

            del_res = otc_dca.delete_plan(plan["plan_id"], db_path=db)
            self.assertTrue(del_res["deleted"])
            self.assertTrue(del_res["recoverable"])
            self.assertEqual(otc_dca.list_plans("A1", db_path=db), [])
            all_with_del = otc_dca.list_plans("A1", include_deleted=True, db_path=db)
            self.assertEqual(len(all_with_del), 1)
            self.assertEqual(all_with_del[0]["applied_count"], 1)

            restored = otc_dca.restore_plan(plan["plan_id"], db_path=db)
            self.assertIsNone(restored["deleted_at"])
            active = otc_dca.list_plans("A1", db_path=db)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["applied_count"], 1)

    def test_otc_dca_idempotent_ledger_marker(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "biz.sqlite"
            conn = sqlite3.connect(db)
            conn.execute("CREATE TABLE ledger_position_lot (account_id TEXT, lot_id TEXT)")
            conn.execute("INSERT INTO ledger_position_lot VALUES (?, ?)", ("A1", "DCA:P1:2026-12-21"))
            conn.commit()
            conn.close()
            self.assertTrue(otc_dca._ledger_already_posted("A1", "DCA:P1:2026-12-21", db_path=db))
            self.assertFalse(otc_dca._ledger_already_posted("A1", "DCA:P1:2026-12-22", db_path=db))

    def test_execution_plans_soft_delete_and_restore(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "acct.sqlite"
            with patch.object(execution, "ACCOUNTS_DB", db):
                saved = execution.save("conditions", {"code": "600036", "price": 35.0})
                self.assertEqual(len(execution.records("conditions")), 1)
                execution.remove("conditions", saved["id"])
                self.assertEqual(execution.records("conditions"), [])
                self.assertEqual(len(execution.records("conditions", include_deleted=True)), 1)
                execution.restore("conditions", saved["id"])
                self.assertEqual(len(execution.records("conditions")), 1)

    def test_auto_heal_preserves_corrupt_state_instead_of_clearing(self):
        with TemporaryDirectory() as tmp:
            lp = Path(tmp) / "auto_heal_latest.json"
            lp.write_text("{corrupt json", encoding="utf-8")
            incidents = auto_heal.open_incidents(latest_path=lp)
            self.assertEqual(len(incidents), 1)
            self.assertEqual(incidents[0]["source"], "auto_heal_state")
            corrupt_backups = list(Path(tmp).glob("auto_heal_latest.corrupt.*.json"))
            self.assertEqual(len(corrupt_backups), 1)

    def test_public_feeds_crowd_sentiment_does_not_wipe_on_invalid_payload(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "biz.sqlite"
            conn = sqlite3.connect(db)
            conn.execute(
                "CREATE TABLE ext_crowd_sentiment (security_id TEXT, code TEXT, platform TEXT, observed_at TEXT, rank INT, heat REAL)"
            )
            conn.execute(
                "INSERT INTO ext_crowd_sentiment VALUES ('CN.600036', '600036', '东财人气榜', '2026-12-22 10:00:00', 1, 2.5)"
            )
            conn.commit()
            conn.close()

            bad_df = pd.DataFrame([{"代码": "INVALID", "当前排名": 1, "涨跌幅": 1.0}])
            with patch.object(public_feeds.ak, "stock_hot_rank_em", return_value=bad_df), \
                    patch.object(public_feeds, "_code_to_sid_map", return_value={}):
                with self.assertRaises(ValueError):
                    public_feeds.refresh_crowd_sentiment(date(2026, 12, 22), db_path=db)

            conn = sqlite3.connect(db)
            cnt = conn.execute("SELECT count(*) FROM ext_crowd_sentiment").fetchone()[0]
            conn.close()
            self.assertEqual(cnt, 1)


if __name__ == "__main__":
    unittest.main()
