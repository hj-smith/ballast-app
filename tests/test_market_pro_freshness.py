from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from invest.app.pages import market_pro


class MarketProFreshnessTest(unittest.TestCase):
    def test_freshness_handles_mixed_tz_parquet_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            disclosures = root / "disclosures"
            (disclosures / "day=2026-12-21").mkdir(parents=True)
            (disclosures / "fund_hold_quarters").mkdir(parents=True)

            pd.DataFrame(
                {"published_at": [datetime(2026, 12, 20, 16, 0, tzinfo=timezone.utc)]}
            ).to_parquet(disclosures / "day=2026-12-21" / "sse.parquet", index=False)

            pd.DataFrame(
                {"report_date": [datetime(2026, 9, 30, 0, 0)]}
            ).to_parquet(disclosures / "fund_hold_quarters" / "fund_hold_20260930.parquet", index=False)

            with patch.object(market_pro, "STD_ROOT", root), patch.object(market_pro, "_run_logs", return_value=[]):
                rows, logs = market_pro._freshness()

        self.assertEqual(logs, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["table"], "disclosures")
        self.assertEqual(rows[0]["date"], "2026-12-21")
        self.assertEqual(rows[0]["field"], "published_at")
        self.assertEqual(rows[0]["rows"], 2)
        self.assertEqual(rows[0]["parts"], 2)


if __name__ == "__main__":
    unittest.main()
