"""复盘日记 /journal 含场外基金/积存金 Decimal 份额时的 JSON 序列化回归测试。"""
from __future__ import annotations

from decimal import Decimal
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app.pages import journal
from invest.app.server import app


class TestJournalDecimalScatter(unittest.TestCase):
    def test_journal_serializes_decimal_qty_in_scatter(self):
        client = TestClient(app, raise_server_exceptions=True)
        fake_excursions = [
            {
                "lot_id": "L1",
                "security_id": "SEC00000001",
                "qty": Decimal("1234.56"),
                "status": "持仓中",
                "mfe": Decimal("0.12"),
                "mae": Decimal("-0.04"),
                "drawdown": Decimal("-0.02"),
                "acquired": "2026-11-01",
                "end": "2026-12-22",
                "cost_per_share": Decimal("1.50"),
                "high": Decimal("1.68"),
                "low": Decimal("1.44"),
                "last": Decimal("1.65"),
            }
        ]
        with patch.object(journal.store, "lot_excursions", return_value=fake_excursions):
            r = client.get("/journal?account=ALL_REAL")
        self.assertEqual(r.status_code, 200)
        self.assertIn("1234.56", r.text)


if __name__ == "__main__":
    unittest.main()
