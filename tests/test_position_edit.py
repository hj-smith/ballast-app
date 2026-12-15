from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app import server
from invest.app.pages.mobile import device_from_request
from invest.modules.imports import staging
from invest.modules.ledger import Account, AccountState, Lot, init_schema, load_state, save_state, total_qty


class PositionEditTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(staging, "ACCOUNTS_DB", Path(folder) / "unit.sqlite"))
        self.day = date(2026, 12, 11)
        self.enterContext(patch.object(server, "_today", return_value=self.day))
        self.enterContext(patch.object(staging, "_snapshot_security", side_effect=self.security))
        self.client = TestClient(server.app)
        self.enterContext(patch.dict(server.app.dependency_overrides, {device_from_request: lambda: {}}))
        with closing(staging._connect()) as conn:
            init_schema(conn)
            for name in ("unit", "other"):
                state = AccountState(Account(name, "REAL", opening_cash=Decimal(5000),
                                             opening_as_of=date(2026, 12, 7)))
                state.lots = [
                    Lot("old", "STOCK", "OPENING", None, date(2026, 12, 8), 200, Decimal(2000), "CONFIRMED"),
                    Lot("fund", "FUND", "OPENING", None, date(2026, 12, 8), Decimal("12.35"), None, "PENDING"),
                ]
                save_state(conn, state)

    def security(self, identity, *args):
        if identity == "FUND":
            return dict(code="000001", name="测试基金", exchange="OTC", board="OTC", instrument_type="OTC_FUND")
        return dict(code="600000", name="测试股票", exchange="SSE", board="主板", instrument_type="STOCK")

    def state(self, account="unit"):
        with closing(staging._connect()) as conn:
            return load_state(conn, account, None)

    def post(self, action, value=0, expected=200, status=200, mobile=True, **extra):
        body = dict(account="unit", security_id="STOCK", action=action, value=value, expected_qty=expected, preview=False)
        response = self.client.post("/api/m/holdings/adjust" if mobile else "/positions/adjust", json={**body, **extra})
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def test_snapshot_actions_preserve_cash_and_other_positions(self):
        preview = self.post("add", 100, price=13, fee=3, preview=True)
        self.assertEqual((preview["after"], preview["cost"]), (300, 11.01))
        self.assertEqual(total_qty(self.state(), "STOCK"), 200)
        updated = self.post("add", 1300, price=13, fee=3, unit="amount", mobile=False)
        self.assertEqual(updated["cost"], preview["cost"])
        self.post("add", 100, status=400)
        reduced = self.post("reduce", 50, 300, unit="percent")
        self.assertEqual((reduced["after"], reduced["cost"]), (150, 11.01))
        self.post("set", 123, 150, cost=9, sellable=103)
        self.assertEqual([item.qty_remaining for item in self.state().lots if item.security_id == "STOCK"], [103, 20])
        self.post("clear", expected=123)
        state = self.state()
        self.assertEqual((total_qty(state, "STOCK"), state.cash, len(state.fills)), (0, 5000, 0))
        self.assertEqual(total_qty(state, "FUND"), Decimal("12.35"))
        self.assertEqual(total_qty(self.state("other"), "STOCK"), 200)

    def test_over_reduction_and_fractional_funds(self):
        self.post("reduce", 201, status=400)
        self.post("add", "0.25", status=400)
        self.post("add", 100, unit="amount", status=400)
        self.post("set", 10, sellable=11, status=400)
        cleared = self.post("set", 0)
        self.assertEqual(cleared["after"], 0)
        self.assertEqual(total_qty(self.state(), "STOCK"), 0)
        change = self.post("reduce", "0.0031", "12.35", security_id="FUND")
        self.assertEqual(change["after"], 12.3469)
        self.assertIsNone(change["cost"])
        self.assertEqual(total_qty(self.state(), "FUND"), Decimal("12.3469"))

    def test_trade_cash_fifo_fees_and_history(self):
        trade = dict(mode="trade", traded_on="2026-12-10", price=13, fee=3)
        buy = self.post("add", 100, **trade)
        self.assertEqual((buy["after"], buy["cost"], buy["cash_after"]), (300, 11.01, 3697))
        check = self.post("clear", expected=300, preview=True)
        self.assertEqual(check["cash_after"], 3697)
        self.post("reduce", 250, 300, status=400, **trade)
        sale = self.post("reduce", 150, 300, **trade)
        self.assertEqual((sale["realized"], sale["cash_after"]), (447, 5644))
        self.assertAlmostEqual(sale["cost"], 1803 / 150)
        trade.update(traded_on="2026-12-11", price=12)
        final = self.post("clear", expected=150, **trade)
        self.assertEqual((final["cash_after"], final["realized"], final["after"]), (7441, -6, 0))
        self.assertEqual(len(self.state().fills), 3)
        self.assertEqual(len(self.state().fee_items), 3)

    def test_snapshot_after_trade_and_cost_change_during_preview(self):
        self.post("add", 100, mode="trade", traded_on="2026-12-10", price=13, fee=3)
        check = self.post("reduce", 25, 300, preview=True)
        self.post("set", 300, 300, cost=9)
        self.post("reduce", 25, 300, revision=check["revision"], status=400)
        result = self.post("reduce", 25, 300)
        self.assertEqual((result["after"], result["cost"], result["cash_after"]), (275, 9, 3697))
        self.assertEqual(len(self.state().fills), 1)
        sale = self.post("reduce", 100, 275, mode="trade", traded_on="2026-12-11", price=12, fee=1)
        self.assertEqual((sale["realized"], sale["cash_after"]), (299, 4896))

    def test_confirmed_sale_of_partially_unknown_snapshot_and_cross_asset_date(self):
        state = self.state()
        state.lots[0].sellable_from = None
        with closing(staging._connect()) as conn:
            save_state(conn, state)
        self.post("reduce", 100, mode="trade", traded_on="2026-12-11", price=12, fee=1)
        self.assertEqual(total_qty(self.state(), "STOCK"), 100)
        self.assertIsNone(self.state().lots[0].sellable_from)
        self.post("add", "0.5", "12.35", security_id="FUND", mode="trade", traded_on="2026-12-10", price=2)
        self.assertEqual(total_qty(self.state(), "FUND"), Decimal("12.85"))
        self.assertEqual(self.state().as_of, self.day)

    def test_add_import_uses_existing_cost_and_sellable_quantity(self):
        from invest.app.pages import mobile_portfolio
        from invest.modules import imports

        self.enterContext(patch.object(server, "ACCOUNTS_DB", staging.ACCOUNTS_DB))
        self.enterContext(patch.object(mobile_portfolio, "_ensure_real_account", return_value="unit"))
        self.enterContext(patch.object(mobile_portfolio, "_trigger_multi_asset_refresh"))
        self.enterContext(patch.object(staging, "match_security", return_value=("STOCK", "")))
        self.enterContext(patch.object(imports, "batch_detail", return_value=({}, [])))
        self.enterContext(patch.object(imports, "confirm", return_value={"applied": ["ok"]}))
        capture = self.enterContext(patch.object(imports, "add_manual_rows", return_value="id"))
        row = mobile_portfolio.CommitRow(code="600000", qty=100, sellable_qty=20, cost_price=13)
        mobile_portfolio._commit_rows_to_account("unit", [row], mode="add")
        saved = capture.call_args.args[1][0]
        self.assertEqual((saved["qty"], saved["sellable_qty"], Decimal(saved["cost_price"])), ("300", "220", 11))
