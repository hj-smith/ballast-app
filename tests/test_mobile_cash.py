from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path
from sqlite3 import IntegrityError
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app import server
from invest.app.pages import mobile_portfolio
from invest.app.pages.mobile import device_from_request
from invest.modules import imports
from invest.modules.imports import staging
from invest.modules.ledger import Account, AccountState, load_state, save_state
from invest.modules.portfolio import live_returns


class MobileCashTests(TestCase):
    url = "/api/m/cash/adjust"
    start = date(2026, 12, 9)
    day = date(2026, 12, 10)

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(server, "ACCOUNTS_DB", Path(folder) / "cash.sqlite"))
        self.enterContext(patch.object(server, "_today", return_value=self.day))
        self.enterContext(patch.dict(server.app.dependency_overrides, {device_from_request: lambda: {}}))
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)
        with closing(server._conn()) as conn, conn:
            for identity, cash in [("one", "100.0000"), ("two", "300"), ("paper", "500"), ("deleted", "700")]:
                kind = "PAPER" if identity == "paper" else "REAL"
                save_state(conn, AccountState(Account(identity, kind, opening_cash=Decimal(cash),
                                                       opening_as_of=self.start), rules=None))
            conn.execute("INSERT INTO account_profile VALUES ('one','甲',NULL),('deleted',NULL,'2026-12-09')")

    def state(self, identity="one"):
        with closing(server._conn()) as conn:
            return load_state(conn, identity, None)

    def post(self, body, status=200):
        response = self.client.post(self.url, json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def confirm(self, body):
        preview = self.post(body)
        result = self.post(dict(body, preview=False, revision=preview["revision"]))
        self.assertEqual(result["rows"], preview["rows"])
        return result

    def test_proportional_withdrawal_preserves_other_accounts(self):
        body = dict(account_id=None, action="withdraw", amount="1.01")
        preview = self.post(body)
        self.assertEqual((preview["before"], preview["after"]), (400, 398.99))
        self.assertEqual([(row["name"], row["after"]) for row in preview["rows"]],
                         [("甲", 99.75), ("two", 299.24)])
        self.assertEqual((self.state().cash, self.state().cash_movements), (100, []))
        self.post(dict(body, preview=False, revision=preview["revision"]))
        self.assertEqual(self.state().cash + self.state("two").cash, Decimal("398.99"))
        self.assertEqual(self.state().cash_movements[0].ref, self.state("two").cash_movements[0].ref)
        self.assertEqual((self.state("paper").cash, self.state("deleted").cash), (500, 700))

    def test_single_account_external_flows_do_not_create_profit(self):
        for action, amount in [("set", 80), ("deposit", 30), ("withdraw", 5), ("set", 105)]:
            self.confirm(dict(account_id="one", action=action, amount=amount))
        state = self.state()
        self.assertEqual((state.cash, self.state("two").cash, state.fills), (105, 300, []))
        self.assertEqual([(item.movement_type, item.signed_amount) for item in state.cash_movements],
                         [("CASH_ADJUST", -20), ("DEPOSIT", 30), ("WITHDRAW", -5)])
        result = live_returns.calculate([state], self.start, [self.start, self.day], {}, {}, {}, {"one": "甲"})
        self.assertEqual((result["profit"], result["flows"], result["income"]), (0, 5, 0))

    def test_zero_balances_and_last_cent(self):
        self.confirm(dict(account_id=None, action="set", amount=0))
        self.confirm(dict(account_id=None, action="deposit", amount="0.03"))
        self.assertEqual((self.state().cash, self.state("two").cash), (Decimal("0.02"), Decimal("0.01")))
        self.confirm(dict(account_id=None, action="withdraw", amount="0.03"))
        self.assertEqual((self.state().cash, self.state("two").cash), (0, 0))

    def test_rejected_and_insufficient_requests_never_write(self):
        body = dict(account_id="one", action="withdraw", amount=101)
        self.assertEqual(self.post(body)["shortfall"], 1)
        self.post(dict(body, amount=0), 400)
        self.post(dict(body, amount="-1"), 400)
        self.post(dict(body, amount="NaN"), 422)
        for identity in ["paper", "deleted", "missing", ""]:
            self.post(dict(body, account_id=identity), 400)
        with patch.dict(server.app.dependency_overrides, clear=True):
            self.post(body, 401)
        self.assertEqual(self.state().cash_movements, [])
        # 去确认墙后：单户直接传 preview=False 一次保存成功，且允许高精度小数与记录负现金余额
        direct = self.post(dict(account_id="one", action="withdraw", amount="101.005", preview=False), 200)
        self.assertEqual(direct["after"], -1.005)
        self.assertEqual(self.state().cash, Decimal("-1.005"))

    def test_concurrent_confirm_and_old_preview_after_balance_restored(self):
        body = dict(account_id=None, action="withdraw", amount=40)
        commit = dict(body, preview=False, revision=self.post(body)["revision"])
        self.post(dict(commit, amount=41), 409)
        self.post(dict(commit, account_id="one"), 409)
        with ThreadPoolExecutor(2) as pool:
            requests = [pool.submit(self.client.post, self.url, json=commit) for _ in range(2)]
            self.assertEqual(sorted(task.result().status_code for task in requests), [200, 409])
        self.assertEqual((self.state().cash, self.state("two").cash), (90, 270))
        self.confirm(dict(body, action="deposit"))
        self.post(commit, 409)
        self.assertEqual((self.state().cash, self.state("two").cash), (100, 300))

    def test_second_account_failure_rolls_back_entire_adjustment(self):
        with closing(server._conn()) as conn:
            conn.execute("CREATE TRIGGER fail_second BEFORE INSERT ON ledger_cash_movement "
                         "WHEN NEW.account_id='two' BEGIN SELECT RAISE(ABORT, 'test rollback'); END")
        with self.assertRaisesRegex(IntegrityError, "test rollback"):
            self.confirm(dict(account_id=None, action="withdraw", amount=40))
        self.assertEqual((self.state().cash, self.state("two").cash, self.state().cash_movements), (100, 300, []))

    def test_legacy_set_cash_invalidates_preview_and_refuses_paper(self):
        body = dict(account_id=None, action="set", amount=80)
        preview = self.post(body)
        response = self.client.post("/api/m/accounts/one/cash", json={"cash": "1,000.50"})
        self.assertEqual(response.json()["cash"], 1000.50)
        self.post(dict(body, preview=False, revision=preview["revision"]), 409)
        self.assertEqual(self.client.post("/api/m/accounts/paper/cash", json={"cash": "0"}).status_code, 400)
        self.assertEqual((self.state().cash, self.state("paper").cash), (Decimal("1000.50"), 500))

    def test_holdings_import_still_sets_cash_once(self):
        self.enterContext(patch.object(staging, "ACCOUNTS_DB", server.ACCOUNTS_DB))
        self.enterContext(patch.object(mobile_portfolio, "_trigger_multi_asset_refresh"))
        self.enterContext(patch.object(staging, "match_security", return_value=("STOCK", "")))
        security = dict(code="600000", name="测试股票", exchange="SSE", instrument_type="STOCK")
        self.enterContext(patch.object(staging, "_snapshot_security", return_value=security))
        self.enterContext(patch.object(imports, "add_manual_rows", return_value="id"))
        self.enterContext(patch.object(imports, "batch_detail", return_value=({}, [])))
        self.enterContext(patch.object(imports, "confirm", return_value={"applied": ["ok"]}))
        body = dict(account="甲", cash=125.75, rows=[dict(code="600000", qty=100, cost_price=12)])
        for _ in range(2):
            response = self.client.post("/api/m/import/commit", json=body)
            self.assertEqual(response.json()["applied"], 1)
        state = self.state()
        self.assertEqual((state.cash, len(state.cash_movements)), (Decimal("125.75"), 1))
        self.assertTrue(state.cash_movements[0].ref.startswith("IMPORT_CASH:"))
