from contextlib import closing
from datetime import date
from decimal import Decimal
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pandas as pd
from fastapi.testclient import TestClient

from invest.app import server
from invest.app.pages import rebalance
from invest.modules.imports import staging
from invest.modules.ledger.model import Account, AccountState
from invest.modules.ledger.store import init_schema, save_state
from invest.modules.portfolio import rebalance_diff


class SnapshotPostingTests(TestCase):
    def test_combined_real_excludes_custom_paper_and_keeps_individual_selection(self):
        directory = self.enterContext(TemporaryDirectory())
        database = Path(directory) / "sources.sqlite"
        self.enterContext(patch.object(staging, "ACCOUNTS_DB", database))
        self.enterContext(patch.object(rebalance_diff, "_load_security_maps", return_value=({}, {}, {})))
        with closing(staging._connect()) as conn:
            init_schema(conn)
            conn.execute("CREATE TABLE account_profile (account_id TEXT PRIMARY KEY, name TEXT, deleted_at TEXT)")
            for identity, kind, amount in (("A", "REAL", 500), ("B", "REAL", 200), ("practice", "PAPER", 8000)):
                conn.execute("INSERT INTO account_profile VALUES (?, '同名账户', NULL)", (identity,))
                save_state(conn, AccountState(Account(identity, kind, opening_cash=Decimal(amount),
                                                     opening_as_of=date(2026, 12, 10))))
        for source, expected in (("ALL", 700), ("ledger:B", 200), ("ledger:practice", 8000)):
            loaded = rebalance_diff.load_account_holdings_by_account("real", source, "2026-12-14", db_path=database)
            self.assertEqual(sum(item["cash"] for item in loaded["accounts"]), expected)
            if source == "ALL":
                self.assertEqual(len({row["account_id"] for row in loaded["accounts"]}), 2)
            if source == "ledger:practice":
                self.assertIn("自建模拟", loaded["label"])
                self.assertIn("自建模拟", loaded["accounts"][0]["account_id"])

    def test_posting_and_later_quantity_change_in_isolated_ledger(self):
        directory = self.enterContext(TemporaryDirectory())
        database = Path(directory) / "snapshot.sqlite"
        self.enterContext(patch.object(staging, "ACCOUNTS_DB", database))
        self.enterContext(patch.object(server, "ACCOUNTS_DB", database))
        self.enterContext(patch.object(server, "_accounts", side_effect=server._read_accounts))
        self.enterContext(patch.object(server, "get_security", return_value=dict(code="600000", name="合成证券")))
        state = AccountState(Account("unit", "REAL", opening_cash=Decimal(500), opening_as_of=date(2026, 12, 10)))
        fields = dict(security_id="S1", code="600000", qty=200, sellable_qty=None, cost_price=12,
                      exchange="SSE", statement_as_of="2026-12-11")
        with closing(staging._connect()) as conn:
            init_schema(conn)
            save_state(conn, state)
            with conn:
                conn.execute("INSERT INTO imports_batch (batch_id,account_id,source_kind,statement_kind,received_at,status) "
                             "VALUES ('demo','unit','IMAGE','POSITION_SNAPSHOT','2026-12-11T08:00:00+00:00','STAGED')")
                conn.execute("INSERT INTO imports_row (row_id,batch_id,line_number,raw_fields,normalized_fields,field_states,row_status) "
                             "VALUES ('line','demo',1,'{}',?,'{}','CONFIRMED')", (staging._json(fields),))
        client = TestClient(server.app)
        path = "/batch/demo?account=unit"
        self.assertNotIn("查看本账户调仓建议", client.get(path).text)
        self.assertEqual(staging.confirm("demo")["applied"], ["line"])
        body = client.get(path).text
        self.assertIn("查看本账户调仓建议", body)
        self.assertIn("不能排除识别错误", body)
        self.assertEqual(server._state("unit").cash, Decimal(500))
        staging.drop_snapshot_position("unit", "S1")
        self.assertNotIn("查看本账户调仓建议", client.get(path).text)


class SnapshotRebalanceTests(TestCase):
    def setUp(self):
        self.account = "账户甲 & 乙"
        self.accounts = [dict(account_id=self.account, account_type="REAL", name="合成账户", cash=500)]
        self.batch = dict(batch_id="demo", account_id=self.account, statement_kind="POSITION_SNAPSHOT",
                          source_kind="IMAGE", status="APPLIED", received_at="2026-12-11T08:00:00+00:00")
        self.rows = [dict(line_number=1, row_id="row", row_status="APPLIED", raw_fields={}, field_states={},
                          normalized_fields=dict(code="600000", security_id="S1", qty=100))]
        self.diff = [dict(security_id="S1", broker_qty=100, ledger_qty=100, difference=0, broker_sellable_qty=100)]
        self.enterContext(patch.object(server, "_accounts", return_value=self.accounts))
        self.enterContext(patch.object(server, "batch_detail", return_value=(self.batch, self.rows)))
        self.enterContext(patch.object(server, "diff_against_ledger", side_effect=lambda *_: pd.DataFrame(self.diff, dtype=object)))
        self.enterContext(patch.object(server, "_state", return_value=SimpleNamespace(fills=[])))
        self.enterContext(patch.object(server, "get_security", return_value=dict(code="600000", name="合成证券")))
        self.client = TestClient(server.app)

    def render(self):
        result = self.client.get("/batch/demo", params={"account": self.account})
        self.assertEqual(result.status_code, 200)
        return result.text

    def test_verified_account_opens_exact_source(self):
        body = self.render()
        marker = "查看本账户调仓建议"
        self.assertIn(marker, body)
        link = unescape(body.split(marker)[0].rsplit('href="', 1)[1].split('"', 1)[0])
        self.assertEqual(urlsplit(link).path, "/rebalance")
        self.assertEqual(parse_qs(urlsplit(link).query),
                         dict(account=[self.account], source_mode=["real"], source_id=["ledger:" + self.account]))
        sources = dict(real_accounts=[dict(account_id=self.account, source_id="ledger:" + self.account)])
        with patch.object(rebalance.rd, "list_account_sources", return_value=sources), \
                patch.object(rebalance, "_generate_plan", return_value={}) as plan, \
                patch.object(rebalance, "_render_plan_page", return_value="合成预览"):
            self.assertEqual(self.client.get(link).text, "合成预览")
            self.assertEqual(plan.call_args.kwargs["source_id"], "ledger:" + self.account)
            self.assertEqual(plan.call_args.kwargs["strategy_key"], rebalance.rd.DEFAULT_STRATEGY)

    def test_all_real_and_conflicting_selection(self):
        sources = dict(real_accounts=[dict(account_id="A", source_id="ledger:A", name="B", account_type="REAL"),
                                     dict(account_id="B", source_id="ledger:B", name="同名", account_type="REAL")])
        with patch.object(rebalance.rd, "list_account_sources", return_value=sources), \
                patch.object(rebalance, "_generate_plan", return_value={}) as plan, \
                patch.object(rebalance, "_render_plan_page", return_value="合成预览"):
            for account, expected in (("ALL_REAL", "ALL"), ("ALL", "ALL"), ("B", "ledger:B")):
                response = self.client.get("/rebalance", params={"account": account})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(plan.call_args.kwargs["source_id"], expected)
            plan.reset_mock()
            conflict = {"account": "B", "source_mode": "real", "source_id": "ledger:A"}
            for endpoint in ("/rebalance", "/rebalance/export.csv", "/api/rebalance/plan", "/api/rebalance/staged"):
                self.assertEqual(self.client.get(endpoint, params=conflict).status_code, 422)
            for endpoint in ("/rebalance/plan", "/rebalance/export.csv"):
                self.assertEqual(self.client.post(endpoint, data=conflict).status_code, 422)
            plan.assert_not_called()

    def test_form_selection_drives_sidebar_and_export(self):
        sources = dict(real_accounts=[dict(account_id=code, account_type="REAL", source_id="ledger:" + code)
                                      for code in ("A", "B")])
        for source, expected in (("ledger:B", "B"), ("ALL", "ALL_REAL")):
            plan = dict(resolved_source_id=source, resolved_source_mode="real", account_sources=sources,
                        strategy_catalog={}, strategy_key="demo", summary={"extra_cash": 0},
                        incremental_only=False, min_trade_pct=.005, cash_policy="auto")
            with patch.object(rebalance.rd, "list_account_sources", return_value=sources), \
                    patch.object(rebalance, "_generate_plan", return_value=plan), \
                    patch.object(rebalance, "page", return_value="合成预览") as render:
                response = self.client.post("/rebalance/plan", data={"account": expected, "source_mode": "real", "source_id": source})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(render.call_args.kwargs["account"], expected)
                export = render.call_args.kwargs["export_csv_url"]
                self.assertEqual(parse_qs(urlsplit(export).query)["source_id"], [source])

    def test_custom_paper_only_and_simulation_source(self):
        sources = dict(real_accounts=[dict(account_type="PAPER", source_id="ledger:demo", account_id="demo")],
                       sim_accounts=[dict(source_id="ledger:SIM:plan")])
        with patch.object(rebalance.rd, "list_account_sources", return_value=sources):
            self.assertEqual(rebalance._resolve_page_source("", "auto", ""), ("real", "ledger:demo"))
            for query in ({"account": "ALL_REAL"}, {"source_mode": "sim", "source_id": "ledger:demo"}):
                self.assertEqual(self.client.get("/rebalance", params=query).status_code, 422)
            self.assertEqual(rebalance._resolve_page_source("demo", "sim", "ledger:SIM:plan"),
                             ("sim", "ledger:SIM:plan"))

    def test_discrepancies_and_unresolved_rows_do_not_claim_success(self):
        for status, difference in (("OBSERVED", -100), ("APPLIED", None), ("APPLIED", 1)):
            with self.subTest(status=status, difference=difference):
                self.rows[0]["row_status"] = status
                self.diff[0]["difference"] = difference
                self.assertNotIn("查看本账户调仓建议", self.render())
        self.diff[0]["difference"] = 0
        self.rows.append(dict(self.rows[0], row_status="PENDING", row_id="next"))
        self.assertNotIn("查看本账户调仓建议", self.render())
        self.rows[-1]["row_status"] = "APPLIED"
        self.assertNotIn("查看本账户调仓建议", self.render())

    def test_missing_position_does_not_imply_sale(self):
        self.diff.append(dict(security_id="S2", broker_qty=None, ledger_qty=20, difference=None, broker_sellable_qty=None))
        body = self.render()
        self.assertIn("移除快照持仓（不记卖出）", body)
        self.assertNotIn("查看本账户调仓建议", body)

    def test_no_shortcut_for_other_accounts_or_unposted_batches(self):
        result = self.client.get("/batch/demo", params={"account": "其他账户"}, follow_redirects=False)
        self.assertEqual(result.status_code, 303)
        self.assertEqual(parse_qs(urlsplit(result.headers["location"]).query), {"account": [self.account]})
        self.accounts[0]["account_type"] = "PAPER"
        self.assertNotIn("查看本账户调仓建议", self.render())
        self.accounts[0]["account_type"] = "REAL"
        self.rows[0]["row_status"] = "CONFIRMED"
        self.assertNotIn("查看本账户调仓建议", self.render())
