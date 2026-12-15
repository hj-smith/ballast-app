"""第 4 轮每周代码除草回归验证（覆盖双长老发现的高危底线漏洞与广义防御解除）。"""
from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import closing
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from invest.app import server
from invest.app.pages import derivatives, mobile_portfolio
from invest.app.pages.mobile import device_from_request
from invest.modules.allocation import adaptive_20y
from invest.modules.imports import staging
from invest.modules.ledger import (
    Account, AccountState, Fill, Lot, apply_corporate_actions, apply_fill,
    init_schema, load_seed, load_state, save_state,
)
from invest.modules.reporting import open_tools, store as rep_store
from invest.modules.simulation import hk_paper
from invest.platform import calendar
from invest.platform.runtime.paths import SEED_ROOT


class WeedingRound4Regressions(unittest.TestCase):
    def test_g02_g03_g08_mobile_account_isolation_and_zero_apply_preserves_cash(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "accounts.sqlite"
            with patch.object(server, "ACCOUNTS_DB", db), \
                    patch.object(staging, "ACCOUNTS_DB", db), \
                    patch.object(server, "_today", return_value=date(2026, 12, 11)), \
                    patch.dict(server.app.dependency_overrides, {device_from_request: lambda: {}}):
                with closing(server._conn()) as conn, conn:
                    init_schema(conn)
                    save_state(conn, AccountState(Account("甲", "REAL", opening_cash=Decimal(5000),
                                                          opening_as_of=date(2026, 12, 1)), rules=None))
                    save_state(conn, AccountState(Account("乙", "REAL", opening_cash=Decimal(2000),
                                                          opening_as_of=date(2026, 12, 1)), rules=None))
                    # 乙改名成“甲”：按明确编号“甲”解析时必须仍命中甲，绝不串写进乙（G02）
                    conn.execute("INSERT INTO account_profile(account_id, name, deleted_at) VALUES ('乙', '甲', NULL)")
                self.assertEqual(mobile_portfolio._ensure_real_account("甲"), "甲")

                # 软删“甲”进回收站后，手机端再找“甲”绝不能命中已删除的“甲”（G03/B4-12）
                client = TestClient(server.app)
                self.assertEqual(client.post("/api/m/accounts/甲/delete").status_code, 200)
                resolved = mobile_portfolio._ensure_real_account("甲")
                self.assertNotEqual(resolved, "甲")
                # 恢复“甲”并改名
                self.assertEqual(client.post("/api/m/accounts/甲/restore").status_code, 200)
                self.assertEqual(client.post("/api/m/accounts/甲/rename", json={"name": "甲主户"}).status_code, 200)

                # G08：整批坏代码零入账时，绝不提前篡改账户现金
                bad_rows = [mobile_portfolio.CommitRow(code="NONEXISTENT999", name="不存在", qty=100)]
                res = mobile_portfolio._commit_rows_to_account("甲", bad_rows, cash=125.0)
                self.assertEqual(res["applied"], 0)
                with closing(server._conn()) as conn:
                    cash_after = Decimal(conn.execute("SELECT cash FROM ledger_account WHERE account_id='甲'").fetchone()[0])
                self.assertEqual(cash_after, Decimal(5000))

    def test_n01_atomic_corporate_action_dedup_allows_retry_after_rollback(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "accounts.sqlite"
            rules = load_seed(SEED_ROOT / "A股交易规则种子.csv")
            with closing(sqlite3.connect(db)) as conn:
                init_schema(conn)
                state = AccountState(Account("acc1", "REAL", opening_cash=Decimal(0),
                                             opening_as_of=date(2026, 12, 1)), rules=rules)
                state.lots.append(Lot("L1", "SEC1", "OPENING", date(2026, 12, 1), date(2026, 12, 2),
                                      Decimal(100), Decimal(1000), "CONFIRMED"))
                save_state(conn, state)

            actions = [{
                "security_id": "SEC1", "action_type": "CASH_DIVIDEND", "ex_date": date(2026, 12, 10),
                "pay_date": date(2026, 12, 10), "pay_date_rule": "EX_DATE",
                "listing_date": None, "listing_date_rule": None,
                "cash_per_share": Decimal("1"), "ratio_per_share": None,
                "plan_status": "实施", "implemented": True, "source": "sina", "source_key": "k1",
            }]
            # 模拟事务在 save_state 前异常中断并回滚
            with closing(sqlite3.connect(db)) as conn:
                try:
                    with conn:
                        conn.execute("BEGIN IMMEDIATE")
                        st = load_state(conn, "acc1", rules)
                        apply_corporate_actions(st, actions, date(2026, 12, 11), conn=conn, commit=False)
                        raise RuntimeError("simulated crash before save_state")
                except RuntimeError:
                    pass
                # 重试必须正常入账 100 元，而不是 ALREADY_APPLIED 永久漏记
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    st2 = load_state(conn, "acc1", rules)
                    recs = apply_corporate_actions(st2, actions, date(2026, 12, 11), conn=conn, commit=False)
                    save_state(conn, st2)
                self.assertEqual(recs[0]["status"], "APPLIED")
                final_state = load_state(conn, "acc1", rules)
                self.assertEqual(final_state.cash, Decimal("100"))

    def test_n04_round_trips_include_opening_lots_matching_ledger_fifo(self):
        rules = load_seed(SEED_ROOT / "A股交易规则种子.csv")
        st = AccountState(Account("fifo", "REAL", opening_cash=Decimal(10000),
                                  opening_as_of=date(2026, 12, 1)), rules=rules)
        st.lots.append(Lot("OPEN1", "SEC1", "OPENING", date(2026, 12, 1), date(2026, 12, 2),
                           Decimal(100), Decimal(1000), "CONFIRMED"))
        t1 = datetime(2026, 12, 10, 2, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 10, 3, 0, tzinfo=timezone.utc)
        apply_fill(st, Fill("F1", "O1", "SEC1", "SSE", "主板", "STOCK", "BUY", 100, Decimal(12), date(2026, 12, 10), t1, "IMPORT"), [], calendar)
        apply_fill(st, Fill("F2", "O2", "SEC1", "SSE", "主板", "STOCK", "SELL", 100, Decimal(14), date(2026, 12, 10), t2, "IMPORT"), [], calendar)
        rt = rep_store.round_trips("fifo", state=st)
        closed = [t for t in rt["trips"] if t["state"] == "CLOSED"]
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["pnl"], Decimal("400"))

    def test_g19_b4_13_b4_14_reporting_store_multi_card_edit_and_soft_delete(self):
        with TemporaryDirectory() as tmp:
            bdb = Path(tmp) / "biz.sqlite"
            with patch.object(rep_store, "BUSINESS_DB", bdb), patch.object(rep_store, "_READY_PATH", None):
                d = date(2026, 12, 15)
                rep_store.save_review_card(d, "甲", "市场甲", "复盘甲", 5, "计划甲", "600000")
                rep_store.save_review_card(d, "乙", "市场乙", "复盘乙", 4, "计划乙", "600036")
                cards = rep_store.review_cards()
                self.assertEqual(len(cards), 2)
                self.assertEqual({c["account"] for c in cards}, {"甲", "乙"})
                rep_store.delete_review_card(cards[0]["id"])
                self.assertEqual(len(rep_store.review_cards()), 1)
                rep_store.restore_review_card(cards[0]["id"])
                self.assertEqual(len(rep_store.review_cards()), 2)

                mid = rep_store.add_memo("SEC1", "初版逻辑", 20.0, "风险", 15.0, d)
                rep_store.update_memo(mid, core_logic="修订逻辑", target_price=22.0)
                self.assertEqual(rep_store.memos("SEC1")[0]["core_logic"], "修订逻辑")
                rep_store.delete_memo(mid)
                self.assertEqual(rep_store.memos("SEC1"), [])
                rep_store.restore_memo(mid)
                self.assertEqual(len(rep_store.memos("SEC1")), 1)

    def test_n18_hybrid_ah30_missing_price_never_liquidates_target_holding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "hybrid.sqlite"
            pd.DataFrame([{"code": "06936", "lot_size": 200, "div_tax_rate": 0.20}]).to_parquet(root / "hk_meta.parquet", index=False)
            pd.DataFrame([
                {"date": "2026-12-10", "code": "06936", "open": 35.0, "high": 36.0, "low": 34.5, "close": 35.0, "volume": 1e6, "amount": 3.5e7},
                {"date": "2026-12-11", "code": "06936", "open": 35.0, "high": 36.0, "low": 34.8, "close": 35.5, "volume": 1e6, "amount": 3.5e7},
                {"date": "2026-12-14", "code": "06936", "open": 35.0, "high": 36.0, "low": 34.8, "close": 35.5, "volume": 1e6, "amount": 3.5e7},
            ]).to_parquet(root / "hk_daily_raw.parquet", index=False)
            pd.DataFrame([
                {"trading_date": "2026-12-10", "buy_fx": 0.85, "sell_fx": 0.848, "mid_fx": 0.849, "currency": "HKD"},
                {"trading_date": "2026-12-11", "buy_fx": 0.85, "sell_fx": 0.848, "mid_fx": 0.849, "currency": "HKD"},
                {"trading_date": "2026-12-14", "buy_fx": 0.85, "sell_fx": 0.848, "mid_fx": 0.849, "currency": "HKD"},
            ]).to_parquet(root / "sgt_fx.parquet", index=False)

            def plan_fn(day, _budget, _held=None):
                return {
                    "date": "2026-12-01" if day <= date(2026, 12, 11) else "2026-12-14",
                    "carried": False,
                    "equity": 1.0,
                    "funds": {},
                    "stocks": {"600000": 0.5, "600036": 0.5},
                    "ah_swaps": {},
                }

            def cn_bars_fn(codes, d):
                # 12-14 当日 600000 缺价，仍占 50% 权重，严禁生成清仓卖单
                table = {
                    date(2026, 12, 10): {"600000": {"open": 10.0, "close": 10.0, "name": "甲"}, "600036": {"open": 10.0, "close": 10.0, "name": "乙"}},
                    date(2026, 12, 11): {"600000": {"open": 10.0, "close": 10.0, "name": "甲"}, "600036": {"open": 10.0, "close": 10.0, "name": "乙"}},
                    date(2026, 12, 14): {"600036": {"open": 10.0, "close": 10.0, "name": "乙"}},
                }[d]
                return {c: table[c] for c in codes if c in table}

            hk_paper.ensure_ah30_paper_account(start_day=date(2026, 12, 10), db_path=db_path, root=root,
                                               plan_provider=plan_fn, cn_bars_provider=cn_bars_fn)
            hk_paper.step_hk_portfolios(date(2026, 12, 14), db_path=db_path, root=root,
                                        plan_provider=plan_fn, cn_bars_provider=cn_bars_fn,
                                        cn_actions_provider=lambda *_: {})
            with closing(sqlite3.connect(db_path)) as conn:
                sells = conn.execute("SELECT code, side FROM hk_paper_order WHERE code='600000' AND side='SELL'").fetchall()
                last_rebal = conn.execute("SELECT last_rebal_day FROM hk_paper_account").fetchone()[0]
            self.assertEqual(sells, [])
            self.assertEqual(last_rebal, "2026-12-01")

    def test_s01_option_shield_honors_small_user_capital_without_34x_override(self):
        captured = {}

        def fake_compute(total_assets, **kwargs):
            captured["total_assets"] = total_assets
            return {"total_assets": total_assets}

        with patch.object(derivatives.dh, "compute_cxsjc_and_synlong_live", side_effect=fake_compute):
            out = derivatives.derivatives_option_shield_api(total_assets=40_000.0)
        self.assertEqual(captured["total_assets"], 40_000.0)
        self.assertEqual(out["total_assets"], 40_000.0)

    def test_s06_cb_thermostat_distinguishes_zero_percentile_and_blocks_future_json(self):
        with TemporaryDirectory() as tmp:
            b1 = Path(tmp) / "b1.json"
            b1.write_text(json.dumps({
                "live_scan": {"market_temperature": {"as_of_day": "2026-12-11", "double_low_hist_pctile": 0.0, "median_double_low": 102.5}}
            }), encoding="utf-8")
            with patch.object(adaptive_20y, "load_cb_thermostat_series", return_value=None), \
                    patch.object(adaptive_20y, "B1_JSON_PATH", b1):
                # 真实 0.0 分位不得被 `or 0.95` 改成休眠
                st_now = adaptive_20y.live_cb_thermostat_state(as_of_day=date(2026, 12, 11))
                self.assertEqual(st_now["expanding_pctile"], 0.0)
                self.assertEqual(st_now["alloc_frac"], 1.0)
                # 查询 2020 年时不得读 2026-12-11 的未来 JSON
                st_past = adaptive_20y.live_cb_thermostat_state(as_of_day=date(2020, 1, 2))
                self.assertEqual(st_past["source"], "fallback")

    def test_staging_relaxed_inputs_and_no_computer_date_fabrication(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "stage.sqlite"
            with patch.object(staging, "ACCOUNTS_DB", db), \
                    patch.object(staging, "match_security", return_value=("SEC1", None)), \
                    patch.object(staging, "_snapshot_security", return_value={"code": "600000", "name": "浦发银行", "exchange": "SSE", "board": "主板", "instrument_type": "STOCK"}), \
                    patch.object(staging, "get_security", return_value={"code": "600000", "name": "浦发银行", "exchange": "SSE", "board": "主板", "instrument_type": "STOCK"}):
                with closing(staging._connect()) as conn:
                    init_schema(conn)
                    save_state(conn, AccountState(Account("u1", "REAL", opening_cash=Decimal(10000),
                                                          opening_as_of=date(2026, 12, 1)), rules=None))
                # 1. 可转债“张”单位不拦截；非必填成本价“待定”改数量后不反锁成 PENDING
                b1 = staging.stage_rows("u1", [{"code": "600000", "name": "浦发银行", "qty": "20", "quantity_unit": "张", "cost_price": "待定"}],
                                        "POSITION_SNAPSHOT", "generic", file_sha256="same_sha")
                _, rows1 = staging.batch_detail(b1)
                self.assertEqual(rows1[0]["row_status"], "CONFIRMED")
                st_after_edit = staging.edit_row(b1, rows1[0]["row_id"], {"qty": "30", "statement_as_of": "2026/12/10"})
                self.assertEqual(st_after_edit, "CONFIRMED")

                # 2. 相同 sha256 重复文件不再整份锁死 DUPLICATE_FILE
                b2 = staging.stage_rows("u1", [{"code": "600000", "name": "浦发银行", "qty": "0"}],
                                        "POSITION_SNAPSHOT", "generic", file_sha256="same_sha")
                b2_meta, b2_rows = staging.batch_detail(b2)
                self.assertEqual(b2_meta["status"], "STAGED")
                self.assertEqual(b2_rows[0]["row_status"], "CONFIRMED")

                # 3. 交割单仅有纯时刻无日期时不偷补电脑今日日期（N06）；有日期缺时分秒允许入账（B4-02）
                b3 = staging.stage_rows("u1", [
                    {"code": "600000", "side": "买入", "qty": "100", "price": "10", "executed_at": "10:30:00"},
                    {"code": "600000", "side": "买入", "qty": "100", "price": "10", "trading_date": "2026-12-10"},
                ], "FILLS", "generic")
                _, b3_rows = staging.batch_detail(b3)
                self.assertEqual(b3_rows[0]["row_status"], "PENDING")
                self.assertIsNone(b3_rows[0]["normalized_fields"]["trading_date"])
                self.assertEqual(b3_rows[1]["row_status"], "CONFIRMED")

    def test_open_tools_sql_default_allows_own_tables(self):
        with TemporaryDirectory() as tmp:
            bdb = Path(tmp) / "biz.sqlite"
            with closing(sqlite3.connect(bdb)) as conn, conn:
                conn.execute("CREATE TABLE user_watchlist(id INTEGER PRIMARY KEY, code TEXT)")
                conn.execute("INSERT INTO user_watchlist VALUES (1, '600000')")
            with patch.object(open_tools, "BUSINESS_DB", bdb):
                res = open_tools.query_sql("SELECT code FROM user_watchlist")
            self.assertEqual(res["rows"], [("600000",)])


if __name__ == "__main__":
    unittest.main()
