"""每日回测日更、前向模拟盘接续、全方案月度目标叠加与场外基金定投自动调仓单测。"""
from __future__ import annotations

import json
import sqlite3
from contextlib import ExitStack, closing
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from invest.modules.allocation import fund_portfolios, monthly_roll
from invest.modules.backtest import multi_year
from invest.modules.ledger import Account, AccountState, Lot, init_schema, load_seed, load_state, save_state, total_qty
from invest.modules.portfolio import otc_dca
from invest.platform.runtime.paths import SEED_ROOT


class DailyRefreshAndStitchTests(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.days = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
        for key in (
            "CURVES_JSON_PATH", "LONG_HORIZON_20Y_PATH", "LONG_HORIZON_20Y_RULES_PATH",
            "TRADING_CALENDAR_PATH", "ROUND11B_AI_NAVS_PATH", "ROUND11B_AI_19Y_NAVS_PATH",
            "ROUND16_V4_KM_19Y_NAVS_PATH", "ROUND21_V4_BULL05_19Y_NAVS_PATH",
            "ALPHA_MAX_19Y_NAVS_PATH", "DUAL_TRACK_19Y_NAVS_PATH",
            "ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH",
        ):
            stack.enter_context(patch.object(multi_year, key, self.folder / key))
        stack.enter_context(patch.object(multi_year, "RESEARCH_ADAPTIVE_OUT", self.folder))
        stack.enter_context(patch.object(multi_year, "_CACHE", {"mtime": None, "payload": None}))

        self.db_path = self.folder / "paper.sqlite"
        stack.enter_context(patch.object(multi_year, "PAPER_DB_PATH", self.db_path))

        bench = dict(
            id="benchmark_hs300", name="沪深300", short="沪深300", group="benchmark",
            group_label="基准", color="#111111", link="/", desc="",
            nav=[1.0, 1.01, 1.02, 1.03, 1.04],
        )
        rule_st = dict(
            id="five_core_combo", name="五核组合", short="五核", group="alpha_core",
            group_label="实证", color="#222222", link="/", desc="",
            nav=[1.0, 1.02, 1.04, 1.06, 1.10],
        )
        raw = dict(meta={"benchmark_id": "benchmark_hs300"}, dates=self.days, strategies=[bench, rule_st])
        multi_year.CURVES_JSON_PATH.write_text(json.dumps(raw), encoding="utf-8")
        # 故意构造只到 12-10 的旧 20Y 规则表和只到 12-09 的旧 long_horizon
        pd.DataFrame(
            {"five_core_combo": [2.0, 2.04]},
            index=pd.to_datetime(self.days[:2]),
        ).to_parquet(multi_year.LONG_HORIZON_20Y_RULES_PATH)
        lh_payload = dict(
            dates=self.days[:1],
            strategies={"benchmark_hs300": dict(bench, nav=[1.0])},
        )
        multi_year.LONG_HORIZON_20Y_PATH.write_text(json.dumps(lh_payload), encoding="utf-8")

    def test_forward_splice_never_rolls_newer_11y_rule_backward(self):
        data = multi_year.load_multi_year_data(rebuild_if_missing=False)
        st = next(s for s in data["strategies"] if s["id"] == "five_core_combo")
        # 20Y 旧曲线到 12-10 为 2.04，之后按 11Y 原账 1.02 -> 1.04 -> 1.06 -> 1.10 精确比例前向续接
        self.assertEqual(st["end_date"], "2026-12-15")
        self.assertAlmostEqual(st["nav"][0], 2.0, places=5)
        self.assertAlmostEqual(st["nav"][1], 2.04, places=5)
        self.assertAlmostEqual(st["nav"][-1], 2.04 * (1.10 / 1.02), places=5)

    def test_live_paper_tail_stitch_respects_gaps_and_hk_and_exclusions(self):
        # 写入一条封存至 12-10 的港股通曲线（2 个有效历史点）+ 模拟盘表（含 12-14/12-15 两日真实净值，12-11 未开盘）
        pd.DataFrame(
            {"HK2_9G6V_BAB15_Delayed1d": [1.48, 1.50]},
            index=pd.to_datetime(self.days[:2]),
        ).to_parquet(multi_year.ROUND19_HK_V2_DELAYED1D_11Y_NAVS_PATH)

        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("CREATE TABLE port_paper_account (account_id TEXT, strategy_ref TEXT)")
            conn.execute("CREATE TABLE port_paper_nav (account_id TEXT, trading_date TEXT, unit_nav REAL)")
            conn.execute("CREATE TABLE hk_paper_nav (account_id TEXT, trading_date TEXT, unit_nav REAL)")
            conn.execute("INSERT INTO hk_paper_nav VALUES ('HK_PORT:hk_connect_v2_lowbeta', '2026-12-14', 1.00)")
            conn.execute("INSERT INTO hk_paper_nav VALUES ('HK_PORT:hk_connect_v2_lowbeta', '2026-12-15', 1.02)")
            conn.commit()

        sig_before = multi_year.backtest_cache_sig()
        data = multi_year.load_multi_year_data(rebuild_if_missing=False)
        hk = next(s for s in data["strategies"] if s["id"] == "hk_connect_v2_lowbeta")
        self.assertEqual(hk["sealed_end_date"], "2026-12-10")
        self.assertEqual(hk["live_paper_stitch_from"], "2026-12-14")
        self.assertEqual(hk["end_date"], "2026-12-15")
        # 12-11 严禁伪造收益，保持 None；12-14 锚定 1.50，12-15 = 1.50 * 1.02 = 1.53
        self.assertIsNone(hk["nav"][2])
        self.assertAlmostEqual(hk["nav"][3], 1.50, places=5)
        self.assertAlmostEqual(hk["nav"][4], 1.53, places=5)
        self.assertIn("留空，不造假收益", hk["status_note"])

        # 新增一天模拟盘净值应自动变更缓存指纹
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("INSERT INTO port_paper_nav VALUES ('PORT:demo', '2026-12-15', 1.01)")
            conn.commit()
        self.assertNotEqual(sig_before, multi_year.backtest_cache_sig())


class MonthlyTargetsOverlayTests(TestCase):
    def test_live_targets_overlay_preserves_sealed_and_filters_invalid_rows(self):
        # 仅在临时文件测试，不触碰生产 live_monthly_targets.parquet
        sealed_df = fund_portfolios.table(fund_portfolios.TARGETS)
        sealed_max = sealed_df.index.get_level_values("date").max()
        sample_row = sealed_df.loc[("fund_bg_pub12_iv20", 1000000, sealed_max)].to_dict()

        live_rows = [
            # 合法新月份行（2027-01-04, last=2026-12-30）
            {**sample_row, "scheme": "fund_bg_pub12_iv20", "capital": 1000000,
             "date": pd.Timestamp("2027-01-04"), "last": pd.Timestamp("2026-12-30"),
             "us_day": pd.Timestamp("2026-12-29"), "shift": 0.0123},
            # 非法：试图覆盖封存旧日期（必须被过滤）
            {**sample_row, "scheme": "fund_bg_pub12_iv20", "capital": 1000000,
             "date": sealed_max, "last": pd.Timestamp("2026-11-27"), "equity": 0.01},
            # 非法：last >= date 未来泄露（必须被过滤）
            {**sample_row, "scheme": "fund_bg_pub12_base", "capital": 1000000,
             "date": pd.Timestamp("2027-01-04"), "last": pd.Timestamp("2027-01-04")},
        ]
        with TemporaryDirectory() as tmpdir:
            tmp_live_name = f"_test_live_targets_{Path(tmpdir).name}.parquet"
            tmp_live_path = fund_portfolios.TARGETS.with_name(tmp_live_name)
            try:
                pd.DataFrame(live_rows).to_parquet(tmp_live_path, index=False)
                with patch.object(fund_portfolios, "LIVE_TARGETS_NAME", tmp_live_name), \
                        patch.object(fund_portfolios, "_READ_CACHE", {}):
                    loaded = fund_portfolios.table(fund_portfolios.TARGETS)
                    # 合法新月份已叠加
                    self.assertIn(("fund_bg_pub12_iv20", 1000000, pd.Timestamp("2027-01-04")), loaded.index)
                    plan_new = fund_portfolios.target("fund_bg_pub12_iv20", "2027-01-05", 1000000)
                    self.assertEqual(plan_new["date"], "2027-01-04")
                    self.assertAlmostEqual(plan_new["gold_shift"], 0.0123, places=5)
                    # 封存旧日期未被篡改
                    self.assertAlmostEqual(
                        float(loaded.loc[("fund_bg_pub12_iv20", 1000000, sealed_max)]["equity"]),
                        float(sample_row["equity"]),
                        places=6,
                    )
                    # 未来泄露行已被拒绝
                    self.assertNotIn(("fund_bg_pub12_base", 1000000, pd.Timestamp("2027-01-04")), loaded.index)
            finally:
                tmp_live_path.unlink(missing_ok=True)


class OtcDcaEngineTests(TestCase):
    def test_all_schedule_types(self):
        # 2026-12-07(周一) .. 2026-12-18(周五) 连续两周全为正常交易日
        base = dict(start_date="2026-12-07", holiday_policy="next_trading_day")
        d_daily = otc_dca.generate_scheduled_dates({**base, "schedule_type": "daily"}, date(2026, 12, 11))
        self.assertEqual(len(d_daily), 5)

        d_w = otc_dca.generate_scheduled_dates({**base, "schedule_type": "weekly", "weekdays": [3]}, date(2026, 12, 18))
        self.assertEqual([x[0] for x in d_w], [date(2026, 12, 9), date(2026, 12, 16)])

        d_mwf = otc_dca.generate_scheduled_dates({**base, "schedule_type": "weekdays", "weekdays": [1, 3, 5]}, date(2026, 12, 11))
        self.assertEqual([x[0] for x in d_mwf], [date(2026, 12, 7), date(2026, 12, 9), date(2026, 12, 11)])

        d_bi = otc_dca.generate_scheduled_dates({**base, "schedule_type": "biweekly", "weekdays": [1]}, date(2026, 12, 22))
        self.assertEqual([x[0] for x in d_bi], [date(2026, 12, 7), date(2026, 12, 21)])

        # 每月 12 日（2026-12-12 为周六）顺延到 12-14，skip 策略则跳过
        d_m_shift = otc_dca.generate_scheduled_dates(
            {"start_date": "2026-12-01", "schedule_type": "monthly", "month_day": 12, "holiday_policy": "next_trading_day"},
            date(2026, 12, 15),
        )
        self.assertEqual(d_m_shift, [(date(2026, 12, 12), date(2026, 12, 14))])
        d_m_skip = otc_dca.generate_scheduled_dates(
            {"start_date": "2026-12-01", "schedule_type": "monthly", "month_day": 12, "holiday_policy": "skip"},
            date(2026, 12, 15),
        )
        self.assertEqual(d_m_skip, [])

        d_iv = otc_dca.generate_scheduled_dates({**base, "schedule_type": "interval_days", "interval_days": 3}, date(2026, 12, 15))
        self.assertEqual([x[0] for x in d_iv], [date(2026, 12, 7), date(2026, 12, 10), date(2026, 12, 15)])

    def test_real_nav_settlement_and_idempotency_and_waiting_nav(self):
        with TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            db_path = folder / "biz.sqlite"
            nav_path = folder / "nav_history.parquet"
            seed = load_seed(SEED_ROOT / "A股交易规则种子.csv")

            from invest.modules.imports import staging
            with patch.object(staging, "ACCOUNTS_DB", db_path), closing(staging._connect()) as conn:
                init_schema(conn)
                acct = Account("测试支付宝", "REAL", "CNY", opening_cash=Decimal("5000"), opening_as_of=date(2026, 12, 1))
                st = AccountState(acct, lots=[Lot("L0", "SEC_OTC_TEST", "OPENING", None, date(2026, 12, 1), Decimal("1000"), Decimal("1000"), "CONFIRMED")])
                save_state(conn, st)

            # 创建每周一+周三定投计划（金额 1000 元，C类 0% 费率，snapshot 不动现金）
            plan = otc_dca.upsert_plan(
                account_id="测试支付宝",
                security_id="SEC_OTC_TEST",
                code="016532",
                name="测试纳指联接C",
                instrument_type="OTC_FUND",
                amount=1000,
                fee_rate=0,
                mode="snapshot",
                schedule_type="weekdays",
                weekdays=[1, 3],
                start_date="2026-12-07",
                db_path=db_path,
            )

            # 仅落盘 12-07 净值 2.00，12-09 尚未公布（模拟 QDII T+2）
            pd.DataFrame([{"code": "016532", "nav_date": pd.Timestamp("2026-12-07"), "unit_nav": 2.0}]).to_parquet(nav_path, index=False)

            fake_sec = {"security_id": "SEC_OTC_TEST", "code": "016532", "name": "测试纳指联接C", "instrument_type": "OTC_FUND", "exchange": "OTC"}
            with patch("invest.modules.imports.staging._snapshot_security", return_value=fake_sec), \
                    patch("invest.modules.data.get_security", return_value=fake_sec):
                r1 = otc_dca.run_due_dca_plans(as_of=date(2026, 12, 9), db_path=db_path, otc_nav_path=nav_path)
                self.assertEqual(r1["applied"], 1)
                self.assertEqual(r1["waiting_nav"], 1)
                self.assertEqual(r1["failed"], 0)
                with closing(sqlite3.connect(db_path)) as conn:
                    qty1 = total_qty(load_state(conn, "测试支付宝", seed), "SEC_OTC_TEST")
                # 1000 + 1000/2.0 = 1500.00 份
                self.assertEqual(qty1, Decimal("1500.00"))

                # 重复执行幂等：12-07 跳过，12-09 仍等待净值
                r2 = otc_dca.run_due_dca_plans(as_of=date(2026, 12, 9), db_path=db_path, otc_nav_path=nav_path)
                self.assertEqual(r2["applied"], 0)
                self.assertEqual(r2["skipped"], 1)
                self.assertEqual(r2["waiting_nav"], 1)

                # 次日 12-09 官方净值 2.50 落盘后自动补记 400.00 份 -> 1900.00 份
                pd.DataFrame([
                    {"code": "016532", "nav_date": pd.Timestamp("2026-12-07"), "unit_nav": 2.0},
                    {"code": "016532", "nav_date": pd.Timestamp("2026-12-09"), "unit_nav": 2.5},
                ]).to_parquet(nav_path, index=False)
                r3 = otc_dca.run_due_dca_plans(as_of=date(2026, 12, 9), db_path=db_path, otc_nav_path=nav_path)
                self.assertEqual(r3["applied"], 1)
                self.assertEqual(r3["waiting_nav"], 0)
                with closing(sqlite3.connect(db_path)) as conn:
                    qty3 = total_qty(load_state(conn, "测试支付宝", seed), "SEC_OTC_TEST")
                self.assertEqual(qty3, Decimal("1900.00"))

            # 校验列表统计（含 ALL_REAL 全实盘口径、累计份额与均价）与启停/删除/恢复
            listed = otc_dca.list_plans("测试支付宝", db_path=db_path, as_of=date(2026, 12, 9))
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["applied_count"], 2)
            self.assertAlmostEqual(listed[0]["applied_amount"], 2000.0)
            self.assertAlmostEqual(listed[0]["applied_shares"], 900.0, places=4)
            self.assertAlmostEqual(listed[0]["avg_nav"], 2000.0 / 900.0, places=4)
            self.assertEqual(listed[0]["schedule_label"], "每周 周一、周三")
            listed_all = otc_dca.list_plans("ALL_REAL", db_path=db_path, as_of=date(2026, 12, 9))
            self.assertEqual(len(listed_all), 1)
            toggled = otc_dca.toggle_plan(plan["plan_id"], db_path=db_path)
            self.assertFalse(toggled["enabled"])
            otc_dca.delete_plan(plan["plan_id"], db_path=db_path)
            self.assertEqual(otc_dca.list_plans("测试支付宝", db_path=db_path), [])
            restored = otc_dca.restore_plan(plan["plan_id"], db_path=db_path)
            self.assertIsNone(restored["deleted_at"])
            self.assertEqual(len(otc_dca.list_plans("测试支付宝", db_path=db_path)), 1)

    def test_vision_import_defaults_to_gemini_helium(self):
        from invest.modules.research import llm

        cfg = llm._default()
        self.assertEqual(cfg["tasks"]["vision_import"], {"provider": "antigravity", "model": "gemini-helium"})
        agy = next(p for p in cfg["providers"] if p["id"] == "antigravity")
        self.assertIn("gemini-helium", agy["models"])
        self.assertIn("gemini-helium", agy["model_opts"])


class AutoHealEscalationTests(TestCase):
    def test_record_failure_and_auto_resolve_lifecycle(self):
        from invest.modules.jobs import auto_heal

        with TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            lp = folder / "auto_heal_latest.json"
            qp = folder / "auto_heal_queue.jsonl"
            tp = folder / "掌门待修工单.md"

            inc = auto_heal.record_failure(
                "daily_research",
                date(2026, 12, 15),
                [{"step": "index_bars", "name": "指数增量", "error": "timeout", "retries": 2}],
                folder / "research_2026-12-15.json",
                latest_path=lp, queue_path=qp, ticket_path=tp,
            )
            self.assertEqual(inc["status"], "OPEN")
            self.assertEqual(len(auto_heal.open_incidents(latest_path=lp)), 1)
            alerts = auto_heal.health_alert_lines(latest_path=lp)
            self.assertEqual(len(alerts), 1)
            self.assertIn("已上报掌门", alerts[0])
            self.assertIn("指数增量", tp.read_text(encoding="utf-8"))

            resolved = auto_heal.resolve_source(
                "daily_research", date(2026, 12, 16),
                latest_path=lp, queue_path=qp, ticket_path=tp,
            )
            self.assertTrue(resolved)
            self.assertEqual(auto_heal.open_incidents(latest_path=lp), [])
            self.assertEqual(auto_heal.health_alert_lines(latest_path=lp), [])
            self.assertIn("无未闭环工单", tp.read_text(encoding="utf-8"))


class PaperLiveIntradayValuationTests(TestCase):
    def test_list_and_detail_apply_live_intraday_quotes_without_mutating_db(self):
        from datetime import datetime, timedelta, timezone
        from invest.modules.simulation import portfolio_paper as pp

        bj = timezone(timedelta(hours=8))
        with TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "paper_live.sqlite"
            with closing(sqlite3.connect(db_path)) as conn:
                pp.init_schema(conn)
                conn.execute(
                    """INSERT INTO port_paper_account
                       (account_id, name, category, strategy_kind, strategy_ref, opening_cash, cash,
                        receivable_cash, rebalance_days, status, start_day, current_day, created_at)
                       VALUES ('PORT:live_test','实时测试盘','测试','allocation','core_balanced',
                               100000.0, 20000.0, 0.0, 20, 'RUNNING', '2026-12-16', '2026-12-17', '2026-12-16')"""
                )
                conn.execute(
                    """INSERT INTO port_paper_position
                       (account_id, code, name, instrument_type, qty, avg_cost, last_price, market_value, updated_day)
                       VALUES ('PORT:live_test','600000','测试银行','STOCK', 8000, 10.0, 10.0, 80000.0, '2026-12-17')"""
                )
                conn.execute(
                    """INSERT INTO port_paper_nav
                       (account_id, trading_date, nav, cash, market_value, unit_nav, receivable_cash)
                       VALUES ('PORT:live_test','2026-12-17', 100000.0, 20000.0, 80000.0, 1.0, 0.0)"""
                )
                conn.commit()

            fake_bars = {
                "600000": {
                    "code": "600000", "name": "测试银行", "instrument_type": "STOCK",
                    "open": 10.1, "close": 10.5, "prev_close": 10.0, "volume": 100000.0,
                    "ts": "20261218103512",
                }
            }
            intraday_now = datetime(2026, 12, 18, 10, 35, 15, tzinfo=bj)
            with patch.object(pp, "_live_intraday_quotes", return_value=fake_bars):
                listed = pp.list_portfolios(db_path=db_path, live_quotes=True, now_bj=intraday_now)
                self.assertEqual(len(listed), 1)
                row = listed[0]
                self.assertTrue(row["is_live_quote"])
                self.assertEqual(row["live_quote_time"], "10:35:12")
                self.assertEqual(row["valuation_day"], "2026-12-18")
                self.assertEqual(row["previous_day"], "2026-12-17")
                self.assertAlmostEqual(row["daily_pnl"], 4000.0)
                self.assertAlmostEqual(row["daily_return"], 0.04)
                self.assertAlmostEqual(row["ending_nav"], 104000.0)

                detail = pp.portfolio_detail("PORT:live_test", db_path=db_path, live_quotes=True, now_bj=intraday_now)
                self.assertTrue(detail["is_live_quote"])
                self.assertAlmostEqual(detail["daily_pnl"], 4000.0)
                self.assertAlmostEqual(detail["holdings"][0]["last_price"], 10.5)
                self.assertAlmostEqual(detail["holdings"][0]["day_pnl"], 4000.0)

            # 确认绝未写入数据库，且关闭实时或已收盘日结时仍返回原始收盘净值
            with closing(sqlite3.connect(db_path)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM port_paper_nav").fetchone()[0], 1)
            offline = pp.list_portfolios(db_path=db_path, live_quotes=False, now_bj=intraday_now)[0]
            self.assertFalse(offline["is_live_quote"])
            self.assertEqual(offline["valuation_day"], "2026-12-17")
            self.assertAlmostEqual(offline["ending_nav"], 100000.0)
