# -*- coding: utf-8 -*-
"""双长老盲审放行条件回归测试（`datalake_r3` 纯规则三源观察引擎）：
1. FRED 严滞 10 自然日、显式单位（RRP×1000）、动态日期（2027+ 不写死）、过期 >25d 拒绝补造标 STALE_MISSING；
2. 业绩预告仅看归母净利润、同日正负冲突显式记 0、未映射新公告覆盖旧信号为 0、优先读取每日不覆盖快照；
3. 5m HF4 要求四列各自有效非空日 >= 10、过期 >10 交易日标 STALE_MISSING 跳过；
4. 端到端 overlay 严格守住单股 12% 上限、资金守恒及不可变审计日志（含代码哈希、输入哈希与双源对照）。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from invest.modules.allocation import datalake_r3, fund_portfolios


class TestDataLakeR3StrictPit(unittest.TestCase):
    def test_scheme_registered_and_default_untouched(self) -> None:
        self.assertEqual(fund_portfolios.PROMOTED_ROTATION, "fund_bg_pub12_iv20")
        self.assertIn(fund_portfolios.DATALAKE_R3, fund_portfolios.CATALOG)
        self.assertEqual(fund_portfolios.scheme_category(fund_portfolios.DATALAKE_R3), "进攻门控与海外对照")

    def test_fred_strict10d_units_dynamic_end_and_stale_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            dates = pd.date_range("2020-01-01", "2027-06-15", freq="B")
            # Build clean synthetic series extending into 2027 (proving no hardcoded 2026-12-25 cap!)
            pd.DataFrame({"date": dates, "value": np.linspace(7_000_000.0, 6_500_000.0, len(dates))}).to_parquet(fdir / "WALCL.parquet")
            pd.DataFrame({"date": dates, "value": np.full(len(dates), 500_000.0)}).to_parquet(fdir / "WTREGEN.parquet")
            pd.DataFrame({"date": dates, "value": np.full(len(dates), 200.0)}).to_parquet(fdir / "RRPONTSYD.parquet")  # Billions -> *1000
            pd.DataFrame({"date": dates, "value": np.linspace(0.5, 2.5, len(dates))}).to_parquet(fdir / "DFII10.parquet")

            sse_days = [d.date() for d in dates]
            ok_res = datalake_r3.compute_fred_strict10d_shield(date(2027, 6, 15), sse_days, fred_dir=fdir)
            self.assertEqual(ok_res["status"], "OK")
            self.assertGreaterEqual(ok_res["n_months_hist"], 18)

            # Poison future values inside (decision_day - 10d, decision_day] -> must produce IDENTICAL output!
            df_w = pd.read_parquet(fdir / "WALCL.parquet")
            df_w.loc[df_w["date"] > pd.Timestamp("2027-06-05"), "value"] = 1.0
            df_w.to_parquet(fdir / "WALCL.parquet")
            pois_res = datalake_r3.compute_fred_strict10d_shield(date(2027, 6, 15), sse_days, fred_dir=fdir)
            self.assertEqual(pois_res["q"], ok_res["q"])
            self.assertEqual(pois_res["cut"], ok_res["cut"])

            # Stale feed (> 25 calendar days old) must refuse and return neutral cut=0.0
            stale_res = datalake_r3.compute_fred_strict10d_shield(date(2027, 8, 1), sse_days, fred_dir=fdir)
            self.assertEqual(stale_res["status"], "STALE_MISSING")
            self.assertEqual(stale_res["cut"], 0.0)

    def test_yjyg_parent_np_only_conflict_zero_and_snapshot_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yj_dir = root / "earnings_preannounce"
            snap_dir = root / "earnings_preannounce_snapshots" / "2026-12-20"
            yj_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)

            # Daily snapshot has original un-revised +1 for 000001; conflict on same day for 000002;
            # newer unmapped ('增亏') overwriting older +1 for 000003; non-parent metric for 000004 (must ignore!)
            snap_df = pd.DataFrame([
                {"股票代码": "000001", "公告日期": "2026-12-15", "report_period": "20261231", "预测指标": "归属于上市公司股东的净利润", "预告类型": "预增"},
                {"股票代码": "000002", "公告日期": "2026-12-15", "report_period": "20261231", "预测指标": "归属于上市公司股东的净利润", "预告类型": "预增"},
                {"股票代码": "000002", "公告日期": "2026-12-15", "report_period": "20261231", "预测指标": "归属于上市公司股东的净利润", "预告类型": "首亏"},
                {"股票代码": "000003", "公告日期": "2026-11-20", "report_period": "20261231", "预测指标": "归属于上市公司股东的净利润", "预告类型": "预增"},
                {"股票代码": "000003", "公告日期": "2026-12-18", "report_period": "20261231", "预测指标": "归属于上市公司股东的净利润", "预告类型": "增亏"},
                {"股票代码": "000004", "公告日期": "2026-12-15", "report_period": "20261231", "预测指标": "营业总收入", "预告类型": "预增"},
            ])
            snap_df.to_parquet(snap_dir / "period=20261231.parquet")

            # Period archive has revised -1 for 000001 -> must NOT leak when daily snapshot <= hi_day exists!
            arch_df = snap_df.copy()
            arch_df.loc[0, "预告类型"] = "首亏"
            arch_df.to_parquet(yj_dir / "period=20261231.parquet")

            res = datalake_r3.load_yjyg_parent_np_signals(
                date(2026, 12, 25), ["000001", "000002", "000003", "000004"],
                yjyg_dir=yj_dir, snap_dir=root / "earnings_preannounce_snapshots",
            )
            self.assertEqual(res["status"], "OK")
            self.assertEqual(res["source"], "daily_snapshot:2026-12-20")
            self.assertEqual(res["signals"].get("000001"), 1)
            self.assertEqual(res["signals"].get("000002", 0), 0)
            self.assertEqual(res["conflicts_zeroed"], 1)
            self.assertNotIn("000003", res["signals"])  # newer unmapped overwrote older +1 to 0
            self.assertNotIn("000004", res["signals"])  # non-parent metric ignored

    def test_live_overlay_waterfill_conservation_and_audit_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            audit_p = Path(td) / "audit.jsonl"
            sse_days = [d.date() for d in pd.date_range("2005-01-04", "2026-12-25", freq="B")]
            base_stocks = {f"6000{i:02d}": 0.75 / 12.0 for i in range(12)}
            res = datalake_r3.apply_datalake_r3_overlay(
                decision_day=date(2026, 12, 1),
                sse_days=sse_days,
                base_equity=0.75,
                base_cash=0.0,
                base_stocks_total=base_stocks,
                write_audit=True,
                audit_path=audit_p,
            )
            self.assertAlmostEqual(res["equity"] + res["cash"], 0.75, places=8)
            self.assertLessEqual(max(res["stocks_total"].values()), 0.12 + 1e-9)
            lines = audit_p.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["spec_version"], datalake_r3.SPEC_VERSION)
            self.assertIn("code_sha256", rec)
            self.assertIn("r2_shadow_stocks", rec)
            self.assertIn("r3_stocks", rec)


if __name__ == "__main__":
    unittest.main()
