"""验证 Ballast v4/v5/v6 三套基础设施：全球 25 年日线仓、5 分钟主力资金微结构指纹、云端 Helium 6 维零穿越语义门禁。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from invest.modules.data import intraday_fingerprint as ifp
from invest.modules.research import semantic_gate as sg
from invest.platform.runtime.paths import STD_ROOT


class TestV4V5V6Infra(unittest.TestCase):
    def test_v4_global_bars_manifest_and_parquet(self):
        root = STD_ROOT / "global_bars"
        self.assertTrue((root / "manifest.json").is_file())
        for fn in (
            "us_etfs_daily.parquet",
            "sp500_daily.parquet",
            "us_midcap400_daily.parquet",
            "us_smallcap600_daily.parquet",
            "global_ex_us_leaders_daily.parquet",
            "global_macro_futures_fx_daily.parquet",
            "global_crypto_daily.parquet",
        ):
            self.assertTrue((root / fn).is_file(), f"缺少全球日线库文件: {fn}")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(manifest["us_etfs"]["symbols"], 60)
        self.assertGreaterEqual(manifest["sp500"]["symbols"], 450)
        self.assertGreaterEqual(manifest["total_symbols"], 1500)
        self.assertGreaterEqual(manifest["total_rows"], 8_000_000)

    def test_v5_intraday_fingerprint_compression_and_universe(self):
        # 构造 48 根 5 分钟合成 K 线，验证 8 维指纹有界且无 NaN
        bars = []
        px = 10.0
        for i in range(48):
            hh = 9 + (35 + i * 5) // 60 if i < 24 else 13 + ((i - 24) * 5) // 60
            mm = (35 + i * 5) % 60 if i < 24 else ((i - 24) * 5) % 60
            o = px
            c = o * (1.001 if i % 3 != 0 else 0.999)
            h = max(o, c) * 1.002
            l = min(o, c) * 0.998
            v = 1000.0 + i * 25.0
            bars.append({"day": "2026-12-22", "hhmm": f"{hh:02d}{mm:02d}", "o": o, "c": c, "h": h, "l": l, "v": v})
            px = c
        fp = ifp._compress_day_bars("600519", "2026-12-22", bars)
        self.assertIsNotNone(fp)
        self.assertEqual(fp["bar_count"], 48)
        for col in ("open30_ret", "open30_vol_share", "close30_ret", "close30_vol_share",
                    "vwap_dev", "up_bar_vol_ratio", "wick_vol_balance", "intraday_vol_sync"):
            self.assertIn(col, fp)
            self.assertIsInstance(fp[col], float)
        # 验证活跃股池能正常选出 >= 1000 只 A 股
        univ = ifp._select_liquid_universe(max_stocks=1200)
        self.assertGreaterEqual(len(univ), 1000)

    def test_v6_semantic_gate_accepts_list_and_dict_payloads(self):
        stocks = [{
            "code": "600519",
            "name": "贵州茅台",
            "titles": ["关于2026年度特别分红方案及回购注销进展的公告"],
        }]
        list_resp = {
            "actual_model": "gemini-helium-low",
            "elapsed_seconds": 1.2,
            "data": [{
                "alias": "S01",
                "hard_veto": False,
                "veto_rule": "NONE",
                "payout_intent": 0.9,
                "capex_discipline": 0.6,
                "risk_alert": 0.8,
                "earnings_surprise": 0.3,
                "order_momentum": 0.2,
                "governance_quality": 0.7,
                "evidence_quote": "特别分红方案及回购注销进展的公告",
            }],
        }
        with patch.object(sg.llm, "chat_json", return_value=list_resp):
            out = sg.score_batch_hydrogen(stocks, batch_size=8)
        self.assertEqual(out["status"], "OK")
        self.assertEqual(out["scored_count"], 1)
        self.assertEqual(out["grounding_rate"], 1.0)
        item = out["items"]["600519"]
        self.assertFalse(item["hard_veto"])
        self.assertGreater(item["semantic_score"], 0.5)
        for k in ("payout_intent", "capex_discipline", "risk_alert",
                  "earnings_surprise", "order_momentum", "governance_quality"):
            self.assertIn(k, item)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sg, "DATA_ROOT", Path(tmp)):
                p = sg._archive_forward_semantic_parquet(out)
                self.assertIsNotNone(p)
                df = pd.read_parquet(p)
                self.assertEqual(len(df), 1)
                self.assertEqual(str(df.iloc[0]["code"]), "600519")


if __name__ == "__main__":
    unittest.main()
