import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from invest.modules.data import live_risk_radars as radar, refresh_risk_radars as refresh


class RiskRadarsTest(unittest.TestCase):
    def test_week_not_used_before_available_date(self):
        raw = (b"Date,Stock Code,Stock Name,Aggregated Reportable Short Positions (Shares),"
               b"Aggregated Reportable Short Positions (HK$)\n04/12/2026,1,Sample,1000,2000000000\n")
        added = refresh.sfc_week(raw, pd.Timestamp("2026-12-04"), date(2026, 12, 12), "Fri, 11 Dec 2026 03:41:04 GMT")
        self.assertEqual(added.available_date.iloc[0], pd.Timestamp("2026-12-14"))
        previous = added.assign(snapshot_date=pd.Timestamp("2026-11-27"),
                                available_date=pd.Timestamp("2026-12-07"), short_hkd=1)
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "sfc.parquet"
            pd.concat([previous, added]).to_parquet(archive, index=False)
            picks = Path(folder) / "picks.json"
            picks.write_text(json.dumps({"as_of": "2026-12-01", "top15": [{"code": "00001"}]}), encoding="utf8")
            with patch.object(radar, "HK_LIVE_JSON", picks), patch.object(radar, "SFC_PARQUET", archive), \
                    patch.object(radar, "radar_clock") as clock, patch.object(radar, "latest_close", return_value=None):
                clock.return_value = (date(2026, 12, 12), False)
                signature = radar.radar_signature(tuple)
                before = radar.build_hk_sfc_crowding_radar()
                self.assertEqual(before["snapshot_date"], "2026-11-27")
                self.assertEqual(before["archived_date"], "2026-12-04")
                self.assertFalse(before["candidate_alerts"])
                clock.return_value = (date(2026, 12, 14), False)
                self.assertNotEqual(signature, radar.radar_signature(tuple))
                after = radar.build_hk_sfc_crowding_radar()
                self.assertEqual(after["candidate_alerts"][0]["hk_code"], "00001")
                clock.return_value = (date(2026, 12, 21), False)
                self.assertTrue(radar.build_hk_sfc_crowding_radar()["stale"])
                self.assertFalse(radar.build_hk_sfc_crowding_radar()["candidate_alerts"])

    def test_qvix_per_symbol_and_no_future_quotes(self):
        dates = pd.bdate_range(end="2026-12-14", periods=65)
        quotes = pd.DataFrame({"trading_date": dates, "underlying_code": "510050", "hv20": .1,
                               "real_qvix_iv": [.1] * 61 + [.3, .4, .5, .8], "adj_close": 1.})
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "vrp.parquet"
            pd.concat([quotes, quotes.iloc[:-2].assign(underlying_code="510300")]).to_parquet(archive, index=False)
            with patch.object(radar, "VRP_PARQUET", archive), patch.object(radar, "latest_close", return_value=date(2026, 12, 11)):
                result = radar.build_etf_option_vrp_radar()
                self.assertEqual(result["stale_count"], 1)
                self.assertEqual(result["rows"][0]["qvix_pct"], 50)
                self.assertTrue(result["rows"][0]["active"])
                self.assertFalse(result["rows"][1]["active"])

    def test_only_valid_new_quotes_once(self):
        history = pd.DataFrame({"underlying_code": list(refresh.ETF_COLUMNS), "qvix_name": ["50", "300", "500"],
                                "trading_date": date(2026, 11, 18), "iv_decimal": .19})
        line = ["2026/11/19"] + [""] * 70
        line[1:5] = ["20", "21", "18", "19"]
        line[9:13] = ["20", "18", "21", "19"]
        raw = (",".join(map(str, range(1, 72))) + "\n" + ",".join(line)).encode()
        through = date(2026, 12, 11)
        addition = refresh.qvix_increment(raw, history, through)
        self.assertEqual(addition.underlying_code.tolist(), ["510050"])
        self.assertEqual(addition.iv_decimal.iloc[0], .19)
        self.assertTrue(refresh.qvix_increment(raw, pd.concat([history, addition]), through).empty)

    def test_sse_iv_increment_30d_variance_interpolation(self):
        history = pd.DataFrame({
            "trading_date": [date(2026, 11, 18)] * 3,
            "underlying_code": ["510050", "510300", "510500"],
            "qvix_name": ["50etf_qvix", "300etf_qvix", "500etf_qvix"],
            "open": [15.0, 20.0, 35.0],
            "high": [15.0, 20.0, 35.0],
            "low": [15.0, 20.0, 35.0],
            "close": [15.0, 20.0, 35.0],
            "iv_decimal": [0.15, 0.20, 0.35],
            "source": ["1.optbbs.com"] * 3,
        })
        sample_sse = pd.DataFrame([
            # 2026-12-11: 2612 expires 2026-12-23 (12d), 2701 expires 2027-01-27 (47d)
            {"CONTRACT_ID": "510050C2612M03000", "DELTA_VALUE": "0.50", "IMPLC_VOLATLTY": "0.16"},
            {"CONTRACT_ID": "510050P2612M03000", "DELTA_VALUE": "-0.50", "IMPLC_VOLATLTY": "0.18"},
            {"CONTRACT_ID": "510050C2701M03000", "DELTA_VALUE": "0.52", "IMPLC_VOLATLTY": "0.20"},
            {"CONTRACT_ID": "510050P2701M03000", "DELTA_VALUE": "-0.48", "IMPLC_VOLATLTY": "0.22"},
        ])
        with patch.object(refresh, "trading_days_between", return_value=[date(2026, 12, 11)]):
            added = refresh.sse_iv_increment(history, date(2026, 12, 11), fetcher=lambda _d: sample_sse)
        self.assertEqual(added["underlying_code"].tolist(), ["510050"])
        self.assertEqual(added["source"].iloc[0], refresh.SSE_SOURCE_TAG)
        self.assertGreater(added["iv_decimal"].iloc[0], 0.17)
        self.assertLess(added["iv_decimal"].iloc[0], 0.21)

    def test_working_capital_forensic_radar_strict_pit_and_industry_alert(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fin_dir = root / "std" / "financials" / "year=2026"
            sec_dir = root / "std" / "securities"
            sw_dir = root / "invest" / "modules" / "screening"
            fin_dir.mkdir(parents=True)
            sec_dir.mkdir(parents=True)
            sw_dir.mkdir(parents=True)

            pd.DataFrame([
                {"security_id": "S1", "code": "000001", "name": "洁净股"},
                {"security_id": "S2", "code": "000002", "name": "常态股"},
                {"security_id": "S3", "code": "000003", "name": "应收膨胀股"},
            ]).to_parquet(sec_dir / "securities.parquet", index=False)
            pd.DataFrame([
                {"证券代码": "000001", "证券名称": "洁净股", "industry": "制造"},
                {"证券代码": "000002", "证券名称": "常态股", "industry": "制造"},
                {"证券代码": "000003", "证券名称": "应收膨胀股", "industry": "制造"},
            ]).to_csv(sw_dir / "sw_industry_map.csv", index=False)

            rows = []
            for sid, ar, inv in (("S1", 1e7, 1e7), ("S2", 5e7, 2e7), ("S3", 3e8, 2e7)):
                for item, val in (("revenue", 1e8), ("accounts_receivable", ar), ("inventory", inv)):
                    rows.append({
                        "security_id": sid, "report_date": "2026-03-31",
                        "std_item": item, "notice_date": "2026-04-28", "value": val,
                    })
            # Future notice_date record for S1 must be strictly ignored when today is 2026-05-01
            rows.append({
                "security_id": "S1", "report_date": "2026-06-30",
                "std_item": "accounts_receivable", "notice_date": "2026-08-20", "value": 9e9,
            })
            pd.DataFrame(rows).to_parquet(fin_dir / "financials.parquet", index=False)

            with patch.object(radar.paths, "DATA_ROOT", root), \
                    patch.object(radar, "SW_INDUSTRY_CSV", sw_dir / "sw_industry_map.csv"), \
                    patch.object(radar, "radar_clock", return_value=(date(2026, 5, 1), True)):
                res = radar.build_working_capital_forensic_radar(
                    picks=[{"code": "000001", "name": "洁净股"}, {"code": "000003", "name": "应收膨胀股"}],
                    warn_pct=80.0,
                )
            self.assertTrue(res["available"])
            self.assertEqual(res["latest_notice_date"], "2026-04-28")
            self.assertEqual(res["alert_count"], 1)
            self.assertEqual(res["alerts"][0]["code"], "000003")

    def test_announcement_event_radar_1500_causal_cutoff_and_red_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ann_dir = root / "std" / "announcements"
            ann_dir.mkdir(parents=True)
            pd.DataFrame([
                {
                    "code": "000651", "name": "格力电器",
                    "title": "关于股份回购进展情况的公告", "category": "回购进展情况",
                    "published_at": "2026-12-09 17:38:00", "trading_date": "2026-12-10",
                },
                {
                    "code": "000001", "name": "测试股A",
                    "title": "关于收到中国证监会立案告知书的公告", "category": "监管",
                    "published_at": "2026-12-10 14:30:00", "trading_date": "2026-12-10",
                },
                {
                    "code": "000002", "name": "测试股B",
                    "title": "关于收到交易所年报问询函的公告", "category": "监管",
                    "published_at": "2026-12-10 16:10:00", "trading_date": "2026-12-11",
                },
            ]).to_parquet(ann_dir / "day=2026-12-10.parquet", index=False)

            picks = [{"code": "000651", "name": "格力电器"}, {"code": "000001", "name": "测试股A"}, {"code": "000002", "name": "测试股B"}]
            with patch.object(radar.paths, "DATA_ROOT", root), \
                    patch.object(radar, "radar_clock", return_value=(date(2026, 12, 10), True)):
                res = radar.build_announcement_event_radar(picks=picks)
            self.assertTrue(res["available"])
            # 000001 (14:30) active on 12-10; 000002 (16:10 >= 15:00) strictly deferred to 12-11!
            self.assertEqual(res["red_alert_count"], 1)
            self.assertEqual(res["red_alerts"][0]["code"], "000001")
            self.assertEqual(res["positive_count"], 1)
            self.assertEqual(res["positive_events"][0]["code"], "000651")
