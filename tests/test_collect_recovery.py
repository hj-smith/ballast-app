import unittest
from datetime import date
from unittest.mock import Mock, patch

import pandas as pd
from akshare.exceptions import DataParsingError

from invest.modules.data.collect import jobs, runner


class CollectRecoveryTest(unittest.TestCase):
    day = date(2026, 12, 11)

    def test_retry_same_batch_and_skip_earlier_date(self):
        ctx = runner.Context(self.day, runner.CollectConfig(minute_periods=(1,)), None)
        ctx.stat = dict(job="minute", detail={}, items=[], ok=0, attempted=0, failed=0)
        securities = pd.DataFrame([dict(exchange="SZSE", code="001317", security_id="example")])
        client = Mock()
        client.get_security_bars.return_value = [{"datetime": "2026-12-10 15:00"}]
        with patch.object(jobs.tdx, "open_client", side_effect=[TimeoutError("timed out"), client]), \
                patch.object(jobs, "write_sdk_frame") as write:
            jobs._minute_batches(ctx, securities, exact_date=True)
        self.assertEqual(ctx.detail["connection_retries"][0]["start"], 0)
        self.assertTrue(ctx.stat["items"][0]["result"]["empty"])
        self.assertEqual(write.call_count, 1)
        self.assertEqual(write.call_args.args[1], "minute_1m_response")
        client.disconnect.assert_called_once()

    def test_pcf_retry_checks_date(self):
        frame = pd.DataFrame({"交易日期": [date(2026, 12, 10)]})
        with patch.object(jobs.ak, "fund_etf_pcf", side_effect=[
            DataParsingError("申购赎回清单应为 XML 文件"), frame
        ]), self.assertRaisesRegex(DataParsingError, "交易日期"):
            jobs._pcf("588080", self.day)

    def test_cash_only_missing_quantity_stays_null(self):
        content = b"""<PCFFile xmlns="http://ts.szse.cn/Fund">
        <SecurityID>159382</SecurityID><TradingDay>20261211</TradingDay>
        <TotalRecordNum>1</TotalRecordNum><Components><Component>
        <UnderlyingSecurityID>300053</UnderlyingSecurityID><SubstituteFlag>2</SubstituteFlag>
        <CreationCashSubstitute>0.0000</CreationCashSubstitute>
        <RedemptionCashSubstitute>0.0000</RedemptionCashSubstitute>
        </Component></Components></PCFFile>"""
        frame = jobs._szse_cash_pcf(content, "159382", self.day)
        self.assertTrue(pd.isna(frame.loc[0, "证券数量"]))
        self.assertEqual(frame.loc[0, "申购替代金额"], 0)
        for invalid in (content.replace(b">2<", b">1<"),
                        content.replace(b"</Component>", b"<ComponentShare>-1</ComponentShare></Component>"),
                        content.replace(b"20261211", b"20261210")):
            with self.assertRaises(DataParsingError):
                jobs._szse_cash_pcf(invalid, "159382", self.day)

    def test_szse_pcf_uses_static_xml_and_retries_connection_error(self):
        import requests

        content = b"""<PCFFile xmlns="http://ts.szse.cn/Fund">
        <SecurityID>159382</SecurityID><TradingDay>20261211</TradingDay>
        <TotalRecordNum>1</TotalRecordNum><Components><Component>
        <UnderlyingSecurityID>300053</UnderlyingSecurityID><SubstituteFlag>2</SubstituteFlag>
        <CreationCashSubstitute>0.0000</CreationCashSubstitute>
        <RedemptionCashSubstitute>0.0000</RedemptionCashSubstitute>
        </Component></Components></PCFFile>"""
        resp = Mock(content=content)
        resp.raise_for_status.return_value = None
        with patch.object(
            jobs.http, "get", side_effect=[requests.exceptions.ConnectionError("reset"), resp]
        ) as mock_get, patch.object(jobs.time, "sleep") as mock_sleep, patch.object(
            jobs.ak, "fund_etf_pcf", side_effect=AssertionError("should not hit dynamic ShowReport API")
        ):
            frame = jobs._pcf("159382", self.day)
        self.assertEqual(mock_get.call_count, 2)
        self.assertIn("pcf_159382_20261211.xml", mock_get.call_args.args[0])
        mock_sleep.assert_called_once_with(2)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "交易日期"], self.day)
