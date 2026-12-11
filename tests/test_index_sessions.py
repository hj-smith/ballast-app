from datetime import date
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from invest.modules.data import index_bars


class IndexSessionTest(TestCase):
    def setUp(self):
        self.open_day = date(2025, 1, 2)
        self.table = pd.DataFrame({
            "trading_date": [date(2024, 9, 1), date(2025, 1, 1), self.open_day],
            "code": ["000300"] * 3,
            "close": [3265.01, 3820.4, 3820.4],
        })
        self.enterContext(patch.object(index_bars, "trading_days_between", return_value=[self.open_day]))

    def test_legacy_rows_are_filtered_before_valuation(self):
        with patch.object(index_bars, "_load", return_value=self.table):
            rows = index_bars.load_index_daily("000300", date(2024, 9, 1), self.open_day)
        self.assertEqual(rows.trading_date.tolist(), [self.open_day])
        self.assertEqual(len(self.table), 3)

    def test_source_duplicates_never_receive_session_timestamps(self):
        with patch.object(index_bars, "_save") as save, patch.object(index_bars, "session_close_utc") as close:
            close.return_value = pd.Timestamp("2025-01-02 07:00:00+00:00")
            self.assertEqual(index_bars._store(self.table, "000300", "csindex", "source"), 1)
        close.assert_called_once_with("SSE", self.open_day)
        self.assertEqual(save.call_args.args[1].trading_date.tolist(), [self.open_day])

    def test_closed_dates_do_not_count_as_a_refresh(self):
        with patch.object(index_bars, "_save") as save:
            self.assertEqual(index_bars._store(self.table.iloc[:2], "000300", "csindex", "source"), 0)
        save.assert_not_called()

    def test_official_end_boundary_does_not_import_the_following_day(self):
        with patch.object(index_bars, "_get") as fetch, patch.object(index_bars, "_store") as store:
            response = Mock()
            fetch.return_value = (response, "source")
            response.json.return_value = {"data": [
                {"tradeDate": "20111230", "close": 2345.74},
                {"tradeDate": "20111231", "close": 2300.00},
            ]}
            last = date(2011, 12, 30)
            index_bars._fetch_official("000300", last, last, 1)
        self.assertEqual(fetch.call_args.args[3]["endDate"], "20111231")
        self.assertEqual(store.call_args.args[0].trading_date.tolist(), [last])
