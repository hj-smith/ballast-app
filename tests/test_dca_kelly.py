import unittest
from unittest.mock import patch

import pandas as pd

from invest.modules.research import dca_kelly


class CommodityTrendTest(unittest.TestCase):
    def test_calendar_starts_before_futures_history(self):
        dates = pd.to_datetime(["2006-03-01", "2010-01-04", "2010-01-05"])
        quotes = pd.DataFrame({
            "symbol": ["RB0", "RB0"],
            "trading_date": dates[1:],
            "close": [100.0, 101.0],
        })
        yields = pd.Series([0.01, 0.0252, 0.05], index=dates)
        with patch.object(pd, "read_parquet", return_value=quotes):
            nav = dca_kelly._build_commodity_trend_nav(dates, yields)
        self.assertTrue(pd.isna(nav.iloc[0]))
        self.assertEqual(nav.iloc[1], 1.0)
        self.assertAlmostEqual(nav.iloc[2], 1.0001)
