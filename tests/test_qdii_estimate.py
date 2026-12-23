"""场外 QDII 海外指数+汇率动态估算引擎单元测试。"""
from __future__ import annotations

import unittest
from datetime import date
from decimal import Decimal

from invest.modules.data.qdii_estimate import classify_qdii_proxy, estimate_qdii_nav


class QdiiEstimateTests(unittest.TestCase):
    def _sample_market(self) -> dict[str, dict[date, float]]:
        return {
            "us.NDX": {
                date(2026, 12, 18): 27000.0,
                date(2026, 12, 21): 27540.0,  # +2.00%
                date(2026, 12, 22): 27264.6,  # -1.00% vs 12-21
            },
            "us.INX": {
                date(2026, 12, 18): 7000.0,
                date(2026, 12, 21): 7070.0,   # +1.00%
                date(2026, 12, 22): 7070.0,   #  0.00% vs 12-21
            },
            "whUSDCNY": {
                date(2026, 12, 18): 7.0000,
                date(2026, 12, 21): 7.0000,
                date(2026, 12, 22): 7.0700,   # +1.00% vs 12-21
            },
            "jpN225": {
                date(2026, 12, 21): 40000.0,
                date(2026, 12, 22): 40400.0,  # +1.00%
            },
            "whCNYJPY": {
                date(2026, 12, 21): 20.0,
                date(2026, 12, 22): 19.8,     # 日元升值（1人民币兑日元减少），人民币净值应上升 20/19.8
            },
        }

    def test_single_day_lag_index_times_fx(self) -> None:
        # 017091: 100% NDX (-1%) * USDCNY (+1%) => 0.99 * 1.01 = 0.9999
        est = estimate_qdii_nav(
            "017091",
            "景顺长城纳斯达克科技ETF联接(QDII)A人民币",
            Decimal("2.0000"),
            date(2026, 12, 21),
            market_data=self._sample_market(),
        )
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est.est_date, date(2026, 12, 22))
        self.assertEqual(est.prev_date, date(2026, 12, 21))
        self.assertEqual(est.prev_nav, Decimal("2.0000"))
        self.assertEqual(est.est_nav, Decimal("1.9998"))
        self.assertEqual(est.lag_days, 1)
        self.assertIn("估 12-22", est.short_tag)

    def test_multi_day_lag_separates_cumulative_and_1d_prev(self) -> None:
        # 官方净值停在 12-18，美股已收 12-21 (+2%) 与 12-22 (-1% & FX +1%)
        est = estimate_qdii_nav(
            "017091",
            "景顺长城纳斯达克科技ETF联接(QDII)A人民币",
            Decimal("2.0000"),
            date(2026, 12, 18),
            market_data=self._sample_market(),
        )
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est.lag_days, 2)
        self.assertEqual(est.prev_date, date(2026, 12, 21))
        # 12-21 推算净值 = 2.0000 * 1.02 * 1.00 = 2.0400
        self.assertEqual(est.prev_nav, Decimal("2.0400"))
        # 12-22 推算净值 = 2.0000 * (27264.6/27000) * (7.07/7.00) = 2.0400 * 0.99 * 1.01 = 2.039796 -> 2.0398
        self.assertEqual(est.est_nav, Decimal("2.0398"))
        # 单日涨跌应接近 -0.01%，而不是把 2 天累计 +1.99% 误算成单日涨跌
        self.assertAlmostEqual(float(est.est_nav / est.prev_nav - 1), -0.0001, places=4)
        self.assertIn("含2日累计", est.basis_text)

    def test_official_caught_up_disables_estimate(self) -> None:
        # 官方净值日已追平 12-22，必须自动切回官方真值（返回 None）
        est = estimate_qdii_nav(
            "006373",
            "国富全球科技互联混合(QDII)人民币A",
            Decimal("5.7739"),
            date(2026, 12, 22),
            market_data=self._sample_market(),
        )
        self.assertIsNone(est)

    def test_domestic_and_bond_funds_not_estimated(self) -> None:
        self.assertIsNone(classify_qdii_proxy("011468", "国富竞争优势三年持有期混合A"))
        self.assertIsNone(classify_qdii_proxy("001512", "中长期国债指数A"))
        self.assertIsNone(classify_qdii_proxy("999999", "某全球美元债(QDII)A"))

    def test_usd_share_class_skips_fx(self) -> None:
        # 美元份额不乘 USD/CNY 汇率，仅随 NDX 变动 -1.00%
        est = estimate_qdii_nav(
            "999001",
            "某纳斯达克100联接(QDII)美元现汇",
            Decimal("1.0000"),
            date(2026, 12, 21),
            market_data=self._sample_market(),
        )
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est.est_nav, Decimal("0.9900"))
        self.assertEqual(est.fx_return_1d, 0.0)

    def test_inverted_fx_jpy(self) -> None:
        est = estimate_qdii_nav(
            "020712",
            "华安日经225ETF联接(QDII)A",
            Decimal("1.0000"),
            date(2026, 12, 21),
            market_data=self._sample_market(),
        )
        self.assertIsNotNone(est)
        assert est is not None
        expected = Decimal(str(1.01 * (20.0 / 19.8))).quantize(Decimal("0.0001"))
        self.assertEqual(est.est_nav, expected)

    def test_missing_market_data_returns_none(self) -> None:
        est = estimate_qdii_nav(
            "017091",
            "景顺长城纳斯达克科技ETF联接(QDII)A人民币",
            Decimal("2.5408"),
            date(2026, 12, 21),
            market_data={},
        )
        self.assertIsNone(est)


if __name__ == "__main__":
    unittest.main()
