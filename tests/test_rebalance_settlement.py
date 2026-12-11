import unittest
from decimal import Decimal

from invest.modules.portfolio import rebalance_diff as engine


class SettlementTest(unittest.TestCase):
    def test_only_unsettled_redemptions_are_unavailable(self):
        plan = {
            "summary": {"current_cash": 200, "extra_cash": 100, "sell_net_proceeds": 1485,
                        "buy_total_cost": 1600},
            "sell_orders": [{"instrument_type": "OTC_FUND", "trade_amount": 1000, "fee": 15},
                            {"instrument_type": "ETF", "trade_amount": 501, "fee": 1}],
        }
        settlement = engine.settlement_summary(plan)
        self.assertEqual(settlement["otc_net_expected"], 985)
        self.assertEqual(settlement["cash_before_redemption"], 800)
        self.assertEqual(settlement["redemption_gap"], 800)
        plan["summary"]["buy_total_cost"] = 799
        self.assertEqual(engine.settlement_summary(plan)["redemption_gap"], 0)

    def test_tranche_uses_actual_redeemed_lots(self):
        order = {"instrument_type": "OTC_FUND", "account_id": "fund", "code": "000001",
                 "trade_qty": Decimal(40000), "price": 1, "trade_amount": 40000, "fee": 450}
        plan = {"summary": {"current_market_value": 40000, "post_deposit_assets": 40000},
                "sell_orders": [order], "buy_orders": [], "exec_day": "2026-12-14"}
        lots = [{"acquired_date": "2026-10-10", "sellable_from": "2026-10-12", "qty": Decimal(10000)},
                {"acquired_date": "2026-12-10", "sellable_from": "2026-12-11", "qty": Decimal(30000)}]
        accounts = [{"account_id": "fund", "lots_by_code": {"000001": lots}}]
        first = engine.apply_tranche_pacing(plan, 2, accounts=accounts)
        self.assertEqual(first["summary"]["sell_fee"], 150)
        self.assertEqual(first["settlement"]["otc_net_expected"], 19850)
