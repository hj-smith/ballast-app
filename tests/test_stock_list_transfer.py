from unittest import TestCase
from unittest.mock import patch

from invest.app.pages import allocation
from invest.modules.allocation import engine, stock_concise
from invest.modules.portfolio import rebalance_diff as rd


class StockListTransferTest(TestCase):
    def setUp(self):
        self.scheme = engine.DEFAULT_SCHEME
        self.strategy = "alloc:" + self.scheme
        self.day = "2026-12-11"
        names = [dict(code=str(600000 + index), name=str(index), industry=str(index % 6), sources=["选股"],
                      price_date=self.day, close=10. if index else 150., total_weight=1/20, target_amount=5000.)
                 for index in range(20)]
        names[1].update(price_date="2026-12-10")
        self.data = dict(scheme_id=self.scheme, capital=100000., stock_picks=names, stock_weight=1.,
                         execution_summary={"stock_as_of":self.day}, as_of=self.day, etf_rows=[], gate_note="合成月度目标", fund_choices=[],
                         rows=[dict(code="股票", weight=1., is_stock_sleeve=True)], scheme={"style":"样例"})
        self.enterContext(patch.object(rd, "list_strategy_catalog", return_value={
            "by_key": {self.strategy: dict(kind="alloc", ref=self.scheme, name="样例")}}))
        self.enterContext(patch.object(rd, "_load_security_maps", return_value=({}, {}, {})))
        self.enterContext(patch.object(engine, "compute_live_allocation", return_value=self.data))
        self.enterContext(patch.object(stock_concise, "_etf_quotes", return_value={"512890":2., "510880":3.}))

    def test_weight_and_identity_for_every_stock_mode(self):
        for mode in stock_concise.CONCISE_MODES:
            with self.subTest(mode=mode):
                view = allocation._list_view(self.data, mode, "etf")
                plan = rd.build_target_weights(self.strategy, 100000., concise=mode)
                items = plan["targets"]
                expected = {pick["code"]: pick["total_weight"] for pick in view["stock_picks"]}
                expected.update({row["code"]: row["weight"] for row in view["etf_rows"]})
                self.assertEqual({code: target["weight"] for code,target in items.items()}, expected)
                self.assertAlmostEqual(sum(expected.values()), 1.)
                if mode != "etf":
                    selected = next(entry for entry in view["stock_modes"] if entry["mode"] == mode)
                    self.assertEqual(selected["rounding"], view["execution_summary"]["stock_rounding"])
                    self.assertEqual(selected["used"], view["execution_summary"]["stock_count_used"])
                    self.assertEqual(selected["pending"], 1)
                    self.assertTrue(items["600001"]["pending_quote"])
                else:
                    self.assertEqual(set(items), {"512890","510880"})
        self.assertEqual(len(self.data["stock_picks"]), 20)
        self.assertNotIn("concise_mode", self.data)

    def test_invalid_mode_never_becomes_original(self):
        with self.assertRaises(engine.SignalUnavailable):
            rd.build_target_weights(self.strategy, 100000., concise="top99")
