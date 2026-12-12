import csv
import io
from unittest import TestCase
from unittest.mock import patch

from invest.app.pages import allocation, mobile_fusion
from invest.modules.data import otc_funds


def quote(code, weight, sleeve=False):
    return dict(code=code, name="样例"+code, is_stock_sleeve=sleeve, weight=weight, close=123., shares=300)


def catalog():
    return dict(updated_at="2026-12-11", funds=[
        dict(item, name=item["code"], category_label=item["category"], purchase_status="开放申购",
             daily_limit=5. if item["code"] in ("000834","008971") else None, daily_limit_text="按渠道",
             nav_date="2026-12-10", unit_nav=1.231, is_money=False, seven_day_yield=None, ret_1y=None, buy_fee=.001,
             redeem_fee_desc="按渠道规则确认")
        for item in otc_funds.OTC_UNIVERSE])


class OTCAllocationTests(TestCase):
    def setUp(self):
        self.catalog = catalog()
        self.enterContext(patch.object(otc_funds, "load_otc_catalog", return_value=self.catalog))

    def test_cross_border_and_cash_are_not_interchangeable(self):
        rows = [quote("513110", .1), quote("159941", .2), quote("513650", .05), quote("511130", .4),
                quote("160216", .10), quote("518800", .05)]
        data = dict(capital=1000000, rows=rows)
        for share, ndx, sp in [("A", "000834", "017641"), ("C", "008971", "019305")]:
            plan = otc_funds.build_otc_allocation_plan(data, share)
            mapped = {row["code"]:row for row in plan["rows"]}
            self.assertNotIn("000198", mapped)
            self.assertEqual(mapped[ndx]["target_amount"], 300000)
            self.assertEqual(mapped[ndx]["order_amount"], 5)
            self.assertEqual(mapped[sp]["target_amount"], 50000)
            self.assertEqual(mapped["160216"]["share_class"], "A")
            self.assertEqual((plan["reserved_cash"], plan["total_unallocated_amount"]), (100000, 299995))
            self.assertEqual(plan["cash_residual"] + plan["total_order_amount"], data["capital"])
            self.assertIn("国开债", plan["description"])

    def test_unmapped_preserves_amount_without_creating_purchase(self):
        unknown = dict(quote("UNKNOWN", .25), otc_feeder={"code": "999999"})
        plan = otc_funds.build_otc_allocation_plan(dict(capital=1000.01, rows=[unknown,quote("511880",.5)]))
        self.assertEqual(plan["unmapped_amount"], 250)
        self.assertEqual(plan["reserved_cash"], 250)
        self.assertEqual(plan["rows"][0]["code"], "000198")
        self.assertEqual(plan["total_order_amount"], 500.01)
        self.assertEqual(plan["cash_residual"], 500)

    def test_combined_price_tiers_and_front_load(self):
        html = """<label>申购费率（前端）</label><table><thead><tr><th>天天基金优惠费率</th></tr></thead>
          <tbody><tr><td>小于100万元</td><td>0.50% | 0.05%</td></tr>
          <tr><td>大于等于100万元，小于500万元</td><td>0.30% | 0.03%</td></tr>
          <tr><td>大于等于500万元</td><td>每笔1000元</td></tr></tbody></table>"""
        fund = next(item for item in self.catalog["funds"] if item["code"] == "003376")
        html += """<label>赎回费率<a name="shfl"></a></label><table><tbody><tr><td>大于等于7天，小于30天</td>
          <td>0.50%</td></tr></tbody></table>"""
        fund["buy_fee_tiers"], redemption = otc_funds._fee_schedule(html)
        self.assertEqual(redemption, "≥7天，<30天 0.50%")
        for capital, expected in [(999999, 499.75), (1000000, 299.91), (5000000, 1000)]:
            data = dict(capital=capital, rows=[quote("511090", .6), quote("511260", .4)])
            plan = otc_funds.build_otc_allocation_plan(data)
            self.assertEqual(len(plan["rows"]), 1)
            self.assertEqual(plan["est_buy_fee_total"], expected)
            self.assertEqual(plan["total_order_amount"], capital)
        fund["daily_limit"] = 200000
        self.assertEqual(otc_funds.build_otc_allocation_plan(data)["est_buy_fee_total"], 99.95)

    def test_channel_terms_keep_target_and_actual_source_date(self):
        fund = next(item for item in self.catalog["funds"] if item["code"] == "000834")
        fund.update(buy_fee=None, purchase_updated_at="2026-12-09", purchase_carried=True)
        data = dict(capital=1000, rows=[quote("513100", .5)])
        plan = otc_funds.build_otc_allocation_plan(data)
        self.assertEqual(plan["unknown_fee_count"], 1)
        self.assertEqual(plan["updated_at"], "2026-12-09")
        self.assertIn("2026-12-09", plan["rows"][0]["limit_warning"])
        self.assertEqual(otc_funds._format_limit("限制大额申购", 1e8, False)[0], 1e8)
        for status, limit, minimum in [("未知", None, 0), ("开放申购", 0, 0), ("限大额", None, 0),
                                       ("暂停申购", None, 0), ("开放申购", 5, 10)]:
            fund.update(purchase_status=status, daily_limit=limit, min_purchase=minimum)
            plan = otc_funds.build_otc_allocation_plan(data)
            self.assertEqual(plan["total_target_amount"], 500)
            self.assertEqual(plan["total_order_amount"], 0)
            self.assertEqual(plan["cash_residual"], 1000)
            self.assertTrue(plan["rows"][0]["limit_warning"])

    def test_open_fund_without_distributor_keeps_target(self):
        row = {"申购状态": "开放申购", "日累计限定金额": 0}
        with patch.object(otc_funds.requests, "get") as fetch:
            fetch.return_value.content = '<meta charset="utf-8">该基金尚未开通天天基金代销'.encode()
            terms = otc_funds._channel_terms("000198", row, True)
            fetch.return_value.content = '<meta charset="utf-8">日累计申购限额 无限额'.encode()
            self.assertEqual(otc_funds._channel_terms("000009", row, True)[1:3], (None, "不限额"))
        fund = next(item for item in self.catalog["funds"] if item["code"] == "000198")
        fund.update(purchase_status=terms[0], daily_limit=terms[1], daily_limit_text=terms[2])
        plan = otc_funds.build_otc_allocation_plan(dict(capital=1000, rows=[quote("511880", .35)]))
        self.assertEqual(terms[:3], ("渠道未代销", 0., "天天基金未代销"))
        self.assertEqual(plan["total_order_amount"], 0.)
        self.assertEqual(plan["total_unallocated_amount"], 350.)
        self.assertEqual(plan["reserved_cash"], 650.)

    def test_account_and_stock_selection_match(self):
        rows = [quote("股票", .8, True)]
        data = dict(rows=rows, capital=500, scheme_id="fund_reserve", scheme=dict(short="留现",raw_note=""),
                    as_of="2026-12-11", gate_note="目标")
        lookup = self.enterContext(patch.object(allocation, "_allocation", return_value=data))
        selection = self.enterContext(patch.object(allocation, "_apply_concise", side_effect=lambda item, mode:item))
        self.enterContext(patch.object(mobile_fusion, "_allocation_backtest_pack", return_value=(None,[],[])))
        self.enterContext(patch.object(mobile_fusion, "_mobile_schemes_meta", return_value=[]))
        self.enterContext(patch.object(mobile_fusion, "_real_accounts", return_value=[dict(name="样例", account_id="ABC")]))
        args = dict(scheme="fund_reserve", capital=500, mode="otc", concise="etf")
        allocation.allocation_api(**args, account="ABC")
        allocation.allocation_export_csv(**args, account="ABC")
        app = mobile_fusion.mobile_allocation(**args, device={}, account="样例")
        self.assertEqual(app["capital"], 500)
        self.assertEqual([call.kwargs["account"] for call in lookup.call_args_list], ["ABC"] * 3)
        self.assertEqual([call.args[1] for call in selection.call_args_list], ["etf"] * 3)

    def test_mobile_csv_and_web_use_identical_units(self):
        rows = [quote("513300", .15), quote("股票", .5, True), quote("159937", .25)]
        data = dict(rows=rows, etf_rows=[rows[0],rows[2]], stock_picks=[dict(code="600000",price=123,shares=300)],
                    capital=1000000, scheme_id="fund_reserve",scheme=dict(short="测试",raw_note="示例"),
                    as_of="2026-12-11",gate_note="目标")
        self.enterContext(patch.object(allocation, "_allocation", return_value=data))
        self.enterContext(patch.object(allocation, "_apply_concise", side_effect=lambda item, mode:item))
        self.enterContext(patch.object(mobile_fusion, "_allocation_backtest_pack", return_value=(None,[],[])))
        self.enterContext(patch.object(mobile_fusion, "_mobile_schemes_meta", return_value=[]))
        for share in ("A","C"):
            plan=allocation.allocation_api("fund_reserve",1000000,"otc",share_class=share)["otc_plan"]
            app=mobile_fusion.mobile_allocation("fund_reserve",1000000,"otc","full",{},share)
            csv_data=allocation.allocation_export_csv("fund_reserve",1000000,"otc",share_class=share)
            lines=list(csv.reader(io.StringIO(csv_data.body.decode("utf-8-sig"))))
            self.assertFalse(app["stock_picks"])
            self.assertEqual(app["stock_weight"],0)
            self.assertAlmostEqual(sum(row["amount"] for row in app["buckets"]),1000000)
            self.assertEqual(lines[-2][0],"策略留现")
            self.assertEqual(float(lines[-2][8]),plan["reserved_cash"])
            self.assertTrue(all(len(line)==len(lines[0]) for line in lines))
            for row, mobile, export in zip(plan["rows"],app["etf_rows"],lines[1:-2],strict=True):
                self.assertIsNone(mobile["shares"])
                self.assertEqual(mobile["price"],1.231)
                self.assertEqual(mobile["code"],row["code"])
                self.assertEqual(export[1],row["code"])
                self.assertEqual(float(export[9]),mobile["order_amount"])
