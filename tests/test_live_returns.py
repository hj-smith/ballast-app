from datetime import date, datetime
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app.server import app
from invest.modules.ledger.core import apply_bonus_shares, apply_fill
from invest.modules.ledger.model import Account, AccountState, CashMovement, DividendReceivable, FeeItem, Fill, Lot
from invest.modules.portfolio import live_returns
from invest.platform import calendar


PRIOR, FIRST, LAST = date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2)
SEC = {"asset": dict(code="600000", name="合成样本", instrument_type="STOCK")}


def account(identity="A", opening=2000, start=FIRST):
    return AccountState(Account(identity, "REAL", opening_cash=Decimal(opening), opening_as_of=start))


def trade(state, day, side, qty, price, fee):
    fill = Fill(side, None, "asset", "SSE", "MAIN", "STOCK", side, qty, Decimal(price),
                day, datetime.combine(day, datetime.min.time()), "IMPORT")
    apply_fill(state, fill, [FeeItem("COMMISSION", Decimal(fee), "actual", "ACTUAL")], calendar)


def evaluate(states, prices=(10, 11, 11), start=FIRST, period="all"):
    days = [PRIOR, FIRST, LAST]
    quotes = {"asset": {day: (Decimal(value), False) for day, value in zip(days, prices) if value}}
    return live_returns.calculate(states, start, days, SEC, quotes, dict.fromkeys(days, 100),
                                  {state.account.account_id: "测试" for state in states}, period)


class LiveReturnsTests(TestCase):
    def test_sales_fees_and_empty_account(self):
        state = account()
        trade(state, FIRST, "BUY", 100, 10, 2)
        trade(state, LAST, "SELL", 40, 12, 1)
        data = evaluate([state, account("B", 0, LAST)])
        self.assertEqual([item["profit"] for item in data["history"]], [None, 98, 39])
        self.assertEqual((data["profit"], data["realized"], data["floating"], data["fees"]), (137, 78.2, 58.8, 3))
        self.assertEqual(data["rows"][0]["contribution"], 137)
        self.assertEqual(evaluate([state], period="day")["profit"], 39)

    def test_external_deposit_and_withdrawal(self):
        state = account(opening=100, start=PRIOR)
        state.cash_movements.extend([CashMovement("DEPOSIT", Decimal(900), FIRST, "in"),
                                     CashMovement("WITHDRAW", Decimal(-100), FIRST, "out")])
        state.cash += 800
        trade(state, FIRST, "BUY", 100, 9, 0)
        data = evaluate([state], (9, 10, 10), PRIOR)
        self.assertEqual(data["profit"], 100)
        self.assertAlmostEqual(data["twr"], 0.10)

    def test_bonus_dilution_and_missing_ex_price(self):
        state = account(opening=0, start=PRIOR)
        state.lots.append(Lot("seed", "asset", "OPENING", PRIOR, PRIOR, 100, Decimal(1000), "CONFIRMED"))
        apply_bonus_shares(state, "asset", Decimal(1), FIRST, FIRST)
        state.lots[-1].acquired_trading_date = None
        trade(state, LAST, "SELL", 100, 5, 0)
        data = evaluate([state], (10, 5, 5), PRIOR)
        self.assertEqual((data["profit"], data["realized"], data["floating"]), (0, 0, 0))
        missing = evaluate([state], (10, None, 5), PRIOR)
        self.assertIsNone(missing["history"][1]["equity"])
        self.assertIsNone(missing["twr"])
        self.assertIsNone(missing["daily"])

    def test_net_dividend_and_tax(self):
        state = account(opening=0, start=PRIOR)
        state.lots.append(Lot("seed", "asset", "OPENING", PRIOR, PRIOR, 100, Decimal(1000), "CONFIRMED"))
        state.receivables.append(DividendReceivable("asset", Decimal(100), FIRST, LAST, "ref", True))
        state.cash_movements.extend([CashMovement("DIVIDEND", Decimal(90), LAST, "ref"),
                                     CashMovement("DIVIDEND_TAX", Decimal(-5), LAST, "ref")])
        state.cash = Decimal(85)
        data = evaluate([state], (10, 9, 9), PRIOR)
        self.assertEqual((data["due"], data["income"], data["profit"], data["other"]), (0, 85, -15, 0))

    def test_web_and_unpaired_device(self):
        state = account()
        trade(state, FIRST, "BUY", 100, 10, 2)
        data = dict(options=[], account="ALL_REAL", **evaluate([state]))
        client = TestClient(app)
        with patch.object(live_returns, "report", return_value=data):
            response = client.get("/my-returns")
            self.assertEqual(response.status_code, 200)
            self.assertIn("no-store", response.headers["cache-control"])
            self.assertIn('id="earn-chart"', response.text)
            self.assertEqual(client.get("/api/m/my-returns").status_code, 401)
            self.assertEqual(client.get("/api/m/derivatives/option-shield").status_code, 401)

    def test_post_end_intraday_sell_preserves_closing_cost_and_floating(self):
        state = account()
        trade(state, FIRST, "BUY", 100, 10, 2)
        after_end = date(2026, 12, 3)
        trade(state, after_end, "SELL", 100, 12, 1)
        data = evaluate([state])
        self.assertEqual(data["cost"], 1002.0)
        self.assertEqual(data["floating"], 98.0)
        self.assertEqual(data["pending_today_trades"], 1)
        client = TestClient(app)
        with patch.object(live_returns, "report", return_value=dict(options=[], account="A", **data)):
            html = client.get("/my-returns").text
            self.assertIn("1 笔盘中买卖", html)

    def test_partial_late_snapshot_reason_guides_ready_accounts(self):
        after_end = date(2026, 12, 3)
        a = account("A", 1000, FIRST)
        b = account("B", 1000, after_end)
        days = [PRIOR, FIRST, LAST]
        data = live_returns.calculate(
            [a, b], after_end, days, SEC, {}, dict.fromkeys(days, 100),
            {"A": "京东金融", "B": "同花顺"}, "all",
            acct_starts={"A": FIRST, "B": after_end},
        )
        self.assertIn("同花顺", data["reason"])
        self.assertIn("京东金融", data["reason"])

    def test_snapshot_timeline_preserves_history_across_rebalances_and_intraday_snapshot(self):
        """多次持仓快照导入/调仓不应重置历史收益曲线，盘中新增快照也不应破坏昨日收盘曲线。"""
        state = account("A", 0, PRIOR)
        state.lots.append(Lot("snap2", "asset", "OPENING", None, LAST, 150, Decimal(1650), "CONFIRMED"))
        days = [PRIOR, FIRST, LAST]
        quotes = {"asset": {PRIOR: (Decimal(10), False), FIRST: (Decimal(11), False), LAST: (Decimal(12), False)}}
        # PRIOR 建账 100 股（成本1000）→ FIRST 涨到 11 赚 +100，当天截图加仓快照到 150 股（增量50×11=+550 剥离为转入）
        # → LAST 涨到 12，150 股赚 +150 → 合计真实收益 +250；另加 12-03 盘中快照不破坏 12-02 收盘收益
        timeline = {
            "A": [
                (PRIOR, datetime(2026, 11, 30, 8, 0), 1, "asset", Decimal(100)),
                (FIRST, datetime(2026, 12, 1, 8, 0), 2, "asset", Decimal(150)),
                (date(2026, 12, 3), datetime(2026, 12, 3, 2, 0), 3, "asset", Decimal(200)),
            ]
        }
        data = live_returns.calculate(
            [state], PRIOR, days, SEC, quotes, dict.fromkeys(days, 100), {"A": "同花顺"}, "all",
            acct_starts={"A": PRIOR}, snapshot_timeline=timeline,
        )
        self.assertEqual([item["profit"] for item in data["history"]], [None, 100.0, 150.0])
        self.assertEqual(data["profit"], 250.0)
        self.assertEqual(data["daily"], 150.0)
        self.assertEqual(data["flows"], 550.0)
        self.assertEqual(data["pending_today_trades"], 1)
        self.assertEqual(data["rows"][0]["contribution"], 250.0)
        self.assertEqual(data["rows"][0]["daily"], 150.0)

    def test_paper_page_has_filter_and_sort_controls(self):
        client = TestClient(app)
        resp = client.get("/paper")
        self.assertEqual(resp.status_code, 200)
        for token in ('id="paper-cat-chips"', 'id="paper-status"', 'id="paper-sort"', 'id="paper-flat-grid"'):
            self.assertIn(token, resp.text)
