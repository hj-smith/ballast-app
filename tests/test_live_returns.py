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
