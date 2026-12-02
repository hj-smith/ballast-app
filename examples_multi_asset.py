"""全资产行情与小数账本的可复跑验收。"""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal

from examples_ledger import CALENDAR, DAY, NEXT, account, check, opening_lot
from invest.modules.data import (
    ensure_gold_accum,
    ensure_otc_fund,
    latest_asset_price,
    load_asset_price_series,
    refresh_all_fund_catalog,
    resolve,
    search_otc_fund,
)
from invest.modules.ledger import (
    BrokerProfile, Fill, apply_fill, compute_fees, init_schema, load_state,
    save_state, sellable_qty, total_qty, value,
)
from invest.platform.calendar.trading_calendar import BJ
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB

D = Decimal


def main():
    assert ACCOUNTS_DB != BUSINESS_DB
    print(f"账本验收库：{ACCOUNTS_DB.name}")
    catalog = refresh_all_fund_catalog(force=True)
    print(f"全市场基金名录：{len(catalog)} 只")
    for query, expected in (("华安黄金", "000216"), ("易方达蓝筹", "005827")):
        hits = search_otc_fund(query)
        print(f"检索「{query}」：{[(row['code'], row['name']) for row in hits]}")
        assert expected in {row["code"] for row in hits}
    assert search_otc_fund("华安 黄金 C", limit=1)[0]["code"] == "000217"
    assert search_otc_fund("000216", limit=1)[0]["code"] == "000216"

    fund = ensure_otc_fund("000216")
    bond = ensure_otc_fund("001512")
    gold = ensure_gold_accum()
    assert fund == ensure_otc_fund("000216", fetch_nav=False)
    assert gold == ensure_gold_accum(fetch_nav=False)
    today = datetime.now(BJ).date()
    prices = {}
    for security, sleeve in ((fund, "GOLD"), (bond, "BOND"), (gold, "GOLD")):
        price, day, reason = latest_asset_price(security, today)
        assert price is not None, reason
        raw, adj = load_asset_price_series(security, DAY, today)
        assert D(str(raw.loc[day])) == price and not adj.empty
        assert security["asset_sleeve"] == sleeve
        prices[security["security_id"]] = price
        print(f"{security['code']} {security['name']}：{day}，{price} 元/{'克' if security == gold else '份'}，{sleeve}"
              + (f"（{reason}）" if reason else ""))

    state = account(cash="50000")
    state.account.account_id = "BASE-1-全资产示例"
    stock_id = resolve("SSE", "600036", DAY)
    state.lots.append(opening_lot(100, security=stock_id, basis="1000"))
    prices[stock_id] = D("10")
    broker = BrokerProfile(commission_rate=D("0"), min_commission=D("0"))

    def book(security, side, quantity, price, day):
        trade = Fill(
            f"{security['code']}:{side}", None, security["security_id"],
            security["exchange"], security["board"], security["instrument_type"],
            side, D(quantity), D(price), day,
            datetime(day.year, day.month, day.day, 2, tzinfo=timezone.utc), "BACKTEST",
        )
        fees = compute_fees(trade, state, broker, state.rules)
        assert all(fee.fee_type not in ("STAMP", "TRANSFER") for fee in fees)
        apply_fill(state, trade, fees, CALENDAR)

    fund_id, gold_id = fund["security_id"], gold["security_id"]
    book(fund, "BUY", "1234.56", "2.5", DAY)
    book(gold, "BUY", "38.52", "750", DAY)
    check("买入当日可赎回基金 / 可卖积存金",
          (sellable_qty(state, fund_id, DAY), sellable_qty(state, gold_id, DAY)), (0, D("38.52")))
    check("次日可赎回基金", sellable_qty(state, fund_id, NEXT), D("1234.56"))
    book(gold, "SELL", "8.50", "760", DAY)
    book(fund, "SELL", "234.50", "2.6", NEXT)

    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
        init_schema(conn)
        save_state(conn, state)
    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
        restored = load_state(conn, state.account.account_id, state.rules)
        lot_types = dict(conn.execute("SELECT security_id, typeof(qty_remaining) FROM ledger_position_lot "
                                     "WHERE account_id=?", (state.account.account_id,)))
    assert state == restored
    check("重开后基金 / 积存金余量",
          (total_qty(restored, fund_id), total_qty(restored, gold_id)), (D("1000.06"), D("30.02")))
    check("重开后股票 / 基金 / 积存金数量类型",
          tuple(type(total_qty(restored, sid)).__name__ for sid in (stock_id, fund_id, gold_id)),
          ("int", "Decimal", "Decimal"))
    check("SQLite 股票 / 基金 / 积存金数量存储类型",
          tuple(lot_types[sid] for sid in (stock_id, fund_id, gold_id)), ("integer", "text", "text"))
    check("重开后两笔部分卖出分配", [row.qty for row in restored.lot_close_allocations],
          [D("8.50"), D("234.50")])
    check("重开后可用现金", restored.cash, D("25093.30"))
    market_value = D("1000") + D("1000.06") * prices[fund_id] + D("30.02") * prices[gold_id]
    valuation = value(restored, prices, today)
    check("按最新净值/克价估值", (valuation.stock_value, valuation.nav),
          (market_value, D("25093.30") + market_value))
    print("验收通过：真实行情、场外基金 T+1、积存金 T+0、小数持仓及整数股数全部对上。")


if __name__ == "__main__":
    main()
