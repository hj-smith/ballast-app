"""RULE-2：退市整理期首个交易日不设涨跌幅、其后主板 ±10%、科创 / 创业 ±20%；打印实际/期望。

依据 `研读/交易规则证据补核.md` 第 4 项：沪 26 第 3.3.13 条（10%）、第 6.6 条（20%）的豁免第（二）项，
深 26 第 3.3.13 条（10% / 20%）、第 3.3.15 条第（三）项。种子 2026-07-06 起生效；更早历史口径待核，
照常态行（不猜）。整理期第几天由名称历史的 `delisting_period` 区间起点按交易所交易日历数出来。

例 1：合成行情走完整撮合（日线与前收是合成的，整理期序号取真实名称历史）。
例 2：真实整理期首日与第 2 天 —— limit_band 结果对照当日实际涨跌。
例 3：不传 `delisting_day` 的旧调用与历史区间（照常态）。
"""
from datetime import date, timedelta
from decimal import Decimal

from invest.modules.ledger import (
    Account, AccountState, BrokerProfile, Lot, load_seed,
)
from invest.modules.screening.features import load_bars
from invest.modules.simulation import (
    DailyBar, Event, EventCapacity, Scenario, Security, SimulationParams,
    events_for_day, make_order, match_order,
)
from invest.modules.simulation.matcher import _delisting_day
from invest.platform import calendar
from invest.platform.runtime.paths import SEED_ROOT

D = Decimal
RULES = load_seed(SEED_ROOT / "A股交易规则种子.csv")
PARAMS = SimulationParams()
BROKER = BrokerProfile()
# 两只 2026-07-06 之后进入退市整理期的股票：深市主板一只、创业板一只。
CUIHUA = Security("SEC00005866", "SZSE", "MAIN")
YUANDAO = Security("SEC00005916", "SZSE", "CHINEXT")
CASES = (("萃华退", CUIHUA, date(2026, 10, 23)), ("元道退", YUANDAO, date(2026, 9, 30)))


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def synthetic(day, price):
    """合成日线：开=高=低=收；用来看限幅是否拦得住某个价。"""
    price = D(price)
    return DailyBar(day, price, price, price, price, 1000000, price * 1000000)


def place(security, day, price, previous, side="BUY", qty=100, holding=0):
    """在 day 的 OPEN 事件下一笔委托；previous 是给的前收盘价。"""
    state = AccountState(Account("RULE-2 示例", "BACKTEST", opening_cash=D("100000"),
                                 opening_as_of=day), rules=RULES)
    if holding:
        state.lots.append(Lot("期初", security.security_id, "OPENING", day, day, holding,
                              None, "PENDING"))
    order = make_order("示例委托", "RULE-2", security, side, qty,
                       calendar.session_open_utc(security.exchange, day) - timedelta(minutes=1))
    event = next(item for item in events_for_day(security.exchange, day)
                 if item.event == Event.OPEN)
    return match_order(order, event, Scenario.OPEN_SCENARIO, synthetic(day, price),
                       D(previous), state, EventCapacity(), D("1000000"), PARAMS, BROKER)


def percent(value):
    return f"{float(value) * 100:+.2f}%"


def band_text(band):
    if band["status"] == "UNLIMITED":
        return f"不设涨跌幅（{band['rule_id']}）"
    return f"±{float(band['up_ratio']) * 100:.2f}%（{band['rule_id']}）"


def band_on(security, day):
    ordinal = _delisting_day(security.security_id, day, security.exchange)
    return ordinal, RULES.limit_band(security.exchange, security.board,
                                     security.instrument_type, "NORMAL", day,
                                     delisting_day=ordinal)


def main():
    print("口径：整理期首日 = 名称历史 delisting_period 区间的第 1 个交易日，不按自然日或改名抓取日；"
          "种子 2026-07-06 起生效，更早历史口径待核、照常态。")
    print()
    print("例 1：合成行情走完整撮合（前收与日线都是合成的，整理期序号取真实名称历史）")
    first = place(CUIHUA, date(2026, 10, 23), "0.33", "0.24")
    check("萃华退整理期第 1 天，开盘比合成前收 +37.50% 的买单",
          (first.reason, first.limit_rule_id), ("FILLED", "L_DELIST1_SZSE_MAIN"))
    second = place(CUIHUA, date(2026, 10, 26), "0.33", "0.31")
    check("萃华退整理期第 2 天，开盘 +6.45% 的买单",
          (second.reason, second.limit_rule_id), ("FILLED", "L_DELIST_SZSE_MAIN"))
    check("萃华退整理期第 2 天，开盘 +12.90% 的买单（超 ±10%）",
          place(CUIHUA, date(2026, 10, 26), "0.35", "0.31").reason, "LIMIT_LOCKED")
    gem = place(YUANDAO, date(2026, 10, 8), "1.07", "0.91")
    check("元道退（创业板）整理期第 2 天，开盘 +17.58% 的买单",
          (gem.reason, gem.limit_rule_id), ("FILLED", "L_DELIST_SZSE_GEM"))
    check("元道退（创业板）整理期第 2 天，开盘 +23.08% 的买单（超 ±20%）",
          place(YUANDAO, date(2026, 10, 8), "1.12", "0.91").reason, "LIMIT_LOCKED")
    normal = place(CUIHUA, date(2026, 10, 22), "0.33", "0.24")
    check("萃华退不在整理期（2026-10-22，当日 *ST 档 ±10%），开盘 +37.50% 的买单照旧被拦",
          (normal.reason, normal.limit_rule_id), ("LIMIT_LOCKED", "L_MAINST10"))
    held = place(CUIHUA, date(2026, 10, 23), "0.33", "0.24", side="SELL", qty=100, holding=100)
    check("整理期第 1 天卖出同样不设涨跌幅", (held.reason, held.filled_qty), ("FILLED", 100))

    print()
    print("例 2：真实整理期首日与第 2 天（名称历史区间起点 + 交易日历数序号）")
    bars = load_bars(date(2026, 7, 1), date(2026, 11, 17),
                     {CUIHUA.security_id, YUANDAO.security_id})
    for name, security, start in CASES:
        history = bars[bars["security_id"] == security.security_id].sort_values("trading_date")
        before = history[history["trading_date"] < start]
        previous_day = before["trading_date"].max()
        previous_close = D(str(before["close"].iloc[-1]))
        normal = RULES.limit_band(security.exchange, security.board,
                                  security.instrument_type, "NORMAL", start)
        print(f"{name} {security.security_id} ｜ {security.exchange}／{security.board} ｜ "
              f"整理期 {start.isoformat()} 起 ｜ 整理期前最后收盘 {previous_day.isoformat()} "
              f"{previous_close} ｜ 常态口径 {band_text(normal)}")
        expected_ratio = D("0.20") if security.board == "CHINEXT" else D("0.10")
        worst = {}
        first_day = start
        second_day = calendar.next_trading_day(security.exchange, first_day)
        for day in (first_day, second_day):
            bar = history[history["trading_date"] == day].iloc[0]
            ordinal, band = band_on(security, day)
            move = {key: D(str(bar[key])) / previous_close - 1
                    for key in ("open", "high", "low", "close")}
            worst[ordinal] = max(abs(value) for value in move.values())
            print(f"  整理期第 {ordinal} 天 {day.isoformat()}：{band_text(band)} ｜ 当日 "
                  f"开 {bar['open']} 高 {bar['high']} 低 {bar['low']} 收 {bar['close']} ｜ "
                  f"相对 {previous_day.isoformat()} 收盘 {previous_close}："
                  f"开 {percent(move['open'])} 高 {percent(move['high'])} "
                  f"低 {percent(move['low'])} 收 {percent(move['close'])}")
            previous_day, previous_close = day, D(str(bar["close"]))
        check(f"{name}整理期首日不设涨跌幅", band_on(security, first_day)[1]["status"],
              "UNLIMITED")
        check(f"{name}整理期首日实际单边幅度 {percent(worst[1])} 超出常态 "
              f"±{float(normal['up_ratio']) * 100:.2f}%（旧口径会判错）",
              worst[1] > normal["up_ratio"], True)
        second_band = band_on(security, second_day)[1]
        check(f"{name}整理期第 2 天限幅比例", second_band["up_ratio"], expected_ratio)
        check(f"{name}整理期第 2 天实际单边幅度 {percent(worst[2])} 在整理期限幅 "
              f"±{float(expected_ratio) * 100:.2f}% 内", worst[2] <= expected_ratio, True)

    print()
    print("例 3：不传 delisting_day 的旧调用与历史区间照常态")
    for exchange, board in (("SSE", "MAIN"), ("SZSE", "MAIN"), ("SSE", "STAR"), ("SZSE", "CHINEXT")):
        old = RULES.limit_band(exchange, board, "STOCK", "NORMAL", date(2026, 11, 16))
        explicit = RULES.limit_band(exchange, board, "STOCK", "NORMAL", date(2026, 11, 16),
                                    delisting_day=None)
        check(f"{exchange}／{board} 旧调用与 delisting_day=None 同结果",
              (old["rule_id"], old["up_ratio"], old["down_ratio"]),
              (explicit["rule_id"], explicit["up_ratio"], explicit["down_ratio"]))
    check("ETF 旧调用不受影响",
          RULES.limit_band("SSE", "ETF", "ETF_DOMESTIC_EQUITY", "NORMAL",
                           date(2026, 11, 16))["up_ratio"], D("0.10"))
    check("2023 年整理期首日照常态（历史口径待核，不猜）",
          RULES.limit_band("SZSE", "MAIN", "STOCK", "NORMAL", date(2023, 3, 27),
                           delisting_day=1)["rule_id"], "L_MAIN10")
    check("2026-07-03 整理期首日仍照常态",
          RULES.limit_band("SSE", "MAIN", "STOCK", "NORMAL", date(2026, 7, 3),
                           delisting_day=1)["rule_id"], "L_MAIN10")
    check("2026-07-06 起整理期首日生效",
          RULES.limit_band("SSE", "MAIN", "STOCK", "NORMAL", date(2026, 7, 6),
                           delisting_day=1)["rule_id"], "L_DELIST1_SSE_MAIN")
    print()
    print("全部对上。")


if __name__ == "__main__":
    main()
