from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from math import isfinite

import pandas as pd

from invest.platform.runtime import paths


def _auction_files(day: str):
    root = paths.STD_ROOT / "opening_auction"
    return [path for path in (root / f"{day}.parquet", root / "pending" / f"{day}.parquet") if path.is_file()]


def _same_price(left: float, right: float) -> bool:
    return abs(Decimal(str(left)) - Decimal(str(right))) < Decimal("0.0001")


def reference_auction(close_day: str, quotes: dict) -> tuple[dict[str, int], dict[str, str], dict[str, str]]:
    if not close_day:
        return {}, {}, {}
    frames = [pd.read_parquet(path) for path in _auction_files(close_day)]
    if not frames:
        return {}, {}, {}
    tape = pd.concat(frames, ignore_index=True)
    tape = tape.loc[tape.day.eq(close_day) & tape.source.eq("tdx")]
    observed = tape.loc[tape.time.eq("09:25"), ["code", "price", "auction_lots"]].drop_duplicates()
    later = tape.loc[tape.time.gt("09:25") & tape.auction_lots.isna(), ["code", "time"]].drop_duplicates()
    observed_codes = set(observed.code)
    first = {code: clock for code, clock in later.groupby("code").time.min().items() if code not in observed_codes}
    issues = {code: "竞价记录冲突" for code in observed.loc[observed.code.duplicated(), "code"]}
    matching = {}
    for row in observed.drop_duplicates("code", keep=False).itertuples():
        quote = quotes.get(row.code, {})
        prices = quote.get("fill_prices", [quote.get("open")])
        executed = "fill_prices" in quote
        if pd.isna(row.price) or row.price <= 0 or any(pd.isna(price) or price <= 0 for price in prices):
            issues[row.code] = "模拟成交价或竞价待核" if executed else "开盘价待核"
        elif executed and not _same_price(min(prices), max(prices)):
            issues[row.code] = "同日模拟成交价不一致"
        elif not all(_same_price(row.price, price) for price in prices):
            issues[row.code] = "竞价与模拟成交价有差异" if executed else "竞价与日线开盘价有差异"
        elif pd.isna(row.auction_lots) or row.auction_lots <= 0 or not float(row.auction_lots).is_integer():
            issues[row.code] = "竞价手数待核"
        else:
            matching[row.code] = int(row.auction_lots) * 100
    return matching, first, issues


def trade_amount(quantity: int | float, rate: float) -> float:
    return float((Decimal(str(quantity)) * Decimal(str(rate))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _finite_number(value) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool) and isfinite(value)


def _valid_fill(row, *, need_fee: bool = True) -> bool:
    ok = (
        row["side"] in ("BUY", "SELL")
        and _finite_number(row["qty"]) and row["qty"] > 0
        and _finite_number(row["price"]) and row["price"] > 0
    )
    if not ok or not need_fee:
        return ok
    return _finite_number(row["fee"]) and row["fee"] >= 0


def _gross(row) -> Decimal:
    return Decimal(str(trade_amount(row["qty"], row["price"])))


def execution_review(fills, *, intraday_cash: float | None = None) -> str:
    invalid = [row for row in fills if not _valid_fill(row)]
    valid = [row for row in fills if _valid_fill(row)]
    timely = [row for row in valid if not row["replay"]]
    historical = [row for row in valid if row["replay"]]
    reports = []
    if intraday_cash is not None:
        reports.append(f"盘中成交后，模拟账户现金为 {intraday_cash:,.2f} 元。摘要中的现金、累计费用和净值将在收盘结算后更新。")
    if invalid:
        reports.append(f"另有 {len(invalid)} 笔异常成交（方向、数量、成交价或费用无效），已从竞价与收支汇总中排除，请核对原账。")
    if historical:
        gross = sum(_gross(row) for row in historical)
        fees = sum(Decimal(str(row["fee"])) for row in historical)
        reports.append(f"原账有 {len(historical)} 笔开盘补算，成交额 {gross:,.2f} 元，费用 {fees:,.2f} 元。"
                       "无法确认在建户后、成交日 09:25 前提交，已从竞价核对中排除。")
    if not timely:
        return "\n".join(reports)
    if historical:
        reports.append("交易现金净额只统计成交日 09:25 前已提交的模拟成交，不含上述补算。")
    latest = max(row["trading_date"] for row in timely)
    today = [row for row in timely if row["trading_date"] == latest]
    buys = sum(_gross(row) + Decimal(str(row["fee"])) for row in today if row["side"] == "BUY")
    proceeds = sum(_gross(row) - Decimal(str(row["fee"])) for row in today if row["side"] == "SELL")
    fees = sum(Decimal(str(row["fee"])) for row in today)
    reports.append(f"{latest} 模拟成交（09:25 前已提交）买入支出 {buys:,.2f} 元，卖出到账 {proceeds:,.2f} 元，"
                   f"交易现金净额 {proceeds - buys:+,.2f} 元。已计费用 {fees:,.2f} 元。")
    reports.extend(_buy_reviews(timely))
    sells = [row for row in timely if row["side"] == "SELL"]
    if sells:
        last_sale = max(row["trading_date"] for row in sells)
        reports.append(_day_review(sells, last_sale, "最近一次", "卖出"))
        if last_sale != latest:
            received = sum(_gross(row) - Decimal(str(row["fee"])) for row in sells if row["trading_date"] == last_sale)
            reports.append(f"{last_sale} 卖出扣费后到账 {received:,.2f} 元。")
    return "\n".join(reports) + "显示量不代表可成交量，模拟收益按原账计算。"


def _buy_reviews(fills) -> list[str]:
    buys = [row for row in fills if _valid_fill(row, need_fee=False) and row["side"] == "BUY"]
    if not buys:
        return []
    days = sorted({row["trading_date"] for row in buys})
    reports = [_day_review(buys, days[0], "首日", "买入")]
    if len(days) > 1:
        reports.append(_day_review(buys, days[-1], "最近一次", "买入"))
    return reports


def first_buy_review(fills) -> str:
    reports = _buy_reviews(fills)
    return "\n".join(reports) + "显示量不代表可买量，模拟收益按原账计算。" if reports else ""


def _day_review(fills, day: str, label: str, side: str) -> str:
    orders = {}
    for row in fills:
        if row["trading_date"] != day:
            continue
        price = row["price"]
        order = orders.setdefault(row["code"], dict(fill_prices=[], qty=0, gross=Decimal(0)))
        order["fill_prices"].append(price)
        order["qty"] += row["qty"]
        order["gross"] += _gross(row)
    volume, first, issues = reference_auction(day, orders)
    amounts = {code: order["gross"] for code, order in orders.items()}
    missing = {code: value for code, value in amounts.items() if code not in volume}
    excess = {code: order["qty"] - volume[code] for code, order in orders.items()
              if code in volume and order["qty"] > volume[code]}
    checked = len(orders) - len(missing)
    total = sum(amounts.values())
    covered = sum(value for code, value in amounts.items() if code in volume)
    share = f"{covered / total:.2%}" if total else "金额待核"
    if missing and share == "100.00%":
        share = "超过 99.99%"
    elif covered and share == "0.00%":
        share = "不足 0.01%"
    text = (f"{day} {label}模拟{side} {len(orders)} 只，按当天 09:25 同价竞价记录核对 {checked} 只。"
            f"{side}额 {total:,.2f} 元，同价记录覆盖 {covered:,.2f} 元（{share}）。")
    if excess:
        excess_amounts = {code: round(extra * orders[code]["gross"] / orders[code]["qty"], 2)
                          for code, extra in excess.items()}
        largest = max(excess_amounts, key=excess_amounts.get)
        text += (f"{len(excess)} 只超量，超出显示量的部分合计 {sum(excess_amounts.values()):,.2f} 元。"
                 f"{largest} 按股或份计，模拟{side} {orders[largest]['qty']:,}，"
                 f"竞价显示 {volume[largest]:,}，多 {excess[largest]:,}。")
        partial = [code for code, shares in excess.items() if code.startswith(("688", "689")) and shares < 100]
        if partial:
            text += f"科创板差额不足一手的有 {'、'.join(sorted(partial))}。分笔只显示整手，无法据此确认超出实际成交量。"
    elif checked:
        text += f"已核对的{side}量均未超过显示量。"
    if missing:
        text += f"{len(missing)} 只缺有效记录，涉及 {sum(missing.values()):,.2f} 元。"
        if not checked and not _auction_files(day):
            text += "当天没有竞价分笔文件。"
        else:
            code = max(missing, key=missing.get)
            reason = f"首笔记录在 {first[code]}" if code in first else issues.get(code, "缺 09:25 记录")
            text += f"{'其中金额最大的是 ' if len(missing) > 1 else ''}{code} {reason}。"
    return text
