from __future__ import annotations

import pandas as pd

from invest.platform.runtime import paths


def _auction_files(day: str):
    root = paths.STD_ROOT / "opening_auction"
    return [path for path in (root / f"{day}.parquet", root / "pending" / f"{day}.parquet") if path.is_file()]


def _same_price(left: float, right: float) -> bool:
    return round(abs(left - right), 10) < .0001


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


def first_buy_review(fills) -> str:
    buys = [row for row in fills if row["side"] == "BUY"]
    if not buys:
        return ""
    days = sorted({row["trading_date"] for row in buys})
    reports = [_buy_day_review(buys, days[0], "首日")]
    if len(days) > 1:
        reports.append(_buy_day_review(buys, days[-1], "最近一次"))
    return "\n".join(reports) + "显示量不代表可买量，模拟收益按原账计算。"


def _buy_day_review(buys, day: str, label: str) -> str:
    orders = {}
    for row in buys:
        if row["trading_date"] != day:
            continue
        price = row["price"]
        order = orders.setdefault(row["code"], dict(fill_prices=[], qty=0, gross=0.))
        order["fill_prices"].append(price)
        order["qty"] += row["qty"]
        order["gross"] += row["qty"] * price
    volume, first, issues = reference_auction(day, orders)
    amounts = {code: round(order["gross"], 2) for code, order in orders.items()}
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
    text = (f"{day} {label}模拟买入 {len(orders)} 只，按当天 09:25 同价竞价记录核对 {checked} 只。"
            f"买入额 {total:,.2f} 元，同价记录覆盖 {covered:,.2f} 元（{share}）。")
    if excess:
        excess_amounts = {code: round(extra * orders[code]["gross"] / orders[code]["qty"], 2)
                          for code, extra in excess.items()}
        largest = max(excess_amounts, key=excess_amounts.get)
        text += (f"{len(excess)} 只超量，超出显示量的部分合计 {sum(excess_amounts.values()):,.2f} 元。"
                 f"{largest} 按股或份计，模拟买入 {orders[largest]['qty']:,}，"
                 f"竞价显示 {volume[largest]:,}，多 {excess[largest]:,}。")
        if largest.startswith(("688", "689")) and excess[largest] < 100:
            text += "这笔科创板差额不足一手，分笔只显示整手，无法据此确认超出实际成交量。"
    elif checked:
        text += "已核对的买入量均未超过显示量。"
    if missing:
        text += f"{len(missing)} 只缺有效记录，涉及 {sum(missing.values()):,.2f} 元。"
        if not checked and not _auction_files(day):
            text += "当天没有竞价分笔文件。"
        else:
            code = max(missing, key=missing.get)
            reason = f"首笔记录在 {first[code]}" if code in first else issues.get(code, "缺 09:25 记录")
            text += f"{'其中金额最大的是 ' if len(missing) > 1 else ''}{code} {reason}。"
    return text
