from __future__ import annotations

import pandas as pd

from invest.platform.runtime import paths


def reference_auction(close_day: str, quotes: dict) -> tuple[dict[str, int], dict[str, str], dict[str, str]]:
    if not close_day:
        return {}, {}, {}
    root = paths.STD_ROOT / "opening_auction"
    sources = [root / f"{close_day}.parquet", root / "pending" / f"{close_day}.parquet"]
    frames = [pd.read_parquet(path) for path in sources if path.is_file()]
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
        opening = quotes.get(row.code, {}).get("open")
        if pd.isna(opening) or opening <= 0 or pd.isna(row.price) or row.price <= 0:
            issues[row.code] = "开盘价待核"
        elif round(abs(row.price - opening), 10) >= .0001:
            issues[row.code] = "竞价与日线开盘价有差异"
        elif pd.isna(row.auction_lots) or row.auction_lots <= 0 or not float(row.auction_lots).is_integer():
            issues[row.code] = "竞价手数待核"
        else:
            matching[row.code] = int(row.auction_lots) * 100
    return matching, first, issues


def first_buy_review(fills) -> str:
    buys = [row for row in fills if row["side"] == "BUY"]
    if not buys:
        return ""
    day = min(row["trading_date"] for row in buys)
    orders = {}
    for row in buys:
        if row["trading_date"] != day:
            continue
        price = row["price"]
        order = orders.setdefault(row["code"], dict(open=price, qty=0, amount=0.))
        order["qty"] += row["qty"]
        order["amount"] += round(row["qty"] * price, 2)
        if order["open"] != price:
            order["open"] = None
    volume, first, issues = reference_auction(day, orders)
    missing = {code: order["amount"] for code, order in orders.items() if code not in volume}
    excess = {code: order["qty"] - volume[code] for code, order in orders.items()
              if code in volume and order["qty"] > volume[code]}
    checked = len(orders) - len(missing)
    text = f"{day} 首日模拟买入 {len(orders)} 只，按当天 09:25 同价竞价记录核对 {checked} 只。"
    if excess:
        amounts = {code: extra * orders[code]["open"] for code, extra in excess.items()}
        largest = max(amounts, key=amounts.get)
        text += (f"{len(excess)} 只超量，超出显示量的部分合计 {sum(amounts.values()):,.2f} 元。"
                 f"{largest} 按股或份计，模拟买入 {orders[largest]['qty']:,}，"
                 f"竞价显示 {volume[largest]:,}，多 {excess[largest]:,}。")
    elif checked:
        text += "已核对的买入量均未超过显示量。"
    if missing:
        text += f"{len(missing)} 只缺有效记录，涉及 {sum(missing.values()):,.2f} 元。"
        if checked or len(missing) == 1:
            code = max(missing, key=missing.get)
            reason = f"首笔记录在 {first[code]}" if code in first else issues.get(code, "缺 09:25 记录")
            text += f"{'其中金额最大的是 ' if len(missing) > 1 else ''}{code} {reason}。"
    return text + "显示量不代表可买量，模拟收益按原账计算。"
