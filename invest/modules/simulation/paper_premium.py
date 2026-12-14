from decimal import Decimal, ROUND_HALF_UP
from itertools import groupby

from invest.modules.data.etf_premium import CROSS_BORDER_ETFS
from invest.modules.portfolio.rebalance_diff import fetch_market_snapshots


def _amount(quantity, change):
    return (quantity * change).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _impact(quantity, change):
    if quantity is None:
        return "份额待定"
    if quantity == 0:
        return "0 份"
    return f"{quantity:,} 份（{_amount(quantity, change):+,.2f} 元）"


def premium_review(positions, pending_orders, db_path=None) -> str:
    held = {row["code"]: int(row["qty"]) for row in positions}
    codes = CROSS_BORDER_ETFS.intersection(held.keys() | {row["code"] for row in pending_orders})
    if not codes:
        return ""
    quotes, market_day = fetch_market_snapshots(codes, db_path=db_path)
    lines = []
    impacts = []
    for code in sorted(codes):
        quote = quotes.get(code, {})
        day = quote.get("nav_date")
        premium = quote.get("premium")
        close = quote.get("close")
        prefix = ""
        if premium is None:
            premium = quote.get("historical_premium")
            close = quote.get("historical_close")
            if premium is None:
                lines.append(f"{code} 缺少同日收盘价或单位净值，折溢价未知。")
                continue
            latest = market_day if market_day and market_day > day else "最新"
            prefix = f"{latest} 折溢价未知，历史参考为 "
        price = Decimal(str(close))
        change = Decimal(str(quote["unit_nav"])) - price
        quantity = held.get(code, 0)
        amounts = [f"现持 {_impact(quantity, change)}"]
        orders = [row for row in pending_orders if row["code"] == code]
        for exec_day, batch in groupby(orders, key=lambda row: row["exec_day"]):
            for order in batch:
                filled = order["projected_qty"]
                if filled is None:
                    quantity = None
                    break
                quantity += filled if order["side"] == "BUY" else -filled
            amounts.append(f"{exec_day} 待单预计成交后 {_impact(quantity, change)}")
            if quantity is None:
                break
        if quantity is not None:
            impacts.append((day, _amount(held.get(code, 0), change), _amount(quantity, change)))
        spread = f"溢价 {premium:.2%}" if premium > 0 else f"折价 {-premium:.2%}" if premium < 0 else "平价"
        lines.append(f"{code} {prefix}{day} 收盘{spread}，回到净值的价格变化 {change / price:+.2%}。"
                     + "，".join(amounts) + "。")
    if len(impacts) == len(codes) > 1 and len({item[0] for item in impacts}) == 1:
        total = f"按 {impacts[0][0]} 收盘试算，现持合计 {sum(item[1] for item in impacts):+,.2f} 元"
        if any(row["code"] in codes for row in pending_orders):
            total += f"，待单预计成交后合计 {sum(item[2] for item in impacts):+,.2f} 元"
        lines.insert(0, total + "。")
    return "跨境基金从收盘价回到同日单位净值的市值变化（未扣费，不计入模拟盈亏）\n" + "\n".join(lines)
