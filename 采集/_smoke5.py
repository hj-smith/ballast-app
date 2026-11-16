import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from mootdx.quotes import Quotes
hosts=[("119.147.212.81",7709),("124.71.187.122",7709),("110.41.147.114",7709),("123.125.108.14",7709),("180.153.18.170",7709)]
for h,p in hosts:
    try:
        c = Quotes.factory(market='std', multithread=False, heartbeat=False, server=(h,p))
        raw = c.client.get_security_bars(9, 1, '600000', 0, 5)
        print(h, "bars:", len(raw) if raw else 0)
    except Exception as e:
        print(h, "FAIL", type(e).__name__, str(e)[:80])
