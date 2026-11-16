import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from mootdx.quotes import Quotes
c = Quotes.factory(market='std', multithread=False, heartbeat=False)
q = c.quotes(symbol=['600000'])
print("quotes rows:", len(q) if q is not None else None)
if q is not None and len(q): print(q[['code','price','last_close']].to_string())
raw = c.client.get_security_bars(9, 1, '600000', 0, 10)
print("raw bars:", type(raw), len(raw) if raw else raw)
raw2 = c.client.get_security_bars(8, 1, '600000', 0, 10)
print("raw 1min:", type(raw2), len(raw2) if raw2 else raw2)
