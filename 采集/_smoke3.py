import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from mootdx.quotes import Quotes
c = Quotes.factory(market='std', multithread=False, heartbeat=False)
for off in [10, 400, 800]:
    for freq in [8, 0, 9]:
        try:
            df = c.bars(symbol='600000', frequency=freq, offset=off)
            print(f"off={off} freq={freq} rows={len(df)}", df.index[0] if len(df) else None, df.index[-1] if len(df) else None)
        except Exception as e:
            print(f"off={off} freq={freq} FAIL {type(e).__name__}: {e}")
        time.sleep(0.8)
