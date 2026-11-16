import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
try:
    from mootdx.quotes import Quotes
    c = Quotes.factory(market='std', multithread=False, heartbeat=False)
    for freq,name in [(8,'1min'),(0,'5min'),(4,'daily')]:
        st=time.time()
        try:
            df = c.bars(symbol='600000', frequency=freq, offset=30000)
            print(f"[OK] tdx {name} rows={len(df)} {time.time()-st:.1f}s")
            print(df.index[:2].tolist(), df.index[-1])
            print(df.head(1).to_string()[:300])
        except Exception as e:
            print(f"[FAIL] tdx {name}: {type(e).__name__}: {e}")
        time.sleep(1)
except Exception as e:
    print("[FAIL] mootdx init:", type(e).__name__, e)
