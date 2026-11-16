import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import akshare as ak
for s in ['801010','801010.SI','801016','850111.SI']:
    for fn,nm in [(ak.index_component_sw,'component_sw')]:
        try:
            df=fn(symbol=s); print(f"{nm}({s}) rows={len(df)} cols={list(df.columns)}")
            if len(df): print("   ", df.head(2).astype(str).to_dict('records'))
        except Exception as e:
            print(f"{nm}({s}) FAIL {type(e).__name__}: {str(e)[:120]}")
    time.sleep(1.5)
try:
    df=ak.index_third_cons_sw(symbol='850111.SI'); print("third_cons rows=",len(df), list(df.columns))
except Exception as e: print("third_cons FAIL", type(e).__name__, str(e)[:150])
