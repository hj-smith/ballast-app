import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import akshare as ak
for name, fn in [("first_info", ak.index_first_info_sw), ("second_info", ak.index_second_info_sw), ("third_info", ak.index_third_info_sw)]:
    try:
        df = fn(); print(f"== {name} rows={len(df)} cols={list(df.columns)}")
        print(df.head(3).astype(str).to_string()[:400])
    except Exception as e:
        print(f"== {name} FAIL {type(e).__name__}: {str(e)[:150]}")
    time.sleep(1.5)
