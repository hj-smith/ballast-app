import sys, time, traceback
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import akshare as ak
def t(name, fn):
    st=time.time()
    try:
        df=fn()
        print(f"[OK] {name} rows={len(df)} cols={list(df.columns)[:12]} {time.time()-st:.1f}s")
        print(df.head(2).to_string()[:500])
        print(df.tail(1).to_string()[:300])
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    time.sleep(1.2)
t("sina 1m", lambda: ak.stock_zh_a_minute(symbol="sh600000", period="1", adjust=""))
t("em 1m", lambda: ak.stock_zh_a_hist_min_em(symbol="600000", start_date="2019-01-01 09:30:00", end_date="2026-11-17 15:00:00", period="1", adjust=""))
t("fund_flow_individual_hist_em", lambda: ak.stock_fund_flow_individual_hist_em(stock="600000", market="sh"))
t("stock_value_em", lambda: ak.stock_value_em(symbol="600000"))
t("spot_tx", lambda: ak.stock_zh_a_spot_tx())
