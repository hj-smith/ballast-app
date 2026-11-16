import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import akshare as ak
def show(name, fn):
    try:
        df = fn()
        print(f"== {name} rows={len(df)}")
        print("   cols:", list(df.columns))
        if len(df): print("   head:", df.head(2).astype(str).to_dict('records'))
    except Exception as e:
        print(f"== {name} FAIL {type(e).__name__}: {e}")
    time.sleep(1.5)
show("szse margin 20200102", lambda: ak.stock_margin_detail_szse(date="20200102"))
show("lhb 20150105", lambda: ak.stock_lhb_detail_em(start_date="20150105", end_date="20150130"))
show("gdhs 20150630", lambda: ak.stock_zh_a_gdhs(symbol="20150630"))
show("cninfo 2015Q1", lambda: ak.stock_zh_a_disclosure_report_cninfo(symbol="600000", market="沪深京", start_date="20150101", end_date="20150331"))
show("notice 2000", lambda: ak.stock_notice_report(symbol="全部", date="20000104"))
show("sw 801001", lambda: ak.index_component_sw(symbol="801001"))
