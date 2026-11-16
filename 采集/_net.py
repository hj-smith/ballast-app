import sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import requests
hdrs={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
for name,url,params in [
  ("sw_clf_hist","https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls",None),
  ("zygc","https://emweb.securities.eastmoney.com/PC_HSF10/BusinessAnalysis/PageAjax",{"code":"SH600519"}),
]:
    for attempt in range(3):
        try:
            r=requests.get(url, params=params, headers=hdrs, timeout=45, verify=False)
            print(name, attempt, "status", r.status_code, "bytes", len(r.content), r.headers.get('Content-Type'))
            open(f"_dl_{name}.bin","wb").write(r.content)
            break
        except Exception as e:
            print(name, attempt, "FAIL", type(e).__name__, str(e)[:120])
            time.sleep(5)
