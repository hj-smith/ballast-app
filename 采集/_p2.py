import sys, requests, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
hdrs={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36","Referer":"https://quote.eastmoney.com/"}
tests=[
 ("kline-1m","https://push2his.eastmoney.com/api/qt/stock/kline/get",{"secid":"1.600000","ut":"fa5fd1943c7b386f172d6893dbfba10b","fields1":"f1,f2,f3,f4,f5,f6","fields2":"f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61","klt":"1","fqt":"0","beg":"0","end":"20500101","lmt":"100000"}),
 ("clist","https://push2.eastmoney.com/api/qt/clist/get",{"pn":"1","pz":"5","po":"1","np":"1","ut":"bd1d9ddb04089700cf9c27f6f7426281","fltt":"2","invt":"2","fid":"f3","fs":"m:0+t:6","fields":"f12,f14"}),
]
for name,url,params in tests:
    for i in range(2):
        try:
            r=requests.get(url,params=params,headers=hdrs,timeout=30)
            print(name,"status",r.status_code,"len",len(r.content))
            print("   head:",r.text[:200].replace("\n"," "))
            break
        except Exception as e:
            print(name,"FAIL",type(e).__name__,str(e)[:150]); time.sleep(3)
    time.sleep(5)
