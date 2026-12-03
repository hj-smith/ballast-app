"""个股/ETF 资讯新闻采集（修复 ETF 空结果 KeyError 与 BoringSSL 偶发断连）。

根因：
1) 东财 `search-api-web.eastmoney.com` 对无新闻的 ETF 返回空列表，导致 AKShare `stock_news_em`
   内部构造 DataFrame 时报 `KeyError: 'code'`；
2) `curl_cffi` BoringSSL 偶发 `curl: (35) SSL_connect: Connection closed abruptly`；
先调 `ak.stock_news_em`（捕获空结果 `KeyError` 返回空表），遇到 SSL/连接异常时退避重试并用标准 `requests` 兜底。
"""
from __future__ import annotations

import json
import time

import akshare as ak
import pandas as pd
import requests

SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://so.eastmoney.com/",
}
NEWS_COLUMNS = ["关键词", "新闻标题", "新闻内容", "发布时间", "文章来源", "新闻链接"]


def _fetch_via_requests(symbol: str) -> pd.DataFrame:
    param = {
        "uid": "",
        "keyword": symbol,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "default",
                "sort": "default",
                "pageIndex": 1,
                "pageSize": 10,
                "preTag": "<em>",
                "postTag": "</em>",
            }
        },
    }
    ts = int(time.time() * 1000)
    params = {
        "cb": f"jQuery35101792940631092459_{ts}",
        "param": json.dumps(param, ensure_ascii=False),
        "_": str(ts + 11),
    }
    r = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=25)
    r.raise_for_status()
    text = r.text.strip()
    if text.startswith("{"):
        payload = json.loads(text)
    else:
        payload = json.loads(text[text.index("(") + 1: text.rindex(")")])
    items = ((payload.get("result") or {}).get("cmsArticleWebOld")) or []
    if not items:
        return pd.DataFrame(columns=NEWS_COLUMNS)
    rows = []
    for it in items:
        rows.append({
            "关键词": symbol,
            "新闻标题": str(it.get("title", "")).replace("<em>", "").replace("</em>", ""),
            "新闻内容": str(it.get("content", "")).replace("<em>", "").replace("</em>", ""),
            "发布时间": it.get("date", ""),
            "文章来源": it.get("mediaName", ""),
            "新闻链接": it.get("url", ""),
        })
    return pd.DataFrame(rows, columns=NEWS_COLUMNS)


def fetch_stock_news(symbol: str) -> pd.DataFrame:
    """抓取单只证券近期新闻；无新闻时返回空 DataFrame，网络闪断自动重试并切 requests 兜底。"""
    last = None
    for i in range(3):
        try:
            if i == 0:
                try:
                    return ak.stock_news_em(symbol=symbol)
                except KeyError:
                    # 无新闻的 ETF 东财返回空列表，akshare 内部取 'code' 列抛 KeyError
                    return pd.DataFrame(columns=NEWS_COLUMNS)
            return _fetch_via_requests(symbol)
        except Exception as exc:
            last = exc
            if i < 2:
                time.sleep(2.0 * (i + 1))
    raise last


def run(ctx) -> None:
    from . import jobs

    ctx.detail["http_interval_seconds"] = ctx.config.eastmoney_interval_seconds
    timeouts = 0  # 连续超时 5 只 = 新闻接口本轮连不上，剩下的不再每只空等 1 分钟

    def fetch(code):
        nonlocal timeouts
        if timeouts >= 5:
            raise RuntimeError("东财新闻接口本轮连续超时，跳过")
        try:
            frame = fetch_stock_news(code)
        except Exception as exc:
            timeouts = timeouts + 1 if "timed out" in str(exc).lower() or "Timeout" in type(exc).__name__ else 0
            raise
        timeouts = 0
        return frame

    for row in jobs._rotation(ctx).itertuples():
        ctx.item(row.code, "eastmoney", "stock_news_em", lambda c=row.code: fetch(c), {"symbol": row.code})
