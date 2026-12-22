# -*- coding: utf-8 -*-
r"""Ballast v4 跨市场无标签 JEPA 大底座：纯标准库直连 Yahoo v8 接口免费拉取全球主流 ETF + 标普 500 成分股 25 年日线。

避开 Windows 中文路径下 `curl_cffi` 证书路径报错，采用纯 Python `urllib.request` 并发拉取，幂等增量落盘：
  - `N:\投资系统\数据\std\global_bars\us_etfs_daily.parquet`
  - `N:\投资系统\数据\std\global_bars\sp500_daily.parquet`
  - `N:\投资系统\数据\std\global_bars\manifest.json`
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

BJ = timezone(timedelta(hours=8))
OUT_DIR = Path(r"N:\投资系统\数据\std\global_bars")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

GLOBAL_ETFS = [
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "VUG", "VTV", "MTUM", "QUAL", "USMV", "VLUE",
    "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "SMH", "SOXX", "IGV", "IBB", "XBI", "KRE", "XOP", "OIH", "XHB", "ITA", "ARKK",
    "FXI", "MCHI", "KWEB", "ASHR", "EWH", "EWJ", "EWY", "EWT", "INDA", "EWG", "EWU", "EWQ", "EWC", "EWA", "EWZ", "EEM", "VEA", "ACWI",
    "GLD", "SLV", "GDX", "USO", "UNG", "DBC", "DBA", "COPX", "CPER",
    "TLT", "IEF", "SHY", "TIP", "LQD", "HYG", "EMB", "AGG", "UUP",
]


def get_sp500_tickers() -> list[str]:
    try:
        import io
        import re
        req = urllib.request.Request("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as r:
            html = r.read().decode("utf-8", errors="replace")
        # 优先用 pandas.read_html(StringIO)，无 lxml 时退回轻量正则解析 constituents 表
        try:
            tables = pd.read_html(io.StringIO(html))
            syms = [str(s).strip().replace(".", "-") for s in tables[0]["Symbol"].dropna().tolist()]
        except Exception:
            m_tbl = re.search(r'<table[^>]*id="constituents"[^>]*>(.*?)</table>', html, re.S)
            body = m_tbl.group(1) if m_tbl else html
            syms = [s.strip().replace(".", "-") for s in re.findall(r'<tr>\s*<td><a[^>]*>([A-Z0-9.\-]+)</a>', body)]
        syms = sorted(set(s for s in syms if s and len(s) <= 8))
        if len(syms) >= 450:
            return syms
    except Exception as e:
        print(f"  [warn] Wikipedia list failed ({e}), using fallback 100 list", flush=True)
    return [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "AVGO", "LLY",
        "JPM", "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "NFLX",
        "WMT", "ABBV", "BAC", "CRM", "ORCL", "CVX", "KO", "MRK", "AMD", "PEP",
        "ACN", "TMO", "LIN", "ADBE", "CSCO", "WFC", "MCD", "ABT", "GE", "DIS",
        "QCOM", "INTU", "TXN", "IBM", "CAT", "VZ", "NOW", "ISRG", "AMAT", "PM",
        "GS", "MS", "BLK", "AXP", "SPGI", "RTX", "LOW", "HON", "UNP", "BKNG",
        "T", "PFE", "AMGN", "NEE", "COP", "SYK", "ETN", "TJX", "LMT", "VRTX",
        "DE", "UPS", "SCHW", "C", "BA", "GILD", "MDT", "ADI", "LRCX", "KLAC",
        "MU", "PANW", "SNPS", "CDNS", "REGN", "BSX", "CI", "ELV", "CB", "MMC",
        "PLD", "AMT", "SO", "DUK", "SLB", "EOG", "FCX", "NEM", "SBUX", "NKE",
    ]


def fetch_one_yahoo(sym: str, market: str, range_str: str = "25y") -> pd.DataFrame | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range={range_str}&interval=1d"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as r:
                doc = json.loads(r.read().decode("utf-8", errors="replace"))
            res = (doc.get("chart") or {}).get("result") or []
            if not res:
                return None
            item = res[0]
            ts = item.get("timestamp") or []
            if not ts:
                return None
            q = ((item.get("indicators") or {}).get("quote") or [{}])[0]
            adj_l = ((item.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")
            o = q.get("open")
            h = q.get("high")
            l = q.get("low")
            c = q.get("close")
            v = q.get("volume")
            if not c:
                return None
            adj = adj_l if (adj_l and len(adj_l) == len(c)) else c
            dates = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
            df = pd.DataFrame({
                "symbol": sym,
                "market": market,
                "trading_date": dates,
                "open": np.asarray(pd.to_numeric(o, errors="coerce"), dtype=np.float32),
                "high": np.asarray(pd.to_numeric(h, errors="coerce"), dtype=np.float32),
                "low": np.asarray(pd.to_numeric(l, errors="coerce"), dtype=np.float32),
                "close": np.asarray(pd.to_numeric(c, errors="coerce"), dtype=np.float32),
                "adj_close": np.asarray(pd.to_numeric(adj, errors="coerce"), dtype=np.float32),
                "volume": np.nan_to_num(np.asarray(pd.to_numeric(v, errors="coerce"), dtype=np.float64), nan=0.0),
            })
            df = df.dropna(subset=["open", "high", "low", "close"])
            df = df[(df["close"] > 0) & (df["open"] > 0)].drop_duplicates(subset=["trading_date"], keep="last")
            return df if not df.empty else None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_group(tickers: list[str], market: str, workers: int = 8) -> tuple[pd.DataFrame, list[str]]:
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one_yahoo, sym, market): sym for sym in tickers}
        for f in as_completed(futs):
            sym = futs[f]
            done += 1
            df = f.result()
            if df is not None and len(df) > 0:
                frames.append(df)
            else:
                failed.append(sym)
            if done % 50 == 0 or done == len(tickers):
                print(f"  [{market}] {done}/{len(tickers)} ok={len(frames)} fail={len(failed)}", flush=True)
    if not frames:
        return pd.DataFrame(), failed
    out = pd.concat(frames, ignore_index=True).sort_values(["symbol", "trading_date"]).reset_index(drop=True)
    return out, failed


def main() -> None:
    t0 = time.time()
    print("=== Ballast v4: 直连 Yahoo v8 拉取全球主流 ETF + 标普 500 成分股 25 年日线 ===", flush=True)

    etf_df, etf_fail = fetch_group(GLOBAL_ETFS, "US_ETF", workers=8)
    etf_p = OUT_DIR / "us_etfs_daily.parquet"
    etf_df.to_parquet(etf_p, index=False)
    print(f"  WROTE {etf_p}: rows={len(etf_df):,}, syms={etf_df['symbol'].nunique()}, {etf_df['trading_date'].min().date()} ~ {etf_df['trading_date'].max().date()}", flush=True)

    sp500 = get_sp500_tickers()
    print(f"  S&P 500 ticker list: {len(sp500)} symbols", flush=True)
    sp_df, sp_fail = fetch_group(sp500, "US_SP500", workers=8)
    sp_p = OUT_DIR / "sp500_daily.parquet"
    sp_df.to_parquet(sp_p, index=False)
    print(f"  WROTE {sp_p}: rows={len(sp_df):,}, syms={sp_df['symbol'].nunique()}, {sp_df['trading_date'].min().date()} ~ {sp_df['trading_date'].max().date()}", flush=True)

    manifest = {
        "updated_at": datetime.now(BJ).isoformat(timespec="seconds"),
        "us_etfs": {
            "path": str(etf_p),
            "rows": int(len(etf_df)),
            "symbols": int(etf_df["symbol"].nunique()),
            "failed": etf_fail,
            "min_date": str(etf_df["trading_date"].min().date()),
            "max_date": str(etf_df["trading_date"].max().date()),
        },
        "sp500": {
            "path": str(sp_p),
            "rows": int(len(sp_df)),
            "symbols": int(sp_df["symbol"].nunique()),
            "failed_count": len(sp_fail),
            "failed_sample": sp_fail[:15],
            "min_date": str(sp_df["trading_date"].min().date()),
            "max_date": str(sp_df["trading_date"].max().date()),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.1f}s -> {OUT_DIR / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
