# -*- coding: utf-8 -*-
r"""Ballast v4 跨市场无标签 JEPA 大底座：纯标准库直连 Yahoo v8 接口免费拉取全球 7 大板块 25 年日线。

避开 Windows 中文路径下 `curl_cffi` 证书路径报错，采用纯 Python `urllib.request` 并发拉取，幂等增量落盘至
`N:\投资系统\数据\std\global_bars\`：
  1. `us_etfs_daily.parquet`              : 全球 70 只主流宽基/行业/国家/商品/债券 ETF
  2. `sp500_daily.parquet`                : 美股标普 500 完整成分股 (~503 只)
  3. `us_midcap400_daily.parquet`         : 美股标普中盘 400 + 纳斯达克 100 补集 (~420 只)
  4. `us_smallcap600_daily.parquet`       : 美股标普小盘 600 成分股 (~600 只，补齐中小盘波动风格)
  5. `global_ex_us_leaders_daily.parquet` : 欧洲/日本/英国/台湾/韩国/澳洲/中国 ADR 全球龙头 (~130 只)
  6. `global_macro_futures_fx_daily.parquet`: 全球大宗商品期货 + 外汇 + 全球股指 + 美债利率/VIX (~55 标的)
  7. `global_crypto_daily.parquet`        : 全球主流 7×24 数字资产极端波动序列 (16 标的)
  - `manifest.json`                       : 全量清单与行列/日期区间审计
"""
from __future__ import annotations

import argparse
import io
import json
import re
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

GLOBAL_EX_US_LEADERS = [
    # 日本东京核心蓝筹 (.T)
    "7203.T", "6758.T", "6861.T", "8306.T", "9984.T", "9983.T", "8035.T", "6501.T", "4063.T", "6098.T",
    "7974.T", "9432.T", "8058.T", "8001.T", "8031.T", "4519.T", "4568.T", "6367.T", "7267.T", "8766.T",
    "6902.T", "6954.T", "6981.T", "7741.T", "6273.T", "4502.T", "3382.T", "9020.T", "5108.T", "2914.T",
    # 欧洲 / 英国 / 瑞士核心龙头
    "ASML.AS", "MC.PA", "OR.PA", "SU.PA", "AIR.PA", "SAN.PA", "TTE.PA", "BNP.PA", "AI.PA", "RMS.PA",
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "MUV2.DE", "MBG.DE", "BMW.DE", "BAS.DE", "IFX.DE", "ADS.DE",
    "NESN.SW", "ROG.SW", "NOVN.SW", "UBSG.SW", "ABBN.SW", "ZURN.SW", "CFR.SW",
    "SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "BP.L", "RIO.L", "GSK.L", "DGE.L", "BATS.L", "GLEN.L", "REL.L", "LSEG.L",
    "NOVO-B.CO", "ORSTED.CO", "INVE-B.ST", "VOLV-B.ST", "ERIC-B.ST", "SAN.MC", "IBE.MC", "ITX.MC", "ENEL.MI", "ISP.MI",
    # 台湾 / 韩国 / 印度 / 澳洲 / 加拿大核心龙头
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW", "2303.TW", "3711.TW", "2412.TW", "1301.TW",
    "005930.KS", "000660.KS", "005380.KS", "035420.KS", "051910.KS", "006400.KS", "035720.KS", "105560.KS", "005490.KS", "012330.KS",
    "BHP.AX", "CBA.AX", "CSL.AX", "NAB.AX", "WBC.AX", "ANZ.AX", "WES.AX", "MQG.AX", "FMG.AX", "WDS.AX",
    "RY.TO", "TD.TO", "SHOP.TO", "ENB.TO", "CNR.TO", "CP.TO", "BMO.TO", "BNS.TO", "CNQ.TO", "SU.TO",
    # 中概/新兴市场美股核心 ADR
    "TSM", "BABA", "PDD", "JD", "BIDU", "NTES", "TCOM", "LI", "NIO", "XPEV", "BILI", "BEKE", "ZTO", "YUMC", "TME",
    "SONY", "TM", "NVO", "SAP", "ASML", "UL", "BP", "RIO", "BHP", "VALE", "PBR", "ITUB", "INFY", "HDB", "IBN", "MELI", "NU", "SE",
]

GLOBAL_MACRO_FUTURES_FX = [
    # 全球核心大宗商品期货
    "GC=F", "SI=F", "PL=F", "PA=F", "HG=F", "CL=F", "BZ=F", "NG=F", "RB=F", "HO=F",
    "ZC=F", "ZS=F", "ZW=F", "KC=F", "SB=F", "CT=F", "CC=F", "LE=F", "HE=F",
    # 全球外汇与美元指数
    "DX-Y.NYB", "EURUSD=X", "JPY=X", "GBPUSD=X", "CNY=X", "HKD=X", "AUDUSD=X", "CAD=X", "CHF=X", "KRW=X", "TWD=X", "INR=X", "MXN=X", "BRL=X",
    # 全球核心股指
    "^GSPC", "^NDX", "^DJI", "^RUT", "^N225", "^HSI", "^GDAXI", "^FTSE", "^FCHI", "^STOXX50E", "^KS11", "^TWII", "^AXJO", "^BSESN", "^BVSP", "^GSPTSE",
    # 利率与恐慌波动率
    "^VIX", "^VXN", "^TNX", "^TYX", "^FVX", "^IRX",
]

GLOBAL_CRYPTO = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "AVAX-USD",
    "DOT-USD", "LINK-USD", "LTC-USD", "BCH-USD", "TRX-USD", "ATOM-USD", "UNI7083-USD", "XLM-USD",
]


def _parse_wiki_symbols(url: str, col_candidates: tuple[str, ...] = ("Symbol", "Ticker"), table_idx: int = 0) -> list[str]:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=18) as r:
            html = r.read().decode("utf-8", errors="replace")
        try:
            tables = pd.read_html(io.StringIO(html))
            for idx_try in (table_idx, 0, 1, 2, 3, 4):
                if idx_try >= len(tables):
                    continue
                t = tables[idx_try]
                for col in col_candidates:
                    if col in t.columns:
                        syms = [str(s).strip().replace(".", "-") for s in t[col].dropna().tolist()]
                        syms = sorted(set(s for s in syms if s and len(s) <= 8 and re.match(r"^[A-Z0-9\-]+$", s)))
                        if len(syms) >= 80:
                            return syms
        except Exception:
            m_tbl = re.search(r'<table[^>]*id="constituents"[^>]*>(.*?)</table>', html, re.S)
            body = m_tbl.group(1) if m_tbl else html
            syms = [s.strip().replace(".", "-") for s in re.findall(r'<tr>\s*<td><a[^>]*>([A-Z0-9.\-]+)</a>', body)]
            syms = sorted(set(s for s in syms if s and len(s) <= 8))
            if len(syms) >= 80:
                return syms
    except Exception as e:
        print(f"  [warn] Wiki parse failed for {url}: {e}", flush=True)
    return []


def get_sp500_tickers() -> list[str]:
    syms = _parse_wiki_symbols("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ("Symbol",), 0)
    if len(syms) >= 450:
        return syms
    return [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "AVGO", "LLY",
        "JPM", "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "NFLX",
    ]


def get_us_midcap_and_ndx_tickers(exclude: set[str]) -> list[str]:
    mid = _parse_wiki_symbols("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", ("Symbol", "Ticker symbol"), 0)
    ndx = _parse_wiki_symbols("https://en.wikipedia.org/wiki/Nasdaq-100", ("Ticker", "Symbol"), 4)
    merged = sorted(set(mid + ndx) - exclude)
    return merged


def get_us_smallcap600_tickers(exclude: set[str]) -> list[str]:
    sml = _parse_wiki_symbols("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", ("Symbol", "Ticker symbol"), 0)
    return sorted(set(sml) - exclude)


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


def fetch_group(tickers: list[str], market: str, workers: int = 10) -> tuple[pd.DataFrame, list[str]]:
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
                print(f"  [{market:18s}] {done:4d}/{len(tickers):4d} ok={len(frames):4d} fail={len(failed)}", flush=True)
    if not frames:
        return pd.DataFrame(), failed
    out = pd.concat(frames, ignore_index=True).sort_values(["symbol", "trading_date"]).reset_index(drop=True)
    return out, failed


def _summarize_parquet(path: Path, failed: list[str] | None = None) -> dict:
    df = pd.read_parquet(path, columns=["symbol", "trading_date"])
    return {
        "path": str(path),
        "rows": int(len(df)),
        "symbols": int(df["symbol"].nunique()),
        "failed_count": len(failed) if failed is not None else 0,
        "failed_sample": (failed or [])[:15],
        "min_date": str(pd.Timestamp(df["trading_date"].min()).date()),
        "max_date": str(pd.Timestamp(df["trading_date"].max()).date()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-new", action="store_true", help="跳过已存在且非空的 parquet，仅拉新增板块")
    args = parser.parse_args()

    t0 = time.time()
    print("=== Ballast v4+: 全球 7 大市场 25 年日线大基座扩充 ===", flush=True)
    manifest_p = OUT_DIR / "manifest.json"
    manifest: dict = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}

    def run_bucket(key: str, filename: str, market: str, tickers: list[str], workers: int = 10) -> None:
        out_p = OUT_DIR / filename
        if args.only_new and out_p.is_file() and out_p.stat().st_size > 10_000:
            info = _summarize_parquet(out_p)
            manifest[key] = info
            print(f"  [SKIP existing {key:18s}] rows={info['rows']:9,d} syms={info['symbols']:4d}", flush=True)
            return
        if not tickers:
            print(f"  [WARN empty tickers for {key}]", flush=True)
            return
        df, fail = fetch_group(tickers, market, workers=workers)
        if df.empty:
            return
        df.to_parquet(out_p, index=False)
        info = _summarize_parquet(out_p, fail)
        manifest[key] = info
        print(f"  WROTE {out_p.name}: rows={info['rows']:9,d}, syms={info['symbols']:4d}, {info['min_date']} ~ {info['max_date']}", flush=True)

    run_bucket("us_etfs", "us_etfs_daily.parquet", "US_ETF", GLOBAL_ETFS, workers=10)

    sp500 = get_sp500_tickers()
    run_bucket("sp500", "sp500_daily.parquet", "US_SP500", sp500, workers=10)
    seen_us = set(sp500)

    mid_ndx = get_us_midcap_and_ndx_tickers(seen_us)
    print(f"  US MidCap400 + NDX100 extra list: {len(mid_ndx)} symbols", flush=True)
    run_bucket("us_midcap400", "us_midcap400_daily.parquet", "US_MID400", mid_ndx, workers=10)
    seen_us.update(mid_ndx)

    sml600 = get_us_smallcap600_tickers(seen_us)
    print(f"  US SmallCap600 extra list: {len(sml600)} symbols", flush=True)
    run_bucket("us_smallcap600", "us_smallcap600_daily.parquet", "US_SML600", sml600, workers=10)

    ex_us = sorted(set(GLOBAL_EX_US_LEADERS) - seen_us)
    run_bucket("global_ex_us", "global_ex_us_leaders_daily.parquet", "EX_US_LEAD", ex_us, workers=10)
    run_bucket("global_macro", "global_macro_futures_fx_daily.parquet", "GLOBAL_MACRO", sorted(set(GLOBAL_MACRO_FUTURES_FX)), workers=8)
    run_bucket("global_crypto", "global_crypto_daily.parquet", "GLOBAL_CRYPTO", sorted(set(GLOBAL_CRYPTO)), workers=8)

    tot_rows = sum(int(v.get("rows", 0)) for k, v in manifest.items() if isinstance(v, dict) and "rows" in v)
    tot_syms = sum(int(v.get("symbols", 0)) for k, v in manifest.items() if isinstance(v, dict) and "symbols" in v)
    manifest["updated_at"] = datetime.now(BJ).isoformat(timespec="seconds")
    manifest["total_rows"] = tot_rows
    manifest["total_symbols"] = tot_syms
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time()-t0:.1f}s | total_symbols={tot_syms:,d}, total_rows={tot_rows:,d} -> {manifest_p}", flush=True)


if __name__ == "__main__":
    main()
