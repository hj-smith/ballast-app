"""港股通数据每日增量刷新模块（零东财 push2 依赖）。

负责将 `N:\\投资系统\\数据\\std\\hk_connect\\` 下的官方与核心港股通数据增量刷新到目标交易日：
1. 上交所官方港股通结算汇率 (`sgt_fx.parquet`)
2. 深交所官方港股通标的清单 (`ggt_eligible.parquet`) 与历史调入/调出清单 (`ggt_history.parquet`)
3. 联交所逐日回购公告 (`hk_buybacks_daily.parquet`, EM datacenter RPT_HK_BUYBACK)
4. 南向每日持股占比 (`hk_southbound_daily.parquet`, EM datacenter RPT_MUTUAL_STOCK_HOLDRANKS)
5. 新浪港股通日线 (`hk_daily_raw.parquet` / `hk_daily_hfq.parquet`, 按需增量追平到最新交易日)
"""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd

from invest.platform.runtime.paths import STD_ROOT

HK_ROOT = STD_ROOT / "hk_connect"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _http_json(url: str, timeout: int = 20, retries: int = 3) -> dict:
    urls = [url, "http://" + url[8:]] if url.startswith("https://www.szse.cn/") else [url]
    last_err = None
    for candidate in urls:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(candidate, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
    raise last_err if last_err is not None else RuntimeError("unreachable")


def refresh_sgt_fx(root: Path = HK_ROOT) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    fx = ak.stock_sgt_settlement_exchange_rate_sse()
    fx = fx.rename(columns={
        "适用日期": "trading_date",
        "买入结算汇兑比率": "buy_fx",
        "卖出结算汇兑比率": "sell_fx",
        "货币种类": "currency",
    })
    fx["trading_date"] = pd.to_datetime(fx["trading_date"]).dt.normalize()
    fx["buy_fx"] = pd.to_numeric(fx["buy_fx"], errors="coerce")
    fx["sell_fx"] = pd.to_numeric(fx["sell_fx"], errors="coerce")
    fx["mid_fx"] = 0.5 * (fx["buy_fx"] + fx["sell_fx"])
    fx = fx.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)
    path = root / "sgt_fx.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    fx.to_parquet(tmp, index=False)
    tmp.replace(path)
    return {"rows": int(len(fx)), "latest": fx["trading_date"].max().date().isoformat()}


def _http_bytes(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    urls = [url, "http://" + url[8:]] if url.startswith("https://www.szse.cn/") else [url]
    last_err = None
    for candidate in urls:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(candidate, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read()
            except Exception as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
    raise last_err if last_err is not None else RuntimeError("unreachable")


def refresh_ggt_lists(root: Path = HK_ROOT, force: bool = False) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    p_elig = root / "ggt_eligible.parquet"
    p_hist = root / "ggt_history.parquet"
    today_iso = date.today().isoformat()
    if not force and p_elig.exists() and p_hist.exists():
        existing_elig = pd.read_parquet(p_elig)
        if not existing_elig.empty and str(existing_elig["as_of"].max()) >= today_iso:
            existing_hist = pd.read_parquet(p_hist)
            return {
                "eligible_count": int(len(existing_elig)),
                "history_rows": int(len(existing_hist)),
                "history_latest": existing_hist["effective_date"].max().date().isoformat() if len(existing_hist) else None,
                "skipped": True,
            }
    # 1. Eligible list
    url = "https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&CATALOGID=SGT_GGTBDQD&TABKEY=tab1&random=0.123"
    ggt = pd.read_excel(io.BytesIO(_http_bytes(url, timeout=25, retries=3)), engine="openpyxl")
    ggt = ggt.rename(columns={"证券代码": "code", "中文简称": "name_cn", "英文简称": "name_en"})
    ggt["code"] = ggt["code"].astype(str).str.strip().str.zfill(5)
    ggt["name_cn"] = ggt["name_cn"].astype(str).str.strip()
    ggt["name_en"] = ggt["name_en"].astype(str).str.strip()
    ggt["as_of"] = today_iso
    ggt = ggt.drop_duplicates("code").sort_values("code").reset_index(drop=True)
    ggt.to_parquet(p_elig.with_suffix(".parquet.tmp"), index=False)
    p_elig.with_suffix(".parquet.tmp").replace(p_elig)

    # 2. Historical inclusion/exclusion adjustments (incremental when local history exists)
    existing_hist = pd.read_parquet(p_hist) if p_hist.exists() else pd.DataFrame()
    local_max_dt = (
        pd.to_datetime(existing_hist["effective_date"], errors="coerce").max()
        if not existing_hist.empty
        else pd.NaT
    )

    first_url = "https://www.szse.cn/api/report/ShowReport/data?SHOWTYPE=JSON&CATALOGID=SGT_GGTBDTZ&TABKEY=tab1&PAGENO=1&PAGESIZE=100&random=0.123"
    doc = _http_json(first_url)
    pages = int(doc[0]["metadata"]["pagecount"])
    rows = list(doc[0]["data"])

    need_more_pages = pd.isna(local_max_dt)
    if not need_more_pages and rows:
        p1_dates = pd.to_datetime([r.get("sxrq") for r in rows], errors="coerce")
        if p1_dates.notna().any() and p1_dates.min() > local_max_dt:
            need_more_pages = True

    if need_more_pages:
        for pg in range(2, pages + 1):
            time.sleep(0.5)
            u = f"https://www.szse.cn/api/report/ShowReport/data?SHOWTYPE=JSON&CATALOGID=SGT_GGTBDTZ&TABKEY=tab1&PAGENO={pg}&PAGESIZE=100&random=0.123"
            page_rows = _http_json(u)[0]["data"]
            rows.extend(page_rows)
            if pd.notna(local_max_dt) and page_rows:
                pg_dates = pd.to_datetime([r.get("sxrq") for r in page_rows], errors="coerce")
                if pg_dates.notna().any() and pg_dates.min() <= local_max_dt:
                    break

    hist = pd.DataFrame(rows).rename(columns={
        "zqdm": "code", "zqjc": "name_cn", "zqywjc": "name_en",
        "tznr": "action", "sxrq": "effective_date",
    })
    hist["code"] = hist["code"].astype(str).str.strip().str.zfill(5)
    hist["effective_date"] = pd.to_datetime(hist["effective_date"], errors="coerce").dt.normalize()
    hist["action"] = hist["action"].astype(str).str.strip()
    if not existing_hist.empty:
        hist = pd.concat([existing_hist, hist], ignore_index=True)
    hist = hist.dropna(subset=["effective_date"]).drop_duplicates(["code", "effective_date", "action"]).sort_values(["effective_date", "code"]).reset_index(drop=True)
    hist.to_parquet(p_hist.with_suffix(".parquet.tmp"), index=False)
    p_hist.with_suffix(".parquet.tmp").replace(p_hist)
    return {
        "eligible_count": int(len(ggt)),
        "history_rows": int(len(hist)),
        "history_latest": hist["effective_date"].max().date().isoformat() if len(hist) else None,
    }


def refresh_hk_buybacks_incremental(root: Path = HK_ROOT, lookback_days: int = 10) -> dict:
    path = root / "hk_buybacks_daily.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if len(old):
        old["date"] = pd.to_datetime(old["date"]).dt.normalize()
        since = (old["date"].max() - timedelta(days=lookback_days)).date().isoformat()
    else:
        since = "2014-01-01"
    base = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
    flt = urllib.parse.quote(f"(TRADE_DATE>='{since}')")
    u1 = f"{base}?reportName=RPT_HK_BUYBACK&columns=ALL&filter={flt}&pageSize=500&pageNumber=1&sortColumns=TRADE_DATE&sortTypes=-1&source=F10&client=PC"
    d1 = _http_json(u1)
    if not d1.get("result"):
        return {"rows": int(len(old)), "added": 0, "warning": str(d1.get("message"))}
    pages = int(d1["result"]["pages"])
    rows = list(d1["result"]["data"])
    for pg in range(2, pages + 1):
        u = f"{base}?reportName=RPT_HK_BUYBACK&columns=ALL&filter={flt}&pageSize=500&pageNumber={pg}&sortColumns=TRADE_DATE&sortTypes=-1&source=F10&client=PC"
        rows.extend(_http_json(u)["result"]["data"])
    new_df = pd.DataFrame(rows).rename(columns={
        "SECURITY_CODE": "code", "SECURITY_NAME_ABBR": "name", "TRADE_DATE": "date",
        "AVG_PRICE": "avg_price", "REPO_NUM": "buyback_shares", "REPO_NUM_PCG": "buyback_pct",
        "REPO_AMT": "buyback_amt_hkd", "REPO_PREMIUM": "repo_premium",
    })
    keep = [c for c in ("code", "name", "date", "avg_price", "buyback_shares", "buyback_pct", "buyback_amt_hkd", "repo_premium") if c in new_df.columns]
    new_df = new_df[keep].copy()
    new_df["code"] = new_df["code"].astype(str).str.strip().str.zfill(5)
    new_df["date"] = pd.to_datetime(new_df["date"], errors="coerce").dt.normalize()
    for c in ("avg_price", "buyback_shares", "buyback_pct", "buyback_amt_hkd", "repo_premium"):
        if c in new_df.columns:
            new_df[c] = pd.to_numeric(new_df[c], errors="coerce")
    comb = pd.concat([old.reindex(columns=keep) if len(old) else pd.DataFrame(), new_df], ignore_index=True)
    comb = comb.dropna(subset=["date"]).drop_duplicates(["code", "date", "buyback_shares"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)
    comb.to_parquet(path.with_suffix(".parquet.tmp"), index=False)
    path.with_suffix(".parquet.tmp").replace(path)
    return {
        "rows": int(len(comb)),
        "added": int(len(comb) - len(old)),
        "latest": comb["date"].max().date().isoformat() if len(comb) else None,
    }


def refresh_southbound_incremental(root: Path = HK_ROOT, lookback_days: int = 5) -> dict:
    path = root / "hk_southbound_daily.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if len(old):
        old["date"] = pd.to_datetime(old["date"]).dt.normalize()
        since = (old["date"].max() - timedelta(days=lookback_days)).date().isoformat()
        flt = urllib.parse.quote(f'(MUTUAL_TYPE="002")(TRADE_DATE>=\'{since}\')')
    else:
        flt = urllib.parse.quote('(MUTUAL_TYPE="002")')
    base = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    u1 = f"{base}?reportName=RPT_MUTUAL_STOCK_HOLDRANKS&columns=ALL&filter={flt}&pageSize=500&pageNumber=1&sortColumns=TRADE_DATE&sortTypes=-1&source=WEB&client=WEB"
    d1 = _http_json(u1)
    if not d1.get("result"):
        return {"rows": int(len(old)), "added": 0, "warning": str(d1.get("message"))}
    pages = int(d1["result"]["pages"])
    rows = list(d1["result"]["data"])
    for pg in range(2, pages + 1):
        u = f"{base}?reportName=RPT_MUTUAL_STOCK_HOLDRANKS&columns=ALL&filter={flt}&pageSize=500&pageNumber={pg}&sortColumns=TRADE_DATE&sortTypes=-1&source=WEB&client=WEB"
        rows.extend(_http_json(u)["result"]["data"])
    new_df = pd.DataFrame(rows).rename(columns={
        "SECURITY_CODE": "code", "TRADE_DATE": "date", "CLOSE_PRICE": "close_hkd",
        "CHANGE_RATE": "chg_pct", "HOLD_SHARES": "hold_shares", "HOLD_MARKET_CAP": "hold_mcap_hkd",
        "HOLD_SHARES_RATIO": "hold_ratio_pct", "TOTAL_SHARES_RATIO": "total_ratio_pct",
        "HOLD_MARKETCAP_CHG1": "mcap_chg1", "HOLD_MARKETCAP_CHG5": "mcap_chg5", "HOLD_MARKETCAP_CHG10": "mcap_chg10",
    })
    keep = [c for c in ("code", "date", "close_hkd", "chg_pct", "hold_shares", "hold_mcap_hkd",
                        "hold_ratio_pct", "total_ratio_pct", "mcap_chg1", "mcap_chg5", "mcap_chg10") if c in new_df.columns]
    new_df = new_df[keep].copy()
    new_df["code"] = new_df["code"].astype(str).str.strip().str.zfill(5)
    new_df["date"] = pd.to_datetime(new_df["date"], errors="coerce").dt.normalize()
    for c in keep:
        if c not in ("code", "date"):
            new_df[c] = pd.to_numeric(new_df[c], errors="coerce")
    comb = pd.concat([old.reindex(columns=keep) if len(old) else pd.DataFrame(), new_df], ignore_index=True)
    comb = comb.dropna(subset=["date"]).drop_duplicates(["code", "date"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)
    comb.to_parquet(path.with_suffix(".parquet.tmp"), index=False)
    path.with_suffix(".parquet.tmp").replace(path)
    return {
        "rows": int(len(comb)),
        "added": int(len(comb) - len(old)),
        "latest": comb["date"].max().date().isoformat() if len(comb) else None,
    }


def _fetch_hk_bars_worker(args: tuple[str, str]):
    code, cutoff_iso = args
    cutoff = pd.Timestamp(cutoff_iso)
    for attempt in range(3):
        try:
            dr = ak.stock_hk_daily(symbol=code, adjust="")
            dh = ak.stock_hk_daily(symbol=code, adjust="hfq")
            if dr is None or dr.empty or dh is None or dh.empty:
                return None, None
            dr["date"] = pd.to_datetime(dr["date"]).dt.normalize()
            dh["date"] = pd.to_datetime(dh["date"]).dt.normalize()
            dr = dr[dr["date"] > cutoff].copy()
            dh = dh[dh["date"] > cutoff].copy()
            if not len(dr) or not len(dh):
                return None, None
            dr["code"] = code
            dh["code"] = code
            return dr, dh
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None, None


def refresh_hk_bars_incremental(target_day: date, root: Path = HK_ROOT, max_workers: int = 4) -> dict:
    p_raw = root / "hk_daily_raw.parquet"
    p_hfq = root / "hk_daily_hfq.parquet"
    if not p_raw.exists() or not p_hfq.exists():
        raise FileNotFoundError(f"缺少基础港股行情文件: {p_raw}")
    raw_old = pd.read_parquet(p_raw)
    hfq_old = pd.read_parquet(p_hfq)
    raw_old["date"] = pd.to_datetime(raw_old["date"]).dt.normalize()
    hfq_old["date"] = pd.to_datetime(hfq_old["date"]).dt.normalize()
    raw_old["code"] = raw_old["code"].astype(str).str.zfill(5)
    hfq_old["code"] = hfq_old["code"].astype(str).str.zfill(5)
    old_max = raw_old["date"].max().date()

    ggt_path = root / "ggt_eligible.parquet"
    codes = sorted(set(pd.read_parquet(ggt_path)["code"].astype(str).str.zfill(5)) if ggt_path.exists()
                   else set(raw_old["code"].unique()))
    # 同时核验 raw 与 hfq 两张表每只港股的最后交易日（避免 raw 齐而 hfq 缺行被跳过），向前重叠 7 天增量补缺
    per_raw_max = raw_old.groupby("code")["date"].max().dt.date.to_dict()
    per_hfq_max = hfq_old.groupby("code")["date"].max().dt.date.to_dict()
    default_start = (target_day - timedelta(days=30)).isoformat()
    todo: list[tuple[str, str]] = []
    for c in codes:
        r_max = per_raw_max.get(c)
        h_max = per_hfq_max.get(c)
        if r_max is None or h_max is None:
            todo.append((c, default_start))
        else:
            c_max = min(r_max, h_max)
            if c_max < target_day:
                todo.append((c, (c_max - timedelta(days=7)).isoformat()))
    if not todo:
        return {"old_latest": old_max.isoformat(), "latest": old_max.isoformat(), "added_rows": 0, "skipped": True}

    new_raw, new_hfq = [], []
    updated = failed = 0

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_hk_bars_worker, item) for item in todo]
        for fut in as_completed(futs):
            dr, dh = fut.result()
            if dr is not None and dh is not None:
                new_raw.append(dr)
                new_hfq.append(dh)
                updated += 1
            else:
                failed += 1

    if new_raw:
        raw_comb = pd.concat([raw_old, *new_raw], ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        hfq_comb = pd.concat([hfq_old, *new_hfq], ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        raw_comb.to_parquet(p_raw.with_suffix(".parquet.tmp"), index=False)
        p_raw.with_suffix(".parquet.tmp").replace(p_raw)
        hfq_comb.to_parquet(p_hfq.with_suffix(".parquet.tmp"), index=False)
        p_hfq.with_suffix(".parquet.tmp").replace(p_hfq)
        return {
            "old_latest": old_max.isoformat(),
            "latest": raw_comb["date"].max().date().isoformat(),
            "added_rows": int(len(raw_comb) - len(raw_old)),
            "updated_codes": updated,
            "unchanged_or_skip": failed,
        }
    return {"old_latest": old_max.isoformat(), "latest": old_max.isoformat(), "added_rows": 0, "updated_codes": 0}


def refresh_hk_connect_daily(target_day: date | None = None, root: Path = HK_ROOT) -> dict:
    """盘后港股通一键增量刷新（容错隔离单源失败，保证不影响 A 股主链路）。"""
    day = target_day or date.today()
    out: dict = {"target_day": day.isoformat(), "errors": {}}
    for name, fn in (
        ("fx", lambda: refresh_sgt_fx(root)),
        ("ggt", lambda: refresh_ggt_lists(root)),
        ("buybacks", lambda: refresh_hk_buybacks_incremental(root)),
        ("southbound", lambda: refresh_southbound_incremental(root)),
        ("bars", lambda: refresh_hk_bars_incremental(day, root)),
    ):
        try:
            out[name] = fn()
        except Exception as exc:
            out["errors"][name] = f"{type(exc).__name__}: {exc}"
    return out
