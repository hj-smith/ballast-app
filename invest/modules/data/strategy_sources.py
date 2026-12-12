"""B1（可转债）与 B3（中金所股指期货 / 全收益指数 / 波动率曲面）增量日更采集模块。

设计原则：
- 仅增量补齐本地 parquet 最大日期之后、目标交易日（含）之前的缺失交易日；
- 100% 保留全部历史行与原始 schema / dtype，绝不回写或扰动历史回测段；
- 所有落盘均写同目录临时 `.tmp` 文件再 `os.replace` 原子替换；
- 由 `phase12_live_refresh.py` 在每日盘后 B1/B3 快照刷新前自动调用，也可单独命令行执行。
"""
from __future__ import annotations

import calendar
import io
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import akshare as ak
import duckdb
import numpy as np
import pandas as pd
import requests

from invest.platform.runtime.paths import STD_ROOT

BJ = timezone(timedelta(hours=8))

DERIV_STD_DIR = STD_ROOT / "derivatives"
CFFEX_PATH = DERIV_STD_DIR / "cffex_futures_daily.parquet"
TRI_PATH = DERIV_STD_DIR / "index_total_return.parquet"
PIT_VOL_PATH = DERIV_STD_DIR / "pit_vol_vrp_curve.parquet"
LIVE_OPTION_CHAIN_PATH = DERIV_STD_DIR / "etf_option_chain_snapshot.parquet"
OPTION_CHAIN_DAILY_HISTORY_PATH = DERIV_STD_DIR / "option_chain_daily_history.parquet"
OPTION_BASIS_HISTORY_PATH = DERIV_STD_DIR / "option_basis_history.parquet"
DERIV_MANIFEST_PATH = DERIV_STD_DIR / "manifest.json"
DIVIDEND_TRI_PATH = STD_ROOT / "other_assets" / "dividend_tri_indices.parquet"

CB_STD_DIR = STD_ROOT / "convertible_bonds"
CB_BASIC_PATH = CB_STD_DIR / "cb_basic.parquet"
CB_INDEX_PATH = CB_STD_DIR / "cb_index_daily.parquet"
CB_JSL_PATH = CB_STD_DIR / "jsl_redeem_snapshot.parquet"
CB_VALUE_DIR = CB_STD_DIR / "cb_value_daily"
CB_BARS_DIR = CB_STD_DIR / "cb_daily_bars"
CB_MANIFEST_PATH = CB_STD_DIR / "manifest.json"

CSINDEX_PERF_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
EM_DATA_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
SINA_KLINE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
CFFEX_RTJ_URL = "http://www.cffex.com.cn/sj/hqsj/rtj/{ym}/{dd}/{ymd}_1.csv"

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

TRI_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("IF", "000300", "H00300", "沪深300"),
    ("IC", "000905", "H00905", "中证500"),
    ("IM", "000852", "H00852", "中证1000"),
    ("IH", "000016", "H00016", "上证50"),
)

DIVIDEND_TRI_SPECS: tuple[tuple[str, str], ...] = (
    ("H20269", "中证红利低波动全收益指数"),
    ("H30269", "中证红利低波动指数"),
    ("H00922", "中证红利全收益指数"),
)

SSE_OPTION_UNDERLYINGS: tuple[str, ...] = ("510050", "510300", "510500")

RATING_SCORE_MAP: dict[str, float] = {
    "C": 0.0, "CC": 0.0, "CCC": 0.0,
    "B-": 1.0, "B": 1.0, "B+": 1.0, "BB-": 1.0, "BB": 1.0, "BB+": 1.0,
    "BBB-": 2.0, "BBB": 2.0, "BBB+": 3.0,
    "A-": 4.0, "A": 5.0, "A+": 6.0,
    "AA-": 7.0, "AA": 8.0, "AA+": 9.0, "AAA": 10.0,
}

_CFFEX_CONTRACT_RE = re.compile(r"^(IF|IC|IM|IH)(\d{4})$")


def _to_date(val: date | datetime | str) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _third_friday(year: int, month: int) -> date:
    cal = calendar.monthcalendar(year, month)
    fridays = [week[calendar.FRIDAY] for week in cal if week[calendar.FRIDAY] != 0]
    return date(year, month, fridays[2])


def _load_local_index_daily(start_d: date, end_d: date, codes: list[str]) -> pd.DataFrame:
    files = sorted(
        str(p) for p in (STD_ROOT / "index_daily").glob("year=*/*.parquet")
        if p.parent.name[5:] >= str(start_d.year)
    )
    if not files:
        return pd.DataFrame(columns=["trading_date", "code", "open", "high", "low", "close", "pe_ttm"])
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT trading_date::DATE AS trading_date, code, open, high, low, close, pe_ttm
               FROM read_parquet(?, union_by_name=true)
               WHERE trading_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
                 AND code IN (SELECT UNNEST(?))
               ORDER BY code, trading_date""",
            [files, start_d.isoformat(), end_d.isoformat(), codes],
        ).df()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    return df.drop_duplicates(["code", "trading_date"], keep="last")


def _clean_rating(raw: Any) -> tuple[str | None, float]:
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return None, np.nan
    s = str(raw).strip().upper()
    if not s or s in ("NONE", "NAN", "--"):
        return None, np.nan
    m = re.match(r"^(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB|BB\+|BB-|BB|B\+|B-|B|CCC|CC|C)", s)
    clean = m.group(1) if m else s
    return clean, RATING_SCORE_MAP.get(clean, np.nan)


def _to_float(val: Any) -> float:
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else np.nan
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan", "--", "-"):
        return np.nan
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return np.nan


def _to_ts(val: Any) -> pd.Timestamp:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return pd.NaT
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan", "--"):
        return pd.NaT
    ts = pd.to_datetime(s, errors="coerce")
    return ts.normalize() if pd.notna(ts) else pd.NaT


# ---------------------------------------------------------------------------
# B3：中证全收益指数（H00300/H00905/H00852/H00016）+ 中金所官方全合约日线
# ---------------------------------------------------------------------------

def _update_index_total_return(target_d: date) -> dict[str, Any]:
    hist = pd.read_parquet(TRI_PATH)
    hist["trading_date"] = pd.to_datetime(hist["trading_date"]).dt.date
    max_d = max(hist["trading_date"])
    if max_d >= target_d:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    fetch_start = max_d - timedelta(days=5)
    local_idx = _load_local_index_daily(max_d + timedelta(days=1), target_d, [x[1] for x in TRI_SPECS])
    if local_idx.empty:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    new_rows: list[dict[str, Any]] = []
    for variety, idx_code, tri_code, name in TRI_SPECS:
        sub_local = local_idx[local_idx["code"] == idx_code].sort_values("trading_date")
        if sub_local.empty:
            continue
        r_cs = requests.get(
            CSINDEX_PERF_URL,
            params={
                "indexCode": tri_code,
                "startDate": fetch_start.strftime("%Y%m%d"),
                "endDate": target_d.strftime("%Y%m%d"),
            },
            headers={**HTTP_HEADERS, "Referer": "https://www.csindex.com.cn/"},
            timeout=15,
        )
        r_cs.raise_for_status()
        cs_data = (r_cs.json() or {}).get("data") or []
        cs_map: dict[date, tuple[float, float]] = {}
        for item in cs_data:
            td_raw = str(item.get("tradeDate") or "").strip()
            if len(td_raw) == 8 and td_raw.isdigit():
                d_val = date(int(td_raw[:4]), int(td_raw[4:6]), int(td_raw[6:8]))
            else:
                d_val = _to_date(td_raw)
            c_val = _to_float(item.get("close"))
            pct_val = _to_float(item.get("changePct"))
            if math.isfinite(c_val):
                cs_map[d_val] = (c_val, pct_val / 100.0 if math.isfinite(pct_val) else np.nan)

        for r in sub_local.itertuples(index=False):
            d_val = r.trading_date
            if d_val not in cs_map:
                continue
            tri_close, tri_pct = cs_map[d_val]
            new_rows.append({
                "trading_date": d_val,
                "code": idx_code,
                "open": float(r.open) if pd.notna(r.open) else np.nan,
                "high": float(r.high) if pd.notna(r.high) else np.nan,
                "low": float(r.low) if pd.notna(r.low) else np.nan,
                "close": float(r.close) if pd.notna(r.close) else np.nan,
                "pe_ttm": float(r.pe_ttm) if pd.notna(r.pe_ttm) else np.nan,
                "tri_close": tri_close,
                "tri_pct_chg": tri_pct,
                "variety": variety,
                "tri_code": tri_code,
                "name": name,
                "spot_ret": np.nan,
                "tri_ret": np.nan,
                "implied_div_ret": np.nan,
                "rolling_252d_div_yield": np.nan,
                "source": "local:index_daily+csindex:tri",
            })

    if not new_rows:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    add_df = pd.DataFrame(new_rows)
    merged = pd.concat([hist, add_df], ignore_index=True)
    merged = merged.sort_values(["variety", "trading_date"]).drop_duplicates(["variety", "trading_date"], keep="last").reset_index(drop=True)

    # 仅计算新增行的收益与滚动 252 日隐含股息率，历史行保持原值不动
    for var, grp in merged.groupby("variety", sort=False):
        idx_pos = grp.index
        is_new = grp["trading_date"] > max_d
        if not is_new.any():
            continue
        spot_ret = grp["close"].pct_change()
        tri_ret = grp["tri_close"].pct_change()
        imp_div = (tri_ret - spot_ret).clip(-0.02, 0.05)
        # 历史已算好的 implied_div_ret 保留，新增行填入新值后再算 rolling(252)
        imp_combined = grp["implied_div_ret"].where(~is_new, imp_div)
        roll_div = imp_combined.rolling(252, min_periods=60).sum()

        new_idx = idx_pos[is_new]
        merged.loc[new_idx, "spot_ret"] = spot_ret.loc[new_idx]
        merged.loc[new_idx, "tri_ret"] = tri_ret.loc[new_idx]
        merged.loc[new_idx, "implied_div_ret"] = imp_div.loc[new_idx]
        merged.loc[new_idx, "rolling_252d_div_yield"] = roll_div.loc[new_idx]

    merged = merged[hist.columns]
    _atomic_write_parquet(merged, TRI_PATH)
    new_max = max(merged["trading_date"])
    return {"updated": True, "max_date": new_max.isoformat(), "added_rows": len(add_df)}


def _fetch_cffex_day_csv(day: date) -> pd.DataFrame:
    url = CFFEX_RTJ_URL.format(ym=day.strftime("%Y%m"), dd=day.strftime("%d"), ymd=day.strftime("%Y%m%d"))
    r = requests.get(url, headers=HTTP_HEADERS, timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"CFFEX {day.isoformat()} HTTP {r.status_code}: {url}")
    txt = r.content.decode("gb18030", errors="replace").strip()
    if not txt or "合约代码" not in txt[:120]:
        raise RuntimeError(f"CFFEX {day.isoformat()} 返回非日行情 CSV: {txt[:120]}")
    raw = pd.read_csv(io.StringIO(txt), dtype=str)
    raw.columns = [str(c).strip() for c in raw.columns]

    rows: list[dict[str, Any]] = []
    for rec in raw.to_dict(orient="records"):
        sym = str(rec.get("合约代码") or "").strip().upper()
        m = _CFFEX_CONTRACT_RE.match(sym)
        if not m:
            continue
        var, ym = m.group(1), m.group(2)
        exp_y = 2000 + int(ym[:2])
        exp_m = int(ym[2:])
        exp_d = _third_friday(exp_y, exp_m)
        dte = (exp_d - day).days
        vol = _to_float(rec.get("成交量"))
        oi = _to_float(rec.get("持仓量"))
        rows.append({
            "trading_date": day,
            "symbol": sym,
            "open": _to_float(rec.get("今开盘")),
            "high": _to_float(rec.get("最高价")),
            "low": _to_float(rec.get("最低价")),
            "close": _to_float(rec.get("今收盘")),
            "settle": _to_float(rec.get("今结算")),
            "pre_settle": _to_float(rec.get("前结算")),
            "volume": int(round(vol)) if math.isfinite(vol) else 0,
            "turnover": _to_float(rec.get("成交金额")),
            "open_interest": oi if math.isfinite(oi) else 0.0,
            "variety": var,
            "contract_ym": ym,
            "expiry_date": exp_d,
            "days_to_expiry": int(dte),
            "source": "cffex:official_rtj",
        })
    return pd.DataFrame(rows)


def _update_cffex_futures(target_d: date) -> dict[str, Any]:
    hist = pd.read_parquet(CFFEX_PATH)
    hist["trading_date"] = pd.to_datetime(hist["trading_date"]).dt.date
    hist["expiry_date"] = pd.to_datetime(hist["expiry_date"]).dt.date
    max_d = max(hist["trading_date"])
    if max_d >= target_d:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    local_idx = _load_local_index_daily(max_d + timedelta(days=1), target_d, [x[1] for x in TRI_SPECS])
    missing_days = sorted(local_idx[local_idx["code"] == "000300"]["trading_date"].unique())
    if not missing_days:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    tri = pd.read_parquet(TRI_PATH, columns=["trading_date", "variety", "tri_close"])
    tri["trading_date"] = pd.to_datetime(tri["trading_date"]).dt.date
    tri_map = {(r.trading_date, r.variety): float(r.tri_close) for r in tri.itertuples(index=False) if pd.notna(r.tri_close)}

    code_to_var = {idx_code: var for var, idx_code, _, _ in TRI_SPECS}
    spot_map = {
        (r.trading_date, code_to_var[r.code]): float(r.close)
        for r in local_idx.itertuples(index=False)
        if r.code in code_to_var and pd.notna(r.close)
    }

    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for d in missing_days:
        try:
            day_df = _fetch_cffex_day_csv(d)
            if day_df.empty:
                errors.append(f"{d.isoformat()}: 空行情")
                continue
            day_df["spot_close"] = [spot_map.get((d, v), np.nan) for v in day_df["variety"]]
            day_df["tri_close"] = [tri_map.get((d, v), np.nan) for v in day_df["variety"]]
            day_df["basis_points"] = day_df["close"] - day_df["spot_close"]
            day_df["basis_pct"] = np.where(day_df["spot_close"] > 0, day_df["basis_points"] / day_df["spot_close"], np.nan)
            day_df["ann_basis_pct"] = np.where(
                day_df["days_to_expiry"] > 0,
                day_df["basis_pct"] * (365.0 / day_df["days_to_expiry"]),
                np.nan,
            )

            # contract_rank & is_main per variety
            ranks = np.zeros(len(day_df), dtype=np.int64)
            mains = np.zeros(len(day_df), dtype=bool)
            for var, grp in day_df.groupby("variety", sort=False):
                ord_idx = grp.sort_values("expiry_date").index.to_list()
                for rk, ix in enumerate(ord_idx, start=1):
                    ranks[ix] = rk
                main_ix = grp.sort_values(["open_interest", "volume"], ascending=[False, False]).index[0]
                mains[main_ix] = True
            day_df["contract_rank"] = ranks
            day_df["is_main"] = mains
            frames.append(day_df[hist.columns])
        except Exception as exc:
            errors.append(f"{d.isoformat()}: {type(exc).__name__}: {exc}")

    if not frames:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0, "errors": errors}

    add_df = pd.concat(frames, ignore_index=True)
    merged = pd.concat([hist, add_df], ignore_index=True)
    merged = (
        merged.sort_values(["trading_date", "variety", "contract_rank", "symbol"])
        .drop_duplicates(["trading_date", "symbol"], keep="last")
        .reset_index(drop=True)
    )
    _atomic_write_parquet(merged, CFFEX_PATH)
    new_max = max(merged["trading_date"])
    return {
        "updated": True,
        "max_date": new_max.isoformat(),
        "added_rows": len(add_df),
        "added_days": len(frames),
        "errors": errors,
    }


def _update_dividend_tri_indices(target_d: date) -> dict[str, Any]:
    """全量/增量更新官方中证红利低波全收益(H20269)、红利低波价格(H30269)与中证红利全收益(H00922)。"""
    hist = None
    max_d = date(2012, 12, 31)
    if DIVIDEND_TRI_PATH.exists():
        hist = pd.read_parquet(DIVIDEND_TRI_PATH)
        if not hist.empty:
            hist["trading_date"] = pd.to_datetime(hist["trading_date"]).dt.date
            max_d = max(hist["trading_date"])
            if max_d >= target_d and set(x[0] for x in DIVIDEND_TRI_SPECS).issubset(set(hist["code"].unique())):
                return {"updated": False, "max_date": max_d.isoformat(), "rows": len(hist), "added_rows": 0}

    fetch_start = date(2013, 1, 1) if hist is None or hist.empty else (max_d - timedelta(days=5))
    rows: list[dict[str, Any]] = []
    for code, name in DIVIDEND_TRI_SPECS:
        r = requests.get(
            CSINDEX_PERF_URL,
            params={
                "indexCode": code,
                "startDate": fetch_start.strftime("%Y%m%d"),
                "endDate": target_d.strftime("%Y%m%d"),
            },
            headers={**HTTP_HEADERS, "Referer": "https://www.csindex.com.cn/"},
            timeout=45,
        )
        r.raise_for_status()
        for item in (r.json() or {}).get("data") or []:
            td_raw = str(item.get("tradeDate") or "").strip()
            if len(td_raw) == 8 and td_raw.isdigit():
                d_val = date(int(td_raw[:4]), int(td_raw[4:6]), int(td_raw[6:8]))
            else:
                d_val = _to_date(td_raw)
            c_val = _to_float(item.get("close"))
            pct_val = _to_float(item.get("changePct"))
            if math.isfinite(c_val) and c_val > 0:
                rows.append({
                    "trading_date": d_val,
                    "code": code,
                    "name": name,
                    "close": c_val,
                    "pct_chg": pct_val / 100.0 if math.isfinite(pct_val) else np.nan,
                    "source": "csindex:perf",
                })

    if not rows:
        return {"updated": False, "max_date": max_d.isoformat(), "rows": len(hist) if hist is not None else 0, "added_rows": 0}

    add_df = pd.DataFrame(rows)
    if hist is not None and not hist.empty:
        merged = pd.concat([hist, add_df], ignore_index=True)
    else:
        merged = add_df
    merged = (
        merged.sort_values(["code", "trading_date"])
        .drop_duplicates(["code", "trading_date"], keep="last")
        .reset_index(drop=True)
    )
    _atomic_write_parquet(merged, DIVIDEND_TRI_PATH)
    new_max = max(merged["trading_date"])
    return {
        "updated": True,
        "max_date": new_max.isoformat(),
        "rows": len(merged),
        "added_rows": len(merged) - (len(hist) if hist is not None else 0),
    }


def _session_mask(days: pd.Series) -> pd.Series:
    from invest.platform.calendar import CalendarCoverageError, is_trading_day

    valid = set()
    for item in days.dropna().unique():
        try:
            if is_trading_day("SSE", item):
                valid.add(item)
        except CalendarCoverageError:
            continue
    return days.isin(valid)


def sse_option_session(frame, day=None):
    if frame.empty or "snapshot_time_bj" not in frame:
        return frame.iloc[:0].copy()
    rows = frame.loc[frame.exchange.eq("SSE")] if "exchange" in frame else frame
    stamps = pd.to_datetime(rows.snapshot_time_bj, errors="coerce").dt.date
    selected = _session_mask(stamps)
    if day is not None:
        selected &= stamps.eq(_to_date(day))
    if "trading_date" in rows:
        selected &= stamps.eq(pd.to_datetime(rows.trading_date, errors="coerce").dt.date)
    return rows.loc[selected].copy()


def _update_etf_option_chain_snapshot() -> dict[str, Any]:
    """刷新上交所 510050 / 510300 / 510500 实时期权链快照（合约列表 + 新浪五档报价与希腊字母）。"""
    df_sse = ak.option_current_day_sse()
    if df_sse is None or df_sse.empty:
        raise RuntimeError("ak.option_current_day_sse 返回为空")

    df_sse = df_sse.copy()
    df_sse["underlying_code"] = df_sse["标的券名称及代码"].astype(str).str.extract(r"\((\d{6})\)")[0]
    sub = df_sse[df_sse["underlying_code"].isin(SSE_OPTION_UNDERLYINGS)].copy()
    if sub.empty:
        raise RuntimeError("上交所期权列表未匹配到 510050/510300/510500")

    cids = sub["合约编码"].astype(str).str.strip().tolist()
    op_map: dict[str, list[str]] = {}
    so_map: dict[str, list[str]] = {}

    batch_size = 40
    for start in range(0, len(cids), batch_size):
        chunk = cids[start:start + batch_size]
        codes = ",".join([f"CON_OP_{cid}" for cid in chunk] + [f"CON_SO_{cid}" for cid in chunk])
        r = requests.get(
            f"https://hq.sinajs.cn/list={codes}",
            headers={"Referer": "https://finance.sina.com.cn/", "User-Agent": HTTP_HEADERS["User-Agent"]},
            timeout=15,
        )
        r.raise_for_status()
        for line in r.text.splitlines():
            line = line.strip()
            if not line or "=" not in line:
                continue
            head, _, body = line.partition("=")
            val = body.strip().strip(";").strip('"')
            if not val:
                continue
            parts = val.split(",")
            if "CON_OP_" in head:
                cid = head.split("CON_OP_")[-1].strip()
                op_map[cid] = parts
            elif "CON_SO_" in head:
                cid = head.split("CON_SO_")[-1].strip()
                so_map[cid] = parts

    records: list[dict[str, Any]] = []
    for rec in sub.to_dict(orient="records"):
        cid = str(rec.get("合约编码") or "").strip()
        op = op_map.get(cid) or []
        so = so_map.get(cid) or []
        exp_raw = str(rec.get("到期日") or "").strip()
        if len(exp_raw) == 8 and exp_raw.isdigit():
            exp_d = date(int(exp_raw[:4]), int(exp_raw[4:6]), int(exp_raw[6:8]))
        else:
            exp_d = _to_date(exp_raw)
        opt_type = "call" if str(rec.get("类型") or "").strip() == "认购" else "put"

        bid = _to_float(op[1]) if len(op) > 1 else np.nan
        last = _to_float(op[2]) if len(op) > 2 else np.nan
        ask = _to_float(op[3]) if len(op) > 3 else np.nan
        oi = _to_float(op[5]) if len(op) > 5 else np.nan
        prev_close = _to_float(op[8]) if len(op) > 8 else np.nan
        vol = _to_float(op[41]) if len(op) > 41 else (_to_float(so[4]) if len(so) > 4 else np.nan)
        snap_t = str(op[32]).strip() if len(op) > 32 else ""
        if not snap_t:
            continue

        if math.isfinite(bid) and bid > 0 and math.isfinite(ask) and ask > 0:
            ref_px = 0.5 * (bid + ask)
        elif math.isfinite(last) and last > 0:
            ref_px = last
        elif math.isfinite(prev_close) and prev_close > 0:
            ref_px = prev_close
        else:
            ref_px = np.nan

        delta = _to_float(so[5]) if len(so) > 5 else np.nan
        gamma = _to_float(so[6]) if len(so) > 6 else np.nan
        theta = _to_float(so[7]) if len(so) > 7 else np.nan
        vega = _to_float(so[8]) if len(so) > 8 else np.nan
        iv = _to_float(so[9]) if len(so) > 9 else np.nan
        if math.isfinite(iv) and iv <= 0.002:
            iv = np.nan

        records.append({
            "snapshot_time_bj": snap_t,
            "exchange": "SSE",
            "underlying_code": str(rec["underlying_code"]),
            "contract_id": cid,
            "trading_code": str(rec.get("合约交易代码") or "").strip(),
            "contract_name": str(rec.get("合约简称") or "").strip(),
            "option_type": opt_type,
            "strike": _to_float(rec.get("行权价")),
            "contract_unit": _to_float(rec.get("合约单位")),
            "expiry_date": exp_d,
            "bid": bid,
            "ask": ask,
            "last": last,
            "prev_close": prev_close,
            "ref_price": ref_px,
            "volume": vol,
            "open_interest": oi,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "iv": iv,
            "source": "sse:option_current_day+sina:CON_OP_SO",
        })

    new_sse = sse_option_session(pd.DataFrame(records))
    if new_sse.empty:
        return {"updated": False, "reason": "未取得带交易日报价时间的期权链"}
    snap_max = str(new_sse["snapshot_time_bj"].max())
    new_sse = sse_option_session(new_sse, snap_max[:10])
    if (new_sse.bid.gt(0) & new_sse.ask.gt(0)).mean() < .30:
        return {"updated": False, "reason": "期权双边报价不足，保留上次行情"}
    # 保留既有非 SSE（例如上期所黄金期权 AU_FUT）参考记录，避免信息丢失
    if LIVE_OPTION_CHAIN_PATH.exists():
        old_df = pd.read_parquet(LIVE_OPTION_CHAIN_PATH)
        keep_non_sse = old_df[old_df["exchange"] != "SSE"].copy()
        if not keep_non_sse.empty:
            out = pd.concat([new_sse, keep_non_sse[new_sse.columns]], ignore_index=True)
        else:
            out = new_sse
    else:
        out = new_sse

    _atomic_write_parquet(out, LIVE_OPTION_CHAIN_PATH)
    chain_hist_n = append_option_chain_daily_history(new_sse, snap_max[:10])
    hist_n = append_option_basis_history(new_sse, snap_max[:10])
    return {
        "updated": True,
        "sse_contracts": len(new_sse),
        "total_contracts": len(out),
        "chain_history_rows": chain_hist_n,
        "basis_history_rows": hist_n,
        "snapshot_time_bj": snap_max,
    }


def append_option_chain_daily_history(chain_df: pd.DataFrame, trading_day: str | date) -> int:
    """每日幂等归档上交所 510050 / 510300 / 510500 全行权价盘口与希腊字母至 option_chain_daily_history.parquet（自动跳过盘前空盘口）。"""
    td = _to_date(trading_day)
    if chain_df is None or chain_df.empty:
        return 0
    sse = sse_option_session(chain_df, td)
    if sse.empty:
        return 0
    # 拒绝盘前/休市空盘口（有效买一卖一占比 < 30% 时不覆写历史）
    valid_q = ((pd.to_numeric(sse["bid"], errors="coerce") > 0) & (pd.to_numeric(sse["ask"], errors="coerce") > 0)).mean()
    if float(valid_q) < 0.30:
        return 0
    sse["trading_date"] = td.isoformat()
    if OPTION_CHAIN_DAILY_HISTORY_PATH.exists():
        old_df = pd.read_parquet(OPTION_CHAIN_DAILY_HISTORY_PATH)
        merged = pd.concat([old_df, sse], ignore_index=True)
    else:
        merged = sse
    merged = (
        merged.drop_duplicates(subset=["trading_date", "contract_id"], keep="last")
        .sort_values(["trading_date", "underlying_code", "expiry_date", "strike", "option_type"])
        .reset_index(drop=True)
    )
    _atomic_write_parquet(merged, OPTION_CHAIN_DAILY_HISTORY_PATH)
    return len(merged)


def append_option_basis_history(chain_df: pd.DataFrame, trading_day: str | date) -> int:
    """每日幂等归档上交所 510050 / 510300 / 510500 标准合约（剔除 A/B/C 非标）全期限隐含贴水、多空实盘盘口价与成交量/持仓量至 option_basis_history.parquet。"""
    from invest.modules.research import derivatives_hedging as dh

    td = _to_date(trading_day)
    if chain_df is None or chain_df.empty:
        return 0
    chain_df = sse_option_session(chain_df, td)
    if chain_df.empty:
        return 0
    underlyings = ("510050", "510300", "510500")
    spot_map: dict[str, float] = {}
    if PIT_VOL_PATH.exists():
        pvrp = pd.read_parquet(PIT_VOL_PATH, columns=["underlying_code", "trading_date", "close"])
        pvrp = pvrp.loc[pd.to_datetime(pvrp.trading_date).dt.date.eq(td)]
        for ucode in underlyings:
            sub = pvrp[pvrp["underlying_code"].astype(str) == ucode].sort_values("trading_date")
            if not sub.empty:
                spot_map[ucode] = float(sub["close"].iloc[-1])

    snap_t = str(chain_df["snapshot_time_bj"].max()) if "snapshot_time_bj" in chain_df.columns else td.isoformat()
    new_rows: list[dict[str, Any]] = []
    for ucode in underlyings:
        sp = spot_map.get(ucode, 0.0)
        if sp <= 0:
            continue
        terms = dh._build_option_term_structure(chain_df, ucode, sp, td)
        for tr in terms:
            new_rows.append({
                "trading_date": td.isoformat(),
                "underlying_code": ucode,
                "expiry_date": tr["expiry_date"],
                "dte": int(tr["dte"]),
                "spot_close": round(sp, 4),
                "atm_strike": tr["atm_strike"],
                "mid_ann_discount": tr["mid_ann_discount"],
                "exec_ann_discount": tr["exec_ann_discount"],
                "short_exec_ann_discount": tr.get("short_exec_ann_discount"),
                "half_spread_bps": tr["half_spread_bps"],
                "call_bid": tr.get("call_bid"),
                "call_ask": tr.get("call_ask"),
                "put_bid": tr.get("put_bid"),
                "put_ask": tr.get("put_ask"),
                "call_volume": tr.get("call_volume"),
                "put_volume": tr.get("put_volume"),
                "call_oi": tr.get("call_oi"),
                "put_oi": tr.get("put_oi"),
                "call_name": tr["call_name"],
                "put_name": tr["put_name"],
                "snapshot_time_bj": snap_t,
            })
    if not new_rows:
        return 0
    add_df = pd.DataFrame(new_rows)
    if OPTION_BASIS_HISTORY_PATH.exists():
        old_df = pd.read_parquet(OPTION_BASIS_HISTORY_PATH)
        merged = pd.concat([old_df, add_df], ignore_index=True)
    else:
        merged = add_df
    merged = (
        merged.drop_duplicates(subset=["trading_date", "underlying_code", "expiry_date"], keep="last")
        .sort_values(["trading_date", "underlying_code", "expiry_date"])
        .reset_index(drop=True)
    )
    _atomic_write_parquet(merged, OPTION_BASIS_HISTORY_PATH)
    return len(merged)


def load_retail_option_carry_summary() -> dict[str, Any]:
    """读取每日归档的真实上交所期权盘口历史，计算散户 100万-500万可落地的『多 510500 合成 − 空 510050 合成』盘口可执行年化贴水差。"""
    if not OPTION_BASIS_HISTORY_PATH.exists():
        return {"available": False, "trading_days": 0, "latest_date": None, "pairs": [], "history_rows": 0}
    df = sse_option_session(pd.read_parquet(OPTION_BASIS_HISTORY_PATH))
    if df.empty:
        return {"available": False, "trading_days": 0, "latest_date": None, "pairs": [], "history_rows": 0}
    days = sorted(df["trading_date"].astype(str).unique().tolist())
    latest = days[-1]
    cur = df[df["trading_date"].astype(str) == latest].copy()
    sub500 = cur[cur["underlying_code"].astype(str) == "510500"].set_index("expiry_date")
    sub50 = cur[cur["underlying_code"].astype(str) == "510050"].set_index("expiry_date")
    pairs: list[dict[str, Any]] = []
    for exp in sorted(set(sub500.index).intersection(set(sub50.index))):
        r500 = sub500.loc[exp]
        r50 = sub50.loc[exp]
        mid_spread = float(r500["mid_ann_discount"]) - float(r50["mid_ann_discount"])
        # 多 510500 合成（吃 exec_ann_discount）配 空 510050 合成（按卖认购/买认沽承担 short_exec_ann_discount）
        short50 = r50.get("short_exec_ann_discount")
        short50_val = float(short50) if short50 is not None and pd.notna(short50) else float(r50["mid_ann_discount"])
        exec_spread = float(r500["exec_ann_discount"]) - short50_val
        total_half_bps = float(r500["half_spread_bps"]) + float(r50["half_spread_bps"])
        pairs.append({
            "expiry_date": str(exp),
            "dte": int(r500["dte"]),
            "long_510500_mid_disc": round(float(r500["mid_ann_discount"]), 4),
            "long_510500_exec_disc": round(float(r500["exec_ann_discount"]), 4),
            "short_510050_mid_disc": round(float(r50["mid_ann_discount"]), 4),
            "short_510050_exec_disc": round(short50_val, 4),
            "net_mid_carry_spread": round(mid_spread, 4),
            "net_exec_carry_spread": round(exec_spread, 4),
            "combined_half_spread_bps": round(total_half_bps, 1),
            "min_leg_volume": int(min(
                r500.get("call_volume") or 0, r500.get("put_volume") or 0,
                r50.get("call_volume") or 0, r50.get("put_volume") or 0,
            )),
            "min_leg_oi": int(min(
                r500.get("call_oi") or 0, r500.get("put_oi") or 0,
                r50.get("call_oi") or 0, r50.get("put_oi") or 0,
            )),
        })
    chain_days = 0
    if OPTION_CHAIN_DAILY_HISTORY_PATH.exists():
        ch = sse_option_session(pd.read_parquet(OPTION_CHAIN_DAILY_HISTORY_PATH,
                                                columns=["trading_date", "snapshot_time_bj"]))
        chain_days = int(ch["trading_date"].nunique())
    return {
        "available": True,
        "trading_days": len(days),
        "chain_archive_days": chain_days,
        "latest_date": latest,
        "underlyings": sorted(cur["underlying_code"].astype(str).unique().tolist()),
        "pairs_510500_vs_510050": pairs,
        "latest_rows": cur.to_dict(orient="records"),
        "history_rows": len(df),
    }


def update_derivatives_sources(target_day: date | str) -> dict[str, Any]:
    """增量更新 B3 所需的全收益指数、CFFEX 官方日线、红利低波全收益、上交所实时期权链与本地 PIT 波动率曲面至 target_day。"""
    t0 = time.perf_counter()
    target_d = _to_date(target_day)
    tri_res = _update_index_total_return(target_d)
    fut_res = _update_cffex_futures(target_d)

    try:
        div_tri_res = _update_dividend_tri_indices(target_d)
    except Exception as exc:
        div_tri_res = {"updated": False, "error": f"{type(exc).__name__}: {exc}"}

    vol_updated = False
    vol_max = None
    if PIT_VOL_PATH.exists():
        vdf = pd.read_parquet(PIT_VOL_PATH, columns=["trading_date"])
        vol_max = max(pd.to_datetime(vdf["trading_date"]).dt.date)
    if vol_max is None or vol_max < target_d:
        from invest.modules.research import derivatives_hedging
        vdf_new, _ = derivatives_hedging.build_pit_vol_vrp_curve(save=True)
        vol_max = max(pd.to_datetime(vdf_new["trading_date"]).dt.date)
        vol_updated = True

    try:
        opt_chain_res = _update_etf_option_chain_snapshot()
    except Exception as exc:
        opt_chain_res = {"updated": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "target_day": target_d.isoformat(),
        "seconds": round(time.perf_counter() - t0, 2),
        "tri": tri_res,
        "cffex": fut_res,
        "dividend_tri": div_tri_res,
        "etf_option_chain": opt_chain_res,
        "pit_vol_curve": {"updated": vol_updated, "max_date": vol_max.isoformat() if vol_max else None},
    }


# ---------------------------------------------------------------------------
# B1：可转债基础档案 + 集思录强赎快照 + 中证转债指数 + 东财估值 + 新浪日线
# ---------------------------------------------------------------------------

def _fetch_em_paged(report_name: str, extra_params: dict[str, Any] | None = None, page_size: int = 500) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page = 1
    while True:
        params: dict[str, Any] = {
            "reportName": report_name,
            "columns": "ALL",
            "pageNumber": page,
            "pageSize": page_size,
        }
        if extra_params:
            params.update(extra_params)
        r = requests.get(EM_DATA_URL, params=params, headers=HTTP_HEADERS, timeout=20)
        r.raise_for_status()
        j = r.json()
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        rows.extend(data)
        total_pages = int(res.get("pages") or 1)
        if page >= total_pages:
            break
        page += 1
    return rows


def _update_cb_basic_and_jsl() -> dict[str, Any]:
    # 1. 集思录强赎/剩余规模实时快照
    jsl_df: pd.DataFrame | None = None
    jsl_err: str | None = None
    try:
        jsl_df = ak.bond_cb_redeem_jsl()
        if jsl_df is not None and not jsl_df.empty:
            _atomic_write_parquet(jsl_df, CB_JSL_PATH)
    except Exception as exc:
        jsl_err = f"{type(exc).__name__}: {exc}"
        if CB_JSL_PATH.exists():
            jsl_df = pd.read_parquet(CB_JSL_PATH)

    jsl_map: dict[str, dict[str, Any]] = {}
    if jsl_df is not None and not jsl_df.empty:
        for rec in jsl_df.to_dict(orient="records"):
            code = str(rec.get("代码") or "").strip()
            if code:
                jsl_map[code] = rec

    # 2. 东财全量可转债基础档案（3 页约 1070 行，~1 秒）
    hist = pd.read_parquet(CB_BASIC_PATH)
    em_rows = _fetch_em_paged("RPT_BOND_CB_LIST", page_size=500)
    em_by_code = {str(x.get("SECURITY_CODE") or "").strip(): x for x in em_rows if x.get("SECURITY_CODE")}

    # 更新已有券的可变元数据（保留 orig_maturity_date 等 PIT 字段）
    existing_codes = set(hist["bond_code"].astype(str))
    updated_cnt = 0
    for idx, row in hist.iterrows():
        code = str(row["bond_code"])
        em = em_by_code.get(code)
        if em is not None:
            lcp = _to_float(em.get("TRANSFER_PRICE"))
            if math.isfinite(lcp) and lcp > 0:
                hist.at[idx, "latest_convert_price"] = lcp
            delist = _to_ts(em.get("DELIST_DATE"))
            if pd.notna(delist):
                hist.at[idx, "delist_date"] = delist
                hist.at[idx, "is_delisted"] = True
            notice_sh = _to_ts(em.get("NOTICE_DATE_SH"))
            if pd.notna(notice_sh):
                hist.at[idx, "redeem_notice_date"] = notice_sh
                hist.at[idx, "is_redeem_flag"] = True
            rec_sh = _to_ts(em.get("RECORD_DATE_SH"))
            if pd.notna(rec_sh):
                hist.at[idx, "redeem_record_date"] = rec_sh
            exec_sh = _to_ts(em.get("EXECUTE_DATE_SH"))
            if pd.notna(exec_sh):
                hist.at[idx, "redeem_exec_date"] = exec_sh
            px_sh = _to_float(em.get("EXECUTE_PRICE_SH"))
            if math.isfinite(px_sh) and px_sh > 0:
                hist.at[idx, "redeem_price"] = px_sh
            if em.get("EXECUTE_REASON_SH"):
                hist.at[idx, "redeem_type"] = str(em.get("EXECUTE_REASON_SH"))
            if em.get("RATING"):
                rc, rs = _clean_rating(em.get("RATING"))
                hist.at[idx, "rating_raw"] = str(em.get("RATING"))
                if rc is not None:
                    hist.at[idx, "rating_clean"] = rc
                    hist.at[idx, "rating_score"] = rs
            updated_cnt += 1

        jsl = jsl_map.get(code)
        if jsl is not None:
            rem = _to_float(jsl.get("剩余规模"))
            if math.isfinite(rem):
                hist.at[idx, "jsl_remain_scale_yi"] = rem
            st = jsl.get("强赎状态")
            hist.at[idx, "jsl_redeem_status"] = str(st) if st is not None and str(st) != "nan" else None
            cnt_txt = jsl.get("强赎天计数")
            hist.at[idx, "jsl_redeem_count_text"] = str(cnt_txt) if cnt_txt is not None and str(cnt_txt) != "nan" else None
            ltd = _to_ts(jsl.get("最后交易日"))
            if pd.notna(ltd):
                hist.at[idx, "jsl_last_trade_date"] = ltd

    # 新增上市券
    new_records: list[dict[str, Any]] = []
    for code, em in em_by_code.items():
        if code in existing_codes:
            continue
        secucode = str(em.get("SECUCODE") or "").strip()
        exch = "SH" if secucode.endswith(".SH") else ("SZ" if secucode.endswith(".SZ") else "OTHER")
        sina_sym = f"{exch.lower()}{code}" if exch in ("SH", "SZ") else code
        val_d = _to_ts(em.get("VALUE_DATE"))
        exp_d = _to_ts(em.get("EXPIRE_DATE"))
        term = _to_float(em.get("BOND_EXPIRE"))
        if not math.isfinite(term) and pd.notna(val_d) and pd.notna(exp_d):
            term = round((exp_d - val_d).days / 365.25, 4)
        orig_mat = exp_d if pd.notna(exp_d) else (val_d + pd.Timedelta(days=int(round(term * 365.25))) if pd.notna(val_d) and math.isfinite(term) else pd.NaT)
        resale = str(em.get("RESALE_CLAUSE") or "")
        has_put = bool(resale and resale.lower() != "none")
        put_start = orig_mat - pd.DateOffset(years=2) if (has_put and pd.notna(orig_mat)) else pd.NaT
        rc, rs = _clean_rating(em.get("RATING"))
        jsl = jsl_map.get(code) or {}
        delist_d = _to_ts(em.get("DELIST_DATE"))
        notice_d = _to_ts(em.get("NOTICE_DATE_SH"))
        new_records.append({
            "bond_code": code,
            "secucode": secucode,
            "sina_symbol": sina_sym,
            "exchange": exch,
            "bond_name": str(em.get("SECURITY_NAME_ABBR") or ""),
            "stock_code": str(em.get("CONVERT_STOCK_CODE") or "").zfill(6) if em.get("CONVERT_STOCK_CODE") else "",
            "stock_name": str(em.get("SECURITY_SHORT_NAME") or ""),
            "issue_date": _to_ts(em.get("PUBLIC_START_DATE")),
            "value_date": val_d,
            "list_date": _to_ts(em.get("LISTING_DATE")),
            "delist_date": delist_d,
            "is_delisted": bool(pd.notna(delist_d)),
            "bond_term_years": term,
            "orig_maturity_date": orig_mat,
            "actual_expire_date": exp_d,
            "convert_start_date": _to_ts(em.get("TRANSFER_START_DATE")),
            "convert_end_date": _to_ts(em.get("TRANSFER_END_DATE")),
            "has_put_clause": has_put,
            "put_start_date": put_start,
            "put_trigger_ratio": 70.0 if has_put else np.nan,
            "redeem_trigger_ratio": 130.0,
            "rating_raw": str(em.get("RATING")) if em.get("RATING") else None,
            "rating_clean": rc,
            "rating_score": rs,
            "issue_scale_yi": _to_float(em.get("ACTUAL_ISSUE_SCALE")),
            "init_convert_price": _to_float(em.get("INITIAL_TRANSFER_PRICE")),
            "latest_convert_price": _to_float(em.get("TRANSFER_PRICE")) if math.isfinite(_to_float(em.get("TRANSFER_PRICE"))) else _to_float(em.get("INITIAL_TRANSFER_PRICE")),
            "is_redeem_flag": bool(pd.notna(notice_d)),
            "redeem_type": str(em.get("EXECUTE_REASON_SH")) if em.get("EXECUTE_REASON_SH") else None,
            "redeem_notice_date": notice_d,
            "redeem_record_date": _to_ts(em.get("RECORD_DATE_SH")),
            "redeem_exec_date": _to_ts(em.get("EXECUTE_DATE_SH")),
            "redeem_price": _to_float(em.get("EXECUTE_PRICE_SH")),
            "coupon_explain": str(em.get("INTEREST_RATE_EXPLAIN") or ""),
            "redeem_clause": str(em.get("REDEEM_CLAUSE") or ""),
            "resale_clause": resale,
            "jsl_remain_scale_yi": _to_float(jsl.get("剩余规模")),
            "jsl_redeem_status": str(jsl.get("强赎状态")) if jsl.get("强赎状态") else None,
            "jsl_redeem_count_text": str(jsl.get("强赎天计数")) if jsl.get("强赎天计数") else None,
            "jsl_last_trade_date": _to_ts(jsl.get("最后交易日")),
        })

    if new_records:
        out = pd.concat([hist, pd.DataFrame(new_records)[hist.columns]], ignore_index=True)
    else:
        out = hist

    for col in hist.columns:
        if pd.api.types.is_datetime64_any_dtype(hist[col].dtype):
            out[col] = pd.to_datetime(out[col], errors="coerce").astype("datetime64[us]")
        elif hist[col].dtype == bool:
            out[col] = out[col].fillna(False).astype(bool)

    _atomic_write_parquet(out, CB_BASIC_PATH)
    return {
        "total_bonds": len(out),
        "updated_existing": updated_cnt,
        "added_new": len(new_records),
        "jsl_rows": len(jsl_map),
        "jsl_error": jsl_err,
    }


def _update_cb_index(target_d: date) -> dict[str, Any]:
    hist = pd.read_parquet(CB_INDEX_PATH)
    hist["trading_date"] = pd.to_datetime(hist["trading_date"]).dt.normalize()
    max_d = hist["trading_date"].max().date()
    if max_d >= target_d:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    n_bars = max(30, min(500, (target_d - max_d).days + 15))
    r_tx = requests.get(
        TENCENT_KLINE_URL,
        params={"param": f"sh000832,day,,,{n_bars},qfq"},
        headers=HTTP_HEADERS,
        timeout=15,
    )
    r_tx.raise_for_status()
    day_rows = (((r_tx.json() or {}).get("data") or {}).get("sh000832") or {}).get("day") or []
    parsed: list[dict[str, Any]] = []
    for row in day_rows:
        if len(row) < 5:
            continue
        d_val = _to_date(row[0])
        if d_val <= max_d or d_val > target_d:
            continue
        vol = _to_float(row[5]) if len(row) > 5 else np.nan
        parsed.append({
            "trading_date": pd.Timestamp(d_val),
            "open": _to_float(row[1]),
            "close": _to_float(row[2]),
            "high": _to_float(row[3]),
            "low": _to_float(row[4]),
            "volume": vol * 100.0 if math.isfinite(vol) else np.nan,
            "turnover": 0.0,
            "amount": np.nan,
            "code": "000832",
            "name": "中证转债",
        })
    if not parsed:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    add_df = pd.DataFrame(parsed)
    add_df["trading_date"] = add_df["trading_date"].astype("datetime64[ms]")
    hist["trading_date"] = hist["trading_date"].astype("datetime64[ms]")
    merged = (
        pd.concat([hist, add_df], ignore_index=True)
        .sort_values("trading_date")
        .drop_duplicates("trading_date", keep="last")
        .reset_index(drop=True)
    )
    _atomic_write_parquet(merged, CB_INDEX_PATH)
    return {"updated": True, "max_date": merged["trading_date"].max().date().isoformat(), "added_rows": len(add_df)}


def _update_cb_value_daily(target_d: date) -> tuple[dict[str, Any], pd.DataFrame]:
    val_files = sorted(CB_VALUE_DIR.glob("year=*/*.parquet"))
    latest_path = val_files[-1]
    hist_latest = pd.read_parquet(latest_path)
    hist_latest["trading_date"] = pd.to_datetime(hist_latest["trading_date"]).dt.normalize()
    max_d = hist_latest["trading_date"].max().date()
    if max_d >= target_d:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}, pd.DataFrame()

    raw_rows = _fetch_em_paged(
        "RPTA_WEB_KZZ_LS",
        extra_params={"filter": f"(DATE>'{max_d.isoformat()}')"},
        page_size=500,
    )
    if not raw_rows:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}, pd.DataFrame()

    parsed = pd.DataFrame([{
        "trading_date": _to_ts(x.get("DATE")),
        "bond_code": str(x.get("ZCODE") or "").strip(),
        "SECUCODE": str(x.get("SECUCODE") or "").strip(),
        "bond_name": str(x.get("BOND_NAME_ABBR") or "").strip(),
        "em_close": _to_float(x.get("FCLOSE")),
        "em_convert_value": _to_float(x.get("SWAPVALUE")),
        "em_convert_premium_pct": _to_float(x.get("SWAPOR")),
        "em_pure_bond_value": _to_float(x.get("PUREBONDVALUE")),
        "em_pure_bond_premium_pct": _to_float(x.get("PUREBONDOR")),
    } for x in raw_rows])
    parsed = parsed[parsed["trading_date"].notna() & (parsed["bond_code"] != "")].copy()
    parsed = parsed[(parsed["trading_date"].dt.date > max_d) & (parsed["trading_date"].dt.date <= target_d)].copy()
    if parsed.empty:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}, pd.DataFrame()

    parsed["trading_date"] = parsed["trading_date"].astype("datetime64[us]")
    for yr, grp in parsed.groupby(parsed["trading_date"].dt.year):
        yr_path = CB_VALUE_DIR / f"year={int(yr)}" / "part-000.parquet"
        if yr_path.exists():
            old_yr = pd.read_parquet(yr_path)
            old_yr["trading_date"] = pd.to_datetime(old_yr["trading_date"]).astype("datetime64[us]")
            comb = pd.concat([old_yr, grp[old_yr.columns]], ignore_index=True)
        else:
            comb = grp.copy()
        comb = comb.sort_values(["trading_date", "bond_code"]).drop_duplicates(["trading_date", "bond_code"], keep="last").reset_index(drop=True)
        _atomic_write_parquet(comb, yr_path)

    new_max = parsed["trading_date"].max().date()
    return {"updated": True, "max_date": new_max.isoformat(), "added_rows": len(parsed)}, parsed


def _fetch_sina_cb_kline_one(sina_symbol: str, bond_code: str, min_day_str: str, max_day_str: str, datalen: int) -> list[dict[str, Any]]:
    for attempt in range(2):
        try:
            r = requests.get(
                SINA_KLINE_URL,
                params={"symbol": sina_symbol, "scale": "240", "ma": "no", "datalen": str(datalen)},
                headers=HTTP_HEADERS,
                timeout=10,
            )
            if r.status_code != 200 or not r.text.strip().startswith("["):
                if attempt == 0:
                    time.sleep(0.25)
                    continue
                return []
            arr = r.json()
            out: list[dict[str, Any]] = []
            for item in arr:
                d_s = str(item.get("day") or "")[:10]
                if d_s > min_day_str and d_s <= max_day_str:
                    out.append({
                        "bond_code": bond_code,
                        "trading_date": pd.Timestamp(d_s),
                        "open": _to_float(item.get("open")),
                        "high": _to_float(item.get("high")),
                        "low": _to_float(item.get("low")),
                        "close": _to_float(item.get("close")),
                        "volume": _to_float(item.get("volume")),
                    })
            return out
        except Exception:
            if attempt == 0:
                time.sleep(0.25)
    return []


def _load_stock_bars_and_st(stock_codes: list[str], start_d: date, end_d: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not stock_codes:
        return pd.DataFrame(), pd.DataFrame()
    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet", columns=["security_id", "code", "instrument_type"])
    sec_st = sec[(sec["instrument_type"] == "STOCK") & (sec["code"].isin(stock_codes))].drop_duplicates("code", keep="last")
    if sec_st.empty:
        return pd.DataFrame(), pd.DataFrame()
    sid_to_code = dict(zip(sec_st["security_id"], sec_st["code"]))
    sids = list(sid_to_code.keys())

    bar_files = sorted(
        str(p) for p in (STD_ROOT / "daily_bars").glob("year=*/*.parquet")
        if p.parent.name[5:] >= str(start_d.year)
    )
    with closing(duckdb.connect(config={"threads": 4})) as db:
        sb = db.execute(
            """SELECT security_id, trading_date::DATE AS trading_date, open AS stock_open, close AS stock_close, amount AS stock_amount
               FROM read_parquet(?, union_by_name=true)
               WHERE trading_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
                 AND security_id IN (SELECT UNNEST(?))""",
            [bar_files, start_d.isoformat(), end_d.isoformat(), sids],
        ).df()
    sb["stock_code"] = sb["security_id"].map(sid_to_code)
    sb["trading_date"] = pd.to_datetime(sb["trading_date"]).dt.normalize()
    sb = sb.drop_duplicates(["stock_code", "trading_date"], keep="last")[["stock_code", "trading_date", "stock_open", "stock_close", "stock_amount"]]

    nh = pd.read_parquet(STD_ROOT / "name_history" / "name_history.parquet", columns=["security_id", "name", "risk_status", "valid_from", "valid_to"])
    nh = nh[nh["security_id"].isin(sids)].copy()
    nh["stock_code"] = nh["security_id"].map(sid_to_code)
    nh["valid_from"] = pd.to_datetime(nh["valid_from"], errors="coerce").dt.normalize()
    nh["valid_to"] = pd.to_datetime(nh["valid_to"], errors="coerce").dt.normalize()
    nh["is_st"] = (
        nh["risk_status"].fillna("NORMAL").ne("NORMAL")
        | nh["name"].fillna("").str.contains(r"ST|退", case=False, regex=True)
    )
    return sb, nh[["stock_code", "valid_from", "valid_to", "is_st"]]


def _update_cb_daily_bars(target_d: date) -> dict[str, Any]:
    bar_files = sorted(CB_BARS_DIR.glob("year=*/*.parquet"))
    latest_path = bar_files[-1]
    hist_latest = pd.read_parquet(latest_path)
    hist_latest["trading_date"] = pd.to_datetime(hist_latest["trading_date"]).dt.normalize()
    max_d = hist_latest["trading_date"].max().date()
    if max_d >= target_d:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    # 读取 (max_d, target_d] 的东财估值明细
    val_files = sorted(
        str(p) for p in CB_VALUE_DIR.glob("year=*/*.parquet")
        if p.parent.name[5:] >= str(max_d.year)
    )
    with closing(duckdb.connect(config={"threads": 4})) as db:
        em_val = db.execute(
            """SELECT *
               FROM read_parquet(?, union_by_name=true)
               WHERE trading_date > CAST(? AS TIMESTAMP)
                 AND trading_date <= CAST(? AS TIMESTAMP)""",
            [val_files, max_d.isoformat(), target_d.isoformat()],
        ).df()
    if em_val.empty:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}
    em_val["trading_date"] = pd.to_datetime(em_val["trading_date"]).dt.normalize()

    basic = pd.read_parquet(CB_BASIC_PATH)
    basic_map = basic.drop_duplicates("bond_code", keep="last").set_index("bond_code")
    # 严格对齐公募可转债宇宙（剔除东财接口混入的私募可交债 117/137 及定向可转债 1108 等非 cb_basic 券）
    em_val = em_val[em_val["bond_code"].isin(basic_map.index)].copy()
    if em_val.empty:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    # 拉取这批在市沪深可转债的新浪日线 OHLCV（仅拉缺失窗口，并发 8 线程）
    bond_codes = sorted(em_val["bond_code"].unique().tolist())
    fetch_jobs: list[tuple[str, str]] = []
    for bc in bond_codes:
        if bc.startswith("404"):
            continue
        if bc in basic_map.index:
            sym = str(basic_map.at[bc, "sina_symbol"] or "")
        else:
            sym = f"{'sh' if bc.startswith('11') else 'sz'}{bc}"
        if sym.startswith(("sh", "sz")):
            fetch_jobs.append((sym, bc))

    datalen = max(12, min(60, (target_d - max_d).days + 8))
    min_day_str = max_d.isoformat()
    max_day_str = target_d.isoformat()
    sina_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_sina_cb_kline_one, sym, bc, min_day_str, max_day_str, datalen) for sym, bc in fetch_jobs]
        for f in as_completed(futs):
            sina_rows.extend(f.result())

    sina_df = pd.DataFrame(sina_rows) if sina_rows else pd.DataFrame(columns=["bond_code", "trading_date", "open", "high", "low", "close", "volume"])
    if not sina_df.empty:
        sina_df["trading_date"] = pd.to_datetime(sina_df["trading_date"]).dt.normalize()
        sina_df = sina_df.drop_duplicates(["bond_code", "trading_date"], keep="last")

    # 以东财估值明细为主键（若新浪有更新日期的券也并入）
    base_keys = em_val[["bond_code", "trading_date"]].drop_duplicates()
    if not sina_df.empty:
        base_keys = pd.concat([base_keys, sina_df[["bond_code", "trading_date"]]], ignore_index=True).drop_duplicates()
    base_keys = base_keys[(base_keys["trading_date"].dt.date > max_d) & (base_keys["trading_date"].dt.date <= target_d)].copy()
    if base_keys.empty:
        return {"updated": False, "max_date": max_d.isoformat(), "added_rows": 0}

    df = base_keys.merge(em_val, on=["bond_code", "trading_date"], how="left")
    df = df.merge(sina_df, on=["bond_code", "trading_date"], how="left")

    # 附加基础档案字段
    basic_cols = [
        "bond_code", "bond_name", "exchange", "stock_code", "orig_maturity_date",
        "convert_start_date", "has_put_clause", "put_start_date", "put_trigger_ratio",
        "redeem_trigger_ratio", "rating_clean", "rating_score", "issue_scale_yi",
        "latest_convert_price", "redeem_notice_date", "redeem_exec_date", "redeem_price", "delist_date",
    ]
    b_sub = basic[basic_cols].drop_duplicates("bond_code", keep="last").rename(columns={"bond_name": "_b_name"})
    df = df.merge(b_sub, on="bond_code", how="left")
    df["bond_name"] = df["_b_name"].fillna(df["bond_name"]).fillna("")
    df["exchange"] = df["exchange"].fillna(pd.Series(np.where(df["bond_code"].str.startswith("11"), "SH", "SZ"), index=df.index))
    df["stock_code"] = df["stock_code"].fillna("")

    # 价格与成交额
    has_sina = df["close"].notna() & (df["close"] > 0)
    df["has_sina_ohlcv"] = has_sina.astype(bool)
    df["close"] = np.where(has_sina, df["close"], df["em_close"])
    df["open"] = np.where(has_sina, df["open"], df["close"])
    df["high"] = np.where(has_sina, df["high"], df["close"])
    df["low"] = np.where(has_sina, df["low"], df["close"])
    df["amount_yuan"] = np.where(has_sina & df["volume"].notna(), df["volume"] * df["close"], np.nan)

    # 关联正股行情与 PIT ST 状态
    stock_codes = sorted(x for x in df["stock_code"].dropna().unique().tolist() if x)
    sb, nh = _load_stock_bars_and_st(stock_codes, max_d + timedelta(days=1), target_d)
    if not sb.empty:
        df = df.merge(sb, on=["stock_code", "trading_date"], how="left")
    else:
        df["stock_open"] = np.nan
        df["stock_close"] = np.nan
        df["stock_amount"] = np.nan

    # PIT ST 匹配：valid_from <= trading_date 且 (valid_to isna 或 trading_date <= valid_to)
    st_flags = np.zeros(len(df), dtype=bool)
    if not nh.empty:
        nh_by_sc = {sc: g for sc, g in nh.groupby("stock_code", sort=False)}
        for i, (sc, td) in enumerate(zip(df["stock_code"], df["trading_date"])):
            g = nh_by_sc.get(sc)
            if g is None:
                continue
            m = (g["valid_from"].isna() | (g["valid_from"] <= td)) & (g["valid_to"].isna() | (g["valid_to"] >= td))
            if m.any():
                st_flags[i] = bool(g.loc[m, "is_st"].iloc[-1])
    df["stock_is_st"] = st_flags

    # 历史最后已知转股价作兜底
    last_cp_map = (
        hist_latest.sort_values("trading_date")
        .dropna(subset=["convert_price"])
        .groupby("bond_code")["convert_price"]
        .last()
        .to_dict()
    )

    # 严格 PIT 转股价：由当日 stock_close / em_convert_value * 100 反推；若与 latest_convert_price 误差 < 0.25% 则取精确值
    implied_cp = np.where(
        (df["stock_close"] > 0) & (df["em_convert_value"] > 0),
        df["stock_close"] * 100.0 / df["em_convert_value"],
        np.nan,
    )
    fallback_cp = df["latest_convert_price"].where(df["latest_convert_price"] > 0, df["bond_code"].map(last_cp_map))
    cp_arr = np.where(
        np.isfinite(implied_cp) & np.isfinite(fallback_cp) & (np.abs(implied_cp - fallback_cp) / np.maximum(fallback_cp, 1e-6) <= 0.0025),
        fallback_cp,
        np.where(np.isfinite(implied_cp), np.round(implied_cp, 4), fallback_cp),
    )
    df["convert_price"] = cp_arr
    df["convert_value"] = np.where(
        (df["stock_close"] > 0) & (df["convert_price"] > 0),
        df["stock_close"] / df["convert_price"] * 100.0,
        df["em_convert_value"],
    )
    df["convert_premium_pct"] = np.where(
        (df["close"] > 0) & (df["convert_value"] > 0),
        (df["close"] / df["convert_value"] - 1.0) * 100.0,
        df["em_convert_premium_pct"],
    )
    df["double_low"] = np.where(
        df["close"].notna() & df["convert_premium_pct"].notna(),
        df["close"] + df["convert_premium_pct"],
        np.nan,
    )

    # 条款日期与触发价
    df["remain_years"] = (pd.to_datetime(df["orig_maturity_date"]) - df["trading_date"]).dt.days / 365.25
    df["in_convert_period"] = (df["convert_start_date"].notna() & (df["trading_date"] >= pd.to_datetime(df["convert_start_date"]))).astype(bool)
    df["has_put_clause"] = df["has_put_clause"].fillna(False).astype(bool)
    df["in_put_period"] = (df["has_put_clause"] & df["put_start_date"].notna() & (df["trading_date"] >= pd.to_datetime(df["put_start_date"]))).astype(bool)
    df["redeem_trig_price"] = df["convert_price"] * (df["redeem_trigger_ratio"].fillna(130.0) / 100.0)
    df["put_trig_price"] = np.where(df["has_put_clause"], df["convert_price"] * (df["put_trigger_ratio"].fillna(70.0) / 100.0), np.nan)
    df["is_redeem_announced"] = (df["redeem_notice_date"].notna() & (df["trading_date"] >= pd.to_datetime(df["redeem_notice_date"]))).astype(bool)

    # 拼接历史近 35 个交易日，精确无缝滚动计算 avg_amount_5d / redeem_days_30d / put_days_30d
    recent_dates = sorted(hist_latest["trading_date"].unique())[-35:]
    tail_cols = ["bond_code", "trading_date", "amount_yuan", "stock_close", "redeem_trig_price", "put_trig_price", "in_convert_period", "in_put_period"]
    tail_df = hist_latest[hist_latest["trading_date"].isin(recent_dates)][tail_cols].copy()
    roll_src = pd.concat([tail_df, df[tail_cols]], ignore_index=True).sort_values(["bond_code", "trading_date"]).reset_index(drop=True)
    roll_src["_hit_redeem"] = (
        roll_src["in_convert_period"].fillna(False)
        & roll_src["stock_close"].notna()
        & roll_src["redeem_trig_price"].notna()
        & (roll_src["stock_close"] >= roll_src["redeem_trig_price"])
    ).astype(np.int16)
    roll_src["_hit_put"] = (
        roll_src["in_put_period"].fillna(False)
        & roll_src["stock_close"].notna()
        & roll_src["put_trig_price"].notna()
        & (roll_src["stock_close"] < roll_src["put_trig_price"])
    ).astype(np.int16)

    g = roll_src.groupby("bond_code", sort=False)
    roll_src["avg_amount_5d"] = g["amount_yuan"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    roll_src["redeem_days_30d"] = g["_hit_redeem"].transform(lambda s: s.rolling(30, min_periods=1).sum()).astype(np.int16)
    roll_src["put_days_30d"] = g["_hit_put"].transform(lambda s: s.rolling(30, min_periods=1).sum()).astype(np.int16)

    roll_new = roll_src[roll_src["trading_date"].dt.date > max_d][["bond_code", "trading_date", "avg_amount_5d", "redeem_days_30d", "put_days_30d"]]
    df = df.merge(roll_new, on=["bond_code", "trading_date"], how="left")
    df["redeem_days_30d"] = df["redeem_days_30d"].fillna(0).astype(np.int16)
    df["put_days_30d"] = df["put_days_30d"].fillna(0).astype(np.int16)

    # 对齐历史 41 列与精确 dtype，按年原子写盘
    target_cols = list(hist_latest.columns)
    df = df[target_cols].copy()
    for col in target_cols:
        dt = hist_latest[col].dtype
        if pd.api.types.is_datetime64_any_dtype(dt):
            df[col] = pd.to_datetime(df[col], errors="coerce").astype("datetime64[us]")
        elif dt == bool:
            df[col] = df[col].fillna(False).astype(bool)
        elif dt == np.int16:
            df[col] = df[col].fillna(0).astype(np.int16)

    for yr, grp in df.groupby(df["trading_date"].dt.year):
        yr_path = CB_BARS_DIR / f"year={int(yr)}" / "part-000.parquet"
        if yr_path.exists():
            old_yr = pd.read_parquet(yr_path)
            old_yr["trading_date"] = pd.to_datetime(old_yr["trading_date"]).astype("datetime64[us]")
            comb = pd.concat([old_yr, grp[old_yr.columns]], ignore_index=True)
        else:
            comb = grp.copy()
        comb = comb.sort_values(["bond_code", "trading_date"]).drop_duplicates(["bond_code", "trading_date"], keep="last").reset_index(drop=True)
        _atomic_write_parquet(comb, yr_path)

    new_max = df["trading_date"].max().date()
    return {
        "updated": True,
        "max_date": new_max.isoformat(),
        "added_rows": len(df),
        "sina_ok_rows": int(df["has_sina_ohlcv"].sum()),
        "added_days": int(df["trading_date"].nunique()),
    }


def update_cb_sources(target_day: date | str) -> dict[str, Any]:
    """增量更新 B1 所需的转债基础档案、集思录强赎快照、中证转债指数、东财估值与新浪日线至 target_day。"""
    t0 = time.perf_counter()
    target_d = _to_date(target_day)
    basic_res = _update_cb_basic_and_jsl()
    idx_res = _update_cb_index(target_d)
    val_res, _ = _update_cb_value_daily(target_d)
    bar_res = _update_cb_daily_bars(target_d)
    return {
        "target_day": target_d.isoformat(),
        "seconds": round(time.perf_counter() - t0, 2),
        "cb_basic": basic_res,
        "cb_index": idx_res,
        "cb_value_daily": val_res,
        "cb_daily_bars": bar_res,
    }


def main() -> int:
    import argparse
    from invest.platform.calendar import is_trading_day
    parser = argparse.ArgumentParser(description="B1（可转债）与 B3（衍生品）增量日更采集")
    parser.add_argument("--day", type=date.fromisoformat, default=datetime.now(BJ).date(), help="目标交易日 YYYY-MM-DD")
    parser.add_argument("--only", choices=("all", "b1", "b3", "option_snapshot"), default="all")
    parser.add_argument("--force-non-trading", action="store_true", help="非交易日仍强制抓取")
    args = parser.parse_args()
    if args.only == "option_snapshot":
        if not is_trading_day("SSE", args.day) and not args.force_non_trading:
            print(json.dumps({"skipped": True, "reason": "non_trading_day", "day": args.day.isoformat()}, ensure_ascii=False))
            return 0
        res = _update_etf_option_chain_snapshot()
        print(json.dumps({"day": args.day.isoformat(), "option_snapshot": res}, ensure_ascii=False, indent=2))
        return 0
    out: dict[str, Any] = {}
    if args.only in ("all", "b3"):
        out["b3"] = update_derivatives_sources(args.day)
    if args.only in ("all", "b1"):
        out["b1"] = update_cb_sources(args.day)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
