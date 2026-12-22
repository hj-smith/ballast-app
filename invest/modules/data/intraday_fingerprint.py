# -*- coding: utf-8 -*-
r"""Ballast v5 分钟级主力资金微结构指纹每日滚存引擎（零收费数据源 · 严格因果按日分区）。

数据源：腾讯 5 分钟 K 线（`ifzq.gtimg.cn`，单次最多返回 320 根 ≈ 6.5 个交易日）为主，新浪 5 分钟 K 线为备。
将每只股票每个交易日的 48 根 5 分钟 K 线压缩为 8 维高信噪比主力行为指纹，永久落盘至：
  `N:\投资系统\数据\std\intraday_fingerprint\day=YYYY-MM-DD.parquet`

8 维指纹定义：
  1. open30_ret        : 早盘前 30 分钟涨跌幅（9:35~10:00 主力开盘抢筹/砸盘）
  2. open30_vol_share  : 早盘前 30 分钟成交量占全天比
  3. close30_ret       : 尾盘后 30 分钟涨跌幅（14:35~15:00 尾盘偷袭/出货指纹）
  4. close30_vol_share : 尾盘后 30 分钟成交量占全天比
  5. vwap_dev          : 收盘价相对全天量价加权均价 (VWAP) 的偏离度
  6. up_bar_vol_ratio  : 阳线 5 分钟 bar 成交量占全天比（资金主动买压强）
  7. wick_vol_balance  : 上半场/下半场强弱与下影承接量价重心差
  8. intraday_vol_sync : 5 分钟收益率与成交量的皮尔逊同步率（量价配合度）
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
OUT_DIR = STD_ROOT / "intraday_fingerprint"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _prefix_code(code6: str) -> str:
    c = str(code6).zfill(6)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "3")):
        return f"sz{c}"
    return f"bj{c}"


def _fetch_tencent_m5(code6: str, count: int = 320) -> list[dict[str, Any]]:
    sym = _prefix_code(code6)
    url = f"https://ifzq.gtimg.cn/appstock/app/kline/mkline?param={sym},m5,,{count}"
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=8) as r:
                doc = json.loads(r.read().decode("utf-8", errors="replace"))
            bars = ((doc.get("data") or {}).get(sym) or {}).get("m5") or []
            out = []
            for row in bars:
                if len(row) < 6:
                    continue
                ts = str(row[0])  # YYYYMMDDHHMM
                if len(ts) < 12:
                    continue
                day_s = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
                hhmm = ts[8:12]
                out.append({
                    "day": day_s,
                    "hhmm": hhmm,
                    "o": float(row[1]),
                    "c": float(row[2]),
                    "h": float(row[3]),
                    "l": float(row[4]),
                    "v": float(row[5]),
                })
            return out
        except Exception:
            time.sleep(0.25 * (attempt + 1))
    return []


def _compress_day_bars(code6: str, day_s: str, bars: list[dict[str, Any]]) -> dict[str, Any] | None:
    if len(bars) < 20:
        return None
    bars = sorted(bars, key=lambda x: x["hhmm"])
    o = np.array([b["o"] for b in bars], dtype=np.float64)
    c = np.array([b["c"] for b in bars], dtype=np.float64)
    h = np.array([b["h"] for b in bars], dtype=np.float64)
    l = np.array([b["l"] for b in bars], dtype=np.float64)
    v = np.maximum(np.array([b["v"] for b in bars], dtype=np.float64), 0.0)
    tot_v = float(v.sum())
    if tot_v <= 0 or o[0] <= 0 or c[-1] <= 0:
        return None

    # 1-2. 早盘前 30 分钟 (前 6 根 5m bar)
    n_o = min(6, len(bars))
    open30_ret = float(c[n_o - 1] / max(o[0], 1e-6) - 1.0)
    open30_vol_share = float(v[:n_o].sum() / tot_v)

    # 3-4. 尾盘后 30 分钟 (后 6 根 5m bar)
    n_c = min(6, len(bars))
    close30_ret = float(c[-1] / max(o[-n_c], 1e-6) - 1.0)
    close30_vol_share = float(v[-n_c:].sum() / tot_v)

    # 5. 收盘相对全天 VWAP 偏离
    typ = (h + l + c) / 3.0
    vwap = float(np.sum(typ * v) / tot_v)
    vwap_dev = float(c[-1] / max(vwap, 1e-6) - 1.0)

    # 6. 阳线成交量占比
    up_mask = c >= o
    up_bar_vol_ratio = float(v[up_mask].sum() / tot_v)

    # 7. 下影承接 vs 上影抛压成交量重心差
    day_hi, day_lo = float(h.max()), float(l.min())
    day_rng = max(day_hi - day_lo, 1e-6)
    pos_in_day = (c - day_lo) / day_rng  # 0=低位, 1=高位
    low_zone_v = float(v[pos_in_day <= 0.35].sum() / tot_v)
    high_zone_v = float(v[pos_in_day >= 0.65].sum() / tot_v)
    # 若收盘偏强且低位放量承接 > 高位放量滞涨，则为正
    day_clv = (2.0 * c[-1] - day_hi - day_lo) / day_rng
    wick_vol_balance = float((low_zone_v - high_zone_v) * np.sign(day_clv + 1e-6))

    # 8. 5 分钟收益率与成交量的皮尔逊同步率
    bar_ret = np.clip(c / np.maximum(o, 1e-6) - 1.0, -0.10, 0.10)
    if np.std(bar_ret) > 1e-7 and np.std(v) > 1e-7:
        sync = float(np.corrcoef(bar_ret, v)[0, 1])
        if not np.isfinite(sync):
            sync = 0.0
    else:
        sync = 0.0

    return {
        "trading_date": day_s,
        "code": code6,
        "bar_count": int(len(bars)),
        "open30_ret": round(open30_ret, 6),
        "open30_vol_share": round(open30_vol_share, 5),
        "close30_ret": round(close30_ret, 6),
        "close30_vol_share": round(close30_vol_share, 5),
        "vwap_dev": round(vwap_dev, 6),
        "up_bar_vol_ratio": round(up_bar_vol_ratio, 5),
        "wick_vol_balance": round(wick_vol_balance, 5),
        "intraday_vol_sync": round(sync, 5),
    }


def _select_liquid_universe(max_stocks: int = 1600) -> list[str]:
    """选取全市场活跃中大盘可投资股池（日均成交额排名靠前 + 全部 AI/JEPA 候选池，排除微盘垃圾股）。"""
    codes: list[str] = []
    seen: set[str] = set()

    # 1) 优先纳入全部 AI / JEPA 实时候选池标的
    for fname in ("jepa_pa_v2_live_snapshot.json", "nn_v2_live_snapshot.json", "nn_v4_km_live_snapshot.json", "alpha_max_valboom_live_snapshot.json"):
        p = DATA_ROOT / "回测" / fname
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            for it in (doc.get("picks") or []):
                c = str(it.get("code") or "").zfill(6)
                if c.isdigit() and c not in seen:
                    seen.add(c); codes.append(c)
            for block in (doc.get("models") or {}).values():
                for key in ("top12", "top30", "alpha_order"):
                    for it in (block.get(key) or [])[:60]:
                        c = str(it.get("code") or "").zfill(6)
                        if c.isdigit() and c not in seen:
                            seen.add(c); codes.append(c)
        except Exception:
            pass

    # 2) 按最新日线成交额关联 securities.parquet 补齐至 max_stocks 只活跃 A 股
    bar_files = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    sec_file = STD_ROOT / "securities" / "securities.parquet"
    if bar_files and sec_file.is_file():
        last_f = str(bar_files[-1]).replace("\\", "/")
        sec_f = str(sec_file).replace("\\", "/")
        with duckdb.connect(config={"threads": 4}) as con:
            rows = con.execute(
                f"""
                WITH latest AS (SELECT MAX(trading_date) AS md FROM read_parquet('{last_f}')),
                     sec AS (
                         SELECT security_id, ANY_VALUE(code) AS code
                         FROM read_parquet('{sec_f}')
                         WHERE REGEXP_MATCHES(CAST(code AS VARCHAR), '^(60|00|30|68)[0-9]{{4}}$')
                         GROUP BY security_id
                     )
                SELECT s.code
                FROM read_parquet('{last_f}') b
                JOIN sec s ON b.security_id = s.security_id
                WHERE b.trading_date >= (SELECT md - INTERVAL 10 DAY FROM latest)
                GROUP BY s.code
                ORDER BY AVG(b.amount) DESC
                LIMIT {int(max_stocks)}
                """
            ).fetchall()
        for (c,) in rows:
            c6 = str(c).zfill(6)
            if c6 not in seen:
                seen.add(c6); codes.append(c6)
    return codes[:max_stocks]


def refresh_intraday_fingerprints(
    target_day: date | None = None,
    *,
    max_stocks: int = 1600,
    workers: int = 12,
    count_bars: int = 320,
) -> dict[str, Any]:
    """拉取 5 分钟 K 线并压缩滚存为每日 8 维主力微结构指纹（幂等写入各交易日分区）。"""
    t0 = time.time()
    codes = _select_liquid_universe(max_stocks=max_stocks)
    if not codes:
        return {"ok": False, "error": "empty_universe"}

    by_day: dict[str, list[dict[str, Any]]] = {}
    ok_stocks = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_tencent_m5, c, count_bars): c for c in codes}
        for f in as_completed(futs):
            c6 = futs[f]
            bars = f.result()
            if not bars:
                continue
            ok_stocks += 1
            grouped: dict[str, list[dict[str, Any]]] = {}
            for b in bars:
                grouped.setdefault(b["day"], []).append(b)
            for ds, blist in grouped.items():
                if target_day is not None and ds > target_day.isoformat():
                    continue
                rec = _compress_day_bars(c6, ds, blist)
                if rec is not None:
                    by_day.setdefault(ds, []).append(rec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for ds, rows in sorted(by_day.items()):
        if len(rows) < 50:
            continue
        p = OUT_DIR / f"day={ds}.parquet"
        new_df = pd.DataFrame(rows)
        if p.is_file():
            old_df = pd.read_parquet(p)
            comb = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["code"], keep="last")
        else:
            comb = new_df
        comb = comb.sort_values("code").reset_index(drop=True)
        tmp = p.with_suffix(".parquet.tmp")
        comb.to_parquet(tmp, index=False)
        tmp.replace(p)
        written[ds] = int(len(comb))

    return {
        "ok": bool(written),
        "universe_requested": len(codes),
        "stocks_fetched": ok_stocks,
        "days_written": written,
        "out_dir": str(OUT_DIR),
        "elapsed_s": round(time.time() - t0, 1),
    }
