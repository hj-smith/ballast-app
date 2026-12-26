# -*- coding: utf-8 -*-
r"""Ballast 生产级衍生品（30 品种国内商品期货 + 中金所国债期货 T/TL/TF/TS）自动增量更新与每周 CTA 信号引擎。

设计原则（零 scratch/ 依赖、零未来函数、单通道容错）：
1. 中金所国债期货 `cffex_treasury_futures_daily.parquet`：直连中金所官方每日 RTJ CSV 补齐缺失交易日；
2. 30 品种国内商品期货 `cn_commodity_full30_contracts_daily.parquet`：按现役活跃主力及次主力合约月份增量拉取新浪日线；
3. 每周（或信号文件陈旧超过 4 天时）按严格 T-2 信号重新计算：
   - 三信号等权（1/3 TSMOM + 1/3 未复权 Carry + 1/3 250日 BMOM）；
   - 严格对齐 12 品种强信号精选 + 单板块保证金 <= 40% + 总保证金 <= 22% 子账户 / <= 85% 期货现金安全上限；
   - 原子写入 `N:\投资系统\数据\回测\cta_full30_live_signals.json`，彻底根除信号冻结。
"""
from __future__ import annotations

import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd
import requests

from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
DERIV_DIR = STD_ROOT / "derivatives"
CTA_PARQUET = DERIV_DIR / "cn_commodity_full30_contracts_daily.parquet"
TREASURY_PARQUET = DERIV_DIR / "cffex_treasury_futures_daily.parquet"
CTA_LIVE_JSON = DATA_ROOT / "回测" / "cta_full30_live_signals.json"

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"}
_CFFEX_RE = re.compile(r"^(T|TL|TF|TS)(\d{4})$")
_CONTRACT_YM_RE = re.compile(r"^([A-Za-z]+)(\d{3,4})$")
_INDEX_PRODS = frozenset({"IF", "IC", "IM", "IH"})
_TREASURY_PRODS = frozenset({"T", "TL", "TF", "TS"})


def _prev_month_date(year: int, month: int, day_of_month: int) -> date:
    if month == 1:
        py, pm = year - 1, 12
    else:
        py, pm = year, month - 1
    # 保证 2 月等小月不会越界
    for d in range(day_of_month, 27, -1):
        try:
            return date(py, pm, d)
        except ValueError:
            continue
    return date(py, pm, min(day_of_month, 28))


def _third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (4 - first.weekday()) % 7
    return first + timedelta(days=offset + 14)


def contract_roll_status(
    contract: str,
    as_of: date | str | None = None,
    kind: str = "",
) -> dict[str, Any]:
    """解析国内期货合约代码 YYMM，计算距自然人禁入交割月安全换月红线的剩余天数与三级告警状态。"""
    sym = str(contract or "").strip().upper()
    ref_day = date.fromisoformat(str(as_of)[:10]) if isinstance(as_of, str) and len(as_of) >= 10 else (
        as_of if isinstance(as_of, date) else datetime.now(BJ).date()
    )
    m = _CONTRACT_YM_RE.match(sym)
    if not m:
        return {
            "contract": sym,
            "delivery_ym": "",
            "roll_deadline": "",
            "days_to_roll": None,
            "status": "unknown",
            "need_roll": False,
            "label": "",
        }
    prod = m.group(1).upper()
    digits = m.group(2)
    if len(digits) == 4:
        yr = 2000 + int(digits[:2])
        mo = int(digits[2:])
    else:
        # 郑商所 3 位年月码（如 705 -> 2027-05），按最接近 ref_day 的十年对齐
        mo = int(digits[1:])
        y_digit = int(digits[0])
        decade = (ref_day.year // 10) * 10
        cand = [decade + y_digit, decade + 10 + y_digit, decade - 10 + y_digit]
        yr = min(cand, key=lambda y: abs((y * 12 + mo) - (ref_day.year * 12 + ref_day.month)))
    if not (1 <= mo <= 12):
        return {
            "contract": sym,
            "delivery_ym": "",
            "roll_deadline": "",
            "days_to_roll": None,
            "status": "unknown",
            "need_roll": False,
            "label": "",
        }

    if kind == "index" or prod in _INDEX_PRODS:
        deadline = _third_friday(yr, mo) - timedelta(days=5)
    elif kind == "treasury" or prod in _TREASURY_PRODS:
        # 中金所国债期货：自然人不得进入交割月，提前至交割月前一个月 20 日切换至下季主力
        deadline = _prev_month_date(yr, mo, 20)
    else:
        # 商品期货（上期/大商/郑商/能源）：统一在交割月前一个月 15 日前完成移仓，严防自然人月底强平
        deadline = _prev_month_date(yr, mo, 15)

    days_left = (deadline - ref_day).days
    if days_left <= 0:
        status, need_roll, label = "urgent", True, "须立即换月"
    elif days_left <= 12:
        status, need_roll, label = "urgent", True, f"临近换月({days_left}天)"
    elif days_left <= 30:
        status, need_roll, label = "roll_soon", False, f"即将换月({days_left}天)"
    else:
        status, need_roll, label = "safe", False, f"距换月{days_left}天"

    return {
        "contract": sym,
        "delivery_ym": f"{yr:04d}-{mo:02d}",
        "roll_deadline": deadline.isoformat(),
        "days_to_roll": int(days_left),
        "status": status,
        "need_roll": need_roll,
        "label": label,
    }

# 30 Liquid Chinese commodities (<15W/lot typical; excludes oversized SC/AU/CU/NI/SN/J)
# prod: (multiplier, margin_rate, tick_size, active_months, sector, has_night, cn_name)
UNIVERSE_30: dict[str, tuple[float, float, float, list[int], str, bool, str]] = {
    "RB": (10.0,  0.13, 1.0,  [1, 5, 10],          "ferrous", True,  "螺纹钢"),
    "HC": (10.0,  0.13, 1.0,  [1, 5, 10],          "ferrous", True,  "热轧卷板"),
    "I":  (100.0, 0.15, 0.5,  [1, 5, 9],           "ferrous", True,  "铁矿石"),
    "JM": (60.0,  0.16, 0.5,  [1, 5, 9],           "ferrous", True,  "焦煤"),
    "AL": (5.0,   0.13, 5.0,  [1, 3, 5, 7, 9, 11], "metals",  True,  "沪铝"),
    "ZN": (5.0,   0.13, 5.0,  [1, 3, 5, 7, 9, 11], "metals",  True,  "沪锌"),
    "PB": (5.0,   0.13, 5.0,  [1, 3, 5, 7, 9, 11], "metals",  True,  "沪铅"),
    "AG": (15.0,  0.15, 1.0,  [2, 4, 6, 8, 10, 12],"metals",  True,  "沪银"),
    "TA": (5.0,   0.13, 2.0,  [1, 5, 9],           "chem",    True,  "PTA"),
    "MA": (10.0,  0.13, 1.0,  [1, 5, 9],           "chem",    True,  "甲醇"),
    "FG": (20.0,  0.14, 1.0,  [1, 5, 9],           "chem",    True,  "玻璃"),
    "SA": (20.0,  0.14, 1.0,  [1, 5, 9],           "chem",    True,  "纯碱"),
    "PP": (5.0,   0.12, 1.0,  [1, 5, 9],           "chem",    True,  "聚丙烯"),
    "L":  (5.0,   0.12, 1.0,  [1, 5, 9],           "chem",    True,  "塑料LLDPE"),
    "V":  (5.0,   0.12, 1.0,  [1, 5, 9],           "chem",    True,  "PVC"),
    "EG": (10.0,  0.13, 1.0,  [1, 5, 9],           "chem",    True,  "乙二醇"),
    "BU": (10.0,  0.13, 1.0,  [6, 9, 12],          "chem",    True,  "沥青"),
    "FU": (10.0,  0.14, 1.0,  [1, 5, 9],           "chem",    True,  "燃料油"),
    "SP": (10.0,  0.13, 2.0,  [1, 5, 9],           "chem",    True,  "纸浆"),
    "RU": (10.0,  0.14, 5.0,  [1, 5, 9],           "chem",    True,  "天然橡胶"),
    "M":  (10.0,  0.12, 1.0,  [1, 5, 9],           "grains",  True,  "豆粕"),
    "C":  (10.0,  0.12, 1.0,  [1, 5, 9],           "grains",  True,  "玉米"),
    "CS": (10.0,  0.12, 1.0,  [1, 5, 9],           "grains",  True,  "玉米淀粉"),
    "A":  (10.0,  0.12, 1.0,  [1, 5, 9],           "grains",  True,  "豆一"),
    "Y":  (10.0,  0.12, 2.0,  [1, 5, 9],           "oils",    True,  "豆油"),
    "P":  (10.0,  0.13, 2.0,  [1, 5, 9],           "oils",    True,  "棕榈油"),
    "OI": (10.0,  0.13, 1.0,  [1, 5, 9],           "oils",    True,  "菜籽油"),
    "SR": (10.0,  0.12, 1.0,  [1, 5, 9],           "oils",    True,  "白糖"),
    "CF": (5.0,   0.12, 5.0,  [1, 5, 9],           "oils",    True,  "棉花"),
    "JD": (10.0,  0.12, 1.0,  [1, 5, 9],           "grains",  False, "鸡蛋"),
}


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _parse_cffex_csv(raw_bytes: bytes, day_iso: str) -> list[dict[str, Any]]:
    txt = None
    for enc in ("gbk", "gb18030", "utf-8"):
        try:
            txt = raw_bytes.decode(enc)
            break
        except Exception:
            continue
    if not txt:
        return []
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines)))
    except Exception:
        return []
    df.columns = [str(c).strip() for c in df.columns]
    if "合约代码" not in df.columns:
        return []
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        sym = str(r.get("合约代码") or "").strip()
        m = _CFFEX_RE.match(sym)
        if not m:
            continue
        var, ym_code = m.group(1), m.group(2)

        def _fv(k: str) -> float:
            try:
                v = float(str(r.get(k, "")).replace(",", "").strip())
                return v if np.isfinite(v) else np.nan
            except Exception:
                return np.nan

        settle = _fv("今结算")
        close = _fv("今收盘")
        prev_settle = _fv("前结算")
        vol = _fv("成交量")
        oi = _fv("持仓量")
        if not np.isfinite(settle) or settle <= 0:
            settle = close
        if not np.isfinite(settle) or settle <= 0:
            continue
        rows.append({
            "trading_date": day_iso,
            "variety": var,
            "symbol": sym,
            "contract_ym": ym_code,
            "close": close if np.isfinite(close) else settle,
            "settle": settle,
            "prev_settle": prev_settle if np.isfinite(prev_settle) else np.nan,
            "volume": vol if np.isfinite(vol) else 0.0,
            "open_interest": oi if np.isfinite(oi) else 0.0,
        })
    return rows


def _fetch_cffex_day_rtj(d: date) -> list[dict[str, Any]]:
    url = f"http://www.cffex.com.cn/sj/hqsj/rtj/{d.strftime('%Y%m')}/{d.strftime('%d')}/{d.strftime('%Y%m%d')}_1.csv"
    try:
        r = requests.get(url, headers=_HEADERS, timeout=10)
        if r.status_code != 200 or len(r.content) < 200:
            return []
        if "合约代码" not in r.content[:400].decode("gbk", errors="ignore"):
            return []
        return _parse_cffex_csv(r.content, d.isoformat())
    except Exception:
        return []


def refresh_cffex_treasury_futures(target_day: date, *, parquet_path: Path | None = None) -> dict[str, Any]:
    """增量补齐中金所国债期货日线至 `target_day`。"""
    pq = parquet_path or TREASURY_PARQUET
    if not pq.is_file():
        return {"updated": False, "error": f"缺少基础国债期货库：{pq}"}
    df = pd.read_parquet(pq)
    old_max = str(df["trading_date"].max())[:10]
    d_cur = date.fromisoformat(old_max) + timedelta(days=1)
    if d_cur > target_day:
        return {"updated": False, "old_max": old_max, "max_date": old_max, "rows_added": 0}
    add_rows: list[dict[str, Any]] = []
    days_checked = 0
    while d_cur <= target_day and days_checked < 90:
        if d_cur.weekday() < 5:
            add_rows.extend(_fetch_cffex_day_rtj(d_cur))
        d_cur += timedelta(days=1)
        days_checked += 1
    if not add_rows:
        return {"updated": False, "old_max": old_max, "max_date": old_max, "rows_added": 0}
    merged = pd.concat([df, pd.DataFrame(add_rows)], ignore_index=True)
    merged = (
        merged.drop_duplicates(["trading_date", "symbol"], keep="last")
        .sort_values(["trading_date", "variety", "symbol"])
        .reset_index(drop=True)
    )
    _atomic_parquet(merged, pq)
    return {
        "updated": True,
        "old_max": old_max,
        "max_date": str(merged["trading_date"].max())[:10],
        "rows_added": len(add_rows),
        "rows_total": int(len(merged)),
    }


def _fetch_one_commodity_contract(prod: str, yy: int, mm: int) -> pd.DataFrame | None:
    sym = f"{prod}{yy:02d}{mm:02d}"
    for attempt in range(4):
        try:
            df = ak.futures_zh_daily_sina(symbol=sym)
            if df is None or len(df) < 5:
                if attempt < 3:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                return None
            out = pd.DataFrame({
                "trading_date": pd.to_datetime(df["date"]).dt.normalize(),
                "product": prod,
                "contract": sym,
                "expiry_ym": (2000 + yy) * 100 + mm,
                "open": pd.to_numeric(df["open"], errors="coerce"),
                "high": pd.to_numeric(df["high"], errors="coerce"),
                "low": pd.to_numeric(df["low"], errors="coerce"),
                "close": pd.to_numeric(df["close"], errors="coerce"),
                "settle": pd.to_numeric(df["settle"], errors="coerce"),
                "volume": pd.to_numeric(df["volume"], errors="coerce"),
                "oi": pd.to_numeric(df["hold"], errors="coerce"),
            })
            out["settle"] = out["settle"].where(out["settle"] > 0, out["close"])
            out = out.dropna(subset=["trading_date", "settle"])
            out = out[out["settle"] > 0]
            return out if not out.empty else None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def _active_contracts_for_day(day: date) -> list[tuple[str, int, int]]:
    """枚举当前日期起未来 14 个月内有效的活跃合约，避免拉取历史已过期合约。"""
    cur_ym = day.year * 100 + day.month
    end_d = day + timedelta(days=430)
    end_ym = end_d.year * 100 + end_d.month
    tasks: list[tuple[str, int, int]] = []
    for prod, spec in UNIVERSE_30.items():
        months = spec[3]
        for y in (day.year, day.year + 1, day.year + 2):
            for mm in months:
                ym = y * 100 + mm
                if cur_ym <= ym <= end_ym:
                    tasks.append((prod, y % 100, mm))
    return tasks


def refresh_commodity_contracts(
    target_day: date,
    *,
    parquet_path: Path | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """增量刷新 30 品种国内商品现役活跃合约日线至 `target_day`（并自动补采最新日缺失的主力合约/品种）。"""
    pq = parquet_path or CTA_PARQUET
    if not pq.is_file():
        return {"updated": False, "error": f"缺少商品期货合约库：{pq}"}
    existing = pd.read_parquet(pq)
    existing["trading_date"] = pd.to_datetime(existing["trading_date"]).dt.normalize()
    old_max_ts = existing["trading_date"].max()
    old_max = str(old_max_ts.date())

    all_tasks = _active_contracts_for_day(target_day)
    if date.fromisoformat(old_max) >= target_day:
        # 即使表尾已到 target_day，也核查是否存在因瞬断漏抓的品种或近10日高持仓主力/次主力合约（如 MA2705 / P2705 / RU）
        on_max = set(existing.loc[existing["trading_date"] == old_max_ts, "contract"].astype(str).str.upper())
        recent = existing[existing["trading_date"] >= old_max_ts - pd.Timedelta(days=10)]
        top_contracts = (
            recent.groupby(["product", "contract"], as_index=False)["oi"].max()
            .sort_values(["product", "oi"], ascending=[True, False])
            .groupby("product", as_index=False)
            .head(2)
        )
        missing_syms = {str(c).upper() for c in top_contracts["contract"].tolist()} - on_max
        missing_prods = set(UNIVERSE_30.keys()) - set(existing.loc[existing["trading_date"] == old_max_ts, "product"].astype(str).str.upper())
        tasks = [
            (p, yy, mm) for (p, yy, mm) in all_tasks
            if p in missing_prods or f"{p}{yy:02d}{mm:02d}" in missing_syms
        ]
        if not tasks:
            return {"updated": False, "old_max": old_max, "max_date": old_max, "rows_added": 0}
    else:
        tasks = all_tasks
    chunks: list[pd.DataFrame] = []
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_one_commodity_contract, p, yy, mm): (p, yy, mm) for p, yy, mm in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None and not res.empty:
                ok_cnt += 1
                chunks.append(res)
    if not chunks:
        return {"updated": False, "old_max": old_max, "max_date": old_max, "rows_added": 0, "error": "新浪商品期货接口未返回有效合约"}

    new_df = pd.concat(chunks, ignore_index=True)
    # 仅保留比旧库尾部更新的记录，减少合并负担且保持历史不可变
    cutoff = pd.Timestamp(old_max) - pd.Timedelta(days=10)
    new_recent = new_df[new_df["trading_date"] >= cutoff]
    merged = pd.concat([existing, new_recent], ignore_index=True)
    merged = merged[merged["product"].isin(UNIVERSE_30.keys())].copy()
    merged = (
        merged.drop_duplicates(["trading_date", "contract"], keep="last")
        .sort_values(["product", "trading_date", "expiry_ym"])
        .reset_index(drop=True)
    )
    _atomic_parquet(merged, pq)
    new_max = str(merged["trading_date"].max().date())
    return {
        "updated": True,
        "old_max": old_max,
        "max_date": new_max,
        "contracts_ok": ok_cnt,
        "contracts_total": len(tasks),
        "rows_added": int(len(merged) - len(existing)),
        "rows_total": int(len(merged)),
    }


def _xs_z(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0)


def _build_product_series(df_prod: pd.DataFrame, all_days: pd.DatetimeIndex) -> dict[str, Any]:
    piv_set = df_prod.pivot(index="trading_date", columns="contract", values="settle").reindex(all_days)
    piv_opn = df_prod.pivot(index="trading_date", columns="contract", values="open").reindex(all_days)
    piv_opn = piv_opn.where(piv_opn > 0, piv_set)
    piv_oi = df_prod.pivot(index="trading_date", columns="contract", values="oi").reindex(all_days).fillna(0.0)
    ym_map = df_prod.drop_duplicates("contract").set_index("contract")["expiry_ym"].to_dict()
    contracts = sorted(piv_set.columns, key=lambda c: ym_map[c])
    piv_set, piv_opn, piv_oi = piv_set[contracts], piv_opn[contracts], piv_oi[contracts]

    ret_set = piv_set.pct_change(fill_method=None)
    ret_set = ret_set.where(ret_set.abs() < 0.18, np.nan)
    ret_opn = piv_opn.pct_change(fill_method=None)
    ret_opn = ret_opn.where(ret_opn.abs() < 0.18, np.nan)

    n = len(all_days)
    f1_ret_s = np.full(n, np.nan)
    f1_ret_o = np.full(n, np.nan)
    f2_ret_s = np.full(n, np.nan)
    f1_price = np.full(n, np.nan)
    carry_ann = np.full(n, np.nan)
    cur_f1: str | None = None
    latest_f1_sym = ""
    latest_f2_sym = ""

    for i in range(1, n):
        dt = all_days[i]
        dt_ym = dt.year * 100 + dt.month
        oi_prev = piv_oi.iloc[i - 1]
        set_prev = piv_set.iloc[i - 1]
        elig = [c for c in contracts if ym_map[c] > dt_ym and np.isfinite(set_prev[c]) and set_prev[c] > 0]
        if not elig:
            continue
        if cur_f1 is None or (cur_f1 not in elig):
            cur_f1 = max(elig, key=lambda c: float(oi_prev[c]))
        else:
            cand_later = [c for c in elig if ym_map[c] > ym_map[cur_f1]]
            if cand_later:
                best_next = max(cand_later, key=lambda c: float(oi_prev[c]))
                if float(oi_prev[best_next]) > 1.05 * float(oi_prev[cur_f1]):
                    cur_f1 = best_next
        f1_ret_s[i] = float(ret_set[cur_f1].iloc[i]) if np.isfinite(ret_set[cur_f1].iloc[i]) else np.nan
        f1_ret_o[i] = float(ret_opn[cur_f1].iloc[i]) if np.isfinite(ret_opn[cur_f1].iloc[i]) else np.nan
        px_now = piv_set[cur_f1].iloc[i]
        f1_price[i] = float(px_now) if np.isfinite(px_now) and px_now > 0 else float(set_prev[cur_f1])
        latest_f1_sym = cur_f1

        cand_f2 = [c for c in elig if ym_map[c] > ym_map[cur_f1]]
        if cand_f2:
            f2 = max(cand_f2, key=lambda c: float(oi_prev[c]))
            latest_f2_sym = f2
            f2_ret_s[i] = float(ret_set[f2].iloc[i]) if np.isfinite(ret_set[f2].iloc[i]) else np.nan
            p1_v = float(piv_set[cur_f1].iloc[i])
            p2_v = float(piv_set[f2].iloc[i])
            if np.isfinite(p1_v) and np.isfinite(p2_v) and p1_v > 0 and p2_v > 0:
                ym1, ym2 = ym_map[cur_f1], ym_map[f2]
                d_months = max((ym2 // 100 - ym1 // 100) * 12 + (ym2 % 100 - ym1 % 100), 1)
                carry_ann[i] = (np.log(p1_v) - np.log(p2_v)) * (12.0 / d_months)

    return {
        "f1_ret_s": pd.Series(f1_ret_s, index=all_days),
        "f1_ret_o": pd.Series(f1_ret_o, index=all_days),
        "f2_ret_s": pd.Series(f2_ret_s, index=all_days),
        "f1_price": pd.Series(f1_price, index=all_days),
        "carry": pd.Series(carry_ann, index=all_days),
        "latest_f1": latest_f1_sym,
        "latest_f2": latest_f2_sym,
    }


def _allocate_capped_lots(
    prods: list[str],
    w_vec: np.ndarray,
    px_vec: np.ndarray,
    sub_cap: float,
    *,
    max_products: int = 12,
    max_margin_ratio: float = 0.22,
    max_single_lot_ratio: float = 0.25,
    max_sector_margin_share: float = 0.40,
) -> dict[str, int]:
    """将目标权重严格离散化为整数手，并强制执行 Top-12、整手单品<=25%子账户、单板块<=40%保证金上限、总保证金<=22%子账户硬护栏。"""
    n = len(prods)
    mult_v = np.array([UNIVERSE_30[p][0] for p in prods], dtype=np.float64)
    mrate_v = np.array([UNIVERSE_30[p][1] for p in prods], dtype=np.float64)
    sec_v = [UNIVERSE_30[p][2] for p in prods]
    lot_not = px_vec * mult_v
    lot_mgn = lot_not * mrate_v

    # 选前 max_products 强权重品种
    order = np.argsort(-np.abs(w_vec))
    chosen = [int(j) for j in order[:max_products] if abs(w_vec[j]) > 1e-6]

    lots = np.zeros(n, dtype=np.int64)
    max_single_rmb = max_single_lot_ratio * sub_cap
    for j in chosen:
        if not np.isfinite(lot_not[j]) or lot_not[j] <= 100.0:
            continue
        if lot_not[j] > max_single_rmb:
            continue
        raw_l = int(np.rint(w_vec[j] * sub_cap / lot_not[j]))
        # 整手后严格截断单品种总名义 <= max_single_lot_ratio * sub_cap
        max_l = max(0, int(max_single_rmb // lot_not[j]))
        if abs(raw_l) > max_l:
            raw_l = max_l if raw_l > 0 else -max_l
        lots[j] = raw_l

    # 整数手取整后硬卡单板块保证金 <= max_margin_ratio * max_sector_margin_share * sub_cap
    max_mgn_rmb = max_margin_ratio * sub_cap
    max_sec_mgn_rmb = max_mgn_rmb * max_sector_margin_share
    while True:
        sec_mgn: dict[str, float] = {}
        for j in range(n):
            if lots[j] != 0:
                sec_mgn[sec_v[j]] = sec_mgn.get(sec_v[j], 0.0) + float(abs(lots[j]) * lot_mgn[j])
        over = [s for s, mv in sec_mgn.items() if mv > max_sec_mgn_rmb + 1e-6]
        if not over:
            break
        sec_fix = max(over, key=lambda s: sec_mgn[s])
        held_sec = [j for j in range(n) if lots[j] != 0 and sec_v[j] == sec_fix]
        if not held_sec:
            break
        weakest = min(held_sec, key=lambda j: abs(w_vec[j]))
        lots[weakest] = int(lots[weakest] - np.sign(lots[weakest]))

    # 整数手取整后再次硬卡总保证金 <= max_margin_ratio * sub_cap
    while True:
        used_mgn = float(np.sum(np.abs(lots) * lot_mgn))
        if used_mgn <= max_mgn_rmb + 1e-6:
            break
        # 优先削减信号最弱但仍有持仓的品种 1 手
        held_idx = [j for j in range(n) if lots[j] != 0]
        if not held_idx:
            break
        weakest = min(held_idx, key=lambda j: abs(w_vec[j]))
        lots[weakest] = int(lots[weakest] - np.sign(lots[weakest]))

    return {prods[j]: int(lots[j]) for j in range(n)}


def _load_live_treasury_t(parquet_path: Path | None = None) -> dict[str, Any]:
    """从中金所国债期货表读取最新交易日 10 年期国债期货 `T` 主力合约代码与真实每手名义价值。"""
    pq = parquet_path or TREASURY_PARQUET
    if not pq.is_file():
        return {}
    try:
        df = pd.read_parquet(pq)
        df = df[df["variety"] == "T"].copy()
        if df.empty:
            return {}
        df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
        last_dt = df["trading_date"].max()
        day_df = df[df["trading_date"] == last_dt].sort_values("open_interest", ascending=False)
        if day_df.empty:
            return {}
        top = day_df.iloc[0]
        settle = float(top["settle"]) if np.isfinite(top["settle"]) and float(top["settle"]) > 0 else float(top["close"])
        return {
            "symbol": str(top["symbol"]),
            "trading_date": str(last_dt.date()),
            "settle": round(settle, 3),
            "lot_notional_rmb": round(settle * 10000.0, 0),
            "lot_margin_rmb": round(settle * 10000.0 * 0.025, 0),
            "open_interest": float(top["open_interest"] or 0.0),
        }
    except Exception:
        return {}


def generate_cta_live_signals(
    *,
    parquet_path: Path | None = None,
    out_json_path: Path | None = None,
    treasury_parquet_path: Path | None = None,
) -> dict[str, Any]:
    """基于本地 30 品种商品合约库重算严格 T-2 最新每周信号并原子写出 `cta_full30_live_signals.json`。"""
    pq = parquet_path or CTA_PARQUET
    out_p = out_json_path or CTA_LIVE_JSON
    if not pq.is_file():
        raise FileNotFoundError(f"缺少商品期货合约库：{pq}")

    df_all = pd.read_parquet(pq)
    df_all["trading_date"] = pd.to_datetime(df_all["trading_date"]).dt.normalize()
    # 仅取近 3.5 年即可稳定计算 252 日动量、250 日 BMOM 与 60 日波动率
    max_dt = df_all["trading_date"].max()
    min_keep = max_dt - pd.Timedelta(days=1300)
    df_all = df_all[df_all["trading_date"] >= min_keep].copy()

    prods = sorted([p for p in UNIVERSE_30 if p in set(df_all["product"].unique())])
    all_days = pd.DatetimeIndex(sorted(df_all["trading_date"].unique()))
    if len(all_days) < 260 or len(prods) < 12:
        raise RuntimeError(f"商品期货样本不足：days={len(all_days)}, prods={len(prods)}")

    # 逐品种核验最新有效行情日期：单品种落后全表末日超过 4 自然日（约 2 交易日）视为陈旧缺行情，禁止按旧价出单
    prod_last_dt: dict[str, pd.Timestamp] = df_all.groupby("product")["trading_date"].max().to_dict()
    stale_prods: set[str] = {
        p for p in prods
        if p not in prod_last_dt or (max_dt - prod_last_dt[p]).days > 4
    }

    RO, RC, R2, C1, P1 = {}, {}, {}, {}, {}
    latest_syms: dict[str, tuple[str, str]] = {}
    for p in prods:
        res = _build_product_series(df_all[df_all["product"] == p], all_days)
        RO[p], RC[p], R2[p], C1[p], P1[p] = res["f1_ret_o"], res["f1_ret_s"], res["f2_ret_s"], res["carry"], res["f1_price"]
        latest_syms[p] = (res["latest_f1"], res["latest_f2"])

    ro_df = pd.DataFrame({p: RO[p] for p in prods}).reindex(all_days).fillna(0.0)
    rc_df = pd.DataFrame({p: RC[p] for p in prods}).reindex(all_days).fillna(0.0)
    r2_df = pd.DataFrame({p: R2[p] for p in prods}).reindex(all_days).fillna(0.0)
    ca_df = pd.DataFrame({p: C1[p] for p in prods}).reindex(all_days)
    px_df = pd.DataFrame({p: P1[p] for p in prods}).reindex(all_days).ffill()

    vol_c = rc_df.ewm(halflife=21, min_periods=20).std().mul(np.sqrt(252.0)).clip(lower=0.06)
    vol_o = ro_df.ewm(halflife=21, min_periods=20).std().mul(np.sqrt(252.0)).clip(lower=0.06)

    tsmom = (
        0.33 * np.tanh(rc_df.rolling(21, min_periods=15).sum() / (vol_c * np.sqrt(21 / 252) + 1e-6))
        + 0.33 * np.tanh(rc_df.rolling(63, min_periods=40).sum() / (vol_c * np.sqrt(63 / 252) + 1e-6))
        + 0.34 * np.tanh(rc_df.rolling(252, min_periods=120).sum() / (vol_c * np.sqrt(252 / 252) + 1e-6))
    )
    carry = _xs_z(ca_df).div(2.0).clip(-1.0, 1.0)
    bmom = _xs_z((rc_df - r2_df).rolling(250, min_periods=120).sum()).div(2.0).clip(-1.0, 1.0)
    sig_eq3 = (tsmom.fillna(0.0) + carry.fillna(0.0) + bmom.fillna(0.0)) / 3.0

    # 按 Top-12 强信号计算波动率缩放权重 + 板块/总保证金封顶（与回测严格 T-2 口径一致）
    sig_arr = sig_eq3.to_numpy(dtype=np.float64)
    vol_arr = vol_o.to_numpy(dtype=np.float64)
    m_vec = np.array([UNIVERSE_30[p][1] for p in prods], dtype=np.float64)
    sectors = [UNIVERSE_30[p][4] for p in prods]
    uniq_sec = sorted(set(sectors))

    w_raw = np.zeros_like(sig_arr)
    for i in range(len(all_days)):
        abs_s = np.abs(sig_arr[i])
        top12 = [int(j) for j in np.argsort(-abs_s)[:12] if abs_s[j] > 1e-9]
        wi = np.zeros(len(prods), dtype=np.float64)
        for j in top12:
            if vol_arr[i, j] > 0:
                wi[j] = sig_arr[i, j] / vol_arr[i, j]
        l1 = float(np.sum(np.abs(wi)))
        if l1 > 1e-9:
            wi /= l1
        w_raw[i] = wi

    w_norm = pd.DataFrame(w_raw, index=all_days, columns=prods)
    port_r_pre = (w_norm.shift(2).fillna(0.0) * ro_df).sum(axis=1)
    ex_vol = port_r_pre.rolling(60, min_periods=20).std().mul(np.sqrt(252.0)).clip(lower=0.04)
    w_tgt = w_norm.mul((0.10 / ex_vol).clip(upper=2.2), axis=0).fillna(0.0).clip(lower=-0.25, upper=0.25)

    # 严格 T-2 因果信号索引（倒数第 3 个交易日信号决定最新执行手数，与研究实验完全同频）
    sig_idx = -3 if len(all_days) >= 3 else -1
    signal_obs_day = str(all_days[sig_idx].date())
    w_last = w_tgt.iloc[sig_idx].to_numpy(dtype=np.float64, copy=True)
    for j, prod in enumerate(prods):
        if prod in stale_prods:
            w_last[j] = 0.0
    mgns = np.abs(w_last) * m_vec
    tot_m = float(mgns.sum())
    if tot_m > 1e-9:
        cap_base = max(tot_m, 0.22)
        for sec in uniq_sec:
            idx = [j for j, s in enumerate(sectors) if s == sec]
            sm = float(mgns[idx].sum())
            if sm > 0.40 * cap_base:
                w_last[idx] *= (0.40 * cap_base) / sm
    tot_m = float(np.sum(np.abs(w_last) * m_vec))
    if tot_m > 0.22:
        w_last *= 0.22 / tot_m

    px_last = px_df.iloc[-1].to_numpy(dtype=np.float64)
    lots_90w = _allocate_capped_lots(prods, w_last, px_last, 900_000.0, max_products=12, max_margin_ratio=0.22)
    lots_150w = _allocate_capped_lots(prods, w_last, px_last, 1_500_000.0, max_products=12, max_margin_ratio=0.22)

    # 保留既有历史汇总字段（如 empirical_summary / carved_out_ledger），只刷新最新信号与时间戳
    prev_doc: dict[str, Any] = {}
    if out_p.is_file():
        try:
            prev_doc = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            prev_doc = {}

    as_of_str = str(all_days[-1].date())
    live_items: list[dict[str, Any]] = []
    for j, prod in enumerate(prods):
        mult, mrate, tick, _, sector, has_night, cn_nm = UNIVERSE_30[prod]
        px = float(px_last[j]) if np.isfinite(px_last[j]) else 0.0
        lot_not = round(px * mult, 0)
        lot_mgn = round(lot_not * mrate, 0)
        is_stale = prod in stale_prods
        sig_v = 0.0 if is_stale else float(sig_eq3[prod].iloc[sig_idx])
        p_dt_str = str(prod_last_dt[prod].date()) if prod in prod_last_dt else ""
        live_items.append({
            "product": prod,
            "name": cn_nm,
            "sector": sector,
            "dominant_contract": latest_syms[prod][0],
            "next_contract": latest_syms[prod][1],
            "price": round(px, 2),
            "price_date": p_dt_str,
            "stale": is_stale,
            "multiplier": mult,
            "tick_size": tick,
            "lot_notional_rmb": lot_not,
            "lot_margin_rmb": lot_mgn,
            "has_night_session": has_night,
            "next_exec_window_bj": "行情陈旧暂停开仓" if is_stale else ("周四 20:55–21:05（夜盘开盘，2 tick限价）" if has_night else "周五 09:05–09:15（日盘开盘）"),
            "sig_tsmom": 0.0 if is_stale else round(float(tsmom[prod].iloc[sig_idx]) if np.isfinite(tsmom[prod].iloc[sig_idx]) else 0.0, 3),
            "sig_carry": 0.0 if is_stale else round(float(carry[prod].iloc[sig_idx]) if np.isfinite(carry[prod].iloc[sig_idx]) else 0.0, 3),
            "sig_bmom": 0.0 if is_stale else round(float(bmom[prod].iloc[sig_idx]) if np.isfinite(bmom[prod].iloc[sig_idx]) else 0.0, 3),
            "sig_combined": round(sig_v, 3),
            "target_weight": 0.0 if is_stale else round(float(w_last[j]), 6),
            "direction": "缺行情暂停" if is_stale else ("做多" if sig_v > 0.15 else ("做空" if sig_v < -0.15 else "观望/中性")),
            "lots_90w": 0 if is_stale else int(lots_90w.get(prod, 0)),
            "lots_150w": 0 if is_stale else int(lots_150w.get(prod, 0)),
            "skip_90w_oversized": bool(lot_not > 0.15 * 900_000.0),
        })
    live_items.sort(key=lambda x: -abs(x["sig_combined"]))
    treasury_t_live = _load_live_treasury_t(treasury_parquet_path)

    live_doc = {
        "as_of": as_of_str,
        "signal_obs_day": signal_obs_day,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_products": len(prods),
        "fresh_products": len(prods) - len(stale_prods),
        "stale_products": sorted(stale_prods),
        "max_active_products": 12,
        "treasury_t_live": treasury_t_live,
        "signal_formula": "三信号等权（1/3 TSMOM + 1/3 未复权Carry + 1/3 250日BMOM，严格 T-2 信号观察日），Top-12 强信号精选 + 保证金<=22%硬护栏",
        "guardrails": prev_doc.get("guardrails") or {
            "cash_carveout_pct": "10%–13%（须从底仓实划现金至期货账户，单账户保证金上限 <= 85% 期货现金）",
            "min_subaccount_rmb": "90 万元（300 万总账户叠 30%；500 万户对应 150 万子账户更平稳）",
            "single_product_cap": "单品种名义 <= 25% 子账户，单手 > 15% 子账户自动跳过（如白银AG）",
            "sector_margin_cap": "单板块保证金 <= 40% 保证金预算，总保证金硬封顶 <= 22%",
        },
        "empirical_summary": prev_doc.get("empirical_summary") or {},
        "carved_out_ledger": prev_doc.get("carved_out_ledger") or {},
        "corr_v2": prev_doc.get("corr_v2", 0.05),
        "corr_v4_bull05": prev_doc.get("corr_v4_bull05", 0.05),
        "signals": live_items,
    }
    _atomic_json(live_doc, out_p)
    active_90 = sum(1 for x in live_items if x["lots_90w"] != 0)
    active_150 = sum(1 for x in live_items if x["lots_150w"] != 0)
    mgn_90 = sum(abs(x["lots_90w"]) * x["lot_margin_rmb"] for x in live_items)
    mgn_150 = sum(abs(x["lots_150w"]) * x["lot_margin_rmb"] for x in live_items)
    return {
        "as_of": as_of_str,
        "signal_obs_day": signal_obs_day,
        "n_products": len(prods),
        "fresh_products": len(prods) - len(stale_prods),
        "stale_products": sorted(stale_prods),
        "treasury_t_live": treasury_t_live,
        "active_90w": active_90,
        "active_150w": active_150,
        "margin_90w_pct": round(mgn_90 / 900_000.0 * 100.0, 2),
        "margin_150w_pct": round(mgn_150 / 1_500_000.0 * 100.0, 2),
        "path": str(out_p),
    }


def _has_urgent_roll_in_live_doc(doc: dict[str, Any], target_day: date) -> bool:
    """检查现役 CTA / 国债期货目标合约是否存在已进入自然人换月红线（<=12天）的合约。"""
    t_live = doc.get("treasury_t_live") or {}
    t_sym = str(t_live.get("symbol") or "").strip().upper()
    if t_sym and contract_roll_status(t_sym, target_day, kind="treasury").get("need_roll"):
        return True
    for s in doc.get("signals") or []:
        if int(s.get("lots_90w") or 0) != 0 or int(s.get("lots_150w") or 0) != 0:
            dom = str(s.get("dominant_contract") or "").strip().upper()
            if dom and contract_roll_status(dom, target_day, kind="commodity").get("need_roll"):
                return True
    return False


def refresh_derivatives_and_cta_signals(
    target_day: date,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """统一入口：
    1. 每个交易日盘后无条件增量刷新国债期货日线与 30 品种商品期货合约日线；
    2. 周四/周五、信号落后 >=4 天、或持仓合约触发自然人换月红线时重建每周 CTA 信号；
    3. 每个交易日无条件推进 4 套衍生品前向模拟账本逐日盯市落盘。
    """
    out: dict[str, Any] = {"target_day": target_day.isoformat()}
    try:
        out["cffex_treasury"] = refresh_cffex_treasury_futures(target_day)
    except Exception as exc:
        out["cffex_treasury"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        out["commodity_30"] = refresh_commodity_contracts(target_day)
    except Exception as exc:
        out["commodity_30"] = {"error": f"{type(exc).__name__}: {exc}"}

    need_cta_rebuild = force or (target_day.weekday() in (3, 4))
    rebuild_reason = "force" if force else ("weekly_thu_fri" if target_day.weekday() in (3, 4) else "")
    if not need_cta_rebuild and CTA_LIVE_JSON.is_file():
        try:
            old_doc = json.loads(CTA_LIVE_JSON.read_text(encoding="utf-8"))
            old_as_of = str(old_doc.get("as_of") or "")
            if not old_as_of or (target_day - date.fromisoformat(old_as_of)).days >= 4:
                need_cta_rebuild = True
                rebuild_reason = "stale_gt_4d"
            elif _has_urgent_roll_in_live_doc(old_doc, target_day):
                need_cta_rebuild = True
                rebuild_reason = "urgent_contract_roll"
        except Exception:
            need_cta_rebuild = True
            rebuild_reason = "corrupt_json"
    elif not CTA_LIVE_JSON.is_file():
        need_cta_rebuild = True
        rebuild_reason = "missing_json"

    if need_cta_rebuild:
        try:
            sig_res = generate_cta_live_signals()
            sig_res["trigger_reason"] = rebuild_reason
            out["cta_signals"] = sig_res
        except Exception as exc:
            out["cta_signals"] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        out["cta_signals"] = {
            "skipped": True,
            "reason": "非周四/周五且信号在4天窗口内、无换月红线（已刷新每日行情与模拟盘盯市）",
        }

    # 每日盘后同步推进 4 套衍生品前向逐日盯市模拟账本，消除「仅点网页才日结」的盲区
    try:
        from invest.modules.simulation import derivatives_paper as dp
        out["derivatives_paper"] = dp.step_derivatives_paper_ledger()
    except Exception as exc:
        out["derivatives_paper"] = {"error": f"{type(exc).__name__}: {exc}"}

    return out
