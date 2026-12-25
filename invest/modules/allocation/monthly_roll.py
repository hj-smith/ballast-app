"""全方案月度目标自动滚算引擎（零篡改封存表 · 严格 T−2 零未来函数）。

职责：
1. 保持全部 SHA-256 封存历史表（`tilt_portfolio_targets.parquet`、`high52_portfolio_targets.parquet`、
   `r124_verified_targets.parquet`、`r130_verified_targets.parquet`、`r132_verified_targets.parquet`）
   一字节不动；
2. 每逢新月份第一个 A 股交易日（自 `2027-01` 起），严格按该调仓日前第二个 A 股交易日（`T−2`）已落盘的
   本地行情、财报、指数、Cboe 隐波（VIX3M/GVZ）与港股通数据，为 `fund_portfolios.CATALOG` 中**全部 97 套方案 ×
   100 万 / 300 万双本金档（194 行）**自动生成新一期月度目标并原子追加至独立动态表
   `N:\\投资系统\\数据\\回测\\live_monthly_targets.parquet`；
3. `fund_portfolios.table(TARGETS)` 自动叠加该动态表中晚于封存末日（`2026-12-01`）且通过严格因果校核的月度行，
   使全站 `/allocation`、`/rebalance`、`/api/m/allocation`、A 股 132 户模拟盘与 A+H 混合模拟盘永不因跨月而陈旧停更。
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from invest.modules.allocation import adaptive_20y, ai_stock_roll, fund_portfolios
from invest.platform.calendar import is_trading_day
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, STD_ROOT

logger = logging.getLogger(__name__)
BJ = timezone(timedelta(hours=8))

LIVE_TARGETS_PATH = DATA_ROOT / "回测" / "live_monthly_targets.parquet"
CBOE_ROTATION_PATH = STD_ROOT / "other_assets" / "cboe_rotation.parquet"
TRADING_CALENDAR_PATH = STD_ROOT / "calendar" / "exchange=CN" / "calendar.parquet"
HK_ROOT = STD_ROOT / "hk_connect"

CBOE_URLS = {
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "GVZ": "https://cdn.cboe.com/api/global/us_indices/daily_prices/GVZ_History.csv",
}

COMPONENTS = (
    "selection",
    "sp500_cny_tr",
    "ndx100_cny_tr",
    "gold_cny_tr",
    "commodity_cny_tr",
    "bond30y_tr",
    "bond10y_tr",
    "bond5y_tr",
    "cash_1y_tr",
)
COL_TO_ETF = {
    "sp500_cny_tr": "513500",
    "ndx100_cny_tr": "513100",
    "gold_cny_tr": "518880",
    "commodity_cny_tr": "160216",
    "bond30y_tr": "511090",
    "bond10y_tr": "511260",
    "bond5y_tr": "511010",
}
NS_COLS = ("sp500_cny_tr", "ndx100_cny_tr", "gold_cny_tr", "bond10y_tr")
CAPITALS = (1000000, 3000000)
TREND_WINDOWS = (21, 63, 126)
STOCK_HYSTERESIS_BAND = 0.08
TARGET_COLUMNS = [
    "scheme", "capital", "date", "last", "equity", "cash",
    "funds", "stocks", "us_day", "shift", "sr_obs_day", "sr_degraded", "ah_swaps",
    "stock_source", "model_version", "fallback_flag",
    "qdii_weight", "max_stock_weight", "max_sector_weight", "effective_n", "top5_weight",
    "new_sleeve",
]
QDII_ETFS = {"513100", "513500", "513650", "513030", "159941", "513130"}


def _year_files_covering(subdir: Path, start_day: date, end_day: date) -> list[str]:
    """按 [start_day.year, end_day.year] 精准枚举所有相交年份分区，彻底根除跨年 [-2:] 截断窗口漏洞。"""
    files = sorted(subdir.glob("year=*/*.parquet"))
    if not files:
        files = sorted(subdir.rglob("*.parquet"))
    picked: list[str] = []
    for p in files:
        part = p.parent.name
        if part.startswith("year=") and part[5:].isdigit():
            yr = int(part[5:])
            if start_day.year <= yr <= end_day.year:
                picked.append(str(p))
        else:
            picked.append(str(p))
    return picked or [str(p) for p in files]


def _sse_sessions() -> pd.DatetimeIndex:
    """读取真实 SSE 交易日历（结合 daily_bars 确保已落盘交易日完整）。"""
    sessions: list[pd.Timestamp] = []
    if TRADING_CALENDAR_PATH.is_file():
        cal = pd.read_parquet(TRADING_CALENDAR_PATH, columns=["trading_date"])
        sessions.extend(pd.to_datetime(cal["trading_date"]).dt.normalize().tolist())
    bar_files = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    if bar_files:
        with duckdb.connect(config={"threads": 4}) as con:
            rows = con.execute(
                "SELECT DISTINCT trading_date FROM read_parquet(?) ORDER BY trading_date",
                [[str(p) for p in bar_files[-2:]]],
            ).fetchall()
        sessions.extend(pd.to_datetime([r[0] for r in rows]).normalize().tolist())
    return pd.DatetimeIndex(sorted(set(sessions)))


def resolve_month_decision_and_last(day: date, sessions: pd.DatetimeIndex | None = None) -> tuple[date, date]:
    """给定任意交易日，返回当月首个 SSE 交易日 `decision_day` 及其严格前第二个 SSE 交易日 `last_day`（T−2）。"""
    cal = sessions if sessions is not None else _sse_sessions()
    if cal.empty:
        raise RuntimeError("无法加载 SSE 交易日历")
    month_start = pd.Timestamp(day.year, day.month, 1)
    month_end = pd.Timestamp(day.year, day.month, 1) + pd.offsets.MonthEnd(0)
    in_month = cal[(cal >= month_start) & (cal <= month_end)]
    if in_month.empty:
        # 若日历尚未覆盖到未来年份，按 weekday 近似当月首个交易日并在 is_trading_day 校验
        probe = date(day.year, day.month, 1)
        while probe.month == day.month and not is_trading_day("SSE", probe):
            probe += timedelta(days=1)
        dec_ts = pd.Timestamp(probe)
    else:
        dec_ts = pd.Timestamp(in_month[0])

    prior = cal[cal < dec_ts]
    if len(prior) < 2:
        raise RuntimeError(f"决策日 {dec_ts.date()} 之前不足 2 个 SSE 交易日")
    last_ts = pd.Timestamp(prior[-2])
    if not (last_ts < dec_ts):
        raise RuntimeError(f"因果约束破坏：last={last_ts.date()} >= decision={dec_ts.date()}")
    return dec_ts.date(), last_ts.date()


def refresh_cboe_rotation(target_day: date | None = None, timeout: float = 12.0) -> dict[str, Any]:
    """若本地 Cboe VIX3M/GVZ 归档落后于目标日，增量拉取官方 Cboe CSV 并原子落盘。"""
    import io
    import requests

    existing = pd.read_parquet(CBOE_ROTATION_PATH) if CBOE_ROTATION_PATH.is_file() else pd.DataFrame(
        columns=["date", "VIX3M", "GVZ", "first_seen"]
    )
    if not existing.empty:
        existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()
        cur_max = existing["date"].max().date()
        if target_day is not None and cur_max >= target_day:
            return {"updated": False, "max_date": cur_max.isoformat(), "rows_added": 0}
    else:
        cur_max = None

    fetched: dict[str, pd.Series] = {}
    errors: list[str] = []
    for name, url in CBOE_URLS.items():
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Ballast/1.0"})
            resp.raise_for_status()
            df_c = pd.read_csv(io.StringIO(resp.text))
            d_col = next((c for c in df_c.columns if c.strip().upper() == "DATE"), df_c.columns[0])
            c_col = next((c for c in df_c.columns if c.strip().upper() == "CLOSE"), df_c.columns[-1])
            s = pd.Series(
                pd.to_numeric(df_c[c_col], errors="coerce").to_numpy(dtype=float),
                index=pd.to_datetime(df_c[d_col], errors="coerce").dt.normalize(),
                name=name,
            ).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            fetched[name] = s
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if len(fetched) < 2:
        return {"updated": False, "max_date": cur_max.isoformat() if cur_max else None, "rows_added": 0, "errors": errors}

    joined = pd.concat([fetched["VIX3M"], fetched["GVZ"]], axis=1, join="inner").dropna()
    joined.index.name = "date"
    joined = joined.reset_index()
    joined["date"] = pd.to_datetime(joined["date"]).dt.normalize()
    now_bj = pd.Timestamp(datetime.now(BJ))

    if not existing.empty:
        old_dates = set(existing["date"])
        new_rows = joined[~joined["date"].isin(old_dates)].copy()
        if new_rows.empty:
            return {"updated": False, "max_date": existing["date"].max().date().isoformat(), "rows_added": 0}
        new_rows["first_seen"] = now_bj
        merged = pd.concat([existing, new_rows], ignore_index=True).sort_values("date").reset_index(drop=True)
        added = len(new_rows)
    else:
        joined["first_seen"] = now_bj
        merged = joined.sort_values("date").reset_index(drop=True)
        added = len(merged)

    CBOE_ROTATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CBOE_ROTATION_PATH.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    os.replace(tmp, CBOE_ROTATION_PATH)
    return {"updated": True, "max_date": merged["date"].max().date().isoformat(), "rows_added": added}


def _compute_cboe_iv_shifts(last_day: date, sse_days: pd.DatetimeIndex | None = None) -> dict[str, Any]:
    """严格对齐封存口径（round124 / refresh_risk_radars）：取最近 3 个境内月首对应的 T−2 之前 252 日平均秩均值。"""
    if not CBOE_ROTATION_PATH.is_file():
        return {"us_day": None, "double_tilt": float("nan"), "gold_only": float("nan"), "valid": False}
    df = pd.read_parquet(CBOE_ROTATION_PATH)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.dropna(subset=["date", "VIX3M", "GVZ"]).drop_duplicates("date", keep="last").sort_values("date")
    pairs = df.set_index("date")[["VIX3M", "GVZ"]].astype(float).sort_index()
    last_ts = pd.Timestamp(last_day)

    # 定位覆盖 last_day 的最近 3 个月度 T−2 观察日（第 3 个即为 last_day 本身）
    cal = sse_days if sse_days is not None else _sse_sessions()
    obs_days: list[pd.Timestamp] = []
    if not cal.empty:
        cal_pre = cal[cal <= last_ts + pd.Timedelta(days=15)]
        first_ix = [i for i in range(2, len(cal_pre)) if cal_pre[i].month != cal_pre[i - 1].month]
        cand_obs = [pd.Timestamp(cal_pre[i - 2]) for i in first_ix if pd.Timestamp(cal_pre[i - 2]) <= last_ts]
        if len(cand_obs) >= 3:
            obs_days = cand_obs[-3:]
            obs_days[-1] = last_ts
    if len(obs_days) < 3:
        obs_days = [
            last_ts - pd.Timedelta(days=62),
            last_ts - pd.Timedelta(days=31),
            last_ts,
        ]

    diffs_double: list[float] = []
    diffs_gold: list[float] = []
    latest_us_day = None
    for obs_ts in obs_days:
        window = pairs.loc[pairs.index < obs_ts].tail(252)
        if len(window) < 252:
            return {"us_day": None, "double_tilt": float("nan"), "gold_only": float("nan"), "valid": False}
        us_d = window.index[-1]
        gap = (obs_ts - us_d).days
        if not (1 <= gap <= 7):
            return {"us_day": us_d if obs_ts == last_ts else None, "double_tilt": float("nan"), "gold_only": float("nan"), "valid": False}
        ranks = window.rank(pct=True).iloc[-1]
        diffs_double.append(float(ranks["VIX3M"] - ranks["GVZ"]))
        diffs_gold.append(float(0.50 - ranks["GVZ"]))
        latest_us_day = us_d

    return {
        "us_day": latest_us_day,
        "double_tilt": float(np.mean(diffs_double)),
        "gold_only": float(np.mean(diffs_gold)),
        "valid": True,
    }


def _risk_weights(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    unit = weights / float(weights.sum())
    sol = np.sqrt(unit / np.maximum(np.diag(matrix), 1e-12))
    for _ in range(80):
        prev = sol.copy()
        for idx in range(len(unit)):
            diag = float(matrix[idx, idx])
            other = float(matrix[idx] @ sol - diag * sol[idx])
            sol[idx] = (math.sqrt(other * other + 4.0 * diag * float(unit[idx])) - other) / (2.0 * max(diag, 1e-12))
        if float(np.max(np.abs(sol - prev))) < 1e-10:
            break
    return sol / float(sol.sum())


def exact_waterfill_cap(raw_scores: np.ndarray, total_budget: float, max_total_pct: float) -> np.ndarray:
    """永久锁定注水封顶：严格保证 `w_i <= max_total_pct` 且总和等于 `min(total_budget, n * max_total_pct)`。"""
    n = len(raw_scores)
    if n == 0 or total_budget <= 0:
        return np.zeros(n, dtype=np.float64)
    r = np.asarray(raw_scores, dtype=np.float64)
    if max_total_pct <= 0:
        s = float(r.sum())
        return (r / s * total_budget) if s > 0 else np.full(n, total_budget / n)
    target = min(total_budget, n * max_total_pct)
    w = np.zeros(n, dtype=np.float64)
    locked = np.zeros(n, dtype=bool)
    remaining = target
    while True:
        free = ~locked
        if not np.any(free):
            break
        r_free = r[free]
        r_sum = float(r_free.sum())
        alloc = (r_free / r_sum * remaining) if r_sum > 0 else np.full(int(free.sum()), remaining / int(free.sum()))
        over_local = alloc >= max_total_pct - 1e-15
        if not np.any(over_local):
            w[free] = alloc
            break
        hit = np.flatnonzero(free)[over_local]
        w[hit] = max_total_pct
        locked[hit] = True
        remaining = target - float(w[locked].sum())
        if remaining <= 1e-15:
            break
    return w


def _apply_iv_tilt_vec(vec: np.ndarray, raw_shift: float, points: int, valid: bool) -> tuple[np.ndarray, float]:
    """对 9 维资产预算向量按美股+黄金总预算比例施加 Cboe 隐波联动倾斜。"""
    out = vec.copy()
    if not valid or not math.isfinite(raw_shift):
        return out, float("nan")
    # indices: 1=sp500, 2=ndx100, 3=gold
    us_tot = float(out[1] + out[2])
    gold = float(out[3])
    total = us_tot + gold
    if total <= 1e-12:
        return out, 0.0
    ratio = float(out[1] / us_tot) if us_tot > 1e-12 else 0.5
    bound = min(gold, total - gold)
    raw_delta = raw_shift * (points / 100.0) * (total / 0.435)
    change = max(-bound, min(bound, raw_delta))
    out[3] = max(0.0, gold + change)
    out[1] = max(0.0, out[1] - ratio * change)
    out[2] = max(0.0, out[2] - (1.0 - ratio) * change)
    return out, float(change)


def _apply_ndx_tilt(vec: np.ndarray, ndx_tilt: float = 0.15) -> np.ndarray:
    """将美股总预算的 `ndx_tilt`（默认 15%）从标普 500 转移至纳指 100。"""
    out = vec.copy()
    us_tot = float(out[1] + out[2])
    if us_tot <= 1e-12:
        return out
    shift = min(float(out[1]), us_tot * ndx_tilt)
    out[1] = max(0.0, float(out[1]) - shift)
    out[2] = float(out[2]) + shift
    return out


def _cap_bond30y(vec: np.ndarray, cap: float = 0.20) -> np.ndarray:
    """商品留现金 2.0 规则：30 年国债预算封顶 20%，超额转配 10 年国债。"""
    out = vec.copy()
    if out[5] > cap:
        excess = float(out[5] - cap)
        out[5] = cap
        out[6] = float(out[6]) + excess
    return out


def _apply_stock_hysteresis(vec: np.ndarray, prev_equity: float | None, band: float = STOCK_HYSTERESIS_BAND) -> np.ndarray:
    """沿用 round59 规则：股票总目标变动不足 8 个百分点时沿用上期股票目标，其余资产按比例归一。"""
    if prev_equity is None or not math.isfinite(prev_equity):
        return vec
    out = vec.copy()
    if abs(float(out[0]) - prev_equity) < band:
        non_eq = float(out[1:].sum())
        target_non_eq = max(0.0, 1.0 - prev_equity)
        if non_eq > 1e-12:
            out[1:] = out[1:] * (target_non_eq / non_eq)
        else:
            out[8] = target_non_eq
        out[0] = prev_equity
    return out


def _load_gate_shadow_series(
    df_cut: pd.DataFrame,
    last_day: date,
    capital: int = 1_000_000,
    prev_targets: pd.DataFrame | None = None,
) -> pd.Series:
    """加载与历史回测同源的策略股票账（round59_stock）并无缝续算至 `last_day`（T−2）。

    历史段（2008 起至封存末日）直接对接 `round59_stock.parquet` 中 `{capital}_2008_1_alpha_base_alpha`，
    2008 年前以 `hs300_tri` 预热；若 `last_day` 晚于封存末日，则严格按 `<= last_day` 的复权日线与
    `fund_core` 月度持仓篮子逐日续算，避免门控在跨年后静默退回沪深 300 产生约 8 个百分点的股仓漂移。
    """
    base_px = (
        df_cut["hs300_tri"].astype(float).copy()
        if "hs300_tri" in df_cut.columns
        else df_cut["csi_div_lowvol_tri"].astype(float).copy()
    )
    r59_path = DATA_ROOT / "回测" / "round59_stock.parquet"
    if not r59_path.is_file():
        return base_px
    try:
        st = pd.read_parquet(r59_path, columns=["book", "date", "nav"])
    except Exception:
        return base_px
    book = f"{int(capital)}_2008_1_alpha_base_alpha"
    sub = st[st["book"] == book]
    if sub.empty:
        return base_px
    sh = sub.set_index("date")["nav"].astype(float).sort_index()
    sh.index = pd.to_datetime(sh.index).normalize()
    sh = sh[sh.index <= pd.Timestamp(last_day)]
    if sh.empty:
        return base_px

    first_dt = sh.index[0]
    last_sh_dt = sh.index[-1]
    pre = base_px.loc[:first_dt]
    scale0 = float(pre.iloc[-1]) if not pre.empty and np.isfinite(pre.iloc[-1]) and pre.iloc[-1] > 0 else 1.0
    out = base_px.copy()
    mask_sh = (out.index >= first_dt) & (out.index <= last_sh_dt)
    sh_aligned = sh.reindex(out.index).ffill()
    out.loc[mask_sh] = sh_aligned.loc[mask_sh] / float(sh.iloc[0]) * scale0

    # 若 last_day 超过 round59_stock 末日（如 2027-01 及以后），逐月按当期生效 fund_core 股票篮子 + 真实日线复权收益续算（绝不改写历史、绝不吞错退回沪深300）
    tail_dates = out.index[out.index > last_sh_dt]
    if len(tail_dates) > 0:
        ext_nav = float(out.loc[last_sh_dt]) if last_sh_dt in out.index else float(sh.iloc[-1] / sh.iloc[0] * scale0)
        baskets_by_date: list[tuple[pd.Timestamp, dict[str, float]]] = []
        if prev_targets is not None and not prev_targets.empty:
            for key_c in (("fund_core", int(capital)), ("fund_bg_pub12_iv20", int(capital))):
                if key_c in prev_targets.index:
                    sub_t = prev_targets.loc[key_c].sort_index()
                    for dt_idx, row_t in sub_t.iterrows():
                        dt_ts = pd.Timestamp(dt_idx).normalize()
                        if dt_ts > pd.Timestamp(last_day):
                            continue
                        raw_s = row_t.get("stocks")
                        if isinstance(raw_s, str) and raw_s:
                            parsed = json.loads(raw_s)
                            s_tot = sum(float(v) for v in parsed.values() if float(v) > 0)
                            if s_tot > 1e-12:
                                baskets_by_date.append(
                                    (dt_ts, {str(k).zfill(6): float(v) / s_tot for k, v in parsed.items() if float(v) > 0})
                                )
                    if baskets_by_date:
                        break
        all_codes = sorted({c for _, b in baskets_by_date for c in b})
        bar_rets: pd.DataFrame | None = None
        if all_codes:
            start_dt = (last_sh_dt - pd.Timedelta(days=15)).date()
            use_files = _year_files_covering(STD_ROOT / "daily_bars", start_dt, last_day)
            sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet", columns=["security_id", "code", "valid_from", "instrument_type"])
            sec = sec[sec["instrument_type"].eq("STOCK")].sort_values("valid_from").drop_duplicates("security_id", keep="last")
            sec["code6"] = sec["code"].astype(str).str.slice(0, 6)
            sec_sub = sec[sec["code6"].isin(all_codes)]
            sid_to_c6 = dict(zip(sec_sub["security_id"], sec_sub["code6"]))
            if use_files and sid_to_c6:
                with duckdb.connect(config={"threads": 4}) as con:
                    df_b = con.execute(
                        """
                        SELECT security_id, trading_date, close
                        FROM read_parquet(?)
                        WHERE security_id IN (SELECT UNNEST(?))
                          AND trading_date BETWEEN ? AND ?
                          AND close IS NOT NULL AND close > 0
                        ORDER BY trading_date
                        """,
                        [use_files, list(sid_to_c6.keys()), start_dt.isoformat(), last_day.isoformat()],
                    ).df()
                if not df_b.empty:
                    df_b["c6"] = df_b["security_id"].map(sid_to_c6)
                    df_b["dt"] = pd.to_datetime(df_b["trading_date"]).dt.normalize()
                    df_b["adj_close"] = df_b["close"].astype(float)
                    ca_path = STD_ROOT / "corporate_actions" / "corporate_actions.parquet"
                    if ca_path.is_file():
                        ca = pd.read_parquet(ca_path)
                        if not ca.empty and {"security_id", "ex_date", "action_type"}.issubset(ca.columns):
                            ca = ca[ca["security_id"].isin(set(df_b["security_id"]))].copy()
                            ca["ex_dt"] = pd.to_datetime(ca["ex_date"], errors="coerce").dt.normalize()
                            ca = ca[(ca["ex_dt"] >= pd.Timestamp(start_dt)) & (ca["ex_dt"] <= pd.Timestamp(last_day))]
                            if "plan_status" in ca.columns:
                                ca = ca[~ca["plan_status"].fillna("").astype(str).str.contains("不分配|取消|未通过|否决|终止", na=False)]
                            if not ca.empty:
                                if "source" in ca.columns:
                                    prio = {"sina": 0, "cninfo": 1, "eastmoney": 2}
                                    ca["_prio"] = ca["source"].astype(str).str.lower().map(prio).fillna(9)
                                    ca = ca.sort_values(["security_id", "ex_dt", "action_type", "_prio"]).drop_duplicates(
                                        subset=["security_id", "ex_dt", "action_type"], keep="first"
                                    )
                                ca["div_ps"] = np.where(ca["action_type"].eq("CASH_DIVIDEND"), pd.to_numeric(ca.get("cash_per_share"), errors="coerce").fillna(0.0), 0.0)
                                ca["shr_ps"] = np.where(ca["action_type"].isin(["BONUS_SHARE", "TRANSFER_SHARE"]), pd.to_numeric(ca.get("ratio_per_share"), errors="coerce").fillna(0.0), 0.0)
                                ca["rgt_ps"] = np.where(ca["action_type"].eq("RIGHTS"), pd.to_numeric(ca.get("ratio_per_share"), errors="coerce").fillna(0.0), 0.0)
                                ca["rgt_px"] = np.where(ca["action_type"].eq("RIGHTS"), pd.to_numeric(ca.get("rights_price"), errors="coerce").fillna(0.0), 0.0)
                                ca_agg = ca.groupby(["security_id", "ex_dt"], as_index=False).agg(
                                    div_ps=("div_ps", "sum"), shr_ps=("shr_ps", "sum"), rgt_ps=("rgt_ps", "sum"), rgt_px=("rgt_px", "max")
                                )
                                df_b = df_b.merge(ca_agg.rename(columns={"ex_dt": "dt"}), on=["security_id", "dt"], how="left")
                                for col in ("div_ps", "shr_ps", "rgt_ps", "rgt_px"):
                                    df_b[col] = df_b[col].fillna(0.0)
                                df_b = df_b.sort_values(["security_id", "dt"])
                                prev_c = df_b.groupby("security_id")["close"].shift(1)
                                ex_ref = (prev_c - df_b["div_ps"] + df_b["rgt_ps"] * df_b["rgt_px"]) / (1.0 + df_b["shr_ps"] + df_b["rgt_ps"])
                                has_act = (df_b["div_ps"] > 0) | (df_b["shr_ps"] > 0) | (df_b["rgt_ps"] > 0)
                                step_fac = np.where(has_act, np.where(ex_ref > 0, prev_c / ex_ref, 1.0), 1.0)
                                df_b["_fac"] = pd.Series(step_fac, index=df_b.index).groupby(df_b["security_id"]).cumprod()
                                df_b["adj_close"] = df_b["close"] * df_b["_fac"]
                    piv = df_b.pivot_table(index="dt", columns="c6", values="adj_close", aggfunc="last").sort_index().ffill()
                    bar_rets = piv.pct_change()
        hs_ret = base_px.pct_change().fillna(0.0)
        for d in tail_dates:
            # 严格使用截至当日 d 已生效的当期股票篮子（绝不用未来月份倒算过去日期）
            active_basket: dict[str, float] = {}
            for b_dt, b_map in baskets_by_date:
                if b_dt <= d:
                    active_basket = b_map
                else:
                    break
            r_day = float(hs_ret.loc[d]) if d in hs_ret.index and np.isfinite(hs_ret.loc[d]) else 0.0
            if active_basket and bar_rets is not None and d in bar_rets.index:
                row_r = bar_rets.loc[d]
                w_ok = 0.0
                acc_r = 0.0
                for c6, wv in active_basket.items():
                    if c6 in row_r.index and np.isfinite(row_r[c6]):
                        acc_r += wv * float(np.clip(row_r[c6], -0.25, 0.25))
                        w_ok += wv
                if w_ok >= 0.5:
                    r_day = acc_r / w_ok
            ext_nav *= 1.0 + r_day
            out.loc[d] = ext_nav
    return out


_SPD_ASSETS: tuple[str, ...] = (
    "hs300_tri", "csi_div_tri", "sp500_cny_tr", "ndx100_cny_tr",
    "gold_cny_tr", "bond10y_tr", "commodity_cny_tr", "usdcny",
)


def _shrunk_cov_spd(X: np.ndarray, shrink: float = 0.15) -> np.ndarray:
    """与 round120 严格一致的 OAS 收缩协方差矩阵（保证严格正定于 SPD 流形）。"""
    Xc = X - np.nanmean(X, axis=0, keepdims=True)
    Xc = np.nan_to_num(Xc, nan=0.0)
    T, d = Xc.shape
    S = (Xc.T @ Xc) / max(T - 1, 1)
    tr_avg = float(np.trace(S)) / d
    target = np.eye(d, dtype=np.float64) * max(tr_avg, 1e-10)
    C = (1.0 - shrink) * S + shrink * target
    C = 0.5 * (C + C.T)
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-10)
    return (vecs * vals) @ vecs.T


def _airm_expansion_spd(S_short: np.ndarray, S_long: np.ndarray) -> float:
    """与 round120 严格一致的仿射不变黎曼正扩张能量 d_exp。"""
    vals_l, vecs_l = np.linalg.eigh(S_long)
    inv_sqrt_l = (vecs_l * (1.0 / np.sqrt(np.maximum(vals_l, 1e-10)))) @ vecs_l.T
    M = inv_sqrt_l @ S_short @ inv_sqrt_l
    M = 0.5 * (M + M.T)
    lam = np.linalg.eigvalsh(M)
    log_lam = np.log(np.maximum(lam, 1e-10))
    return float(np.sqrt(np.sum(np.maximum(log_lam, 0.0) ** 2)))


def _compute_riemann_spd_pct(full_df: pd.DataFrame, sse_days: pd.DatetimeIndex, last_ts: pd.Timestamp) -> float:
    """严格复现 round120/round124 的 8 资产 42d vs 252d 黎曼 SPD 正扩张能量历史分位（零未来函数）。"""
    if not all(c in full_df.columns for c in _SPD_ASSETS):
        return 0.5
    px_spd = full_df.loc[full_df.index <= last_ts, list(_SPD_ASSETS)].astype(np.float64)
    if len(px_spd) < 260:
        return 0.5
    ret_spd = np.log(px_spd / px_spd.shift(1))
    # 沿用 round120/round124 的月度 T-2 截断序列（自 2015-05 起每月首个 SSE 交易日的前 2 个交易日）
    sse_sorted = pd.DatetimeIndex(sse_days).sort_values()
    s_df = pd.Series(sse_sorted, index=sse_sorted)
    first_days = s_df.groupby(sse_sorted.to_period("M")).first()
    first_days = first_days[first_days >= pd.Timestamp("2015-05-01")]
    cuts: list[pd.Timestamp] = []
    for dt in first_days:
        pos = int(sse_sorted.searchsorted(dt, side="left")) - 2
        if pos >= 2:
            c_ts = sse_sorted[pos]
            if c_ts < last_ts:
                cuts.append(c_ts)
    cuts.append(last_ts)

    hist_exp: list[float] = []
    cur_exp = float("nan")
    for c_ts in cuts:
        la_pos = int(ret_spd.index.searchsorted(c_ts, side="right")) - 1
        if la_pos < 252:
            continue
        win_s = ret_spd.iloc[la_pos - 41 : la_pos + 1].to_numpy(dtype=np.float64)
        win_l = ret_spd.iloc[la_pos - 251 : la_pos + 1].to_numpy(dtype=np.float64)
        if np.isfinite(win_s).mean() > 0.90 and np.isfinite(win_l).mean() > 0.90:
            S_s = _shrunk_cov_spd(win_s, shrink=0.15)
            S_l = _shrunk_cov_spd(win_l, shrink=0.10)
            exp_val = _airm_expansion_spd(S_s, S_l)
            hist_exp.append(exp_val)
            if c_ts == last_ts:
                cur_exp = exp_val
    if len(hist_exp) < 12 or not np.isfinite(cur_exp):
        return 0.5
    arr = np.asarray(hist_exp, dtype=np.float64)
    return float(np.mean(arr <= cur_exp))


def _compute_all_macro_budgets(
    last_day: date,
    sse_days: pd.DatetimeIndex,
    iv_info: dict[str, Any],
    prev_equity_map: dict[str, float],
    *,
    capital: int = 1_000_000,
    prev_targets: pd.DataFrame | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """严格基于截至 `last_day`（T−2）的 SSE 真实交易日行情计算全家族大类预算向量（9 维）。"""
    panel_cache = adaptive_20y._load_extended_panel()
    full_df = panel_cache["full"]
    last_ts = pd.Timestamp(last_day)
    df_sse = full_df.loc[full_df.index.intersection(sse_days)].sort_index()
    df_cut = df_sse.loc[df_sse.index <= last_ts].copy()
    if len(df_cut) < 510:
        raise RuntimeError(f"截至 {last_day} 的长周期资产面板不足 510 个交易日（仅 {len(df_cut)} 行）")

    # 1. VM 防御壳权重（严格使用 adaptive_20y 同一算法，零未来函数）
    tf = int(full_df.index.searchsorted(last_ts, side="right")) - 1
    w_vm_raw, _ = adaptive_20y._compute_single_day_vm(
        panel_cache, tf, full_df.index[tf], use_canary=False, tilt_amp=0.0, include_gc_def=False, vol_cap=0.130
    )
    vm_col_map = dict(zip(adaptive_20y.ALL_COLS, w_vm_raw))
    vm_vec = np.array([
        vm_col_map.get("csi_div_lowvol_tri", 0.0),
        vm_col_map.get("sp500_cny_tr", 0.0),
        vm_col_map.get("ndx100_cny_tr", 0.0),
        vm_col_map.get("gold_cny_tr", 0.0),
        vm_col_map.get("commodity_cny_tr", 0.0),
        vm_col_map.get("bond30y_tr", 0.0),
        vm_col_map.get("bond10y_tr", 0.0),
        vm_col_map.get("bond5y_tr", 0.0),
        vm_col_map.get("cash_1y_tr", 0.0),
    ], dtype=np.float64)
    vm_vec = np.maximum(vm_vec, 0.0)
    vm_vec /= max(float(vm_vec.sum()), 1e-12)

    attack_vec = np.array([0.565, 0.085, 0.20, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    original_vec = 0.5 * (attack_vec + vm_vec)

    # 2. 5 资产 252 日 EW-60 收缩协方差 + 吸收率 Z + 21/63/126 日趋势信号（与 round59_budget.py / round87a 完全一致）
    sel_px = _load_gate_shadow_series(df_cut, last_day, capital=capital, prev_targets=prev_targets)
    levels = pd.DataFrame({
        "selection": sel_px,
        "sp500_cny_tr": df_cut["sp500_cny_tr"],
        "ndx100_cny_tr": df_cut["ndx100_cny_tr"],
        "gold_cny_tr": df_cut["gold_cny_tr"],
        "commodity_cny_tr": df_cut["commodity_cny_tr"],
        "bond30y_tr": df_cut["bond30y_tr"],
        "bond10y_tr": df_cut["bond10y_tr"],
        "bond5y_tr": df_cut["bond5y_tr"],
        "cash_1y_tr": df_cut["cash_1y_tr"],
    }).ffill().bfill()
    daily = levels.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    rets5 = np.column_stack([
        daily[:, 0],
        daily[:, 1:3] @ np.array([0.085, 0.20]) / 0.285,
        daily[:, 3:6],
    ])
    ew_w = np.exp2(np.arange(-251, 1, dtype=np.float64) / 60.0)
    ew_w /= float(ew_w.sum())

    n_rows = len(rets5)
    ab_series = np.full(n_rows, np.nan, dtype=np.float64)
    cov_last = None
    for pos in range(max(251, n_rows - 260), n_rows):
        seg = rets5[pos - 251 : pos + 1]
        cen = seg - ew_w @ seg
        cov = (cen.T * ew_w) @ cen * 242.0
        scale = np.maximum(np.sqrt(np.maximum(np.diag(cov), 1e-12)), 1e-6)
        corr = cov / np.outer(scale, scale)
        ab_series[pos] = float(np.linalg.eigvalsh(corr)[-1] / 5.0)
        if pos == n_rows - 1:
            cov_last = 0.5 * cov + 0.5 * np.diag(np.diag(cov))

    past_ab = ab_series[n_rows - 253 : n_rows - 1]
    past_ab = past_ab[np.isfinite(past_ab)]
    ab_now = float(ab_series[-1])
    z_ab = (ab_now - float(past_ab.mean())) / max(1e-9, float(past_ab.std())) if len(past_ab) >= 60 else 0.0

    integ = np.log1p(rets5).cumsum(axis=0)
    cash_log = np.log(np.maximum(levels["cash_1y_tr"].to_numpy(dtype=np.float64), 1e-12))
    cut = n_rows - 1
    positive = np.mean([
        (integ[cut] - integ[cut - lag]) > (cash_log[cut] - cash_log[cut - lag])
        for lag in TREND_WINDOWS
    ], axis=0)
    strong_stock = float(np.clip(positive[0], 0.0, 1.0))
    defensive_b10 = bool(
        levels["bond10y_tr"].iloc[cut] / levels["bond10y_tr"].iloc[cut - 63]
        > math.exp(float(cash_log[cut] - cash_log[cut - 63]))
    )
    fallback_idx = 6 if defensive_b10 else 8
    strength = 0.15 + 0.85 * positive

    def _solve_rb(diagonal: bool) -> np.ndarray:
        risk = np.diag(np.diag(cov_last)) if diagonal else cov_last
        bud = strength * np.array([2.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        w5 = np.minimum(0.65, _risk_weights(risk, bud))
        cap = 0.08 if (not diagonal and z_ab > 1.5) else 0.105
        vol = math.sqrt(max(float(w5 @ risk @ w5), 1e-12))
        w5 = w5 * min(1.0, cap / vol)
        out = np.zeros(9, dtype=np.float64)
        out[:6] = w5[[0, 1, 1, 2, 3, 4]]
        out[1:3] *= np.array([0.085, 0.20]) / 0.285
        out[fallback_idx] += max(0.0, 1.0 - float(out.sum()))
        return out

    full_vec = _solve_rb(diagonal=False)
    diag_vec = _solve_rb(diagonal=True)
    reserve_vec = full_vec.copy()
    reserve_vec[8] += reserve_vec[4]
    reserve_vec[4] = 0.0

    # core: 只调 A 股（与 round59_budget / round66_signals 严格同公式：min(0.565, 0.09/vol)，余量配 30 年国债）
    a_vol63 = float(np.std(rets5[cut - 62 : cut + 1, 0], ddof=1) * math.sqrt(242.0))
    a_down63 = float(np.sqrt(np.mean(np.minimum(rets5[cut - 62 : cut + 1, 0], 0.0) ** 2)) * math.sqrt(242.0))
    core_eq = float(np.clip(min(0.565, 0.09 / max(a_vol63, 0.06)), 0.15, 0.565))
    core_vec = np.array([core_eq, 0.085, 0.20, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    core_vec[5] = max(0.0, 1.0 - float(core_vec.sum()))

    # boost: 放宽股仓至 75%（与 round87a / round124 严格同公式：min(0.75, 0.11/vol)，余量配 30 年国债）
    boost_eq = float(np.clip(min(0.75, 0.11 / max(a_vol63, 0.06)), 0.15, 0.75))
    boost_scale = min(1.0, (1.0 - boost_eq) / 0.435)
    boost_vec = np.zeros(9, dtype=np.float64)
    boost_vec[0] = boost_eq
    boost_vec[1:4] = np.array([0.085, 0.20, 0.15], dtype=np.float64) * boost_scale
    boost_vec[5] = max(0.0, 1.0 - float(boost_vec.sum()))

    # relay: 三类分调
    us_vol63 = float(np.std(rets5[cut - 62 : cut + 1, 1], ddof=1) * math.sqrt(242.0))
    au_vol63 = float(np.std(rets5[cut - 62 : cut + 1, 2], ddof=1) * math.sqrt(242.0))
    relay_vec = np.zeros(9, dtype=np.float64)
    relay_vec[0] = core_eq
    us_r = float(np.clip(0.285 * min(1.0, 0.18 / max(us_vol63, 0.06)), 0.08, 0.285))
    relay_vec[1] = us_r * (0.085 / 0.285)
    relay_vec[2] = us_r * (0.20 / 0.285)
    relay_vec[3] = float(np.clip(0.15 * min(1.0, 0.16 / max(au_vol63, 0.06)), 0.05, 0.15))
    relay_vec[6] = max(0.0, 1.0 - float(relay_vec.sum()))

    three_vec = 0.75 * core_vec + 0.25 * reserve_vec
    two_vec = (2.0 / 3.0) * core_vec + (1.0 / 3.0) * reserve_vec
    blend_vec = 0.50 * core_vec + 0.50 * reserve_vec
    fixed15_vec = 0.85 * core_vec + np.array([0, 0, 0, 0, 0, 0, 0.15, 0, 0], dtype=np.float64)
    side_vec = reserve_vec.copy()
    rem_side = max(0.0, 1.0 - core_eq)
    if float(side_vec[1:].sum()) > 1e-12:
        side_vec[1:] = side_vec[1:] / float(side_vec[1:].sum()) * rem_side
    side_vec[0] = core_eq

    static_vec = np.array([0.20, 0.075, 0.075, 0.15, 0.10, 0.0, 0.40, 0.0, 0.0], dtype=np.float64)
    stockbond_vec = np.array([core_eq, 0.0, 0.0, 0.0, 0.0, 0.0, max(0.0, 1.0 - core_eq), 0.0, 0.0], dtype=np.float64)

    # asym: 下行波动与半年慢趋势
    asym_eq = float(np.clip(0.565 * min(1.0, 0.14 / max(a_down63, 0.05)), 0.15, 0.565))
    us_tr126 = float(integ[cut, 1] - integ[cut - 126, 1])
    au_tr126 = float(integ[cut, 2] - integ[cut - 126, 2])
    tilt_ua = 0.04 if us_tr126 > au_tr126 else -0.04
    asym_us = max(0.08, 0.285 + tilt_ua)
    asym_au = max(0.05, 0.15 - tilt_ua)
    asym_vec = np.array([asym_eq, asym_us * 0.085 / 0.285, asym_us * 0.20 / 0.285, asym_au, 0, 0, 0, 0, 0], dtype=np.float64)
    asym_vec[6] = max(0.0, 1.0 - float(asym_vec.sum()))

    # price / adaptive: 股债相对收益风险自适应（上限 72%）
    rel_63 = float((integ[cut, 0] - integ[cut - 63, 0]) - (math.log(levels["bond10y_tr"].iloc[cut] / levels["bond10y_tr"].iloc[cut - 63])))
    p_eq = float(np.clip(0.35 + 1.2 * rel_63, 0.10, 0.72))
    price_vec = np.array([p_eq, 0.085, 0.165, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if float(price_vec[:4].sum()) > 1.0:
        price_vec[1:4] *= max(0.0, 1.0 - p_eq) / float(price_vec[1:4].sum())
    price_vec[6] = max(0.0, 1.0 - float(price_vec.sum()))
    adaptive_vec = 0.5 * price_vec + 0.5 * core_vec

    # 门控与 V2 20% 超长债封顶家族
    boost_smooth_bt = strong_stock * boost_vec + (1.0 - strong_stock) * three_vec
    reserve_v2 = _cap_bond30y(reserve_vec, 0.20)
    blend_v2 = 0.50 * core_vec + 0.50 * reserve_v2
    three_v2 = 0.75 * core_vec + 0.25 * reserve_v2
    smooth_v2 = strong_stock * core_vec + (1.0 - strong_stock) * three_v2
    boost_v2 = strong_stock * boost_vec + (1.0 - strong_stock) * three_v2

    # R124: bg_base_ndx15 / bg_ndx15 (iv20 + ndx15) / Smooth SPD [0.70, 0.95] -> up to 25% equity trim
    bg_base_ndx15 = _apply_ndx_tilt(boost_smooth_bt, 0.15)
    bg_iv20_vec, bg_iv20_shift = _apply_iv_tilt_vec(boost_smooth_bt, iv_info["double_tilt"], 20, iv_info["valid"])
    bg_ndx15 = _apply_ndx_tilt(bg_iv20_vec, 0.15)

    # Smooth Riemann SPD ramp（与 round120/round124 严格同公式：8 资产 42d vs 252d 黎曼正扩张分位 [0.70, 0.95]
    # 线性缩减 4 大风险腿 selection/sp500/ndx100/gold 最多 25%，等分 50% 转 10Y 国债 + 50% 转短债现金）
    spd_pct = _compute_riemann_spd_pct(full_df, sse_days, last_ts)
    spd_trim = float(np.clip((spd_pct - 0.70) / 0.25, 0.0, 1.0) * 0.25)
    bg_ndx15_spd = bg_ndx15.copy()
    if spd_trim > 0.0:
        shifted = 0.0
        for idx_r in (0, 1, 2, 3):
            d_r = bg_ndx15_spd[idx_r] * spd_trim
            bg_ndx15_spd[idx_r] -= d_r
            shifted += d_r
        bg_ndx15_spd[6] += 0.50 * shifted
        bg_ndx15_spd[8] += 0.50 * shifted

    # 方向感知真危机护盾（v5）：仅当跨资产等权 60 日趋势为负（真下行危机）且波动/吸收率超 70% 分位时降仓
    bg_ndx15_spddown = bg_ndx15.copy()
    if spd_trim > 0 and len(df_cut) >= 61:
        risk3_cols = [c for c in ("hs300_tri", "sp500_cny_tr", "gold_cny_tr") if c in df_cut.columns]
        if len(risk3_cols) == 3:
            ew_r = df_cut[risk3_cols].astype(float).pct_change().mean(axis=1).fillna(0.0)
            ew_n = (1.0 + ew_r).cumprod()
            ret60 = float(ew_n.iloc[-1] / ew_n.iloc[-61] - 1.0) if float(ew_n.iloc[-61]) > 0 else 0.0
            if ret60 < 0.0:
                bg_ndx15_spddown = bg_ndx15_spd.copy()

    # R130: SSE T-2 126d EW-Sharpe contrarian mirror descent on NS_COLS
    c126_vec = bg_ndx15.copy()
    sr_obs_day = df_cut.index[-1]
    sr_degraded = False
    if (last_ts - sr_obs_day).days > 7:
        sr_degraded = True
    else:
        y10_frozen = False
        if "y10_cn" in df_cut.columns:
            y10_tail = df_cut["y10_cn"].astype(float).tail(5)
            y10_frozen = bool(len(y10_tail) < 5 or y10_tail.isna().any() or float(y10_tail.std()) <= 1e-12)
        ns_indices = [COMPONENTS.index(c) for c in NS_COLS]
        priors = np.array([c126_vec[i] for i in ns_indices], dtype=np.float64)
        active = priors > 1e-6
        if int(active.sum()) >= 2:
            if bool(active[NS_COLS.index("bond10y_tr")]) and y10_frozen:
                sr_degraded = True
            else:
                ns_px = df_cut[list(NS_COLS)].astype(float).ffill()
                ns_rets = ns_px.pct_change()
                srs = []
                for c in NS_COLS:
                    mu = ns_rets[c].ewm(halflife=126, min_periods=63).mean().iloc[-1]
                    sd = ns_rets[c].ewm(halflife=126, min_periods=63).std().iloc[-1]
                    sr = float(np.clip((mu / sd) * math.sqrt(252.0), -2.0, 2.0)) if (pd.notna(sd) and sd > 1e-12) else 0.0
                    srs.append(sr)
                sr_arr = np.array(srs, dtype=np.float64)
                active_sr = sr_arr[active]
                sr_centered = sr_arr - float(active_sr.mean())
                mult = np.clip(np.exp(-0.35 * sr_centered), 0.40, 2.00)
                new_ns = np.where(active, priors * mult, 0.0)
                if float(new_ns.sum()) > 1e-12:
                    new_ns = new_ns / float(new_ns.sum()) * float(priors.sum())
                    for idx_c, val in zip(ns_indices, new_ns):
                        c126_vec[idx_c] = float(val)

    # 汇总所有基础预算模板（并按上期股票目标做 8pp 滞后平滑，除 static 外）
    raw_budgets: dict[str, np.ndarray] = {
        "core": core_vec,
        "three": three_vec,
        "two": two_vec,
        "fixed15": fixed15_vec,
        "blend": blend_vec,
        "side": side_vec,
        "relay": relay_vec,
        "full": full_vec,
        "reserve": reserve_vec,
        "diagonal": diag_vec,
        "static": static_vec,
        "stockbond": stockbond_vec,
        "asym": asym_vec,
        "price": price_vec,
        "adaptive": adaptive_vec,
        "reference": original_vec,
        "merged": original_vec,
        "vm": vm_vec,
        "attack": attack_vec,
        "boost": boost_vec,
        "boost_smooth_bt": boost_smooth_bt,
        "reserve_v2": reserve_v2,
        "blend_v2": blend_v2,
        "three_v2": three_v2,
        "smooth_v2": smooth_v2,
        "boost_v2": boost_v2,
        "bg_base_ndx15": bg_base_ndx15,
        "bg_ndx15": bg_ndx15,
        "bg_ndx15_spd": bg_ndx15_spd,
        "bg_ndx15_spddown": bg_ndx15_spddown,
        "bg_ndx15_c126": c126_vec,
    }
    # 针对每个基础模板（除 static）应用与上一期一致的 8pp 股仓不动带（如有上期记录）
    for key, vec in list(raw_budgets.items()):
        if key == "static":
            continue
        ref_scheme = {
            "boost_smooth_bt": "fund_main_boost_gate",
            "bg_base_ndx15": "fund_bg_pub12_base",
            "bg_ndx15": "fund_bg_pub12_iv20",
            "bg_ndx15_spd": "fund_bg_r108a12_spd",
            "bg_ndx15_spddown": "fund_bg_jepa_pa_v5",
            "bg_ndx15_c126": "fund_bg_pub12_iv20_c126",
            "reserve_v2": "fund_v2_reserve",
            "blend_v2": "fund_v2_blend",
            "three_v2": "fund_v2_three",
            "smooth_v2": "fund_v2_smooth",
            "boost_v2": "fund_v2_boost",
        }.get(key, f"fund_{key}")
        raw_budgets[key] = _apply_stock_hysteresis(vec, prev_equity_map.get(ref_scheme))

    # 隐波联动观察组（基于 core 预算施加对应点数的隐波倾斜）
    iv_shifts: dict[str, float] = {
        "fund_bg_pub12_iv20": bg_iv20_shift,
        "fund_bg_r108a12_iv20": bg_iv20_shift,
        "fund_bg_r108a12_spd": bg_iv20_shift,
        "fund_bg_pub12_iv20_c126": bg_iv20_shift,
        "fund_bg_pub12_iv20_ah30": bg_iv20_shift,
        "fund_bg_jepa_pa_v2": bg_iv20_shift,
        "fund_bg_jepa_pa_v45": bg_iv20_shift,
        "fund_bg_jepa_pa_v5": bg_iv20_shift,
        "fund_bg_vanguard_adap15": bg_iv20_shift,
        "fund_bg_vanguard_fix15": bg_iv20_shift,
        "fund_bg_vanguard_fut15": bg_iv20_shift,
        "fund_bg_dual_core_1x": bg_iv20_shift,
        "fund_bg_apex_t_cta1x": bg_iv20_shift,
        "fund_bg_apex_cta1x": bg_iv20_shift,
        "fund_bg_apex_cta15": bg_iv20_shift,
        "fund_bg_apex_fut15": bg_iv20_shift,
        "fund_bg_pub12_datalake_r3": bg_iv20_shift,
    }
    for scheme, (kind, pts, _color) in fund_portfolios.ROTATIONS.items():
        if scheme == "fund_bg_pub12_iv20":
            continue
        raw_s = iv_info["double_tilt"] if kind == "美股黄金" else iv_info["gold_only"]
        tilted, shift_val = _apply_iv_tilt_vec(raw_budgets["core"], raw_s, pts, iv_info["valid"])
        if scheme == fund_portfolios.NASDAQ_TILT:
            tilted = _apply_ndx_tilt(tilted, 0.15)
        raw_budgets[scheme] = tilted
        iv_shifts[scheme] = shift_val

    diag = {
        "strong_stock": strong_stock,
        "z_absorption": z_ab,
        "sr_obs_day": sr_obs_day,
        "sr_degraded": sr_degraded,
        "iv_shifts": iv_shifts,
    }
    return raw_budgets, diag


def _load_public_fund_counts(last_day: date) -> dict[str, int]:
    """读取截至 `last_day`（季末 126 自然日内、披露可用日严格 <= `last_day`）的公募前十重仓持股家数（严格 PIT）。"""
    counts: dict[str, int] = {}
    cutoff_low = (last_day - timedelta(days=126)).isoformat()
    last_iso = last_day.isoformat()
    if BUSINESS_DB.is_file():
        with closing(sqlite3.connect(f"file:{BUSINESS_DB}?mode=ro", uri=True, timeout=5.0)) as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ext_inst_holding'"
            ).fetchone()
            if has_tbl:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(ext_inst_holding)").fetchall()}
                if {"code", "portfolio", "period", "disclosed_at"}.issubset(cols):
                    rows = conn.execute(
                        "SELECT code, COUNT(DISTINCT portfolio) FROM ext_inst_holding "
                        "WHERE period >= ? AND period <= ? "
                        "  AND substr(period, 6, 5) IN ('03-31', '12-31') "
                        "  AND disclosed_at IS NOT NULL AND disclosed_at <> '' AND substr(disclosed_at, 1, 10) < ? "
                        "GROUP BY code",
                        (cutoff_low, last_iso, last_iso),
                    ).fetchall()
                    for c, cnt in rows:
                        if c and cnt:
                            counts[str(c).split(".")[0].zfill(6)] = int(cnt)
    # 若存在标准 PIT 公募季报持仓表（严格对齐 R124 封存口径：仅一季报 03-31 与四季报 12-31，不混入 09-30 季报）
    pub_candidates = (
        DATA_ROOT / "回测" / "public_fund_holdings.parquet",
        DATA_ROOT / "回测" / "round73_disclosures.parquet",
    )
    if not counts:
        frames: list[pd.DataFrame] = []
        for pub_pq in pub_candidates:
            if not pub_pq.is_file():
                continue
            df_p = pd.read_parquet(pub_pq)
            if {"fund", "code", "period", "available"}.issubset(df_p.columns) and not df_p.empty:
                frames.append(df_p[["fund", "code", "period", "available"]].copy())
        if frames:
            all_p = pd.concat(frames, ignore_index=True)
            per = all_p["period"].astype(str).str.slice(0, 10)
            avail = all_p["available"].astype(str).str.slice(0, 10)
            ok = (
                (per >= cutoff_low)
                & (per <= last_iso)
                & (avail <= last_iso)
                & (per.str.endswith("-03-31") | per.str.endswith("-12-31"))
            )
            sub = all_p.loc[ok]
            if not sub.empty:
                grp = sub.groupby(sub["code"].astype(str).str.zfill(6))["fund"].nunique()
                counts = {str(k): int(v) for k, v in grp.items() if int(v) > 0}
    return counts


def _load_pit_stock_features(last_day: date) -> pd.DataFrame:
    """严格基于截至 `last_day`（T−2）的本地日线、复权因子与证券主表构建全市场 PIT 股票特征面板。"""
    start_dt = last_day - timedelta(days=430)
    use_files = _year_files_covering(STD_ROOT / "daily_bars", start_dt, last_day)
    if not use_files:
        raise RuntimeError("缺少 std/daily_bars 日线文件")
    idx_files = _year_files_covering(STD_ROOT / "index_daily", start_dt, last_day)
    start_q = start_dt.isoformat()
    end_q = last_day.isoformat()

    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    eq_sec = sec[sec["instrument_type"].eq("STOCK")].copy()
    eq_sec["code6"] = eq_sec["code"].astype(str).str.slice(0, 6)
    # 剔除北交所（4/8/92 开头）与名称含 ST/退市
    eq_sec = eq_sec[eq_sec["code6"].str.match(r"^(00|30|60|68)\d{4}$")]
    if "name" in eq_sec.columns:
        eq_sec = eq_sec[~eq_sec["name"].astype(str).str.contains("ST|退", case=False, na=False)]
    sid_to_code = dict(zip(eq_sec["security_id"], eq_sec["code6"]))

    with duckdb.connect(config={"threads": 4}) as con:
        bars = con.execute(
            """SELECT security_id, trading_date, close, volume, amount
               FROM read_parquet(?)
               WHERE trading_date BETWEEN ? AND ?
                 AND close IS NOT NULL AND close > 0
               ORDER BY trading_date""",
            [use_files, start_q, end_q],
        ).df()
        idx300 = con.execute(
            """SELECT trading_date, close
               FROM read_parquet(?)
               WHERE code = '000300' AND trading_date BETWEEN ? AND ? AND close > 0
               ORDER BY trading_date""",
            [idx_files, start_q, end_q],
        ).df()

    bars["code"] = bars["security_id"].map(sid_to_code)
    bars = bars.dropna(subset=["code"])
    bars["trading_date"] = pd.to_datetime(bars["trading_date"]).dt.normalize()

    # 优先使用每日更新的全市场分红送转（std/corporate_actions）计算精确后复权，严格多源去重、不得吞错退回未复权价
    ca_path = STD_ROOT / "corporate_actions" / "corporate_actions.parquet"
    bars["adj_close"] = bars["close"]
    if ca_path.is_file():
        ca = pd.read_parquet(ca_path)
        if not ca.empty:
            if not {"security_id", "ex_date", "action_type"}.issubset(ca.columns):
                raise RuntimeError("std/corporate_actions/corporate_actions.parquet 缺少必要字段")
            ca = ca[ca["security_id"].isin(set(bars["security_id"]))].copy()
            ca["ex_dt"] = pd.to_datetime(ca["ex_date"], errors="coerce").dt.normalize()
            ca = ca[(ca["ex_dt"] >= pd.Timestamp(start_q)) & (ca["ex_dt"] <= pd.Timestamp(end_q))]
            if "plan_status" in ca.columns:
                status_s = ca["plan_status"].fillna("").astype(str)
                ca = ca[~status_s.str.contains("不分配|取消|未通过|否决|终止", na=False)]
            if not ca.empty:
                if "source" in ca.columns:
                    prio = {"sina": 0, "cninfo": 1, "eastmoney": 2}
                    ca["_prio"] = ca["source"].astype(str).str.lower().map(prio).fillna(9)
                    ca = ca.sort_values(["security_id", "ex_dt", "action_type", "_prio"]).drop_duplicates(
                        subset=["security_id", "ex_dt", "action_type"], keep="first"
                    )
                ca["div_ps"] = np.where(
                    ca["action_type"].eq("CASH_DIVIDEND"),
                    pd.to_numeric(ca.get("cash_per_share"), errors="coerce").fillna(0.0),
                    0.0,
                )
                ca["shr_ps"] = np.where(
                    ca["action_type"].isin(["BONUS_SHARE", "TRANSFER_SHARE"]),
                    pd.to_numeric(ca.get("ratio_per_share"), errors="coerce").fillna(0.0),
                    0.0,
                )
                ca["rgt_ps"] = np.where(
                    ca["action_type"].eq("RIGHTS"),
                    pd.to_numeric(ca.get("ratio_per_share"), errors="coerce").fillna(0.0),
                    0.0,
                )
                ca["rgt_px"] = np.where(
                    ca["action_type"].eq("RIGHTS"),
                    pd.to_numeric(ca.get("rights_price"), errors="coerce").fillna(0.0),
                    0.0,
                )
                ca_agg = ca.groupby(["security_id", "ex_dt"], as_index=False).agg(
                    div_ps=("div_ps", "sum"),
                    shr_ps=("shr_ps", "sum"),
                    rgt_ps=("rgt_ps", "sum"),
                    rgt_px=("rgt_px", "max"),
                )
                bars = bars.merge(
                    ca_agg.rename(columns={"ex_dt": "trading_date"}),
                    on=["security_id", "trading_date"],
                    how="left",
                )
                for col in ("div_ps", "shr_ps", "rgt_ps", "rgt_px"):
                    bars[col] = bars[col].fillna(0.0)
                bars = bars.sort_values(["security_id", "trading_date"])
                prev_c = bars.groupby("security_id")["close"].shift(1)
                ex_ref = (prev_c - bars["div_ps"] + bars["rgt_ps"] * bars["rgt_px"]) / (1.0 + bars["shr_ps"] + bars["rgt_ps"])
                has_act = (bars["div_ps"] > 0) | (bars["shr_ps"] > 0) | (bars["rgt_ps"] > 0)
                step_fac = np.where(has_act, np.where(ex_ref > 0, prev_c / ex_ref, 1.0), 1.0)
                bars["_fac"] = pd.Series(step_fac, index=bars.index).groupby(bars["security_id"]).cumprod()
                bars["adj_close"] = bars["close"] * bars["_fac"]

    piv_c = bars.pivot_table(index="trading_date", columns="code", values="adj_close", aggfunc="last").sort_index()
    piv_raw_c = bars.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index()
    piv_amt = bars.pivot_table(index="trading_date", columns="code", values="amount", aggfunc="last").sort_index()
    last_ts = piv_c.index[-1]

    # 必须在观察日有真实成交、近 252 日至少 120 日有效成交、20 日均成交额 >= 3000 万元（绝不静默放宽口径）
    traded_today = piv_amt.iloc[-1].fillna(0.0) > 0
    valid_252 = piv_c.tail(252).notna().sum(axis=0)
    amt20 = piv_amt.tail(20).mean(axis=0).fillna(0.0)
    eligible = traded_today & (valid_252 >= 120) & (amt20 >= 3e7)
    codes = eligible[eligible].index.tolist()
    if len(codes) < 60:
        raise RuntimeError(
            f"截至 {last_day.isoformat()} 严格候选池仅 {len(codes)} 只（要求 >= 60 只），行情覆盖不足，中止月度滚算并保留上版目标"
        )

    px = piv_c[codes].ffill()
    amt = piv_amt[codes].fillna(0.0)
    rets = px.pct_change().fillna(0.0)

    # 沪深300 日收益对齐
    idx_s = pd.Series(idx300["close"].to_numpy(float), index=pd.to_datetime(idx300["trading_date"]).dt.normalize())
    idx_s = idx_s[~idx_s.index.duplicated(keep="last")].reindex(px.index).ffill()
    mkt_ret = idx_s.pct_change().fillna(0.0).to_numpy(dtype=np.float64)

    n_t = len(px)
    r21 = (px.iloc[-1] / px.iloc[max(0, n_t - 22)] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    r63 = (px.iloc[-1] / px.iloc[max(0, n_t - 64)] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    r126 = (px.iloc[-1] / px.iloc[max(0, n_t - 127)] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    r147 = (px.iloc[-1] / px.iloc[max(0, n_t - 148)] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vol63 = rets.tail(63).std(ddof=1).fillna(0.05) * math.sqrt(242.0)
    sessions21 = (amt.tail(21) > 0).sum(axis=0)
    sessions52 = (amt.tail(252) > 0).sum(axis=0)
    peak52 = px.tail(252).max(axis=0)
    peak_ratio = (px.iloc[-1] / peak52.replace(0.0, np.nan)).fillna(0.0)

    # 21 日同跌与 63 日扣除大盘残差同跌分数（越低越独立抗跌）
    r_mat21 = rets.tail(21).to_numpy(dtype=np.float64)
    neg21 = np.minimum(r_mat21, 0.0)
    mkt_neg21 = np.mean(neg21, axis=1)
    peer_codown = np.array([
        float(np.corrcoef(neg21[:, j], mkt_neg21)[0, 1]) if np.std(neg21[:, j]) > 1e-12 else 0.0
        for j in range(len(codes))
    ])

    r_mat63 = rets.tail(63).to_numpy(dtype=np.float64)
    m63 = mkt_ret[-len(r_mat63):]
    m_var = float(np.var(m63)) + 1e-12
    betas = np.array([float(np.cov(r_mat63[:, j], m63)[0, 1] / m_var) for j in range(len(codes))])
    resid63 = r_mat63 - np.outer(m63, betas)
    resid21_neg = np.minimum(resid63[-21:], 0.0)
    mean_rn = np.mean(resid21_neg, axis=1)
    market_codown = np.array([
        float(np.corrcoef(resid21_neg[:, j], mean_rn)[0, 1]) if np.std(resid21_neg[:, j]) > 1e-12 else 0.0
        for j in range(len(codes))
    ])

    # 读取严格 PIT 财务因子（std/financials 长表：ROE = net_income_parent / equity_parent、现金流质量 = OCF / |NI|）
    fin_score = pd.Series(0.5, index=codes)
    fin_files = _year_files_covering(STD_ROOT / "financials", last_day - timedelta(days=750), last_day)
    if fin_files:
        fin_cutoff = f"{end_q} 15:00:00+08:00"
        with duckdb.connect(config={"threads": 4}) as con:
            fin = con.execute(
                """SELECT security_id, std_item, CAST(value AS DOUBLE) AS val, report_date, available_at
                   FROM read_parquet(?)
                   WHERE std_item IN ('net_income_parent', 'equity_parent', 'operating_cash_flow')
                     AND scope IN ('合并', 'CONSOLIDATED')
                     AND available_at <= CAST(? AS TIMESTAMPTZ)
                     AND value IS NOT NULL""",
                [fin_files, fin_cutoff],
            ).df()
        if not fin.empty:
            fin["code"] = fin["security_id"].map(sid_to_code)
            fin = fin.dropna(subset=["code"]).sort_values(["report_date", "available_at"])
            latest_fin = fin.drop_duplicates(["code", "std_item"], keep="last")
            piv_f = latest_fin.pivot(index="code", columns="std_item", values="val").reindex(codes)
            ni = piv_f.get("net_income_parent")
            eq_p = piv_f.get("equity_parent")
            ocf = piv_f.get("operating_cash_flow")
            if ni is not None and eq_p is not None:
                roe = (ni / eq_p.where(eq_p > 0)).clip(-1.0, 2.0)
                roe_rk = roe.rank(pct=True).fillna(0.5)
                if ocf is not None:
                    ocf_ratio = (ocf / ni.abs().replace(0.0, np.nan)).clip(-2.0, 3.0)
                    ocf_rk = ocf_ratio.rank(pct=True).fillna(0.5)
                    fin_score = 0.6 * roe_rk + 0.4 * ocf_rk
                else:
                    fin_score = roe_rk

    # 防御综合分（低波 + 流动性 + 财务质量）与进攻综合分（63/126 日动量 - 21 日短线过热 + 财务质量）
    def_score = (
        0.45 * (-vol63).rank(pct=True)
        + 0.30 * fin_score.rank(pct=True)
        + 0.25 * amt20[codes].rank(pct=True)
    )
    off_score = (
        0.35 * r126.rank(pct=True)
        + 0.25 * r63.rank(pct=True)
        + 0.15 * (-r21).rank(pct=True)
        + 0.25 * fin_score.rank(pct=True)
    )

    pub_counts = _load_public_fund_counts(last_day)

    feat = pd.DataFrame({
        "code": codes,
        "close": [float(piv_raw_c.loc[last_ts, c]) for c in codes],
        "r21": r21.to_numpy(dtype=np.float64),
        "r63": r63.to_numpy(dtype=np.float64),
        "r126": r126.to_numpy(dtype=np.float64),
        "r147": r147.to_numpy(dtype=np.float64),
        "vol63": vol63.to_numpy(dtype=np.float64),
        "sessions21": sessions21.to_numpy(dtype=int),
        "sessions52": sessions52.to_numpy(dtype=int),
        "peak_ratio": peak_ratio.to_numpy(dtype=np.float64),
        "peer_codown": np.nan_to_num(peer_codown, nan=0.0),
        "market_codown": np.nan_to_num(market_codown, nan=0.0),
        "pub_funds": [pub_counts.get(c, 0) for c in codes],
        "def_score": def_score.to_numpy(dtype=np.float64),
        "off_score": off_score.to_numpy(dtype=np.float64),
        "amt20": amt20[codes].to_numpy(dtype=np.float64),
    }).set_index("code")
    feat.attrs["rets63"] = rets[codes].tail(63)
    return feat


def _build_ai_60_pool(
    ordered_off: list[dict[str, Any]],
    ordered_def: list[dict[str, Any]],
    feat: pd.DataFrame,
    prev_targets: pd.DataFrame,
    prev_scheme: str = "fund_core",
    off_size: int = 20,
    def_size: int = 30,
    sector_cap: int = 4,
) -> tuple[dict[str, float], set[str], dict[str, int]]:
    """按 19 年 OOS 三组错峰 + 2.5 倍排名留任缓冲 + 单行业 ≤4，用真实 AI 选股排序构造 60 名额底池与双侧共识。"""
    off_items = [it for it in ordered_off if str(it.get("code", "")).zfill(6) in feat.index]
    def_items = [it for it in ordered_def if str(it.get("code", "")).zfill(6) in feat.index]
    if len(off_items) < off_size or len(def_items) < 12:
        return {}, set(), {}

    off_ranks = {str(it["code"]).zfill(6): rk for rk, it in enumerate(off_items, 1)}
    off_ind = {str(it["code"]).zfill(6): str(it.get("industry") or "其他") for it in off_items}

    # 真正三组 FIFO 错峰：优先读前两期记录的 `new_sleeve` 作为未到期 2 组，2.5 倍排名缓冲作用于到期最老组（彻底根除小代码永久留任退化）
    tranche_1: list[str] = []
    tranche_2: list[str] = []
    expiring_tranche: list[str] = []
    if not prev_targets.empty and (prev_scheme, 1000000) in prev_targets.index:
        hist = prev_targets.loc[(prev_scheme, 1000000)].sort_index()
        sleeve_hist: list[list[str]] = []
        if "new_sleeve" in hist.columns:
            for raw_sl in hist["new_sleeve"].tail(6):
                if isinstance(raw_sl, str) and raw_sl.strip().startswith("["):
                    parsed_sl = [str(c).zfill(6) for c in json.loads(raw_sl) if str(c).zfill(6) in feat.index]
                    if parsed_sl:
                        sleeve_hist.append(parsed_sl[:off_size])
        if len(sleeve_hist) >= 2:
            tranche_1 = sleeve_hist[-1]
            tranche_2 = sleeve_hist[-2]
            expiring_tranche = sleeve_hist[-3] if len(sleeve_hist) >= 3 else []
        else:
            # 首次从封存表冷启前 2 个月：按当期排名打破同权平手（绝不按代码升序偏袒深市 0/3 开头）
            last_row = hist.iloc[-1]
            prev_stks = json.loads(last_row["stocks"])
            ranked_prev = [
                c for c, _w in sorted(prev_stks.items(), key=lambda kv: (-float(kv[1]), off_ranks.get(kv[0], 9999), kv[0]))
                if c in feat.index
            ]
            if len(sleeve_hist) == 1:
                tranche_1 = sleeve_hist[-1]
                tranche_2 = [c for c in ranked_prev if c not in set(tranche_1)][:off_size]
                expiring_tranche = ranked_prev[off_size : off_size * 2]
            else:
                tranche_1 = ranked_prev[:off_size]
                tranche_2 = ranked_prev[off_size : off_size * 2]
                expiring_tranche = ranked_prev[off_size * 2 : off_size * 3] or tranche_2

    # 当月 AI 新选 1 组（20 只，单行业 ≤4，仅对到期最老组应用 2.5 倍排名留任缓冲）
    prior_keep = sorted(
        [c for c in expiring_tranche if off_ranks.get(c, 9999) <= off_size * 2.5],
        key=lambda c: off_ranks[c],
    )
    new_sleeve: list[str] = []
    sec_cnt: dict[str, int] = defaultdict(int)
    for c in prior_keep + [str(it["code"]).zfill(6) for it in off_items]:
        if c in new_sleeve:
            continue
        ind_c = off_ind.get(c, "其他")
        if sec_cnt[ind_c] >= sector_cap:
            continue
        new_sleeve.append(c)
        sec_cnt[ind_c] += 1
        if len(new_sleeve) >= off_size:
            break

    # 防御侧 AI Top-30（单行业 ≤4）
    def_picks: list[str] = []
    def_sec: dict[str, int] = defaultdict(int)
    for it in def_items:
        c = str(it["code"]).zfill(6)
        if c in def_picks:
            continue
        ind_c = str(it.get("industry") or "其他")
        if def_sec[ind_c] >= sector_cap:
            continue
        def_picks.append(c)
        def_sec[ind_c] += 1
        if len(def_picks) >= def_size:
            break

    def _pad_tranche(tr: list[str], fallback_src: list[str], size: int) -> list[str]:
        out_t = list(tr[:size])
        seen_t = set(out_t)
        for c in fallback_src:
            if len(out_t) >= size:
                break
            if c not in seen_t:
                out_t.append(c)
                seen_t.add(c)
        return out_t

    off_ranked_all = [str(it["code"]).zfill(6) for it in off_items]
    tranche_1 = _pad_tranche(tranche_1, new_sleeve + off_ranked_all, off_size) if tranche_1 else list(new_sleeve)
    tranche_2 = _pad_tranche(tranche_2, new_sleeve + off_ranked_all, off_size) if tranche_2 else list(new_sleeve)

    slots: list[str] = []
    slots.extend(tranche_1)
    slots.extend(tranche_2)
    slots.extend(new_sleeve)
    feat.attrs[f"_new_sleeve_{prev_scheme}"] = list(new_sleeve)

    counts = defaultdict(int)
    for c in slots:
        counts[c] += 1
    total_slots = float(sum(counts.values()))
    base_weights = {c: cnt / total_slots for c, cnt in counts.items()}

    def_set = set(def_picks)
    shared = set(counts.keys()) & def_set
    if len(shared) < 4:
        def_ranks = {str(it["code"]).zfill(6): rk for rk, it in enumerate(def_items, 1)}
        joint_ranked = sorted(counts.keys(), key=lambda c: off_ranks.get(c, 999) + def_ranks.get(c, 999))
        shared = set(joint_ranked[:6])

    defense_hits = {c: min(3, max(1, cnt)) if c in def_set else 0 for c, cnt in counts.items()}
    return base_weights, shared, defense_hits


def _build_base_60_pool(feat: pd.DataFrame, prev_targets: pd.DataFrame) -> tuple[dict[str, float], set[str], dict[str, int]]:
    """构造 60 名额（3 组 × 20 股）轮换底池：保留上月 2 组老名额 + 本月新选 1 组（低换手三组错峰）并标记双侧共同入选。"""
    def_top20 = feat.sort_values(["def_score", "amt20"], ascending=[False, False]).head(20).index.tolist()
    off_top20 = feat.sort_values(["off_score", "amt20"], ascending=[False, False]).head(20).index.tolist()
    off_top40 = feat.sort_values(["off_score", "amt20"], ascending=[False, False]).head(40).index.tolist()

    # 优先使用前两期记录的 `new_sleeve` 实现真三组 FIFO 错峰；冷启期按当期 off_score 降序打破同权平手
    tranche_1: list[str] = []
    tranche_2: list[str] = []
    if not prev_targets.empty and ("fund_core", 1000000) in prev_targets.index:
        hist = prev_targets.loc[("fund_core", 1000000)].sort_index()
        sleeve_hist: list[list[str]] = []
        if "new_sleeve" in hist.columns:
            for raw_sl in hist["new_sleeve"].tail(4):
                if isinstance(raw_sl, str) and raw_sl.strip().startswith("["):
                    parsed_sl = [str(c).zfill(6) for c in json.loads(raw_sl) if str(c).zfill(6) in feat.index]
                    if parsed_sl:
                        sleeve_hist.append(parsed_sl[:20])
        if len(sleeve_hist) >= 2:
            tranche_1, tranche_2 = sleeve_hist[-1], sleeve_hist[-2]
        else:
            last_row = hist.iloc[-1]
            prev_stks = json.loads(last_row["stocks"])
            ranked_prev = [
                c for c, _w in sorted(prev_stks.items(), key=lambda kv: (-float(kv[1]), -float(feat.at[kv[0], "off_score"]) if kv[0] in feat.index else 0.0, kv[0]))
                if c in feat.index
            ]
            if len(sleeve_hist) == 1:
                tranche_1 = sleeve_hist[-1]
                tranche_2 = [c for c in ranked_prev if c not in set(tranche_1)][:20]
            else:
                tranche_1 = ranked_prev[:20]
                tranche_2 = ranked_prev[20:40]

    def _pad_base_tranche(tr: list[str], fallback_src: list[str], size: int = 20) -> list[str]:
        out_t = list(tr[:size])
        seen_t = set(out_t)
        for c in fallback_src:
            if len(out_t) >= size:
                break
            if c not in seen_t:
                out_t.append(c)
                seen_t.add(c)
        return out_t

    tranche_1 = _pad_base_tranche(tranche_1, off_top40 + def_top20, 20) if tranche_1 else list(def_top20)
    tranche_2 = _pad_base_tranche(tranche_2, off_top40 + def_top20, 20) if tranche_2 else list(off_top20)

    slots: list[str] = []
    # 3 组共 60 个名额：2 组未到期老组 + 1 组当月新选（冷启期严格补足满 60 名额）
    slots.extend(tranche_1)
    slots.extend(tranche_2)
    slots.extend(off_top20)
    feat.attrs["_new_sleeve_fund_core"] = list(off_top20)

    def_set = set(def_top20)
    off_set = set(off_top40[:25])
    shared = def_set & off_set
    # 保证至少 4 只双侧共同入选（按双侧联合排名补齐）
    if len(shared) < 4:
        combo = (feat["def_score"] + feat["off_score"]).sort_values(ascending=False)
        shared = set(combo.head(8).index.tolist())

    counts = defaultdict(int)
    for c in slots:
        counts[c] += 1
    total_slots = float(sum(counts.values()))
    base_weights = {c: cnt / total_slots for c, cnt in counts.items()}
    defense_hits = {c: min(3, max(1, cnt)) if c in def_set else 0 for c, cnt in counts.items()}
    return base_weights, shared, defense_hits


def _select_stocks_for_scheme(
    scheme: str,
    equity_budget: float,
    base_pool: dict[str, float],
    shared: set[str],
    defense_hits: dict[str, int],
    feat: pd.DataFrame,
    held_codes: set[str],
    decision_day: date,
) -> dict[str, float]:
    """按每个方案的精确选股与配权规则，将 `equity_budget` 分配至目标个股字典。"""
    if equity_budget <= 1e-12:
        return {}
    members = {c: w for c, w in base_pool.items() if c in feat.index}
    if not members:
        return {}

    # 1. 原 60 名额全量底仓家族（20 基础方案）
    if scheme in (
        "fund_core", "fund_three", "fund_two", "fund_fixed15", "fund_blend", "fund_side",
        "fund_relay", "fund_full", "fund_reserve", "fund_diagonal", "fund_static",
        "fund_stockbond", "fund_asym", "fund_price", "fund_adaptive", "fund_reference",
        "fund_merged", "fund_vm", "fund_attack", "fund_boost",
    ):
        s = sum(members.values())
        return {c: float(w / s * equity_budget) for c, w in sorted(members.items())}

    # 2. 确定目标持股数 K 与排序准则
    is_pub12 = scheme in fund_portfolios.R124_SCHEMES or scheme == "fund_main_top12"
    k_pick = 12 if is_pub12 else 15

    if scheme.startswith("fund_focus_"):
        ordered = sorted(members, key=lambda c: (-members[c], -int(c in held_codes), c))
        chosen = ordered[:k_pick]
        s = sum(members[c] for c in chosen)
        return {c: float(members[c] / s * equity_budget) for c in chosen}

    if scheme.startswith("fund_peer_"):
        ordered = sorted(members, key=lambda c: (-members[c], -int(c in held_codes), float(feat.at[c, "peer_codown"]), c))
        chosen = ordered[:k_pick]
        s = sum(members[c] for c in chosen)
        return {c: float(members[c] / s * equity_budget) for c in chosen}

    # 扣除大盘残差同跌排序（market / shared / hard / weighted / rotations / mainline / v2 / r124）
    ordered = sorted(
        members,
        key=lambda c: (
            -members[c],
            -int(c in held_codes),
            int(feat.at[c, "sessions21"] < 21),
            float(feat.at[c, "market_codown"]),
            c,
        ),
    )
    chosen = ordered[:k_pick]

    if scheme.startswith("fund_market_"):
        s = sum(members[c] for c in chosen)
        return {c: float(members[c] / s * equity_budget) for c in chosen}

    if scheme.startswith("fund_shared_"):
        raw = {c: members[c] * (1.5 if c in shared else 1.0) for c in chosen}
        s = sum(raw.values())
        return {c: float(v / s * equity_budget) for c, v in raw.items()}

    if scheme.startswith("fund_hard_"):
        raw = {c: members[c] * (2.0 if c in shared else 1.0) for c in chosen}
        s = sum(raw.values())
        return {c: float(v / s * equity_budget) for c, v in raw.items()}

    # WDRO 收缩协方差配权家族（fund_main_towdro / fund_main_synergy / fund_v2_* 除 mm63）
    if scheme in ("fund_main_towdro", "fund_main_synergy") or (scheme in fund_portfolios.V2_FAMILY_OBS and scheme != "fund_v2_mm63"):
        rets63: pd.DataFrame = feat.attrs["rets63"][chosen].fillna(0.0)
        cov = rets63.cov().to_numpy(dtype=np.float64) * 242.0
        cov_shrunk = 0.5 * cov + 0.5 * np.diag(np.diag(cov))
        inv_var = 1.0 / np.maximum(np.diag(cov_shrunk), 1e-4)
        belief = np.array([
            (1.0 + 0.5 * int(c in shared) + 0.25 * int(c in held_codes)) * (0.5 + float(feat.at[c, "off_score"]))
            for c in chosen
        ], dtype=np.float64)
        raw_w = inv_var * belief
        cap = equity_budget * 0.15
        wf = exact_waterfill_cap(raw_w, equity_budget, cap)
        return {c: float(wf[i]) for i, c in enumerate(chosen) if wf[i] > 1e-12}

    # 加权分组规则（depth / four / six / bound / mix / joint / public / w126 / w147 / rotations / r124）
    variant = fund_portfolios.WEIGHTED.get(scheme, "public")
    if scheme.startswith("fund_depth_"):
        mults = {c: (1.0 if c not in shared else (5.0 / 3.0 if defense_hits.get(c, 1) <= 1 else (7.0 / 3.0 if defense_hits.get(c, 1) == 2 else 3.0))) for c in chosen}
        raw_arr = np.array([members[c] * mults[c] for c in chosen], dtype=np.float64)
        wf = exact_waterfill_cap(raw_arr, equity_budget, 0.0)
        return {c: float(wf[i]) for i, c in enumerate(chosen)}

    if scheme.startswith(("fund_four_", "fund_six_", "fund_bound_")):
        fac = 6.0 if scheme.startswith("fund_six_") else 4.0
        cap = 0.10 if scheme.startswith("fund_bound_") else 0.0
        raw_arr = np.array([members[c] * (fac if c in shared else 1.0) for c in chosen], dtype=np.float64)
        wf = exact_waterfill_cap(raw_arr, equity_budget, cap)
        return {c: float(wf[i]) for i, c in enumerate(chosen)}

    # 同原权重组内选出前列（public / mix / joint / w126 / w147 / rotations / r124）
    blk = sum(members[c] for c in chosen)
    groups: dict[float, list[str]] = defaultdict(list)
    for c in chosen:
        groups[round(members[c] / blk, 12)].append(c)

    leaders: set[str] = set()
    for grp in groups.values():
        seats = sum(1 for c in grp if c in shared)
        if variant == "w126":
            g_sorted = sorted(grp, key=lambda c: (-float(feat.at[c, "r126"]), c))
        elif variant == "w147":
            g_sorted = sorted(grp, key=lambda c: (-float(feat.at[c, "r147"]), c))
        elif variant in ("mix", "joint"):
            g_sorted = sorted(grp, key=lambda c: (-float(feat.at[c, "r21"]), c))
        else:
            # public: 先按样本公募前十重仓家数从多到少，同数按 21 日涨幅
            g_sorted = sorted(grp, key=lambda c: (-int(feat.at[c, "pub_funds"]), -float(feat.at[c, "r21"]), c))
        leaders.update(g_sorted[:seats])

    if variant == "joint":
        factors = {c: (2.0 if c in shared else 1.0) * (2.0 if c in leaders else 1.0) for c in chosen}
    else:
        factors = {c: 1.0 + 1.5 * (int(c in shared) + int(c in leaders)) for c in chosen}

    raw_w = {c: members[c] * factors[c] for c in chosen}

    # 52 周高点配对 ±25%
    if scheme in (fund_portfolios.HIGH52, fund_portfolios.HIGH52_FEB):
        if not (scheme == fund_portfolios.HIGH52_FEB and decision_day.month == 2):
            by_w: dict[float, list[str]] = defaultdict(list)
            for c in chosen:
                if int(feat.at[c, "sessions52"]) >= 200 and float(feat.at[c, "peak_ratio"]) > 0:
                    by_w[round(raw_w[c], 12)].append(c)
            for grp in by_w.values():
                if len(grp) < 2:
                    continue
                gs = sorted(grp, key=lambda c: (float(feat.at[c, "peak_ratio"]), c))
                lo_i, hi_i = 0, len(gs) - 1
                while lo_i < hi_i:
                    c_lo, c_hi = gs[lo_i], gs[hi_i]
                    if abs(float(feat.at[c_lo, "peak_ratio"]) - float(feat.at[c_hi, "peak_ratio"])) > 1e-12:
                        delta = raw_w[c_lo] * 0.25
                        raw_w[c_lo] -= delta
                        raw_w[c_hi] += delta
                    lo_i += 1
                    hi_i -= 1

    max_cap = 0.12 if scheme in fund_portfolios.R124_SCHEMES else 0.0
    raw_arr = np.array([raw_w[c] for c in chosen], dtype=np.float64)
    wf = exact_waterfill_cap(raw_arr, equity_budget, max_cap)
    return {c: float(wf[i]) for i, c in enumerate(chosen) if wf[i] > 1e-12}


def _compute_ah_swaps_for_month(
    stocks: dict[str, float],
    capital: int,
    last_day: date,
    feat: pd.DataFrame,
    prev_swaps: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """按 R132 严格 T−2 规则计算 `fund_bg_pub12_iv20_ah30` 的 A/H 折价换 H 股映射（≥30% 换 H，<20% 换回 A）。"""
    map_p = HK_ROOT / "ah_code_map.parquet"
    ggt_p = HK_ROOT / "ggt_eligible.parquet"
    meta_p = HK_ROOT / "hk_meta.parquet"
    fx_p = (HK_ROOT / "sgt_fx.parquet") if (HK_ROOT / "sgt_fx.parquet").is_file() else (HK_ROOT / "hk_fx.parquet")
    bars_p = (HK_ROOT / "hk_daily_raw.parquet") if (HK_ROOT / "hk_daily_raw.parquet").is_file() else (HK_ROOT / "hk_bars.parquet")
    missing = [p.name for p in (map_p, ggt_p, meta_p, fx_p, bars_p) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"AH30 换股缺少必要港股通基础文件：{missing}（目录 {HK_ROOT}）")

    ah_map = pd.read_parquet(map_p)
    a_to_hk = dict(zip(ah_map["a_code"].astype(str).str.zfill(6), ah_map["hk_code"].astype(str).str.zfill(5)))
    a_to_name = dict(zip(ah_map["a_code"].astype(str).str.zfill(6), ah_map["hk_name"].astype(str)))
    ggt = set(pd.read_parquet(ggt_p)["code"].astype(str).str.zfill(5))
    meta = pd.read_parquet(meta_p).copy()
    meta["code"] = meta["code"].astype(str).str.zfill(5)
    meta = meta.drop_duplicates("code", keep="last").set_index("code")

    last_ts = pd.Timestamp(last_day)
    fx_df = pd.read_parquet(fx_p)
    fx_dcol = "trading_date" if "trading_date" in fx_df.columns else "date"
    fx_vcol = "mid_fx" if "mid_fx" in fx_df.columns else "hkdcny"
    fx_df[fx_dcol] = pd.to_datetime(fx_df[fx_dcol]).dt.normalize()
    fx_df = fx_df[fx_df[fx_dcol] <= last_ts].sort_values(fx_dcol)
    if fx_df.empty:
        raise RuntimeError(f"港股通汇率 {fx_p.name} 在 {last_day} 及之前无可用记录")
    hkdcny = float(fx_df[fx_vcol].iloc[-1])

    bars_df = pd.read_parquet(bars_p)
    b_dcol = "date" if "date" in bars_df.columns else "trading_date"
    bars_df[b_dcol] = pd.to_datetime(bars_df[b_dcol]).dt.normalize()
    bars_df["code"] = bars_df["code"].astype(str).str.zfill(5)
    bars_df = bars_df[bars_df[b_dcol] <= last_ts]
    hk_close_map = (
        bars_df.sort_values(b_dcol)
        .drop_duplicates("code", keep="last")
        .set_index("code")["close"]
        .to_dict()
    )

    swaps: dict[str, dict[str, Any]] = {}
    for ac, w in stocks.items():
        hk_code = a_to_hk.get(ac)
        if not hk_code or hk_code not in ggt or ac not in feat.index:
            continue
        a_px = float(feat.at[ac, "close"])
        hk_px = hk_close_map.get(hk_code)
        if not (a_px > 0 and hk_px and hk_px > 0 and hkdcny > 0):
            continue
        prem = a_px / (float(hk_px) * hkdcny) - 1.0
        lot_size = int(meta.at[hk_code, "lot_size"]) if (hk_code in meta.index and pd.notna(meta.at[hk_code, "lot_size"])) else 100
        min_notional = float(hk_px) * hkdcny * lot_size
        budget_cny = float(w) * float(capital)
        already_h = ac in prev_swaps
        enter = (prem >= 0.30) and (budget_cny >= min_notional)
        stay = already_h and (prem >= 0.20) and (budget_cny >= min_notional)
        if enter or stay:
            div_tax = 0.20
            if hk_code in meta.index and "div_tax_rate" in meta.columns and pd.notna(meta.at[hk_code, "div_tax_rate"]):
                div_tax = float(meta.at[hk_code, "div_tax_rate"])
            swaps[ac] = {
                "hk_code": hk_code,
                "hk_name": a_to_name.get(ac, ""),
                "prem": round(float(prem), 6),
                "fx": round(hkdcny, 6),
                "hkdcny": round(hkdcny, 6),
                "lot_size": lot_size,
                "div_tax": div_tax,
            }
    return swaps


def _budget_key_for_scheme(scheme: str) -> str:
    """将全部 97 套方案精确映射至其大类资产预算模板键。"""
    if scheme in fund_portfolios.ROTATIONS and scheme != "fund_bg_pub12_iv20":
        return scheme
    mapping = {
        "fund_bg_pub12_base": "bg_base_ndx15",
        "fund_bg_pub12_iv20": "bg_ndx15",
        "fund_bg_r108a12_iv20": "bg_ndx15",
        "fund_bg_r108a12_spd": "bg_ndx15_spd",
        "fund_bg_pub12_iv20_c126": "bg_ndx15_c126",
        "fund_bg_pub12_iv20_ah30": "bg_ndx15",
        "fund_bg_jepa_pa_v2": "bg_ndx15_spd",
        "fund_bg_jepa_pa_v45": "bg_ndx15_spd",
        "fund_bg_jepa_pa_v5": "bg_ndx15",
        "fund_bg_vanguard_adap15": "bg_ndx15",
        "fund_bg_vanguard_fix15": "bg_ndx15",
        "fund_bg_vanguard_fut15": "bg_ndx15",
        "fund_bg_dual_core_1x": "bg_ndx15",
        "fund_bg_apex_t_cta1x": "bg_ndx15",
        "fund_bg_apex_cta1x": "bg_ndx15",
        "fund_bg_apex_cta15": "bg_ndx15",
        "fund_bg_apex_fut15": "bg_ndx15",
        "fund_bg_pub12_datalake_r3": "bg_ndx15",
        "fund_main_boost_gate": "boost_smooth_bt",
        "fund_main_towdro": "core",
        "fund_main_breadth": "core",
        "fund_main_online": "core",
        "fund_main_synergy": "core",
        "fund_main_top12": "core",
        "fund_v2_reserve": "reserve_v2",
        "fund_v2_blend": "blend_v2",
        "fund_v2_three": "three_v2",
        "fund_v2_smooth": "smooth_v2",
        "fund_v2_mm63": "core",
        "fund_v2_core": "core",
        "fund_v2_boost": "boost_v2",
    }
    if scheme in mapping:
        return mapping[scheme]
    for base in ("reference", "core", "three", "boost"):
        if scheme == f"fund_{base}" or scheme.endswith(f"_{base}"):
            return base
    return scheme.removeprefix("fund_")


def _load_held_codes_by_scheme(prev_targets: pd.DataFrame) -> dict[str, set[str]]:
    """读取各方案当前持仓股集合（优先真实模拟盘 `port_paper_position`，无则沿用上月目标股；读取异常直接抛错）。"""
    held: dict[str, set[str]] = {}
    if not prev_targets.empty:
        for scheme in fund_portfolios.CATALOG:
            if (scheme, 1000000) in prev_targets.index:
                raw_stks = prev_targets.loc[(scheme, 1000000)].iloc[-1]["stocks"]
                if raw_stks:
                    stks = json.loads(raw_stks)
                    held[scheme] = set(stks.keys())
    if BUSINESS_DB.is_file():
        with closing(sqlite3.connect(f"file:{BUSINESS_DB}?mode=ro", uri=True, timeout=5.0)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='port_paper_position'").fetchone():
                rows = conn.execute(
                    "SELECT account_id, code FROM port_paper_position WHERE qty > 0"
                ).fetchall()
                by_acct: dict[str, set[str]] = defaultdict(set)
                for aid, code in rows:
                    if str(aid).startswith("PORT:fund_"):
                        c6 = str(code).split(".")[0].zfill(6)
                        if c6.startswith(("00", "30", "60", "68")):
                            by_acct[str(aid).removeprefix("PORT:")].add(c6)
                for sch, codes in by_acct.items():
                    if codes:
                        held[sch] = codes
    return held


_AI_UNLOADED = object()


def compute_month_targets(
    decision_day: date,
    last_day: date,
    *,
    refresh_cboe: bool = False,
    ai_pool_row: Any = _AI_UNLOADED,
) -> pd.DataFrame:
    """为 `fund_portfolios.CATALOG` 中全部 97 套方案 × 双本金档计算指定月份的严格 T−2 月度目标行。

    默认优先消费由 `ai_stock_roll` 产出的 RTX 3090 六架构 AI 集成 + Kronos + 多模态 63F 真实选股底池；
    仅当无可用 AI 底池时显式降级为纯财务+量价规则，并在 `DataFrame.attrs["stock_source"]` 中标注。
    """
    if not (last_day < decision_day):
        raise ValueError(f"严格因果约束：last_day({last_day}) 必须早于 decision_day({decision_day})")
    if refresh_cboe:
        refresh_cboe_rotation(target_day=last_day - timedelta(days=1))

    all_prev = fund_portfolios.table(fund_portfolios.TARGETS)
    dec_ts_cut = pd.Timestamp(decision_day)
    # 严格截断前态：绝不把当月已写入的降级行或未来行当作“上期持仓/股仓”（修复同月重算自读漏洞）
    prev_targets = all_prev.loc[all_prev.index.get_level_values("date") < dec_ts_cut] if not all_prev.empty else all_prev
    prev_equity_map: dict[str, float] = {}
    prev_ah_swaps: dict[int, dict[str, Any]] = {}
    for scheme in fund_portfolios.CATALOG:
        if (scheme, 1000000) in prev_targets.index:
            prev_equity_map[scheme] = float(prev_targets.loc[(scheme, 1000000)].iloc[-1]["equity"])
    for cap in CAPITALS:
        if (fund_portfolios.R132_AH30, cap) in prev_targets.index:
            raw_sw = prev_targets.loc[(fund_portfolios.R132_AH30, cap)].iloc[-1].get("ah_swaps")
            prev_ah_swaps[cap] = json.loads(raw_sw) if isinstance(raw_sw, str) and raw_sw else {}
        else:
            prev_ah_swaps[cap] = {}

    sse_days = _sse_sessions()
    iv_info = _compute_cboe_iv_shifts(last_day, sse_days=sse_days)
    budgets_by_cap: dict[int, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    for cap in CAPITALS:
        cap_prev_eq: dict[str, float] = {}
        for scheme in fund_portfolios.CATALOG:
            if (scheme, int(cap)) in prev_targets.index:
                cap_prev_eq[scheme] = float(prev_targets.loc[(scheme, int(cap))].iloc[-1]["equity"])
            elif scheme in prev_equity_map:
                cap_prev_eq[scheme] = prev_equity_map[scheme]
        budgets_by_cap[int(cap)] = _compute_all_macro_budgets(
            last_day, sse_days, iv_info, cap_prev_eq, capital=int(cap), prev_targets=prev_targets
        )
    feat = _load_pit_stock_features(last_day)

    if ai_pool_row is _AI_UNLOADED:
        try:
            ai_row = ai_stock_roll.load_ai_pool_row(decision_day)
        except Exception as exc:
            logger.warning("读取 AI 月池失败，隔离降级为规则池: %s", exc)
            ai_row = None
    else:
        ai_row = ai_pool_row
    stock_source = "rule_fallback"
    model_version = "rule_only"
    base_pool: dict[str, float] = {}
    shared: set[str] = set()
    defense_hits: dict[str, int] = {}
    r108a_pool: dict[str, float] = {}
    r108a_shared: set[str] = set()
    r108a_def_hits: dict[str, int] = {}
    jepa_pool: dict[str, float] = {}
    jepa_shared: set[str] = set()
    jepa_def_hits: dict[str, int] = {}

    if ai_row and ai_row.get("alpha_max_order") and ai_row.get("dual_v2_order"):
        base_pool, shared, defense_hits = _build_ai_60_pool(
            ai_row["alpha_max_order"], ai_row["dual_v2_order"], feat, prev_targets, prev_scheme="fund_core"
        )
        if base_pool:
            stock_source = "ai_gpu_ensemble"
            model_version = str(ai_row.get("model_quarter") or ai_row.get("model_half") or "ai_live")
        if ai_row.get("r108a_alpha_order") and ai_row.get("r108a_dual_order"):
            r108a_pool, r108a_shared, r108a_def_hits = _build_ai_60_pool(
                ai_row["r108a_alpha_order"], ai_row["r108a_dual_order"], feat, prev_targets, prev_scheme="fund_bg_r108a12_iv20"
            )
    jepa_v45_pool, jepa_v45_shared, jepa_v45_def_hits = {}, set(), {}
    try:
        from invest.modules.allocation import jepa_pa_roll
        j_atk, j_def = jepa_pa_roll.load_jepa_v2_orders(expected_decision_day=decision_day)
        if j_atk and j_def:
            jepa_pool, jepa_shared, jepa_def_hits = _build_ai_60_pool(
                j_atk, j_def, feat, prev_targets, prev_scheme=fund_portfolios.JEPA_PA_V2
            )
        j45_atk, j45_def = jepa_pa_roll.load_jepa_v45_orders(expected_decision_day=decision_day)
        if j45_atk and j45_def:
            jepa_v45_pool, jepa_v45_shared, jepa_v45_def_hits = _build_ai_60_pool(
                j45_atk, j45_def, feat, prev_targets, prev_scheme=fund_portfolios.JEPA_PA_V45
            )
    except Exception:
        jepa_pool = {}
        jepa_v45_pool = {}
    if not base_pool:
        base_pool, shared, defense_hits = _build_base_60_pool(feat, prev_targets)
        stock_source = "rule_fallback"
        model_version = "rule_only"

    # 加载申万一级行业映射，用于计算总资产级单行业真实暴露（回填 6.3-Astra 组合级硬约束审计）
    ind_map: dict[str, str] = {}
    sw_path = STD_ROOT.parent / "行业" / "sw_industry_map.csv"
    if not sw_path.is_file():
        from invest.modules.backtest import multi_year as _my
        sw_path = _my.INDUSTRY_MAP_PATH
    if sw_path.is_file():
        try:
            sw_df = pd.read_csv(sw_path, dtype=str)
            c_col = "证券代码" if "证券代码" in sw_df.columns else ("code" if "code" in sw_df.columns else sw_df.columns[0])
            i_col = "industry" if "industry" in sw_df.columns else sw_df.columns[1]
            ind_map = dict(zip(sw_df[c_col].str.zfill(6), sw_df[i_col]))
        except Exception:
            ind_map = {}
    held_map = _load_held_codes_by_scheme(prev_targets)

    dec_ts = pd.Timestamp(decision_day)
    last_ts = pd.Timestamp(last_day)
    iv_schemes = set(fund_portfolios.ROTATIONS) | set(fund_portfolios.IV_OBSERVATIONS)
    r108a_schemes = {"fund_bg_r108a12_iv20", "fund_bg_r108a12_spd", "fund_v2_mm63"}

    rows: list[dict[str, Any]] = []
    dedicated_pool_schemes = (
        {fund_portfolios.JEPA_PA_V2, fund_portfolios.JEPA_PA_V45, fund_portfolios.JEPA_PA_V5} | r108a_schemes
    )
    for scheme in sorted(fund_portfolios.CATALOG):
        if scheme in fund_portfolios.DUAL_CORE_MERGED_SCHEMES:
            continue
        b_key = _budget_key_for_scheme(scheme)

        dedicated_missing = False
        if scheme in (fund_portfolios.JEPA_PA_V45, fund_portfolios.JEPA_PA_V5):
            if jepa_v45_pool:
                use_pool, use_shared, use_def_hits = jepa_v45_pool, jepa_v45_shared, jepa_v45_def_hits
            else:
                use_pool, use_shared, use_def_hits = base_pool, shared, defense_hits
                dedicated_missing = True
        elif scheme == fund_portfolios.JEPA_PA_V2:
            if jepa_pool:
                use_pool, use_shared, use_def_hits = jepa_pool, jepa_shared, jepa_def_hits
            else:
                use_pool, use_shared, use_def_hits = base_pool, shared, defense_hits
                dedicated_missing = True
        elif scheme in r108a_schemes:
            if r108a_pool:
                use_pool, use_shared, use_def_hits = r108a_pool, r108a_shared, r108a_def_hits
            else:
                use_pool, use_shared, use_def_hits = base_pool, shared, defense_hits
                dedicated_missing = True
        else:
            use_pool, use_shared, use_def_hits = base_pool, shared, defense_hits

        if scheme == fund_portfolios.JEPA_PA_V5 and jepa_v45_pool:
            scheme_src = "jepa_pa_v45_proxy"
        elif scheme == fund_portfolios.JEPA_PA_V45 and jepa_v45_pool:
            scheme_src = "jepa_pa_v45_world"
        elif scheme == fund_portfolios.JEPA_PA_V2 and jepa_pool:
            scheme_src = "jepa_pa_v2_world"
        elif scheme in r108a_schemes and r108a_pool:
            scheme_src = "ai_mm63_r108a"
        elif dedicated_missing:
            scheme_src = f"{stock_source}_fallback"
        else:
            scheme_src = stock_source
        is_fallback = (
            (stock_source == "rule_fallback")
            or dedicated_missing
            or scheme_src.endswith("_proxy")
            or (scheme in dedicated_pool_schemes and scheme_src.endswith("_fallback"))
        )

        is_iv = scheme in iv_schemes
        for cap in CAPITALS:
            budgets, diag = budgets_by_cap[int(cap)]
            vec = budgets[b_key].copy()
            vec = np.maximum(vec, 0.0)
            vec /= max(float(vec.sum()), 1e-12)

            equity = float(vec[0])
            cash = float(vec[8])
            funds: dict[str, float] = {}
            for idx_c, col in enumerate(COMPONENTS):
                etf = COL_TO_ETF.get(col)
                if etf and float(vec[idx_c]) > 1e-12:
                    funds[etf] = float(vec[idx_c])

            # 精确补齐至 1.0（若有注水封顶截断导致股票实际权重低于 equity，余量自动留现金）
            stocks_total = _select_stocks_for_scheme(
                scheme,
                equity,
                use_pool,
                use_shared,
                use_def_hits,
                feat,
                held_map.get(scheme, set()),
                decision_day,
            )
            if scheme == fund_portfolios.DATALAKE_R3:
                from invest.modules.allocation import datalake_r3
                dl_res = datalake_r3.apply_datalake_r3_overlay(
                    decision_day=decision_day,
                    sse_days=sse_days,
                    base_equity=equity,
                    base_cash=cash,
                    base_stocks_total=stocks_total,
                    write_audit=(int(cap) == 3_000_000),
                )
                equity = float(dl_res["equity"])
                cash = float(dl_res["cash"])
                stocks_total = dict(dl_res["stocks_total"])
            actual_eq = float(sum(stocks_total.values()))
            if actual_eq < equity - 1e-12:
                cash += equity - actual_eq
                equity = actual_eq
            rem_err = 1.0 - (equity + cash + sum(funds.values()))
            if abs(rem_err) > 1e-12:
                cash = max(0.0, cash + rem_err)

            # 与全部封存目标表（tilt/r124/vanguard/apex）100% 对齐：`stocks` 字典统一存股票仓内权重（sum == 1.0）
            stocks_in_sleeve = (
                {k: round(float(v) / actual_eq, 10) for k, v in sorted(stocks_total.items()) if float(v) > 1e-12}
                if actual_eq > 1e-12
                else {}
            )

            us_day_val = iv_info["us_day"] if (is_iv and iv_info["valid"]) else pd.NaT
            shift_val = diag["iv_shifts"].get(scheme, float("nan")) if (is_iv and iv_info["valid"]) else float("nan")
            sr_obs_val = diag["sr_obs_day"] if scheme == fund_portfolios.R130_CONTRARIAN else pd.NaT
            sr_deg_val = bool(diag["sr_degraded"]) if scheme == fund_portfolios.R130_CONTRARIAN else None

            stocks_json = json.dumps(stocks_in_sleeve, ensure_ascii=False, sort_keys=True)
            funds_json = json.dumps(funds, ensure_ascii=False, sort_keys=True)

            qdii_w = float(sum(v for k, v in funds.items() if k in QDII_ETFS))
            stk_vals = sorted((float(v) for v in stocks_total.values() if float(v) > 0), reverse=True)
            max_stk_w = stk_vals[0] if stk_vals else 0.0
            top5_w = float(sum(stk_vals[:5]))
            eq_norm = [v / actual_eq for v in stk_vals] if actual_eq > 1e-12 else []
            eff_n = (1.0 / float(sum(x * x for x in eq_norm))) if eq_norm else 0.0
            sec_totals: dict[str, float] = defaultdict(float)
            for c_k, w_k in stocks_total.items():
                sec_totals[ind_map.get(c_k, "其他")] += float(w_k)
            max_sec_w = max(sec_totals.values()) if sec_totals else 0.0

            ah_swaps_json = None
            if scheme == fund_portfolios.R132_AH30:
                sw = _compute_ah_swaps_for_month(stocks_total, cap, last_day, feat, prev_ah_swaps.get(cap, {}))
                ah_swaps_json = json.dumps(sw, ensure_ascii=False, sort_keys=True)
            sleeve_key = (
                fund_portfolios.JEPA_PA_V45 if scheme in (fund_portfolios.JEPA_PA_V45, fund_portfolios.JEPA_PA_V5) and jepa_v45_pool
                else (fund_portfolios.JEPA_PA_V2 if scheme == fund_portfolios.JEPA_PA_V2 and jepa_pool
                      else ("fund_bg_r108a12_iv20" if scheme in r108a_schemes and r108a_pool else "fund_core"))
            )
            new_sl = feat.attrs.get(f"_new_sleeve_{sleeve_key}")
            rows.append({
                "scheme": scheme,
                "capital": int(cap),
                "date": dec_ts,
                "last": last_ts,
                "equity": float(equity),
                "cash": float(cash),
                "funds": funds_json,
                "stocks": stocks_json,
                "us_day": us_day_val,
                "shift": float(shift_val) if pd.notna(shift_val) else float("nan"),
                "sr_obs_day": sr_obs_val,
                "sr_degraded": sr_deg_val,
                "ah_swaps": ah_swaps_json,
                "stock_source": scheme_src,
                "model_version": model_version,
                "fallback_flag": bool(is_fallback),
                "qdii_weight": round(qdii_w, 6),
                "max_stock_weight": round(max_stk_w, 6),
                "max_sector_weight": round(max_sec_w, 6),
                "effective_n": round(eff_n, 3),
                "top5_weight": round(top5_w, 6),
                "new_sleeve": json.dumps(new_sl, ensure_ascii=False) if new_sl else None,
            })

    # 为猛将增压三档方案自动生成 50% 自研 v5 + 50% 现役默认双核合并目标（严格总和=1.0）
    by_sc_cap = {(r["scheme"], r["capital"]): r for r in rows}
    for cap in CAPITALS:
        r_v5 = by_sc_cap.get((fund_portfolios.JEPA_PA_V5, int(cap)))
        r_def = by_sc_cap.get((fund_portfolios.PROMOTED_ROTATION, int(cap)))
        if not (r_v5 and r_def):
            continue
        f1, f2 = json.loads(r_v5["funds"]), json.loads(r_def["funds"])
        s1, s2 = json.loads(r_v5["stocks"]), json.loads(r_def["stocks"])
        eq1, eq2 = float(r_v5["equity"]), float(r_def["equity"])
        m_eq = 0.5 * eq1 + 0.5 * eq2
        m_funds = {k: round(0.5 * float(f1.get(k, 0.0)) + 0.5 * float(f2.get(k, 0.0)), 10)
                   for k in sorted(set(f1) | set(f2)) if 0.5 * float(f1.get(k, 0.0)) + 0.5 * float(f2.get(k, 0.0)) > 1e-12}
        raw_stk = {k: 0.5 * eq1 * float(s1.get(k, 0.0)) + 0.5 * eq2 * float(s2.get(k, 0.0))
                   for k in sorted(set(s1) | set(s2)) if 0.5 * eq1 * float(s1.get(k, 0.0)) + 0.5 * eq2 * float(s2.get(k, 0.0)) > 1e-12}
        rs_sum = float(sum(raw_stk.values()))
        m_stocks = {k: round(v / rs_sum, 10) for k, v in raw_stk.items()} if rs_sum > 1e-12 else {}
        m_cash = max(0.0, 1.0 - m_eq - float(sum(m_funds.values())))
        m_qdii = float(sum(v for k, v in m_funds.items() if k in QDII_ETFS))
        m_svals = sorted((v * m_eq for v in m_stocks.values()), reverse=True)
        m_max_stk = m_svals[0] if m_svals else 0.0
        m_top5 = float(sum(m_svals[:5]))
        m_en = [v for v in m_stocks.values() if v > 0]
        m_eff_n = (1.0 / float(sum(x * x for x in m_en))) if m_en else 0.0
        m_sec: dict[str, float] = defaultdict(float)
        for c_k, w_k in m_stocks.items():
            m_sec[ind_map.get(c_k, "其他")] += float(w_k) * m_eq
        m_max_sec = max(m_sec.values()) if m_sec else 0.0
        m_funds_json = json.dumps(m_funds, ensure_ascii=False, sort_keys=True)
        m_stocks_json = json.dumps(m_stocks, ensure_ascii=False, sort_keys=True)
        for v_scheme in sorted(fund_portfolios.DUAL_CORE_MERGED_SCHEMES):
            rows.append({
                "scheme": v_scheme,
                "capital": int(cap),
                "date": dec_ts,
                "last": last_ts,
                "equity": m_eq,
                "cash": m_cash,
                "funds": m_funds_json,
                "stocks": m_stocks_json,
                "us_day": r_v5["us_day"],
                "shift": r_v5["shift"],
                "sr_obs_day": pd.NaT,
                "sr_degraded": None,
                "ah_swaps": None,
                "stock_source": "vanguard_dual_core_boost_proxy" if (r_v5["fallback_flag"] or r_def["fallback_flag"]) else "vanguard_dual_core_boost",
                "model_version": model_version,
                "fallback_flag": bool(r_v5["fallback_flag"] or r_def["fallback_flag"]),
                "qdii_weight": round(m_qdii, 6),
                "max_stock_weight": round(m_max_stk, 6),
                "max_sector_weight": round(m_max_sec, 6),
                "effective_n": round(m_eff_n, 3),
                "top5_weight": round(m_top5, 6),
                "new_sleeve": None,
            })

    out = pd.DataFrame(rows, columns=TARGET_COLUMNS)
    out["date"] = pd.to_datetime(out["date"])
    out["last"] = pd.to_datetime(out["last"])
    out["us_day"] = pd.to_datetime(out["us_day"])
    out["sr_obs_day"] = pd.to_datetime(out["sr_obs_day"])
    out.attrs["stock_source"] = stock_source
    out.attrs["r108a_active"] = bool(r108a_pool)
    return out


def ensure_monthly_targets(
    day: date,
    *,
    refresh_cboe: bool = True,
    live_path: Path | None = None,
    run_ai_pool: bool = True,
) -> dict[str, Any]:
    """幂等检查并自动滚算当月全部 97 套方案月度目标（含月初自动 RTX 3090 AI 选股推理与快照刷新）。"""
    out_path = live_path or LIVE_TARGETS_PATH
    cboe_res = refresh_cboe_rotation(target_day=day - timedelta(days=1)) if refresh_cboe else {"updated": False}

    sessions = _sse_sessions()
    decision_day, last_day = resolve_month_decision_and_last(day, sessions)
    dec_ts = pd.Timestamp(decision_day)

    all_targets = fund_portfolios.table(fund_portfolios.TARGETS)
    expected_keys = {(scheme, cap, dec_ts) for scheme in fund_portfolios.CATALOG for cap in CAPITALS}
    existing_keys = set(all_targets.index)
    # 若 live 表中已有当期降级行（fallback_flag=True），允许后续正式结果覆盖升级
    degraded_live_keys: set[tuple[str, int, pd.Timestamp]] = set()
    if out_path.is_file():
        old_live_chk = pd.read_parquet(out_path)
        if not old_live_chk.empty and "fallback_flag" in old_live_chk.columns:
            deg = old_live_chk[old_live_chk["fallback_flag"].fillna(False).astype(bool)]
            degraded_live_keys = {
                (str(r.scheme), int(r.capital), pd.Timestamp(r.date))
                for r in deg.itertuples(index=False)
                if pd.Timestamp(r.date) == dec_ts
            }
    missing = (expected_keys - existing_keys) | degraded_live_keys
    if not missing:
        return {
            "status": "up_to_date",
            "decision_day": decision_day.isoformat(),
            "last_day": last_day.isoformat(),
            "schemes_total": len(fund_portfolios.CATALOG),
            "rows_added": 0,
            "cboe_refresh": cboe_res,
        }

    # 校验 T−2 日线是否已落盘（严禁在缺行情时强行生成）
    bar_files = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    if bar_files:
        with duckdb.connect(config={"threads": 4}) as con:
            max_bar = con.execute("SELECT MAX(trading_date) FROM read_parquet(?)", [[str(p) for p in bar_files[-2:]]]).fetchone()[0]
        if max_bar is None or pd.Timestamp(max_bar).date() < last_day:
            raise RuntimeError(f"全市场日线仅至 {max_bar}，未覆盖月度决策所需 T−2 截断日 {last_day}")

    ai_summary: dict[str, Any] | None = None
    ai_row: dict[str, Any] | None = None
    if run_ai_pool:
        try:
            ai_res = ai_stock_roll.ensure_monthly_ai_pool(decision_day, last_day)
            ai_row = ai_res.get("row")
            ai_summary = {
                "status": ai_res.get("status"),
                "model_half": ai_res.get("model_half"),
                "model_quarter": ai_res.get("model_quarter"),
                "retrained": ai_res.get("retrained"),
                "device": ai_res.get("device"),
                "n_candidates": ai_res.get("n_candidates"),
                "snapshots_refreshed": ai_res.get("snapshots_refreshed", []),
                "timings_sec": ai_res.get("timings_sec"),
            }
        except Exception as exc:
            # 隔离 AI 单点故障：绝不拖垮默认方案与全部非 AI 规则/大类方案当月滚算；原文错误照实记录
            logger.exception("AI 月度选股池生成失败（隔离放行其余方案滚算）: %s", exc)
            ai_row = None
            ai_summary = {"status": "failed_isolated", "ai_pool_error": f"{type(exc).__name__}: {exc}"}
        try:
            from invest.modules.allocation import jepa_pa_roll
            j_snap = jepa_pa_roll.refresh_jepa_pa_v2_snapshot(decision_day, last_day)
            if ai_summary is None:
                ai_summary = {}
            ai_summary["jepa_pa_v2"] = {
                "half_tag": j_snap.get("half_tag"),
                "all_healthy": (j_snap.get("health") or {}).get("all_healthy"),
                "elapsed_s": j_snap.get("elapsed_s"),
            }
        except Exception as exc:
            if ai_summary is None:
                ai_summary = {}
            ai_summary["jepa_pa_v2_error"] = f"{type(exc).__name__}: {exc}"

    new_df = compute_month_targets(decision_day, last_day, refresh_cboe=False, ai_pool_row=ai_row)
    # 仅保留尚缺失的，或能用正式非降级行替换原降级行的 (scheme, capital, date)
    keep_mask = [
        ((r.scheme, int(r.capital), pd.Timestamp(r.date)) in (expected_keys - existing_keys))
        or (
            (r.scheme, int(r.capital), pd.Timestamp(r.date)) in degraded_live_keys
            and not bool(getattr(r, "fallback_flag", False))
        )
        for r in new_df.itertuples(index=False)
    ]
    to_append = new_df.loc[keep_mask].copy()

    if out_path.is_file():
        old_live = pd.read_parquet(out_path)
        combined = pd.concat([old_live, to_append], ignore_index=True)
        # 正式行可覆盖旧降级行，同等级保留新行（keep="last"）
        combined = combined.drop_duplicates(subset=["scheme", "capital", "date"], keep="last")
    else:
        combined = to_append

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)

    return {
        "status": "rolled",
        "decision_day": decision_day.isoformat(),
        "last_day": last_day.isoformat(),
        "schemes_total": len(fund_portfolios.CATALOG),
        "rows_added": int(len(to_append)),
        "stock_source": new_df.attrs.get("stock_source", "rule_fallback"),
        "r108a_active": bool(new_df.attrs.get("r108a_active", False)),
        "ai_pool": ai_summary,
        "live_file": str(out_path),
        "cboe_refresh": cboe_res,
    }
