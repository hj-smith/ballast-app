# -*- coding: utf-8 -*-
r"""Ballast 数据湖三源纯规则前向观察引擎（`fund_bg_pub12_datalake_r3` · 冻结规格 `datalake_r3_v1_frozen_20261225`）

完全落实 2026-12-25 持衡长老（Astra）与明镜长老（Opus 5.6）双盲审全部放行条件：
  1. 绝不改动或替代现役默认 `fund_bg_pub12_iv20`，仅用于独立前向观察模拟盘 `PORT:fund_bg_pub12_datalake_r3`；
  2. 源 1（FRED 纯 2 通道严滞 10 日宏观护盾）：仅使用 `WALCL - WTREGEN - RRPONTSYD`（显式官方单位：WALCL/WTREGEN 百万美元，
     RRPONTSYD 十亿美元 × 1000）与 `DFII10`（10 年实际利率），彻底删除受限 3 年的 `BAMLH0A0HYM2` 与无效 2009 护栏；
     严格截断 `<= decision_day - 10 自然日`，动态终点（不写死日期），陈旧超 25 自然日明确标 `STALE_MISSING` 且不补造；
  3. 源 2（归母净利润确定性 PIT 业绩预告）：优先读取不覆盖每日快照 `earnings_preannounce_snapshots/`（严格 `snapshot_date <= decision_day - 3d`），
     回退 `earnings_preannounce/`；严格仅保留「归属于上市公司股东的净利润」单一主指标，按 `(公告日期, 报告期)` 确定性排序，
     同日正负冲突显式记 `0`，未映射新公告显式覆盖旧信号为 `0`，窗口 `[dt-75d, dt-3d]`，冻结权重 `yw=0.20`；
  4. 源 3（5 分钟高阶矩微结构 `HF4_Ortho`）：严格 `[T-21, T-2]` 交易日且 4 列（`rv_5m`, `rskew_5m`, `down_rv_share`, `jump_ratio`）
     各自非空有效行数均 `>= 10`；最新交易日距 `T-2` 超 10 交易日标 `STALE_MISSING` 并跳过倾斜，冻结权重 `hw=0.25`；
  5. 每次月度决策自动落盘不可变审计记录至 `N:\投资系统\数据\回测\datalake_r3_forward_audit.jsonl`，包含代码哈希、输入文件哈希、
     鲜度状态、三源权重、双源对照（不含 HF4）影子权重与现役默认权重，供 12/36 个月成对前向复盘。
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from invest.platform.runtime.paths import STD_ROOT

BACKTEST_ROOT = STD_ROOT.parent / "回测"

BJ = timezone(timedelta(hours=8))
SPEC_VERSION = "datalake_r3_v1_frozen_20261225"

# Frozen parameters (DO NOT tune after 2026-12-25 registration)
FRED_LAG_DAYS = 10
FRED_STALE_DAYS = 25
FRED_MIN_HIST = 18
FRED_Q_LO = 0.78
FRED_Q_HI = 0.96
FRED_MAX_CUT = 0.25

YJYG_MIN_LAG_DAYS = 3
YJYG_MAX_AGE_DAYS = 75
YJYG_WEIGHT = 0.20

HF4_WINDOW_DAYS = 20
HF4_MIN_VALID_DAYS = 10
HF4_MAX_STALE_TRADING_DAYS = 10
HF4_WEIGHT = 0.25

STOCK_CAP = 0.12

ALT_DIR = STD_ROOT / "alt_data_lake"
FRED_DIR = ALT_DIR / "fred_global_macro"
YJYG_DIR = ALT_DIR / "earnings_preannounce"
YJYG_SNAP_DIR = ALT_DIR / "earnings_preannounce_snapshots"
MICRO_DIR = STD_ROOT / "intraday_microstructure_16f"
AUDIT_LOG_PATH = BACKTEST_ROOT / "datalake_r3_forward_audit.jsonl"

POS_TYPES = frozenset({"预增", "扭亏", "略增", "续盈"})
NEG_TYPES = frozenset({"首亏", "续亏", "预减", "略减"})


def _file_fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False}
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return {"exists": True, "size": st.st_size, "sha256": h.hexdigest()[:16]}


def _code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def _exact_waterfill_cap(raw_weights: np.ndarray, target_total: float, cap: float = STOCK_CAP) -> np.ndarray:
    w = np.asarray(raw_weights, dtype=np.float64).copy()
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    if target_total <= 0.0 or w.sum() <= 0.0:
        return np.zeros_like(w)
    out = np.zeros_like(w)
    free = np.ones(len(w), dtype=bool)
    rem = float(target_total)
    for _ in range(len(w) + 1):
        if rem <= 1e-12 or not np.any(free):
            break
        s = float(w[free].sum())
        if s <= 1e-12:
            break
        alloc = w[free] / s * rem
        over = alloc > cap + 1e-12
        if not np.any(over):
            out[free] = alloc
            rem = 0.0
            break
        free_idx = np.flatnonzero(free)
        capped_idx = free_idx[over]
        out[capped_idx] = cap
        free[capped_idx] = False
        rem = float(target_total) - float(out.sum())
    return out


def _load_fred_series(sid: str, fred_dir: Path = FRED_DIR) -> pd.Series:
    p = fred_dir / f"{sid}.parquet"
    if not p.is_file():
        return pd.Series(dtype=np.float64)
    df = pd.read_parquet(p)
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(), index=pd.to_datetime(df["date"]))
    return s.dropna().sort_index()


def _causal_quantile_at_last(hist: list[float], min_hist: int = FRED_MIN_HIST) -> float:
    if len(hist) < min_hist:
        return 0.5
    arr = np.asarray(hist, dtype=np.float64)
    v = float(arr[-1])
    return float((np.sum(arr < v) + 0.5 * np.sum(arr == v)) / len(arr))


def compute_fred_strict10d_shield(
    decision_day: date,
    sse_days: list[date],
    fred_dir: Path = FRED_DIR,
) -> dict[str, Any]:
    """计算严格 10 自然日滞后的纯 2 通道 FRED 宏观压力护盾（WALCL-WTREGEN-RRP + DFII10）。"""
    walcl = _load_fred_series("WALCL", fred_dir)
    tga = _load_fred_series("WTREGEN", fred_dir)
    rrp = _load_fred_series("RRPONTSYD", fred_dir)
    dfii10 = _load_fred_series("DFII10", fred_dir)

    latest_dates = {
        "WALCL": str(walcl.index.max().date()) if not walcl.empty else "",
        "WTREGEN": str(tga.index.max().date()) if not tga.empty else "",
        "RRPONTSYD": str(rrp.index.max().date()) if not rrp.empty else "",
        "DFII10": str(dfii10.index.max().date()) if not dfii10.empty else "",
    }
    if walcl.empty or tga.empty or dfii10.empty:
        return {
            "status": "STALE_MISSING",
            "reason": "missing_required_fred_series",
            "q": 0.5,
            "cut": 0.0,
            "latest_dates": latest_dates,
        }

    # Check freshness against decision_day - FRED_STALE_DAYS (strictly no future backfill)
    cut_target = pd.Timestamp(decision_day) - pd.Timedelta(days=FRED_LAG_DAYS)
    stale_floor = pd.Timestamp(decision_day) - pd.Timedelta(days=FRED_STALE_DAYS)
    for sid, ser in (("WALCL", walcl), ("WTREGEN", tga), ("DFII10", dfii10)):
        ser_vis = ser.loc[:cut_target]
        if ser_vis.empty or ser_vis.index.max() < stale_floor:
            return {
                "status": "STALE_MISSING",
                "reason": f"{sid}_stale_before_{stale_floor.date()}",
                "q": 0.5,
                "cut": 0.0,
                "latest_dates": latest_dates,
            }

    # Build monthly rebalance dates from sse_days up to decision_day (first SSE trading day of each month)
    month_firsts: list[pd.Timestamp] = []
    seen_ym: set[tuple[int, int]] = set()
    for d_raw in sorted(pd.Timestamp(x).date() for x in sse_days):
        d = d_raw
        if d > decision_day:
            break
        ym = (d.year, d.month)
        if ym not in seen_ym and d >= date(2005, 1, 1):
            seen_ym.add(ym)
            month_firsts.append(pd.Timestamp(d))
    dec_ts = pd.Timestamp(decision_day)
    if not month_firsts or month_firsts[-1] != dec_ts:
        month_firsts.append(dec_ts)

    idx = pd.date_range("1997-01-01", dec_ts, freq="B")
    df = pd.DataFrame(index=idx)
    df["walcl"] = walcl.reindex(idx).ffill()
    df["tga"] = tga.reindex(idx).ffill()
    df["rrp"] = rrp.reindex(idx).ffill().fillna(0.0) * 1000.0  # Billions -> Millions USD
    df["dfii10"] = dfii10.reindex(idx).ffill()
    df["net_liq"] = df["walcl"] - df["tga"] - df["rrp"]
    df["liq_drain"] = -(df["net_liq"] / df["net_liq"].shift(60) - 1.0)
    df["real_shock"] = df["dfii10"] - df["dfii10"].shift(60)

    hist_liq: list[float] = []
    hist_real: list[float] = []
    hist_combo: list[float] = []
    q_final = 0.5
    for dt in month_firsts:
        cut = dt - pd.Timedelta(days=FRED_LAG_DAYS)
        pos = int(df.index.searchsorted(cut, side="right")) - 1
        if pos < 0:
            continue
        row = df.iloc[pos]
        vals = []
        v_liq = float(row["liq_drain"])
        if np.isfinite(v_liq):
            hist_liq.append(v_liq)
            vals.append(_causal_quantile_at_last(hist_liq))
        v_real = float(row["real_shock"])
        if np.isfinite(v_real):
            hist_real.append(v_real)
            vals.append(_causal_quantile_at_last(hist_real))
        if vals:
            hist_combo.append(float(np.mean(vals)))
            q_final = _causal_quantile_at_last(hist_combo)

    if q_final <= FRED_Q_LO:
        cut_frac = 0.0
    elif q_final >= FRED_Q_HI:
        cut_frac = FRED_MAX_CUT
    else:
        cut_frac = FRED_MAX_CUT * (q_final - FRED_Q_LO) / (FRED_Q_HI - FRED_Q_LO)

    return {
        "status": "OK",
        "reason": None,
        "q": round(float(q_final), 6),
        "cut": round(float(cut_frac), 6),
        "n_months_hist": len(hist_combo),
        "latest_dates": latest_dates,
    }


def load_yjyg_parent_np_signals(
    decision_day: date,
    codes: list[str],
    yjyg_dir: Path = YJYG_DIR,
    snap_dir: Path = YJYG_SNAP_DIR,
) -> dict[str, Any]:
    """严格仅保留「归属于上市公司股东的净利润」业绩预告；同日正负冲突记 0；未映射新公告覆盖旧信号为 0。"""
    code_set = {str(c)[:6].zfill(6) for c in codes}
    if not code_set:
        return {"status": "OK", "source": "empty", "signals": {}, "conflicts_zeroed": 0}

    hi_day = decision_day - timedelta(days=YJYG_MIN_LAG_DAYS)
    lo_day = decision_day - timedelta(days=YJYG_MAX_AGE_DAYS)

    # Prefer append-only daily snapshot <= hi_day when available (true non-overwriting PIT archive)
    pq_paths: list[Path] = []
    src_mode = "period_archive"
    if snap_dir.is_dir():
        valid_snaps = sorted(
            d for d in snap_dir.iterdir()
            if d.is_dir() and len(d.name) == 10 and d.name <= hi_day.isoformat()
        )
        if valid_snaps:
            latest_snap = valid_snaps[-1]
            cand = sorted(latest_snap.glob("*.parquet"))
            if cand:
                pq_paths = cand
                src_mode = f"daily_snapshot:{latest_snap.name}"
    if not pq_paths and yjyg_dir.is_dir():
        pq_paths = sorted(yjyg_dir.glob("*.parquet"))

    if not pq_paths:
        return {"status": "STALE_MISSING", "source": "missing", "signals": {}, "conflicts_zeroed": 0}

    con = duckdb.connect()
    pq_list = [str(p) for p in pq_paths]
    cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?, union_by_name=true)", [pq_list]).fetchall()]
    metric_col = next((c for c in cols if "指标" in c), None)
    period_col = next((c for c in cols if "报告" in c or "period" in c.lower()), None)
    sel_period = f'CAST("{period_col}" AS VARCHAR) AS period_s' if period_col else "'' AS period_s"
    where_metric = f'AND CAST("{metric_col}" AS VARCHAR) = \'归属于上市公司股东的净利润\'' if metric_col else ""

    df = con.execute(
        f"""
        SELECT
            LPAD(CAST("股票代码" AS VARCHAR), 6, '0') AS code6,
            CAST("公告日期" AS DATE) AS ann_date,
            {sel_period},
            CAST("预告类型" AS VARCHAR) AS ytype
        FROM read_parquet(?, union_by_name=true)
        WHERE "公告日期" IS NOT NULL
          AND "股票代码" IS NOT NULL
          AND CAST("公告日期" AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
          {where_metric}
        """,
        [pq_list, lo_day.isoformat(), hi_day.isoformat()],
    ).fetchdf()
    con.close()

    if df.empty:
        return {"status": "OK", "source": src_mode, "signals": {}, "conflicts_zeroed": 0}

    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["code6"].isin(code_set)].copy()
    if df.empty:
        return {"status": "OK", "source": src_mode, "signals": {}, "conflicts_zeroed": 0}

    df["ann_date"] = pd.to_datetime(df["ann_date"], errors="coerce")
    df = df.dropna(subset=["ann_date"])
    df["sig"] = df["ytype"].map(lambda x: 1 if x in POS_TYPES else (-1 if x in NEG_TYPES else 0)).astype(np.int8)

    # Resolve each (code6, ann_date): if both +1 and -1 appear on the same day -> conflict explicitly set to 0
    signals: dict[str, int] = {}
    conflicts_zeroed = 0
    for code6, grp in df.groupby("code6", sort=False):
        latest_ann = grp["ann_date"].max()
        day_grp = grp[grp["ann_date"] == latest_ann].sort_values("period_s", kind="mergesort")
        uniq_nonzero = {int(v) for v in day_grp["sig"].tolist() if int(v) != 0}
        if 1 in uniq_nonzero and -1 in uniq_nonzero:
            conflicts_zeroed += 1
            signals[code6] = 0
        else:
            # Latest period_s row wins (including explicit 0 for unmapped/ambiguous/withdrawal)
            s = int(day_grp["sig"].iloc[-1])
            if s != 0:
                signals[code6] = s
    return {
        "status": "OK",
        "source": src_mode,
        "signals": signals,
        "conflicts_zeroed": conflicts_zeroed,
    }


def load_hf4_ortho_signals(
    decision_day: date,
    sse_days: list[date],
    codes: list[str],
    micro_dir: Path = MICRO_DIR,
) -> dict[str, Any]:
    """严格 [T-21, T-2] 交易日 5m 高阶矩 4 因子截面秩分（要求 4 列各自有效非空行数 >= 10，过期自动跳过）。"""
    pq_paths = sorted(micro_dir.glob("year=*.parquet")) if micro_dir.is_dir() else []
    if not pq_paths:
        return {"status": "STALE_MISSING", "scores": {}, "latest_date": "", "coverage": 0}

    sse_sorted = sorted(pd.Timestamp(x).date() for x in sse_days)
    pos = next((i for i, d in enumerate(sse_sorted) if d >= decision_day), len(sse_sorted))
    if pos < HF4_WINDOW_DAYS + 2:
        return {"status": "STALE_MISSING", "scores": {}, "latest_date": "", "coverage": 0}
    d_end = sse_sorted[pos - 2]
    d_start = sse_sorted[pos - (HF4_WINDOW_DAYS + 1)]
    stale_floor = sse_sorted[max(0, pos - 2 - HF4_MAX_STALE_TRADING_DAYS)]

    con = duckdb.connect()
    pq_list = [str(p) for p in pq_paths]
    max_raw = con.execute(
        "SELECT MAX(date) FROM read_parquet(?) WHERE date <= CAST(? AS DATE)",
        [pq_list, d_end.isoformat()],
    ).fetchone()[0]
    if max_raw is None:
        con.close()
        return {"status": "STALE_MISSING", "scores": {}, "latest_date": "", "coverage": 0}
    latest_d = pd.Timestamp(max_raw).date()
    if latest_d < stale_floor:
        con.close()
        return {
            "status": "STALE_MISSING",
            "reason": f"hf4_latest_{latest_d}_before_{stale_floor}",
            "scores": {},
            "latest_date": latest_d.isoformat(),
            "coverage": 0,
        }

    # Require >= HF4_MIN_VALID_DAYS valid non-null observations on EACH of the 4 columns
    df = con.execute(
        """
        SELECT
            LPAD(CAST(stock_code AS VARCHAR), 6, '0') AS code6,
            STDDEV_SAMP(rv_5m) AS rv_std,
            AVG(rskew_5m) AS rskew,
            AVG(down_rv_share) AS down_rv,
            AVG(jump_ratio) AS jump_r
        FROM read_parquet(?)
        WHERE date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
        GROUP BY stock_code
        HAVING COUNT(rv_5m) >= ?
           AND COUNT(rskew_5m) >= ?
           AND COUNT(down_rv_share) >= ?
           AND COUNT(jump_ratio) >= ?
        """,
        [
            pq_list,
            d_start.isoformat(),
            d_end.isoformat(),
            HF4_MIN_VALID_DAYS,
            HF4_MIN_VALID_DAYS,
            HF4_MIN_VALID_DAYS,
            HF4_MIN_VALID_DAYS,
        ],
    ).fetchdf()
    con.close()

    if df.empty or len(df) < 50:
        return {"status": "STALE_MISSING", "scores": {}, "latest_date": latest_d.isoformat(), "coverage": 0}

    def _rz(col: str) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        r = pd.Series(v).rank(pct=True).to_numpy()
        return (r - 0.5) * 3.464

    comp = 0.25 * (-_rz("rv_std") - _rz("rskew") + _rz("down_rv") - _rz("jump_r"))
    all_scores = {
        str(c).zfill(6): float(sc)
        for c, sc in zip(df["code6"], comp)
        if np.isfinite(sc)
    }
    code_set = {str(c)[:6].zfill(6) for c in codes}
    hit_scores = {c: all_scores[c] for c in code_set if c in all_scores}
    return {
        "status": "OK",
        "scores": hit_scores,
        "latest_date": latest_d.isoformat(),
        "window": [d_start.isoformat(), d_end.isoformat()],
        "universe_count": len(all_scores),
        "coverage": len(hit_scores),
    }


def apply_datalake_r3_overlay(
    decision_day: date,
    sse_days: list[date],
    base_equity: float,
    base_cash: float,
    base_stocks_total: dict[str, float],
    *,
    write_audit: bool = True,
    fred_dir: Path = FRED_DIR,
    yjyg_dir: Path = YJYG_DIR,
    snap_dir: Path = YJYG_SNAP_DIR,
    micro_dir: Path = MICRO_DIR,
    audit_path: Path = AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """对现役默认 `bg_ndx15` 的 12 股底盘施加冻结版三源纯规则叠加，并同步输出双源对照与审计日志。"""
    fred_info = compute_fred_strict10d_shield(decision_day, sse_days, fred_dir=fred_dir)
    cut = float(fred_info["cut"]) if fred_info["status"] == "OK" else 0.0
    new_equity = float(base_equity) * (1.0 - cut)
    new_cash = float(base_cash) + (float(base_equity) - new_equity)

    codes = sorted(base_stocks_total.keys())
    yj_info = load_yjyg_parent_np_signals(decision_day, codes, yjyg_dir=yjyg_dir, snap_dir=snap_dir)
    hf_info = load_hf4_ortho_signals(decision_day, sse_days, codes, micro_dir=micro_dir)

    yj_sig = yj_info["signals"] if yj_info["status"] == "OK" else {}
    hf_sc = hf_info["scores"] if hf_info["status"] == "OK" else {}

    def _tilt_stocks(use_hf: bool) -> dict[str, float]:
        if not codes or new_equity <= 1e-12:
            return {}
        raw_w = []
        for c in codes:
            w = float(base_stocks_total[c])
            w *= float(np.exp(YJYG_WEIGHT * int(yj_sig.get(c, 0))))
            if use_hf and c in hf_sc:
                w *= float(np.exp(HF4_WEIGHT * float(np.clip(hf_sc[c], -2.0, 2.0))))
            raw_w.append(w)
        wf = _exact_waterfill_cap(np.asarray(raw_w, dtype=np.float64), new_equity, STOCK_CAP)
        return {c: float(wf[i]) for i, c in enumerate(codes) if float(wf[i]) > 1e-12}

    r3_stocks = _tilt_stocks(use_hf=True)
    r2_shadow_stocks = _tilt_stocks(use_hf=False)

    actual_eq = float(sum(r3_stocks.values()))
    if actual_eq < new_equity - 1e-12:
        new_cash += new_equity - actual_eq
        new_equity = actual_eq

    audit_rec = {
        "spec_version": SPEC_VERSION,
        "decision_day": decision_day.isoformat(),
        "computed_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
        "code_sha256": _code_sha256(),
        "input_hashes": {
            "WALCL": _file_fingerprint(fred_dir / "WALCL.parquet"),
            "WTREGEN": _file_fingerprint(fred_dir / "WTREGEN.parquet"),
            "RRPONTSYD": _file_fingerprint(fred_dir / "RRPONTSYD.parquet"),
            "DFII10": _file_fingerprint(fred_dir / "DFII10.parquet"),
        },
        "fred": fred_info,
        "yjyg": {
            "status": yj_info["status"],
            "source": yj_info["source"],
            "hits_in_12": yj_sig,
            "conflicts_zeroed": yj_info["conflicts_zeroed"],
        },
        "hf4": {
            "status": hf_info["status"],
            "latest_date": hf_info.get("latest_date", ""),
            "coverage_in_12": len(hf_sc),
            "scores_in_12": {k: round(v, 4) for k, v in sorted(hf_sc.items())},
        },
        "base_equity": round(float(base_equity), 6),
        "r3_equity": round(float(new_equity), 6),
        "r3_cash": round(float(new_cash), 6),
        "default_stocks": {k: round(float(v), 6) for k, v in sorted(base_stocks_total.items())},
        "r2_shadow_stocks": {k: round(float(v), 6) for k, v in sorted(r2_shadow_stocks.items())},
        "r3_stocks": {k: round(float(v), 6) for k, v in sorted(r3_stocks.items())},
    }

    if write_audit:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(audit_rec, ensure_ascii=False) + "\n")

    return {
        "equity": new_equity,
        "cash": new_cash,
        "stocks_total": r3_stocks,
        "r2_shadow_stocks": r2_shadow_stocks,
        "audit": audit_rec,
    }
