"""按北京时间读取本地香港证监会淡仓和第三方 QVIX 归档。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from invest.platform.runtime import paths
from invest.platform.calendar import trading_days_between, CalendarCoverageError

BJ = timezone(timedelta(hours=8))
SFC_PARQUET = paths.DATA_ROOT / "std" / "hk_connect" / "sfc_short_positions_weekly.parquet"
HK_LIVE_JSON = paths.DATA_ROOT / "回测" / "hk_v2_lowbeta_live_snapshot.json"
HK_OLD_JSON = HK_LIVE_JSON.with_name("hk_connect_v2_live_snapshot.json")
VRP_PARQUET = paths.DATA_ROOT / "std" / "derivatives" / "pit_vol_vrp_curve.parquet"


def radar_clock():
    now = datetime.now(BJ)
    return now.date(), now.hour >= 15


def latest_close():
    today, closed = radar_clock()
    end = today if closed else today - timedelta(days=1)
    try:
        days = trading_days_between("SSE", end - timedelta(days=30), end)
    except CalendarCoverageError:
        return None
    return days[-1] if days else None


def radar_signature(files_sig):
    return radar_clock(), latest_close(), files_sig([SFC_PARQUET, VRP_PARQUET, HK_LIVE_JSON, HK_OLD_JSON])


def build_hk_sfc_crowding_radar(top_n: int = 8) -> dict:
    """读取香港证监会 SFC 官方最新周频淡仓，输出高做空拥挤榜与港股通 2.0 候选核查。"""
    if not SFC_PARQUET.is_file():
        return {"available": False, "note": "本地尚未归档 SFC 官方周频淡仓库"}

    df = pd.read_parquet(SFC_PARQUET)
    if df.empty:
        return {"available": False, "note": "SFC 淡仓库为空"}

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["available_date"] = pd.to_datetime(df["available_date"])
    archived = df["snapshot_date"].max()
    archived_at = df.loc[df["snapshot_date"] == archived, "available_date"].max()
    df = df[df["available_date"] <= pd.Timestamp(radar_clock()[0])]
    if df.empty:
        return {"available": False, "note": "SFC 已归档，尚未到可用日"}
    latest_dt = df["snapshot_date"].max()
    prev_dts = sorted(df["snapshot_date"].unique())
    prev_4w_dt = prev_dts[-5] if len(prev_dts) >= 5 else prev_dts[0]

    cur = df[df["snapshot_date"] == latest_dt].copy()
    prev = df[df["snapshot_date"] == prev_4w_dt][["hk_code", "short_hkd"]].rename(
        columns={"short_hkd": "short_hkd_4w_ago"}
    )
    m = cur.merge(prev, on="hk_code", how="left")
    m["short_hkd_4w_ago"] = m["short_hkd_4w_ago"].fillna(0.0)
    m["dshort_4w_yi"] = (m["short_hkd"] - m["short_hkd_4w_ago"]) / 1e8
    m["short_yi"] = m["short_hkd"] / 1e8

    # Top crowded by absolute reportable short HKD
    top_rows = []
    for _, r in m.sort_values("short_hkd", ascending=False).head(top_n).iterrows():
        top_rows.append({
            "hk_code": str(r["hk_code"]).zfill(5),
            "name": str(r.get("stock_name") or ""),
            "short_yi_hkd": round(float(r["short_yi"]), 2),
            "d4w_yi_hkd": round(float(r["dshort_4w_yi"]), 2),
        })

    # Cross-check live HK-Connect 2.0 candidates if snapshot exists
    candidate_alerts = []
    source = HK_LIVE_JSON if HK_LIVE_JSON.is_file() else HK_OLD_JSON
    snap = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
    picks = snap.get("top15") or snap.get("picks") or snap.get("holdings") or []
    as_of = snap.get("as_of")
    today = radar_clock()[0]
    stale = today >= cur["available_date"].max().date() + timedelta(days=7)
    if stale or not as_of or not (today.replace(day=1) <= pd.Timestamp(as_of).date() <= today):
        picks = []
    lookup = m.set_index("hk_code")
    for pick in picks:
        code = str(pick["code"]).split(".")[0].zfill(5)
        if code not in lookup.index:
            continue
        row = lookup.loc[code]
        if row.short_yi >= 15.0 or row.dshort_4w_yi >= 3.0:
            candidate_alerts.append({
                "hk_code": code, "name": str(pick.get("name") or row.stock_name),
                "short_yi_hkd": round(float(row.short_yi), 2),
                "d4w_yi_hkd": round(float(row.dshort_4w_yi), 2),
            })

    return {
        "available": True,
        "snapshot_date": latest_dt.strftime("%Y-%m-%d"),
        "archived_date": archived.strftime("%Y-%m-%d"),
        "archived_available_date": archived_at.strftime("%Y-%m-%d"),
        "candidate_count": len(picks),
        "candidate_as_of": as_of,
        "stale": stale,
        "available_date": cur["available_date"].max().strftime("%Y-%m-%d"),
        "total_weeks": len(prev_dts),
        "total_rows": int(len(df)),
        "active_shorted_count": int(len(cur)),
        "top_crowded": top_rows,
        "candidate_alerts": candidate_alerts,
        "policy_note": "第 34/38 轮 9.7 年实证定案：SFC 淡仓仅作熊市拥挤预警雷达（21–24 熊市拉升 +1.70pp / 降回撤 2.84pp），不强行替换港股通 2.0 选股主分。",
    }


def build_etf_option_vrp_radar() -> dict:
    """仅最近已收盘交易日有第三方报价时才计算激活信号。"""
    if not VRP_PARQUET.is_file():
        return {"available": False, "note": "本地尚未归档 QVIX 波动率曲线"}

    df = pd.read_parquet(VRP_PARQUET)
    if df.empty:
        return {"available": False, "note": "QVIX 曲线为空"}

    specs = [
        ("510050", "50ETF", 0.20, "+4.25% / −11.6%（11.8年实测）"),
        ("510300", "300ETF", 0.20, "+4.03% / −8.7%（6.9年实测）"),
        ("510500", "500ETF", 0.15, "+3.19% / −6.1%（4.2年实测）"),
    ]
    rows = []
    any_active = False
    latest_date = ""
    expected = latest_close()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    df = df.drop_duplicates(["trading_date", "underlying_code"], keep=False)
    df = df[df.trading_date <= (expected or radar_clock()[0])]
    for code, label, delta_target, hist_note in specs:
        history = df[df["underlying_code"] == code].sort_values("trading_date")
        sub = history[history["real_qvix_iv"].notna()]
        if len(sub) < 60:
            continue
        last = sub.iloc[-1]
        qvix = float(last["real_qvix_iv"])
        hv20 = float(last["hv20"]) if np.isfinite(last["hv20"]) else qvix
        vrp = qvix - hv20
        iv_hist = sub["real_qvix_iv"].tail(252)
        iv_rank = float((qvix - iv_hist.min()) / max(iv_hist.max() - iv_hist.min(), 1e-4))
        ma60 = float(history.loc[history.trading_date <= last["trading_date"], "adj_close"].tail(60).mean())
        close_now = float(last["adj_close"])
        need_shield = (close_now < ma60) and (hv20 > 0.32)
        stale = last["trading_date"] != expected
        active = not stale and (vrp > 0.030) and (iv_rank > 0.35) and (qvix >= 0.14)
        if active:
            any_active = True
        dt_str = str(last["trading_date"])[:10]
        if dt_str > latest_date:
            latest_date = dt_str
        rows.append({
            "code": code,
            "name": label,
            "as_of": dt_str,
            "stale": stale,
            "qvix_pct": round(qvix * 100, 2),
            "hv20_pct": round(hv20 * 100, 2),
            "vrp_pct": round(vrp * 100, 2),
            "iv_rank_pct": round(iv_rank * 100, 1),
            "active": active,
            "need_crash_shield": not stale and need_shield,
            "status_label": (
                ("激活（加买远端保护价差）" if need_shield else f"激活（可做 |Δ|={delta_target:.2f} 零杠杆卖沽）")
                if active
                else "报价过期，暂停信号" if stale else "休眠待命（100% 留守货基/短债）"
            ),
            "hist_note": hist_note,
        })

    latest_source = "1.optbbs.com"
    qvix_archive = paths.DATA_ROOT / "std" / "derivatives" / "qvix_daily.parquet"
    if qvix_archive.is_file() and latest_date:
        qraw = pd.read_parquet(qvix_archive, columns=["trading_date", "source"])
        qraw["trading_date"] = pd.to_datetime(qraw["trading_date"]).dt.strftime("%Y-%m-%d")
        matched_src = qraw.loc[qraw["trading_date"] == latest_date, "source"].dropna().unique().tolist()
        if matched_src and all(s == "sse_official_30d_atm_iv" for s in matched_src):
            latest_source = "上交所官方30日平值隐波 (SSE)"
        elif matched_src:
            latest_source = str(matched_src[-1])

    return {
        "available": bool(rows),
        "as_of": latest_date,
        "expected_date": expected.isoformat() if expected else None,
        "source": latest_source,
        "stale_count": sum(row["stale"] for row in rows),
        "note": "有效报价历史不足，暂停信号" if not rows else "",
        "any_active": any_active,
        "rows": rows,
        "cc_warning": "第 39 轮 11.8 年实测铁律：严禁对 A 股 ETF 做常态备兑开仓（政策急涨极度右偏，50/300/500 ETF 常态备兑全线跑输现货）。仅在 VRP > +3.0% 且 1Y IV Rank > 35% 时启用 1.0× 零杠杆现金担保卖沽为闲置现金增厚（未冻结 ~75% 现金同步吃货基息）。",
    }


def build_all_live_radars() -> dict:
    return {
        "schema": "ballast.live_radars.v1",
        "hk_sfc": build_hk_sfc_crowding_radar(),
        "etf_option_vrp": build_etf_option_vrp_radar(),
    }
