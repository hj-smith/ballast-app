"""按北京时间读取本地香港证监会淡仓和第三方 QVIX 归档。"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from invest.modules.data.feed_guard import decorate_payload_freshness
from invest.modules.data.polymarket_macro import POLY_LATEST_JSON, load_polymarket_macro_radar
from invest.modules.research.covariance_lab import (
    evaluate_covariance_forecast,
    geodesic_shrinkage_covariance,
    gerber_covariance,
    oas_covariance,
)
from invest.platform.runtime import paths
from invest.platform.calendar import trading_days_between, CalendarCoverageError

BJ = timezone(timedelta(hours=8))
SFC_PARQUET = paths.DATA_ROOT / "std" / "hk_connect" / "sfc_short_positions_weekly.parquet"
HK_LIVE_JSON = paths.DATA_ROOT / "回测" / "hk_v2_lowbeta_live_snapshot.json"
HK_OLD_JSON = HK_LIVE_JSON.with_name("hk_connect_v2_live_snapshot.json")
VRP_PARQUET = paths.DATA_ROOT / "std" / "derivatives" / "pit_vol_vrp_curve.parquet"
LH_EXT_PARQUET = paths.DATA_ROOT / "std" / "other_assets" / "long_horizon_extended.parquet"
ALPHAPILOT_SHARES_PQ = paths.DATA_ROOT / "std" / "alphapilot" / "shares" / "cn.parquet"
ALPHAPILOT_EARNINGS_PQ = paths.DATA_ROOT / "std" / "alphapilot" / "earnings" / "cn.parquet"
SW_INDUSTRY_CSV = Path(__file__).resolve().parents[1] / "screening" / "sw_industry_map.csv"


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
    bar_files = sorted((paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    extra = [bar_files[-1]] if bar_files else []
    return radar_clock(), latest_close(), files_sig([SFC_PARQUET, VRP_PARQUET, HK_LIVE_JSON, HK_OLD_JSON, LH_EXT_PARQUET, POLY_LATEST_JSON, ALPHAPILOT_SHARES_PQ, ALPHAPILOT_EARNINGS_PQ, *extra])


def _load_live_extended_frame(asset_cols: list[str]) -> pd.DataFrame:
    """读取长周期扩展面板，并自动桥接最新 std/daily_bars ETF 尾段（隔离单测：若 LH_EXT_PARQUET 被改写到测试路径则直读）。"""
    from invest.modules.allocation import adaptive_20y

    if LH_EXT_PARQUET == adaptive_20y.EXTENDED_PATH:
        try:
            full = adaptive_20y._load_extended_panel()["full"]
            cols = [c for c in asset_cols if c in full.columns]
            if len(cols) == len(asset_cols):
                out = full[cols].copy().reset_index()
                first_col = out.columns[0]
                if first_col != "trading_date":
                    out = out.rename(columns={first_col: "trading_date"})
                return out
        except Exception:
            pass
    return pd.read_parquet(LH_EXT_PARQUET, columns=["trading_date"] + asset_cols)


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


def build_working_capital_forensic_radar(
    picks: list[dict] | None = None,
    warn_pct: float = 80.0,
) -> dict:
    """基于本地严格 PIT 季报（notice_date <= 今日）扫描营运资金膨胀（应收/存货占营收行业分位）。

    第 97/97B 轮实证定案：营运资金膨胀确为真实财报风险信号（剔除倒数 20% 较随机剔除多赚 +1.32pp、
    四档回撤浅 0.86~1.20pp），但因 2020–2026 硬剔除略拖累收益，不改选股权重，仅作持仓法证预警雷达。
    """
    today = radar_clock()[0]
    fin_root = paths.DATA_ROOT / "std" / "financials"
    sec_path = paths.DATA_ROOT / "std" / "securities" / "securities.parquet"
    sw_path = SW_INDUSTRY_CSV
    if not fin_root.is_dir() or not sec_path.is_file() or not sw_path.is_file():
        return {"available": False, "note": "缺少标准财报、证券主表或申万行业映射"}

    yr_files = sorted(
        p for p in fin_root.glob("year=*/financials.parquet")
        if p.parent.name.startswith("year=")
        and p.parent.name.split("=", 1)[1].isdigit()
        and int(p.parent.name.split("=", 1)[1]) >= today.year - 1
    )
    if not yr_files:
        return {"available": False, "note": "近两年标准财报归档为空"}

    items = ("revenue", "accounts_receivable", "inventory")
    frames = []
    for p in yr_files:
        df_y = pd.read_parquet(p, columns=["security_id", "report_date", "std_item", "notice_date", "value"])
        df_y = df_y[df_y["std_item"].isin(items)].dropna(subset=["notice_date", "value"])
        if not df_y.empty:
            frames.append(df_y)
    if not frames:
        return {"available": False, "note": "财报应收/存货字段缺失"}

    fin = pd.concat(frames, ignore_index=True)
    fin["notice_date"] = pd.to_datetime(fin["notice_date"]).dt.date
    fin = fin[fin["notice_date"] <= today]
    if fin.empty:
        return {"available": False, "note": "无满足公告日约束的财报记录"}
    fin["value"] = pd.to_numeric(fin["value"], errors="coerce").astype("float64")
    fin = fin.dropna(subset=["value"]).sort_values("notice_date").drop_duplicates(
        ["security_id", "report_date", "std_item"], keep="first"
    )
    piv = fin.pivot(index=["security_id", "report_date"], columns="std_item", values="value")
    piv["notice_date"] = fin.groupby(["security_id", "report_date"])["notice_date"].max()
    piv = piv.reset_index().sort_values(["security_id", "report_date"])
    piv["report_date"] = pd.to_datetime(piv["report_date"])
    piv["q"] = piv["report_date"].dt.month // 3
    piv["yr"] = piv["report_date"].dt.year
    prev_rev = piv.groupby(["security_id", "yr"])["revenue"].shift(1)
    prev_q = piv.groupby(["security_id", "yr"])["q"].shift(1)
    piv["rev_q"] = np.where(piv["q"] == 1, piv["revenue"], np.where(prev_q == piv["q"] - 1, piv["revenue"] - prev_rev, np.nan))
    rev_ann = np.where(piv["rev_q"] > 1e5, piv["rev_q"] * 4.0, np.nan)
    piv["ar_rev"] = piv["accounts_receivable"] / rev_ann if "accounts_receivable" in piv.columns else np.nan
    piv["inv_rev"] = piv["inventory"] / rev_ann if "inventory" in piv.columns else np.nan

    latest = piv.sort_values(["notice_date", "report_date"]).groupby("security_id", as_index=False).last()
    sec = pd.read_parquet(sec_path, columns=["security_id", "code", "name"])
    sw = pd.read_csv(sw_path)
    code_col = "证券代码" if "证券代码" in sw.columns else sw.columns[0]
    ind_col = "industry" if "industry" in sw.columns else sw.columns[-1]
    s2c = dict(zip(sec["security_id"], sec["code"].astype(str).str.zfill(6)))
    s2n = dict(zip(sec["security_id"], sec["name"].astype(str)))
    c2ind = dict(zip(sw[code_col].astype(str).str.zfill(6), sw[ind_col].astype(str)))
    latest["code"] = latest["security_id"].map(s2c)
    latest["name"] = latest["security_id"].map(s2n)
    latest["industry"] = latest["code"].map(c2ind).fillna("其他")
    latest["ar_ind_pct"] = latest.groupby("industry")["ar_rev"].rank(pct=True) * 100.0
    latest["inv_ind_pct"] = latest.groupby("industry")["inv_rev"].rank(pct=True) * 100.0
    latest = latest.dropna(subset=["code"]).drop_duplicates("code", keep="last")
    lk = latest.set_index("code")

    rows = []
    alerts = []
    for p in (picks or []):
        code = str(p.get("code", "")).split(".")[0].zfill(6)
        if code not in lk.index:
            continue
        r = lk.loc[code]
        ar_p = float(r["ar_ind_pct"]) if pd.notna(r["ar_ind_pct"]) else None
        inv_p = float(r["inv_ind_pct"]) if pd.notna(r["inv_ind_pct"]) else None
        is_warn = ((ar_p is not None and ar_p >= warn_pct) or (inv_p is not None and inv_p >= warn_pct))
        item = {
            "code": code,
            "name": str(p.get("name") or r["name"]),
            "industry": str(p.get("industry") or r["industry"]),
            "notice_date": str(r["notice_date"])[:10],
            "ar_rev": round(float(r["ar_rev"]), 3) if pd.notna(r["ar_rev"]) else None,
            "ar_ind_pct": round(ar_p, 1) if ar_p is not None else None,
            "inv_rev": round(float(r["inv_rev"]), 3) if pd.notna(r["inv_rev"]) else None,
            "inv_ind_pct": round(inv_p, 1) if inv_p is not None else None,
            "warning": is_warn,
        }
        rows.append(item)
        if is_warn:
            alerts.append(item)

    max_notice = str(latest["notice_date"].max())[:10] if not latest.empty else ""
    return {
        "available": True,
        "latest_notice_date": max_notice,
        "covered_stocks": int(len(latest)),
        "warn_threshold_pct": warn_pct,
        "checked_picks": len(rows),
        "alert_count": len(alerts),
        "alerts": alerts,
        "rows": rows,
        "policy_note": "第 97/97B 轮实证定案：应收账款/存货占营收行业分位 ≥ 80% 仅作财报法证预警雷达（不改现役默认选股权重）。",
    }


ANN_RED_FLAG_RE = re.compile(
    r"(?:立案调查|立案告知|行政处罚|监管函|问询函|关注函|警示函|减持计划|预披露减持|拟减持|"
    r"业绩预亏|业绩预减|业绩向下修正|退市风险|无法表示意见|保留意见|债务违约|被申请破产)"
)
ANN_POSITIVE_RE = re.compile(
    r"(?:回购.*进展|回购.*实施|注销.*回购|增持.*进展|增持.*计划|业绩预增|业绩快报.*增|"
    r"重大合同|中标.*公告|权益分派实施|获得药品注册证书)"
)


def build_announcement_event_radar(
    picks: list[dict] | None = None,
    lookback_days: int = 21,
) -> dict:
    """丹青第 35 期蓝图二落地：基于本地日频公告归档的严格 15:00 因果左尾排雷与正面催化雷达。

    严格遵守 15:00 因果界碑（15:00 后或无精确时分公告顺延至次日生效），仅作实盘持仓风控预警与事件透明展示，
    不自动改动现役选股权重。
    """
    today, closed = radar_clock()
    ann_root = paths.DATA_ROOT / "std" / "announcements"
    if not ann_root.is_dir():
        return {"available": False, "note": "本地尚未归档日频公告目录"}

    files = sorted(ann_root.glob("*.parquet"))
    if not files:
        return {"available": False, "note": "日频公告归档为空"}

    # Only read recent files within lookback_days + 5d buffer
    cutoff_start = today - timedelta(days=lookback_days + 5)
    frames = []
    for f in files[-30:]:
        df_f = pd.read_parquet(f, columns=["code", "name", "title", "category", "published_at", "trading_date"])
        if not df_f.empty:
            frames.append(df_f)
    if not frames:
        return {"available": False, "note": "近窗口日频公告为空"}

    df = pd.concat(frames, ignore_index=True)
    pub_ts = pd.to_datetime(df["published_at"], errors="coerce")
    # Strict 15:00 BJ cutoff: announcements at/after 15:00 take effect on next calendar day
    eff_date = pub_ts.dt.date
    after_close = (pub_ts.dt.hour >= 15) | pub_ts.isna()
    df["effective_date"] = [
        (d + timedelta(days=1) if (pd.notna(d) and ac) else d)
        for d, ac in zip(eff_date, after_close)
    ]
    df = df[df["effective_date"].notna()].copy()
    max_eff = today if closed else today - timedelta(days=1)
    df = df[(df["effective_date"] <= max_eff) & (df["effective_date"] >= cutoff_start)]
    if df.empty:
        return {"available": False, "note": "无满足 15:00 因果界碑的近期公告"}

    df["code6"] = df["code"].astype(str).str.split(".").str[0].str.zfill(6)
    df["title"] = df["title"].fillna("").astype(str)
    df = df.drop_duplicates(["code6", "title"], keep="last")

    market_red_flags = int(df["title"].str.contains(ANN_RED_FLAG_RE).sum())
    pick_map = {str(p.get("code", "")).split(".")[0].zfill(6): str(p.get("name") or "") for p in (picks or [])}

    red_alerts = []
    positive_events = []
    if pick_map:
        sub = df[df["code6"].isin(pick_map)].sort_values("published_at", ascending=False)
        for _, r in sub.iterrows():
            title = r["title"]
            rec = {
                "code": r["code6"],
                "name": pick_map.get(r["code6"]) or str(r.get("name") or ""),
                "published_at": str(r["published_at"])[:16],
                "effective_date": str(r["effective_date"]),
                "title": title,
            }
            if ANN_RED_FLAG_RE.search(title):
                red_alerts.append(rec)
            elif ANN_POSITIVE_RE.search(title):
                positive_events.append(rec)

    latest_dt = str(df["trading_date"].max())[:10]
    return {
        "available": True,
        "latest_trading_date": latest_dt,
        "lookback_days": lookback_days,
        "total_announcements": int(len(df)),
        "market_red_flags": market_red_flags,
        "checked_picks": len(pick_map),
        "red_alert_count": len(red_alerts),
        "positive_count": len(positive_events),
        "red_alerts": red_alerts,
        "positive_events": positive_events[:12],
        "policy_note": "丹青第 35 期蓝图二（15:00 因果界碑）：立案/问询函/减持计划/业绩预亏触发左尾红灯预警，回购/增持/分红实施展示正面催化。",
    }


def _oas_spd_cov(ret_mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Oracle Approximating Shrinkage (OAS) strictly positive-definite covariance."""
    t_len, p = ret_mat.shape
    xc = ret_mat - np.mean(ret_mat, axis=0, keepdims=True)
    sample = (xc.T @ xc) / max(t_len - 1, 1)
    mu = float(np.trace(sample)) / p
    tr_s2 = float(np.sum(sample * sample))
    tr_s = float(np.trace(sample))
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (t_len + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
    rho = min(max(num / max(den, 1e-12), 0.05), 1.0)
    cov = (1.0 - rho) * sample + rho * (mu * np.eye(p))
    return 0.5 * (cov + cov.T) + eps * np.eye(p)


def _spd_geodesic(s1: np.ndarray, s2: np.ndarray) -> tuple[float, float]:
    """Exact Affine-Invariant (d_AI) and Log-Euclidean (d_LE) distances on SPD(p)."""
    w2, v2 = np.linalg.eigh(s2)
    w2 = np.maximum(w2, 1e-10)
    inv_sqrt2 = v2 @ np.diag(1.0 / np.sqrt(w2)) @ v2.T
    mat = inv_sqrt2 @ s1 @ inv_sqrt2
    mat = 0.5 * (mat + mat.T)
    lam = np.maximum(np.linalg.eigvalsh(mat), 1e-10)
    d_ai = float(np.sqrt(np.sum(np.log(lam) ** 2)))

    w1, v1 = np.linalg.eigh(s1)
    w1 = np.maximum(w1, 1e-10)
    log1 = v1 @ np.diag(np.log(w1)) @ v1.T
    log2 = v2 @ np.diag(np.log(w2)) @ v2.T
    d_le = float(np.linalg.norm(log1 - log2, ord="fro"))
    return d_ai, d_le


def build_spd_manifold_regime_radar() -> dict:
    """第 109 轮实证落地：8 资产 SPD 黎曼流形仿射不变测地速度（d_AI）宏观结构断裂预警雷达。

    严格截断至最近已收盘交易日，只作宏观相关性突变与结构断裂预警提示，不自动改动组合权重。
    """
    if not LH_EXT_PARQUET.is_file():
        return {"available": False, "note": "本地尚未归档 8 资产长周期扩展序列"}

    asset_cols = [
        "hs300_tri", "csi_div_tri", "sp500_cny_tr", "ndx100_cny_tr",
        "gold_cny_tr", "hsi_cny", "bond10y_tr", "commodity_cny_tr",
    ]
    df = _load_live_extended_frame(asset_cols)
    if df.empty:
        return {"available": False, "note": "8 资产扩展序列为空"}

    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    expected = latest_close()
    cutoff = expected or radar_clock()[0]
    df = df[df["trading_date"] <= cutoff].sort_values("trading_date").drop_duplicates("trading_date", keep="last")
    if len(df) < 650:
        return {"available": False, "note": "有效交易日不足 650 日，无法计算 2 年滚动流形分位"}

    # Use recent 800 trading days (~3.2 years) for fast exact 504d rolling z-score & percentile
    tail = df.tail(800).reset_index(drop=True)
    px = tail[asset_cols].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.zeros_like(px)
        ret[1:] = np.log(np.maximum(px[1:], 1e-8) / np.maximum(px[:-1], 1e-8))
        ret = np.where(np.isfinite(ret) & (np.abs(ret) < 0.30), ret, 0.0)

    n = len(tail)
    d_ai = np.full(n, np.nan, dtype=np.float64)
    d_le = np.full(n, np.nan, dtype=np.float64)
    for i in range(120, n):
        s_short = _oas_spd_cov(ret[i - 29 : i + 1])
        s_long = _oas_spd_cov(ret[i - 119 : i + 1])
        d_ai[i], d_le[i] = _spd_geodesic(s_short, s_long)

    valid = np.isfinite(d_ai)
    if int(valid.sum()) < 260:
        return {"available": False, "note": "SPD 协方差序列有效样本不足"}

    cur_ai = float(d_ai[-1])
    cur_le = float(d_le[-1])
    win_504 = d_ai[max(120, n - 504) : n]
    win_504 = win_504[np.isfinite(win_504)]
    z_ai = float((cur_ai - np.mean(win_504)) / max(float(np.std(win_504)), 1e-6))
    pct_2y = float(np.mean(win_504 <= cur_ai)) * 100.0

    r60 = ret[-60:]
    corr_sb = float(np.corrcoef(r60[:, 0], r60[:, 6])[0, 1])
    corr_au = float(np.corrcoef(r60[:, 0], r60[:, 3])[0, 1])
    corr_ag = float(np.corrcoef(r60[:, 0], r60[:, 4])[0, 1])
    as_of = str(tail["trading_date"].iloc[-1])
    stale = bool(expected and (expected - tail["trading_date"].iloc[-1]).days > 5)

    if z_ai >= 1.5:
        regime, level = "宏观结构剧烈断裂（警惕相关性突变）", "warn"
    elif z_ai >= 1.0:
        regime, level = "相关性切换升温（保持风险分散）", "live"
    else:
        regime, level = "跨资产协方差结构常态平稳", "ok"

    return {
        "available": True,
        "as_of": as_of,
        "expected_date": expected.isoformat() if expected else None,
        "stale": stale,
        "d_ai": round(cur_ai, 3),
        "d_le": round(cur_le, 3),
        "z_ai": round(z_ai, 2),
        "pct_2y": round(pct_2y, 1),
        "corr_stock_bond60": round(corr_sb, 2) if np.isfinite(corr_sb) else None,
        "corr_a_ndx60": round(corr_au, 2) if np.isfinite(corr_au) else None,
        "corr_a_gold60": round(corr_ag, 2) if np.isfinite(corr_ag) else None,
        "regime_label": regime,
        "level": level,
        "policy_note": "第 109 轮 19 年/11.5 年实证定案：8 资产 SPD 黎曼测地速度精准捕获宏观相关性断裂（2015/2018/2020-04/2024-11/2025-05），但月频急跌后降股易踏空 V 型反弹，故仅作结构断裂预警雷达，不自动改动组合权重。",
    }


def build_absorption_ratio_radar() -> dict:
    """第 127 轮实证落地：6 资产 Kritzman (2011) 系统性吸收率突变（ΔAR）全球跨资产共振预警雷达。

    严格截断至最近已收盘交易日，只作跨资产分散度收窄与全球共振危机预警提示灯，不自动改动默认策略或交易。
    """
    if not LH_EXT_PARQUET.is_file():
        return {"available": False, "note": "本地尚未归档 6 资产长周期扩展序列"}

    asset_cols = [
        "hs300_tri", "sp500_cny_tr", "ndx100_cny_tr",
        "gold_cny_tr", "bond10y_tr", "commodity_cny_tr",
    ]
    df = _load_live_extended_frame(asset_cols)
    if df.empty:
        return {"available": False, "note": "6 资产扩展序列为空"}

    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    expected = latest_close()
    cutoff = expected or radar_clock()[0]
    df = df[df["trading_date"] <= cutoff].sort_values("trading_date").drop_duplicates("trading_date", keep="last")
    if len(df) < 400:
        return {"available": False, "note": "有效交易日不足 400 日，无法计算年度吸收率标准化突变"}

    tail = df.tail(600).reset_index(drop=True)
    px = tail[asset_cols].to_numpy(dtype=np.float64)
    n, d = px.shape
    ret = np.full((n, d), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = np.log(np.maximum(px[1:], 1e-8) / np.maximum(px[:-1], 1e-8))

    ar = np.full(n, np.nan, dtype=np.float64)
    eps = 1e-6
    for i in range(63, n):
        win = ret[i - 62 : i + 1]
        if not np.all(np.isfinite(win)):
            continue
        cov = np.cov(win, rowvar=False)
        cov = 0.5 * (cov + cov.T) + eps * np.eye(d)
        std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        corr = cov / np.outer(std, std)
        evals = np.linalg.eigvalsh(0.5 * (corr + corr.T))
        ar[i] = float(np.sum(evals[-2:]) / np.sum(evals))

    s_ar = pd.Series(ar)
    ar_15 = s_ar.rolling(15).mean()
    ar_252 = s_ar.rolling(252).mean()
    ar_std = s_ar.rolling(252).std()
    z_series = (ar_15 - ar_252) / ar_std.replace(0.0, np.nan)
    valid_z = z_series.dropna()
    if len(valid_z) < 60 or not np.isfinite(float(z_series.iloc[-1])):
        return {"available": False, "note": "吸收率序列有效样本不足"}

    cur_ar = float(s_ar.iloc[-1])
    cur_ar15 = float(ar_15.iloc[-1])
    cur_ar252 = float(ar_252.iloc[-1])
    cur_z = float(z_series.iloc[-1])
    pct_1y = float(np.mean(s_ar.tail(252).dropna().to_numpy() <= cur_ar)) * 100.0
    as_of = str(tail["trading_date"].iloc[-1])
    stale = bool(expected and (expected - tail["trading_date"].iloc[-1]).days > 5)

    if cur_z >= 1.5:
        regime, level = "红灯 · 全球跨资产系统性共振（警惕高贝塔敞口）", "warn"
        suggested_cut_pct = 30.0
    elif cur_z >= 1.0:
        regime, level = "黄灯 · 跨资产分散度收窄（联动升温）", "live"
        suggested_cut_pct = round(30.0 * min(1.0, (cur_z - 1.0) / 1.5), 1)
    else:
        regime, level = "绿灯 · 跨资产分散正常（无需额外降仓）", "ok"
        suggested_cut_pct = 0.0

    return {
        "available": True,
        "as_of": as_of,
        "expected_date": expected.isoformat() if expected else None,
        "stale": stale,
        "ar_pct": round(cur_ar * 100.0, 2),
        "ar15_pct": round(cur_ar15 * 100.0, 2),
        "ar252_pct": round(cur_ar252 * 100.0, 2),
        "z_shift": round(cur_z, 2),
        "pct_1y": round(pct_1y, 1),
        "suggested_cut_pct": suggested_cut_pct,
        "regime_label": regime,
        "level": level,
        "policy_note": (
            "第 127 轮 19 年/11.5 年实证定案：6 资产吸收率突变（ΔAR）在 2008（−26.44%→−23.71%）、2020（−13.16%→−12.13%）、"
            "2022（−7.39%→−7.08%）等全球跨资产传染危机中精准预警，近 11.5 年 83/103 个满三年窗双档回撤同浅且无收益损耗；"
            "但对 A 股本土股灾（如 2015–16）不报警。现作全球危机风控提示灯，不自动改动默认策略或交易。"
        ),
    }


def build_polymarket_macro_radar() -> dict:
    """读取本地归档的 Polymarket 全球宏观事件隐含概率（美联储议息/年度降息预期/美国衰退/地缘尾部）。"""
    return load_polymarket_macro_radar()


def build_covariance_calibration_radar() -> dict:
    """跨资产协方差事前风险校准诊断（skfolio / Riskfolio-Lib 吸收落地）。

    在 8 资产扩展序列上以严格因果滚动（前 120 交易日估计 -> 后 20 交易日外样本检验，近 2 年约 24 个非重叠窗）
    实时对照 OAS 线性收缩、SPD 仿射不变测地收缩（α=0.15）与 Gerber-Stat2 抗噪协方差的事前校准度
    （B=std(r_p/σ̂_p)→1、Mahalanobis d²/n→1、QLIKE 越低越好），并同步做 6 资产 Gerber vs Pearson 吸收率交叉核验。
    """
    if not LH_EXT_PARQUET.is_file():
        return {"available": False, "note": "本地尚未归档 8 资产长周期扩展序列"}

    asset_cols = [
        "hs300_tri", "csi_div_tri", "sp500_cny_tr", "ndx100_cny_tr",
        "gold_cny_tr", "hsi_cny", "bond10y_tr", "commodity_cny_tr",
    ]
    df = _load_live_extended_frame(asset_cols)
    if df.empty:
        return {"available": False, "note": "8 资产扩展序列为空"}

    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    expected = latest_close()
    cutoff = expected or radar_clock()[0]
    df = df[df["trading_date"] <= cutoff].sort_values("trading_date").drop_duplicates("trading_date", keep="last")
    if len(df) < 420:
        return {"available": False, "note": "有效交易日不足 420 日，无法运行 20 日外样本协方差校准"}

    tail = df.tail(640).reset_index(drop=True)
    px = tail[asset_cols].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.zeros_like(px)
        ret[1:] = np.log(np.maximum(px[1:], 1e-8) / np.maximum(px[:-1], 1e-8))
        ret = np.where(np.isfinite(ret) & (np.abs(ret) < 0.30), ret, 0.0)

    lookback = 120
    horizon = 20
    realized_wins: list[np.ndarray] = []
    covs_oas: list[np.ndarray] = []
    covs_geo: list[np.ndarray] = []
    covs_gerber: list[np.ndarray] = []

    n = len(ret)
    start_idx = max(lookback + 1, n - 24 * horizon)
    idx = start_idx
    while idx + horizon <= n:
        train_w = ret[idx - lookback : idx]
        test_w = ret[idx : idx + horizon]
        c_oas = oas_covariance(train_w)
        c_geo = geodesic_shrinkage_covariance(c_oas, alpha=0.15)
        c_ger = gerber_covariance(train_w, threshold=0.5)
        realized_wins.append(test_w)
        covs_oas.append(c_oas)
        covs_geo.append(c_geo)
        covs_gerber.append(c_ger)
        idx += horizon

    if len(realized_wins) < 6:
        return {"available": False, "note": "有效非重叠检验窗不足 6 个"}

    # 近似 Ballast 平衡多资产检验权重（A股/红利/美股/黄金/港股/国债/商品）
    test_w = np.array([0.20, 0.15, 0.10, 0.10, 0.15, 0.05, 0.20, 0.05], dtype=np.float64)
    eval_oas = evaluate_covariance_forecast(realized_wins, covs_oas, test_w)
    eval_geo = evaluate_covariance_forecast(realized_wins, covs_geo, test_w)
    eval_ger = evaluate_covariance_forecast(realized_wins, covs_gerber, test_w)

    # 最新 120 日条件数与 6 资产 Gerber vs Pearson 吸收率对照
    latest_train = ret[-lookback:]
    s_oas_now = oas_covariance(latest_train)
    s_geo_now = geodesic_shrinkage_covariance(s_oas_now, alpha=0.15)
    cond_oas = float(np.linalg.cond(s_oas_now))
    cond_geo = float(np.linalg.cond(s_geo_now))

    # 6 资产子集（沪深300/标普/纳指/黄金/国债/商品）近 63 日吸收率交叉核验
    ar_cols = [0, 2, 3, 4, 6, 7]
    r63 = ret[-63:, ar_cols]
    c6_p = oas_covariance(r63)
    s6_p = np.sqrt(np.maximum(np.diag(c6_p), 1e-12))
    e6_p = np.linalg.eigvalsh(c6_p / np.outer(s6_p, s6_p))
    ar_pearson_pct = round(float(np.sum(e6_p[-2:]) / np.sum(e6_p)) * 100.0, 2)

    c6_g = gerber_covariance(r63, threshold=0.5)
    s6_g = np.sqrt(np.maximum(np.diag(c6_g), 1e-12))
    e6_g = np.linalg.eigvalsh(c6_g / np.outer(s6_g, s6_g))
    ar_gerber_pct = round(float(np.sum(e6_g[-2:]) / np.sum(e6_g)) * 100.0, 2)

    estimators = [
        {"name": "OAS 线性收缩", **eval_oas},
        {"name": "SPD 测地收缩 (α=0.15)", **eval_geo},
        {"name": "Gerber 抗噪协方差", **eval_ger},
    ]
    best = min(
        [e for e in estimators if e.get("available") and e.get("qlike") is not None],
        key=lambda x: x["qlike"],
        default=estimators[0],
    )
    bias_best = best.get("bias_stat")
    if bias_best is not None and bias_best > 1.25:
        level = "warn"
    elif bias_best is not None and bias_best < 0.78:
        level = "live"
    else:
        level = "ok"

    as_of = str(tail["trading_date"].iloc[-1])
    stale = bool(expected and (expected - tail["trading_date"].iloc[-1]).days > 5)
    return {
        "available": True,
        "as_of": as_of,
        "expected_date": expected.isoformat() if expected else None,
        "stale": stale,
        "n_windows": len(realized_wins),
        "horizon_days": horizon,
        "estimators": estimators,
        "best_estimator": best["name"],
        "best_verdict": best.get("verdict") or "校准良好",
        "level": level,
        "cond_oas": round(cond_oas, 1),
        "cond_geodesic": round(cond_geo, 1),
        "ar_pearson_pct": ar_pearson_pct,
        "ar_gerber_pct": ar_gerber_pct,
        "policy_note": (
            "外样本 20 日窗协方差事前校准诊断（B≈1.0、d²/n≈1.0、QLIKE 越低越准）：实时核验跨资产风控矩阵是否低估波动，"
            "并对照 Gerber 抗噪吸收率与 Pearson 吸收率是否一致，仅作诊断观察不自动改动封存主方案。"
        ),
    }


def build_etf_flow_radar() -> dict:
    """基于 AlphaPilot 严格次日可用（available <= 今日）全市场 ETF 每日总份额，追踪 6 只旗舰宽基/红利 ETF 净申赎资金流。"""
    if not ALPHAPILOT_SHARES_PQ.is_file():
        return {"available": False, "note": "本地尚未镜像 AlphaPilot ETF 每日份额表"}

    flagships = [
        ("510300.SH", "510300", "沪深300ETF"),
        ("510500.SH", "510500", "中证500ETF"),
        ("512100.SH", "512100", "中证1000ETF"),
        ("588000.SH", "588000", "科创50ETF"),
        ("510050.SH", "510050", "上证50ETF"),
        ("510880.SH", "510880", "红利ETF"),
    ]
    syms = [x[0] for x in flagships]
    today = radar_clock()[0]
    df = pd.read_parquet(ALPHAPILOT_SHARES_PQ, filters=[("symbol", "in", syms)])
    if df.empty:
        return {"available": False, "note": "旗舰宽基 ETF 份额记录为空"}
    df["available"] = pd.to_datetime(df["available"]).dt.date
    df = df[df["available"] <= today].sort_values(["symbol", "available"])
    if df.empty:
        return {"available": False, "note": "无满足次日可用约束的 ETF 份额记录"}

    # 读取最新一年 AlphaPilot 日线收盘价用于估算申赎金额（亿元）
    px_map: dict[str, float] = {}
    kline_dir = ALPHAPILOT_SHARES_PQ.parents[1] / "kline" / "1d" / "cn"
    yr_files = sorted(kline_dir.glob("*.parquet")) if kline_dir.is_dir() else []
    if yr_files:
        kdf = pd.read_parquet(yr_files[-1], columns=["coin", "datetime", "close"], filters=[("coin", "in", syms)])
        if not kdf.empty:
            kdf = kdf.sort_values("datetime")
            for sym, grp in kdf.groupby("coin"):
                px_map[str(sym)] = float(grp["close"].iloc[-1])

    rows: list[dict] = []
    tot_5d_yi = 0.0
    tot_20d_yi = 0.0
    latest_avail = None
    for sym, code6, label in flagships:
        sub = df[df["symbol"] == sym].drop_duplicates("available", keep="last").sort_values("available")
        if len(sub) < 6:
            continue
        cur = sub.iloc[-1]
        cur_sh = float(cur["shares"])
        sh_5 = float(sub.iloc[-6]["shares"]) if len(sub) >= 6 else cur_sh
        sh_20 = float(sub.iloc[-21]["shares"]) if len(sub) >= 21 else float(sub.iloc[0]["shares"])
        d5_sh = cur_sh - sh_5
        d20_sh = cur_sh - sh_20
        px = px_map.get(sym, 0.0)
        flow_5d_yi = (d5_sh * px) / 1e8 if px > 0 else 0.0
        flow_20d_yi = (d20_sh * px) / 1e8 if px > 0 else 0.0
        tot_5d_yi += flow_5d_yi
        tot_20d_yi += flow_20d_yi
        av_d = cur["available"]
        if latest_avail is None or av_d > latest_avail:
            latest_avail = av_d
        rows.append({
            "code": code6,
            "name": label,
            "available_date": av_d.isoformat(),
            "counted_date": str(cur["counted"])[:10],
            "shares_yi": round(cur_sh / 1e8, 2),
            "flow_5d_yi_rmb": round(flow_5d_yi, 2),
            "flow_20d_yi_rmb": round(flow_20d_yi, 2),
            "chg_20d_pct": round(100.0 * d20_sh / max(sh_20, 1.0), 2),
        })

    if not rows or latest_avail is None:
        return {"available": False, "note": "宽基 ETF 份额样本不足"}

    expected = latest_close()
    stale = bool(expected and (expected - latest_avail).days > 5)
    if tot_20d_yi >= 80.0:
        regime, level = "机构资金显著净申购（宽基托底偏强）", "ok"
    elif tot_20d_yi <= -80.0:
        regime, level = "宽基 ETF 持续净赎回（留意筹码派发）", "warn"
    else:
        regime, level = "宽基 ETF 资金流相对平稳", "live"

    return {
        "available": True,
        "as_of": latest_avail.isoformat(),
        "stale": stale,
        "total_flow_5d_yi_rmb": round(tot_5d_yi, 2),
        "total_flow_20d_yi_rmb": round(tot_20d_yi, 2),
        "regime_label": regime,
        "level": level,
        "rows": rows,
        "policy_note": "12 年 2,791 日严格次日 PIT 实证定案（2015–2026）：6 大宽基 ETF 净申赎流对沪深 300 未来 20/60 日 RankIC 为 -0.01 至 -0.08 且两头非单调，不能作机械择时门控，定位于机构筹码温度雷达，不改动封存主方案。",
    }


def build_earnings_reschedule_radar(picks: list[dict] | None = None) -> dict:
    """基于 AlphaPilot A 股财报预约与改期日历，预警持仓中临时推迟披露（rescheduled > scheduled）的会计排雷红灯。"""
    if not ALPHAPILOT_EARNINGS_PQ.is_file():
        return {"available": False, "note": "本地尚未镜像 AlphaPilot A 股财报预约改期表"}

    today = radar_clock()[0]
    df = pd.read_parquet(ALPHAPILOT_EARNINGS_PQ)
    if df.empty:
        return {"available": False, "note": "财报预约改期表为空"}

    df["code6"] = df["symbol"].astype(str).str.split(".").str[0].str.zfill(6)
    df["sched_d"] = pd.to_datetime(df["scheduled"], errors="coerce").dt.date
    df["resched_d"] = pd.to_datetime(df["rescheduled"], errors="coerce").dt.date
    df["actual_d"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    # 聚焦近 180 天至未来 150 天内的报告预约窗
    win_start = today - timedelta(days=180)
    win_end = today + timedelta(days=150)
    eff_d = df["resched_d"].fillna(df["sched_d"])
    sub = df[eff_d.notna() & (eff_d >= win_start) & (eff_d <= win_end)].copy()
    sub["is_delayed"] = sub["resched_d"].notna() & sub["sched_d"].notna() & (sub["resched_d"] > sub["sched_d"])
    market_delayed = int(sub["is_delayed"].sum())

    pick_map = {str(p.get("code", "")).split(".")[0].zfill(6): str(p.get("name") or "") for p in (picks or [])}
    delayed_alerts: list[dict] = []
    upcoming: list[dict] = []
    if pick_map:
        psub = sub[sub["code6"].isin(pick_map)].sort_values(["code6", "period"], ascending=[True, False])
        for code6, grp in psub.groupby("code6"):
            r = grp.iloc[0]
            rec = {
                "code": code6,
                "name": pick_map.get(code6) or "",
                "period": str(r["period"])[:10],
                "scheduled": str(r["sched_d"]) if pd.notna(r["sched_d"]) else "",
                "rescheduled": str(r["resched_d"]) if pd.notna(r["resched_d"]) else "",
                "actual_date": str(r["actual_d"]) if pd.notna(r["actual_d"]) else "",
                "delayed": bool(r["is_delayed"]),
            }
            if rec["delayed"]:
                delayed_alerts.append(rec)
            elif rec["scheduled"] and not rec["actual_date"]:
                upcoming.append(rec)

    return {
        "available": True,
        "as_of": today.isoformat(),
        "market_delayed_count": market_delayed,
        "checked_picks": len(pick_map),
        "delayed_alert_count": len(delayed_alerts),
        "delayed_alerts": delayed_alerts,
        "upcoming": upcoming[:12],
        "policy_note": "12 年 18 万条财报预约严格 PIT 实证定案（2015–2026）：推迟 ≥5 日后 20 日超额仅 -0.08%（t=-0.46）、逾期未披露 +0.03%（t=+0.19），不构成显著选股扣分项，定位于持仓审计异常人工复核雷达，不改动封存权重。",
    }


def build_all_live_radars(picks: list[dict] | None = None) -> dict:
    hk_sfc = build_hk_sfc_crowding_radar()
    etf_option_vrp = build_etf_option_vrp_radar()
    wc_forensic = build_working_capital_forensic_radar(picks=picks)
    announcements = build_announcement_event_radar(picks=picks)
    spd_manifold = build_spd_manifold_regime_radar()
    absorption_ratio = build_absorption_ratio_radar()
    polymarket_macro = build_polymarket_macro_radar()
    cov_calibration = build_covariance_calibration_radar()
    etf_flow = build_etf_flow_radar()
    earnings_reschedule = build_earnings_reschedule_radar(picks=picks)

    freshness_summary = decorate_payload_freshness(
        {
            "components": {
                "hk_sfc": {"available": hk_sfc.get("available"), "stale": hk_sfc.get("stale"), "as_of": hk_sfc.get("available_date"), "max_age_seconds": 14 * 86400},
                "etf_option_vrp": {"available": etf_option_vrp.get("available"), "stale": bool(etf_option_vrp.get("stale_count")), "as_of": etf_option_vrp.get("as_of"), "max_age_seconds": 5 * 86400},
                "spd_manifold": {"available": spd_manifold.get("available"), "stale": spd_manifold.get("stale"), "as_of": spd_manifold.get("as_of"), "max_age_seconds": 5 * 86400},
                "absorption_ratio": {"available": absorption_ratio.get("available"), "stale": absorption_ratio.get("stale"), "as_of": absorption_ratio.get("as_of"), "max_age_seconds": 5 * 86400},
                "polymarket_macro": {"available": polymarket_macro.get("available"), "stale": polymarket_macro.get("stale"), "updated_at": polymarket_macro.get("fetched_at_utc") or polymarket_macro.get("as_of"), "max_age_seconds": 36 * 3600},
                "covariance_calibration": {"available": cov_calibration.get("available"), "stale": cov_calibration.get("stale"), "as_of": cov_calibration.get("as_of"), "max_age_seconds": 5 * 86400},
                "etf_flow": {"available": etf_flow.get("available"), "stale": etf_flow.get("stale"), "as_of": etf_flow.get("as_of"), "max_age_seconds": 5 * 86400},
            }
        }
    )
    return {
        "schema": "ballast.live_radars.v2",
        "hk_sfc": hk_sfc,
        "etf_option_vrp": etf_option_vrp,
        "wc_forensic": wc_forensic,
        "announcements": announcements,
        "spd_manifold": spd_manifold,
        "absorption_ratio": absorption_ratio,
        "polymarket_macro": polymarket_macro,
        "covariance_calibration": cov_calibration,
        "etf_flow": etf_flow,
        "earnings_reschedule": earnings_reschedule,
        "freshness_guard": {
            "stale": freshness_summary["stale"],
            "stale_components": freshness_summary["stale_components"],
            "checked_at_bj": freshness_summary["checked_at_bj"],
        },
    }
