"""多渠道公开数据增量采集引擎（宏观两融/PMI/CPI/PPI/中美利差 + 上交所 ETF 份额 + 龙虎榜机构 + 东财人气 + 券商一致预期 + 机构调研）。

全部使用 100% 免费官方/公开渠道（AkShare -> 上交所/深交所/统计局/东方财富公开接口）：
1. 宏观与流动性（落盘 `std/macro_public/*.parquet`）：
   - `margin_balance.parquet`: 上交所+深交所每日融资融券余额
   - `china_pmi.parquet` / `china_cpi.parquet` / `china_ppi.parquet`: 国家统计局官方月度宏观景气与通胀
   - `bond_zh_us_yield.parquet`: 中美国债收益率曲线与利差
2. 市场微观与外部观点（幂等落库 `BUSINESS_DB` 既有表，立即可供 `/external`、`/etf`、`/market`、选股与 AI 投委会使用）：
   - `etf_share_flow`: 上交所官方 ETF 每日份额规模与估算净申赎
   - `market_lhb_record`: 每日龙虎榜机构买卖统计
   - `ext_crowd_sentiment`: 东方财富全市场人气榜 Top-100
   - `ext_consensus_estimate`: 全市场 2,700+ 只股票券商研报评级与盈利一致预期
   - `ext_ir_survey`: 近期上市公司机构调研统计

单渠道故障严格隔离：任一渠道超时或限流均记录原文错误并继续其余渠道，绝不阻塞主链或伪造数据。
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd

from invest.platform.runtime.paths import BUSINESS_DB, STD_ROOT

BJ = timezone(timedelta(hours=8))
MACRO_ROOT = STD_ROOT / "macro_public"
GLOBAL_BARS_ROOT = STD_ROOT / "global_bars"
GLOBAL_MACRO_PATH = GLOBAL_BARS_ROOT / "global_macro_futures_fx_daily.parquet"
CORE_GLOBAL_MACRO_TICKERS = (
    "^VIX", "^VXN", "^GSPC", "^NDX", "^TNX", "^TYX",
    "DX-Y.NYB", "CNY=X", "GC=F", "CL=F", "HG=F", "^HSI", "^N225",
)
_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _code_to_sid_map() -> dict[str, str]:
    sec_path = STD_ROOT / "securities" / "securities.parquet"
    if not sec_path.is_file():
        return {}
    sec = pd.read_parquet(sec_path, columns=["security_id", "code", "valid_from"])
    sec = sec.sort_values("valid_from").drop_duplicates("code", keep="last")
    return {str(c).zfill(6): str(sid) for c, sid in zip(sec["code"], sec["security_id"])}


def refresh_macro_public(day: date) -> dict[str, Any]:
    """刷新两融余额、PMI/CPI/PPI 与中美国债利差至 `std/macro_public/`。"""
    MACRO_ROOT.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    errors: dict[str, str] = {}

    # 1. 上交所 + 深交所每日两融余额
    try:
        sh = ak.macro_china_market_margin_sh()
        sz = ak.macro_china_market_margin_sz()
        sh["exchange"] = "SSE"
        sz["exchange"] = "SZSE"
        comb = pd.concat([sh, sz], ignore_index=True)
        comb["日期"] = pd.to_datetime(comb["日期"], errors="coerce").dt.strftime("%Y-%m-%d")
        comb = comb.dropna(subset=["日期"]).drop_duplicates(["日期", "exchange"], keep="last").sort_values(["日期", "exchange"])
        _write_parquet_atomic(comb, MACRO_ROOT / "margin_balance.parquet")
        out["margin_balance"] = {"rows": len(comb), "max_date": str(comb["日期"].max())}
    except Exception as exc:
        errors["margin_balance"] = f"{type(exc).__name__}: {exc}"

    # 2. PMI / CPI / PPI（月度官方统计，文件超过 3 天自动刷新）
    for key, fn_name in (
        ("china_pmi", "macro_china_pmi"),
        ("china_cpi", "macro_china_cpi"),
        ("china_ppi", "macro_china_ppi"),
    ):
        target_p = MACRO_ROOT / f"{key}.parquet"
        try:
            df = getattr(ak, fn_name)()
            if df is not None and not df.empty:
                _write_parquet_atomic(df, target_p)
                out[key] = {"rows": len(df), "latest": str(df.iloc[0, 0])}
        except Exception as exc:
            errors[key] = f"{type(exc).__name__}: {exc}"

    # 3. 中美国债收益率曲线与 10Y 利差
    try:
        start_s = f"{day.year - 2}0101"
        by = ak.bond_zh_us_yield_em(start_date=start_s)
        if by is not None and not by.empty:
            _write_parquet_atomic(by, MACRO_ROOT / "bond_zh_us_yield.parquet")
            out["bond_zh_us_yield"] = {"rows": len(by), "max_date": str(by["日期"].max()) if "日期" in by.columns else None}
    except Exception as exc:
        errors["bond_zh_us_yield"] = f"{type(exc).__name__}: {exc}"

    return {"ok": out, "errors": errors}


def refresh_etf_share_flow(day: date, *, db_path: Path | None = None) -> dict[str, Any]:
    """采集上交所官方全量 ETF 份额规模写入 `BUSINESS_DB.etf_share_flow`（幂等去重）。"""
    df = ak.fund_etf_scale_sse()
    if df is None or df.empty:
        return {"rows_saved": 0, "as_of": None}

    saved = 0
    latest_dt = None
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        # 读取各 ETF 上次已入库份额，用以估算净申赎份额变动
        prev_map: dict[str, tuple[str, float]] = {}
        for code, dt_s, sh in conn.execute(
            "SELECT code, as_of, shares FROM etf_share_flow ORDER BY as_of ASC"
        ).fetchall():
            if code and sh is not None:
                prev_map[str(code)] = (str(dt_s), float(sh))

        for r in df.itertuples(index=False):
            code = str(getattr(r, "基金代码", "")).strip().zfill(6)
            dt_raw = getattr(r, "统计日期", None)
            shares_raw = getattr(r, "基金份额", None)
            if not code or dt_raw is None or shares_raw is None or pd.isna(shares_raw):
                continue
            as_of = str(pd.Timestamp(dt_raw).date())
            shares = float(shares_raw)
            latest_dt = as_of if (latest_dt is None or as_of > latest_dt) else latest_dt
            prev = prev_map.get(code)
            delta_shares = (shares - prev[1]) if (prev and prev[0] < as_of) else None
            # 清理同日旧行确保幂等
            conn.execute("DELETE FROM etf_share_flow WHERE code=? AND as_of=?", (code, as_of))
            conn.execute(
                "INSERT INTO etf_share_flow (code, as_of, shares, net_amount, nav, source, note) VALUES (?,?,?,?,?,?,?)",
                (
                    code, as_of, shares, delta_shares, None,
                    "sse_official_etf_scale",
                    f"{getattr(r, '基金简称', '')} ({getattr(r, 'ETF类型', '')})".strip(),
                ),
            )
            saved += 1
        conn.commit()
    return {"rows_saved": saved, "as_of": latest_dt}


def refresh_market_lhb(day: date, *, db_path: Path | None = None) -> dict[str, Any]:
    """采集当日龙虎榜机构买卖统计写入 `BUSINESS_DB.market_lhb_record`（幂等去重）。"""
    d_str = day.strftime("%Y%m%d")
    df = ak.stock_lhb_jgmmtj_em(start_date=d_str, end_date=d_str)
    if df is None or df.empty:
        return {"rows_saved": 0, "trade_date": day.isoformat()}

    saved = 0
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        for r in df.itertuples(index=False):
            code = str(getattr(r, "代码", "")).strip().zfill(6)
            td_raw = getattr(r, "上榜日期", day)
            td_iso = str(pd.Timestamp(td_raw).date())
            buy = float(getattr(r, "机构买入总额", 0.0) or 0.0)
            sell = float(getattr(r, "机构卖出总额", 0.0) or 0.0)
            b_cnt = int(getattr(r, "买方机构数", 0) or 0)
            s_cnt = int(getattr(r, "卖方机构数", 0) or 0)
            reason = str(getattr(r, "上榜原因", "") or "")
            seat = f"机构汇总(买{b_cnt}/卖{s_cnt})"
            conn.execute(
                "DELETE FROM market_lhb_record WHERE trade_date=? AND code=? AND seat_type='机构专用汇总'",
                (td_iso, code),
            )
            conn.execute(
                "INSERT INTO market_lhb_record (trade_date, code, seat, seat_type, reason, buy, sell) VALUES (?,?,?,?,?,?,?)",
                (td_iso, code, seat, "机构专用汇总", reason, buy, sell),
            )
            saved += 1
        conn.commit()
    return {"rows_saved": saved, "trade_date": day.isoformat()}


def refresh_crowd_sentiment(day: date, *, db_path: Path | None = None) -> dict[str, Any]:
    """采集东方财富全市场实时人气榜 Top-100 写入 `BUSINESS_DB.ext_crowd_sentiment`（先校验再替换）。"""
    df = ak.stock_hot_rank_em()
    if df is None or df.empty:
        return {"rows_saved": 0}
    sid_map = _code_to_sid_map()
    obs_day = day.isoformat()
    obs_ts = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
    staged: list[tuple[str, str, str, str, int, float | None]] = []
    for r in df.itertuples(index=False):
        raw_code = str(getattr(r, "代码", "")).strip()
        code = raw_code[-6:] if len(raw_code) >= 6 else raw_code.zfill(6)
        if not code.isdigit():
            continue
        rank = int(getattr(r, "当前排名", 0) or 0)
        chg = getattr(r, "涨跌幅", None)
        heat = float(chg) if (chg is not None and pd.notna(chg)) else None
        staged.append((sid_map.get(code, ""), code, "东财人气榜", obs_ts, rank, heat))
    if not staged:
        raise ValueError("东方财富人气榜未解析出有效证券行，保留当日已有记录")
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        conn.execute(
            "DELETE FROM ext_crowd_sentiment WHERE platform='东财人气榜' AND substr(observed_at,1,10)=?",
            (obs_day,),
        )
        conn.executemany(
            "INSERT INTO ext_crowd_sentiment (security_id, code, platform, observed_at, rank, heat) VALUES (?,?,?,?,?,?)",
            staged,
        )
        conn.commit()
    return {"rows_saved": len(staged), "observed_at": obs_ts}


def refresh_consensus_estimates(day: date, *, db_path: Path | None = None) -> dict[str, Any]:
    """采集东方财富全市场券商盈利一致预期（2,700+ 股）写入 `BUSINESS_DB.ext_consensus_estimate`（先校验再替换）。"""
    df = ak.stock_profit_forecast_em()
    if df is None or df.empty:
        return {"rows_saved": 0}
    sid_map = _code_to_sid_map()
    rep_day = day.isoformat()
    eps_cols = [
        (int(c[:4]), c) for c in df.columns
        if len(c) >= 6 and c[:4].isdigit() and "每股收益" in c
    ]
    staged: list[tuple[Any, ...]] = []
    for _, row in df.iterrows():
        code = str(row.get("代码", "")).strip().zfill(6)
        if not code or not code.isdigit():
            continue
        sid = sid_map.get(code, "")
        if not sid:
            continue
        cnt = int(row.get("研报数") or 0) if pd.notna(row.get("研报数")) else 0
        buy_n = int(row.get("机构投资评级(近六个月)-买入") or 0) if pd.notna(row.get("机构投资评级(近六个月)-买入")) else 0
        add_n = int(row.get("机构投资评级(近六个月)-增持") or 0) if pd.notna(row.get("机构投资评级(近六个月)-增持")) else 0
        rating = f"研报{cnt}篇(买{buy_n}/增{add_n})"
        for yr, col in eps_cols:
            val = pd.to_numeric(row.get(col), errors="coerce")
            if pd.isna(val):
                continue
            staged.append((sid, code, "东方财富一致预期", rep_day, yr, float(val), None, None, rating))
    if not staged:
        raise ValueError("东方财富一致预期未解析出有效盈利预测行，保留当日已有记录")
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        conn.execute(
            "DELETE FROM ext_consensus_estimate WHERE institution='东方财富一致预期' AND report_date=?",
            (rep_day,),
        )
        conn.executemany(
            """INSERT OR REPLACE INTO ext_consensus_estimate
               (security_id, code, institution, report_date, year, eps, revenue, target_price, rating)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            staged,
        )
        conn.commit()
    return {"rows_saved": len(staged), "stocks": int(len(df)), "report_date": rep_day}


def refresh_ir_surveys(day: date, *, db_path: Path | None = None) -> dict[str, Any]:
    """采集近期上市公司公开机构调研统计写入 `BUSINESS_DB.ext_ir_survey`（不伪造无法解析的调研日期）。"""
    start_s = (day - timedelta(days=30)).strftime("%Y%m%d")
    df = ak.stock_jgdy_tj_em(date=start_s)
    if df is None or df.empty:
        return {"rows_saved": 0, "skipped_invalid_date": 0}
    sid_map = _code_to_sid_map()
    saved = 0
    skipped_invalid_date = 0
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        for _, row in df.iterrows():
            code = str(row.get("代码", "")).strip().zfill(6)
            if not code or not code.isdigit():
                continue
            s_dt_raw = row.get("接待日期") or row.get("公告日期")
            if s_dt_raw is None or (isinstance(s_dt_raw, float) and pd.isna(s_dt_raw)) or not str(s_dt_raw).strip():
                skipped_invalid_date += 1
                continue
            try:
                s_dt = str(pd.Timestamp(s_dt_raw).date())
            except Exception:
                skipped_invalid_date += 1
                continue
            cnt = int(row.get("接待机构数量") or 0) if pd.notna(row.get("接待机构数量")) else 0
            place = str(row.get("接待地点") or "")
            way = str(row.get("接待方式") or "")
            summary = f"{way} {place}".strip() or "公开机构调研"
            conn.execute(
                "DELETE FROM ext_ir_survey WHERE code=? AND survey_date=? AND source_url='eastmoney:stock_jgdy_tj_em'",
                (code, s_dt),
            )
            conn.execute(
                """INSERT INTO ext_ir_survey
                   (security_id, code, survey_date, institution_count, institutions, summary, source_url)
                   VALUES (?,?,?,?,?,?,?)""",
                (sid_map.get(code, ""), code, s_dt, cnt, "", summary, "eastmoney:stock_jgdy_tj_em"),
            )
            saved += 1
        conn.commit()
    return {"rows_saved": saved, "skipped_invalid_date": skipped_invalid_date}


def _fetch_one_yahoo_macro(sym: str, range_str: str = "3mo") -> pd.DataFrame | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range={range_str}&interval=1d"
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers=_YAHOO_HEADERS)
            with urllib.request.urlopen(req, timeout=12) as r:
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
            c = q.get("close")
            if not c:
                return None
            adj = adj_l if (adj_l and len(adj_l) == len(c)) else c
            meta = item.get("meta") or {}
            tz_name = str(meta.get("exchangeTimezoneName") or ("Europe/London" if sym.endswith("=X") else "America/New_York"))
            try:
                dates = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz_name).tz_localize(None).normalize()
            except Exception:
                dates = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize()
            # 丢弃尚未收盘或跨午夜提前冒出的未完结日线（按 UTC 完整日截断，防 CNY=X 提前入表）
            now_utc = pd.Timestamp.now(tz="UTC")
            ts_utc = pd.to_datetime(ts, unit="s", utc=True)
            df = pd.DataFrame({
                "symbol": sym,
                "market": "GLOBAL_MACRO",
                "trading_date": dates,
                "_ts_utc": ts_utc,
                "open": np.asarray(pd.to_numeric(q.get("open"), errors="coerce"), dtype=np.float32),
                "high": np.asarray(pd.to_numeric(q.get("high"), errors="coerce"), dtype=np.float32),
                "low": np.asarray(pd.to_numeric(q.get("low"), errors="coerce"), dtype=np.float32),
                "close": np.asarray(pd.to_numeric(c, errors="coerce"), dtype=np.float32),
                "adj_close": np.asarray(pd.to_numeric(adj, errors="coerce"), dtype=np.float32),
                "volume": np.nan_to_num(np.asarray(pd.to_numeric(q.get("volume"), errors="coerce"), dtype=np.float64), nan=0.0),
            })
            # 过滤未来时间戳；对 24h 外汇品种排除当日尚未走完的 UTC 当天行
            df = df[df["_ts_utc"] <= now_utc]
            if sym.endswith("=X"):
                df = df[df["trading_date"] < now_utc.tz_localize(None).normalize()]
            df = df.drop(columns=["_ts_utc"]).dropna(subset=["open", "high", "low", "close"])
            df = df[(df["close"] > 0) & (df["open"] > 0)].drop_duplicates(subset=["trading_date"], keep="last")
            return df if not df.empty else None
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def refresh_global_macro_bars(
    day: date,
    *,
    tickers: tuple[str, ...] = CORE_GLOBAL_MACRO_TICKERS,
    path: Path | None = None,
) -> dict[str, Any]:
    """增量刷新全球宏观与恐慌指数日线（^VIX/^GSPC/CNY=X/美债利率/商品），防止跨月风控门冻结。"""
    target = path or GLOBAL_MACRO_PATH
    existing = pd.read_parquet(target) if target.is_file() else pd.DataFrame()
    range_str = "1mo"
    if not existing.empty and "trading_date" in existing.columns:
        existing["trading_date"] = pd.to_datetime(existing["trading_date"]).dt.normalize()
        vix_sub = existing[existing["symbol"] == "^VIX"]
        cur_max = vix_sub["trading_date"].max().date() if not vix_sub.empty else existing["trading_date"].max().date()
        gap_days = (day - cur_max).days
        if gap_days > 22:
            range_str = "6mo"
        elif gap_days > 10:
            range_str = "3mo"
    else:
        range_str = "2y"

    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_one_yahoo_macro, sym, range_str): sym for sym in tickers}
        for fut in as_completed(futs):
            sym = futs[fut]
            df_one = fut.result()
            if df_one is not None and not df_one.empty:
                frames.append(df_one)
            else:
                failed.append(sym)
    if not frames:
        raise RuntimeError(f"Yahoo 全球宏观增量拉取全部失败（{len(failed)}/{len(tickers)}）")

    new_df = pd.concat(frames, ignore_index=True)
    if not existing.empty:
        merged = pd.concat([existing, new_df], ignore_index=True)
    else:
        merged = new_df
    merged["trading_date"] = pd.to_datetime(merged["trading_date"]).dt.normalize()
    # 彻底清理外汇品种（如 CNY=X）历史残留的周六/周日伪交易日键
    is_fx_weekend = merged["symbol"].astype(str).str.endswith("=X") & (merged["trading_date"].dt.dayofweek >= 5)
    if bool(is_fx_weekend.any()):
        merged = merged.loc[~is_fx_weekend].copy()
    merged = merged.drop_duplicates(["symbol", "trading_date"], keep="last").sort_values(["symbol", "trading_date"]).reset_index(drop=True)
    _write_parquet_atomic(merged, target)
    vix_rows = merged[merged["symbol"] == "^VIX"]
    vix_max = str(vix_rows["trading_date"].max().date()) if not vix_rows.empty else str(merged["trading_date"].max().date())
    return {
        "rows_total": int(len(merged)),
        "rows_fetched": int(len(new_df)),
        "updated_tickers": len(frames),
        "failed_tickers": failed,
        "vix_max_date": vix_max,
        "max_date": str(merged["trading_date"].max().date()),
    }


def refresh_all_public_feeds(day: date, *, include_consensus: bool = True, db_path: Path | None = None) -> dict[str, Any]:
    """统一执行全部公开多渠道数据刷新（单渠道容错隔离，返回逐渠道结果与原文错误）。"""
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}

    tasks = [
        ("macro_public", lambda: refresh_macro_public(day)),
        ("global_macro_bars", lambda: refresh_global_macro_bars(day)),
        ("etf_share_flow", lambda: refresh_etf_share_flow(day, db_path=db_path)),
        ("market_lhb", lambda: refresh_market_lhb(day, db_path=db_path)),
        ("crowd_sentiment", lambda: refresh_crowd_sentiment(day, db_path=db_path)),
        ("ir_surveys", lambda: refresh_ir_surveys(day, db_path=db_path)),
    ]
    if include_consensus:
        tasks.append(("consensus_estimates", lambda: refresh_consensus_estimates(day, db_path=db_path)))

    for name, fn in tasks:
        try:
            res = fn()
            results[name] = res
            if name == "macro_public" and res.get("errors"):
                for k, v in res["errors"].items():
                    errors[f"macro:{k}"] = v
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            results[name] = {"error": errors[name]}

    return {"day": day.isoformat(), "results": results, "errors": errors, "ok_channels": len(tasks) - len(errors)}
