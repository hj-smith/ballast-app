"""增量归档 SFC 周报、ETF 波动率和美股黄金隐波，保留上游原文与逐次回执。"""
import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from invest.modules.data.feed_guard import (
    classify_us_quote_freshness,
    fetch_bytes_with_guard,
)
from invest.modules.data.live_risk_radars import BJ, SFC_PARQUET, VRP_PARQUET, latest_close
from invest.modules.data.polymarket_macro import refresh_polymarket_macro
from invest.modules.research.derivatives_hedging import QVIX_PATH, build_pit_vol_vrp_curve
from invest.platform.calendar import trading_days_between
from invest.platform.persistence.files import write_parquet
from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

CBOE_PAIRS = STD_ROOT / "other_assets" / "cboe_rotation.parquet"
FRED_SERIES = {"VIX3M": "VXVCLS", "GVZ": "GVZCLS"}
YAHOO_SERIES = {"VIX3M": "%5EVIX3M", "GVZ": "%5EGVZ"}
CBOE_RETRIES = 3
CBOE_RETRY_DELAY = 1.0

SFC_INDEX = ("https://www.sfc.hk/en/Regulatory-functions/Market/Short-position-reporting/"
             "Aggregated-reportable-short-positions-of-specified-shares")
QVIX_URL = "http://1.optbbs.com/d/csv/d/k.csv"
ETF_COLUMNS = {"510050": 1, "510300": 9, "510500": 67}
SSE_SOURCE_TAG = "sse_official_30d_atm_iv"


def fetch(source, dataset, url, retries: int = 3):
    requested = datetime.now(timezone.utc)
    raw, hdrs, status = fetch_bytes_with_guard(
        str(source),
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30.0,
        max_retries=max(0, retries - 1),
        backoff_base_s=1.0,
    )
    modified = hdrs.get("Last-Modified") or hdrs.get("last-modified")
    write_http_bytes(source, dataset, url, {"last_modified": modified}, raw, requested, status)
    return raw, modified


def sfc_week(raw, day, observed, modified):
    frame = pd.read_csv(BytesIO(raw), dtype=str)
    dates = pd.to_datetime(frame["Date"], format="%d/%m/%Y")
    if frame.empty or not dates.eq(day).all():
        raise ValueError("SFC 周报日期不一致")
    published = parsedate_to_datetime(modified).astimezone(BJ).date() if modified else observed
    available = max(day.date() + timedelta(days=10), observed, published + timedelta(days=1))
    while available.weekday() >= 5:
        available += timedelta(days=1)
    result = pd.DataFrame({
        "snapshot_date": day, "available_date": pd.Timestamp(available),
        "hk_code": frame["Stock Code"].str.strip().str.zfill(5),
        "stock_name": frame["Stock Name"].str.strip(),
        "short_shares": pd.to_numeric(frame["Aggregated Reportable Short Positions (Shares)"]),
        "short_hkd": pd.to_numeric(frame["Aggregated Reportable Short Positions (HK$)"]),
    })
    if (result.isna().any().any() or not result.hk_code.str.fullmatch(r"\d{5}").all()
            or result.hk_code.duplicated().any() or (result[["short_shares", "short_hkd"]] < 0).any().any()):
        raise ValueError("SFC 周报明细异常")
    return result


def refresh_sfc():
    original = pd.read_parquet(SFC_PARQUET)
    latest = original.snapshot_date.max()
    index, _ = fetch("sfc", "weekly_index", SFC_INDEX)
    links = re.findall(r'href="(https://www\.sfc\.hk/-/media/EN/pdf/spr/[^"]*?_(\d{8})\.csv[^"]*)"',
                       index.decode("utf8"), re.I)
    if not links:
        raise ValueError("未找到 SFC 周报下载链接")
    weeks = []
    for text, url in sorted({text: url for url, text in links}.items()):
        day = pd.Timestamp(text)
        if day <= latest:
            continue
        raw, modified = fetch("sfc", "short_positions", url)
        weeks.append(sfc_week(raw, day, datetime.now(BJ).date(), modified))
    updated = pd.concat([original, *weeks], ignore_index=True)
    if weeks:
        write_parquet(updated, SFC_PARQUET)
    return {"added": len(updated) - len(original), "total": len(updated), "weeks": updated.snapshot_date.nunique(),
            "snapshot": updated.snapshot_date.max().date(), "available": updated.available_date.max().date()}


def qvix_increment(raw, original, through):
    columns = [0] + [start + offset for start in ETF_COLUMNS.values() for offset in range(4)]
    source = pd.read_csv(BytesIO(raw), encoding="gbk", header=0, dtype=str, usecols=columns)
    if list(source.columns[1:]) != [str(number + 1) for number in columns[1:]]:
        raise ValueError("QVIX 上游列序变化，暂停入库")
    dates = pd.to_datetime(source.iloc[:, 0], format="%Y/%m/%d", errors="coerce").dt.date
    pieces = []
    for index, code in enumerate(ETF_COLUMNS):
        subset = original[original.underlying_code == code]
        fresh = (dates > subset.trading_date.max()) & (dates <= through)
        values = source.loc[fresh].iloc[:, 1 + 4 * index:5 + 4 * index].apply(pd.to_numeric, errors="coerce").astype(float)
        values.columns = ["open", "high", "low", "close"]
        values["trading_date"] = dates[fresh]
        values = values.dropna().drop_duplicates().drop_duplicates("trading_date", keep=False)
        prices = values[["open", "high", "low", "close"]]
        valid = (np.isfinite(prices) & (prices > 0)).all(axis=1)
        valid &= prices.high.eq(prices.max(axis=1)) & prices.low.eq(prices.min(axis=1))
        values = values.loc[valid].copy()
        values["underlying_code"] = code
        values["qvix_name"] = subset.qvix_name.iloc[-1]
        values["iv_decimal"] = values.close / 100
        values["source"] = "1.optbbs.com"
        pieces.append(values)
    return pd.concat(pieces, ignore_index=True)[original.columns]


def _fourth_wednesday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (2 - first.weekday()) % 7
    return first + timedelta(days=offset + 21)


def sse_day_atm_iv(frame: pd.DataFrame, trade_day: date, qvix_names: dict[str, str]) -> pd.DataFrame:
    """由上交所官方期权风险指标计算各标的 30 日方差插值平值隐含波动率（DTE >= 7，|Delta| in [0.35, 0.65]）。"""
    cols = ["trading_date", "underlying_code", "qvix_name", "open", "high", "low", "close", "iv_decimal", "source"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=cols)
    work = frame.copy()
    work["ul"] = work["CONTRACT_ID"].astype(str).str[:6]
    work["ym"] = work["CONTRACT_ID"].astype(str).str[7:11]
    work["delta"] = pd.to_numeric(work["DELTA_VALUE"], errors="coerce")
    work["iv"] = pd.to_numeric(work["IMPLC_VOLATLTY"], errors="coerce")
    rows = []
    for code in ETF_COLUMNS:
        sub = work[(work["ul"] == code) & (work["iv"] > 0.0) & (work["iv"] < 2.0)]
        if sub.empty:
            continue
        ym_dte = {}
        for ym in sorted(sub["ym"].unique()):
            if len(ym) == 4 and ym.isdigit():
                dte = (_fourth_wednesday(2000 + int(ym[:2]), int(ym[2:])) - trade_day).days
                if dte >= 7:
                    ym_dte[ym] = dte
        exp_ivs = []
        for ym, dte in sorted(ym_dte.items(), key=lambda item: item[1])[:2]:
            atm = sub[(sub["ym"] == ym) & sub["delta"].abs().between(0.35, 0.65)]
            if len(atm) >= 2:
                exp_ivs.append((dte, float(atm["iv"].median())))
        if not exp_ivs:
            continue
        if len(exp_ivs) == 2 and exp_ivs[0][0] < 30 < exp_ivs[1][0]:
            t1, iv1 = exp_ivs[0]
            t2, iv2 = exp_ivs[1]
            v1, v2 = (iv1 ** 2) * (t1 / 365.0), (iv2 ** 2) * (t2 / 365.0)
            weight = (30.0 - t1) / (t2 - t1)
            iv30 = float(np.sqrt(max((v1 * (1.0 - weight) + v2 * weight) * (365.0 / 30.0), 1e-6)))
        else:
            iv30 = exp_ivs[0][1]
        pct = round(iv30 * 100.0, 2)
        rows.append({
            "trading_date": trade_day,
            "underlying_code": code,
            "qvix_name": qvix_names[code],
            "open": pct,
            "high": pct,
            "low": pct,
            "close": pct,
            "iv_decimal": round(iv30, 6),
            "source": SSE_SOURCE_TAG,
        })
    return pd.DataFrame(rows, columns=cols)


def sse_iv_increment(original: pd.DataFrame, through: date, fetcher=None) -> pd.DataFrame:
    """当 1.optbbs.com 停更时，按交易日历补采上交所官方期权平值 30 日隐含波动率（单向增量，不覆写历史）。"""
    max_by_code = original.groupby("underlying_code").trading_date.max().to_dict()
    qvix_names = original.groupby("underlying_code").qvix_name.last().to_dict()
    earliest_missing = min(max_by_code[code] for code in ETF_COLUMNS) + timedelta(days=1)
    if earliest_missing > through:
        return pd.DataFrame(columns=original.columns)
    missing_days = trading_days_between("SSE", earliest_missing, through)
    if not missing_days:
        return pd.DataFrame(columns=original.columns)
    if fetcher is None:
        import akshare as ak
        fetcher = lambda d: ak.option_risk_indicator_sse(date=d.strftime("%Y%m%d"))
    pieces = []
    for trade_day in missing_days:
        needed = [code for code in ETF_COLUMNS if trade_day > max_by_code[code]]
        if not needed:
            continue
        try:
            raw_day = fetcher(trade_day)
        except KeyError:
            # 上交所当日风险指标晚间尚未发布时 akshare 返回空表并触发 KeyError，跳过该日由 refresh_qvix 透明标注 stale
            continue
        day_rows = sse_day_atm_iv(raw_day, trade_day, qvix_names)
        if not day_rows.empty:
            pieces.append(day_rows[day_rows["underlying_code"].isin(needed)])
    if not pieces:
        return pd.DataFrame(columns=original.columns)
    return pd.concat(pieces, ignore_index=True)[original.columns]


def refresh_qvix():
    through = latest_close()
    if through is None:
        raise ValueError("交易日历未覆盖当前日期")
    now = datetime.now(BJ)
    if through == now.date() and now.hour < 20:
        raise ValueError("当日 QVIX 等待晚间归档")
    original = pd.read_parquet(QVIX_PATH)
    max_by_code = original.groupby("underlying_code").trading_date.max().to_dict()
    need_fetch = any(max_by_code.get(code) is None or max_by_code[code] < through for code in ETF_COLUMNS)

    modified = None
    optbbs_error = None
    addition = pd.DataFrame(columns=original.columns)
    updated = original
    if need_fetch:
        try:
            raw, modified = fetch("optbbs", "qvix_daily", QVIX_URL)
            addition = qvix_increment(raw, original, through)
            if not addition.empty:
                updated = pd.concat([original, addition], ignore_index=True).sort_values(["underlying_code", "trading_date"])
        except Exception as exc:
            optbbs_error = f"{type(exc).__name__}: {exc}"

    sse_addition = sse_iv_increment(updated, through)
    if not sse_addition.empty:
        updated = pd.concat([updated, sse_addition], ignore_index=True).sort_values(["underlying_code", "trading_date"])
    if not addition.empty or not sse_addition.empty:
        write_parquet(updated, QVIX_PATH)

    curve, _ = build_pit_vol_vrp_curve(save=False)
    keys = ["underlying_code", "trading_date"]
    previous = pd.read_parquet(VRP_PARQUET)
    if curve.duplicated(keys).any() or not previous.set_index(keys).index.isin(curve.set_index(keys).index).all():
        raise ValueError("波动率曲线重复或日期倒退")
    if not curve.equals(previous):
        write_parquet(curve, VRP_PARQUET)
    actual = curve[curve.real_qvix_iv.notna()].groupby("underlying_code").trading_date.max().to_dict()
    stale = [code for code in ETF_COLUMNS if actual.get(code) != through]
    if stale and optbbs_error and sse_addition.empty:
        raise RuntimeError(f"1.optbbs.com 失败（{optbbs_error}）且上交所官方隐波未补齐 {through}（缺失：{','.join(stale)}）")
    return {"added": len(addition), "sse_added": len(sse_addition), "modified": modified, "expected": through,
            "actual": actual, "stale": stale, "optbbs_error": optbbs_error,
            "duplicate_keys": int(updated.duplicated(keys).sum())}


def cboe_history(raw, symbol):
    frame = pd.read_csv(BytesIO(raw))
    dates = pd.to_datetime(frame["DATE"], format="%m/%d/%Y")
    values = frame["CLOSE" if symbol == "VIX3M" else symbol].to_numpy(dtype=float)
    if (dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError(f"{symbol} 日期或收盘值异常")
    return pd.Series(values, index=dates, name=symbol)


def monthly_rotation_input(pairs, through):
    if through is None:
        return {"available": False, "reason": "等待境内交易日历"}
    days = trading_days_between("SSE", through - timedelta(days=130), through)
    first = [index for index in range(2, len(days)) if days[index].month != days[index-1].month][-3:]
    if len(first) < 3:
        return {"available": False, "reason": "未覆盖三个境内月首交易日"}
    decision = days[first[-1]]
    cutoff = datetime(decision.year, decision.month, decision.day, 15, tzinfo=BJ)
    visible = pairs.loc[pairs.first_seen <= cutoff, ["VIX3M", "GVZ"]].sort_index()
    observations = []
    for index in first:
        observed = days[index-2]
        window = visible.loc[visible.index < pd.Timestamp(observed)].tail(252)
        if len(window) < 252 or (observed - window.index[-1].date()).days > 7:
            return {"available": False, "decision": decision, "reason": "决策前归档的有效共同交易日不足，未补造信号"}
        ranks = window.rank(pct=True).iloc[-1]
        observations.append({"month": days[index], "cut": observed, "us_day": window.index[-1].date(),
                             "pair": float(ranks.VIX3M - ranks.GVZ), "gold": float(.5 - ranks.GVZ)})
    return {"available": True, "decision": decision, "observations": observations,
            "pair_mean": sum(item["pair"] for item in observations) / 3,
            "gold_mean": sum(item["gold"] for item in observations) / 3}


def fred_history(raw, symbol, fred_id):
    frame = pd.read_csv(BytesIO(raw), dtype=str)
    date_col = "observation_date" if "observation_date" in frame.columns else "DATE"
    if date_col not in frame.columns or fred_id not in frame.columns:
        raise ValueError(f"FRED {fred_id} 缺少日期或数值列")
    clean = frame[[date_col, fred_id]].copy()
    clean[fred_id] = pd.to_numeric(clean[fred_id], errors="coerce")
    clean = clean.dropna(subset=[fred_id])
    dates = pd.to_datetime(clean[date_col], format="%Y-%m-%d", errors="coerce")
    values = clean[fred_id].to_numpy(dtype=float)
    if (len(values) == 0 or dates.isna().any() or not dates.is_monotonic_increasing
            or not dates.is_unique or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError(f"FRED {fred_id} 日期或收盘值异常")
    return pd.Series(values, index=dates, name=symbol)


def yahoo_history(raw, symbol, now_utc=None):
    payload = json.loads(raw)
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"Yahoo {symbol} 缺少 chart.result")
    res = results[0]
    timestamps = res.get("timestamp") or []
    quotes = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    if len(timestamps) != len(closes) or not timestamps:
        raise ValueError(f"Yahoo {symbol} 时间戳与收盘价长度不符")
    regular = ((res.get("meta") or {}).get("currentTradingPeriod") or {}).get("regular") or {}
    reg_start, reg_end = regular.get("start"), regular.get("end")
    now_ts = (now_utc or datetime.now(timezone.utc)).timestamp()
    rows = []
    for ts, close in zip(timestamps, closes):
        if close is None or not np.isfinite(close) or close <= 0:
            continue
        if reg_start and reg_end and reg_start <= ts < reg_end and now_ts < reg_end:
            continue
        day = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert("America/New_York").normalize().tz_localize(None)
        rows.append((day, round(float(close), 2)))
    if not rows:
        raise ValueError(f"Yahoo {symbol} 无有效已收盘记录")
    series = pd.Series([v for _, v in rows], index=pd.DatetimeIndex([d for d, _ in rows]), name=symbol)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if series.empty or not series.index.is_monotonic_increasing or not series.index.is_unique:
        raise ValueError(f"Yahoo {symbol} 日期序列异常")
    return series


def _fetch_cboe_series(symbol):
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
    last_error = None
    for attempt in range(1, CBOE_RETRIES + 1):
        try:
            raw, _modified = fetch("cboe", symbol, url)
            return cboe_history(raw, symbol), "cboe"
        except Exception as error:
            last_error = error
            if attempt < CBOE_RETRIES and CBOE_RETRY_DELAY > 0:
                time.sleep(CBOE_RETRY_DELAY * attempt)
    fred_id = FRED_SERIES[symbol]
    fred_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}"
    try:
        raw, _modified = fetch("fred", fred_id, fred_url)
        return fred_history(raw, symbol, fred_id), "fred_fallback"
    except Exception as fred_error:
        yahoo_sym = YAHOO_SERIES[symbol]
        yahoo_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}?range=2y&interval=1d"
        try:
            raw, _modified = fetch("yahoo", symbol, yahoo_url)
            return yahoo_history(raw, symbol), "yahoo_fallback"
        except Exception as yahoo_error:
            raise RuntimeError(
                f"{symbol} 主源 Cboe 连续 {CBOE_RETRIES} 次失败（{last_error}），"
                f"第二源 FRED({fred_id}) 失败（{fred_error}），第三源 Yahoo({symbol}) 也失败（{yahoo_error}）"
            ) from yahoo_error


def refresh_cboe():
    series = []
    sources = {}
    for symbol in ("VIX3M", "GVZ"):
        item, used_source = _fetch_cboe_series(symbol)
        series.append(item)
        sources[symbol] = used_source
    received = datetime.now(BJ)
    pair = pd.concat(series, axis=1, join="inner").rename_axis("date")
    pair = pair.loc[pair.index < pd.Timestamp(received.date())]
    if len(pair) < 252:
        raise ValueError("美股和黄金隐波共同交易日不足 252 天")
    pair["first_seen"] = received
    revisions = 0
    merged = pair
    additions = pair
    if CBOE_PAIRS.is_file():
        old = pd.read_parquet(CBOE_PAIRS).set_index("date")
        if not old.index.is_unique:
            raise ValueError("原隐波档案含重复交易日")
        overlap = pair.index.intersection(old.index)
        fields = ["VIX3M", "GVZ"]
        revisions = int(pair.loc[overlap, fields].ne(old.loc[overlap, fields]).any(axis=1).sum())
        additions = pair.loc[~pair.index.isin(old.index)]
        merged = pd.concat([old, additions]).sort_index()
    if len(additions):
        write_parquet(merged.reset_index(), CBOE_PAIRS)
    last = pair.index[-1].date()
    us_fresh = classify_us_quote_freshness(last, holiday_grace_days=5)
    return {"last_common": last, "received": received, "added": len(additions), "revisions": revisions,
            "sources": sources, "monthly_input": monthly_rotation_input(merged, latest_close()),
            "us_session": us_fresh,
            "stale": bool(us_fresh["stale"]) or last < merged.index[-1].date()}


def main():
    started = datetime.now(BJ)
    result = {"started": started}
    failed = []
    for key, action in (("sfc", refresh_sfc), ("qvix", refresh_qvix), ("cboe", refresh_cboe)):
        try:
            result[key] = action()
        except Exception as error:
            result[key] = {"error": f"{type(error).__name__}: {error}"}
            failed.append(error)
    # Polymarket 全球宏观事件隐含概率雷达（辅助观察雷达，网络异常记录但不阻断主雷达）
    try:
        pm_res = refresh_polymarket_macro(verify_clob=True)
        result["polymarket"] = {
            "available": pm_res.get("available"),
            "as_of": pm_res.get("as_of"),
            "rows_archived_today": pm_res.get("rows_archived_today"),
            "total_archive_days": pm_res.get("total_archive_days"),
            "regime_label": pm_res.get("regime_label"),
            "expected_annual_cuts": pm_res.get("expected_annual_cuts"),
            "recession_prob_pct": pm_res.get("recession_prob_pct"),
            "stale": False,
        }
    except Exception as error:
        result["polymarket"] = {"available": False, "stale": True, "error": f"{type(error).__name__}: {error}"}
    result["status"] = "failed" if failed else "stale" if result["qvix"]["stale"] or result["cboe"]["stale"] else "ok"
    log = DATA_ROOT / "runlog" / f"risk_radars_{started:%Y%m%d_%H%M%S_%f}.json"
    output = json.dumps(result, default=str, ensure_ascii=False, indent=2)
    log.write_text(output, encoding="utf8")
    from invest.modules.jobs import auto_heal

    if failed:
        fail_items = [
            {"step": k, "name": f"风险雷达:{k}", "error": result[k].get("error", ""), "retries": 2}
            for k in ("sfc", "qvix", "cboe")
            if isinstance(result.get(k), dict) and result[k].get("error")
        ]
        auto_heal.record_failure("risk_radars", started.date(), fail_items, log)
    else:
        auto_heal.resolve_source("risk_radars", started.date())
    print(output)
    if failed:
        raise failed[0]


if __name__ == "__main__":
    main()
