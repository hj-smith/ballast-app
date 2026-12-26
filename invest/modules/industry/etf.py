"""ETF、指数与可转债（IND-1）：估值温度、持仓穿透重叠、份额申赎、折溢价、跟踪误差、双低监控。

口径说明：
- 价格位置 = 最新收盘在过去 1/3 年收盘序列里的分位；波动率 = 日收益标准差 × √252。
- 估值温度只对 `index_daily` 里有 pe_ttm 的宽基（沪深300/中证500/中证1000）出；创业板指没有 pe 就记缺口。
- 跟踪误差按行业口径实算：TE = std(r_etf − r_idx) × √252；区间跟踪偏离度 = ETF 累计收益 − 指数累计收益。
  ETF 用前复权价（含分红再投），指数是价格指数，两者分红处理不同，页面注明。
- ETF 份额没有历史源：不猜、不按规模反推；`etf_share_flow` 只收用户导入/录入的记录，页面标明覆盖缺口。
- 单位净值按需从天天基金接口取（抓取失败把原文错误显示出来），抓到就落 `etf_nav`，同时保留来源。
"""
from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from invest.modules.data.etf_premium import closing_premium, etf_quote, last_closed_session
from invest.modules.industry import analytics, store

BJ = timezone(timedelta(hours=8))
INDEX_NAMES = {
    "000300": "沪深300",
    "000016": "上证50",
    "000905": "中证500",
    "000852": "中证1000",
    "399006": "创业板指",
}
INDEX_OF_ETF = {
    "510300": "000300",
    "159919": "000300",
    "510050": "000016",
    "510500": "000905",
    "159915": "399006",
    "512890": None,
    "588000": None,
}
ETF_UNIVERSE = ["510300", "510500", "512890", "510050", "159915", "588000", "159919"]
NAV_URL = "https://api.fund.eastmoney.com/f10/lsjz"
HOLDING_URL = "https://fundmobapi.eastmoney.com/FundMNewApi/FundMNInverstPosition"
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://fundf10.eastmoney.com/"}


def _constituent_pe_snapshot(end: date) -> dict[str, dict]:
    """用本地最新日线 + 财报 EPS 为缺少官方 pe_ttm 序列的宽基/主题 ETF 计算成分股调和市盈率。"""
    def build():
        import sqlite3
        from contextlib import closing
        import duckdb
        from invest.platform.runtime.paths import BUSINESS_DB, STD_ROOT

        out: dict[str, dict] = {}
        bars_file = STD_ROOT / "daily_bars" / f"year={end.year}" / "part-000.parquet"
        if not bars_file.exists():
            bars_files = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
            bars_file = bars_files[-1] if bars_files else None
        fin_files = [str(p) for p in sorted((STD_ROOT / "financials").glob("year=*/*.parquet"))[-3:]]
        sec_file = STD_ROOT / "securities" / "securities.parquet"
        if not bars_file or not fin_files or not sec_file.exists():
            return out
        try:
            with closing(duckdb.connect(config={"threads": 4})) as db:
                lb = db.execute(
                    "SELECT security_id, arg_max(close, trading_date) AS close, arg_max(amount, trading_date) AS amt "
                    "FROM read_parquet(?) GROUP BY security_id",
                    [str(bars_file)],
                ).df()
                eps_df = db.execute(
                    "SELECT security_id, report_date, arg_max(value, version_seen_at) AS eps "
                    "FROM read_parquet(?, hive_partitioning=false) "
                    "WHERE std_item = 'eps_basic' AND value IS NOT NULL "
                    "GROUP BY security_id, report_date",
                    [fin_files],
                ).df()
        except Exception:
            return out
        sec = pd.read_parquet(sec_file)
        sec_stocks = sec[sec["instrument_type"] == "STOCK"][["security_id", "code"]].drop_duplicates("code")
        eps_df["m"] = pd.to_datetime(eps_df["report_date"]).dt.month
        latest_eps: dict[str, float] = {}
        for sid, grp in eps_df.sort_values("report_date").groupby("security_id"):
            ann = grp[grp["m"] == 12]
            if not ann.empty:
                latest_eps[sid] = float(ann.iloc[-1]["eps"])
            else:
                r = grp.iloc[-1]
                latest_eps[sid] = float(r["eps"]) * (12.0 / max(1, int(r["m"])))
        lb = lb.merge(sec_stocks, on="security_id")
        lb["eps"] = lb["security_id"].map(latest_eps)
        lb["pe"] = np.where((lb["eps"] > 0) & (lb["close"] > 0), lb["close"] / lb["eps"], np.nan)

        # 1) 512890 红利低波ETF：前十大重仓加权调和 PE
        if BUSINESS_DB.exists():
            try:
                with closing(sqlite3.connect(f"{BUSINESS_DB.as_uri()}?mode=ro", uri=True)) as conn:
                    h_rows = conn.execute(
                        "SELECT holding_code, weight FROM etf_holding_snapshot "
                        "WHERE code='512890' AND as_of=(SELECT max(as_of) FROM etf_holding_snapshot WHERE code='512890')"
                    ).fetchall()
                if h_rows:
                    hdf = pd.DataFrame(h_rows, columns=["code", "weight"]).merge(lb, on="code")
                    pos = hdf[hdf["pe"].between(1, 300)]
                    if not pos.empty and (pos["weight"] / pos["pe"]).sum() > 0:
                        pe_val = float(pos["weight"].sum() / (pos["weight"] / pos["pe"]).sum())
                        out["512890"] = {"pe": round(pe_val, 2), "label": "中证红利低波（前十大重仓加权）"}
            except Exception:
                pass

        # 2) 399006 创业板指：创业板成交额前 50 龙头调和 PE
        cn = lb[lb["code"].str.startswith("300")].nlargest(50, "amt")
        cn_pos = cn[cn["pe"].between(1, 500)]
        if len(cn_pos) >= 15:
            out["399006"] = {"pe": round(float(len(cn_pos) / (1.0 / cn_pos["pe"]).sum()), 2), "label": "创业板前50龙头估算"}

        # 3) 588000 科创50ETF：科创板成交额前 50 龙头调和 PE
        st = lb[lb["code"].str.startswith("688")].nlargest(50, "amt")
        st_pos = st[st["pe"].between(1, 500)]
        if len(st_pos) >= 15:
            out["588000"] = {"pe": round(float(len(st_pos) / (1.0 / st_pos["pe"]).sum()), 2), "label": "科创50龙头估算"}
        return out

    return _cached(f"etf_const_pe_{end}", 3600, build, versioned=False)


def _cached(key: str, seconds: float, fn, versioned: bool = True):
    return analytics._cached(key, seconds, fn, versioned)


# ---------------------------------------------------------------- 05-01 宽基与 ETF 估值温度
def valuation_temperature() -> dict:
    def build():
        from invest.app import kit
        end = datetime.now(BJ).date()
        const_pe = _constituent_pe_snapshot(end)
        indices = []
        for code, name in INDEX_NAMES.items():
            frame = analytics._read_index([code], date(end.year - 3, 1, 1), end)
            if frame.empty:
                indices.append({"code": code, "name": name, "gaps": ["本机没有日线"]})
                continue
            frame = frame.sort_values("trading_date")
            close = frame["close"].to_numpy(dtype=float)
            last = float(close[-1])
            def window(days):
                return frame[frame["trading_date"] >= end - timedelta(days=days)]
            def pos(days):
                part = window(days)["close"].dropna()
                return float((part <= last).mean()) if len(part) > 20 else None
            def vol(days):
                part = window(days)["close"].pct_change().dropna()
                return float(part.std() * np.sqrt(252)) if len(part) > 20 else None
            pe = frame["pe_ttm"].dropna()
            pe_part = window(3 * 365)["pe_ttm"].dropna()
            pe_pct = (float((pe_part <= float(pe.iloc[-1])).mean()) if len(pe_part) > 20 and len(pe) else None)
            pos3 = pos(3 * 365)
            est_info = const_pe.get(code)
            pe_val = float(pe.iloc[-1]) if len(pe) else (est_info["pe"] if est_info else None)
            temp_val = (round(pe_pct * 100, 1) if pe_pct is not None
                        else (round(pos3 * 100, 1) if pos3 is not None else None))
            gap_list = []
            if not len(pe):
                gap_list.append(
                    f"PE 按{est_info['label']}测算；温度按近 3 年价格分位替代" if est_info
                    else "该指数暂无官方 pe_ttm，温度按近 3 年价格分位替代"
                )
            indices.append({"code": code, "name": name, "date": str(frame["trading_date"].iloc[-1]),
                            "close": last, "pos_1y": pos(365), "pos_3y": pos3,
                            "vol_1y": vol(365), "vol_3y": vol(3 * 365),
                            "pe": pe_val,
                            "pe_pct_3y": pe_pct,
                            "temperature": temp_val,
                            "gaps": gap_list})
        etfs = []
        for code in ETF_UNIVERSE:
            sec = kit.find_security(code)
            if sec is None:
                continue
            bars = kit.daily_bars(sec["security_id"], date(end.year - 3, 1, 1), end, adjust="qfq")
            if bars.empty or len(bars) < 30:
                continue
            close = bars["close"].to_numpy(dtype=float)
            last = float(close[-1])
            def window(days):
                return bars[bars["trading_date"] >= end - timedelta(days=days)]
            def pos(days):
                part = window(days)["close"]
                return float((part <= last).mean()) if len(part) > 20 else None
            def vol(days):
                part = window(days)["close"].pct_change().dropna()
                return float(part.std() * np.sqrt(252)) if len(part) > 20 else None
            pos3 = pos(3 * 365)
            index_code = INDEX_OF_ETF.get(code)
            index_row = next((item for item in indices if item["code"] == index_code), None) if index_code else None
            est_info = const_pe.get(code) or (const_pe.get(index_code) if index_code else None)
            pe_val = (index_row.get("pe") if index_row and index_row.get("pe") is not None
                      else (est_info["pe"] if est_info else None))
            temp_val = (index_row.get("temperature") if index_row and index_row.get("temperature") is not None
                        else (round(pos3 * 100, 1) if pos3 is not None else None))
            idx_name = (INDEX_NAMES.get(index_code) if index_code
                        else (est_info["label"] if est_info else None))
            etf_gaps = []
            if index_row is not None and index_row.get("pe_pct_3y") is not None:
                etf_gaps = []
            elif est_info:
                etf_gaps = [f"PE 按{est_info['label']}测算；温度按近 3 年价格分位"]
            else:
                etf_gaps = ["无官方指数 PE，温度按近 3 年价格分位"]
            etfs.append({"code": code, "name": sec["name"], "date": str(bars["trading_date"].iloc[-1]),
                         "close": last, "pos_1y": pos(365), "pos_3y": pos3,
                         "vol_1y": vol(365), "vol_3y": vol(3 * 365),
                         "index_code": index_code,
                         "index_name": idx_name,
                         "temperature": temp_val,
                         "pe": pe_val,
                         "gaps": etf_gaps})
        # 趋势图：沪深300 近 3 年收盘 + PE（月度抽样）
        trend = []
        base = analytics._read_index(["000300"], date(end.year - 3, 1, 1), end)
        if not base.empty:
            base = base.sort_values("trading_date").copy()
            base["_m"] = pd.to_datetime(base["trading_date"]).dt.to_period("M")
            for month, part in base.groupby("_m"):
                row = part.iloc[-1]
                trend.append({"date": str(month), "close": float(row["close"]),
                              "pe": None if pd.isna(row["pe_ttm"]) else float(row["pe_ttm"])})
        return {"indices": indices, "etfs": etfs, "trend": trend,
                "gaps": ["pb 没有本地数据，估值温度只用 pe_ttm（调研 D 数据源表里也没有免费 pb 序列）"]}
    return _cached("etf_valuation", 600, build, versioned=False)


# ---------------------------------------------------------------- 05-02 持仓穿透与重叠度
def holdings_overlap(codes: list[str]) -> dict:
    from invest.app import kit
    codes = [code for code in codes if code]
    if len(codes) < 2:
        return {"codes": [], "matrix": [], "penetrated": [], "gaps": ["至少勾选 2 只 ETF"]}
    snapshots = store.holdings(codes)
    latest: dict[str, str] = {}
    for row in snapshots:
        if row["code"] not in latest or row["as_of"] > latest[row["code"]]:
            latest[row["code"]] = row["as_of"]
    names = {}
    weights: dict[str, dict[str, float]] = {}
    detail = []
    for code in codes:
        sec = kit.find_security(code)
        rows = [row for row in snapshots if row["code"] == code and row["as_of"] == latest.get(code)]
        if not rows:
            detail.append({"code": code, "name": sec["name"] if sec else code, "as_of": None,
                           "coverage": None, "count": 0, "gaps": ["没有持仓快照，请导入前十大重仓"]})
            continue
        weights[code] = {row["holding_code"]: float(row["weight"]) / 100 for row in rows}
        for row in rows:
            names.setdefault(row["holding_code"], row["holding_name"])
        detail.append({"code": code, "name": sec["name"] if sec else code, "as_of": latest[code],
                       "coverage": float(sum(weights[code].values())), "count": len(rows), "gaps": []})
    active = [code for code in codes if code in weights]
    matrix = []
    for left in active:
        row = []
        for right in active:
            common = set(weights[left]) & set(weights[right])
            overlap = sum(min(weights[left][c], weights[right][c]) for c in common)
            union = set(weights[left]) | set(weights[right])
            row.append({"overlap": overlap, "common": len(common),
                        "jaccard": len(common) / len(union) if union else None})
        matrix.append(row)
    penetrated = []
    if active:
        all_codes = sorted({code for weights_by_etf in weights.values() for code in weights_by_etf},
                           key=lambda c: -sum(weights[w].get(c, 0) for w in active))
        for stock in all_codes:
            total = sum(weights[w].get(stock, 0) for w in active)
            holders = [w for w in active if stock in weights[w]]
            penetrated.append({"code": stock, "name": names.get(stock, ""),
                               "weight": total / len(active), "total": total,
                               "holders": holders})
    return {"codes": detail, "matrix": matrix, "active": active, "penetrated": penetrated,
            "gaps": [] if len(active) >= 2 else ["可比的持仓快照少于 2 只"]}


def fetch_holdings(code: str) -> dict:
    """按需抓取 ETF 前十大重仓（天天基金移动接口，报告期由页面/接口口径标注）。"""
    url = f"{HOLDING_URL}?FCODE={code}&deviceid=1&plat=Iphone&product=EFund&version=6.3.8"
    payload, error = _http_json(url, headers=UA)
    if payload is None:
        return {"code": code, "ok": False, "error": error}
    rows = (payload.get("Datas") or {}).get("fundStocks") or []
    output = []
    for row in rows:
        weight = row.get("JZBL")
        if weight in (None, "", "--"):
            continue
        output.append({"holding_code": row.get("GPDM", ""), "holding_name": row.get("GPJC", ""),
                       "weight": float(weight)})
    if not output:
        return {"code": code, "ok": False, "error": "接口返回里没有 fundStocks 权重"}
    as_of = datetime.now(BJ).strftime("%Y-%m-%d")
    store.save_holdings(code, as_of, output, "天天基金 FundMNInverstPosition（报告期未由接口返回，"
                                            f"按抓取日 {as_of} 记录）")
    return {"code": code, "ok": True, "as_of": as_of, "rows": len(output)}


def _http_json(url: str, headers: dict | None = None):
    """先 requests，SSL 被掐断（天天基金 fundf10 域名的老毛病）再用 curl.exe 取一次原文。"""
    import requests
    try:
        response = requests.get(url, headers=headers or {}, timeout=20)
        response.raise_for_status()
        return response.json(), None
    except Exception as first:
        try:
            result = subprocess.run(["curl.exe", "--silent", "--show-error", "--max-time", "25",
                                     *sum((["-H", f"{k}: {v}"] for k, v in (headers or {}).items()), []),
                                     url], capture_output=True, check=True)
            return json.loads(result.stdout.decode("utf-8", "replace")), None
        except Exception as second:
            return None, f"requests: {type(first).__name__}: {first}；curl: {type(second).__name__}: {second}"


# ---------------------------------------------------------------- 05-03 份额变动与活跃度
def share_flow_view() -> dict:
    from invest.app import kit
    rows = store.share_flows()
    by_code: dict[str, list[dict]] = {}
    for row in rows:
        by_code.setdefault(row["code"], []).append(row)
    table = []
    for code, items in by_code.items():
        items.sort(key=lambda r: r["as_of"])
        last, prev = items[-1], (items[-2] if len(items) > 1 else None)
        delta = None
        if last["shares"] is not None and prev and prev["shares"] is not None:
            delta = last["shares"] - prev["shares"]
        estimate = last["net_amount"]
        if estimate is None and delta is not None:
            nav = last["nav"]
            if nav is None:
                navs = [row for row in store.navs([code]) if row["as_of"] <= last["as_of"]]
                nav = navs[0]["unit_nav"] if navs else None
            estimate = None if nav is None else delta * nav
        sec = kit.find_security(code)
        table.append({"code": code, "name": sec["name"] if sec else code, "as_of": last["as_of"],
                      "shares": last["shares"], "prev_shares": prev["shares"] if prev else None,
                      "delta": delta, "estimate": estimate, "source": last["source"],
                      "records": len(items)})
    table.sort(key=lambda r: (r["estimate"] is None, -(r["estimate"] or 0)))
    return {"rows": table, "codes": len(table),
            "gaps": ["ETF 每日份额没有本地历史源：份额与净申赎只来自录入/CSV 导入，"
                     "未录入的标缺口，不按规模反推"]}


def activity_ranking(limit: int = 20) -> dict:
    from invest.app import kit
    def build():
        frame = analytics.market_frame()
        if frame.empty:
            return {"date": None, "rows": [], "gaps": ["本机没有日线"]}
        latest = frame["trading_date"].max()
        etfs = frame[(frame["trading_date"] == latest) & (frame["instrument_type"] == "ETF")]
        if etfs.empty:
            return {"date": str(latest), "rows": [], "gaps": ["最新交易日没有 ETF 日线"]}
        recent = frame[(frame["instrument_type"] == "ETF") & (frame["trading_date"] >=
                                                              sorted(frame["trading_date"].unique())[-5])]
        avg = recent.groupby("security_id")["amount"].mean()
        etfs = etfs.copy()
        etfs["avg5"] = etfs["security_id"].map(avg)
        etfs = etfs.nlargest(limit, "amount")
        rows = [{"code": row.code, "name": row.name, "amount": float(row.amount) / 1e8,
                 "avg5": float(row.avg5) / 1e8 if pd.notna(row.avg5) else None,
                 "chg": None if pd.isna(row.chg) else float(row.chg)} for row in etfs.itertuples()]
        return {"date": str(latest), "rows": rows,
                "gaps": ["换手率没有本地份额数据，按成交额和近 5 日均额排活跃度"]}
    return _cached("etf_activity", 600, build, versioned=False)


# ---------------------------------------------------------------- 05-04 折溢价与 IOPV
def premium_monitor(limit_codes: list[str] | None = None) -> dict:
    from invest.app import kit
    codes = limit_codes or [row["code"] for row in store.navs()]
    session = last_closed_session()
    end = kit.today()

    def build():
        latest: dict[str, dict] = {}
        latest_iopv: dict[str, dict] = {}
        for row in store.navs(codes):
            c = row["code"]
            if row.get("unit_nav") and row["unit_nav"] > 0:
                if c not in latest or row["as_of"] > latest[c]["as_of"]:
                    latest[c] = row
            if row.get("iopv") and row["iopv"] > 0:
                if c not in latest_iopv or row["as_of"] > latest_iopv[c]["as_of"]:
                    latest_iopv[c] = row
        all_codes = sorted(set(latest) | set(latest_iopv))
        rows, gaps = [], []
        for code in all_codes:
            nav_row = latest.get(code) or {}
            iopv_row = latest_iopv.get(code) or {}
            sec = kit.find_security(code)
            nav_date = str(nav_row["as_of"])[:10] if nav_row.get("as_of") else ""
            iopv_date = str(iopv_row["as_of"])[:10] if iopv_row.get("as_of") else ""
            bars = kit.daily_bars(sec["security_id"], end - timedelta(days=45), end, adjust="none") \
                if sec else pd.DataFrame()
            if not bars.empty:
                bars = bars[bars["close"].gt(0) & bars["volume"].gt(0)].sort_values("trading_date")
            if bars.empty:
                gaps.append(f"{code} 近期缺少有效成交收盘价")
                continue
            bar = bars.iloc[-1]
            nav = nav_row.get("unit_nav")
            iopv = iopv_row.get("iopv")
            close_date = str(bar["trading_date"])[:10]
            price = float(bar["close"])
            iopv_premium = closing_premium(price, close_date, iopv, iopv_date, session)
            quote = etf_quote({**(sec or {}), "code": code, "price_date": close_date, "close": price,
                               "nav_date": nav_date, "unit_nav": nav,
                               "iopv": iopv, "iopv_date": iopv_date,
                               "close_by_date": dict(zip(bars["trading_date"].astype(str).str[:10], bars["close"]))}, session)
            rows.append({"code": code, "name": sec["name"] if sec else code,
                         "nav_date": nav_date, "nav": nav, "iopv": iopv, "iopv_date": iopv_date,
                         "is_cross_border": quote["is_cross_border"],
                         "iopv_premium": iopv_premium,
                         "premium_basis": quote["premium_basis"],
                         "close_date": close_date, "close": price, "historical_close": quote["historical_close"],
                         "historical_premium": quote["historical_premium"], "historical_warning": quote["historical_warning"],
                         "premium": quote["premium"], "stale": not quote["premium_date_matched"],
                         "warning": quote["premium_warning"],
                         "source": (iopv_row.get("source") if quote["premium_basis"] == "same_date_iopv" else nav_row.get("source"))})
        rows.sort(key=lambda r: (r["premium"] is None, -(r["premium"] or 0)))
        return {"rows": rows, "gaps": gaps, "session": session,
                "missing": [code for code in codes if code not in all_codes],
                "rules": "优先比较最近已收盘交易日的收盘价与同日单位净值；美股等跨境 QDII 官宣净值 T+2 公布，当日自动改用交易所官方收盘 IOPV 计算折溢价（历史官宣净值留作对照）。跨境折溢价绝对值达到 2%、其他 ETF 达到 1% 时提示。"}
    return _cached(f"premium:{session}:{','.join(sorted(codes))}", 300, build)


_LSJZ_DOWN = False  # lsjz 所在域名本进程内超时过一次，后面的基金直接走 pingzhongdata


def _etf_prefix(code: str) -> str:
    return "sh" if str(code).startswith(("5", "6")) else "sz"


def fetch_iopv(codes: list[str]) -> dict:
    """批量抓取交易所官方实时/收盘 IOPV（主源腾讯 qt.gtimg.cn f78，备源东财 push2 f441），落库 etf_nav.iopv。

    不覆盖已有官宣单位净值 `unit_nav`；美股等 QDII 官宣净值 T+2 发布前，凭同日 IOPV 即可实时算准折溢价。
    """
    import requests

    clean_codes = sorted({str(c).strip() for c in codes if c and str(c).strip().isdigit()})
    if not clean_codes:
        return {"saved": 0, "dates": {}, "errors": []}

    store.init_schema()
    found: dict[str, tuple[str, float, str]] = {}
    errors: list[str] = []

    # 1. 主源：腾讯行情批量接口（50 只/批，parts[30][:8]=交易日 YYYYMMDD，parts[78]=交易所官方 IOPV）
    for i in range(0, len(clean_codes), 40):
        batch = clean_codes[i:i + 40]
        q = ",".join(f"{_etf_prefix(c)}{c}" for c in batch)
        try:
            resp = requests.get(f"https://qt.gtimg.cn/q={q}", headers=UA, timeout=10)
            resp.encoding = "gbk"
            for line in resp.text.splitlines():
                if '="' not in line:
                    continue
                lhs, rhs = line.split('="', 1)
                parts = rhs.rstrip('";').split("~")
                if len(parts) <= 78:
                    continue
                code = str(parts[2]).strip()
                raw_dt = str(parts[30]).strip()[:8]
                raw_iopv = str(parts[78]).strip()
                if len(raw_dt) == 8 and raw_dt.isdigit() and raw_iopv:
                    try:
                        val = float(raw_iopv)
                    except ValueError:
                        continue
                    if val > 0:
                        as_of = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
                        found[code] = (as_of, val, "交易所IOPV（腾讯行情）")
        except requests.RequestException as exc:
            errors.append(f"腾讯IOPV批量抓取失败: {exc}")

    # 2. 备源：东方财富 push2（仅补查腾讯未返回有效 IOPV 的代码，f441=IOPV，f297=交易日）
    missing = [c for c in clean_codes if c not in found]
    if missing:
        secids = ",".join(f"{'1' if c.startswith(('5', '6')) else '0'}.{c}" for c in missing)
        try:
            url = (
                "https://push2.eastmoney.com/api/qt/ulist.np/get"
                f"?fltt=2&secids={secids}&fields=f12,f441,f297"
            )
            data = requests.get(url, headers={**UA, "Referer": "https://quote.eastmoney.com/"}, timeout=10).json()
            for item in ((data.get("data") or {}).get("diff") or []):
                code = str(item.get("f12") or "").strip()
                raw_dt = str(item.get("f297") or "").strip()
                val = item.get("f441")
                if code and len(raw_dt) == 8 and raw_dt.isdigit() and isinstance(val, (int, float)) and val > 0:
                    as_of = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
                    found[code] = (as_of, float(val), "交易所IOPV（东方财富）")
        except Exception as exc:
            errors.append(f"东财IOPV补采失败: {exc}")

    saved = 0
    for code, (as_of, iopv_val, src) in found.items():
        store.save_nav(code, as_of, None, src, iopv=iopv_val)
        saved += 1
    if saved:
        analytics.bump()
    return {
        "saved": saved,
        "total": len(clean_codes),
        "latest_date": max((v[0] for v in found.values()), default=""),
        "missing": [c for c in clean_codes if c not in found],
        "errors": errors,
    }


def fetch_nav(codes: list[str], pages: int = 6) -> list[dict]:
    """按需抓取单位净值（每页 20 条，默认取 6 页≈120 个交易日），抓到落 etf_nav；失败原文回传。"""
    global _LSJZ_DOWN
    output = []
    for code in codes:
        saved = 0
        error = "lsjz 本轮已连不上，直接走备用源" if _LSJZ_DOWN else None
        for page in range(1, 1 if _LSJZ_DOWN else pages + 1):
            payload, error = _http_json(
                f"{NAV_URL}?fundCode={code}&pageIndex={page}&pageSize=20", headers=UA)
            if payload is None:
                _LSJZ_DOWN = "timed out" in error or "Timeout" in error
                break
            items = ((payload.get("Data") or {}).get("LSJZList")) or []
            for item in items:
                nav = item.get("DWJZ")
                day = item.get("FSRQ")
                if not nav or not day:
                    continue
                chg = item.get("JZZZL")
                store.save_nav(code, day, float(nav),
                               "天天基金 api.fund.eastmoney.com/f10/lsjz（按需抓取）",
                               nav_chg=float(chg) / 100 if chg not in (None, "", "--") else None)
                saved += 1
            if len(items) < 20:
                break
        if not saved:
            saved, pz_error = _fetch_nav_pingzhong(code, pages * 20)
            if pz_error:
                error = f"{error}；pingzhongdata: {pz_error}"
        output.append({"code": code, "ok": saved > 0, "saved": saved,
                       "error": None if saved else (error or "接口没有返回 DWJZ/FSRQ")})
    return output


PINGZHONG_URL = "https://fund.eastmoney.com/pingzhongdata/{code}.js"


def _fetch_nav_pingzhong(code: str, keep: int) -> tuple[int, str | None]:
    """lsjz 所在的 api.fund.eastmoney.com 整域连不上时，改从同站 pingzhongdata 取单位净值走势（取最近 keep 天）。"""
    import re
    import requests
    try:
        text = requests.get(PINGZHONG_URL.format(code=code), headers=UA, timeout=20).text
        match = re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", text, re.S)
        points = json.loads(match.group(1)) if match else []
    except Exception as exc:
        return 0, f"{type(exc).__name__}: {exc}"
    beijing = timezone(timedelta(hours=8))
    saved = 0
    for point in points[-keep:]:
        if point.get("y") in (None, ""):
            continue
        day = datetime.fromtimestamp(point["x"] / 1000, beijing).date().isoformat()
        chg = point.get("equityReturn")
        store.save_nav(code, day, float(point["y"]), "天天基金 fund.eastmoney.com/pingzhongdata（备用源）",
                       nav_chg=float(chg) / 100 if chg not in (None, "", "--") else None)
        saved += 1
    return saved, None if saved else "没有 Data_netWorthTrend"


# ---------------------------------------------------------------- 05-05 跟踪误差与费率
def tracking_error(pairs: list[tuple[str, str]] | None = None, days: int = 250) -> dict:
    if pairs is None:
        pairs = [(row["code"], row["index_code"]) for row in store.fees() if row["index_code"]]
    key = f"tracking:{days}:" + ",".join(f"{code}-{index}" for code, index in pairs)
    return _cached(key, 300, lambda: _tracking_error(pairs, days))


def _tracking_error(pairs: list[tuple[str, str]] | None = None, days: int = 250) -> dict:
    from invest.app import kit
    fees = {row["code"]: row for row in store.fees()}
    if pairs is None:
        pairs = []
        for code, row in fees.items():
            if row["index_code"]:
                pairs.append((code, row["index_code"]))
    end = datetime.now(BJ).date()
    start = end - timedelta(days=int(days * 1.7) + 30)
    rows = []
    for code, index_code in pairs:
        sec = kit.find_security(code)
        if sec is None:
            rows.append({"code": code, "index_code": index_code, "gaps": ["证券主数据里没有这只 ETF"]})
            continue
        etf = kit.daily_bars(sec["security_id"], start, end, adjust="qfq")
        idx = analytics._read_index([index_code], start, end)
        if etf.empty or idx.empty:
            rows.append({"code": code, "name": sec["name"], "index_code": index_code,
                         "index_name": INDEX_NAMES.get(index_code, index_code),
                         "gaps": ["ETF 或指数日线为空"]})
            continue
        merged = etf[["trading_date", "close"]].merge(
            idx[["trading_date", "close"]].rename(columns={"close": "index_close"}), on="trading_date")
        merged = merged.sort_values("trading_date").tail(days).reset_index(drop=True)
        if len(merged) < 60:
            rows.append({"code": code, "name": sec["name"], "index_code": index_code,
                         "index_name": INDEX_NAMES.get(index_code, index_code),
                         "gaps": [f"共同交易日只有 {len(merged)} 天，不够算年化跟踪误差"]})
            continue
        r_etf = merged["close"].pct_change().dropna()
        r_idx = merged["index_close"].pct_change().dropna()
        diff = (r_etf.to_numpy() - r_idx.to_numpy())
        te_price = float(np.std(diff, ddof=1) * np.sqrt(252))
        tracking_diff = float(np.mean(diff) * 252)
        cum_etf = float(merged["close"].iloc[-1] / merged["close"].iloc[0] - 1)
        cum_idx = float(merged["index_close"].iloc[-1] / merged["index_close"].iloc[0] - 1)
        # 净值口径（更接近行业定义）：有 ≥60 个净值日就用它做主值，价格口径单列（含折溢价噪声）
        nav_series = [row for row in store.navs([code]) if row["unit_nav"] is not None]
        nav_table = pd.DataFrame(nav_series)
        te_nav = None
        nav_days = 0
        nav_cum_etf = nav_cum_idx = nav_tracking_diff = None
        if not nav_table.empty:
            nav_table["as_of"] = pd.to_datetime(nav_table["as_of"]).dt.date
            nav_merged = merged[["trading_date", "index_close"]].merge(
                nav_table[["as_of", "unit_nav", "nav_chg"]], left_on="trading_date", right_on="as_of")
            nav_merged = nav_merged.sort_values("trading_date")
            nav_days = len(nav_merged)
            if nav_days >= 60:
                # 优先用基金公布的日增长率（分红除息日已还原），没有才用净值环比
                if nav_merged["nav_chg"].notna().all():
                    nav_return = nav_merged["nav_chg"]
                else:
                    nav_return = nav_merged["unit_nav"].pct_change()
                index_return = nav_merged["index_close"].pct_change()
                nav_diff = (nav_return - index_return).dropna().to_numpy()
                te_nav = float(np.std(nav_diff, ddof=1) * np.sqrt(252))
                nav_tracking_diff = float(np.mean(nav_diff) * 252)
                nav_cum_etf = float(np.prod(1 + nav_return.dropna().to_numpy()) - 1)
                nav_cum_idx = float(np.prod(1 + index_return.dropna().to_numpy()) - 1)
        te_primary = te_nav if te_nav is not None else te_price
        if nav_cum_etf is not None:
            cum_etf, cum_idx, tracking_diff = nav_cum_etf, nav_cum_idx, nav_tracking_diff
        series = []
        if nav_days >= 60:
            nav_e = (1 + nav_return.fillna(0)).cumprod()
            nav_i = (1 + index_return.fillna(0)).cumprod()
            for position in range(len(nav_merged)):
                series.append({"date": str(nav_merged["trading_date"].iloc[position]),
                               "excess": float(nav_e.iloc[position] / nav_i.iloc[position] - 1)})
        else:
            nav_e = (1 + merged["close"].pct_change().fillna(0)).cumprod()
            nav_i = (1 + merged["index_close"].pct_change().fillna(0)).cumprod()
            for position in range(len(merged)):
                series.append({"date": str(merged["trading_date"].iloc[position]),
                               "excess": float(nav_e.iloc[position] / nav_i.iloc[position] - 1)})
        fee_row = fees.get(code) or {}
        mgmt, custody = fee_row.get("mgmt_fee"), fee_row.get("custody_fee")
        rows.append({"code": code, "name": sec["name"], "index_code": index_code,
                     "index_name": INDEX_NAMES.get(index_code, index_code),
                     "days": len(merged), "start": str(merged["trading_date"].iloc[0]),
                     "end": str(merged["trading_date"].iloc[-1]),
                     "te": te_primary, "te_price": te_price, "te_nav": te_nav,
                     "te_basis": "净值" if te_nav is not None else "收盘价",
                     "nav_days": nav_days,
                     "tracking_diff": tracking_diff, "cum_etf": cum_etf, "cum_idx": cum_idx,
                     "cum_deviation": cum_etf - cum_idx,
                     "mgmt_fee": mgmt, "custody_fee": custody,
                     "total_fee": None if mgmt is None and custody is None else (mgmt or 0) + (custody or 0),
                     "fee_source": fee_row.get("source"), "gaps": [],
                     "series": series})
    comparable = [row for row in rows if row.get("te") is not None]
    comparable.sort(key=lambda row: row["te"])
    return {"rows": rows, "sorted": comparable, "days": days,
            "gaps": ["费率没有官方批量源：管理费/托管费按页面录入的台账显示，未录入标『待录入』"]}


# ---------------------------------------------------------------- 05-06 可转债双低
def cb_view(max_double_low: float | None = None) -> dict:
    rows = store.cbs()
    for row in rows:
        if row["double_low"] is None and row["price"] is not None and row["conv_premium"] is not None:
            row["double_low"] = row["price"] + row["conv_premium"] * 100
    if max_double_low is not None:
        rows = [row for row in rows if row["double_low"] is not None and row["double_low"] <= max_double_low]
    rows.sort(key=lambda row: (row["double_low"] is None, row["double_low"]))
    warnings = []
    for row in rows:
        reasons = []
        if (row["redeem_trigger_count"] or 0) >= 10:
            reasons.append(f"强赎计数 {row['redeem_trigger_count']}/30")
        if (row["redeem_status"] or "") in ("已公告", "已满足", "强赎"):
            reasons.append("强赎" + row["redeem_status"])
        if (row["revision_status"] or "") in ("已下修", "董事会提议下修"):
            reasons.append("下修" + row["revision_status"])
        if reasons:
            warnings.append({"code": row["code"], "name": row["name"],
                             "reasons": reasons, "double_low": row["double_low"]})
    return {"rows": rows, "warnings": warnings, "count": len(rows),
            "gaps": ["可转债行情没有本地源：现价/转股溢价率按录入或 CSV 导入，公式 双低=价格+溢价率×100"]}
