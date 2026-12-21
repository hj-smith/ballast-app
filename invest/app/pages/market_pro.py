"""专业看盘、资金流及数据水位插件。"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta
from io import StringIO
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from tdxpy.exceptions import TdxConnectionError, TdxFunctionCallError

from invest.app import kit
from invest.modules.screening import quant_lab as data
from invest.platform.calendar import is_trading_day
from invest.platform.marketdata import tdx
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, RAW_ROOT, STD_ROOT

router = APIRouter()
NAV = [dict(group="行情", title="看盘与资金", path="/market", section="market_pro", order=30,
            icon='<path d="M2 13.5h12M5 3.5v8M3.8 5.5h2.4v3.5H3.8zM11 2.5v9M9.8 4.5h2.4v4.5H9.8z"/>')]
DEFAULT_CODES = "600036,600941,510300,300054"
PREFIX = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}
SEATS = ("机构专用", "北向", "游资营业部")
SCHEMA = """
create table if not exists user_watch_layout (
    account text primary key, codes text not null, mode text not null
);
create table if not exists market_auction_snapshot (
    code text, stamp text, source text, gap_pct real, amount real, volume_ratio real,
    primary key (code, stamp, source)
);
create table if not exists market_orderbook_snapshot (
    code text, stamp text, source text, bids text, asks text, trades text,
    primary key (code, stamp, source)
);
create table if not exists market_lhb_record (
    trade_date text, code text, seat text, seat_type text, reason text, buy real, sell real,
    primary key (trade_date, code, seat, seat_type, reason)
);
"""


_SCHEMA_READY = False
_SCHEMA_LOCK = Lock()


def _db():
    global _SCHEMA_READY
    conn = sqlite3.connect(BUSINESS_DB)
    conn.row_factory = sqlite3.Row
    if not _SCHEMA_READY:
        try:
            with _SCHEMA_LOCK:
                if not _SCHEMA_READY:
                    conn.executescript(SCHEMA)
                    _SCHEMA_READY = True
        except Exception:
            conn.close()
            raise
    return closing(conn)


def _codes(text):
    return [code.strip() for code in text.replace("，", ",").split(",") if code.strip()]


def _num(value):
    return float(value) if value is not None and str(value).strip() not in {"", "-", "--", "None"} else None


def _records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _names():
    return kit.securities().set_index("code").name.to_dict()


def _symbol(sec):
    return PREFIX[sec["exchange"]] + sec["code"]


def chart_data(codes, mode):
    end = kit.today()
    output = []
    for code in codes[:1] if mode == "single" else codes:
        sec = kit.find_security(code)
        if sec is None:
            output.append(dict(code=code, name="", charts={}))
            continue
        sid = sec["security_id"]
        def history():
            raw = data.bars(end - timedelta(days=4 * 365 if mode == "single" else 220), end, [sid])
            raw = raw.dropna(subset=["open", "high", "low", "close"]).sort_values("trading_date")
            if raw.empty:
                return {}
            opening = raw.pivot(index="trading_date", columns="security_id", values="open").astype(float)
            close = raw.pivot(index="trading_date", columns="security_id", values="close").astype(float)
            _, adjusted = data._adjust(opening, close)
            factor = (adjusted / close)[sid].to_numpy()
            for field in ("open", "high", "low", "close"):
                raw[field] = raw[field].astype(float) * (factor / factor[-1])
            output = {}
            for period in ("D", "W", "M") if mode == "single" else ("D",):
                bars = kit.resample(raw, period).tail(500).rename(columns={"trading_date": "time"})
                bars["time"] = pd.to_datetime(bars.time).dt.strftime("%Y-%m-%d")
                output[period] = _records(bars[["time", "open", "high", "low", "close"]])
            return output
        output.append(dict(code=sec["code"], name=sec["name"],
                           charts=kit.cached(("market-candles", sid, mode, end), 300, history)))
    return output


def _quotes(path):
    return re.findall(r'v_((?:sh|sz|bj)\d{6})="([^"]*)"', path.decode("gb18030"))


def _quote_snapshot(text):
    fields = text.split("~")
    stamp = datetime.strptime(fields[30], "%Y%m%d%H%M%S")
    return stamp, fields


def _local_quote(symbol, day=None, auction=False):
    root = RAW_ROOT / "tencent" / "spot_quotes_http"
    folders = [root / f"dt={day}"] if day else sorted(root.glob("dt=*"), reverse=True)
    for folder in folders:
        for path in sorted(folder.glob("*.bin"), reverse=True):
            raw = path.read_bytes()
            if f'v_{symbol}="'.encode() not in raw:
                continue
            fields = dict(_quotes(raw)).get(symbol)
            if not fields:
                continue
            stamp, quote = _quote_snapshot(fields)
            if (day is None or day == stamp.date()) and (not auction or time(9, 15) <= stamp.time() < time(9, 26)):
                return stamp, quote
    return None


def _auction_quote(sec, stamp, fields):
    previous = _num(fields[4])
    # 竞价中的最新撮合参考价。腾讯五档响应中无可核对的竞价量比字段。
    price, amount = _num(fields[3]), _num(fields[57])
    gap = (price / previous - 1) * 100 if price and previous else None
    return sec["code"], stamp.isoformat(sep=" "), "盘中实时竞价快照 · 腾讯", gap, amount * 10000 if amount is not None else None, None


def _auction(codes, day):
    securities = [sec for code in codes if (sec := kit.find_security(code))]
    ids = [sec["security_id"] for sec in securities]
    bars = kit.cached(("market-auction-bars", tuple(ids), day), 180,
                      lambda: data.bars(day - timedelta(days=35), day, ids))
    opening = bars.pivot(index="trading_date", columns="security_id", values="open").astype(float)
    close = bars.pivot(index="trading_date", columns="security_id", values="close").astype(float)
    opening, close = data._adjust(opening, close)
    names = _names()
    output = []
    with _db() as conn:
        for sec in securities:
            code, sid = sec["code"], sec["security_id"]
            records = conn.execute("select * from market_auction_snapshot where code=? and substr(stamp,1,10)=? order by stamp desc",
                                   (code, day.isoformat())).fetchall()
            if records:
                row = dict(records[0])
            elif hit := kit.cached(("market-auction-local", _symbol(sec), day), 120,
                                   lambda: _local_quote(_symbol(sec), day, auction=True)):
                row = dict(zip(("code", "stamp", "source", "gap_pct", "amount", "volume_ratio"), _auction_quote(sec, *hit)))
            elif sid in opening and pd.Timestamp(day) in opening.index and pd.notna(opening.loc[pd.Timestamp(day), sid]):
                current = opening.loc[pd.Timestamp(day), sid]
                prior = close.loc[close.index < pd.Timestamp(day), sid].dropna()
                row = dict(code=code, stamp=day.isoformat(), source="盘后开盘缺口回顾",
                           gap_pct=float((current / prior.iloc[-1] - 1) * 100) if len(prior) else None,
                           amount=None, volume_ratio=None)
            else:
                row = dict(code=code, stamp=day.isoformat(), source="该日无竞价快照或日线", gap_pct=None, amount=None, volume_ratio=None)
            output.append({**row, "name": names.get(code, "")})
    return output


def _online_quote(sec):
    response = requests.get("https://qt.gtimg.cn/q=" + _symbol(sec), timeout=4)
    response.raise_for_status()
    match = dict(_quotes(response.content)).get(_symbol(sec))
    return _quote_snapshot(match) if match else None


def _book_quote(sec, hit, label, trades=()):
    stamp, fields = hit
    def levels(start):
        return [[_num(fields[start + i]), _num(fields[start + i + 1])] for i in range(0, 10, 2)]
    return dict(code=sec["code"], stamp=stamp.isoformat(sep=" "), source=label,
                bids=levels(9), asks=levels(19), trades=list(trades), unit="腾讯盘口原始单位")


def _book(code, simulated=False):
    sec = kit.find_security(code)
    if sec is None:
        return None
    code = sec["code"]
    if simulated:
        snapshot = dict(code=code, stamp="演示场景", source="模拟快照", bids=[[10 - i*.01, 3000 - 400*i] for i in range(5)],
                        asks=[[10.01 + i*.01, 2200 + 200*i] for i in range(5)],
                        trades=[dict(time="09:31", price=10.01, amount=500500, side="主动买入", volume=50000)], unit="股 / 份")
    else:
        with _db() as conn:
            row = conn.execute("select * from market_orderbook_snapshot where code=? order by stamp desc limit 1", (code,)).fetchone()
        local = kit.cached(("market-book-local", _symbol(sec)), 60, lambda: _local_quote(_symbol(sec)))
        if row and (not local or row["stamp"] >= local[0].isoformat(sep=" ")):
            snapshot = dict(row) | {field: json.loads(row[field]) for field in ("bids", "asks", "trades")}
            snapshot["unit"] = "腾讯盘口原始单位" if row["source"].startswith("腾讯") else "股 / 份"
            snapshot["source"] = f"离线/休市最近快照 · {row['source']}"
        elif local:
            snapshot = _book_quote(sec, local, "离线/休市最近快照 · 腾讯")
        else:
            return None
    return _depth(snapshot, sec["name"])


def _depth(snapshot, name):
    bid, ask = [[v for _, v in snapshot[key]] for key in ("bids", "asks")]
    valid = bid and ask and None not in bid and None not in ask
    difference = sum(bid) - sum(ask) if valid else None
    total = sum(bid) + sum(ask) if valid else 0
    return {**snapshot, "name": name, "difference": difference,
            "ratio": difference / total * 100 if total else None,
            "max_volume": max((v for v in bid + ask if v is not None), default=0) or 1,
            "trades": sorted(snapshot["trades"],
                             key=lambda t: t["time"], reverse=True)}


def _refresh_book(sec):
    now = datetime.now(kit.BJ)
    try:
        quote = kit.cached(("market-online-quote", _symbol(sec)), 10, lambda: _online_quote(sec))
    except requests.RequestException as exc:
        return _book(sec["code"]), str(exc)
    if not quote:
        return _book(sec["code"]), "腾讯本次没有返回此证券的报价。"
    stamp, _ = quote
    live = 0 <= (datetime.now(kit.BJ).replace(tzinfo=None) - stamp).total_seconds() <= 120
    snap = _book_quote(sec, quote, "腾讯实时五档" if live else "离线/休市最近快照 · 腾讯")
    note = None
    if live and time(9, 30) <= now.time() and sec["exchange"] in ("SSE", "SZSE"):
        try:
            client = tdx.open_client()
            try:
                raw = client.get_transaction_data(tdx.MARKETS[sec["exchange"]], sec["code"], 0, 80)
            finally:
                client.disconnect()
            # 通达信逐笔数量按手，每手 100 股/份。
            snap["trades"] = [dict(time=r["time"], price=r["price"], volume=r["vol"] * 100,
                                    amount=r["price"] * r["vol"] * 100,
                                    side={0: "主动买入", 1: "主动卖出"}.get(r["buyorsell"], "方向未标明")) for r in raw or []]
        except (OSError, TdxConnectionError, TdxFunctionCallError) as exc:
            note = str(exc)
    with _db() as conn, conn:
        stored = conn.execute("""
            INSERT INTO market_orderbook_snapshot VALUES (?,?,?,?,?,?)
            ON CONFLICT(code, stamp, source) DO UPDATE SET
              bids=excluded.bids, asks=excluded.asks,
              trades=CASE WHEN excluded.trades='[]' THEN market_orderbook_snapshot.trades ELSE excluded.trades END
            RETURNING trades
        """, (snap["code"], snap["stamp"], "腾讯",
              *(json.dumps(snap[k], ensure_ascii=False) for k in ("bids", "asks", "trades")))).fetchone()
    snap["trades"] = json.loads(stored["trades"])
    return _depth(snap, sec["name"]), note


def _csv(text):
    return csv.DictReader(StringIO(text.lstrip("\ufeff")))


def _import(action, text, form):
    with _db() as conn, conn:
        if action == "lhb_import":
            rows = [(date.fromisoformat(r["date"]).isoformat(), r["code"].zfill(6), r["seat"], r.get("seat_type") or
                     ("机构专用" if "机构" in r["seat"] else "北向" if any(x in r["seat"] for x in ("股通", "北向")) else "游资营业部"),
                     r.get("reason") or "", _num(r.get("buy")), _num(r.get("sell"))) for r in _csv(text)]
            conn.executemany("insert or replace into market_lhb_record values (?,?,?,?,?,?,?)", rows)
        elif action == "auction_import":
            rows = [(r["code"].zfill(6), datetime.fromisoformat(r["stamp"]).isoformat(sep=" "), "导入竞价快照",
                     _num(r.get("gap_pct")), _num(r.get("amount")), _num(r.get("volume_ratio"))) for r in _csv(text)]
            conn.executemany("insert or replace into market_auction_snapshot values (?,?,?,?,?,?)", rows)
        else:
            obj = json.loads(text)
            stamp = datetime.fromisoformat(obj["stamp"]).isoformat(sep=" ")
            sec = kit.find_security(form["code"])
            code = sec["code"] if sec else form["code"]
            conn.execute("insert or replace into market_orderbook_snapshot values (?,?,?,?,?,?)",
                         (code, stamp, "导入盘口", *(json.dumps(obj.get(field, []), ensure_ascii=False)
                                                            for field in ("bids", "asks", "trades"))))
            return 1
    return len(rows)


def _latest(end):
    return kit.cached(("market-latest", end), 120, lambda: data.latest_day(end))


def _stock_bars(end, days):
    return kit.cached(("market-stock-bars", end, days), 180,
                      lambda: data.bars(end - timedelta(days=days), end, stocks=True))


def _official(on, code, seat_type):
    with _db() as conn:
        params = [on.isoformat()]
        sql = "select *, buy-sell as net from market_lhb_record where trade_date=?"
        if code:
            sql += " and code=?"
            params.append(code)
        if seat_type:
            sql += " and seat_type=?"
            params.append(seat_type)
        names = _names()
        return [{**dict(row), "name": names.get(row["code"], "")}
                for row in conn.execute(sql + " order by abs(net) desc, code, seat", params)]


def _shares(day):
    for folder in sorted((RAW_ROOT / "tencent" / "spot_quotes_http").glob("dt=*"), reverse=True):
        if not 0 <= (day - date.fromisoformat(folder.name[3:])).days <= 15:
            continue
        result = {}
        for path in sorted(folder.glob("*.bin")):
            for symbol, text in _quotes(path.read_bytes()):
                fields = text.split("~")
                if len(fields) > 73 and fields[30][:8] <= day.strftime("%Y%m%d"):
                    result[symbol] = _num(fields[72])
        if result:
            return result
    return {}


def _candidates(day):
    bars = _stock_bars(day, 18).sort_values(["security_id", "trading_date"])
    metrics = dict(date=day.isoformat(), sample=0, benchmark=0, proxy=0, turnover=0, rows=[])
    if bars.empty:
        return metrics
    bars = bars.dropna(subset=["close"])
    opening, close = (bars.pivot(index="trading_date", columns="security_id", values=key).astype(float) for key in ("open", "close"))
    _, adjusted = data._adjust(opening, close)
    returns = adjusted.pct_change(fill_method=None)
    start = bars.trading_date.min().date()
    files = data.partitions("index_daily", start, day)
    if files:
        idx = data.query("select trading_date, code, close from read_parquet(?) where trading_date between ? and ? and code in ('000300','399006')",
                         [files, start, day]).pivot(index="trading_date", columns="code", values="close").astype(float).reindex(returns.index)
    else:
        idx = pd.DataFrame(index=returns.index)
    idx = idx.reindex(columns=["000300", "399006"]).pct_change(fill_method=None)
    meta = kit.securities().set_index("security_id")[["code", "name", "exchange"]]
    meta = meta.assign(benchmark=np.where(meta.code.str.startswith("30"), "399006", "000300"))
    meta = meta.reindex(returns.columns)
    benchmark = idx.reindex(columns=meta.benchmark.tolist())
    benchmark.columns = returns.columns
    # 官方指数缺日时，使用同板块类别股票的等权涨跌作为候选筛选基准。
    # 只统计当日有有效收益的股票，留一法避免把标的自己的涨跌算进基准。
    bucket = meta.benchmark.mask(meta.exchange.eq("BSE"), "BSE")
    benchmark.loc[:, bucket.eq("BSE").to_numpy()] = np.nan
    proxy = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for group in bucket.dropna().unique():
        columns = bucket.index[bucket.eq(group)]
        peer = returns[columns]
        proxy[columns] = peer.rsub(peer.sum(axis=1), axis=0).div(peer.count(axis=1).sub(1).replace(0, np.nan), axis=0)
    fill = benchmark.isna() & proxy.notna() & returns.notna()
    deviation = (returns - benchmark.fillna(proxy)) * 100
    stamp = pd.Timestamp(day)
    current = bars.loc[bars.trading_date == stamp].set_index("security_id").join(meta)
    current["deviation"] = deviation.reindex([stamp]).iloc[0]
    current["three"] = deviation.rolling(3).sum().reindex([stamp]).iloc[0]
    shares = _shares(day)
    symbol = current.exchange.map(PREFIX) + current.code
    current["turnover"] = current.volume.astype(float) / symbol.map(shares).astype(float).replace(0, np.nan) * 100
    hits = (current.deviation.abs() >= 7) | (current.three.abs() >= 20) | (current.turnover >= 20)
    display = current.loc[hits].copy()
    display["reasons"] = np.char.add(np.char.add(np.where(display.deviation.abs() >= 7, "单日偏离；", ""),
                                                np.where(display.three.abs() >= 20, "三日异动；", "")),
                                      np.where(display.turnover >= 20, "高换手", ""))
    return dict(date=day.isoformat(), sample=len(current), benchmark=int(current.deviation.count()),
                proxy=int(fill.reindex([stamp], fill_value=False).sum(axis=1).iloc[0]), turnover=int(current.turnover.count()),
                rows=_records(display[["code", "name", "deviation", "three", "turnover", "reasons"]]))


def _eastmoney(day):
    root = RAW_ROOT / "eastmoney" / "stock_fund_flow_individual_rank_em_http" / f"dt={day}"
    pages = {}
    for path in sorted(root.glob("*.bin.meta.json"), reverse=True):
        meta = json.loads(path.read_text("utf-8"))
        params = parse_qs(urlsplit(meta["endpoint"]).query)
        pn = params.get("pn", ["1"])[0]
        if pn in pages or meta["http_status"] != 200 or params.get("fid") != ["f62"]:
            continue
        response = json.loads(path.with_name(path.name.removesuffix(".meta.json")).read_bytes())
        payload = response.get("data")
        if not payload or not payload.get("diff"):
            continue
        rows = pd.DataFrame(payload["diff"])
        if not {"f12", "f14", "f62", "f124"}.issubset(rows.columns):
            continue
        dates = pd.to_datetime(pd.to_numeric(rows.f124, errors="coerce"), unit="s", utc=True).dt.tz_convert(kit.BJ).dt.date
        pages[pn] = rows.loc[dates.eq(day), ["f12", "f14", "f62"]]
    if not pages:
        return pd.DataFrame(columns=["code", "name", "net"])
    raw = pd.concat(pages.values()).drop_duplicates("f12").rename(columns={"f12": "code", "f14": "name", "f62": "net"})
    raw.net = pd.to_numeric(raw.net, errors="coerce")
    return raw.dropna(subset=["net"])


def _parse_flow_amount(series: pd.Series) -> pd.Series:
    """将同花顺/新浪资金流金额（支持带 亿/万 单位或纯数值元）统一转换为数值元。"""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    def conv(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().replace(",", "")
        if not s or s in ("--", "-", "None", "nan"):
            return np.nan
        mult = 1.0
        if s.endswith("亿"):
            mult, s = 1e8, s[:-1]
        elif s.endswith("万"):
            mult, s = 1e4, s[:-1]
        try:
            return float(s) * mult
        except ValueError:
            return np.nan
    return series.map(conv)


def _std_fund_flow(day: date) -> tuple[pd.DataFrame, str]:
    """优先读取新落盘的 std/fund_flow/day=YYYY-MM-DD.parquet（兼容新浪/同花顺统一列名），缺时回退旧东财原始快照。"""
    std_path = STD_ROOT / "fund_flow" / f"day={day.isoformat()}.parquet"
    if std_path.exists():
        df = pd.read_parquet(std_path)
        if not df.empty:
            code_col = next((c for c in ("code", "股票代码", "symbol") if c in df.columns), None)
            name_col = next((c for c in ("name", "股票简称") if c in df.columns), None)
            net_col = next((c for c in ("net_inflow_yuan", "main_net_yuan", "net_inflow", "net_amount", "net", "净额", "r0_net", "netamount", "资金流入净额") if c in df.columns), None)
            if code_col and net_col:
                out = pd.DataFrame({
                    "code": df[code_col].astype(str).str.extract(r"(\d{6})")[0].fillna(""),
                    "name": df[name_col].astype(str) if name_col else "",
                    "net": _parse_flow_amount(df[net_col]),
                })
                out = out[(out["code"] != "") & out["net"].notna()].drop_duplicates("code")
                src_tag = str(df["source"].iloc[0]) if "source" in df.columns and not df["source"].dropna().empty else "std"
                label = "同花顺全市场主力资金流 · 本地标准库" if src_tag == "ths" else "新浪主力资金流 · 本地标准库"
                return out, label
    em = _eastmoney(day)
    return em, ("东方财富主力资金净额 · 本地快照" if not em.empty else "")


def _flow(end, window):
    frame = _stock_bars(end, 46)
    frame = frame[frame.close.notna() & frame.amount.notna()].copy()
    days = sorted(frame.trading_date.unique())[-window:]
    source = "量价估算近似口径"
    raw_coverage = []
    raw_sources = []
    raw = pd.DataFrame(columns=["code", "name", "net"])
    if len(days) == window:
        loaded = [kit.cached(("market-flow-std-v2", day), 300, lambda d=pd.Timestamp(day).date(): _std_fund_flow(d)) for day in days]
        all_raw = [part for part, _ in loaded]
        raw_sources = [src for _, src in loaded if src]
        raw_coverage = [len(part) for part in all_raw]
        # 横截面应覆盖全市场。缺行不能当作资金为零，也不能混合实际金额和估算值。
        expected = frame[frame.trading_date.isin(days)].groupby("trading_date").security_id.nunique().reindex(days)
        if all(n >= min(target, max(1000, target * .80)) for n, target in zip(raw_coverage, expected)):
            raw = pd.concat(all_raw).groupby("code", as_index=False).agg(name=("name", "last"), net=("net", "sum"), count=("net", "size"))
            raw = raw.loc[raw["count"] == window, ["code", "name", "net"]]
            if not raw.empty:
                source = raw_sources[-1] if raw_sources else "主力资金流 · 本地标准库"
        elif any(n > 0 for n in raw_coverage):
            source = f"量价估算近似口径（标准资金流仅局部覆盖 {'/'.join(str(x) for x in raw_coverage)} 只，已避开抽样偏误）"
    if raw.empty and days:
        subset = frame[frame.trading_date.isin(days)].dropna(subset=["high", "low"])
        high, low, close = (subset[k].astype(float) for k in ("high", "low", "close"))
        width = high - low
        position = ((2 * close - high - low) / width.where(width > 0)).clip(-1, 1).where(width != 0, 0)
        aggregate = (position * subset.amount.astype(float)).groupby(subset.security_id).agg(["sum", "count"])
        raw = kit.securities().set_index("security_id")[["code", "name"]].join(aggregate.loc[aggregate["count"] == window, "sum"].rename("net"), how="inner")
    return dict(source=source, size=len(raw), coverage=raw_coverage,
                first=str(pd.Timestamp(days[0]).date()) if days else None, last=str(pd.Timestamp(days[-1]).date()) if days else None,
                in_rows=_records(raw[raw.net > 0].nlargest(30, "net")), out_rows=_records(raw[raw.net < 0].nsmallest(30, "net")))


def _freshness():
    result = []
    fields = ("trading_date", "published_at", "available_at", "ex_date", "valid_from", "data_date", "report_date", "fetched_at")
    for root in sorted(p for p in STD_ROOT.iterdir() if p.is_dir()):
        files = sorted(root.rglob("*.parquet"))
        dates, rows, field = [], 0, None
        for path in files:
            part = pq.ParquetFile(path)
            rows += part.metadata.num_rows
            col = next((key for key in fields if key in part.schema.names), None)
            if col:
                if field is None:
                    field = col
                i = part.schema.names.index(col)
                for group in range(part.metadata.num_row_groups):
                    stat = part.metadata.row_group(group).column(i).statistics
                    if stat and stat.has_min_max:
                        ts = pd.Timestamp(stat.max)
                        if ts.tzinfo is not None:
                            ts = ts.tz_convert(kit.BJ)
                        dates.append((ts.date(), col))
        last, last_field = max(dates, key=lambda item: item[0]) if dates else (None, field)
        stamp = max((path.stat().st_mtime for path in files), default=None)
        result.append(dict(table=root.name, date=last.isoformat() if last is not None else None, field=last_field,
                           rows=rows, parts=len(files), last_part=str(files[-1].relative_to(root)) if files else None,
                           written=datetime.fromtimestamp(stamp, kit.BJ).strftime("%Y-%m-%d %H:%M") if stamp else None))
    logs = []
    for path in _run_logs():
        doc = _run_doc(path)
        logs.append(dict(run_id=path.name, size_kb=round(path.stat().st_size / 1024),
                         stamp=datetime.fromtimestamp(path.stat().st_mtime, kit.BJ).strftime("%Y-%m-%d %H:%M"),
                         headline=" · ".join(f"{k} {v}" for k, v in _digest(doc).items()
                                             if v is not None and not str(v).endswith(("项", "个字段")) and len(str(v)) < 40),
                         sections=[(key, len(value)) for key, value in doc.items() if isinstance(value, (list, dict)) and value]))
    return result, logs


def _run_logs():
    root = DATA_ROOT / "runlog"
    return [path for pattern in ("daily_*.json", "research_*.json", "run_*.json", "run_log.jsonl")
            for path in sorted(root.glob(pattern), reverse=True)[:2] if path.stat().st_size]


def _last_line(path):
    """jsonl 只取末行：从文件尾部回读，不把几十 MB 整个读进内存。"""
    with open(path, "rb") as stream:
        stream.seek(0, 2)
        end, block, data = stream.tell(), 1 << 20, b""
        while end > 0:
            start = max(0, end - block)
            stream.seek(start)
            data = stream.read(end - start) + data
            end = start
            lines = data.rstrip().splitlines()
            if len(lines) > 1 or end == 0:
                return lines[-1].decode("utf-8")


def _run_doc(path):
    def load():
        text = _last_line(path) if path.suffix == ".jsonl" else path.read_text("utf-8")
        return json.loads(text)
    return kit.cached_sig("market-run-doc", (path, path.stat().st_mtime_ns), load)


def _digest(node):
    """标量原样保留，容器只给条数：首屏和分页接口都用它，不直出整份日志。"""
    items = node.items() if isinstance(node, dict) else enumerate(node)
    return {str(key): value if not isinstance(value, (list, dict)) else (f"{len(value)} 项" if isinstance(value, list) else f"{len(value)} 个字段")
            for key, value in items}


def _node(doc, path):
    for step in [s for s in path.split(".") if s]:
        doc = doc[int(step)] if isinstance(doc, list) else doc[step]
    return doc


@router.get("/market/api/audit-run/{run_id}")
def audit_run(run_id: str, path: str = "", page: int = 1, size: int = 50):
    """采集/研究运行记录的按需分页明细：path 用点号逐层下钻（如 jobs.3.items），列表分页，字典给全部字段。"""
    found = next((p for p in _run_logs() if p.name == run_id), None)
    if found is None:
        return JSONResponse({"detail": f"没有这份运行记录：{run_id}"}, status_code=404)
    try:
        node = _node(_run_doc(found), path)
    except (KeyError, IndexError, ValueError):
        return JSONResponse({"detail": f"记录里没有这个位置：{path}"}, status_code=404)
    if not isinstance(node, (list, dict)):
        return JSONResponse(dict(run_id=run_id, path=path, kind="value", value=node))
    size = max(1, min(size, 200))
    entries = list(node.items()) if isinstance(node, dict) else list(enumerate(node))
    pages = max(1, -(-len(entries) // size))
    page = max(1, min(page, pages))
    rows = []
    for key, value in entries[(page - 1) * size:page * size]:
        child = f"{path}.{key}" if path else str(key)
        if isinstance(value, (list, dict)):
            preview = " · ".join(f"{k}={v}" for k, v in list(_digest(value).items())[:4] if not str(v).endswith(("项", "个字段"))) if isinstance(value, dict) else ""
            rows.append(dict(key=str(key), path=child, kind="list" if isinstance(value, list) else "dict", size=len(value), preview=preview))
        else:
            rows.append(dict(key=str(key), path=child, kind="value", value=value))
    return JSONResponse(dict(run_id=run_id, path=path, kind="list" if isinstance(node, list) else "dict",
                             total=len(entries), page=page, pages=pages, size=size, rows=rows))


def _compare(day, code):
    start = day - timedelta(days=31)
    files = data.partitions("daily_bars_check", start, day)
    frames = []
    if files:
        stock = data.query("""select security_id, trading_date, field, cast(sina as double) as sina,
                                 cast(tencent as double) as tencent, cast(tdx as double) as tdx, agree as tolerance
                               from read_parquet(?) where trading_date between ? and ?""", [files, start, day])
        names = kit.securities().set_index("security_id")[["code", "name"]]
        stock = stock.join(names, on="security_id")
        frames.append(("个股日线", stock, ["sina", "tencent", "tdx"]))
    checks = data.partitions("index_daily_check", start, day)
    main = data.partitions("index_daily", start, day)
    if checks and main:
        fields = ("open", "high", "low", "close")
        official = data.query("select code, trading_date, open, high, low, close from read_parquet(?) where trading_date between ? and ?", [main, start, day])
        sina = data.query("select code, trading_date, open, high, low, close from read_parquet(?) where trading_date between ? and ?", [checks, start, day])
        key = ["code", "trading_date"]
        official = official.melt(key, fields, var_name="field", value_name="official")
        sina = sina.melt(key, fields, var_name="field", value_name="sina")
        index = sina.merge(official, on=[*key, "field"], how="outer")
        index[["official", "sina"]] = index[["official", "sina"]].astype(float)
        index["tolerance"] = (index.official - index.sina).abs() <= .001
        frames.append(("指数日线", index, ["official", "sina"]))
    result = []
    for title, frame, sources in frames:
        if code:
            frame = frame[frame.code == code]
        columns = frame[sources]
        full = columns.notna().all(axis=1)
        matched = full & columns.max(axis=1).eq(columns.min(axis=1))
        gap = pd.Series("", index=frame.index, dtype="str")
        for source in sources:
            missing = columns[source].isna()
            gap.loc[missing] += source + ", "
        frame = frame.assign(delta=columns.max(axis=1) - columns.min(axis=1), gap=gap.str.rstrip(", "))
        frame["trading_date"] = frame.trading_date.dt.strftime("%Y-%m-%d")
        ordered = frame.sort_values(["trading_date", "code", "field"], ascending=[False, True, True])
        result.append(dict(title=title, sources=sources, rows=len(frame), exact=int(matched.sum()),
                           agree=int((full & frame.tolerance.fillna(False)).sum()), missing=int((~full).sum()),
                           missing_source=columns.isna().sum().to_dict(), page=_records(ordered.head(100)),
                           gaps=_records(ordered[ordered.gap.ne("")].head(100)),
                           differences=_records(ordered[ordered.gap.eq("") & ordered.delta.ne(0)].head(100))))
    return result


@router.get("/market/candles")
def candles(codes: str = DEFAULT_CODES, mode: str = "single"):
    return JSONResponse(chart_data(_codes(codes), mode))


@router.get("/market")
@router.post("/market")
async def market(request: Request, account: str = "", tab: str = "charts"):
    form = await request.form() if request.method == "POST" else request.query_params
    text = form.get("payload", "")
    upload = form.get("file")
    if upload is not None and upload.filename:
        text = (await upload.read()).decode("utf-8-sig")
    return await run_in_threadpool(_render, request, account, form.get("tab", tab), form, text)


def _render(request, account, tab, form, text):
    with _db() as conn:
        layout = conn.execute("select codes,mode from user_watch_layout where account=?", (account,)).fetchone()
    codes, mode = (layout["codes"], layout["mode"]) if layout else (DEFAULT_CODES, "single")
    action = form.get("action")
    codes, mode = form.get("codes", codes), form.get("mode", mode)
    code = form.get("code") or next(iter(_codes(codes)), "600036")
    today = kit.today()
    end = _latest(today) if tab in {"auction", "lhb", "flow", "audit"} else None
    day = end.date() if end is not None and pd.notna(end) else today
    if tab == "auction" and time(9, 15) <= datetime.now(kit.BJ).time() <= time(15) and is_trading_day("SSE", today):
        day = today
    if form.get("date"):
        day = date.fromisoformat(form["date"])
    window, seat = int(form.get("window", 1)), form.get("seat_type", "")
    note, result = None, None
    if action == "save":
        securities = [kit.find_security(x) for x in _codes(codes)]
        if not securities or any(sec is None for sec in securities):
            note = "请填写至少一只已入库证券。"
        else:
            codes = ",".join(dict.fromkeys(sec["code"] for sec in securities))
            with _db() as conn, conn:
                conn.execute("insert or replace into user_watch_layout values (?,?,?)", (account, codes, mode))
            note = "看盘版面已保存。"
    elif action in ("lhb_import", "auction_import", "book_import"):
        note = f"已导入 {_import(action, text, form)} 条记录。"
    quote_snapshots = []
    if tab == "auction":
        if action == "auction_refresh":
            errors = []
            for item in _codes(codes):
                sec = kit.find_security(item)
                try:
                    hit = _online_quote(sec) if sec else None
                except requests.RequestException as exc:
                    errors.append(f"{item}：{exc}")
                    continue
                if not hit:
                    errors.append(f"{item}：未返回最新报价")
                    continue
                stamp, fields = hit
                if time(9, 15) <= stamp.time() < time(9, 26):
                    with _db() as conn, conn:
                        conn.execute("insert or replace into market_auction_snapshot values (?,?,?,?,?,?)", _auction_quote(sec, *hit))
                quote_snapshots.append({"code": sec["code"], "name": sec["name"],
                                        "stamp": stamp.isoformat(sep=" "), "price": _num(fields[3])})
            note = "；".join(errors) or None
        result = _auction(_codes(codes), day)
    elif tab == "book":
        sec = kit.find_security(code)
        if action == "book_refresh" and sec:
            result, note = _refresh_book(sec)
        else:
            result = _book(code, action == "book_simulate")
    elif tab == "lhb":
        only = form.get("filter_code", "").strip()
        candidates = kit.cached(("market-candidate", day), 300, lambda: _candidates(day))
        result = dict(official=_official(day, only, seat), candidates=candidates,
                      candidate_rows=[r for r in candidates["rows"] if not only or r["code"] == only])
    elif tab == "flow":
        result = kit.cached(("market-flow", day, window), 300, lambda: _flow(day, window))
    elif tab == "audit":
        only = form.get("filter_code", "").strip()
        freshness, logs = kit.cached("market-freshness", 180, _freshness)
        result = dict(freshness=freshness, logs=logs,
                      comparison=kit.cached(("market-audit", day, only), 180, lambda: _compare(day, only)))
    return kit.page(request, "market_pro.html", account, tab=tab, codes=codes, code=code, mode=mode, day=day.isoformat(),
                    window=window, seat=seat, seats=SEATS, filter_code=form.get("filter_code", ""), result=result, note=note,
                    quote_snapshots=quote_snapshots)
