"""衍生品实时盘口行情（新浪期货直连）与本地 11 年历史合约 K 线聚合模块。

职责：
1. 批量拉取中金所股指/国债期货（CFF_RE_*）、国内 30 品种商品期货（nf_*）及对应现货指数实时盘口（5 秒短缓存），
   在线算清实时涨跌幅、实时基差与实时年化贴水；
2. 基于 `N:\\投资系统\\数据\\std\\derivatives\\` 下 11 年本地标准日线库（股指、国债、30 品种商品）生成
   单合约或主力连续 OHLC + MA20/MA60 + 成交量/持仓量 + 年化基差序列，并自动拼接当日实时盘中 K 线；
3. 将当日实盘衍生品盘口快照按日沉淀至 `std/derivatives/daily_live_quotes.parquet`，随数据湖每日定时积累与备份。
"""
from __future__ import annotations

import logging
import re
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from invest.modules.data.feed_guard import fetch_bytes_with_guard
from invest.platform.runtime.paths import STD_ROOT

logger = logging.getLogger(__name__)

BJ = timezone(timedelta(hours=8))
DERIV_STD_DIR = STD_ROOT / "derivatives"
CFFEX_PATH = DERIV_STD_DIR / "cffex_futures_daily.parquet"
TREASURY_PATH = DERIV_STD_DIR / "cffex_treasury_futures_daily.parquet"
COMMODITY_PATH = DERIV_STD_DIR / "cn_commodity_full30_contracts_daily.parquet"
LIVE_QUOTE_ARCHIVE_PATH = DERIV_STD_DIR / "daily_live_quotes.parquet"

_CFFEX_RE = re.compile(r"^(IF|IC|IM|IH|TL|TF|TS|T)(\d{4})$")
_INDEX_RE = re.compile(r"^(sh|sz)\d{6}$")
_SINA_LINE_RE = re.compile(r'var\s+hq_str_([^=]+)="([^"]*)";')

VARIETY_TO_SPOT_SINA = {
    "IF": "sh000300",
    "IC": "sh000905",
    "IM": "sh000852",
    "IH": "sh000016",
}
VARIETY_NAMES = {
    "IF": "沪深300股指期货",
    "IC": "中证500股指期货",
    "IM": "中证1000股指期货",
    "IH": "上证50股指期货",
    "T": "10年期国债期货",
    "TL": "30年期国债期货",
    "TF": "5年期国债期货",
    "TS": "2年期国债期货",
}

_QUOTE_CACHE_LOCK = threading.Lock()
_QUOTE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _to_float(val: str) -> float | None:
    s = (val or "").strip()
    if not s:
        return None
    try:
        v = float(s)
        return v if np.isfinite(v) else None
    except ValueError:
        return None


def _to_int(val: str) -> int | None:
    v = _to_float(val)
    return int(round(v)) if v is not None else None


def to_sina_code(symbol: str) -> str:
    """将标准合约代码（如 IF2706 / T2703 / MA2705 / sh000300）转为新浪行情接口代码。"""
    s = str(symbol or "").strip()
    if not s:
        return ""
    if s.startswith(("CFF_RE_", "nf_", "sh", "sz")):
        return s
    su = s.upper()
    if _INDEX_RE.match(s.lower()):
        return s.lower()
    if _CFFEX_RE.match(su):
        return f"CFF_RE_{su}"
    return f"nf_{su}"


def _parse_sina_record(sina_code: str, payload: str, orig_symbol: str) -> dict[str, Any] | None:
    if not payload or "," not in payload:
        return None
    parts = payload.split(",")
    if sina_code.startswith("CFF_RE_"):
        if len(parts) < 38:
            return None
        last = _to_float(parts[3])
        if last is None or last <= 0:
            return None
        op = _to_float(parts[0])
        hi = _to_float(parts[1])
        lo = _to_float(parts[2])
        vol = _to_int(parts[4])
        oi = _to_int(parts[6])
        prev_close = _to_float(parts[13])
        prev_settle = _to_float(parts[14])
        bid1 = _to_float(parts[16])
        ask1 = _to_float(parts[26])
        qdate = parts[36].strip()
        qtime = parts[37].strip()
        name = parts[49].strip() if len(parts) > 49 and parts[49].strip() else orig_symbol
        ref = prev_settle if (prev_settle and prev_settle > 0) else prev_close
        chg_abs = (last - ref) if (ref and ref > 0) else None
        chg_pct = (chg_abs / ref) if (chg_abs is not None and ref and ref > 0) else None
        return {
            "symbol": orig_symbol.upper(),
            "sina_code": sina_code,
            "kind": "cffex",
            "name": name,
            "last": last,
            "open": op if (op and op > 0) else last,
            "high": hi if (hi and hi > 0) else last,
            "low": lo if (lo and lo > 0) else last,
            "prev_close": prev_close,
            "prev_settle": prev_settle,
            "bid1": bid1,
            "ask1": ask1,
            "volume": vol or 0,
            "oi": oi or 0,
            "change_abs": round(chg_abs, 4) if chg_abs is not None else None,
            "change_pct": round(chg_pct, 6) if chg_pct is not None else None,
            "quote_date": qdate,
            "quote_time": qtime,
            "is_live": True,
        }
    if sina_code.startswith("nf_"):
        if len(parts) < 18:
            return None
        last = _to_float(parts[8])
        if last is None or last <= 0:
            return None
        raw_t = parts[1].strip()
        qtime = f"{raw_t[0:2]}:{raw_t[2:4]}:{raw_t[4:6]}" if len(raw_t) == 6 and raw_t.isdigit() else raw_t
        op = _to_float(parts[2])
        hi = _to_float(parts[3])
        lo = _to_float(parts[4])
        prev_close = _to_float(parts[5])
        bid1 = _to_float(parts[6])
        ask1 = _to_float(parts[7])
        settle = _to_float(parts[9])
        prev_settle = _to_float(parts[10])
        oi = _to_int(parts[13])
        vol = _to_int(parts[14])
        exch = parts[15].strip()
        qdate = parts[17].strip()
        ref = prev_settle if (prev_settle and prev_settle > 0) else prev_close
        chg_abs = (last - ref) if (ref and ref > 0) else None
        chg_pct = (chg_abs / ref) if (chg_abs is not None and ref and ref > 0) else None
        return {
            "symbol": orig_symbol.upper(),
            "sina_code": sina_code,
            "kind": "commodity",
            "name": parts[0].strip() or orig_symbol.upper(),
            "exchange": exch,
            "last": last,
            "open": op if (op and op > 0) else last,
            "high": hi if (hi and hi > 0) else last,
            "low": lo if (lo and lo > 0) else last,
            "settle": settle if (settle and settle > 0) else None,
            "prev_close": prev_close,
            "prev_settle": prev_settle,
            "bid1": bid1,
            "ask1": ask1,
            "volume": vol or 0,
            "oi": oi or 0,
            "change_abs": round(chg_abs, 4) if chg_abs is not None else None,
            "change_pct": round(chg_pct, 6) if chg_pct is not None else None,
            "quote_date": qdate,
            "quote_time": qtime,
            "is_live": True,
        }
    if sina_code.startswith(("sh", "sz")):
        if len(parts) < 32:
            return None
        last = _to_float(parts[3])
        if last is None or last <= 0:
            return None
        op = _to_float(parts[1])
        prev_close = _to_float(parts[2])
        hi = _to_float(parts[4])
        lo = _to_float(parts[5])
        chg_abs = (last - prev_close) if (prev_close and prev_close > 0) else None
        chg_pct = (chg_abs / prev_close) if (chg_abs is not None and prev_close and prev_close > 0) else None
        return {
            "symbol": orig_symbol,
            "sina_code": sina_code,
            "kind": "index",
            "name": parts[0].strip() or orig_symbol,
            "last": last,
            "open": op if (op and op > 0) else last,
            "high": hi if (hi and hi > 0) else last,
            "low": lo if (lo and lo > 0) else last,
            "prev_close": prev_close,
            "change_abs": round(chg_abs, 4) if chg_abs is not None else None,
            "change_pct": round(chg_pct, 6) if chg_pct is not None else None,
            "quote_date": parts[30].strip(),
            "quote_time": parts[31].strip(),
            "is_live": True,
        }
    return None


def fetch_sina_futures_quotes(
    symbols: list[str] | tuple[str, ...],
    *,
    ttl_sec: float = 5.0,
    timeout_sec: float = 4.0,
) -> dict[str, dict[str, Any]]:
    """批量拉取期货与指数实时行情（按原 symbol 键返回，5 秒内存缓存，断网自动返回空字典）。"""
    clean_syms: list[str] = []
    seen: set[str] = set()
    for raw in symbols:
        s = str(raw or "").strip()
        if not s:
            continue
        key = s if _INDEX_RE.match(s.lower()) else s.upper()
        if key not in seen:
            seen.add(key)
            clean_syms.append(key)
    if not clean_syms:
        return {}

    now = time.monotonic()
    result: dict[str, dict[str, Any]] = {}
    to_fetch: list[tuple[str, str]] = []
    with _QUOTE_CACHE_LOCK:
        for sym in clean_syms:
            hit = _QUOTE_CACHE.get(sym)
            if hit is not None and (now - hit[0]) < ttl_sec:
                result[sym] = dict(hit[1])
            else:
                sc = to_sina_code(sym)
                if sc:
                    to_fetch.append((sym, sc))

    if not to_fetch:
        return result

    sina_to_orig = {sc: sym for sym, sc in to_fetch}
    chunk_size = 50
    for idx in range(0, len(to_fetch), chunk_size):
        chunk = to_fetch[idx:idx + chunk_size]
        url = "https://hq.sinajs.cn/list=" + ",".join(sc for _, sc in chunk)
        try:
            raw, _, _ = fetch_bytes_with_guard(
                "sina_futures",
                url,
                headers={
                    "Referer": "https://finance.sina.com.cn",
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Ballast/1.0",
                },
                timeout=timeout_sec,
                max_retries=1,
            )
            body = raw.decode("gbk", errors="replace")
        except Exception as exc:
            logger.warning("新浪期货实时行情请求失败 (%s): %s", len(chunk), exc)
            continue

        fetched_at = time.monotonic()
        with _QUOTE_CACHE_LOCK:
            for m in _SINA_LINE_RE.finditer(body):
                sc = m.group(1).strip()
                payload = m.group(2).strip()
                orig = sina_to_orig.get(sc)
                if not orig:
                    continue
                rec = _parse_sina_record(sc, payload, orig)
                if rec:
                    _QUOTE_CACHE[orig] = (fetched_at, rec)
                    result[orig] = dict(rec)

    return result


def _infer_kind(symbol: str, kind: str) -> tuple[str, str]:
    s = str(symbol or "").strip().upper()
    k = str(kind or "auto").strip().lower()
    if k in ("cffex", "treasury", "commodity"):
        return k, s
    if s in ("IF", "IC", "IM", "IH") or re.match(r"^(IF|IC|IM|IH)\d{4}$", s):
        return "cffex", s
    if s in ("T", "TL", "TF", "TS") or re.match(r"^(TL|TF|TS|T)\d{4}$", s):
        return "treasury", s
    return "commodity", s


def _compute_ma(values: list[float | None], window: int) -> list[float | None]:
    out: list[float | None] = []
    acc = 0.0
    q: list[float] = []
    for v in values:
        if v is None or not np.isfinite(v):
            out.append(None)
            continue
        q.append(float(v))
        acc += float(v)
        if len(q) > window:
            acc -= q.pop(0)
        out.append(round(acc / len(q), 4) if len(q) >= min(window, 5) else None)
    return out


def _effective_trade_date_for_quote(kind: str, qdate: str, qtime: str) -> tuple[str, bool]:
    """判定实时盘口所属交易日及是否属于夜盘。
    国内商品期货 20:55–次日 03:00 夜盘属于下一交易日，绝不可覆盖当日日盘 K 线。
    """
    if kind != "commodity" or not qdate:
        return qdate, False
    t_str = (qtime or "").strip()
    try:
        d_obj = datetime.strptime(qdate[:10], "%Y-%m-%d").date()
    except ValueError:
        return qdate, False
    is_evening = t_str >= "20:55:00"
    is_early_am = bool(t_str) and t_str < "08:55:00"
    is_weekend = d_obj.weekday() >= 5
    if not (is_evening or is_early_am or is_weekend):
        return qdate[:10], False
    if is_evening:
        nxt = d_obj + timedelta(days=1)
    else:
        nxt = d_obj
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt.isoformat(), True


def load_derivatives_kline(
    symbol: str,
    kind: str = "auto",
    limit: int = 240,
    include_live: bool = True,
) -> dict[str, Any]:
    """加载股指 / 国债 / 30 品种商品期货 K 线（支持具体合约或品种主力连续，并自动拼接当日实时盘中 K 线）。"""
    k, sym = _infer_kind(symbol, kind)
    lim = max(20, min(int(limit or 240), 2500))
    bars: list[dict[str, Any]] = []
    active_contract = sym
    display_name = VARIETY_NAMES.get(sym, sym)
    variety_code = sym
    expiry_date: str | None = None

    if k == "cffex":
        if not CFFEX_PATH.is_file():
            raise FileNotFoundError(f"缺少中金所股指日线库：{CFFEX_PATH}")
        df = pd.read_parquet(CFFEX_PATH)
        df["trading_date_str"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        is_exact = bool(re.match(r"^(IF|IC|IM|IH)\d{4}$", sym))
        if is_exact:
            sub = df[df["symbol"].astype(str).str.upper() == sym].sort_values("trading_date_str")
            variety_code = sym[:2]
            display_name = f"{sym}（{VARIETY_NAMES.get(variety_code, variety_code)}）"
        else:
            variety_code = sym
            sub_v = df[df["variety"].astype(str).str.upper() == variety_code]
            sub = sub_v[sub_v["is_main"].fillna(False).astype(bool)].sort_values("trading_date_str")
            if sub.empty:
                sub = (
                    sub_v.sort_values(["trading_date_str", "open_interest"], ascending=[True, False])
                    .drop_duplicates("trading_date_str", keep="first")
                )
            display_name = f"{variety_code} 主力连续（{VARIETY_NAMES.get(variety_code, variety_code)}）"
        if not sub.empty:
            tail = sub.tail(lim)
            active_contract = str(tail.iloc[-1]["symbol"]).upper()
            exp_val = tail.iloc[-1].get("expiry_date")
            expiry_date = str(exp_val)[:10] if pd.notna(exp_val) else None
            for r in tail.itertuples(index=False):
                c = float(r.close) if pd.notna(r.close) else None
                if c is None or c <= 0:
                    continue
                op = float(r.open) if pd.notna(r.open) and float(r.open) > 0 else c
                hi = float(r.high) if pd.notna(r.high) and float(r.high) > 0 else max(op, c)
                lo = float(r.low) if pd.notna(r.low) and float(r.low) > 0 else min(op, c)
                bars.append({
                    "date": str(r.trading_date_str),
                    "contract": str(r.symbol).upper(),
                    "open": round(op, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(c, 2),
                    "settle": round(float(r.settle), 2) if pd.notna(r.settle) else None,
                    "volume": int(r.volume) if pd.notna(r.volume) else 0,
                    "oi": int(r.open_interest) if pd.notna(r.open_interest) else 0,
                    "spot_close": round(float(r.spot_close), 2) if pd.notna(r.spot_close) else None,
                    "basis_points": round(float(r.basis_points), 2) if pd.notna(r.basis_points) else None,
                    "ann_basis_pct": round(float(r.ann_basis_pct), 6) if pd.notna(r.ann_basis_pct) else None,
                })

    elif k == "treasury":
        if not TREASURY_PATH.is_file():
            raise FileNotFoundError(f"缺少中金所国债日线库：{TREASURY_PATH}")
        df = pd.read_parquet(TREASURY_PATH)
        df["trading_date_str"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        m_exact = re.match(r"^(TL|TF|TS|T)(\d{4})$", sym)
        if m_exact:
            variety_code = m_exact.group(1)
            sub = df[df["symbol"].astype(str).str.upper() == sym].sort_values("trading_date_str")
            display_name = f"{sym}（{VARIETY_NAMES.get(variety_code, variety_code)}）"
        else:
            variety_code = sym
            sub_v = df[df["variety"].astype(str).str.upper() == variety_code]
            sub = (
                sub_v.sort_values(["trading_date_str", "open_interest"], ascending=[True, False])
                .drop_duplicates("trading_date_str", keep="first")
                .sort_values("trading_date_str")
            )
            display_name = f"{variety_code} 主力连续（{VARIETY_NAMES.get(variety_code, variety_code)}）"
        if not sub.empty:
            tail = sub.tail(lim)
            active_contract = str(tail.iloc[-1]["symbol"]).upper()
            for r in tail.itertuples(index=False):
                c = float(r.close) if pd.notna(r.close) else None
                if c is None or c <= 0:
                    continue
                ps = float(r.prev_settle) if pd.notna(r.prev_settle) and float(r.prev_settle) > 0 else c
                bars.append({
                    "date": str(r.trading_date_str),
                    "contract": str(r.symbol).upper(),
                    "open": round(ps, 3),
                    "high": round(max(ps, c), 3),
                    "low": round(min(ps, c), 3),
                    "close": round(c, 3),
                    "settle": round(float(r.settle), 3) if pd.notna(r.settle) else None,
                    "volume": int(r.volume) if pd.notna(r.volume) else 0,
                    "oi": int(r.open_interest) if pd.notna(r.open_interest) else 0,
                })

    else:  # commodity
        if not COMMODITY_PATH.is_file():
            raise FileNotFoundError(f"缺少国内商品期货日线库：{COMMODITY_PATH}")
        df = pd.read_parquet(COMMODITY_PATH)
        df["trading_date_str"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        m_comm = re.match(r"^([A-Z]{1,2})(\d{3,4})$", sym)
        if m_comm:
            variety_code = m_comm.group(1)
            sub = df[df["contract"].astype(str).str.upper() == sym].sort_values("trading_date_str")
            display_name = f"{sym}（商品合约）"
        else:
            variety_code = sym
            sub_v = df[df["product"].astype(str).str.upper() == variety_code]
            sub = (
                sub_v.sort_values(["trading_date_str", "oi"], ascending=[True, False])
                .drop_duplicates("trading_date_str", keep="first")
                .sort_values("trading_date_str")
            )
            display_name = f"{variety_code} 主力连续（商品 CTA）"
        if not sub.empty:
            tail = sub.tail(lim)
            active_contract = str(tail.iloc[-1]["contract"]).upper()
            for r in tail.itertuples(index=False):
                c = float(r.close) if pd.notna(r.close) else None
                if c is None or c <= 0:
                    continue
                op = float(r.open) if pd.notna(r.open) and float(r.open) > 0 else c
                hi = float(r.high) if pd.notna(r.high) and float(r.high) > 0 else max(op, c)
                lo = float(r.low) if pd.notna(r.low) and float(r.low) > 0 else min(op, c)
                bars.append({
                    "date": str(r.trading_date_str),
                    "contract": str(r.contract).upper(),
                    "open": round(op, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(c, 2),
                    "settle": round(float(r.settle), 2) if pd.notna(r.settle) else None,
                    "volume": int(r.volume) if pd.notna(r.volume) else 0,
                    "oi": int(r.oi) if pd.notna(r.oi) else 0,
                })

    live_quote: dict[str, Any] | None = None
    live_spot: dict[str, Any] | None = None
    if include_live and active_contract:
        req_syms = [active_contract]
        spot_sina = VARIETY_TO_SPOT_SINA.get(variety_code) if k == "cffex" else None
        if spot_sina:
            req_syms.append(spot_sina)
        qmap = fetch_sina_futures_quotes(req_syms)
        live_quote = qmap.get(active_contract)
        live_spot = qmap.get(spot_sina) if spot_sina else None
        if live_quote and live_quote.get("name") and k == "commodity":
            display_name = f"{active_contract} · {live_quote['name']}"
        if live_quote and live_quote.get("quote_date"):
            raw_qdate = str(live_quote["quote_date"])[:10]
            raw_qtime = str(live_quote.get("quote_time") or "")
            eff_qdate, is_night = _effective_trade_date_for_quote(k, raw_qdate, raw_qtime)
            live_bar: dict[str, Any] = {
                "date": eff_qdate,
                "contract": active_contract,
                "open": round(float(live_quote["open"]), 3 if k == "treasury" else 2),
                "high": round(float(live_quote["high"]), 3 if k == "treasury" else 2),
                "low": round(float(live_quote["low"]), 3 if k == "treasury" else 2),
                "close": round(float(live_quote["last"]), 3 if k == "treasury" else 2),
                "settle": live_quote.get("settle"),
                "volume": int(live_quote.get("volume") or 0),
                "oi": int(live_quote.get("oi") or 0),
                "is_live": True,
                "is_night_session": is_night,
                "session_label": "夜盘" if is_night else "日盘",
                "quote_time": f"{raw_qdate} {raw_qtime}".strip(),
            }
            if k == "cffex" and live_spot and live_spot.get("last"):
                sp = float(live_spot["last"])
                bp = float(live_quote["last"]) - sp
                live_bar["spot_close"] = round(sp, 2)
                live_bar["basis_points"] = round(bp, 2)
                if expiry_date:
                    try:
                        dte = max((datetime.strptime(expiry_date, "%Y-%m-%d").date() - datetime.strptime(raw_qdate, "%Y-%m-%d").date()).days, 1)
                        live_bar["ann_basis_pct"] = round((bp / sp) * (365.0 / dte), 6)
                    except ValueError:
                        pass
            if bars and bars[-1]["date"] == eff_qdate and not is_night:
                bars[-1].update(live_bar)
            elif not bars or eff_qdate > bars[-1]["date"]:
                bars.append(live_bar)
                if len(bars) > lim:
                    bars = bars[-lim:]

    closes = [b["close"] for b in bars]
    ma20 = _compute_ma(closes, 20)
    ma60 = _compute_ma(closes, 60)
    for b, m20, m60 in zip(bars, ma20, ma60):
        b["ma20"] = m20
        b["ma60"] = m60

    return {
        "symbol": sym,
        "active_contract": active_contract,
        "variety": variety_code,
        "kind": k,
        "display_name": display_name,
        "expiry_date": expiry_date,
        "bar_count": len(bars),
        "live_quote": live_quote,
        "live_spot": live_spot,
        "bars": bars,
        "fetched_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
    }


def enrich_apex_plan_with_live_quotes(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """为全天候多引擎 `apex_cta_execution_plan` 补充实时合约价格、涨跌幅与实时报价时间（原对象不原地污染）。"""
    if not plan:
        return plan
    syms: list[str] = []
    t_sym = str(plan.get("treasury_t_contract") or "").strip().upper()
    if t_sym:
        syms.append(t_sym)
    for o in plan.get("cta_orders") or []:
        c = str(o.get("contract") or "").strip().upper()
        if c:
            syms.append(c)
    if not syms:
        return plan
    qmap = fetch_sina_futures_quotes(syms)
    out = dict(plan)
    if t_sym and t_sym in qmap:
        tq = qmap[t_sym]
        out["treasury_t_live_price"] = tq["last"]
        out["treasury_t_live_chg_pct"] = tq["change_pct"]
        out["treasury_t_live_time"] = f"{tq['quote_date']} {tq['quote_time']}".strip()
    orders_new = []
    latest_qt = ""
    for o in plan.get("cta_orders") or []:
        od = dict(o)
        c = str(o.get("contract") or "").strip().upper()
        q = qmap.get(c)
        if q:
            od["live_price"] = q["last"]
            od["live_change_pct"] = q["change_pct"]
            od["live_time"] = f"{q['quote_date']} {q['quote_time']}".strip()
            if od["live_time"] > latest_qt:
                latest_qt = od["live_time"]
        orders_new.append(od)
    out["cta_orders"] = orders_new
    out["live_quote_time"] = latest_qt or out.get("treasury_t_live_time") or ""
    return out


def archive_daily_derivatives_live_quotes() -> dict[str, Any]:
    """采集当前所有在市股指/国债/30品种商品主力合约实时快照并增量写入本地数据湖 parquet（幂等按日去重）。"""
    syms: set[str] = set(VARIETY_TO_SPOT_SINA.values())
    if CFFEX_PATH.is_file():
        df = pd.read_parquet(CFFEX_PATH, columns=["trading_date", "symbol"])
        latest = df["trading_date"].max()
        syms.update(df.loc[df["trading_date"] == latest, "symbol"].astype(str).str.upper().tolist())
    if TREASURY_PATH.is_file():
        df = pd.read_parquet(TREASURY_PATH, columns=["trading_date", "symbol"])
        latest = df["trading_date"].max()
        syms.update(df.loc[df["trading_date"] == latest, "symbol"].astype(str).str.upper().tolist())
    if COMMODITY_PATH.is_file():
        df = pd.read_parquet(COMMODITY_PATH, columns=["trading_date", "product", "contract", "oi"])
        latest = df["trading_date"].max()
        sub = df[df["trading_date"] == latest].sort_values("oi", ascending=False).drop_duplicates("product", keep="first")
        syms.update(sub["contract"].astype(str).str.upper().tolist())

    qmap = fetch_sina_futures_quotes(sorted(syms), ttl_sec=0.0, timeout_sec=6.0)
    if not qmap:
        return {"ok": False, "count": 0, "path": str(LIVE_QUOTE_ARCHIVE_PATH)}

    captured_at = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for sym, q in sorted(qmap.items()):
        rows.append({
            "quote_date": str(q.get("quote_date") or "")[:10],
            "symbol": sym,
            "kind": str(q.get("kind") or ""),
            "name": str(q.get("name") or ""),
            "open": q.get("open"),
            "high": q.get("high"),
            "low": q.get("low"),
            "last": q.get("last"),
            "prev_settle": q.get("prev_settle"),
            "prev_close": q.get("prev_close"),
            "change_pct": q.get("change_pct"),
            "volume": q.get("volume"),
            "oi": q.get("oi"),
            "quote_time": str(q.get("quote_time") or ""),
            "captured_at_bj": captured_at,
        })
    new_df = pd.DataFrame(rows)
    DERIV_STD_DIR.mkdir(parents=True, exist_ok=True)
    if LIVE_QUOTE_ARCHIVE_PATH.is_file():
        old_df = pd.read_parquet(LIVE_QUOTE_ARCHIVE_PATH)
        merged = pd.concat([old_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["quote_date", "symbol"], keep="last")
        merged = merged.sort_values(["quote_date", "symbol"]).reset_index(drop=True)
    else:
        merged = new_df.sort_values(["quote_date", "symbol"]).reset_index(drop=True)
    merged.to_parquet(LIVE_QUOTE_ARCHIVE_PATH, index=False)
    return {"ok": True, "count": len(new_df), "total_rows": len(merged), "path": str(LIVE_QUOTE_ARCHIVE_PATH)}
