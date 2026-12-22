"""个股详情页：系统的枢纽。任何地方点股票代码都到这里。

上半部分是 K 线（日 / 周 / 月，前复权 / 后复权 / 不复权，均线、成交量、MACD、九转序列、
规则信号、除权日、我的买卖点、叠加对比、K 线重放）；下半部分是分页签，各页签由各自的模块
往 kit.STOCK_PANELS 里登记、按需加载（/stock/{code}/panel/{key} 返回一段 HTML）。
"""
from __future__ import annotations

from contextlib import closing
import sqlite3
from datetime import date

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from invest.app import kit
from invest.modules.screening.alpha_rules import ALPHA_RULES
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB

router = APIRouter()
NAV = [dict(group="行情", title="个股详情", path="/stock", section="stock", order=10,
            icon='<path d="M4 2v12M4 5h-1.5v6H4M10 3v10M10 6H8.5v4H10M13.5 4v8"/>')]

COMMON_CODES = {"600036": "招商银行", "600941": "中国移动", "510300": "沪深300ETF"}
BOARD_LABELS = {"MAIN": "主板", "CHINEXT": "创业板", "STAR": "科创板", "BSE": "北交所", "ETF": "场内基金",
                "LOF": "场内基金", "REIT": "场内基金",
                "OTC_FUND": "按单位净值", "GOLD_ACCUM": "按上海金交所 Au99.99 克价"}

RULE_LABELS = {
    **{rid.split("@")[0]: meta["name"] for rid, meta in ALPHA_RULES.items()},
    "main_wave": "主升浪", "support_pullback": "缩量回踩", "trend_breakout": "趋势突破",
    "turtle_breakout": "海龟通道", "bottom_first_limit": "底部首板", "dragon_pullback": "龙回头",
    "oversold_reversal": "超跌反转", "value_dip": "价值低吸",
}
RULE_SHORT_LABELS = {
    **{rid.split("@")[0]: meta["short"] for rid, meta in ALPHA_RULES.items()},
    "main_wave": "主升", "support_pullback": "回踩", "trend_breakout": "突破",
    "turtle_breakout": "海龟", "bottom_first_limit": "首板", "dragon_pullback": "龙回",
    "oversold_reversal": "反转", "value_dip": "低吸",
}


def _rule_label(rule_id: str) -> str:
    return RULE_LABELS.get(rule_id) or RULE_LABELS.get(rule_id.split("@")[0], rule_id)


def _rule_short_label(rule_id: str) -> str:
    return RULE_SHORT_LABELS.get(rule_id) or RULE_SHORT_LABELS.get(rule_id.split("@")[0], _rule_label(rule_id))


@router.get("/api/search")
def api_search(q: str = ""):
    return kit.search_securities(q) if q.strip() else []


@router.get("/stock", response_class=HTMLResponse)
def stock_index(request: Request, q: str = "", account: str = ""):
    q = q.strip()
    if q:
        hit = kit.find_security(q)
        if hit:
            return RedirectResponse(kit.page_url(f"/stock/{hit['code']}", account=account), status_code=303)
    return kit.page(request, "stock_index.html", account, q=q, recent=_hot_codes(),
                    error=f"未找到与「{q}」匹配的证券，请检查代码或名称" if q else "")


def _hot_codes():
    """常用证券在前，再列最近扫描命中的证券，各代码只出现一次。"""
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        day = conn.execute("SELECT MAX(trading_date) FROM scan_candidate").fetchone()[0]
        ids = [r[0] for r in conn.execute(
            "SELECT DISTINCT security_id FROM scan_candidate WHERE trading_date=? ORDER BY security_id LIMIT 16", (day,))]
    table = kit.securities().set_index("security_id")
    codes = COMMON_CODES.copy()
    for i in ids:
        if i in table.index:
            codes.setdefault(table.at[i, "code"], table.at[i, "name"])
    return [{"code": code, "name": name} for code, name in codes.items()]


@router.get("/stock/{code}", response_class=HTMLResponse)
def stock_page(request: Request, code: str, account: str = "", kind: str = ""):
    want_kind = (kind or "").strip()
    sec = kit.find_security(code, want_kind or None)
    want_otc = want_kind.lower() in ("fund", "otc", "otc_fund")
    if (sec is None or (want_otc and sec["instrument_type"] != "OTC_FUND")) and code.isdigit() and len(code) == 6:
        # 场外基金第一次看：从全市场名录登记并拉历史净值
        from invest.modules.data import ensure_otc_fund, search_otc_fund
        if search_otc_fund(code, 1):
            ensure_otc_fund(code)
            sec = kit.find_security(code, "OTC_FUND" if want_otc else None)
    if sec is None:
        return kit.page(request, "stock_index.html", account, q=code, recent=_hot_codes(),
                        error=f"没找到 {code}")
    latest_bars = sorted(kit.DAILY_ROOT.glob("*.parquet"))[-2:] if kit.DAILY_ROOT.is_dir() else []
    bars = kit.cached_sig(
        ("bars", sec["security_id"], "none"),
        (kit.files_sig(latest_bars), kit.db_sig(BUSINESS_DB)),
        lambda: kit.daily_bars(sec["security_id"], adjust="none"),
    )
    head = _header(bars)
    off_exchange = sec["instrument_type"] in kit.OFF_EXCHANGE
    listed_fund = sec["instrument_type"] in kit.LISTED_FUND_DAILY
    panels = sorted((p for p in kit.STOCK_PANELS if not off_exchange or p["key"] in ("ai", "signals")),
                    key=lambda p: p.get("order", 50))
    return kit.page(request, "stock.html", account, sec=sec, head=head, panels=panels, off_exchange=off_exchange,
                    listed_fund=listed_fund,
                    board_label=BOARD_LABELS.get(sec["board"], sec["board"]),
                    INSTRUMENT={"STOCK": "股票", "ETF": "ETF", "LOF": "LOF", "REIT": "公募 REIT",
                                "OTC_FUND": "场外基金",
                                "GOLD_ACCUM": "积存金"}.get(sec["instrument_type"], sec["instrument_type"]))


def _header(bars):
    if bars.empty:
        return None
    last = bars.iloc[-1]
    previous_close = bars.iloc[-2].close if len(bars) > 1 else None
    year = bars[bars["trading_date"] >= date(last.trading_date.year - 1, last.trading_date.month,
                                             min(last.trading_date.day, 28))]
    return {"date": last.trading_date, "close": last.close, "open": last.open, "high": last.high,
            "low": last.low, "amount": last.amount, "volume": last.volume,
            "chg": last.close / previous_close - 1 if previous_close else None,
            "high52": year["high"].max(), "low52": year["low"].min(), "first": bars.iloc[0].trading_date}


# ---------------------------------------------------------------- K 线数据
def _ma(values, window):
    out = np.full(len(values), np.nan)
    if len(values) >= window:
        c = np.cumsum(np.insert(values, 0, 0.0))
        out[window - 1:] = (c[window:] - c[:-window]) / window
    return out


def _ema(values, span):
    alpha, out = 2 / (span + 1), np.empty(len(values))
    for i, v in enumerate(values):
        out[i] = v if i == 0 else alpha * v + (1 - alpha) * out[i - 1]
    return out


def _td_sequential(closes):
    """神奇九转（TD Setup）：收盘连续高于（低于）4 根前的收盘计数，数到 9 标出；返回每根的 (买计数, 卖计数)。"""
    up = np.zeros(len(closes), int)
    down = np.zeros(len(closes), int)
    for i in range(4, len(closes)):
        up[i] = up[i - 1] + 1 if closes[i] > closes[i - 4] else 0
        down[i] = down[i - 1] + 1 if closes[i] < closes[i - 4] else 0
        if up[i] > 9:
            up[i] = 1
        if down[i] > 9:
            down[i] = 1
    return up, down


def _signals(security_id):
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        rows = conn.execute("SELECT DISTINCT trading_date, rule_id FROM scan_candidate WHERE security_id=? "
                            "ORDER BY trading_date", (security_id,)).fetchall()
    return rows


def _fills(security_id, code: str | None = None):
    """合并展示旧账本 ledger_fill 与 18 套组合模拟盘 port_paper_fill 成交（标明所属组合）。"""
    rows = []
    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ledger_fill'").fetchone():
            rows.extend(conn.execute(
                "SELECT f.trading_date, f.side, f.qty, f.price, f.account_id, a.account_type "
                "FROM ledger_fill f JOIN ledger_account a USING(account_id) WHERE f.security_id=? "
                "ORDER BY f.trading_date", (security_id,),
            ).fetchall())
    if code is None:
        sec_rows = kit.securities()
        hit = sec_rows[sec_rows.security_id == security_id]
        code = str(hit.iloc[0]["code"]) if not hit.empty else None
    if code:
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='port_paper_fill'").fetchone():
                for day, side, qty, price, acc_id, acc_name in conn.execute(
                    "SELECT f.trading_date, f.side, f.qty, f.price, f.account_id, COALESCE(a.name, f.account_id) "
                    "FROM port_paper_fill f LEFT JOIN port_paper_account a USING(account_id) "
                    "WHERE f.code=? ORDER BY f.trading_date", (code,),
                ).fetchall():
                    rows.append((day, side, qty, price, f"{acc_name}（{acc_id}）", "PAPER"))
    rows.sort(key=lambda r: r[0])
    return rows


def _period_key(day: date, period: str) -> str:
    """把某天对到所在周期最后一个交易日之前的那根：周 / 月线上用周期标签匹配。"""
    if period == "W":
        y, w, _ = day.isocalendar()
        return f"{y}-W{w:02d}"
    if period == "M":
        return f"{day.year}-{day.month:02d}"
    return day.isoformat()


@router.get("/api/bars/{code}")
def api_bars(code: str, period: str = "D", adjust: str = "qfq", kind: str = ""):
    sec = kit.find_security(code, (kind or "").strip() or None)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    if sec["instrument_type"] in kit.LISTED_FUND_DAILY:
        adjust = "none"
    raw = kit.cached(("bars", sec["security_id"], adjust), 300,
                     lambda: kit.daily_bars(sec["security_id"], adjust=adjust))
    bars = kit.resample(raw, period)
    closes = bars["close"].to_numpy()
    dif = _ema(closes, 12) - _ema(closes, 26)
    dea = _ema(dif, 9)
    up, down = _td_sequential(closes)
    times = [d.isoformat() for d in bars["trading_date"]]
    key_to_time = {_period_key(d, period): t for d, t in zip(bars["trading_date"], times)}

    def to_time(day_text):
        return key_to_time.get(_period_key(date.fromisoformat(str(day_text)[:10]), period))

    signals = {}
    for day, rule in _signals(sec["security_id"]):
        t = to_time(day)
        if t:
            signals.setdefault(t, {})[_rule_short_label(rule)] = None
    time_idx = {t: i for i, t in enumerate(times)}
    markers = []
    last_label_idx = -99
    for t in sorted(signals):
        labels = list(signals[t])
        idx = time_idx.get(t, -99)
        if idx - last_label_idx < 8:
            text = ""
        else:
            text = labels[0] if len(labels) == 1 else f"{labels[0]}等{len(labels)}"
            last_label_idx = idx
        markers.append({"time": t, "kind": "signal", "text": text})
    for row in kit.actions_of(sec["security_id"]).itertuples():
        t = to_time(row.ex_date)
        if t:
            parts = []
            if row.action_type == "CASH_DIVIDEND" and row.cash_per_share:
                parts.append(f"派 {float(row.cash_per_share):.3f}")
            if row.action_type in ("BONUS_SHARE", "TRANSFER_SHARE") and row.ratio_per_share:
                parts.append(f"{'送' if row.action_type == 'BONUS_SHARE' else '转'} {float(row.ratio_per_share):.2f}")
            if row.action_type == "RIGHTS":
                parts.append("配股")
            if parts:
                markers.append({"time": t, "kind": "exdate", "text": "除权 " + " ".join(parts)})
    for day, side, qty, price, account, account_type in _fills(sec["security_id"], sec["code"]):
        t = to_time(day)
        if t:
            markers.append({"time": t, "kind": "buy" if side == "BUY" else "sell",
                            "text": f"{'买' if side == 'BUY' else '卖'} {qty} @ {float(price):.2f}"
                                    f"{'（模拟）' if account_type == 'PAPER' else ''}"})
    rows = []
    for i, t in enumerate(times):
        rows.append({"time": t, "open": round(bars.at[i, "open"], 4), "high": round(bars.at[i, "high"], 4),
                     "low": round(bars.at[i, "low"], 4), "close": round(bars.at[i, "close"], 4),
                     "volume": float(bars.at[i, "volume"]), "amount": float(bars.at[i, "amount"])})
    ma = {str(w): [None if np.isnan(v) else round(v, 4) for v in _ma(closes, w)] for w in (5, 10, 20, 60, 120, 250)}
    return {"code": sec["code"], "name": sec["name"], "period": period, "adjust": adjust, "bars": rows,
            "ma": ma, "macd": {"dif": np.round(dif, 4).tolist(), "dea": np.round(dea, 4).tolist(),
                               "hist": np.round((dif - dea) * 2, 4).tolist()},
            "td": {"up": up.tolist(), "down": down.tolist()}, "markers": markers}


# ---------------------------------------------------------------- 本页自带的两个页签
kit.STOCK_PANELS.append(dict(key="signals", title="信号与交易", order=90))


@router.get("/stock/{code}/panel/signals", response_class=HTMLResponse)
def panel_signals(request: Request, code: str):
    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    signals = {}
    for day, rule in _signals(sec["security_id"]):
        signals.setdefault(_rule_label(rule), []).append(day)
    return kit.fragment(request, "stock_panel_signals.html", sec=sec,
                        signals=sorted(signals.items(), key=lambda kv: kv[1][-1], reverse=True),
                        fills=_fills(sec["security_id"], sec["code"]))
