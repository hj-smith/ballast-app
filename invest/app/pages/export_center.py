"""导出中心：13-01 一键导出干净 CSV / Excel 与正式研报（离线单文件 HTML）。

三件事：把能直接喂给 Excel 的表导干净（UTF-8 BOM、金额与比例保留原始精度）、把 17 条规则（9 实证 + 8 经典）的
最新候选与复盘台账一起打包、把一只股票或一个账户出一份脱离服务器也能打开的正式研报。
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from invest.app import kit
from invest.modules.data.index_bars import load_index_daily
from invest.modules.portfolio import advanced
from invest.modules.reporting import calendar_radar as radar
from invest.modules.reporting import exporter, store
from invest.modules.valuation import valuation_summary
from invest.platform.runtime.paths import BUSINESS_DB

router = APIRouter()
NAV = [dict(group="数据", title="导出中心", path="/export", section="export_center", order=30,
            icon='<path d="M8 2v7M5 6.2 8 9l3-2.8M3 11.5v1.8h10v-1.8"/>')]
STOCK_BARS = 120
NOTE_COMMON = (
    "行情为最近收盘价（未复权），估值与风险指标来自本机入库数据；缺数据的地方写“—”，不填 0。",
    "估值区间是研究口径的假设推演（见各方法假设），不是目标价承诺，也不构成投资建议。",
    "研报由 Ballast 本地工作台生成，可离线打开；不含任何外部接口调用，页内数字可回到工作台逐项复核。",
)


def _f(value, digits=2) -> str:
    return "—" if value is None else f"{float(value):,.{digits}f}"


def _p(value, digits=2) -> str:
    return "—" if value is None else f"{float(value) * 100:.{digits}f}%"


def _positions(account, day):
    if not account:
        return {"account_id": None, "day": day, "cash": radar.ZERO, "holdings": [],
                "market_value": None, "unpriced": [], "nav": None}
    return kit.cached(("radar-positions", account, day), 120, lambda: radar.positions(account, day))


def _candidates():
    found = exporter.candidate_groups()
    return found["day"], found["groups"]


def _valuation_rows(holds):
    rows = []
    for item in holds:
        summary = valuation_summary(item["security_id"]) if item["price"] is not None else None
        rows.append({**item, "summary": summary})
    return rows


def _holdings_header():
    return ["代码", "名称", "数量", "可卖", "成本价", "最新收盘", "市值", "浮动盈亏", "盈亏比例", "仓位",
            "模型价值下沿", "模型价值上沿", "现价位置", "估值状态", "价格日期"]


def _holdings_values(row):
    summary = row["summary"] or {}
    return [row["code"], row["name"], row["qty"], row["sellable"], row["cost_per_share"], row["price"],
            row["market_value"], row["pnl"], row["pnl_pct"], row["weight"], summary.get("value_low"),
            summary.get("value_high"), summary.get("price_position"), summary.get("status"),
            row["price_date"]]


def _pick_export_account(account: str = "") -> str:
    """保留 ALL_REAL 全部实盘合并导出，不再被 store.pick_account 静默掉回单户。"""
    if (account or "").strip() == "ALL_REAL":
        return "ALL_REAL"
    return store.pick_account(account or None)


def _real_account_ids() -> list[str]:
    return [row[0] for row in advanced.list_accounts()[0] if row[1] == "REAL"]


def _tag_rows(account):
    if account == "ALL_REAL":
        stats = []
        for aid in _real_account_ids():
            stats.extend(store.setup_stats(aid))
    else:
        stats = store.setup_stats(account) if account else []
    return ["模式标签", "回合数", "已平仓", "盈利笔数", "胜率", "平均收益率", "合计盈亏", "平均盈利",
            "平均亏损", "盈亏比", "平均持有天数"], [
        [row["tag"], row["count"], row["closed"], row["wins"], row["win_rate"], row["avg_ret"],
         row["total_pnl"], row["avg_win"], row["avg_loss"], row["payoff"], row["avg_days"]] for row in stats]


def _card_records(account="", limit=None):
    sql = ("SELECT day, account, market_note, trade_review, discipline, plan, watch_codes, updated_at "
           "FROM daily_review_card")
    params = []
    if account and account != "ALL_REAL":
        sql += " WHERE account=?"
        params.append(account)
    sql += " ORDER BY day DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    store.ensure_tables()
    with store.connect() as conn:
        return conn.execute(sql, params).fetchall()


def _card_rows(account="", limit=None):
    header = ["交易日", "账户", "今日大盘定性", "持仓操作得失", "纪律分", "次日作战计划", "关注代码", "更新时间"]
    return header, _card_records(account, limit)


@router.get("/export", response_class=HTMLResponse)
def export_page(request: Request, account: str = ""):
    day = kit.today()
    account = _pick_export_account(account)
    snapshot = _positions(account, day)
    scan_day, groups = _candidates()
    names = store.names(day)
    cards = store.review_cards(1)
    with store.connect() as conn:
        card_count = conn.execute("SELECT COUNT(*) FROM daily_review_card").fetchone()[0]
        memo_count = conn.execute("SELECT COUNT(*) FROM research_memo").fetchone()[0]
    if account == "ALL_REAL":
        tags = [t for aid in _real_account_ids() for t in store.setup_stats(aid)]
    else:
        tags = store.setup_stats(account) if account else []
    picks = [{"code": item["code"], "name": item["name"]} for item in snapshot["holdings"]]
    if account and account != "ALL_REAL":
        picks += [{"code": names.get(item["security_id"], {}).get("code", ""),
                   "name": names.get(item["security_id"], {}).get("name", "")}
                  for item in store.watchlist(account)]
    elif account == "ALL_REAL":
        seen_c = {p["code"] for p in picks}
        for aid in _real_account_ids():
            for item in store.watchlist(aid):
                c = names.get(item["security_id"], {}).get("code", "")
                if c and c not in seen_c:
                    seen_c.add(c)
                    picks.append({"code": c, "name": names.get(item["security_id"], {}).get("name", "")})
    return kit.page(request, "export_center.html", account,
                    day=day, snapshot=snapshot, scan_day=scan_day,
                    scan_counts=[(group["label"], len(group["rows"])) for group in groups],
                    scan_total=sum(len(group["rows"]) for group in groups),
                    card_count=card_count, last_card=cards[0] if cards else None,
                    tag_count=len(tags), memo_count=memo_count, picks=picks)


@router.get("/export/holdings.csv")
def holdings_csv(account: str = ""):
    day = kit.today()
    account = _pick_export_account(account)
    snapshot = _positions(account, day)
    rows = [_holdings_values(row) for row in _valuation_rows(snapshot["holdings"])]
    return exporter.csv_response(_holdings_header(), rows, f"持仓与估值_{account}_{day}.csv")


@router.get("/export/candidates.csv")
def candidates_csv():
    day, groups = _candidates()
    header = ["规则", "交易日", "代码", "名称", "收盘", "当日涨幅", "成交额", "命中条件", "模型评级"]
    rows = []
    for group in groups:
        for row in group["rows"]:
            rows.append([group["label"], day, row["code"], row["name"], row["close"], row["chg"],
                         row["amount"], "；".join(row["hits"]), row["rating"]])
    return exporter.csv_response(header, rows, f"规则候选清单_{day}.csv")


@router.get("/export/journal.csv")
def journal_csv(account: str = ""):
    header, rows = _card_rows(account)
    return exporter.csv_response(header, rows, "复盘日记.csv")


@router.get("/export/tags.csv")
def tags_csv(account: str = ""):
    account = _pick_export_account(account)
    header, rows = _tag_rows(account)
    return exporter.csv_response(header, rows, "交易标签台账.csv")


@router.get("/export/trades.csv")
def trades_csv(account: str = ""):
    """成交回合台账：每个买入批次及其平仓，盈亏与收益率都算好，方便在 Excel 里透视。"""
    account = _pick_export_account(account)
    names = store.names(kit.today())
    header = ["买入成交编号", "代码", "名称", "买入日", "卖出日", "买入数量", "已平仓数量", "买入成本",
              "已平仓成本", "已实现盈亏", "收益率", "状态", "模式标签"]
    aids = _real_account_ids() if account == "ALL_REAL" else ([account] if account else [])
    rows = []
    for aid in aids:
        tags = store.setup_tags(aid)
        for trip in store.round_trips(aid)["trips"]:
            item = names.get(trip["security_id"], {})
            rows.append([trip["entry_fill"], item.get("code", trip["security_id"]), item.get("name"),
                         trip["entry_date"], trip["exit_date"], trip["qty"], trip["closed_qty"],
                         trip["cost"], trip["cost_closed"], trip["pnl"], trip["ret"], trip["state"],
                         tags.get(trip["entry_fill"], {}).get("tag")])
    return exporter.csv_response(header, rows, f"成交回合台账_{account}.csv")


@router.get("/export/holdings.xlsx")
def holdings_xlsx(account: str = ""):
    account = _pick_export_account(account)
    card_header, card_rows = _card_rows(account)
    day = kit.today()
    snapshot = _positions(account, day)
    rows = [_holdings_values(row) for row in _valuation_rows(snapshot["holdings"])]
    _, groups = _candidates()
    candidate_rows = []
    for group in groups:
        for row in group["rows"]:
            candidate_rows.append([group["label"], row["code"], row["name"], row["close"], row["chg"],
                                   row["amount"], "；".join(row["hits"]), row["rating"]])
    tag_header, tag_rows = _tag_rows(account)
    sheets = [
        {"title": "账户汇总", "header": ["账户", "估值日", "现金", "持仓市值", "净值", "持仓只数", "缺价只数"],
         "rows": [[account, day, snapshot["cash"], snapshot["market_value"], snapshot["nav"],
                   len(snapshot["holdings"]), len(snapshot["unpriced"])]]},
        {"title": "持仓与估值", "header": _holdings_header(), "rows": rows},
        {"title": "规则候选清单", "header": ["规则", "代码", "名称", "收盘", "当日涨幅", "成交额", "命中条件", "模型评级"],
         "rows": candidate_rows},
        {"title": "复盘日记", "header": card_header, "rows": card_rows},
        {"title": "交易标签", "header": tag_header, "rows": tag_rows},
    ]
    return exporter.xlsx_response(sheets, f"投资台账_{account}_{day}.xlsx")


def _market_line(day):
    frame = load_index_daily("000300", day - timedelta(days=400), day).sort_values("trading_date")
    if frame.empty:
        return None
    last = frame.iloc[-1]
    previous = frame.iloc[-2] if len(frame) > 1 else last
    year = frame[frame["trading_date"] >= last["trading_date"] - timedelta(days=365)]
    return {"day": last["trading_date"], "close": last["close"],
            "chg": last["close"] / previous["close"] - 1 if previous["close"] else None,
            "high52": year["high"].max(), "low52": year["low"].min()}


@router.get("/export/report.html", response_class=HTMLResponse)
def account_report(account: str = ""):
    day = kit.today()
    account = _pick_export_account(account)
    snapshot = _positions(account, day)
    valued = _valuation_rows(snapshot["holdings"])
    scan_day, groups = _candidates()
    card_header, card_rows = _card_rows(account, limit=10)
    tag_header, tag_rows = _tag_rows(account)
    market = _market_line(day)
    holds_rows = [[row["code"], row["name"], f"{row['qty']:,}", _f(row["cost_per_share"], 3),
                   _f(row["price"], 3), _f(row["market_value"]), _f(row["pnl"]), _p(row["pnl_pct"]),
                   _p(row["weight"]), _f((row["summary"] or {}).get("value_low")),
                   _f((row["summary"] or {}).get("value_high")),
                   (row["summary"] or {}).get("price_position") or "—"] for row in valued]
    candidate_rows = [[group["label"], row["code"], row["name"], _f(row["close"], 3), _p(row["chg"]),
                       "；".join(row["hits"])] for group in groups for row in group["rows"]]
    sections = [
        {"title": "账户概览", "intro": f"{account} · 估值日 {day} · 数字来自账本与本地行情",
         "kpis": [("现金", _f(snapshot["cash"])), ("持仓市值", _f(snapshot["market_value"])),
                  ("净值", _f(snapshot["nav"])), ("持仓只数", len(snapshot["holdings"])),
                  ("沪深 300", "—" if market is None else _f(market["close"])),
                  ("沪深 300 当日", "—" if market is None else _p(market["chg"]))]},
        {"title": "持仓与估值", "intro": "成本含买入费用；模型价值区间只对已完成估值运行的证券给出",
         "table": {"head": ["代码", "名称", "数量", "成本价", "最新收盘", "市值", "浮动盈亏", "盈亏比例",
                            "仓位", "价值下沿", "价值上沿", "现价位置"],
                   "rows": holds_rows, "left": 2},
         "empty": "这个账户当前没有持仓。"},
        {"title": f"全部规则最新候选（{scan_day}）",
         "intro": "命中条件是规则当时的可解释条件，不代表现在仍然成立",
         "table": {"head": ["规则", "代码", "名称", "收盘", "当日涨幅", "命中条件"],
                   "rows": candidate_rows, "left": 2, "wrap": [5]},
         "empty": "最近一次扫描没有候选。"},
        {"title": "交易标签胜率与盈亏比", "intro": "只用已平仓回合算胜率",
         "table": {"head": tag_header, "rows": [[row[0], row[1], row[2], row[3], _p(row[4], 1),
                                                 _p(row[5]), _f(row[6]), _f(row[7]), _f(row[8]),
                                                 _f(row[9]), _f(row[10], 1)] for row in tag_rows],
                   "left": 1},
         "empty": "还没有成交回合。"},
        {"title": "最近复盘卡", "intro": "每天收盘后写下的定性与次日计划",
         "table": {"head": card_header, "rows": card_rows, "left": 1, "wrap": [2, 3, 5]},
         "empty": "还没有复盘卡。"},
    ]
    label = f"{account[-8:]}（模拟）" if account and account.startswith("SIM:") else (account or "账户")
    html = exporter.report_html(f"{label} 账户研报", f"估值日 {day} · 持仓 {len(snapshot['holdings'])} 只",
                                sections, list(NOTE_COMMON), datetime.now(kit.BJ))
    return exporter.html_response(html)


@router.get("/export/stock/{code}.html", response_class=HTMLResponse)
@router.get("/export/stock/{code}", response_class=HTMLResponse)
def stock_report(code: str, account: str = ""):
    day = kit.today()
    code = code.removesuffix(".html")
    security = kit.find_security(code)
    if security is None:
        raise HTTPException(404, f"未找到证券「{code}」")
    bars = kit.daily_bars(security["security_id"], adjust="none")
    points = [(row.trading_date, float(row.close)) for row in bars.tail(STOCK_BARS).itertuples()]
    quote = None
    if not bars.empty:
        last = bars.iloc[-1]
        previous = bars.iloc[-2] if len(bars) > 1 else last
        year = bars[bars["trading_date"] >= last["trading_date"] - timedelta(days=365)]
        quote = {"day": last["trading_date"], "close": last["close"], "open": last["open"],
                 "high": last["high"], "low": last["low"],
                 "chg": last["close"] / previous["close"] - 1 if previous["close"] else None,
                 "high52": year["high"].max(), "low52": year["low"].min()}
    summary = valuation_summary(security["security_id"])
    memos = store.memos(security["security_id"])
    signals = _signals(security["security_id"])
    holder = store.pick_account(account or None)
    fills = [fill for fill in (store.fills(holder) if holder else [])
             if fill["security_id"] == security["security_id"]]
    valuation_kpis = [("模型价值下沿", _f(summary.get("value_low"))),
                      ("模型价值上沿", _f(summary.get("value_high"))),
                      ("现价位置", summary.get("price_position") or "—"),
                      ("估值状态", summary.get("status")),
                      ("隐含长期 ROE", _p(summary.get("implied_roe"))),
                      ("隐含未来增长", _p(summary.get("implied_growth")))]
    sections = [
        {"title": "行情", "intro": f"{quote['day']} 收盘（未复权）" if quote else "日线库里没有这只证券的行情",
         "kpis": [("最新收盘", "—" if quote is None else _f(quote["close"], 3)),
                  ("当日涨跌", "—" if quote is None else _p(quote["chg"])),
                  ("一年最高", "—" if quote is None else _f(quote["high52"])),
                  ("一年最低", "—" if quote is None else _f(quote["low52"]))],
         "chart": exporter.svg_line(points)},
        {"title": "估值", "intro": summary.get("assumptions") or summary.get("reason") or "",
         "kpis": valuation_kpis,
         "empty": "这只证券还没有落库的估值运行。"},
        {"title": "规则信号与我的成交", "intro": "信号来自选股扫描的命中记录，成交来自账本",
         "table": {"head": ["日期", "类型", "内容"], "left": 1,
                   "rows": [[item["day"], item["rule"], item["kind"]] for item in signals] +
                           [[fill["trading_date"], "我的成交",
                             f"{'买' if fill['side'] == 'BUY' else '卖'} {fill['qty']} 股 @ {_f(fill['price'], 3)}"]
                            for fill in fills]},
         "empty": "扫描信号与成交都还没有。"},
        {"title": "投研备忘录版本", "intro": "按标的追加，旧版保留；当时现价与时间戳是写的时候的现场",
         "table": {"head": ["版本", "写于", "当时现价", "目标价", "核心逻辑", "风险点"], "left": 1, "wrap": [4, 5],
                   "rows": [[f"v{item['version']}", item["created_at"], _f(item["price_at"], 3),
                             _f(item["target_price"]), item["core_logic"], item["risks"] or "—"]
                            for item in memos]},
         "empty": "还没有为这只股票写过备忘录。"},
    ]
    html = exporter.report_html(f"{security['name']}（{security['code']}）投研简报",
                                f"生成日 {day} · 行情 {quote['day'] if quote else '无'} · 本地数据",
                                sections, list(NOTE_COMMON), datetime.now(kit.BJ))
    return exporter.html_response(html)


def _signals(security_id: str, limit: int = 20) -> list[dict]:
    """这只证券最近的规则命中记录（选股扫描），最新在前。"""
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        rows = conn.execute("SELECT trading_date, rule_id FROM scan_candidate WHERE security_id=? "
                            "GROUP BY trading_date, rule_id ORDER BY trading_date DESC LIMIT ?",
                            (security_id, limit)).fetchall()
    labels = exporter.rule_labels()
    return [{"day": day, "rule": labels.get(rule_id) or labels.get(f"{rule_id}@1", rule_id), "kind": rule_id}
            for day, rule_id in rows]
