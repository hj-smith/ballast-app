"""事件与风险雷达的取数与判定：投资事件、负面公告、证伪条件、账户红线。

口径：
- 除权除息与财报披露日只取本地已入库的数据（`std/corporate_actions`、`std/disclosures`），
  日历上写明覆盖范围与缺口，不补造预约披露日、解禁批次这类本地没有的日期。
- 持仓快照复用持仓体检的成本、可卖与最近收盘价判定（`portfolio.checkup` 的同一口径），
  只省掉本页不显示的集中度与股息两段计算。
- 账户净值与回撤取规则模拟账户的 `sim_nav`；账本里的真实账户没有净值历史时给 None 并说明，
  不拿当日一个点充当历史峰值。
"""
from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
from operator import ge, gt, le, lt

from invest.modules.data.bars import load_daily
from invest.modules.data.disclosures import DISCLOSURES_ROOT, load_disclosures
from invest.modules.ledger import total_qty
from invest.modules.screening import load_actions
from invest.platform.runtime.paths import ACCOUNTS_DB

ZERO = Decimal("0")
DEFAULT_KEYWORDS = ("立案", "警示函", "监管函", "问询", "减持", "亏损", "下修", "诉讼", "冻结",
                    "退市", "ST", "违约", "质押")
OPERATORS = {"<": lt, "<=": le, ">": gt, ">=": ge}
KILL_STATES = {"TRIGGERED": "已触发", "NORMAL": "正常", "DUE": "已到期", "ARMED": "未到期",
               "UNKNOWN": "数据缺失"}
LIGHTS = {"RED": "红灯", "YELLOW": "黄灯", "GREEN": "绿灯", "UNKNOWN": "无法判定"}


# ---------------------------------------------------------------- 持仓与净值

def _holding(security_id: str, day: date, state) -> dict:
    """一只持仓的一行：成本、可卖、最近收盘、市值与浮盈（口径与持仓体检一致）。"""
    from invest.modules.portfolio.checkup import _cost, _latest_price, _security, _sellable

    security = _security(security_id, day)
    qty = total_qty(state, security_id)
    sellable, sellable_reason = _sellable(state, security_id, day)
    cost = _cost(state, security_id)
    price, price_date, price_reason = _latest_price(security, day)
    market_value = None if price is None else price * qty
    pnl = None if price is None or cost is None or not cost else market_value - cost
    return {"security_id": security_id, "code": security["code"], "name": security["name"],
            "qty": qty, "sellable": sellable, "sellable_reason": sellable_reason,
            "cost": cost, "cost_per_share": None if cost is None or not qty else cost / qty,
            "price": price, "price_date": price_date, "price_reason": price_reason,
            "market_value": market_value, "pnl": pnl,
            "pnl_pct": None if pnl is None else pnl / cost, "weight": None}


def positions(account_id: str, day: date) -> dict:
    """账户持仓快照：数量、成本、最新收盘、市值、浮盈、权重；缺价缺成本给 None 与原因。

    逐只查最近收盘价要读日线文件，std 日线在网络盘上按年分文件，串行读五只要一秒多；
    这几只互相独立，用线程并行读，冷启降到 0.2 秒上下（同一个规则、同一批文件，只是不排队）。
    """
    from invest.modules.portfolio.checkup import _load_state

    state = _load_state(account_id)
    security_ids = list(dict.fromkeys(lot.security_id for lot in state.lots if lot.qty_remaining))
    with ThreadPoolExecutor(max_workers=4) as pool:
        holdings = list(pool.map(lambda security_id: _holding(security_id, day, state), security_ids))
    valued = sum((item["market_value"] for item in holdings if item["market_value"] is not None), ZERO)
    unpriced = [item["code"] for item in holdings if item["market_value"] is None]
    if holdings and not unpriced:
        for item in holdings:
            item["weight"] = item["market_value"] / valued if valued else None
    total = None if unpriced else valued + state.cash
    return {"account_id": account_id, "day": day, "cash": state.cash, "holdings": holdings,
            "market_value": None if unpriced else valued, "unpriced": unpriced, "nav": total}


def nav_series(account_id: str) -> list[dict]:
    """规则模拟账户的日净值（sim_nav）；账本账户没有净值历史时返回空列表。"""
    from invest.modules.simulation import store as paper_store
    with paper_store.connect() as conn:
        row = conn.execute("SELECT run_id FROM strategy_account WHERE account_id=?",
                           (account_id,)).fetchone()
    if row is None:
        return []
    return [{"day": nav.trading_date, "nav": nav.nav, "cash": nav.cash,
             "stock_value": nav.stock_value} for nav in paper_store.load_nav(row[0])]


def drawdown_peak(series: list[dict]) -> dict:
    """净值序列的当前回撤与峰值：没有可用净值时三项都是 None。"""
    points = [item for item in series if item["nav"] is not None]
    if not points:
        return {"nav": None, "peak": None, "peak_day": None, "drawdown": None, "points": 0}
    peak = max(points, key=lambda item: item["nav"])
    return {"nav": points[-1]["nav"], "nav_day": points[-1]["day"], "peak": peak["nav"],
            "peak_day": peak["day"], "drawdown": points[-1]["nav"] / peak["nav"] - 1,
            "points": len(points)}


# ---------------------------------------------------------------- 投资事件日历

OPS = (
    ("CASH_DIVIDEND", "cash_per_share", "派 {:.2f} 元/10股"),
    ("BONUS_SHARE", "ratio_per_share", "送 {:.2f} 股/10股"),
    ("TRANSFER_SHARE", "ratio_per_share", "转 {:.2f} 股/10股"),
)


def _plain(value) -> float | None:
    """parquet 里的金额可能是 NaN，NaN 不等于自身，据此当缺失处理。"""
    return None if value is None or value != value else float(value)


def _to_date(value) -> date:
    return date.fromisoformat(str(value)[:10])


def _action_text(row) -> str:
    parts = []
    for action_type, column, template in OPS:
        amount = _plain(getattr(row, column))
        if row.action_type == action_type and amount is not None:
            parts.append(template.format(amount * 10))
    if row.action_type == "RIGHTS":
        parts.append("配股")
    return "、".join(parts)


def disclosure_days(start: date, end: date) -> list[date]:
    """std/disclosures 里实际有落盘的公告日（目录名 day=YYYY-MM-DD）。"""
    days = []
    for folder in sorted(DISCLOSURES_ROOT.glob("day=*")):
        one = date.fromisoformat(folder.name[4:])
        if start <= one <= end:
            days.append(one)
    return days


def event_feed(security_ids: list[str], start: date, end: date,
               names: dict[str, dict], custom: list[dict]) -> list[dict]:
    """start..end 的投资事件：除权除息（公司行动）、财报披露日（std 公告）、自定义事件。"""
    events = []
    wanted = set(security_ids)
    for security_id, frame in load_actions(start, end).items():
        if security_id not in wanted:
            continue
        item = names.get(security_id, {"code": security_id, "name": security_id})
        for row in frame.itertuples():
            if row.ex_date is None:
                continue
            events.append({"day": _to_date(row.ex_date), "kind": "除权除息", "security_id": security_id,
                           "code": item["code"], "name": item["name"],
                           "text": _action_text(row) or row.action_type,
                           "note": f"来源 {row.source}；除权参考价按交易所口径"})
    for one in disclosure_days(start, end):
        frame = load_disclosures(one)
        if frame.empty:
            continue
        for row in frame[frame["security_id"].isin(wanted)].itertuples():
            events.append({"day": one, "kind": "财报披露", "security_id": row.security_id,
                           "code": row.code, "name": row.name,
                           "text": f"{row.report_type}公告", "note": row.notice_kind})
    for item in custom:
        events.append({"day": item["event_date"], "kind": item["event_type"],
                       "security_id": item["security_id"],
                       "code": names.get(item["security_id"], {}).get("code", ""),
                       "name": names.get(item["security_id"], {}).get("name", ""),
                       "text": item["title"], "note": item["note"] or "自定义提醒",
                       "event_id": item["id"]})
    return sorted(events, key=lambda event: (event["day"], event["kind"]))


def month_grid(year: int, month: int, by_day: dict[date, list[dict]]) -> list[list[dict]]:
    """按周一到周日排的月历格子；每月之外的日期照常给出（页面淡化显示）。"""
    import calendar as calendar_module
    today = date.today()
    weeks = []
    for week in calendar_module.Calendar(firstweekday=0).monthdatescalendar(year, month):
        weeks.append([{"day": one, "in_month": one.month == month, "past": one < today,
                       "events": by_day.get(one, [])} for one in week])
    return weeks


def shift_month(year: int, month: int, step: int) -> tuple[int, int]:
    index = (year * 12 + month - 1) + step
    return index // 12, index % 12 + 1


def month_events(events: list[dict]) -> dict[date, list[dict]]:
    by_day: dict[date, list[dict]] = {}
    for event in events:
        by_day.setdefault(event["day"], []).append(event)
    return by_day


# ---------------------------------------------------------------- 负面公告雷达

def latest_disclosures(security_ids: list[str], days: list[date]) -> dict[str, dict]:
    """每只证券最近一次定期报告公告：日期、报告类型与公告类别（days 是有落盘数据的公告日）。"""
    wanted = set(security_ids)
    latest: dict[str, dict] = {}
    for one in days:
        frame = load_disclosures(one)
        if frame.empty:
            continue
        for row in frame[frame["security_id"].isin(wanted)].itertuples():
            current = latest.get(row.security_id)
            if current is None or one > current["day"]:
                latest[row.security_id] = {"day": one, "report_type": row.report_type,
                                          "notice_kind": row.notice_kind}
    return latest


def negative_announcements(days: list[date], keywords: list[str]) -> dict:
    """days 内 std/disclosures 的公告按负面关键词过滤。

    covered 是有落盘数据的日子；total 是这批日子里的公告条数，securities 是涉及的证券数，
    两者一起用来说明覆盖范围（空结果不等于没有负面）。
    """
    rows, covered, securities, total = [], [], set(), 0
    lowered = [(word, word.lower()) for word in keywords]
    for one in days:
        frame = load_disclosures(one)
        if frame.empty:
            continue
        covered.append(one)
        total += len(frame)
        securities.update(frame["security_id"].tolist())
        for row in frame.itertuples():
            title = str(row.title)
            hits = [word for word, low in lowered if low in title.lower()]
            if not hits:
                continue
            rows.append({"day": one, "security_id": row.security_id, "code": row.code,
                         "name": row.name, "title": title, "notice_kind": row.notice_kind,
                         "published_at": str(row.published_at)[:19], "source": row.source,
                         "url": row.url, "keywords": hits})
    return {"rows": rows, "covered": covered, "total": total, "securities": len(securities)}


# ---------------------------------------------------------------- 证伪条件核查

@lru_cache(maxsize=512)
def last_close(security_id: str, day: date) -> Decimal | None:
    bars = load_daily(security_id, day - timedelta(days=40), day)
    if bars.empty:
        return None
    return Decimal(str(float(bars["close"].iloc[-1])))


@lru_cache(maxsize=256)
def _snapshot_inputs(security_id: str) -> dict:
    """最近一次估值运行里与证伪条件相关的输入（每股收益、ROE、每股分红）。"""
    from invest.modules.valuation.store import load_latest_valuation
    run = load_latest_valuation(security_id)
    if run is None:
        return {}
    out = {}
    for key in ("eps", "roe_ttm", "dividend_ttm", "price"):
        item = run["inputs"].get(key)
        out[key] = item.get("value") if isinstance(item, dict) else None
    out["as_of"] = run["as_of"]
    return out


def field_value(field: str, security_id: str, day: date, holdings: dict[str, dict]) -> tuple:
    """取证伪条件要对照的当前值（单位与 KILL_FIELDS 一致）与口径说明。"""
    if field == "price":
        return last_close(security_id, day), "最新收盘价（未复权）"
    if field == "pnl_pct":
        item = holdings.get(security_id)
        value = None if item is None or item["pnl_pct"] is None else item["pnl_pct"] * 100
        return value, "持仓浮动盈亏（成本含买入费用）" if item else "该账户当前没有这只持仓"
    snapshot = _snapshot_inputs(security_id)
    if field == "pe_ttm":
        price, eps = last_close(security_id, day), snapshot.get("eps")
        return (None if price is None or not eps else price / eps,
                f"最新收盘 ÷ 估值快照每股收益TTM（{snapshot.get('as_of') or '无快照'}）")
    if field == "roe_ttm":
        roe = snapshot.get("roe_ttm")
        return (None if roe is None else roe * 100,
                f"估值快照 ROE TTM（{snapshot.get('as_of') or '无快照'}），财报期口径")
    if field == "dividend_yield":
        price, dividend = last_close(security_id, day), snapshot.get("dividend_ttm")
        return (None if price is None or dividend is None else dividend / price * 100,
                f"估值快照近12个月每股分红 ÷ 最新收盘（{snapshot.get('as_of') or '无快照'}）")
    return None, "未识别的条件字段"


def evaluate(rule: dict, day: date, holdings: dict[str, dict]) -> dict:
    """一条证伪条件的当前状态：量化条件实时对照，到期条件按到期日，纯文本条件留给人工复核。"""
    row = {"rule": rule, "value": None, "basis": None}
    if rule["field"] == "text" or rule["op"] == "due":
        if rule["due_date"] is None:
            row.update(state="ARMED", basis="纯文本条件，无到期日，需人工复核")
        else:
            days_left = (rule["due_date"] - day).days
            row.update(state="DUE" if days_left <= 0 else "ARMED",
                       basis=(f"已到复核日 {rule['due_date']}（{days_left} 天）" if days_left <= 0
                              else f"到期日 {rule['due_date']}，还有 {days_left} 天"))
        return row
    value, basis = field_value(rule["field"], rule["security_id"], day, holdings)
    row.update(value=value, basis=basis)
    if value is None or rule["value"] is None:
        row["state"] = "UNKNOWN"
        return row
    row["state"] = ("TRIGGERED" if OPERATORS[rule["op"]](Decimal(str(value)), rule["value"])
                    else "NORMAL")
    return row


def kill_checks(account_id: str, rules: list[dict], day: date, holdings: dict[str, dict]) -> list[dict]:
    return [evaluate(rule, day, holdings) for rule in rules]


def llm_conditions(account_id: str) -> dict:
    """模型最近一次给出的改主意条件：文本条件与结构化触发条件（来自 llm_daily_view）。"""
    from invest.modules.research.store import load_daily_views
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        row = conn.execute("SELECT MAX(day) FROM llm_daily_view WHERE account=?",
                           (account_id,)).fetchone()
    if row is None or row[0] is None:
        return {"day": None, "rows": []}
    rows = []
    for view in load_daily_views(account_id, row[0]):
        output = view["output"]
        rows.append({
            "security_id": view["security_id"],
            "verdict": output.get("verdict") or output.get("position") or "",
            "change_mind": output.get("change_mind") or "",
            "thresholds": output.get("suggested_thresholds") or [],
            "triggers": output.get("triggers") or [],
            "trigger_checks": view.get("trigger_checks") or []})
    return {"day": row[0], "rows": rows}


# ---------------------------------------------------------------- 账户红线

def _light(usage: Decimal | None) -> str:
    if usage is None:
        return "UNKNOWN"
    return "RED" if usage >= 1 else "YELLOW" if usage >= Decimal("0.8") else "GREEN"


def redline_status(account_id: str, snapshot: dict, config: dict, series: list[dict]) -> dict:
    """账户总回撤、单票硬止损、单票仓位上限的绿黄红状态。

    红线与状态都用百分数口径：回撤 -15 表示净值从峰值跌 15% 报警；使用率 = 当前值 / 红线。
    """
    peak = drawdown_peak(series)
    drawdown_pct = None if peak["drawdown"] is None else peak["drawdown"] * 100
    stop_loss = config["stop_loss"]
    cap = config["position_cap"]
    account_usage = (None if drawdown_pct is None or not config["max_drawdown"]
                     else drawdown_pct / config["max_drawdown"])
    rows = []
    for item in snapshot["holdings"]:
        pnl_pct = None if item["pnl_pct"] is None else item["pnl_pct"] * 100
        weight_pct = None if item["weight"] is None else item["weight"] * 100
        stop_usage = None if pnl_pct is None or not stop_loss else pnl_pct / stop_loss
        cap_usage = None if weight_pct is None or not cap else weight_pct / cap
        rows.append({**item, "pnl_pct_100": pnl_pct, "weight_100": weight_pct,
                     "stop_usage": stop_usage, "cap_usage": cap_usage,
                     "stop_usage_100": None if stop_usage is None else stop_usage * 100,
                     "cap_usage_100": None if cap_usage is None else cap_usage * 100,
                     "stop_light": _light(stop_usage), "cap_light": _light(cap_usage)})
    return {"config": config, "peak": peak, "drawdown_pct": drawdown_pct,
            "account_usage": account_usage,
            "account_usage_100": None if account_usage is None else account_usage * 100,
            "account_light": _light(account_usage), "rows": rows}
