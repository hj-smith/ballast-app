"""事件与风险雷达：04-06 投资事件日历、10-02 负面公告雷达、10-03 证伪条件核查、10-04 红线监控。

一屏之内按"会不会让我今天改变动作"排序：事件日历看未来 30 天要做什么，公告雷达看持仓有没有
突发负面，证伪条件看买入论点是否已经被推翻，红线看账户与单票有没有越过自己定的线。
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from invest.app import kit
from invest.modules.data import live_risk_radars
from invest.modules.research import ai_prediction_ledger as apl
from invest.modules.reporting import calendar_radar as radar
from invest.modules.reporting import open_tools, store
from invest.modules.portfolio.checkup import PRICE_LOOKBACK_DAYS
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB, SEED_ROOT, STD_ROOT

router = APIRouter()
NAV = [dict(group="线 1 · 持仓", title="日历与雷达", path="/calendar", section="calendar_radar", order=60,
            icon='<path d="M3 3.5h10v9H3zM3 6.5h10M5.5 2v3M10.5 2v3"/>')]
WINDOW_DAYS = 30
RADAR_LIMIT = 80
PERIODIC_TITLE = ("年度报告", "半年度报告", "季度报告", "年报", "半年报", "季报")
GROUP_ORDER = {"持仓": 0, "关注池": 1, "其他": 2}
ZERO = Decimal("0")


def _empty_snapshot(account, day) -> dict:
    return {"account_id": account, "day": day, "cash": ZERO, "holdings": [], "market_value": None,
            "unpriced": [], "nav": None}


def _calendar_account(account: str = ""):
    if str(account or "").strip() in ("ALL", "ALL_REAL"):
        return "ALL_REAL"
    return kit.cached_sig(
        "calendar-account", (account, kit.db_sig(ACCOUNTS_DB)), lambda: store.pick_account(account or None),
    )


def _snapshot(account, day) -> dict:
    if not account:
        return _empty_snapshot(None, day)
    if account == "ALL_REAL":
        from invest.modules.portfolio import advanced as _adv
        real_accts = [aid for aid, kind, _, _ in _adv.list_accounts()[0] if kind == "REAL"]
        if not real_accts:
            return _empty_snapshot("ALL_REAL", day)
        merged_h: dict[str, dict] = {}
        total_cash = ZERO
        total_mv = ZERO
        for aid in real_accts:
            snap = _snapshot(aid, day)
            total_cash += snap.get("cash") or ZERO
            if snap.get("market_value") is not None:
                total_mv += snap["market_value"]
            for item in snap.get("holdings") or []:
                sid = item["security_id"]
                if sid not in merged_h:
                    merged_h[sid] = dict(item)
                else:
                    merged_h[sid]["qty"] = (merged_h[sid].get("qty") or ZERO) + (item.get("qty") or ZERO)
                    if item.get("market_value") is not None:
                        merged_h[sid]["market_value"] = (merged_h[sid].get("market_value") or ZERO) + item["market_value"]
        return {
            "account_id": "ALL_REAL",
            "day": day,
            "cash": total_cash,
            "holdings": list(merged_h.values()),
            "market_value": total_mv,
            "unpriced": [],
            "nav": total_cash + total_mv,
        }
    files = kit.daily_partitions(day - timedelta(days=PRICE_LOOKBACK_DAYS), day)
    sig = (account, day, kit.db_sig(ACCOUNTS_DB), kit.file_sig(kit.STD_SECURITIES_PATH),
           kit.file_sig(SEED_ROOT / "A股交易规则种子.csv"), kit.files_sig(files))
    return kit.cached_sig("calendar-positions", sig, lambda: radar.positions(account, day))


def _announcement_radar(day, held, keywords):
    days = radar.disclosure_days(day - timedelta(days=WINDOW_DAYS), day)
    files = [path for one in days
             for path in sorted((radar.DISCLOSURES_ROOT / f"day={one.isoformat()}").glob("*.parquet"))]
    sig = (tuple(days), tuple(held), tuple(keywords), kit.files_sig(files))

    def build():
        rows, covered, securities, total = [], [], set(), 0
        reports = {}
        wanted = set(held)
        lowered = [(word, word.lower()) for word in keywords]
        for one in days:
            frame = radar.load_disclosures(one)
            if frame.empty:
                continue
            covered.append(one)
            total += len(frame)
            securities.update(frame["security_id"].tolist())
            for row in frame.itertuples():
                current = reports.get(row.security_id)
                if row.security_id in wanted and (current is None or one > current["day"]):
                    reports[row.security_id] = {"day": one, "report_type": row.report_type,
                                                "notice_kind": row.notice_kind}
                title = str(row.title)
                lower = title.lower()
                hits = [word for word, needle in lowered if needle in lower]
                if hits:
                    rows.append({"day": one, "security_id": row.security_id, "code": row.code,
                                 "name": row.name, "title": title, "notice_kind": row.notice_kind,
                                 "published_at": str(row.published_at)[:19], "source": row.source,
                                 "url": row.url, "keywords": hits})
        return {"rows": rows, "covered": covered, "total": total, "securities": len(securities)}, reports

    return kit.cached_sig("calendar-announcements", sig, build)


def _calendar_events(ids, start, end, names, custom):
    days = radar.disclosure_days(start, end)
    disclosures = [path for one in days
                   for path in sorted((radar.DISCLOSURES_ROOT / f"day={one.isoformat()}").glob("*.parquet"))]
    sig = (start, end, tuple(ids), kit.file_sig(kit.STD_SECURITIES_PATH),
           kit.file_sig(STD_ROOT / "corporate_actions" / "corporate_actions.parquet"),
           kit.files_sig(disclosures), custom)
    return kit.cached_sig("calendar-events", sig, lambda: radar.event_feed(ids, start, end, names, custom))


def _live_quant_radars(picks: list[dict]) -> dict:
    """缓存严格 PIT 财报营运资金法证雷达与 15:00 因果全量公告事件雷达。"""
    pick_sig = tuple(sorted((p["code"], p["name"]) for p in picks))
    ann_dir = STD_ROOT / "announcements"
    ann_files = sorted(ann_dir.glob("*.parquet"))[-30:] if ann_dir.is_dir() else []
    fin_dir = STD_ROOT / "financials"
    fin_files = sorted(fin_dir.glob("year=*/financials.parquet"))[-2:] if fin_dir.is_dir() else []
    sig = (live_risk_radars.radar_clock(), pick_sig, kit.files_sig(ann_files), kit.files_sig(fin_files))
    return kit.cached_sig(
        "calendar-live-quant-radars",
        sig,
        lambda: {
            "wc": live_risk_radars.build_working_capital_forensic_radar(picks=picks),
            "ann": live_risk_radars.build_announcement_event_radar(picks=picks),
        },
    )


def _back(account, **params) -> RedirectResponse:
    return RedirectResponse(kit.page_url("/calendar", account=account, **params), status_code=303)


@router.get("/calendar", response_class=HTMLResponse)
@router.get("/radar", response_class=HTMLResponse)
def calendar_page(request: Request, account: str = "", month: str = "", done: str = "", error: str = ""):
    day = kit.today()
    account = _calendar_account(account)
    snapshot = _snapshot(account, day)
    names = kit.cached_sig(
        "calendar-names", kit.file_sig(kit.STD_SECURITIES_PATH),
        lambda: kit.securities().set_index("security_id")[["code", "name"]].to_dict("index"),
    )
    held = [item["security_id"] for item in snapshot["holdings"]]
    own = store.watchlist(account) if account else []
    # 关注池 = 账户自己的 + 账户/全局关联的开放接口导入池（同一证券只留账户自己的那条）
    own_ids = {item["security_id"] for item in own}
    shared = [{"security_id": row["security_id"], "note": f"导入池「{row['pool']}」", "created_at": None, "shared": True}
              for row in open_tools.linked_watch(account or open_tools.GLOBAL_ACCOUNT) if row["security_id"] not in own_ids]
    watch = own + shared
    watch_ids = [item["security_id"] for item in watch]
    year, month_number = (int(month[:4]), int(month[5:7])) if len(month) == 7 else (day.year, day.month)

    first = date(year, month_number, 1)
    last = date(year + (month_number == 12), month_number % 12 + 1, 1) - timedelta(days=1)
    window_end = day + timedelta(days=WINDOW_DAYS)
    start, end = min(first, day), max(last, window_end)
    custom = store.calendar_events(account, start, end) if account else []
    events = _calendar_events(held + watch_ids, start, end, names, custom)
    by_day = radar.month_events(events)
    timeline = [event for event in events if day <= event["day"] <= window_end]

    # 负面公告雷达
    keywords = [*radar.DEFAULT_KEYWORDS, *store.radar_keywords()]
    found, latest_reports = _announcement_radar(day, held, keywords)
    marks = store.radar_marks(account) if account else {}
    held_ids, watch_set = set(held), set(watch_ids)
    notices = []
    # ST 公司发的定期报告标题里都带 ST，只命中“ST”一词且是定期报告的不算负面公告
    for row in (r for r in found["rows"] if r["keywords"] != ["ST"] or not any(w in r["title"] for w in PERIODIC_TITLE)):
        group = "持仓" if row["security_id"] in held_ids else "关注池" if row["security_id"] in watch_set else "其他"
        key = store.notice_key(row["source"], row["security_id"], row["published_at"], row["title"])
        notices.append({**row, "group": group, "notice_key": key, "mark": marks.get(key)})
    notices.sort(key=lambda row: (GROUP_ORDER[row["group"]], row["mark"] is not None, -row["day"].toordinal()))

    # 严格 PIT 财报营运资金法证雷达 + 15:00 因果日频全量公告事件雷达（覆盖持仓与关注池）
    radar_picks = []
    seen_codes: set[str] = set()
    for sid in [*held, *watch_ids]:
        info = names.get(sid) or {}
        code = str(info.get("code") or "").split(".")[0]
        if len(code) == 6 and code.isdigit() and code not in seen_codes:
            seen_codes.add(code)
            radar_picks.append({"code": code, "name": str(info.get("name") or "")})
    quant_radars = _live_quant_radars(radar_picks)
    live_radars = kit.cached(
        f"calendar-live-radars:{tuple(sorted(p['code'] for p in radar_picks))}",
        120,
        lambda: live_risk_radars.build_all_live_radars(picks=radar_picks),
    )
    ai_ledger = kit.cached("calendar-ai-ledger", 120, apl.summarize_ai_ledger)

    # 证伪条件与红线
    rules = store.kill_switch_rules(account) if account else []
    holdings_map = {item["security_id"]: item for item in snapshot["holdings"]}
    checks = radar.kill_checks(account, rules, day, holdings_map) if account else []
    config = store.redline(account) if account else {"max_drawdown": None, "stop_loss": None,
                                                     "position_cap": None, "updated_at": None}
    series = radar.nav_series(account) if account else []
    status = radar.redline_status(account, snapshot, config, series)
    red = sum(1 for row in checks if row["state"] == "TRIGGERED")
    red += sum(1 for row in status["rows"] if "RED" in (row["stop_light"], row["cap_light"]))
    red += status["account_light"] == "RED"
    red += int((quant_radars.get("ann") or {}).get("red_alert_count") or 0)

    return kit.page(request, "calendar_radar.html", account,
                    day=day, month_value=f"{year:04d}-{month_number:02d}",
                    prev_month="%04d-%02d" % radar.shift_month(year, month_number, -1),
                    next_month="%04d-%02d" % radar.shift_month(year, month_number, 1),
                    month_label=f"{year} 年 {month_number} 月", grid=radar.month_grid(year, month_number, by_day),
                    timeline=timeline, window_end=window_end, names=names,
                    watch=watch, held=held, snapshot=snapshot,
                    pools=kit.cached_sig("calendar-pools", kit.db_sig(BUSINESS_DB), open_tools.pool_summaries),
                    notices=notices[:RADAR_LIMIT], notice_total=len(notices),
                    radar_limit=RADAR_LIMIT, keywords=keywords, latest_reports=latest_reports,
                    default_keywords=radar.DEFAULT_KEYWORDS,
                    disclosure_days=found["covered"], disclosure_total=found["total"],
                    disclosure_securities=found["securities"],
                    quant_radars=quant_radars, live_radars=live_radars, ai_ledger=ai_ledger, checks=checks,
                    status=status, series=series, KILL_FIELDS=store.KILL_FIELDS, KILL_OPS=store.KILL_OPS,
                    KILL_STATES=radar.KILL_STATES, EVENT_TYPES=store.EVENT_TYPES, LIGHTS=radar.LIGHTS,
                    llm=radar.llm_conditions(account) if account else {"day": None, "rows": []},
                    red_count=red, done=done, error=error)


@router.post("/calendar/event")
def calendar_event_add(account: str = Form(...), code: str = Form(""), event_date: str = Form(...),
                       event_type: str = Form(...), title: str = Form(...), note: str = Form("")):
    security_id = store.find_security_id(code, kit.today()) if code.strip() else None
    if code.strip() and security_id is None:
        return _back(account, error=f"没找到证券 {code}，改成 6 位代码或名称再试")
    store.add_event(account, security_id, date.fromisoformat(event_date), event_type, title, note)
    return _back(account, done=f"已加入自定义事件：{title}")


@router.post("/calendar/event/delete")
def calendar_event_delete(account: str = Form(...), event_id: int = Form(...)):
    store.delete_event(account, event_id)
    return _back(account, done="已删除该自定义事件")


@router.post("/calendar/watch")
def calendar_watch_add(account: str = Form(...), code: str = Form(...), note: str = Form("")):
    security_id = store.find_security_id(code, kit.today())
    if security_id is None:
        return _back(account, error=f"没找到证券 {code}，改成 6 位代码或名称再试")
    store.add_watch(account, security_id, note)
    return _back(account, done=f"已加入关注池：{code}")


@router.post("/calendar/watch/delete")
def calendar_watch_delete(account: str = Form(...), security_id: str = Form(...)):
    store.drop_watch(account, security_id)
    return _back(account, done="已移出关注池")


@router.post("/calendar/watch/pool")
def watch_pool(account: str = Form(...), pool: str = Form(...), op: str = Form(...)):
    """导入池与关注池的共用：关联给本账户 / 设为全局 / 取消关联 / 一键同步进账户关注池。"""
    if op == "sync":
        added = open_tools.sync_pool_to_watch(account, pool, store.add_watch,
                                              {item["security_id"] for item in store.watchlist(account)})
        return _back(account, done=f"已把导入池「{pool}」新增 {added} 只证券同步进关注池")
    scope = open_tools.GLOBAL_ACCOUNT if op.endswith("global") else account
    open_tools.link_pool(scope, pool, linked=op.startswith("link"))
    if scope == open_tools.GLOBAL_ACCOUNT:
        label = "全局（所有账户）"
    else:
        from invest.app.server import _account_label
        label = f"账户 {_account_label(account)}"
    return _back(account, done=f"导入池「{pool}」" + ("已关联到" if op.startswith("link") else "已取消关联：") + label)


@router.post("/calendar/radar/mark")
def radar_mark(account: str = Form(...), notice_key: str = Form(...), state: str = Form(...)):
    store.mark_notice(account, notice_key, state)
    return _back(account, done="已标记为" + {"READ": "已读", "HANDLED": "已处理",
                                            "CLEAR": "未读"}.get(state, state))


@router.post("/calendar/keyword")
def radar_keyword_add(account: str = Form(...), word: str = Form(...)):
    if word.strip():
        store.add_radar_keyword(word)
    return _back(account, done=f"已加入负面关键词：{word.strip()}")


@router.post("/calendar/keyword/delete")
def radar_keyword_drop(account: str = Form(...), word: str = Form(...)):
    store.drop_radar_keyword(word)
    return _back(account, done=f"已移除负面关键词：{word}")


@router.post("/calendar/kill")
def kill_add(account: str = Form(...), code: str = Form(...), field: str = Form(...), op: str = Form(...),
             value: str = Form(""), text: str = Form(""), due_date: str = Form("")):
    day = kit.today()
    security_id = store.find_security_id(code, day)
    if security_id is None:
        return _back(account, error=f"没找到证券 {code}，改成 6 位代码或名称再试")
    amount = None if op == "due" or not value.strip() else float(value.strip())
    due = date.fromisoformat(due_date) if due_date.strip() else None
    title = text.strip() or f"{store.KILL_FIELDS.get(field, field)} {store.KILL_OPS.get(op, op)} {value}"
    store.add_kill_switch(account, security_id, "text" if op == "due" else field, op, amount, title, due)
    return _back(account, done=f"已加入证伪条件：{title}")


@router.post("/calendar/kill/delete")
def kill_delete(account: str = Form(...), rule_id: int = Form(...)):
    store.delete_kill_switch(account, rule_id)
    return _back(account, done="已删除该证伪条件")


@router.post("/calendar/kill/check")
def kill_check(account: str = Form(...)):
    """一键核查：实时对照最新收盘与估值快照，把状态与当时值落库，供以后回看。"""
    day = kit.today()
    snapshot = _snapshot(account, day)
    holdings_map = {item["security_id"]: item for item in snapshot["holdings"]}
    checks = radar.kill_checks(account, store.kill_switch_rules(account), day, holdings_map)
    for row in checks:
        value = row["value"]
        store.save_kill_state(row["rule"]["id"], row["state"],
                              None if value is None else float(value))
    triggered = sum(1 for row in checks if row["state"] == "TRIGGERED")
    due = sum(1 for row in checks if row["state"] == "DUE")
    return _back(account, done=f"核查完成：{len(checks)} 条条件，已触发 {triggered} 条，已到期 {due} 条")


@router.post("/calendar/redline")
def redline_save(account: str = Form(...), max_drawdown: str = Form(""), stop_loss: str = Form(""),
                 position_cap: str = Form("")):
    def number(text):
        return float(text.strip()) if text.strip() else None
    store.save_redline(account, number(max_drawdown), number(stop_loss), number(position_cap))
    return _back(account, done="已保存账户红线")
