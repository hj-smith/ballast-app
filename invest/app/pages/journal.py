"""复盘与日记：11-01 交割单复盘入口、11-02 交易模式标签统计、11-03 MFE/MAE 诊断、
11-04 换仓机会成本、11-05 版本化投研备忘录、11-06 每日收盘复盘卡。

一条线：先把成交看清（从哪买、在哪卖），再算清这笔交易到底赚在哪（模式标签、最大有利/不利
波动），再回头看换仓与备忘录有没有自欺，最后写下明天怎么做。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from decimal import Decimal

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from invest.app import kit
from invest.modules.data.index_bars import load_index_daily
from invest.modules.reporting import calendar_radar as radar
from invest.modules.reporting import exporter, store
from invest.platform.runtime.paths import BUSINESS_DB

router = APIRouter()
NAV = [dict(group="复盘", title="复盘与日记", path="/journal", section="journal", order=10,
            icon='<path d="M3 2.5h7l3 3v8H3zM10 2.5v3.5h3.5M5.5 8.5h5M5.5 11h3.5"/>')]
MFE_LIMIT = 200


def _bars(security_id: str, start, end, adjust: str):
    """日线：按批次窗口取，不读整段历史（机器上 std 按年分文件，读全史要多跑几十个文件）。"""
    return kit.daily_bars(security_id, start=start, end=end, adjust=adjust)


def _back(account, **params) -> RedirectResponse:
    return RedirectResponse(kit.page_url("/journal", account=account, **params), status_code=303)


def _rule_label(rule_id: str) -> str:
    return exporter.rule_labels().get(rule_id, rule_id)


def _market_overview(day: date) -> dict:
    """当日大盘：沪深 300 收盘与涨跌；没有当日行情就退到最近一个交易日并注明。"""
    frame = load_index_daily("000300", day - timedelta(days=20), day).sort_values("trading_date")
    if len(frame) < 2:
        return {"day": None, "close": None, "chg": None, "note": "沪深 300 日线不足，无法给当日概览"}
    last, prev = frame.iloc[-1], frame.iloc[-2]
    return {"day": last["trading_date"], "close": Decimal(str(last["close"])),
            "chg": Decimal(str(last["close"])) / Decimal(str(prev["close"])) - 1,
            "note": None if last["trading_date"] == day else
                    f"当天的指数日线还没有，取最近交易日 {last['trading_date']}"}


def _scan_counts(day: date) -> dict:
    """当日各条规则的候选命中数：先找当天成功的扫描运行，再按 run_id 数候选。

    scan_candidate 有几十万行且 trading_date 上没索引，直接按日期 group by 要近一秒，
    按 run_id 取是逐次命中主键路径，毫秒级。
    """
    with sqlite3.connect(BUSINESS_DB) as conn:
        runs = conn.execute("SELECT run_id, rule_ids FROM scan_run WHERE trading_date=? AND status='成功' "
                            "ORDER BY finished_at DESC", (str(day),)).fetchall()
        chosen: dict[str, str] = {}
        for run_id, rule_ids in runs:
            for rule_id in json.loads(rule_ids):
                chosen.setdefault(rule_id, run_id)
        counts = {rule_id: conn.execute(
            "SELECT COUNT(*) FROM scan_candidate WHERE run_id=? AND rule_id=?",
            (run_id, rule_id)).fetchone()[0] for rule_id, run_id in chosen.items()}
    return {"day": day, "rows": [{"label": _rule_label(rule_id), "count": count}
                                   for rule_id, count in sorted(counts.items())],
            "total": sum(counts.values()), "runs": len(runs)}


@router.get("/journal", response_class=HTMLResponse)
def journal_page(request: Request, account: str = "", card_day: str = "", memo_code: str = "",
                 done: str = "", error: str = ""):
    day = kit.today()
    account = store.pick_account(account or None)
    state = store.state_of(account) if account else None
    names = kit.securities().set_index("security_id")[["code", "name"]].to_dict("index")
    fills = store.fills(account, state) if account else []
    tags = store.setup_tags(account) if account else {}
    for fill in fills:
        fill["label"] = tags.get(fill["fill_id"], {})
    stats = store.setup_stats(account, state) if account else []
    trips = store.round_trips(account, state) if account else {"trips": [], "unmatched": []}

    excursions = kit.cached(("journal-mfe", account, day), 300,
                            lambda: store.lot_excursions(account, _bars, day, state)) if account else []
    for row in excursions:
        item = names.get(row["security_id"], {})
        row["code"], row["name"] = item.get("code", row["security_id"]), item.get("name")
    scatter = [{"code": row["code"] or row["security_id"], "name": row["name"] or "",
                "mae": None if row["mae"] is None else float(row["mae"]) * 100,
                "mfe": None if row["mfe"] is None else float(row["mfe"]) * 100,
                "drawdown": None if row["drawdown"] is None else float(row["drawdown"]) * 100,
                "qty": row["qty"]} for row in excursions if row["mfe"] is not None][:MFE_LIMIT]

    raw_pairs = store.rebalance_pairs(account) if account else []
    pairs = kit.cached(("journal-pairs", account, day, tuple(item["id"] for item in raw_pairs)), 300,
                       lambda: [store.rebalance_result(item, _bars, day)
                                for item in raw_pairs])
    for pair in pairs:
        for side in ("sell", "buy"):
            item = names.get(pair[f"{side}_security_id"], {})
            pair[f"{side}_code"] = item.get("code", pair[f"{side}_security_id"])
            pair[f"{side}_name"] = item.get("name")

    memo_feed = store.memo_feed(40)
    for item in memo_feed:
        entry = names.get(item["security_id"], {})
        item["code"], item["name"] = entry.get("code", item["security_id"]), entry.get("name")
    history = []
    if memo_code.strip():
        security_id = store.find_security_id(memo_code, day)
        if security_id is None:
            error = error or f"没找到证券 {memo_code}"
        else:
            history = store.memos(security_id)
            entry = names.get(security_id, {})
            memo_code = f"{entry.get('name', '')}（{entry.get('code', security_id)}）"

    cards = store.review_cards(30)
    chosen_day = date.fromisoformat(card_day) if card_day.strip() else day
    card = store.review_card(chosen_day)
    return kit.page(request, "journal.html", account,
                    day=day, chosen_day=chosen_day, card=card, cards=cards,
                    market=_market_overview(chosen_day), scan=_scan_counts(chosen_day),
                    fills=fills, stats=stats, trips=trips, excursions=excursions, scatter=scatter,
                    pairs=pairs, memo_feed=memo_feed, history=history, memo_code=memo_code,
                    SETUP_TAGS=store.SETUP_TAGS, names=names, accounts=store.ledger_accounts(),
                    done=done, error=error)


@router.post("/journal/tag")
def journal_tag(account: str = Form(...), fill_id: str = Form(...), setup_tag: str = Form(...),
                reason: str = Form("")):
    store.save_setup_tag(account, fill_id, setup_tag, reason)
    return _back(account, done=f"已打标签：{setup_tag}")


@router.post("/journal/rebalance")
def journal_rebalance(account: str = Form(...), sell_code: str = Form(...), sell_date: str = Form(...),
                      sell_amount: str = Form(""), buy_code: str = Form(...), buy_date: str = Form(...),
                      buy_amount: str = Form(""), reason: str = Form("")):
    day = kit.today()
    sell_id, buy_id = store.find_security_id(sell_code, day), store.find_security_id(buy_code, day)
    if sell_id is None or buy_id is None:
        return _back(account, error=f"没找到证券 {sell_code if sell_id is None else buy_code}")
    store.add_rebalance_pair(account, sell_id, date.fromisoformat(sell_date),
                             float(sell_amount) if sell_amount.strip() else None, buy_id,
                             date.fromisoformat(buy_date),
                             float(buy_amount) if buy_amount.strip() else None, reason)
    return _back(account, done="已记录换仓配对，收益会在下一次打开页面时按复权日线重算")


@router.post("/journal/rebalance/delete")
def journal_rebalance_delete(account: str = Form(...), pair_id: int = Form(...)):
    store.delete_rebalance_pair(account, pair_id)
    return _back(account, done="已删除该换仓配对")


@router.post("/journal/memo")
def journal_memo(account: str = Form(...), code: str = Form(...), core_logic: str = Form(...),
                 target_price: str = Form(""), risks: str = Form("")):
    day = kit.today()
    security_id = store.find_security_id(code, day)
    if security_id is None:
        return _back(account, error=f"没找到证券 {code}")
    price = radar.last_close(security_id, day)
    store.add_memo(security_id, core_logic, float(target_price) if target_price.strip() else None,
                   risks, None if price is None else float(price), day)
    return _back(account, memo_code=code, done="已追加一版备忘录（当时现价与时间戳已固化）")


@router.post("/journal/card")
def journal_card(account: str = Form(...), day_value: str = Form(...), market_note: str = Form(""),
                 trade_review: str = Form(""), discipline: str = Form(""), plan: str = Form(""),
                 watch_codes: str = Form("")):
    chosen = date.fromisoformat(day_value)
    store.save_review_card(chosen, account, market_note, trade_review,
                           int(discipline) if discipline.strip() else None, plan, watch_codes)
    return _back(account, card_day=day_value, done=f"已保存 {day_value} 的复盘卡")
