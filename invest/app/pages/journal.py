"""复盘与日记：交割单复盘入口、交易模式标签统计、MFE/MAE 诊断、换仓机会成本、版本化投研备忘录、每日收盘复盘卡。

支持全部真实账户、短线策略模拟账户（中文名映射）及全部 18 套组合模拟盘（PORT:*）。
所有成交时间戳统一按北京时间（UTC+8）展示。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from invest.app import kit
from invest.modules.data.index_bars import load_index_daily
from invest.modules.reporting import calendar_radar as radar
from invest.modules.reporting import exporter, store
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB

router = APIRouter()
NAV = [dict(group="复盘", title="复盘与日记", path="/journal", section="journal", order=10,
            icon='<path d="M3 2.5h7l3 3v8H3zM10 2.5v3.5h3.5M5.5 8.5h5M5.5 11h3.5"/>')]
MFE_LIMIT = 200
ZERO = Decimal("0")


def _bars(security_id: str, start, end, adjust: str):
    """日线：按批次窗口取，不读整段历史（机器上 std 按年分文件，读全史要多跑几十个文件）。"""
    return kit.daily_bars(security_id, start=start, end=end, adjust=adjust)


def _back(account, **params) -> RedirectResponse:
    return RedirectResponse(kit.page_url("/journal", account=account, **params), status_code=303)


def _rule_label(rule_id: str) -> str:
    return exporter.rule_labels().get(rule_id, rule_id)


def _fmt_bj_time(value) -> str:
    """将成交时刻统一转北京时间 HH:MM:SS；无时区信息按 UTC 处理。"""
    if value is None:
        return "09:30:00"
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "09:30:00"
        dt = datetime.fromisoformat(text)
    else:
        dt = value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(kit.BJ).strftime("%H:%M:%S")


def _account_catalog() -> dict:
    """汇总全部可选账户（真实账户 + 18 套组合模拟盘 PORT:* + 短线规则模拟盘 SIM:*），并映射中文名。"""
    sim_names: dict[str, str] = {}
    port_rows: list[dict] = []
    if BUSINESS_DB.exists():
        with sqlite3.connect(BUSINESS_DB) as conn:
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "strategy_account" in tables:
                for r in conn.execute("SELECT account_id, name FROM strategy_account"):
                    sim_names[r["account_id"]] = r["name"]
            if "port_paper_account" in tables:
                for r in conn.execute(
                    "SELECT account_id, name, category, cash, current_day, start_day "
                    "FROM port_paper_account ORDER BY rowid"
                ):
                    port_rows.append(dict(r))

    ledger = store.ledger_accounts()
    real_accounts = []
    sim_accounts = []
    labels: dict[str, str] = {}
    for item in ledger:
        aid = item["account_id"]
        if "虚构" in aid or "示例" in aid:
            continue
        if aid.startswith("SIM:"):
            label = sim_names.get(aid) or "短线策略模拟盘"
            labels[aid] = label
            sim_accounts.append({**item, "label": label})
        else:
            labels[aid] = aid
            real_accounts.append({**item, "label": aid})

    port_accounts = []
    for p in port_rows:
        aid = p["account_id"]
        label = f"{p['name']}（{p['category']}）"
        labels[aid] = p["name"]
        port_accounts.append({
            "account_id": aid,
            "account_type": "PORT_PAPER",
            "name": p["name"],
            "category": p["category"],
            "label": label,
            "cash": Decimal(str(p["cash"])),
            "current_day": p["current_day"],
            "start_day": p["start_day"],
        })

    return {
        "real": real_accounts,
        "port": port_accounts,
        "sim": sim_accounts,
        "labels": labels,
        "all_ids": {x["account_id"] for x in real_accounts + port_accounts + sim_accounts},
    }


def _pick_journal_account(requested: str, catalog: dict) -> str | None:
    if requested and requested in catalog["all_ids"]:
        return requested
    picked = store.pick_account(None)
    if picked and picked in catalog["all_ids"]:
        return picked
    for group in (catalog["real"], catalog["port"], catalog["sim"]):
        if group:
            return group[0]["account_id"]
    return None


def _port_paper_journal_data(account_id: str, day: date, code_to_sid: dict[str, str]) -> dict:
    """读取 PORT:* 组合模拟盘成交、待执行委托与 FIFO 回合 / MFE-MAE 诊断。"""
    fills: list[dict] = []
    pending_orders: list[dict] = []
    pos_count = 0
    if BUSINESS_DB.exists():
        with sqlite3.connect(BUSINESS_DB) as conn:
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "port_paper_fill" in tables:
                rows = conn.execute(
                    "SELECT fill_id, trading_date, code, name, side, qty, price, fee, reason "
                    "FROM port_paper_fill WHERE account_id=? ORDER BY trading_date, rowid",
                    (account_id,),
                ).fetchall()
                for r in rows:
                    tday = date.fromisoformat(r["trading_date"])
                    price = Decimal(str(r["price"]))
                    qty = int(r["qty"])
                    sid = code_to_sid.get(str(r["code"]), str(r["code"]))
                    fills.append({
                        "fill_id": r["fill_id"],
                        "security_id": sid,
                        "code": r["code"],
                        "name": r["name"],
                        "side": r["side"],
                        "qty": qty,
                        "price": price,
                        "trading_date": tday,
                        "executed_at": datetime.combine(tday, datetime.min.time().replace(hour=9, minute=30), tzinfo=kit.BJ),
                        "executed_bj": "09:30:00",
                        "fee": Decimal(str(r["fee"])),
                        "amount": price * qty,
                        "source": r["reason"] or "组合模拟",
                    })
            if "port_paper_order" in tables:
                pending_orders = [
                    dict(r) for r in conn.execute(
                        "SELECT order_id, signal_day, exec_day, code, name, side, qty, reason "
                        "FROM port_paper_order WHERE account_id=? AND status='PENDING' "
                        "ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, exec_day, code",
                        (account_id,),
                    ).fetchall()
                ]
            if "port_paper_position" in tables:
                pos_count = conn.execute(
                    "SELECT COUNT(*) FROM port_paper_position WHERE account_id=? AND qty>0",
                    (account_id,),
                ).fetchone()[0]

    # FIFO 回合配对
    open_lots: dict[str, list[dict]] = {}
    trips, unmatched = [], []
    for f in fills:
        if f["side"] == "BUY":
            open_lots.setdefault(f["security_id"], []).append({
                "entry_fill": f["fill_id"], "security_id": f["security_id"],
                "entry_date": f["trading_date"], "qty": f["qty"], "left": f["qty"],
                "cost": f["amount"] + f["fee"], "closed_qty": 0, "proceeds": ZERO,
                "exit_date": None,
            })
            continue
        net = f["amount"] - f["fee"]
        remaining = f["qty"]
        for lot in open_lots.get(f["security_id"], []):
            take = min(lot["left"], remaining)
            if not take:
                continue
            lot["left"] -= take
            remaining -= take
            lot["closed_qty"] += take
            lot["proceeds"] += net * Decimal(take) / Decimal(f["qty"])
            lot["exit_date"] = f["trading_date"]
            if not remaining:
                break
        if remaining:
            unmatched.append({"fill_id": f["fill_id"], "security_id": f["security_id"],
                              "date": f["trading_date"], "qty": remaining})
    for lots in open_lots.values():
        for lot in lots:
            closed = lot["closed_qty"]
            cost_closed = lot["cost"] * Decimal(closed) / Decimal(lot["qty"]) if closed else None
            pnl = None if cost_closed is None else lot["proceeds"] - cost_closed
            trips.append({
                "entry_fill": lot["entry_fill"], "security_id": lot["security_id"],
                "entry_date": lot["entry_date"], "exit_date": lot["exit_date"],
                "qty": lot["qty"], "closed_qty": closed, "open_qty": lot["left"],
                "cost": lot["cost"], "cost_closed": cost_closed, "pnl": pnl,
                "ret": None if not cost_closed else pnl / cost_closed,
                "state": "OPEN" if lot["left"] else "CLOSED",
            })

    tags = store.setup_tags(account_id)
    for f in fills:
        f["label"] = tags.get(f["fill_id"], {})

    groups: dict[str, dict] = {}
    for trip in trips:
        label = tags.get(trip["entry_fill"], {}).get("tag", "未打标签")
        grp = groups.setdefault(label, {"tag": label, "count": 0, "closed": 0, "wins": 0,
                                        "rets": [], "pnls": [], "days": []})
        grp["count"] += 1
        if trip["state"] != "CLOSED":
            continue
        grp["closed"] += 1
        grp["rets"].append(trip["ret"])
        grp["pnls"].append(trip["pnl"])
        grp["days"].append((trip["exit_date"] - trip["entry_date"]).days)
        if trip["pnl"] > 0:
            grp["wins"] += 1
    stats = []
    for label, grp in groups.items():
        wins = [p for p in grp["pnls"] if p > 0]
        losses = [p for p in grp["pnls"] if p <= 0]
        avg_win = sum(wins, ZERO) / len(wins) if wins else None
        avg_loss = sum(losses, ZERO) / len(losses) if losses else None
        stats.append({
            "tag": label, "count": grp["count"], "closed": grp["closed"], "wins": grp["wins"],
            "win_rate": None if not grp["closed"] else Decimal(grp["wins"]) / Decimal(grp["closed"]),
            "avg_ret": None if not grp["rets"] else sum(grp["rets"], ZERO) / len(grp["rets"]),
            "total_pnl": sum(grp["pnls"], ZERO) if grp["pnls"] else None,
            "avg_win": avg_win, "avg_loss": avg_loss,
            "payoff": None if not avg_win or not avg_loss else avg_win / -avg_loss,
            "avg_days": None if not grp["days"] else Decimal(sum(grp["days"])) / len(grp["days"]),
        })
    stats.sort(key=lambda r: (r["tag"] == "未打标签", -r["count"]))

    # MFE / MAE 诊断
    excursions = []
    cache: dict[str, object] = {}
    for trip in trips:
        sid = trip["security_id"]
        if sid not in code_to_sid.values():
            continue
        acquired = trip["entry_date"]
        end = day if trip["open_qty"] else min(day, trip["exit_date"] or day)
        cost_per_share = trip["cost"] / trip["qty"]
        if sid not in cache:
            cache[sid] = _bars(sid, acquired - timedelta(days=10), day, "hfq")
        bars = cache[sid]
        part = bars[(bars["trading_date"] >= acquired) & (bars["trading_date"] <= end)]
        if part.empty:
            continue
        cost_adj = cost_per_share * Decimal(str(float(part["factor"].iloc[0])))
        high = Decimal(str(float(part["high"].max())))
        low = Decimal(str(float(part["low"].min())))
        last = Decimal(str(float(part["close"].iloc[-1])))
        excursions.append({
            "lot_id": trip["entry_fill"], "security_id": sid, "qty": trip["qty"],
            "status": "持仓中" if trip["open_qty"] else f"已平仓（窗口到 {end}）",
            "mfe": (high - cost_adj) / cost_adj, "mae": (low - cost_adj) / cost_adj,
            "drawdown": (last - high) / high if high else None,
            "acquired": acquired, "end": part["trading_date"].iloc[-1],
            "cost_per_share": cost_per_share, "high": high, "low": low, "last": last,
        })

    return {
        "fills": fills,
        "stats": stats,
        "trips": {"trips": trips, "unmatched": unmatched},
        "excursions": excursions,
        "pending_orders": pending_orders,
        "pos_count": pos_count,
    }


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
    """当日各条规则的候选命中数：先找当天成功的扫描运行，再按 run_id 数候选。"""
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
    catalog = _account_catalog()
    account = _pick_journal_account(account, catalog)
    account_label = catalog["labels"].get(account, account or "（账本里没有账户）")
    is_port_paper = bool(account and account.startswith("PORT:"))

    secs = kit.securities()
    names = secs.set_index("security_id")[["code", "name"]].to_dict("index")
    code_to_sid = secs.set_index("code")["security_id"].to_dict()

    pending_orders: list[dict] = []
    if is_port_paper:
        pdata = kit.cached(("journal-port", account, day), 60,
                           lambda: _port_paper_journal_data(account, day, code_to_sid))
        fills = pdata["fills"]
        stats = pdata["stats"]
        trips = pdata["trips"]
        excursions = pdata["excursions"]
        pending_orders = pdata["pending_orders"]
    elif account:
        state = store.state_of(account)
        fills = store.fills(account, state)
        tags = store.setup_tags(account)
        for fill in fills:
            fill["label"] = tags.get(fill["fill_id"], {})
            fill["executed_bj"] = _fmt_bj_time(fill["executed_at"])
        stats = store.setup_stats(account, state)
        trips = store.round_trips(account, state)
        excursions = kit.cached(("journal-mfe", account, day), 300,
                                lambda: store.lot_excursions(account, _bars, day, state))
    else:
        fills, stats, trips, excursions = [], [], {"trips": [], "unmatched": []}, []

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
                       lambda: [store.rebalance_result(item, _bars, day) for item in raw_pairs])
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
                    SETUP_TAGS=store.SETUP_TAGS, names=names,
                    account_label=account_label, catalog=catalog,
                    is_port_paper=is_port_paper, pending_orders=pending_orders,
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
