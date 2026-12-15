"""公司行动入账：现金派息变应收再到账，送股转增变新批次；同一行动只入账一次。

依据代码卡 INV-016 与《新系统设计说明 v0.4》§3.4、§4.3 第 1、9 条：
- 只处理进度为"实施"（东财原文"实施分配"也算）的行动。同一行动多源时金额、比例、红股上市日
  取新浪，派息日取巨潮；两个源都没有派息日时按除息日（`pay_date_rule = "EX_DATE"`），红股上市日
  缺失时按除权日（`listing_date_rule = "EX_DATE"`）。
- 起点是该证券最早一个批次的已知日期：买入批次用 `acquired_trading_date`；期初批次（快照导入）
  用快照日（可卖日期里较早的那个，可卖日期未知时用导入行的 `statement_as_of`）。起点之前的行动
  一律不补——那时持有多少不知道。拿不到起点的证券不处理，结果里列出。
- 按除权日先后：先送转（`apply_bonus_shares`，比例 = 送股 + 转增），再派息
  （`apply_cash_dividend`，每股金额用 `Decimal(str(x))` 从原文数值转，不经过二进制浮点误差）。
- 配股不自动认购：放弃认购不获配，账本不动，结果里列出"有配股、未处理"。
- 处理记录写进 ACCOUNTS_DB 的 `ledger_action_applied`（账户、证券、类型、除权日、来源键、处理时刻），
  同一账户同一行动只处理一次。账本与导入表在 ACCOUNTS_DB，不碰业务库。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from invest.platform.runtime.paths import ACCOUNTS_DB
from .core import apply_bonus_shares, apply_cash_dividend, total_qty

BJ = timezone(timedelta(hours=8))
ZERO = Decimal("0")
IMPLEMENTED_STATUSES = {"实施", "实施分配", "实施（表语义：基金分红记录）"}
AMOUNT_SOURCE_ORDER = ("sina", "cninfo", "eastmoney")
PAY_DATE_SOURCE_ORDER = ("cninfo", "sina", "eastmoney")
SHARE_TYPES = ("BONUS_SHARE", "TRANSFER_SHARE")
NO_START_REASON = ("拿不到该证券最早一个批次的已知日期（批次没有买入日、没有可卖日期，"
                   "导入行也没有 statement_as_of），不处理")
SCHEMA = """CREATE TABLE IF NOT EXISTS ledger_action_applied (
    account_id TEXT, security_id TEXT, action_type TEXT, ex_date TEXT,
    source_key TEXT, applied_at TEXT,
    PRIMARY KEY (account_id, security_id, action_type, ex_date))"""


def _text(value) -> str | None:
    """把 parquet 里混着的 NaN/NaT 与空串当缺失。"""
    if value is None:
        return None
    text = str(value)
    return None if text in ("nan", "NaT", "None", "") else text


def _date(value) -> date | None:
    text = _text(value)
    if text is None:
        return None
    return datetime.fromisoformat(text).date() if " " in text or "T" in text else date.fromisoformat(text)


def _decimal(value) -> Decimal | None:
    text = _text(value)
    if text is None:
        return None
    # 行动表里的每股金额/比例是"每 10 股 ÷ 10"得到的 float，直接 str 会带上二进制误差
    # （10.13/10 → 1.0130000000000001）；按 10 位小数归整后再转 Decimal。
    return Decimal(str(round(float(text), 10)))


def _normalize(row) -> dict:
    ex_date = _date(row.get("ex_date"))
    announce_date = _date(row.get("announce_date"))
    return {
        "security_id": row["security_id"],
        "action_type": row["action_type"],
        "cash_per_share": _decimal(row.get("cash_per_share")),
        "ratio_per_share": _decimal(row.get("ratio_per_share")),
        "rights_price": _decimal(row.get("rights_price")),
        "announce_date": announce_date,
        "record_date": _date(row.get("record_date")),
        "ex_date": ex_date,
        "pay_date": _date(row.get("pay_date")),
        "listing_date": _date(row.get("listing_date")),
        "plan_status": _text(row.get("plan_status")),
        "plan_text": _text(row.get("plan_text")),
        "source": _text(row.get("source")),
        "key_date": ex_date or announce_date,
    }


def _pick(by_source: dict, field: str, order) -> tuple:
    """按来源优先顺序取第一个有值的字段，返回（值，来源）。"""
    for source in order:
        item = by_source.get(source)
        if item is not None and item[field] is not None:
            return item[field], source
    return None, None


def _merge_group(items: list[dict]) -> dict:
    by_source = {item["source"]: item for item in items}
    record = {
        "security_id": items[0]["security_id"],
        "action_type": items[0]["action_type"],
        "key_date": items[0]["key_date"],
        "announce_date": _pick(by_source, "announce_date", AMOUNT_SOURCE_ORDER)[0],
        "ex_date": _pick(by_source, "ex_date", AMOUNT_SOURCE_ORDER)[0],
        "record_date": _pick(by_source, "record_date", AMOUNT_SOURCE_ORDER)[0],
        "plan_status": _pick(by_source, "plan_status", AMOUNT_SOURCE_ORDER)[0],
        "plan_text": _pick(by_source, "plan_text", AMOUNT_SOURCE_ORDER)[0],
        "cash_per_share": _pick(by_source, "cash_per_share", AMOUNT_SOURCE_ORDER)[0],
        "ratio_per_share": _pick(by_source, "ratio_per_share", AMOUNT_SOURCE_ORDER)[0],
        "rights_price": _pick(by_source, "rights_price", AMOUNT_SOURCE_ORDER)[0],
        "sources": tuple(sorted(by_source)),
        "implemented": any(item["plan_status"] in IMPLEMENTED_STATUSES for item in items),
    }
    pay_date, pay_source = _pick(by_source, "pay_date", PAY_DATE_SOURCE_ORDER)
    if pay_date is not None:
        record["pay_date"], record["pay_date_rule"] = pay_date, pay_source.upper()
    else:
        record["pay_date"], record["pay_date_rule"] = record["ex_date"], "EX_DATE"
    listing_date, listing_source = _pick(by_source, "listing_date", AMOUNT_SOURCE_ORDER)
    if listing_date is not None:
        record["listing_date"], record["listing_date_rule"] = listing_date, listing_source.upper()
    else:
        record["listing_date"], record["listing_date_rule"] = record["ex_date"], "EX_DATE"
    record["source_key"] = (f'{record["action_type"]}|'
                            f'{record["ex_date"] or record["announce_date"]}|'
                            f'{"+".join(record["sources"])}')
    return record


def merge_actions(rows) -> list[dict]:
    """把 std 行动表的多源行压成一条一个行动：同一证券、同一类型、同一行动日只留一条。"""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        item = _normalize(row)
        groups.setdefault((item["security_id"], item["action_type"], item["key_date"]), []).append(item)
    merged = [_merge_group(items) for items in groups.values()]
    return sorted(merged, key=lambda action: (action["security_id"],
                                              action["key_date"] or date.max,
                                              action["action_type"]))


def init_applied_table(conn):
    """建处理记录表（本卡新增，属账本域，在 ACCOUNTS_DB）。"""
    with conn:
        conn.execute(SCHEMA)


def _statement_as_of(conn, lot) -> date | None:
    """期初批次的快照日：先看导入行的 statement_as_of，再看导入批次的收到时刻（北京时间）。"""
    if not lot.lot_id.startswith("IMPORT:"):
        return None
    row = conn.execute("SELECT normalized_fields, batch_id FROM imports_row WHERE row_id = ?",
                       (lot.lot_id.split(":")[1],)).fetchone()
    if row is None:
        return None
    values = json.loads(row[0])
    if values.get("statement_as_of"):
        return date.fromisoformat(values["statement_as_of"])
    received = conn.execute("SELECT received_at FROM imports_batch WHERE batch_id = ?",
                            (row[1],)).fetchone()
    return datetime.fromisoformat(received[0]).astimezone(BJ).date()


def _start_date(state, conn, security_id: str) -> date | None:
    """该证券最早一个批次的已知日期；手写日期都没有的批次跳过，不拿别的批次顶。"""
    days = []
    opening = [lot for lot in state.lots
               if lot.security_id == security_id and lot.acquired_trading_date is None
               and lot.sellable_from is not None]
    snapshot = min((lot.sellable_from for lot in opening), default=None)
    for lot in state.lots:
        if lot.security_id != security_id:
            continue
        if lot.acquired_trading_date is not None:
            days.append(lot.acquired_trading_date)
        else:
            days.append(snapshot or _statement_as_of(conn, lot))
    days = [day for day in days if day is not None]
    return min(days) if days else None


def _record(security_id, action_type, ex_date, status, reason=None, *, per_share=None,
            qty=None, amount=None, pay_date=None, pay_date_rule=None, listing_date=None,
            listing_date_rule=None, sources=(), source_key=None) -> dict:
    return {
        "security_id": security_id, "action_type": action_type, "ex_date": ex_date,
        "status": status, "reason": reason, "per_share": per_share, "qty": qty,
        "amount": amount, "pay_date": pay_date, "pay_date_rule": pay_date_rule,
        "listing_date": listing_date, "listing_date_rule": listing_date_rule,
        "sources": sources, "source_key": source_key,
    }


def apply_corporate_actions(state, actions, through: date, *, conn: sqlite3.Connection | None = None,
                            commit: bool = True) -> list[dict]:
    """把 (起点, through] 内的公司行动按除权日顺序入账，返回逐条处理记录。

    调用前 state 的批次状态应已反映 through 之前的成交；历史日期要从历史状态重放。
    若传入外部 `conn` 且 `commit=False`，去重标记写入调用方当前事务，与 `save_state` 原子同提交。
    """
    merged = merge_actions(actions)
    account_id = state.account.account_id
    own_conn = conn is None
    if own_conn:
        conn = sqlite3.connect(ACCOUNTS_DB)
    init_applied_table(conn)
    applied = {(security_id, action_type, date.fromisoformat(ex_date))
               for security_id, action_type, ex_date in conn.execute(
                   "SELECT security_id, action_type, ex_date FROM ledger_action_applied"
                   " WHERE account_id = ?", (account_id,))}
    records: list[dict] = []
    fresh: list[tuple] = []
    now = datetime.now(timezone.utc).isoformat()

    for security_id in sorted({lot.security_id for lot in state.lots if lot.qty_remaining}):
        start = _start_date(state, conn, security_id)
        if start is None:
            records.append(_record(security_id, None, None, "NO_START_DATE", NO_START_REASON))
            continue
        mine = [action for action in merged
                if action["security_id"] == security_id and action["ex_date"] is not None
                and action["ex_date"] <= through]
        for ex_date in sorted({action["ex_date"] for action in mine}):
            day = [action for action in mine if action["ex_date"] == ex_date]
            if ex_date <= start:
                records.extend(
                    _record(security_id, action["action_type"], ex_date, "SKIPPED",
                            f"除权日 {ex_date.isoformat()} 不晚于起点 {start.isoformat()}，不补",
                            per_share=(action["cash_per_share"] if action["cash_per_share"] is not None
                                       else action["ratio_per_share"]),
                            pay_date=action["pay_date"], pay_date_rule=action["pay_date_rule"],
                            listing_date=action["listing_date"],
                            listing_date_rule=action["listing_date_rule"],
                            sources=action["sources"], source_key=action["source_key"])
                    for action in day)
                continue
            records.extend(
                _record(security_id, action["action_type"], ex_date, "NOT_IMPLEMENTED",
                        f"进度是 {action['plan_status']}，未到实施，不入账",
                        per_share=(action["cash_per_share"] if action["cash_per_share"] is not None
                                   else action["ratio_per_share"]),
                        sources=action["sources"], source_key=action["source_key"])
                for action in day if not action["implemented"])
            records.extend(
                _record(security_id, action["action_type"], ex_date, "NOT_HANDLED",
                        "有配股、未处理（不自动认购，放弃认购不获配）",
                        per_share=action["ratio_per_share"], sources=action["sources"],
                        source_key=action["source_key"])
                for action in day if action["action_type"] == "RIGHTS")

            shares = [action for action in day
                      if action["action_type"] in SHARE_TYPES and action["implemented"]]
            if shares:
                ratio = sum((action["ratio_per_share"] or ZERO for action in shares), ZERO)
                sourced = next((action for action in shares
                                if action["listing_date_rule"] != "EX_DATE"), None)
                listing_date = ex_date if sourced is None else sourced["listing_date"]
                listing_rule = "EX_DATE" if sourced is None else sourced["listing_date_rule"]
                sources = tuple(sorted({source for action in shares
                                        for source in action["sources"]}))
                key = (security_id, "BONUS_SHARE", ex_date)
                source_key = "|".join(action["source_key"] for action in shares)
                if key in applied:
                    records.append(_record(security_id, "BONUS_SHARE", ex_date, "ALREADY_APPLIED",
                                           "同一行动已处理过，不重复送转", per_share=ratio,
                                           listing_date=listing_date,
                                           listing_date_rule=listing_rule,
                                           sources=sources, source_key=source_key))
                else:
                    holding = total_qty(state, security_id)
                    apply_bonus_shares(state, security_id, ratio, ex_date, listing_date)
                    qty = total_qty(state, security_id) - holding
                    fresh.append((account_id, security_id, "BONUS_SHARE", ex_date.isoformat(),
                                  source_key, now))
                    records.append(_record(security_id, "BONUS_SHARE", ex_date, "APPLIED", None,
                                           per_share=ratio, qty=qty,
                                           listing_date=listing_date,
                                           listing_date_rule=listing_rule,
                                           sources=sources, source_key=source_key))

            for action in (item for item in day
                           if item["action_type"] == "CASH_DIVIDEND" and item["implemented"]):
                key = (security_id, "CASH_DIVIDEND", ex_date)
                if key in applied:
                    records.append(_record(security_id, "CASH_DIVIDEND", ex_date, "ALREADY_APPLIED",
                                           "同一行动已处理过，不重复派息",
                                           per_share=action["cash_per_share"],
                                           pay_date=action["pay_date"],
                                           pay_date_rule=action["pay_date_rule"],
                                           sources=action["sources"],
                                           source_key=action["source_key"]))
                    continue
                qty = total_qty(state, security_id)
                per_share = action["cash_per_share"]
                apply_cash_dividend(state, security_id, per_share, ex_date, action["pay_date"])
                fresh.append((account_id, security_id, "CASH_DIVIDEND", ex_date.isoformat(),
                              action["source_key"], now))
                records.append(_record(security_id, "CASH_DIVIDEND", ex_date, "APPLIED", None,
                                       per_share=per_share, qty=qty,
                                       amount=qty * per_share,
                                       pay_date=action["pay_date"],
                                       pay_date_rule=action["pay_date_rule"],
                                       sources=action["sources"],
                                       source_key=action["source_key"]))

    state.advance_to(through)
    if fresh:
        if commit:
            with conn:
                conn.executemany("INSERT OR IGNORE INTO ledger_action_applied VALUES (?, ?, ?, ?, ?, ?)",
                                 fresh)
        else:
            conn.executemany("INSERT OR IGNORE INTO ledger_action_applied VALUES (?, ?, ?, ?, ?, ?)",
                             fresh)
    if own_conn:
        conn.close()
    return records
