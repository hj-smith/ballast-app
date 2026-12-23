"""手机 App 连电脑模式的持仓与多模态导入接口（像 Praxis 一样，连上电脑即以电脑账本为唯一真相）。

- 读：账户列表（含现金/持仓数）、全部或指定账户的实盘持仓（数量、成本、收盘/净值、市值、盈亏）。
- 写：新建/改名账户、改现金、手工新增/编辑/删除持仓、记一笔买入/卖出、手机本地持仓一键同步到电脑。
- 截图导入：手机发截图给电脑 → 电脑直接调用多模态视觉模型（Magpie codex/gpt-6.2-sol）结构化识别
  → 手机清晰核对修改 → 一键入账到电脑实盘账本（支持覆盖/相加、自动建账户、更新现金）。
"""
from __future__ import annotations

import base64
import threading
import time
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from invest.app import kit
from invest.app.pages.mobile import _plain, device_from_request
from invest.modules.imports.position_edit import PositionEdit, adjust_position

router = APIRouter()

ROW_FIELDS = ("code", "name", "qty", "sellable_qty", "cost_price", "price", "market_value", "unrealized_pnl")
STATUS_LABELS = {"PENDING": "待确认", "READY": "可入账", "CONFIRMED": "可入账", "APPLIED": "已入账", "OBSERVED": "仅对账",
                 "DUPLICATE": "重复", "REJECTED": "不入账"}


def _real_accounts():
    from invest.app import server
    return [
        {"account_id": a["account_id"], "name": a["name"], "type": a["account_type"], "cash": a["cash"]}
        for a in server._accounts()
        if a.get("account_type") == "REAL"
    ]


def _ensure_real_account(name: str, opening_cash: Decimal = Decimal("0")) -> str:
    """优先精确匹配未删除实盘账户 account_id；无精确编号且唯一命中显示名时复用；否则新建独立账户，绝不串户或写入回收站账户。"""
    from invest.app import server
    from invest.modules.ledger import Account, AccountState, save_state

    clean = (name or "").strip() or "我的账户"
    active = _real_accounts()
    # 1. 严格优先匹配未删除实盘账户的稳定 account_id（绝不被其他账户的同名别名劫走）
    for a in active:
        if a["account_id"] == clean:
            return a["account_id"]
    # 2. 无精确 account_id 时，仅当显示名唯一命中一个在用实盘账户才复用
    by_name = [a["account_id"] for a in active if a["name"] == clean]
    if len(by_name) == 1:
        return by_name[0]
    conn = server._conn()
    try:
        used = {r[0] for r in conn.execute("SELECT account_id FROM ledger_account")}
        account_id, n = clean, 2
        while account_id in used:
            account_id, n = f"{clean} ({n})", n + 1
        save_state(conn, AccountState(Account(account_id, "REAL", opening_cash=opening_cash,
                                              opening_as_of=server._today())))
        return account_id
    finally:
        conn.close()


def _to_decimal(val, default: Decimal | None = None) -> Decimal | None:
    if val is None or val == "":
        return default
    try:
        d = Decimal(str(val).replace(",", "").strip())
        return d if d.is_finite() else default
    except InvalidOperation:
        return default


_LAST_MULTI_ASSET_REFRESH_TS = 0.0
_MULTI_ASSET_REFRESH_LOCK = threading.Lock()


def _trigger_multi_asset_refresh(*, force: bool = True):
    global _LAST_MULTI_ASSET_REFRESH_TS
    now_ts = time.monotonic()
    with _MULTI_ASSET_REFRESH_LOCK:
        if not force and (now_ts - _LAST_MULTI_ASSET_REFRESH_TS) < 1800:
            return
        _LAST_MULTI_ASSET_REFRESH_TS = now_ts
    from invest.modules.data import refresh_held_multi_assets
    threading.Thread(target=refresh_held_multi_assets, daemon=True).start()


def _prev_asset_price(security: dict, price_date: date | None) -> tuple[Decimal | None, date | None]:
    """返回该标的小于 price_date 的最近一条真实收盘/单位净值，用于估算单日涨跌。"""
    if price_date is None:
        return None, None
    from invest.modules.data.multi_asset_nav import _price_frame
    try:
        frame, field = _price_frame(security, price_date - timedelta(days=30), price_date - timedelta(days=1))
    except (ValueError, OSError, KeyError):
        return None, None
    found = frame[field].dropna()
    if found.empty:
        return None, None
    return Decimal(str(found.iloc[-1])), found.index[-1]


# ---------- 账户管理 ----------

@router.get("/api/m/accounts")
def accounts(device: dict = Depends(device_from_request)):
    return _plain({"accounts": _real_accounts()})


class NewAccount(BaseModel):
    name: str
    cash: str = "0"


@router.post("/api/m/accounts/new")
def account_new(body: NewAccount, device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.modules.ledger import Account, AccountState, save_state

    name = body.name.strip() or "我的账户"
    raw_cash = (body.cash or "").strip()
    if not raw_cash:
        cash = Decimal("0")
    else:
        parsed_cash = _to_decimal(raw_cash)
        if parsed_cash is None:
            raise HTTPException(400, f"开户现金金额格式无效：{raw_cash}")
        cash = parsed_cash
    conn = server._conn()
    try:
        used = {row[0] for row in conn.execute("SELECT account_id FROM ledger_account")}
        account_id, n = name, 2
        while account_id in used:
            account_id, n = f"{name} ({n})", n + 1
        save_state(conn, AccountState(Account(account_id, "REAL", opening_cash=cash,
                                              opening_as_of=server._today())))
    finally:
        conn.close()
    return _plain({"account_id": account_id, "accounts": _real_accounts()})


class RenameAccountBody(BaseModel):
    name: str


@router.post("/api/m/accounts/{account_id}/rename")
def account_rename(account_id: str, body: RenameAccountBody, device: dict = Depends(device_from_request)):
    from invest.app import server

    new_name = body.name.strip()
    if not new_name:
        raise HTTPException(400, "请输入新的账户名称。")
    with closing(server._conn()) as conn, conn:
        exists = conn.execute("SELECT 1 FROM ledger_account WHERE account_id=?", (account_id,)).fetchone()
        if not exists:
            raise HTTPException(404, "未找到该账户。")
        conn.execute(
            "INSERT INTO account_profile (account_id, name) VALUES (?, ?) "
            "ON CONFLICT(account_id) DO UPDATE SET name=excluded.name",
            (account_id, new_name),
        )
    return _plain({"ok": True, "account_id": account_id, "name": new_name, "accounts": _real_accounts()})


@router.post("/api/m/accounts/{account_id}/delete")
def account_soft_delete(account_id: str, device: dict = Depends(device_from_request)):
    from invest.app import server

    stamp = datetime.now(kit.BJ).isoformat(timespec="seconds")
    with closing(server._conn()) as conn, conn:
        exists = conn.execute("SELECT 1 FROM ledger_account WHERE account_id=?", (account_id,)).fetchone()
        if not exists:
            raise HTTPException(404, "未找到该账户。")
        conn.execute(
            "INSERT INTO account_profile (account_id, name, deleted_at) VALUES (?, ?, ?) "
            "ON CONFLICT(account_id) DO UPDATE SET deleted_at=excluded.deleted_at",
            (account_id, account_id, stamp),
        )
    return _plain({"ok": True, "account_id": account_id, "deleted_at": stamp, "accounts": _real_accounts()})


@router.post("/api/m/accounts/{account_id}/restore")
def account_restore(account_id: str, device: dict = Depends(device_from_request)):
    from invest.app import server

    with closing(server._conn()) as conn, conn:
        conn.execute("UPDATE account_profile SET deleted_at=NULL WHERE account_id=?", (account_id,))
    return _plain({"ok": True, "account_id": account_id, "accounts": _real_accounts()})


class CashAdjustBody(BaseModel):
    account_id: str | None
    action: Literal["set", "deposit", "withdraw"]
    amount: Decimal
    preview: bool = True
    revision: str | None = None


def _cash_shares(delta, balances):
    """按可用现金比例用最大余数法分摊，保留旧账本已有的分以下精度。"""
    if len(balances) == 1:
        return [delta]
    scale = max(2, *(-value.normalize().as_tuple().exponent for value in balances))
    weights = [max(0, int(value.scaleb(scale))) for value in balances]
    if not any(weights):
        weights = [1] * len(weights)
    total = sum(weights)
    units = int(abs(delta).scaleb(scale))
    parts, remainders = map(list, zip(*(divmod(units * weight, total) for weight in weights)))
    order = sorted(range(len(weights)), key=remainders.__getitem__, reverse=True)
    for index in order[:units - sum(parts)]:
        parts[index] += 1
    return [Decimal(part if delta >= 0 else -part).scaleb(-scale) for part in parts]


def _cash_change(account_id, action, amount, *, preview=False, revision=None, source="MOBILE"):
    from invest.app import server

    with closing(server._conn()) as conn, conn:
        conn.execute("BEGIN" if preview else "BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT a.account_id, COALESCE(NULLIF(p.name,''),a.account_id), a.cash, "
            "(SELECT COALESCE(MAX(seq),-1)+1 FROM ledger_cash_movement WHERE account_id=a.account_id) "
            "FROM ledger_account a LEFT JOIN account_profile p USING(account_id) "
            "WHERE a.account_type='REAL' AND p.deleted_at IS NULL AND (? IS NULL OR a.account_id=?) "
            "ORDER BY a.account_id", (account_id, account_id)
        ).fetchall()
        if not rows:
            raise HTTPException(400, "请选择在用的实盘账户。")
        day = server._today().isoformat()
        token = sha256(repr((day, account_id, action, amount.normalize(), rows)).encode()).hexdigest()
        if revision is not None and revision != token:
            raise HTTPException(409, "账户或现金流水已变化，请重新核对余额。")
        balances = [Decimal(row[2]) for row in rows]
        before = sum(balances)
        delta = {"set": amount - before, "deposit": amount, "withdraw": -amount}[action]
        shortfall = (amount - before) if (action == "withdraw" and amount > before) else Decimal(0)
        changes = []
        reference = f"{source}:{uuid4().hex}"
        for (identity, name, _, seq), cash, change in zip(rows, balances, _cash_shares(delta, balances)):
            after = cash + change
            changes.append(dict(account_id=identity, name=name, before=cash, delta=change, after=after))
            if preview or not change:
                continue
            kind = "DEPOSIT" if change > 0 else "WITHDRAW"
            if action == "set" and source == "MOBILE_CASH":
                kind = "CASH_ADJUST"
            conn.execute("UPDATE ledger_account SET cash=? WHERE account_id=?", (str(after), identity))
            conn.execute(
                "INSERT INTO ledger_cash_movement (account_id,seq,movement_type,signed_amount,effective_date,ref) "
                "VALUES (?,?,?,?,?,?)", (identity, seq, kind, str(change), day, reference)
            )
        return _plain(dict(preview=preview, revision=token, before=before, delta=delta, after=before + delta,
                           rows=changes, shortfall=shortfall))


@router.post("/api/m/cash/adjust")
def cash_adjust(body: CashAdjustBody, device: dict = Depends(device_from_request)):
    """account_id 为 null 代表全部实盘账户。支持一次直接保存，也兼容先预览后传 revision 防重放。"""
    if not body.amount.is_finite():
        raise HTTPException(400, "请输入有效的十进制金额。")
    if body.action != "set" and body.amount <= 0:
        raise HTTPException(400, "入金或出金金额须大于零。")
    return _cash_change(body.account_id, body.action, body.amount, preview=body.preview,
                        revision=body.revision, source="MOBILE_CASH")


class SetCashBody(BaseModel):
    cash: str


@router.post("/api/m/accounts/{account_id}/cash")
def account_set_cash(account_id: str, body: SetCashBody, device: dict = Depends(device_from_request)):
    """把该账户当前现金调整为指定金额（允许任意精度与负余额，记录资金调整，不丢历史）。"""
    target = _to_decimal(body.cash)
    if target is None:
        raise HTTPException(400, "请输入正确的十进制现金金额")
    _cash_change(account_id, "set", target)
    return _plain({"ok": True, "account_id": account_id, "cash": target, "accounts": _real_accounts()})


# ---------- 实盘持仓读取与维护 ----------

@router.get("/api/m/holdings")
def holdings(account: str = "", device: dict = Depends(device_from_request)):
    """全部（或某个）电脑实盘账户的持仓：数量、成本来自电脑账本，价格与前收来自电脑收盘/净值（QDII 滞后时按海外指数+汇率估算）。"""
    from invest.app import server
    from invest.modules.data import get_security
    from invest.modules.data.multi_asset_nav import _last_market_day
    from invest.modules.data.qdii_estimate import estimate_qdii_batch
    from invest.modules.portfolio.checkup import batch_checkup

    accts = _real_accounts()
    names = {a["account_id"]: a["name"] for a in accts}
    ids = [account] if account and account in names else list(names)
    today = server._today()
    last_closed = _last_market_day("SSE", datetime.now(kit.BJ))
    checked = batch_checkup(ids, today, include_dividend=False)
    qdii_inputs = [
        (h.code, h.name, h.price, h.price_date)
        for res in checked.values()
        for h in res["holdings"]
        if h.instrument_type == "OTC_FUND" and h.price is not None and h.price_date is not None
    ]
    qdii_ests = estimate_qdii_batch(qdii_inputs) if qdii_inputs else {}
    prev_cache: dict[tuple[str, date | None], tuple[Decimal | None, date | None]] = {}
    has_stale_multi = False
    positions, cash = [], Decimal(0)
    for aid in ids:
        result = checked[aid]
        acct_cash = result["totals"]["cash"] or Decimal(0)
        cash += acct_cash
        for h in result["holdings"]:
            cost_price = h.cost_total / h.qty if h.cost_total is not None and h.qty else None
            if h.instrument_type in ("OTC_FUND", "GOLD_ACCUM") and (h.price_date is None or h.price_date < last_closed):
                has_stale_multi = True
            est = qdii_ests.get((h.code, h.price_date)) if h.instrument_type == "OTC_FUND" else None
            if est is not None:
                eff_price = est.est_nav
                eff_price_date = est.est_date
                prev_price = est.prev_nav
                prev_date = est.prev_date
                eff_mv = eff_price * h.qty
                eff_pnl = (eff_mv - h.cost_total) if h.cost_total is not None else h.pnl
                eff_pnl_pct = (eff_pnl / h.cost_total) if (eff_pnl is not None and h.cost_total) else None
                price_is_estimated = True
                price_est_basis = est.basis_text
                price_est_tag = est.short_tag
            else:
                eff_price = h.price
                eff_price_date = h.price_date
                ckey = (h.security_id, h.price_date)
                if ckey not in prev_cache:
                    sec = get_security(h.security_id, today)
                    prev_cache[ckey] = _prev_asset_price(sec, h.price_date) if sec else (None, None)
                prev_price, prev_date = prev_cache[ckey]
                eff_mv = h.market_value
                eff_pnl = h.pnl
                eff_pnl_pct = h.pnl_pct
                price_is_estimated = False
                price_est_basis = None
                price_est_tag = None
            day_pnl = (eff_price - prev_price) * h.qty if (eff_price is not None and prev_price is not None and prev_price > 0) else None
            day_pct = (eff_price / prev_price - Decimal(1)) if (eff_price is not None and prev_price is not None and prev_price > 0) else None
            positions.append({
                "id": f"{aid}::{h.security_id}",
                "account_id": aid,
                "account_name": names.get(aid, aid),
                "security_id": h.security_id,
                "code": h.code,
                "name": h.name,
                "instrument_type": h.instrument_type,
                "board": h.board,
                "qty": h.qty,
                "sellable_qty": h.sellable_qty,
                "cost_total": h.cost_total,
                "cost_price": cost_price,
                "price": eff_price,
                "price_date": eff_price_date,
                "prev_price": prev_price,
                "prev_price_date": prev_date,
                "day_pnl": day_pnl,
                "day_pct": day_pct,
                "market_value": eff_mv,
                "pnl": eff_pnl,
                "pnl_pct": eff_pnl_pct,
                "price_is_estimated": price_is_estimated,
                "price_est_basis": price_est_basis,
                "price_est_tag": price_est_tag,
                "official_price": h.price,
                "official_price_date": h.price_date,
            })
    if has_stale_multi:
        _trigger_multi_asset_refresh(force=False)
    return _plain({"accounts": accts, "positions": positions, "cash": cash, "as_of": today})


class CommitRow(BaseModel):
    name: str = ""
    code: str = ""
    kind: str = "stock"          # stock / fund / gold / other
    qty: float | None = None
    sellable_qty: float | None = None
    cost_price: float | None = None
    price: float | None = None
    market_value: float | None = None
    unrealized_pnl: float | None = None


class CommitHoldingsBody(BaseModel):
    account: str
    mode: str = "replace"        # replace = 同证券覆盖为最新数量和成本；add = 同证券数量相加并摊薄成本
    cash: float | None = None
    rows: list[CommitRow]


def _commit_rows_to_account(account_name: str, rows: list[CommitRow], mode: str = "replace",
                            cash: float | None = None) -> dict:
    """把核对好的持仓行写入电脑账本（自动建实盘账户、自动匹配证券、写 Lot、可选更新现金）。"""
    from invest.app import server
    from invest.modules.imports import add_manual_rows, batch_detail, confirm, edit_row
    from invest.modules.imports.staging import _snapshot_security, match_security, qty_of
    from invest.modules.ledger import load_seed, load_state
    from invest.platform.runtime.paths import SEED_ROOT

    if not rows:
        raise HTTPException(400, "没有可写入的持仓")

    today = server._today()
    day_str = today.isoformat()

    # 先识别全部待写入证券；若整批零有效行，绝不提前建空户或改动账户现金（修 G08）
    matched_rows = []
    skipped = []
    for item in rows:
        code = (item.code or "").strip()
        name = (item.name or "").strip()
        is_fund = item.kind == "fund"
        sid, reason = match_security(code, name, today, fund=is_fund, off_exchange=is_fund)
        if not sid:
            skipped.append({"name": name, "code": code, "reason": reason or "证券代码/名称无法识别"})
            continue
        sec = _snapshot_security(sid, today, today)
        matched_rows.append((item, sid, sec))

    if not matched_rows:
        return {
            "account_id": (account_name or "").strip() or "我的账户",
            "applied": 0,
            "pending": 0,
            "observed": 0,
            "skipped": skipped,
            "error": skipped[0]["reason"] if skipped else "没有识别出有效证券",
        }

    opening_cash = _to_decimal(cash, Decimal("0")) or Decimal("0")
    account_id = _ensure_real_account(account_name, opening_cash=opening_cash)

    # 若是 add 模式，先查当前账本里已有的同证券持仓，把数量与加权成本合并后再走标准快照确认
    existing_by_sid: dict[str, tuple[Decimal, Decimal | None, Decimal | None]] = {}
    if mode == "add":
        conn = server._conn()
        try:
            state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
            for lot in state.lots:
                if lot.qty_remaining and lot.qty_remaining > 0:
                    quantity, basis, available = existing_by_sid.get(lot.security_id, (Decimal(0), Decimal(0), Decimal(0)))
                    basis = None if basis is None or lot.cost_basis is None else basis + lot.cost_basis
                    if lot.sellable_from is None:
                        available = None
                    elif available is not None and lot.sellable_from <= today:
                        available += lot.qty_remaining
                    existing_by_sid[lot.security_id] = quantity + lot.qty_remaining, basis, available
        finally:
            conn.close()

    staged_inputs = []
    for item, sid, sec in matched_rows:
        q_dec = _to_decimal(item.qty)
        cost_dec = _to_decimal(item.cost_price)
        mv_dec = _to_decimal(item.market_value)
        pnl_dec = _to_decimal(item.unrealized_pnl)

        available = _to_decimal(item.sellable_qty, q_dec)
        if mode == "add" and q_dec is not None and q_dec > 0:
            previous, basis, usable = existing_by_sid.get(sid, (Decimal(0), Decimal(0), Decimal(0)))
            if cost_dec is None and mv_dec is not None and pnl_dec is not None:
                cost_dec = (mv_dec - pnl_dec) / q_dec
            basis = None if basis is None or cost_dec is None else basis + cost_dec * q_dec
            available = None if usable is None or available is None else usable + available
            q_dec += previous
            cost_dec = basis / q_dec if basis is not None else None
            existing_by_sid[sid] = q_dec, basis, available
            if previous:
                mv_dec = pnl_dec = None

        row_dict: dict[str, object] = {
            "code": sec["code"],
            "name": sec["name"],
            "statement_as_of": day_str,
        }
        if sec.get("instrument_type") == "OTC_FUND":
            row_dict["asset_image"] = "fund"
            row_dict["name_confidence"] = 1.0
            row_dict["ocr_confidence"] = 1.0
            row_dict["quantity_unit"] = "份"
        elif sec.get("instrument_type") == "GOLD_ACCUM":
            row_dict["asset_image"] = "gold"
            row_dict["name_confidence"] = 1.0
            row_dict["ocr_confidence"] = 1.0
            row_dict["quantity_unit"] = "克"
        if q_dec is not None:
            row_dict["qty"] = str(int(q_dec)) if q_dec == int(q_dec) else str(q_dec.normalize())
        if available is not None:
            row_dict["sellable_qty"] = str(int(available)) if available == int(available) else str(available.normalize())
        if cost_dec is not None:
            row_dict["cost_price"] = str(cost_dec)
        if item.price is not None:
            row_dict["price"] = str(_to_decimal(item.price))
        if mv_dec is not None:
            row_dict["market_value"] = str(mv_dec)
        if pnl_dec is not None:
            row_dict["unrealized_pnl"] = str(pnl_dec)
        staged_inputs.append(row_dict)

    batch_id = add_manual_rows(account_id, staged_inputs)
    result = confirm(batch_id)
    applied_list = result.get("applied") or []
    # 仅在持仓实际确认入账后同步调整目标现金，避免持仓零入账却篡改现金
    if cash is not None and applied_list:
        target_cash = _to_decimal(cash)
        if target_cash is not None:
            _cash_change(account_id, "set", target_cash, source="IMPORT_CASH")
    _trigger_multi_asset_refresh()
    return {
        "account_id": account_id,
        "batch_id": batch_id,
        "applied": len(applied_list),
        "duplicates": len(result.get("duplicates") or []),
        "pending": len(result.get("pending") or []),
        "observed": len(result.get("observed") or []),
        "skipped": skipped,
    }


@router.post("/api/m/import/vision")
async def import_vision_api(request: Request, device: dict = Depends(device_from_request)):
    """多模态视觉模型识别持仓截图（支持 multipart/form-data 上传图片，或 JSON base64 数组）。

    直接调用电脑端配置的视觉模型（默认 Magpie codex/gpt-6.2-sol），不走脆弱的本地 OCR。
    返回结构化持仓行、券商名称提示、现金余额，供手机核对后一键入账电脑。
    """
    from invest.modules.imports.vision import parse_holdings_images

    ctype = (request.headers.get("content-type") or "").lower()
    images: list[tuple[str, bytes]] = []

    if "multipart/form-data" in ctype:
        form = await request.form()
        for item in form.getlist("files"):
            if isinstance(item, UploadFile) and item.filename:
                raw = await item.read()
                if raw:
                    images.append((item.filename, raw))
        if not images:
            for key in ("file", "image"):
                item = form.get(key)
                if isinstance(item, UploadFile):
                    raw = await item.read()
                    if raw:
                        images.append((item.filename or "screenshot.jpg", raw))
    else:
        body = await request.json()
        for idx, item in enumerate(body.get("images") or []):
            b64 = item.get("base64") if isinstance(item, dict) else str(item)
            name = (item.get("name") if isinstance(item, dict) else None) or f"screenshot_{idx + 1}.jpg"
            if not b64:
                continue
            if "," in b64 and b64.lstrip().startswith("data:"):
                b64 = b64.split(",", 1)[1]
            images.append((name, base64.b64decode(b64)))

    if not images:
        raise HTTPException(400, "请先选择至少一张持仓截图")

    try:
        parsed = parse_holdings_images(images)
    except Exception as exc:
        raise HTTPException(502, f"电脑视觉模型识图失败：{exc}") from exc

    parsed["accounts"] = _real_accounts()
    return _plain(parsed)


@router.post("/api/m/import/commit")
def import_commit_api(body: CommitHoldingsBody, device: dict = Depends(device_from_request)):
    """把手机上核对好的持仓（截图识别 / 手工录入 / 手机本地迁移）一键写入电脑实盘账本。"""
    out = _commit_rows_to_account(body.account, body.rows, mode=body.mode, cash=body.cash)
    out["accounts"] = _real_accounts()
    return _plain(out)


class UpsertHoldingBody(BaseModel):
    account: str
    code: str
    name: str = ""
    kind: str = "stock"
    qty: float
    cost_price: float = 0.0
    sellable_qty: float | None = None


@router.post("/api/m/holdings/upsert")
def holding_upsert(body: UpsertHoldingBody, device: dict = Depends(device_from_request)):
    """在电脑账本里新增或修改一只持仓（覆盖为新的数量与成本价）。"""
    row = CommitRow(
        name=body.name, code=body.code, kind=body.kind,
        qty=body.qty, sellable_qty=body.sellable_qty, cost_price=body.cost_price,
    )
    out = _commit_rows_to_account(body.account, [row], mode="replace")
    if not out.get("applied"):
        if out.get("observed"):
            raise HTTPException(400, "这只证券已有成交记录，本次只做了对账。请用「记录成交」增减仓。")
        raise HTTPException(400, out.get("error") or "这次修改尚未入账，请检查待确认的持仓。")
    return _plain(out)


@router.post("/positions/adjust")
def position_adjust(body: PositionEdit):
    from invest.app import server

    try:
        return _plain(adjust_position(body, server._today()))
    except (ValueError, LookupError, InvalidOperation) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/m/holdings/adjust")
def holding_adjust(body: PositionEdit, device: dict = Depends(device_from_request)):
    return position_adjust(body)


class DeleteHoldingBody(BaseModel):
    account: str
    security_id: str


@router.post("/api/m/holdings/delete")
def holding_delete(body: DeleteHoldingBody, device: dict = Depends(device_from_request)):
    """从电脑实盘账户清掉一只通过快照录入的持仓。"""
    from invest.modules.imports import drop_snapshot_position

    try:
        drop_snapshot_position(body.account, body.security_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _plain({"ok": True, "account": body.account, "security_id": body.security_id})


# ---------- 兼容旧版分步暂存批次接口 ----------

def _batch_view(batch_id: str) -> dict:
    from invest.modules.imports import batch_detail

    batch, rows = batch_detail(batch_id)
    out = []
    for row in rows:
        values, states = row["normalized_fields"], row["field_states"]
        reasons = [s.get("reason") for s in states.values() if isinstance(s, dict) and s.get("reason")
                   and s.get("status") not in ("CONFIRMED", None)]
        out.append({"row_id": row["row_id"], "status": row["row_status"],
                    "status_label": STATUS_LABELS.get(row["row_status"], row["row_status"]),
                    "reason": (row.get("reason") or (reasons[0] if reasons else None))
                    if row["row_status"] not in ("CONFIRMED", "READY", "APPLIED") else None,
                    "ocr": (row["raw_fields"] or {}).get("ocr_row"),
                    **{f: values.get(f) for f in ROW_FIELDS}})
    counts: dict[str, int] = {}
    for row in out:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return _plain({"batch_id": batch_id, "account_id": batch["account_id"], "source": batch["source_kind"],
                   "rows": out, "counts": counts})


class ManualBody(BaseModel):
    account: str
    rows: list[dict]


@router.post("/api/m/import/manual")
def import_manual(body: ManualBody, device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.modules.imports import add_manual_rows

    account_id = _ensure_real_account(body.account)
    day = server._today().isoformat()
    rows = []
    for r in body.rows:
        row = {k: str(v).strip() for k, v in r.items() if k in ROW_FIELDS and v not in (None, "")}
        if row:
            rows.append({**row, "statement_as_of": day})
    return _batch_view(add_manual_rows(account_id, rows))


@router.post("/api/m/import/screenshots")
def import_screenshots_api(account: str = Form(...), files: list[UploadFile] = File(...),
                           device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.modules.imports import import_screenshots

    account_id = _ensure_real_account(account)
    paths = [str(server._save_upload(f)) for f in files if f.filename]
    return _batch_view(import_screenshots(paths, account_id))


@router.get("/api/m/batch/{batch_id}")
def batch(batch_id: str, device: dict = Depends(device_from_request)):
    return _batch_view(batch_id)


class EditBody(BaseModel):
    row_id: str
    updates: dict


@router.post("/api/m/batch/{batch_id}/edit")
def batch_edit(batch_id: str, body: EditBody, device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.modules.imports import batch_detail, edit_row

    batch_info, rows = batch_detail(batch_id)
    row = next(r for r in rows if r["row_id"] == body.row_id)
    fields = (server.FILL_FIELDS if batch_info["statement_kind"] == "FILLS" else
              server.IMAGE_FIELDS if batch_info["source_kind"] == "IMAGE" else server.SNAPSHOT_FIELDS)
    updates = {f: str(server._cell(row, f)["input"] or "") for f in fields}
    updates.update({k: "" if v is None else str(v) for k, v in body.updates.items()})
    try:
        edit_row(batch_id, body.row_id, updates)
    except (LookupError, ValueError, ArithmeticError) as error:
        view = _batch_view(batch_id)
        view["error"] = str(error)
        return view
    return _batch_view(batch_id)


@router.post("/api/m/batch/{batch_id}/confirm")
def batch_confirm(batch_id: str, device: dict = Depends(device_from_request)):
    from invest.modules.imports import confirm

    result = confirm(batch_id)
    _trigger_multi_asset_refresh()
    view = _batch_view(batch_id)
    view["result"] = {k: len(v) for k, v in result.items() if isinstance(v, list)}
    return view


# ---------- 场外基金 / 积存金定时定投自动调仓（Web + 手机端共用） ----------

class OtcDcaPlanBody(BaseModel):
    plan_id: str | None = None
    account_id: str = Field(min_length=1)
    security_id: str = ""
    code: str = Field(min_length=1)
    name: str = ""
    instrument_type: str = "OTC_FUND"
    amount: float = Field(gt=0)
    fee_rate: float = Field(default=0.0015, ge=0)
    mode: Literal["snapshot", "trade"] = "snapshot"
    schedule_type: Literal["daily", "weekly", "weekdays", "biweekly", "monthly", "interval_days"] = "weekly"
    weekdays: list[int] = Field(default_factory=list)
    month_day: int | None = None
    interval_days: int | None = None
    holiday_policy: Literal["next_trading_day", "skip"] = "next_trading_day"
    start_date: str
    end_date: str | None = None
    enabled: bool = True
    note: str = ""


class OtcDcaRunBody(BaseModel):
    account_id: str = ""
    plan_id: str = ""
    dry_run: bool = False


def _dca_list_impl(account: str = "", include_deleted: bool = False) -> dict:
    from invest.app import server
    from invest.modules.portfolio import otc_dca

    return _plain({"plans": otc_dca.list_plans(account, include_deleted=include_deleted, as_of=server._today())})


def _dca_upsert_impl(body: OtcDcaPlanBody) -> dict:
    from invest.modules.portfolio import otc_dca

    try:
        plan = otc_dca.upsert_plan(
            plan_id=body.plan_id,
            account_id=body.account_id,
            security_id=body.security_id,
            code=body.code,
            name=body.name,
            instrument_type=body.instrument_type,
            amount=body.amount,
            fee_rate=body.fee_rate,
            mode=body.mode,
            schedule_type=body.schedule_type,
            weekdays=body.weekdays,
            month_day=body.month_day,
            interval_days=body.interval_days,
            holiday_policy=body.holiday_policy,
            start_date=body.start_date,
            end_date=body.end_date,
            enabled=body.enabled,
            note=body.note,
        )
    except (ValueError, LookupError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return _plain({"ok": True, "plan": plan})


def _dca_toggle_impl(plan_id: str) -> dict:
    from invest.modules.portfolio import otc_dca

    try:
        plan = otc_dca.toggle_plan(plan_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _plain({"ok": True, "plan": plan})


def _dca_delete_impl(plan_id: str) -> dict:
    from invest.modules.portfolio import otc_dca

    try:
        res = otc_dca.delete_plan(plan_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _plain(res)


def _dca_restore_impl(plan_id: str) -> dict:
    from invest.modules.portfolio import otc_dca

    try:
        plan = otc_dca.restore_plan(plan_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _plain({"ok": True, "plan": plan})


def _dca_run_impl(body: OtcDcaRunBody) -> dict:
    from invest.app import server
    from invest.modules.portfolio import otc_dca

    return _plain(otc_dca.run_due_dca_plans(
        as_of=server._today(),
        account_id=body.account_id,
        plan_id=body.plan_id,
        dry_run=body.dry_run,
    ))


@router.get("/api/dca-plans")
def dca_plans_list(account: str = "", include_deleted: bool = False):
    return _dca_list_impl(account, include_deleted=include_deleted)


@router.post("/api/dca-plans")
def dca_plans_upsert(body: OtcDcaPlanBody):
    return _dca_upsert_impl(body)


@router.post("/api/dca-plans/{plan_id}/toggle")
def dca_plans_toggle(plan_id: str):
    return _dca_toggle_impl(plan_id)


@router.delete("/api/dca-plans/{plan_id}")
def dca_plans_delete(plan_id: str):
    return _dca_delete_impl(plan_id)


@router.post("/api/dca-plans/{plan_id}/restore")
def dca_plans_restore(plan_id: str):
    return _dca_restore_impl(plan_id)


@router.post("/api/dca-plans/run")
def dca_plans_run(body: OtcDcaRunBody):
    return _dca_run_impl(body)


@router.get("/api/m/dca-plans")
def mobile_dca_plans_list(account: str = "", include_deleted: bool = False, device: dict = Depends(device_from_request)):
    return _dca_list_impl(account, include_deleted=include_deleted)


@router.post("/api/m/dca-plans")
def mobile_dca_plans_upsert(body: OtcDcaPlanBody, device: dict = Depends(device_from_request)):
    return _dca_upsert_impl(body)


@router.post("/api/m/dca-plans/{plan_id}/toggle")
def mobile_dca_plans_toggle(plan_id: str, device: dict = Depends(device_from_request)):
    return _dca_toggle_impl(plan_id)


@router.delete("/api/m/dca-plans/{plan_id}")
def mobile_dca_plans_delete(plan_id: str, device: dict = Depends(device_from_request)):
    return _dca_delete_impl(plan_id)


@router.post("/api/m/dca-plans/{plan_id}/restore")
def mobile_dca_plans_restore(plan_id: str, device: dict = Depends(device_from_request)):
    return _dca_restore_impl(plan_id)


@router.post("/api/m/dca-plans/run")
def mobile_dca_plans_run(body: OtcDcaRunBody, device: dict = Depends(device_from_request)):
    return _dca_run_impl(body)


@router.get("/api/system/auto-heal")
def system_auto_heal_status():
    from invest.modules.jobs import auto_heal

    incidents = auto_heal.open_incidents()
    return _plain({
        "status": "open" if incidents else "healthy",
        "open_count": len(incidents),
        "incidents": incidents,
        "alerts": auto_heal.health_alert_lines(),
        "ticket_path": str(auto_heal.TICKET_MD_PATH),
    })
