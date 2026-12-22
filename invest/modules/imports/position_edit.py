from contextlib import closing
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_DOWN
from hashlib import sha256
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from invest.modules.imports import staging
from invest.modules.ledger import FeeItem, Fill, Lot, apply_fill, init_schema, load_seed, load_state, save_state, sellable_qty, total_qty
from invest.platform import calendar
from invest.platform.runtime.paths import SEED_ROOT


class PositionEdit(BaseModel):
    account: str
    security_id: str
    expected_qty: Decimal = Field(gt=0)
    action: Literal["add", "reduce", "set", "clear"]
    mode: Literal["snapshot", "trade"] = "snapshot"
    unit: Literal["qty", "amount", "percent"] = "qty"
    value: Decimal = Field(default=Decimal(0), ge=0)
    price: Decimal | None = Field(default=None, gt=0)
    fee: Decimal = Field(default=Decimal(0), ge=0)
    cost: Decimal | None = None
    sellable: Decimal | None = Field(default=None, ge=0)
    traded_on: date | None = None
    note: str = ""
    preview: bool = True
    revision: str | None = None

    def target(self, fractional):
        if self.action == "clear":
            return Decimal(0)
        amount = self.value
        if self.unit == "amount":
            if not self.price:
                raise ValueError("按金额换算需要填写单价。")
            amount /= self.price
        elif self.unit == "percent":
            amount = self.expected_qty * amount / 100
        if self.unit == "percent" and self.value == 100:
            amount = self.expected_qty
        elif self.unit != "qty":
            amount = amount.quantize(Decimal("0.000001") if fractional else Decimal(1), rounding=ROUND_DOWN)
        if not fractional and amount != int(amount):
            raise ValueError("场内证券请填写整数股或份，场外基金和积存金可填小数。")
        if self.action == "set":
            if amount == 0:
                return Decimal(0)
            return amount
        if amount <= 0:
            raise ValueError("加仓或减仓数量需大于零。")
        return self.expected_qty + (amount if self.action == "add" else -amount)


def _basis(lots):
    if any(item.cost_basis is None and item.qty_remaining for item in lots):
        return None
    return sum((item.cost_basis for item in lots if item.qty_remaining), Decimal(0))


def _snapshot(edit, state, lots, target, basis, reference, day, exchange):
    identity = edit.security_id
    if edit.fee and (edit.action != "add" or not edit.price):
        raise ValueError("快照费用只计入本次加仓成本，请填写加仓单价。")
    if edit.action == "set" and edit.cost is not None:
        total = edit.cost * target
    elif basis is None:
        total = None
    elif edit.action == "add" and edit.price:
        total = basis + (target - edit.expected_qty) * edit.price + edit.fee
    else:
        total = basis * target / edit.expected_qty
    available = edit.sellable
    if available is None and all(item.sellable_from for item in lots):
        available = max(Decimal(0), sellable_qty(state, identity, day) + target - edit.expected_qty)
    if available is not None and (available > target or (exchange in staging.LISTED and int(available) != available)):
        raise ValueError("可用数量不能超过调整后的总量，场内数量需为整数。")
    if edit.action == "add" and edit.price and basis is None and edit.sellable is None:
        added = target - edit.expected_qty
        state.lots.append(Lot(reference, identity, "OPENING", None, day, added,
                              added * edit.price + edit.fee, "CONFIRMED"))
        return dict(qty=target, sellable_qty=available, statement_as_of=day.isoformat(),
                    cost_price=None, cost_basis=None)
    linked = {sale.lot_id for sale in state.lot_close_allocations}
    state.lots = [item for item in state.lots if item.security_id != identity or
                  item.origin == "BUY" or item.lot_id in linked]
    for item in state.lots:
        if item.security_id == identity and item.qty_remaining:
            item.qty_remaining = 0
            item.cost_basis = Decimal(0)
    pieces = [(target, None, reference)] if available is None else [(available, day, reference)]
    if available is not None and target > available:
        market = exchange if exchange in staging.LISTED else "SSE"
        pieces.append((target - available, calendar.next_trading_day(market, day), reference + ":次日可卖"))
    allocated = Decimal(0)
    for index, (quantity, start, lot_id) in enumerate(pieces):
        if not quantity:
            continue
        cost = None
        if total is not None:
            cost = total - allocated if index == len(pieces) - 1 else total * quantity / target
            allocated += cost
        state.lots.append(Lot(lot_id, identity, "OPENING", None, start, quantity, cost,
                              "CONFIRMED" if cost is not None else "PENDING"))
    return dict(qty=target, sellable_qty=available, statement_as_of=day.isoformat(),
                cost_price=total / target if total is not None and target else None, cost_basis=total)


def _record_trade(edit, state, security, delta, reference, today):
    day = edit.traded_on
    if not edit.price or not day:
        raise ValueError("请填写实际成交日和成交价。")
    if day > today or day < state.account.opening_as_of:
        raise ValueError("成交日需在建账日和今天之间。")
    if any(item.security_id == edit.security_id and item.trading_date > day for item in state.fills):
        raise ValueError("这只证券已有更晚的成交。可按最新券商账单修正持仓，原成交记录会保留。")
    exchange = security["exchange"]
    if exchange in staging.LISTED and not calendar.is_trading_day(exchange, day):
        raise ValueError("这一天场内休市，请填写实际成交日。")
    if not delta:
        raise ValueError("记录成交需要有数量变化。")
    instrument = state.rules.rule_instrument_type(edit.security_id, exchange, security["code"],
                                                    security["instrument_type"], day, security=security)
    side = "BUY" if delta > 0 else "SELL"
    if side == "SELL":
        needed = -delta - sellable_qty(state, edit.security_id, day)
        for lot in list(state.lots):
            if needed <= 0:
                break
            if lot.security_id != edit.security_id or lot.origin != "OPENING" or lot.sellable_from or not lot.qty_remaining:
                continue
            confirmed = min(needed, lot.qty_remaining)
            if confirmed < lot.qty_remaining:
                basis = None if lot.cost_basis is None else lot.cost_basis * confirmed / lot.qty_remaining
                state.lots.append(Lot(reference + ":可用", edit.security_id, "OPENING", None, day,
                                      confirmed, basis, lot.basis_status))
                lot.qty_remaining -= confirmed
                if basis is not None:
                    lot.cost_basis -= basis
            else:
                lot.sellable_from = day
            needed -= confirmed
        if needed > 0:
            raise ValueError(f"成交日还有 {needed} 股或份未到可卖日。请核对成交日或券商可用数量。")
    stamp = datetime.combine(day, datetime.now(staging.BJ).timetz())
    fill = Fill(reference, reference, edit.security_id, exchange, security["board"], instrument,
                side, abs(delta), edit.price, day, stamp, "IMPORT")
    fees = [FeeItem("OTHER", edit.fee, "IMPORT:TOTAL", "ACTUAL")] if edit.fee else []
    previous = state.as_of
    apply_fill(state, fill, fees, calendar)
    state.fills.sort(key=lambda item: item.trading_date)
    state.as_of = max(day, previous) if previous else day
    return dict(qty=abs(delta), side=side, price=edit.price, fee_total=edit.fee, trading_date=day.isoformat(),
                executed_at=stamp.isoformat(), order_id=reference, source_fill_id=reference)


def adjust_position(edit: PositionEdit, today: date, *, db_path: Path | None = None):
    if db_path is not None:
        conn_raw = sqlite3.connect(db_path)
        conn_raw.row_factory = sqlite3.Row
        init_schema(conn_raw)
        ctx = closing(conn_raw)
    else:
        ctx = closing(staging._connect())
    with ctx as conn:
        conn.execute("BEGIN" if edit.preview else "BEGIN IMMEDIATE")
        found = conn.execute("SELECT account_type FROM ledger_account WHERE account_id=?", (edit.account,)).fetchone()
        if not found or found[0] not in ("REAL", "PAPER"):
            raise ValueError("请打开这笔持仓所属的具体账户。")
        state = load_state(conn, edit.account, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
        identity = edit.security_id
        if total_qty(state, identity) != edit.expected_qty:
            raise ValueError("这笔持仓的数量已变化，请刷新后按新数量调整。")
        lots = [item for item in state.lots if item.security_id == identity and item.qty_remaining]
        basis = _basis(lots)
        cash = state.cash
        revision = sha256(repr((edit.account, lots, cash)).encode()).hexdigest()
        if edit.revision and edit.revision != revision:
            raise ValueError("核对后持仓、成本或现金有变化，请重新核对。")
        trade = edit.mode == "trade"
        security = staging._snapshot_security(identity, edit.traded_on if trade and edit.traded_on else today, today)
        target = edit.target(security["instrument_type"] in ("OTC_FUND", "GOLD_ACCUM"))
        delta = target - edit.expected_qty
        if target < 0:
            raise ValueError("减仓数量超过当前持仓。")
        row_id = uuid4().hex
        reference = "IMPORT:" + row_id
        if trade:
            fields = _record_trade(edit, state, security, delta, reference, today)
        else:
            fields = _snapshot(edit, state, lots, target, basis, reference, today, security["exchange"])
        remaining = _basis([item for item in state.lots if item.security_id == identity])
        fields.update(security_id=identity, code=security["code"], name=security["name"], exchange=security["exchange"],
                      position_edit=True)
        realized = None
        if trade and delta < 0:
            released = [item for item in state.lot_close_allocations if item.fill_id == reference]
            if all(item.cost_released is not None for item in released):
                realized = -delta * edit.price - edit.fee - sum(item.cost_released for item in released)
        result = dict(account=edit.account, security_id=identity, name=security["name"], before=edit.expected_qty,
                      after=target, delta=delta, old_cost=basis / edit.expected_qty if basis is not None else None,
                      cost=remaining / target if remaining is not None and target else None, realized=realized,
                      cash_before=cash, cash_after=state.cash, preview=edit.preview, revision=revision)
        if not edit.preview:
            batch_id = uuid4().hex
            label = {"add": "加仓", "reduce": "减仓", "clear": "清仓", "set": "修改总量"}[edit.action]
            conn.execute("INSERT INTO imports_batch (batch_id,account_id,source_kind,format_id,statement_kind,"
                         "received_at,status,raw_name) VALUES (?,?,'MANUAL','generic',?,?,'CONFIRMED',?)",
                         (batch_id, edit.account, "FILLS" if trade else "POSITION_SNAPSHOT",
                          datetime.now(timezone.utc).isoformat(), f"{security['name']} · {label} · {edit.note}".rstrip(" ·")))
            conn.execute("INSERT INTO imports_row (row_id,batch_id,line_number,raw_fields,normalized_fields,"
                         "field_states,row_status,target_fact_ref) VALUES (?,?,1,?,?,'{}','APPLIED',?)",
                         (row_id, batch_id, edit.model_dump_json(), staging._json(fields), reference))
            save_state(conn, state)
            result["batch_id"] = batch_id
        return result
