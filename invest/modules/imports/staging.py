"""导入材料、逐字段状态、确认入账和差异表；只拥有 imports_ 表。"""
import json
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from uuid import uuid4

import pandas as pd

from invest.modules.data import (
    ensure_gold_accum, ensure_otc_fund, get_security, lookup_by_name, remember_alias, resolve, search_otc_fund,
)
from invest.modules.ledger import (
    FeeItem, Fill, Lot, apply_fill, load_seed, load_state, save_state, total_qty,
)
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT
from .formats import FORMATS

BJ = timezone(timedelta(hours=8))
FEE_FIELDS = {"commission": "COMMISSION", "stamp": "STAMP", "transfer": "TRANSFER",
              "handling": "HANDLING", "other_fee": "OTHER"}
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS imports_batch (
        batch_id TEXT PRIMARY KEY, account_id TEXT, source_kind TEXT, file_sha256 TEXT,
        format_id TEXT, statement_kind TEXT, received_at TEXT, status TEXT,
        duplicate_of TEXT, raw_name TEXT, encoding TEXT, raw_content BLOB)""",
    """CREATE TABLE IF NOT EXISTS imports_row (
        row_id TEXT PRIMARY KEY, batch_id TEXT, line_number INTEGER,
        raw_fields TEXT, normalized_fields TEXT, field_states TEXT,
        row_status TEXT, reason TEXT, dedup_key TEXT, target_fact_ref TEXT)""",
)


def _connect():
    ACCOUNTS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ACCOUNTS_DB)
    conn.row_factory = sqlite3.Row
    with conn:
        for sql in SCHEMA:
            conn.execute(sql)
    return conn


def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def _exchange(code):
    if len(code) != 6 or not code.isdigit():
        return None
    if code.startswith(("6", "5")):
        return "SSE"
    if code.startswith(("0", "3", "1")):
        return "SZSE"
    if code.startswith(("4", "8", "92")):
        return "BSE"
    return None


LISTED = ("SSE", "SZSE", "BSE")
# 银行和支付平台的积存金、账户金都按上海金交所 Au99.99 克价走，统一记成一只"积存金"。
GOLD_WORDS = re.compile(r"积存金|存金|黄金积存|账户金|纸黄金|如意金|AU99\.?99", re.I)


def _plain(text):
    return "".join((text or "").casefold().split()).replace("（", "(").replace("）", ")")


def match_security(code, name, day):
    """认证券：名称别名 → 积存金 → 场内代码 → 场外基金代码 → 场外基金名称。返回 (security_id, 认不出的原因)。
    同一个 6 位代码场内有就按场内（券商持仓），场内没有再按场外基金（支付宝、银行、基金公司持仓）。"""
    code = (code or "").strip().upper()
    if name:
        candidates = lookup_by_name(name, day)
        if len(candidates) == 1:
            return candidates[0], None
        if len(candidates) > 1:
            return None, "名称别名存在多个候选：" + ", ".join(candidates)
    if GOLD_WORDS.search(code) or GOLD_WORDS.search(name or ""):
        return ensure_gold_accum(fetch_nav=False)["security_id"], None
    reason = "代码和名称都没认出来"
    exchange = _exchange(code)
    if exchange:
        try:
            return resolve(exchange, code, day), None
        except LookupError as error:
            reason = str(error)
    if re.fullmatch(r"[0-9]{6}", code):
        try:
            return ensure_otc_fund(code, name, fetch_nav=False)["security_id"], None
        except LookupError as error:
            return None, str(error)
    if name:
        hits = search_otc_fund(name, limit=5)
        exact = [hit for hit in hits if _plain(hit["name"]) == _plain(name)]
        if len(exact) == 1 or len(hits) == 1:
            pick = (exact or hits)[0]
            return ensure_otc_fund(pick["code"], pick["name"], fetch_nav=False)["security_id"], None
        if hits:
            return None, ("名称对应多只场外基金：" + "、".join(f"{hit['name']}（{hit['code']}）" for hit in hits)
                          + "，在代码格填上 6 位代码")
    return None, reason


def _qty_value(number, exchange):
    """场内证券按整股；场外基金份额、积存金克数可以带小数。返回 (值, 不能用的原因)。"""
    if number == number.to_integral_value():
        return int(number), None
    if exchange in LISTED:
        return None, "股/份数量不是整数"
    return str(number.normalize()), None


def qty_of(value):
    """账本用的数量：整数原样，小数（存成文字）转 Decimal。"""
    return value if isinstance(value, int) or value is None else Decimal(value)


def _normalize(raw, spec, kind, received_at):
    values, states = {}, {}
    for field, aliases in spec.aliases.items():
        text = next((str(raw[key]).strip() for key in aliases
                     if raw.get(key) is not None and str(raw[key]).strip()), None)
        values[field] = text
        states[field] = {"status": "MISSING" if text is None else "CONFIRMED",
                         "reason": "材料未提供" if text is None else "列名映射",
                         "raw_text": text}

    def pending(field, reason):
        states[field].update(status="PENDING", reason=reason)
        values[field] = None

    for field in ("qty", "sellable_qty", "cost_price", "price", "fee_total", *FEE_FIELDS):
        if values[field] is None:
            continue
        try:
            number = Decimal(values[field].replace(",", ""))
        except InvalidOperation:
            pending(field, "数值含义不明确")
            continue
        if not number.is_finite() or number < 0:
            pending(field, "数值含义不明确")
        elif field in ("qty", "sellable_qty"):
            values[field] = number     # 认出证券后再按场内整股 / 场外小数定
        else:
            values[field] = str(number)

    unit = values["quantity_unit"] or spec.quantity_unit
    if unit not in ("股", "份", "股/份", "克"):
        for field in ("qty", "sellable_qty"):
            if values[field] is not None:
                pending(field, f"数量单位 {unit} 待确认，未换算")
    states["qty"]["unit"] = unit
    states["sellable_qty"]["unit"] = unit
    for field in ("cost_price", "price", "fee_total", *FEE_FIELDS):
        states[field]["unit"] = spec.money_unit

    for field in ("trading_date", "statement_as_of"):
        if values[field] is not None:
            parsed = pd.to_datetime(values[field], errors="coerce")
            if pd.isna(parsed):
                pending(field, "日期无法识别")
            else:
                values[field] = parsed.date().isoformat()
    if values["side"] is not None:
        side = {"BUY": "BUY", "B": "BUY", "买": "BUY", "买入": "BUY",
                "证券买入": "BUY", "普通买入": "BUY", "SELL": "SELL", "S": "SELL",
                "卖": "SELL", "卖出": "SELL", "证券卖出": "SELL", "普通卖出": "SELL"}
        normalized_side = side.get(values["side"].upper())
        if normalized_side is None:
            pending("side", "业务方向待确认")
        else:
            values["side"] = normalized_side
    if values["executed_at"] is not None:
        text = values["executed_at"]
        if len(text) == 6 and text.isdigit():
            text = f"{text[:2]}:{text[2:4]}:{text[4:]}"
        if values["trading_date"] and ":" in text and len(text) <= 8:
            text = values["trading_date"] + " " + text
        parsed = pd.to_datetime(text, errors="coerce") if ":" in text else pd.NaT
        if pd.isna(parsed):
            pending("executed_at", "缺少明确成交时刻，不编造时分秒")
        else:
            moment = parsed.to_pydatetime()
            moment = moment.replace(tzinfo=BJ) if moment.tzinfo is None else moment
            values["executed_at"] = moment.astimezone(timezone.utc).isoformat()
            if values["trading_date"] is None and states["trading_date"]["status"] == "MISSING":
                values["trading_date"] = moment.astimezone(BJ).date().isoformat()
                states["trading_date"].update(status="CONFIRMED", reason="由明确成交时刻取得北京时间交易日")

    day = date.fromisoformat(values["trading_date"] or values["statement_as_of"] or
                            received_at.astimezone(BJ).date().isoformat())
    exchange = _exchange(values["code"] or "")
    name = next((str(raw[key]).strip() for key in
                 ("name", "证券名称", "股票名称", "证券简称", "基金名称", "基金简称", "产品名称", "名称")
                 if raw.get(key)), None)
    values["name"] = name
    security_id, reason = match_security(values["code"], name, day)
    if security_id:
        security = get_security(security_id, day)
        exchange, values["code"] = security["exchange"], security["code"]
        values["name"] = name or security["name"]
    for field in ("qty", "sellable_qty"):
        if isinstance(values[field], Decimal):
            values[field], problem = _qty_value(values[field], exchange)
            if problem:
                pending(field, problem)
    values.update(exchange=exchange, security_id=security_id)
    states["security_id"] = {"status": "CONFIRMED" if security_id else "PENDING",
                              "reason": "证券主数据匹配" if security_id else reason}
    required = ["security_id", "qty"]
    if kind == "FILLS":
        required += ["side", "price", "trading_date", "executed_at"]
    if values["qty"] == 0:
        pending("qty", "零数量不生成账本事实")
    ready = all(states[field]["status"] == "CONFIRMED" for field in required)
    for field, value in values.items():
        if field in states:
            states[field]["value"] = value
    return values, states, "CONFIRMED" if ready else "PENDING"


def stage_rows(account_id, rows, statement_kind, format_id, file_sha256=None,
               raw_content=None, raw_name=None, encoding=None, source_kind="CSV"):
    batch_id = uuid4().hex
    received_at = datetime.now(timezone.utc)
    # 先认完证券再开写事务：认场外基金、积存金时要往同一个库登记新证券，开着写事务会把自己锁住。
    normalized = [_normalize(raw, FORMATS[format_id], statement_kind, received_at) for raw in rows]
    conn = _connect()
    with conn:
        duplicate = None if file_sha256 is None else conn.execute(
            "SELECT batch_id FROM imports_batch WHERE account_id=? AND file_sha256=? ORDER BY received_at LIMIT 1",
            (account_id, file_sha256)).fetchone()
        conn.execute("INSERT INTO imports_batch VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (batch_id, account_id, source_kind, file_sha256, format_id, statement_kind,
                      received_at.isoformat(), "DUPLICATE_FILE" if duplicate else "STAGED",
                      duplicate[0] if duplicate else None, raw_name, encoding, raw_content))
        for line, (raw, (values, states, status)) in enumerate(zip(rows, normalized), 2):
            key = None
            if statement_kind == "FILLS":
                key = _json([account_id, "FILL", values["source_fill_id"]]) if values["source_fill_id"] else _json(
                    [account_id, "LINE", file_sha256 or batch_id, line])
            conn.execute("INSERT INTO imports_row VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (uuid4().hex, batch_id, line, _json(raw), _json(values), _json(states),
                          "DUPLICATE" if duplicate else status,
                          "重复文件" if duplicate else None, key, None))
    conn.close()
    return batch_id


def _rows(conn, batch_id):
    result = []
    for item in conn.execute("SELECT * FROM imports_row WHERE batch_id=? ORDER BY line_number", (batch_id,)):
        row = dict(item)
        for field in ("raw_fields", "normalized_fields", "field_states"):
            row[field] = json.loads(row[field])
        result.append(row)
    return result


def list_pending(batch_id):
    """返回尚未提交的行及逐字段状态，供预览明确字段和待确认字段。"""
    conn = _connect()
    rows = _rows(conn, batch_id)
    conn.close()
    return [row for row in rows if row["row_status"] not in ("APPLIED", "DUPLICATE", "OBSERVED")]


def _fees(values):
    # 明确总额优先，避免总额和分项重复扣费；缺项仍在 field_states 中保留。
    if values["fee_total"] is not None:
        return [FeeItem("OTHER", Decimal(values["fee_total"]), "IMPORT:TOTAL", "ACTUAL")]
    return [FeeItem(kind, Decimal(values[field]), f"IMPORT:{field}", "ACTUAL")
            for field, kind in FEE_FIELDS.items() if values[field] is not None]


def confirm_row_security(batch_id, row_id, security_id):
    """用户指定证券后确认该字段，记住材料名称；其他不明字段继续待确认。"""
    conn = _connect()
    batch = dict(conn.execute("SELECT * FROM imports_batch WHERE batch_id=?", (batch_id,)).fetchone())
    row = next(row for row in _rows(conn, batch_id) if row["row_id"] == row_id)
    values, states = row["normalized_fields"], row["field_states"]
    day = date.fromisoformat(values.get("trading_date") or values.get("statement_as_of") or
                            datetime.fromisoformat(batch["received_at"]).astimezone(BJ).date().isoformat())
    security = get_security(security_id, day)
    name = values["name"]
    if name:
        remember_alias(name, security_id, day)
    for field, value in (("security_id", security_id), ("code", security["code"]),
                         ("exchange", security["exchange"]), ("name", name)):
        values[field] = value
        states[field] = {"status": "CONFIRMED", "reason": "用户指定证券并确认",
                         "value": value}
    required = ["security_id", "qty"]
    if batch["source_kind"] == "IMAGE":
        required = list(states)
    elif batch["statement_kind"] == "FILLS":
        required += ["side", "price", "trading_date", "executed_at"]
    status = "CONFIRMED" if all(states[field]["status"] == "CONFIRMED" for field in required) else "PENDING"
    with conn:
        conn.execute("UPDATE imports_row SET normalized_fields=?, field_states=?, row_status=?, reason=NULL "
                     "WHERE batch_id=? AND row_id=?",
                     (_json(values), _json(states), status, batch_id, row_id))
    conn.close()
    return status


def confirm(batch_id, row_ids=None):
    """确认明确的行并保存账本；不明证券/数量/成交事实继续暂存。"""
    conn = _connect()
    batch = dict(conn.execute("SELECT * FROM imports_batch WHERE batch_id=?", (batch_id,)).fetchone())
    if batch["status"] == "DUPLICATE_FILE":
        conn.close()
        return {"applied": [], "duplicates": [], "pending": [], "status": "重复文件"}
    rules = load_seed(SEED_ROOT / "A股交易规则种子.csv")
    state = load_state(conn, batch["account_id"], rules)
    result = {"applied": [], "duplicates": [], "pending": [], "observed": []}
    updates = []
    seen = set()
    for row in _rows(conn, batch_id):
        if row_ids is not None and row["row_id"] not in row_ids:
            continue
        if row["row_status"] in ("APPLIED", "DUPLICATE", "OBSERVED"):
            continue
        if row["row_status"] == "PENDING":
            result["pending"].append(row["row_id"])
            continue
        values = row["normalized_fields"]
        ref = f"IMPORT:{row['row_id']}"
        status, reason = "APPLIED", None
        if batch["statement_kind"] == "POSITION_SNAPSHOT":
            security_id = values["security_id"]
            if any(fill.security_id == security_id for fill in state.fills):
                # 有成交记录的证券由成交驱动，快照只对账，不把同一持仓再加一次。
                status, reason, ref = "OBSERVED", "该证券已有成交记录，本次快照仅对账", None
            else:
                # 只靠快照记的证券：以本次快照为准，替换上次的期初批次（掌门 11-17 定）。
                replaced = [lot for lot in state.lots if lot.security_id == security_id]
                state.lots = [lot for lot in state.lots if lot.security_id != security_id]
                if replaced:
                    reason = "以本次快照为准，替换上次快照的数量与成本"
                # 期初批次按券商"可用"拆分：可用部分快照日起可卖，其余下一交易日起可卖；
                # 没给可用数量、或可用大于总数（多半是识别错）时可卖日期留空，体检显示待确认。
                # 快照日缺省取导入当天（北京时间）。
                cost = values["cost_price"]
                as_of = date.fromisoformat(values.get("statement_as_of") or datetime.fromisoformat(
                    batch["received_at"]).astimezone(BJ).date().isoformat())
                qty, sellable = qty_of(values["qty"]), qty_of(values.get("sellable_qty"))
                exchange = values["exchange"] if values["exchange"] in LISTED else "SSE"   # 场外按上交所交易日
                pieces = ([(ref, qty, None)] if sellable is None or sellable > qty else
                          [(ref, sellable, as_of),
                           (ref + ":次日可卖", qty - sellable, calendar.next_trading_day(exchange, as_of))])
                for lot_id, qty, sellable_from in pieces:
                    if qty:
                        state.lots.append(Lot(lot_id, values["security_id"], "OPENING", None, sellable_from,
                                              qty, None if cost is None else Decimal(cost) * qty,
                                              "PENDING" if cost is None else "CONFIRMED"))
        else:
            duplicate = row["dedup_key"] in seen or conn.execute(
                "SELECT row_id FROM imports_row WHERE dedup_key=? AND row_status='APPLIED' LIMIT 1",
                (row["dedup_key"],)).fetchone()
            if duplicate:
                status, reason, ref = "DUPLICATE", "重复成交", None
            else:
                day = date.fromisoformat(values["trading_date"])
                security = get_security(values["security_id"], day)
                fill = Fill(ref, values["order_id"], values["security_id"], values["exchange"],
                            security["board"], rules.rule_instrument_type(
                                values["security_id"], values["exchange"], security["code"],
                                security["instrument_type"], day, security=security), values["side"],
                            qty_of(values["qty"]), Decimal(values["price"]), day,
                            datetime.fromisoformat(values["executed_at"]), "IMPORT")
                apply_fill(state, fill, _fees(values), calendar)
                seen.add(row["dedup_key"])
        result[{"APPLIED": "applied", "DUPLICATE": "duplicates", "OBSERVED": "observed"}[status]].append(row["row_id"])
        updates.append((status, reason, ref, row["row_id"]))
    # save_state 自带事务；嵌在同一事务中时它会提交此前的导入状态，保持事实与去重同步。
    with conn:
        conn.executemany("UPDATE imports_row SET row_status=?, reason=?, target_fact_ref=? WHERE row_id=?", updates)
        pending = conn.execute("SELECT count(*) FROM imports_row WHERE batch_id=? AND row_status IN ('PENDING','CONFIRMED')",
                               (batch_id,)).fetchone()[0]
        conn.execute("UPDATE imports_batch SET status=? WHERE batch_id=?",
                     ("PARTIAL" if pending else "CONFIRMED", batch_id))
        save_state(conn, state)
    conn.close()
    return result


def drop_snapshot_position(account_id, security_id):
    """用户确认某只只靠快照记的证券已清仓：删掉它的期初批次。有成交记录的证券要靠导入卖出成交。"""
    conn = _connect()
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    if any(fill.security_id == security_id for fill in state.fills):
        conn.close()
        raise ValueError(f"{security_id} 有成交记录，请导入卖出成交，不能直接清掉")
    state.lots = [lot for lot in state.lots if lot.security_id != security_id]
    save_state(conn, state)
    conn.close()


def diff_against_ledger(account_id, batch_id) -> pd.DataFrame:
    """快照数量逐只对比；成交单没有期末持仓，券商数量留空，不当作持仓。"""
    conn = _connect()
    batch = conn.execute("SELECT statement_kind FROM imports_batch WHERE batch_id=?", (batch_id,)).fetchone()
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    observations = {}
    for row in _rows(conn, batch_id):
        values = row["normalized_fields"]
        key = values["security_id"] or f"UNKNOWN:{values['code']}"
        observations[key] = values
    for lot in state.lots:
        if lot.qty_remaining and lot.security_id not in observations:
            observations[lot.security_id] = {"security_id": lot.security_id, "code": None,
                                            "qty": None, "sellable_qty": None}
    result = []
    for values in observations.values():
        security_id = values["security_id"]
        broker_qty = qty_of(values["qty"]) if batch["statement_kind"] == "POSITION_SNAPSHOT" else None
        ledger_qty = total_qty(state, security_id) if security_id else None
        result.append({"security_id": security_id, "code": values["code"], "broker_qty": broker_qty,
                       "ledger_qty": ledger_qty, "difference": None if broker_qty is None or ledger_qty is None
                       else broker_qty - ledger_qty, "broker_sellable_qty": values["sellable_qty"]})
    conn.close()
    return pd.DataFrame(result, columns=["security_id", "code", "broker_qty", "ledger_qty", "difference", "broker_sellable_qty"], dtype=object)


NUMBER_FIELDS = ("qty", "sellable_qty", "cost_price", "price", "market_value", "unrealized_pnl",
                 "fee_total", *FEE_FIELDS)


def batch_detail(batch_id):
    """核对页用：批次信息（不含原始字节）与全部行。"""
    conn = _connect()
    batch = dict(conn.execute("SELECT * FROM imports_batch WHERE batch_id=?", (batch_id,)).fetchone())
    batch.pop("raw_content")
    rows = _rows(conn, batch_id)
    conn.close()
    return batch, rows


def list_batches(account_id, limit=30):
    """最近的导入批次和各状态行数，新的在前。"""
    conn = _connect()
    result = []
    for item in conn.execute("SELECT batch_id, raw_name, source_kind, statement_kind, received_at, status "
                             "FROM imports_batch WHERE account_id=? ORDER BY received_at DESC LIMIT ?",
                             (account_id, limit)):
        batch = dict(item)
        batch["counts"] = dict(conn.execute("SELECT row_status, count(*) FROM imports_row WHERE batch_id=? "
                                            "GROUP BY row_status", (batch["batch_id"],)).fetchall())
        result.append(batch)
    conn.close()
    return result


def _is_number(text):
    try:
        return Decimal(text).is_finite()
    except InvalidOperation:
        return False


def edit_row(batch_id, row_id, updates: dict):
    """核对页改字段：提交的字段一律记为用户确认（留空记为未提供）；填了代码就按代码重新匹配证券。
    用户看过并提交后，只有证券、数量（成交单另加方向、价格、日期、时刻）必须明确，其余留空不挡入账。"""
    conn = _connect()
    batch = dict(conn.execute("SELECT * FROM imports_batch WHERE batch_id=?", (batch_id,)).fetchone())
    row = next(row for row in _rows(conn, batch_id) if row["row_id"] == row_id)
    values, states = row["normalized_fields"], row["field_states"]
    for field, text in updates.items():
        if field == "code":
            continue
        text = text.strip().replace(",", "")
        if not text:
            value = None
        elif field in NUMBER_FIELDS and not _is_number(text):
            raise ValueError(f"{field} 填的「{text}」不是数字")
        elif field in ("qty", "sellable_qty"):
            value = Decimal(text)      # 认完证券再按场内整股 / 场外小数定
        elif field in NUMBER_FIELDS:
            value = str(Decimal(text))
        elif field in ("trading_date", "statement_as_of"):
            value = date.fromisoformat(text).isoformat()
        elif field == "executed_at":
            day = updates.get("trading_date") or values.get("trading_date")
            value = datetime.fromisoformat(f"{day} {text}").replace(tzinfo=BJ).astimezone(timezone.utc).isoformat()
        else:
            value = text
        values[field] = value
        states[field] = {**states.get(field, {}), "status": "MISSING" if value is None else "CONFIRMED",
                         "reason": "用户核对后留空" if value is None else "用户核对并确认", "value": value}
    code = updates.get("code", "").strip()
    if code:
        day = date.fromisoformat(values.get("trading_date") or values.get("statement_as_of") or
                                datetime.fromisoformat(batch["received_at"]).astimezone(BJ).date().isoformat())
        security_id, reason = match_security(code, None, day)
        if security_id is None:
            raise LookupError(f"代码「{code}」{reason}")
        security = get_security(security_id, day)
        if values.get("name"):
            remember_alias(values["name"], security_id, day)
        for field, value in (("security_id", security_id), ("code", security["code"]),
                             ("exchange", security["exchange"])):
            values[field] = value
            states[field] = {"status": "CONFIRMED", "reason": "用户填写代码并确认", "value": value}
    for field in ("qty", "sellable_qty"):
        if isinstance(values.get(field), Decimal):
            values[field], problem = _qty_value(values[field], values.get("exchange"))
            if problem:
                values[field] = None
                states[field] = {**states[field], "status": "PENDING", "reason": problem, "value": None}
    required = ["security_id", "qty"]
    if batch["statement_kind"] == "FILLS":
        required += ["side", "price", "trading_date", "executed_at"]
    ready = (all(states.get(field, {}).get("status") == "CONFIRMED" for field in required)
             and not any(state["status"] == "PENDING" for state in states.values()))
    status = "CONFIRMED" if ready else "PENDING"
    with conn:
        conn.execute("UPDATE imports_row SET normalized_fields=?, field_states=?, row_status=?, reason=NULL "
                     "WHERE batch_id=? AND row_id=?", (_json(values), _json(states), status, batch_id, row_id))
    conn.close()
    return status
