"""本地工作台 v0：FastAPI + Jinja2 服务端渲染，离线可用。

一个界面：左侧炭黑栏切换 持仓体检 / 导入 / 导入记录 / 账户。
- 只监听 127.0.0.1；外网经 NAS 分享平台"网页应用"转发，路径前缀与重定向由 NAS 改写，
  所以页面里的链接一律写成 href/src/action 里的根路径，提交后 303 跳转。
- 当前账户放在查询参数 account 里，不用 cookie。
- 所有导入走浏览器上传，原文件存进 数据\\上传\\，远程也能用。
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from invest.modules.data import get_security, ingest_daily, resolve
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.imports import (
    add_manual_rows, batch_detail, confirm, confirm_row_security, diff_against_ledger,
    drop_snapshot_position, edit_row, import_csv, import_screenshots, list_batches,
)
from invest.modules.imports.staging import _exchange
from invest.modules.ledger import (
    Account, AccountState, CashMovement, apply_corporate_actions, init_schema, load_seed, load_state,
    save_state,
)
from invest.modules.portfolio import checkup, render_checkup_html
from invest.modules.portfolio.report_html import BOARD_LABELS, INSTRUMENT_LABELS
from invest.platform.runtime.paths import ACCOUNTS_DB, DATA_ROOT, PROJECT_ROOT, SEED_ROOT

BJ = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent
UPLOAD_ROOT = DATA_ROOT / "上传"
REPORT_ROOT = PROJECT_ROOT / "报告" / "持仓体检"

app = FastAPI(title="投资工作台", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")

REFRESH: dict[str, dict] = {}   # 账户 → 后台补价状态
# 持仓按市值从大到小用同一陶土色系由深到浅，现金用米灰：一种意思一种颜色。
SEGMENT_COLORS = ("#8c3b22", "#b55432", "#c66f4c", "#d38a69", "#dea488", "#e6bba5", "#eecdbd")

STATUS_LABELS = {"CONFIRMED": "可入账", "PENDING": "待确认", "APPLIED": "已入账",
                 "OBSERVED": "仅对账", "DUPLICATE": "重复", "MISSING": "未提供"}
BATCH_LABELS = {"STAGED": "待确认", "PARTIAL": "部分入账", "CONFIRMED": "已入账", "DUPLICATE_FILE": "重复文件"}
KIND_LABELS = {"POSITION_SNAPSHOT": "持仓快照", "FILLS": "成交明细"}
SOURCE_LABELS = {"CSV": "券商导出文件", "IMAGE": "持仓截图", "MANUAL": "手工录入"}
FIELD_LABELS = {"code": "代码", "name": "名称", "qty": "数量", "sellable_qty": "可用",
                "cost_price": "成本价", "price": "现价", "market_value": "市值", "unrealized_pnl": "浮动盈亏",
                "statement_as_of": "快照日", "trading_date": "成交日", "executed_at": "成交时刻",
                "side": "方向", "fee_total": "费用合计", "commission": "佣金", "stamp": "印花税",
                "transfer": "过户费", "handling": "经手费", "other_fee": "其他费用",
                "source_fill_id": "成交编号", "order_id": "委托编号", "security_id": "证券", "exchange": "交易所"}
SNAPSHOT_FIELDS = ("code", "name", "qty", "sellable_qty", "cost_price", "price", "statement_as_of")
IMAGE_FIELDS = ("code", "name", "qty", "sellable_qty", "cost_price", "price", "market_value", "unrealized_pnl")
FILL_FIELDS = ("code", "name", "trading_date", "executed_at", "side", "qty", "price", "fee_total",
               "source_fill_id", "order_id")


# ---------- 格式化 ----------

def _money(value):
    return "—" if value is None else f"{Decimal(value):,.2f}"


def _qty(value):
    return "—" if value is None else f"{int(value):,}"


def _price(value):
    if value is None:
        return "—"
    text = f"{Decimal(value):.3f}"
    return text[:-1] if text.endswith("0") else text


def _pct(value):
    return "—" if value is None else f"{Decimal(value) * 100:.2f}%"


def _signed(value):
    return "" if value is None else ("up" if Decimal(value) > 0 else "down" if Decimal(value) < 0 else "")


templates.env.filters.update(money=_money, qty=_qty, price=_price, pct=_pct, signed=_signed)
templates.env.globals.update(STATUS_LABELS=STATUS_LABELS, BATCH_LABELS=BATCH_LABELS, KIND_LABELS=KIND_LABELS,
                             SOURCE_LABELS=SOURCE_LABELS, FIELD_LABELS=FIELD_LABELS,
                             BOARD_LABELS=BOARD_LABELS, INSTRUMENT_LABELS=INSTRUMENT_LABELS)


def _today():
    return datetime.now(BJ).date()


def _bj(text):
    return datetime.fromisoformat(text).astimezone(BJ).strftime("%m-%d %H:%M") if text else "—"


templates.env.filters["bj"] = _bj


def _url(path, **params):
    params = {key: value for key, value in params.items() if value not in (None, "")}
    return path + ("?" + urlencode(params) if params else "")


templates.env.globals["url"] = _url


# ---------- 账户 ----------

def _conn():
    conn = sqlite3.connect(ACCOUNTS_DB)
    init_schema(conn)
    return conn


def _accounts():
    conn = _conn()
    rows = conn.execute("SELECT account_id, account_type, cash, as_of FROM ledger_account ORDER BY account_id").fetchall()
    conn.close()
    # 验收例子写的"虚构"账户不进工作台。
    return [{"account_id": a, "account_type": t, "cash": Decimal(c), "as_of": d}
            for a, t, c, d in rows if "虚构" not in a]


def _state(account_id):
    conn = _conn()
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    conn.close()
    return state


def _page(request, template, account, **context):
    accounts = _accounts()
    return templates.TemplateResponse(request, template, {
        "account": account, "accounts": accounts, "now": datetime.now(BJ).strftime("%Y-%m-%d %H:%M"),
        "section": template.split(".")[0], **context})


def _back(path, **params):
    return RedirectResponse(_url(path, **params), status_code=303)


@app.get("/", response_class=HTMLResponse)
def home(account: str | None = None):
    accounts = _accounts()
    if not accounts:
        return _back("/accounts")
    return _back("/checkup", account=account or accounts[0]["account_id"])


# ---------- 持仓体检 ----------

def _held(account_id):
    return sorted({lot.security_id for lot in _state(account_id).lots if lot.qty_remaining})


def _refresh_job(account_id, end):
    status = REFRESH[account_id]
    try:
        ids = _held(account_id)
        status["total"] = len(ids)
        result = ingest_daily(ids, end - timedelta(days=20), end)
        failed = {source: info["errors"] for source, info in result["sources"].items() if info["errors"]}
        # 同时把快照日 / 买入日之后已实施的分红、送转记进账本（同一行动只处理一次）。
        state = _state(account_id)
        records = apply_corporate_actions(state, load_corporate_actions().to_dict("records"), end)
        conn = _conn()
        save_state(conn, state)
        conn.close()
        applied = [r for r in records if r["status"] == "APPLIED"]
        status.update(state="done", rows=result["rows_written"], failed=failed, actions=len(applied))
    except Exception as error:   # 后台线程的错误要显示在页面上，不能只留在控制台
        status.update(state="error", message=f"{type(error).__name__}: {error}")
    status["finished"] = datetime.now(BJ).strftime("%H:%M:%S")


@app.post("/checkup/refresh")
def refresh(account: str = Form(...), on: str = Form("")):
    if REFRESH.get(account, {}).get("state") != "running":
        REFRESH[account] = {"state": "running", "started": datetime.now(BJ).strftime("%H:%M:%S")}
        threading.Thread(target=_refresh_job, args=(account, _today()), daemon=True).start()
    return _back("/checkup", account=account, on=on)


@app.get("/checkup", response_class=HTMLResponse)
def checkup_page(request: Request, account: str, on: str = ""):
    on_date = date.fromisoformat(on) if on else _today()
    result = checkup(account, on_date)
    totals = result["totals"]
    total_assets = None if totals["market_value"] is None else totals["market_value"] + totals["cash"]
    pnl_known = [h.pnl for h in result["holdings"] if h.pnl is not None]
    cost_known = [h.cost_total for h in result["holdings"] if h.pnl is not None]
    pnl_total = sum(pnl_known, Decimal("0")) if pnl_known else None
    pnl_ratio = pnl_total / sum(cost_known, Decimal("0")) if pnl_known and sum(cost_known, Decimal("0")) else None
    holdings = sorted(result["holdings"], key=lambda h: h.market_value or Decimal("-1"), reverse=True)
    segments = []
    if total_assets:
        for index, h in enumerate(holdings[:7]):
            segments.append({"label": h.name, "share": h.market_value / total_assets, "color": SEGMENT_COLORS[index]})
        rest = sum((h.market_value for h in holdings[7:]), Decimal("0"))
        if rest:
            segments.append({"label": f"其余 {len(holdings) - 7} 只", "share": rest / total_assets, "color": "#ead7cb"})
        if totals["cash"]:
            segments.append({"label": "现金", "share": totals["cash"] / total_assets, "color": "var(--cash)"})
        for segment in segments:
            segment["width"] = round(float(segment["share"]) * 100, 3)
    return _page(request, "checkup.html", account, result=result, holdings=holdings, on=on_date.isoformat(),
                 total_assets=total_assets, pnl_total=pnl_total, pnl_ratio=pnl_ratio, segments=segments,
                 pnl_count=len(pnl_known),
                 refresh=REFRESH.get(account), cash_weight=None if total_assets in (None, 0) else totals["cash"] / total_assets)


@app.get("/checkup/report")
def checkup_report(account: str, on: str):
    on_date = date.fromisoformat(on)
    path = REPORT_ROOT / f"持仓体检_{account}_{on_date.isoformat()}.html"
    render_checkup_html(checkup(account, on_date), path)
    return FileResponse(path, media_type="text/html", filename=path.name)


# ---------- 导入 ----------

def _save_upload(upload: UploadFile) -> Path:
    stamp = datetime.now(BJ)
    folder = UPLOAD_ROOT / stamp.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stamp:%H%M%S}_{Path(upload.filename).name}"
    path.write_bytes(upload.file.read())
    return path


@app.get("/import", response_class=HTMLResponse)
def import_page(request: Request, account: str, error: str = ""):
    return _page(request, "import.html", account, batches=list_batches(account, 12), today=_today().isoformat(),
                 error=error, manual_rows=range(8))


@app.post("/import/file")
def import_file(account: str = Form(...), kind: str = Form(...), file: UploadFile = File(...)):
    path = _save_upload(file)
    try:
        batch = import_csv(path, account, kind)
    except ValueError as error:   # 老式二进制 xls 之类，把原因带回页面
        return _back("/import", account=account, error=str(error).replace(path.name, file.filename))
    return _back(f"/batch/{batch}", account=account)


@app.post("/import/screenshots")
def import_images(account: str = Form(...), files: list[UploadFile] = File(...)):
    paths = [str(_save_upload(item)) for item in files if item.filename]
    return _back(f"/batch/{import_screenshots(paths, account)}", account=account)


@app.post("/import/manual")
async def import_manual(request: Request):
    form = await request.form()
    account = form["account"]
    rows = []
    for index in range(8):
        row = {field: str(form.get(f"{field}_{index}", "")).strip()
               for field in ("code", "name", "qty", "sellable_qty", "cost_price")}
        if row["code"] or row["name"]:
            row = {key: value for key, value in row.items() if value}
            row["statement_as_of"] = form.get("statement_as_of") or _today().isoformat()
            rows.append(row)
    if not rows:
        return _back("/import", account=account, error="手工录入一行都没填")
    return _back(f"/batch/{add_manual_rows(account, rows)}", account=account)


@app.get("/batches", response_class=HTMLResponse)
def batches_page(request: Request, account: str):
    return _page(request, "batches.html", account, batches=list_batches(account, 200))


def _candidates(reason):
    if not reason or "候选：" not in reason:
        return []
    ids = [item.strip() for item in reason.split("候选：", 1)[1].split(",")]
    return [get_security(security_id, _today()) for security_id in ids]


def _cell(row, field):
    """核对页一格：显示文字、状态、原因，以及修改框里预填的值（没认准时预填识别原文）。"""
    values, states = row["normalized_fields"], row["field_states"]
    value = values.get(field)
    state = states.get(field) or {"status": "CONFIRMED" if value not in (None, "") else "MISSING"}
    if field == "code":
        state = states.get("security_id", state) if values.get("security_id") or "security_id" in states else state
    raw = state.get("raw_text")
    if field == "executed_at" and value:
        value = datetime.fromisoformat(value).astimezone(BJ).strftime("%H:%M:%S")
    if field == "side" and value:
        text = {"BUY": "买入", "SELL": "卖出"}.get(value, value)
    elif field in ("qty", "sellable_qty") and value is not None:
        text = _qty(value)
    elif field in ("market_value", "unrealized_pnl", "fee_total") and value is not None:
        text = _money(value)
    elif field in ("cost_price", "price") and value is not None:
        text = _price(value)
    else:
        text = value if value not in (None, "") else raw
    if field == "code" and not values.get("security_id"):
        text = values.get("code") or raw
        state = {**state, "reason": "代码未识别，填上 6 位代码"}
    return {"field": field, "text": text, "status": state["status"], "reason": state.get("reason"),
            "input": value if value not in (None, "") else (raw or "")}


@app.get("/batch/{batch_id}", response_class=HTMLResponse)
def batch_page(request: Request, batch_id: str, account: str, done: str = "", error: str = ""):
    batch, rows = batch_detail(batch_id)
    fields = (FILL_FIELDS if batch["statement_kind"] == "FILLS" else
              IMAGE_FIELDS if batch["source_kind"] == "IMAGE" else SNAPSHOT_FIELDS)
    for row in rows:
        reason = row["field_states"].get("security_id", {}).get("reason")
        row["candidates"] = _candidates(reason) if row["row_status"] == "PENDING" else []
        row["cells"] = [_cell(row, field) for field in fields]
        row["ocr"] = row["raw_fields"].get("ocr_row")
    diff = None
    if batch["statement_kind"] == "POSITION_SNAPSHOT" and any(r["row_status"] in ("APPLIED", "OBSERVED") for r in rows):
        diff = diff_against_ledger(account, batch_id).to_dict("records")
        fills = {fill.security_id for fill in _state(account).fills}
        for item in diff:
            item["name"] = get_security(item["security_id"], _today())["name"] if item["security_id"] else None
            item["droppable"] = item["broker_qty"] is None and item["security_id"] not in fills
    counts = {}
    for row in rows:
        counts[row["row_status"]] = counts.get(row["row_status"], 0) + 1
    return _page(request, "batch.html", account, batch=batch, rows=rows, fields=fields, diff=diff,
                 counts=counts, done=done, error=error)


@app.post("/batch/{batch_id}/edit")
async def batch_edit(request: Request, batch_id: str):
    form = await request.form()
    updates = {key[2:]: str(value) for key, value in form.items() if key.startswith("f_")}
    try:
        edit_row(batch_id, form["row_id"], updates)
    except (LookupError, ValueError, ArithmeticError) as error:   # 代码查不到、数字写错：原因带回页面
        message = str(error)
        for key, label in FIELD_LABELS.items():
            message = message.replace(f"{key} 填的", f"{label}填的")
        return _back(f"/batch/{batch_id}", account=form["account"], error=f"这一行没改成：{message}")
    return _back(f"/batch/{batch_id}", account=form["account"])


@app.post("/batch/{batch_id}/pick")
def batch_pick(batch_id: str, account: str = Form(...), row_id: str = Form(...), security_id: str = Form(...)):
    confirm_row_security(batch_id, row_id, security_id)
    return _back(f"/batch/{batch_id}", account=account)


@app.post("/batch/{batch_id}/confirm")
def batch_confirm(batch_id: str, account: str = Form(...)):
    result = confirm(batch_id)
    done = "，".join(f"{label} {len(result.get(key, []))} 行" for key, label in
                    (("applied", "入账"), ("observed", "仅对账"), ("duplicates", "重复"), ("pending", "仍待确认"))
                    if result.get(key))
    return _back(f"/batch/{batch_id}", account=account, done=done or result.get("status", "没有可入账的行"))


@app.post("/positions/drop")
def drop_position(account: str = Form(...), security_id: str = Form(...), back: str = Form(...)):
    drop_snapshot_position(account, security_id)
    return RedirectResponse(back, status_code=303)


# ---------- 账户 ----------

@app.get("/accounts", response_class=HTMLResponse)
def accounts_page(request: Request, account: str = "", error: str = ""):
    return _page(request, "accounts.html", account, today=_today().isoformat(), error=error)


@app.post("/accounts/new")
def account_new(account_id: str = Form(...), account_type: str = Form("REAL"),
                cash: str = Form("0"), as_of: str = Form("")):
    account_id = account_id.strip()
    if any(a["account_id"] == account_id for a in _accounts()):
        return _back("/accounts", error=f"已有账户 {account_id}")
    state = AccountState(Account(account_id, account_type, opening_cash=Decimal(cash.replace(",", "") or "0"),
                                 opening_as_of=date.fromisoformat(as_of) if as_of else _today()))
    conn = _conn()
    save_state(conn, state)
    conn.close()
    return _back("/import", account=account_id)


@app.post("/accounts/cash")
def account_cash(account: str = Form(...), cash: str = Form(...)):
    """按券商当前资金校准：差额记一笔现金调整，不改历史。"""
    state = _state(account)
    target = Decimal(cash.replace(",", ""))
    difference = target - state.cash
    if difference:
        today = _today()
        state.cash = target
        state.cash_movements.append(CashMovement("CASH_ADJUST", difference, today,
                                                 f"WORKBENCH:{datetime.now(BJ):%Y%m%d%H%M%S}"))
    conn = _conn()
    save_state(conn, state)
    conn.close()
    return _back("/accounts", account=account)
