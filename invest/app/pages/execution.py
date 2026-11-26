"""策略执行与条件单页面及 JSON 接口。"""
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import csv
import io
from typing import Literal
import re

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, model_validator

from invest.app import kit
from invest.modules.reporting import open_tools
from invest.modules.simulation import execution as engine
from invest.modules.simulation import portfolio_paper
from invest.modules.simulation.paper import paper_accounts
from invest.platform import calendar as exchange_calendar

router = APIRouter()
NAV = [dict(group="线 2 · 选股", title="条件单与执行", path="/execution", section="execution",
            order=40, icon="<path d='M2.5 12.5 6 8.5l3 2 4.5-6M10.5 4.5h3v3'/>")]
API = "/execution/api"


def _asof():
    now = datetime.now(kit.BJ)
    return now.date() - timedelta(days=now.time() < time(15))


def _sec(code):
    if not re.fullmatch(r"(?:(?:sh|sz|bj))?\d{6}", code.strip(), re.I):
        raise HTTPException(422, f"请输入六位证券代码：{code}")
    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"证券主数据中未找到 {code}")
    return sec


def _bars(sec, start, end, warmup=0):
    return engine.market_bars(sec, start - timedelta(days=warmup), end)


class Span(BaseModel):
    code: str
    start: date
    end: date

    @model_validator(mode="after")
    def ordered(self):
        if self.end < self.start or self.end > _asof():
            raise ValueError("测算起止日期须按顺序，且只使用已收盘日线")
        return self


class CreateAccount(BaseModel):
    name: str = Field(min_length=1)
    cash: Decimal = Field(gt=0)
    day: date = Field(default_factory=kit.today)


class Manual(BaseModel):
    account_id: str
    code: str
    side: Literal["BUY", "SELL"]
    price: Decimal = Field(gt=0)
    qty: int = Field(gt=0)
    day: date | None = None


class Condition(BaseModel):
    code: str
    account_id: str | None = None
    side: Literal["BUY", "SELL"] = "BUY"
    kind: Literal["above", "below", "high", "range"]
    threshold: Decimal | None = Field(default=None, gt=0)
    lower: Decimal | None = Field(default=None, gt=0)
    upper: Decimal | None = Field(default=None, gt=0)
    lookback: int = Field(default=20, ge=1, le=250)
    order_price: Decimal = Field(gt=0)
    qty: int = Field(ge=100, multiple_of=100)
    start: date = Field(default_factory=kit.today)

    @model_validator(mode="after")
    def levels(self):
        if self.kind in ("above", "below") and self.threshold is None:
            raise ValueError("价格上破或下破需填写触发价")
        if self.kind == "range" and (self.lower is None or self.upper is None or self.lower >= self.upper):
            raise ValueError("区间下限须小于上限")
        return self


class ConditionScan(BaseModel):
    id: str | None = None
    mode: Literal["latest", "replay"] = "latest"
    start: date | None = None
    end: date | None = None


class Trail(Span):
    price: float = Field(gt=0)
    activation: float = Field(default=0.15, ge=0)
    drawdown: float = Field(default=0.05, gt=0, lt=1)
    hard: float = Field(default=0.08, gt=0, lt=1)
    atr_multiple: float | None = Field(default=None, gt=0)


class Grid(Span):
    lower: float = Field(gt=0)
    upper: float = Field(gt=0)
    count: int = Field(ge=1, le=100)
    spacing: Literal["linear", "ratio"] = "linear"
    qty: int = Field(ge=100, multiple_of=100)
    locked_ratio: Decimal = Field(default=Decimal("0.30"), ge=0, lt=1)
    save: bool = False

    @model_validator(mode="after")
    def levels(self):
        if self.upper <= self.lower:
            raise ValueError("网格上限须大于下限")
        return self


class DCA(Span):
    budget: float = Field(gt=0)
    period: Literal["week", "fortnight", "month"]
    mode: Literal["ma", "pe"] = "ma"
    low_factor: float = Field(default=2, ge=1)
    high_factor: float = Field(default=0.5, ge=0, le=1)
    window: int = Field(default=60, ge=2, le=500)
    low: float | None = None
    high: float | None = None
    save: bool = False

    @model_validator(mode="after")
    def levels(self):
        if self.low is None:
            self.low = 0.2 if self.mode == "pe" else -0.05
        if self.high is None:
            self.high = 0.8 if self.mode == "pe" else 0.05
        if self.low >= self.high or (self.mode == "pe" and not 0 <= self.low < self.high <= 1):
            raise ValueError("低估界线须小于高估界线，PE 分位须在 0 到 1 之间")
        return self


class Repo(BaseModel):
    exchange: Literal["SSE", "SZSE"]
    term: Literal[1, 2, 3, 4, 7]
    cash: Decimal = Field(gt=0)
    annual_rate: Decimal = Field(ge=0)
    day: date


class IPO(BaseModel):
    id: str | None = None
    kind: Literal["新股", "可转债"]
    code: str = Field(pattern=r"^\d{6}$")
    name: str = Field(min_length=1)
    subscribe_day: date
    pay_day: date | None = None
    price: Decimal | None = Field(default=None, gt=0)
    cap: Decimal | None = Field(default=None, ge=0)


class BasketItem(BaseModel):
    code: str
    qty: int | None = None
    amount: Decimal | None = None
    price: Decimal | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def target(self):
        if (self.qty is None) == (self.amount is None):
            raise ValueError("每个标的只填写目标变动股数或金额之一")
        return self


class Split(BaseModel):
    day: date = Field(default_factory=kit.today)
    slot_count: int = Field(default=8, ge=2, le=240)
    basket: list[BasketItem] = Field(min_length=1)


class AlertCheck(BaseModel):
    period: Literal["D", "W"]
    kind: Literal["close_ma", "rsi", "volume_ma", "close_price"]
    operator: Literal[">", ">=", "<", "<="]
    window: int = Field(ge=1, le=250)
    value: float = Field(ge=0)


class Alert(BaseModel):
    name: str = Field(min_length=1)
    pool: Literal["holding", "watch", "custom"]
    account_id: str = ""
    codes: list[str] = Field(default_factory=list)
    logic: Literal["AND", "OR"] = "AND"
    conditions: list[AlertCheck] = Field(min_length=1)

    @model_validator(mode="after")
    def targets(self):
        if self.pool == "custom" and not self.codes:
            raise ValueError("自定义池至少填写一只证券")
        if self.pool == "holding" and not self.account_id:
            raise ValueError("持仓池需要选择账户")
        return self


class AlertScan(BaseModel):
    id: str
    day: date | None = None


@router.get("/execution", response_class=HTMLResponse)
def page(request: Request, account: str = ""):
    return kit.page(request, "execution.html", account, paper=paper_accounts(), ports=portfolio_paper.list_portfolios(),
                    today=kit.today(), asof=_asof())


def _port_manual(body, sec, day, bars):
    """组合模拟盘（PORT:*）的单笔试算：用该盘现金与持仓判断能否在当日成交区间成交，不写入账本。"""
    detail = portfolio_paper.portfolio_detail(body.account_id)
    if detail is None:
        raise HTTPException(404, f"未找到组合模拟盘 {body.account_id}")

    def reject(reason):
        return {"status": "REJECTED", "reason": reason, "trading_date": day}

    if body.qty % 100:
        return reject("组合模拟盘每笔须为 100 股或 100 份的整数倍")
    if bars.empty or bars.iloc[-1].trading_date != day or bars.iloc[-1].volume <= 0:
        return reject("当日没有可交易日线")
    bar = bars.iloc[-1]
    if not Decimal(str(bar.low)) <= body.price <= Decimal(str(bar.high)):
        return reject("委托价未进入当日成交价格区间")
    amount = float(body.price) * body.qty
    fee = portfolio_paper.calc_fee(portfolio_paper._instrument_type_of(sec["code"]), body.side, amount)
    cash = detail["cash"]
    if body.side == "BUY":
        if cash < amount + fee:
            return reject(f"现金不足：需 {amount + fee:,.2f} 元，该盘现金 {cash:,.2f} 元")
        cash_after = cash - amount - fee
    else:
        held = next((row["qty"] for row in detail["holdings"] if row["code"] == sec["code"]), 0)
        if held < body.qty:
            return reject(f"持仓不足：该盘持有 {held}，欲卖 {body.qty}")
        cash_after = cash + amount - fee
    return {"status": "FILLED", "trading_date": day, "price": body.price, "qty": body.qty, "fees": round(fee, 2),
            "cash_after": round(cash_after, 2),
            "reason": f"{detail['account']['name']}：委托价在 {day} 成交区间内可成交（试算，未写入模拟盘账本）"}


def _pool_security_ids(alert):
    pool, account = alert["pool"], alert["account_id"]
    if pool == "watch":
        linked = open_tools.linked_watch(account or open_tools.GLOBAL_ACCOUNT)
        return list(dict.fromkeys([*engine.pool_ids(pool, account), *(row["security_id"] for row in linked)]))
    if pool == "holding" and account.startswith("PORT:"):
        return [_sec(row["code"])["security_id"] for row in portfolio_paper.portfolio_detail(account)["holdings"]]
    return engine.pool_ids(pool, account)


@router.post(API + "/accounts")
def create_account(body: CreateAccount):
    return engine.create_account(body.name, body.cash, body.day)


@router.post(API + "/manual")
def manual(body: Manual):
    sec = _sec(body.code)
    day = body.day or _asof()
    if day > _asof():
        raise HTTPException(422, "只能使用已收盘日线")
    bars = _bars(sec, day, day, 32)
    if body.day is None and not bars.empty:
        day = bars.trading_date.iloc[-1]
    if body.account_id.startswith("PORT:"):
        return _port_manual(body, sec, day, bars)
    return engine.sandbox_order(body.account_id, sec, body.side, body.price, body.qty, day, bars)


@router.post(API + "/conditions")
def condition_create(body: Condition):
    sec = _sec(body.code)
    if body.account_id and not any(row["account_id"] == body.account_id
                                   for row in [*paper_accounts(), *portfolio_paper.list_portfolios()]):
        raise HTTPException(422, "条件单只能关联模拟账户（含组合模拟盘）或观察池")
    return engine.save("conditions", {**body.model_dump(), "code": sec["code"], "name": sec["name"]})


@router.post(API + "/conditions/scan")
def condition_scan(body: ConditionScan):
    end = body.end or _asof()
    if end > _asof():
        raise HTTPException(422, "只能使用已收盘日线")
    orders = engine.records("conditions", body.id)
    results = []
    for order in orders:
        start = body.start or date.fromisoformat(order["start"])
        sec = _sec(order["code"])
        latest = body.mode == "latest"
        load_start = max(start, end - timedelta(days=21)) if latest and not order.get("trigger_day") else start
        bars = _bars(sec, load_start, end, max(50, 3 * order["lookback"]))
        if latest and not body.start and order.get("trigger_day") and date.fromisoformat(order["trigger_day"]) <= end:
            # 重扫已触发委托时，补记原信号的次日开盘结果。
            day = date.fromisoformat(order["trigger_day"])
            result = engine.condition_result(bars, order, day, end, False)
        else:
            result = engine.condition_result(bars, order, load_start, end, latest)
        if latest and not body.start and result["trigger_day"]:
            engine.save("conditions", {**{k: v for k, v in order.items() if k != "id"},
                                       "trigger_day": result["trigger_day"]}, order["id"])
        results.append({**order, **result})
    return {"mode": body.mode, "orders": results}


@router.post(API + "/trail")
def trail(body: Trail):
    sec = _sec(body.code)
    bars = _bars(sec, body.start, body.end, 90)
    return engine.trail(bars, body.start, body.end, body.price, body.activation,
                        body.drawdown, body.hard, body.atr_multiple)


@router.post(API + "/grid")
def grid(body: Grid):
    sec = _sec(body.code)
    tick = Decimal("0.001" if sec["instrument_type"].startswith("ETF") else "0.01")
    result = engine.grid(_bars(sec, body.start, body.end), body.start, body.end,
                         body.lower, body.upper, body.count, body.spacing, body.qty, body.locked_ratio, tick)
    if body.save:
        plan = engine.save("grids", {**body.model_dump(), "code": sec["code"], "name": sec["name"]})
        result["plan_id"] = plan["id"]
    return result


@router.post(API + "/dca")
def dca(body: DCA):
    sec = _sec(body.code)
    bars = _bars(sec, body.start, body.end, 3 * body.window + 15)
    result = engine.dca(sec, bars, body.start, body.end, body.budget, body.period, body.mode,
                        body.low_factor, body.high_factor, body.window, body.low, body.high)
    if body.save:
        plan = engine.save("dca", {**body.model_dump(), "code": sec["code"], "name": sec["name"]})
        result["plan_id"] = plan["id"]
    return result


@router.get(API + "/records/{kind}")
def records(kind: Literal["conditions", "grids", "dca", "ipo", "alerts"]):
    return engine.ipo_rows(kit.today()) if kind == "ipo" else engine.records(kind)


@router.post(API + "/repo")
def repo(body: Repo):
    return engine.repo(body.exchange, body.term, body.cash, body.annual_rate, body.day)


@router.post(API + "/ipo")
def ipo(body: IPO):
    return engine.save("ipo", body.model_dump(exclude={"id"}), body.id)


@router.post(API + "/ipo/{identity}/delete")
def ipo_remove(identity: str):
    engine.remove("ipo", identity)
    return {"id": identity}


def _split(body):
    if not exchange_calendar.is_trading_day("SSE", body.day):
        return {"day": body.day, "rows": [], "targets": [], "note": "所选日期为非交易日"}
    basket = []
    for item in body.basket:
        sec = _sec(item.code)
        item = {**item.model_dump(), "code": sec["code"], "price_day": None}
        if item["qty"] is None and item["price"] is None:
            end = min(_asof(), body.day - timedelta(days=1))
            bars = _bars(sec, end, end, 32)
            if not bars.empty:
                last = bars.iloc[-1]
                item.update(price=Decimal(str(last.close)), price_day=last.trading_date)
        basket.append(item)
    return engine.split(basket, body.day, body.slot_count)


@router.post(API + "/split")
def split(body: Split):
    return _split(body)


@router.post(API + "/split.csv")
def split_csv(body: Split):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["拆单日期", "证券代码", "算法", "时间", "方向", "股数", "权重", "说明"])
    data = _split(body)
    for row in data["rows"]:
        writer.writerow([data["day"], row["code"], row["method"], row["time"],
                         "买入" if row["side"] == "BUY" else "卖出", row["qty"], row["weight"], data["note"]])
    return Response("\ufeff" + stream.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="execution-slices.csv"'})


@router.post(API + "/alerts")
def alert_create(body: Alert):
    if body.pool == "custom":
        body.codes = list(dict.fromkeys(_sec(code)["code"] for code in body.codes))
    return engine.save("alerts", body.model_dump())


@router.post(API + "/alerts/scan")
def alert_scan(body: AlertScan):
    alerts = engine.records("alerts", body.id)
    if not alerts:
        raise HTTPException(404, "未找到预警方案")
    alert = alerts[0]
    day = body.day or _asof()
    if day > _asof():
        raise HTTPException(422, "只能使用已收盘日线")
    securities = ([_sec(code) for code in alert["codes"]] if alert["pool"] == "custom" else
                  [kit.security_by_id(sid) for sid in _pool_security_ids(alert)])
    warmup = max((check["window"] + 2) * (14 if check["period"] == "W" else 5) for check in alert["conditions"])
    results = [{"security_id": sec["security_id"], "code": sec["code"], "name": sec["name"],
                **engine.alert_result(sec, _bars(sec, day, day, warmup), day, alert)} for sec in securities]
    engine.log_alert(body.id, results)
    return {"results": results, "history": engine.alert_history(body.id)}
