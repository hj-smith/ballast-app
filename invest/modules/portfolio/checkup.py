"""持仓体检 v0：按最近收盘价估值，算集中度与板块/品种分布。

依据《实现约定》与《新系统设计说明 v0.3》5.2、掌门审阅《持仓导入与系统架构设计草案》：
- 缺任一持仓有效价时，完整市值、集中度、Top、HHI 一律"不可用"，只给已知小计与覆盖，
  不拿 0 或旧值顶；缺成本不影响市值，但不给浮盈。
- 最近收盘价取 on_date 当日或之前最近的交易日；超过 10 个交易日没有价格即"不可用"。
- 板块、品种、代码按 on_date 当日生效的证券主数据版本取（INV-013 起 ETF 的 valid_from 是
  真实上市日，按估值日取得到；名称只从首次抓取日起可信，见 data/securities.py）。
- 股息按 `dividends.dividend_view` 给（税前）：近 12 个月每股分红、股息率、年度估算、已到账与应收、
  已公布未除权（INV-016）。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

from invest.modules.data import (
    get_security, ingest_daily, latest_asset_price, load_daily, refresh_held_multi_assets,
)
from invest.modules.data.bars import LISTED_FUND_DAILY
from invest.modules.ledger import load_seed, load_state, sellable_qty, total_qty
from .dividends import dividend_view
from invest.platform.calendar import trading_days_between
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT

ZERO = Decimal("0")
STALE_TRADING_DAYS = 10
REFRESH_YEARS = 3
PRICE_LOOKBACK_DAYS = 365 * REFRESH_YEARS  # 与 refresh_prices 补的年数一致，好看清停更多久
DIVIDEND_STATUS = "已接入（INV-016 股息视图，税前口径）"


@dataclass
class Holding:
    security_id: str
    code: str
    name: str
    board: str
    instrument_type: str
    qty: int
    sellable_qty: int | None
    sellable_reason: str | None
    cost_total: Decimal | None
    cost_reason: str | None
    price: Decimal | None
    price_date: date | None
    price_reason: str | None
    market_value: Decimal | None
    pnl: Decimal | None
    pnl_pct: Decimal | None
    pnl_reason: str | None
    weight: Decimal | None


def _q(value: Decimal, places: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _load_state(account_id):
    rules = load_seed(SEED_ROOT / "A股交易规则种子.csv")
    conn = sqlite3.connect(ACCOUNTS_DB)
    state = load_state(conn, account_id, rules)
    conn.close()
    return state


def _security(security_id: str, on_date: date) -> dict:
    return get_security(security_id, on_date)


def _cost(state, security_id: str) -> Decimal | None:
    lots = [lot for lot in state.lots
            if lot.security_id == security_id and lot.qty_remaining]
    if any(lot.basis_status != "CONFIRMED" or lot.cost_basis is None for lot in lots):
        return None
    return sum((lot.cost_basis for lot in lots), ZERO)


def _sellable(state, security_id: str, on_date: date) -> tuple[int | None, str | None]:
    lots = [lot for lot in state.lots
            if lot.security_id == security_id and lot.qty_remaining]
    if any(lot.sellable_from is None for lot in lots):
        return None, "批次没有可卖日期（持仓快照只给了数量），可卖数量待确认"
    return sellable_qty(state, security_id, on_date), None


OFF_EXCHANGE = ("OTC_FUND", "GOLD_ACCUM")


def _latest_price(security: dict, on_date: date) -> tuple[Decimal | None, date | None, str | None]:
    """on_date 当日或之前最近的收盘价；超过 10 个交易日没有价格即不可用。
    场外基金取单位净值，积存金取上海金交所 Au99.99 克价。"""
    if security["instrument_type"] in OFF_EXCHANGE or security["instrument_type"] in LISTED_FUND_DAILY:
        return latest_asset_price(security, on_date)
    bars = load_daily(security["security_id"],
                      on_date - timedelta(days=PRICE_LOOKBACK_DAYS), on_date)
    if bars.empty:
        return None, None, (f"日线库在 {on_date.isoformat()} 前 {PRICE_LOOKBACK_DAYS} 天里"
                            "没有这只证券的收盘价")
    last = bars.iloc[-1]
    last_date = last["trading_date"]
    price = Decimal(str(last["close"]))
    gap = len(trading_days_between(security["exchange"], last_date, on_date)) - 1
    if gap > STALE_TRADING_DAYS:
        return None, last_date, (f"最近收盘价 {price}（{last_date.isoformat()}）距估值日 "
                                 f"{gap} 个交易日，超过 {STALE_TRADING_DAYS} 个交易日")
    return price, last_date, None


def _concentration(holdings: list[Holding]) -> dict:
    unpriced = [holding for holding in holdings if holding.market_value is None]
    if not holdings:
        return {"status": "NOT_APPLICABLE", "reason": "账户没有持仓，集中度与 HHI 不适用",
                "top1": None, "top3": None, "top5": None, "hhi": None}
    if unpriced:
        codes = "、".join(holding.code for holding in unpriced)
        return {"status": "UNAVAILABLE",
                "reason": (f"{len(unpriced)} 只证券价格不可用（{codes}），完整证券市值未知，"
                           "集中度与 HHI 不可用"),
                "top1": None, "top3": None, "top5": None, "hhi": None}
    weights = sorted((holding.weight for holding in holdings), reverse=True)
    return {
        "status": "AVAILABLE",
        "reason": None,
        "top1": _q(sum(weights[:1], ZERO), 5),
        "top3": _q(sum(weights[:3], ZERO), 5),
        "top5": _q(sum(weights[:5], ZERO), 5),
        "hhi": _q(sum((weight * weight for weight in weights), ZERO), 5),
    }


def _distribution(holdings: list[Holding], attribute: str, valued: Decimal) -> list[dict]:
    """按板块或品种汇总已知市值；未估值证券另行计数，不摊进权重。"""
    groups: dict[str, dict] = {}
    unpriced: dict[str, int] = {}
    for holding in holdings:
        name = getattr(holding, attribute)
        groups.setdefault(name, {"name": name, "market_value": ZERO, "count": 0})
        groups[name]["count"] += 1
        if holding.market_value is None:
            unpriced[name] = unpriced.get(name, 0) + 1
        else:
            groups[name]["market_value"] += holding.market_value
    return [
        {**group,
         "share": None if valued == 0 else _q(group["market_value"] / valued, 5),
         "unpriced_count": unpriced.get(group["name"], 0)}
        for group in sorted(groups.values(), key=lambda item: item["market_value"], reverse=True)
    ]


def checkup(account_id: str, on_date: date) -> dict:
    """逐只估值 + 合计 + 集中度 + 分布；缺价缺成本标不可用，不给假数字。"""
    state = _load_state(account_id)
    positions: dict[str, None] = {}
    for lot in state.lots:
        if lot.qty_remaining:
            positions.setdefault(lot.security_id, None)

    holdings: list[Holding] = []
    for security_id in positions:
        security = _security(security_id, on_date)
        qty = total_qty(state, security_id)
        sellable, sellable_reason = _sellable(state, security_id, on_date)
        cost = _cost(state, security_id)
        price, price_date, price_reason = _latest_price(security, on_date)
        market_value = None if price is None else price * qty
        pnl, pnl_pct, pnl_reason = None, None, None
        if price is None:
            pnl_reason = "价格不可用"
        elif cost is None:
            pnl_reason = "成本待确认"
        else:
            pnl = market_value - cost
            pnl_pct = _q(pnl / cost, 5) if cost > 0 else None
        holdings.append(Holding(
            security_id=security_id,
            code=security["code"],
            name=security["name"],
            board=security["board"],
            instrument_type=security["instrument_type"],
            qty=qty,
            sellable_qty=sellable,
            sellable_reason=sellable_reason,
            cost_total=cost,
            cost_reason=None if cost is not None else "持仓成本未确认，不给浮盈",
            price=price,
            price_date=price_date,
            price_reason=price_reason,
            market_value=market_value,
            pnl=pnl,
            pnl_pct=pnl_pct,
            pnl_reason=pnl_reason,
            weight=None,
        ))

    valued = sum((holding.market_value for holding in holdings
                  if holding.market_value is not None), ZERO)
    unpriced = [holding for holding in holdings if holding.market_value is None]
    if holdings and not unpriced:
        for holding in holdings:
            holding.weight = _q(holding.market_value / valued, 5)

    return {
        "account_id": account_id,
        "on_date": on_date,
        "holdings": holdings,
        "totals": {
            "position_count": len(holdings),
            "market_value": None if unpriced else valued,
            "valued_market_value": valued,
            "unpriced_count": len(unpriced),
            "unpriced_codes": [holding.code for holding in unpriced],
            "cash": state.cash,
        },
        "concentration": _concentration(holdings),
        "by_board": _distribution(holdings, "board", valued),
        "by_instrument_type": _distribution(holdings, "instrument_type", valued),
        "dividend": dividend_view(account_id, on_date),
    }


def refresh_prices(account_id: str, end: date) -> dict:
    """账本里有持仓、但 end 前 10 个交易日内没有收盘价的证券，补近 3 年日线。"""
    state = _load_state(account_id)
    securities = {}
    for lot in state.lots:
        if lot.qty_remaining:
            securities.setdefault(lot.security_id, _security(lot.security_id, end))

    off_exchange = {sid for sid, sec in securities.items() if sec["instrument_type"] in OFF_EXCHANGE}
    if off_exchange:
        refresh_held_multi_assets()     # 场外基金净值、积存金克价
    needed: list[str] = []
    for security_id, security in securities.items():
        if security_id in off_exchange:
            continue
        if security["instrument_type"] in LISTED_FUND_DAILY:
            continue  # 由每日其他资产作业采集，不能走股票日线抓取。
        days = trading_days_between(security["exchange"],
                                    end - timedelta(days=60), end)[-STALE_TRADING_DAYS:]
        bars = load_daily(security_id, days[0], days[-1])
        if set(bars["trading_date"]).isdisjoint(days):
            needed.append(security_id)

    result = {"end": end, "checked": len(securities), "refreshed": [], "failed": {}}
    if not needed:
        return result

    ingested = ingest_daily(needed, end - timedelta(days=365 * REFRESH_YEARS), end)
    for security_id in needed:
        security = securities[security_id]
        sources = {}
        for source, info in ingested["sources"].items():
            if security_id in info["errors"]:
                sources[source] = f"失败：{info['errors'][security_id]}"
                result["failed"].setdefault(security_id, {})[source] = info["errors"][security_id]
            else:
                sources[source] = "成功"
        result["refreshed"].append({"security_id": security_id, "code": security["code"],
                                    "name": security["name"], "sources": sources})
    result["rows_written"] = ingested["rows_written"]
    return result
