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

import pandas as pd

from invest.modules.data import (
    get_security, ingest_daily, latest_asset_price, load_daily, refresh_held_multi_assets,
)
from invest.modules.data.bars import DAILY_ROOT, LISTED_FUND_DAILY, _partition_paths, _read_partitions
from invest.modules.data.securities import DATE_COLUMNS as _SEC_DATE_COLUMNS, _load_std as _load_sec_std, _to_date as _sec_to_date
from invest.modules.ledger import load_seed, load_state, sellable_qty, total_qty
from .dividends import dividend_view
from invest.platform.calendar import trading_days_between
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT

ZERO = Decimal("0")
STALE_TRADING_DAYS = 10
REFRESH_YEARS = 3
PRICE_LOOKBACK_DAYS = 365 * REFRESH_YEARS  # 与 refresh_prices 补的年数一致，好看清停更多久
FAST_PRICE_LOOKBACK_DAYS = 35  # 覆盖 10 个交易日（含春节长假），缺数据时自动回退 3 年检查
DIVIDEND_STATUS = "已接入（INV-016 股息视图，税前口径）"
_FAST_STOCK_PRICE_CACHE: dict[tuple, dict[str, tuple[Decimal, date]]] = {}
_SEC_BATCH_CACHE: dict[tuple, dict[str, dict]] = {}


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


_DEFAULT_SECURITY = _security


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


_DEFAULT_LATEST_PRICE = _latest_price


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


def _batch_securities(security_ids: list[str], on_date: date) -> dict[str, dict]:
    """一次读取证券主表批量解析 on_date 生效版本，避免逐只重复读 parquet。"""
    unique = tuple(sorted(set(security_ids)))
    if not unique:
        return {}
    from invest.modules.data.securities import STD_SECURITIES_PATH
    sig = STD_SECURITIES_PATH.stat().st_mtime if STD_SECURITIES_PATH.exists() else 0.0
    cache_key = (unique, on_date, sig)
    cached = _SEC_BATCH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    std = _load_sec_std()
    day = pd.Timestamp(on_date)
    rows = std[
        std["security_id"].isin(unique)
        & (std["valid_from"] <= day)
        & (std["valid_to"].isna() | (std["valid_to"] > day))
    ]
    out: dict[str, dict] = {}
    for _, row in rows.iterrows():
        sid = row["security_id"]
        if sid in out:
            continue
        rec = row.to_dict()
        for col in _SEC_DATE_COLUMNS:
            rec[col] = _sec_to_date(rec[col])
        out[sid] = rec
    for sid in unique:
        if sid not in out:
            out[sid] = _security(sid, on_date)
    if len(_SEC_BATCH_CACHE) > 64:
        _SEC_BATCH_CACHE.clear()
    _SEC_BATCH_CACHE[cache_key] = out
    return out


def batch_latest_stock_prices(security_ids: list[str], on_date: date) -> dict[str, tuple[Decimal, date]]:
    """一次分区读取批量获取多只股票近 35 天最新收盘价，按分区 mtime 自动失效缓存。"""
    unique = tuple(sorted(set(security_ids)))
    if not unique:
        return {}
    start = on_date - timedelta(days=FAST_PRICE_LOOKBACK_DAYS)
    paths = _partition_paths(DAILY_ROOT, start, on_date)
    sig = tuple((str(p), p.stat().st_mtime) for p in paths)
    cache_key = (unique, on_date, sig)
    cached = _FAST_STOCK_PRICE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    df = _read_partitions(DAILY_ROOT, start, on_date, filters=[("security_id", "in", list(unique))])
    out: dict[str, tuple[Decimal, date]] = {}
    if not df.empty:
        keep = (df["trading_date"] >= start) & (df["trading_date"] <= on_date)
        sub = df[keep].sort_values("trading_date")
        for sid, grp in sub.groupby("security_id", sort=False):
            last = grp.iloc[-1]
            out[sid] = (Decimal(str(last["close"])), last["trading_date"])
    if len(_FAST_STOCK_PRICE_CACHE) > 64:
        _FAST_STOCK_PRICE_CACHE.clear()
    _FAST_STOCK_PRICE_CACHE[cache_key] = out
    return out


def _latest_price_from_batch(
    security: dict,
    on_date: date,
    batch_prices: dict[str, tuple[Decimal, date]] | None,
) -> tuple[Decimal | None, date | None, str | None]:
    if security["instrument_type"] in OFF_EXCHANGE or security["instrument_type"] in LISTED_FUND_DAILY:
        return latest_asset_price(security, on_date)
    if batch_prices is not None and security["security_id"] in batch_prices:
        price, last_date = batch_prices[security["security_id"]]
        gap = len(trading_days_between(security["exchange"], last_date, on_date)) - 1
        if gap > STALE_TRADING_DAYS:
            return None, last_date, (f"最近收盘价 {price}（{last_date.isoformat()}）距估值日 "
                                     f"{gap} 个交易日，超过 {STALE_TRADING_DAYS} 个交易日")
        return price, last_date, None
    return _latest_price(security, on_date)


def _checkup_from_state(
    account_id: str,
    state,
    on_date: date,
    *,
    sec_map: dict[str, dict] | None = None,
    batch_prices: dict[str, tuple[Decimal, date]] | None = None,
    include_dividend: bool = True,
    include_prices: bool = True,
) -> dict:
    positions: dict[str, None] = {}
    for lot in state.lots:
        if lot.qty_remaining:
            positions.setdefault(lot.security_id, None)

    pos_ids = list(positions)
    if sec_map is None and pos_ids and _security is _DEFAULT_SECURITY:
        sec_map = _batch_securities(pos_ids, on_date)
    if include_prices and batch_prices is None and pos_ids and _latest_price is _DEFAULT_LATEST_PRICE:
        stock_ids = [
            sid for sid in pos_ids
            if (sec_map[sid] if sec_map is not None else _security(sid, on_date))["instrument_type"] not in OFF_EXCHANGE
            and (sec_map[sid] if sec_map is not None else _security(sid, on_date))["instrument_type"] not in LISTED_FUND_DAILY
        ]
        batch_prices = batch_latest_stock_prices(stock_ids, on_date) if stock_ids else {}

    holdings: list[Holding] = []
    for security_id in pos_ids:
        security = sec_map[security_id] if sec_map is not None else _security(security_id, on_date)
        qty = total_qty(state, security_id)
        sellable, sellable_reason = _sellable(state, security_id, on_date)
        cost = _cost(state, security_id)
        if include_prices:
            price, price_date, price_reason = _latest_price_from_batch(security, on_date, batch_prices)
        else:
            price, price_date, price_reason = None, None, None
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

    out = {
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
    }
    if include_dividend:
        out["dividend"] = dividend_view(account_id, on_date)
    return out


def checkup(account_id: str, on_date: date, *, include_dividend: bool = True, include_prices: bool = True) -> dict:
    """逐只估值 + 合计 + 集中度 + 分布；缺价缺成本标不可用，不给假数字。"""
    state = _load_state(account_id)
    return _checkup_from_state(account_id, state, on_date, include_dividend=include_dividend, include_prices=include_prices)


def batch_checkup(
    account_ids: list[str],
    on_date: date,
    *,
    include_dividend: bool = False,
    include_prices: bool = True,
) -> dict[str, dict]:
    """多账户合并单连账本、单扫主表与单批 35 天日线，避免移动端逐户重复 IO。"""
    if not account_ids:
        return {}
    rules = load_seed(SEED_ROOT / "A股交易规则种子.csv")
    conn = sqlite3.connect(ACCOUNTS_DB)
    try:
        states = {aid: load_state(conn, aid, rules) for aid in account_ids}
    finally:
        conn.close()
    all_sids = sorted({lot.security_id for st in states.values() for lot in st.lots if lot.qty_remaining})
    sec_map = _batch_securities(all_sids, on_date) if all_sids else {}
    batch_prices: dict[str, tuple[Decimal, date]] | None = None
    if include_prices and all_sids:
        stock_ids = [
            sid for sid in all_sids
            if sec_map[sid]["instrument_type"] not in OFF_EXCHANGE
            and sec_map[sid]["instrument_type"] not in LISTED_FUND_DAILY
        ]
        batch_prices = batch_latest_stock_prices(stock_ids, on_date) if stock_ids else {}
    return {
        aid: _checkup_from_state(
            aid, states[aid], on_date,
            sec_map=sec_map, batch_prices=batch_prices,
            include_dividend=include_dividend, include_prices=include_prices,
        )
        for aid in account_ids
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
