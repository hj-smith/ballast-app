"""股息视角：近 12 个月每股分红、股息率、年度股息估算、已到账、应收与已公布未除权。

依据代码卡 INV-016 与《新系统设计说明 v0.4》§5.2「股息」：已派 / 已公告待付 / 假设预测分开，
本卡只做**税前**口径（差别化红利税第 2 期）：

- 近 12 个月每股分红（TTM）= 除息日在 (估值日 − 365 天, 估值日] 的"实施"派息每股合计，
  同一行动多源只算一次（金额取新浪，见 `ledger.actions.merge_actions`）。
- 股息率 = TTM 每股 ÷ 估值日收盘价。按现持股估算年度股息 = TTM 每股 × 现持股（假设保持现有
  持股与分红水平，标"估算"）。
- 已到账 = 账本现金流水里该证券的 DIVIDEND；应收未到账 = 账本未结清的分红应收。
- 已公布未除权 = 公告日不晚于估值日、除权日在估值日之后（或还没定除权日）的派息预案 /
  股东大会通过 / 董事会通过 / 实施未除权，列原文进度与每股金额。同一金额若后面已有实施记录，
  旧预案不再重复列出。
- 缺价或该证券没有行动数据时照实标出，不补零；ETF 没有行动数据时写"该 ETF 无分红记录"。
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

from invest.modules.data import get_security, latest_asset_price, load_corporate_actions, load_daily
from invest.modules.ledger import load_seed, load_state, merge_actions, total_qty
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB, SEED_ROOT, STD_ROOT

ZERO = Decimal("0")
TTM_DAYS = 365
_REINVEST_INDEX_ETFS: dict[str, str] = {
    "512890": "红利低波指数分红再投型 ETF（股息已并入净值，参考前十大成分股股息率约 4.2%）",
    "513110": "纳指100分红再投型 QDII ETF（底层美股股息已并入净值，不单独现金派息）",
    "513100": "纳指100分红再投型 QDII ETF（底层美股股息已并入净值，不单独现金派息）",
    "513650": "标普500分红再投型 QDII ETF（底层美股股息已并入净值，不单独现金派息）",
    "513500": "标普500分红再投型 QDII ETF（底层美股股息已并入净值，不单独现金派息）",
    "518880": "黄金现货 ETF（无股息分红）",
    "518800": "黄金现货 ETF（无股息分红）",
    "159934": "黄金现货 ETF（无股息分红）",
}


def _etf_ttm_cash_div(code: str, on_date: date) -> Decimal | None:
    """从 std/etf_actions/actions.parquet 读取 ETF 近 12 个月现金派息合计。"""
    ea_path = STD_ROOT / "etf_actions" / "actions.parquet"
    if not ea_path.exists():
        return None
    try:
        import pandas as pd
        ea = pd.read_parquet(ea_path)
        sub = ea[(ea["code"].astype(str) == str(code)) & (ea["event_type"] == "DIVIDEND") & ea["cash_div"].notna()].copy()
        if sub.empty:
            return None
        start, end = _window(on_date)
        sub["ex_date"] = pd.to_datetime(sub["ex_date"]).dt.date
        sub = sub[(sub["ex_date"] > start) & (sub["ex_date"] <= end)]
        return sum((Decimal(str(v)) for v in sub["cash_div"].tolist()), ZERO)
    except Exception:
        return None


def _q(value: Decimal | None, places: int) -> Decimal | None:
    return None if value is None else value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _actions(security_id: str) -> list[dict]:
    """该证券全部行动（多源已压成一条一个行动）。"""
    return merge_actions(load_corporate_actions(security_id).to_dict("records"))


def _window(on_date: date) -> tuple[date, date]:
    return on_date - timedelta(days=TTM_DAYS), on_date


def ttm_cash_per_share(security_id: str, on_date: date) -> Decimal:
    """除息日在 (on_date − 365 天, on_date] 的"实施"派息每股合计；没有就是 0。"""
    return _ttm_from(_actions(security_id), on_date)


def _ttm_from(actions: list[dict], on_date: date) -> Decimal:
    start, end = _window(on_date)
    return sum((action["cash_per_share"] for action in actions
                if action["action_type"] == "CASH_DIVIDEND" and action["implemented"]
                and action["cash_per_share"] and action["ex_date"] is not None
                and start < action["ex_date"] <= end), ZERO)


def _pending_from(actions: list[dict], on_date: date) -> list[dict]:
    """已公布、除权日还没到（或没定）的派息；旧预案被后面的同额实施覆盖时不再列。"""
    implemented = [action for action in actions
                   if action["action_type"] == "CASH_DIVIDEND" and action["implemented"]
                   and action["cash_per_share"] and action["ex_date"] is not None
                   and action["ex_date"] <= on_date]
    rows = []
    for action in actions:
        if action["action_type"] != "CASH_DIVIDEND" or not action["cash_per_share"]:
            continue
        if action["announce_date"] is None or action["announce_date"] > on_date:
            continue
        if action["ex_date"] is not None and action["ex_date"] <= on_date:
            continue
        if any(done["cash_per_share"] == action["cash_per_share"]
               and action["announce_date"] <= done["announce_date"] for done in implemented):
            continue
        rows.append({
            "plan_status": action["plan_status"],
            "cash_per_share": action["cash_per_share"],
            "announce_date": action["announce_date"],
            "record_date": action["record_date"],
            "ex_date": action["ex_date"],
            "plan_text": action["plan_text"],
            "sources": action["sources"],
        })
    return sorted(rows, key=lambda row: (row["ex_date"] or date.max, row["announce_date"]))


def _close(security_id: str, on_date: date) -> tuple[Decimal | None, date | None]:
    """估值日当日或之前最近一个交易日的收盘价（原价）；场外基金取单位净值，积存金取克价。"""
    security = get_security(security_id, on_date)
    if security["instrument_type"] in ("OTC_FUND", "GOLD_ACCUM"):
        price, price_date, _ = latest_asset_price(security, on_date)
        return price, price_date
    bars = load_daily(security_id, on_date - timedelta(days=TTM_DAYS), on_date)
    if bars.empty:
        return None, None
    last = bars.iloc[-1]
    return Decimal(str(last["close"])), last["trading_date"]


def _state(account_id: str):
    conn = sqlite3.connect(ACCOUNTS_DB)
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    conn.close()
    return state


def _received(state, security_id: str, on_date: date) -> Decimal:
    """账本现金流水里该证券已到账的 DIVIDEND 合计。"""
    return sum((movement.signed_amount for movement in state.cash_movements
                if movement.movement_type == "DIVIDEND"
                and movement.effective_date <= on_date
                and movement.ref.split(":")[1] == security_id), ZERO)


def _receivable(state, security_id: str, on_date: date) -> Decimal:
    return sum((item.amount for item in state.receivables
                if not item.settled and item.security_id == security_id
                and item.ex_date <= on_date), ZERO)


def _holding_row(state, security_id: str, on_date: date) -> dict:
    security = get_security(security_id, on_date)
    qty = total_qty(state, security_id)
    price, price_date = _close(security_id, on_date)
    actions = _actions(security_id)
    if security["instrument_type"] == "GOLD_ACCUM":
        ttm, ttm_reason = ZERO, "积存金没有分红"
    elif security["instrument_type"] == "OTC_FUND":
        ttm, ttm_reason = ZERO, "场外基金分红默认红利再投资，收益已体现在净值里，这里不单列"
    elif not actions:
        if security["instrument_type"] == "ETF":
            etf_div = _etf_ttm_cash_div(security["code"], on_date)
            if etf_div is not None and etf_div > ZERO:
                ttm, ttm_reason = etf_div, None
            else:
                ttm = ZERO
                ttm_reason = _REINVEST_INDEX_ETFS.get(
                    security["code"], "分红再投型或近一年无现金派息 ETF（收益体现于净值）"
                )
        else:
            ttm, ttm_reason = None, "公司行动表里没有这只证券的记录，TTM 每股分红未知"
    else:
        ttm, ttm_reason = _ttm_from(actions, on_date), None
    price_reason = None if price is not None else "日线库在估值日前 365 天里没有收盘价"
    annual = None if ttm is None else ttm * qty
    return {
        "security_id": security_id,
        "code": security["code"],
        "name": security["name"],
        "instrument_type": security["instrument_type"],
        "qty": qty,
        "price": price,
        "price_date": price_date,
        "price_reason": price_reason,
        "ttm_cash_per_share": ttm,
        "ttm_reason": ttm_reason,
        "dividend_yield": None if ttm is None or price is None else _q(ttm / price, 5),
        "annual_dividend": annual,
        "received_cash": _received(state, security_id, on_date),
        "receivable": _receivable(state, security_id, on_date),
        "pending": _pending_from(actions, on_date),
    }


def dividend_view(account_id: str, on_date: date) -> dict:
    """逐只股息视图 + 账户合计；缺价或缺分红记录照实标出，不给假数字。"""
    state = _state(account_id)
    positions: list[str] = []
    for lot in state.lots:
        if lot.qty_remaining and lot.security_id not in positions:
            positions.append(lot.security_id)
    rows = [_holding_row(state, security_id, on_date) for security_id in positions]

    annual_total = sum((row["annual_dividend"] for row in rows
                        if row["annual_dividend"] is not None), ZERO)
    valued = sum((row["price"] * row["qty"] for row in rows if row["price"] is not None), ZERO)
    missing_ttm = [row["code"] for row in rows if row["ttm_cash_per_share"] is None]
    missing_price = [row["code"] for row in rows if row["price"] is None]
    pending_count = sum(len(row["pending"]) for row in rows)
    if missing_price:
        yield_value, yield_reason = None, f"{'、'.join(missing_price)} 价格不可用，证券市值算不全"
    elif missing_ttm:
        yield_value, yield_reason = None, f"{'、'.join(missing_ttm)} 没有分红记录，股息率算不全"
    elif valued == 0:
        yield_value, yield_reason = None, "账户没有持仓，股息率不适用"
    else:
        yield_value, yield_reason = _q(annual_total / valued, 5), None
    return {
        "account_id": account_id,
        "on_date": on_date,
        "window": _window(on_date),
        "holdings": rows,
        "totals": {
            "annual_dividend": annual_total,
            "annual_dividend_complete": not missing_ttm,
            "market_value": valued,
            "market_value_complete": not missing_price,
            "dividend_yield": yield_value,
            "yield_reason": yield_reason,
            "received_cash": sum((row["received_cash"] for row in rows), ZERO),
            "receivable": sum((row["receivable"] for row in rows), ZERO),
            "pending_count": pending_count,
            "missing_ttm_codes": missing_ttm,
            "missing_price_codes": missing_price,
        },
    }
