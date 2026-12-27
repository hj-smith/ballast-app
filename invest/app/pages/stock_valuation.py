"""个股估值、同行对照、情景重算和研究快照。"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from decimal import Decimal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from invest.app import kit
from invest.modules.valuation import panels as p, store
from invest.platform.runtime.paths import BUSINESS_DB, STD_ROOT

router = APIRouter()
kit.STOCK_PANELS.append(dict(key="valuation", title="估值与同行", order=10))


class Assumptions(BaseModel):
    rate: Decimal | None = Field(default=None, gt=0)
    growth: Decimal | None = Field(default=None, gt=-100)
    terminal: Decimal | None = None
    payout: Decimal | None = None


def security(code):
    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    return sec


def _valuation_sig():
    bar_files = sorted(kit.DAILY_ROOT.glob("year=*/*.parquet"))[-2:] if kit.DAILY_ROOT.is_dir() else []
    ca_path = STD_ROOT / "corporate_actions" / "corporate_actions.parquet"
    return (kit.files_sig(bar_files), kit.file_sig(ca_path), kit.db_sig(BUSINESS_DB))


def context(sec):
    def load():
        run = p.research_run(sec)
        rows = p.financial_rows(sec["security_id"]) if sec["instrument_type"] == "STOCK" else None
        shares = p.market_shares(sec)
        market = p.historical(sec, rows, shares)
        visible = p._visible(rows, p.company._instant(market["date"])) if rows is not None and len(rows) and market["date"] else rows
        values = p.model_inputs(sec, visible, run, market, shares)
        return run, visible, shares, market, values

    return kit.cached_sig(("valuation-panel-inputs", sec["security_id"]), _valuation_sig(), load)


def _peer_values():
    def load():
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            return [(sid, category, as_of[:10], store.loads(refs)) for sid, category, as_of, refs in conn.execute("""
                SELECT security_id,asset_class,as_of,input_refs_json FROM (
                    SELECT *,row_number() OVER(PARTITION BY security_id ORDER BY created_at DESC,rowid DESC) AS rank
                    FROM valuation_run
                ) WHERE rank=1
            """)]
    return kit.cached_sig("valuation-panel-peers", kit.db_sig(BUSINESS_DB), load)


def _comparison_row(sec, values, as_of, category, stats=None):
    price = values.get("price")
    shares = values.get("shares")
    dy = stats[3]["value"] / 100 if stats and stats[3]["value"] is not None else p.ratio(values.get("dividend_ttm"), price)
    dy_note = ""
    if category == "ETF" and (dy is None or dy <= 0):
        # 优先用成分股快照或 ETF 分红库补齐真实参考股息率（如 512890 红利低波）；海外/黄金再投型标注说明
        if stats is None:
            try:
                mkt = p.historical(sec, None, {"total": None})
                v = (mkt.get("metrics") or [None] * 4)[3]
                if isinstance(v, dict) and v.get("value") is not None and float(v["value"]) > 0:
                    dy = float(v["value"]) / 100.0
                    dy_note = "底层成分股参考"
            except Exception:
                pass
        if dy is None or dy <= 0:
            nm = str(sec.get("name") or "")
            if any(k in nm for k in ("纳指", "标普", "日经", "德国", "法国", "道琼斯", "黄金", "红利", "恒生")):
                dy = None
                dy_note = "分红再投型"
            elif dy == 0:
                dy = None
                dy_note = "近一年无现金派息"
    return {"sec": sec, "category": p.CATEGORIES.get(category, category), "date": as_of,
            "pe": stats[0]["value"] if stats else p.ratio(price, values.get("eps")),
            "pb": stats[1]["value"] if stats else p.ratio(price, values.get("bvps")),
            "roe": values.get("roe_ttm"), "yield": dy, "yield_note": dy_note,
            "cap": price * shares if price is not None and shares else None}


def _comparisons(sec, run, values, market, shares, extra):
    main = _comparison_row(sec, {**values, "price": market["price"], "shares": shares["total"]}, market["date"],
                           run["asset_class"], market["metrics"])
    master = kit.cached("valuation-security-index", 3600, lambda: kit.securities().set_index("security_id").to_dict("index"))
    ids = {sec["code"]}
    peers, additions, missing = [], [], []
    for sid, category, as_of, refs in _peer_values():
        if sid in master and sid != sec["security_id"] and category == run["asset_class"]:
            row = _comparison_row(master[sid], {k: v.get("value") for k, v in refs.items()}, as_of, category)
            peers.append(row)

    def rank(row):
        cap, base = row["cap"], main["cap"]
        return (row["sec"]["board"] != sec["board"], abs(cap / base - 1) if cap and base else float("inf"))

    peers = sorted(peers, key=rank)[:6]
    ids.update(row["sec"]["code"] for row in peers)
    ids.add(sec["code"])
    for code in dict.fromkeys(re.split(r"[\s,，、]+", extra.strip())) if extra.strip() else ():
        hit = kit.find_security(code)
        if hit is None:
            missing.append(code)
        elif hit["code"] not in ids:
            ids.add(hit["code"])
            other, _, other_shares, other_market, other_values = context(hit)
            additions.append(_comparison_row(hit, {**other_values, "price": other_market["price"], "shares": other_shares["total"]},
                                             other_market["date"], other["asset_class"], other_market["metrics"]))
    return [main, *peers, *additions], missing


def _ratings(rows, values, metrics, category):
    if rows is None or rows.empty:
        return [], None
    series = p.by_period(rows)
    if not series:
        return [], None
    period = max(series)
    flows = p.flows(rows[rows.statement == "income"])
    ttm = flows.get(period, {})
    prior = flows.get(period.replace(year=period.year - 1), {})
    sales = ttm.get("revenue")
    cost = ttm.get("cost_of_goods_sold")
    margin = p.ratio(sales - cost, sales) if sales is not None and cost is not None else None
    growth = p.ratio(sales, prior.get("revenue"))
    growth = growth - 1 if growth is not None else None
    bal = series[period]
    debt = p.ratio(bal.get("total_liabilities"), bal.get("total_assets"))
    roe, cet = values.get("roe_ttm"), bal.get("cet1_ratio")
    pe_pct, pb_pct, _, _ = [item["percentile"] for item in metrics] if metrics else [None] * 4
    yield_now = metrics[-1]["value"] if metrics else None

    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    def score(x):
        return None if x is None else round(max(0, min(100, float(x))))

    def average(*values):
        usable = [v for v in values if v is not None]
        return round(sum(usable) / len(usable)) if usable else None

    ratings = [
        ("盈利能力", average(score(roe * 500 if roe is not None else None), score(margin * 200 if margin is not None else None)),
         f"普通股ROE {pct(roe)} · 毛利率 {pct(margin)}", "ROE÷20%、毛利率÷50%，各截断到 0–100 后取可得项平均"),
        ("成长性", score(50 + 500 * growth if growth is not None else None), f"TTM营收同比 {pct(growth)}", "50＋营收同比×500"),
        ("财务稳健", score(cet * (1000 if cet <= 1 else 10) if cet is not None else None) if category == "BANK"
         else score(100 * (1 - debt) if debt is not None else None), f"负债率 {pct(debt)}" + (f" · 核心一级资本率 {cet if cet is not None else '—'}%" if category == "BANK" else ""),
         "银行核心一级资本充足率÷10%，其他行业 (1−负债率)×100"),
        ("估值吸引力", average(score(100 - pe_pct if pe_pct is not None else None), score(100 - pb_pct if pb_pct is not None else None)),
         "PE / PB 历史分位 " + " / ".join("—" if x is None else f"{x:.1f}%" for x in (pe_pct, pb_pct)), "100−历史分位，PE／PB 可得项平均"),
        ("分红回报", score(yield_now * 20 if yield_now is not None else None),
         "近一年股息率 " + ("—" if yield_now is None else f"{yield_now:.2f}%"), "近一年股息率÷5%×100"),
    ]
    return ratings, period


def _result(inputs, payload):
    run, _, _, market, values = inputs
    params = p.defaults(run, values)
    params.update({k: v / 100 for k, v in payload.model_dump().items() if v is not None})
    if payload.terminal is not None or payload.rate is not None:
        if params["rate"] <= params["terminal"]:
            raise HTTPException(422, "折现率须大于永续增长率，否则终值计算的分母小于或等于零")
    return {**p.scenario(run, values, params), "baseline_id": run["run_id"], "baseline_date": run["as_of"],
            "market_price": market["price"], "market_date": market["date"]}


@router.get("/stock/{code}/panel/valuation", response_class=HTMLResponse)
def valuation_panel(request: Request, code: str, extra: str = ""):
    sec = security(code)
    inputs = context(sec)
    run, rows, shares, market, values = inputs
    model = _result(inputs, Assumptions())
    ratings, rating_period = _ratings(rows, values, market["metrics"], run["asset_class"])
    comps, missing = _comparisons(sec, run, values, market, shares, extra)
    return kit.fragment(request, "stock_panel_valuation.html", sec=sec, run=run, market=market, values=values,
                        category=p.CATEGORIES.get(run["asset_class"], run["asset_class"]), model=model, ratings=ratings,
                        rating_period=rating_period, snapshots=p.snapshots(sec["security_id"]), comps=comps,
                        extra=extra, missing=missing)


@router.post("/stock/{code}/panel/valuation/recalculate")
def recalculate(code: str, payload: Assumptions):
    return _result(context(security(code)), payload)


@router.post("/stock/{code}/panel/valuation/snapshot")
def snapshot(code: str, payload: Assumptions):
    sec = security(code)
    result = _result(context(sec), payload)
    return {**p.save_snapshot(sec["security_id"], result), **result}
