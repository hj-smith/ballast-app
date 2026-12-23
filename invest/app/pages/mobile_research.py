"""手机 App 0.2（连电脑模式）的研究接口：今日选股、个股 30 秒体检、市场温度、模拟盘动向。

都要求设备令牌（同 mobile.py）；数据全部取自台式机每晚算好的结果，不在请求里重算。
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import timedelta
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from invest.app import kit
from invest.app.pages.mobile import _plain, device_from_request
from invest.platform.runtime.paths import DATA_ROOT

router = APIRouter()
MODEL_ROOT = DATA_ROOT / "模型"
BUSINESS_DB = DATA_ROOT / "业务.sqlite"

POSITIVE_POOLS = (
    ("cancel_buyback_pool", "注销式回购"),
    ("insider_increase_pool", "股东/高管增持"),
    ("pead_sue_pool", "业绩超预期（PEAD）"),
    ("buyback_plan_pool", "回购方案/首次回购"),
    ("earnings_pre_up_pool", "业绩预增"),
)
RATING_ORDER = {"值得买": 0, "观望": 1, "回避": 2}


def _model_json(name: str) -> dict:
    path = MODEL_ROOT / name
    return kit.cached_sig(("mobile-model-json", name), path.stat().st_mtime,
                          lambda: json.loads(path.read_text(encoding="utf-8")))


def _review_fields(review: dict | None) -> dict:
    out = (review or {}).get("output") or {}
    return {"rating": out.get("rating") or "未评", "confidence": out.get("confidence"),
            "reasons": out.get("reasons") or [], "risk": out.get("risk"), "stop": out.get("stop"),
            "holding_days": out.get("holding_days")}


def _veto_fields(veto: dict | None) -> dict | None:
    if not veto or not veto.get("vetoed"):
        return None
    return {"severity": veto.get("severity"), "labels": veto.get("rule_labels") or veto.get("rule_tags"),
            "summary": veto.get("summary"), "reasons": veto.get("reasons") or []}


def _positive_events(lp: dict, limit: int = 30) -> dict:
    pools = []
    for key, label in POSITIVE_POOLS:
        rows = lp.get(key) or []
        pools.append({"key": key, "label": label, "count": len(rows), "rows": [
            {"code": r.get("code"), "name": r.get("name"), "industry": r.get("industry"),
             "label": r.get("event_label") or label, "date": r.get("event_date") or r.get("avail_day"),
             "title": r.get("title"), "url": r.get("url"),
             "sue_z": r.get("sue_op_z"), "rev_yoy": r.get("q_rev_yoy"), "car1": r.get("evt_car1")}
            for r in rows[:limit]]})
    return {"as_of": lp.get("as_of_day"), "pools": pools}


@router.get("/api/m/picks")
def picks(device: dict = Depends(device_from_request)):
    """今日选股：头牌（值得买 + 多规则共振，过排雷）、按规则分组的全部候选、正向事件池。"""
    from invest.app import server

    day, groups, _ = server._scan_candidates()
    groups, veto_stats, _ = server._attach_veto_and_events(groups, veto_enabled=False)
    by_code: dict[str, dict] = {}
    out_groups = []
    for g in groups:
        rows = []
        for r in g["rows"]:
            row = {"code": r["code"], "name": r["name"], "industry": r.get("industry"), "close": r.get("close"),
                   "chg": r.get("chg"), "rank": r.get("rank"), "score": r.get("score"), "hits": r.get("hits") or [],
                   **_review_fields(r.get("review")), "veto": _veto_fields(r.get("veto"))}
            rows.append(row)
            hit = by_code.setdefault(r["code"], {**row, "rules": []})
            hit["rules"].append(g["label"])
            if RATING_ORDER.get(row["rating"], 3) < RATING_ORDER.get(hit["rating"], 3):
                hit.update({k: v for k, v in row.items() if k != "rules"})
        out_groups.append({"rule": g["rule"], "label": g["label"], "tier": g["group_tier"], "source": g.get("source"),
                           "evidence": g.get("evidence"), "risk": g.get("risk"), "hit_count": g.get("hit_count"),
                           "rows": rows})
    clean = [r for r in by_code.values() if not r["veto"]]
    top = sorted(clean, key=lambda r: (RATING_ORDER.get(r["rating"], 3), -len(r["rules"]), -float(r["score"] or 0)))
    top = [r for r in top if r["rating"] == "值得买" or len(r["rules"]) >= 2][:5]
    a1 = _model_json("phase1_a1_event_veto.json")
    shield = a1.get("live_veto_shield") or {}
    ratings = defaultdict(int)
    for r in by_code.values():
        ratings[r["rating"]] += 1
    return _plain({
        "day": day,
        "summary": {"stocks": len(by_code), "ratings": dict(ratings), "vetoed_in_pool": sum(1 for r in by_code.values() if r["veto"]),
                    "market_vetoed": shield.get("vetoed_count"), "market_total": shield.get("total_active_a_shares")},
        "top": top,
        "groups": out_groups,
        "positive": _positive_events(a1.get("live_positive_events") or {}),
    })


def _stock_veto(sec: dict) -> dict:
    from invest.app import server

    shield = (_model_json("phase1_a1_event_veto.json").get("live_veto_shield") or {})
    code = str(sec["code"]).zfill(6)
    if code not in {str(c).zfill(6) for c in shield.get("vetoed_codes_all") or []}:
        return {"as_of": shield.get("as_of_day"), "vetoed": False}
    info = next((i for i in shield.get("sample_critical_top100") or [] if str(i["code"]).zfill(6) == code), None)
    if info is None:
        info = server._lookup_extra_veto_reasons(
            [{"security_id": sec["security_id"], "code": code, "industry": ""}], shield["as_of_day"]).get(code) or {}
    rules = info.get("triggered_rules") or []
    return {"as_of": shield.get("as_of_day"), "vetoed": True, "severity": info.get("severity"),
            "labels": [server._VETO_SHORT_LABEL.get(k, k) for k in rules], "reasons": info.get("reasons") or []}


def _stock_valuation(sec: dict, close) -> dict | None:
    from invest.app import server
    from invest.modules.valuation.company import valuation_summary

    s = valuation_summary(sec["security_id"])
    if not s or s.get("value_low") is None:
        return None
    now = dict(s, price=Decimal(str(close))) if close is not None else s
    low, high = float(s["value_low"]), float(s["value_high"])
    return {"low": low, "high": high, "price": float(now["price"]), "verdict": server._verdict(now),
            "implied_growth": s.get("implied_growth"), "implied_roe": s.get("implied_roe"),
            "assumptions": s.get("assumptions"), "valued_at": str(s.get("created_at") or "")[:10]}


def _stock_review(sec: dict) -> dict | None:
    from invest.modules.research.store import load_candidate_reviews

    for back in range(0, 10):
        day = kit.today() - timedelta(days=back)
        reviews = kit.cached(("mobile-candidate-reviews", str(day)), 300, lambda: load_candidate_reviews(day))
        hits = [r for r in reviews if r["security_id"] == sec["security_id"]]
        if hits:
            best = min(hits, key=lambda r: RATING_ORDER.get((r.get("output") or {}).get("rating"), 3))
            return {"day": str(day), "rule": ((best.get("fact_sheet") or {}).get("rule") or {}).get("name"),
                    **_review_fields(best)}
    return None


def _stock_debate(sec: dict) -> dict | None:
    from invest.modules.research import multi_agent

    rows = multi_agent.debates(sec["security_id"], 1)
    if not rows:
        return None
    out = rows[0]["output"]
    texts = lambda items: [i["text"] if isinstance(i, dict) else str(i) for i in (items or [])]
    return {"at": str(rows[0].get("created_at") or "")[:16].replace("T", " "), "verdict": out.get("verdict"),
            "reasons": texts(out.get("reasons")), "bull": texts(out.get("bull")), "bear": texts(out.get("bear")),
            "counter": out.get("counter") or "", "blind_spots": texts(out.get("blind_spots")),
            "change_mind": texts(out.get("change_mind"))}


def _stock_announcements(sec: dict, limit: int = 8) -> list[dict]:
    from invest.app.pages import stock_events

    rows = kit.cached("research-disclosures", 300, stock_events._disclosure_index).get(sec["code"], [])
    since = kit.today() - timedelta(days=90)
    flagged = [r for r in rows if r["flags"] and r["day"] >= since]
    rest = [r for r in rows if not r["flags"]]
    pick = (flagged + rest)[:limit]
    return [{"day": str(r["day"]), "title": r["title"], "group": r["group"], "flags": r["flags"], "url": r["url"]}
            for r in sorted(pick, key=lambda r: r["day"], reverse=True)]


def _stock_rule_hits(sec: dict) -> list[dict]:
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        rows = conn.execute("SELECT trading_date, rule_id FROM scan_candidate WHERE security_id=? "
                            "AND trading_date >= ? GROUP BY trading_date, rule_id ORDER BY trading_date DESC",
                            (sec["security_id"], str(kit.today() - timedelta(days=30)))).fetchall()
    return [{"day": d, "rule": r} for d, r in rows]


@router.get("/api/m/stock/{code}/scan")
def stock_scan(code: str, device: dict = Depends(device_from_request)):
    """个股 30 秒体检：排雷、估值、AI 评级与研报、风险公告、近 30 天规则命中、正向事件。"""
    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    adjust = "none" if sec["instrument_type"] in kit.LISTED_FUND_DAILY else "qfq"
    bars = kit.cached(("bars", sec["security_id"], adjust), 300,
                      lambda: kit.daily_bars(sec["security_id"], adjust=adjust))
    close = float(bars["close"].iloc[-1]) if len(bars) else None
    lp = _model_json("phase1_a1_event_veto.json").get("live_positive_events") or {}
    events = [{"label": label, "date": r.get("event_date") or r.get("avail_day"), "title": r.get("title")}
              for key, label in POSITIVE_POOLS for r in lp.get(key) or [] if str(r.get("code")) == sec["code"]]
    stock_like = sec["instrument_type"] == "STOCK"
    return _plain({
        "security": {k: sec.get(k) for k in ("security_id", "code", "name", "instrument_type", "exchange")},
        "close": close,
        "veto": _stock_veto(sec) if stock_like else None,
        "valuation": _stock_valuation(sec, close),
        "review": _stock_review(sec),
        "debate": _stock_debate(sec),
        "announcements": _stock_announcements(sec) if stock_like else [],
        "rule_hits": _stock_rule_hits(sec),
        "positive_events": events,
    })


class HoldingsBody(BaseModel):
    codes: list[str]


@router.post("/api/m/holdings/check")
def holdings_check(body: HoldingsBody, device: dict = Depends(device_from_request)):
    """手机持仓逐只体检：排雷、估值便宜/偏贵、AI 评级、近 90 天风险公告、正向事件。只读，不存手机持仓。"""
    from invest.app.pages import stock_events
    from invest.modules.portfolio.checkup import batch_latest_stock_prices

    lp = _model_json("phase1_a1_event_veto.json").get("live_positive_events") or {}
    disclosures = kit.cached("research-disclosures", 300, stock_events._disclosure_index)
    today = kit.today()
    since = today - timedelta(days=90)
    secs = []
    for code in dict.fromkeys(c.strip() for c in body.codes if c.strip()):
        sec = kit.find_security(code)
        if sec is not None and sec["instrument_type"] == "STOCK":
            secs.append(sec)
    batch_prices = batch_latest_stock_prices([s["security_id"] for s in secs], today) if secs else {}
    rows = []
    for sec in secs:
        hit = batch_prices.get(sec["security_id"])
        if hit is not None:
            close = float(hit[0])
        else:
            bars = kit.cached(("bars", sec["security_id"], "qfq"), 300, lambda s=sec: kit.daily_bars(s["security_id"], adjust="qfq"))
            close = float(bars["close"].iloc[-1]) if len(bars) else None
        val = _stock_valuation(sec, close)
        review = _stock_review(sec)
        flagged = [{"day": str(r["day"]), "title": r["title"], "flags": r["flags"], "url": r["url"]}
                   for r in disclosures.get(sec["code"], []) if r["flags"] and r["day"] >= since][:3]
        rows.append({"code": sec["code"], "name": sec["name"], "veto": _stock_veto(sec),
                     "verdict": val["verdict"] if val else None, "rating": review["rating"] if review else None,
                     "review_day": review["day"] if review else None, "flagged": flagged,
                     "positive": [label for key, label in POSITIVE_POOLS for r in lp.get(key) or [] if str(r.get("code")) == sec["code"]]})
    return _plain({"rows": rows, "as_of": str(today)})


@router.get("/api/m/market")
def market(device: dict = Depends(device_from_request)):
    """市场温度：股债 ERP 温度与建议仓位、行业龙头传导、可转债温度与强赎预警。"""
    a2 = _model_json("phase1_a2_erp_allocation.json")
    erp, w = a2.get("live_erp_state") or {}, a2.get("live_weights_a2_2") or {}
    b2 = (_model_json("phase2_b2_chain_gnn.json").get("live_chain_spillover_radar") or {})
    b1 = (_model_json("phase2_b1_cb_strategy.json").get("live_scan") or {})
    pick = lambda rows, keys, n: [{k: r.get(k) for k in keys} for r in (rows or [])[:n]]
    leader_keys = ("code", "name", "close", "r5", "r20")
    return _plain({
        "erp": {k: erp.get(k) for k in ("as_of", "erp", "erp_percentile_5y", "erp_zscore_5y", "y10", "ep_mcap",
                                         "pe_mcap_implied", "temperature_band", "temperature_code", "advice")},
        "allocation": {"scheme": w.get("scheme_name"), "stock_weight": w.get("stock_weight"),
                       "range": w.get("equity_weight_range"), "band": w.get("rebalance_band"),
                       "rows": pick(w.get("rows"), ("name", "role", "weight", "note"), 10)},
        "industries": {"as_of": b2.get("as_of_day"), "summary": b2.get("summary"),
                       "rows": [{"industry": r.get("industry"), "r5": r.get("leaders_capw_r5"), "r20": r.get("leaders_capw_r20"),
                                 "excess20": r.get("leaders_excess_r20_vs_hs300"),
                                 "leaders": pick(r.get("top_leaders"), leader_keys, 3)}
                                for r in b2.get("sw_industries_radar") or []],
                       "chains": [{"name": r.get("chain_name"), "r5": r.get("leaders_avg_r5"), "r20": r.get("leaders_avg_r20"),
                                   "leaders": pick(r.get("leaders"), leader_keys, 3)} for r in b2.get("core_chains_radar") or []],
                       "candidates": pick(b2.get("top_live_spillover_candidates"),
                                          ("code", "name", "industry", "close", "r5", "r20", "pe_ttm", "roe", "div_yield", "safety_tags"), 15)},
        "convertibles": {"as_of": b1.get("as_of_day"), "temperature": b1.get("market_temperature"),
                         "redeem_alerts": pick(b1.get("redeem_red_alerts"), ("bond_code", "bond_name", "stock_name", "close", "convert_premium_pct"), 10),
                         "double_low": pick(b1.get("double_low_top30"), ("bond_code", "bond_name", "stock_name", "close", "convert_premium_pct", "double_low", "rating"), 10),
                         "downward": pick(b1.get("downward_revision_watchlist"), ("bond_code", "bond_name", "stock_name", "close", "convert_premium_pct"), 10)},
    })


@router.get("/api/m/paper-changes")
def paper_changes(days: int = 3, device: dict = Depends(device_from_request)):
    """18 套模拟盘最近几个交易日的买卖，按日聚合，不用逐个点开。"""
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        dates = [d for (d,) in conn.execute("SELECT DISTINCT trading_date FROM port_paper_fill ORDER BY trading_date DESC LIMIT ?", (days,))]
        rows = conn.execute(
            "SELECT f.trading_date, f.account_id, COALESCE(a.name, f.account_id), f.code, f.name, f.side, f.qty, f.price, f.reason "
            "FROM port_paper_fill f LEFT JOIN port_paper_account a USING(account_id) "
            f"WHERE f.trading_date IN ({','.join('?' * len(dates))}) ORDER BY f.trading_date DESC, f.side",
            dates).fetchall() if dates else []
    out = defaultdict(list)
    for d, acc, acc_name, code, name, side, qty, price, reason in rows:
        out[d].append({"account_id": acc, "account": acc_name, "code": code, "name": name, "side": side,
                       "qty": qty, "price": price, "reason": reason})
    return _plain({"days": [{"day": d, "fills": out[d]} for d in dates]})
