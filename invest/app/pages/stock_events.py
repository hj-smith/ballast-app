"""公告分类、股东风险跟踪和日线筹码成本近似。"""
from __future__ import annotations

import html
import json
import re
from datetime import date
from decimal import Decimal
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Literal

from invest.app import kit
from invest.app.pages.stock_valuation import security
from invest.modules.data.disclosures import DISCLOSURES_ROOT, report_type_of
from invest.modules.valuation import panels as p
from invest.platform.runtime.paths import RAW_ROOT

router = APIRouter()
kit.STOCK_PANELS.append(dict(key="events", title="公告与筹码", order=30))
GROUPS = ("业绩预告/快报", "定期报告", "分红除权", "风险/问询", "其他")
RULES = {
    "监管与人事": ("监管函", "监管工作函", "问询函", "关注函", "立案", "警示函", "处罚", "减持", "辞任", "辞职", "高管变动", "聘任高级管理人员", "高级管理人员变动", "行长任职"),
    "质押": ("质押",), "解禁": ("解禁", "解除限售", "限售上市流通", "限售股上市流通"),
}


class Note(BaseModel):
    kind: Literal["regulatory", "pledge", "unlock", "earnings"]
    date: date
    title: str
    ratio: Decimal | None = None
    amount: Decimal | None = None
    consensus: Decimal | None = None
    url: str = ""
    id: int | None = None


def _link(url):
    try:
        parts = urlsplit(url or "")
        return url if parts.scheme in ("http", "https") and parts.hostname else None
    except ValueError:
        return None


def _classify(title, report_type=None):
    flags = [tag for tag, keywords in RULES.items() if any(key in title for key in keywords)]
    if any(word in title for word in ("业绩预告", "业绩快报", "业绩预增", "业绩预减", "盈利预警")):
        return GROUPS[0], flags
    if flags or any(word in title for word in ("风险警示", "风险提示")):
        return GROUPS[3], flags
    if any(word in title for word in ("权益分派", "除权", "除息", "分红", "派息", "利润分配")):
        return GROUPS[2], flags
    if report_type or report_type_of(title):
        return GROUPS[1], flags
    return GROUPS[4], flags


def _disclosure_index():
    """标准披露和巨潮已归档原始公告按证券建进程索引，首个请求读一次。"""
    found = {}

    def add(code, title, when, orig, url, category=None):
        title = html.unescape(re.sub(r"</?em>", "", title))
        day = when.astimezone(kit.BJ).date()
        group, flags = _classify(title, category)
        prefix, sep, rest = title.partition(":")
        if not sep:
            prefix, sep, rest = title.partition("：")
        key = (day, re.sub(r"\s+", "", rest if sep and len(prefix) <= 15 else title))
        found.setdefault(code, {}).setdefault(key, {"title": title, "day": day, "group": group,
            "flags": flags, "source": orig, "url": _link(url)})

    for file in sorted(DISCLOSURES_ROOT.glob("day=*/*.parquet")):
        for row in pd.read_parquet(file).itertuples():
            add(row.code, row.title, row.published_at, row.source, row.url, row.report_type)
    cninfo = RAW_ROOT / "cninfo"
    files = [*cninfo.glob("announcement_query/dt=*/*.bin"),
             *cninfo.glob("dt=*/*.json")]
    for path in sorted(files):
        if path.name.endswith(".meta.json"):
            continue
        payload = json.loads(path.read_bytes())
        for row in payload.get("announcements") or []:
            if not row["secCode"]:
                continue
            stamp = pd.Timestamp(row["announcementTime"], unit="ms", tz="UTC")
            url = "https://static.cninfo.com.cn/" + row["adjunctUrl"] if row["adjunctUrl"] else ""
            add(row["secCode"], row["announcementTitle"], stamp, "巨潮资讯", url)
    return {code: sorted(rows.values(), key=lambda row: (row["day"], row["title"]), reverse=True)
            for code, rows in found.items()}


def _chips(sec, window):
    sid = sec["security_id"]
    end = kit.today()
    bars = kit.cached_sig("research-chips-bars", (sid, end),
                          lambda: kit.daily_bars(sid, end=end, adjust="qfq"))
    bars = bars[bars.volume.gt(0) & bars.low.gt(0) & bars.high.ge(bars.low)].tail(window)
    if bars.empty:
        return None
    quote = p.market_shares(sec)
    last = bars.iloc[-1]
    low, high = float(bars.low.min()), float(bars.high.max())
    if low == high:
        low, high = low * .999, high * 1.001
    edges = np.linspace(low, high, 36)
    cost = (edges[:-1] + edges[1:]) / 2
    mass = np.zeros(len(cost))
    float_shares = quote["float"] if quote["date"] and quote["date"] <= last.trading_date else None
    # 无流通盘口径时，使用近似的 20 日滚动换手基数，页面明确区分。
    liquidity = bars.volume.rolling(20, min_periods=1).mean().to_numpy() * 20
    for row, denom in zip(bars.itertuples(), liquidity):
        q = min(1, row.volume / (float(float_shares) if float_shares and float_shares > 0 else denom))
        # 对日内区间积分，均匀量在网格边界上也保持质量守恒。
        if row.high > row.low:
            supply = np.diff(np.clip((edges - row.low) / (row.high - row.low), 0, 1))
        else:
            supply = np.zeros(len(cost))
            supply[np.clip(np.searchsorted(edges, row.close, side="right") - 1, 0, len(cost) - 1)] = 1
        mass = mass * (1 - q) + supply * q
    coverage = float(mass.sum())
    mass /= coverage
    cdf = np.r_[0, np.cumsum(mass)]
    lo, hi = np.interp([.05, .95], cdf, edges)
    price = float(last.close)
    profit = float(np.dot(mass, np.clip((price - edges[:-1]) / np.diff(edges), 0, 1)))
    return {"n": len(bars), "start": bars.trading_date.iloc[0], "end": last.trading_date, "close": price,
            "profit": profit, "average": float(np.dot(mass, cost)), "low": float(lo), "high": float(hi),
            "concentration": float((hi - lo) / (hi + lo)), "coverage": coverage, "float": float_shares,
            "quote_date": quote["date"], "bins": [f"{value:.3f}" for value in cost],
            "bars": [{"value": round(float(x) * 100, 4), "itemStyle": {"color": "#a15c43" if v <= price else "#386f74"}}
                     for v, x in zip(cost, mass)]}


@router.get("/stock/{code}/panel/events", response_class=HTMLResponse)
def events_panel(request: Request, code: str, kind: str = "", window: int = Query(120, gt=0)):
    sec = security(code)
    sid = sec["security_id"]
    disclosures = kit.cached("research-disclosures", 300, _disclosure_index).get(sec["code"], [])
    user_notes = p.notes(sid)
    manual = [note for note in user_notes if note["kind"] in ("regulatory", "pledge", "unlock", "earnings")]
    for note in manual:
        info = note["payload"]
        note["surprise"] = (info["amount"] - info["consensus"]) / abs(info["consensus"]) if (
            note["kind"] == "earnings" and info["amount"] is not None and info["consensus"]) else None
    return kit.fragment(request, "stock_panel_events.html", sec=sec, groups=GROUPS, kind=kind, window=window,
        disclosures=[row for row in disclosures if not kind or row["group"] == kind],
        flagged=[row for row in disclosures if row["flags"]], notes=manual,
        current_pledge=next((note for note in manual if note["kind"] == "pledge" and note["payload"]["ratio"] is not None
                             and note["event_date"] <= str(kit.today())), None),
        earliest=disclosures[-1]["day"] if disclosures else None, latest=disclosures[0]["day"] if disclosures else None,
        chips=kit.cached_sig("research-cyq", (sid, window, kit.today()), lambda: _chips(sec, window)),
        today=kit.today(), source_link=_link)


@router.post("/stock/{code}/panel/events/note")
def add_note(code: str, data: Note):
    payload = data.model_dump(exclude={"date", "kind", "title", "id"})
    return {"id": p.save_note(security(code)["security_id"], data.kind, data.date, data.title, payload, data.id)}
