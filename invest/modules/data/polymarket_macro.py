r"""Polymarket 全球宏观事件隐含概率雷达（复用 HKUDS/AI-Trader 公开 Gamma + CLOB 无密钥架构）。

职责与边界：
1. 免 API Key 直连 Polymarket 公开接口：
   - Gamma 事件发现：`https://gamma-api.polymarket.com/events`
   - CLOB 盘口校验：`https://clob.polymarket.com/book`（取买一/卖一中间价与价差，严格校验概率 ∈ [0, 1]）
2. 多年常青动态发现（绝不硬编码当年会过期的 slug）：
   自动按 24 小时成交额与流动性筛选远期活跃合约（优先到期日距今 > 14 天），覆盖 4 类核心宏观维度：
   - `fed_next_meeting`：最近一次 FOMC 利率决议隐含概率分布（降息 / 维持 / 加息）
   - `fed_annual_cuts`：未来完整年度美联储累计降息次数分布 → 自动推算市场隐含期望降息次数
   - `us_recession`：美国经济衰退隐含概率
   - `macro_tail_events`：高流动性全球宏观/地缘/通胀尾部事件榜（Top 5）
3. 每日不覆盖追加沉淀至本地数据湖：
   - `N:\投资系统\数据\std\alt_data_lake\polymarket_macro_odds\snapshots_daily.parquet`
   - `N:\投资系统\数据\std\alt_data_lake\polymarket_macro_odds\latest_snapshot.json`
   随 `alt_data_lake` 自动同步至 NAS 与 115 网盘，持续积累跨年历史概率序列。
4. 纪律红线：仅作宏观辅助观察雷达与压力提示灯，绝不自动改动封存默认方案权重。
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from invest.modules.data.feed_guard import (
    BJ,
    UTC,
    FeedCooldownGuard,
    GLOBAL_FEED_GUARD,
    fetch_json_with_guard,
    freshness_status,
)
from invest.platform.persistence.files import write_parquet
from invest.platform.runtime.paths import STD_ROOT

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"

POLY_DIR = STD_ROOT / "alt_data_lake" / "polymarket_macro_odds"
POLY_PARQUET = POLY_DIR / "snapshots_daily.parquet"
POLY_LATEST_JSON = POLY_DIR / "latest_snapshot.json"

_TOKEN_ID_RE = re.compile(r"^\d+$")
_CUT_COUNT_RE = re.compile(r"^\s*(\d+)\b")
_MAX_AGE_SECONDS = 36 * 3600  # 日更雷达，超过 36 小时标 stale


def is_valid_probability(val: Any) -> bool:
    """严格校验 Polymarket 概率值必须位于 [0.0, 1.0]，拦截 token_id 或异常噪声。"""
    if val is None or isinstance(val, bool):
        return False
    try:
        p = float(val)
    except (TypeError, ValueError):
        return False
    return 0.0 <= p <= 1.0


def _parse_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    if isinstance(val, str) and val.strip().startswith("["):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if x is not None and str(x).strip()]
        except Exception:
            return []
    return []


def _parse_end_date(raw: Any) -> date | None:
    s = str(raw or "").strip()[:10]
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _extract_yes_prob_and_token(market: dict[str, Any]) -> tuple[float | None, str | None]:
    outcomes = _parse_json_list(market.get("outcomes"))
    prices = _parse_json_list(market.get("outcomePrices"))
    tokens = _parse_json_list(market.get("clobTokenIds") or market.get("clob_token_ids"))
    yes_idx = 0
    for idx, label in enumerate(outcomes):
        if label.lower() == "yes":
            yes_idx = idx
            break
    prob: float | None = None
    if yes_idx < len(prices) and is_valid_probability(prices[yes_idx]):
        prob = round(float(prices[yes_idx]), 4)
    tok = tokens[yes_idx] if (yes_idx < len(tokens) and _TOKEN_ID_RE.match(tokens[yes_idx])) else None
    return prob, tok


def fetch_clob_mid_price(
    token_id: str,
    *,
    guard: FeedCooldownGuard | None = None,
) -> tuple[float | None, float | None]:
    """直连 Polymarket CLOB 订单簿取最优买一/卖一中间价与价差（bps）。"""
    if not token_id or not _TOKEN_ID_RE.match(token_id):
        return None, None
    try:
        book = fetch_json_with_guard(
            "polymarket_clob",
            f"{CLOB_BASE_URL}/book",
            params={"token_id": token_id},
            timeout=8.0,
            max_retries=1,
            guard=guard,
        )
    except Exception:
        return None, None
    if not isinstance(book, dict):
        return None, None
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    best_bid = max((float(b["price"]) for b in bids if isinstance(b, dict) and is_valid_probability(b.get("price"))), default=None)
    best_ask = min((float(a["price"]) for a in asks if isinstance(a, dict) and is_valid_probability(a.get("price"))), default=None)
    if best_bid is not None and best_ask is not None and best_bid <= best_ask:
        mid = round(0.5 * (best_bid + best_ask), 4)
        spread_pp = round((best_ask - best_bid) * 100.0, 2)
        return mid, spread_pp
    if best_bid is not None:
        return round(best_bid, 4), None
    if best_ask is not None:
        return round(best_ask, 4), None
    return None, None


def _fetch_gamma_events(
    tag_slug: str,
    *,
    order: str = "volume24hr",
    limit: int = 35,
    guard: FeedCooldownGuard | None = None,
) -> list[dict[str, Any]]:
    data = fetch_json_with_guard(
        "polymarket_gamma",
        f"{GAMMA_BASE_URL}/events",
        params={
            "active": "true",
            "closed": "false",
            "limit": str(limit),
            "order": order,
            "ascending": "false",
            "tag_slug": tag_slug,
        },
        timeout=15.0,
        max_retries=2,
        guard=guard,
    )
    return [ev for ev in data if isinstance(ev, dict)] if isinstance(data, list) else []


def _search_gamma_events(
    query: str,
    *,
    guard: FeedCooldownGuard | None = None,
) -> list[dict[str, Any]]:
    data = fetch_json_with_guard(
        "polymarket_gamma",
        f"{GAMMA_BASE_URL}/public-search",
        params={"q": query},
        timeout=15.0,
        max_retries=2,
        guard=guard,
    )
    evs = data.get("events") if isinstance(data, dict) else []
    return [ev for ev in (evs or []) if isinstance(ev, dict) and not ev.get("closed")]


_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_EN_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s*(\d{4})\b",
    re.I,
)


def _label_end_date(label: str) -> date | None:
    m = _EN_DATE_RE.search(label or "")
    if not m:
        return None
    try:
        return date(int(m.group(3)), _MONTH_MAP[m.group(1).lower()], int(m.group(2)))
    except ValueError:
        return None


def _zh_label(label: str) -> str:
    s = (label or "").strip()
    lo = s.lower()
    if lo == "no change":
        return "维持利率不变"
    m_bp = re.match(r"^(\d+\+?)\s*bps\s*(increase|decrease)$", lo)
    if m_bp:
        verb = "加息" if m_bp.group(2) == "increase" else "降息"
        return f"{verb} {m_bp.group(1)}bp"
    d_lbl = _label_end_date(s)
    if d_lbl is not None and _EN_DATE_RE.fullmatch(s):
        return f"{d_lbl.year}年{d_lbl.month}月{d_lbl.day}日前"
    m_rec = re.search(r"us recession by end of (\d{4})", lo)
    if m_rec:
        return f"{m_rec.group(1)}年底前美国经济衰退"
    return s


def _zh_title(title: str, end_d: date | None = None) -> str:
    s = (title or "").strip()
    lo = s.lower()
    m_fed = re.match(r"^fed decision in ([a-z]+)\??$", lo)
    if m_fed and m_fed.group(1) in _MONTH_MAP:
        mo = _MONTH_MAP[m_fed.group(1)]
        yr = f"{end_d.year}年" if end_d else ""
        return f"{yr}{mo}月美联储议息决议"
    m_rec = re.search(r"u\.?s\.?\s*recession by end of (\d{4})", lo)
    if m_rec:
        return f"{m_rec.group(1)}年底前美国经济衰退"
    m_cuts = re.search(r"how many fed rate cuts in (\d{4})", lo)
    if m_cuts:
        return f"{m_cuts.group(1)}年美联储累计降息次数"
    return s


def _parse_event_buckets(
    ev: dict[str, Any],
    *,
    today: date | None = None,
    verify_top_clob: bool = True,
    guard: FeedCooldownGuard | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in ev.get("markets") or []:
        if not isinstance(m, dict):
            continue
        if m.get("closed") or (m.get("active") is False):
            continue
        label = str(m.get("groupItemTitle") or m.get("question") or m.get("slug") or "").strip()
        if today is not None:
            m_end = _parse_end_date(m.get("endDate")) or _label_end_date(label)
            if m_end is not None and m_end <= today:
                continue
        prob, tok = _extract_yes_prob_and_token(m)
        if prob is None:
            continue
        rows.append({
            "market_slug": str(m.get("slug") or ""),
            "label": label,
            "label_zh": _zh_label(label),
            "prob": prob,
            "prob_pct": round(prob * 100.0, 2),
            "token_id": tok,
            "clob_spread_pp": None,
            "liquidity": round(float(m.get("liquidity") or 0.0), 1),
        })
    rows.sort(key=lambda r: r["prob"], reverse=True)
    if verify_top_clob and rows:
        # 仅对前 2 个最高概率档位做一次 CLOB 订单簿校验，避免过度请求
        for item in rows[:2]:
            if item.get("token_id"):
                mid, sp = fetch_clob_mid_price(item["token_id"], guard=guard)
                if mid is not None and is_valid_probability(mid):
                    item["prob"] = mid
                    item["prob_pct"] = round(mid * 100.0, 2)
                    item["clob_spread_pp"] = sp
        rows.sort(key=lambda r: r["prob"], reverse=True)
    return rows


def _pick_best_event(
    events: list[dict[str, Any]],
    predicate,
    today: date,
    *,
    min_days_ahead: int = 14,
) -> dict[str, Any] | None:
    matched = [ev for ev in events if predicate(ev)]
    if not matched:
        return None
    forward = [
        ev for ev in matched
        if (_parse_end_date(ev.get("endDate")) is None)
        or ((_parse_end_date(ev.get("endDate")) - today).days > min_days_ahead)
    ]
    pool = forward if forward else matched
    # 综合流动性与 24h 成交量排序，过滤僵尸合约
    pool.sort(key=lambda e: (float(e.get("liquidity") or 0.0) + 2.0 * float(e.get("volume24hr") or 0.0)), reverse=True)
    return pool[0]


def _expected_cuts_from_buckets(buckets: list[dict[str, Any]]) -> float | None:
    num, den = 0.0, 0.0
    for b in buckets:
        m = _CUT_COUNT_RE.match(str(b.get("label") or ""))
        if not m:
            continue
        k = float(int(m.group(1)))
        p = float(b["prob"])
        num += k * p
        den += p
    if den < 0.50:
        return None
    return round(num / den, 2)


def refresh_polymarket_macro(
    *,
    verify_clob: bool = True,
    guard: FeedCooldownGuard | None = None,
) -> dict[str, Any]:
    """实时拉取 Polymarket 全球宏观事件隐含概率，增量追加落盘 Parquet 与最新快照 JSON。"""
    fg = guard or GLOBAL_FEED_GUARD
    now_utc = datetime.now(UTC)
    now_bj = now_utc.astimezone(BJ)
    today_bj = now_bj.date()

    fed_events = _fetch_gamma_events("fed", order="volume24hr", limit=30, guard=fg)
    econ_vol = _fetch_gamma_events("economy", order="volume24hr", limit=35, guard=fg)
    econ_liq = _fetch_gamma_events("economy", order="liquidity", limit=40, guard=fg)
    rec_search = _search_gamma_events("recession", guard=fg)
    geo_events = _fetch_gamma_events("geopolitics", order="volume24hr", limit=25, guard=fg)

    # 去重合并
    seen_slugs: set[str] = set()
    all_econ: list[dict[str, Any]] = []
    for ev in econ_vol + econ_liq + rec_search:
        sl = str(ev.get("slug") or "")
        if sl and sl not in seen_slugs:
            seen_slugs.add(sl)
            all_econ.append(ev)

    # 1) 最近一次 FOMC 利率决议（未来 5..120 天内流动性最高的 fed-decision-*）
    def _is_fomc_meeting(ev: dict[str, Any]) -> bool:
        title = str(ev.get("title") or "").lower()
        return ("fed decision in " in title) and (len(ev.get("markets") or []) >= 3)

    fomc_candidates = [
        ev for ev in fed_events
        if _is_fomc_meeting(ev)
        and (_parse_end_date(ev.get("endDate")) is not None)
        and (0 <= (_parse_end_date(ev.get("endDate")) - today_bj).days <= 120)
    ]
    fomc_candidates.sort(key=lambda e: (_parse_end_date(e.get("endDate")) or date(2099, 1, 1), -float(e.get("liquidity") or 0.0)))
    ev_fomc = fomc_candidates[0] if fomc_candidates else _pick_best_event(fed_events, _is_fomc_meeting, today_bj, min_days_ahead=1)

    # 2) 未来年度美联储累计降息次数分布
    ev_cuts = _pick_best_event(
        fed_events + all_econ,
        lambda e: "how many fed rate cuts" in str(e.get("title") or "").lower(),
        today_bj,
        min_days_ahead=14,
    )

    # 3) 美国经济衰退隐含概率
    ev_rec = _pick_best_event(
        all_econ,
        lambda e: "us recession" in str(e.get("title") or "").lower() or "u.s. recession" in str(e.get("title") or "").lower(),
        today_bj,
        min_days_ahead=14,
    )

    # 4) 全球宏观/地缘尾部风险 Top 5（剔除上面已选、纯公司八卦与极低流动性）
    used_slugs = {str(e.get("slug") or "") for e in (ev_fomc, ev_cuts, ev_rec) if e}
    tail_keywords = (
        "tariff", "inflation", "oil", "hormuz", "china", "taiwan", "eu", "russia",
        "iran", "war", "invade", "ceasefire", "shutdown", "default", "fed", "gdp", "cpi", "unemployment",
    )
    tail_pool = []
    for ev in all_econ + geo_events:
        sl = str(ev.get("slug") or "")
        if not sl or sl in used_slugs:
            continue
        title_l = str(ev.get("title") or "").lower()
        liq = float(ev.get("liquidity") or 0.0)
        vol24 = float(ev.get("volume24hr") or 0.0)
        if liq < 30000.0 or vol24 < 5000.0:
            continue
        end_d = _parse_end_date(ev.get("endDate"))
        if end_d is not None and (end_d - today_bj).days <= 14:
            continue
        if any(kw in title_l for kw in tail_keywords):
            used_slugs.add(sl)
            tail_pool.append(ev)
    tail_pool.sort(key=lambda e: float(e.get("volume24hr") or 0.0), reverse=True)
    tail_selected = tail_pool[:5]

    snapshot_rows: list[dict[str, Any]] = []

    def _pack_event(cat: str, ev: dict[str, Any] | None, *, top_k: int = 5) -> dict[str, Any] | None:
        if not ev:
            return None
        buckets = _parse_event_buckets(ev, today=today_bj, verify_top_clob=verify_clob, guard=fg)
        if not buckets:
            return None
        slug = str(ev.get("slug") or "")
        title = str(ev.get("title") or slug)
        end_d = _parse_end_date(ev.get("endDate"))
        title_zh = _zh_title(title, end_d)
        liq = round(float(ev.get("liquidity") or 0.0), 1)
        vol24 = round(float(ev.get("volume24hr") or 0.0), 1)
        for b in buckets[:top_k]:
            snapshot_rows.append({
                "snapshot_date_bj": today_bj.isoformat(),
                "fetched_at_utc": now_utc.isoformat().replace("+00:00", "Z"),
                "category": cat,
                "event_slug": slug,
                "event_title": title,
                "end_date": end_d.isoformat() if end_d else "",
                "market_slug": b["market_slug"],
                "outcome_label": b["label"],
                "prob": float(b["prob"]),
                "clob_spread_pp": b["clob_spread_pp"],
                "event_liquidity_usd": liq,
                "event_volume24h_usd": vol24,
            })
        return {
            "slug": slug,
            "title": title,
            "title_zh": title_zh,
            "end_date": end_d.isoformat() if end_d else None,
            "liquidity_usd": liq,
            "volume24h_usd": vol24,
            "top_outcome": buckets[0]["label"],
            "top_outcome_zh": buckets[0]["label_zh"],
            "top_prob_pct": buckets[0]["prob_pct"],
            "buckets": buckets[:top_k],
        }

    fomc_obj = _pack_event("fed_next_meeting", ev_fomc, top_k=5)
    cuts_obj = _pack_event("fed_annual_cuts", ev_cuts, top_k=8)
    rec_obj = _pack_event("us_recession", ev_rec, top_k=2)
    tail_objs = [x for x in (_pack_event("macro_tail_events", e, top_k=2) for e in tail_selected) if x]

    expected_cuts = _expected_cuts_from_buckets(cuts_obj["buckets"]) if cuts_obj else None
    if cuts_obj is not None:
        cuts_obj["expected_cuts"] = expected_cuts

    # 计算宏观事件压力状态灯（纯观察提示）
    rec_pct = float(rec_obj["top_prob_pct"]) if rec_obj else 0.0
    hike_pct = 0.0
    if fomc_obj:
        for b in fomc_obj["buckets"]:
            if "increase" in b["label"].lower() or "hike" in b["label"].lower():
                hike_pct += float(b["prob_pct"])

    if rec_pct >= 40.0:
        regime_label, level = f"警惕 · 美国衰退隐含概率偏高（{rec_pct:.1f}%）", "warn"
    elif hike_pct >= 50.0:
        regime_label, level = f"鹰派紧缩预期（下次议息加息概率 {hike_pct:.1f}%）", "live"
    else:
        regime_label, level = "全球宏观事件定价常态平稳", "ok"

    # 追加保存每日 Parquet（同一交易日同主键覆盖最新一次，跨日永久保留历史！）
    POLY_DIR.mkdir(parents=True, exist_ok=True)
    added_rows = 0
    total_days = 1
    if snapshot_rows:
        new_df = pd.DataFrame(snapshot_rows)
        key_cols = ["snapshot_date_bj", "category", "event_slug", "market_slug", "outcome_label"]
        if POLY_PARQUET.is_file():
            old_df = pd.read_parquet(POLY_PARQUET)
            merged = pd.concat([old_df, new_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=key_cols, keep="last").sort_values(
                ["snapshot_date_bj", "category", "event_slug", "prob"], ascending=[True, True, True, False]
            )
        else:
            merged = new_df
        write_parquet(merged, POLY_PARQUET)
        added_rows = len(new_df)
        total_days = int(merged["snapshot_date_bj"].nunique())

    summary = {
        "available": bool(snapshot_rows),
        "as_of": today_bj.isoformat(),
        "fetched_at_utc": now_utc.isoformat().replace("+00:00", "Z"),
        "fetched_at_bj": now_bj.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "Polymarket Gamma + CLOB (公开免密钥)",
        "rows_archived_today": added_rows,
        "total_archive_days": total_days,
        "regime_label": regime_label,
        "level": level,
        "hike_prob_pct": round(hike_pct, 2),
        "recession_prob_pct": round(rec_pct, 2) if rec_obj else None,
        "expected_annual_cuts": expected_cuts,
        "fed_next_meeting": fomc_obj,
        "fed_annual_cuts": cuts_obj,
        "us_recession": rec_obj,
        "macro_tail_events": tail_objs,
        "policy_note": (
            "复用公开 Polymarket Gamma/CLOB 订单簿隐含概率，每日自动归档至本地数据湖（alt_data_lake/polymarket_macro_odds）"
            "并同步 NAS/115 备份；现作美联储政策路径、衰退与地缘尾部风险的宏观辅助雷达，绝不自动改动封存默认策略权重。"
        ),
    }
    POLY_LATEST_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_polymarket_macro_radar(*, now_utc: datetime | None = None) -> dict[str, Any]:
    """只读读取本地最新 Polymarket 宏观概率快照，并实时附加存储态新鲜度校验（绝不阻塞网页请求）。"""
    if not POLY_LATEST_JSON.is_file():
        return {
            "available": False,
            "stale": True,
            "note": "尚未完成首次 Polymarket 宏观事件概率归档（随每日风险雷达自动刷新）",
        }
    try:
        data = json.loads(POLY_LATEST_JSON.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"available": False, "stale": True, "note": f"Polymarket 快照读取失败: {exc}"}

    st = freshness_status(data.get("fetched_at_utc") or data.get("as_of"), _MAX_AGE_SECONDS, now=now_utc)
    data["freshness"] = st
    data["stale"] = st["stale"]
    if st["stale"]:
        data["regime_label"] = f"数据已过时（距今 {round((st['age_seconds'] or 0) / 3600.0, 1)}h）"
        data["level"] = "warn"
    return data
