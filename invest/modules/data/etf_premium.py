from datetime import datetime, timedelta, timezone
from math import isfinite

from invest.platform.calendar import CalendarCoverageError, session_close_utc, trading_days_between


CROSS_BORDER_ETFS = frozenset({
    "160216",
    "513100", "513500", "513650", "513300", "513110", "513390", "513870",
    "513030", "513520", "513050", "513400", "513630",
    "159920", "159941", "159655", "159612", "159632", "159659", "159501", "159509", "159513", "159529",
})
MONITOR_ETF_CODES = (
    "510300", "510310", "510500", "512890", "510050", "159915", "588000", "159919",
    "513100", "513500", "513030", "513520", "159920", "518880", "511010", "510880",
    "511260", "511220", "511380", "511880", "159941", "159612", "518800", "511090",
    "513650", "159655", "513300", "513110", "513390", "513870", "159632", "159659",
    "159501", "159509", "159513", "159529", "513050", "513400", "160216",
    "159934", "159937", "511130",
)


def is_cross_border_etf(code: str, meta: dict) -> bool:
    name = str(meta.get("name") or "").upper()
    if code in CROSS_BORDER_ETFS or meta.get("is_cross_border") or str(meta.get("rule_class") or "").startswith("ETF_CROSS_BORDER"):
        return True
    if "A股" in name and "QDII" not in name:
        return False
    return meta.get("sleeve") == "US_EQ" or any(
        word in name for word in ("QDII", "跨境", "纳指", "纳斯达克", "标普500", "标普 500", "恒生", "港股", "日经", "美股")
    )


def last_closed_session(now: datetime | None = None) -> str:
    instant = now or datetime.now(timezone.utc)
    today = instant.astimezone(timezone(timedelta(hours=8))).date()
    try:
        days = trading_days_between("SSE", today - timedelta(days=30), today)
    except CalendarCoverageError:
        return ""
    return next((day.isoformat() for day in reversed(days) if session_close_utc("SSE", day) <= instant), "")


def closing_premium(price, price_date, nav, nav_date, session: str) -> float | None:
    if not session or price_date != session or nav_date != session:
        return None
    if not price or not nav or not (isfinite(price) and isfinite(nav) and price > 0 and nav > 0):
        return None
    return round(price / nav - 1, 12)


def etf_quote(snap: dict, session: str) -> dict:
    price_day = snap.get("price_date")
    nav_day = snap.get("nav_date") or ""
    iopv_day = snap.get("iopv_date") or ""
    price = None if snap.get("is_suspended") or snap.get("is_missing_price") else snap.get("close")
    nav = snap.get("unit_nav")
    iopv = snap.get("iopv")
    nav_premium = closing_premium(price, price_day, nav, nav_day, session)
    iopv_premium = closing_premium(price, price_day, iopv, iopv_day, session)
    if nav_premium is not None:
        premium, basis = nav_premium, "same_date_nav"
    elif iopv_premium is not None:
        premium, basis = iopv_premium, "same_date_iopv"
    else:
        premium, basis = None, None
    previous = (snap.get("close_by_date") or {}).get(nav_day) if nav_day and nav_day < (session or price_day or "") else None
    prior = closing_premium(previous, nav_day, nav, nav_day, nav_day)
    cross = is_cross_border_etf(snap.get("code", ""), snap)
    threshold = .02 if cross else .01
    return {**snap, "is_cross_border": cross, "nav_date": nav_day, "iopv_date": iopv_day,
            "current_price": bool(session and price_day == session and price and isfinite(price) and price > 0),
            "premium": premium, "iopv_premium": iopv_premium, "premium_basis": basis,
            "premium_date_matched": premium is not None,
            "premium_alert": premium is not None and premium >= threshold,
            "premium_warning": premium is not None and abs(premium) >= threshold,
            "historical_close": previous, "historical_premium": prior,
            "historical_warning": prior is not None and abs(prior) >= threshold}
