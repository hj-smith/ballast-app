"""交易日历与公告可见时刻。

依据《冲突裁决_v0.1》C02、C04、B1：
- 实际时刻一律带时区；交易日用交易所当地日期；对外返回 UTC。
- 只有日期的公告、收盘时刻（含恰好收盘）及之后发布的公告 → 次一交易日开盘可用；
  开盘前发布 → 当日开盘可用；盘中（含午休）发布 → 原时刻可用。
- 查询超出日历覆盖范围就抛 CalendarCoverageError，不按周一到周五去猜。
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd

from invest.platform.calendar.sessions import CN_EXCHANGES, session_for
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import RAW_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
SOURCE = "sina.klc_td_sh"
STD_CALENDAR_PATH = STD_ROOT / "calendar" / "exchange=CN" / "calendar.parquet"
RAW_DIR = RAW_ROOT / "sina" / "trade_calendar"

# 仅用于新浪日历接口跨年滞后时的官方交易所休市公告补齐（一旦新浪同步该年份即自动以新浪为准，绝不瞎猜工作日）
# 2027 年依据《关于上海证券交易所2027年部分节假日休市安排的通知》：
# 元旦 1/1-1/3，春节 2/5-2/14，清明 4/3-4/5，劳动节 5/1-5/5，端午 6/9，中秋 9/15，国庆 10/1-10/7（均含周末休市）
OFFICIAL_SSE_HOLIDAYS_BY_YEAR: dict[int, frozenset[date]] = {
    2027: frozenset(
        [
            date(2027, 1, 1),
            *(date(2027, 2, d) for d in range(5, 14)),
            date(2027, 4, 5),
            *(date(2027, 5, d) for d in range(3, 6)),
            date(2027, 6, 9),
            date(2027, 9, 15),
            *(date(2027, 10, d) for d in range(1, 8)),
        ]
    ),
}


def _official_supplement_days(sina_days: list[date]) -> list[date]:
    """为新浪尚未发布或该年天数不全（<200 日）的、但沪深交易所已正式公告节假日休市安排的年份生成官方交易日。"""
    by_year_cnt: dict[int, int] = {}
    for d in sina_days:
        by_year_cnt[d.year] = by_year_cnt.get(d.year, 0) + 1
    extra: list[date] = []
    for yr in sorted(OFFICIAL_SSE_HOLIDAYS_BY_YEAR):
        if by_year_cnt.get(yr, 0) >= 200:
            continue
        closed = OFFICIAL_SSE_HOLIDAYS_BY_YEAR[yr]
        cur = date(yr, 1, 1)
        end = date(yr, 12, 31)
        while cur <= end:
            if cur.weekday() < 5 and cur not in closed:
                extra.append(cur)
            cur += timedelta(days=1)
    return extra


class CalendarCoverageError(Exception):
    """查询日期超出已落盘日历的覆盖范围。"""


@lru_cache(maxsize=2)
def _trading_days_by_stamp(_stamp: tuple[int, int]) -> tuple[date, ...]:
    df = pd.read_parquet(STD_CALENDAR_PATH, columns=["trading_date"])
    return tuple(sorted(df["trading_date"]))


def _trading_days() -> tuple[date, ...]:
    stat = STD_CALENDAR_PATH.stat()
    return _trading_days_by_stamp((stat.st_mtime_ns, stat.st_size))


def _cn_days(exchange: str) -> tuple[date, ...]:
    if exchange not in CN_EXCHANGES:
        raise KeyError(f"{exchange} 暂无日历数据，第 1 期只做了 CN 日历")
    return _trading_days()


def _check_covered(days: tuple[date, ...], d: date) -> None:
    last = days[-1]
    if d > last:
        raise CalendarCoverageError(f"日历只覆盖到 {last.isoformat()}，查询 {d.isoformat()} 超出范围")


def refresh_cn_calendar() -> int:
    """取新浪交易日历（新浪跨年滞后时按官方沪深交易所已公告休市通知补齐），落 raw 与 std，返回天数。"""
    fetched_at = datetime.now(timezone.utc)
    raw = ak.calendar_trade_date_hist_sina()  # akshare 1.20.45 里旧的 tool_trade_date_hist_sina 改名为这个
    write_sdk_frame("sina", "trade_calendar", {}, raw)

    sina_days = sorted(set(raw["trade_date"]))
    extra_days = _official_supplement_days(sina_days)
    rows = [{"trading_date": d, "source": SOURCE, "fetched_at": fetched_at} for d in sina_days]
    rows.extend({"trading_date": d, "source": "sse.official_holiday_notice", "fetched_at": fetched_at} for d in extra_days)
    std = pd.DataFrame(rows).sort_values("trading_date").drop_duplicates("trading_date", keep="first")
    STD_CALENDAR_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STD_CALENDAR_PATH.with_suffix(".parquet.tmp")
    std.to_parquet(tmp, index=False)
    tmp.replace(STD_CALENDAR_PATH)
    _trading_days_by_stamp.cache_clear()
    return len(std)


def is_trading_day(exchange: str, d: date) -> bool:
    days = _cn_days(exchange)
    _check_covered(days, d)
    i = bisect_left(days, d)
    return i < len(days) and days[i] == d


def next_trading_day(exchange: str, d: date) -> date:
    """严格大于 d 的下一个交易日。"""
    days = _cn_days(exchange)
    _check_covered(days, d)
    i = bisect_right(days, d)
    if i >= len(days):
        raise CalendarCoverageError(f"日历只覆盖到 {days[-1].isoformat()}，{d.isoformat()} 之后没有已知交易日")
    return days[i]


def add_trading_days(exchange: str, d: date, n: int) -> date:
    """d 之后第 n 个交易日（n ≥ 0）；n = 0 时 d 是交易日返回 d，否则返回下一个交易日。"""
    if n < 0:
        raise ValueError(f"n 必须 ≥ 0，收到 {n}")
    days = _cn_days(exchange)
    _check_covered(days, d)
    i = bisect_left(days, d)
    start = i if i < len(days) and days[i] == d else bisect_right(days, d)
    if start + n >= len(days):
        raise CalendarCoverageError(
            f"日历只覆盖到 {days[-1].isoformat()}，{d.isoformat()} 加 {n} 个交易日超出范围"
        )
    return days[start + n]


def trading_days_between(exchange: str, start: date, end: date) -> list[date]:
    """[start, end] 两端都含的交易日。"""
    days = _cn_days(exchange)
    _check_covered(days, end)
    return list(days[bisect_left(days, start) : bisect_right(days, end)])


def _tz(exchange: str) -> ZoneInfo:
    return ZoneInfo(session_for(exchange).tz)


def session_open_utc(exchange: str, d: date) -> datetime:
    return datetime.combine(d, session_for(exchange).open, tzinfo=_tz(exchange)).astimezone(timezone.utc)


def session_close_utc(exchange: str, d: date) -> datetime:
    return datetime.combine(d, session_for(exchange).close, tzinfo=_tz(exchange)).astimezone(timezone.utc)


def available_at(exchange: str, published: datetime | date) -> datetime:
    """一条信息按 B1 规则最早可用的 UTC 时刻。published 是 datetime 时必须带时区。"""
    if not isinstance(published, datetime):
        return session_open_utc(exchange, next_trading_day(exchange, published))
    if published.tzinfo is None:
        raise ValueError(f"published 必须带时区，收到不带时区的 {published!r}")

    session = session_for(exchange)
    local = published.astimezone(_tz(exchange))
    d = local.date()
    if not is_trading_day(exchange, d):
        return session_open_utc(exchange, next_trading_day(exchange, d))
    if local.time() < session.open:
        return session_open_utc(exchange, d)
    if local.time() >= session.close:
        return session_open_utc(exchange, next_trading_day(exchange, d))
    return published.astimezone(timezone.utc)
