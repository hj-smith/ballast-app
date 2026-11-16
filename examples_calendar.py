"""交易日历验收例子：逐条打印「实际 / 期望」。

跑法（先跑一次 refresh_cn_calendar 再跑本脚本）：
  .venv\\Scripts\\python.exe -X utf8 -B examples_calendar.py
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd

from invest.platform.calendar import (
    CalendarCoverageError,
    add_trading_days,
    available_at,
    is_trading_day,
    next_trading_day,
    session_close_utc,
    session_open_utc,
    trading_days_between,
)
from invest.platform.calendar.trading_calendar import STD_CALENDAR_PATH

SSE = "SSE"


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")


def main() -> None:
    coverage = pd.read_parquet(STD_CALENDAR_PATH, columns=["trading_date"])["trading_date"]
    print(f"日历覆盖 {min(coverage)} 至 {max(coverage)}，共 {len(coverage)} 个交易日\n")

    show(
        "1) next_trading_day(SSE, 2026-11-13 周五)",
        next_trading_day(SSE, date(2026, 11, 13)),
        date(2026, 11, 16),
    )
    show(
        "2) is_trading_day(SSE, 2026-10-01 国庆)",
        is_trading_day(SSE, date(2026, 10, 1)),
        False,
    )
    show(
        "3) available_at(SSE, 2026-11-16 15:00:00+08:00 收盘整点)",
        available_at(SSE, datetime(2026, 11, 16, 15, 0, 0, tzinfo=timezone(timedelta(hours=8)))),
        datetime(2026, 11, 17, 1, 30, tzinfo=timezone.utc),
    )
    show(
        "4) available_at(SSE, 2026-11-16 14:59:59+08:00 盘中)",
        available_at(SSE, datetime(2026, 11, 16, 14, 59, 59, tzinfo=timezone(timedelta(hours=8)))),
        datetime(2026, 11, 16, 6, 59, 59, tzinfo=timezone.utc),
    )
    show(
        "5) available_at(SSE, 2026-11-16 08:00+08:00 开盘前)",
        available_at(SSE, datetime(2026, 11, 16, 8, 0, tzinfo=timezone(timedelta(hours=8)))),
        datetime(2026, 11, 16, 1, 30, tzinfo=timezone.utc),
    )
    show(
        "6) available_at(SSE, date 2026-11-14 周六)",
        available_at(SSE, date(2026, 11, 14)),
        datetime(2026, 11, 16, 1, 30, tzinfo=timezone.utc),
    )
    show(
        "7a) add_trading_days(SSE, 2026-11-16, 1)",
        add_trading_days(SSE, date(2026, 11, 16), 1),
        date(2026, 11, 17),
    )
    show(
        "7b) add_trading_days(SSE, 2026-11-14 周六, 0)",
        add_trading_days(SSE, date(2026, 11, 14), 0),
        date(2026, 11, 16),
    )

    last = max(coverage)
    print(f"8) 日历覆盖的最后一天：{last}")
    try:
        next_trading_day(SSE, last + timedelta(days=1))
        actual = "没有抛异常"
    except CalendarCoverageError as exc:
        actual = f"CalendarCoverageError，写明覆盖到 {last.isoformat()}：{last.isoformat() in str(exc)}"
    show("   对 last+1 调用 next_trading_day", actual, f"CalendarCoverageError，写明覆盖到 {last.isoformat()}：True")

    # 会话时刻自查：A 股 15:00 收盘 = 07:00Z
    show("附) session_close_utc(SSE, 2026-11-16)", session_close_utc(SSE, date(2026, 11, 16)), datetime(2026, 11, 16, 7, 0, tzinfo=timezone.utc))
    show("附) session_open_utc(SSE, 2026-11-16)", session_open_utc(SSE, date(2026, 11, 16)), datetime(2026, 11, 16, 1, 30, tzinfo=timezone.utc))
    print(f"附) trading_days_between(SSE, 2026-11-13, 2026-11-17) = {trading_days_between(SSE, date(2026, 11, 13), date(2026, 11, 17))}")


if __name__ == "__main__":
    main()
