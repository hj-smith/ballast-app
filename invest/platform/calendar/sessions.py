"""交易所会话表：时区、集合竞价开始、开盘、午休起止、收盘。

依据《冲突裁决_v0.1》B1：收盘边界按各交易所自己的会话定义，不写死钟点、不套 A 股钟点。
第 1 期只有 A 股三个交易所（SSE/SZSE/BSE 共用 CN 日历）；HKEX、NYSE、NASDAQ 先只做会话表条目。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time


@dataclass(frozen=True)
class Session:
    """一个交易所的一个交易时段定义（交易所当地时刻）。收盘取连续竞价/收盘集合竞价结束时刻。"""

    exchange: str
    tz: str
    call_auction_start: time
    open: time
    lunch_start: time | None
    lunch_end: time | None
    close: time


SESSIONS: dict[str, Session] = {
    # A 股：北京时间，集合竞价 09:15、开盘 09:30、午休 11:30–13:00、收盘 15:00
    "SSE": Session("SSE", "Asia/Shanghai", time(9, 15), time(9, 30), time(11, 30), time(13, 0), time(15, 0)),
    "SZSE": Session("SZSE", "Asia/Shanghai", time(9, 15), time(9, 30), time(11, 30), time(13, 0), time(15, 0)),
    "BSE": Session("BSE", "Asia/Shanghai", time(9, 15), time(9, 30), time(11, 30), time(13, 0), time(15, 0)),
    # 场外基金：A 股交易日 15:00 前申赎按当日净值；积存金按上海金交所 Au99.99 日盘 09:00–15:30 收盘价
    "OTC": Session("OTC", "Asia/Shanghai", time(9, 30), time(9, 30), None, None, time(15, 0)),
    "SGE": Session("SGE", "Asia/Shanghai", time(9, 0), time(9, 0), time(11, 30), time(13, 30), time(15, 30)),
    # 港股：开市前竞价 09:00、开盘 09:30、午休 12:00–13:00、收盘 16:00
    "HKEX": Session("HKEX", "Asia/Hong_Kong", time(9, 0), time(9, 30), time(12, 0), time(13, 0), time(16, 0)),
    # 美股：开盘竞价即 09:30，无午休，收盘 16:00（美东）
    "NYSE": Session("NYSE", "America/New_York", time(9, 30), time(9, 30), None, None, time(16, 0)),
    "NASDAQ": Session("NASDAQ", "America/New_York", time(9, 30), time(9, 30), None, None, time(16, 0)),
}

# 共用 CN 交易日历的交易所
CN_EXCHANGES = frozenset({"SSE", "SZSE", "BSE", "OTC", "SGE"})   # 场外基金、上海金交所与 A 股同一套节假日


def session_for(exchange: str) -> Session:
    return SESSIONS[exchange]
