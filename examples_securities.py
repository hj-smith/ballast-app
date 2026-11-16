"""证券主数据与身份映射验收例子：逐条打印「实际 / 期望」。

跑法：
  .venv\\Scripts\\python.exe -X utf8 -B examples_securities.py
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd

from invest.modules.data import (
    STD_SECURITIES_PATH,
    get_security,
    refresh_securities,
    resolve,
    universe,
)

BJ = timezone(timedelta(hours=8))
REF = date(2026, 11, 16)


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")


def main() -> None:
    today = datetime.now(timezone.utc).astimezone(BJ).date()

    first = refresh_securities()
    print(f"1) 第一次刷新（{first['fetched_at']}）")
    print(f"   按交易所 {first['exchanges']}")
    print(f"   按板块   {first['boards']}")
    print(f"   按类型   {first['instrument_types']}")
    print(f"   新分配编号 {first['new_security_ids']}，版本变化 {first['version_changes']}，"
          f"未识别 {len(first['unrecognized'])} 个：{first['unrecognized']}")
    stocks = first["instrument_types"]["STOCK"]
    etfs = first["instrument_types"]["ETF"]
    show("   沪深北 A 股合计 5000 以上", stocks > 5000, True)
    show("   ETF 500 以上", etfs > 500, True)
    print()

    sid = resolve("SSE", "600036", REF)
    show("2) resolve(SSE, 600036, 2026-11-16) 是 SEC+8 位流水号",
         len(sid) == 11 and sid.startswith("SEC"), True)
    print(f"   得到的编号 {sid}")
    print()

    bank = get_security(sid, REF)
    show("3a) get_security 板块", bank["board"], "MAIN")
    show("3b) get_security 类型", bank["instrument_type"], "STOCK")
    show("3c) get_security 名称含'招商银行'", "招商银行" in bank["name"], True)
    print(f"   名称 {bank['name']}")
    print()

    std = pd.read_parquet(STD_SECURITIES_PATH)
    delisted = std[(std["exchange"] == "SSE") & std["delist_date"].notna()].sort_values("delist_date")
    gone = delisted.iloc[-1]
    delist_date = pd.Timestamp(gone["delist_date"]).date()
    before = delist_date - timedelta(days=365)
    print(f"4) 沪市退市股 {gone['code']} {gone['name']}，退市日期 {delist_date}（板块 {gone['board']}）")
    show(f"   在 universe({before}) 里", gone["code"] in set(universe(before)["code"]), True)
    show("   在 universe(2026-11-16) 里", gone["code"] in set(universe(REF)["code"]), False)
    print()

    etf = get_security(resolve("SSE", "513650", today), today)
    show("5a) 513650 类型", etf["instrument_type"], "ETF")
    show("5b) 513650 板块", etf["board"], "ETF")
    print()

    for board in ("STAR", "CHINEXT"):
        sample = std[std["board"] == board].iloc[0]
        got = get_security(sample["security_id"], REF)
        show(f"6) {sample['code']} 板块", got["board"], board)
    print()

    second = refresh_securities()
    print(f"7) 第二次刷新（{second['fetched_at']}）：新分配 {second['new_security_ids']}，"
          f"版本变化 {second['version_changes']}，总记录 {second['total']}")
    show("   版本变化数", second["version_changes"], 0)
    show("   新分配编号数", second["new_security_ids"], 0)
    show("   再 resolve 同一只", resolve("SSE", "600036", REF), sid)
    print(f"   std 版本行数 {len(std)} → {len(pd.read_parquet(STD_SECURITIES_PATH))}（两次刷新之间没有新版本）")


if __name__ == "__main__":
    main()
