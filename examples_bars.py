"""日线三源入库与体检验收例子：逐条打印「实际 / 期望」。

跑法：
  .venv\\Scripts\\python.exe -X utf8 -B examples_bars.py
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from invest.modules.data import (
    CHECK_ROOT,
    health_check,
    ingest_daily,
    load_daily,
    resolve,
)
from invest.platform.calendar import trading_days_between

REF = date(2026, 11, 16)
START, END = date(2023, 11, 16), date(2026, 11, 16)
SECURITIES = [
    ("SSE", "600036"), ("SZSE", "300054"), ("SSE", "513650"),
    ("SSE", "600019"), ("SZSE", "002643"), ("SSE", "600941"),
]


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")


def check_table(start: date, end: date) -> pd.DataFrame:
    paths = [
        CHECK_ROOT / f"year={year}" / "part-000.parquet"
        for year in range(start.year, end.year + 1)
        if (CHECK_ROOT / f"year={year}" / "part-000.parquet").exists()
    ]
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def std_row_count(security_ids: list[str], start: date, end: date) -> int:
    return sum(len(load_daily(security_id, start, end)) for security_id in security_ids)


def main() -> None:
    ids = {code: resolve(exchange, code, REF) for exchange, code in SECURITIES}
    security_ids = list(ids.values())
    days = trading_days_between("SSE", START, END)

    result = ingest_daily(security_ids, START, END)
    print(f"1) 入库 {START}～{END}（fetched_at {result['fetched_at']}）")
    for source, stats in result["sources"].items():
        print(f"   {source:8s} 成功 {stats['ok']} / 失败 {stats['failed']}  {stats['errors']}")
    print(f"   新浪写入 std {result['rows_written']} 行；复权因子 {result['adj_factor']['rows']} 行"
          f"（跳过 {len(result['adj_factor']['skipped'])} 只非股票）；"
          f"对账表 {result['check']['rows']} 行，不一致 {result['check']['mismatch']} 条")
    counts = {}
    for code, security_id in ids.items():
        counts[code] = len(load_daily(security_id, START, END))
        print(f"   {code} 实际 {counts[code]} 行 / 交易日历 {len(days)} 天")
    show("   六只每只行数都等于日历天数（726 天左右）",
         sorted(set(counts.values())), [len(days)])
    print()

    bar = load_daily(ids["600036"], date(2026, 11, 16), date(2026, 11, 16)).iloc[0]
    print("2) 600036 2026-11-16")
    show("   收盘（不复权，元）", round(float(bar["close"]), 2), 43.40)
    print(f"   该日 volume（单位应为股）{bar['volume']}，amount {bar['amount']:.0f} 元")
    show("   成交量在 8000 万股以上（单位是股，不是手）", int(bar["volume"]) > 80_000_000, True)
    print()

    etf = load_daily(ids["513650"], END - timedelta(days=10), END)
    print("3) 513650 最近 3 天收盘（ETF 走 fund_etf_hist_sina，保留三位小数）")
    tail = etf.tail(3)
    for row in tail.itertuples():
        print(f"   {row.trading_date}  收盘 {row.close:.3f}")
    show("   三位小数里至少有一天第三位不为 0",
         any(round(float(close), 3) != round(float(close), 2) for close in tail["close"]), True)
    print()

    print("4) 三源对账（close / volume 一致率，判据：价格 |Δ|≤0.001 元、成交量 Δ≤100 股）")
    for code, security_id in ids.items():
        stats = result["check"]["by_security"].get(security_id)
        if stats is None:
            print(f"   {code} 三源不全，跳过对账")
            continue
        print(f"   {code} close 一致率 {stats['close_agree_rate']}%  "
              f"volume 一致率 {stats['volume_agree_rate']}%  不一致 {stats['mismatch']} 条")
    check = check_table(START, END)
    bad = check[~check["agree"]]
    print(f"   对账表共 {len(check)} 行，不一致 {len(bad)} 行；前 5 条原样：")
    print(bad.head(5).to_string(index=False) if len(bad) else "   （无不一致）")
    print()

    issues = health_check(security_ids, START, END)
    print(f"5) health_check 问题条数 {len(issues)}；前 10 条：")
    print(issues.head(10).to_string(index=False) if len(issues) else "   （无问题）")
    print()

    before = std_row_count(security_ids, START, END)
    again = ingest_daily(security_ids, START, END)
    after = std_row_count(security_ids, START, END)
    print("6) 第二次入库同样范围")
    print(f"   std 这几只证券的范围内行数 {before} → {after}（这次新浪写入 {again['rows_written']} 行）")
    show("   行数不增加（同一 security_id + trading_date 以新的一次为准）", after, before)


if __name__ == "__main__":
    main()
