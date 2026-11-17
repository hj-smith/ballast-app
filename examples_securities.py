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
    assert actual == expected, name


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
    show("   ETF 1500 以上", etfs > 1500, True)
    print(f"   ETF 补全：新浪名单 {first['sina_etfs']} 只 + 官方列表新增 "
          f"{first['official_etf_added']} 只 = {etfs} 只")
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
    show("5c) 513650 规则类别", etf["rule_class"], "ETF_CROSS_BORDER_ELIGIBLE")
    show("5d) 513650 非20%名单", etf["limit_20pct"], False)
    print()

    print("6) 官方列表补进来的 ETF 抽样（官方简称、上市日、来源）")
    for exchange, code, name, list_date in (
        ("SSE", "510040", "上证180ETF鹏华", date(2025, 1, 6)),
        ("SSE", "511070", "公司债ETF南方", date(2025, 1, 22)),
        ("SZSE", "158000", "港股通金融ETF鹏华", date(2026, 8, 26)),
    ):
        record = get_security(resolve(exchange, code, REF), REF)
        source = next((part.partition("=")[2] for part in record["source"].split("|")
                       if part.startswith("list_date=")), "NONE")
        print(f"   {exchange}.{code} {record['name']}　上市日 {record['list_date']}　来源 {source}")
        show(f"   {code} 名称", record["name"], name)
        show(f"   {code} 上市日", record["list_date"], list_date)
        show(f"   {code} 上市日来源", source,
             "SSE_FUND_LIST" if exchange == "SSE" else "SZSE_FUND_LIST")
    print()

    print("7) ETF 上市日与来源（官方列表优先，其次新浪首根 K 线）")
    for exchange, code, list_date, list_date_source in (
        ("SSE", "513650", date(2023, 4, 4), "SSE_FUND_LIST"),
        ("SSE", "510300", date(2012, 5, 28), "SSE_FUND_LIST"),
        ("SZSE", "159915", date(2011, 12, 9), "SZSE_FUND_LIST"),
    ):
        security_id = resolve(exchange, code, REF)
        record = get_security(security_id, REF)
        source = next((part.partition("=")[2] for part in record["source"].split("|")
                       if part.startswith("list_date=")), "NONE")
        print(f"   {exchange}.{code} {record['name']}　上市日 {record['list_date']}　来源 {source}")
        show(f"   {code} 上市日", record["list_date"], list_date)
        show(f"   {code} 上市日来源", source, list_date_source)
    print()

    now_std = pd.read_parquet(STD_SECURITIES_PATH)
    gone = now_std[(now_std["instrument_type"] == "ETF") & now_std["delist_date"].notna()]
    gone = gone.sort_values("delist_date")
    show("8a) 摘牌 ETF 只数", len(gone), 17)
    print("8b) 摘牌 ETF 的退市日与来源（末根 K 线的下一个交易日 = LAST_BAR）")
    for _, row in gone.iterrows():
        tag = [p for p in row["source"].split("|") if p.startswith("delist=")][0]
        print(f"   {row['exchange']}.{row['code']} {row['name']}　退市日 "
              f"{pd.Timestamp(row['delist_date']).date()}　来源 {tag.partition('=')[2]}")
    show("8c) 全部来源都是 LAST_BAR",
         {p.partition("=")[2] for part in gone["source"] for p in part.split("|")
          if p.startswith("delist=")}, {"LAST_BAR"})
    show("8d) universe(今天, (ETF,)) 里已摘牌 ETF 数",
         len(set(gone["code"]) & set(universe(today, ("ETF",))["code"])), 0)
    print()

    print("9) 官方列表里的非 ETF（只报数，不入库）")
    print(f"   实际 {first['official_non_etf']}")
    show("9a) LOF 只数", first["official_non_etf"].get("LOF"), 284)
    show("9b) REITs（深交所原文“不动产基金”）只数",
         first["official_non_etf"].get("不动产基金"), 32)
    show("9c) 上交所非 ETF 子类只数",
         sum(v for k, v in first["official_non_etf"].items() if k.startswith("SSE")), 0)
    print()

    print(f"10) ETF 上市日覆盖：总数 {etfs}，来源 {first['list_date_sources']}")
    official = (first["list_date_sources"].get("SSE_FUND_LIST", 0)
                + first["list_date_sources"].get("SZSE_FUND_LIST", 0))
    show("   两所官方 + FIRST_BAR + 仍为空 = ETF 总数",
         official + first["list_date_sources"].get("FIRST_BAR", 0)
         + first["list_date_sources"].get("NONE", 0), etfs)
    show("   上市日仍为空的证券数", first["missing_list_date"], [])
    print(f"   本次就地修正的首版 valid_from 行数 {first['corrected_valid_from']}"
          "（首次执行 = ETF 总数；数据已修正后重跑 = 0）")
    print()

    for board in ("STAR", "CHINEXT"):
        sample = std[std["board"] == board].iloc[0]
        got = get_security(sample["security_id"], REF)
        show(f"{sample['code']} 板块", got["board"], board)
    print()

    second = refresh_securities()
    print(f"11) 第二次刷新（{second['fetched_at']}）：新分配 {second['new_security_ids']}，"
          f"版本变化 {second['version_changes']}，总记录 {second['total']}")
    show("   版本变化数", second["version_changes"], 0)
    show("   新分配编号数", second["new_security_ids"], 0)
    show("   改错行数（已修正后不再改）", second["corrected_valid_from"], 0)
    show("   再次写入退市日行数（已写入后不再写）", second["delist_written"], 0)
    show("   再 resolve 同一只", resolve("SSE", "600036", REF), sid)
    print(f"   std 版本行数 {len(std)} → {len(pd.read_parquet(STD_SECURITIES_PATH))}（两次刷新之间没有新版本）")


if __name__ == "__main__":
    main()
