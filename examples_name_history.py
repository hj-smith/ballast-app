"""INV-018 沪市 ST 历史与名称历史补全：逐条打印「实际 / 期望」。

跑法：
  .venv\\Scripts\\python.exe -X utf8 -B examples_name_history.py

网络（串行、间隔 ≥1 秒）：深交所简称变更 xlsx 1 次、上交所股票列表 2 次；巨潮公告索引与
公告 PDF 走 std 缓存（`数据/std/name_history/`），当天跑过就不再翻页、不再下 PDF。
例子 5 跑 examples_securities.py 回归（要刷新证券主数据，约 1 分钟）。

期望值都是 2026-11-17 这次快照的实测值；证券主数据新增证券后，各只数会同步变化。
"""
from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from invest.modules.data import (
    STD_NAME_HISTORY_PATH,
    STD_SECURITIES_PATH,
    current_risk_warning,
    load_name_history,
    name_on,
    observed_from,
    refresh_name_history,
    resolve,
    risk_status_on,
)

REF = date(2026, 11, 16)
HERE = Path(__file__).resolve().parent
# 三只 2021-11-17 以后戴过帽又摘过帽的沪市股票：代码 / 戴帽取一天 / 摘帽取一天。
# 日期与公告号都来自巨潮官方公告正文里写明的"实施/撤销起始日"，逐段打印时一并印出。
CASES = [
    ("600117", date(2023, 12, 1), "*ST", date(2025, 1, 2), "NORMAL"),
    ("600360", date(2025, 8, 1), "*ST", date(2026, 6, 1), "NORMAL"),
    ("600543", date(2023, 8, 1), "*ST", date(2025, 1, 2), "NORMAL"),
]


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")


def example_1(summary: dict) -> None:
    print(f"1) 沪市覆盖（刷新时间 {summary['fetched_at']}，std {STD_NAME_HISTORY_PATH.name} "
          f"{summary['std_rows']} 段）")
    frame = load_name_history()
    std = pd.read_parquet(STD_SECURITIES_PATH).drop_duplicates("security_id")
    named = frame.merge(std[["security_id", "exchange"]], on="security_id")
    sse = named[named["exchange"] == "SSE"]
    show("   沪市有名称历史的证券只数", int(sse["security_id"].nunique()), 3433)
    show("   沪市区间条数", len(sse), 4509)
    show("   沪市戴帽区间条数", int((sse["risk_status"] != "NORMAL").sum()), 595)
    show("   三市区间条数", summary["by_exchange"],
         {"SSE": 4509, "SZSE": 11215, "BSE": 359})
    show("   三市戴帽区间条数（ST / *ST）", summary["risk_warning_by_status"],
         {"*ST": 1199, "ST": 846})
    show("   退市整理期区间条数（名称带“退”，记 NORMAL）",
         summary["delisting_period_intervals"], 171)
    show("   查不到历史的证券只数（三市合计）", summary["missing_history"], 0)
    show("   覆盖只数（按每年 12-31 能查到名称的证券数）",
         {year: summary["coverage_by_year"][year] for year in ("1995", "2003", "2010",
                                                              "2015", "2020", "2026")},
         {"1995": 190, "2003": 1278, "2010": 2122, "2015": 2994, "2020": 4620, "2026": 7656})
    print("   没覆盖到的范围：")
    print(f"     · 巨潮上交所公告存档从 {summary['cninfo_archive_start']} 才有内容"
          f"（1998—2002 检索结果 0 条），2003 年以前沪市戴帽情况没有任何官方记录；")
    print(f"       有 {summary['pre_archive_first_segment']} 只沪市证券的首段是从上市日往后回填到"
          f" 2003 之前的，这段的名称取自其后第一条公告写明的“前简称”。")
    show("   公告正文没写生效日、按公告日下一交易日推的公告条数",
         summary["date_fallback"], 408)
    show("   公告条数（检索命中 / 决定生效 / 本次新下载）",
         (summary["announcements_searched"], summary["announcements_decisive"],
          summary["announcements_downloaded"]), (4775, 1585, 0))
    show("   有官方公告事件的证券只数（沪市 + 北交所）",
         summary["sse_bse_securities_with_events"], 607)
    show("   官方表里有、主数据里没有的代码数（B 股与已退市）",
         len(summary["unresolved_codes"]), 11)
    print()


def example_2() -> None:
    print("2) 三只 2021-11-17 以后戴过帽又摘过帽的沪市股票，逐段打印（含公告号）")
    frame = load_name_history()
    for code, capped_day, capped_status, lifted_day, lifted_status in CASES:
        sid = resolve("SSE", code, REF)
        rows = frame[frame["security_id"] == sid].sort_values("valid_from")
        print(f"   {code}（{sid}，{len(rows)} 段）")
        for _, row in rows.iterrows():
            end = "至今" if pd.isna(row["valid_to"]) else str(row["valid_to"].date())
            print(f"     {row['name']:<8} {row['risk_status']:<7} "
                  f"{row['valid_from'].date()} → {end}   {row['source']}")
        show(f"   {code} 戴帽期 {capped_day} 的风险状态",
             risk_status_on(sid, capped_day), capped_status)
        show(f"   {code} 摘帽后 {lifted_day} 的风险状态",
             risk_status_on(sid, lifted_day), lifted_status)
        show(f"   {code} 历史覆盖最早日期", observed_from(sid),
             rows.iloc[0]["valid_from"].date())
        print()
    print("   三只的公告号（巨潮 announcementId，正文写明实施/撤销起始日）：")
    print("     600117 西宁特钢：1216699620 戴帽 2023-05-05、1218831844 重整摘帽 2023-05-05、"
          "1217119088 叠加戴帽 2023-06-26、1219999233 摘星留帽 2024-05-09、"
          "1220653378 摘帽 2024-07-18")
    print("     600360 华微电子：1219927628 ST 2024-05-06、1222429169 叠加 2025-01-27、"
          "1223425800 *ST 2025-05-06、1225312619 摘帽 2026-05-20")
    print("     600543 莫高股份：1216663507 戴帽 2023-05-04、1220534949 摘帽 2024-07-08、"
          "1225170075 再戴帽 2026-04-27")
    print()


def example_3() -> None:
    print("3) 现行风险警示名单 80 只：risk_status_on(今天) 全部是 *ST 或 ST")
    today = REF
    official = current_risk_warning()
    status = {}
    for code in official["SSE"]:
        status[code] = risk_status_on(resolve("SSE", code, today), today)
    counts = pd.Series(status).value_counts().to_dict()
    show("   沪市现行风险警示只数（上交所 STATE_CODE_STOCK=8）", len(status), 80)
    show("   今天 risk_status_on 的取值分布", counts, {"ST": 42, "*ST": 38})
    show("   全部是 *ST / ST", all(value in ("ST", "*ST") for value in status.values()),
         True)
    print(f"   深市现行风险警示只数（简称变更每只最后一条以 ST/*ST 开头）："
          f"{len(official['SZSE'])}")
    print()


def example_4() -> None:
    print("4) 深市“从没改过名”的补段后，深市有历史的只数 = 3081 + 补上的只数")
    frame = load_name_history()
    std = pd.read_parquet(STD_SECURITIES_PATH).drop_duplicates("security_id")
    named = frame.merge(std[["security_id", "exchange"]], on="security_id")
    szse = named[named["exchange"] == "SZSE"]
    filled = szse[szse["source"] == "SZSE_NO_CHANGE_RECORD"]
    show("   深市补上的“从没改过名”只数", int(filled["security_id"].nunique()), 786)
    show("   深市有名称历史的只数", int(szse["security_id"].nunique()), 3081 + 786)
    show("   深市区间条数", len(szse), 11215)
    show("   补出来的段全部是 NORMAL",
         sorted(filled["risk_status"].unique().tolist()), ["NORMAL"])
    show("   补出来的段全部来自上市日（上市日 < 1994-01-03 的只数单独列）",
         int((filled["valid_from"] < pd.Timestamp(1994, 1, 3)).sum()), 2)
    print()


def example_5() -> None:
    print("5) 回归 examples_securities.py（本卡没动 securities.py，确认没被影响）")
    result = subprocess.run([sys.executable, "-X", "utf8", "-B",
                             str(HERE / "examples_securities.py")],
                            capture_output=True, text=True, encoding="utf-8")
    bad = result.stdout.count("[不符]")
    tail = [line for line in result.stdout.strip().splitlines() if line.strip()][-1:]
    show("   退出码", result.returncode, 0)
    show("   输出里标记不符的处数", bad, 0)
    print(f"   末行原文：{tail[0] if tail else '（没有输出）'}")
    if result.returncode != 0 or bad:
        print(result.stdout[-2000:])
        print(result.stderr[-2000:])


def main() -> None:
    summary = refresh_name_history()
    example_1(summary)
    example_2()
    example_3()
    example_4()
    example_5()


if __name__ == "__main__":
    main()
