"""INV-008 历史名称与风险警示状态验收例子：逐条打印「实际 / 期望」。

跑法：
  .venv\\Scripts\\python.exe -X utf8 -B examples_name_history.py

网络（串行、间隔 ≥1 秒）：例 1 重建 std 时取深交所简称变更 xlsx 1 次、上交所股票列表 2 次，
例 3 再取一轮（同一套官方接口）；例 2 的新浪"曾用名"只抽样 3 只作二手对照（卡规定 ≤50 只、
今天 18:00 前）。例 4 跑 examples_securities.py 回归（要刷新证券主数据，约 1 分钟）。

期望值都是 2026-11-17 这次快照的实测值；主数据新增证券后，"查不到历史"的只数会同步增加。
"""
from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import akshare as ak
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
# 三只曾经戴帽又摘帽的深市股票：代码、戴帽期间取一天、摘帽后取一天（日期都来自官方变更记录）
CASES = [
    ("SZSE", "000059", date(2015, 6, 1), "华锦股份", "*ST", date(2016, 5, 3), "NORMAL"),
    ("SZSE", "000070", date(2024, 8, 1), "特发信息", "ST", date(2025, 8, 1), "NORMAL"),
    ("SZSE", "000422", date(2018, 8, 1), "湖北宜化", "*ST", date(2022, 1, 4), "NORMAL"),
]


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")


def example_1(summary: dict) -> None:
    print(f"1) 覆盖（刷新时间 {summary['fetched_at']}，std {STD_NAME_HISTORY_PATH.name} "
          f"{summary['std_rows']} 段）")
    show("   深交所简称变更原文行数", summary["szse_change_rows"], 7505)
    show("   深交所简称变更涉及证券只数", summary["szse_change_codes"], 3130)
    show("   有名称历史的证券只数", summary["securities_with_history"], 3081)
    show("   名称 / 风险状态区间条数", summary["std_rows"], 10429)
    show("   各交易所条区间数", summary["by_exchange"], {"SSE": 0, "SZSE": 10429, "BSE": 0})
    show("   风险警示区间条数", summary["risk_warning_intervals"], 1447)
    show("   其中 ST / *ST", summary["risk_warning_by_status"], {"*ST": 854, "ST": 593})
    show("   查不到历史的证券只数", summary["missing_history"], 4574)
    show("   查不到历史按交易所", summary["missing_history_by_exchange"],
         {"SSE": 3433, "SZSE": 786, "BSE": 355})
    show("   官方表里有、主数据里没有的代码数（B 股与早年退市）",
         len(summary["unresolved_codes"]), 49)
    show("   上市日不明、摆不下最早一段的证券数", summary["no_list_date"], 0)
    show("   剥掉 S 股标记才判成 ST/*ST 的段数", summary["s_prefixed_risk_segments"], 81)
    print("   上交所没有简称变更公开表，历史区间 0 段，只取现行名单核对；"
          f"现行风险警示（官方）上交所 {summary['sse_current_risk_warning']} 只、"
          f"深交所 {summary['szse_current_risk_warning']} 只")
    print()


def example_2() -> None:
    print("2) 三只戴过帽又摘过帽的深市股票，逐段打印；新浪「曾用名」作二手对照")
    frame = load_name_history()
    for exchange, code, cap_day, latest_name, cap_status, after_day, after_status in CASES:
        sid = resolve(exchange, code, REF)
        rows = frame[frame["security_id"] == sid].sort_values("valid_from")
        print(f"   {code}（{sid}，{len(rows)} 段）")
        for _, row in rows.iterrows():
            end = "至今" if pd.isna(row["valid_to"]) else str(row["valid_to"].date())
            print(f"     {row['name']:<8} {row['risk_status']:<7} "
                  f"{row['valid_from'].date()} → {end}")
        show(f"   {code} 戴帽期 {cap_day} 的风险状态",
             risk_status_on(sid, cap_day), cap_status)
        show(f"   {code} 摘帽后 {after_day} 的风险状态",
             risk_status_on(sid, after_day), after_status)
        show(f"   {code} 现在的简称", name_on(sid, REF), latest_name)
        show(f"   {code} 历史覆盖最早日期", observed_from(sid), rows.iloc[0]["valid_from"].date())
        sina = [name for name in ak.stock_info_change_name(symbol=code)["name"] if
                name.replace(" ", "").startswith(("*ST", "ST", "SST", "S*ST"))]
        ours = [name for name in rows["name"] if name.replace(" ", "").startswith(
            ("*ST", "ST", "SST", "S*ST"))]
        show(f"   {code} 新浪曾用名里的戴帽名称（二手对照，去重）", sorted(set(sina)),
             sorted(set(ours)))
        print()

    no_history = resolve("SSE", "600036", REF)
    show("   SSE.600036 查不到历史（上交所无简称变更表）→ 返回 None",
         (name_on(no_history, REF), risk_status_on(no_history, REF)), (None, None))
    show("   查不到历史时 observed_from", observed_from(no_history), None)
    print()


def example_3() -> None:
    print("3) 现在的风险警示名单（两所官方）vs 主数据当前版本")
    official = current_risk_warning()
    std = pd.read_parquet(STD_SECURITIES_PATH)
    current = std[std["valid_to"].isna()]
    master = {}
    for exchange, code, name in zip(current["exchange"], current["code"], current["name"]):
        text = str(name).replace(" ", "")
        if text.startswith(("*ST", "ST")):
            master.setdefault(exchange, set()).add(code)
    for exchange in ("SSE", "SZSE"):
        official_codes = set(official[exchange])
        master_codes = master.get(exchange, set())
        show(f"   {exchange} 一致只数", len(official_codes & master_codes),
             80 if exchange == "SSE" else 181)
        only_official = sorted(official_codes - master_codes)
        only_master = sorted(master_codes - official_codes)
        print(f"   官方有、主数据没有 {len(only_official)} 只：{only_official}")
        print(f"   主数据有、官方没有 {len(only_master)} 只：{only_master[:12]}"
              f"{' …' if len(only_master) > 12 else ''}")
        if exchange == "SZSE":
            show("   官方独有的都是 B 股（200 开头，本就未入库）",
                 all(code.startswith("200") for code in only_official), True)
        if exchange == "SSE":
            delisted = current[current["code"].isin(only_master)]
            show("   主数据独有的都已退市（delist_date 非空）",
                 bool((delisted["delist_date"].notna()).all()), True)
    print()


def example_4() -> None:
    print("4) 回归 examples_securities.py（本卡没动 securities.py，确认没被影响）")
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


if __name__ == "__main__":
    main()
