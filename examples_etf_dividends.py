"""INV-021 ETF 分红验收：行情与行动读本地 std，账户与批次编造并写示例库。

默认只核对，不联网；回补入口是 corporate_actions.ingest_etf_actions。
原始新浪 JSON 为每十份金额，ETF 选场内日期；东财两年全市场表为元/份。
"""
from __future__ import annotations

import ast
import json
import sqlite3
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

from invest.modules.data import load_daily, resolve, universe
from invest.modules.data.corporate_actions import (
    ETF_IMPLEMENTED_STATUS, load_corporate_actions, reconcile_etf_comparison,
)
from invest.modules.ledger import (
    Account, AccountState, Lot, apply_corporate_actions, init_applied_table, init_schema,
    merge_actions, save_state,
)
from invest.modules.portfolio import dividend_view
from invest.platform.runtime.paths import ACCOUNTS_DB, RAW_ROOT, SYSTEM_ROOT

DAY = date(2026, 11, 16)
UNIVERSE_DAY = date(2026, 11, 17)
START = date(2015, 1, 1)
D = Decimal
ACCOUNT = "INV-021-虚构-红利ETF1000份"


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def sina_original(row):
    data = json.loads(Path(row.raw_ref).read_text(encoding="utf-8"))["result"]["data"]["fh"]
    return next(item for item in data
                if item["cqcxr_cn"] == row.ex_date.date().isoformat())


def main():
    print("全部账户、批次为编造数据，写入示例库；行情、公司行动、raw 为真实来源数据。")
    etfs = universe(UNIVERSE_DAY, ("ETF",))
    check("在市 ETF 范围", len(etfs), 1721)
    std_etfs = load_corporate_actions(start=START)
    std_etfs = std_etfs[std_etfs.security_id.isin(etfs.security_id)].copy()
    check("ETF std 仅保留新浪场内主源", sorted(std_etfs.source.unique()), ["sina"])
    comparison = pd.read_parquet(SYSTEM_ROOT / "scratch" / "INV-021" / "东财ETF对照.parquet")
    frame = pd.concat([std_etfs, comparison], ignore_index=True)
    sina = std_etfs[std_etfs.source == "sina"]
    implemented = std_etfs[std_etfs.plan_status == ETF_IMPLEMENTED_STATUS]
    check("ETF 行动类型", sorted(implemented.action_type.unique()), ["CASH_DIVIDEND"])
    check("公告日 / available_at 缺失量",
          (int(implemented.announce_date.isna().sum()), int(implemented.available_at.isna().sum())),
          (len(implemented), len(implemented)))
    check("业务键无重复", int(frame.duplicated(
        ["security_id", "action_type", "ex_date", "source"]).sum()), 0)
    print(f"覆盖：新浪有分红 ETF {sina.security_id.nunique()} 只，分红 {len(sina)} 条；"
          f"std 合并后 {len(merge_actions(std_etfs.to_dict('records')))} 个行动；"
          f"东财 {len(comparison)} 行仅在 raw 与 scratch 对照中。")
    print("新浪按除息年分布：", sina.groupby(sina.ex_date.dt.year).size().to_dict())
    print("各来源行数：", frame.source.value_counts().to_dict())
    print("公告日缺失不倒推；这些记录不进入‘已公布未除权’展示。")

    ids = {code: resolve("SSE", code, DAY) for code in ("510880", "515080", "515180")}
    print("\n三只红利 ETF 最近一次分红与新浪 raw 逐项核对：")
    for code, security_id in ids.items():
        row = sina[(sina.security_id == security_id)
                   & (sina.ex_date <= pd.Timestamp(DAY))].sort_values("ex_date").iloc[-1]
        original = sina_original(row)
        actual = (D(str(round(row.cash_per_share, 10))), row.record_date.date().isoformat(),
                  row.ex_date.date().isoformat(), row.pay_date.date().isoformat())
        expected = (D(original["sqhlmsf"]) / 10, original["qydjr"],
                    original["cqcxr_cn"], original["hlffr_cn"])
        check(f"{code} 每份金额 / 登记日 / 场内除息日 / 场内派息日", actual, expected)
        check(f"{code} 合并后识别为实施", merge_actions([row.to_dict()])[0]["implemented"], True)

    print("\n510880 两源单位与三个日期核对：")
    expected = (D("0.143"), "2026-01-20", "2026-01-21", "2026-01-26")
    for source in ("sina", "eastmoney"):
        row = frame[(frame.security_id == ids["510880"]) & (frame.source == source)
                    & (frame.ex_date == pd.Timestamp("2026-01-21"))].iloc[0]
        check(f"510880 {source}", (D(str(round(row.cash_per_share, 10))),
              row.record_date.date().isoformat(), row.ex_date.date().isoformat(),
              row.pay_date.date().isoformat()), expected)
    check("新浪原文 1.43 元/十份换算", D("1.43") / 10, D("0.143"))

    print("\n东财 2025、2026 年请求页码齐全，源内容异常单独列出：")
    pages = {}
    for meta_path in (RAW_ROOT / "eastmoney" / "fund_fh_em").rglob("*.bin.meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        params = meta["params"]
        year = int(params["year"])
        if year not in (2025, 2026) or params["sort"] != "desc":
            continue
        text = meta_path.with_suffix("").with_suffix("").read_text(encoding="utf-8-sig")
        total = ast.literal_eval(text[text.find("=") + 1:text.find(";")])[0]
        pages.setdefault(year, {"total": total, "pages": set(), "anomalies": set()})["pages"].add(
            int(params["page"]))
        if total != pages[year]["total"]:
            pages[year]["anomalies"].add(int(params["page"]))
    for year in (2025, 2026):
        check(f"{year} 请求页码无遗漏", sorted(pages[year]["pages"]),
              list(range(1, pages[year]["total"] + 1)))
        check(f"{year} 源内容异常页", sorted(pages[year]["anomalies"]),
              [] if year == 2025 else [9])
        left = sina[sina.ex_date.dt.year == year]
        right = frame[(frame.source == "eastmoney") & (frame.ex_date.dt.year == year)]
        left_keys = set(zip(left.security_id, left.ex_date))
        right_keys = set(zip(right.security_id, right.ex_date))
        covered = len(left_keys & right_keys)
        status = "完整" if not pages[year]["anomalies"] else "部分（第 9 页源异常）"
        print(f"东财 {year} 对照状态：{status}；实际覆盖新浪行动 "
              f"{covered}/{len(left_keys)} = {covered / len(left_keys):.2%}")

    recon, unmatched = reconcile_etf_comparison(
        sina[(sina.ex_date >= pd.Timestamp("2025-01-01"))
             & (sina.ex_date <= pd.Timestamp(UNIVERSE_DAY))],
        comparison[comparison.ex_date <= pd.Timestamp(UNIVERSE_DAY)])
    print("东财未匹配主源行动日（只留 raw / scratch，不进 std）：")
    print(unmatched[["security_id", "cash_per_share", "record_date", "ex_date", "pay_date"]]
          .to_string(index=False))
    comparable = recon[recon["agree"].notna()]
    bad = comparable[comparable["agree"] == False]
    print(f"两源逐字段可比 {len(comparable)} 项，对上 {len(comparable) - len(bad)} 项，"
          f"差异 {len(bad)} 项；缺值项 {int(recon['agree'].isna().sum())} 项。")
    if not bad.empty:
        print(bad.to_string(index=False))

    print("\n编造账户持有 510880 共 1000 份，验证股息视图及派息到账：")
    security_id = ids["510880"]
    begin = DAY - timedelta(days=365)
    bars = load_daily(security_id, begin, DAY)
    price = D(str(bars.iloc[-1]["close"]))
    raw_rows = json.loads(Path(sina[sina.security_id == security_id].iloc[-1].raw_ref)
                         .read_text(encoding="utf-8"))["result"]["data"]["fh"]
    ttm = sum((D(item["sqhlmsf"]) / 10 for item in raw_rows
               if begin < date.fromisoformat(item["cqcxr_cn"]) <= DAY), D("0"))
    check("原文手算近 12 个月每份分红", ttm, D("0.143"))
    state = AccountState(Account(ACCOUNT, "REAL", opening_cash=D("10000"), opening_as_of=begin))
    state.lots.append(Lot(f"BUY:{ACCOUNT}:0", security_id, "BUY", begin, begin,
                          1000, price * 1000, "CONFIRMED"))
    conn = sqlite3.connect(ACCOUNTS_DB)
    init_schema(conn)
    init_applied_table(conn)
    conn.execute("DELETE FROM ledger_action_applied WHERE account_id = ?", (ACCOUNT,))
    conn.commit()
    save_state(conn, state)
    conn.close()
    records = apply_corporate_actions(state, std_etfs.to_dict("records"), DAY)
    conn = sqlite3.connect(ACCOUNTS_DB)
    save_state(conn, state)
    conn.close()
    row = dividend_view(ACCOUNT, DAY)["holdings"][0]
    check("持有份数", row["qty"], 1000)
    check("TTM 每份分红 / 年度估算", (row["ttm_cash_per_share"], row["annual_dividend"]),
          (ttm, ttm * 1000))
    check(f"股息率手算 {ttm} / {price}", row["dividend_yield"],
          (ttm / price).quantize(D("0.00001"), rounding=ROUND_HALF_UP))
    check("已到账金额", row["received_cash"], D("143"))
    check("派息日取新浪场内字段", [(r["pay_date"], r["pay_date_rule"]) for r in records
                                  if r["status"] == "APPLIED"], [(date(2026, 1, 26), "SINA")])
    check("无旧的 ETF 未接入提示 / 无缺记录原因", row["ttm_reason"], None)
    print("\n511880 场内 / 场外除息日不同，也只派一次：")
    money_id = resolve("SSE", "511880", DAY)
    events = merge_actions(std_etfs[std_etfs.security_id == money_id].to_dict("records"))
    recent = [item for item in events if begin < item["ex_date"] <= DAY]
    check("511880 近12个月只有一次场内行动",
          [(item["ex_date"], item["cash_per_share"]) for item in recent],
          [(date(2025, 12, 31), D("1.1553"))])
    money_account = "INV-021-虚构-银华日利单次派息"
    money = AccountState(Account(money_account, "REAL", opening_cash=D("10000"),
                                 opening_as_of=date(2025, 12, 29)))
    money.lots.append(Lot(f"BUY:{money_account}:0", money_id, "BUY", date(2025, 12, 29),
                          date(2025, 12, 30), 1000, D("100000"), "CONFIRMED"))
    conn = sqlite3.connect(ACCOUNTS_DB)
    conn.execute("DELETE FROM ledger_action_applied WHERE account_id = ?", (money_account,))
    conn.commit()
    conn.close()
    paid = apply_corporate_actions(money, std_etfs.to_dict("records"), date(2026, 1, 7))
    check("511880 1000份只派1155.30元",
          [item["amount"] for item in paid if item["status"] == "APPLIED"], [D("1155.30")])
    check("511880 到账后现金", money.cash, D("11155.30"))
    print("\n验收通过：覆盖、三只 raw 核对、两源单位、页码与源异常、股息手算及单次到账全部对上。")


if __name__ == "__main__":
    main()
