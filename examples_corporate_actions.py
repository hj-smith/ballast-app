"""INV-015 公司行动数据验收例子：逐条打印「实际 / 期望」。

跑法：
  .venv\\Scripts\\python.exe -X utf8 -B examples_corporate_actions.py
  .venv\\Scripts\\python.exe -X utf8 -B examples_corporate_actions.py --em   # 加东财对照（北京时间 07:00 后跑）
  .venv\\Scripts\\python.exe -X utf8 -B examples_corporate_actions.py --all  # 全市场回补（18:00 后跑）

说明：默认只走新浪（主源）与巨潮（第三源），两个源随时可跑；东财（对照源）今天上午被临时
限流，07:00 前不调，所以放在 --em 里，且东财每次间隔 ≥6 秒。
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from datetime import date, timedelta

import pandas as pd

from invest.modules.data import (
    ingest_corporate_actions,
    ingest_em_actions,
    load_corporate_actions,
    reconcile_adj_factor,
    reconcile_sources,
    reference_price,
    resolve,
    universe,
)

REF = date(2026, 11, 16)
START = date(REF.year - 5, REF.month, REF.day)  # 近 5 年
BASKET = [
    ("SSE", "600036"), ("SSE", "600941"), ("SSE", "600019"),
    ("SZSE", "002643"), ("SZSE", "300054"), ("SSE", "513650"),
]
SAMPLE_BY_BOARD = {"沪主板": 10, "深主板": 10, "创业板": 10, "科创板": 10, "北交所": 5, "ETF": 5}


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")


def show_fields(frame: pd.DataFrame) -> None:
    """把若干行按字段竖着排，便于看"全部字段"。"""
    for column in frame.columns:
        values = [str(value) for value in frame[column]]
        print(f"   {column:16s} {' | '.join(values)}")


def latest_action_date(actions: pd.DataFrame, only_implemented: bool = False) -> date:
    rows = actions[actions["plan_status"] == "实施"] if only_implemented else actions
    days = rows["ex_date"].fillna(rows["announce_date"]).dropna()
    return max(day.date() for day in days)


def sample_securities() -> list[tuple[str, str]]:
    """按板块各取几只（号段固定，结果可复跑）：沪主板、深主板、创业板、科创板、北交所、ETF。"""
    frame = universe(REF, ("STOCK", "ETF"))
    groups = {
        "沪主板": frame[(frame["exchange"] == "SSE") & (frame["board"] == "MAIN")],
        "深主板": frame[(frame["exchange"] == "SZSE") & (frame["board"] == "MAIN")],
        "创业板": frame[frame["board"] == "CHINEXT"],
        "科创板": frame[frame["board"] == "STAR"],
        "北交所": frame[frame["board"] == "BSE"],
        "ETF": frame[frame["board"] == "ETF"],
    }
    picks = []
    for board, count in SAMPLE_BY_BOARD.items():
        part = groups[board].sort_values("security_id").head(count)
        picks += [(board, security_id) for security_id in part["security_id"]]
    return picks


def main() -> None:
    print("1) 设计说明 §3.4 的四类标样（前收 10 元）")
    cases = [
        ("纯送 1 股", dict(bonus_ratio=1.0), 5.0),
        ("纯派 0.5 元", dict(cash_per_share=0.5), 9.5),
        ("按 5 元配 0.2 股", dict(rights_ratio=0.2, rights_price=5.0), 9.166666667),
        ("送 0.5、派 0.5、按 5 元配 0.2 股",
         dict(cash_per_share=0.5, bonus_ratio=0.5, rights_ratio=0.2, rights_price=5.0),
         6.176470588),
    ]
    for name, kwargs, expected in cases:
        reference, _ = reference_price(10.0, **kwargs)
        show(f"   {name} 的除权参考价", round(reference, 9), expected)
    print()

    ids = {code: resolve(exchange, code, REF) for exchange, code in BASKET}
    security_ids = list(ids.values())
    result = ingest_corporate_actions(security_ids, ("sina", "cninfo"))
    print(f"2) 测试篮子入库（fetched_at {result['fetched_at']}，{result['securities']} 只）")
    for source, stats in result["sources"].items():
        print(f"   {source:7s} 成功 {stats['ok']} / 失败 {stats['failed']} / 写入 {stats['rows']} 行"
              f" / 非股票跳过 {len(stats['skipped'])}  {stats['errors']}")
    print(f"   本次写 std {result['rows_written']} 行；std 累计 {result['std_rows']} 行")
    print(f"   近 5 年（{START}～{REF}）各只的行动表：")
    for exchange, code in BASKET:
        actions = load_corporate_actions(ids[code], START, REF)
        counts = actions["source"].value_counts().to_dict()
        print(f"   {code} 共 {len(actions)} 条  {counts}")
        if actions.empty:
            print("     （无股票分红口径的记录：ETF 的分红走基金口径，不在新浪分红/巨潮历史分红表里）")
            continue
        latest = actions[
            actions["ex_date"].fillna(actions["announce_date"]) == pd.Timestamp(
                latest_action_date(actions))
        ]
        print("     最近一次行动的全部字段：")
        show_fields(latest)
    show("   篮子六只的条数（唯一一只没有的是 ETF 513650）",
         [code for exchange, code in BASKET
          if len(load_corporate_actions(ids[code], START, REF)) == 0], ["513650"])
    print()

    print("3) 招商银行最近一次派息")
    cmb = load_corporate_actions(ids["600036"], START, REF)
    latest_day = latest_action_date(cmb, only_implemented=True)
    rows = cmb[cmb["ex_date"] == pd.Timestamp(latest_day)]
    rows = rows[rows["action_type"] == "CASH_DIVIDEND"].sort_values("source")
    show_fields(rows)
    sina_row = rows[rows["source"] == "sina"].iloc[0]
    cninfo_row = rows[rows["source"] == "cninfo"].iloc[0]
    show("   每股派息（元/股，新浪 10 派 10.03 ÷ 10）", round(sina_row["cash_per_share"], 6), 1.003)
    show("   股权登记日", sina_row["record_date"].date(), date(2026, 7, 9))
    show("   除息日", sina_row["ex_date"].date(), date(2026, 7, 10))
    show("   派息日（新浪没有，取巨潮）", cninfo_row["pay_date"].date(), date(2026, 7, 10))
    show("   原文方案文字（巨潮）", cninfo_row["plan_text"], "10派10.03元(含税)")
    show("   方案文字里的每 10 股金额与每股派息一致",
         f"10派{round(sina_row['cash_per_share'] * 10, 6):g}元" in cninfo_row["plan_text"], True)
    show("   进度是“实施”（只有实施的才进账本）", sina_row["plan_status"], "实施")
    print()

    stock_ids = [ids[code] for exchange, code in BASKET if code != "513650"]
    print("4) 源的字段覆盖（std 全表，按来源数有值的行）")
    whole = load_corporate_actions()
    fields = ["cash_per_share", "ratio_per_share", "rights_price",
              "pay_date", "listing_date", "plan_text"]
    print(f"   {'来源':10s} {'行数':>5s} " + " ".join(f"{field:>14s}" for field in fields))
    for source, part in whole.groupby("source"):
        counts = " ".join(f"{int(part[field].notna().sum()):14d}" for field in fields)
        print(f"   {source:10s} {len(part):5d} {counts}")
    print(f"   配股行 {int((whole['action_type'] == 'RIGHTS').sum())} 条，"
          f"来自 {sorted(set(whole[whole['action_type'] == 'RIGHTS']['source']))}"
          "（新浪配股表是全表里唯一一个配股价来源）")
    print("   注：表里巨潮只有篮子那 5 只股票；新浪是全部取过的证券（篮子 + 50 只样本）")
    print()
    print("   多源对账（新浪 vs 巨潮，篮子里的 5 只股票）：")
    recon = reconcile_sources(stock_ids, START, REF)
    agree = recon["agree"] == True  # noqa: E712 —— None 是"只有一方有值"，不算对不上
    disagree = recon["agree"] == False  # noqa: E712
    print(f"   逐项比对 {len(recon)} 条：对上 {int(agree.sum())}，"
          f"对不上 {int(disagree.sum())}，只有一方有值 {int(recon['agree'].isna().sum())}")
    if len(recon):
        print("   各字段的覆盖（有值的行动条数）与不一致条数：")
        for field, part in recon.groupby("field", sort=False):
            have = {source: int(part[source].notna().sum()) for source in ("sina", "cninfo")}
            print(f"   {field:16s} 新浪有 {have['sina']:3d} / 巨潮有 {have['cninfo']:3d}"
                  f"  不一致 {int((part['agree'] == False).sum())}")  # noqa: E712
    bad = recon[disagree]
    print("   对不上的逐条列出：")
    print(bad.to_string(index=False) if len(bad) else "   （没有）")
    print()

    print("5) 复权因子对账（算出来的 price_k vs 新浪后复权因子在除权日前后的比值，判据万分之五）")
    factor = reconcile_adj_factor(stock_ids, START, REF)
    comparable = factor[factor["agree"].notna()]
    ok = int((factor["agree"] == True).sum())  # noqa: E712
    print(f"   篮子里的除权日 {len(factor)} 个：可比 {len(comparable)} 个，对上 {ok} 个，"
          f"对不上 {int((factor['agree'] == False).sum())}，不可比 {int(factor['agree'].isna().sum())}")  # noqa: E712
    if len(comparable):
        print(f"   对上率 {100.0 * ok / len(comparable):.2f}%（{ok}/{len(comparable)}）")
    cmb_row = factor[(factor["security_id"] == ids["600036"])
                     & (factor["ex_date"] == date(2026, 7, 10))].iloc[0]
    show("   手算：招商银行 2026-07-10 的 price_k = 37.55 / (37.55 − 1.003)",
         round(cmb_row["price_k"], 6), 1.027444)
    show("   同一个除权日的新浪后复权因子比值 6.742288 / 6.562194",
         round(cmb_row["factor_k"], 6), 1.027444)
    for note, count in Counter(factor["note"]).most_common():
        if note:
            print(f"   不可比原因 {count} 条：{note}")
    bad_factor = factor[factor["agree"] == False]  # noqa: E712
    print("   对不上的逐条列出（证券、日期、两边数值）：")
    print(bad_factor[["security_id", "ex_date", "price_k", "factor_k", "diff"]].to_string(
        index=False) if len(bad_factor) else "   （没有）")
    print()

    print("6) 全市场回补前的 50 只样本（新浪，串行）")
    picks = sample_securities()
    show("   样本只数（沪主板 10、深主板 10、创业板 10、科创板 10、北交所 5、ETF 5）",
         len(picks), 50)
    started = time.perf_counter()
    sample_result = ingest_corporate_actions([security_id for board, security_id in picks],
                                             ("sina",))
    elapsed = time.perf_counter() - started
    stats = sample_result["sources"]["sina"]
    boards = Counter(board for board, security_id in picks)
    print(f"   板块分布 {dict(boards)}；成功 {stats['ok']} / 失败 {stats['failed']}  "
          f"{stats['errors']}")
    print(f"   总耗时 {elapsed:.1f} 秒（{elapsed / len(picks):.1f} 秒/只，每只 2 次新浪请求）；"
          f"写入 std {sample_result['rows_written']} 行")
    whole = universe(REF, ("STOCK", "ETF"))
    print(f"   全市场（股票 + ETF）{len(whole)} 只 → 估计全市场回补 "
          f"{elapsed / len(picks) * len(whole) / 3600:.1f} 小时（估，串行、每次请求间隔 "
          f"1.2 秒；全市场回补等 18:00 之后跑，别和 16:00 起的每日采集抢新浪）")
    print()

    if "--em" in sys.argv:
        print("7) 东财对照源（按报告期全市场一次拉，每次间隔 ≥6 秒）")
        em = ingest_em_actions((date(2025, 12, 31), date(2026, 6, 30)))
        print(f"   写 std {em['rows_written']} 行；主数据里查不到代码 {len(em['unmapped'])} 个"
              f"（前 5 个 {em['unmapped'][:5]}）")
        em_recon = reconcile_sources(stock_ids, START, REF, sources=("sina", "eastmoney"))
        em_bad = em_recon[em_recon["agree"] == False]  # noqa: E712
        em_ok = int((em_recon["agree"] == True).sum())  # noqa: E712
        print(f"   新浪 vs 东财逐项比对 {len(em_recon)} 条：对上 {em_ok}，对不上 {len(em_bad)}，"
              f"只有一方有值 {int(em_recon['agree'].isna().sum())}")
        print(em_bad.to_string(index=False) if len(em_bad) else "   （没有）")
    else:
        print("7) 东财对照源：默认不调（07:00 前限流，且每次间隔 ≥6 秒）；"
              "要跑加参数 --em。")

    if "--all" in sys.argv:
        print("8) 全市场回补（新浪，串行；只在 18:00 之后跑，别和 16:00 起的每日采集抢新浪）")
        whole_ids = list(universe(REF, ("STOCK", "ETF"))["security_id"])
        started = time.perf_counter()
        whole_result = ingest_corporate_actions(whole_ids, ("sina",))
        stats = whole_result["sources"]["sina"]
        print(f"   全市场 {len(whole_ids)} 只：成功 {stats['ok']} / 失败 {stats['failed']}，"
              f"耗时 {(time.perf_counter() - started) / 3600:.2f} 小时，"
              f"写 std {whole_result['rows_written']} 行（std 累计 {whole_result['std_rows']} 行）")
        print(f"   失败原文（前 10 个）{dict(list(stats['errors'].items())[:10])}")


if __name__ == "__main__":
    main()
