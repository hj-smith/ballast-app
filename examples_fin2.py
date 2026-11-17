"""FIN-2 可复跑验收：证据规则、每日披露清单、按清单抓取、本地回归。

规则例子用合成数据写临时目录；清单例子联网取交易所与东财（已落 std 的沿用），
作业例子写临时目录，不碰真实财报 std。
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd

from invest.modules.data.disclosures import (
    exchange_of, fetch_disclosures, ingest_new_disclosures, load_disclosures,
)
from invest.modules.data.financials import (
    FINANCIALS_ROOT, fetch_sina_financials, financial_asset_classes, ingest_financials,
    load_financials, normalize_financials,
)
from invest.modules.data.securities import universe
from invest.platform.calendar import session_close_utc
from invest.platform.runtime.paths import SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))
WORK = SYSTEM_ROOT / "scratch" / "FIN-2"
RUN = datetime.now(BJ).strftime("%H%M%S")
SAMPLE_SECURITY = "SEC90000001"


def check(label, actual, expected):
    print(f"{label}：实际={actual} / 期望={expected}", flush=True)
    assert actual == expected, label


def synthetic(notice: str | None, observed: datetime) -> pd.DataFrame:
    """一行新浪利润表原件：报告日 2026-09-30，公告日期可缺。"""
    raw = pd.DataFrame([{"报告日": "20260930", "公告日期": notice,
                         "营业总收入": "5000000", "归属于母公司所有者的净利润": "1000000"}])
    return normalize_financials(raw, SAMPLE_SECURITY, "SSE", "GENERIC", "sina", "income",
                                "raw:FIN-2合成", observed)


def stamp(observed: datetime) -> str:
    return observed.astimezone(BJ).strftime("%Y-%m-%d %H:%M")


def rule_examples():
    print("\n一、证据规则（合成，临时目录）", flush=True)
    cases = [
        ("公告日当晚观察", "2026-11-16", datetime(2026, 11, 16, 20, 0, tzinfo=BJ)),
        ("D+1交易日14:59", "2026-11-16", datetime(2026, 11, 17, 14, 59, tzinfo=BJ)),
        ("D+1交易日15:01", "2026-11-16", datetime(2026, 11, 17, 15, 1, tzinfo=BJ)),
        ("周五公告下周一14:00", "2026-11-13", datetime(2026, 11, 16, 14, 0, tzinfo=BJ)),
        ("公告日缺失", None, datetime(2026, 11, 17, 10, 0, tzinfo=BJ)),
    ]
    root = WORK / f"规则临时std_{RUN}"
    for label, notice, observed in cases:
        frame = synthetic(notice, observed)
        row = frame[frame.std_item == "net_income_parent"].iloc[0]
        expected = "CURRENT_TABLE" if label == "D+1交易日15:01" or notice is None else "OBSERVED_AT_PUBLICATION"
        print(f'{label} 公告日={notice} 观察={stamp(observed)}', flush=True)
        check(f"  {label} 证据", row.pit_evidence, expected)
        ingest_financials(frame, root=root)
    deadline = session_close_utc("SSE", date(2026, 11, 17)).astimezone(BJ)
    check("公告日2026-11-16的1交易日收盘期限", deadline.strftime("%Y-%m-%d %H:%M"), "2026-11-17 15:00")
    # 之后值变了照 FIN-1：新版本记 OBSERVED_CHANGE，旧版本保留。
    changed_root = WORK / f"规则改值临时std_{RUN}"
    first = synthetic("2026-11-16", datetime(2026, 11, 17, 9, 0, tzinfo=BJ))
    check("首次入库行数", ingest_financials(first, root=changed_root), len(first))
    changed = synthetic("2026-11-16", datetime(2026, 11, 18, 9, 0, tzinfo=BJ))
    changed["value"] = changed["value"].map(lambda v: None if v is None else v + Decimal("100"))
    # 合成行里只有归母净利有值，其余科目两边都是缺值（不变），所以只多 1 行。
    check("之后改值新增版本", ingest_financials(changed, root=changed_root), 1)
    versions = load_financials(root=changed_root)
    latest = versions.sort_values("version_seen_at").drop_duplicates(["security_id", "report_date", "statement", "std_item", "source"], keep="last")
    check("改值那格最新版本证据", set(latest[latest.std_item == "net_income_parent"].pit_evidence), {"OBSERVED_CHANGE"})
    check("旧版本仍保留", len(versions), len(first) + 1)


def ensure(day: date) -> pd.DataFrame:
    """该日清单已有 std 就沿用，否则联网取；例子打印走哪条路。"""
    events = load_disclosures(day)
    if len(events):
        print(f"{day} 清单沿用已落 std {len(events)} 条", flush=True)
        return events
    result = fetch_disclosures(day)
    print(f'{day} 清单新取 {result["rows"]} 条 {result["sources"]} 对不上身份 {len(result["unmatched"])} 条', flush=True)
    return load_disclosures(day)


def list_examples():
    print("\n二、每日披露清单（交易所为主，东财对照）", flush=True)
    for day in (date(2026, 10, 30), date(2026, 11, 16)):
        events = ensure(day)
        print(f"\n{day} 合计 {len(events)} 条", flush=True)
        counts = events.groupby(["source", "report_type", "notice_kind"]).size()
        for (source, report_type, kind), count in counts.items():
            print(f"  {source} {report_type} {kind} {count} 条", flush=True)
        exchange = events[events.source != "eastmoney"]
        em = events[events.source == "eastmoney"]
        pairs = lambda frame: set(zip(frame.code, frame.report_type))
        common, only_exchange, only_em = (pairs(exchange) & pairs(em), pairs(exchange) - pairs(em),
                                          pairs(em) - pairs(exchange))
        print(f"  对照 共同={len(common)} 只在交易所={len(only_exchange)} 只在东财={len(only_em)}", flush=True)
        print(f"  只在交易所样例={sorted(only_exchange)[:3]} 只在东财样例={sorted(only_em)[:3]}", flush=True)
        missing = events[events.security_id == ""]
        print(f"  对不上 security_id {len(missing)} 条 "
              f"样例={missing[["exchange", "code", "title"]].head(3).to_dict("records")}", flush=True)
        check(f"{day} 交易所源有定期报告类", len(exchange) > 0, True)
    events = load_disclosures(date(2026, 10, 30))
    check("10-30 三季报条数（沪+深定期报告频道）",
          int(((events.report_type == "三季报") & (events.notice_kind == "定期报告")).sum()) > 1000, True)


def security_of(code: str, day: date, classes: dict) -> dict:
    listed = universe(day)
    security = listed[(listed.code == code) & (listed.exchange == exchange_of(code))].iloc[0].to_dict()
    security["asset_class"], security["classification_ref"] = classes.get(
        code, ("GENERIC", "申万银行/保险官方成分之外;工商映射"))
    return security


def job_examples():
    print("\n三、按清单抓取（临时目录）", flush=True)
    classes = financial_asset_classes()
    for day in (date(2026, 11, 16), date(2026, 11, 17)):
        events = ensure(day)
        regular = events[(events.source != "eastmoney") & (events.notice_kind == "定期报告")]
        if len(regular):
            break
    print(f"作业日 {day}：当天定期报告 {len(regular)} 条", flush=True)
    root = WORK / f"作业临时std_{RUN}"
    result = ingest_new_disclosures(day, root=root)
    print("作业返回", {k: v for k, v in result.items() if k in (
        "days", "events", "securities", "rows_added", "rows_added_by_evidence")}, flush=True)
    print("抓取成功", [(r["code"], r["rows"]) for r in result["fetched"]], flush=True)
    print("抓取失败原文", result["failed"], flush=True)
    print("对不上身份的证券", [(r["exchange"], r["code"]) for r in result["unmatched"]], flush=True)
    check("作业覆盖清单全部证券", len(result["fetched"]) + len(result["failed"]), result["securities"])
    evidence = load_financials(root=root)
    check("临时目录证据类型只在本卡新增的三类里",
          set(evidence.pit_evidence) <= {"OBSERVED_AT_PUBLICATION", "CURRENT_TABLE", "OBSERVED_CHANGE"}, True)
    print("临时目录证据分布", evidence.groupby("pit_evidence").size().to_dict(), flush=True)
    # 10-30 的样本今天（11-17）才抓：晚了 1 个交易日以上，必须是当前表值。
    late = load_disclosures(date(2026, 10, 30))
    late = late[(late.source == "sse") & (late.notice_kind == "定期报告")].drop_duplicates("code").head(3)
    late_root = WORK / f"迟到样本临时std_{RUN}"
    print("\n10-30 三季报样本今天才抓（公告日 10-30 之后第 1 个交易日是 11-02）", flush=True)
    for row in late.to_dict("records"):
        security = security_of(row["code"], date(2026, 10, 30), classes)
        frame = fetch_sina_financials(security)
        ingest_financials(frame, root=late_root)
        stored = load_financials(root=late_root)
        stored = stored[stored.security_id == security["security_id"]]
        notices = sorted({str(d) for d in stored.notice_date.dropna().unique()})
        print(f'{row["code"]} {row["name"]} 公告日样例={notices[-1] if notices else None} '
              f'取证={sorted(stored.pit_evidence.unique())}', flush=True)
        check(f'{row["code"]} 迟到样本证据', set(stored.pit_evidence), {"CURRENT_TABLE"})


def signature() -> tuple[int, str]:
    """财报 std 的行数与逐文件字节摘要：用来证明本卡没改动已有行。"""
    digest = hashlib.sha256()
    rows = 0
    for path in sorted(FINANCIALS_ROOT.glob("year=*/*.parquet")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        rows += len(pd.read_parquet(path, columns=["security_id"]))
    return rows, digest.hexdigest()


def regression_local():
    print("\n四、本地回归（examples_financials.py 与 examples_val2.py 的本地部分）", flush=True)
    rows_before, digest_before = signature()
    print(f"财报 std 行数 实际={rows_before} / 期望=300506（FIN-2 开工读钟的基线）", flush=True)
    check("本卡开工时财报 std 行数", rows_before, 300506)
    log = WORK / f"回归_examples_financials_{RUN}.log"
    print(f"运行 examples_financials.py（含 600019 真实重抓），输出={log}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run([sys.executable, "-X", "utf8", "-B",
                                 str(SYSTEM_ROOT / "examples_financials.py")],
                                cwd=SYSTEM_ROOT, stdout=handle, stderr=subprocess.STDOUT)
    check("examples_financials.py 退出码", result.returncode, 0)
    text = log.read_text(encoding="utf-8")
    check("examples_financials.py 末尾通过", "FIN-1 全部验收通过" in text, True)
    print(f"运行 examples_val2.py 本地重标准化（联网段落跳过），输出={WORK / f'回归_examples_val2_{RUN}.log'}", flush=True)
    val2_log = WORK / f"回归_examples_val2_{RUN}.log"
    code = ("import sys; sys.path.insert(0, r'%s'); import examples_val2 as m; "
            "m.WORK.mkdir(parents=True, exist_ok=True); m.restandardize()") % SYSTEM_ROOT
    with val2_log.open("w", encoding="utf-8") as handle:
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code],
                                cwd=SYSTEM_ROOT, stdout=handle, stderr=subprocess.STDOUT)
    check("examples_val2.py 本地部分退出码", result.returncode, 0)
    check("examples_val2.py 原有行逐字段相同", "原有全部行逐字段相同" in val2_log.read_text(encoding="utf-8"), True)
    rows_after, digest_after = signature()
    check("回归后财报 std 行数不变", rows_after, rows_before)
    check("300506 行逐字段不变（逐文件字节摘要相同）", digest_after, digest_before)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    rule_examples()
    list_examples()
    job_examples()
    if "--skip-regression" not in sys.argv:
        regression_local()
    print("\nFIN-2 全部验收通过", datetime.now(BJ).isoformat(), flush=True)
