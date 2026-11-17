"""FIN-1 可复跑验收：真实串行采集、映射、B1、TTM、版本与覆盖。"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

from invest.modules.data import (
    FIELD_MAPPING_PATH, FINANCIALS_ROOT, fetch_em_financials, fetch_sina_financials,
    field_mapping, financial_sample, ingest_financials, load_financials,
    normalize_financials, probe_revision_fields, resolve, statement_asof, ttm, universe,
)
from invest.platform.calendar import available_at, session_close_utc
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import SYSTEM_ROOT, RAW_ROOT

BJ = timezone(timedelta(hours=8))
WORK = SYSTEM_ROOT / "scratch" / "FIN-1"


def check(label, actual, expected):
    print(f"{label}：实际={actual} / 期望={expected}", flush=True)
    assert actual == expected, label


def collect():
    WORK.mkdir(parents=True, exist_ok=True)
    sample_path = WORK / "sample.parquet"
    sample = pd.read_parquet(sample_path) if sample_path.exists() else financial_sample()
    sample.to_parquet(sample_path, index=False)
    print("样本分层", sample.groupby(["board", "asset_class"]).size().to_dict(), flush=True)
    for security in sample.to_dict("records"):
        target = WORK / f'sina_{security["code"]}.parquet'
        if target.exists():
            continue
        now = datetime.now(BJ)
        # 批量新浪17:30停止；断点落在当前证券前，下次授权窗口再续。
        if now.hour * 60 + now.minute >= 17 * 60 + 30:
            raise RuntimeError(f"新浪批量窗口结束，北京时间 {now.isoformat()}")
        start = time.perf_counter()
        frame = fetch_sina_financials(security)
        frame.to_parquet(target, index=False)
        seconds = time.perf_counter() - start
        target.with_suffix(".json").write_text(json.dumps({"seconds": seconds,
             "finished_at": datetime.now(BJ).isoformat(), "rows": len(frame)}), encoding="utf-8")
        print(f'新浪 {security["code"]} {security["asset_class"]} {len(frame)}行 {seconds:.3f}秒', flush=True)
    files = [WORK / f'sina_{c}.parquet' for c in sample.code]
    print("新浪新增标准版本", ingest_financials(pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)), flush=True)
    em_path = WORK / "eastmoney.parquet"
    if not em_path.exists():
        start = time.perf_counter()
        frame = fetch_em_financials(sample)
        frame.to_parquet(em_path, index=False)
        em_path.with_suffix(".json").write_text(json.dumps({"seconds": time.perf_counter() - start}), encoding="utf-8")
    print("东财新增标准版本", ingest_financials(pd.read_parquet(em_path)), flush=True)


def revision_example(security_id):
    """真实raw副本改一格，写独立示例std目录，业务std不混入模拟重述。"""
    raw_files = sorted((RAW_ROOT / "sina" / "stock_financial_report_sina").rglob("*.parquet"))
    raw_path = next(p for p in reversed(raw_files) if json.loads(p.with_suffix(".parquet.meta.json").read_text(encoding="utf-8"))["params"] == {"stock": "sh600019", "symbol": "利润表"})
    raw = pd.read_parquet(raw_path)
    raw = raw[raw["报告日"].astype(str).str.startswith("20260930")].copy()
    seen = datetime(2026, 11, 10, 2, tzinfo=timezone.utc)
    original = normalize_financials(raw, security_id, "SSE", "GENERIC", "sina", "income", str(raw_path), seen)
    root = WORK / ("版本示例_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    check("版本首次入库", ingest_financials(original, root), len(original))
    check("版本同值重入", ingest_financials(original, root), 0)
    raw["归属于母公司所有者的净利润"] = raw["归属于母公司所有者的净利润"].map(lambda v: str(Decimal(str(v)) + Decimal("100")))
    ref = write_sdk_frame("acceptance", "FIN-1_simulated_restatement", {"模拟": True}, raw)
    changed = normalize_financials(raw, security_id, "SSE", "GENERIC", "sina", "income", str(ref), seen + timedelta(days=1))
    check("模拟重述新增版本", ingest_financials(changed, root), 1)
    check("旧版本保留", len(load_financials(root=root)), len(original) + 1)
    import invest.modules.data.financials as module
    saved_root = module.FINANCIALS_ROOT
    module.FINANCIALS_ROOT = root
    before = statement_asof(security_id, "net_income_parent", date(2026, 9, 30), seen + timedelta(hours=1), "research")
    after = statement_asof(security_id, "net_income_parent", date(2026, 9, 30), seen + timedelta(days=1, hours=1), "research")
    check("research旧时刻旧值", before["value"], Decimal("6738546667.33"))
    check("research新时刻新值", after["value"], Decimal("6738546767.33"))
    check("新版本证据", after["pit_evidence"], "OBSERVED_CHANGE")
    # 两源错值时 strict 返回冲突，不把不一致值交给正式计算。
    other = changed[changed.std_item == "net_income_parent"].copy()
    other["source"] = "eastmoney"
    other["value"] = other.value.map(lambda v: v + Decimal("100"))
    ingest_financials(other, root)
    check("strict两源不一致", statement_asof(security_id, "net_income_parent", date(2026, 9, 30), seen + timedelta(days=2), "strict")["status"], "MISMATCH")
    module.FINANCIALS_ROOT = saved_root


def verify():
    today = datetime.now(BJ).date()
    now = datetime.now(timezone.utc)
    ids = {c: resolve("SSE", c, today) for c in ("600019", "600036", "601318")}
    sample = pd.read_parquet(WORK / "sample.parquet")
    frame = load_financials()
    latest = frame.sort_values("version_seen_at").drop_duplicates(["security_id", "report_date", "statement", "std_item", "source"], keep="last")
    mapping = field_mapping()
    check("映射唯一维度", mapping.duplicated(["asset_class", "source", "statement", "source_field", "std_item"]).sum(), 0)
    for cls, code in (("GENERIC", "600019"), ("BANK", "600036"), ("INSURER", "601318")):
        print(f"\n映射示例 {cls} {code} 最近一期（原值原文）", flush=True)
        part = latest[(latest.security_id == ids[code]) & (latest.report_date == date(2026, 9, 30))]
        for item in sorted(part.std_item.unique()):
            result = statement_asof(ids[code], item, date(2026, 9, 30), now, "strict")
            print(item, "实际", None if result is None else result["value"], "期望:两源同值或明确缺失/单源", flush=True)
            if result:
                print(result["status"], [(r["source"], r["source_value"]) for r in result["sources"]], flush=True)
        main_items = {
            "GENERIC": ["revenue", "cost_of_goods_sold", "operating_income", "income_tax_expense", "net_income_parent", "monetary_funds", "accounts_receivable", "inventory", "total_assets", "total_liabilities", "equity_parent", "operating_cash_flow", "capital_expenditure", "dividends_profit_interest_paid", "eps_basic", "property_plant_equipment", "construction_in_progress"],
            "BANK": ["loans_net", "customer_deposits", "cash_balances_pbc", "debt_investments_ac", "net_interest_income", "business_management_expense", "credit_impairment_loss", "fee_commission_net", "revenue", "net_income_parent", "general_risk_reserve"],
            "INSURER": ["total_assets", "equity_parent", "net_income_parent", "revenue", "fee_commission_net", "bank_segment_interest_net", "investment_income", "fair_value_change_income", "operating_cash_flow"],
        }[cls]
        recent = sorted(latest[latest.security_id == ids[code]].report_date.unique(), reverse=True)[:8]
        for item in main_items:
            for period in recent:
                r = statement_asof(ids[code], item, period, now, "strict")
                check(f"{code} {period} {item}两源", r["status"], "MATCH")
    for item, expected in (("net_income_parent", "116476000000"), ("equity_parent", "1381986000000"), ("net_interest_margin", "0.0182")):
        r = statement_asof(ids["600036"], item, date(2026, 9, 30), now, "strict")
        check(f"600036样本{item}", r["value"], Decimal(expected))
        if item == "net_interest_margin":
            check("NIM明确单源", r["status"], "SINGLE_SOURCE")
    bank_refs = latest[(latest.security_id == ids["600036"]) & (latest.source == "eastmoney")]
    for statement, table in (("balance", "BBALANCE"), ("cashflow", "BCASHFLOW"), ("income", "GINCOME")):
        check(f"银行东财{statement}专表", all(f"RPT_F10_FINANCE_{table}" in x for x in bank_refs[bank_refs.statement == statement].raw_ref), True)
    annual = latest[(latest.security_id == ids["600019"]) & (latest.std_item == "net_income_parent") & (latest.report_date == date(2025, 12, 31)) & (latest.source == "sina")].iloc[-1]
    print("B1公告日与可见时刻", annual.notice_date, annual.available_at, flush=True)
    check("公告日当天收盘不可见", statement_asof(ids["600019"], "net_income_parent", annual.report_date, session_close_utc("SSE", annual.notice_date), "research"), None)
    r = statement_asof(ids["600019"], "net_income_parent", annual.report_date, annual.available_at + timedelta(seconds=1), "research")
    check("次交易日开盘后可见", r["value"], annual.value)
    check("CURRENT_TABLE正式历史资格", r["formal_history_eligible"], False)
    q3 = latest[(latest.security_id == ids["600019"]) & (latest.std_item == "net_income_parent") & (latest.report_date == date(2026, 9, 30))]
    cutoff = max(q3.available_at) + timedelta(seconds=1)
    result = ttm(ids["600019"], "net_income_parent", cutoff)
    inputs = result["inputs"]
    manual = Decimal("6738546667.33") + Decimal("10345621735.27") - Decimal("7959428806.93")
    print("TTM手算三个输入", [(r["report_date"], str(r["value"]), r["source"]) for r in inputs], flush=True)
    check("TTM三个标样输入", [r["value"] for r in inputs],
          [Decimal("6738546667.33"), Decimal("10345621735.27"), Decimal("7959428806.93")])
    check("TTM手算", manual, Decimal("9124739595.67"))
    check("TTM", result["value"], manual)
    security = sample[sample.code == "600019"].iloc[0].to_dict()
    before_count = len(load_financials(ids["600019"]))
    # 真实重新请求三表；并非用同一内存表替代重抓。
    check("600019真实重抓同值新增版本", ingest_financials(fetch_sina_financials(security)), 0)
    check("600019真实重抓版本数不变", len(load_financials(ids["600019"])), before_count)
    revision_example(ids["600019"])
    check("全部样本证券覆盖", set(sample.security_id) - set(latest.security_id), set())
    check("测试篮子加分层100只", len(sample) >= 105, True)
    print("样本证券数实际", len(sample), "期望=测试篮子、全部股票持仓与额外100只的并集", flush=True)
    print("\n各科目覆盖率（分母为本资产类别各来源已有报告期数）", flush=True)
    coverage = []
    for (cls, source), group in latest.groupby(["asset_class", "source"]):
        periods = len(group[["security_id", "report_date"]].drop_duplicates())
        for item, part in group.groupby("std_item"):
            count = int(part.value.notna().sum())
            coverage.append({"asset_class": cls, "source": source, "std_item": item,
                             "observations": count, "periods": periods, "coverage": count / periods})
            print(cls, source, item, f"{count}/{periods}={count / periods:.2%}", flush=True)
    seconds = [json.loads((WORK / f"sina_{c}.json").read_text(encoding="utf-8"))["seconds"] for c in sample.code]
    em_seconds = json.loads((WORK / "eastmoney.json").read_text(encoding="utf-8"))["seconds"]
    total_stocks = len(universe(today))
    probes = probe_revision_fields()
    unique = {(r["source"], r["field"], json.dumps(r["values"], ensure_ascii=False)): r for r in probes}
    print("\n修订字段探测原文样例", flush=True)
    for r in unique.values():
        print(json.dumps(r, ensure_ascii=False), flush=True)
    per_security = [{"security_id": row.security_id, "code": row.code,
                     "asset_class": row.asset_class, "sina_seconds_measured": sec,
                     "em_batch_allocated_seconds_estimated": em_seconds / len(sample),
                     "combined_seconds_estimated": sec + em_seconds / len(sample)}
                    for row, sec in zip(sample.itertuples(), seconds)]
    print("每只新浪实测耗时、东财批量分摊耗时（估）", per_security, flush=True)
    summary = {"sample_count": len(sample), "security_report_periods": len(latest[["security_id", "report_date"]].drop_duplicates()),
               "per_security_timing": per_security,
               "std_versions": len(frame), "sina_seconds": sum(seconds), "sina_mean_seconds": sum(seconds) / len(seconds),
               "em_seconds": em_seconds, "mean_seconds": (sum(seconds) + em_seconds) / len(sample),
               "market_stocks": total_stocks, "market_estimated_hours": (sum(seconds) + em_seconds) / len(sample) * total_stocks / 3600,
               "coverage": coverage, "revision_probe": list(unique.values()),
               "all_passed": True, "finished_at": datetime.now(BJ).isoformat()}
    (WORK / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("覆盖与耗时", {k:v for k,v in summary.items() if k not in ("coverage", "revision_probe", "per_security_timing")}, flush=True)
    print("FIN-1 全部验收通过", flush=True)


if __name__ == "__main__":
    if "--verify" not in sys.argv:
        collect()
    if "--collect" not in sys.argv:
        verify()
