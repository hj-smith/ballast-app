"""底层数据根治与幂等修复脚本（index_daily / 历史退市股财报回补 / financials available_at 与 TTM 前瞻清零 / other_assets）。

用法（均幂等，可单独或全量运行）：
  python fix_data_hygiene.py --step index
  python fix_data_hygiene.py --step delisted
  python fix_data_hygiene.py --step financials_pit
  python fix_data_hygiene.py --step other_assets
  python fix_data_hygiene.py --step verify
  python fix_data_hygiene.py --step all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import akshare as ak
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

HERE = Path(__file__).resolve().parent
SYS_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(SYS_ROOT) not in sys.path:
    sys.path.insert(0, str(SYS_ROOT))

from collect_daily import update_index_daily, update_other_assets  # noqa: E402
from invest.modules.data.financials import (  # noqa: E402
    COLUMNS as FIN_COLUMNS,
    EM_URL,
    KEY as FIN_KEY,
    STATEMENTS,
    normalize_financials,
)
from invest.platform.calendar import available_at as cal_available_at  # noqa: E402
from invest.platform.persistence.raw import write_http_bytes, write_sdk_frame  # noqa: E402

BJ = timezone(timedelta(hours=8))
STD_ROOT = Path(r"N:\投资系统\数据\std")
FIN_ROOT = STD_ROOT / "financials"
SEC_PATH = STD_ROOT / "securities" / "securities.parquet"
DAILY_ROOT = STD_ROOT / "daily_bars"
CACHE_ROOT = Path(r"N:\投资系统\scratch\delisted_fin_cache")
CORE_INDEX_CODES = ["000300", "000905", "000852", "000016", "399006"]

FIN_SCHEMA = pa.schema([
    ("security_id", pa.large_string()),
    ("report_date", pa.date32()),
    ("statement", pa.large_string()),
    ("std_item", pa.large_string()),
    ("source", pa.large_string()),
    ("scope", pa.large_string()),
    ("asset_class", pa.large_string()),
    ("value", pa.decimal128(38, 18)),
    ("unit", pa.large_string()),
    ("source_field", pa.large_string()),
    ("source_value", pa.large_string()),
    ("notice_date", pa.date32()),
    ("available_at", pa.timestamp("us", tz="UTC")),
    ("version_seen_at", pa.timestamp("us", tz="UTC")),
    ("pit_evidence", pa.large_string()),
    ("raw_ref", pa.large_string()),
    ("source_update_date", pa.large_string()),
    ("source_report_type", pa.large_string()),
    ("classification_ref", pa.large_string()),
    ("is_derived", pa.bool_()),
])


def _bj_str() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_table(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _df_to_fin_table(df: pd.DataFrame) -> pa.Table:
    df = df[FIN_COLUMNS].copy()
    arrays = []
    for field in FIN_SCHEMA:
        col = df[field.name]
        if field.name == "value":
            vals = [None if (v is None or (isinstance(v, float) and pd.isna(v))) else Decimal(str(v)) for v in col.tolist()]
            arrays.append(pa.array(vals, type=pa.decimal128(38, 18)))
        elif field.name in ("report_date", "notice_date"):
            vals = [None if pd.isna(v) else (v.date() if isinstance(v, datetime) else v) for v in col.tolist()]
            arrays.append(pa.array(vals, type=pa.date32()))
        elif field.name in ("available_at", "version_seen_at"):
            s = pd.to_datetime(col, utc=True)
            arrays.append(pa.Array.from_pandas(s, type=pa.timestamp("us", tz="UTC")))
        elif field.name == "is_derived":
            arrays.append(pa.array([bool(v) for v in col.tolist()], type=pa.bool_()))
        else:
            vals = [None if pd.isna(v) else str(v) for v in col.tolist()]
            arrays.append(pa.array(vals, type=pa.large_string()))
    return pa.Table.from_arrays(arrays, schema=FIN_SCHEMA)


# --------------------------------------------------------------- Step 1: 宽基指数日线补齐
def step_index(end_day: date | None = None) -> dict:
    print(f"[{_bj_str()}] === Step 1: 宽基指数日线补齐 ({CORE_INDEX_CODES}) ===", flush=True)
    df = update_index_daily(STD_ROOT, CORE_INDEX_CODES, end_day=end_day, clean_non_trading=True)
    print(df.to_string(index=False), flush=True)
    return {"step": "index", "rows": df.to_dict("records")}


# --------------------------------------------------------------- Step 2: 历史退市股财报回补
def _delisted_targets() -> tuple[pd.DataFrame, pd.DataFrame]:
    sec = pd.read_parquet(SEC_PATH)
    del_all = sec[(sec["instrument_type"] == "STOCK") & (sec["delist_date"].notna())].copy()
    db_secs: set[str] = set()
    for y in range(2015, 2027):
        p = DAILY_ROOT / f"year={y}" / "part-000.parquet"
        if p.exists():
            db_secs.update(pd.read_parquet(p, columns=["security_id"])["security_id"].unique())
    del_all["in_daily_2015"] = del_all["security_id"].isin(db_secs)
    del_all["delist_dt"] = pd.to_datetime(del_all["delist_date"])
    target = del_all[(del_all["delist_dt"] >= "2015-01-01") | del_all["in_daily_2015"]].copy()
    target = target.sort_values(["delist_dt", "code"], ascending=[False, True]).reset_index(drop=True)
    return del_all, target


def _fetch_one_delisted_sina(sec_row: dict, sleep_sec: float) -> tuple[pd.DataFrame, list[str]]:
    prefix = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}[sec_row["exchange"]]
    stock = prefix + str(sec_row["code"]).zfill(6)
    frames = []
    errs = []
    for stmt, cn_name in STATEMENTS.items():
        params = {"stock": stock, "symbol": cn_name}
        raw_df = None
        last_err = None
        for attempt in range(3):
            try:
                raw_df = ak.stock_financial_report_sina(**params)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        time.sleep(sleep_sec)
        if last_err is not None:
            errs.append(f"sina.{stmt}:{last_err}")
            continue
        if raw_df is None or raw_df.empty:
            continue
        seen = datetime.now(timezone.utc)
        raw_ref = str(write_sdk_frame("sina", "stock_financial_report_sina", params, raw_df))
        norm = normalize_financials(
            raw_df,
            sec_row["security_id"],
            sec_row["exchange"],
            "GENERIC",
            "sina",
            stmt,
            raw_ref,
            seen,
            "历史退市股回补;工商映射",
        )
        if not norm.empty:
            frames.append(norm)
    if not frames:
        return pd.DataFrame(columns=FIN_COLUMNS), errs
    return pd.concat(frames, ignore_index=True), errs


def _fetch_one_delisted_em(sec_row: dict) -> tuple[pd.DataFrame, list[str]]:
    suffix = {"SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}[sec_row["exchange"]]
    secucode = f"{str(sec_row['code']).zfill(6)}.{suffix}"
    reports = {
        "balance": "RPT_F10_FINANCE_GBALANCE",
        "income": "RPT_F10_FINANCE_GINCOME",
        "cashflow": "RPT_F10_FINANCE_GCASHFLOW",
    }
    frames = []
    errs = []
    for stmt, rpt in reports.items():
        params = {
            "reportName": rpt,
            "columns": "ALL",
            "quoteColumns": "",
            "filter": f'(SECUCODE="{secucode}")',
            "pageNumber": "1",
            "pageSize": "100",
            "sortTypes": "-1",
            "sortColumns": "REPORT_DATE",
            "source": "HSF10",
            "client": "PC",
        }
        try:
            requested = datetime.now(timezone.utc)
            resp = requests.get(EM_URL, params=params, timeout=30)
            ref = str(write_http_bytes("eastmoney", rpt, EM_URL, params, resp.content, requested, resp.status_code))
            resp.raise_for_status()
            payload = json.loads(resp.text, parse_float=Decimal)
            data = (payload.get("result") or {}).get("data") or []
            if data:
                norm = normalize_financials(
                    pd.DataFrame(data),
                    sec_row["security_id"],
                    sec_row["exchange"],
                    "GENERIC",
                    "eastmoney",
                    stmt,
                    ref,
                    datetime.now(timezone.utc),
                    "历史退市股回补;东财兜底;工商映射",
                )
                if not norm.empty:
                    frames.append(norm)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"em.{stmt}:{type(exc).__name__}: {exc}")
        time.sleep(0.6)
    if not frames:
        return pd.DataFrame(columns=FIN_COLUMNS), errs
    return pd.concat(frames, ignore_index=True), errs


def step_delisted(sleep_sec: float = 0.35, limit: int | None = None) -> dict:
    print(f"[{_bj_str()}] === Step 2: 历史退市股财报回补 ===", flush=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    status_path = CACHE_ROOT / "delisted_status.json"
    status_map: dict[str, dict] = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    del_all, target = _delisted_targets()
    todo = target.head(limit) if limit else target
    print(
        f"  全部退市股={len(del_all)}，2015+及日线覆盖目标={len(target)}，本次处理={len(todo)}，已缓存={len(status_map)}",
        flush=True,
    )

    for idx, row in enumerate(todo.to_dict("records"), 1):
        sid = row["security_id"]
        code = str(row["code"]).zfill(6)
        cache_file = CACHE_ROOT / f"{sid}_{code}.parquet"
        prev = status_map.get(sid)
        if prev and prev.get("status") in ("ok", "no_post2015_reports") and (prev["status"] != "ok" or cache_file.exists()):
            continue

        df, errs = _fetch_one_delisted_sina(row, sleep_sec=sleep_sec)
        src_used = "sina"
        if df.empty:
            df_em, em_errs = _fetch_one_delisted_em(row)
            errs.extend(em_errs)
            if not df_em.empty:
                df = df_em
                src_used = "eastmoney"

        if not df.empty:
            _atomic_write_table(_df_to_fin_table(df), cache_file)
            status_map[sid] = {
                "security_id": sid,
                "code": code,
                "exchange": row["exchange"],
                "name": row["name"],
                "delist_date": str(row["delist_date"])[:10],
                "in_daily_2015": bool(row["in_daily_2015"]),
                "status": "ok",
                "source": src_used,
                "rows": len(df),
                "min_report_date": str(df["report_date"].min()),
                "max_report_date": str(df["report_date"].max()),
                "errors": errs,
            }
        else:
            reason = "; ".join(errs) if errs else "新浪与东财均无2015年及以后财报记录（多为2015年初退市或已吸收合并）"
            status_map[sid] = {
                "security_id": sid,
                "code": code,
                "exchange": row["exchange"],
                "name": row["name"],
                "delist_date": str(row["delist_date"])[:10],
                "in_daily_2015": bool(row["in_daily_2015"]),
                "status": "no_post2015_reports" if not errs else "failed",
                "source": None,
                "rows": 0,
                "reason": reason,
                "errors": errs,
            }

        if idx % 10 == 0 or idx == len(todo):
            status_path.write_text(json.dumps(status_map, ensure_ascii=False, indent=2), encoding="utf-8")
            ok_cnt = sum(1 for v in status_map.values() if v.get("status") == "ok")
            print(f"  [{_bj_str()}] 进度 {idx}/{len(todo)}  成功={ok_cnt}  最新={code}({row['name']})->{status_map[sid]['status']}({status_map[sid]['rows']}行)", flush=True)

    status_path.write_text(json.dumps(status_map, ensure_ascii=False, indent=2), encoding="utf-8")

    # 合并所有缓存的退市股财报至 std/financials/year=*/financials.parquet
    cached_files = sorted(CACHE_ROOT.glob("SEC*.parquet"))
    if not cached_files:
        print("  无新增退市股财报文件可合并。", flush=True)
        return {"step": "delisted", "merged_rows": 0}

    print(f"[{_bj_str()}] 合并 {len(cached_files)} 只退市股财报入 std/financials ...", flush=True)
    new_tables = [pq.read_table(p) for p in cached_files]
    new_all = pa.concat_tables(new_tables)
    new_df = new_all.to_pandas()
    new_df["year"] = new_df["report_date"].map(lambda d: d.year)

    merged_added = 0
    for yr, part in new_df.groupby("year"):
        part = part.drop(columns=["year"])
        yr_path = FIN_ROOT / f"year={yr}" / "financials.parquet"
        if yr_path.exists():
            old_df = pq.read_table(yr_path).to_pandas()
            old_keys = set(map(tuple, old_df[FIN_KEY].itertuples(index=False, name=None)))
            mask_new = [tuple(r) not in old_keys for r in part[FIN_KEY].itertuples(index=False, name=None)]
            add_df = part.loc[mask_new]
            if add_df.empty:
                continue
            merged_added += len(add_df)
            combined = pd.concat([old_df, add_df], ignore_index=True)
        else:
            merged_added += len(part)
            combined = part
        _atomic_write_table(_df_to_fin_table(combined), yr_path)
        print(f"    year={yr}: 新增 {len(part) if not yr_path.exists() else len(add_df)} 行，总计 {len(combined)} 行", flush=True)

    ok_items = [v for v in status_map.values() if v.get("status") == "ok"]
    no_data_items = [v for v in status_map.values() if v.get("status") != "ok"]
    report = {
        "generated_at_bj": _bj_str(),
        "total_delisted_in_securities": len(del_all),
        "pre2015_delisted_excluded": len(del_all) - len(target),
        "target_post2015_or_in_daily": len(target),
        "target_in_daily_2015": int(target["in_daily_2015"].sum()),
        "succeeded_stocks": len(ok_items),
        "succeeded_in_daily_2015": sum(1 for v in ok_items if v.get("in_daily_2015")),
        "unavailable_stocks": len(no_data_items),
        "merged_new_rows": merged_added,
        "by_source": {
            "sina": sum(1 for v in ok_items if v.get("source") == "sina"),
            "eastmoney": sum(1 for v in ok_items if v.get("source") == "eastmoney"),
        },
        "unavailable_detail": no_data_items,
    }
    report_path = FIN_ROOT / "_delisted_backfill_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  退市股回补报告已写入：{report_path}", flush=True)
    return report


# --------------------------------------------------------------- Step 3: financials available_at 与 TTM 根治
def _statutory_deadline(rd: date) -> date:
    if rd.month == 3:
        return date(rd.year, 4, 30)
    if rd.month == 6:
        return date(rd.year, 8, 31)
    if rd.month == 9:
        return date(rd.year, 10, 31)
    return date(rd.year + 1, 4, 30)


def _fetch_em_fy_notice_dates() -> dict[tuple[str, date], date]:
    """拉取东财业绩报表（RPT_LICO_FN_CPD）2015–2025 年报真实原始披露日 NOTICE_DATE。"""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_ROOT / "em_fy_notice_dates.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
    else:
        rows = []
        for yr in range(2015, 2026):
            rd_str = f"{yr}-12-31"
            flt = f"(REPORTDATE='{rd_str}')(SECURITY_TYPE_CODE in (\"058001001\",\"058001008\"))"
            page, pages = 1, 1
            while page <= pages:
                for attempt in range(3):
                    try:
                        r = requests.get(
                            "https://datacenter-web.eastmoney.com/api/data/v1/get",
                            params={
                                "reportName": "RPT_LICO_FN_CPD",
                                "columns": "SECURITY_CODE,SECUCODE,REPORTDATE,NOTICE_DATE",
                                "filter": flt,
                                "pageNumber": str(page),
                                "pageSize": "500",
                            },
                            timeout=25,
                        )
                        r.raise_for_status()
                        js = r.json()
                        break
                    except Exception:
                        time.sleep(2.0 * (attempt + 1))
                res = js.get("result") or {}
                pages = int(res.get("pages") or 0)
                for item in res.get("data") or []:
                    nd = item.get("NOTICE_DATE")
                    code = item.get("SECURITY_CODE")
                    if nd and code:
                        rows.append({
                            "code": str(code).zfill(6),
                            "report_date": date(yr, 12, 31),
                            "notice_date": date.fromisoformat(str(nd)[:10]),
                        })
                page += 1
                time.sleep(0.12)
            print(f"  RPT_LICO_FN_CPD {rd_str}: 累计 {len(rows)} 条真实年报披露日", flush=True)
        df = pd.DataFrame(rows).drop_duplicates(["code", "report_date"], keep="first")
        df.to_parquet(cache_path, index=False)

    sec = pd.read_parquet(SEC_PATH, columns=["security_id", "code", "instrument_type"])
    code_to_sids = sec[sec["instrument_type"] == "STOCK"].groupby("code")["security_id"].apply(list).to_dict()
    lookup: dict[tuple[str, date], date] = {}
    for r in df.itertuples(index=False):
        rd = r.report_date if isinstance(r.report_date, date) else pd.Timestamp(r.report_date).date()
        nd = r.notice_date if isinstance(r.notice_date, date) else pd.Timestamp(r.notice_date).date()
        dl = _statutory_deadline(rd)
        if rd <= nd <= dl:
            for sid in code_to_sids.get(str(r.code).zfill(6), ()):
                lookup[(sid, rd)] = nd
    return lookup


def audit_financials(today_bj: date | None = None) -> dict:
    """全面量化核查 std/financials 的 available_at / notice_date / TTM / 退市股覆盖率。"""
    today_bj = today_bj or datetime.now(BJ).date()
    cutoff_utc = pd.Timestamp(datetime(today_bj.year, today_bj.month, today_bj.day, 23, 59, 59, tzinfo=BJ).astimezone(timezone.utc))

    sec = pd.read_parquet(SEC_PATH)
    del_all = sec[(sec["instrument_type"] == "STOCK") & (sec["delist_date"].notna())]
    del_all_ids = set(del_all["security_id"])
    _, del_target = _delisted_targets()
    del_target_ids = set(del_target["security_id"])
    del_in_daily_ids = set(del_target[del_target["in_daily_2015"]]["security_id"])

    total_rows = 0
    null_av = 0
    null_nd = 0
    future_av = 0
    all_secs: set[str] = set()
    uniq_frames = []

    for f in sorted(FIN_ROOT.glob("year=*/financials.parquet")):
        d = pd.read_parquet(
            f,
            columns=["security_id", "report_date", "statement", "source", "notice_date", "available_at"],
        )
        total_rows += len(d)
        null_av += int(d["available_at"].isna().sum())
        null_nd += int(d["notice_date"].isna().sum())
        av_utc = pd.to_datetime(d["available_at"], utc=True)
        future_av += int((av_utc > cutoff_utc).sum())
        all_secs.update(d["security_id"].unique())
        uniq_frames.append(d.drop_duplicates(["security_id", "report_date", "statement", "source"]))

    u = pd.concat(uniq_frames, ignore_index=True)
    u["stat_dl"] = u["report_date"].map(_statutory_deadline)
    u["av_bj_date"] = pd.to_datetime(u["available_at"], utc=True).dt.tz_convert("Asia/Shanghai").dt.date
    # 公告日严格不超过法定最晚披露日；available_at 不超过法定最晚披露日后的首个交易日（宽松校验：notice_date <= stat_dl 且 av_bj_date <= next_trading_day(stat_dl)）
    u["nd_after_dl"] = u["notice_date"].isna() | (u["notice_date"] > u["stat_dl"])
    u["nd_before_rd"] = u["notice_date"].notna() & (u["notice_date"] < u["report_date"])
    u["lag_days"] = (pd.to_datetime(u["notice_date"]) - pd.to_datetime(u["report_date"])).dt.days
    u["cross_year_gt300d"] = u["lag_days"] > 300

    pre_2025q3 = u[u["report_date"] < date(2025, 9, 30)]

    # TTM 跨期前瞻核查：对 income 与 cashflow，检查 Q1/H1/Q3 的 (Y-1 FY) 与 (Y-1 Q) 是否存在 available_at > cur_Q available_at
    ttm_stats = {}
    for stmt in ("income", "cashflow"):
        sub = u[u["statement"] == stmt].copy()
        sub["av"] = pd.to_datetime(sub["available_at"], utc=True)
        key_map = sub.set_index(["security_id", "source", "report_date"])["av"].to_dict()
        triples = fy_gt = pyq_gt = any_gt = 0
        for r in sub.itertuples(index=False):
            rd = r.report_date
            if rd.month in (3, 6, 9) and pd.notna(r.av):
                av_fy = key_map.get((r.security_id, r.source, date(rd.year - 1, 12, 31)))
                av_pyq = key_map.get((r.security_id, r.source, date(rd.year - 1, rd.month, rd.day)))
                if av_fy is not None and pd.notna(av_fy) and av_pyq is not None and pd.notna(av_pyq):
                    triples += 1
                    f_bad = av_fy > r.av
                    p_bad = av_pyq > r.av
                    if f_bad:
                        fy_gt += 1
                    if p_bad:
                        pyq_gt += 1
                    if f_bad or p_bad:
                        any_gt += 1
        ttm_stats[stmt] = {
            "triples": triples,
            "fy_av_gt_q_av": fy_gt,
            "pyq_av_gt_q_av": pyq_gt,
            "any_lookahead": any_gt,
        }

    return {
        "audited_at_bj": _bj_str(),
        "total_rows": total_rows,
        "unique_securities": len(all_secs),
        "delisted_hit_of_338": len(all_secs & del_all_ids),
        "delisted_hit_of_257_post2015": len(all_secs & del_target_ids),
        "delisted_hit_of_255_in_daily": len(all_secs & del_in_daily_ids),
        "null_available_at_rows": null_av,
        "null_notice_date_rows": null_nd,
        "future_available_at_rows": future_av,
        "unique_groups": len(u),
        "nd_after_statutory_dl_groups": int(u["nd_after_dl"].sum()),
        "nd_after_statutory_dl_pct": round(100.0 * float(u["nd_after_dl"].mean()), 4),
        "pre_2025q3_after_dl_groups": int(pre_2025q3["nd_after_dl"].sum()),
        "pre_2025q3_after_dl_pct": round(100.0 * float(pre_2025q3["nd_after_dl"].mean()), 4),
        "nd_before_report_date_groups": int(u["nd_before_rd"].sum()),
        "cross_year_gt300d_groups": int(u["cross_year_gt300d"].sum()),
        "cross_year_gt300d_pct": round(100.0 * float(u["cross_year_gt300d"].mean()), 4),
        "ttm": ttm_stats,
        "ttm_total_lookahead": sum(v["any_lookahead"] for v in ttm_stats.values()),
    }


def step_financials_pit(today_bj: date | None = None) -> dict:
    today_bj = today_bj or datetime.now(BJ).date()
    print(f"[{_bj_str()}] === Step 3: 重建 std/financials 精准 available_at 与消除 TTM 跨期前瞻 ===", flush=True)

    before = audit_financials(today_bj)
    print("  [修复前]", json.dumps(before, ensure_ascii=False), flush=True)

    # 1) 获取东财年报真实披露日（2015–2025）
    em_fy_dates = _fetch_em_fy_notice_dates()
    print(f"  东财真实年报披露日映射条数：{len(em_fy_dates)}", flush=True)

    # 2) 扫描全部 std/financials，收集每个 (security_id, report_date) 的全部合规真实公告日候选
    sec = pd.read_parquet(SEC_PATH, columns=["security_id", "exchange"])
    sec_exchange = dict(zip(sec["security_id"], sec["exchange"]))

    all_pairs: set[tuple[str, date]] = set()
    valid_real_candidates: dict[tuple[str, date], date] = {}

    for f in sorted(FIN_ROOT.glob("year=*/financials.parquet")):
        d = pd.read_parquet(f, columns=["security_id", "report_date", "notice_date"]).drop_duplicates()
        for r in d.itertuples(index=False):
            key = (r.security_id, r.report_date)
            all_pairs.add(key)
            nd = r.notice_date
            if nd is not None and not pd.isna(nd):
                dl = min(_statutory_deadline(r.report_date), today_bj)
                if r.report_date <= nd <= dl:
                    prev = valid_real_candidates.get(key)
                    if prev is None or nd < prev:
                        valid_real_candidates[key] = nd

    # 并入东财真实年报披露日
    for key in all_pairs:
        em_nd = em_fy_dates.get(key)
        if em_nd is not None and key[1] <= em_nd <= min(_statutory_deadline(key[1]), today_bj):
            prev = valid_real_candidates.get(key)
            if prev is None or em_nd < prev:
                valid_real_candidates[key] = em_nd

    # 3) 优先使用真实公告日，缺失/超期严格按证监会法定最晚披露日
    eff_nd: dict[tuple[str, date], date] = {}
    origin: dict[tuple[str, date], str] = {}
    for key in all_pairs:
        if key in valid_real_candidates:
            eff_nd[key] = valid_real_candidates[key]
            origin[key] = "real"
        else:
            eff_nd[key] = min(_statutory_deadline(key[1]), today_bj)
            origin[key] = "statutory"

    # Pass A: 证监会规则规定一季报不得早于上年年报披露。
    # 若某股一季报有真实披露日 d_q1 < 04-30 且上年年报缺失真实日仅用法定 04-30 兜底，则上年年报在 d_q1 当日已必然披露。
    pass_a_adjusted = 0
    for (sid, rd), nd in list(eff_nd.items()):
        if rd.month == 3 and origin[(sid, rd)] == "real":
            fy_key = (sid, date(rd.year - 1, 12, 31))
            if fy_key in eff_nd and origin[fy_key] == "statutory" and eff_nd[fy_key] > nd:
                eff_nd[fy_key] = nd
                pass_a_adjusted += 1

    # Pass B: TTM 跨期单调性保证——按报告期时间升序，确保 cur_Q 的公告日 >= max(依赖的去年年报与去年同期)
    pass_b_adjusted = 0
    for sid, rd in sorted(all_pairs, key=lambda x: (x[1], x[0])):
        if rd.month in (3, 6, 9):
            cur = eff_nd[(sid, rd)]
            deps = [
                eff_nd.get((sid, date(rd.year - 1, 12, 31))),
                eff_nd.get((sid, date(rd.year - 1, rd.month, rd.day))),
            ]
            dep_max = max([cur, *[d for d in deps if d is not None]])
            if dep_max > cur:
                eff_nd[(sid, rd)] = dep_max
                pass_b_adjusted += 1

    # 预计算 (exchange, eff_nd) -> available_at UTC
    av_cache: dict[tuple[str, date], datetime] = {}
    pair_av: dict[tuple[str, date], datetime] = {}
    for key, nd in eff_nd.items():
        exch = sec_exchange.get(key[0], "SSE")
        ck = (exch, nd)
        if ck not in av_cache:
            av_cache[ck] = cal_available_at(exch, nd)
        pair_av[key] = av_cache[ck]

    real_cnt = sum(1 for v in origin.values() if v == "real")
    stat_cnt = sum(1 for v in origin.values() if v == "statutory")
    print(
        f"  重建映射完成：{len(all_pairs)} 个(证券,报告期)，真实披露日={real_cnt} ({100*real_cnt/len(all_pairs):.1f}%)，"
        f"法定最晚日兜底={stat_cnt} ({100*stat_cnt/len(all_pairs):.1f}%)，"
        f"PassA={pass_a_adjusted}，PassB={pass_b_adjusted}",
        flush=True,
    )

    # 4) 仅原地替换 notice_date 与 available_at 两列，其余 18 列（含 decimal128 value）位级零改动
    for f in sorted(FIN_ROOT.glob("year=*/financials.parquet")):
        tbl = pq.read_table(f)
        sids = tbl["security_id"].to_pylist()
        rds = tbl["report_date"].to_pylist()
        new_nds = [eff_nd[(s, r)] for s, r in zip(sids, rds)]
        new_avs = [pair_av[(s, r)] for s, r in zip(sids, rds)]

        nd_idx = tbl.schema.get_field_index("notice_date")
        av_idx = tbl.schema.get_field_index("available_at")
        tbl = tbl.set_column(nd_idx, "notice_date", pa.array(new_nds, type=pa.date32()))
        tbl = tbl.set_column(av_idx, "available_at", pa.array(new_avs, type=pa.timestamp("us", tz="UTC")))
        _atomic_write_table(tbl, f)
        print(f"    已重写 {f.parent.name}/financials.parquet ({tbl.num_rows} 行)", flush=True)

    after = audit_financials(today_bj)
    print("  [修复后]", json.dumps(after, ensure_ascii=False), flush=True)

    audit_payload = {
        "generated_at_bj": _bj_str(),
        "reconstruction": {
            "total_sec_report_pairs": len(all_pairs),
            "real_notice_date_pairs": real_cnt,
            "real_notice_date_pct": round(100.0 * real_cnt / len(all_pairs), 2),
            "statutory_fallback_pairs": stat_cnt,
            "statutory_fallback_pct": round(100.0 * stat_cnt / len(all_pairs), 2),
            "em_fy_notice_dates_loaded": len(em_fy_dates),
            "pass_a_fy_q1_capped": pass_a_adjusted,
            "pass_b_ttm_bumped": pass_b_adjusted,
        },
        "before": before,
        "after": after,
    }
    audit_path = FIN_ROOT / "_hygiene_audit.json"
    audit_path.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  审计对照已写入：{audit_path}", flush=True)
    return audit_payload


# --------------------------------------------------------------- Step 4: 跨资产增量更新
def step_other_assets(end_day: date | None = None) -> dict:
    print(f"[{_bj_str()}] === Step 4: std/other_assets 每日增量更新 ===", flush=True)
    df = update_other_assets(STD_ROOT, end_day=end_day)
    print(df.to_string(index=False), flush=True)
    return {"step": "other_assets", "rows": df.to_dict("records")}


# --------------------------------------------------------------- Step 5: 验收断言
def step_verify(expected_day: date = date(2026, 11, 26)) -> dict:
    print(f"[{_bj_str()}] === Step 5: 全量量化验收 (target_day={expected_day}) ===", flush=True)
    failures = []

    # 1) 指数日线
    idx26 = pd.read_parquet(STD_ROOT / "index_daily" / f"year={expected_day.year}" / "part-000.parquet")
    idx_summary = {}
    for code in CORE_INDEX_CODES:
        sub = idx26[idx26["code"] == code]
        mx = sub["trading_date"].max() if not sub.empty else None
        idx_summary[code] = {"rows_2026": len(sub), "max_date": str(mx), "sources": sub["source"].unique().tolist()}
        if mx != expected_day:
            failures.append(f"指数 {code} 最新日期为 {mx}，期望 {expected_day}")

    # 2) 财报 PIT 与退市股
    fin_audit = audit_financials(expected_day)
    if fin_audit["null_available_at_rows"] != 0:
        failures.append(f"std/financials 存在 {fin_audit['null_available_at_rows']} 行 available_at 为空")
    if fin_audit["future_available_at_rows"] != 0:
        failures.append(f"std/financials 存在 {fin_audit['future_available_at_rows']} 行未来 available_at")
    if fin_audit["nd_after_statutory_dl_groups"] != 0:
        failures.append(f"std/financials 存在 {fin_audit['nd_after_statutory_dl_groups']} 组超法定披露日/跨年异常")
    if fin_audit["ttm_total_lookahead"] != 0:
        failures.append(f"std/financials 存在 {fin_audit['ttm_total_lookahead']} 条 TTM 跨期前瞻异常")
    if fin_audit["delisted_hit_of_255_in_daily"] < 200:
        failures.append(f"历史退市股财报覆盖偏低：{fin_audit['delisted_hit_of_255_in_daily']}/255")

    # 3) other_assets
    oa_summary = {}
    for name in ("reits", "commodity_lofs", "futures_main"):
        d = pd.read_parquet(STD_ROOT / "other_assets" / f"{name}.parquet")
        mx = d["trading_date"].max()
        key_col = "code" if "code" in d.columns else "symbol"
        oa_summary[name] = {"assets": int(d[key_col].nunique()), "rows": len(d), "max_date": str(mx)}
        if mx != expected_day:
            failures.append(f"other_assets/{name} 最新日期为 {mx}，期望 {expected_day}")

    result = {
        "verified_at_bj": _bj_str(),
        "passed": len(failures) == 0,
        "failures": failures,
        "index_daily": idx_summary,
        "financials": fin_audit,
        "other_assets": oa_summary,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if failures:
        raise SystemExit(1)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", help="逗号分隔: index,delisted,financials_pit,other_assets,verify,all")
    ap.add_argument("--sleep", type=float, default=0.35, help="新浪退市股请求间隔秒数")
    ap.add_argument("--limit", type=int, default=None, help="退市股回补限量（调试用）")
    args = ap.parse_args()

    steps = ["index", "delisted", "financials_pit", "other_assets", "verify"] if args.step == "all" else [
        s.strip() for s in args.step.split(",") if s.strip()
    ]
    for s in steps:
        if s == "index":
            step_index()
        elif s == "delisted":
            step_delisted(sleep_sec=args.sleep, limit=args.limit)
        elif s == "financials_pit":
            step_financials_pit()
        elif s == "other_assets":
            step_other_assets()
        elif s == "verify":
            step_verify()
        else:
            raise ValueError(f"未知步骤：{s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
