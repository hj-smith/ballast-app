"""财报三表、分资产科目映射与可见版本（FIN-1、FIN-2）。

CURRENT_TABLE 仅证明本次聚合表内容；历史查询属假设情景。公告日之后第 1 个交易日
收盘前观察到的值标 OBSERVED_AT_PUBLICATION（FIN-2）。OBSERVED_CHANGE
从实际观察时刻起生效。UPDATE_DATE 原样保存，绝不作为公开时间证据。
"""
from __future__ import annotations

from collections.abc import Collection
import gc
import json
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import akshare as ak
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from invest.platform.persistence.files import write_parquet
from invest.modules.data.securities import universe
from invest.platform.calendar import available_at, next_trading_day, session_close_utc
from invest.platform.persistence.raw import write_http_bytes, write_sdk_frame
from invest.platform.runtime.paths import BUSINESS_DB, RAW_ROOT, SEED_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
FINANCIALS_ROOT = STD_ROOT / "financials"
FIELD_MAPPING_PATH = SEED_ROOT / "财报科目映射.csv"
EM_URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
STATEMENTS = {"balance": "资产负债表", "income": "利润表", "cashflow": "现金流量表"}
PREFIX = {"GENERIC": "G", "BANK": "B", "INSURER": "I"}
KEY = ["security_id", "report_date", "statement", "std_item", "source"]
COLUMNS = [*KEY, "scope", "asset_class", "value", "unit", "source_field", "source_value",
           "notice_date", "available_at", "version_seen_at", "pit_evidence", "raw_ref",
           "source_update_date", "source_report_type", "classification_ref", "is_derived",
           "accounting_standard", "selection_basis"]
STANDARD_PRIORITY = {
    "CAS": 0,
    "CAS_SOURCE_DIFF": 1,
    "CAS_RESTATED": 2,
    "UNKNOWN": 3,
    "IFRS": 4,
}
_last_em = 0.0


def field_mapping() -> pd.DataFrame:
    """唯一维度含资产类型；+ 是逐分项加减，| 是按顺序取非空候选。"""
    return pd.read_csv(FIELD_MAPPING_PATH, dtype=str, keep_default_na=False)


def _date(value) -> date | None:
    if value is None or pd.isna(value) or str(value) in ("", "--", "nan", "None"):
        return None
    text = str(value)
    return datetime.strptime(text[:8], "%Y%m%d").date() if text[:8].isdigit() else pd.Timestamp(text).date()


def _number(value) -> Decimal | None:
    if value is None or pd.isna(value) or str(value).strip() in ("", "--", "nan", "None"):
        return None
    return Decimal(str(value).replace(",", ""))


def _pick(row: dict, expression: str) -> tuple[Decimal | None, dict]:
    """每项必须有值才加总；缺数不补零。候选字段保留所选原值。"""
    originals = {}
    total = Decimal(0)
    for term in expression.split("+"):
        direction = -1 if term.startswith("-") else 1
        term = term.lstrip("-")
        selected = None
        for candidate in term.split("|"):
            raw_value = row.get(candidate)
            originals[candidate] = raw_value
            number = _number(raw_value)
            if number is not None:
                selected = number
                break
        if selected is None:
            return None, originals
        total += direction * selected
    return total, originals


def evidence_at(exchange: str, notice_date: date | None, version_seen_at: datetime) -> str:
    """公告后 1 个交易日内抓到的值才算当时已公开的证据；公告日缺则不猜。"""
    if notice_date is None:
        return "CURRENT_TABLE"
    deadline = session_close_utc(exchange, next_trading_day(exchange, notice_date))
    return "OBSERVED_AT_PUBLICATION" if version_seen_at <= deadline else "CURRENT_TABLE"


def normalize_financials(frame: pd.DataFrame, security_id: str, exchange: str,
                         asset_class: str, source: str, statement: str, raw_ref: str,
                         version_seen_at: datetime, classification_ref: str = "") -> pd.DataFrame:
    """只映射种子中的已核科目；全部原返回由 raw_ref 引用，缺值仍保留。"""
    mapping = field_mapping()
    mapping = mapping[(mapping.asset_class == asset_class) & (mapping.source == source)
                      & (mapping.statement == statement)]
    output = []
    for row in frame.to_dict("records"):
        period = _date(row.get("报告日") if source == "sina" else row.get("REPORT_DATE"))
        if period is None or period < date(2015, 1, 1):
            continue
        notice = _date(row.get("公告日期") if source == "sina" else row.get("NOTICE_DATE"))
        for entry in mapping.to_dict("records"):
            value, originals = _pick(row, entry["source_field"])
            if value is not None:
                value *= Decimal(entry["sign"]) * Decimal(entry["scale"])
            output.append({
                "security_id": security_id, "report_date": period, "statement": statement,
                "std_item": entry["std_item"], "source": source, "scope": "合并",
                "asset_class": asset_class, "value": value, "unit": entry["unit"],
                "source_field": entry["source_field"],
                "source_value": json.dumps(originals, ensure_ascii=False, default=str),
                "notice_date": notice,
                "available_at": None if notice is None else available_at(exchange, notice),
                "version_seen_at": version_seen_at,
                "pit_evidence": evidence_at(exchange, notice, version_seen_at),
                "raw_ref": raw_ref,
                "source_update_date": row.get("更新日期" if source == "sina" else "UPDATE_DATE"),
                "source_report_type": row.get("类型" if source == "sina" else "REPORT_TYPE"),
                "classification_ref": classification_ref, "is_derived": "+" in entry["source_field"],
                "accounting_standard": "CAS",
                "selection_basis": f"CAS;{'新浪A股原表' if source == 'sina' else '东财F10原表'}",
            })
    return pd.DataFrame(output, columns=COLUMNS)


def _ensure_standard_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    out = frame.copy()
    if "accounting_standard" not in out.columns:
        out["accounting_standard"] = "CAS"
    else:
        out["accounting_standard"] = out["accounting_standard"].fillna("CAS")
    if "selection_basis" not in out.columns:
        out["selection_basis"] = ""
    else:
        out["selection_basis"] = out["selection_basis"].fillna("")
    return out


def load_financials(
    security_id: str | None = None,
    root: Path | None = None,
    *,
    security_ids: Collection[str] | None = None,
    years: Collection[int] | None = None,
) -> pd.DataFrame:
    base = root or FINANCIALS_ROOT
    if years is not None:
        files = []
        for year in sorted({int(y) for y in years}):
            files.extend(sorted((base / f"year={year}").glob("*.parquet")))
    else:
        files = sorted(base.glob("year=*/*.parquet"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    if security_ids is not None:
        ids = sorted({str(sid) for sid in security_ids if sid})
        if not ids:
            return pd.DataFrame(columns=COLUMNS)
        filters = [("security_id", "in", ids)]
    elif security_id is not None:
        filters = [("security_id", "=", security_id)]
    else:
        filters = None
    frames = []
    for path in files:
        tbl = pq.read_table(path, filters=filters, partitioning=None)
        if tbl.num_rows > 0:
            frames.append(tbl.to_pandas())
    if not frames:
        pa.default_memory_pool().release_unused()
        return pd.DataFrame(columns=COLUMNS)
    result = _ensure_standard_columns(pd.concat(frames, ignore_index=True).reset_index(drop=True))
    del frames
    pa.default_memory_pool().release_unused()
    return result


def _frame_to_financials_arrow(part: pd.DataFrame, target_schema: pa.Schema | None = None) -> pa.Table:
    """将待追加的少量财报 DataFrame 转为与既有分区兼容的 PyArrow Table。"""
    clean = _ensure_standard_columns(part)[COLUMNS].copy()
    table = pa.Table.from_pandas(clean, preserve_index=False)
    position = table.schema.get_field_index("value")
    values = pa.array(clean["value"].tolist(), type=pa.decimal128(38, 18))
    table = table.set_column(position, "value", values)
    if target_schema is not None:
        cols = []
        for field in target_schema:
            if field.name in table.column_names:
                col = table.column(field.name)
                if col.type != field.type:
                    col = col.cast(field.type)
                cols.append(col)
            elif field.name == "accounting_standard":
                cols.append(pa.array(["CAS"] * table.num_rows, type=field.type))
            elif field.name == "selection_basis":
                cols.append(pa.array([""] * table.num_rows, type=field.type))
            else:
                cols.append(pa.nulls(table.num_rows, type=field.type))
        table = pa.Table.from_arrays(cols, schema=target_schema)
    return table


def _align_legacy_arrow(table: pa.Table) -> pa.Table:
    """补齐历史分区可能缺少的标准列（纯 Arrow 列操作，不转 Pandas）。"""
    if "accounting_standard" not in table.column_names:
        table = table.append_column("accounting_standard", pa.array(["CAS"] * table.num_rows, type=pa.large_string()))
    if "selection_basis" not in table.column_names:
        table = table.append_column("selection_basis", pa.array([""] * table.num_rows, type=pa.large_string()))
    return table.select(COLUMNS)


def ingest_financials(frame: pd.DataFrame, root: Path | None = None, *, batch_size: int = 500) -> int:
    """按业务键比较最新值；相同不新增，变化追加，旧版本完整保留。

    仅按待入库证券集合（分批）谓词下推读取历史对比，写盘时逐年分区纯 Arrow 追加，
    避免加载全市场 900+ 万行财报引发数十 GB 内存膨胀。
    """
    root = root or FINANCIALS_ROOT
    frame = _ensure_standard_columns(frame)
    if frame.empty:
        return 0

    target_ids = sorted({str(sid) for sid in frame["security_id"].dropna().unique().tolist() if sid})
    added: list[dict] = []

    for start in range(0, len(target_ids), max(1, int(batch_size))):
        batch_ids = target_ids[start:start + max(1, int(batch_size))]
        sub = frame[frame["security_id"].isin(batch_ids)]
        previous = load_financials(security_ids=batch_ids, root=root)
        latest: dict[tuple, dict] = {}
        if not previous.empty:
            for row in previous.sort_values("version_seen_at").to_dict("records"):
                latest[tuple(row[k] for k in KEY)] = row
        for row in sub.sort_values("version_seen_at").to_dict("records"):
            key = tuple(row[k] for k in KEY)
            old = latest.get(key)
            if old is not None and old["value"] == row["value"]:
                continue
            row = dict(row)
            if old is not None:
                row["pit_evidence"] = "OBSERVED_CHANGE"
                # 当前观察是新内容已存在的最早证据，公告日期不证明更正时间。
                row["available_at"] = max(row["version_seen_at"], row["available_at"] or row["version_seen_at"])
            added.append(row)
            latest[key] = row
        del previous, latest

    if not added:
        return 0

    added_df = _ensure_standard_columns(pd.DataFrame(added, columns=COLUMNS))
    added_years = sorted({d.year for d in added_df["report_date"]})
    for year in added_years:
        part = added_df[added_df["report_date"].map(lambda d: d.year) == year][COLUMNS]
        folder = root / f"year={year}"
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / "financials.parquet"
        existing_files = sorted(folder.glob("*.parquet"))
        if existing_files:
            old_tables = [_align_legacy_arrow(pq.read_table(p, partitioning=None)) for p in existing_files]
            old_table = old_tables[0] if len(old_tables) == 1 else pa.concat_tables(old_tables, promote_options="default")
            new_table = _frame_to_financials_arrow(part, target_schema=old_table.schema)
            combined = pa.concat_tables([old_table, new_table], promote_options="default")
            write_parquet(combined, out_path)
            del old_tables, old_table, new_table, combined
        else:
            new_table = _frame_to_financials_arrow(part)
            write_parquet(new_table, out_path)
            del new_table
        gc.collect()
    return len(added)


def _visible(frame: pd.DataFrame, as_of: datetime, include_current_table: bool = True) -> pd.DataFrame:
    if frame.empty:
        return frame
    visible = frame[frame.available_at.notna() & (frame.available_at <= as_of)]
    # 首次回补允许按历史公告查询（显式假设），后续版本受观察时刻约束。
    if include_current_table:
        visible = visible[(visible.pit_evidence == "CURRENT_TABLE") | (visible.version_seen_at <= as_of)]
    else:
        visible = visible[visible.version_seen_at <= as_of]
    return visible.sort_values("version_seen_at").drop_duplicates(KEY, keep="last")


def select_cross_section_values(
    frame: pd.DataFrame,
    as_of: datetime | None = None,
    *,
    prefer_standard: str = "CAS",
    include_current_table: bool = True,
) -> pd.DataFrame:
    """权威统一财报截面选值函数（供实时扫描、历史回测与个股查询共用）。

    确定性选值顺序（严禁依赖跨源抓取时间 version_seen_at 先后）：
    1) 会计准则优先级：优先 CAS，排除/垫后 IFRS 与事后跨期重述 (CAS_RESTATED)；
    2) 数据源权威：同一准则下 A 股财报优先新浪原表 (sina)，其次东财 (eastmoney)；
    3) 同源内版本：按 available_at DESC, version_seen_at DESC 取截至 as_of 最新已公开版本。
    """
    if frame.empty:
        return frame
    work = _ensure_standard_columns(frame)
    if as_of is not None:
        work = _visible(work, as_of, include_current_table=include_current_table)
    if work.empty:
        return work
    std_prio = dict(STANDARD_PRIORITY)
    if prefer_standard in std_prio:
        std_prio[prefer_standard] = -1
    work = work.copy()
    work["_std_rank"] = work["accounting_standard"].map(lambda s: std_prio.get(str(s), 3))
    work["_src_rank"] = (work["source"] != "sina").astype(int)
    work = work.sort_values(
        ["_std_rank", "_src_rank", "available_at", "version_seen_at"],
        ascending=[True, True, False, False],
    )
    selected = work.drop_duplicates(["security_id", "report_date", "statement", "std_item"], keep="first")
    return selected.drop(columns=["_std_rank", "_src_rank"]).reset_index(drop=True)


def _result(rows: pd.DataFrame, as_of: datetime, mode: str, prefer_standard: str = "CAS") -> dict | None:
    if rows.empty:
        return None
    rows = _ensure_standard_columns(rows)
    all_records = rows.to_dict("records")
    # 存在中国会计准则 CAS 记录时，排除 IFRS 等不同会计准则行以免跨准则混比（如中国人寿 2022）。
    non_ifrs = [r for r in all_records if r.get("accounting_standard", "CAS") != "IFRS"]
    records = non_ifrs if non_ifrs else all_records
    records.sort(key=lambda r: (
        STANDARD_PRIORITY.get(str(r.get("accounting_standard", "CAS")), 3),
        r["source"] != "sina",
        r["source"],
    ))
    present = [r for r in records if r["value"] is not None]
    chosen = present[0] if present else records[0]
    values = [r["value"] for r in present]
    # 金额按源的“分”精度核对，不能用相对阈值把万亿元科目的数元差异放过。
    tolerance = {"元": Decimal("0.005"), "元/股": Decimal("1e-12"),
                 "比例": Decimal("1e-14")}[chosen["unit"]]
    same = all(abs(v - values[0]) <= tolerance for v in values[1:])
    status = "MISSING" if not present else "SINGLE_SOURCE" if len(present) == 1 else "MATCH" if same else "MISMATCH"
    output = dict(chosen)
    output.update(
        status=status,
        sources=all_records,
        mode=mode,
        accounting_standard=chosen.get("accounting_standard", "CAS"),
        selection_basis=chosen.get("selection_basis", ""),
    )
    if mode == "strict" and status == "MISMATCH":
        output["value"] = None
    output["pit_evidence"] = ("CURRENT_TABLE" if any(r["pit_evidence"] == "CURRENT_TABLE" for r in present)
                              else chosen["pit_evidence"])
    current_only = output["pit_evidence"] == "CURRENT_TABLE"
    historical = as_of < max(r["version_seen_at"] for r in records)
    output["usage"] = "HYPOTHETICAL_HISTORY" if current_only and historical else "CURRENT_RESEARCH"
    output["formal_history_eligible"] = not current_only and status in ("MATCH", "SINGLE_SOURCE")
    return output


def statement_asof(security_id: str, std_item: str, report_date: date,
                   as_of: datetime, mode: str, prefer_standard: str = "CAS") -> dict | None:
    """research 按会计准则(CAS优先)与主源选值；strict 要求同准则同值。CURRENT_TABLE 历史仅是假设情景。"""
    frame = load_financials(security_id)
    rows = frame[(frame.std_item == std_item) & (frame.report_date == report_date)]
    return _result(_visible(rows, as_of), as_of, mode, prefer_standard=prefer_standard)


def ttm(security_id: str, std_item: str, as_of: datetime) -> dict | None:
    """YTD + 去年全年 - 去年同期。全部分量同一来源/合并范围，缺一项返回缺失。"""
    frame = _visible(load_financials(security_id), as_of)
    frame = frame[(frame.std_item == std_item) & frame.value.notna()]
    if frame.empty:
        return None
    period = max(frame.report_date)
    statement = frame.iloc[0].statement
    if statement not in ("income", "cashflow"):
        return {"value": None, "status": "NOT_APPLICABLE", "report_date": period, "inputs": []}
    periods = [period] if period.month == 12 else [period, date(period.year - 1, 12, 31),
                                                  date(period.year - 1, period.month, period.day)]
    inputs = [statement_asof(security_id, std_item, p, as_of, "research") for p in periods]
    candidates = frame[frame.report_date.isin(periods)]
    if "accounting_standard" in candidates.columns:
        cas_cands = candidates[candidates["accounting_standard"] != "IFRS"]
        if not cas_cands.empty:
            candidates = cas_cands
    common = [s for s in ("sina", "eastmoney") if set(candidates[candidates.source == s].report_date) == set(periods)]
    if not common:
        return {"value": None, "status": "MISSING_COMPARABLE_INPUTS", "report_date": period, "inputs": inputs}
    source = common[0]
    rows = [candidates[(candidates.source == source) & (candidates.report_date == p)].iloc[0].to_dict()
            for p in periods]
    value = rows[0]["value"] if len(rows) == 1 else rows[0]["value"] + rows[1]["value"] - rows[2]["value"]
    return {"value": value, "status": "OK", "report_date": period, "source": source,
            "unit": rows[0]["unit"], "inputs": rows,
            "accounting_standard": rows[0].get("accounting_standard", "CAS"),
            "pit_evidence": [r["pit_evidence"] for r in rows],
            "comparability": "SAME_SOURCE_SCOPE_YTD;会计政策修订仍需原报告核对",
            "formal_history_eligible": all(r["pit_evidence"] != "CURRENT_TABLE" for r in rows)}


def financial_asset_classes() -> dict[str, tuple[str, str]]:
    """申万研究官方发布：801780 银行、801194 保险Ⅱ（当前映射类别，不冒充历史分类）。"""
    result = {}
    for symbol, asset_class in (("801780", "BANK"), ("801194", "INSURER")):
        files = sorted((RAW_ROOT / "sw" / "financial_classification").rglob("*.parquet"))
        matches = [p for p in files if json.loads(p.with_suffix(".parquet.meta.json").read_text(encoding="utf-8"))["params"]["symbol"] == symbol]
        if matches:
            path = matches[-1]
            frame = pd.read_parquet(path)
        else:
            frame = ak.index_component_sw(symbol=symbol)
            path = write_sdk_frame("sw", "financial_classification", {"symbol": symbol}, frame)
            time.sleep(1.2)
        for code in frame["证券代码"]:
            result[str(code).zfill(6)] = (asset_class, f"申万官方:{symbol}:{path}")
    return result


def financial_sample(extra: int = 100) -> pd.DataFrame:
    """指定篮子 + 真实持仓 + 另取分层100只，分层按板块及银行/保险。ETF 无公司三表。"""
    today = datetime.now(BJ).date()
    stocks = universe(today)
    classes = financial_asset_classes()
    stocks["asset_class"] = stocks.code.map(lambda c: classes.get(c, ("GENERIC", ""))[0])
    stocks["classification_ref"] = stocks.code.map(lambda c: classes.get(c, ("GENERIC", "申万银行/保险官方成分之外;工商映射"))[1])
    with sqlite3.connect(BUSINESS_DB) as conn:
        holdings = {r[0] for r in conn.execute("SELECT DISTINCT security_id FROM ledger_position_lot WHERE qty_remaining>0")}
    basket = {"600036", "600941", "600019", "002643", "300054"}
    fixed = stocks[stocks.code.isin(basket) | stocks.security_id.isin(holdings)]
    pool = stocks[~stocks.security_id.isin(fixed.security_id)].sort_values("code")
    # 各板块至少15只，银行/保险各取几只，其余按板块等距抽样。
    groups = list(pool.groupby(["board", "asset_class"], sort=True))
    selected = []
    remaining = extra
    for index, (_, group) in enumerate(groups):
        count = min(len(group), remaining // (len(groups) - index))
        positions = [i * len(group) // count for i in range(count)]
        selected.append(group.iloc[positions])
        remaining -= count
    return pd.concat([fixed, *selected], ignore_index=True).drop_duplicates("security_id")


def fetch_sina_financials(security: dict) -> pd.DataFrame:
    frames = []
    stock = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}[security["exchange"]] + security["code"]
    for statement, symbol in STATEMENTS.items():
        params = {"stock": stock, "symbol": symbol}
        frame = ak.stock_financial_report_sina(**params)
        seen = datetime.now(timezone.utc)
        raw_ref = str(write_sdk_frame("sina", "stock_financial_report_sina", params, frame))
        frames.append(normalize_financials(frame, security["security_id"], security["exchange"],
                                          security["asset_class"], "sina", statement, raw_ref, seen,
                                          security["classification_ref"]))
        time.sleep(1.2)
    return pd.concat(frames, ignore_index=True)


def fetch_em_financials(securities: pd.DataFrame) -> pd.DataFrame:
    """同资产类别合并 SECUCODE 筛选、逐页串行，东财请求结束后至少6秒再请求。"""
    global _last_em
    frames = []
    for asset_class, group in securities.groupby("asset_class", sort=True):
        suffix = {"SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}
        lookup = {f'{r["code"]}.{suffix[r["exchange"]]}': r for r in group.to_dict("records")}
        reports = {st: f"RPT_F10_FINANCE_{'G' if st == 'income' else PREFIX[asset_class]}{st.upper()}"
                   for st in STATEMENTS}
        if asset_class == "BANK":
            reports["indicators"] = "RPT_F10_FINANCE_MAINFINADATA"
        for statement, report in reports.items():
            page, pages = 1, 1
            while page <= pages:
                codes = ",".join(f'"{c}"' for c in lookup)
                params = {"reportName": report, "columns": "ALL", "quoteColumns": "",
                          "filter": f"(SECUCODE in ({codes}))", "pageNumber": str(page),
                          "pageSize": "500", "sortTypes": "-1", "sortColumns": "REPORT_DATE",
                          "source": "HSF10", "client": "PC"}
                time.sleep(max(0, 6.0 - (time.monotonic() - _last_em)))
                requested = datetime.now(timezone.utc)
                response = requests.get(EM_URL, params=params, timeout=90)
                _last_em = time.monotonic()
                ref = str(write_http_bytes("eastmoney", report, EM_URL, params, response.content,
                                           requested, response.status_code))
                response.raise_for_status()
                payload = json.loads(response.text, parse_float=Decimal)
                # 不重试、不换源掩盖限流：原始响应已落盘，无正常result时直接报原文。
                if not payload["success"]:
                    raise RuntimeError(response.text)
                data = pd.DataFrame(payload["result"]["data"])
                pages = payload["result"]["pages"]
                seen = datetime.now(timezone.utc)
                for secucode, part in data.groupby("SECUCODE", sort=False):
                    security = lookup[secucode]
                    frames.append(normalize_financials(part, security["security_id"], security["exchange"],
                                                      asset_class, "eastmoney", statement, ref, seen,
                                                      security["classification_ref"]))
                print(f"东财 {report} 第{page}/{pages}页 原始{len(data)}行", flush=True)
                page += 1
    return pd.concat(frames, ignore_index=True)


def probe_revision_fields() -> list[dict]:
    """探测原始完整返回的报告类型、调整/重述字段；取值原文而非猜测语义。"""
    output = []
    for source, pattern in (("sina", "stock_financial_report_sina/**/*.parquet"),
                            ("eastmoney", "RPT_F10_FINANCE_*/**/*.bin")):
        for path in sorted((RAW_ROOT / source).glob(pattern)):
            if source == "sina":
                frame = pd.read_parquet(path)
            else:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not payload.get("result"):
                    continue
                frame = pd.DataFrame(payload["result"]["data"])
            for field in frame.columns:
                if any(token in field.upper() for token in ("调整", "重述", "更正", "类型", "REPORT_TYPE", "ADJUST", "RESTAT", "CORRECT", "REPORT_DATE_NAME", "DATA_TYPE")):
                    output.append({"source": source, "field": field,
                                   "values": frame[field].dropna().astype(str).unique().tolist()[:12],
                                   "raw_ref": str(path)})
    return output


def restandardize_financials() -> int:
    """从业务std引用的raw补入新科目；已有业务键连同缺值和版本均不改。

    不联网。沿用原采集的观察时刻与分类，多个raw提供同一新键时取最后观察，
    不因映射扩展给已有科目生出版本；模拟验收raw不在业务引用中，不参与回补。
    """
    previous = load_financials()
    mapping = field_mapping()
    existing_keys = set(map(tuple, previous[KEY].itertuples(index=False, name=None)))
    added = []
    for (security_id, source, statement, raw_ref), rows in previous.groupby(
            ["security_id", "source", "statement", "raw_ref"], sort=False):
        path = Path(raw_ref)
        if source == "sina":
            raw = pd.read_parquet(path)
            period_field = "报告日"
        else:
            payload = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
            raw = pd.DataFrame(payload["result"]["data"])
            # 一个东财raw含多只证券；已有行的原字段值不用于反推证券身份。
            with sqlite3.connect(BUSINESS_DB) as conn:
                code = conn.execute("SELECT code FROM security_identifier WHERE security_id=?",
                                    (security_id,)).fetchone()[0]
            raw = raw[raw.SECURITY_CODE == code]
            period_field = "REPORT_DATE"
        originals = {_date(r[period_field]): r for r in raw.to_dict("records")}
        entries = mapping[(mapping.asset_class == rows.iloc[0].asset_class)
                          & (mapping.source == source) & (mapping.statement == statement)]
        templates = rows.sort_values("version_seen_at").drop_duplicates("report_date", keep="last")
        for template in templates.to_dict("records"):
            for entry in entries.to_dict("records"):
                key = (security_id, template["report_date"], statement, entry["std_item"], source)
                if key in existing_keys:
                    continue
                value, source_values = _pick(originals[template["report_date"]], entry["source_field"])
                if value is not None:
                    value *= Decimal(entry["sign"]) * Decimal(entry["scale"])
                # 时点、版本、分类与raw引用沿用该次原采集；只计算新科目。
                row = dict(template)
                row.update(std_item=entry["std_item"], value=value, unit=entry["unit"],
                           source_field=entry["source_field"],
                           source_value=json.dumps(source_values, ensure_ascii=False, default=str),
                           pit_evidence="CURRENT_TABLE", is_derived="+" in entry["source_field"])
                added.append(row)
    frame = pd.DataFrame(added, columns=COLUMNS)
    frame = frame.sort_values("version_seen_at").drop_duplicates(KEY, keep="last")
    return ingest_financials(frame)


def current_shares(security_id: str, as_of: datetime) -> dict | None:
    """截至as_of已采集的最新腾讯快照总股数（含H股），单位股。

    读取每日作业spot_quotes_http的第73项原始股数，不以市值/股价反推，
    不以股本金额代替。quote_at是行情日期，fetched_at是实际观察时刻；
    当前快照不冒充历史股本变更表。没有当时已保存的快照返回None。
    """
    import re

    securities = universe(as_of.astimezone(BJ).date()).set_index("security_id")
    security = securities.loc[security_id]
    symbol = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}[security.exchange] + security.code
    paths = sorted((RAW_ROOT / "tencent" / "spot_quotes_http").rglob("*.bin"), reverse=True)
    for path in paths:
        meta = json.loads(path.with_suffix(".bin.meta.json").read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(meta["fetched_at"])
        if fetched_at > as_of:
            continue
        content = path.read_bytes().decode("gb18030")
        match = re.search(r'v_' + symbol + r'="([^"]*)"', content)
        if match is None:
            continue
        fields = match[1].split("~")
        quote_at = datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=BJ)
        if quote_at > as_of:
            continue
        shares = _number(fields[73])
        return {"security_id": security_id, "value": shares, "unit": "股",
                "source": "tencent", "source_field": "quote[73]", "source_value": fields[73],
                "date": quote_at.date(), "quote_at": quote_at, "fetched_at": fetched_at,
                "raw_ref": str(path), "scope": "公司全部普通股（含H股）",
                "status": "MISSING" if shares is None else "OK"}
    return None
