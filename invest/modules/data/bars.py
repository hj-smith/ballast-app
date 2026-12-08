"""日线三源入库与体检。

依据《本地数据库_设计草案_掌门审阅》补充裁决与《实现约定》：
- std `数据/std/daily_bars/year=YYYY/part-000.parquet` 只放新浪那一路（主值），列
  security_id、trading_date、open、high、low、close（不复权，元）、volume（股/份）、
  amount（元）、source、fetched_at（UTC）。同一 security_id + trading_date 以新的一次为准。
- 腾讯、通达信只进对账表 `数据/std/daily_bars_check/year=YYYY/part-000.parquet`，
  长表：security_id、trading_date、field、sina、tencent、tdx、agree。
- 复权因子另存 `数据/std/adj_factor/`（新浪 hfq-factor 原样），本卡不做复权计算。
- 体检只标问题，不改数据、不删行。
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from invest.platform.persistence.files import write_parquet
from invest.modules.data.securities import get_security
from invest.platform.calendar import trading_days_between
from invest.platform.marketdata import sina, tdx, tencent
from invest.platform.runtime.paths import STD_ROOT

BJ = timezone(timedelta(hours=8))
DAILY_ROOT = STD_ROOT / "daily_bars"
CHECK_ROOT = STD_ROOT / "daily_bars_check"
ADJ_FACTOR_ROOT = STD_ROOT / "adj_factor"
LISTED_FUND_DAILY = {"LOF": "commodity_lofs", "REIT": "reits"}
PART_NAME = "part-000.parquet"

DAILY_COLUMNS = [
    "security_id", "trading_date", "open", "high", "low", "close",
    "volume", "amount", "source", "fetched_at",
]
CHECK_COLUMNS = ["security_id", "trading_date", "field", "sina", "tencent", "tdx", "agree"]
ADJ_FACTOR_COLUMNS = ["security_id", "trading_date", "hfq_factor", "source", "fetched_at"]
ISSUE_COLUMNS = ["security_id", "trading_date", "issue", "detail"]

ADAPTERS = (sina, tencent, tdx)
SOURCES = tuple(adapter.SOURCE for adapter in ADAPTERS)
CHECK_FIELDS = ["open", "high", "low", "close", "volume", "amount"]
# 一致率判据照《通达信连通与三源对账》：价格 |Δ|≤0.001 元，成交量 Δ≤100 股，成交额相对差 ≤1e-6；
# 成交额再加 100 元底数：腾讯成交额按百元取整（如 37878148 → 37878100）、通达信协议按 float32 传，
# 小额成交日（百万级）光靠相对差会被百元取整顶出去。
PRICE_TOLERANCE = 0.001
VOLUME_TOLERANCE = 100
AMOUNT_REL_TOLERANCE = 1e-6
AMOUNT_ROUNDING = 100.0


def _partition_paths(root: Path, start: date, end: date) -> list[Path]:
    return [
        root / f"year={year}" / PART_NAME
        for year in range(start.year, end.year + 1)
        if (root / f"year={year}" / PART_NAME).exists()
    ]


def _write_partition(root: Path, frame: pd.DataFrame, key_columns: list[str]) -> None:
    """按 trading_date 的年份落分区；同一业务键以这次写入为准，不重复。"""
    years = frame["trading_date"].map(lambda d: d.year)
    for year in sorted(years.unique()):
        part = frame[years == year]
        path = root / f"year={year}" / PART_NAME
        if path.exists():
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
        part = (
            part.drop_duplicates(subset=key_columns, keep="last")
            .sort_values(key_columns)
            .reset_index(drop=True)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(part, path)


def _read_partitions(root: Path, start: date, end: date, filters=None) -> pd.DataFrame:
    paths = _partition_paths(root, start, end)
    if not paths:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path, filters=filters) for path in paths], ignore_index=True)


def _agree(field: str, values: tuple) -> bool:
    """三源都有值、且最大值与最小值之差在判据内才算一致；缺一方不算一致。"""
    if any(pd.isna(value) for value in values):
        return False
    low, high = min(values), max(values)
    if field == "volume":
        return high - low <= VOLUME_TOLERANCE
    if field == "amount":
        return high - low <= AMOUNT_REL_TOLERANCE * high + AMOUNT_ROUNDING
    return high - low <= PRICE_TOLERANCE


def _check_frame(security_id: str, by_source: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """一只证券的三源长表：每个交易日 × 每个字段一行。"""
    merged = None
    for source in SOURCES:
        part = by_source[source][["trading_date", *CHECK_FIELDS]].rename(
            columns={field: f"{source}_{field}" for field in CHECK_FIELDS}
        )
        merged = part if merged is None else merged.merge(part, on="trading_date", how="outer")

    blocks = []
    for field in CHECK_FIELDS:
        block = merged[["trading_date", *[f"{source}_{field}" for source in SOURCES]]].copy()
        block.columns = ["trading_date", *SOURCES]
        block.insert(0, "security_id", security_id)
        block.insert(2, "field", field)
        block["agree"] = [
            _agree(field, tuple(row)) for row in block[list(SOURCES)].itertuples(index=False)
        ]
        blocks.append(block.sort_values("trading_date"))
    return pd.concat(blocks, ignore_index=True)[CHECK_COLUMNS]


def ingest_daily(security_ids: list[str], start: date, end: date) -> dict:
    """三源取数 → 新浪写 std、三源写对账表、复权因子写 adj_factor，返回各来源成败与计数。"""
    fetched_at = datetime.now(timezone.utc)
    today = fetched_at.astimezone(BJ).date()
    securities = {security_id: get_security(security_id, today) for security_id in security_ids}

    frames: dict[str, dict[str, pd.DataFrame]] = {source: {} for source in SOURCES}
    sources = {
        source: {"ok": 0, "failed": 0, "errors": {}}
        for source in SOURCES
    }
    for adapter in ADAPTERS:
        for security_id in security_ids:
            security = securities[security_id]
            try:
                frames[adapter.SOURCE][security_id] = adapter.fetch_daily(
                    security_id, security["exchange"], security["code"],
                    security["instrument_type"], start, end,
                )
                sources[adapter.SOURCE]["ok"] += 1
            except Exception as error:  # 来源失败要原文报回，不中断其他标的/来源
                sources[adapter.SOURCE]["failed"] += 1
                sources[adapter.SOURCE]["errors"][security_id] = f"{type(error).__name__}: {error}"

    rows_written = 0
    for security_id, frame in frames[sina.SOURCE].items():
        rows_written += len(frame)
        _write_partition(DAILY_ROOT, frame, ["security_id", "trading_date"])

    adj_rows = 0
    adj_skipped = []
    for security_id in security_ids:
        security = securities[security_id]
        if security["instrument_type"] != "STOCK":
            adj_skipped.append(security_id)  # 新浪 hfq-factor 只有股票有
            continue
        factor = sina.fetch_adj_factor(security_id, security["exchange"], security["code"])
        adj_rows += len(factor)
        _write_partition(ADJ_FACTOR_ROOT, factor, ["security_id", "trading_date"])

    check_blocks = []
    check_skipped = []
    by_security = {}
    for security_id in security_ids:
        if any(security_id not in frames[source] for source in SOURCES):
            check_skipped.append(security_id)  # 三源不全，对不了账
            continue
        block = _check_frame(security_id, {s: frames[s][security_id] for s in SOURCES})
        by_security[security_id] = {
            "close_agree_rate": round(
                float(100.0 * block.loc[block["field"] == "close", "agree"].mean()), 2),
            "volume_agree_rate": round(
                float(100.0 * block.loc[block["field"] == "volume", "agree"].mean()), 2),
            "mismatch": int((~block["agree"]).sum()),
        }
        check_blocks.append(block)

    check = pd.concat(check_blocks, ignore_index=True) if check_blocks else pd.DataFrame(
        columns=CHECK_COLUMNS)
    check_rows = len(check)
    if check_blocks:
        _write_partition(CHECK_ROOT, check, ["security_id", "trading_date", "field"])

    return {
        "fetched_at": fetched_at.isoformat(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "sources": sources,
        "rows_written": rows_written,
        "adj_factor": {"rows": adj_rows, "skipped": adj_skipped},
        "check": {
            "rows": check_rows,
            "mismatch": int((~check["agree"]).sum()) if check_blocks else 0,
            "by_security": by_security,
            "skipped": check_skipped,
        },
    }


def load_daily(security_id: str, start: date, end: date) -> pd.DataFrame:
    """从 std 读一只证券 [start, end] 的日线，按交易日升序。全市场入库后按证券过滤下推到读文件。"""
    df = _read_partitions(DAILY_ROOT, start, end, filters=[("security_id", "==", security_id)])
    if df.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    keep = (
        (df["security_id"] == security_id)
        & (df["trading_date"] >= start)
        & (df["trading_date"] <= end)
    )
    return df[keep].sort_values("trading_date").reset_index(drop=True)[DAILY_COLUMNS]


def load_listed_fund_daily(security: dict, start: date, end: date) -> pd.DataFrame:
    """读取场内基金已采集的成交日线，沿用日线字段及实际价格。"""
    table = LISTED_FUND_DAILY[security["instrument_type"]]
    path = STD_ROOT / "other_assets" / f"{table}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=DAILY_COLUMNS)
    frame = pd.read_parquet(path, filters=[("code", "==", security["code"]),
                                          ("trading_date", ">=", start), ("trading_date", "<=", end)])
    return (frame.assign(security_id=security["security_id"])[DAILY_COLUMNS]
            .sort_values("trading_date").reset_index(drop=True))


def _ohlc_detail(row) -> str:
    inner_low = min(row.open, row.close)
    inner_high = max(row.open, row.close)
    parts = []
    if row.low > inner_low:
        parts.append(f"low {row.low} > min(open,close) {inner_low}")
    if inner_high > row.high:
        parts.append(f"max(open,close) {inner_high} > high {row.high}")
    return "; ".join(parts)


def health_check(security_ids: list[str], start: date, end: date) -> pd.DataFrame:
    """逐条列问题：OHLC 关系不成立、volume < 0、日历有而 std 无的日子、三源 close/volume 不一致。"""
    days = trading_days_between("SSE", start, end)
    check = _read_partitions(CHECK_ROOT, start, end)
    issues = []

    for security_id in security_ids:
        bars = load_daily(security_id, start, end)
        broken = bars[
            (bars["low"] > bars[["open", "close"]].min(axis=1))
            | (bars[["open", "close"]].max(axis=1) > bars["high"])
        ]
        for row in broken.itertuples():
            issues.append({
                "security_id": security_id,
                "trading_date": row.trading_date,
                "issue": "OHLC_RELATION",
                "detail": _ohlc_detail(row),
            })

        for row in bars[bars["volume"] < 0].itertuples():
            issues.append({
                "security_id": security_id,
                "trading_date": row.trading_date,
                "issue": "VOLUME_NEGATIVE",
                "detail": f"volume {row.volume}",
            })

        present = set(bars["trading_date"])
        for day in days:
            if day not in present:
                issues.append({
                    "security_id": security_id,
                    "trading_date": day,
                    "issue": "MISSING_BAR",
                    "detail": "交易日历有、std 无",
                })

        mine = check[
            (check["security_id"] == security_id) & check["field"].isin(["close", "volume"])
        ]
        for row in mine[~mine["agree"]].itertuples():
            issues.append({
                "security_id": security_id,
                "trading_date": row.trading_date,
                "issue": "SOURCE_DISAGREE",
                "detail": f"{row.field} sina={row.sina} tencent={row.tencent} tdx={row.tdx}",
            })

    if not issues:
        return pd.DataFrame(columns=ISSUE_COLUMNS)
    return (
        pd.DataFrame(issues, columns=ISSUE_COLUMNS)
        .sort_values(["security_id", "trading_date", "issue"])
        .reset_index(drop=True)
    )
