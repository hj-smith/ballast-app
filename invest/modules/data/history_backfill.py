"""DATA-1：全市场原价日线历史回补；已有业务键保留，原始响应落 raw。"""
from __future__ import annotations

import json
import time
from bisect import bisect_right
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from statistics import median

import pandas as pd

from .bars import (CHECK_ROOT, DAILY_COLUMNS, DAILY_ROOT, _agree,
                   _check_frame, _write_partition)
from .securities import universe
from invest.platform.persistence.files import write_parquet
from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.marketdata import sina, tdx, tencent
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import RAW_ROOT

START = date(2023, 5, 1)
SOURCE = "tdx_history"
KEYS = ["security_id", "trading_date"]


def latest_history_day() -> date:
    """最近已收盘交易日，不采集今天未完成的日线。"""
    now = datetime.now(timezone.utc)
    today = now.astimezone(timezone(timedelta(hours=8))).date()
    return max(day for day in trading_days_between("SSE", today - timedelta(days=30), today)
               if session_close_utc("SSE", day) <= now)


def history_universe(start: date, end: date) -> pd.DataFrame:
    """按自然日 universe 取并集；保留区间内退市证券及最后生效版本。"""
    result = pd.DataFrame()
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        frame = universe(day, ("STOCK", "ETF"))
        result = pd.concat([result, frame], ignore_index=True).drop_duplicates("security_id", keep="last")
    return result.sort_values("security_id").reset_index(drop=True)


def history_sample(securities: pd.DataFrame, count: int) -> pd.DataFrame:
    """按交易所、板块、品种、退市状态轮流取样，600036 固定入样。"""
    frame = securities.copy()
    frame["_delisted"] = frame["delist_date"].notna()
    groups = [part.index.tolist() for _, part in frame.groupby(
        ["exchange", "board", "instrument_type", "_delisted"], sort=True)]
    chosen = frame.index[(frame.exchange == "SSE") & (frame.code == "600036")].tolist()[:count]
    while len(chosen) < min(count, len(frame)):
        for group in groups:
            while group and group[0] in chosen:
                group.pop(0)
            if group and len(chosen) < count:
                chosen.append(group.pop(0))
    return securities.loc[chosen].reset_index(drop=True)


def _connect(rotation: int, failures: list[dict]):
    """按 INV-004 轮换；整轮失败保留最后一条真实异常。"""
    for step in range(len(tdx.SERVERS)):
        host, port = tdx.SERVERS[(rotation + step) % len(tdx.SERVERS)]
        client = tdx.HqNoSetup3(heartbeat=False, auto_retry=False, raise_exception=True)
        try:
            client.connect(host, port, time_out=10)
            return client, (host, port)
        except Exception as error:  # 上级明确授权：逐台轮换，记录原文，不静默丢失
            client.disconnect()
            detail = {"server": f"{host}:{port}", "error": f"{type(error).__name__}: {error}"}
            failures.append(detail)
            print(f"连接失败 {detail['server']} {detail['error']}", flush=True)
            if step == len(tdx.SERVERS) - 1:
                raise


def _fetch_raw(client, security, start: date, end: date) -> pd.DataFrame:
    parts = []
    offset = 0
    while True:
        part = pd.DataFrame(client.get_security_bars(
            9, tdx.MARKETS[security.exchange], security.code, offset, tdx.BARS_PER_REQUEST))
        # 每一页先保存原始列和单位，空响应也保留。
        write_sdk_frame("tdx", "security_bars_history_page", {
            "security_id": security.security_id, "exchange": security.exchange,
            "code": security.code, "frequency": 9, "offset": offset,
            "count": tdx.BARS_PER_REQUEST,
        }, part)
        if part.empty:
            break
        parts.append(part)
        if pd.to_datetime(part.datetime).min().date() <= start or len(part) < tdx.BARS_PER_REQUEST:
            break
        offset += tdx.BARS_PER_REQUEST
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    write_sdk_frame("tdx", "security_bars_history", {
        "security_id": security.security_id, "exchange": security.exchange,
        "code": security.code, "start": str(start), "end": str(end),
    }, raw)
    return raw


def _unified(raw: pd.DataFrame, security, start: date, end: date) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    frame = raw.copy()
    frame["trading_date"] = pd.to_datetime(frame.datetime).dt.date
    listed = pd.Timestamp(security.list_date).date() if pd.notna(security.list_date) else start
    delisted = pd.Timestamp(security.delist_date).date() if pd.notna(security.delist_date) else end + timedelta(days=1)
    frame = frame[(frame.trading_date >= max(start, listed)) & (frame.trading_date <= end)
                  & (frame.trading_date < delisted) & (frame.vol > 0)]
    frame = frame.drop_duplicates("trading_date").sort_values("trading_date").reset_index(drop=True)
    frame["security_id"] = security.security_id
    frame["volume"] = (frame.vol.astype(float) * tdx.LOT_SIZE).astype("int64")
    frame["source"] = SOURCE
    frame["fetched_at"] = datetime.now(timezone.utc)
    for field in ["open", "high", "low", "close", "amount"]:
        frame[field] = frame[field].astype(float)
    return frame[DAILY_COLUMNS]


def _cached_raw(start: date, end: date) -> dict:
    """only-missing 重用已落盘的同区间原始完整响应，不为停牌日反复联网。"""
    found = {}
    for path in sorted((RAW_ROOT / "tdx" / "security_bars_history").glob("dt=*/*.meta.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        params = meta["params"]
        if params["start"] <= str(start) and params["end"] >= str(end):
            found[params["security_id"]] = path.with_name(path.name.removesuffix(".meta.json"))
    return found


def _sina_cache(start: date, end: date) -> dict:
    found = {}
    for path in sorted((RAW_ROOT / "sina" / "history_backfill_unified").glob("dt=*/*.meta.json")):
        params = json.loads(path.read_text(encoding="utf-8"))["params"]
        if params["start"] <= str(start) and params["end"] >= str(end):
            found[params["security_id"]] = path.with_name(path.name.removesuffix(".meta.json"))
    return found


def _sina_delisted(security, start, end, ctx, errors):
    ctx.source, ctx.dataset = "sina", "history_backfill_delisted"
    try:
        with ctx.network():
            frame = sina.fetch_daily(security.security_id, security.exchange, security.code,
                                     security.instrument_type, start, end)
    except Exception as error:  # 上级授权新浪仍取不到则逐只列缺口及原文
        detail = {"security_id": security.security_id, "code": security.code,
                  "delist_date": str(security.delist_date), "error": f"{type(error).__name__}: {error}"}
        errors.append(detail)
        print(f"新浪退市回补失败 {detail}", flush=True)
        return pd.DataFrame(columns=DAILY_COLUMNS)
    delisted = pd.Timestamp(security.delist_date).date()
    listed = pd.Timestamp(security.list_date).date() if pd.notna(security.list_date) else start
    frame = frame[(frame.trading_date >= listed) & (frame.trading_date < delisted) & (frame.volume > 0)]
    write_sdk_frame("sina", "history_backfill_unified", {
        "security_id": security.security_id, "start": str(start), "end": str(end),
    }, frame)
    return frame


def _merge_missing(frame: pd.DataFrame) -> dict:
    written = preserved = 0
    years_written = {}
    if frame.empty:
        return {"rows_written": 0, "existing_preserved": 0, "by_year": {}}
    for year, part in frame.groupby(frame.trading_date.map(lambda day: day.year)):
        path = DAILY_ROOT / f"year={year}" / "part-000.parquet"
        old_keys = pd.read_parquet(path, columns=KEYS) if path.exists() else pd.DataFrame(columns=KEYS)
        present = pd.MultiIndex.from_frame(old_keys)
        missing = part.loc[~pd.MultiIndex.from_frame(part[KEYS]).isin(present)]
        preserved += len(part) - len(missing)
        written += len(missing)
        years_written[int(year)] = len(missing)
        if len(missing):
            old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=DAILY_COLUMNS)
            merged = pd.concat([old, missing], ignore_index=True).sort_values(KEYS)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_parquet(merged[DAILY_COLUMNS], path)
    return {"rows_written": written, "existing_preserved": preserved, "by_year": years_written}


def backfill_history(start: date = START, end: date | None = None,
                     only_missing: bool = False, sample: int | None = None) -> dict:
    """串行回补股票和 ETF，按年批量补缺；返回覆盖、失败、空响应与耗时。"""
    from .collect.config import CollectConfig
    from .collect.runner import Context

    t0 = time.monotonic()
    end = end or latest_history_day()
    securities = history_universe(start, end)
    total = len(securities)
    if sample is not None:
        securities = history_sample(securities, sample)
    result = {"start": str(start), "end": str(end), "universe_count": total,
              "securities": len(securities), "listed": int(securities.delist_date.isna().sum()),
              "delisted": int(securities.delist_date.notna().sum()), "rows_written": 0,
              "existing_preserved": 0, "by_year": {}, "connection_failures": [],
              "servers": [], "empty": [], "by_security": [], "cached": 0,
              "sina_errors": [], "source_securities": {}, "source_rows": {}}
    cache = _cached_raw(start, end) if only_missing else {}
    sina_cache = _sina_cache(start, end) if only_missing else {}
    ctx = Context(end, CollectConfig(), None)
    ctx.stat = {"raw_http_files": 0}
    for offset in range(0, len(securities), 100):
        client = None
        blocks = []
        try:
            for security in securities.iloc[offset:offset + 100].itertuples():
                if security.security_id in cache:
                    raw = pd.read_parquet(cache[security.security_id])
                    result["cached"] += 1
                else:
                    if client is None:
                        client, server = _connect(offset // 100, result["connection_failures"])
                        result["servers"].append(f"{server[0]}:{server[1]}")
                    raw = _fetch_raw(client, security, start, end)
                frame = _unified(raw, security, start, end)
                if raw.empty and pd.notna(security.delist_date):
                    if security.security_id in sina_cache:
                        frame = pd.read_parquet(sina_cache[security.security_id])
                        frame = frame[(frame.trading_date >= start) & (frame.trading_date <= end)]
                    else:
                        frame = _sina_delisted(security, start, end, ctx, result["sina_errors"])
                if len(frame):
                    source = frame.source.iloc[0]
                    result["source_securities"][source] = result["source_securities"].get(source, 0) + 1
                    result["source_rows"][source] = result["source_rows"].get(source, 0) + len(frame)
                item = {"security_id": security.security_id, "exchange": security.exchange,
                        "code": security.code, "instrument_type": security.instrument_type,
                        "source": frame.source.iloc[0] if len(frame) else None, "rows": len(frame),
                        "first": str(frame.trading_date.min()) if len(frame) else None,
                        "last": str(frame.trading_date.max()) if len(frame) else None,
                        "delist_date": str(security.delist_date)}
                result["by_security"].append(item)
                if frame.empty:
                    result["empty"].append(item)
                else:
                    blocks.append(frame)
        finally:
            if client is not None:
                client.disconnect()
        merged = _merge_missing(pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame())
        for key in ("rows_written", "existing_preserved"):
            result[key] += merged[key]
        for year, count in merged["by_year"].items():
            result["by_year"][year] = result["by_year"].get(year, 0) + count
        print(f"回补 {min(offset + 100, len(securities))}/{len(securities)}，"
              f"写入 {result['rows_written']} 行，已有保留 {result['existing_preserved']} 行，"
              f"空数据 {len(result['empty'])} 只，用时 {time.monotonic() - t0:.1f} 秒", flush=True)
    result["coverage"] = {}
    for status, members in (("listed", securities[securities.delist_date.isna()]),
                            ("delisted", securities[securities.delist_date.notna()])):
        ids = set(members.security_id)
        rows = [item for item in result["by_security"] if item["security_id"] in ids]
        result["coverage"][status] = {
            "requested": len(rows), "covered": sum(item["rows"] > 0 for item in rows),
            "missing": sum(item["rows"] == 0 for item in rows),
            "by_source": {source: sum(item["source"] == source for item in rows)
                          for source in (SOURCE, "sina")},
        }
    result["seconds"] = time.monotonic() - t0
    return result


def delisted_history_summary(securities: pd.DataFrame, start: date, end: date) -> dict:
    """逐只核对退市股新浪末根；间隔为 (末根, 退市日] 的交易日数。"""
    from .bars import _read_partitions
    from .collect.config import CollectConfig
    from .collect.runner import Context

    stocks = securities[(securities.instrument_type == "STOCK") & securities.delist_date.notna()]
    references = {}
    for path in sorted((RAW_ROOT / "sina" / "stock_zh_a_daily").glob("dt=*/*.meta.json")):
        params = json.loads(path.read_text(encoding="utf-8"))["params"]
        if (params.get("adjust") == "" and params["start_date"] <= start.strftime("%Y%m%d")
                and params["end_date"] >= end.strftime("%Y%m%d")):
            references[params["symbol"]] = path.with_name(path.name.removesuffix(".meta.json"))
    bars = _read_partitions(DAILY_ROOT, start, end,
                            filters=[("security_id", "in", stocks.security_id.tolist())])
    last_dates = bars[(bars.trading_date >= start) & (bars.trading_date <= end)].groupby("security_id").trading_date.max()
    ctx = Context(end, CollectConfig(), None)
    ctx.stat = {"raw_http_files": 0}
    rows, errors = [], []
    for security in stocks.itertuples():
        symbol = sina.PREFIX[security.exchange] + security.code
        if symbol in references:
            raw = pd.read_parquet(references[symbol])
            dates = pd.to_datetime(raw.loc[raw["volume"] > 0, "date"]).dt.date
            dates = dates[dates <= end]
            sina_last = dates.max() if len(dates) else None
        else:
            frame = _sina_delisted(security, start, end, ctx, errors)
            sina_last = frame.trading_date.max() if len(frame) else None
        if sina_last is None:
            # 区间内始终停牌的退市股，仅为末根验收向前读新浪，不向 std 写区间外行。
            reference = _sina_delisted(security, date(1990, 1, 1), end, ctx, errors)
            sina_last = reference.trading_date.max() if len(reference) else None
        std_last = last_dates.get(security.security_id)
        before_window = std_last is None and sina_last is not None and sina_last < start
        last = sina_last if before_window else std_last
        delist_date = pd.Timestamp(security.delist_date).date()
        rows.append({"security_id": security.security_id, "code": security.code,
                     "exchange": security.exchange, "last": str(last) if last is not None else None,
                     "std_last": str(std_last) if std_last is not None else None,
                     "sina_last": str(sina_last) if sina_last is not None else None,
                     "before_window": before_window,
                     "delist_date": str(delist_date), "gap_trading_days": None,
                     "match": last == sina_last and last is not None and last <= delist_date})
    valid = [date.fromisoformat(row["last"]) for row in rows if row["last"] is not None]
    days = trading_days_between("SSE", min([start, *valid]), end)
    for row in rows:
        if row["last"] is not None:
            row["gap_trading_days"] = (bisect_right(days, date.fromisoformat(row["delist_date"]))
                                       - bisect_right(days, date.fromisoformat(row["last"])))
    gaps = [row["gap_trading_days"] for row in rows if row["gap_trading_days"] is not None]
    return {"stocks": len(rows), "rows": rows, "errors": errors,
            "maximum": max(gaps) if gaps else None, "median": median(gaps) if gaps else None,
            "distribution": dict(sorted(Counter(gaps).items())),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "over_20": [row for row in rows if row["gap_trading_days"] is not None and row["gap_trading_days"] > 20],
            "mismatch": [row for row in rows if row["last"] is not None and not row["match"]],
            "missing": [row for row in rows if row["last"] is None]}


def reconcile_history(securities: pd.DataFrame, start: date, end: date) -> dict:
    """50 只分层样本三源对账；缺源单列，逐条返回不一致，不写 std 主值。"""
    from .collect.config import CollectConfig
    from .collect.runner import Context

    cache = _cached_raw(start, end)
    ctx = Context(end, CollectConfig(), None)
    ctx.stat = {"raw_http_files": 0}
    blocks, errors, missing = [], [], []
    for security in securities.itertuples():
        frames = {"tdx": _unified(pd.read_parquet(cache[security.security_id]), security, start, end)}
        for adapter in (sina, tencent):
            ctx.source, ctx.dataset = adapter.SOURCE, "history_reconcile"
            try:
                with ctx.network():
                    frames[adapter.SOURCE] = adapter.fetch_daily(
                        security.security_id, security.exchange, security.code,
                        security.instrument_type, start, end)
            except Exception as error:  # 对账逐只交回错误原文，缺源不计作一致
                detail = {"security_id": security.security_id, "code": security.code,
                          "source": adapter.SOURCE, "error": f"{type(error).__name__}: {error}"}
                errors.append(detail)
                print(f"对账来源失败 {detail}", flush=True)
                frames[adapter.SOURCE] = pd.DataFrame(columns=DAILY_COLUMNS)
        if any(frame.empty for frame in frames.values()):
            missing.append({"security_id": security.security_id, "code": security.code,
                            "sources": [source for source, frame in frames.items() if frame.empty]})
        block = _check_frame(security.security_id, frames)
        if len(block):
            block["sina_tdx_agree"] = [_agree(row.field, (row.sina, row.tdx))
                                        for row in block.itertuples()]
            blocks.append(block)
        print(f"对账 {security.exchange}.{security.code}：三源行数 "
              f"{ {source: len(frame) for source, frame in frames.items()} }", flush=True)
    check = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    if len(check):
        _write_partition(CHECK_ROOT, check.drop(columns="sina_tdx_agree"), [*KEYS, "field"])
    common = check[check[["sina", "tencent", "tdx"]].notna().all(axis=1)] if len(check) else check
    pair = check[check[["sina", "tdx"]].notna().all(axis=1)] if len(check) else check
    return {"samples": len(securities), "rows": len(check), "errors": errors, "missing": missing,
            "common_rows": len(common), "common_agree_rate": float(common.agree.mean()) if len(common) else None,
            "sina_tdx_common_rows": len(pair),
            "sina_tdx_common_agree_rate": float(pair.sina_tdx_agree.mean()) if len(pair) else None,
            "agree_rate": float(check.agree.mean()) if len(check) else None,
            "sina_tdx_agree_rate": float(check.sina_tdx_agree.mean()) if len(check) else None,
            "by_field": {field: {"three_source": float(part.agree.mean()),
                                  "sina_tdx": float(part.sina_tdx_agree.mean())}
                         for field, part in check.groupby("field")} if len(check) else {},
            "mismatch": check.loc[~check.agree].to_dict("records") if len(check) else [],
            "finished_at": datetime.now(timezone.utc).isoformat()}
