"""各类采集作业。请求、原始层、逐项成败由 runner 的 Context 统一处理。"""
from __future__ import annotations

import re
import sqlite3
from io import BytesIO
from datetime import date, datetime, timezone

import akshare as ak
import pandas as pd
from akshare.utils import http

from invest.platform.persistence.files import write_parquet
from invest.modules.data import DAILY_ROOT, refresh_securities, universe
from invest.modules.data.corporate_actions import ingest_corporate_actions
from invest.platform.calendar import refresh_cn_calendar, trading_days_between
from invest.platform.marketdata import tdx
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB

PREFIX = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}
DAILY_COLUMNS = [
    "security_id", "trading_date", "open", "high", "low", "close",
    "volume", "amount", "source", "fetched_at",
]


def calendar_job(ctx):
    ctx.item("交易日历", "sina", "trade_calendar", refresh_cn_calendar)


def securities_job(ctx):
    ctx.item("证券主数据", "exchanges", "securities", refresh_securities)


def _universe(ctx):
    return universe(ctx.trade_date, ("STOCK", "ETF")).sort_values("security_id").reset_index(drop=True)


def _sample(ctx, frame):
    return frame.head(ctx.sample) if ctx.sample is not None else frame


def _merge_daily(frame):
    """腾讯增量补空位；已有新浪业务键保留，腾讯当日重跑更新自己的行。"""
    written = protected = 0
    for year, part in frame.groupby(frame["trading_date"].map(lambda d: d.year)):
        path = DAILY_ROOT / f"year={year}" / "part-000.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            keys = ["security_id", "trading_date"]
            sina = old.loc[old["source"] == "sina", keys]
            part = part.merge(sina.assign(_sina=True), on=keys, how="left")
            protected += int(part["_sina"].notna().sum())
            part = part.loc[part["_sina"].isna(), DAILY_COLUMNS]
            written += len(part)
            part = pd.concat([old, part], ignore_index=True).drop_duplicates(keys, keep="last")
        else:
            written += len(part)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(part.sort_values(["security_id", "trading_date"]), path)
    return {"rows_written": written, "sina_rows_preserved": protected}


def _quote_batch(ctx, securities):
    """腾讯行情：价格元、成交量按类型定单位、57=高精度成交额万元、30=行情时间。"""
    symbols = [PREFIX[r.exchange] + r.code for r in securities.itertuples()]
    response = http.get("https://qt.gtimg.cn/q=" + ",".join(symbols))
    response.raise_for_status()
    records = []
    lookup = dict(zip(symbols, securities["security_id"]))
    for symbol, text in re.findall(r'v_(\w+)="([^"]*)"', response.text):
        fields = text.split("~")
        # 腾讯对不存在的代码返回 v_pv_none_match；不是一条行情。
        if symbol == "pv_none_match":
            continue
        stamp = pd.Timestamp(fields[30])
        values = pd.to_numeric(pd.Series({
            "open": fields[5], "high": fields[33], "low": fields[34], "close": fields[3],
            "volume": fields[6], "amount": fields[57],
        }), errors="coerce")
        prices = values[["open", "high", "low", "close"]]
        # 零价是停牌/无报价的占位；缺失留缺失，不能变成真实成交价。
        prices = prices.where(prices != 0)
        records.append({
            "security_id": lookup[symbol], "trading_date": stamp.date(),
            **prices.to_dict(),
            "volume": (None if pd.isna(values["volume"]) else
                       round(values["volume"] * ctx.config.quote_volume_multipliers[fields[61]])),
            "amount": values["amount"] * 10000,
            "source": "tencent_spot", "fetched_at": datetime.now(timezone.utc),
        })
    frame = pd.DataFrame(records, columns=DAILY_COLUMNS)
    frame["volume"] = pd.array(frame["volume"], dtype="Int64")
    write_sdk_frame("tencent", "spot_daily_bars", {"symbols": symbols}, frame)
    same_day = frame[frame["trading_date"] == ctx.trade_date]
    ctx.frames.append(frame)
    return {"rows": len(frame), "requested": len(symbols), "dated_rows": len(same_day),
            "other_dates": sorted({str(d) for d in frame["trading_date"] if d != ctx.trade_date}),
            "missing_symbols": sorted(set(symbols) - {s for s, _ in re.findall(r'v_(\w+)="([^"]*)"', response.text)})}


def snapshot_job(ctx):
    # 保留全量排行原表（PE/PB/换手/量比/流通市值），行情批量补齐 OHLC 与时间。
    ctx.item("股票全量快照", "tencent", "stock_zh_a_spot_tx", ak.stock_zh_a_spot_tx)
    ctx.item("ETF列表行情（新浪）", "sina", "fund_etf_category_sina",
             lambda: ak.fund_etf_category_sina(symbol="ETF基金"), {"symbol": "ETF基金"})
    securities = _universe(ctx)
    ctx.detail["universe_count"] = len(securities)
    ctx.frames = []
    for start in range(0, len(securities), ctx.config.quote_batch_size):
        batch = securities.iloc[start:start + ctx.config.quote_batch_size]
        ctx.item(f"行情:{start}", "tencent", "spot_quotes", lambda b=batch: _quote_batch(ctx, b))
    if ctx.frames:
        frame = pd.concat(ctx.frames, ignore_index=True)
        ctx.detail.update(_merge_daily(frame))
        ctx.detail["dated_rows"] = len(frame)
        ctx.detail["trading_dates"] = {str(d): int(n) for d, n in frame.trading_date.value_counts().items()}
        ctx.detail["missing_security_ids"] = sorted(set(securities.security_id) - set(frame.security_id))


def minute_job(ctx):
    securities = _sample(ctx, _universe(ctx))
    ctx.detail["universe_count"] = len(_universe(ctx))
    ctx.detail["periods"] = list(ctx.config.minute_periods)
    ctx.detail["sample_securities"] = len(securities)
    for start in range(0, len(securities), ctx.config.tdx_batch_size):
        client = tdx.open_client()
        try:
            for security in securities.iloc[start:start + ctx.config.tdx_batch_size].itertuples():
                for period in ctx.config.minute_periods:
                    frequency = {1: 8, 5: 0}[period]
                    def fetch(s=security, freq=frequency, p=period):
                        raw = pd.DataFrame(client.get_security_bars(
                            freq, tdx.MARKETS[s.exchange], s.code, 0, ctx.config.minute_bars))
                        # 原响应与最近交易日的子集分开保存，均保留源单位。
                        write_sdk_frame("tdx", f"minute_{p}m_response",
                                        {"code": s.code, "exchange": s.exchange, "frequency": freq}, raw)
                        dates = pd.to_datetime(raw["datetime"]).dt.date
                        actual_date = max(dates[dates <= ctx.trade_date])
                        frame = raw[dates == actual_date].reset_index(drop=True)
                        write_sdk_frame("tdx", f"minute_{p}m", {
                            "security_id": s.security_id, "code": s.code, "exchange": s.exchange,
                            "trade_date": str(actual_date), "requested_date": str(ctx.trade_date), "period": p,
                        }, frame)
                        return {"rows": len(frame), "latest_date": str(max(dates)),
                                "requested_date": str(ctx.trade_date), "empty": frame.empty}
                    ctx.item(f"{security.exchange}.{security.code}:{period}m", "tdx", f"minute_{period}m", fetch)
        finally:
            client.disconnect()


def fund_flow_job(ctx):
    ctx.item("全市场今日资金流", "eastmoney", "stock_fund_flow_individual_rank_em",
             lambda: ak.stock_fund_flow_individual_rank_em(indicator="今日"), {"indicator": "今日"})


def _board_job(ctx, kind):
    names_fn = getattr(ak, f"stock_board_{kind}_name_em")
    cons_fn = getattr(ak, f"stock_board_{kind}_cons_em")
    names = ctx.item("板块清单", "eastmoney", f"stock_board_{kind}_name_em", names_fn)
    if names is None:
        return
    ctx.detail["universe_count"] = len(names)
    chosen = names
    if kind == "concept" and len(names) > ctx.config.concept_batch_size:
        day = len(trading_days_between("SSE", date(1990, 12, 19), ctx.trade_date)) - 1
        start = day * ctx.config.concept_batch_size % len(names)
        chosen = names.iloc[[(start + i) % len(names) for i in range(ctx.config.concept_batch_size)]]
        ctx.detail["rotation_start"] = start
    ctx.detail["scheduled_count"] = len(chosen)
    for row in _sample(ctx, chosen).itertuples(index=False):
        code = str(getattr(row, "板块代码"))
        ctx.item(code, "eastmoney", f"stock_board_{kind}_cons_em",
                 lambda c=code: cons_fn(symbol=c), {"symbol": code})


def concept_job(ctx):
    _board_job(ctx, "concept")


def industry_job(ctx):
    _board_job(ctx, "industry")


def sw_job(ctx):
    total = 0
    for level, info_fn in ((1, ak.index_first_info_sw), (2, ak.index_second_info_sw),
                           (3, ak.index_third_info_sw)):
        names = ctx.item(f"申万{level}级清单", "sw", f"index_level_{level}_info", info_fn)
        if names is None:
            continue
        total += len(names)
        for raw_code in _sample(ctx, names)["行业代码"]:
            code = str(raw_code).split(".")[0]
            use_legacy = level == 3 and ctx.config.sw_third_source == "legulegu"
            symbol = code + ".SI" if use_legacy else code
            fn = ak.index_third_cons_sw if use_legacy else ak.index_component_sw
            ctx.item(f"申万{level}:{symbol}", "sw", f"index_level_{level}_cons",
                     lambda f=fn, s=symbol: f(symbol=s), {"symbol": symbol})
    ctx.detail["universe_count"] = total


def sw_third_compare_job(ctx):
    """原三级接口留作显式对照；不在每日默认作业中重复打已限流站点。"""
    for code in ctx.config.sw_third_compare_codes:
        symbol = code + ".SI"
        ctx.item(symbol, "legulegu", "index_third_cons_sw_compare",
                 lambda s=symbol: ak.index_third_cons_sw(symbol=s), {"symbol": symbol})


def index_job(ctx):
    for code in ctx.config.indexes:
        provider = ctx.config.index_providers[code]
        ctx.detail[code] = {"publisher": provider}
        if provider == "cnindex":
            def fetch(c=code):
                response = http.get("https://www.cnindex.com.cn/sample-detail/download",
                                    params={"indexcode": c})
                response.raise_for_status()
                return pd.read_excel(BytesIO(response.content), dtype={"样本代码": str})
            frame = ctx.item(f"cnindex:{code}", "cnindex", "index_sample_download",
                             fetch, {"indexcode": code})
            if frame is not None:
                ctx.detail[code].update({"download_source": provider, "constituents": len(frame),
                                        "weight_column": "权重（%）" if "权重（%）" in frame else None,
                                        "weight_unit": "percent" if "权重（%）" in frame else None})
            continue
        functions = {"csindex": (("index_stock_cons_csindex", ak.index_stock_cons_csindex),
                                  ("index_stock_cons_weight_csindex", ak.index_stock_cons_weight_csindex))}
        # 上证系列的官方文件由中证官网提供；发布机构与下载服务分别记清楚。
        source = {"csindex": "csindex", "sse": "csindex"}[provider]
        ctx.detail[code]["download_source"] = source
        for name, fn in functions[source]:
            ctx.item(f"{provider}:{name}:{code}", source, name,
                     lambda f=fn, c=code: f(symbol=c), {"symbol": code})


def _priority(ctx, securities):
    # 直接读取所有账户的持仓事实，不修改账本。
    with sqlite3.connect(BUSINESS_DB) as conn:
        held = {row[0] for row in conn.execute(
            "SELECT DISTINCT security_id FROM ledger_position_lot WHERE qty_remaining > 0")}
    etfs = securities[securities.instrument_type == "ETF"]
    # 用统一日线里的全市场行情排名，覆盖官方名单补齐后新浪 ETF 列表之外的证券。
    # --only pcf/news 也沿用已落盘行情，避免另建一份重点名单口径。
    paths = sorted(DAILY_ROOT.glob("year=*/part-000.parquet"))[-2:]
    bars = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    bars = bars[(bars.security_id.isin(etfs.security_id)) & (bars.trading_date <= ctx.trade_date)]
    latest = bars.sort_values(["trading_date", "fetched_at"]).drop_duplicates("security_id", keep="last")
    ranked = etfs.merge(latest[["security_id", "amount"]], on="security_id", how="left")
    candidates = ranked[ranked["name"].str.contains(ctx.config.priority_etf_pattern, regex=True)]
    picked = candidates.sort_values("amount", ascending=False).head(ctx.config.priority_etf_count)
    ctx.detail["priority_price_date"] = str(latest.trading_date.max())
    ctx.detail["priority_unquoted_etfs"] = int(ranked.amount.isna().sum())
    return held | set(picked.security_id)


def _rotation(ctx, instrument_type=None):
    securities = _universe(ctx)
    priority = _priority(ctx, securities)
    if instrument_type:
        securities = securities[securities.instrument_type == instrument_type].reset_index(drop=True)
    slot = (len(trading_days_between("SSE", date(1990, 12, 19), ctx.trade_date)) - 1) % ctx.config.rotation_groups
    focus = securities[securities.security_id.isin(priority)]
    others = securities[~securities.security_id.isin(priority)].reset_index(drop=True)
    # 按稳定编号分组；IPO 新增、重点名单变化不会让其余证券的组号漂移。
    group = others["security_id"].str[3:].astype("int64") % ctx.config.rotation_groups
    rotating = others[group == slot]
    chosen = _sample(ctx, pd.concat([focus, rotating], ignore_index=True))
    ctx.detail.update({
        "universe_count": len(securities), "rotation_groups": ctx.config.rotation_groups,
        "rotation_slot": slot, "priority_count": len(focus), "rotating_count": len(rotating),
        "scheduled_count": len(focus) + len(rotating),
        "sample_count": len(chosen), "selected_security_ids": list(chosen.security_id),
    })
    return chosen


def pcf_job(ctx):
    for row in _rotation(ctx, "ETF").itertuples():
        ctx.item(row.code, "szse" if row.exchange == "SZSE" else "sse", "fund_etf_pcf",
                 lambda c=row.code: ak.fund_etf_pcf(symbol=c), {"symbol": row.code})


def news_job(ctx):
    ctx.detail["http_interval_seconds"] = ctx.config.eastmoney_interval_seconds
    for row in _rotation(ctx).itertuples():
        ctx.item(row.code, "eastmoney", "stock_news_em", lambda c=row.code: ak.stock_news_em(symbol=c),
                 {"symbol": row.code})


def corporate_actions_job(ctx):
    securities = _universe(ctx)
    stocks = securities[securities.instrument_type == "STOCK"]
    held = set()
    if ctx.config.corporate_actions_priority_holdings:
        with sqlite3.connect(ACCOUNTS_DB) as conn:
            held = {row[0] for row in conn.execute(
                "SELECT DISTINCT security_id FROM ledger_position_lot WHERE qty_remaining > 0")}
    groups = ctx.config.corporate_actions_rotation_groups
    slot = (len(trading_days_between("SSE", date(1990, 12, 19), ctx.trade_date)) - 1) % groups
    focus = stocks[stocks.security_id.isin(held)]
    others = stocks[~stocks.security_id.isin(held)]
    rotating = others[others.security_id.str[3:].astype("int64") % groups == slot]
    chosen = _sample(ctx, pd.concat([focus, rotating], ignore_index=True))
    ctx.detail.update({
        "universe_count": len(stocks), "rotation_groups": groups, "rotation_slot": slot,
        "priority_count": len(focus), "priority_security_ids": list(focus.security_id),
        "rotating_count": len(rotating), "scheduled_count": len(focus) + len(rotating),
        "sample_count": len(chosen), "selected_security_ids": list(chosen.security_id),
        "sources": {"持仓": ["sina", "cninfo"], "轮转": ["sina"]},
    })
    # 派息日只有巨潮有，只对持仓要（到账日影响账本现金）；轮转证券只取新浪的金额与除权日，
    # 少碰巨潮（11-17 巨潮开始对本机返回 403）也省时间。
    for row in chosen.itertuples():
        for source in (("sina", "cninfo") if row.security_id in held else ("sina",)):
            def fetch(security_id=row.security_id, src=source):
                result = ingest_corporate_actions([security_id], sources=(src,))
                stats = result["sources"][src]
                if stats["failed"]:
                    raise RuntimeError(stats["errors"][security_id])
                return result
            ctx.item(f"{row.security_id}:{source}", source, "corporate_actions", fetch)


JOBS = {
    "calendar": calendar_job, "securities": securities_job, "snapshot": snapshot_job,
    "minute": minute_job, "fund_flow": fund_flow_job, "concept_cons": concept_job,
    "industry_cons": industry_job, "sw_cons": sw_job, "index_cons": index_job,
    "sw_third_compare": sw_third_compare_job,
    "pcf": pcf_job, "news": news_job, "corporate_actions": corporate_actions_job,
}
