"""各类采集作业。请求、原始层、逐项成败由 runner 的 Context 统一处理。"""
from __future__ import annotations

from contextlib import closing
import json
import re
import sqlite3
import time
from math import isfinite
from xml.etree import ElementTree
from io import BytesIO
from datetime import date, datetime, timedelta, timezone

import akshare as ak
import pandas as pd
import requests
from akshare.exceptions import DataParsingError
from akshare.fund.fund_etf_pcf import _parse_pcf as _ak_parse_pcf
from akshare.utils import http

from invest.platform.persistence.files import write_parquet
from invest.modules.data import DAILY_ROOT, etf_actions, refresh_securities, universe
from invest.modules.data.corporate_actions import ingest_corporate_actions
from invest.platform.calendar import refresh_cn_calendar, session_close_utc, trading_days_between
from invest.platform.marketdata import tdx
from invest.platform.persistence.raw import write_sdk_frame
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB, STD_ROOT

PREFIX = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}
DAILY_COLUMNS = [
    "security_id", "trading_date", "open", "high", "low", "close",
    "volume", "amount", "source", "fetched_at",
]


def calendar_job(ctx):
    ctx.item("交易日历", "sina", "trade_calendar", refresh_cn_calendar)


def securities_job(ctx):
    def _run():
        last_err = None
        for attempt in range(3):
            try:
                return refresh_securities()
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
        raise last_err
    ctx.item("证券主数据", "exchanges", "securities", _run)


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
        if ctx.sample is None:
            ctx.detail.update(_merge_daily(frame))
        else:
            path = STD_ROOT / "samples" / "daily_bars" / f"day={ctx.trade_date.isoformat()}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_parquet(frame, path)
            ctx.detail["std_path"] = str(path)
        ctx.detail["dated_rows"] = len(frame)
        ctx.detail["trading_dates"] = {str(d): int(n) for d, n in frame.trading_date.value_counts().items()}
        ctx.detail["missing_security_ids"] = sorted(set(securities.security_id) - set(frame.security_id))


def minute_job(ctx):
    securities = _universe(ctx)
    ctx.detail["universe_count"] = len(securities)
    _minute_batches(ctx, _sample(ctx, securities))


def _minute_batches(ctx, securities, *, exact_date=False):
    ctx.detail["periods"] = list(ctx.config.minute_periods)
    ctx.detail["sample_securities"] = len(securities)
    for start in range(0, len(securities), ctx.config.tdx_batch_size):
        try:
            client = tdx.open_client()
        except TimeoutError as error:
            ctx.detail.setdefault("connection_retries", []).append({
                "start": start, "error": f"TimeoutError: {error}"})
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
                        if raw.empty or "datetime" not in raw.columns:
                            return {"rows": 0, "latest_date": None,
                                    "requested_date": str(ctx.trade_date), "empty": True}
                        dates = pd.to_datetime(raw["datetime"]).dt.date
                        elig_dates = dates[dates == ctx.trade_date] if exact_date else dates[dates <= ctx.trade_date]
                        if elig_dates.empty:
                            return {"rows": 0, "latest_date": str(max(dates)),
                                    "requested_date": str(ctx.trade_date), "empty": True}
                        actual_date = max(elig_dates)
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


def _szse_cash_pcf(content, symbol, trade_date):
    """深交所现金替代项可能省略 ComponentShare，原样保留为空。"""
    root = ElementTree.fromstring(content)
    if (root.findtext("{*}SecurityID") != symbol
            or root.findtext("{*}TradingDay") != trade_date.strftime("%Y%m%d")):
        raise DataParsingError("申购赎回清单代码或日期与请求不符")
    rows = []
    for component in root.findall("{*}Components/{*}Component"):
        code = component.findtext("{*}UnderlyingSecurityID")
        flag = component.findtext("{*}SubstituteFlag")
        quantity = component.findtext("{*}ComponentShare")
        creation = component.findtext("{*}CreationCashSubstitute")
        redemption = component.findtext("{*}RedemptionCashSubstitute")
        if not code:
            raise DataParsingError("申购赎回清单证券明细缺失")
        if quantity is None and flag == "2" and creation and redemption:
            if not all(isfinite(float(value)) and float(value) >= 0 for value in (creation, redemption)):
                raise DataParsingError("现金替代金额应为非负数")
        elif not quantity or not isfinite(float(quantity)) or float(quantity) < 0:
            raise DataParsingError("证券数量应为非负数")
        rows.append({
            "基金代码": symbol, "交易日期": trade_date,
            "申赎单位": root.findtext("{*}CreationRedemptionUnit"),
            "申赎单位净值": root.findtext("{*}NAVperCU"),
            "现金差额": root.findtext("{*}CashComponent"),
            "预估现金差额": root.findtext("{*}EstimateCashComponent"),
            "证券代码": code, "证券简称": component.findtext("{*}UnderlyingSymbol"),
            "市场代码": component.findtext("{*}UnderlyingSecurityIDSource"),
            "证券数量": quantity, "现金替代标志": flag,
            "申购溢价比例": component.findtext("{*}PremiumRatio"),
            "赎回折价比例": component.findtext("{*}DiscountRatio"),
            "申购替代金额": creation, "赎回替代金额": redemption,
            "申赎现金": code == "159900",
        })
    if not rows or len(rows) != int(root.findtext("{*}TotalRecordNum")):
        raise DataParsingError("申购赎回清单证券明细数量不符")
    frame = pd.DataFrame(rows)
    for column in ("申赎单位", "申赎单位净值", "现金差额", "预估现金差额", "证券数量",
                   "申购溢价比例", "赎回折价比例", "申购替代金额", "赎回替代金额"):
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame


def _pcf_once(symbol, trade_date):
    if symbol.startswith("15"):
        response = http.get(
            "https://reportdocs.static.szse.cn/files/text/ETFDown/"
            f"pcf_{symbol}_{trade_date:%Y%m%d}.xml"
        )
        response.raise_for_status()
        try:
            frame = _ak_parse_pcf(response.content, symbol, True)
        except DataParsingError as error:
            if str(error) != "证券数量应为非负数":
                raise
            frame = _szse_cash_pcf(response.content, symbol, trade_date)
    else:
        try:
            frame = ak.fund_etf_pcf(symbol=symbol)
        except DataParsingError as error:
            if not symbol.startswith("5") or str(error) != "申购赎回清单应为 XML 文件":
                raise
            frame = ak.fund_etf_pcf(symbol=symbol)
    if frame.empty or not frame["交易日期"].eq(trade_date).all():
        raise DataParsingError(f"{symbol} 申购赎回清单交易日期与 {trade_date} 不符")
    return frame


def _pcf(symbol, trade_date):
    last_err = None
    for attempt in range(3):
        try:
            return _pcf_once(symbol, trade_date)
        except requests.exceptions.RequestException as err:
            last_err = err
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise last_err


def pcf_job(ctx):
    for row in _rotation(ctx, "ETF").itertuples():
        ctx.item(row.code, "szse" if row.exchange == "SZSE" else "sse", "fund_etf_pcf",
                 lambda c=row.code: _pcf(c, ctx.trade_date), {"symbol": row.code})


def news_job(ctx):
    ctx.detail["http_interval_seconds"] = ctx.config.eastmoney_interval_seconds
    for row in _rotation(ctx).itertuples():
        ctx.item(row.code, "eastmoney", "stock_news_em", lambda c=row.code: ak.stock_news_em(symbol=c),
                 {"symbol": row.code})


def _paper_buys(ctx):
    if not BUSINESS_DB.exists() or ctx.sample is not None:
        return {}
    with closing(sqlite3.connect(BUSINESS_DB.as_uri() + "?mode=ro", uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='port_paper_fill'").fetchone():
            return {}
        return dict(conn.execute(
            """SELECT code, MIN(day) FROM (
                   SELECT code, trading_date AS day FROM port_paper_fill WHERE side='BUY'
                   UNION ALL
                   SELECT code, exec_day FROM port_paper_order WHERE side='BUY' AND status='PENDING'
               ) GROUP BY code"""))


def _paper_dividend_ids(ctx, stocks, held):
    if not held or not stocks.code.isin(held).any():
        return set()
    quarter = pd.Period(ctx.trade_date, freq="Q")
    selected = set(stocks.loc[stocks.code.isin(held) & stocks.name.str.startswith(("XD", "DR", "XR"), na=False), "code"])
    existing = STD_ROOT / "corporate_actions" / "corporate_actions.parquet"
    confirmed = set()
    if existing.exists():
        facts = pd.read_parquet(existing, columns=["security_id", "record_date", "ex_date", "pay_date", "plan_status"])
        completed = facts[facts.plan_status.str.startswith("实施", na=False) &
                          facts.ex_date.notna() & (pd.to_datetime(facts.pay_date) < pd.Timestamp(ctx.trade_date))]
        codes = stocks.set_index("security_id").code
        confirmed = set(zip(completed.security_id.map(codes), pd.to_datetime(completed.record_date).dt.strftime("%Y-%m-%d")))
    for period in (quarter - 1, quarter - 2, quarter - 3, quarter - 4):
        report = period.end_time.strftime("%Y%m%d")
        rows = ctx.item(f"模拟盘分红:{report}", "eastmoney", "stock_fhps_em",
                        lambda stamp=report: ak.stock_fhps_em(date=stamp), {"date": report})
        if rows is None or rows.empty:
            continue
        for code, record, status in zip(rows["代码"], rows["股权登记日"], rows["方案进度"]):
            code = str(code).zfill(6)
            day = str(record)[:10]
            if (code in held and str(status).startswith("实施") and pd.notna(record)
                    and day >= held[code] and (code, day) not in confirmed):
                selected.add(code)
    return set(stocks.loc[stocks.code.isin(selected), "security_id"])


def _refresh_paper_etfs(codes):
    fresh = etf_actions.fetch_etf_actions_from_sina(codes)
    if not fresh.empty:
        previous = (etf_actions.load_etf_actions(path=etf_actions.ETF_ACTIONS_PATH)
                    if etf_actions.ETF_ACTIONS_PATH.exists() else fresh.iloc[:0])
        keys = ["code", "ex_date", "event_type"]
        merged = pd.concat([previous, fresh], ignore_index=True).drop_duplicates(keys, keep="last")
        etf_actions._atomic_write_actions(merged.sort_values(keys), etf_actions.ETF_ACTIONS_PATH)
    return {"codes": codes, "events": len(fresh)}


def corporate_actions_job(ctx):
    securities = _universe(ctx)
    stocks = securities[securities.instrument_type == "STOCK"]
    held = set()
    if ctx.config.corporate_actions_priority_holdings:
        with sqlite3.connect(ACCOUNTS_DB) as conn:
            held = {row[0] for row in conn.execute(
                "SELECT DISTINCT security_id FROM ledger_position_lot WHERE qty_remaining > 0")}
    buys = _paper_buys(ctx)
    paper_ids = _paper_dividend_ids(ctx, stocks, buys)
    funds = sorted(securities.loc[securities.instrument_type.eq("ETF") & securities.code.isin(buys), "code"].unique())
    if funds:
        ctx.item("模拟盘基金分红与折算", "sina", "etf_actions", lambda: _refresh_paper_etfs(funds))
    held.update(paper_ids)
    groups = ctx.config.corporate_actions_rotation_groups
    slot = (len(trading_days_between("SSE", date(1990, 12, 19), ctx.trade_date)) - 1) % groups
    focus = stocks[stocks.security_id.isin(held)]
    others = stocks[~stocks.security_id.isin(held)]
    rotating = others[others.security_id.str[3:].astype("int64") % groups == slot]
    chosen = _sample(ctx, pd.concat([focus, rotating], ignore_index=True))
    ctx.detail.update({
        "universe_count": len(stocks), "rotation_groups": groups, "rotation_slot": slot,
        "priority_count": len(focus), "priority_security_ids": list(focus.security_id),
        "paper_dividend_count": len(paper_ids),
        "paper_etf_count": len(funds),
        "rotating_count": len(rotating), "scheduled_count": len(focus) + len(rotating),
        "sample_count": len(chosen), "selected_security_ids": list(chosen.security_id),
        "sources": {"持仓": ["sina", "cninfo"], "轮转": ["sina"]},
    })
    # 派息日只有巨潮有，只对持仓要（到账日影响账本现金）；轮转证券只取新浪的金额与除权日，
    # 少碰巨潮（11-17 巨潮开始对本机返回 403）也省时间。
    for row in chosen.itertuples():
        for source in (("sina", "cninfo") if row.security_id in held else ("sina",)):
            def fetch(security_id=row.security_id, src=source):
                last_err = None
                for attempt in range(3):
                    result = ingest_corporate_actions([security_id], sources=(src,))
                    stats = result["sources"][src]
                    if not stats["failed"]:
                        return result
                    last_err = RuntimeError(stats["errors"][security_id])
                    if attempt < 2:
                        time.sleep(2 * (attempt + 1))
                raise last_err
            ctx.item(f"{row.security_id}:{source}", source, "corporate_actions", fetch)


OTHER_ASSETS_ROOT = STD_ROOT / "other_assets"
REIT_FIRST_LISTING = date(2021, 1, 1)
TDX_META = {"reits": ["name"], "commodity_lofs": ["name", "category"]}
FUTURES_META = ["name", "category"]


def _closed_days(table, target):
    """行情表只收已收盘交易日的行：当日还没收盘时丢掉目标日（盘中的日线是未完成的半根）。"""
    if datetime.now(timezone.utc) >= session_close_utc("SSE", target):
        return table
    return table[table.trading_date < target]


def _merge_parquet(path, new, keys):
    """幂等并表：同一业务键只留一行（新行覆盖旧行），重跑不会重复。"""
    old = pd.read_parquet(path)
    merged = (pd.concat([old, new[old.columns]], ignore_index=True)
              .drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True))
    write_parquet(merged, path)
    return len(merged) - len(old)


def _tdx_daily(client, market, code, count, since=None):
    """通达信日线（成交量手→股），最近 `count` 根起往前翻页，直到越过 `since` 或没有更多。"""
    parts, offset = [], 0
    while True:
        part = pd.DataFrame(client.get_security_bars(9, market, code, offset, min(count - offset, 800)))
        if part.empty:
            break
        parts.append(part)
        offset += len(part)
        if offset >= count or len(part) < 800 or (
                since is not None and pd.to_datetime(part["datetime"]).min().date() <= since):
            break
    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    raw["trading_date"] = pd.to_datetime(raw["datetime"]).dt.date
    raw = raw.drop_duplicates("trading_date").sort_values("trading_date")
    return pd.DataFrame({
        "code": code, "trading_date": raw["trading_date"],
        "open": raw["open"].astype(float), "high": raw["high"].astype(float),
        "low": raw["low"].astype(float), "close": raw["close"].astype(float),
        "volume": (raw["vol"].astype(float) * 100).astype("int64"), "amount": raw["amount"].astype(float),
        "source": "tdx", "fetched_at": datetime.now(timezone.utc),
    })


def _discover_reits(client, known):
    """通达信证券列表里的沪 508xxx / 深 180xxx 公募 REITs，本地没有的新上市代码。"""
    found = {}
    for market, prefix in ((1, "508"), (0, "180")):
        for start in range(0, client.get_security_count(market), 1000):
            for row in client.get_security_list(market, start):
                if row["code"].startswith(prefix) and row["code"] not in known:
                    found[row["code"]] = (market, re.sub(r"^(XD|XR|DR|N)", "", row["name"].replace("\x00", "").strip()))
    return found


def _update_tdx_table(ctx, client, table):
    """REITs / 商品 LOF 日线增量：每个标的从本地末日之后补到交易日，本地已齐的不请求；REITs 顺带收录新上市代码。"""
    path = OTHER_ASSETS_ROOT / f"{table}.parquet"
    old = pd.read_parquet(path)
    target = ctx.trade_date
    meta = old.drop_duplicates("code", keep="last").set_index("code")[TDX_META[table]]
    frames, new_assets = [], []
    if table == "reits":
        for code, (market, name) in sorted(_discover_reits(client, set(old.code)).items()):
            frame = _tdx_daily(client, market, code, 4000, since=REIT_FIRST_LISTING)
            if frame.empty:
                continue
            frame = frame[frame.trading_date >= REIT_FIRST_LISTING]
            if not frame.empty:
                frames.append(frame.assign(name=name))
                new_assets.append(code)
    for code, last_day in old.groupby("code").trading_date.max().items():
        if last_day >= target:
            continue
        frame = _tdx_daily(client, 1 if code.startswith(("5", "6")) else 0, code, (target - last_day).days + 5)
        if frame.empty:
            continue
        frame = frame[(frame.trading_date > last_day) & (frame.trading_date <= target)]
        if frame.empty:
            continue
        for column in TDX_META[table]:
            frame[column] = meta.loc[code, column]
        frames.append(frame)
        time.sleep(0.05)
    new = pd.concat(frames, ignore_index=True) if frames else old.iloc[0:0]
    new = _closed_days(new, target)
    added = _merge_parquet(path, new, ["code", "trading_date"]) if len(new) else 0
    final = pd.read_parquet(path).groupby("code").trading_date.max()
    lagging = {code: str(day) for code, day in final.items() if day < target}
    result = {"table": table, "assets": len(final), "rows_added": added, "new_assets": new_assets,
              "target": str(target), "last_date_min": str(final.min()), "last_date_max": str(final.max())}
    if lagging:
        raise RuntimeError(f"{table} 目标日 {target} 仍缺行的标的 {len(lagging)} 只：{lagging}；已新增 {added} 行")
    return result


def _update_futures_main(ctx):
    """国内期货主连日线增量（新浪）：每个主连从本地末日次日补到交易日，重跑按 (symbol, trading_date) 去重。"""
    path = OTHER_ASSETS_ROOT / "futures_main.parquet"
    old = pd.read_parquet(path)
    target = ctx.trade_date
    meta = old.drop_duplicates("symbol", keep="last").set_index("symbol")[FUTURES_META]
    frames = []
    for symbol, last_day in old.groupby("symbol").trading_date.max().items():
        if last_day >= target:
            continue
        frame = ak.futures_main_sina(symbol=symbol, start_date=(last_day + timedelta(days=1)).strftime("%Y%m%d"),
                                     end_date=target.strftime("%Y%m%d"))
        if frame is None or frame.empty:
            continue
        frame = frame.rename(columns={"日期": "trading_date", "开盘价": "open", "最高价": "high", "最低价": "low",
                                      "收盘价": "close", "成交量": "volume", "持仓量": "open_interest"})
        frame["trading_date"] = pd.to_datetime(frame["trading_date"]).dt.date
        frame = frame[(frame.trading_date > last_day) & (frame.trading_date <= target)].copy()
        frame["symbol"] = symbol
        for column in FUTURES_META:
            frame[column] = meta.loc[symbol, column]
        for column in ("open", "high", "low", "close"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in ("volume", "open_interest"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype("int64")
        frames.append(frame[old.columns])
    new = _closed_days(pd.concat(frames, ignore_index=True), target) if frames else old.iloc[0:0]
    added = _merge_parquet(path, new, ["symbol", "trading_date"]) if len(new) else 0
    final = pd.read_parquet(path).groupby("symbol").trading_date.max()
    lagging = {symbol: str(day) for symbol, day in final.items() if day < target}
    result = {"table": "futures_main", "assets": len(final), "rows_added": added, "target": str(target),
              "last_date_min": str(final.min()), "last_date_max": str(final.max())}
    if lagging:
        raise RuntimeError(f"futures_main 目标日 {target} 仍缺行的主连 {len(lagging)} 个：{lagging}；已新增 {added} 行")
    return result


def other_assets_job(ctx):
    """REITs、商品 LOF、国内期货主连的每日增量（`std/other_assets`）；新增行数、末日和缺口逐表进作业明细。"""
    client = tdx.open_client()
    try:
        for table in TDX_META:
            ctx.item(table, "tdx", f"other_assets_{table}", lambda t=table: _update_tdx_table(ctx, client, t))
    finally:
        client.disconnect()
    ctx.item("futures_main", "sina", "other_assets_futures_main", lambda: _update_futures_main(ctx))
    manifest = OTHER_ASSETS_ROOT / "manifest.json"
    summary = json.loads(manifest.read_text(encoding="utf-8"))
    for name, path, asset in (("reits", "reits", "code"), ("commodity_lofs", "commodity_lofs", "code"),
                              ("futures_main", "futures_main", "symbol")):
        data = pd.read_parquet(OTHER_ASSETS_ROOT / f"{path}.parquet", columns=[asset, "trading_date"])
        summary[name] = {"assets": int(data[asset].nunique()), "rows": len(data),
                         "min": str(data.trading_date.min()), "max": str(data.trading_date.max())}
    summary["updated_at_bj"] = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def etf_nav_job(ctx):
    """核心场内 ETF 与跨境 QDII ETF 单位净值每日增量（`etf_nav` 表），供折溢价监控使用。"""
    from invest.modules.allocation import engine as alloc_engine
    from invest.modules.data.etf_premium import MONITOR_ETF_CODES
    from invest.modules.industry import etf

    codes = sorted(set(MONITOR_ETF_CODES) | set(etf.ETF_UNIVERSE) | {c for c, *_ in alloc_engine.GLOBAL_ETFS})
    if ctx.sample is not None:
        codes = codes[:ctx.sample]
    ctx.detail["etf_count"] = len(codes)
    ctx.detail["codes"] = codes
    for code in codes:
        def fetch(c=code):
            rows = etf.fetch_nav([c], pages=2)
            res = rows[0]
            if not res["ok"]:
                raise RuntimeError(res["error"] or f"{c} 净值抓取失败")
            return res
        ctx.item(f"etf_nav:{code}", "tiantian", "etf_nav", fetch, {"code": code})
    ctx.item("etf_iopv:all", "tencent", "etf_nav", lambda: etf.fetch_iopv(codes), {"count": len(codes)})


def otc_funds_job(ctx):
    """场外开放式与 ETF 联接基金每日净值与申赎限额增量（`std/otc_funds/`）。"""
    from invest.modules.data import otc_funds

    def fetch():
        res = otc_funds.refresh_otc_funds()
        ctx.detail.update({k: res.get(k) for k in ("count", "as_of", "history_rows", "errors")})
        return res

    ctx.item("otc_funds", "tiantian", "otc_funds", fetch)


JOBS = {
    "calendar": calendar_job, "securities": securities_job, "snapshot": snapshot_job,
    "minute": minute_job, "fund_flow": fund_flow_job, "concept_cons": concept_job,
    "industry_cons": industry_job, "sw_cons": sw_job, "index_cons": index_job,
    "sw_third_compare": sw_third_compare_job,
    "pcf": pcf_job, "news": news_job, "corporate_actions": corporate_actions_job,
    "other_assets": other_assets_job, "etf_nav": etf_nav_job, "otc_funds": otc_funds_job,
}
