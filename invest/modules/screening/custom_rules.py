"""规则中心的版本、时点扫描与研究。撮合、费用、账户账本沿用模拟模块。"""
from __future__ import annotations

import hashlib
import json
import operator
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from itertools import product
from statistics import mean
from uuid import uuid4

import numpy as np
import pandas as pd

from invest.modules.data import DAILY_ROOT, STD_SECURITIES_PATH
from invest.modules.data.financials import FINANCIALS_ROOT
from invest.modules.screening import features, filters, rules
from invest.modules.screening.scan import connect as connect_rules
from invest.modules.simulation import candidates as sim, report_cache, store, strategy
from invest.platform import calendar
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, RAW_ROOT

REPORT_DB = DATA_ROOT / "报告缓存" / "规则中心.sqlite"
ENGINE_VERSION = 1
BJ = timezone(timedelta(hours=8))
OPERATORS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le,
             "=": operator.eq, "!=": operator.ne}
FIELDS = {
    "ma_stack": "均线多头（1＝是，0＝否）", "v_ratio": "量比", "ret1": "当日涨跌幅（小数）",
    "ret5": "5 日涨跌幅（小数）", "rsi14": "RSI14", "macd_hist": "MACD 柱",
    "pe": "PE（TTM）", "pb": "PB", "roe": "ROE（TTM，小数）", "yield": "近 12 月股息率（小数）",
    "market_cap": "总市值（元）", "debt_ratio": "资产负债率（小数）", "close": "收盘价（元）",
    "listed_days": "上市自然日数", "is_st": "风险警示（1＝是，0＝否）",
}
FUND_FIELDS = {"pe", "pb", "roe", "yield", "market_cap", "debt_ratio"}
NAMES = report_cache.RULE_NAMES
MASTERS = {
    "magic": ("神奇公式", "按 ROE（TTM）从高到低与 PE（TTM）从低到高分别排名，名次相加等权排序。",
              {"roe_min": 0.10, "pe_max": 30.0, "limit": 50}),
    "graham": ("格雷厄姆安全边际", "正 PE、正 PB、PE×PB、连续盈利年数与近 12 个月现金股息率同时达标。",
               {"pe_max": 15.0, "pb_max": 1.5, "product_max": 22.5, "profit_years": 3, "yield_min": 0.01, "limit": 50}),
    "dividend": ("高股息低估", "现金股息率达标，正 PE 位于当日有数据股票的低分位，且资产负债率达标。",
                 {"yield_min": 0.03, "pe_quantile_max": 0.35, "debt_max": 0.70, "limit": 50}),
}
PARAM_NAMES = {
    "ma_short": "短均线周期", "ma_long": "长均线周期", "ma_ratio_min": "短长均线比下限",
    "ma_ratio_max": "短长均线比上限", "ret5_floor": "5 日涨幅底线", "bias_max": "价格相对均线倍数上限",
    "v_min": "量比下限", "v_max": "量比上限", "p_min": "收盘在当日振幅中位置下限",
    "h60_floor": "距 60 日最高价阈值", "v_alt_min": "替代量比下限", "ret10_floor": "10 日涨幅底线",
    "dist_ma20_max": "距 MA20 上限", "dist_ma60_max": "距 MA60 上限", "dist_ma5_max": "距 MA5 上限",
    "dist_ma10_max": "距 MA10 上限", "shadow_body_multiple": "下影相对实体倍数",
    "shadow_span_min": "下影占振幅下限", "flat_body_ratio": "窄实体占振幅上限",
    "flat_p_min": "窄实体收盘位置下限", "rebound_p_min": "反弹收盘位置下限",
    "entry_window": "入场高点通道周期", "exit_window": "退出低点通道周期", "v5_min": "5/20 日均量比下限",
    "v_strong": "强势量比下限", "turnover_min": "换手率下限", "stall_v_min": "滞涨量比下限",
    "stall_p_max": "滞涨收盘位置上限", "stall_ret5_max": "滞涨 5 日涨幅上限",
    "no_limit_window": "涨停回看周期", "bottom_window": "底部区间周期", "bottom_position_max": "底部区间位置上限",
    "ma60_tolerance": "昨收相对 MA60 倍数上限", "ma20_ma60_max": "MA20/MA60 上限",
    "limit_up_min": "回看期内涨停次数下限", "rsi_oversold": "RSI 超卖阈值", "lookback_years": "估值回看年数",
    "min_history_years": "最低估值历史年数", "quantile_max": "自身估值分位上限", "l60_floor": "离 60 日最低价上限",
    "roe_min": "ROE 下限", "pe_max": "PE 上限", "pb_max": "PB 上限", "product_max": "PE×PB 上限",
    "profit_years": "连续盈利年数下限", "yield_min": "股息率下限", "limit": "返回股数上限",
    "pe_quantile_max": "横截面 PE 分位上限", "debt_max": "资产负债率上限",
}
for _period in (1, 3, 5, 10, 20):
    for _bound, _label in (("min", "下限"), ("max", "上限"), ("floor", "底线")):
        PARAM_NAMES.setdefault(f"ret{_period}_{_bound}", f"{_period} 日涨幅{_label}")


def _definitions(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS custom_rule_def (
        rule_id TEXT PRIMARY KEY, base_id TEXT NOT NULL, name TEXT NOT NULL,
        expression_json TEXT, created_at TEXT NOT NULL)""")


def definitions():
    """内置原版来自源码与登记表，另存版本及组合规则来自同一业务库。"""
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        registered = {key: (params, description) for key, params, description in conn.execute(
            "SELECT rule_id, params_json, description FROM rule_def")}
        result = {}
        for rule_id, rule in rules.RULES.items():
            params, description = registered.get(rule_id, (rule.params_json, rule.description))
            result[rule_id] = dict(rule_id=rule_id, base_id=rule_id, name=NAMES[rule_id],
                                   params=json.loads(params), description=description, expression=None)
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='custom_rule_def'").fetchone():
            return result
        for key, base, name, expression, params, description in conn.execute(
                "SELECT c.rule_id, c.base_id, c.name, c.expression_json, d.params_json, d.description "
                "FROM custom_rule_def c JOIN rule_def d USING(rule_id) ORDER BY c.created_at"):
            result[key] = dict(rule_id=key, base_id=base, name=name, params=json.loads(params),
                               description=description, expression=None if expression is None else json.loads(expression))
    return result


def cast_params(defaults, supplied):
    return {key: (type(value)(supplied[key]) if key in supplied else value)
            for key, value in defaults.items()}


def describe(expression):
    joiner = " 且 " if expression["match"] == "all" else " 或 "
    return joiner.join(f"{FIELDS[c['field']]} {c['op']} {c['value']:g}" for c in expression["conditions"])


def save_rule(base, params, name=None, expression=None):
    """单条 INSERT 分配版本号，原始定义与已登记版本保持可复现。"""
    source = definitions()[base] if base else None
    base_id = source["base_id"] if source else ""
    if expression is None and source:
        expression = source["expression"]
    if expression is not None:
        defaults = {f"condition_{i+1}": row["value"] for i, row in enumerate(expression["conditions"])}
        params = cast_params(defaults, params)
        description = describe(_configured_expression(expression, params))
    else:
        params = cast_params(source["params"], params)
        description = rules.RULES[base_id].description.split("：", 1)[0] + "（参数见当前版本）"
    slug = base.split("@")[0] if base and not name else f"custom_{uuid4().hex[:10]}"
    label = name or source["name"]
    with closing(connect_rules()) as conn, conn:
        _definitions(conn)
        key, version = conn.execute(
            """INSERT INTO rule_def (rule_id, version, rule_hash, params_json, description, status, registered_at)
               SELECT ? || '@' || (COALESCE(MAX(version),1*?) + 1), COALESCE(MAX(version),1*?) + 1,
                      ?, ?, ?, 'ACTIVE', ? FROM rule_def WHERE substr(rule_id,1,instr(rule_id,'@')-1)=?
               RETURNING rule_id, version""",
            (slug, int(not name and bool(base)), int(not name and bool(base)), '', json.dumps(params, ensure_ascii=False),
             description, datetime.now(BJ).isoformat(), slug)).fetchone()
        payload = (key, params, base_id, expression)
        conn.execute("UPDATE rule_def SET rule_hash=? WHERE rule_id=?", (_digest(payload), key))
        conn.execute("INSERT INTO custom_rule_def VALUES (?, ?, ?, ?, ?)",
                     (key, base_id, label, None if expression is None else json.dumps(expression), datetime.now(BJ).isoformat()))
    return {"rule_id": key, "version": version, "name": label}


def _configured_expression(expression, params):
    return {**expression, "conditions": [{**row, "value": params[f"condition_{i+1}"]}
            for i, row in enumerate(expression["conditions"])]}


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=report_cache._encode).encode()).hexdigest()


def latest_day():
    path = sorted(DAILY_ROOT.glob("year=*/part-000.parquet"))[-1]
    return pd.Timestamp(pd.read_parquet(path, columns=["trading_date"])["trading_date"].max()).date()


def _universe(start, end, codes):
    std = pd.read_parquet(STD_SECURITIES_PATH)
    for key in ("valid_from", "valid_to", "list_date", "delist_date"):
        std[key] = pd.to_datetime(std[key])
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    mask = (std.instrument_type.eq("STOCK") & std.valid_from.le(hi)
            & (std.valid_to.isna() | std.valid_to.gt(lo))
            & (std.list_date.isna() | std.list_date.le(hi))
            & (std.delist_date.isna() | std.delist_date.gt(lo)))
    if codes:
        mask &= std.code.isin(codes)
    return std[mask].sort_values("valid_from").drop_duplicates("security_id", keep="last")


# 财报及股本按真正可见时间推进，当前表回补仅从实际采集时刻起可用。
FIN_ITEMS = ("net_income_parent", "eps_basic", "equity_parent", "total_assets", "total_liabilities")


def _financials(ids, end):
    cutoff = pd.Timestamp(end, tz=BJ) + pd.Timedelta(days=1)
    tables = [pd.read_parquet(path, columns=["security_id", "report_date", "source", "std_item", "value",
              "asset_class", "available_at", "version_seen_at"],
              filters=[[('security_id', 'in', ids), ('std_item', 'in', FIN_ITEMS)]])
              for path in sorted(FINANCIALS_ROOT.glob("year=*/*.parquet"))]
    if not tables:
        return {}
    frame = pd.concat(tables, ignore_index=True).dropna(subset=["value", "available_at", "version_seen_at"])
    frame["visible"] = frame["available_at"].where(frame.available_at >= frame.version_seen_at, frame.version_seen_at)
    frame = frame.loc[frame.visible < cutoff].sort_values(["visible", "version_seen_at"])
    frame["value"] = frame.value.astype(float)
    return {identity: list(group.itertuples(index=False)) for identity, group in frame.groupby("security_id", sort=False)}


def _shares(end):
    """批量读取已归档腾讯快照第 73 字段，采用项目已核实的总股数口径。"""
    by_code = defaultdict(list)
    cut = datetime.combine(end + timedelta(days=1), datetime.min.time(), BJ)
    root = RAW_ROOT / "tencent" / "spot_quotes_http"
    for path in sorted(root.glob("dt=*/*.bin")):
        if date.fromisoformat(path.parent.name[3:]) > end:
            break
        meta = json.loads(path.with_suffix(".bin.meta.json").read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(meta["fetched_at"])
        if fetched_at >= cut:
            continue
        for code, line in re.findall(r'v_((?:sh|sz|bj)\d{6})="([^"]*)"', path.read_bytes().decode("gb18030")):
            values = line.split("~")
            if len(values) <= 73 or not values[30] or not values[73]:
                continue
            quote_at = datetime.strptime(values[30], "%Y%m%d%H%M%S").replace(tzinfo=BJ)
            by_code[code].append((max(quote_at, fetched_at), float(values[73]),
                                  float(values[72]) if values[72] else np.nan))
    return {code: sorted(rows) for code, rows in by_code.items()}


def _period_metrics(state):
    def current(key):
        choices = [(period, source != "sina", value) for (field, source, period), value in state.items() if field == key]
        return min(choices, key=lambda item: (-item[0].toordinal(), item[1]))[2] if choices else np.nan

    def trailing(key):
        periods = {period for field, _, period in state if field == key}
        if periods:
            newest = max(periods)
            for source in ("sina", "eastmoney"):
                values = [state.get((key, source, newest))]
                if newest.month != 12:
                    values += [state.get((key, source, date(newest.year-1, 12, 31))),
                               state.get((key, source, newest.replace(year=newest.year-1)))]
                if None not in values:
                    return values[0] if len(values) == 1 else values[0] + values[1] - values[2]
        return np.nan

    annual = {period for field, _, period in state if field == "net_income_parent" and period.month == 12}
    consecutive = np.nan
    if annual:
        period, consecutive = max(annual), 0
        while period in annual:
            profit = next(state["net_income_parent", source, period] for source in ("sina", "eastmoney")
                          if ("net_income_parent", source, period) in state)
            if profit <= 0:
                break
            consecutive += 1
            period = period.replace(year=period.year-1)
    return (trailing("net_income_parent"), trailing("eps_basic"), current("equity_parent"),
            current("total_assets"), current("total_liabilities"), consecutive)


def _enrich(frame, security, financials, quotes, actions, live_at=None):
    columns = ["profit", "eps", "equity", "assets", "liabilities", "profit_years", "shares", "float_shares", "finance"]
    by_day, state = [], {}
    index, quote_idx, finance = 0, 0, False
    share = floating = np.nan
    quote_time = None
    metrics = (np.nan,) * 6
    instants = pd.to_datetime(frame.trading_date).dt.tz_localize(BJ) + pd.Timedelta(hours=15)
    for i, instant in enumerate(instants):
        if live_at is not None and i == len(instants) - 1 and instant.date() == live_at.date():
            instant = live_at
        previous = index
        while index < len(financials) and financials[index].visible <= instant:
            row = financials[index]
            state[row.std_item, row.source, pd.Timestamp(row.report_date).date()] = row.value
            finance = row.asset_class in ("BANK", "INSURER")
            index += 1
        if index != previous:
            metrics = _period_metrics(state)
        while quote_idx < len(quotes) and quotes[quote_idx][0] <= instant:
            quote_time, share, floating = quotes[quote_idx]
            quote_idx += 1
        recent = quote_time is not None and (instant - quote_time).days <= 30
        by_day.append((*metrics, share if recent else np.nan, floating if recent else np.nan, finance))
    frame[columns] = pd.DataFrame(by_day, columns=columns, index=frame.index)
    frame["market_cap"] = frame.close * frame.shares.where(frame.shares > 0)
    # EPS 只在缺股本时提供具有财报来源的 PE，PB 不由股本金额反推。
    frame["pe"] = (frame.market_cap / frame.profit.where(frame.profit > 0)).where(
        frame.shares.notna(), frame.close / frame.eps.where(frame.eps > 0))
    frame["pb"] = frame.market_cap / frame.equity.where(frame.equity > 0)
    frame["roe"] = frame.profit / frame.equity.where(frame.equity > 0)
    frame["debt_ratio"] = frame.liabilities / frame.assets.where(frame.assets > 0)
    frame["yield"] = np.nan
    if actions is not None:
        cash = actions.loc[actions.action_type.eq("CASH_DIVIDEND") & actions.cash_per_share.notna(),
                           ["ex_date", "cash_per_share", "available_at"]].copy()
        if not cash.empty:
            effective = pd.to_datetime(cash.ex_date).dt.tz_localize(BJ) + pd.Timedelta(hours=15)
            visible = pd.to_datetime(cash.available_at, utc=True).dt.tz_convert(BJ)
            valid = visible.isna() | visible.le(effective)
            paid = cash.loc[valid].groupby("ex_date").cash_per_share.sum().astype(float)
            paid.index = pd.to_datetime(paid.index)
            dates = pd.DatetimeIndex(pd.to_datetime(frame.trading_date))
            totals = paid.reindex(paid.index.union(dates), fill_value=0).rolling("365D").sum().reindex(dates)
            frame["yield"] = (totals.where(totals > 0).to_numpy() / frame.close)


def _turnover(frame):
    if "float_shares" not in frame:
        return pd.Series(np.nan, index=frame.index)
    return frame.volume / frame.float_shares.where(frame.float_shares > 0)


def _percentile(value, days, lookback, minimum):
    index = pd.DatetimeIndex(pd.to_datetime(days))
    sample = pd.Series(value.to_numpy(), index=index)
    valid_dates = index[sample.notna()]
    if not len(valid_dates):
        return pd.Series(np.nan, index=days.index)
    rank = sample.rolling(f"{round(365.25 * lookback)}D", min_periods=2).rank(pct=True, method="max")
    rank[index < valid_dates[0] + pd.Timedelta(days=round(minimum * 365.25))] = np.nan
    return pd.Series(rank.to_numpy(), index=days.index)


def _hit(spec, frame, strict):
    params, base = spec["params"], spec["base_id"]
    if spec["expression"] is not None:
        expression = _configured_expression(spec["expression"], params)
        masks = []
        for condition in expression["conditions"]:
            column = frame[condition["field"]]
            masks.append((column.notna() & OPERATORS[condition["op"]](column, condition["value"])).to_numpy(dtype=bool, na_value=False))
        return (np.logical_and.reduce(masks) if expression["match"] == "all"
                else np.logical_or.reduce(masks)), frame.close.notna()
    if base == "value_dip@1":
        valuation = frame.pe.where(~frame.finance, frame.pb)
        rank = _percentile(valuation, frame.trading_date, params["lookback_years"], params["min_history_years"])
        hit = (rank.le(params["quantile_max"]) & frame.l60.le(abs(params["l60_floor"]))
               & frame.ret3.gt(params["ret3_floor"])
               & (frame.v_ratio.ge(params["v_min"]) | _turnover(frame).ge(params["turnover_min"]))
               & (frame.rsi14.le(params["rsi_oversold"]) | frame.macd_hist.gt(frame.macd_hist.shift())))
        return hit, strict & rank.notna()
    rule = rules.RULES[base]
    if base == "trend_breakout@1":
        frame = frame.copy()
        frame["ma20"] = frame.close.rolling(params["ma_short"]).mean()
        frame["ma60"] = frame.close.rolling(params["ma_long"]).mean()
        frame["bias20"] = frame.close / frame.ma20
    elif base == "bottom_first_limit@1":
        frame = frame.copy()
        prior = frame.close.shift()
        roll = prior.rolling(params["bottom_window"])
        span = roll.max() - roll.min()
        frame["range_pos120"] = ((prior - roll.min()) / span).mask(span.eq(0), 0.5)
        frame["limit_up_count10"] = frame.limit_up_close.shift().rolling(params["no_limit_window"]).sum()
    conditions = rule.build(frame, params)
    hit = np.logical_and.reduce([condition.passed.to_numpy() for condition in conditions])
    if base == "trend_breakout@1":
        hit &= frame.ret5.ge(params["ret5_floor"])
    elif base == "main_wave@1":
        # 换手率与量比是替代分支，行情未接流通股本时按现有量比口径。
        strong = frame.v_ratio.ge(params["v_strong"]) | _turnover(frame).ge(params["turnover_min"])
        hit = np.logical_and.reduce([(strong if c.key == "volume_strong" else c.passed).to_numpy(dtype=bool, na_value=False)
                                     for c in conditions])
    return hit, strict


def collect(specs, start, end, codes=(), *, master=False, live_at=None):
    """一遍读行情、构建基础特征，供任意多版本或参数点复用。"""
    pool = _universe(start, end, codes)
    ids = sorted(pool.security_id)
    fundamental = master or any(spec["base_id"] == "value_dip@1" or
        (spec["expression"] and any(row["field"] in FUND_FIELDS for row in spec["expression"]["conditions"]))
        for spec in specs.values())
    long_window = max((spec["params"].get(key, 0) for spec in specs.values()
                       for key in ("ma_short", "ma_long", "bottom_window", "no_limit_window", "entry_window", "exit_window")), default=0)
    years = max((spec["params"].get("lookback_years", 0) for spec in specs.values()), default=0)
    warmup = max(400, 2 * long_window + 30, int(years * 366) + 400)
    available_year = int(sorted(DAILY_ROOT.glob("year=*/part-000.parquet"))[0].parent.name[5:])
    read_start = max(date(available_year, 1, 1), start - timedelta(days=warmup))
    read_bars_from = start if master else read_start
    bars = features.load_bars(read_bars_from, end, set(ids))
    actions = features.load_actions(read_start, end)
    disclosures = _financials(ids, end) if fundamental else {}
    needs_turnover = any(spec["base_id"] in ("main_wave@1", "value_dip@1") for spec in specs.values())
    quotes = _shares(end) if fundamental or needs_turnover else {}
    limit_table, names = features.LimitTable(), filters.name_index()
    metadata = pool.set_index("security_id").to_dict("index")
    signalled, coverage, records = defaultdict(list), Counter(), []
    for identity, bars_of in bars.groupby("security_id", sort=False):
        security = {"security_id": identity, **metadata[identity]}
        corporate = actions.get(identity)
        prefix = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}[security["exchange"]]
        quote_history = quotes.get(prefix + security["code"], ())
        if master:
            frame = bars_of.loc[bars_of.trading_date.eq(end) & bars_of.volume.gt(0)].reset_index(drop=True)
            if frame.empty:
                continue
            _enrich(frame, security, disclosures.get(identity, ()), quote_history, corporate, live_at)
            columns = sorted(FUND_FIELDS | {"profit_years"})
            records.append({"code": security["code"], "name": security["name"], **frame.iloc[-1][columns].to_dict()})
            continue
        risk, delisting = filters.status_on(names, identity, filters.day_ordinals(bars_of.trading_date))
        frame = features.build_features(bars_of, corporate, security, limit_table, risk)
        frame["is_st"] = pd.Series(risk).map({"NORMAL": 0, "ST": 1, "*ST": 1, "RISK_WARNING": 1})
        frame.loc[pd.notna(risk) & (risk != "NORMAL"), "is_st"] = 1
        days = pd.to_datetime(frame.trading_date)
        frame["listed_days"] = (days - security["list_date"]).dt.days
        frame["ma_stack"] = (frame.ma5.gt(frame.ma10) & frame.ma10.gt(frame.ma20) & frame.ma20.gt(frame.ma60)).astype(float).where(frame.ma60.notna())
        in_range = frame.trading_date.between(start, end) & frame.volume.gt(0) & (delisting != True)  # noqa: E712
        if pd.notna(security["list_date"]):
            in_range &= days.ge(security["list_date"])
        if pd.notna(security["delist_date"]):
            in_range &= days.lt(security["delist_date"])
        if not in_range.any():
            continue
        if fundamental or (needs_turnover and quote_history):
            _enrich(frame, security, disclosures.get(identity, ()), quote_history, corporate, live_at)
        strict = {}
        for key, spec in specs.items():
            rule = rules.RULES.get(spec["base_id"])
            opt = rule.filter_params if rule else None
            if opt not in strict and spec["expression"] is None:
                strict[opt] = filters.check(frame, security, risk, delisting, opt).isna()
            hit, eligible = _hit(spec, frame, strict.get(opt))
            coverage[key] += int((in_range & eligible).sum())
            for day in frame.loc[in_range & eligible & hit, "trading_date"]:
                signalled[key].append((identity, day, security["exchange"]))
        if start == end:
            columns = [key for key in FIELDS if key in frame]
            row = frame.loc[in_range, columns].iloc[-1].to_dict()
            records.append({"security_id": identity, "code": security["code"], "name": security["name"], **row})
    return signalled, coverage, records


def screen(expression, day, codes=(), live_at=None):
    params = {f"condition_{i+1}": row["value"] for i, row in enumerate(expression["conditions"])}
    spec = dict(base_id="", params=params, expression=expression)
    hits, _, records = collect({"scan": spec}, day, day, codes, live_at=live_at)
    ids = {identity for identity, _, _ in hits["scan"]}
    return {"day": day, "covered": len(records), "matched": len(ids),
            "coverage": {key: sum(pd.notna(row.get(key)) for row in records) for key in FIELDS},
            "rows": [{key: row.get(key) for key in ("code", "name", *FIELDS)} for row in records if row["security_id"] in ids]}


def master_snapshot(day, codes=(), live_at=None):
    _, _, records = collect({}, day, day, codes, master=True, live_at=live_at)
    return pd.DataFrame(records, columns=["code", "name", *sorted(FUND_FIELDS), "profit_years"])


def master_screen(model, params, frame, day):
    p = cast_params(MASTERS[model][2], params)
    eligible = frame.pe.gt(0) & frame.pb.gt(0)
    if model == "magic":
        sample = frame.loc[frame.pe.gt(0) & frame.pe.le(p["pe_max"]) & frame.roe.ge(p["roe_min"])].copy()
        sample["score"] = sample.roe.rank(ascending=False) + sample.pe.rank()
        result = sample.sort_values(["score", "code"])
        required = ("pe", "roe")
    elif model == "graham":
        result = frame.loc[eligible & frame.pe.le(p["pe_max"]) & frame.pb.le(p["pb_max"])
                           & (frame.pe * frame.pb).le(p["product_max"]) & frame.profit_years.ge(p["profit_years"])
                           & frame["yield"].ge(p["yield_min"])].sort_values(["pe", "pb", "code"])
        required = ("pe", "pb", "profit_years", "yield")
    else:
        sample = frame.assign(pe_quantile=frame.pe.where(frame.pe.gt(0)).rank(pct=True, method="max"))
        result = sample.loc[sample.pe_quantile.le(p["pe_quantile_max"]) & sample["yield"].ge(p["yield_min"])
                            & sample.debt_ratio.le(p["debt_max"])].sort_values(["yield", "code"], ascending=[False, True])
        required = ("pe", "yield", "debt_ratio")
    return {"day": day, "model": MASTERS[model][0], "covered": len(frame), "matched": len(result),
            "coverage": {key: int(frame[key].notna().sum()) for key in required},
            "rows": result.head(p["limit"]).to_dict("records")}


HORIZONS = (1, 3, 5, 10, 20)


def _signals(spec, rows):
    rule_id, base = spec["rule_id"], spec["base_id"]
    horizon = sim.HORIZONS.get(base, 5)
    mode = sim.TURTLE_LOW10 if base == "turtle_breakout@1" else sim.HORIZON_EXIT
    batch = uuid4().hex
    return [sim.Candidate(f"RULES:{batch}:{i}", rule_id, identity, day,
                          calendar.session_close_utc(exchange, day), horizon, mode)
            for i, (identity, day, exchange) in enumerate(sorted(rows, key=lambda row: (row[1], row[0])))]


def _account(conn, spec, signals, market, start, end):
    """以指定连接复用 SIM-4，规则中心的回测账本与工作台既有账户各自查询。"""
    turtle = spec["base_id"] == "turtle_breakout@1"
    policy = strategy.Policy(exit_mode=sim.TURTLE_LOW10 if turtle else sim.HORIZON_EXIT,
                             turtle_window=spec["params"].get("exit_window", sim.TURTLE_EXIT_WINDOW))
    run_id = uuid4().hex
    account_id = f"SIM:{run_id}"
    params = json.loads(store.to_json(policy.row()))
    state = strategy.AccountState(strategy.Account(account_id, "BACKTEST", "CNY",
                                  opening_cash=policy.opening_cash, opening_as_of=start), rules=market.rules)
    row = dict(account_id=account_id, name=spec["name"], run_id=run_id,
               scenario=policy.scenario.value, policy_json=params, rule_ids=[spec["rule_id"]],
               start_day=start, current_day=None, status="RUNNING", created_at=datetime.now(BJ).isoformat())
    with conn:
        store.save_run(conn, run_id, policy.scenario, params, start, end)
        strategy.save_state(conn, state)
        store.save_account(conn, row)
    context = strategy._Run(conn, row, market)
    by_day = defaultdict(list)
    for signal in signals:
        by_day[signal.signal_day].append(signal)
    days = [day for day in market.days if start <= day <= end]
    for day in days:
        nav = context.step(day, by_day[day])
        strategy._record(conn, context, day, nav, None)
    with conn:
        conn.execute("UPDATE sim_run SET status='COMPLETED' WHERE run_id=?", (run_id,))
        store.update_account(conn, account_id, days[-1], end, "COMPLETED")
    report = report_cache._account_report(conn, row, params, market.benchmark)
    closed = [position["realized_pnl"] for position in context.positions.values() if position["status"] == "CLOSED"]
    curve = [item["nav"] for item in report["nav_series"]]
    # 缺估值的相邻区间跳过，避免把多日收益当作一日。现金起点计入首日。
    returns = [float(current / prior - 1) for prior, current in zip([policy.opening_cash, *curve], curve)
               if prior and current is not None]
    volatility = np.std(returns, ddof=1) if len(returns) >= 2 else 0
    result = {key: report[key] for key in ("run_id", "annualized", "max_drawdown", "total_return", "win_rate",
                                           "closed_positions", "open_positions", "fill_count", "benchmark", "unvalued_days")}
    result.update(sharpe=float(np.sqrt(252) * mean(returns) / volatility) if volatility > 0 else None,
                  payoff=_payoff(closed), excess=None if report["benchmark"] is None or report["total_return"] is None
                  else report["total_return"] - report["benchmark"])
    return result


def _payoff(values):
    gains, losses = [v for v in values if v > 0], [v for v in values if v < 0]
    return mean(gains) / -mean(losses) if gains and losses else None


def _event_study(signals, market):
    result, outcomes = [], []
    for horizon in HORIZONS:
        rows = [sim.evaluate(replace(signal, candidate_id=f"{signal.candidate_id}:T{horizon}",
                                     horizon=horizon, exit_mode=sim.HORIZON_EXIT),
                             sim.Scenario.OPEN_SCENARIO, market).row() for signal in signals]
        closed = [row["r"] for row in rows if row["state"] == "CLOSED" and row["r"] is not None]
        stats = sim._stats(closed) or {}
        result.append(dict(horizon=horizon, signals=len(rows), closed=len(closed), mean=stats.get("mean"),
                           median=stats.get("median"), win_rate=stats.get("win_rate"), payoff=_payoff(closed),
                           histogram=report_cache._histogram(rows), states=dict(Counter(row["state"] for row in rows))))
        outcomes.extend(rows)
    return result, outcomes


def jsonable(value):
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return report_cache._encode(value)


def _report_conn(path):
    if path != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE IF NOT EXISTS rules_center_report (
        report_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)""")
    store.init_schema(conn)
    strategy.init_ledger(conn)
    return conn


def report_list(limit=12):
    if not REPORT_DB.exists():
        return []
    with closing(sqlite3.connect(REPORT_DB)) as conn:
        rows = conn.execute("SELECT report_id, created_at, json_extract(payload,'$.start'), "
                            "json_extract(payload,'$.end'), json_extract(payload,'$.codes'), "
                            "json_array_length(payload,'$.rules') FROM rules_center_report "
                            "ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(report_id=key, created_at=created, start=start, end=end, codes=json.loads(codes), rules=count)
            for key, created, start, end, codes, count in rows]


def get_report(report_id):
    with closing(sqlite3.connect(REPORT_DB)) as conn:
        row = conn.execute("SELECT payload FROM rules_center_report WHERE report_id=?", (report_id,)).fetchone()
    return json.loads(row[0]) if row else None


def _market(groups, start, end):
    ids = {signal.security_id for group in groups for signal in group}
    if ids:
        sim.use_bulk_risk_status()
    return sim.Market.load(ids, start - timedelta(days=90), end)


def backtest(specs, start, end, codes=(), refresh=False):
    key = _digest((ENGINE_VERSION, specs, start, end, codes))[:24]
    if REPORT_DB.exists() and not refresh:
        cached = get_report(key)
        if cached is not None:
            return cached
    hits, coverage, _ = collect(specs, start, end, codes)
    groups = {rule: _signals(spec, hits[rule]) for rule, spec in specs.items()}
    market = _market(groups.values(), start, end)
    result = []
    with closing(_report_conn(REPORT_DB)) as conn:
        for rule, spec in specs.items():
            signals = groups[rule]
            account = _account(conn, spec, signals, market, start, end)
            event, outcomes = _event_study(signals, market)
            store.save_outcomes(conn, outcomes)
            result.append(dict(rule_id=rule, name=spec["name"], eligible=int(coverage[rule]), signals=len(signals),
                               account=account if coverage[rule] else {**account, **dict.fromkeys((
                                   "annualized", "max_drawdown", "total_return", "sharpe", "excess"))},
                               event_study=event))
        payload = jsonable(dict(report_id=key, start=start, end=end, codes=codes, rules=result))
        with conn:
            conn.execute("INSERT OR REPLACE INTO rules_center_report VALUES (?, ?, ?)",
                         (key, datetime.now(BJ).isoformat(), json.dumps(payload, ensure_ascii=False)))
    return payload


def grid_specs(spec, axes):
    xs, ys = ([axis["minimum"] + i * (axis["maximum"] - axis["minimum"]) / (axis["steps"] - 1)
               for i in range(axis["steps"])] for axis in axes)
    axis_names = [axis["parameter"] for axis in axes]
    def values(points, name):
        kind = type(spec["params"][name])
        return list(dict.fromkeys(round(point) if kind is int else round(point, 12) for point in points))
    xs, ys = values(xs, axis_names[0]), values(ys, axis_names[1])
    variants = {f"{xi},{yi}": {**spec, "params": {**spec["params"], **dict(zip(axis_names, (x, y)))}}
                for (xi, x), (yi, y) in product(enumerate(xs), enumerate(ys))}
    return xs, ys, variants


def _grid_inputs(spec, start, end, codes, axes):
    xs, ys, variants = grid_specs(spec, axes)
    hits, coverage, _ = collect(variants, start, end, codes)
    groups = {key: _signals(variant, hits[key]) for key, variant in variants.items()}
    return xs, ys, variants, groups, coverage


def sensitivity(spec, start, end, codes, axes):
    xs, ys, variants, groups, coverage = _grid_inputs(spec, start, end, codes, axes)
    market = _market(groups.values(), start, end)
    points = []
    with closing(_report_conn(":memory:")) as conn:
        for key, variant in variants.items():
            x, y = map(int, key.split(","))
            account = _account(conn, variant, groups[key], market, start, end)
            points.append(dict(x=x, y=y, signals=len(groups[key]), eligible=int(coverage[key]), account=account))
    return jsonable(dict(axes=axes, x=xs, y=ys, start=start, end=end, points=points))


def _market_until(market, stop):
    """训练市场的末日严格截断，估值与撮合都不读取测试窗口。"""
    return sim.Market(market.securities, market.bars, [day for day in market.days if day <= stop],
                      {day: price for day, price in market.benchmark.items() if day <= stop},
                      market.benchmark_label, market.rules, market.benchmark_code)


def walk_forward(spec, start, end, codes, axes, train_days, test_days):
    xs, ys, variants, groups, _ = _grid_inputs(spec, start, end, codes, axes)
    market = _market(groups.values(), start, end)
    days = [day for day in market.days if start <= day <= end]
    windows = []
    with closing(_report_conn(":memory:")) as conn:
        for offset in range(0, len(days) - train_days - test_days + 1, test_days):
            t0, t1, s0, s1 = (days[offset + j] for j in (0, train_days-1, train_days, train_days+test_days-1))
            train_market = _market_until(market, t1)
            rated = []
            for key, variant in variants.items():
                train = [item for item in groups[key] if t0 <= item.signal_day <= t1]
                if not train:
                    continue
                score = _account(conn, variant, train, train_market, t0, t1)
                if score["fill_count"] > 0 and score["total_return"] is not None:
                    rated.append((score["total_return"], key, score))
            if not rated:
                windows.append(dict(train_start=t0, train_end=t1, test_start=s0, test_end=s1,
                                    chosen=None, train=None, test=None, decay=None))
                continue
            _, key, train = max(rated, key=lambda item: item[0])
            x, y = map(int, key.split(","))
            test = _account(conn, variants[key], [item for item in groups[key] if s0 <= item.signal_day <= s1],
                            _market_until(market, s1), s0, s1)
            before, after = train["annualized"], test["annualized"]
            decay = (before - after) / abs(before) if before and after is not None else None
            windows.append(dict(train_start=t0, train_end=t1, test_start=s0, test_end=s1,
                                chosen=[xs[x], ys[y]], train=train, test=test, decay=decay))
    return jsonable(dict(axes=axes, train_days=train_days, test_days=test_days, windows=windows))
