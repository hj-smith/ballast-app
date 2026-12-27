"""UI-1 研究页签共用的本地输入、估值和持久化。"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal

import duckdb
import numpy as np
import pandas as pd

from invest.app import kit
from invest.modules.data.bars import DAILY_ROOT, PART_NAME
from invest.modules.data.financials import FINANCIALS_ROOT, _visible
from invest.modules.valuation import company, models, store
from invest.platform.runtime.paths import BUSINESS_DB, RAW_ROOT, STD_ROOT

D = Decimal
ZERO, ONE = D(0), D(1)
CATEGORIES = {"BANK": "银行", "INSURER": "保险", "GENERIC": "普通工商", "CYCLICAL": "周期行业",
              "ETF": "ETF", "OTHER_FINANCIAL": "其他金融", "UNKNOWN": "分类缺失"}


def number(value):
    return None if pd.isna(value) else value


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def financial_rows(security_id):
    """同 financials 的标准表和时点字段，跨分区并行下推过滤，只投影页签所用列。"""
    columns = ["security_id", "report_date", "statement", "std_item", "source", "scope", "asset_class",
               "value", "notice_date", "available_at", "version_seen_at", "pit_evidence", "raw_ref"]

    def read():
        files = list(FINANCIALS_ROOT.glob("year=*/*.parquet"))
        if not files:
            return pd.DataFrame(columns=columns)
        with closing(duckdb.connect(config={"threads": 4})) as conn:
            return conn.sql(f"SELECT {','.join(columns)} FROM read_parquet(?,hive_partitioning=false) WHERE security_id=?",
                            params=[[str(file) for file in files], security_id]).to_arrow_table().to_pandas()

    fin_files = sorted(FINANCIALS_ROOT.glob("year=*/*.parquet"))[-2:] if FINANCIALS_ROOT.is_dir() else []
    return kit.cached_sig(("research-financials", security_id), kit.files_sig(fin_files), read)


def chosen(rows):
    """同财报研究接口，按来源取最新版本，优先取新浪的非空值。"""
    if rows.empty:
        return rows
    return (rows.sort_values(["source", "version_seen_at"], ascending=[False, False])
            .drop_duplicates(["report_date", "statement", "std_item", "source"])
            .dropna(subset=["value"]).drop_duplicates(["report_date", "statement", "std_item"]))


def by_period(rows):
    result = {}
    for row in chosen(rows).itertuples():
        value = row.value
        if row.std_item == "cet1_ratio" and value is not None:
            dec = Decimal(str(value))
            value = (dec * Decimal(100) if dec <= ONE else dec).quantize(Decimal("0.01"))
        result.setdefault(row.report_date, {})[row.std_item] = value
    return result


def flows(rows):
    """同一来源和合并范围累加 TTM，优先新浪。"""
    if rows.empty:
        return {}
    latest = (rows.sort_values("version_seen_at").drop_duplicates(["source", "scope", "report_date", "std_item"], keep="last")
              .dropna(subset=["value"]))
    reports = {}
    for row in latest.itertuples():
        reports.setdefault((row.source, row.scope), {}).setdefault(row.report_date, {})[row.std_item] = row.value
    result = {}
    for key in sorted(reports):
        periods = reports[key]
        for period, values in periods.items():
            current = result.setdefault(period, {})
            last_year = periods.get(date(period.year - 1, 12, 31), {})
            comparable = periods.get(date(period.year - 1, period.month, period.day), {})
            for item, value in values.items():
                if period.month == 12:
                    current[item] = value
                elif item in last_year and item in comparable:
                    current[item] = value + last_year[item] - comparable[item]
    return result


def recent_bars(security_id, years=10):
    def read():
        end = kit.today()
        files = [str(path) for year in range(end.year - years, end.year + 1)
                 if (path := DAILY_ROOT / f"year={year}" / PART_NAME).is_file()]
        if not files:
            return pd.DataFrame(columns=["trading_date", "close"])
        with closing(duckdb.connect(config={"threads": 4})) as conn:
            return conn.sql("SELECT trading_date,close FROM read_parquet(?,hive_partitioning=false) "
                            "WHERE security_id=? AND trading_date<=? ORDER BY trading_date",
                            params=[files, security_id, end]).to_arrow_table().to_pandas()

    bar_files = sorted(DAILY_ROOT.glob("year=*/*.parquet"))[-2:] if DAILY_ROOT.is_dir() else []
    return kit.cached_sig(("research-raw-bars", security_id, years), (kit.today(), kit.files_sig(bar_files)), read)


def cash_actions(security_id):
    ca_path = STD_ROOT / "corporate_actions" / "corporate_actions.parquet"
    return kit.cached_sig(("research-actions", security_id), kit.file_sig(ca_path), lambda: kit.actions_of(security_id))


def market_shares(sec):
    """腾讯收盘快照的公开字段 72 流通股/份、73 总股/份。"""
    symbol = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}[sec["exchange"]] + sec["code"]

    def scan():
        paths = sorted((RAW_ROOT / "tencent" / "spot_quotes_http").glob("dt=*"), reverse=True)
        for folder in paths[:3]:
            for path in sorted(folder.glob("*.bin"), reverse=True):
                match = re.search(r'v_' + symbol + r'="([^"]+)"', path.read_bytes().decode("gb18030"))
                if match:
                    fields = match[1].split("~")
                    if len(fields) > 73:
                        return {"date": datetime.strptime(fields[30][:8], "%Y%m%d").date(),
                                "float": D(fields[72]) if fields[72] else None,
                                "total": D(fields[73]) if fields[73] else None}
        return {"date": None, "float": None, "total": None}

    return kit.cached(("research-shares", symbol), 300, scan)


def research_run(sec):
    sid = sec["security_id"]
    run = store.load_latest_valuation(sid)
    if run:
        return run
    category = (sec["instrument_type"] if sec["instrument_type"] != "STOCK" else
                kit.cached(("research-asset-class", sid), 3600,
                           lambda: company.asset_class(sid, kit.today()))["asset_class"])
    return {"run_id": None, "asset_class": category, "params": company.DEFAULT_PARAMS,
            "results": [], "inputs": {}, "as_of": None}


def implemented_cash(security_id):
    cash = cash_actions(security_id)
    return cash[(cash.action_type == "CASH_DIVIDEND") & cash.plan_status.str.startswith("实施", na=False)].dropna(subset=["cash_per_share"])


def historical(sec, rows, shares):
    sid = sec["security_id"]
    bars = recent_bars(sid, 10)
    keys = ("市盈率 PE", "市净率 PB", "市销率 PS", "股息率 %")
    if bars.empty:
        return {"price": None, "date": None, "metrics": [], "days": [], "series": []}
    visible = rows.dropna(subset=["available_at"]).sort_values("available_at") if rows is not None else pd.DataFrame()
    last_day = bars.trading_date.iloc[-1]
    visible = visible[visible.available_at.dt.tz_convert(kit.BJ).dt.date <= last_day] if len(visible) else visible
    current = by_period(visible)
    anchor_capital = next((current[p]["share_capital_amount"] for p in sorted(current, reverse=True)
                           if "share_capital_amount" in current[p]), None)
    stages = {}
    if len(visible):
        stamps = visible.available_at.dt.tz_convert(kit.BJ).dt.tz_localize(None)
        effective = (stamps.dt.normalize() + pd.to_timedelta((stamps.dt.hour >= 15).astype(int), unit="D")).dt.date
        # 日线起点以前只需要一次初始状态。以后每个披露日更新来源内的最新版本。
        relevant = {"share_capital_amount", "equity_parent", "other_equity_instruments", "revenue",
                    "eps_basic", "net_income_parent", "perpetual_equity_distribution", "preferred_equity_distribution"}
        source_values = {}
        for day, changes in visible[visible.std_item.isin(relevant)].groupby(effective.clip(lower=bars.trading_date.iloc[0])):
            for row in changes.itertuples():
                key = (row.report_date, row.source, row.scope, row.std_item)
                old = source_values.get(key)
                if old is None or row.version_seen_at >= old.version_seen_at:
                    source_values[key] = row
            period = max((p for (p, _, _, _), row in source_values.items() if row.value is not None), default=None)
            if period is None:
                continue

            def item(name, trailing=False):
                for source in ("sina", "eastmoney"):
                    periods = [period]
                    if trailing and period.month != 12:
                        periods += [date(period.year - 1, 12, 31), date(period.year - 1, period.month, period.day)]
                    entries = [source_values.get((p, source, "合并", name)) for p in periods]
                    if all(row is not None and row.value is not None for row in entries):
                        values = [row.value for row in entries]
                        return values[0] if len(values) == 1 else values[0] + values[1] - values[2]
                return None

            capital = ratio(item("share_capital_amount"), anchor_capital)
            share_count = shares["total"] * capital if capital is not None and shares["total"] else None
            equity, other = item("equity_parent"), item("other_equity_instruments")
            book = equity - other if equity is not None and other is not None else equity
            profit = item("net_income_parent", trailing=True)
            distributions = [item(name, trailing=True) for name in ("perpetual_equity_distribution", "preferred_equity_distribution")]
            if profit is not None and all(x is not None for x in distributions):
                profit -= sum(distributions)
            eps = ratio(profit, share_count)
            stages[day] = (eps if eps is not None else item("eps_basic", trailing=True), ratio(book, share_count),
                           ratio(item("revenue", trailing=True), share_count))
    days = bars.trading_date.tolist()
    dates = np.array(days, dtype="datetime64[D]")
    closes = bars.close.to_numpy(dtype=float)
    history = np.full((len(bars), 4), np.nan)
    if stages:
        positions = np.searchsorted(np.array(list(stages), dtype="datetime64[D]"), dates, side="right") - 1
        denominators = np.array(list(stages.values()), dtype=float)[positions]
        valid = (positions[:, None] >= 0) & (denominators > 0)
        np.divide(closes[:, None], denominators, out=history[:, :3], where=valid)
    cash = implemented_cash(sid)
    if len(cash):
        ex = np.array(cash.ex_date, dtype="datetime64[D]")
        sums = np.r_[0, cash.cash_per_share.to_numpy(dtype=float).cumsum()]
        dividend = sums[np.searchsorted(ex, dates, side="right")] - sums[
            np.searchsorted(ex, dates - np.timedelta64(365, "D"), side="right")]
        valid = (dates >= ex[0] + np.timedelta64(365, "D")) & (closes > 0)
        np.divide(dividend * 100, closes, out=history[:, 3], where=valid)
    elif sec.get("instrument_type") == "ETF":
        # 场内 ETF 现金分红存储在 std/etf_actions/actions.parquet，不再因 corporate_actions 仅收个股而空白
        ea_path = STD_ROOT / "etf_actions" / "actions.parquet"
        etf_div_filled = False
        if ea_path.exists():
            try:
                ea = pd.read_parquet(ea_path)
                sub = ea[(ea["code"].astype(str) == str(sec["code"])) & (ea["event_type"] == "DIVIDEND") & ea["cash_div"].notna()].copy()
                if len(sub):
                    sub["ex_date"] = pd.to_datetime(sub["ex_date"]).dt.date
                    sub = sub.dropna(subset=["ex_date"]).sort_values("ex_date")
                    ex = np.array(sub["ex_date"].tolist(), dtype="datetime64[D]")
                    sums = np.r_[0.0, sub["cash_div"].to_numpy(dtype=float).cumsum()]
                    dividend = sums[np.searchsorted(ex, dates, side="right")] - sums[
                        np.searchsorted(ex, dates - np.timedelta64(365, "D"), side="right")]
                    valid = (dates >= ex[0] + np.timedelta64(365, "D")) & (closes > 0)
                    np.divide(dividend * 100, closes, out=history[:, 3], where=valid)
                    etf_div_filled = True
            except Exception:
                etf_div_filled = False
        if not etf_div_filled and BUSINESS_DB.exists():
            # 分红再投型 ETF（如 512890 红利低波）：若有前十大成分股快照，计算成分股加权 TTM 股息率作最新参考
            try:
                with closing(sqlite3.connect(f"{BUSINESS_DB.as_uri()}?mode=ro", uri=True)) as conn:
                    h_rows = conn.execute(
                        "SELECT holding_code, weight FROM etf_holding_snapshot "
                        "WHERE code=? AND as_of=(SELECT max(as_of) FROM etf_holding_snapshot WHERE code=?)",
                        (str(sec["code"]), str(sec["code"])),
                    ).fetchall()
                if h_rows:
                    w_tot, dy_acc = 0.0, 0.0
                    cutoff_d = last_day - timedelta(days=365)
                    for h_code, wt in h_rows:
                        h_sec = kit.find_security(str(h_code).zfill(6))
                        if not h_sec:
                            continue
                        h_bars = recent_bars(h_sec["security_id"], 2)
                        h_cash = implemented_cash(h_sec["security_id"])
                        if h_bars.empty or h_cash.empty:
                            continue
                        h_close = float(h_bars.close.iloc[-1])
                        ex_dates = pd.to_datetime(h_cash["ex_date"]).dt.date
                        h_div = float(h_cash[ex_dates > cutoff_d]["cash_per_share"].sum())
                        if h_close > 0:
                            w_tot += float(wt)
                            dy_acc += float(wt) * (h_div / h_close * 100.0)
                    if w_tot > 0:
                        history[-1, 3] = round(dy_acc / w_tot, 3)
            except Exception:
                pass
    metrics, series = [], []
    months = pd.Series(pd.to_datetime(days)).dt.to_period("M")
    month_ends = np.flatnonzero(~months.duplicated(keep="last"))
    for i, name in enumerate(keys):
        values = history[:, i]
        mask = np.isfinite(values)
        sample = values[mask]
        latest = float(values[-1]) if mask[-1] else None
        percentile = (100 * (np.sum(sample < latest) + 0.5 * np.sum(sample == latest)) / len(sample)
                      if latest is not None else None)
        bounds = np.percentile(sample, [10, 50, 90]).tolist() if len(sample) else [None] * 3
        entry = dict(name=name, value=latest, percentile=percentile,
                     start=next((days[p] for p in np.flatnonzero(mask)), None), count=len(sample), bounds=bounds)
        if i == 3 and latest is None and sec.get("instrument_type") == "ETF":
            nm = str(sec.get("name") or "")
            if any(k in nm for k in ("纳指", "标普", "日经", "德国", "法国", "道琼斯", "黄金", "红利", "恒生")):
                entry["note"] = "分红再投型"
                entry["sub_note"] = "底层成分股股息并入净值，不单独现金派息"
        metrics.append(entry)
        series.append({"name": name, "type": "line", "showSymbol": False,
                       "data": [round(float(values[p]), 3) if mask[p] else None for p in month_ends],
                       "markLine": {"silent": True, "symbol": "none", "data": [
                           {"name": f"P{percent}", "yAxis": value} for percent, value in zip((10, 50, 90), bounds)
                           if value is not None]}})
    return {"price": D(str(closes[-1])), "date": last_day, "metrics": metrics,
            "days": [str(days[p]) for p in month_ends], "series": series}


def model_inputs(sec, rows, run, market, shares):
    """已有基准先用已冻结输入；没有基准时从本地同口径科目搭建当前情景。"""
    refs = run["inputs"]
    bank_floor = company.DEFAULT_PARAMS["bank_coe_floor"]
    if refs:
        values = {k: v.get("value") for k, v in refs.items()}
        discount = refs.get("discount", {}).get("operator", {})
        inter = discount.get("intermediates", {})
        beta_choice = run["params"].get("beta_choice", "ONE")
        raw_coe = (inter.get("coe_scenarios") or {}).get(beta_choice) or discount.get("value")
        values["raw_discount"] = raw_coe if raw_coe is not None else values.get("discount")
        if run["asset_class"] == "BANK" and values.get("discount") is not None and values["discount"] < bank_floor:
            values["discount"] = bank_floor
        values["treasury"] = inter.get("treasury", {}).get("value")
        return values
    values = {"price": market["price"], "shares": shares["total"]}
    if rows is None or rows.empty or market["date"] is None:
        return values
    report = by_period(rows)
    if not report:
        return values
    period = max(report)
    v = report[period]
    prior = report.get(date(period.year - 1, period.month, period.day), {})
    ttm = flows(rows[rows.statement == "income"]).get(period, {})
    profit, revenue = ttm.get("net_income_parent"), ttm.get("revenue")
    shares_total = shares["total"]

    def common_book(row):
        return row["equity_parent"] - row.get("other_equity_instruments", ZERO) if "equity_parent" in row else None

    equity, old_equity = common_book(v), common_book(prior)
    average = (equity + old_equity) / 2 if equity is not None and old_equity is not None else None
    metrics = market["metrics"]
    values.update(eps=ratio(profit, shares_total), bvps=ratio(equity, shares_total), roe1=ratio(profit, equity),
                  roe_ttm=ratio(profit, average), revenue_ttm=revenue,
                  dividend_ttm=values["price"] * D(str(metrics[-1]["value"])) / 100
                  if metrics and metrics[-1]["value"] is not None else None)
    from invest.modules.data.erp import equity_risk_premium
    from invest.modules.data.rates import treasury_yield

    instant = company._instant(market["date"])
    treasury = treasury_yield(instant)["value"]
    anchor = run["params"].get("erp_anchor")
    discount = models.cost_of_equity(treasury, ONE, anchor if anchor is not None else equity_risk_premium(instant)["value"]).value
    values["raw_discount"] = discount
    if run["asset_class"] == "BANK" and discount is not None and discount < bank_floor:
        discount = bank_floor
    values.update(discount=discount, treasury=treasury)
    if run["asset_class"] not in ("GENERIC", "CYCLICAL"):
        return values
    debt_items = ("short_term_borrowings", "long_term_borrowings", "bonds_payable",
                  "current_portion_noncurrent_liabilities", "lease_liabilities")
    debt = sum((v.get(item, ZERO) for item in debt_items), ZERO) if v.get("total_assets") is not None else None
    old_debt = sum((prior.get(item, ZERO) for item in debt_items), ZERO) if prior.get("total_assets") is not None else None
    avg_debt = (debt + old_debt) / 2 if debt is not None and old_debt is not None else None
    interest = ttm.get("interest_expense")
    pretax = ttm.get("income_before_tax")
    tax = ratio(ttm.get("income_tax_expense"), pretax)
    ebit = pretax + interest if pretax is not None and interest is not None else None
    operating_cash = revenue * run["params"]["operating_cash_ratio"] if revenue is not None else None
    cash = v["monetary_funds"] - operating_cash if "monetary_funds" in v and operating_cash is not None else None
    minority = v.get("minority_equity", ZERO) if "total_assets" in v else None
    invested = equity + minority + debt - cash if all(x is not None for x in (equity, minority, debt, cash)) else None
    nopat = ebit * (ONE - tax) if ebit is not None and tax is not None else None
    debt_cost = ratio(interest, avg_debt)
    if debt_cost is None and treasury is not None:
        debt_cost = treasury + run["params"]["debt_spread"]
    market_value = values["price"] * shares_total if values["price"] is not None and shares_total else None
    wacc = models.wacc(market_value, debt, discount, debt_cost, tax).value
    values.update(nopat=nopat, roic=ratio(nopat, invested), wacc=wacc, ebit=ebit, tax_rate=tax,
                  common_book=equity, debt=debt, cash_addable=cash, minority_equity=minority,
                  operating_cash=operating_cash, other_equity_instruments=v.get("other_equity_instruments", ZERO))
    if run["asset_class"] == "CYCLICAL":
        margins, roes = [], []
        annuals = sorted((day for day in report if day.month == 12), reverse=True)[:run["params"]["normalization_years"]]
        for annual in annuals:
            current = report[annual]
            before = report.get(date(annual.year - 1, 12, 31), {})
            earnings = current.get("net_income_parent")
            old_book, new_book = common_book(before), common_book(current)
            if old_book is not None and new_book is not None:
                roe = ratio(earnings, (old_book + new_book) / 2)
                if roe is not None:
                    roes.append(roe)
            if "income_before_tax" in current and "interest_expense" in current:
                margin = ratio(current["income_before_tax"] + current["interest_expense"], current.get("revenue"))
                if margin is not None:
                    margins.append(margin)
        minimum = run["params"]["normalization_min_years"]
        values["normalized_nopat"] = sum(margins) / len(margins) * revenue * (ONE - tax) if (
            len(margins) >= minimum and revenue is not None and tax is not None) else None
        values["normalized_common_profit"] = sum(roes) / len(roes) * equity if len(roes) >= minimum and equity is not None else None
    return values


def defaults(run, values):
    bank = run["asset_class"] in ("BANK", "INSURER")
    payout = ratio(values.get("dividend_ttm"), values.get("eps"))
    roe = values.get("roe_ttm")
    historical_growth = roe * (ONE - payout) if roe is not None and payout is not None else None
    eff_g, _, _ = company.effective_terminal_params(run["params"], values.get("treasury"))
    return {"rate": values.get("discount" if bank else "wacc"),
            "growth": historical_growth if bank else run["params"]["fcff_growths"][1],
            "terminal": eff_g, "payout": payout if bank else None}


def scenario(run, values, params):
    category, settings = run["asset_class"], run["params"]
    v = values.get
    rate, growth, terminal, payout = (params[k] for k in ("rate", "growth", "terminal", "payout"))
    policy = {"government_bond": v("treasury")}
    _, eff_grid, _ = company.effective_terminal_params(settings, v("treasury"))
    anchors, support, grid = [], [], []
    implied = None

    def point(label, model, value=None):
        return {"name": label, "value": value if value is not None else model.value,
                "status": model.status, "reason": model.reason}

    def per_share(label, model):
        item = point(label, model)
        item["value"] = ratio(model.value + bridge.value, v("shares")) if model.value is not None and bridge.value is not None else None
        if item["value"] is None and model.status == "SOLVED":
            item.update(status="MISSING_INPUT", reason=bridge.reason or "缺总股数")
        return item

    if category in ("BANK", "INSURER"):
        implied = point("股价隐含长期 ROE", models.implied_roe_from_pb(ratio(v("price"), v("bvps")), rate, terminal, policy=policy))

        def ddm(g):
            eps, book, roe = v("eps"), v("bvps"), v("roe1")
            dividends, terminal_eps, steady = None, None, None
            if all(x is not None for x in (eps, book, roe, payout, growth)):
                earnings = [eps * (ONE + growth) ** year for year in range(1, settings["bank_years"] + 1)]
                dividends = [e * payout for e in earnings]
                terminal_eps = roe * (book + sum(earnings) - sum(dividends))
                steady = ONE - g / roe if roe else None
            return models.multistage_ddm(dividends, terminal_eps, steady, rate, g, policy=policy)

        def residual(g):
            return models.ri(v("bvps"), v("roe1"), rate, g, policy=policy)

        anchors.extend((point("PB–ROE / 剩余收益", residual(terminal)), point("多阶段 DDM", ddm(terminal))))
        raw_coe = v("raw_discount")
        if category == "BANK":
            if raw_coe is not None and raw_coe < rate:
                support.append({"name": "折现率口径", "value": None, "status": "SOLVED",
                                "reason": f"A股银行下限折现率 {rate:.2%}（模型原始无风险+ERP估算 {raw_coe:.2%}）"})
            elif raw_coe is not None:
                support.append({"name": "折现率口径", "value": None, "status": "SOLVED",
                                "reason": f"采用折现率 {rate:.2%}（模型原始无风险+ERP估算 {raw_coe:.2%}）"})
        for g in eff_grid:
            grid.append({"terminal": g, "cells": [point("PB–ROE / 剩余收益", residual(g)), point("DDM", ddm(g))]})
    elif category in ("GENERIC", "CYCLICAL"):
        bridge = models.equity_bridge(ZERO, v("debt"), v("cash_addable"), v("minority_equity"),
            v("other_equity_instruments"), ZERO, settings["non_operating_assets"],
            settings["restricted_cash"], v("operating_cash"))
        if category == "CYCLICAL":
            normalized = {"normalized_nopat": v("normalized_nopat"), "normalized_common_profit": v("normalized_common_profit")}
            for row in run["results"]:
                if row["method"].startswith("NORMALIZED_"):
                    normalized.update({key: value for key, value in row["result"]["intermediates"].items() if key in normalized})
            anchors.append(per_share("正常化 EBIT / EPV", models.epv(normalized["normalized_nopat"], rate, policy=policy)))
            roe_result = point("正常化 ROE / EPV（CoE）", models.epv(normalized["normalized_common_profit"], v("discount"), policy=policy))
            roe_result["value"] = ratio(roe_result["value"], v("shares"))
            anchors.append(roe_result)
        else:
            def forward(x, g):
                return per_share("FCFF", models.coupled_growth_dcf(v("nopat"), x, settings["industrial_years"],
                    v("roic"), rate, g, policy=policy))

            anchors.append(forward(growth, terminal))
            support.append(per_share("零增长 EPV", models.epv(v("nopat"), rate, policy=policy)))
            implied = point("股价隐含显式期增长", models.reverse_coupled_dcf(v("price"), v("shares"), v("nopat"),
                settings["industrial_years"], v("roic"), rate, terminal, common_equity_adjustment=bridge.value,
                lower=settings["growth_lower"], upper=settings["growth_upper"], policy=policy))
            for g in eff_grid:
                grid.append({"terminal": g, "cells": [{**forward(x, g), "name": f"显式增长 {x:.1%}"}
                                                                      for x in settings["fcff_growths"]]})
    sensitivity = [cell for row in grid for cell in row["cells"]] if category == "GENERIC" else []
    rng = price_range(anchors + sensitivity)
    price = v("price")
    if price and price > 0 and rng["low"] is not None and rng["high"] is not None and (
        rng["high"] < price / 3 or rng["low"] > price * 3
    ):
        support.append({"name": "模型适用性提示", "value": None, "status": "SOLVED",
                        "reason": "模型不适用（估值与市价偏离超 3 倍，请查看下方方法表与假设）"})
    return {"params": params, "anchors": anchors, "support": support, "implied": implied,
            "grid": grid, "price": price, **rng, "category": category}


def price_range(anchors):
    values = [item["value"] for item in anchors if item["value"] is not None]
    return {"low": min(values) if values else None, "high": max(values) if values else None}


def _initialize(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS research_memo_snapshot (
          id INTEGER PRIMARY KEY, security_id TEXT NOT NULL, created_at TEXT NOT NULL,
          price TEXT, value_low TEXT, value_high TEXT, params_json TEXT NOT NULL, result_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS research_memo_security ON research_memo_snapshot(security_id, id);
        CREATE TABLE IF NOT EXISTS stock_note_event (
          id INTEGER PRIMARY KEY, security_id TEXT NOT NULL, kind TEXT NOT NULL,
          event_date TEXT NOT NULL, title TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS stock_note_security ON stock_note_event(security_id, kind, event_date);
    """)


def save_snapshot(security_id, result):
    now = datetime.now(kit.BJ).isoformat(timespec="seconds")
    with closing(sqlite3.connect(BUSINESS_DB)) as conn, conn:
        _initialize(conn)
        row = conn.execute("""INSERT INTO research_memo_snapshot
            (security_id,created_at,price,value_low,value_high,params_json,result_json) VALUES (?,?,?,?,?,?,?)""",
            (security_id, now, *(str(result[k]) if result[k] is not None else None for k in ("market_price", "low", "high")),
             store.dumps(result["params"]), store.dumps(result)))
        return {"id": row.lastrowid, "created_at": now}


def snapshots(security_id):
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        conn.row_factory = sqlite3.Row
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='research_memo_snapshot'").fetchone():
            return []
        return [{**dict(row), **{key: D(row[key]) if row[key] is not None else None for key in ("price", "value_low", "value_high")},
                 "params": store.loads(row["params_json"])} for row in conn.execute(
            "SELECT id,created_at,price,value_low,value_high,params_json FROM research_memo_snapshot "
            "WHERE security_id=? ORDER BY id DESC", (security_id,))]


def save_note(security_id, kind, event_date, title, payload, note_id=None):
    with closing(sqlite3.connect(BUSINESS_DB)) as conn, conn:
        _initialize(conn)
        fields = (str(event_date), title, store.dumps(payload), datetime.now(kit.BJ).isoformat(timespec="seconds"))
        if note_id is None:
            row = conn.execute("INSERT INTO stock_note_event "
                "(event_date,title,payload_json,created_at,security_id,kind) VALUES (?,?,?,?,?,?)",
                (*fields, security_id, kind))
            return row.lastrowid
        conn.execute("UPDATE stock_note_event SET event_date=?,title=?,payload_json=?,created_at=? "
                     "WHERE security_id=? AND kind=? AND id=?", (*fields, security_id, kind, note_id))
        return note_id


def notes(security_id):
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        conn.row_factory = sqlite3.Row
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='stock_note_event'").fetchone():
            return []
        return [{**dict(row), "payload": store.loads(row["payload_json"])} for row in conn.execute(
            "SELECT * FROM stock_note_event WHERE security_id=? ORDER BY event_date DESC, id DESC", (security_id,))]
