"""标准三表、PIT 版本、排雷、股东回报和主营拆分。"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
import json
from pathlib import Path

import pandas as pd
from pyarrow import parquet

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from invest.app import kit
from invest.app.pages.stock_valuation import security
from invest.modules.valuation import panels as p

router = APIRouter()
kit.STOCK_PANELS.append(dict(key="financials", title="三表与排雷", order=20))
BILLION = Decimal(100000000)
STATEMENTS = {
    "利润表": {"revenue": "营业收入", "cost_of_goods_sold": "营业成本", "net_income_parent": "归母净利润",
              "income_before_tax": "利润总额", "net_interest_income": "利息净收入"},
    "资产负债表": {"total_assets": "总资产", "total_liabilities": "总负债", "equity_parent": "归母权益",
              "monetary_funds": "货币资金", "accounts_receivable": "应收账款", "inventory": "存货",
              "loans_net": "贷款净额", "customer_deposits": "吸收存款"},
    "现金流量表": {"operating_cash_flow": "经营现金净流量", "investing_cash_flow": "投资现金净流量",
              "financing_cash_flow": "筹资现金净流量", "capital_expenditure": "资本开支（流出为负）", "cash_end_of_period": "期末现金及等价物"},
}
KEY_ITEMS = {key: label for statement in STATEMENTS.values() for key, label in statement.items()}
RAW_ITEMS = {
    ("sina", "balance"): {"商誉": "goodwill"},
    ("sina", "cashflow"): {"投资活动产生的现金流量净额": "investing_cash_flow", "筹资活动产生的现金流量净额": "financing_cash_flow"},
    ("eastmoney", "balance"): {"GOODWILL": "goodwill"},
    ("eastmoney", "income"): {"DEDUCT_PARENT_NETPROFIT": "net_income_excl_nonrecurring"},
    ("eastmoney", "cashflow"): {"NETCASH_INVEST": "investing_cash_flow", "NETCASH_FINANCE": "financing_cash_flow"},
}
ACTION_TYPES = {"CASH_DIVIDEND": "现金分红", "BONUS_SHARE": "送股", "TRANSFER_SHARE": "转增",
                "RIGHTS": "配股", "BUYBACK": "回购"}


class Buyback(BaseModel):
    date: date
    title: str
    amount: Decimal | None = None
    shares: Decimal | None = None
    source: str = ""


class Segment(BaseModel):
    period: date
    segment: str
    revenue: Decimal | None = None
    gross_profit: Decimal | None = None
    dimension: str = "业务"
    source: str = ""


class Segments(BaseModel):
    rows: list[Segment]


def _average(current, previous):
    return (current + previous) / 2 if current is not None and previous is not None else None


def _dupont(records, periods):
    lines = []
    for period in periods:
        current, prev = records[period], records.get(date(period.year - 1, 12, 31), {})
        margin = p.ratio(current.get("net_income_parent"), current.get("revenue"))
        assets = _average(current.get("total_assets"), prev.get("total_assets"))
        equity = _average(current.get("equity_parent"), prev.get("equity_parent"))
        turnover = p.ratio(current.get("revenue"), assets)
        multiplier = p.ratio(assets, equity)
        lines.append((period, margin, turnover, multiplier, margin * turnover * multiplier
                      if all(v is not None for v in (margin, turnover, multiplier)) else None))
    return lines


def _pit(rows):
    versions, changes, previous = {}, {}, {}
    for row in rows.sort_values("version_seen_at").itertuples():
        period = row.report_date
        counts = versions.setdefault(period, {})
        dates = tuple(str(p.number(stamp) or "—")[:19] for stamp in (row.notice_date, row.available_at, row.version_seen_at))
        version = (row.source, *dates, row.pit_evidence)
        counts[version] = counts.get(version, 0) + 1
        key = (period, row.statement, row.std_item, row.source)
        if key in previous and previous[key] != row.value:
            changes.setdefault(period, []).append((KEY_ITEMS.get(row.std_item, row.std_item), row.source,
                                                    previous[key], row.value, dates[1]))
        previous[key] = row.value
    return [(period, [(*version, count) for version, count in versions[period].items()], changes.get(period, []))
            for period in sorted(versions, reverse=True)]


def _risk(records, period, category):
    if period is None:
        return []
    current, prior = records[period], records.get(period.replace(year=period.year - 1), {})
    n = current.get
    assets, revenue, net, cf = (n(key) for key in ("total_assets", "revenue", "net_income_parent", "operating_cash_flow"))
    rules = []

    def row(name, formula, value, yellow, red, low=False):
        status = ("missing" if value is None else "red" if (value < red if low else value >= red)
                  else "yellow" if (value < yellow if low else value >= yellow) else "green")
        rules.append((name, formula, value, status))

    def growth(item):
        value = p.ratio(n(item), prior.get(item))
        return value - 1 if value is not None else None

    if category not in ("BANK", "INSURER"):
        row("收现比", "经营现金净额÷营收，<5% 黄，<0% 红", p.ratio(cf, revenue), .05, 0, True)
        row("净现比", "经营现金净额÷归母净利，<80% 黄，<50% 红", p.ratio(cf, net), .8, .5, True)
        cash, debt = p.ratio(n("monetary_funds"), assets), p.ratio(n("short_term_borrowings"), assets)
        row("存贷双高", "min(货币资金/总资产，短期借款/总资产)，≥10% 黄，≥20% 红",
            min(cash, debt) if cash is not None and debt is not None else None, .1, .2)
        sales_growth = growth("revenue")
        for item, label in (("accounts_receivable", "应收"), ("inventory", "存货")):
            delta = growth(item)
            row(f"{label}增速异常", f"{label}同比−营收同比，≥15 个百分点黄，≥30 个百分点红",
                delta - sales_growth if delta is not None and sales_growth is not None else None, .15, .3)
    row("商誉占比", "商誉÷总资产，≥10% 黄，≥20% 红", p.ratio(n("goodwill"), assets), .1, .2)
    bank = category in ("BANK", "INSURER")
    row("资产负债率", "总负债÷总资产，" + ("≥95% 黄，≥98% 红" if bank else "≥70% 黄，≥85% 红"),
        p.ratio(n("total_liabilities"), assets), .95 if bank else .7, .98 if bank else .85)
    adjusted = n("net_income_excl_nonrecurring")
    row("扣非与归母背离", "|扣非归母净利−归母净利|÷|归母净利|，≥20% 黄，≥50% 红",
        p.ratio(abs(adjusted - net), abs(net)) if adjusted is not None and net is not None else None, .2, .5)
    return rules


def _supplement(rows, code, records):
    """从标准记录引用的原报表回填尚未映射的已核实字段。"""
    latest = max(records, default=None)
    ordered = rows.sort_values(["source", "version_seen_at"], ascending=[False, False])
    keys = ordered[["source", "statement", "raw_ref", "report_date"]].drop_duplicates()
    keys = keys[(keys.statement == "cashflow") | (keys.report_date == latest)]
    for (source, statement, raw_ref), batch in keys.groupby(["source", "statement", "raw_ref"], sort=False):
        fields = RAW_ITEMS.get((source, statement))
        if not fields:
            continue
        allowed = {period for period in batch.report_date if any(item not in records[period] for item in fields.values())}
        path = Path(raw_ref)
        if not allowed or not path.is_file():
            continue
        if source == "sina":
            file = parquet.ParquetFile(path)
            available = [field for field in fields if field in file.schema.names]
            data = file.read(columns=["报告日", *available]).to_pylist()
            period_key = "报告日"
        else:
            data = [row for row in json.loads(path.read_bytes(), parse_float=Decimal)["result"]["data"]
                    if row["SECURITY_CODE"] == code]
            period_key = "REPORT_DATE"
        for row in data:
            period = pd.Timestamp(str(row[period_key])).date()
            if period not in allowed:
                continue
            for field, item in fields.items():
                raw = row.get(field)
                if not pd.isna(raw) and str(raw).strip() not in ("", "--", "None"):
                    records[period].setdefault(item, Decimal(str(raw).replace(",", "")))
    return records


def _returns(sid):
    bars = p.recent_bars(sid, 10)
    actions = p.cash_actions(sid)
    actions = actions[actions.plan_status.str.startswith("实施", na=False)]
    cash = p.implemented_cash(sid)
    by_year = cash.assign(cash_per_share=cash.cash_per_share.map(lambda v: Decimal(str(v)))).groupby(
        cash.ex_date.map(lambda day: day.year)).cash_per_share.sum()
    last_by_year = {r.trading_date.year: r for r in bars.itertuples()}
    dividends, total = [], Decimal(0)
    for year, distribution in by_year.items():
        total += distribution
        record = last_by_year.get(year)
        yield_ = p.ratio(distribution, Decimal(str(record.close))) if record else None
        dividends.append((year, distribution, total, yield_, record.trading_date if record else None))
    events = [(r.ex_date, ACTION_TYPES.get(r.action_type, r.action_type), p.number(r.cash_per_share),
               p.number(r.ratio_per_share), p.number(r.rights_price), r.source)
              for r in actions.sort_values("ex_date", ascending=False).itertuples()]
    return dividends, events, bool((actions.action_type == "BUYBACK").any()), (None if bars.empty else bars.iloc[-1].close)


@router.get("/stock/{code}/panel/financials", response_class=HTMLResponse)
def financial_panel(request: Request, code: str):
    sec = security(code)
    sid = sec["security_id"]
    rows = p.financial_rows(sid) if sec["instrument_type"] == "STOCK" else None
    financials = rows is not None and not rows.empty
    records = kit.cached(("research-financial-records", sid), 300,
                         lambda: _supplement(rows, sec["code"], p.by_period(rows))) if financials else {}
    periods = sorted((day for day in records if day.month == 12), reverse=True)[:10]
    latest = max(records, default=None)
    table_periods = sorted({*periods, latest}, reverse=True) if latest else []
    category = rows.asset_class.iloc[0] if financials else sec["instrument_type"]
    div, actions, buyback_source, price = kit.cached(("research-financial-returns", sid), 300, lambda: _returns(sid))
    all_notes = p.notes(sid)
    segment_batches = sorted((note for note in all_notes if note["kind"] == "segment"), key=lambda note: note["id"])
    segments = [row for batch in segment_batches for row in batch["payload"]["rows"]]
    groups = {}
    for line in segments:
        groups.setdefault((line["period"], line["dimension"]), {})[line["segment"]] = line
    for group in groups.values():
        for item in ("revenue", "gross_profit"):
            total = sum((line[item] for line in group.values()), Decimal(0)) if all(line[item] is not None for line in group.values()) else None
            for line in group.values():
                line[item + "_share"] = p.ratio(line[item], total)
    return kit.fragment(request, "stock_panel_financials.html", sec=sec, category=category, records=records,
        statements=STATEMENTS, table_periods=table_periods, periods=periods[::-1], latest=latest,
        dupont=_dupont(records, periods), pit=_pit(rows) if financials else [], risks=_risk(records, latest, category),
        dividends=div, actions=actions, buyback_source=buyback_source, price=price,
        buybacks=[note for note in all_notes if note["kind"] == "buyback"], segments=groups, scale=BILLION)


@router.post("/stock/{code}/panel/financials/buyback")
def add_buyback(code: str, data: Buyback):
    return {"id": p.save_note(security(code)["security_id"], "buyback", data.date, data.title,
                              data.model_dump(exclude={"date", "title"}))}


@router.post("/stock/{code}/panel/financials/segments")
def import_segments(code: str, data: Segments):
    sid = security(code)["security_id"]
    if data.rows:
        p.save_note(sid, "segment", max(line.period for line in data.rows), "主营业务拆分",
                    {"rows": [line.model_dump() for line in data.rows]})
    return {"rows": len(data.rows)}
