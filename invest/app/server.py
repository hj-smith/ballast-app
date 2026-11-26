"""本地工作台 v0：FastAPI + Jinja2 服务端渲染，离线可用。

一个界面：左侧炭黑栏切换 持仓体检 / 导入 / 导入记录 / 账户。
- 只监听 127.0.0.1；外网经 NAS 分享平台"网页应用"转发，路径前缀与重定向由 NAS 改写，
  所以页面里的链接一律写成 href/src/action 里的根路径，提交后 303 跳转。
- 当前账户放在查询参数 account 里，不用 cookie。
- 所有导入走浏览器上传，原文件存进 数据\\上传\\，远程也能用。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from time import monotonic
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from invest.app import kit
from invest.platform.calendar.trading_calendar import CalendarCoverageError, is_trading_day
from invest.modules.data import get_security, ingest_daily, resolve
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.imports import (
    add_manual_rows, batch_detail, confirm, confirm_row_security, diff_against_ledger,
    drop_snapshot_position, edit_row, import_csv, import_screenshots, list_batches,
)
from invest.modules.imports.staging import _exchange
from invest.modules.ledger import (
    Account, AccountState, CashMovement, apply_corporate_actions, init_schema, load_seed, load_state,
    save_state,
)
from invest.modules.portfolio import checkup, render_checkup_html
from invest.modules.portfolio.report_html import BOARD_LABELS, INSTRUMENT_LABELS
from invest.modules.valuation import load_latest_valuation, valuation_summary
from invest.modules.research.daily_view import daily_view
from invest.modules.research.store import load_daily_views
from invest.modules.research.candidate_review import load_candidate_reviews
from invest.modules.simulation.paper import paper_accounts, paper_overview
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB, DATA_ROOT, PROJECT_ROOT, SEED_ROOT, STD_ROOT
from invest.modules.data.rates import treasury_yield
from invest.modules.data.erp import equity_risk_premium
from invest.modules.data.index_bars import load_index_daily
from invest.modules.data.securities import universe
from invest.modules.valuation import value_company
from invest.modules.data.financials import FINANCIALS_ROOT
from invest.modules.research import llm
from invest.modules.screening.alpha_rules import ALPHA_RULES
import pyarrow.parquet as pq

BJ = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent
UPLOAD_ROOT = DATA_ROOT / "上传"
REPORT_ROOT = PROJECT_ROOT / "报告" / "持仓体检"

app = FastAPI(title="投资工作台", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")

REFRESH: dict[str, dict] = {}   # 账户 → 后台补价状态
VAL_REFRESH: dict[str, dict] = {}   # 账户 → 后台估值状态
VIEW_REFRESH: dict[str, dict] = {}  # 账户 → 后台生成每日结论状态
VALUE_JOBS: dict[str, dict] = {}    # 证券 → 估值查询页的后台估值状态
VERDICT_KIND = {"加仓": "cheap", "减仓": "dear", "持有": "fair", "观望": "none"}

CLASS_LABELS = {"BANK": "银行", "INSURER": "保险", "GENERIC": "普通工商", "CYCLICAL": "周期",
                "ETF": "ETF", "OTHER_FINANCIAL": "其他金融"}
ROLE_ORDER = {"主锚": 0, "辅证": 1, "禁用": 2}
METHOD_LABELS = {
    "JUSTIFIED_PB": "合理市净率（PB-ROE）", "RI": "剩余收益模型",
    "DDM_STEADY": "多阶段股利折现 · 终期按稳态派息", "DDM_0.80": "多阶段股利折现 · 终期派息 80%",
    "EQUITY_BRIDGE_STEADY": "权益桥检查 · 稳态派息", "EQUITY_BRIDGE_0.80": "权益桥检查 · 80% 派息",
    "PB_RI_SENSITIVITY": "永续增长敏感性（2% / 3% / 4%）", "IMPLIED_ROE": "现价隐含长期 ROE",
    "DIVIDEND_YIELD": "近 12 个月股息率", "PB": "市净率", "PE": "市盈率（TTM）",
    "REVERSE_DCF": "反向 DCF：现价隐含未来 5 年增长", "FCFF_DCF_0": "自由现金流折现 · 显式期增长 0%",
    "FCFF_DCF_0.05": "自由现金流折现 · 显式期增长 5%", "FCFF_DCF_0.10": "自由现金流折现 · 显式期增长 10%",
    "FCFF_SENSITIVITY": "终期增长敏感性", "EPV": "零增长盈利能力价值（EPV）",
    "NORMALIZED_EBIT_EPV": "正常化：平均经营利润率 × 当前营收", "NORMALIZED_ROE_EPV": "正常化：平均 ROE × 当前净资产",
    "EV": "内含价值（EV）", "NBV": "新业务价值（NBV）", "DDM": "股利折现",
}
INPUT_LABELS = {
    "dividend_ttm": "近 12 个月每股分红", "equity_parent": "归母权益", "other_equity_instruments": "其他权益工具",
    "common_book": "普通股权益 B0", "preferred_equity": "其中：优先股", "perpetual_equity": "其中：永续债",
    "net_income_parent_ttm": "归母净利（TTM）", "average_common_book": "平均普通股权益",
    "perpetual_equity_distribution_ttm": "永续债分配（TTM）", "preferred_equity_distribution_ttm": "优先股股利（TTM）",
    "annual_distribution": "永续 / 优先年度分配", "common_profit_ttm": "普通股利润（TTM）", "roe_ttm": "ROE（TTM）",
    "bvps": "每股普通股权益", "eps": "每股收益（TTM）", "roe1": "预测 ROE（下一年）",
    "short_term_borrowings": "短期借款", "long_term_borrowings": "长期借款", "bonds_payable": "应付债券",
    "current_portion_noncurrent_liabilities": "一年内到期的非流动负债", "lease_liabilities": "租赁负债",
    "minority_equity": "少数股东权益", "monetary_funds": "货币资金", "revenue_ttm": "营业收入（TTM）",
    "income_before_tax_ttm": "利润总额（TTM）", "interest_expense_ttm": "利息费用（TTM）",
    "income_tax_expense_ttm": "所得税（TTM）", "debt": "有息负债合计", "debt_previous": "上一期有息负债",
    "average_debt": "平均有息负债", "operating_cash": "经营必需现金（营收 × 2%）", "cash_addable": "可加回现金",
    "tax_rate": "实际税率", "ebit": "EBIT（利润总额 + 利息，近似）", "nopat": "税后经营利润 NOPAT",
    "invested_capital": "投入资本", "roic": "ROIC", "pretax_debt_cost": "税前债务成本",
    "equity_market_value": "股权市值", "wacc": "WACC",
}
RATIO_INPUTS = {"roe_ttm", "roe1", "tax_rate", "roic", "pretax_debt_cost", "wacc"}
# 持仓按市值从大到小用同一陶土色系由深到浅，现金用米灰：一种意思一种颜色。
SEGMENT_COLORS = ("#8c3b22", "#b55432", "#c66f4c", "#d38a69", "#dea488", "#e6bba5", "#eecdbd")

STATUS_LABELS = {"CONFIRMED": "可入账", "PENDING": "待确认", "APPLIED": "已入账",
                 "OBSERVED": "仅对账", "DUPLICATE": "重复", "MISSING": "未提供"}
BATCH_LABELS = {"STAGED": "待确认", "PARTIAL": "部分入账", "CONFIRMED": "已入账", "DUPLICATE_FILE": "重复文件"}
KIND_LABELS = {"POSITION_SNAPSHOT": "持仓快照", "FILLS": "成交明细"}
SOURCE_LABELS = {"CSV": "券商导出文件", "IMAGE": "持仓截图", "MANUAL": "手工录入"}
FIELD_LABELS = {"code": "代码", "name": "名称", "qty": "数量", "sellable_qty": "可用",
                "cost_price": "成本价", "price": "现价", "market_value": "市值", "unrealized_pnl": "浮动盈亏",
                "statement_as_of": "快照日", "trading_date": "成交日", "executed_at": "成交时刻",
                "side": "方向", "fee_total": "费用合计", "commission": "佣金", "stamp": "印花税",
                "transfer": "过户费", "handling": "经手费", "other_fee": "其他费用",
                "source_fill_id": "成交编号", "order_id": "委托编号", "security_id": "证券", "exchange": "交易所"}
SNAPSHOT_FIELDS = ("code", "name", "qty", "sellable_qty", "cost_price", "price", "statement_as_of")
IMAGE_FIELDS = ("code", "name", "qty", "sellable_qty", "cost_price", "price", "market_value", "unrealized_pnl")
FILL_FIELDS = ("code", "name", "trading_date", "executed_at", "side", "qty", "price", "fee_total",
               "source_fill_id", "order_id")


# ---------- 格式化 ----------

def _money(value):
    return "—" if value is None else f"{Decimal(value):,.2f}"


def _qty(value):
    return "—" if value is None else f"{int(value):,}"


def _price(value):
    if value is None:
        return "—"
    text = f"{Decimal(value):.3f}"
    return text[:-1] if text.endswith("0") else text


def _pct(value):
    return "—" if value is None else f"{Decimal(value) * 100:.2f}%"


def _signed(value):
    return "" if value is None else ("up" if Decimal(value) > 0 else "down" if Decimal(value) < 0 else "")


def _auto(value):
    """触发条件的当时值 / 新值：小于 1 的按比例显示成百分数，其余按价格。"""
    if value is None:
        return "未知"
    number = Decimal(str(value))
    return _pct(number) if abs(number) < 1 else f"{number:,.2f}"


templates.env.filters.update(money=_money, qty=_qty, price=_price, pct=_pct, signed=_signed, auto=_auto)
templates.env.globals.update(STATUS_LABELS=STATUS_LABELS, BATCH_LABELS=BATCH_LABELS, KIND_LABELS=KIND_LABELS,
                             SOURCE_LABELS=SOURCE_LABELS, FIELD_LABELS=FIELD_LABELS,
                             BOARD_LABELS=BOARD_LABELS, INSTRUMENT_LABELS=INSTRUMENT_LABELS)


def _today():
    return datetime.now(BJ).date()


def _bj(text):
    return datetime.fromisoformat(text).astimezone(BJ).strftime("%m-%d %H:%M") if text else "—"


templates.env.filters["bj"] = _bj


def _url(path, **params):
    params = {key: value for key, value in params.items() if value not in (None, "")}
    return path + ("?" + urlencode(params) if params else "")


templates.env.globals["url"] = _url


# ---------- 账户 ----------

def _conn():
    conn = sqlite3.connect(ACCOUNTS_DB)
    init_schema(conn)
    return conn


def _accounts():
    conn = _conn()
    rows = conn.execute("SELECT account_id, account_type, cash, as_of FROM ledger_account ORDER BY account_id").fetchall()
    conn.close()
    # 验收例子写的"虚构"账户不进工作台；线 2 的规则模拟账户（SIM:）在"模拟交易"页，不进线 1 账户列表。
    return [{"account_id": a, "account_type": t, "cash": Decimal(c), "as_of": d}
            for a, t, c, d in rows if "虚构" not in a and not a.startswith("SIM:")]


def _default_account(account):
    return account or next((a["account_id"] for a in _accounts()), "")


def _state(account_id):
    conn = _conn()
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    conn.close()
    return state


def _page(request, template, account, **context):
    accounts = _accounts()
    return templates.TemplateResponse(request, template, {
        "account": account, "accounts": accounts, "now": datetime.now(BJ).strftime("%Y-%m-%d %H:%M"),
        "section": template.split(".")[0], **context})


def _back(path, **params):
    return RedirectResponse(_url(path, **params), status_code=303)


ALPHA_RULE_ORDER = (
    "lowturn_fcf_dividend@1", "gross_quality_accrual@1", "fscore_deep_value@1",
    "lowvol_cash_large@1", "lowvol_cash_sectorcap@1", "dividend_lowvol_smooth@1",
    "dividend_lowvol_hold@1", "pv_lowvol_steady@1", "vcp_breadth_breakout@1",
)
CLASSIC_RULE_LABELS = {
    "trend_breakout@1": "趋势突破", "support_pullback@1": "缩量回踩", "turtle_breakout@1": "海龟通道",
    "main_wave@1": "主升浪", "bottom_first_limit@1": "底部首板", "dragon_pullback@1": "龙回头",
    "oversold_reversal@1": "超跌反转", "value_dip@1": "价值低吸",
}
RULE_LABELS = {
    **{rid: ALPHA_RULES[rid]["name"] for rid in ALPHA_RULE_ORDER},
    **CLASSIC_RULE_LABELS,
}


RATING_ORDER = {"值得买": 0, "观望": 1, "剔除": 2, "未评": 4}
JOB_STATUS_LABELS = {"ok": "成功", "success": "成功", "failed": "部分失败", "running": "运行中"}
templates.env.globals["JOB_STATUS_LABELS"] = JOB_STATUS_LABELS


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                    '<rect width="32" height="32" rx="7" fill="#b55432"/>'
                    '<path d="m6 22 6-6 5 3 9-10" fill="none" stroke="#fffdf8" stroke-width="2.5"/>'
                    '</svg>', media_type="image/svg+xml")


def _market():
    """总览用的大盘与利率：沪深 300、10 年国债、Damodaran 中国 ERP、股债利差。"""
    now = datetime.now(BJ)
    idx = load_index_daily("000300", _today() - timedelta(days=380), _today()).sort_values("trading_date")
    last, prev = idx.iloc[-1], idx.iloc[-2]
    rf, erp = treasury_yield(now), equity_risk_premium(now)
    pe = Decimal(str(last["pe_ttm"]))
    return {"close": last["close"], "date": last["trading_date"], "chg": last["close"] / prev["close"] - 1,
            "chg_1y": last["close"] / idx.iloc[0]["close"] - 1, "pe": pe, "ey": 1 / pe,
            "rf": rf["value"], "rf_date": rf["trading_date"], "erp": erp["value"], "erp_date": erp["data_date"],
            "spread": 1 / pe - rf["value"]}


def _scan_runs(conn, day):
    """每条规则取 day 当天最近一次完整扫描（实证规则优先 ALPHA 批次），零命中也是有效结果。"""
    chosen, messages = {}, {}
    for run_id, rule_ids, excluded_json in conn.execute(
            "SELECT run_id, rule_ids, excluded_json FROM scan_run WHERE trading_date=? AND status IN ('成功', '零命中') "
            "ORDER BY CASE WHEN mode='ALPHA' THEN 0 ELSE 1 END, finished_at DESC", (str(day),)):
        excluded = json.loads(excluded_json) if excluded_json else {}
        for rule in json.loads(rule_ids):
            if rule not in chosen:
                chosen[rule] = run_id
                if isinstance(excluded.get(rule), str):
                    messages[rule] = excluded[rule]
    return chosen, messages


def _scan_candidates(day=None, sort="rating", rating=""):
    conn = sqlite3.connect(BUSINESS_DB)
    latest, latest_hits = conn.execute(
        "SELECT MAX(trading_date), MAX(CASE WHEN hit_count > 0 THEN trading_date END) "
        "FROM scan_run WHERE status IN ('成功', '零命中')").fetchone()
    day = day or latest
    recovery_day = latest_hits or latest
    runs, rule_messages = _scan_runs(conn, day)
    if not runs:
        conn.close()
        return day, [], recovery_day
    review_list = load_candidate_reviews(str(day))
    reviews = {r["candidate_id"]: r for r in review_list}
    reviews_by_pair = {(r["security_id"], r["rule_id"]): r for r in review_list}
    names = universe(date.fromisoformat(str(day)), ("STOCK",)).set_index("security_id")[["code", "name"]].to_dict("index")
    rule_order = list(RULE_LABELS)
    groups = []
    for rule, run_id in sorted(runs.items(), key=lambda kv: (0 if kv[0] in ALPHA_RULES else 1,
                                                             rule_order.index(kv[0]) if kv[0] in rule_order else 99)):
        tier = "alpha" if rule in ALPHA_RULES else "classic"
        meta = ALPHA_RULES.get(rule, {})
        rows = []
        for sid, hit, snap in conn.execute(
                "SELECT security_id, hit_reason, feature_snapshot FROM scan_candidate WHERE run_id=? AND rule_id=?", (run_id, rule)):
            f = json.loads(snap)["features"]
            raw_hits = json.loads(hit)
            hits = [f"{h['condition']} {h['actual']}".strip() if isinstance(h, dict) else str(h) for h in raw_hits]
            rows.append({"security_id": sid, **names.get(sid, {"code": sid, "name": sid}),
                         "close": f["close"]["value"], "chg": f.get("chg1", {}).get("value"),
                         "amount": f.get("amount", {}).get("value"),
                         "rank": f.get("rank", {}).get("value"),
                         "score": f.get("score", {}).get("value"),
                         "industry": f.get("industry", {}).get("value"),
                         "hits": hits,
                         "review": reviews.get(f"{run_id}-{sid}-{rule}") or reviews_by_pair.get((sid, rule))})
        for row in rows:
            row["rating"] = (row["review"]["output"].get("rating") or "未评") if row["review"] else "未评"
        hit_count = len(rows)
        if rating:
            rows = [row for row in rows if row["rating"] == rating]
        if sort == "amount":
            rows.sort(key=lambda row: -(row["amount"] or 0))
        elif tier == "alpha":
            rows.sort(key=lambda row: (RATING_ORDER.get(row["rating"], 3),
                                       row["rank"] if row["rank"] is not None else 9999,
                                       -(row["amount"] or 0)))
        else:
            rows.sort(key=lambda row: -(row["amount"] or 0))
            rows.sort(key=lambda row: RATING_ORDER.get(row["rating"], 3))
        groups.append({"rule": rule, "label": RULE_LABELS.get(rule, rule), "run_id": run_id,
                       "group_tier": tier, "source": meta.get("source", ""), "evidence": meta.get("evidence", ""),
                       "formula": meta.get("formula", ""), "risk": meta.get("risk", ""),
                       "message": rule_messages.get(rule, ""), "rows": rows, "hit_count": hit_count})
    conn.close()
    return day, groups, recovery_day


@app.get("/", response_class=HTMLResponse)
def home(request: Request, account: str | None = None):
    accounts = _accounts()
    account = account or (accounts[0]["account_id"] if accounts else None)
    day, groups, _ = _scan_candidates()
    views = load_daily_views(account, _today()) if account else []
    alpha_counts = [(g["label"], g["hit_count"], g["rule"]) for g in groups if g["group_tier"] == "alpha"]
    classic_counts = [(g["label"], g["hit_count"], g["rule"]) for g in groups if g["group_tier"] == "classic"]
    return _page(request, "home.html", account, market=_market(), scan_day=day,
                 scan_counts=[(g["label"], len(g["rows"])) for g in groups],
                 alpha_counts=alpha_counts, classic_counts=classic_counts,
                 portfolio_view=next((v for v in views if v["security_id"] == "组合"), None),
                 status=_data_status(), VERDICT_KIND=VERDICT_KIND)


@app.get("/candidates", response_class=HTMLResponse)
def candidates_page(request: Request, account: str = "", day: str = "", sort: str = "rating", rating: str = ""):
    sort = "amount" if sort == "amount" else "rating"
    day, groups, latest = _scan_candidates(day or None, sort, rating)
    alpha_groups = [g for g in groups if g["group_tier"] == "alpha"]
    classic_groups = [g for g in groups if g["group_tier"] == "classic"]
    message = ""
    if not groups and day:
        try:
            trading = is_trading_day("SSE", date.fromisoformat(day))
        except ValueError:
            message = "请选择有效日期。"
        except CalendarCoverageError:
            message = "当日尚未扫描，交易日历尚未覆盖所选日期。"
        else:
            message = "当日尚未扫描。" if trading else "所选日期为非交易日。"
    elif not day:
        message = "尚无成功的扫描记录。"
    elif not any(g["hit_count"] for g in groups):
        message = "当日扫描已完成，零命中。"
    return _page(request, "candidates.html", account or None, day=day or "", groups=groups,
                 alpha_groups=alpha_groups, classic_groups=classic_groups, latest=latest,
                 message=message, sort=sort, rating=rating, ratings=RATING_ORDER,
                 RATING_KIND={"值得买": "cheap", "观望": "fair", "剔除": "dear"})


@app.get("/research", response_class=HTMLResponse)
def research_page(request: Request, account: str = "", code: str = ""):
    found = None
    if code.strip():
        u = universe(_today(), ("STOCK", "ETF"))
        hit = u[u.code == code.strip()]
        if not hit.empty:
            row = hit.iloc[0]
            found = {"security_id": row.security_id, "code": row.code, "name": row["name"],
                     "summary": valuation_summary(row.security_id) if load_latest_valuation(row.security_id) else None,
                     "eta": _valuation_eta(row.instrument_type),
                     "job": _valuation_progress(VALUE_JOBS.get(row.security_id))}
    return _page(request, "research.html", account or None, code=code.strip(), found=found)


def _valuation_eta(instrument_type):
    return "ETF 约 5 秒" if instrument_type == "ETF" else "普通股或银行股约 30–90 秒"


def _valuation_start(total):
    return {"state": "running", "started": datetime.now(BJ).strftime("%H:%M:%S"),
            "start_tick": monotonic(), "total": total, "count": 0}


def _valuation_progress(status):
    if status is None:
        return None
    status = status.copy()
    status["elapsed"] = int(status.get("end_tick", monotonic()) - status["start_tick"])
    return status


def _value_job(security):
    status = VALUE_JOBS[security]
    try:
        value_company(security, _today())
    except Exception as error:   # 后台线程的错误要显示在页面上
        status.update(state="error", message=f"{type(error).__name__}: {error}",
                      finished=datetime.now(BJ).strftime("%H:%M:%S"), end_tick=monotonic())
    else:
        status.update(state="done", count=1, finished=datetime.now(BJ).strftime("%H:%M:%S"), end_tick=monotonic())


@app.post("/research/value")
def research_value(account: str = Form(""), security: str = Form(...), back: str = Form("")):
    """在后台估值，页面显示进度并自动刷新。"""
    if VALUE_JOBS.get(security, {}).get("state") != "running":
        VALUE_JOBS[security] = _valuation_start(1)
        threading.Thread(target=_value_job, args=(security,), daemon=True).start()
    return RedirectResponse(back or _url("/valuation", account=account, security=security), status_code=303)


def _data_status():
    """数据更新到哪一天：每日作业日志、夜间回补日志、各类数据的最新日期与覆盖。"""
    runlog = DATA_ROOT / "runlog"
    daily = sorted(runlog.glob("daily_*.json"))
    job = json.loads(daily[-1].read_text(encoding="utf-8")) if daily else None
    night = sorted(runlog.glob("夜间回补_*.log"))
    night_tail = night[-1].read_text(encoding="utf-8").strip().splitlines()[-3:] if night else []
    bars_year = sorted((STD_ROOT / "daily_bars").glob("year=*"))[-1]
    bars_last = max(pd.read_parquet(bars_year / "part-000.parquet", columns=["trading_date"]).trading_date)
    conn = sqlite3.connect(BUSINESS_DB)
    scan_last = conn.execute("SELECT MAX(trading_date) FROM scan_run WHERE status='成功'").fetchone()[0]
    conn.close()
    fin_ids = {sid for path in FINANCIALS_ROOT.glob("year=*/*.parquet")
               for sid in pq.read_table(path, columns=["security_id"]).column(0).unique().to_pylist()}
    actions = pd.read_parquet(STD_ROOT / "corporate_actions" / "corporate_actions.parquet", columns=["security_id"])
    research_files = sorted(runlog.glob("research_*.json"))
    research = json.loads(research_files[-1].read_text(encoding="utf-8")) if research_files else None
    return {"job": job, "job_file": daily[-1].name if daily else None, "night_tail": night_tail, "research": research,
            "bars_last": bars_last, "scan_last": scan_last,
            "fin_count": len(fin_ids), "actions_count": actions.security_id.nunique()}


BACKTEST_JSON = DATA_ROOT / "报告缓存" / "规则回测.json"
SCENARIO_LABELS = {"OPEN_SCENARIO": "开盘成交", "DAY_SCENARIO": "全日均价"}
EXIT_LABELS = {"HORIZON": "到期退出", "TURTLE_LOW10": "10 日低点退出"}
STRATEGY_COLOR, BENCH_COLOR = "#b55432", "#2b6cb0"   # 作图规范校验通过（底色 #fffdf8）


def _hist_svg(hist):
    """完成交易收益分布：每 2% 一档的柱子，悬停看区间与笔数；0 处一条竖线。"""
    w, h, pad = 420, 130, 22
    n, top = len(hist), max(b["count"] for b in hist) or 1
    bw = (w - 2 * pad) / n
    parts = [f'<svg viewBox="0 0 {w} {h + 20}" class="chart" role="img" aria-label="完成交易收益分布">']
    for i, b in enumerate(hist):
        bh = (h - 10) * b["count"] / top
        lo = "−∞" if b["lower"] is None else f'{b["lower"] * 100:.0f}%'
        hi = "+∞" if b["upper"] is None else f'{b["upper"] * 100:.0f}%'
        x = pad + i * bw
        parts.append(f'<rect x="{x + 1:.1f}" y="{h - bh:.1f}" width="{max(bw - 2, 1):.1f}" height="{bh:.1f}" rx="2" '
                     f'fill="{STRATEGY_COLOR}"><title>{lo} 至 {hi}：{b["count"]} 笔</title></rect>')
        if b["lower"] == 0:
            parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{h}" stroke="var(--ink-3)" stroke-dasharray="3 3"/>')
    parts.append(f'<line x1="{pad}" x2="{w - pad}" y1="{h}" y2="{h}" stroke="var(--line)"/>')
    for frac, label in ((0, "≤ −30%"), (0.5, "0"), (1, "≥ +30%")):
        parts.append(f'<text x="{pad + frac * (w - 2 * pad):.0f}" y="{h + 15}" font-size="11" text-anchor="middle" fill="var(--ink-3)">{label}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _nav_svg(series):
    """账户净值（陶土色）与沪深 300（蓝）都从 1 起；悬停每一天看两者。"""
    w, h, pad_l, pad_r, pad_t = 640, 200, 44, 70, 10
    pts = [p for p in series if p["normalized_nav"] is not None]
    values = [p["normalized_nav"] for p in pts] + [p["benchmark_normalized"] for p in pts if p["benchmark_normalized"] is not None]
    lo, hi = min(values + [1.0]), max(values + [1.0])
    span = (hi - lo) or 1
    xs = lambda i: pad_l + i * (w - pad_l - pad_r) / max(len(pts) - 1, 1)
    ys = lambda v: pad_t + (hi - v) / span * (h - pad_t - 20)
    line = lambda key: " ".join(f"{xs(i):.1f},{ys(p[key]):.1f}" for i, p in enumerate(pts) if p[key] is not None)
    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="账户净值与沪深 300">',
             f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{ys(1):.1f}" y2="{ys(1):.1f}" stroke="var(--line)" stroke-dasharray="3 3"/>']
    nd = 2 if span >= 0.05 else 3 if span >= 0.005 else 4   # 波动小时多给小数位，免得两头都显示 1.00
    for v in sorted({lo, 1.0, hi}):
        parts.append(f'<text x="{pad_l - 6}" y="{ys(v) + 4:.1f}" font-size="11" text-anchor="end" fill="var(--ink-3)">{v:.{nd}f}</text>')
    parts.append(f'<polyline points="{line("benchmark_normalized")}" fill="none" stroke="{BENCH_COLOR}" stroke-width="2"/>')
    parts.append(f'<polyline points="{line("normalized_nav")}" fill="none" stroke="{STRATEGY_COLOR}" stroke-width="2"/>')
    last = pts[-1]
    parts.append(f'<text x="{w - pad_r + 6}" y="{ys(last["normalized_nav"]) + 4:.1f}" font-size="11" fill="var(--ink-2)">账户 {last["normalized_nav"]:.{nd}f}</text>')
    if last["benchmark_normalized"] is not None:
        parts.append(f'<text x="{w - pad_r + 6}" y="{ys(last["benchmark_normalized"]) + 4:.1f}" font-size="11" fill="var(--ink-2)">沪深 300 {last["benchmark_normalized"]:.{nd}f}</text>')
    step = (w - pad_l - pad_r) / max(len(pts) - 1, 1)
    for i, p in enumerate(pts):   # 悬停目标：每天一条透明竖带
        bench = "—" if p["benchmark_normalized"] is None else f'{p["benchmark_normalized"]:.3f}'
        parts.append(f'<rect class="hit" x="{xs(i) - step / 2:.1f}" y="{pad_t}" width="{step:.1f}" height="{h - pad_t - 20}">'
                     f'<title>{p["date"]}　账户 {p["normalized_nav"]:.3f}　沪深 300 {bench}</title></rect>')
    parts.append(f'<text x="{pad_l}" y="{h - 4}" font-size="11" fill="var(--ink-3)">{pts[0]["date"]}</text>')
    parts.append(f'<text x="{w - pad_r}" y="{h - 4}" font-size="11" text-anchor="end" fill="var(--ink-3)">{pts[-1]["date"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


@app.get("/backtest", response_class=HTMLResponse)
def backtest_page(request: Request, account: str = ""):
    data = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))
    for rule in data["rules"]:
        for g in rule["candidate_research"]:
            g["hist_svg"] = _hist_svg(g["closed_r_histogram"])
        for a in rule["account_backtest"]:
            a["nav_svg"] = _nav_svg(a["nav_series"])
    return _page(request, "backtest.html", account or None, data=data, SCENARIO_LABELS=SCENARIO_LABELS,
                 EXIT_LABELS=EXIT_LABELS, STRATEGY_COLOR=STRATEGY_COLOR, BENCH_COLOR=BENCH_COLOR)


@app.get("/paper", response_class=HTMLResponse)
def paper_page(request: Request, account: str = "", book: str = ""):
    names = kit.cached(("paper_names", _today()), 60,
                       lambda: kit.securities().set_index("security_id")[["code", "name"]].to_dict("index"))
    books = []
    for acct in paper_accounts():
        account_id = acct["account_id"]
        o = kit.cached(("paper_overview", account_id, acct["run_id"], acct["current_day"]), 60,
                       lambda: paper_overview(account_id))
        series = [{"date": p["trading_date"], "normalized_nav": float(p["unit_nav"]),
                   "benchmark_normalized": None if p["benchmark_nav"] is None else float(p["benchmark_nav"])}
                  for p in o["nav_series"]]
        skips = {}
        for k in o["skips"]:
            skips[k["reason"]] = skips.get(k["reason"], 0) + 1
        books.append({**o, "id": acct["account_id"], "names": names, "nav_svg": _nav_svg(series) if len(series) >= 2 else None,
                      "skip_counts": skips, "rules": [RULE_LABELS.get(r, r) for r in acct["rule_ids"]]})
    current = next((b for b in books if b["id"] == book), books[0] if books else None)
    return _page(request, "paper.html", account or None, books=books, current=current, STRATEGY_COLOR=STRATEGY_COLOR, BENCH_COLOR=BENCH_COLOR)


@app.get("/data", response_class=HTMLResponse)
def data_page(request: Request, account: str = ""):
    return _page(request, "data.html", account or None, status=_data_status())


# ---------- 持仓体检 ----------

def _held(account_id):
    return sorted({lot.security_id for lot in _state(account_id).lots if lot.qty_remaining})


def _refresh_job(account_id, end):
    status = REFRESH[account_id]
    try:
        ids = _held(account_id)
        status["total"] = len(ids)
        result = ingest_daily(ids, end - timedelta(days=20), end)
        failed = {source: info["errors"] for source, info in result["sources"].items() if info["errors"]}
        # 同时把快照日 / 买入日之后已实施的分红、送转记进账本（同一行动只处理一次）。
        state = _state(account_id)
        records = apply_corporate_actions(state, load_corporate_actions().to_dict("records"), end)
        conn = _conn()
        save_state(conn, state)
        conn.close()
        applied = [r for r in records if r["status"] == "APPLIED"]
        status.update(state="done", rows=result["rows_written"], failed=failed, actions=len(applied))
    except Exception as error:   # 后台线程的错误要显示在页面上，不能只留在控制台
        status.update(state="error", message=f"{type(error).__name__}: {error}")
    status["finished"] = datetime.now(BJ).strftime("%H:%M:%S")


@app.post("/checkup/refresh")
def refresh(account: str = Form(...), on: str = Form("")):
    if REFRESH.get(account, {}).get("state") != "running":
        REFRESH[account] = {"state": "running", "started": datetime.now(BJ).strftime("%H:%M:%S")}
        threading.Thread(target=_refresh_job, args=(account, _today()), daemon=True).start()
    return _back("/checkup", account=account, on=on)


@app.get("/checkup", response_class=HTMLResponse)
def checkup_page(request: Request, account: str = "", on: str = ""):
    account = _default_account(account)
    if not account:
        return _back("/accounts", need="持仓体检")
    on_date = date.fromisoformat(on) if on else _today()
    result = checkup(account, on_date)
    totals = result["totals"]
    total_assets = None if totals["market_value"] is None else totals["market_value"] + totals["cash"]
    pnl_known = [h.pnl for h in result["holdings"] if h.pnl is not None]
    cost_known = [h.cost_total for h in result["holdings"] if h.pnl is not None]
    pnl_total = sum(pnl_known, Decimal("0")) if pnl_known else None
    pnl_ratio = pnl_total / sum(cost_known, Decimal("0")) if pnl_known and sum(cost_known, Decimal("0")) else None
    holdings = sorted(result["holdings"], key=lambda h: h.market_value or Decimal("-1"), reverse=True)
    segments = []
    if total_assets:
        for index, h in enumerate(holdings[:7]):
            segments.append({"label": h.name, "code": h.code, "share": h.market_value / total_assets, "color": SEGMENT_COLORS[index]})
        rest = sum((h.market_value for h in holdings[7:]), Decimal("0"))
        if rest:
            segments.append({"label": f"其余 {len(holdings) - 7} 只", "share": rest / total_assets, "color": "#ead7cb"})
        if totals["cash"]:
            segments.append({"label": "现金", "share": totals["cash"] / total_assets, "color": "var(--cash)"})
        for segment in segments:
            segment["width"] = round(float(segment["share"]) * 100, 3)
    valuations = [_valuation_row(h) for h in holdings]
    basis = next((_discount_basis(v["run"]) for v in valuations if v["run"] and v["run"]["asset_class"] != "ETF"), None)
    views = {row["security_id"]: row for row in load_daily_views(account, on_date)}
    return _page(request, "checkup.html", account, result=result, holdings=holdings, on=on_date.isoformat(),
                 total_assets=total_assets, pnl_total=pnl_total, pnl_ratio=pnl_ratio, segments=segments,
                 views=views, portfolio_view=views.get("组合"), view_refresh=VIEW_REFRESH.get(account),
                 VERDICT_KIND=VERDICT_KIND,
                 pnl_count=len(pnl_known), valuations=valuations, basis=basis,
                 val_refresh=_valuation_progress(VAL_REFRESH.get(account)),
                 refresh=REFRESH.get(account), cash_weight=None if total_assets in (None, 0) else totals["cash"] / total_assets)


# ---------- 估值 ----------

def _value(run, key):
    item = run["inputs"].get(key)
    return item.get("value") if isinstance(item, dict) else None


def _discount_basis(run):
    """折现率怎么来的：10 年国债 + 风险溢价 × β，一行话放在估值表头。"""
    item = run["inputs"].get("discount") or {}
    parts = (item.get("operator") or {}).get("intermediates") or {}
    erp = parts.get("erp") or {}
    return {"coe": item.get("value"), "rf": (parts.get("treasury") or {}).get("value"),
            "erp": erp.get("total_erp", erp.get("value")), "beta": run["params"].get("beta_choice"),
            "g": run["params"].get("g"), "erp_date": erp.get("data_date")}


def _verdict(summary):
    low, high, price = summary.get("value_low"), summary.get("value_high"), summary.get("price")
    if summary.get("asset_class") == "ETF":
        return {"kind": "none", "text": "ETF 看股息率", "note": "基金不套企业估值法"}
    if low is None or price is None:
        return {"kind": "none", "text": "没有可用的模型价值"}
    if price < low:
        return {"kind": "cheap", "text": f"便宜 {_pct(1 - price / low)}", "note": "现价低于模型价值下沿"}
    if price > high:
        return {"kind": "dear", "text": f"偏贵 {_pct(price / high - 1)}", "note": "现价高于模型价值上沿"}
    return {"kind": "fair", "text": "在区间内", "note": "现价落在模型价值区间里"}


def _implied(run, summary):
    """现价隐含了什么：银行 / 保险看隐含长期 ROE 与隐含股权成本，工商看隐含增长。"""
    if summary.get("implied_roe") is not None:
        roe1, bvps, price, g = _value(run, "roe1"), _value(run, "bvps"), _value(run, "price"), run["params"]["g"]
        coe = g + (roe1 - g) / (price / bvps) if None not in (roe1, bvps, price) else None
        return {"roe": summary["implied_roe"], "roe_now": roe1, "coe": coe}
    if summary.get("implied_growth") is not None:
        return {"growth": summary["implied_growth"]}
    if summary.get("asset_class") == "ETF":
        found = [r["result"]["value"] for r in run["results"] if r["method"] == "DIVIDEND_YIELD"]
        return {"yield": found[0]} if found else None
    return None


def _valuation_row(holding):
    run = load_latest_valuation(holding.security_id)
    if run is None:
        return {"holding": holding, "run": None}
    summary = valuation_summary(holding.security_id)
    return {"holding": holding, "run": run, "summary": summary, "verdict": _verdict(summary),
            "implied": _implied(run, summary), "label": CLASS_LABELS.get(summary["asset_class"], summary["asset_class"])}


def _valuation_job(account_id, on_date):
    status = VAL_REFRESH[account_id]
    try:
        ids = _held(account_id)
        status["total"] = len(ids)
        for index, security in enumerate(ids, 1):
            sec = get_security(security, on_date)
            status.update(current=sec["name"] if sec else security,
                          eta=_valuation_eta(sec["instrument_type"] if sec else None))
            value_company(security, on_date)
            status["count"] = index
    except Exception as error:   # 后台线程的错误要显示在页面上
        status.update(state="error", message=f"{type(error).__name__}: {error}",
                      finished=datetime.now(BJ).strftime("%H:%M:%S"), end_tick=monotonic())
    else:
        status.update(state="done", finished=datetime.now(BJ).strftime("%H:%M:%S"), end_tick=monotonic())


def _view_job(account_id, on_date):
    status = VIEW_REFRESH[account_id]
    try:
        rows = daily_view(account_id, on_date)
        status.update(state="done", count=len(rows),
                      tokens=sum(int(r.get("input_tokens") or 0) + int(r.get("output_tokens") or 0) for r in rows))
    except Exception as error:   # 后台线程的错误要显示在页面上
        status.update(state="error", message=f"{type(error).__name__}: {error}")
    status["finished"] = datetime.now(BJ).strftime("%H:%M:%S")


@app.post("/views/refresh")
def views_refresh(account: str = Form(...), on: str = Form("")):
    on_date = date.fromisoformat(on) if on else _today()
    if VIEW_REFRESH.get(account, {}).get("state") != "running":
        VIEW_REFRESH[account] = {"state": "running", "started": datetime.now(BJ).strftime("%H:%M:%S")}
        threading.Thread(target=_view_job, args=(account, on_date), daemon=True).start()
    return _back("/checkup", account=account, on=on)


@app.post("/valuation/refresh")
def valuation_refresh(account: str = Form(...), on: str = Form("")):
    if VAL_REFRESH.get(account, {}).get("state") != "running":
        VAL_REFRESH[account] = _valuation_start(None)
        threading.Thread(target=_valuation_job, args=(account, _today()), daemon=True).start()
    return _back("/checkup", account=account, on=on)


@app.get("/valuation", response_class=HTMLResponse)
def valuation_page(request: Request, security: str, account: str = ""):
    run = load_latest_valuation(security)
    security_row = get_security(security, _today())
    job = _valuation_progress(VALUE_JOBS.get(security))
    eta = _valuation_eta(security_row["instrument_type"] if security_row else None)
    if run is None:
        return _page(request, "valuation.html", account or None, run=None, security=security_row, job=job, eta=eta)
    summary = valuation_summary(security)
    rows = sorted(run["results"], key=lambda r: (ROLE_ORDER.get(r["role"], 9), r["method"]))
    inputs = [(key, item) for key, item in run["inputs"].items()
              if isinstance(item, dict) and "@" not in key and key not in ("discount", "price", "shares")]
    return _page(request, "valuation.html", account or None, run=run, security=security_row, summary=summary, job=job, eta=eta,
                 verdict=_verdict(summary), implied=_implied(run, summary), basis=_discount_basis(run),
                 label=CLASS_LABELS.get(run["asset_class"], run["asset_class"]),
                 rows=rows, inputs=inputs, METHOD_LABELS=METHOD_LABELS, INPUT_LABELS=INPUT_LABELS,
                 RATIO_INPUTS=RATIO_INPUTS)


@app.get("/checkup/report")
def checkup_report(account: str, on: str):
    on_date = date.fromisoformat(on)
    path = REPORT_ROOT / f"持仓体检_{account}_{on_date.isoformat()}.html"
    render_checkup_html(checkup(account, on_date), path)
    return FileResponse(path, media_type="text/html", filename=path.name)


# ---------- 导入 ----------

def _save_upload(upload: UploadFile) -> Path:
    stamp = datetime.now(BJ)
    folder = UPLOAD_ROOT / stamp.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stamp:%H%M%S}_{Path(upload.filename).name}"
    path.write_bytes(upload.file.read())
    return path


@app.get("/import", response_class=HTMLResponse)
def import_page(request: Request, account: str = "", error: str = ""):
    account = _default_account(account)
    if not account:
        return _back("/accounts", need="导入持仓")
    return _page(request, "import.html", account, batches=list_batches(account, 12), today=_today().isoformat(),
                 error=error, manual_rows=range(8))


@app.post("/import/file")
def import_file(account: str = Form(...), kind: str = Form(...), file: UploadFile = File(...)):
    path = _save_upload(file)
    try:
        batch = import_csv(path, account, kind)
    except ValueError as error:   # 老式二进制 xls 之类，把原因带回页面
        return _back("/import", account=account, error=str(error).replace(path.name, file.filename))
    return _back(f"/batch/{batch}", account=account)


@app.post("/import/screenshots")
def import_images(account: str = Form(...), files: list[UploadFile] = File(...)):
    paths = [str(_save_upload(item)) for item in files if item.filename]
    return _back(f"/batch/{import_screenshots(paths, account)}", account=account)


@app.post("/import/manual")
async def import_manual(request: Request):
    form = await request.form()
    account = form["account"]
    rows = []
    for index in range(8):
        row = {field: str(form.get(f"{field}_{index}", "")).strip()
               for field in ("code", "name", "qty", "sellable_qty", "cost_price")}
        if row["code"] or row["name"]:
            row = {key: value for key, value in row.items() if value}
            row["statement_as_of"] = form.get("statement_as_of") or _today().isoformat()
            rows.append(row)
    if not rows:
        return _back("/import", account=account, error="手工录入一行都没填")
    return _back(f"/batch/{add_manual_rows(account, rows)}", account=account)


@app.get("/batches", response_class=HTMLResponse)
def batches_page(request: Request, account: str = ""):
    account = _default_account(account)
    if not account:
        return _back("/accounts", need="导入记录")
    return _page(request, "batches.html", account, batches=list_batches(account, 200))


def _candidates(reason):
    if not reason or "候选：" not in reason:
        return []
    ids = [item.strip() for item in reason.split("候选：", 1)[1].split(",")]
    return [get_security(security_id, _today()) for security_id in ids]


def _cell(row, field):
    """核对页一格：显示文字、状态、原因，以及修改框里预填的值（没认准时预填识别原文）。"""
    values, states = row["normalized_fields"], row["field_states"]
    value = values.get(field)
    state = states.get(field) or {"status": "CONFIRMED" if value not in (None, "") else "MISSING"}
    if field == "code":
        state = states.get("security_id", state) if values.get("security_id") or "security_id" in states else state
    raw = state.get("raw_text")
    if field == "executed_at" and value:
        value = datetime.fromisoformat(value).astimezone(BJ).strftime("%H:%M:%S")
    if field == "side" and value:
        text = {"BUY": "买入", "SELL": "卖出"}.get(value, value)
    elif field in ("qty", "sellable_qty") and value is not None:
        text = _qty(value)
    elif field in ("market_value", "unrealized_pnl", "fee_total") and value is not None:
        text = _money(value)
    elif field in ("cost_price", "price") and value is not None:
        text = _price(value)
    else:
        text = value if value not in (None, "") else raw
    if field == "code" and not values.get("security_id"):
        text = values.get("code") or raw
        state = {**state, "reason": "代码未识别，填上 6 位代码"}
    return {"field": field, "text": text, "status": state["status"], "reason": state.get("reason"),
            "input": value if value not in (None, "") else (raw or "")}


@app.get("/batch/{batch_id}", response_class=HTMLResponse)
def batch_page(request: Request, batch_id: str, account: str, done: str = "", error: str = ""):
    batch, rows = batch_detail(batch_id)
    fields = (FILL_FIELDS if batch["statement_kind"] == "FILLS" else
              IMAGE_FIELDS if batch["source_kind"] == "IMAGE" else SNAPSHOT_FIELDS)
    for row in rows:
        reason = row["field_states"].get("security_id", {}).get("reason")
        row["candidates"] = _candidates(reason) if row["row_status"] == "PENDING" else []
        row["cells"] = [_cell(row, field) for field in fields]
        row["ocr"] = row["raw_fields"].get("ocr_row")
    diff = None
    if batch["statement_kind"] == "POSITION_SNAPSHOT" and any(r["row_status"] in ("APPLIED", "OBSERVED") for r in rows):
        diff = diff_against_ledger(account, batch_id).to_dict("records")
        fills = {fill.security_id for fill in _state(account).fills}
        for item in diff:
            if item["security_id"]:
                security = get_security(item["security_id"], _today())
                item.update(name=security["name"], code=security["code"])
            item["droppable"] = item["broker_qty"] is None and item["security_id"] not in fills
    counts = {}
    for row in rows:
        counts[row["row_status"]] = counts.get(row["row_status"], 0) + 1
    return _page(request, "batch.html", account, batch=batch, rows=rows, fields=fields, diff=diff,
                 counts=counts, done=done, error=error)


@app.post("/batch/{batch_id}/edit")
async def batch_edit(request: Request, batch_id: str):
    form = await request.form()
    updates = {key[2:]: str(value) for key, value in form.items() if key.startswith("f_")}
    try:
        edit_row(batch_id, form["row_id"], updates)
    except (LookupError, ValueError, ArithmeticError) as error:   # 代码查不到、数字写错：原因带回页面
        message = str(error)
        for key, label in FIELD_LABELS.items():
            message = message.replace(f"{key} 填的", f"{label}填的")
        return _back(f"/batch/{batch_id}", account=form["account"], error=f"这一行没改成：{message}")
    return _back(f"/batch/{batch_id}", account=form["account"])


@app.post("/batch/{batch_id}/pick")
def batch_pick(batch_id: str, account: str = Form(...), row_id: str = Form(...), security_id: str = Form(...)):
    confirm_row_security(batch_id, row_id, security_id)
    return _back(f"/batch/{batch_id}", account=account)


@app.post("/batch/{batch_id}/confirm")
def batch_confirm(batch_id: str, account: str = Form(...)):
    result = confirm(batch_id)
    done = "，".join(f"{label} {len(result.get(key, []))} 行" for key, label in
                    (("applied", "入账"), ("observed", "仅对账"), ("duplicates", "重复"), ("pending", "仍待确认"))
                    if result.get(key))
    return _back(f"/batch/{batch_id}", account=account, done=done or result.get("status", "没有可入账的行"))


@app.post("/positions/drop")
def drop_position(account: str = Form(...), security_id: str = Form(...), back: str = Form(...)):
    drop_snapshot_position(account, security_id)
    return RedirectResponse(back, status_code=303)


# ---------- 账户 ----------

@app.get("/accounts", response_class=HTMLResponse)
def accounts_page(request: Request, account: str = "", error: str = "", need: str = "", cash_error: str = ""):
    return _page(request, "accounts.html", account, today=_today().isoformat(), error=error, need=need,
                 cash_error=cash_error)


@app.post("/accounts/new")
def account_new(account_id: str = Form(...), account_type: str = Form("REAL"),
                cash: str = Form("0"), as_of: str = Form("")):
    account_id = account_id.strip()
    if any(a["account_id"] == account_id for a in _accounts()):
        return _back("/accounts", error=f"已有账户 {account_id}")
    state = AccountState(Account(account_id, account_type, opening_cash=Decimal(cash.replace(",", "") or "0"),
                                 opening_as_of=date.fromisoformat(as_of) if as_of else _today()))
    conn = _conn()
    save_state(conn, state)
    conn.close()
    return _back("/import", account=account_id)


@app.post("/accounts/cash")
def account_cash(account: str = Form(...), cash: str = Form("")):
    """按券商当前资金校准：差额记一笔现金调整，不改历史。"""
    cash = cash.strip()
    if not cash:
        return _back("/accounts", account=account, cash_error="请输入要校准的现金金额。")
    if not re.fullmatch(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)", cash):
        return _back("/accounts", account=account, cash_error="现金金额格式无效，请输入十进制金额，例如 125,000.50。")
    target = Decimal(cash.replace(",", ""))
    state = _state(account)
    difference = target - state.cash
    if difference:
        today = _today()
        state.cash = target
        state.cash_movements.append(CashMovement("CASH_ADJUST", difference, today,
                                                 f"WORKBENCH:{datetime.now(BJ):%Y%m%d%H%M%S}"))
    conn = _conn()
    save_state(conn, state)
    conn.close()
    return _back("/accounts", account=account)


# ---------- 模型设置 ----------

def _mask(key):
    return "" if not key else (key[:3] + "…" + key[-4:] if len(key) > 10 else "已填")


def _enabled_model_choices(settings):
    choices = []
    for p in llm.enabled_providers(settings):
        for m in p.get("models") or []:
            choices.append((p, m, llm.model_opts(p, m)))
    return choices


def _recent_health(calls):
    total = len(calls)
    ok_count = sum(1 for c in calls if c.get("ok"))
    fb_count = sum(1 for c in calls if c.get("fallback_used"))
    times = [c["elapsed_seconds"] for c in calls if c.get("elapsed_seconds") is not None]
    avg_sec = round(sum(times) / len(times), 2) if times else None
    return {"total": total, "ok": ok_count, "fail": total - ok_count,
            "rate": round(ok_count * 100 / total, 1) if total else None,
            "fallback": fb_count, "avg_sec": avg_sec}


@app.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, account: str = "", done: str = "", error: str = "", edit: str = ""):
    settings = llm.load_settings()
    used = {p["id"] for p in settings["providers"]}
    recent_calls = llm.load_recent_calls(30)
    return _page(request, "settings.html", account or None, settings=settings, tasks=llm.TASKS, mask=_mask,
                 opts=llm.model_opts, level_choices=llm.level_choices, level_names=llm.LEVEL_NAMES,
                 enabled_choices=_enabled_model_choices(settings),
                 recent_calls=recent_calls, recent_health=_recent_health(recent_calls),
                 presets=[p for p in llm.PRESETS if p["id"] not in used], edit=edit, done=done, error=error,
                 file=str(llm.SETTINGS_FILE))


@app.post("/settings/tasks")
async def settings_tasks(request: Request):
    """保存全站 5 类任务路由以及全局备用降级通道。"""
    form = await request.form()
    account = str(form.get("account") or "")
    settings = llm.load_settings()
    for task in llm.TASKS:
        raw = str(form.get(task) or "").strip()
        if "|" in raw:
            pid, model = raw.split("|", 1)
            settings["tasks"][task] = {"provider": pid, "model": model}
    fb_raw = str(form.get("fallback") or "").strip()
    if "|" in fb_raw:
        fb_pid, fb_model = fb_raw.split("|", 1)
        settings["fallback"] = {"enabled": True, "provider": fb_pid, "model": fb_model}
    else:
        settings["fallback"] = {"enabled": False, "provider": "", "model": ""}
    llm.save_settings(settings)
    return _back("/settings", account=account, done="已保存任务路由与备用降级配置")


@app.post("/settings/provider")
def settings_provider(account: str = Form(""), id: str = Form(...), name: str = Form(...), base_url: str = Form(...),
                      api_key: str = Form(""), models: str = Form(""), json_mode: str = Form("object"),
                      default_timeout: str = Form("120"), keep_key: str = Form("")):
    """新增或修改一个服务商；密钥框留空表示不改原来的密钥；修改时模型及其设置与启用状态不动。"""
    settings = llm.load_settings()
    pid = id.strip()
    old = next((p for p in settings["providers"] if p["id"] == pid), None)
    entry = {
        "id": pid,
        "name": name.strip(),
        "base_url": base_url.strip().rstrip("/"),
        "api_key": api_key.strip() or (old["api_key"] if old and keep_key else ""),
        "json_mode": json_mode,
        "enabled": old.get("enabled", True) if old else True,
        "default_timeout": llm.clamp_timeout(default_timeout.strip() or None, llm.DEFAULT_TIMEOUT),
        "models": old["models"] if old else [m.strip() for m in models.replace("，", ",").split(",") if m.strip()],
        "model_opts": old.get("model_opts", {}) if old else {},
    }
    if old:
        settings["providers"][settings["providers"].index(old)] = entry
    else:
        settings["providers"].append(entry)
    llm.save_settings(settings)
    return _back("/settings", account=account, done=f"已保存服务商：{entry['name']}")


@app.post("/settings/provider/toggle")
def settings_provider_toggle(account: str = Form(""), id: str = Form(...)):
    """启用或停用服务商；停用后不出现在任务下拉但不丢配置。"""
    settings = llm.load_settings()
    p = llm.provider(settings, id)
    p["enabled"] = not p.get("enabled", True)
    llm.save_settings(settings)
    state_text = "启用" if p["enabled"] else "停用"
    return _back("/settings", account=account, done=f"已{state_text}服务商：{p['name']}")


@app.post("/settings/provider/ping")
def settings_provider_ping(id: str = Form(...)):
    """一键检测服务商连通性与延迟。"""
    p = llm.provider(llm.load_settings(), id)
    return llm.test_provider(p)


@app.post("/settings/provider/delete")
def settings_provider_delete(account: str = Form(""), id: str = Form(...)):
    """删除未被引用的服务商。"""
    settings = llm.load_settings()
    in_use = [llm.TASKS[t] for t, c in settings["tasks"].items() if t in llm.TASKS and c.get("provider") == id]
    fb = settings.get("fallback") or {}
    if fb.get("enabled") and fb.get("provider") == id:
        in_use.append("全局备用降级通道")
    if in_use:
        return _back("/settings", account=account, error=f"该服务商还在用于：{'、'.join(in_use)}，请先切换后再删除。")
    p = llm.provider(settings, id)
    settings["providers"] = [item for item in settings["providers"] if item["id"] != id]
    llm.save_settings(settings)
    return _back("/settings", account=account, done=f"已删除服务商：{p['name']}")


def _meta_opts(meta):
    """获取模型带回的上下文、输出上限、思考档位。"""
    return {k: meta[k] for k in ("context", "limit_output", "levels") if meta.get(k)}


@app.post("/settings/fetch")
def settings_fetch(id: str = Form(...)):
    """获取服务商能用的模型；已加的模型顺手补上上下文、输出上限和思考档位。"""
    settings = llm.load_settings()
    p = llm.provider(settings, id)
    try:
        models = llm.list_models(p)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:400]}
    opts = p.setdefault("model_opts", {})
    for meta in models:
        if meta["id"] in p["models"]:
            opts[meta["id"]] = {**opts.get(meta["id"], {}), **_meta_opts(meta)}
    llm.save_settings(settings)
    return {"models": models, "added": p["models"]}


@app.post("/settings/model/add")
def settings_model_add(account: str = Form(""), id: str = Form(...), model: str = Form(...), meta: str = Form("{}")):
    """把模型加进服务商；从获取列表点的会带上上下文和思考档位。"""
    settings = llm.load_settings()
    p = llm.provider(settings, id)
    model = model.strip()
    if model not in p["models"]:
        p["models"].append(model)
    p.setdefault("model_opts", {})[model] = {**p["model_opts"].get(model, {}), **_meta_opts(json.loads(meta))}
    llm.save_settings(settings)
    return _back("/settings", account=account, done=f"已加模型：{model}")


@app.post("/settings/model/remove")
def settings_model_remove(account: str = Form(""), id: str = Form(...), model: str = Form(...)):
    settings = llm.load_settings()
    in_use = [llm.TASKS[t] for t, c in settings["tasks"].items()
              if t in llm.TASKS and c.get("provider") == id and c.get("model") == model]
    fb = settings.get("fallback") or {}
    if fb.get("enabled") and fb.get("provider") == id and fb.get("model") == model:
        in_use.append("全局备用降级通道")
    if in_use:
        return _back("/settings", account=account, error=f"{model} 还在用于：{'、'.join(in_use)}，先给它们换一个。")
    p = llm.provider(settings, id)
    p["models"] = [m for m in p["models"] if m != model]
    p.get("model_opts", {}).pop(model, None)
    llm.save_settings(settings)
    return _back("/settings", account=account, done=f"已移除模型：{model}")


def _row_opts(p, model, context, max_output, reasoning, temperature="", timeout="", tools_enabled="1"):
    return {
        **llm.model_opts(p, model),
        "context": int(context) if context.strip() else None,
        "max_output": int(max_output) if max_output.strip() else None,
        "reasoning": reasoning,
        "temperature": llm.clamp_temperature(temperature.strip() or None),
        "timeout": llm.clamp_timeout(timeout.strip() or None, p.get("default_timeout", llm.DEFAULT_TIMEOUT)),
        "tools_enabled": tools_enabled.strip().lower() in ("1", "true", "on", "yes"),
    }


@app.post("/settings/model/save")
def settings_model_save(account: str = Form(""), id: str = Form(...), model: str = Form(...), context: str = Form(""),
                        max_output: str = Form(""), reasoning: str = Form("default"), temperature: str = Form(""),
                        timeout: str = Form(""), tools_enabled: str = Form("1")):
    settings = llm.load_settings()
    p = llm.provider(settings, id)
    p.setdefault("model_opts", {})[model] = _row_opts(
        p, model, context, max_output, reasoning, temperature, timeout, tools_enabled
    )
    llm.save_settings(settings)
    return _back("/settings", account=account, done=f"已保存 {model} 的设置")


@app.post("/settings/test")
def settings_test(id: str = Form(...), model: str = Form(...), context: str = Form(""), max_output: str = Form(""),
                  reasoning: str = Form("default"), temperature: str = Form(""), timeout: str = Form(""),
                  tools_enabled: str = Form("1")):
    """用这一行当前填的设置（没保存也算）问一道小算术，看通不通、快不快、思考与参数有没有生效。"""
    p = llm.provider(llm.load_settings(), id)
    opts = _row_opts(p, model, context, max_output, reasoning, temperature, timeout, tools_enabled)
    try:
        reply = llm.raw_chat(p, model, [{"role": "user", "content": "17×23 等于几？只回答数字。"}],
                             max_tokens=200, opts=opts, task="manual_test", allow_fallback=False)
    except Exception as error:
        text = f"{type(error).__name__}: {error}"
        if getattr(error, "response", None) is not None:
            text += " " + error.response.text[:300]
        return {"ok": False, "error": text[:500]}
    content = reply["content"] or ""
    return {"ok": True, "seconds": round(reply["elapsed_seconds"], 1), "reply": content.strip()[:60],
            "correct": "391" in content, "reasoning_tokens": reply["reasoning_tokens"],
            "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"],
            "actual_model": reply["actual_model"], "finish_reason": reply["finish_reason"],
            "params": json.dumps(reply["params"], ensure_ascii=False)}


@app.get("/settings/export")
def settings_export(include_keys: int = 0):
    """导出模型设置 JSON；默认不含明文密钥。"""
    content = llm.export_settings(include_keys=bool(include_keys))
    name = "model_settings_with_keys.json" if include_keys else "model_settings.json"
    return Response(content, media_type="application/json; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.post("/settings/import")
async def settings_import(account: str = Form(""), raw_json: str = Form(""), preserve_keys: str = Form("1"),
                          file: UploadFile | None = File(None)):
    """导入模型设置 JSON（支持上传文件或直接粘贴文本）。"""
    text = raw_json.strip()
    if file is not None and file.filename:
        raw_bytes = await file.read()
        if raw_bytes:
            text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        return _back("/settings", account=account, error="请上传 JSON 文件或粘贴设置 JSON 内容。")
    try:
        data = json.loads(text)
        llm.import_settings(data, preserve_existing_keys=(preserve_keys == "1"))
    except (json.JSONDecodeError, ValueError) as exc:
        return _back("/settings", account=account, error=f"导入失败：{exc}")
    return _back("/settings", account=account, done="已导入模型设置并校验生效")


@app.post("/settings/reset")
def settings_reset(account: str = Form("")):
    """恢复默认预设配置（保留同代号服务商的已有密钥）。"""
    llm.reset_settings(keep_keys=True)
    return _back("/settings", account=account, done="已恢复默认预设配置")


@app.post("/settings/recent/clear")
def settings_recent_clear(account: str = Form("")):
    """清空最近模型调用日志。"""
    llm.clear_recent_calls()
    return _back("/settings", account=account, done="已清空最近模型调用记录")


# ---------------------------------------------------------------- 插件式页面（pages/，掌门 11-19）
from markupsafe import Markup, escape as _escape


def _stock_link(code, name=None):
    """任何地方出现股票代码都能点进个股详情页：{{ code|stock(name) }}。"""
    if code in (None, ""):
        return ""
    label = f"{name}（{code}）" if name else str(code)
    return Markup(f'<a class="stock-link" href="/stock/{_escape(code)}">{_escape(label)}</a>')


templates.env.filters["stock"] = _stock_link

import importlib as _importlib
import pkgutil as _pkgutil

from invest.app import pages as _pages

EXTRA_NAV: list[dict] = []
for _module in sorted(_pkgutil.iter_modules(_pages.__path__), key=lambda m: m.name):
    _mod = _importlib.import_module(f"invest.app.pages.{_module.name}")
    app.include_router(_mod.router)
    EXTRA_NAV.extend(getattr(_mod, "NAV", []))
EXTRA_NAV.sort(key=lambda item: item.get("order", 50))
templates.env.globals["EXTRA_NAV"] = EXTRA_NAV
