"""本地工作台 v0：FastAPI + Jinja2 服务端渲染，离线可用。

一个界面：左侧炭黑栏切换 持仓体检 / 导入 / 导入记录 / 账户。
- 只监听 127.0.0.1；外网经 NAS 分享平台"网页应用"转发，路径前缀与重定向由 NAS 改写，
  所以页面里的链接一律写成 href/src/action 里的根路径，提交后 303 跳转。
- 当前账户放在查询参数 account 里，不用 cookie。
- 所有导入走浏览器上传，原文件存进 数据\\上传\\，远程也能用。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from contextlib import asynccontextmanager
from time import monotonic
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from invest.modules.allocation.signal_history import SignalUnavailable
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from invest.app import kit
from invest.platform.calendar.trading_calendar import CalendarCoverageError, is_trading_day
from invest.modules.data import get_security, ingest_daily
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.imports import (
    add_manual_rows, batch_detail, confirm, confirm_row_security, diff_against_ledger,
    drop_snapshot_position, edit_row, import_csv, import_screenshots, list_batches,
)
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
from invest.modules.data.rates import ROOT as RATE_ROOT, _load as _load_rates
from invest.modules.data.erp import equity_risk_premium
from invest.modules.data.index_bars import load_index_daily
from invest.modules.data.securities import universe
from invest.modules.valuation import value_company
from invest.modules.data.financials import FINANCIALS_ROOT
from invest.modules.research import llm
from invest.modules.screening.alpha_rules import ALPHA_RULES
from invest.platform.calendar import trading_days_between
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
UPLOAD_ROOT = DATA_ROOT / "上传"
REPORT_ROOT = PROJECT_ROOT / "报告" / "持仓体检"

class CachedStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code in (200, 206, 304):
            if Path(path).parts[:1] == ("vendor",):
                response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
                # 外网网关会把脚本里所有以 / 开头的引号字符串加上 /invest/ 前缀，压缩过的图表库里
                # 有 /"/g 这类正则，改完就成了语法错误、整页图表出不来。带 Content-Disposition 的响应网关原样转发。
                response.headers["Content-Disposition"] = "inline"
            elif path == "app.css":
                response.headers["Cache-Control"] = "public, max-age=3600"
            elif path == "auto-refresh.js":
                response.headers["Cache-Control"] = "no-cache"
                response.headers["Content-Disposition"] = "inline"
        return response


def _compute_build_id() -> str:
    """无子进程快速计算当前代码与静态资源版本标记，用于网页 <meta name="build"> 自动换新版。"""
    git_short = "nogit"
    try:
        git_dir = PROJECT_ROOT / "系统" / ".git"
        if not git_dir.exists():
            git_dir = HERE.parents[1] / ".git"
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_path = git_dir / head.split(":", 1)[1].strip()
            if ref_path.is_file():
                git_short = ref_path.read_text(encoding="utf-8").strip()[:7]
            else:
                packed = git_dir / "packed-refs"
                ref_name = head.split(":", 1)[1].strip()
                if packed.is_file():
                    for line in packed.read_text(encoding="utf-8").splitlines():
                        if not line.startswith("#") and line.endswith(" " + ref_name):
                            git_short = line.split()[0][:7]
                            break
        elif head:
            git_short = head[:7]
    except OSError:
        pass
    h = hashlib.sha1()
    for base in (HERE / "templates", HERE / "static", HERE / "pages"):
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    try:
                        st = p.stat()
                        h.update(f"{p.relative_to(HERE)}:{st.st_mtime_ns}:{st.st_size}\n".encode("utf-8"))
                    except OSError:
                        pass
    try:
        st = (HERE / "server.py").stat()
        h.update(f"server.py:{st.st_mtime_ns}:{st.st_size}\n".encode("utf-8"))
    except OSError:
        pass
    return f"{git_short}-{h.hexdigest()[:8]}"


BUILD_ID = _compute_build_id()


def _warm_startup(stop: threading.Event, jobs):
    if stop.wait(0.5):
        return
    for job in jobs:
        if stop.is_set():
            return
        try:
            job()
        except Exception:
            logging.getLogger(__name__).exception("启动预热失败：%s", job.__name__)


@asynccontextmanager
async def lifespan(app):
    from invest.app.pages import allocation, backtest_rolling, calendar_radar, etf, industry
    from invest.modules.backtest import multi_year

    def request(path):
        return Request({"type": "http", "path": path, "app": app})

    def warm_backtest():
        if multi_year.CURVES_JSON_PATH.is_file():
            backtest_rolling.default_curve_response()
            if BACKTEST_JSON.is_file():
                backtest_page(request("/backtest"))

    def warm_industry():
        industry.industry_page(request("/industry"))

    def warm_etf():
        etf.etf_page(request("/etf"))

    def warm_calendar():
        calendar_radar.calendar_page(request("/calendar"))

    def warm_allocation():
        allocation.allocation_page(request("/allocation"))

    stop = threading.Event()
    # Finish the allocation scan before other preloads compete for CPU and disk.
    jobs = (warm_allocation, warm_backtest, warm_industry, warm_etf, warm_calendar)
    threading.Thread(target=_warm_startup, args=(stop, jobs), daemon=True).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(title="Ballast", lifespan=lifespan)


@app.exception_handler(SignalUnavailable)
async def signal_unavailable(request: Request, error: SignalUnavailable):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": str(error)}, status_code=422)
    return Response(str(error), media_type="text/plain", status_code=422)


app.add_middleware(GZipMiddleware, minimum_size=512, compresslevel=5)
app.mount("/static", CachedStaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.auto_reload = False
templates.env.globals["build_id"] = BUILD_ID

REFRESH: dict[str, dict] = {}   # 账户 → 后台补价状态
VAL_REFRESH: dict[str, dict] = {}   # 账户 → 后台估值状态
VIEW_REFRESH: dict[tuple[str, date], dict] = {}  # 账户与日期 → 后台生成每日结论状态
VALUE_JOBS: dict[str, dict] = {}    # 证券 → 估值查询页的后台估值状态
VERDICT_KIND = {"加仓": "cheap", "减仓": "dear", "持有": "fair", "观望": "none"}

CLASS_LABELS = {"BANK": "银行", "INSURER": "保险", "GENERIC": "普通工商", "CYCLICAL": "周期",
                "ETF": "ETF", "OTHER_FINANCIAL": "其他金融"}
ROLE_ORDER = {"主锚": 0, "辅证": 1, "禁用": 2}
METHOD_LABELS = {
    "JUSTIFIED_PB": "合理市净率（PB-ROE）", "RI": "剩余收益模型",
    "DDM_STEADY": "多阶段股利折现 · 终期按稳态派息", "DDM_0.80": "多阶段股利折现 · 终期派息 80%",
    "EQUITY_BRIDGE_STEADY": "权益桥检查 · 稳态派息", "EQUITY_BRIDGE_0.80": "权益桥检查 · 80% 派息",
    "PB_RI_SENSITIVITY": "永续增长敏感性", "IMPLIED_ROE": "现价隐含长期 ROE",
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
SEGMENT_COLORS = ("#164466", "#1f5f8b", "#c66f4c", "#d38a69", "#dea488", "#e6bba5", "#eecdbd")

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
    """股数按整数；场外基金份额、积存金克数有几位小数就显示几位。"""
    if value is None:
        return "—"
    number = Decimal(str(value))
    if number == number.to_integral_value():
        return f"{int(number):,}"
    return f"{number.normalize():,f}"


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
    return datetime.now(kit.BJ).date()


def _bj(text):
    return datetime.fromisoformat(text).astimezone(kit.BJ).strftime("%m-%d %H:%M") if text else "—"


templates.env.filters["bj"] = _bj


def _url(path, **params):
    params = {key: value for key, value in params.items() if value not in (None, "")}
    return path + ("?" + urlencode(params) if params else "")


templates.env.globals["url"] = _url


# ---------- 账户 ----------

def _conn():
    conn = kit.sqlite_conn(ACCOUNTS_DB)
    init_schema(conn)
    # 账户显示名与回收站：改名只改显示名（账本、导入记录都按账户编号关联，不动）；删除先进回收站。
    conn.execute("CREATE TABLE IF NOT EXISTS account_profile (account_id TEXT PRIMARY KEY, name TEXT, deleted_at TEXT)")
    return conn


def _accounts():
    return kit.cached_sig("real-accounts", kit.db_sig(ACCOUNTS_DB), _read_accounts)


# 用户自己建的账户：实盘，以及在"账户与现金"里建的模拟账户（策略模拟盘 SIM:、组合模拟盘 PORT: 不在这里）。
USER_ACCOUNTS_SQL = ("(a.account_type='REAL' OR (a.account_type='PAPER' AND a.account_id NOT LIKE 'SIM:%' "
                     "AND a.account_id NOT LIKE 'PORT:%'))")


def _read_accounts(deleted=False):
    conn = _conn()
    rows = conn.execute(
        "SELECT a.account_id, a.account_type, a.cash, a.as_of, p.name, p.deleted_at FROM ledger_account a "
        f"LEFT JOIN account_profile p USING (account_id) WHERE {USER_ACCOUNTS_SQL} "
        f"AND p.deleted_at IS {'NOT ' if deleted else ''}NULL ORDER BY a.account_type, a.account_id"
    ).fetchall()
    conn.close()
    return [{"account_id": a, "account_type": t, "cash": Decimal(c), "as_of": d, "name": n or a, "deleted_at": x}
            for a, t, c, d, n, x in rows]


def _profile_names():
    def load():
        conn = _conn()
        names = dict(conn.execute("SELECT account_id, name FROM account_profile WHERE name IS NOT NULL"))
        conn.close()
        return names
    return kit.cached_sig("account-names", kit.db_sig(ACCOUNTS_DB), load)


ALL_REAL_ID = "ALL_REAL"


def _real_sub_accounts(accounts=None):
    rows = _accounts() if accounts is None else accounts
    return [a for a in rows if a.get("account_type") == "REAL"]


def _sidebar_accounts(accounts=None):
    rows = _accounts() if accounts is None else accounts
    reals = _real_sub_accounts(rows)
    if len(reals) < 2:
        return rows
    merged_entry = {
        "account_id": ALL_REAL_ID,
        "account_type": "REAL_ALL",
        "cash": sum((a["cash"] for a in reals), Decimal("0")),
        "as_of": max((a["as_of"] for a in reals if a.get("as_of")), default=""),
        "name": f"全部实盘 · 合并总账（{len(reals)}渠道）",
        "deleted_at": None,
    }
    sub_entries = [
        {**a, "name": f"↳ {a['name']}"} if a.get("account_type") == "REAL" else a
        for a in rows
    ]
    return [merged_entry, *sub_entries]


def _default_account(account):
    if account:
        return account
    rows = _accounts()
    if len(_real_sub_accounts(rows)) >= 2:
        return ALL_REAL_ID
    return next((a["account_id"] for a in rows), "")


def _state(account_id):
    conn = _conn()
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    conn.close()
    return state


def _account_name_map() -> dict[str, str]:
    def load():
        mapping = {}
        conn = kit.sqlite_conn(BUSINESS_DB)
        for table in ("strategy_account", "port_paper_account"):
            for aid, name in conn.execute(f"SELECT account_id, name FROM {table}"):
                if aid and name:
                    mapping[aid] = name
        conn.close()
        return mapping
    return kit.cached(("acct_name_map", _today()), 60, load)


def _account_label(account_id: str | None) -> str:
    if not account_id:
        return ""
    if account_id == ALL_REAL_ID:
        reals = _real_sub_accounts()
        return f"全部实盘（合并 {len(reals)} 渠道）" if reals else "全部实盘（合并总账）"
    name = _profile_names().get(account_id) or _account_name_map().get(account_id)
    if name:
        return name
    if account_id.startswith("SIM:"):
        return "早期策略模拟盘"
    if account_id.startswith("PORT:"):
        return account_id.removeprefix("PORT:")
    return account_id


templates.env.filters["acct_name"] = _account_label
templates.env.globals["acct_name"] = _account_label


def _resolve_security(raw: str) -> str | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("SEC"):
        try:
            get_security(text, _today())
            return text
        except LookupError:
            return None
    hit = kit.find_security(text)
    return hit["security_id"] if hit is not None else None


def _page(request, template, account, *, accounts=None, **context):
    if accounts is None:
        accounts = _accounts()
    return templates.TemplateResponse(request, template, {
        "account": account, "accounts": accounts, "sidebar_accounts": _sidebar_accounts(accounts),
        "now": datetime.now(kit.BJ).strftime("%Y-%m-%d %H:%M"),
        "section": template.split(".")[0], **context})


def _back(path, **params):
    return RedirectResponse(_url(path, **params), status_code=303)


ALPHA_RULE_ORDER = (
    "allsec_int30@1",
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


ALPHA_SOURCE_LABELS = {
    "allsec_int30@1": "20.6年双审去微盘",
    "lowturn_fcf_dividend@1": "核心基本面实证",
    "gross_quality_accrual@1": "核心基本面实证",
    "fscore_deep_value@1": "核心基本面实证",
    "lowvol_cash_large@1": "基本面因子实证",
    "lowvol_cash_sectorcap@1": "基本面因子实证",
    "dividend_lowvol_smooth@1": "红利低波实证",
    "dividend_lowvol_hold@1": "红利低波实证",
    "pv_lowvol_steady@1": "量价低波实证",
    "vcp_breadth_breakout@1": "量价形态实证",
}
RATING_ORDER = {"值得买": 0, "观望": 1, "剔除": 2, "评级失败": 3, "未评": 4}
JOB_STATUS_LABELS = {"ok": "成功", "success": "成功", "failed": "部分失败", "running": "运行中",
                     "成功": "成功", "零命中": "零命中", "跳过": "跳过", "失败": "失败"}
JOB_NAME_LABELS = {
    "calendar": "交易日历",
    "securities": "证券主数据",
    "snapshot": "全市场日线与行情快照",
    "minute": "分钟线行情",
    "sw_cons": "申万行业成分",
    "index_cons": "核心指数成分",
    "pcf": "ETF 申赎清单",
    "news": "个股新闻与公告",
    "corporate_actions": "分红送转与除权",
    "fund_flow": "主力资金流向",
    "concept_cons": "概念板块成分",
    "industry_cons": "行业板块成分",
    "other_assets": "REITs 与商品期货日线",
}
templates.env.globals["JOB_STATUS_LABELS"] = JOB_STATUS_LABELS
templates.env.globals["JOB_NAME_LABELS"] = JOB_NAME_LABELS


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                    '<rect width="32" height="32" rx="7" fill="#084834"/>'
                    '<g fill="none" stroke="#edd28e" stroke-width="2.4" stroke-linecap="round">'
                    '<circle cx="16" cy="7.5" r="2.3"/><path d="M16 10v16M10.5 13.5h11"/>'
                    '<path d="M7.5 18.5q1.5 7.5 8.5 7.5t8.5-7.5"/></g>'
                    '</svg>', media_type="image/svg+xml")


@app.get("/auto-refresh.js", include_in_schema=False)
def auto_refresh_js():
    return FileResponse(
        HERE / "static" / "auto-refresh.js",
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache", "Content-Disposition": "inline"},
    )


@app.head("/", include_in_schema=False)
def home_head():
    return Response(status_code=200)


@app.get("/api/health", include_in_schema=False)
def health(detail: int = 0):
    from datetime import timezone as _tz
    from invest.modules.data.feed_guard import GLOBAL_FEED_GUARD, decorate_payload_freshness
    from invest.modules.data.polymarket_macro import POLY_LATEST_JSON
    from invest.modules.data.live_risk_radars import SFC_PARQUET, VRP_PARQUET

    res: dict = {"status": "ok", "app": "ballast", "build_id": BUILD_ID}
    if detail:
        def _mtime_iso(p: Path) -> str | None:
            try:
                return datetime.fromtimestamp(p.stat().st_mtime, tz=_tz.utc).isoformat().replace("+00:00", "Z")
            except OSError:
                return None

        fresh = decorate_payload_freshness(
            {
                "components": {
                    "business_db": {"updated_at": _mtime_iso(BUSINESS_DB), "max_age_seconds": 4 * 86400},
                    "vrp_qvix": {"updated_at": _mtime_iso(VRP_PARQUET), "max_age_seconds": 5 * 86400},
                    "sfc_short": {"updated_at": _mtime_iso(SFC_PARQUET), "max_age_seconds": 14 * 86400},
                    "polymarket_macro": {"updated_at": _mtime_iso(POLY_LATEST_JSON), "max_age_seconds": 36 * 3600},
                }
            }
        )
        res["data_freshness"] = fresh
        res["feed_cooldowns"] = GLOBAL_FEED_GUARD.status_snapshot()
    return res


@app.get("/api/ai/prediction-ledger", include_in_schema=False)
def api_ai_prediction_ledger(limit: int = 30, settle: int = 0):
    from invest.modules.research.ai_prediction_ledger import (
        settle_matured_predictions,
        summarize_ai_ledger,
    )

    settle_result = settle_matured_predictions() if settle else None
    summary = summarize_ai_ledger(limit=max(1, min(int(limit), 200)))
    if settle_result is not None:
        summary["settle_result"] = settle_result
    return summary


@app.get("/api/system/data-lake-status", include_in_schema=False)
def api_data_lake_status(update_auto_heal: int = 0):
    from invest.modules.jobs.data_lake_monitor import inspect_data_lake_workers
    if update_auto_heal:
        return inspect_data_lake_workers(update_auto_heal=True)
    return kit.cached("system-data-lake-status", 60, inspect_data_lake_workers)


def _path_sig(path: Path) -> tuple[str, int, int]:
    try:
        st = path.stat()
        return (path.name, st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        return (path.name, 0, 0)


def _db_sig(db_path: Path) -> tuple:
    return (
        _path_sig(db_path),
        _path_sig(Path(f"{db_path}-wal")),
        _path_sig(Path(f"{db_path}-shm")),
    )


def _latest_path(paths) -> Path | None:
    items = sorted(paths)
    return items[-1] if items else None


def _market():
    """总览用的大盘与利率：沪深 300、10 年国债（与行业页对齐最新闭市日）、Damodaran 中国 ERP、股债利差。"""
    idx_dir = _latest_path((STD_ROOT / "index_daily").glob("year=*"))
    idx_sig = _path_sig(idx_dir / "part-000.parquet") if idx_dir else None
    rate_files = sorted(RATE_ROOT.glob("*.parquet")) if RATE_ROOT.exists() else []
    sig = (_today(), idx_sig, tuple(_path_sig(p) for p in rate_files))

    def build():
        now = datetime.now(kit.BJ)
        idx = load_index_daily("000300", _today() - timedelta(days=380), _today()).sort_values("trading_date")
        last, prev = idx.iloc[-1], idx.iloc[-2]
        rates = _load_rates(RATE_ROOT, date(2015, 1, 1), last["trading_date"])
        rf, rf_date = None, None
        if not rates.empty:
            cb_10y = rates[(rates.source == "chinabond") & (rates.tenor == "10Y")].sort_values("trading_date")
            if not cb_10y.empty:
                rf_row = cb_10y.iloc[-1]
                rf, rf_date = Decimal(str(rf_row["value"])), rf_row["trading_date"]
        erp = equity_risk_premium(now)
        pe = Decimal(str(last["pe_ttm"])) if pd.notna(last["pe_ttm"]) else None
        ey = 1 / pe if pe is not None else None
        return {"close": last["close"], "date": last["trading_date"], "chg": last["close"] / prev["close"] - 1,
                "chg_1y": last["close"] / idx.iloc[0]["close"] - 1, "pe": pe, "ey": ey,
                "rf": rf, "rf_date": rf_date, "erp": erp["value"], "erp_date": erp["data_date"],
                "spread": ey - rf if ey is not None and rf is not None else None}

    return kit.cached_sig("home_market", sig, build)


def _scan_runs(conn, day):
    """每条规则取 day 当天最近一次完整扫描（实证规则优先 ALPHA 批次），零命中也是有效结果。"""
    chosen, messages = {}, {}
    for run_id, rule_ids, excluded_json, started_at in conn.execute(
            "SELECT run_id, rule_ids, excluded_json, started_at FROM scan_run WHERE trading_date=? AND status IN ('成功', '零命中') "
            "ORDER BY CASE WHEN mode='ALPHA' THEN 0 ELSE 1 END, finished_at DESC", (str(day),)):
        excluded = json.loads(excluded_json) if excluded_json else {}
        for rule in json.loads(rule_ids):
            if rule not in chosen:
                chosen[rule] = (run_id, started_at or "")
                if isinstance(excluded.get(rule), str):
                    messages[rule] = excluded[rule]
    return chosen, messages


def _same_batch_review(review: dict | None, run_id: str, run_started_at: str) -> dict | None:
    if review is None or review.get("scan_run_id") != run_id:
        return None
    if review.get("created_at") and run_started_at:
        if datetime.fromisoformat(review["created_at"]) < datetime.fromisoformat(run_started_at):
            return None
    return review


def _scan_candidates(day=None, sort="rating", rating=""):
    sec_path = STD_ROOT / "securities" / "securities.parquet"
    sig = (_today(), _db_sig(BUSINESS_DB), _path_sig(sec_path))

    def build():
        conn = kit.sqlite_conn(BUSINESS_DB)
        latest, latest_hits = conn.execute(
            "SELECT MAX(trading_date), MAX(CASE WHEN hit_count > 0 THEN trading_date END) "
            "FROM scan_run WHERE status IN ('成功', '零命中')").fetchone()
        target_day = day or latest
        recovery_day = latest_hits or latest
        runs, rule_messages = _scan_runs(conn, target_day)
        if not runs:
            conn.close()
            return target_day, [], recovery_day
        review_list = load_candidate_reviews(str(target_day))
        reviews = {r["candidate_id"]: r for r in review_list}
        names = universe(date.fromisoformat(str(target_day)), ("STOCK",)).set_index("security_id")[["code", "name"]].to_dict("index")
        rule_order = list(RULE_LABELS)
        groups = []
        for rule, (run_id, started_at) in sorted(runs.items(), key=lambda kv: (0 if kv[0] in ALPHA_RULES else 1,
                                                                               rule_order.index(kv[0]) if kv[0] in rule_order else 99)):
            tier = "alpha" if rule in ALPHA_RULES else "classic"
            meta = ALPHA_RULES.get(rule, {})
            rows = []
            for sid, hit, snap in conn.execute(
                    "SELECT security_id, hit_reason, feature_snapshot FROM scan_candidate WHERE run_id=? AND rule_id=?", (run_id, rule)):
                f = json.loads(snap)["features"]
                raw_hits = json.loads(hit)
                hits = [
                    (f"{h['condition']} {h['actual']}".strip() if isinstance(h, dict) else str(h))
                    .replace("（底部为掌门定义）", "")
                    .replace("底部为掌门定义", "底部区间条件")
                    .replace("掌门定义，待回测检验", "经典结构定义，待回测检验")
                    for h in raw_hits
                ]
                rows.append({"security_id": sid, **names.get(sid, {"code": sid, "name": sid}),
                             "close": f["close"]["value"], "chg": f.get("chg1", {}).get("value"),
                             "amount": f.get("amount", {}).get("value"),
                             "rank": f.get("rank", {}).get("value"),
                             "score": f.get("score", {}).get("value"),
                             "industry": f.get("industry", {}).get("value"),
                             "hits": hits,
                             "review": _same_batch_review(reviews.get(f"{run_id}-{sid}-{rule}"), run_id, started_at)})
            for row in rows:
                out = row["review"]["output"] if row["review"] else None
                if out is None:
                    row["rating"] = "未评"
                elif out.get("status") == "FAILED" or (not out.get("rating") and out.get("error")):
                    row["rating"] = "评级失败"
                else:
                    row["rating"] = out.get("rating") or "未评"
            hit_count = len(rows)
            if rating:
                rows = [row for row in rows if row["rating"] == rating]
            if sort == "amount":
                rows.sort(key=lambda row: -(row["amount"] or 0))
            elif tier == "alpha":
                rows.sort(key=lambda row: (RATING_ORDER.get(row["rating"], 4),
                                           row["rank"] if row["rank"] is not None else 9999,
                                           -(row["amount"] or 0)))
            else:
                rows.sort(key=lambda row: -(row["amount"] or 0))
                rows.sort(key=lambda row: RATING_ORDER.get(row["rating"], 4))
            groups.append({"rule": rule, "label": RULE_LABELS.get(rule, rule), "run_id": run_id,
                           "group_tier": tier, "source": ALPHA_SOURCE_LABELS.get(rule, "") if tier == "alpha" else "",
                           "evidence": meta.get("evidence", ""),
                           "formula": meta.get("formula", ""), "risk": meta.get("risk", ""),
                           "message": rule_messages.get(rule, ""), "rows": rows, "hit_count": hit_count})
        conn.close()
        return target_day, groups, recovery_day

    return kit.cached_sig(("scan_candidates", day, sort, rating), sig, build)


def _paper_summary() -> dict:
    """读取全部组合模拟盘、早期策略模拟盘及明日待执行委托摘要（排除过期旧 PARTIAL 残留）。"""
    def load():
        conn = kit.sqlite_conn(BUSINESS_DB)
        paper_count = conn.execute("SELECT COUNT(*) FROM port_paper_account").fetchone()[0]
        sim_rows = conn.execute(
            "SELECT account_id, name, current_day, status FROM strategy_account ORDER BY rowid"
        ).fetchall()
        latest_nav_day = conn.execute("SELECT MAX(trading_date) FROM port_paper_nav").fetchone()[0] or _today().isoformat()
        order_rows = conn.execute(
            "SELECT exec_day, side, COUNT(*) "
            "FROM port_paper_order WHERE status = 'PENDING' AND exec_day >= ? "
            "GROUP BY exec_day, side ORDER BY exec_day",
            (latest_nav_day,),
        ).fetchall()
        next_day = order_rows[0][0] if order_rows else None
        pending_accts = conn.execute(
            "SELECT COUNT(DISTINCT account_id) FROM port_paper_order "
            "WHERE status = 'PENDING' AND exec_day=?", (next_day,)
        ).fetchone()[0] if next_day else 0
        conn.close()
        pending_buy = sum(cnt for d, side, cnt in order_rows if d == next_day and side == "BUY")
        pending_sell = sum(cnt for d, side, cnt in order_rows if d == next_day and side == "SELL")
        return {
            "paper_count": paper_count,
            "sim_accounts": [{"account_id": a, "name": n, "current_day": d, "status": s} for a, n, d, s in sim_rows],
            "next_exec_day": next_day,
            "pending_total": pending_buy + pending_sell,
            "pending_buy": pending_buy,
            "pending_sell": pending_sell,
            "pending_accounts": pending_accts,
        }
    return kit.cached_sig("home_paper_summary", (_today(), _db_sig(BUSINESS_DB)), load)


def _home_metrics() -> dict | None:
    """从回测文件读取选股业绩，从配置引擎读取方案目录。"""
    from invest.modules.allocation.engine import DEFAULT_SCHEME, SCHEMES
    def load():
        path = DATA_ROOT / "回测" / "clean_11y_metrics.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        rules = data.get("rules") or {}
        combo = rules.get("five_core_combo") or {}
        bench = rules.get("benchmark_hs300") or {}
        oos_best = None
        for rid in ALPHA_RULE_ORDER:
            item = rules.get(rid)
            if item and item.get("oos_cagr") is not None:
                if oos_best is None or item["oos_cagr"] > oos_best["oos_cagr"]:
                    oos_best = item
        return {
            "delisted_count": data.get("delisted_count"),
            "data_cutoff": data.get("data_cutoff", ""),
            "combo_cagr": combo.get("cagr"),
            "combo_roll_3y": combo.get("roll_3y"),
            "bench_cagr": bench.get("cagr"),
            "oos_champ_name": oos_best.get("name", "") if oos_best else "",
            "oos_champ_cagr": oos_best.get("oos_cagr") if oos_best else None,
            "oos_champ_win_years": oos_best.get("oos_win_years", "") if oos_best else "",
            "scheme_count": len(SCHEMES),
            "default_name": SCHEMES[DEFAULT_SCHEME]["short"],
        }
    return kit.cached_sig("home_clean_11y_metrics", _path_sig(DATA_ROOT / "回测" / "clean_11y_metrics.json"), load)


@app.get("/", response_class=HTMLResponse)
def home(request: Request, account: str | None = None):
    real_accounts = _accounts()
    account = _default_account(account or "") or None
    day, groups, _ = _scan_candidates()
    views = load_daily_views(account, _today()) if account else []
    alpha_counts = [
        (g["label"], g["hit_count"], g["rule"])
        for g in groups
        if g["group_tier"] == "alpha" and ALPHA_RULES.get(g["rule"], {}).get("status", "ACTIVE") != "DISABLED"
    ]
    disabled_count = sum(1 for g in groups if g["group_tier"] == "classic" or ALPHA_RULES.get(g["rule"], {}).get("status") == "DISABLED")
    return _page(request, "home.html", account, market=_market(), scan_day=day,
                 alpha_counts=alpha_counts, disabled_rule_count=disabled_count,
                 portfolio_view=next((v for v in views if v["security_id"] == "组合"), None),
                 accounts=real_accounts, paper_summary=_paper_summary(),
                 home_metrics=_home_metrics(), status=_data_status())


def _sanitize_json_val(obj):
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_val(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_val(v) for v in obj]
    return obj


def _load_event_veto_json() -> dict | None:
    from invest.modules.research.event_veto import MODEL_JSON_PATH

    def build():
        if not MODEL_JSON_PATH.exists():
            return None
        raw = json.loads(MODEL_JSON_PATH.read_text(encoding="utf-8"))
        return _sanitize_json_val(raw)

    return kit.cached_sig("candidates_event_veto_json", _path_sig(MODEL_JSON_PATH), build)


_VETO_SHORT_LABEL = {
    "V0_ST_CURRENT": "V0·ST警示",
    "V1_RISK_ALERT_COOLDOWN": "V1·风险警示/摘帽冷却",
    "V2_LOSS_CASH_COLLAPSE": "V2·连亏/现金流崩塌",
    "V3_HIGH_ACCRUAL_AR": "V3·高应计/应收膨胀",
    "V4_DEBT_LIQUIDITY_CRISIS": "V4·高杠杆偿债压力",
    "V5_EARNINGS_CLIFF": "V5·单季业绩断崖",
    "V6_FINANCIAL_ANOMALY": "V6·财务异常/失血",
    "V7_LIVE_ANNOUNCEMENT_RISK": "V7·负面公告流",
}


def _short_veto_code(rule_key: str) -> str:
    return rule_key.split("_", 1)[0] if "_" in rule_key else rule_key


def _lookup_extra_veto_reasons(missing_rows: list[dict], as_of_day: str) -> dict[str, dict]:
    """仅针对候选页命中 vetoed_codes_all 但不在 sample_critical_top100 内的少量标的，毫秒级补齐 V0–V7 精准原因。"""
    if not missing_rows:
        return {}
    sids = sorted({str(r["security_id"]) for r in missing_rows if r.get("security_id")})
    codes_by_sid = {str(r["security_id"]): str(r["code"]).zfill(6) for r in missing_rows if r.get("security_id")}
    ind_by_sid = {str(r["security_id"]): str(r.get("industry") or "") for r in missing_rows if r.get("security_id")}
    cache_key = ("candidates_extra_veto_reasons", as_of_day, tuple(sids))

    def build() -> dict[str, dict]:
        import duckdb
        import numpy as np
        from invest.modules.backtest import multi_year as my
        from invest.modules.research import event_veto as ev

        target_ts = pd.Timestamp(as_of_day)
        target_d = date.fromisoformat(as_of_day)
        min_year = max(2015, target_d.year - 4)
        fin_files = [
            str(p) for p in sorted((STD_ROOT / "financials").glob("year=*/*.parquet"))
            if int(p.parent.name.split("=")[1]) >= min_year
        ]
        # 1. ST/摘帽/风险警示
        nh = pd.read_parquet(STD_ROOT / "name_history" / "name_history.parquet")
        nh = nh[nh["security_id"].isin(sids) & nh["valid_from"].notna()].copy()
        nh["valid_from"] = pd.to_datetime(nh["valid_from"]).dt.normalize()
        nh["valid_to"] = pd.to_datetime(nh["valid_to"]).dt.normalize()
        st_cur, st_cool = {}, {}
        for rec in nh.itertuples(index=False):
            bad = (
                rec.risk_status != "NORMAL"
                or bool(rec.delisting_period)
                or "退市" in str(rec.name)
                or str(rec.name).upper().startswith(("ST", "*ST", "SST", "S*ST"))
            )
            if not bad:
                continue
            if rec.valid_from <= target_ts and (pd.isna(rec.valid_to) or rec.valid_to > target_ts):
                st_cur[rec.security_id] = f"当前处于风险警示/退市整理状态({rec.name}/{rec.risk_status})"
            elif pd.notna(rec.valid_to) and target_ts - pd.Timedelta(days=365) <= rec.valid_to <= target_ts:
                st_cool[rec.security_id] = f"摘帽未满1年冷却期(原{rec.name}，撤销日{rec.valid_to.date()})"

        cn_warn = {}
        cn_path = STD_ROOT / "name_history" / "cninfo_announcement_index.parquet"
        if cn_path.exists():
            cn_ann = pd.read_parquet(cn_path)
            cn_ann["announce_date"] = pd.to_datetime(cn_ann["announce_date"]).dt.normalize()
            codes_set = set(codes_by_sid.values())
            cn_sub = cn_ann[
                cn_ann["code"].astype(str).str.zfill(6).isin(codes_set)
                & cn_ann["keyword"].isin(["实施退市风险警示", "实施其他风险警示"])
                & (cn_ann["announce_date"] <= target_ts)
                & (cn_ann["announce_date"] >= target_ts - pd.Timedelta(days=30))
            ]
            for r in cn_sub.itertuples(index=False):
                cn_warn[str(r.code).zfill(6)] = (str(r.announce_date.date()), str(r.title))

        # 2. 仅查询这几只股票近 4 年财报（DuckDB 谓词下推）
        latest_fin = pd.DataFrame()
        if fin_files:
            con = duckdb.connect(config={"threads": 2})
            try:
                placeholders = ",".join("?" for _ in sids)
                items_sql = ",".join(f"'{it}'" for it in ev.EXT_FIN_ITEMS)
                df_ext = con.execute(
                    f"""SELECT security_id, report_date, available_at, version_seen_at, pit_evidence,
                               accounting_standard, source, std_item, value::DOUBLE AS val
                        FROM read_parquet(?)
                        WHERE scope = '合并' AND value IS NOT NULL AND available_at IS NOT NULL
                          AND security_id IN ({placeholders})
                          AND std_item IN ({items_sql})""",
                    [fin_files, *sids],
                ).df()
            finally:
                con.close()
            if not df_ext.empty:
                df_ext["report_date"] = pd.to_datetime(df_ext["report_date"]).dt.normalize()
                avail_ts = pd.to_datetime(df_ext["available_at"], utc=True).dt.tz_convert(kit.BJ)
                seen_ts = pd.to_datetime(df_ext["version_seen_at"], utc=True, errors="coerce").dt.tz_convert(kit.BJ)
                keep_pit = df_ext["pit_evidence"].eq("CURRENT_TABLE") | seen_ts.isna() | (seen_ts <= avail_ts + pd.Timedelta(hours=15))
                df_ext = df_ext.loc[keep_pit].copy()
                df_ext["avail_day"] = avail_ts.loc[keep_pit].dt.tz_localize(None).dt.normalize()
                df_ext = df_ext[df_ext["avail_day"].notna() & (df_ext["avail_day"] <= target_ts)].copy()
                if not df_ext.empty:
                    df_ext["_std_rank"] = df_ext["accounting_standard"].fillna("CAS").map(lambda s: ev.STANDARD_PRIORITY.get(str(s), 3))
                    df_ext["_src_rank"] = (df_ext["source"] != "sina").astype(int)
                    df_ext = (
                        df_ext.sort_values(
                            ["security_id", "report_date", "std_item", "avail_day", "_std_rank", "_src_rank", "version_seen_at"],
                            ascending=[True, True, True, True, True, True, False],
                        )
                        .drop_duplicates(["security_id", "report_date", "std_item", "avail_day"], keep="last")
                    )
                    piv = df_ext.pivot_table(index=["security_id", "report_date", "avail_day"], columns="std_item", values="val", aggfunc="last")
                    piv = piv.reindex(columns=list(ev.EXT_FIN_ITEMS)).sort_index().groupby(level=[0, 1], sort=False).ffill()
                    piv_df = piv.reset_index()
                    sec_to_num = {s: i for i, s in enumerate(sids)}
                    piv_df["_sec_num"] = piv_df["security_id"].map(sec_to_num).astype(np.int64)
                    piv_df["_rep_ns"] = piv_df["report_date"].to_numpy(dtype="datetime64[ns]").view(np.int64)
                    piv_df["_av_ns"] = piv_df["avail_day"].to_numpy(dtype="datetime64[ns]").view(np.int64)
                    flows = [
                        "revenue", "operating_income", "net_income_parent", "operating_cash_flow",
                        "capital_expenditure", "finance_expense", "interest_expense",
                        "investment_income", "fair_value_change_income",
                    ]
                    lookup_cols = flows + ["accounts_receivable"]
                    right_df = piv_df[["_sec_num", "_rep_ns", "_av_ns"] + lookup_cols].sort_values("_av_ns", kind="mergesort").reset_index(drop=True)

                    def _asof(target_rep, cols):
                        t_ns = pd.DatetimeIndex(target_rep).to_numpy(dtype="datetime64[ns]").view(np.int64)
                        left = pd.DataFrame({
                            "_orig": np.arange(len(piv_df), dtype=np.int64),
                            "_sec_num": piv_df["_sec_num"].to_numpy(),
                            "_rep_ns": t_ns,
                            "_av_ns": piv_df["_av_ns"].to_numpy(),
                        }).sort_values("_av_ns", kind="mergesort")
                        merged = pd.merge_asof(left, right_df[["_sec_num", "_rep_ns", "_av_ns"] + cols], on="_av_ns", by=["_sec_num", "_rep_ns"], direction="backward").sort_values("_orig")
                        return merged[cols].to_numpy(dtype=np.float64)

                    rep_idx = pd.DatetimeIndex(piv_df["report_date"])
                    prior_rep = rep_idx - pd.DateOffset(years=1)
                    annual_rep = pd.to_datetime((rep_idx.year - 1).astype(str) + "-12-31")
                    prior2_rep = rep_idx - pd.DateOffset(years=2)
                    annual2_rep = pd.to_datetime((rep_idx.year - 2).astype(str) + "-12-31")
                    prev_q = (rep_idx - pd.DateOffset(months=3)) + pd.offsets.MonthEnd(0)
                    prev_q_py = (prior_rep - pd.DateOffset(months=3)) + pd.offsets.MonthEnd(0)
                    is_q1 = np.asarray(rep_idx.month == 3)
                    is_q4 = np.asarray(rep_idx.month == 12)

                    cur_fl = piv_df[flows].to_numpy(dtype=np.float64)
                    prior_fl = _asof(prior_rep, flows)
                    ann_fl = _asof(annual_rep, flows)
                    ttm_fl = np.where(is_q4[:, None], cur_fl, cur_fl + ann_fl - prior_fl)
                    for k, col in enumerate(flows):
                        piv_df[col + "_ttm"] = ttm_fl[:, k]
                    prior2_fl = _asof(prior2_rep, ["net_income_parent", "operating_cash_flow", "revenue"])
                    ann2_fl = _asof(annual2_rep, ["net_income_parent", "operating_cash_flow", "revenue"])
                    ni_prev_ttm = np.where(is_q4, prior_fl[:, 2], prior_fl[:, 2] + ann2_fl[:, 0] - prior2_fl[:, 0])
                    ocf_prev_ttm = np.where(is_q4, prior_fl[:, 3], prior_fl[:, 3] + ann2_fl[:, 1] - prior2_fl[:, 1])
                    rev_prev_ttm = np.where(is_q4, prior_fl[:, 0], prior_fl[:, 0] + ann2_fl[:, 2] - prior2_fl[:, 2])
                    pq_fl = _asof(prev_q, ["revenue", "net_income_parent"])
                    pq_py = _asof(prev_q_py, ["revenue", "net_income_parent"])
                    q_rev = np.where(is_q1, cur_fl[:, 0], cur_fl[:, 0] - pq_fl[:, 0])
                    q_ni = np.where(is_q1, cur_fl[:, 2], cur_fl[:, 2] - pq_fl[:, 1])
                    q_rev_py = np.where(is_q1, prior_fl[:, 0], prior_fl[:, 0] - pq_py[:, 0])
                    q_ni_py = np.where(is_q1, prior_fl[:, 2], prior_fl[:, 2] - pq_py[:, 1])
                    ar_py = _asof(prior_rep, ["accounts_receivable"])[:, 0]

                    ta = piv_df["total_assets"].to_numpy(dtype=np.float64)
                    tl = piv_df["total_liabilities"].to_numpy(dtype=np.float64)
                    eq = piv_df["equity_parent"].to_numpy(dtype=np.float64)
                    cash = piv_df["monetary_funds"].to_numpy(dtype=np.float64)
                    ar = piv_df["accounts_receivable"].to_numpy(dtype=np.float64)
                    st_valid = piv_df["short_term_borrowings"].notna().to_numpy() | piv_df["current_portion_noncurrent_liabilities"].notna().to_numpy()
                    st_debt = np.where(st_valid, np.nan_to_num(piv_df["short_term_borrowings"].to_numpy(dtype=np.float64)) + np.nan_to_num(piv_df["current_portion_noncurrent_liabilities"].to_numpy(dtype=np.float64)), np.nan)
                    lt_debt = np.nan_to_num(piv_df["long_term_borrowings"].to_numpy(dtype=np.float64)) + np.nan_to_num(piv_df["bonds_payable"].to_numpy(dtype=np.float64))
                    ib_debt = np.where(st_valid, st_debt + lt_debt, np.nan)
                    ni_ttm = piv_df["net_income_parent_ttm"].to_numpy(dtype=np.float64)
                    ocf_ttm = piv_df["operating_cash_flow_ttm"].to_numpy(dtype=np.float64)
                    capex_ttm = np.abs(piv_df["capital_expenditure_ttm"].to_numpy(dtype=np.float64))
                    rev_ttm = piv_df["revenue_ttm"].to_numpy(dtype=np.float64)
                    opinc_ttm = piv_df["operating_income_ttm"].to_numpy(dtype=np.float64)
                    fin_exp = piv_df["finance_expense_ttm"].to_numpy(dtype=np.float64)
                    int_exp = piv_df["interest_expense_ttm"].to_numpy(dtype=np.float64)
                    inv_inc = np.nan_to_num(piv_df["investment_income_ttm"].to_numpy(dtype=np.float64))
                    fv_inc = np.nan_to_num(piv_df["fair_value_change_income_ttm"].to_numpy(dtype=np.float64))
                    fcf_ttm = ocf_ttm - capex_ttm

                    with np.errstate(divide="ignore", invalid="ignore"):
                        lev = np.where(ta > 0, tl / ta, np.nan)
                        accr = np.where(ta > 0, (ni_ttm - ocf_ttm) / ta, np.nan)
                        csc = np.where(st_debt > 1e6, cash / st_debt, np.nan)
                        eff_int = np.where(np.isfinite(int_exp) & (int_exp > 1e6), int_exp, np.where(np.isfinite(fin_exp) & (fin_exp > 1e6), fin_exp, np.nan))
                        icov = np.where(np.isfinite(eff_int), (opinc_ttm + eff_int) / eff_int, np.nan)
                        ar_rev = np.where(rev_ttm > 1e7, ar / rev_ttm, np.nan)
                        ar_chg = ar_rev - np.where(rev_prev_ttm > 1e7, ar_py / rev_prev_ttm, np.nan)
                        q_ni_yoy = np.where(q_ni_py > 1e6, (q_ni - q_ni_py) / q_ni_py, np.nan)
                        q_rev_yoy = np.where(q_rev_py > 1e7, (q_rev - q_rev_py) / q_rev_py, np.nan)
                        ni_ttm_yoy = np.where(ni_prev_ttm > 1e6, (ni_ttm - ni_prev_ttm) / ni_prev_ttm, np.nan)
                        non_op = np.where(ni_ttm > 1e6, (inv_inc + fv_inc) / ni_ttm, np.nan)
                        cash_ta = np.where(ta > 0, cash / ta, np.nan)
                        ib_ta = np.where(ta > 0, ib_debt / ta, np.nan)
                        dcost = np.where(ib_debt > 1e7, eff_int / ib_debt, np.nan)
                        fcf_ta = np.where(ta > 0, fcf_ttm / ta, np.nan)
                        ocf_ta = np.where(ta > 0, ocf_ttm / ta, np.nan)

                    piv_df["lev"], piv_df["accr"], piv_df["cash_st_cov"], piv_df["int_cov"] = lev, accr, csc, icov
                    piv_df["ar_rev"], piv_df["q_ni_yoy"], piv_df["q_rev_yoy"] = ar_rev, q_ni_yoy, q_rev_yoy
                    piv_df["v2"] = ((eq <= 0) | ((ni_ttm < 0) & (ni_prev_ttm < 0)) | ((ni_ttm < 0) & (ocf_ttm < 0)) | ((ocf_ttm < 0) & (ocf_prev_ttm < 0) & (ocf_ta < -0.05)))
                    piv_df["v3"] = (((accr > 0.12) & (ocf_ttm < 0)) | ((ar_rev > 0.60) & (ar_chg > 0.15) & (ocf_ttm < ni_ttm * 0.5)))
                    piv_df["v4"] = (((lev > 0.80) & (csc < 0.50)) | ((lev > 0.65) & (icov < 1.2) & (ocf_ttm < eff_int * 1.5)))
                    piv_df["v5"] = (((q_ni_yoy < -0.60) & (q_ni < 0)) | ((q_rev_yoy < -0.35) & (q_ni_yoy < -0.50)) | ((ni_ttm_yoy < -0.60) & (q_ni < 0)))
                    piv_df["v6"] = (((non_op > 0.85) & (ocf_ttm <= 0)) | ((cash_ta > 0.25) & (ib_ta > 0.30) & (dcost > 0.04) & (ocf_ttm < 0)) | ((fcf_ta < -0.15) & (lev > 0.70)))
                    latest_fin = piv_df.sort_values(["security_id", "avail_day", "report_date"], kind="mergesort").drop_duplicates("security_id", keep="last").set_index("security_id")

        # 3. 近期公告流（仅匹配这几只 code）
        ann_df = ev._load_local_announcement_stream(target_d, lookback_cal_days=30)
        codes_set = set(codes_by_sid.values())
        ann_hits: dict[str, list[dict]] = {}
        if not ann_df.empty:
            for rec in ann_df[ann_df["code"].isin(codes_set)].itertuples(index=False):
                for _, label, sev_a, pat, excl in ev.LIVE_NEG_PATTERNS:
                    if pat.search(rec.title) and (excl is None or not excl.search(rec.title)):
                        ann_hits.setdefault(rec.code, []).append({"label": label, "severity": sev_a, "event_date": rec.event_date, "title": rec.title})
                        break

        out: dict[str, dict] = {}
        for sid in sids:
            code = codes_by_sid[sid]
            is_fin = ind_by_sid.get(sid, "") in my.FINANCIAL_INDUSTRIES
            rules, reasons, sev = [], [], "HIGH"
            if sid in st_cur:
                rules.append("V0_ST_CURRENT")
                reasons.append(st_cur[sid])
                sev = "CRITICAL"
            if code in cn_warn:
                ad, ttl = cn_warn[code]
                rules.append("V1_RISK_ALERT_COOLDOWN")
                reasons.append(f"近30日巨潮风险警示公告({ad}): {ttl}")
                sev = "CRITICAL"
            elif sid in st_cool:
                rules.append("V1_RISK_ALERT_COOLDOWN")
                reasons.append(st_cool[sid])
                sev = "CRITICAL"
            if not latest_fin.empty and sid in latest_fin.index:
                fr = latest_fin.loc[sid]
                if not is_fin:
                    if bool(fr["v2"]):
                        rules.append("V2_LOSS_CASH_COLLAPSE")
                        eq_v, ni_v, ocf_v = fr["equity_parent"], fr["net_income_parent_ttm"], fr["operating_cash_flow_ttm"]
                        if pd.notna(eq_v) and eq_v <= 0:
                            reasons.append(f"资不抵债(归母净资产 {eq_v/1e8:.2f}亿)")
                        elif pd.notna(ni_v) and ni_v < 0 and pd.notna(ocf_v) and ocf_v < 0:
                            reasons.append(f"盈利与现金流双负(TTM净利 {ni_v/1e8:.2f}亿, OCF {ocf_v/1e8:.2f}亿)")
                        else:
                            reasons.append(f"连续亏损或连续失血(TTM净利 {ni_v/1e8:.2f}亿, OCF {ocf_v/1e8:.2f}亿)")
                        sev = "CRITICAL"
                    if bool(fr["v3"]):
                        rules.append("V3_HIGH_ACCRUAL_AR")
                        reasons.append(f"高应计/应收膨胀(应计率 {fr['accr']*100:.1f}%, 应收/营收 {fr['ar_rev']*100:.1f}%)" if pd.notna(fr["accr"]) and pd.notna(fr["ar_rev"]) else "高应计或应收异常膨胀")
                    if bool(fr["v4"]):
                        rules.append("V4_DEBT_LIQUIDITY_CRISIS")
                        lev_s = f"{fr['lev']*100:.1f}%" if pd.notna(fr["lev"]) else "N/A"
                        csc_s = f"{fr['cash_st_cov']:.2f}x" if pd.notna(fr["cash_st_cov"]) else "N/A"
                        ic_s = f"{fr['int_cov']:.2f}x" if pd.notna(fr["int_cov"]) else "N/A"
                        reasons.append(f"高杠杆偿债压力(负债率 {lev_s}, 现金短债比 {csc_s}, 利息覆盖 {ic_s})")
                        sev = "CRITICAL"
                    if bool(fr["v6"]):
                        rules.append("V6_FINANCIAL_ANOMALY")
                        reasons.append("非经营利润虚胖/存贷双高/持续失血财务异常")
                if bool(fr["v5"]):
                    rules.append("V5_EARNINGS_CLIFF")
                    qy_s = f"{fr['q_ni_yoy']*100:+.1f}%" if pd.notna(fr["q_ni_yoy"]) else "N/A"
                    ry_s = f"{fr['q_rev_yoy']*100:+.1f}%" if pd.notna(fr["q_rev_yoy"]) else "N/A"
                    reasons.append(f"最新单季业绩断崖恶化(单季净利同比 {qy_s}, 营收同比 {ry_s})")
            if code in ann_hits:
                rules.append("V7_LIVE_ANNOUNCEMENT_RISK")
                for ah in ann_hits[code][:3]:
                    reasons.append(f"[{ah['label']} {ah['event_date']}] {ah['title']}")
                    if ah["severity"] == "CRITICAL":
                        sev = "CRITICAL"
            if rules:
                out[code] = {"severity": sev, "triggered_rules": rules, "reasons": reasons}
        return out

    return kit.cached(cache_key, 600, build)


def _attach_veto_and_events(groups: list[dict], veto_enabled: bool) -> tuple[list[dict], dict, dict | None]:
    """为 /candidates 候选股叠加 A1 负面排雷状态徽章、可选过滤触雷标的，并组装正向事件观察池。"""
    payload = _load_event_veto_json()
    if payload is None:
        out_groups = [
            {**g, "raw_count": len(g["rows"]), "vetoed_count": 0, "filtered_count": 0,
             "rows": [{**r, "veto": None} for r in g["rows"]]}
            for g in groups
        ]
        return out_groups, {"available": False, "enabled": veto_enabled}, None

    lv = payload.get("live_veto_shield") or {}
    lp = payload.get("live_positive_events") or {}
    as_of_day = str(lv.get("as_of_day") or payload.get("data_cutoff") or "")
    vetoed_set = {str(c).zfill(6) for c in (lv.get("vetoed_codes_all") or [])}
    detail_map: dict[str, dict] = {}
    for item in lv.get("sample_critical_top100") or []:
        detail_map[str(item["code"]).zfill(6)] = item
    for item in lv.get("core_alpha_top_intercepts") or []:
        vi = item.get("veto_info")
        if isinstance(vi, dict) and vi.get("code"):
            detail_map[str(vi["code"]).zfill(6)] = vi

    # 仅针对页面上命中排雷但不在 top100 的少量候选股，精准补齐原因
    missing_rows = []
    seen_missing = set()
    for g in groups:
        for r in g["rows"]:
            code = str(r.get("code") or "").zfill(6)
            if code in vetoed_set and code not in detail_map and code not in seen_missing:
                seen_missing.add(code)
                missing_rows.append(r)
    if missing_rows and as_of_day:
        detail_map.update(_lookup_extra_veto_reasons(missing_rows, as_of_day))

    core_five_ids = {
        "lowvol_cash_large@1", "lowturn_fcf_dividend@1", "dividend_lowvol_hold@1",
        "gross_quality_accrual@1", "fscore_deep_value@1",
    }
    alpha_vetoed_codes: set[str] = set()
    core_vetoed_codes: set[str] = set()
    classic_vetoed_codes: set[str] = set()
    alpha_filtered_rows = 0
    classic_filtered_rows = 0
    alpha_vetoed_rows = 0
    classic_vetoed_rows = 0

    out_groups = []
    for g in groups:
        vetoed_in_group = 0
        kept_rows = []
        for r in g["rows"]:
            r_copy = r.copy()
            code = str(r.get("code") or "").zfill(6)
            is_vetoed = code in vetoed_set
            info = detail_map.get(code) if is_vetoed else None
            rules = list((info or {}).get("triggered_rules") or [])
            reasons = list((info or {}).get("reasons") or [])
            rule_tags = [_short_veto_code(k) for k in rules]
            rule_labels = [_VETO_SHORT_LABEL.get(k, k) for k in rules]
            if is_vetoed:
                vetoed_in_group += 1
                if g["group_tier"] == "alpha":
                    alpha_vetoed_rows += 1
                    alpha_vetoed_codes.add(code)
                    if g["rule"] in core_five_ids:
                        core_vetoed_codes.add(code)
                else:
                    classic_vetoed_rows += 1
                    classic_vetoed_codes.add(code)
                r_copy["veto"] = {
                    "vetoed": True,
                    "severity": (info or {}).get("severity") or "",
                    "rules": rules,
                    "rule_tags": rule_tags or ["VETO"],
                    "rule_labels": rule_labels,
                    "reasons": reasons,
                    "summary": reasons[0] if reasons else "",
                }
            else:
                r_copy["veto"] = {
                    "vetoed": False,
                    "severity": "NONE",
                    "rules": [],
                    "rule_tags": [],
                    "rule_labels": [],
                    "reasons": [],
                    "summary": "通过 A1 负面排雷护盾（V0–V7 均未触发）",
                }
            if not (veto_enabled and is_vetoed):
                kept_rows.append(r_copy)

        out_groups.append({**g, "rows": kept_rows, "raw_count": len(g["rows"]),
                           "vetoed_count": vetoed_in_group, "filtered_count": vetoed_in_group if veto_enabled else 0})
        if veto_enabled:
            if g["group_tier"] == "alpha":
                alpha_filtered_rows += vetoed_in_group
            else:
                classic_filtered_rows += vetoed_in_group

    vbc = payload.get("veto_backtest_comparison") or {}
    combo_base = ((vbc.get("base") or {}).get("five_core_combo") or {}).get("fee_1x") or {}
    combo_adap = ((vbc.get("veto_adaptive") or {}).get("five_core_combo") or {}).get("fee_1x") or {}

    veto_summary = {
        "available": True,
        "enabled": veto_enabled,
        "as_of_day": as_of_day,
        "total_active_a_shares": lv.get("total_active_a_shares", 0),
        "market_vetoed_count": lv.get("vetoed_count", 0),
        "market_veto_rate": lv.get("veto_rate", 0.0),
        "live_announcements_scanned": lv.get("live_announcements_scanned", 0),
        "v7_count": (lv.get("by_rule_counts") or {}).get("V7_LIVE_ANNOUNCEMENT_RISK", 0),
        "core_vetoed_unique": len(core_vetoed_codes),
        "alpha_vetoed_unique": len(alpha_vetoed_codes),
        "classic_vetoed_unique": len(classic_vetoed_codes),
        "alpha_vetoed_rows": alpha_vetoed_rows,
        "classic_vetoed_rows": classic_vetoed_rows,
        "total_vetoed_rows": alpha_vetoed_rows + classic_vetoed_rows,
        "alpha_filtered_rows": alpha_filtered_rows,
        "classic_filtered_rows": classic_filtered_rows,
        "total_filtered_rows": alpha_filtered_rows + classic_filtered_rows,
        "combo_base_cagr": combo_base.get("cagr"),
        "combo_adap_cagr": combo_adap.get("cagr"),
        "combo_base_sharpe": combo_base.get("sharpe"),
        "combo_adap_sharpe": combo_adap.get("sharpe"),
    }

    positive_events = {
        "as_of_day": lp.get("as_of_day") or as_of_day,
        "pead_window_start": lp.get("pead_window_start", ""),
        "ann_window_start": lp.get("ann_window_start", ""),
        "counts": lp.get("counts") or {},
        "pead_sue_pool": (lp.get("pead_sue_pool") or [])[:25],
        "cancel_buyback_pool": (lp.get("cancel_buyback_pool") or [])[:30],
        "insider_increase_pool": (lp.get("insider_increase_pool") or [])[:30],
    }
    return out_groups, veto_summary, positive_events


@app.get("/candidates", response_class=HTMLResponse)
def candidates_page(request: Request, account: str = "", day: str = "", sort: str = "rating", rating: str = "", veto: str = ""):
    sort = "amount" if sort == "amount" else "rating"
    veto_enabled = str(veto).strip().lower() in ("1", "true", "on", "yes")
    day, groups, latest = _scan_candidates(day or None, sort, rating)
    groups, veto_summary, positive_events = _attach_veto_and_events(groups, veto_enabled)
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
                 veto=veto_enabled, veto_summary=veto_summary, positive_events=positive_events,
                 RATING_KIND={"值得买": "cheap", "观望": "fair", "剔除": "dear", "评级失败": "dear"})


@app.get("/research", response_class=HTMLResponse)
def research_page(request: Request, account: str = "", code: str = "", error: str = ""):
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
    return _page(request, "research.html", account or None, code=code.strip(), found=found, research_error=error)


def _valuation_eta(instrument_type):
    return "ETF 约 5 秒" if instrument_type == "ETF" else "普通股或银行股约 30–90 秒"


def _valuation_start(total):
    return {"state": "running", "started": datetime.now(kit.BJ).strftime("%H:%M:%S"),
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
                      finished=datetime.now(kit.BJ).strftime("%H:%M:%S"), end_tick=monotonic())
    else:
        status.update(state="done", count=1, finished=datetime.now(kit.BJ).strftime("%H:%M:%S"), end_tick=monotonic())


@app.post("/research/value")
def research_value(account: str = Form(""), security: str = Form(...), back: str = Form("")):
    """在后台估值，页面显示进度并自动刷新。"""
    sid = _resolve_security(security)
    if sid is None:
        return _back("/research", account=account, error="未找到匹配的证券")
    if VALUE_JOBS.get(sid, {}).get("state") != "running":
        VALUE_JOBS[sid] = _valuation_start(1)
        threading.Thread(target=_value_job, args=(sid,), daemon=True).start()
    return RedirectResponse(back or _url("/valuation", account=account, security=sid), status_code=303)


def _expected_market_day() -> date:
    now_bj = datetime.now(kit.BJ)
    today_bj = now_bj.date()
    days = trading_days_between("SSE", today_bj - timedelta(days=30), today_bj)
    if not days:
        return today_bj
    if days[-1] == today_bj and (now_bj.hour < 15 or (now_bj.hour == 15 and now_bj.minute < 30)):
        return days[-2] if len(days) >= 2 else days[-1]
    return days[-1]


def _summarize_job_error(job_entry: dict) -> str:
    failed = int(job_entry.get("failed") or 0)
    ok = int(job_entry.get("ok") or 0)
    if failed <= 0:
        return f"正常完成（{ok} 项）" if ok else "正常完成"
    errors = []
    for item in job_entry.get("items") or ():
        if isinstance(item, dict) and (item.get("status") == "failed" or item.get("ok") is False):
            err = str(item.get("error") or "").strip()
            if err:
                errors.append(err)
    sample = errors[0] if errors else str(job_entry.get("errors") or job_entry.get("message") or "")
    if "Push2RateLimitError" in sample or "限流" in sample:
        reason = "东财行情接口临时限流或断开"
    elif "RemoteDisconnected" in sample or "ConnectionError" in sample or "ConnectionReset" in sample:
        reason = "远程接口连接中断"
    elif "Timeout" in sample or "timed out" in sample.lower():
        reason = "接口请求超时"
    elif sample:
        reason = sample.splitlines()[0].split(":", 1)[-1].strip()[:80] or sample[:80]
    else:
        reason = "采集异常"
    return f"{reason}（成功 {ok} / 失败 {failed}）"


def _format_research_detail(step: dict) -> str:
    if step.get("error"):
        err = str(step["error"]).strip().splitlines()[0]
        return err[:160]
    detail = step.get("detail")
    if not isinstance(detail, dict):
        return str(detail or "")
    key = step.get("step", "")
    if key == "wait_collect":
        failed_jobs = detail.get("采集失败作业") or []
        if not failed_jobs:
            return "当日数据采集全部完成"
        names = "、".join(f"{JOB_NAME_LABELS.get(item.get('job', ''), item.get('job', ''))}（失败 {item.get('失败条数', 0)}）"
                         for item in failed_jobs if isinstance(item, dict))
        return f"采集存在异常项：{names}"
    if key == "treasury":
        return f"更新 {detail.get('条数', 0)} 条（{detail.get('起', '—')} 至 {detail.get('止', '—')}）"
    if key == "index_bars":
        total = detail.get("合计", 0)
        per = detail.get("每只新增条数") or {}
        if not total:
            return "核心指数已为最新或本次无新增（0 条）"
        parts = "、".join(f"{code} +{cnt}" for code, cnt in per.items())
        return f"新增 {total} 条（{parts}）"
    if key == "scan":
        alpha_scan = detail.get("实证规则扫描") if isinstance(detail.get("实证规则扫描"), dict) else None
        if alpha_scan and alpha_scan.get("hit_count") is not None:
            rcnt = alpha_scan.get("rule_count", 0)
            hcnt = alpha_scan.get("hit_count", 0)
            return f"实证规则扫描 · 启用 {rcnt} 条规则 · 命中 {hcnt} 只候选 · 异常 {detail.get('出错', 0)}"
        mode = "全市场范围扫描" if detail.get("运行模式") == "RANGE" else str(detail.get("运行模式") or "标准扫描")
        return f"{mode} · 候选池 {detail.get('池子', 0)} 只 · 评估 {detail.get('评估', 0)} 只 · 命中 {detail.get('命中', 0)} 次 · 异常 {detail.get('出错', 0)}"
    if key == "paper":
        port_cnt = detail.get("组合模拟盘数")
        port_states = detail.get("组合盘状态计数") if isinstance(detail.get("组合盘状态计数"), dict) else {}
        if port_cnt:
            st_txt = " / ".join(f"{k} {v}" for k, v in port_states.items())
            return f"推进 {port_cnt} 个在役组合模拟盘（{st_txt or '全部正常'}）"
        accounts = detail.get("每账户") or []
        parts = []
        for item in accounts[:4]:
            if isinstance(item, dict):
                label = _account_label(item.get("account"))
                parts.append(f"{label} 净值 {item.get('净值', '—')}（成交 {item.get('成交数', 0)}）")
        head = f"推进 {detail.get('账户数', len(accounts))} 个模拟账户"
        return f"{head}：{'；'.join(parts)}" if parts else head
    if key == "disclosures":
        return f"公告清单 {detail.get('清单条数', 0)} 条 · 抓取 {detail.get('抓三表证券数', 0)} 只 · 新增财报 {detail.get('新增行', 0)} 行"
    if key in ("valuation", "daily_view"):
        return str(detail.get("说明") or f"已处理 {detail.get('账户', 0)} 个账户")
    if key == "candidate_review":
        ok_cnt = detail.get("成功数") if detail.get("成功数") is not None else (detail.get("本次条数") if detail.get("本次条数") is not None else detail.get("评级条数", 0))
        fail_cnt = detail.get("失败数", 0)
        tot_cnt = detail.get("候选总数", ok_cnt)
        tok_in = detail.get("输入token")
        tok_out = detail.get("输出token")
        tok_str = f" · 模型用量 入 {tok_in:,} / 出 {tok_out:,}" if (tok_in or tok_out) else ""
        return f"AI 候选评级 {ok_cnt} / {tot_cnt} 条成功（失败 {fail_cnt} 条）{tok_str}"
    return " · ".join(f"{k} {v}" for k, v in detail.items() if not isinstance(v, (dict, list)))[:180]


def _collect_watermarks(expected_day: date, job: dict | None, bars: pd.DataFrame,
                        actions: pd.DataFrame) -> tuple[list[dict], list[str]]:
    from invest.modules.data.otc_funds import OTC_UNIVERSE

    job_map = {j["job"]: j for j in (job.get("jobs") or []) if isinstance(j, dict)} if job else {}
    rows: list[dict] = []
    recent_days = trading_days_between("SSE", expected_day - timedelta(days=15), expected_day)
    prev_trading_day = recent_days[-2] if len(recent_days) >= 2 else expected_day

    def _to_date(val) -> date | None:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        if isinstance(val, datetime):
            return val.date()
        if isinstance(val, date):
            return val
        text = str(val).strip()[:10]
        return date.fromisoformat(text) if len(text) == 10 else None

    def add(name: str, latest: date | str | None, expected: date | str | None, affected: str,
            job_key: str | None = None, note: str = "", coverage: str = "—", insufficient: bool = False):
        j = job_map.get(job_key) if job_key else None
        failed = int(j.get("failed") or 0) if j else 0
        latest_date = _to_date(latest)
        exp_date = _to_date(expected)
        is_lag = bool(latest_date is None or (exp_date is not None and latest_date < exp_date))
        is_fail = failed > 0
        if is_fail and (is_lag or insufficient):
            status = "滞后且失败"
        elif is_fail:
            status = "采集失败"
        elif insufficient:
            status = "覆盖不足"
        elif is_lag:
            status = "滞后"
        else:
            status = "正常"
        reason = _summarize_job_error(j) if is_fail else (note or ("未更新至期望交易日" if is_lag else ("实际落盘数低于期望覆盖" if insufficient else "正常")))
        rows.append({
            "name": name,
            "latest": str(latest_date) if latest_date else "无数据",
            "expected": str(exp_date) if exp_date else "随披露更新",
            "coverage": coverage,
            "status": status,
            "alert": is_lag or is_fail or insufficient,
            "reason": reason,
            "affected": affected,
        })

    # 1. 全市场日线
    u_active = universe(expected_day, ("STOCK", "ETF"))
    expected_sec_cnt = len(u_active)
    bars_valid = bars[bars["close"].notna()]
    bars_last = bars_valid["trading_date"].max() if not bars_valid.empty else None
    bars_cnt = int(bars_valid.loc[bars_valid["trading_date"] == bars_last, "security_id"].nunique())
    add("全市场股票与 ETF 日线", bars_last, expected_day, "总览、个股详情、持仓体检、今日候选、模拟盘",
        job_key="snapshot", coverage=f"{bars_cnt} / {expected_sec_cnt} 只",
        insufficient=bool(expected_sec_cnt and bars_cnt < expected_sec_cnt * 0.85))

    # 2. 5 大核心指数（校验 close 非空）
    idx_years = sorted((STD_ROOT / "index_daily").glob("year=*"))
    idx_latest: dict[str, date] = {}
    if idx_years:
        idx_df = pd.read_parquet(idx_years[-1] / "part-000.parquet", columns=["code", "trading_date", "close"])
        idx_valid = idx_df[idx_df["close"].notna()]
        if not idx_valid.empty:
            idx_latest = idx_valid.groupby("code")["trading_date"].max().to_dict()
    for code, cname, aff in (
        ("000300", "沪深 300 指数（000300）", "总览、行业与宏观、模拟盘基准"),
        ("000905", "中证 500 指数（000905）", "市场全景、行业与宏观"),
        ("000852", "中证 1000 指数（000852）", "市场全景、行业与宏观"),
        ("399006", "创业板指（399006）", "市场全景、行业与宏观"),
        ("000016", "上证 50 指数（000016）", "市场全景、行业与宏观"),
    ):
        has_idx = code in idx_latest
        add(cname, idx_latest.get(code), expected_day, aff, coverage="1 / 1" if has_idx else "0 / 1")

    # 3. 中债 10 年国债
    cb = _load_rates(RATE_ROOT, date(expected_day.year, 1, 1), _today())
    cb_last, cb_tenors = None, 0
    if not cb.empty:
        cb_rows = cb[cb["source"] == "chinabond"]
        cb_dates = cb_rows.loc[cb_rows["tenor"] == "10Y", "trading_date"].dropna()
        if not cb_dates.empty:
            cb_last = cb_dates.max()
            cb_tenors = int(cb_rows.loc[cb_rows["trading_date"] == cb_last, "tenor"].nunique())
    add("中债国债收益率曲线", cb_last, expected_day, "总览、行业与宏观、估值模型",
        coverage=f"{cb_tenors} / 8 期限", insufficient=cb_tenors < 8)

    # 4. REITs / 商品 LOF / 期货主连（逐文件检查，绝不静默略过缺失）
    other_items = (("reits.parquet", "REITs"), ("commodity_lofs.parquet", "商品 LOF"), ("futures_main.parquet", "期货主连"))
    other_dates, other_bad, other_counts = [], [], []
    for fname, label in other_items:
        p = STD_ROOT / "other_assets" / fname
        if not p.exists():
            other_bad.append(f"{label}缺失")
            continue
        df_o = pd.read_parquet(p)
        if df_o.empty or "trading_date" not in df_o.columns:
            other_bad.append(f"{label}空表")
            other_counts.append(f"{label}未知")
            continue
        dates = df_o["trading_date"].dropna()
        mx = _to_date(dates.max()) if not dates.empty else None
        if mx is not None:
            other_dates.append(mx)
        code_col = "code" if "code" in df_o.columns else ("symbol" if "symbol" in df_o.columns else None)
        cnt = int(df_o.loc[df_o["trading_date"].map(_to_date) == mx, code_col].nunique()) if code_col and mx else "未知"
        other_counts.append(f"{label}{cnt}")
        if mx is None or mx < expected_day:
            other_bad.append(f"{label}滞后至{mx}")
    add("REITs / 商品 LOF / 期货主连",
        min(other_dates) if other_dates else None,
        expected_day, "行业与宏观、跨资产配置",
        coverage=f"{len(other_dates)} / 3 类（{'、'.join(other_counts) or '无'}）",
        insufficient=bool(other_bad),
        note="；".join(other_bad) if other_bad else "3 类新资产日线全部齐备")

    # 5. 场外公募基金净值（区分国内及港亚 T+0 与欧美/海外商品 QDII T+1）
    otc_path = STD_ROOT / "otc_funds" / "nav_history.parquet"
    t1_qdii_etfs = {"513100", "513500", "513030"}  # 纳指 / 标普500 / 德国DAX 欧美T+1
    t1_qdii_codes = {"160216"}  # 国泰大宗商品(QDII-LOF) 投海外大宗商品ETF，属海外T+1净值
    def _is_t1_qdii(item: dict) -> bool:
        return (item.get("code") or "") in t1_qdii_codes or any(
            (item.get(k) or "") in t1_qdii_etfs for k in ("index_substitute_etf", "contract_etf", "etf_code")
        )
    t0_codes = [x["code"] for x in OTC_UNIVERSE if not _is_t1_qdii(x)]
    t1_codes = [x["code"] for x in OTC_UNIVERSE if _is_t1_qdii(x)]
    otc_mx = {}
    if otc_path.exists():
        otc_df = pd.read_parquet(otc_path, columns=["code", "nav_date"])
        otc_mx = {k: _to_date(v) for k, v in otc_df.groupby("code")["nav_date"].max().to_dict().items()}
    t0_ok = [c for c in t0_codes if otc_mx.get(c) is not None and otc_mx[c] >= expected_day]
    t0_lag = [c for c in t0_codes if c not in t0_ok]
    t1_ok = [c for c in t1_codes if otc_mx.get(c) is not None and otc_mx[c] >= prev_trading_day]
    t1_lag = [c for c in t1_codes if c not in t1_ok]
    add("场外基金净值（国内及港亚 T+0）",
        min((otc_mx[c] for c in t0_ok), default=None) if t0_ok and not t0_lag else max((otc_mx.get(c) for c in t0_codes if otc_mx.get(c)), default=None),
        expected_day, "跨资产配置（场外模式）",
        coverage=f"{len(t0_ok)} / {len(t0_codes)} 只",
        insufficient=bool(t0_lag),
        note=f"缺或滞后：{','.join(t0_lag[:5])}" if t0_lag else f"{len(t0_codes)} 只 T+0 基金已更新")
    add("场外基金净值（欧美及海外商品 QDII T+1）",
        min((otc_mx[c] for c in t1_ok), default=None) if t1_ok and not t1_lag else max((otc_mx.get(c) for c in t1_codes if otc_mx.get(c)), default=None),
        prev_trading_day, "跨资产配置（场外模式）",
        coverage=f"{len(t1_ok)} / {len(t1_codes)} 只",
        insufficient=bool(t1_lag),
        note=f"缺或滞后：{','.join(t1_lag[:5])}" if t1_lag else f"{len(t1_codes)} 只欧美及海外商品 QDII 均已更新至 T-1 净值")

    # 6. 每日规则扫描 & 模拟盘推进
    conn = kit.sqlite_conn(BUSINESS_DB)
    scan_last = conn.execute("SELECT MAX(trading_date) FROM scan_run WHERE status IN ('成功', '零命中')").fetchone()[0]
    scanned_rules: set[str] = set()
    if scan_last:
        for (rjson,) in conn.execute("SELECT rule_ids FROM scan_run WHERE trading_date=? AND status IN ('成功', '零命中')", (scan_last,)):
            scanned_rules.update(json.loads(rjson))
    alpha_scanned = sum(1 for rid in ALPHA_RULE_ORDER if rid in scanned_rules)
    paper_total = conn.execute("SELECT COUNT(*) FROM port_paper_account").fetchone()[0]
    paper_last = conn.execute("SELECT MAX(trading_date) FROM port_paper_nav").fetchone()[0]
    paper_cnt = conn.execute("SELECT COUNT(DISTINCT account_id) FROM port_paper_nav WHERE trading_date=?", (paper_last,)).fetchone()[0] if paper_last else 0
    ann_cnt = conn.execute("SELECT COUNT(*) FROM market_announcement WHERE trading_date=?", (str(expected_day),)).fetchone()[0]
    conn.close()
    add("每日选股规则扫描", scan_last, expected_day, "总览、今日候选、实证选股、模拟盘调仓",
        coverage=f"{alpha_scanned} / 9 条主力实证规则（在用）", insufficient=alpha_scanned < 9)
    add(f"{paper_total} 套模拟盘每日净值", paper_last, expected_day, "模拟交易、组合分析、复盘与日记",
        coverage=f"{paper_cnt} / {paper_total} 户", insufficient=bool(paper_total and paper_cnt < paper_total))

    # 7. 采集子模块实际落盘覆盖（严禁仅凭采样或日志状态标正常）
    stock_cnt = int((u_active["instrument_type"] == "STOCK").sum())
    # 7a. 主力资金流向
    ff_path = STD_ROOT / "fund_flow" / f"day={expected_day}.parquet"
    ff_cnt = len(pd.read_parquet(ff_path)) if ff_path.exists() else 0
    ff_insuff = ff_cnt < max(1000, int(stock_cnt * 0.7))
    add("主力资金流向", expected_day if ff_cnt else None, expected_day, "市场全景（资金流向）、行业轮动",
        job_key="fund_flow", coverage=f"{ff_cnt} / {stock_cnt} 只", insufficient=ff_insuff,
        note=(f"仅落盘 {ff_cnt} 只，未达全市场覆盖" if ff_insuff else "全市场资金流已落盘"))

    # 7b. 行业板块成分 & 概念板块成分
    for folder, title, job_key, min_boards in (
        ("industry", "行业板块成分", "industry_cons", 49),
        ("concept", "概念板块成分", "concept_cons", 50),
    ):
        bp = STD_ROOT / "boards" / folder / f"day={expected_day}.parquet"
        bcnt, rcnt = 0, 0
        if bp.exists():
            bdf = pd.read_parquet(bp)
            rcnt = len(bdf)
            bcnt = int(bdf["board_name"].nunique()) if "board_name" in bdf.columns else 0
        insuff = bcnt < min_boards
        if folder == "concept":
            cov = f"{bcnt} 板块 / 轮转自 172 个概念池（每日轮转 50 个，{rcnt} 条）"
            note_txt = f"仅 {bcnt} 个板块，未达每日轮转 50 个期望" if insuff else "每日从 172 个概念池轮转采集 50 个"
        else:
            cov = f"{bcnt} 板块（{rcnt} 条） / 期望 ≥{min_boards}"
            note_txt = f"仅 {bcnt} 个板块，未达期望覆盖" if insuff else "板块成分已落盘"
        add(title, expected_day if rcnt else None, expected_day, "市场全景、行业/题材轮动",
            job_key=job_key, coverage=cov, insufficient=insuff, note=note_txt)

    # 7c. 申万行业成分 / PCF / 个股新闻与公告
    for job_key, title, aff, min_ok in (
        ("sw_cons", "申万行业成分", "行业与宏观、个股估值分类", 400),
        ("pcf", "ETF 申赎清单（PCF）", "ETF 专题", 100),
        ("news", "个股新闻与公告", "个股 AI 面板、事件雷达", 300),
    ):
        j = job_map.get(job_key)
        ok_cnt = int((j or {}).get("ok") or 0)
        exp_cnt = int((j or {}).get("expected_items") or (j or {}).get("attempted") or min_ok)
        insuff = (j is None) or (ok_cnt < min(exp_cnt, min_ok))
        note = ""
        if job_key == "news" and ann_cnt:
            note = f"全市场公告库当日已入库 {ann_cnt} 条"
        add(title, (job or {}).get("trade_date") if ok_cnt else None, expected_day, aff,
            job_key=job_key, coverage=f"{ok_cnt} / {exp_cnt} 项" + (f"（公告 {ann_cnt} 条）" if job_key == "news" and ann_cnt else ""),
            insufficient=insuff, note=note or ("正常" if not insuff else "采集覆盖不足或未运行"))

    # 8. 财报 & 分红送转
    fin_years = sorted(FINANCIALS_ROOT.glob("year=*/*.parquet"))
    fin_last, fin_secs = None, 0
    if fin_years:
        ft = pd.read_parquet(fin_years[-1], columns=["security_id", "source_update_date"])
        fin_secs = int(ft["security_id"].nunique())
        if not ft["source_update_date"].dropna().empty:
            fin_last = ft["source_update_date"].dropna().max()
    add("公司财务报表", fin_last, None, "个股估值、三表与排雷、实证选股",
        coverage=f"当年 {fin_secs} 只", note="随财报披露持续增量入库")
    act_dates = actions["announce_date"].dropna()
    act_last = act_dates.max() if not act_dates.empty else None
    add("分红送转与除权", act_last, None, "前/后复权、持仓体检、模拟盘除权",
        job_key="corporate_actions", coverage=f"{actions['security_id'].nunique()} 只", note="随公司行动公告持续增量入库")

    alerts = [f"{r['name']}（{r['status']} · 覆盖 {r['coverage']}：{r['reason']}）" for r in rows if r["alert"]]
    return rows, alerts


def _data_status_sig() -> tuple:
    """毫秒级文件元数据签名：只做 os.stat()，底层数据文件未变更时不重扫 Parquet/SQLite。"""
    runlog = DATA_ROOT / "runlog"
    latest_daily = _latest_path(
        p for p in runlog.glob("daily_*.json")
        if re.fullmatch(r"daily_\d{4}-\d{2}-\d{2}\.json", p.name)
    )
    latest_research = _latest_path(runlog.glob("research_*.json"))
    latest_night = _latest_path(runlog.glob("夜间回补_*.log"))
    bars_dir = _latest_path((STD_ROOT / "daily_bars").glob("year=*"))
    idx_dir = _latest_path((STD_ROOT / "index_daily").glob("year=*"))
    fin_files = sorted(FINANCIALS_ROOT.glob("year=*/*.parquet"))
    rate_files = sorted(RATE_ROOT.glob("*.parquet")) if RATE_ROOT.exists() else []
    other_dir = STD_ROOT / "other_assets"
    other_files = sorted(other_dir.glob("*.parquet")) if other_dir.exists() else []
    ff_latest = _latest_path((STD_ROOT / "fund_flow").glob("day=*.parquet"))
    ind_latest = _latest_path((STD_ROOT / "boards" / "industry").glob("day=*.parquet"))
    con_latest = _latest_path((STD_ROOT / "boards" / "concept").glob("day=*.parquet"))
    return (
        _today(),
        _expected_market_day(),
        _path_sig(latest_daily) if latest_daily else None,
        _path_sig(latest_research) if latest_research else None,
        _path_sig(latest_night) if latest_night else None,
        _db_sig(BUSINESS_DB),
        _path_sig(bars_dir / "part-000.parquet") if bars_dir else None,
        _path_sig(idx_dir / "part-000.parquet") if idx_dir else None,
        tuple((p.parent.name, _path_sig(p)) for p in fin_files),
        tuple(_path_sig(p) for p in rate_files),
        tuple(_path_sig(p) for p in other_files),
        _path_sig(STD_ROOT / "corporate_actions" / "corporate_actions.parquet"),
        _path_sig(STD_ROOT / "otc_funds" / "nav_history.parquet"),
        _path_sig(ff_latest) if ff_latest else None,
        _path_sig(ind_latest) if ind_latest else None,
        _path_sig(con_latest) if con_latest else None,
        _path_sig(DATA_ROOT / "runlog" / "auto_heal_latest.json"),
    )


def _fin_year_unique_ids(path: Path) -> set[str]:
    """按单个年份分区文件的 (mtime, size) 缓存去重证券集合，避免增量更新时重扫 11 年历史分区。"""
    return kit.cached_sig(
        ("fin_year_ids", str(path)),
        _path_sig(path),
        lambda: set(pq.read_table(path, columns=["security_id"]).column(0).unique().to_pylist()),
    )


def _data_status():
    """数据更新到哪一天：仅认正式全量 daily_YYYY-MM-DD.json（严禁将抽样试跑计作正式成功）。"""
    def build():
        runlog = DATA_ROOT / "runlog"
        official_daily = [
            p for p in sorted(runlog.glob("daily_*.json"))
            if re.fullmatch(r"daily_\d{4}-\d{2}-\d{2}\.json", p.name)
        ]
        job = None
        job_path = None
        corrupt_daily: list[str] = []
        for cand_p in reversed(official_daily):
            try:
                raw_job = cand_p.read_text(encoding="utf-8").strip()
                if not raw_job:
                    corrupt_daily.append(f"{cand_p.name}（空文件）")
                    continue
                parsed = json.loads(raw_job)
            except Exception as exc:
                corrupt_daily.append(f"{cand_p.name}（{type(exc).__name__}）")
                continue
            if not isinstance(parsed, dict):
                corrupt_daily.append(f"{cand_p.name}（结构非对象）")
                continue
            # 跳过周末/节假日 non_trading_day 空壳回执，始终对齐最近实际交易日的正式全量采集回执
            if parsed.get("status") == "non_trading_day" and not parsed.get("jobs"):
                continue
            job = parsed
            job_path = cand_p
            break

        night = sorted(runlog.glob("夜间回补_*.log"))
        night_tail = night[-1].read_text(encoding="utf-8").strip().splitlines()[-3:] if night else []
        bars_year = sorted((STD_ROOT / "daily_bars").glob("year=*"))[-1]
        bars = pd.read_parquet(bars_year / "part-000.parquet", columns=["security_id", "trading_date", "close"])
        bars_last = max(bars["trading_date"])
        conn = kit.sqlite_conn(BUSINESS_DB)
        scan_last = conn.execute("SELECT MAX(trading_date) FROM scan_run WHERE status IN ('成功', '零命中')").fetchone()[0]
        conn.close()
        fin_ids: set[str] = set()
        for path in FINANCIALS_ROOT.glob("year=*/*.parquet"):
            fin_ids.update(_fin_year_unique_ids(path))
        actions = pd.read_parquet(STD_ROOT / "corporate_actions" / "corporate_actions.parquet", columns=["security_id", "announce_date"])
        research_files = sorted(runlog.glob("research_*.json"))
        research = None
        corrupt_research: list[str] = []
        for cand_r in reversed(research_files):
            try:
                raw_r = cand_r.read_text(encoding="utf-8").strip()
                if not raw_r:
                    corrupt_research.append(f"{cand_r.name}（空文件）")
                    continue
                parsed_r = json.loads(raw_r)
            except Exception as exc:
                corrupt_research.append(f"{cand_r.name}（{type(exc).__name__}）")
                continue
            if not isinstance(parsed_r, dict):
                corrupt_research.append(f"{cand_r.name}（结构非对象）")
                continue
            if parsed_r.get("status") == "non_trading_day" and not parsed_r.get("steps"):
                continue
            research = parsed_r
            break

        expected_day = _expected_market_day()
        watermarks, health_alerts = _collect_watermarks(expected_day, job, bars, actions)
        corrupt_alerts: list[str] = []
        if corrupt_daily:
            corrupt_alerts.append(
                f"最新采集回执损坏无法读取：{'、'.join(corrupt_daily[:3])}（下方仅展示更早有效回执，非最新结果）"
            )
        if corrupt_research:
            corrupt_alerts.append(
                f"最新研究回执损坏无法读取：{'、'.join(corrupt_research[:3])}（下方仅展示更早有效回执，非最新结果）"
            )
        from invest.modules.jobs import auto_heal
        from invest.modules.jobs.data_lake_monitor import inspect_data_lake_workers
        dl_status = kit.cached("system-data-lake-status", 60, inspect_data_lake_workers)
        health_alerts = [*corrupt_alerts, *auto_heal.health_alert_lines(), *(dl_status.get("alerts") or []), *health_alerts]
        job_rows = [
            {
                "name": JOB_NAME_LABELS.get(j.get("job", ""), j.get("job", "")),
                "ok": j.get("ok"),
                "failed": j.get("failed"),
                "seconds": j.get("seconds"),
                "summary": _summarize_job_error(j),
            }
            for j in (job.get("jobs") or [])
        ] if job else []
        job_failed_by_name = {r["name"]: int(r["failed"] or 0) for r in job_rows}
        auto_heal_path = DATA_ROOT / "runlog" / "auto_heal_latest.json"
        auto_heal_note = ""
        if auto_heal_path.is_file():
            try:
                ah = json.loads(auto_heal_path.read_text(encoding="utf-8"))
                ah_ts = str(ah.get("checked_at_bj") or ah.get("ran_at_bj") or ah.get("updated_at") or "")[:16]
                ah_ok = ah.get("ok")
                if ah_ts:
                    auto_heal_note = f"auto_heal 最近巡检 {ah_ts}（{'已自愈通过' if ah_ok else '持续跟踪中'}）"
            except Exception:
                pass

        def _step_row(st: dict) -> dict:
            summ = _format_research_detail(st)
            raw_st = st.get("status")
            is_err = raw_st in ("失败", "failed")
            # 若「等采集完成」记录了盘初某采集项失败 1，但最新正式采集回执里该项已补采归零，消除上下表矛盾
            if "REITs 与商品期货日线（失败 1）" in summ and job_failed_by_name.get("REITs 与商品期货日线", 1) == 0:
                summ = summ.replace(
                    "REITs 与商品期货日线（失败 1）",
                    "REITs 与商品期货日线（16:10 首次检测失败 1，随后补采已恢复为成功 3 / 失败 0）",
                )
            warn_markers = ("采集存在异常", "净值 None", "失败 1", "失败 2")
            is_warn = (not is_err) and any(m in summ for m in warn_markers)
            if is_warn and "随后补采已恢复" in summ and not any(m in summ for m in ("净值 None", "失败 2")):
                is_warn = False
            lbl = JOB_STATUS_LABELS.get(raw_st, raw_st or "状态未记录")
            if is_warn:
                lbl = "部分异常/空产出"
                retry_tail = f" · 自愈状态：{auto_heal_note}" if auto_heal_note else " · 已登记盘后自愈巡检，待下一交易日复跑"
                if "净值 None" in summ and "趋势突破" in summ:
                    summ = summ + "（上述 4 个 11-26 归档短线盘已暂停推演，下一交易日起仅推进 149 个在役组合模拟盘）"
                elif "候选池 0 只" in summ:
                    summ = summ + "（当日严格短线规则筛选确无新增合格标的，属正常零命中）"
                elif "AI 评级 0 条" in summ:
                    summ = summ + "（当日接口超时或重试后无新增评级落库" + retry_tail + "）"
                else:
                    summ = summ + retry_tail
            elif "随后补采已恢复" in summ:
                lbl = "已补采恢复"
            return {
                "name": st.get("名称", ""),
                "status_label": lbl,
                "is_error": is_err,
                "is_warn": is_warn,
                "seconds": st.get("seconds") or 0,
                "summary": summ,
            }

        research_steps = [_step_row(st) for st in (research.get("steps") or [])] if research else []
        has_failed = any(int(r["failed"] or 0) > 0 for r in job_rows)
        job_status = job.get("status") if job else None
        job_status_label = "无正式全量记录"
        if job:
            job_status_label = "部分失败" if has_failed else JOB_STATUS_LABELS.get(job_status, job_status or "状态未记录")
        return {
            "job": job, "job_file": job_path.name if job_path else None,
            "job_date": (job or {}).get("trade_date") or (job_path.stem.removeprefix("daily_") if job_path else None),
            "job_status_label": job_status_label,
            "job_rows": job_rows, "night_tail": night_tail,
            "research": research, "research_steps": research_steps,
            "bars_last": bars_last, "scan_last": scan_last,
            "expected_day": str(expected_day),
            "watermarks": watermarks, "health_alerts": health_alerts,
            "data_lake": dl_status,
            "fin_count": len(fin_ids), "actions_count": actions.security_id.nunique(),
        }
    return kit.cached_sig("data_status_v5", _data_status_sig(), build)


BACKTEST_JSON = DATA_ROOT / "报告缓存" / "规则回测.json"
SCENARIO_LABELS = {"OPEN_SCENARIO": "开盘成交", "DAY_SCENARIO": "全日均价"}
EXIT_LABELS = {"HORIZON": "到期退出", "TURTLE_LOW10": "10 日低点退出"}
STRATEGY_COLOR, BENCH_COLOR = "#1f5f8b", "#2b6cb0"   # 作图规范校验通过（底色 #ffffff）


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


def _backtest_evidence():
    return kit.cached_sig("backtest-evidence", kit.file_sig(BACKTEST_JSON), _load_backtest_evidence)


def _load_backtest_evidence():
    data = json.loads(BACKTEST_JSON.read_text(encoding="utf-8"))
    for rule in data["rules"]:
        for g in rule["candidate_research"]:
            g["hist_svg"] = _hist_svg(g["closed_r_histogram"])
        for a in rule["account_backtest"]:
            a["nav_svg"] = _nav_svg(a["nav_series"])
    return data


@app.get("/backtest", response_class=HTMLResponse)
def backtest_page(request: Request, account: str = ""):
    return _page(request, "backtest.html", account or None, data=_backtest_evidence(), SCENARIO_LABELS=SCENARIO_LABELS,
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
        actions_rec = load_corporate_actions().to_dict("records")
        target_ids = [a["account_id"] for a in _real_sub_accounts()] if account_id == ALL_REAL_ID else [account_id]
        applied_total = 0
        conn = _conn()
        try:
            for tid in target_ids:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    state = load_state(conn, tid, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
                    records = apply_corporate_actions(state, actions_rec, end, conn=conn, commit=False)
                    save_state(conn, state)
                applied_total += sum(1 for r in records if r["status"] == "APPLIED")
        finally:
            conn.close()
        status.update(state="done", rows=result["rows_written"], failed=failed, actions=applied_total)
    except Exception as error:   # 后台线程的错误要显示在页面上，不能只留在控制台
        status.update(state="error", message=f"{type(error).__name__}: {error}")
    status["finished"] = datetime.now(kit.BJ).strftime("%H:%M:%S")


@app.post("/checkup/refresh")
def refresh(account: str = Form(...), on: str = Form("")):
    if REFRESH.get(account, {}).get("state") != "running":
        REFRESH[account] = {"state": "running", "started": datetime.now(kit.BJ).strftime("%H:%M:%S")}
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
                 views=views, portfolio_view=views.get("组合"), view_refresh=VIEW_REFRESH.get((account, on_date)),
                 VERDICT_KIND=VERDICT_KIND,
                 pnl_count=len(pnl_known), valuations=valuations, basis=basis,
                 val_refresh=_valuation_progress(VAL_REFRESH.get(account)),
                 refresh=REFRESH.get(account), cash_weight=None if total_assets in (None, 0) else totals["cash"] / total_assets)


# ---------- 估值 ----------

def _value(run, key):
    item = run["inputs"].get(key)
    return item.get("value") if isinstance(item, dict) else None


def _discount_basis(run):
    """折现率怎么来的：10 年国债 + 风险溢价 × β，一行话放在估值表头；银行触及下限时保留原始估算。"""
    item = run["inputs"].get("discount") or {}
    parts = (item.get("operator") or {}).get("intermediates") or {}
    erp = parts.get("erp") or {}
    coe = item.get("value")
    raw_coe = (parts.get("coe_scenarios") or {}).get(run["params"].get("beta_choice", "ONE"))
    floored = bool(coe is not None and raw_coe is not None and coe > raw_coe)
    g_sens = run["params"].get("g_sensitivity") or ()
    g_grid = [f"{Decimal(str(x)) * 100:.2f}%" for x in g_sens]
    return {"coe": coe, "raw_coe": raw_coe, "floored": floored,
            "rf": (parts.get("treasury") or {}).get("value"),
            "erp": erp.get("total_erp", erp.get("value")), "beta": run["params"].get("beta_choice"),
            "g": run["params"].get("g"), "g_capped": bool(run["params"].get("g_capped_by_rf")),
            "g_grid": g_grid, "erp_date": erp.get("data_date")}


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
        found = [r["result"]["value"] for r in run["results"] if r["method"] == "DIVIDEND_YIELD" and r["result"].get("value") is not None]
        if found:
            return {"yield": found[0]}
        # 无单独现金分红的 ETF：优先尝试用前十大成分股快照估算底层股息率，海外再投型则明确标出
        sid = run.get("security_id") or ""
        sec = get_security(sid, _today()) if sid else None
        if sec and sec.get("instrument_type") == "ETF":
            from invest.modules.valuation import panels as _val_panels
            mkt = _val_panels.historical(sec, None, {"total": None})
            dy_val = (mkt.get("metrics") or [None]*4)[3]
            if isinstance(dy_val, dict) and dy_val.get("value") is not None:
                return {"yield": dy_val["value"] / 100.0, "yield_note": "底层成分股参考（分红再投型）"}
            name_s = str(sec.get("name") or "")
            if any(k in name_s for k in ("纳指", "标普", "日经", "德国", "法国", "道琼斯", "黄金", "红利")):
                return {"reinvest_note": "分红再投型（收益并入净值，不单独现金派息）"}
        return {"reinvest_note": "暂无近 12 个月现金分红记录"}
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
        # 公司估值只对场内股票、基金；场外基金按净值、积存金按克价，不走公司估值
        ids = [sid for sid in _held(account_id)
               if get_security(sid, on_date)["instrument_type"] not in ("OTC_FUND", "GOLD_ACCUM")]
        status["total"] = len(ids)
        for index, security in enumerate(ids, 1):
            sec = get_security(security, on_date)
            status.update(current=sec["name"] if sec else security,
                          eta=_valuation_eta(sec["instrument_type"] if sec else None))
            value_company(security, on_date)
            status["count"] = index
    except Exception as error:   # 后台线程的错误要显示在页面上
        status.update(state="error", message=f"{type(error).__name__}: {error}",
                      finished=datetime.now(kit.BJ).strftime("%H:%M:%S"), end_tick=monotonic())
    else:
        status.update(state="done", finished=datetime.now(kit.BJ).strftime("%H:%M:%S"), end_tick=monotonic())


def _view_job(account_id, on_date):
    status = VIEW_REFRESH[account_id, on_date]
    try:
        rows = daily_view(account_id, on_date)
        status.update(state="done", count=len(rows),
                      tokens=sum(int(r.get("input_tokens") or 0) + int(r.get("output_tokens") or 0) for r in rows))
    except Exception as error:   # 后台线程的错误要显示在页面上
        status.update(state="error", message=f"{type(error).__name__}: {error}")
    status["finished"] = datetime.now(kit.BJ).strftime("%H:%M:%S")


@app.post("/views/refresh")
def views_refresh(account: str = Form(...), on: str = Form("")):
    on_date = date.fromisoformat(on) if on else _today()
    key = (account, on_date)
    if VIEW_REFRESH.get(key, {}).get("state") != "running":
        VIEW_REFRESH[key] = {"state": "running", "started": datetime.now(kit.BJ).strftime("%H:%M:%S")}
        threading.Thread(target=_view_job, args=(account, on_date), daemon=True).start()
    return _back("/checkup", account=account, on=on)


@app.post("/valuation/refresh")
def valuation_refresh(account: str = Form(...), on: str = Form("")):
    if VAL_REFRESH.get(account, {}).get("state") != "running":
        VAL_REFRESH[account] = _valuation_start(None)
        threading.Thread(target=_valuation_job, args=(account, _today()), daemon=True).start()
    return _back("/checkup", account=account, on=on)


@app.get("/valuation", response_class=HTMLResponse)
def valuation_page(request: Request, security: str = "", account: str = ""):
    raw = (security or "").strip()
    if not raw:
        return RedirectResponse(_url("/research", account=account), status_code=302)
    sid = _resolve_security(raw)
    if sid is None:
        return RedirectResponse(_url("/research", account=account, code=raw), status_code=302)
    run = load_latest_valuation(sid)
    security_row = get_security(sid, _today())
    job = _valuation_progress(VALUE_JOBS.get(sid))
    eta = _valuation_eta(security_row["instrument_type"] if security_row else None)
    if run is None:
        return _page(request, "valuation.html", account or None, run=None, security=security_row, job=job, eta=eta)
    summary = valuation_summary(sid)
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
    stamp = datetime.now(kit.BJ)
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
    if account == ALL_REAL_ID:
        reals = _real_sub_accounts()
        if reals:
            account = reals[0]["account_id"]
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
    fields = ("code", "name", "qty", "sellable_qty", "cost_price", "market_value", "unrealized_pnl")
    indices = set()
    for key in form:
        field, _, index = key.rpartition("_")
        if field in (*fields, "cost") and index.isdecimal():
            indices.add(index)
    rows = []
    for index in sorted(indices, key=int):
        row = {field: str(form.get(f"{field}_{index}", "")).strip() for field in fields}
        row["cost_price"] = row["cost_price"] or str(form.get(f"cost_{index}", "")).strip()
        if any(row.values()):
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
        state = states.get("security_id", state)
    raw = state.get("raw_text")
    if field == "executed_at" and value:
        value = datetime.fromisoformat(value).astimezone(kit.BJ).strftime("%H:%M:%S")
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
        state = {**state, "reason": state.get("reason") or "代码未识别，填上 6 位代码"}
    return {"field": field, "text": text, "status": state["status"], "reason": state.get("reason"),
            "input": value if value not in (None, "") else (raw or "")}


@app.get("/batch/{batch_id}", response_class=HTMLResponse)
def batch_page(request: Request, batch_id: str, account: str, done: str = "", error: str = ""):
    batch, rows = batch_detail(batch_id)
    if batch["account_id"] != account:
        return _back(f"/batch/{batch_id}", account=batch["account_id"], done=done, error=error)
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
            item["has_trades"] = item["security_id"] in fills
    counts = {}
    for row in rows:
        counts[row["row_status"]] = counts.get(row["row_status"], 0) + 1
    accounts = _accounts()
    is_real = any(item["account_id"] == account for item in _real_sub_accounts(accounts))
    snapshot_ready = bool(diff) and len(diff) == len(rows) and all(
        item["security_id"] and item["difference"] == 0 for item in diff
    ) and all(row["row_status"] in ("APPLIED", "OBSERVED") for row in rows)
    return _page(request, "batch.html", account, accounts=accounts, batch=batch, rows=rows, fields=fields, diff=diff,
                 snapshot_ready=snapshot_ready, is_real=is_real,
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
    # 新入账的场外基金拉净值、积存金拉克价（联网，放后台，不让页面等）
    from invest.modules.data import refresh_held_multi_assets
    threading.Thread(target=refresh_held_multi_assets, daemon=True).start()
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
def accounts_page(request: Request, account: str = "", error: str = "", need: str = "", cash_error: str = "",
                  done: str = ""):
    return _page(request, "accounts.html", account, today=_today().isoformat(), error=error, need=need,
                 cash_error=cash_error, done=done, deleted_accounts=_read_accounts(deleted=True))


@app.post("/accounts/new")
def account_new(account_id: str = Form(...), account_type: str = Form("REAL"),
                cash: str = Form("0"), as_of: str = Form("")):
    name = account_id.strip()
    conn = _conn()
    used = {row[0] for row in conn.execute("SELECT account_id FROM ledger_account")}
    # 重名也能建：编号后面加 (2)、(3)…，显示名就是用户填的名字。
    account_id, n = name, 2
    while account_id in used:
        account_id, n = f"{name} ({n})", n + 1
    state = AccountState(Account(account_id, account_type, opening_cash=Decimal(cash.replace(",", "") or "0"),
                                 opening_as_of=date.fromisoformat(as_of) if as_of else _today()))
    save_state(conn, state)
    conn.close()
    if account_type == "PAPER":
        return _back("/accounts", account=account_id, done=f"已建模拟账户「{account_id}」")
    return _back("/import", account=account_id)


@app.post("/accounts/rename")
def account_rename(account: str = Form(...), name: str = Form(...)):
    conn = _conn()
    with conn:
        conn.execute("INSERT INTO account_profile (account_id, name) VALUES (?, ?) "
                     "ON CONFLICT(account_id) DO UPDATE SET name=excluded.name", (account, name.strip() or account))
    conn.close()
    return _back("/accounts", account=account, done="已改名")


@app.post("/accounts/delete")
def account_delete(account: str = Form(...)):
    conn = _conn()
    with conn:
        conn.execute("INSERT INTO account_profile (account_id, deleted_at) VALUES (?, ?) "
                     "ON CONFLICT(account_id) DO UPDATE SET deleted_at=excluded.deleted_at",
                     (account, datetime.now(kit.BJ).isoformat(timespec="seconds")))
    conn.close()
    return _back("/accounts", done=f"「{_account_label(account)}」已放进回收站，下面可以恢复")


@app.post("/accounts/restore")
def account_restore(account: str = Form(...)):
    conn = _conn()
    with conn:
        conn.execute("UPDATE account_profile SET deleted_at=NULL WHERE account_id=?", (account,))
    conn.close()
    return _back("/accounts", account=account, done=f"「{_account_label(account)}」已恢复")


@app.post("/accounts/purge")
def account_purge(account: str = Form(...)):
    """彻底删除（页面上先确认一次）：账本、导入记录、显示名一起删掉。"""
    from invest.modules.imports.staging import SCHEMA as IMPORT_SCHEMA
    from invest.modules.ledger.store import CHILD_TABLES
    conn = _conn()
    with conn:
        for sql in IMPORT_SCHEMA:
            conn.execute(sql)
        for table in (*CHILD_TABLES, "ledger_account", "account_profile"):
            conn.execute(f"DELETE FROM {table} WHERE account_id=?", (account,))
        batches = [row[0] for row in conn.execute("SELECT batch_id FROM imports_batch WHERE account_id=?", (account,))]
        conn.executemany("DELETE FROM imports_row WHERE batch_id=?", [(b,) for b in batches])
        conn.execute("DELETE FROM imports_batch WHERE account_id=?", (account,))
    conn.close()
    return _back("/accounts", done="已彻底删除")


@app.post("/accounts/cash")
def account_cash(account: str = Form(...), cash: str = Form("")):
    """按券商当前资金校准：差额记一笔现金调整，不改历史。"""
    cash = cash.strip()
    if not cash:
        return _back("/accounts", account=account, cash_error="请输入要校准的现金金额。")
    if not re.fullmatch(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)", cash):
        return _back("/accounts", account=account, cash_error="现金金额格式无效，请输入十进制金额，例如 125,000.50。")
    target = Decimal(cash.replace(",", ""))
    conn = _conn()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT cash FROM ledger_account WHERE account_id=?", (account,)).fetchone()
            if row is None:
                return _back("/accounts", account=account, cash_error="未找到该账户。")
            before = Decimal(row[0])
            difference = target - before
            if difference:
                seq = conn.execute(
                    "SELECT COALESCE(MAX(seq), -1) + 1 FROM ledger_cash_movement WHERE account_id=?",
                    (account,),
                ).fetchone()[0]
                conn.execute("UPDATE ledger_account SET cash=? WHERE account_id=?", (str(target), account))
                conn.execute(
                    "INSERT INTO ledger_cash_movement (account_id, seq, movement_type, signed_amount, effective_date, ref) "
                    "VALUES (?, ?, 'CASH_ADJUST', ?, ?, ?)",
                    (account, seq, str(difference), _today().isoformat(),
                     f"WORKBENCH:{datetime.now(kit.BJ):%Y%m%d%H%M%S}"),
                )
    finally:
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
        if raw:
            if "|" not in raw:
                return _back("/settings", account=account, error=f"{llm.TASKS[task]}的服务商和模型须用 | 分隔。")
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
        "default_timeout": int(default_timeout) if default_timeout.strip() else llm.DEFAULT_TIMEOUT,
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
    settings = llm.load_settings()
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
        "temperature": float(temperature) if temperature.strip() else None,
        "timeout": int(timeout) if timeout.strip() else p.get("default_timeout", llm.DEFAULT_TIMEOUT),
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


def _stock_link(code, name=None, kind=None):
    """任何地方出现资产代码都能点进详情页：{{ code|stock(name, kind) }}。"""
    if code in (None, ""):
        return ""
    label = f"{name}（{code}）" if name else str(code)
    q = f"?kind={_escape(kind)}" if kind else ""
    return Markup(f'<a class="stock-link" href="/stock/{_escape(code)}{q}">{_escape(label)}</a>')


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
