"""规则中心页面、条件扫描和后台回测接口。"""
from __future__ import annotations

import csv
import io
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from datetime import date, datetime, timedelta
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, FiniteFloat

from invest.app import kit
from invest.modules.backtest import multi_year
from invest.modules.screening import alpha_rules, custom_rules as engine
from invest.platform import calendar

router = APIRouter()
NAV = [dict(group="线 2 · 选股", title="规则中心", path="/rules", section="rules_center", order=15,
            icon='<path d="M2 12h12M4 12V8m4 4V5m4 7V2"/>')]
ParamValue = int | FiniteFloat
_JOB_POOL = ThreadPoolExecutor(max_workers=2)
_JOB_LOCK = Lock()
_COMPLETED_JOBS = deque()



class Comparison(BaseModel):
    field: str
    op: Literal[">", ">=", "<", "<=", "=", "!="]
    value: FiniteFloat


class Expression(BaseModel):
    match: Literal["all", "any"] = "all"
    conditions: list[Comparison] = Field(min_length=1)


class SaveRule(BaseModel):
    base: str | None = None
    name: str | None = None
    params: dict[str, ParamValue] = Field(default_factory=dict)
    expression: Expression | None = None


class ScanInput(BaseModel):
    day: date | None = None
    codes: list[str] = Field(default_factory=list)
    expression: Expression | None = None
    rule_id: str | None = None


class MasterInput(BaseModel):
    day: date | None = None
    codes: list[str] = Field(default_factory=list)
    model: Literal["magic", "graham", "dividend"]
    params: dict[str, ParamValue] = Field(default_factory=dict)


class BacktestInput(BaseModel):
    start: date
    end: date
    codes: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)
    refresh: bool = False


class Axis(BaseModel):
    parameter: str
    minimum: FiniteFloat
    maximum: FiniteFloat
    steps: int = Field(ge=2)


class GridInput(BaseModel):
    start: date
    end: date
    codes: list[str] = Field(default_factory=list)
    rule_id: str
    axes: tuple[Axis, Axis]
    train_days: Annotated[int, Field(ge=2)] = 60
    test_days: Annotated[int, Field(ge=2)] = 40


def _latest():
    return kit.cached("rules-latest-day", 90, engine.latest_day)


def _day_scope(day):
    latest = _latest()
    day = min(day or latest, latest)
    return day, datetime.now(kit.BJ) if day == latest else None


def _ids(codes):
    return tuple(sorted(set(codes)))


def _date_range(start, end):
    latest = _latest()
    start, end = min(start, latest), min(end, latest)
    if not calendar.trading_days_between("SSE", start, end):
        raise HTTPException(422, f"请选择包含交易日的区间，行情截至 {latest}")
    return start, end


def _spec(rule_id, defs):
    if rule_id not in defs:
        raise HTTPException(404, f"未找到规则 {rule_id}")
    return defs[rule_id]


def _expression(value):
    if value is None:
        return None
    for row in value.conditions:
        if row.field not in engine.FIELDS:
            raise HTTPException(422, f"不支持的选股字段 {row.field}")
    return value.model_dump()


def _params(defaults, params):
    for key, value in params.items():
        if key not in defaults:
            raise HTTPException(422, f"参数 {key} 不属于该规则")
        if type(defaults[key]) is int and int(value) != value:
            raise HTTPException(422, f"参数 {key} 需要填整数")


def _job(kind, fn, *, market_day):
    key = f"rules-{kind}-{uuid4().hex}"
    job = {"state": "running", "started": datetime.now(kit.BJ),
           "result": None, "error": None, "market_day": market_day}

    def run():
        try:
            outcome = {"state": "done", "result": fn()}
        except Exception as exc:
            outcome = {"state": "error", "error": f"{type(exc).__name__}: {exc}"}
        with _JOB_LOCK:
            job.update(outcome, finished=datetime.now(kit.BJ))
            _COMPLETED_JOBS.append(key)
            if len(_COMPLETED_JOBS) > 20:
                del kit.JOBS[_COMPLETED_JOBS.popleft()]

    with _JOB_LOCK:
        kit.JOBS[key] = job
    _JOB_POOL.submit(run)
    return {"job_id": key, "status_url": f"/rules/jobs/{key}"}


def _scan_result(spec, day, codes, live_at):
    hits, _, records = engine.collect({spec["rule_id"]: spec}, day, day, codes, live_at=live_at)
    matched = {identity for identity, _, _ in hits[spec["rule_id"]]}
    return dict(day=day, covered=len(records), matched=len(matched),
                coverage={key: sum(row.get(key) is not None and engine.jsonable(row[key]) is not None for row in records)
                          for key in ("pe", "pb", "roe", "yield", "market_cap")},
                rows=[row for row in records if row["security_id"] in matched])


ALPHA_RULE_GROUPS = {
    "lowvol_cash_large@1": ("alpha_core", "实证基本面"),
    "lowturn_fcf_dividend@1": ("alpha_core", "实证基本面"),
    "dividend_lowvol_hold@1": ("alpha_core", "实证基本面"),
    "lowvol_cash_sectorcap@1": ("alpha_core", "实证基本面"),
    "gross_quality_accrual@1": ("alpha_core", "实证基本面"),
    "fscore_deep_value@1": ("alpha_core", "实证基本面"),
    "dividend_lowvol_smooth@1": ("alpha_core", "实证基本面"),
    "pv_lowvol_steady@1": ("alpha_pv", "实证量价对照"),
    "vcp_breadth_breakout@1": ("alpha_pv", "实证量价对照"),
}


LIFECYCLE_LABELS = {"ACTIVE": "在用", "WATCH": "观察", "DISABLED": "停用"}


def _unified_catalog(classic_rules: dict) -> list[dict]:
    """统一收编 9 条实证选股规则与 8 条经典短线规则（含生命周期状态与 11 年实证绩效摘要）。"""
    summaries = multi_year.summary_by_id()
    items: list[dict] = []

    for rid, meta in alpha_rules.ALPHA_RULES.items():
        grp_key, grp_label = ALPHA_RULE_GROUPS.get(rid, ("alpha_core", "实证规则"))
        s = summaries.get(rid)
        default_st = "ACTIVE" if grp_key == "alpha_core" else "WATCH"
        st_code = meta.get("status", default_st)
        items.append({
            "rule_id": rid,
            "name": meta["name"],
            "tier": grp_key,
            "tier_label": grp_label,
            "status": st_code,
            "status_label": LIFECYCLE_LABELS.get(st_code, st_code),
            "source": "11 年基本面实证" if grp_key == "alpha_core" else "11 年量价对照",
            "formula": meta["formula"],
            "risk": meta["risk"],
            "has_multi_year": s is not None,
            "metrics": s["metrics"] if s else None,
            "win_years": s["win_years"] if s else "—",
            "tune_url": f"/alpha-rules?rule={rid}#alpha-live",
            "backtest_url": f"/backtest?focus={rid}",
            "is_alpha": True,
        })

    for rid, rule in classic_rules.items():
        if rid != rule["base_id"]:
            continue
        s = summaries.get(rid)
        st_code = rule.get("status", "DISABLED")
        items.append({
            "rule_id": rid,
            "name": rule["name"],
            "tier": "classic",
            "tier_label": "经典短线",
            "status": st_code,
            "status_label": LIFECYCLE_LABELS.get(st_code, st_code),
            "source": "历史短线对照（默认停用主推）",
            "formula": str(rule["description"]).replace("掌门定义，待回测检验", "经典结构定义，待回测检验"),
            "risk": "11 年长周期实证亏损，默认停用主推，仅保留历史调参研究。",
            "has_multi_year": s is not None,
            "metrics": s["metrics"] if s else None,
            "win_years": s["win_years"] if s else "—",
            "tune_url": f"#rule-def-{rid}",
            "backtest_url": f"/backtest?focus={rid}" if s else "/backtest?group=classic",
            "is_alpha": False,
        })

    return items


@router.get("/rules", response_class=HTMLResponse)
def center(request: Request, account: str = ""):
    latest = _latest()
    classic_rules = engine.definitions()
    catalog = _unified_catalog(classic_rules)
    summaries = multi_year.summary_by_id()
    return kit.page(
        request,
        "rules_center.html",
        account,
        rules=classic_rules,
        catalog=catalog,
        five_core=summaries.get("five_core_combo"),
        masters=engine.MASTERS,
        labels=engine.PARAM_NAMES,
        fields=engine.FIELDS,
        reports=engine.report_list(),
        default_start=latest - timedelta(days=365),
        default_end=latest,
        latest_day=latest,
    )


@router.get("/rules/data")
def scope():
    return {"latest_day": _latest()}


@router.post("/rules/versions")
def versions(body: SaveRule):
    expression = _expression(body.expression)
    if body.base:
        original = _spec(body.base, engine.definitions())
        if expression is None:
            _params(original["params"], body.params)
    elif not body.name or expression is None:
        raise HTTPException(422, "新规则需要名称与至少一项条件")
    return engine.save_rule(body.base, body.params, body.name, expression)


@router.post("/rules/scan")
def scan_route(body: ScanInput):
    day, live_at = _day_scope(body.day)
    codes = _ids(body.codes)
    spec = _spec(body.rule_id, engine.definitions()) if body.rule_id else None
    expression = _expression(body.expression)
    if spec is None and expression is None:
        raise HTTPException(422, "请选择规则或添加选股条件")
    return _job("list", lambda: engine.jsonable(_scan_result(spec, day, codes, live_at) if spec
                else engine.screen(expression, day, codes, live_at)), market_day=day)


@router.post("/rules/masters")
def masters_route(body: MasterInput):
    day, live_at = _day_scope(body.day)
    codes = _ids(body.codes)
    _params(engine.MASTERS[body.model][2], body.params)

    def run():
        frame = kit.cached(("rules-master", day, codes), 300,
                           lambda: engine.master_snapshot(day, codes, live_at))
        return engine.jsonable(engine.master_screen(body.model, body.params, frame, day))

    return _job("list", run, market_day=day)


@router.post("/rules/backtests")
def backtests(body: BacktestInput):
    start, end = _date_range(body.start, body.end)
    defs = engine.definitions()
    specs = {key: _spec(key, defs) for key in (body.rule_ids or list(defs))}
    return _job("report", lambda: engine.backtest(specs, start, end, _ids(body.codes), body.refresh), market_day=end)


def _grid(body):
    start, end = _date_range(body.start, body.end)
    spec = _spec(body.rule_id, engine.definitions())
    if body.axes[0].parameter == body.axes[1].parameter:
        raise HTTPException(422, "横轴与纵轴需要两个不同参数")
    for axis in body.axes:
        _params(spec["params"], {axis.parameter: axis.minimum})
        _params(spec["params"], {axis.parameter: axis.maximum})
        if axis.maximum <= axis.minimum:
            raise HTTPException(422, "参数上界需大于下界")
    return spec, start, end, _ids(body.codes), [axis.model_dump() for axis in body.axes]


@router.post("/rules/sensitivity")
def sensitivity_route(body: GridInput):
    args = _grid(body)
    return _job("sensitivity", lambda: engine.sensitivity(*args), market_day=args[2])


@router.post("/rules/walk-forward")
def walk_route(body: GridInput):
    args = _grid(body)
    if len(calendar.trading_days_between("SSE", args[1], args[2])) < body.train_days + body.test_days:
        raise HTTPException(422, "区间至少需要容纳一个完整训练及检验窗口")
    return _job("walk", lambda: engine.walk_forward(*args, body.train_days, body.test_days), market_day=args[2])


@router.get("/rules/jobs/{job_id}")
def job_status(job_id: str):
    with _JOB_LOCK:
        if not job_id.startswith("rules-") or job_id not in kit.JOBS:
            raise HTTPException(404, "未找到规则中心作业")
        return dict(kit.JOBS[job_id])


@router.get("/rules/jobs/{job_id}/list", response_class=HTMLResponse)
def list_view(request: Request, job_id: str):
    job = job_status(job_id)
    if not job_id.startswith("rules-list-") or job["state"] != "done":
        raise HTTPException(404, "未找到名单")
    return kit.fragment(request, "rules_center.html", fragment=True, result=job["result"],
                        fields=engine.FIELDS, job_id=job_id)


@router.get("/rules/jobs/{job_id}/export")
def export(job_id: str):
    job = job_status(job_id)
    if not job_id.startswith("rules-list-") or job["state"] != "done":
        raise HTTPException(404, "未找到名单")
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    fields = ["code", "name", *engine.FIELDS, "profit_years", "score", "pe_quantile"]
    writer.writerow(["股票代码", "名称", *(engine.FIELDS.values()), "连续盈利年数", "综合名次", "PE 分位"])
    for row in job["result"]["rows"]:
        values = [row.get(key) for key in fields]
        writer.writerow(values)
    return Response(buffer.getvalue().encode("utf-8-sig"), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="rule-selection.csv"'})


@router.get("/rules/reports/{report_id}")
def report(report_id: str):
    result = engine.get_report(report_id) if engine.REPORT_DB.exists() else None
    if result is None:
        raise HTTPException(404, "未找到回测报告")
    return result
