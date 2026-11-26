"""宏观与行业全景台（/industry）：
- 页签 1 · 宏观利率与跨资产温度计（默认首屏）：4 大宏观 KPI + 中债国债收益率曲线（当前/1年前/3年前）+ 21 国内期货主连 & 16 全球跨资产 ETF 多周期强弱热力表
- 页签 2 · 31 个申万一级行业全景矩阵：ECharts 行业象限散点图 + 可排序/按风格筛选的 31 行业矩阵 + 展开行业龙头直链 /stock/{code}
- 页签 3 · 重点产业链利润池与卡脖子图谱：5 条中国核心高价值产业链上中下游图谱、利润分配重心、卡脖子分与真实本地估值财务明细 + 个股供应链透视与台账维护

数据全部来自本机 std（国债曲线、21 期货主连、全市场日线、财报、公司行动、申万一级映射）与业务库，
计算走 macro_radar 内存+当日磁盘缓存，确保响应时间 < 3 秒、零 NaN。
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from invest.app import kit
from invest.modules.industry import analytics, macro_radar, store

router = APIRouter()
NAV = [dict(group="研究", title="行业与宏观", path="/industry", section="industry", order=30,
            icon='<path d="M2 13V9M6 13V5M10 13V8M14 13V3"/>')]

INDUSTRY_ID = "photoresist"
CHAIN_ORDER = ["photoresist", "ai_compute", "power_grid", "biopharma_cxo", "soe_dividend"]


def _json(value) -> str:
    """图表数据直接内联到页面：日期转字符串、NaN/Inf 转 null。"""
    return json.dumps(macro_radar.clean_json_data(value), ensure_ascii=False)


def _redirect(path: str = "/industry", **params) -> RedirectResponse:
    anchor = params.pop("anchor", "")
    return RedirectResponse(kit.page_url(path, **params) + (f"#{anchor}" if anchor else ""), status_code=303)


def _decode(upload: UploadFile) -> str:
    return upload.file.read().decode("utf-8-sig", "replace")


def _clean_source_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"调研\s*[A-Za-z0-9]+(?:《[^》]*》)?\s*(?:§[\d.]+)?", "", str(text))
    cleaned = re.sub(r"§[\d.]+", "", cleaned)
    cleaned = re.sub(r"^[，,、\s]+", "", cleaned).replace("，按", "，").strip()
    return cleaned or "本地示范产业链台账"


def _sanitize_chain(chain: dict) -> dict:
    if not chain:
        return chain
    ind = dict(chain.get("industry") or {})
    if "source" in ind:
        ind["source"] = _clean_source_text(ind.get("source"))
    edges = []
    for e in chain.get("edges") or ():
        item = dict(e)
        if "source" in item:
            item["source"] = _clean_source_text(item.get("source"))
        edges.append(item)
    nodes = []
    for n in chain.get("nodes") or ():
        item = dict(n)
        if "score_source" in item:
            item["score_source"] = _clean_source_text(item.get("score_source"))
        nodes.append(item)
    return {**chain, "industry": ind, "edges": edges, "nodes": nodes}


def _ordered_industries() -> list[dict]:
    items = store.industries()
    rank = {cid: i for i, cid in enumerate(CHAIN_ORDER)}
    items.sort(key=lambda x: (rank.get(x["industry_id"], 99), x.get("created_at", ""), x["industry_id"]))
    return items


@router.get("/industry", response_class=HTMLResponse)
def industry_page(request: Request, account: str = "", tab: str = "macro",
                  industry_id: str = "", code: str = "", msg: str = "", error: str = ""):
    store.init_schema()
    industries = _ordered_industries()
    if industry_id and any(item["industry_id"] == industry_id for item in industries):
        selected = industry_id
        if tab == "macro" and "tab" not in request.query_params:
            tab = "chains"
    else:
        selected = industries[0]["industry_id"] if industries else INDUSTRY_ID

    if code.strip() and "tab" not in request.query_params:
        tab = "chains"
    if tab not in ("macro", "sw", "chains"):
        tab = "macro"

    macro, sw_matrix = analytics.gather(macro_radar.macro_overview, macro_radar.sw_industry_matrix)
    chain = _sanitize_chain(analytics.chain_view(selected))
    matrix = analytics.chain_matrix(selected)
    splc = analytics.splc(code) if code.strip() else None

    return kit.page(
        request,
        "industry.html",
        account or None,
        active_tab=tab,
        macro=macro,
        sw=sw_matrix,
        industries=industries,
        selected_industry=selected,
        chain=chain,
        matrix=matrix,
        splc=splc,
        splc_code=code.strip(),
        dim_names=analytics.DIM_NAMES,
        weights=analytics.CHOKE_WEIGHTS,
        msg=msg,
        error=error,
        today=datetime.now(analytics.BJ).date(),
        macro_json=_json(macro),
        sw_json=_json(sw_matrix),
        chain_json=_json([
            {k: node[k] for k in ("node_id", "name", "tier", "depth", "status", "choke", "gross_margin", "profit_share")}
            for node in chain["nodes"]
        ]),
        edge_json=_json(chain["edges"]),
        matrix_json=_json(matrix),
    )


# ---------------------------------------------------------------- JSON API 接口
@router.get("/api/industry/macro")
def macro_api():
    return JSONResponse(macro_radar.macro_overview())


@router.get("/api/industry/sw-matrix")
def sw_matrix_api():
    return JSONResponse(macro_radar.sw_industry_matrix())


@router.get("/api/industry/chain/{industry_id}")
def chain_api(industry_id: str):
    store.init_schema()
    view = analytics.chain_view(industry_id)
    if not view.get("nodes"):
        return JSONResponse({"error": f"未找到产业链 {industry_id}"}, status_code=404)
    return JSONResponse(macro_radar.clean_json_data({
        "chain": view,
        "matrix": analytics.chain_matrix(industry_id),
    }))


# ---------------------------------------------------------------- 06-03 题材池维护（保留兼容）
@router.post("/industry/theme")
def add_theme(name: str = Form(...), note: str = Form("")):
    store.add_theme(name.strip(), note.strip())
    analytics.bump()
    return _redirect(tab="sw", msg=f"已新建题材「{name.strip()}」")


@router.post("/industry/theme/member")
def add_theme_member(theme_id: str = Form(...), code: str = Form(...)):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(tab="sw", error=f"证券主数据里没有「{code}」")
    store.add_theme_member(theme_id, sec["code"])
    analytics.bump()
    return _redirect(tab="sw", msg=f"已把 {sec['name']}（{sec['code']}）加入题材")


@router.post("/industry/theme/remove")
def remove_theme_member(theme_id: str = Form(...), code: str = Form(...)):
    store.remove_theme_member(theme_id, code)
    analytics.bump()
    return _redirect(tab="sw", msg=f"已从题材移除 {code}")


# ---------------------------------------------------------------- 06-04 产业链维护
@router.post("/industry/industry")
def add_industry(name: str = Form(...), note: str = Form("")):
    industry_id = store.add_industry(name.strip(), note.strip())
    analytics.bump()
    return _redirect(tab="chains", industry_id=industry_id, msg=f"已新建产业链「{name.strip()}」")


@router.post("/industry/node")
def add_node(industry_id: str = Form(...), name: str = Form(...), tier: str = Form("midstream"),
             depth: int = Form(1), status: str = Form(""), note: str = Form("")):
    store.add_node(industry_id, name.strip(), tier, int(depth), status, note.strip())
    analytics.bump()
    return _redirect(tab="chains", industry_id=industry_id, msg=f"已新增环节「{name.strip()}」")


@router.post("/industry/company")
def add_company(node_id: str = Form(...), code: str = Form(...),
                revenue_share: str = Form(""), basis: str = Form(""), note: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(tab="chains", error=f"证券主数据里没有「{code}」")
    share = float(revenue_share) if revenue_share.strip() else None
    node = store.node(node_id)
    store.add_company(sec["code"], node_id, share, basis, "用户录入", note)
    analytics.bump()
    return _redirect(tab="chains", industry_id=node["industry_id"] if node else INDUSTRY_ID,
                     msg=f"已把 {sec['name']}（{sec['code']}）挂到该环节")


@router.post("/industry/edge")
def set_edge_cost(src: str = Form(...), dst: str = Form(...), cost_share: str = Form(""),
                  source: str = Form(""), share_basis: str = Form("招股书/年报营业成本构成")):
    value = float(cost_share) if cost_share.strip() else None
    store.set_edge_cost(src, dst, value, source.strip() or "用户录入", share_basis)
    analytics.bump()
    node = store.node(dst)
    return _redirect(tab="chains", industry_id=node["industry_id"] if node else INDUSTRY_ID,
                     msg="成本占比已更新" if value is not None else "已清空成本占比（记缺口）")


# ---------------------------------------------------------------- 06-05 景气指标（保留兼容）
@router.post("/industry/metric")
def add_metric(metric_name: str = Form(...), industry: str = Form(...), basis: str = Form(...),
               unit: str = Form(""), as_of: str = Form(...), value: str = Form(""),
               source: str = Form(""), note: str = Form("")):
    store.add_prosperity(metric_name.strip(), industry.strip(), basis.strip(), unit.strip(),
                         as_of.strip(), float(value) if value.strip() else None,
                         source.strip() or "用户录入", note.strip())
    analytics.bump()
    return _redirect(tab="chains", msg=f"已录入指标「{metric_name.strip()}」")


@router.post("/industry/metric/import")
def import_metric(file: UploadFile = File(...)):
    count = store.import_prosperity_csv(_decode(file))
    analytics.bump()
    return _redirect(tab="chains", msg=f"已导入 {count} 条景气指标")


# ---------------------------------------------------------------- 03-06 客户/供应商
@router.post("/industry/link")
def add_link(code: str = Form(...), counterparty_code: str = Form(""),
             counterparty_name: str = Form(...), relation: str = Form("customer"),
             ratio: str = Form(""), period: str = Form(...), source: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(tab="chains", error=f"证券主数据里没有「{code}」", anchor="splc")
    store.add_link(sec["code"], counterparty_code.strip(), counterparty_name.strip(), relation,
                   float(ratio) if ratio.strip() else None, period.strip(),
                   source.strip() or "用户录入")
    return _redirect(tab="chains", code=sec["code"], msg="已录入客户/供应商占比", anchor="splc")


@router.post("/industry/link/import")
def import_link(file: UploadFile = File(...)):
    count = store.import_links_csv(_decode(file))
    return _redirect(tab="chains", msg=f"已导入 {count} 条客户/供应商记录", anchor="splc")


@router.get("/api/industry/splc/{code}")
def splc_api(code: str):
    data = analytics.splc(code)
    if data is None:
        return JSONResponse({"error": f"没找到 {code}"}, status_code=404)
    return JSONResponse({
        "security": {"code": data["security"]["code"], "name": data["security"]["name"]},
        "nodes": [item["node"]["name"] for item in data["nodes"]],
        "upstream": [{"node": item["node"]["name"], "companies": [c["code"] for c in item["companies"]]}
                     for item in data["upstream"]],
        "downstream": [{"node": item["node"]["name"], "companies": [c["code"] for c in item["companies"]]}
                       for item in data["downstream"]],
        "links": data["links"], "reverse": data["reverse"], "gaps": data["gaps"],
    })
