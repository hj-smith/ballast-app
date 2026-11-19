"""行业与宏观页（IND-1）：06-01 股权风险溢价、06-02 市场热力图、06-03 题材轮动、
06-04 产业链价值量/利润池/卡脖子、03-06 供应链上下游透视、06-05 景气指标、06-06 情绪温度计。

数据全部来自本机 std（日线、证券主数据、指数、国债、财报）与 `数据/业务.sqlite` 的行业台账；
大计算走 kit.cached(600)，首屏只做读表与渲染。
"""
from __future__ import annotations

import json
import math
from datetime import date

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from invest.app import kit
from invest.modules.industry import analytics, store

router = APIRouter()
NAV = [dict(group="研究", title="行业与宏观", path="/industry", section="industry", order=30,
            icon='<path d="M2 13V9M6 13V5M10 13V8M14 13V3"/>')]

INDUSTRY_ID = "photoresist"


def _json(value) -> str:
    """图表数据直接内联到页面：日期转字符串、NaN 转 null（JSON 里不允许 NaN）。"""
    def clean(item):
        if isinstance(item, float):
            return item if math.isfinite(item) else None
        if isinstance(item, dict):
            return {str(key): clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        if hasattr(item, "isoformat"):
            return item.isoformat()
        return item
    return json.dumps(clean(value), ensure_ascii=False)


def _redirect(path: str = "/industry", **params) -> RedirectResponse:
    anchor = params.pop("anchor", "")
    return RedirectResponse(kit.page_url(path, **params) + (f"#{anchor}" if anchor else ""), status_code=303)


def _decode(upload: UploadFile) -> str:
    return upload.file.read().decode("utf-8-sig", "replace")


def _prosperity_series(metrics: list[dict]) -> dict:
    """同一指标的不同口径各自一条线：{metric_name: {series: [{basis, points:[[as_of, value]]}]}}。"""
    output: dict[str, dict] = {}
    for row in metrics:
        target = output.setdefault(row["metric_name"], {"unit": row["unit"], "lines": {}})
        line = target["lines"].setdefault(row["basis"], [])
        line.append([row["as_of"], row["value"]])
    for item in output.values():
        item["lines"] = [{"basis": basis, "points": sorted(points)} for basis, points in item["lines"].items()]
    return output


@router.get("/industry", response_class=HTMLResponse)
def industry_page(request: Request, account: str = "", industry_id: str = INDUSTRY_ID,
                  code: str = "", msg: str = "", error: str = ""):
    store.init_schema()
    industries = store.industries()
    selected = industry_id if any(item["industry_id"] == industry_id for item in industries) else (
        industries[0]["industry_id"] if industries else INDUSTRY_ID)
    # 全市场日线只扫一次（后面热力图/情绪/题材共用这份缓存），其余重计算并行
    analytics.market_frame()
    erp, heatmap, sentiment, themes, chain = analytics.gather(
        analytics.erp_panel, lambda: analytics.market_heatmap(250),
        analytics.market_sentiment, analytics.theme_rotation,
        lambda: analytics.chain_view(selected))
    matrix = analytics.chain_matrix(selected)
    prosperity = analytics.ensure_prosperity_seed()
    return kit.page(request, "industry.html", account or None,
                    erp=erp, heatmap=heatmap, sentiment=sentiment, themes=themes,
                    theme_pool=store.themes(), industries=industries, selected_industry=selected,
                    chain=chain, matrix=matrix,
                    splc=analytics.splc(code) if code.strip() else None, splc_code=code.strip(),
                    prosperity=prosperity, dim_names=analytics.DIM_NAMES,
                    weights=analytics.CHOKE_WEIGHTS, msg=msg, error=error, today=date.today(),
                    erp_json=_json(erp["series"]), heatmap_json=_json(heatmap["groups"]),
                    sentiment_json=_json(sentiment["series"]), sent_json=_json(sentiment["latest"]),
                    matrix_json=_json(matrix),
                    chain_json=_json([{k: node[k] for k in ("node_id", "name", "tier", "depth",
                                                            "status", "choke")}
                                      for node in chain["nodes"]]),
                    edge_json=_json(chain["edges"]),
                    prosperity_json=_json(_prosperity_series(prosperity)))


# ---------------------------------------------------------------- 06-03 题材池维护
@router.post("/industry/theme")
def add_theme(name: str = Form(...), note: str = Form("")):
    store.add_theme(name.strip(), note.strip())
    analytics.bump()
    return _redirect(msg=f"已新建题材「{name.strip()}」", anchor="themes")


@router.post("/industry/theme/member")
def add_theme_member(theme_id: str = Form(...), code: str = Form(...)):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="themes")
    store.add_theme_member(theme_id, sec["code"])
    analytics.bump()
    return _redirect(msg=f"已把 {sec['name']}（{sec['code']}）加入题材", anchor="themes")


@router.post("/industry/theme/remove")
def remove_theme_member(theme_id: str = Form(...), code: str = Form(...)):
    store.remove_theme_member(theme_id, code)
    analytics.bump()
    return _redirect(msg=f"已从题材移除 {code}", anchor="themes")


# ---------------------------------------------------------------- 06-04 产业链维护
@router.post("/industry/industry")
def add_industry(name: str = Form(...), note: str = Form("")):
    industry_id = store.add_industry(name.strip(), note.strip())
    analytics.bump()
    return _redirect(industry_id=industry_id, msg=f"已新建行业「{name.strip()}」", anchor="chain")


@router.post("/industry/node")
def add_node(industry_id: str = Form(...), name: str = Form(...), tier: str = Form("midstream"),
             depth: int = Form(1), status: str = Form(""), note: str = Form("")):
    store.add_node(industry_id, name.strip(), tier, int(depth), status, note.strip())
    analytics.bump()
    return _redirect(industry_id=industry_id, msg=f"已新增环节「{name.strip()}」", anchor="chain")


@router.post("/industry/company")
def add_company(node_id: str = Form(...), code: str = Form(...),
                revenue_share: str = Form(""), basis: str = Form(""), note: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="chain")
    share = float(revenue_share) if revenue_share.strip() else None
    node = store.node(node_id)
    store.add_company(sec["code"], node_id, share, basis, "用户录入", note)
    analytics.bump()
    return _redirect(industry_id=node["industry_id"] if node else INDUSTRY_ID,
                     msg=f"已把 {sec['name']}（{sec['code']}）挂到该环节", anchor="chain")


@router.post("/industry/edge")
def set_edge_cost(src: str = Form(...), dst: str = Form(...), cost_share: str = Form(""),
                  source: str = Form(""), share_basis: str = Form("招股书/年报营业成本构成")):
    value = float(cost_share) if cost_share.strip() else None
    store.set_edge_cost(src, dst, value, source.strip() or "用户录入", share_basis)
    analytics.bump()
    node = store.node(dst)
    return _redirect(industry_id=node["industry_id"] if node else INDUSTRY_ID,
                     msg="成本占比已更新" if value is not None else "已清空成本占比（记缺口）", anchor="chain")


# ---------------------------------------------------------------- 06-05 景气指标
@router.post("/industry/metric")
def add_metric(metric_name: str = Form(...), industry: str = Form(...), basis: str = Form(...),
               unit: str = Form(""), as_of: str = Form(...), value: str = Form(""),
               source: str = Form(""), note: str = Form("")):
    store.add_prosperity(metric_name.strip(), industry.strip(), basis.strip(), unit.strip(),
                         as_of.strip(), float(value) if value.strip() else None,
                         source.strip() or "用户录入", note.strip())
    analytics.bump()
    return _redirect(msg=f"已录入指标「{metric_name.strip()}」", anchor="prosperity")


@router.post("/industry/metric/import")
def import_metric(file: UploadFile = File(...)):
    count = store.import_prosperity_csv(_decode(file))
    analytics.bump()
    return _redirect(msg=f"已导入 {count} 条景气指标", anchor="prosperity")


# ---------------------------------------------------------------- 03-06 客户/供应商
@router.post("/industry/link")
def add_link(code: str = Form(...), counterparty_code: str = Form(""),
             counterparty_name: str = Form(...), relation: str = Form("customer"),
             ratio: str = Form(""), period: str = Form(...), source: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="splc")
    store.add_link(sec["code"], counterparty_code.strip(), counterparty_name.strip(), relation,
                   float(ratio) if ratio.strip() else None, period.strip(),
                   source.strip() or "用户录入")
    return _redirect(code=sec["code"], msg="已录入客户/供应商占比", anchor="splc")


@router.post("/industry/link/import")
def import_link(file: UploadFile = File(...)):
    count = store.import_links_csv(_decode(file))
    return _redirect(msg=f"已导入 {count} 条客户/供应商记录", anchor="splc")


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
