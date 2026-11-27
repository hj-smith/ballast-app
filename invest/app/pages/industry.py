"""宏观与行业全景台（/industry）：
- 页签 1 · 宏观利率与跨资产温度计（默认首屏）：4 大宏观 KPI + 中债国债收益率曲线（当前/1年前/3年前）+ 21 国内期货主连 & 16 全球跨资产 ETF 多周期强弱热力表
- 页签 2 · 31 个申万一级行业全景矩阵：ECharts 行业象限散点图 + 可排序/按风格筛选的 31 行业矩阵 + 展开行业龙头直链 /stock/{code}
- 页签 3 · 重点产业链利润池与卡脖子图谱：5 条中国核心高价值产业链上中下游图谱、利润分配重心、卡脖子分与真实本地估值财务明细 + 个股供应链透视与台账维护
- 页签 4 · 龙头传导雷达（B2）：5 条核心产业链 & 31 申万行业当日龙头异动→滞涨二线传导雷达（对接 A1 排雷护盾）+ B2-1 纯统计溢出与 B2-2 轻量化 GNN vs 无图 MLP 同场公平对决档案

数据全部来自本机 std（国债曲线、21 期货主连、全市场日线、财报、公司行动、申万一级映射）、业务库与 B2 实证档案，
计算走 macro_radar / kit 内存缓存，确保响应迅速、零 NaN。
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
from invest.modules.research import chain_gnn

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


_B2_MODEL_ORDER = [
    ("baseline_ridge", "Ridge 线性基线（无图）"),
    ("baseline_mlp", "Residual-MLP（同结构无图基准）"),
    ("gnn_graphsage_pit", "GraphSAGE-PIT（动态残差图）"),
    ("gnn_resgat_pit", "ResGAT-PIT（动态残差图）"),
    ("gnn_resgat_fused", "ResGAT-Fused（动态图+行业+产业链）"),
]


def _load_b2_research() -> dict:
    """只读加载 B2 产业链传导与轻量化 GNN 实证档案（随文件 mtime 自动刷新内存缓存）。"""
    path = chain_gnn.MODEL_JSON_PATH
    mtime = path.stat().st_mtime

    def _read():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return macro_radar.clean_json_data(raw)

    return kit.cached(("b2_chain_gnn_research", mtime), 1800, _read)


def _format_gnn_horizon(h_data: dict) -> dict:
    models_raw = h_data.get("models") or {}
    inc_raw = h_data.get("gnn_vs_mlp_pure_increment") or {}
    rows = []
    for mkey, short_name in _B2_MODEL_ORDER:
        mv = models_raw.get(mkey)
        if not mv:
            continue
        inc = inc_raw.get(mkey)
        ic_m = mv.get("ic_metrics") or {}
        f1 = mv.get("fee_1x") or {}
        f2 = mv.get("fee_2x") or {}
        rows.append({
            "key": mkey,
            "short_name": short_name,
            "label": mv.get("label") or short_name,
            "is_mlp_baseline": mkey == "baseline_mlp",
            "is_gnn": mkey.startswith("gnn_"),
            "params": mv.get("params"),
            "mean_ic": ic_m.get("mean_rank_ic_risk_adj"),
            "mean_ic_raw": ic_m.get("mean_rank_ic_raw_ret"),
            "ic_tstat": ic_m.get("ic_tstat"),
            "ann_icir": ic_m.get("ann_icir"),
            "pos_ic_rate": ic_m.get("pos_ic_rate"),
            "n_months": ic_m.get("n_months"),
            "ann_one_way_turnover": mv.get("ann_one_way_turnover"),
            "cagr_1x": f1.get("cagr"),
            "sharpe_1x": f1.get("sharpe"),
            "max_dd_1x": f1.get("max_dd"),
            "oos_cagr_1x": f1.get("oos_2021_2026_cagr"),
            "oos_sharpe_1x": f1.get("oos_2021_2026_sharpe"),
            "oos_max_dd_1x": f1.get("oos_2021_2026_max_dd"),
            "cagr_2x": f2.get("cagr"),
            "sharpe_2x": f2.get("sharpe"),
            "max_dd_2x": f2.get("max_dd"),
            "delta_ic_vs_mlp": inc.get("delta_mean_ic") if inc else None,
            "paired_tstat": inc.get("paired_tstat") if inc else None,
            "paired_pvalue": inc.get("paired_pvalue") if inc else None,
            "delta_sharpe_1x": inc.get("delta_sharpe_1x") if inc else None,
            "delta_sharpe_2x": inc.get("delta_sharpe_2x") if inc else None,
            "pred_corr_with_mlp": inc.get("pred_corr_with_mlp") if inc else None,
        })
    return {
        "oos_window": h_data.get("oos_window"),
        "benchmark_hs300": h_data.get("benchmark_hs300") or {},
        "models": rows,
        "gnn_vs_mlp_pure_increment": inc_raw,
        "five_core_blend_85_15": h_data.get("five_core_blend_85_15") or {},
    }


def _load_chain_spillover(as_of_day: str | None = None, refresh: bool = False) -> dict:
    """整合 B2 实证档案与当日实时龙头传导雷达（零硬编码，严格清洗 NaN/Inf）。

    当未指定历史日期且未强制刷新时，若实证 JSON 内自带的当日实时雷达截点已同步至最新交易日，
    直接毫秒级复用；进入新交易日或指定 as_of / refresh=True 时自动调用
    chain_gnn.compute_live_chain_spillover 实时重算并写入进程缓存。
    """
    from invest.modules.backtest.multi_year import _latest_market_date

    research = _load_b2_research()
    latest_day = _latest_market_date()
    target_day = as_of_day or latest_day
    cached_live = research.get("live_chain_spillover_radar")

    if (
        not refresh
        and isinstance(cached_live, dict)
        and cached_live.get("as_of_day") == target_day
        and cached_live.get("core_chains_radar")
    ):
        live = cached_live
    else:
        live = kit.cached(
            ("b2_live_chain_spillover", target_day),
            1800,
            lambda: chain_gnn.compute_live_chain_spillover(as_of_day=as_of_day),
        )

    b2_1 = research.get("b2_1_statistical_spillover") or {}
    ic_q = b2_1.get("ic_and_quintiles") or {}
    core_es_raw = b2_1.get("core_5_chains_event_study") or {}

    core_es_list = []
    for cid, cobj in core_es_raw.items():
        hz = cobj.get("horizons") or {}
        h5, h10, h20 = hz.get("5D") or {}, hz.get("10D") or {}, hz.get("20D") or {}
        core_es_list.append({
            "chain_id": cid,
            "name": cobj.get("name") or cid,
            "covered_stocks": cobj.get("covered_stocks"),
            "n_signals": h20.get("n_signals") or h5.get("n_signals"),
            "excess_5d": h5.get("mean_excess_vs_hs300"),
            "win_5d": h5.get("win_rate_vs_hs300"),
            "excess_10d": h10.get("mean_excess_vs_hs300"),
            "win_10d": h10.get("win_rate_vs_hs300"),
            "excess_20d": h20.get("mean_excess_vs_hs300"),
            "win_20d": h20.get("win_rate_vs_hs300"),
        })
    core_es_list.sort(key=lambda x: -(x["excess_20d"] if x["excess_20d"] is not None else -9.0))
    core_es_map = {x["chain_id"]: x for x in core_es_list}

    # 为实时核心产业链雷达补充各自历史实证 20D 超额，便于卡片直观对照
    live_core_chains = []
    for item in live.get("core_chains_radar") or []:
        es = core_es_map.get(item.get("chain_id")) or {}
        live_core_chains.append({
            **item,
            "hist_excess_20d": es.get("excess_20d"),
            "hist_win_20d": es.get("win_20d"),
            "hist_n_signals": es.get("n_signals"),
        })

    b2_2_raw = research.get("b2_2_gnn_vs_mlp") or {}
    hz_raw = b2_2_raw.get("horizons") or {}
    hz_60 = _format_gnn_horizon(hz_raw.get("60d") or {})
    hz_20 = _format_gnn_horizon(hz_raw.get("20d") or {})

    inc_60_deltas = [
        v["delta_mean_ic"] for v in (hz_60.get("gnn_vs_mlp_pure_increment") or {}).values()
        if v.get("delta_mean_ic") is not None
    ]
    inc_20_deltas = [
        v["delta_mean_ic"] for v in (hz_20.get("gnn_vs_mlp_pure_increment") or {}).values()
        if v.get("delta_mean_ic") is not None
    ]

    orth_5d = ((ic_q.get("L5_H5") or {}).get("corr_graph_leader_orth")) or {}
    orth_10d = ((ic_q.get("L10_H10") or {}).get("corr_graph_leader_orth")) or {}
    gap_5d = ((ic_q.get("L5_H5") or {}).get("corr_graph_gap")) or {}
    pos_chains = [x for x in core_es_list if (x.get("excess_20d") or 0) > 0]

    highlights = {
        "orth_5d": orth_5d,
        "orth_10d": orth_10d,
        "gap_5d": gap_5d,
        "core_5_positive_count": len(pos_chains),
        "core_5_total_count": len(core_es_list),
        "core_5_best": core_es_list[0] if core_es_list else None,
        "gnn_60d_delta_ic_best": max(inc_60_deltas) if inc_60_deltas else None,
        "gnn_60d_delta_ic_worst": min(inc_60_deltas) if inc_60_deltas else None,
        "gnn_20d_delta_ic_best": max(inc_20_deltas) if inc_20_deltas else None,
        "gnn_20d_delta_ic_worst": min(inc_20_deltas) if inc_20_deltas else None,
    }

    return macro_radar.clean_json_data({
        "research_meta": {
            "schema_version": research.get("schema_version"),
            "generated_at": research.get("generated_at"),
            "data_cutoff": research.get("data_cutoff"),
            "graph_sources": research.get("graph_sources") or {},
            "verdict": research.get("verdict") or {},
        },
        "highlights": highlights,
        "live": {
            **live,
            "core_chains_radar": live_core_chains,
        },
        "b2_1": {
            "graph_topology_summary": b2_1.get("graph_topology_summary") or {},
            "ic_and_quintiles": ic_q,
            "core_5_chains_event_study": core_es_list,
        },
        "b2_2": {
            "training_meta": b2_2_raw.get("training_meta") or {},
            "horizons": {"60d": hz_60, "20d": hz_20},
        },
    })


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
    if tab not in ("macro", "sw", "chains", "spillover"):
        tab = "macro"

    macro, sw_matrix, spillover = analytics.gather(
        macro_radar.macro_overview,
        macro_radar.sw_industry_matrix,
        _load_chain_spillover,
    )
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
        spillover=spillover,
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
        spillover_json=_json(spillover),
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


@router.get("/api/industry/chain-spillover")
def chain_spillover_api(as_of: str = "", refresh: bool = False):
    target = as_of.strip() or None
    return JSONResponse(macro_radar.clean_json_data(_load_chain_spillover(as_of_day=target, refresh=refresh)))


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
