"""多年度滚动规则回测插件路由：提供 `/api/backtest/multi-year` 与模板全局上下文加载器。

遵循插件自动挂载机制（`NAV = []`，不改 `server.py`、不重复追加侧栏菜单），
通过向 `server.templates.env.globals` 注册 `load_multi_year_backtest`，
使 `/backtest` 首次打开即可服务端直出全量 11 年多策略多年度上下文并无缝驱动 ECharts 交互。
"""
from __future__ import annotations

from gzip import compress
from hashlib import sha256
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse

from invest.app import kit
from invest.modules.allocation.engine import DEFAULT_SCHEME
from invest.modules.allocation.fund_portfolios import tier

from invest.modules.backtest import fund_study, multi_year

router = APIRouter()
NAV: list[dict] = []


def _backtest_sig():
    return multi_year.backtest_cache_sig()


def build_backtest_context() -> dict:
    """构建 `/backtest` 服务端首屏渲染所需的轻量摘要上下文（日频曲线由前端异步拉取 `/api/backtest/multi-year`）。"""
    sig = (*_backtest_sig(), kit.file_sig(fund_study.SUMMARY), kit.file_sig(fund_study.INTRADAY),
           kit.file_sig(fund_study.ALTERNATIVES), kit.file_sig(fund_study.FOCUS),
           kit.file_sig(fund_study.PEERS), kit.file_sig(fund_study.ORDERS), kit.file_sig(fund_study.MARKET),
           kit.file_sig(fund_study.SHARED), kit.file_sig(fund_study.WEIGHTED), kit.file_sig(fund_study.MATCHED),
           kit.file_sig(fund_study.ROTATION), kit.file_sig(fund_study.MAINLINE), kit.file_sig(fund_study.V2_FAMILY),
           kit.file_sig(fund_study.HIGH52), kit.file_sig(fund_study.R124_STUDY))
    return kit.cached_sig("backtest-context-20y", sig, _build_context) if sig[0] else _build_context()


def _build_context() -> dict:
    payload = multi_year.load_multi_year_data()
    strategies = payload["strategies"]
    summary_rows = [
        {k: v for k, v in st.items() if k != "nav"}
        for st in strategies
    ]
    classic_cost_rows = [
        {
            "id": st["id"],
            "name": st["name"],
            "short": st["short"],
            **st["cost_breakdown"],
        }
        for st in summary_rows
        if st.get("cost_breakdown")
    ]
    return {
        "meta": payload["meta"],
        "years": payload["meta"]["years"],
        "groups": payload["meta"]["groups"],
        "strategies": summary_rows,
        "classic_cost_rows": classic_cost_rows,
        "fund_study": fund_study.load(),
        "allocation_default": DEFAULT_SCHEME,
    }


def _register_template_globals() -> None:
    from invest.app import server
    server.templates.env.globals["load_multi_year_backtest"] = build_backtest_context
    server.templates.env.globals["load_clean_11y_metrics"] = multi_year.load_clean_11y_metrics
    server.templates.env.globals["load_clean_3y_evidence"] = multi_year.load_clean_3y_evidence


_register_template_globals()


def default_curve_response(capital: float = 1000000) -> tuple[bytes, bytes, str]:
    def build():
        body = JSONResponse(multi_year.query_multi_year(capital=capital)).body
        return body, compress(body, compresslevel=5, mtime=0), f'W/"{sha256(body).hexdigest()}"'

    sig = _backtest_sig()
    return kit.cached_sig(("backtest-default-json-20y", tier(capital)), sig, build) if sig[0] else build()


@router.get("/api/backtest/multi-year")
def api_backtest_multi_year(
    request: Request,
    start: str = "",
    end: str = "",
    group: str = "",
    include_nav: bool = True,
    capital: Annotated[float, Query(ge=0, allow_inf_nan=False)] = 1000000,
):
    """返回全量多年度滚动回测净值曲线、区间实时绩效指标（rf=2.0%）及 2015–2026 年度拆分。"""
    if include_nav and not any(s.strip() for s in (start, end, group)):
        body, compressed, etag = default_curve_response(capital)
        headers = {"ETag": etag, "Cache-Control": "private, max-age=60", "Vary": "Accept-Encoding"}
        tags = request.headers.get("if-none-match", "").split(",")
        if any(tag.strip().removeprefix("W/") in ("*", etag[2:]) for tag in tags):
            return Response(status_code=304, headers=headers)
        if "gzip" in request.headers.get("accept-encoding", ""):
            headers["Content-Encoding"] = "gzip"
            body = compressed
        return Response(body, media_type="application/json", headers=headers)
    return multi_year.query_multi_year(
        start=start.strip() or None,
        end=end.strip() or None,
        group=group.strip() or None,
        include_nav=include_nav,
        capital=capital,
    )


@router.get("/api/backtest/multi-year/summary")
def api_backtest_multi_year_summary(start: str = "", end: str = "", group: str = "",
                                   capital: Annotated[float, Query(ge=0, allow_inf_nan=False)] = 1000000):
    """返回不含日频净值数组的轻量指标与年度拆分摘要。"""
    return multi_year.query_multi_year(
        start=start.strip() or None,
        end=end.strip() or None,
        group=group.strip() or None,
        include_nav=False,
        capital=capital,
    )


@router.post("/api/backtest/recompute")
def api_backtest_recompute():
    """用最新干净财务、日线与复权 ETF 数据全量重算 11 年与 20.8 年规则及跨资产曲线并落盘。"""
    from invest.modules.backtest import long_horizon

    payload = multi_year.recompute_clean_11y(save=True)
    if long_horizon.LONG_ASSETS_PATH.is_file():
        long_horizon.build_long_horizon_20y(save=True)
    clean_metrics = multi_year.load_clean_11y_metrics(rebuild_if_missing=False)
    return {
        "status": "ok",
        "computed_at": clean_metrics.get("computed_at", payload["meta"].get("generated_at", "")),
        "data_cutoff": clean_metrics.get("data_cutoff", payload["meta"].get("end_date", "")),
        "strategy_count": payload["meta"].get("strategy_count", 0),
        "comparison": clean_metrics.get("comparison", []),
    }
