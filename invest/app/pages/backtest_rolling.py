"""多年度滚动规则回测插件路由：提供 `/api/backtest/multi-year` 与模板全局上下文加载器。

遵循插件自动挂载机制（`NAV = []`，不改 `server.py`、不重复追加侧栏菜单），
通过向 `server.templates.env.globals` 注册 `load_multi_year_backtest`，
使 `/backtest` 首次打开即可服务端直出全量 11 年多策略多年度上下文并无缝驱动 ECharts 交互。
"""
from __future__ import annotations

from fastapi import APIRouter

from invest.modules.backtest import multi_year

router = APIRouter()
NAV: list[dict] = []


def build_backtest_context() -> dict:
    """构建 `/backtest` 服务端首屏渲染所需的轻量摘要上下文（日频曲线由前端异步拉取 `/api/backtest/multi-year`）。"""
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
    }


def _register_template_globals() -> None:
    from invest.app import server
    server.templates.env.globals["load_multi_year_backtest"] = build_backtest_context
    server.templates.env.globals["load_clean_11y_metrics"] = multi_year.load_clean_11y_metrics
    server.templates.env.globals["load_clean_3y_evidence"] = multi_year.load_clean_3y_evidence


_register_template_globals()


@router.get("/api/backtest/multi-year")
def api_backtest_multi_year(
    start: str = "",
    end: str = "",
    group: str = "",
    include_nav: bool = True,
):
    """返回全量多年度滚动回测净值曲线、区间实时绩效指标（rf=2.0%）及 2015–2026 年度拆分。"""
    return multi_year.query_multi_year(
        start=start.strip() or None,
        end=end.strip() or None,
        group=group.strip() or None,
        include_nav=include_nav,
    )


@router.get("/api/backtest/multi-year/summary")
def api_backtest_multi_year_summary(start: str = "", end: str = "", group: str = ""):
    """返回不含日频净值数组的轻量指标与年度拆分摘要。"""
    return multi_year.query_multi_year(
        start=start.strip() or None,
        end=end.strip() or None,
        group=group.strip() or None,
        include_nav=False,
    )


@router.post("/api/backtest/recompute")
def api_backtest_recompute():
    """用最新干净财务、日线与复权 ETF 数据全量重算 11 年规则与跨资产指标并落盘。"""
    payload = multi_year.recompute_clean_11y(save=True)
    clean_metrics = multi_year.load_clean_11y_metrics(rebuild_if_missing=False)
    return {
        "status": "ok",
        "computed_at": clean_metrics.get("computed_at", payload["meta"].get("generated_at", "")),
        "data_cutoff": clean_metrics.get("data_cutoff", payload["meta"].get("end_date", "")),
        "strategy_count": payload["meta"].get("strategy_count", 0),
        "comparison": clean_metrics.get("comparison", []),
    }
