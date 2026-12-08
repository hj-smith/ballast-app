"""VAL-3：历史可见市场参数、后复权回归 β 与折现率输入。"""
from __future__ import annotations

import json
from datetime import date, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd

from invest.modules.data import get_security, load_daily, resolve
from invest.modules.data.index_bars import load_index_daily
from invest.modules.data.rates import _as_of, treasury_yield
from invest.modules.screening import ex_date_factors, load_actions
from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.runtime.paths import RAW_ROOT
from .models import cost_of_equity
from .result import OperatorResult

DEFAULT_PARAMS = {"benchmark": "000300", "freq": "W", "window": 104,
                  "blume_weight": Decimal("0.67"), "blume_anchor_weight": Decimal("0.33")}


def _regression_returns(security_id, as_of, params, actions=None):
    instant = _as_of(as_of)
    end = instant.astimezone(timezone(timedelta(hours=8))).date()
    start = max(date(2015, 1, 1), end - timedelta(days=params["window"] *
                (9 if params["freq"] == "W" else 3) + 60))
    bars = load_daily(security_id, start, end)
    benchmark = load_index_daily(params["benchmark"], start, end)
    if bars.empty or benchmark.empty:
        return pd.DataFrame(columns=["stock", "benchmark"])
    bars = bars[bars.trading_date.map(lambda d: session_close_utc("SSE", d) <= instant)].copy()
    benchmark = benchmark[benchmark.available_at <= instant].copy()
    if bars.empty or benchmark.empty:
        return pd.DataFrame(columns=["stock", "benchmark"])
    if actions is None:
        actions = load_actions(start, end)
    mine = actions.get(security_id)
    if mine is not None:
        # 除权日已到且公告在当时可见；未知公告时点的不纳入历史计算。
        mine = mine[mine.available_at.notna() & (mine.available_at <= instant)]
    closes = bars.close.to_numpy(dtype=float)
    steps = np.ones(len(bars))
    for factor in ex_date_factors(bars.trading_date.tolist(), closes, mine):
        steps[factor["position"]] *= factor["price_k"]
    adjusted = closes * np.cumprod(steps)
    stock = pd.Series(adjusted, index=pd.DatetimeIndex(bars.trading_date))
    stock = stock[bars.volume.to_numpy(dtype=float) > 0]
    market = pd.Series(benchmark.close.to_numpy(dtype=float),
                       index=pd.DatetimeIndex(benchmark.trading_date))
    if params["freq"] == "W":
        # 用交易日历判定每周是否结束，周内截至 as_of 的半周不混入周回归。
        calendar = pd.Series(trading_days_between("SSE", start, end + timedelta(days=7)))
        calendar.index = pd.DatetimeIndex(calendar)
        week_ends = calendar.resample("W-FRI").last().dropna()
        complete = week_ends[week_ends.map(lambda d: session_close_utc("SSE", d) <= instant)].index
        stock = stock.resample("W-FRI").last().reindex(complete)
        market = market.resample("W-FRI").last().reindex(complete)
    else:
        days = pd.DatetimeIndex(trading_days_between("SSE", start, end))
        days = days[[session_close_utc("SSE", d.date()) <= instant for d in days]]
        stock, market = stock.reindex(days), market.reindex(days)
    prices = pd.DataFrame({"stock": stock, "benchmark": market})
    if params["freq"] == "W":
        prices.index = pd.DatetimeIndex(week_ends.reindex(complete))
    # 不填停牌周为零；停牌后首周缺少相邻周价格，也不冒充一周收益。
    return prices.pct_change(fill_method=None).tail(params["window"]).dropna()


def _beta(security_id, as_of, params, actions=None):
    returns = _regression_returns(security_id, as_of, params, actions)
    n = len(returns)
    out = OperatorResult(None, "RATIO", assumptions=dict(params),
                         formula="β=Cov(股票后复权收益,价格指数收益)/Var(价格指数收益)",
                         input_refs={"security_id": security_id, "as_of": as_of},
                         sources={"stock": "std/daily_bars", "actions": "load_actions+ex_date_factors",
                                  "benchmark": f"std/index_daily/{params['benchmark']}"},
                         intermediates={"n": n, "returns": returns})
    if n < 52:
        out.status, out.reason = "MISSING_INPUT", "可交易周数不足"
        return out
    x, y = returns.benchmark.to_numpy(), returns.stock.to_numpy()
    xc, yc = x - x.mean(), y - y.mean()
    sxx = np.dot(xc, xc)
    slope = np.dot(xc, yc) / sxx
    intercept = y.mean() - slope * x.mean()
    residual = y - (intercept + slope * x)
    sse, syy = np.dot(residual, residual), np.dot(yc, yc)
    out.value = Decimal(str(slope))
    out.intermediates.update({"r_squared": float(1 - sse / syy), "intercept": float(intercept),
                              "standard_error": float(np.sqrt(sse / (n - 2) / sxx)),
                              "start": returns.index[0].date(), "end": returns.index[-1].date(),
                              "blume": Decimal(str(params["blume_weight"])) * out.value
                              + Decimal(str(params["blume_anchor_weight"]))})
    return out


def beta(security_id, as_of, benchmark="000300", freq="W", window=104):
    params = {**DEFAULT_PARAMS, "benchmark": benchmark, "freq": freq, "window": window}
    return _beta(security_id, as_of, params)


def _industry_members(sw_l1):
    candidates = []
    for path in (RAW_ROOT / "sw" / "index_level_1_cons").rglob("*.parquet"):
        metadata = json.loads(path.with_suffix(path.suffix + ".meta.json").read_text(encoding="utf-8"))
        if metadata["params"]["symbol"] == sw_l1:
            candidates.append((metadata["fetched_at"], path))
    snapshot_at, path = max(candidates)
    return pd.read_parquet(path), snapshot_at, path


def _industry_beta(sw_l1, as_of, params):
    members, snapshot_at, raw_ref = _industry_members(sw_l1)
    end = _as_of(as_of).date()
    actions = load_actions(date(2015, 1, 1), end)
    values, details = [], []
    for code in members["证券代码"].astype(str).str.zfill(6):
        exchange = "SSE" if code.startswith("6") else ("BSE" if code.startswith(("4", "8", "92")) else "SZSE")
        security_id = resolve(exchange, code, pd.Timestamp(snapshot_at).date())
        result = _beta(security_id, as_of, params, actions)
        details.append({"security_id": security_id, "code": code, "status": result.status,
                        "beta": result.value, "n": result.intermediates["n"]})
        if result.value is not None:
            values.append(result.value)
    out = OperatorResult(None, "RATIO", assumptions={**params, "membership": "当前官方快照，不是历史成分",
        "corporate_actions": "今晚全市场回补前，行业β仅为机器跑通证据"},
        sources={"raw_ref": str(raw_ref), "snapshot_at": snapshot_at},
        input_refs={"sw_l1": sw_l1, "as_of": as_of},
        intermediates={"constituent_count": len(members), "valid_count": len(values), "members": details},
        formula="行业β=当前申万一级成分个股回归β的中位数")
    if values:
        ordered = sorted(values)
        middle = len(ordered) // 2
        out.value = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    else:
        out.status, out.reason = "MISSING_INPUT", "成分股无有效回归β"
    return out


def industry_beta(sw_l1, as_of):
    return _industry_beta(sw_l1, as_of, dict(DEFAULT_PARAMS))


def _security_industry(security_id, as_of):
    code = get_security(security_id, _as_of(as_of).date())["code"]
    snapshots = {}
    for path in (RAW_ROOT / "sw" / "index_level_1_cons").rglob("*.parquet"):
        metadata = json.loads(path.with_suffix(path.suffix + ".meta.json").read_text(encoding="utf-8"))
        symbol = metadata["params"]["symbol"]
        if symbol not in snapshots or metadata["fetched_at"] > snapshots[symbol][0]:
            snapshots[symbol] = metadata["fetched_at"], path
    for symbol, (_, path) in snapshots.items():
        if code in set(pd.read_parquet(path)["证券代码"].astype(str).str.zfill(6)):
            return symbol
    return None


def discount_inputs(security_id, as_of, beta_choice="ONE", params=None):
    from invest.modules.data.erp import equity_risk_premium

    settings = {**DEFAULT_PARAMS, **(params or {})}
    treasury, erp = treasury_yield(as_of), equity_risk_premium(as_of)
    regression = _beta(security_id, as_of, settings)
    sw_l1 = settings.get("sw_l1") or _security_industry(security_id, as_of)
    industry = (_industry_beta(sw_l1, as_of, settings) if sw_l1 else
                OperatorResult(None, "RATIO", status="MISSING_INPUT", reason="无当前申万一级成分归属"))
    choices = {"ONE": Decimal(1), "REGRESSION": regression.value, "INDUSTRY": industry.value}
    # 行业使用当前快照；历史估值不能借用未来才可见的成分归属。
    if industry.sources.get("snapshot_at") and pd.Timestamp(industry.sources["snapshot_at"]) > _as_of(as_of):
        choices["INDUSTRY"] = None
    anchor = settings.get("erp_anchor")
    erp_used = Decimal(str(anchor)) if anchor is not None else erp["value"]
    scenarios = {key: cost_of_equity(treasury["value"], value, erp_used)
                 for key, value in choices.items()}
    out = scenarios[beta_choice]
    out.intermediates.update({"treasury": treasury, "erp": erp, "regression": regression,
                              "industry": industry, "coe_scenarios": {k: v.value for k, v in scenarios.items()}})
    out.assumptions.update({"params": settings, "requested_params": params, "beta_choice": beta_choice,
                            "beta_used": "原始回归斜率；Blume另列，不用于主值",
                            "erp_notes": erp["notes"],
                            "erp_used": erp_used, "erp_basis": "A股股权风险溢价中枢" if anchor is not None else "Damodaran 中国总ERP"})
    out.sources.update({"treasury": treasury, "erp": erp, "industry": industry.sources})
    return out
