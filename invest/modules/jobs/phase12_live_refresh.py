"""第 1–2 期全部 6 个新策略模块（A1/A2/A3/B1/B2/B3）每日盘后轻量实时快照刷新。

设计纪律：
- 仅刷新 6 份模型 JSON 中的当日实时快照字段（A2 增量追加日频 ERP，同日补采可重算末行和对应的滚动 5 年分位）；
- 100% 完整保留既有 8–11 年历史回测段、对照表、曲线与 GNN 对决档案，绝不在 16:10 盘后重跑多年历史回测；
- 6 个模块完全容错隔离，记录每项耗时、最新 as_of、摘要与原文错误；
- 所有 JSON 写回均先清洗 NaN/Infinity、校验 allow_nan=False，再写同目录临时 .tmp 文件并 os.replace 原子替换。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from invest.modules.backtest import multi_year as my
from invest.modules.data import strategy_sources
from invest.modules.research import (
    cb_strategy,
    chain_gnn,
    dca_kelly,
    derivatives_hedging,
    erp_allocation,
    event_veto,
)

BJ = timezone(timedelta(hours=8))

MODULE_ORDER = ("A1", "A2", "A3", "B1", "B2", "B3")
MODULE_NAMES = {
    "A1": "事件驱动排雷盾与正向事件活池",
    "A2": "全市场 PIT ERP 估值温度计与动态权重",
    "A3": "免卖出定投与分数凯利风险预算快照",
    "B1": "单券可转债双低轮动与强赎/下修实时扫描",
    "B2": "产业链龙头-二线实时传导雷达",
    "B3": "期现贴水实时监控看板",
}


def _bj_now_iso() -> str:
    return datetime.now(BJ).isoformat(timespec="seconds")


def _bj_now_str() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def sanitize_json(obj: Any) -> Any:
    """递归清洗 NaN/Infinity 及 numpy/pandas 标量，确保严格符合 RFC 8259 JSON。"""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize_json(v) for v in obj.tolist()]
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any], *, compact: bool = False) -> None:
    """清洗 NaN/Infinity 后写临时 .tmp 文件再 os.replace 原子替换目标 JSON。"""
    cleaned = sanitize_json(payload)
    if compact:
        text = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    else:
        text = json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_existing_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"模型快照底座 JSON 不存在，无法增量刷新：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_target_day(day: date | str | None) -> str:
    latest_mkt = my._latest_market_date()
    if day is None:
        return latest_mkt
    req_str = day.isoformat() if isinstance(day, date) else str(day)[:10]
    return min(req_str, latest_mkt)


def _refresh_a1_from_veto(target_str: str, live_veto: dict[str, Any], veto_seconds: float) -> dict[str, Any]:
    """完成 A1 正向事件扫描并原子写回 phase1_a1_event_veto.json（保留 11 年回测段）。"""
    t0 = time.perf_counter()
    path = event_veto.MODEL_JSON_PATH
    payload = _load_existing_json(path)
    live_pos = event_veto.scan_live_positive_events(target_str, veto_shield=live_veto)

    payload["live_veto_shield"] = {
        "as_of_day": live_veto["as_of_day"],
        "total_active_a_shares": live_veto["total_active_a_shares"],
        "vetoed_count": live_veto["vetoed_count"],
        "veto_rate": live_veto["veto_rate"],
        "live_announcements_scanned": live_veto["live_announcements_scanned"],
        "by_rule_counts": live_veto["by_rule_counts"],
        "core_alpha_top_intercepts": live_veto["core_alpha_top_intercepts"],
        "sample_critical_top100": live_veto["vetoed_stocks"][:100],
        "vetoed_codes_all": [x["code"] for x in live_veto["vetoed_stocks"]],
    }
    payload["live_positive_events"] = live_pos
    payload["live_refreshed_at"] = _bj_now_iso()
    atomic_write_json(path, payload, compact=False)

    pos_seconds = time.perf_counter() - t0
    return {
        "module": "A1",
        "name": MODULE_NAMES["A1"],
        "ok": True,
        "status": "成功",
        "as_of": str(live_veto["as_of_day"]),
        "seconds": round(veto_seconds + pos_seconds, 2),
        "json_path": str(path),
        "summary": {
            "veto_seconds": round(veto_seconds, 2),
            "pos_seconds": round(pos_seconds, 2),
            "total_active_a_shares": live_veto["total_active_a_shares"],
            "vetoed_count": live_veto["vetoed_count"],
            "veto_rate": live_veto["veto_rate"],
            "positive_counts": live_pos.get("counts"),
        },
        "error": None,
    }


def _refresh_a2(target_str: str) -> dict[str, Any]:
    """追加新交易日，同日补采只重算末日，避免沿用前一日的国债收益率和指数估值。"""
    t0 = time.perf_counter()
    path = erp_allocation.ERP_MODEL_JSON_PATH
    payload = _load_existing_json(path)
    meta = payload.get("meta") or {}
    series = payload.get("erp_daily_series") or {}
    dates: list[str] = list(series.get("dates") or [])
    if not dates:
        raise ValueError("phase1_a2_erp_allocation.json 缺少 erp_daily_series.dates")

    old_cutoff = str(meta.get("data_cutoff") or dates[-1])
    last_series_date = dates[-1]
    if target_str < last_series_date:
        live_as_of = str((payload.get("live_erp_state") or {}).get("as_of") or old_cutoff)
        return {
            "module": "A2",
            "name": MODULE_NAMES["A2"],
            "ok": True,
            "status": "已是最新",
            "as_of": live_as_of,
            "seconds": round(time.perf_counter() - t0, 2),
            "json_path": str(path),
            "summary": {
                "action": "skip_up_to_date",
                "data_cutoff": old_cutoff,
                "appended_days": 0,
            },
            "error": None,
        }

    # 从最近截止日前 10 个自然日起步计算短窗口 PIT ERP 面板，保证股票池与国债/指数面板完整对齐
    inc_start = (date.fromisoformat(last_series_date) - timedelta(days=10)).isoformat()
    inc_panel = erp_allocation.build_pit_erp_panel(start=inc_start, end=target_str)
    replace_last = target_str == last_series_date
    if replace_last:
        new_panel = inc_panel.loc[inc_panel.index == pd.Timestamp(target_str)]
    else:
        new_panel = inc_panel.loc[(inc_panel.index > pd.Timestamp(last_series_date)) &
                                  (inc_panel.index <= pd.Timestamp(target_str))]

    if new_panel.empty:
        return {
            "module": "A2",
            "name": MODULE_NAMES["A2"],
            "ok": True,
            "status": "已是最新",
            "as_of": last_series_date,
            "seconds": round(time.perf_counter() - t0, 2),
            "json_path": str(path),
            "summary": {
                "action": "no_new_trading_day",
                "data_cutoff": old_cutoff,
                "appended_days": 0,
            },
            "error": None,
        }

    n_old = len(dates) - int(replace_last)
    new_dates = [d.strftime("%Y-%m-%d") for d in new_panel.index]
    _cf = erp_allocation._clean_float

    raw_col_specs: tuple[tuple[str, int | str], ...] = (
        ("valid_stock_count", "int"),
        ("mcap_ep", 6),
        ("mcap_ep_nonfin", 6),
        ("median_ep", 6),
        ("ew_ep", 6),
        ("hs300_ep", 6),
        ("zz500_ep", 6),
        ("hs300_pe", 2),
        ("y10", 6),
        ("y2", 6),
        ("y2_source", "str"),
        ("term_spread_10y_2y", 6),
        ("erp_mcap", 6),
        ("erp_median", 6),
        ("erp_ew", 6),
        ("erp_hs300", 6),
    )

    updated_series: dict[str, list[Any]] = {k: v[:n_old] for k, v in series.items()}
    updated_series["dates"].extend(new_dates)
    for col, fmt in raw_col_specs:
        arr = new_panel[col].to_numpy()
        if fmt == "int":
            updated_series[col].extend(int(x) for x in arr)
        elif fmt == "str":
            updated_series[col].extend(str(x) for x in arr)
        else:
            updated_series[col].extend(_cf(x, int(fmt)) for x in arr)

    if replace_last and all(updated_series[col][-1] == series[col][-1] for col, _ in raw_col_specs):
        return {
            "module": "A2", "name": MODULE_NAMES["A2"], "ok": True, "status": "已是最新",
            "as_of": last_series_date, "seconds": round(time.perf_counter() - t0, 2), "json_path": str(path),
            "summary": {"action": "unchanged", "data_cutoff": last_series_date, "appended_days": 0}, "error": None,
        }

    full_idx = pd.DatetimeIndex(pd.to_datetime(updated_series["dates"]))
    full_erp_mcap = pd.Series(updated_series["erp_mcap"], index=full_idx, dtype=np.float64)
    full_erp_hs300 = pd.Series(updated_series["erp_hs300"], index=full_idx, dtype=np.float64)
    full_spread = pd.Series(updated_series["term_spread_10y_2y"], index=full_idx, dtype=np.float64)

    st_mcap = erp_allocation._rolling_pit_stats(
        full_erp_mcap, erp_allocation.ROLLING_WINDOW_DAYS, erp_allocation.MIN_PERIODS_DAYS,
    )
    st_hs300 = erp_allocation._rolling_pit_stats(
        full_erp_hs300, erp_allocation.ROLLING_WINDOW_DAYS, erp_allocation.MIN_PERIODS_DAYS,
    )
    st_spread = erp_allocation._rolling_pit_stats(
        full_spread, erp_allocation.ROLLING_WINDOW_DAYS, erp_allocation.MIN_PERIODS_DAYS,
    )

    updated_series["erp_pct_5y"].extend(_cf(x, 4) for x in st_mcap["pct"].to_numpy()[n_old:])
    updated_series["erp_mean_5y"].extend(_cf(x, 6) for x in st_mcap["mean"].to_numpy()[n_old:])
    updated_series["erp_std_5y"].extend(_cf(x, 6) for x in st_mcap["std"].to_numpy()[n_old:])
    updated_series["erp_zscore_5y"].extend(_cf(x, 3) for x in st_mcap["zscore"].to_numpy()[n_old:])
    updated_series["erp_window_days"].extend(int(x) for x in st_mcap["window_n"].to_numpy()[n_old:])
    updated_series["erp_hs300_pct_5y"].extend(_cf(x, 4) for x in st_hs300["pct"].to_numpy()[n_old:])
    updated_series["term_spread_pct_5y"].extend(_cf(x, 4) for x in st_spread["pct"].to_numpy()[n_old:])

    latest_dt = updated_series["dates"][-1]
    last_row = pd.Series({k: v[-1] for k, v in updated_series.items() if k != "dates"})
    live_state = erp_allocation._row_to_live_state(latest_dt, last_row, source="clean_pit_panel")
    live_weights_a2_2 = erp_allocation._build_weights_dict(live_state, mode="a2_2", non_eq_mode="bond_absorb")
    live_weights_a2_1 = erp_allocation._build_weights_dict(live_state, mode="a2_1", non_eq_mode="bond_absorb")

    payload["erp_daily_series"] = updated_series
    payload["live_erp_state"] = live_state
    payload["live_weights_a2_2"] = live_weights_a2_2
    payload["live_weights_a2_1"] = live_weights_a2_1
    payload["meta"]["data_cutoff"] = latest_dt
    payload["meta"]["live_refreshed_at"] = _bj_now_iso()

    atomic_write_json(path, payload, compact=True)
    erp_allocation._JSON_CACHE["mtime"] = None
    erp_allocation._JSON_CACHE["payload"] = None
    erp_allocation._LIVE_ERP_STATE_CACHE.clear()

    return {
        "module": "A2",
        "name": MODULE_NAMES["A2"],
        "ok": True,
        "status": "成功",
        "as_of": latest_dt,
        "seconds": round(time.perf_counter() - t0, 2),
        "json_path": str(path),
        "summary": {
            "action": "refresh_latest" if replace_last else "incremental_append",
            "old_cutoff": old_cutoff,
            "new_cutoff": latest_dt,
            "appended_days": len(new_dates) - int(replace_last),
            "erp": live_state.get("erp"),
            "erp_percentile_5y": live_state.get("erp_percentile_5y"),
            "temperature_band": live_state.get("temperature_band"),
            "suggested_equity_weight_a2_2": live_state.get("suggested_equity_weight_a2_2"),
        },
        "error": None,
    }


def _refresh_a3(target_str: str) -> dict[str, Any]:
    """A3 轻量刷新：仅刷新 live_api_snapshots（504D & 252D 0.25x，及含 NN4 版），保留 11 年回测段。"""
    t0 = time.perf_counter()
    path = dca_kelly.MODEL_JSON_PATH
    payload = _load_existing_json(path)
    ds = dca_kelly._load_core_dataset(as_of_day=target_str)

    kelly_504d = dca_kelly.compute_fractional_kelly_budget(
        as_of_day=target_str, fraction=0.25, window=504, include_nn4=False, _dataset=ds,
    )
    kelly_252d = dca_kelly.compute_fractional_kelly_budget(
        as_of_day=target_str, fraction=0.25, window=252, include_nn4=False, _dataset=ds,
    )
    kelly_504d_nn4 = dca_kelly.compute_fractional_kelly_budget(
        as_of_day=target_str, fraction=0.25, window=504, include_nn4=True, _dataset=ds,
    )

    snaps = dict(payload.get("live_api_snapshots") or {})
    snaps["kelly_504d_core5"] = kelly_504d
    snaps["kelly_252d_core5"] = kelly_252d
    snaps["kelly_504d_with_nn4"] = kelly_504d_nn4
    payload["live_api_snapshots"] = snaps

    as_of = str(kelly_504d["as_of_day"])
    payload.setdefault("meta", {})["data_cutoff"] = as_of
    payload["meta"]["live_refreshed_at_bj"] = _bj_now_iso()
    atomic_write_json(path, payload, compact=False)

    return {
        "module": "A3",
        "name": MODULE_NAMES["A3"],
        "ok": True,
        "status": "成功",
        "as_of": as_of,
        "seconds": round(time.perf_counter() - t0, 2),
        "json_path": str(path),
        "summary": {
            "kelly_504d_weights": kelly_504d["quarter_kelly_025"]["weights"],
            "kelly_252d_weights": kelly_252d["quarter_kelly_025"]["weights"],
        },
        "error": None,
    }


def _refresh_b1(target_str: str) -> dict[str, Any]:
    """B1 轻量刷新：先增量更新可转债源表至 target_str，再更新 phase2_b1_cb_strategy.json 的 live_scan。"""
    t0 = time.perf_counter()
    src_res = strategy_sources.update_cb_sources(target_str)
    path = cb_strategy.MODEL_JSON_PATH
    payload = _load_existing_json(path)
    live_scan = cb_strategy.scan_live_cb_double_low(as_of_day=target_str, top_n=30)

    payload["live_scan"] = live_scan
    payload.setdefault("meta", {})["live_refreshed_at_bj"] = _bj_now_str()
    atomic_write_json(path, payload, compact=False)
    cb_strategy._JSON_CACHE["mtime"] = None
    cb_strategy._JSON_CACHE["payload"] = None

    as_of = str(live_scan["as_of_day"])
    return {
        "module": "B1",
        "name": MODULE_NAMES["B1"],
        "ok": True,
        "status": "成功",
        "as_of": as_of,
        "seconds": round(time.perf_counter() - t0, 2),
        "json_path": str(path),
        "summary": {
            "source_update": src_res,
            "double_low_top30": len(live_scan.get("double_low_top30") or []),
            "redeem_red_alerts": len(live_scan.get("redeem_red_alerts") or []),
            "downward_revision_watchlist": len(live_scan.get("downward_revision_watchlist") or []),
            "credit_veto_excluded": len(live_scan.get("credit_veto_excluded") or []),
            "market_temperature": live_scan.get("market_temperature"),
        },
        "error": None,
    }


def _refresh_b2(target_str: str, live_veto: dict[str, Any] | None) -> dict[str, Any]:
    """B2 轻量刷新：无 torch 依赖，更新 phase2_b2_chain_gnn.json 的 live_chain_spillover_radar。"""
    t0 = time.perf_counter()
    path = chain_gnn.MODEL_JSON_PATH
    payload = _load_existing_json(path)
    live_radar = chain_gnn.compute_live_chain_spillover(as_of_day=target_str, veto_shield=live_veto)

    as_of = str(live_radar["as_of_day"])
    payload["live_chain_spillover_radar"] = live_radar
    payload["data_cutoff"] = as_of
    payload["live_refreshed_at"] = _bj_now_iso()
    atomic_write_json(path, payload, compact=False)

    return {
        "module": "B2",
        "name": MODULE_NAMES["B2"],
        "ok": True,
        "status": "成功",
        "as_of": as_of,
        "seconds": round(time.perf_counter() - t0, 2),
        "json_path": str(path),
        "summary": live_radar.get("summary") or {},
        "error": None,
    }


def _refresh_b3(target_str: str) -> dict[str, Any]:
    """B3 轻量刷新：增量更新全收益指数、CFFEX/商品期货日线、CTA 信号与 5 套衍生品前向模拟账本，并更新 live_dashboard_snapshot。"""
    t0 = time.perf_counter()
    src_res = strategy_sources.update_derivatives_sources(target_str)
    cta_paper_res: dict[str, Any] = {}
    try:
        from invest.modules.allocation import cta_futures_roll as cfr
        cta_paper_res = cfr.refresh_derivatives_and_cta_signals(date.fromisoformat(target_str))
    except Exception as exc:
        cta_paper_res = {"error": f"{type(exc).__name__}: {exc}"}
    path = derivatives_hedging.MODEL_JSON_PATH
    payload = _load_existing_json(path)
    live_dash = derivatives_hedging.compute_live_derivatives_dashboard(as_of_day=target_str)

    as_of = str(live_dash["as_of_day"])
    current = as_of == target_str
    if current:
        payload["live_dashboard_snapshot"] = live_dash
        payload.setdefault("meta", {})["live_refreshed_at_bj"] = _bj_now_str()
        atomic_write_json(path, payload, compact=False)

    return {
        "module": "B3",
        "name": MODULE_NAMES["B3"],
        "ok": current,
        "status": "成功" if current else "待补",
        "as_of": as_of,
        "seconds": round(time.perf_counter() - t0, 2),
        "json_path": str(path),
        "summary": {
            "source_update": src_res,
            "cta_and_paper": cta_paper_res,
            "varieties": list((live_dash.get("varieties") or {}).keys()),
        },
        "error": None if current else f"期现行情截至 {as_of}，未取得 {target_str} 的快照，保留原记录",
    }


def _calc_a1_veto_worker(target_str: str) -> tuple[dict[str, Any] | None, float, str | None]:
    t0 = time.perf_counter()
    try:
        lv = event_veto.compute_daily_veto_shield(target_str)
        return lv, time.perf_counter() - t0, None
    except Exception as exc:
        return None, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def _run_module_worker(module_id: str, target_str: str, extra: Any = None) -> dict[str, Any]:
    path_map = {
        "A1": event_veto.MODEL_JSON_PATH,
        "A2": erp_allocation.ERP_MODEL_JSON_PATH,
        "A3": dca_kelly.MODEL_JSON_PATH,
        "B1": cb_strategy.MODEL_JSON_PATH,
        "B2": chain_gnn.MODEL_JSON_PATH,
        "B3": derivatives_hedging.MODEL_JSON_PATH,
    }
    t0 = time.perf_counter()
    try:
        if module_id == "A1":
            live_veto, veto_sec = extra
            return _refresh_a1_from_veto(target_str, live_veto, veto_sec)
        if module_id == "A2":
            return _refresh_a2(target_str)
        if module_id == "A3":
            return _refresh_a3(target_str)
        if module_id == "B1":
            return _refresh_b1(target_str)
        if module_id == "B2":
            return _refresh_b2(target_str, extra)
        if module_id == "B3":
            return _refresh_b3(target_str)
        raise ValueError(f"未知模块 ID：{module_id}")
    except Exception as exc:
        return {
            "module": module_id,
            "name": MODULE_NAMES[module_id],
            "ok": False,
            "status": "失败",
            "as_of": None,
            "seconds": round(time.perf_counter() - t0, 2),
            "json_path": str(path_map[module_id]),
            "summary": {},
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_phase12_live_refresh(day: date | str | None = None) -> dict[str, Any]:
    """两阶段受控并发（max_workers=2 兼顾提速与避免 GIL 争抢）+ 单模块完全容错隔离刷新 6 个策略快照。

    阶段 1：槽位 1 跑 A1 排雷盾；槽位 2 依次跑 A3 凯利 + B3 期现 + B1 转债 + A2 增量 ERP（轻量项完全被 A1 掩盖）；
    阶段 2：复用阶段 1 的 A1 排雷盾，双槽位并发跑 A1 正向事件与写盘 ‖ B2 产业链传导雷达与写盘。
    """
    t_all = time.perf_counter()
    started_at = _bj_now_iso()
    target_str = _resolve_target_day(day)
    results: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_a1_veto = pool.submit(_calc_a1_veto_worker, target_str)
        f_a3 = pool.submit(_run_module_worker, "A3", target_str)
        f_b3 = pool.submit(_run_module_worker, "B3", target_str)
        f_b1 = pool.submit(_run_module_worker, "B1", target_str)
        f_a2 = pool.submit(_run_module_worker, "A2", target_str)

        live_veto, veto_sec, veto_err = f_a1_veto.result()

        if live_veto is not None:
            f_a1_final = pool.submit(_run_module_worker, "A1", target_str, (live_veto, veto_sec))
        else:
            f_a1_final = None
            results["A1"] = {
                "module": "A1",
                "name": MODULE_NAMES["A1"],
                "ok": False,
                "status": "失败",
                "as_of": None,
                "seconds": round(veto_sec, 2),
                "json_path": str(event_veto.MODEL_JSON_PATH),
                "summary": {},
                "error": veto_err,
            }

        f_b2 = pool.submit(_run_module_worker, "B2", target_str, live_veto)

        for mod_id, fut in (("A3", f_a3), ("B3", f_b3), ("B1", f_b1), ("A2", f_a2), ("B2", f_b2)):
            results[mod_id] = fut.result()
        if f_a1_final is not None:
            results["A1"] = f_a1_final.result()

    del live_veto
    gc.collect()

    ordered_items = [results[m] for m in MODULE_ORDER]
    ok_modules = [item["module"] for item in ordered_items if item["ok"]]
    failed_modules = [item["module"] for item in ordered_items if not item["ok"]]

    return {
        "target_day": target_str,
        "started_at": started_at,
        "finished_at": _bj_now_iso(),
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "total_modules": len(MODULE_ORDER),
        "ok_count": len(ok_modules),
        "failed_count": len(failed_modules),
        "ok_modules": ok_modules,
        "failed_modules": failed_modules,
        "as_of_map": {item["module"]: item["as_of"] for item in ordered_items},
        "modules": {item["module"]: item for item in ordered_items},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="第 1–2 期 6 个新策略模块每日盘后轻量快照刷新")
    parser.add_argument("--day", type=date.fromisoformat, default=None, help="目标交易日 YYYY-MM-DD（默认最新行情日）")
    args = parser.parse_args()
    summary = run_phase12_live_refresh(args.day)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
