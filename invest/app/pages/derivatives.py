"""B3 衍生品工具箱工作台页面路由（期现贴水实时监控与 ETF 期权备兑/领口计算器）。"""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, FiniteFloat

from invest.app import kit
from invest.app.kit import page
from invest.app.pages.mobile import device_from_request
from invest.modules.data import derivatives_live as dl
from invest.modules.data import live_risk_radars
from invest.modules.research import derivatives_hedging as dh
from invest.modules.simulation import derivatives_paper as dp

router = APIRouter()

# base.html 支持的侧栏分组定义在 kit.NAV_GROUPS；放在「线 1 · 持仓」order=56，紧接「实盘调仓指令」(order=55) 后。
NAV = [dict(
    group="线 1 · 持仓",
    title="衍生品工具箱",
    path="/derivatives",
    section="derivatives",
    order=56,
    icon='<path d="M2.5 12.5 6.5 8l3 2.5 4-6M11 4.5h2.5V7M2.5 4.5h4M2.5 7.5h2.5"/>',
)]

VARIETY_ORDER = ("IF", "IC", "IM", "IH")

OPTION_UNDERLYINGS = (
    ("510300", "沪深300ETF", "上交所真实期权链"),
    ("510500", "中证500ETF", "上交所真实期权链"),
    ("510050", "上证50ETF", "上交所真实期权链"),
    ("518880", "黄金ETF", "BSM校准 + 上期所AU参考"),
)

QUICK_POSITIONS = (
    (200_000, "20万"),
    (500_000, "50万"),
    (1_000_000, "100万"),
)

OTM_OPTIONS = (
    (0.0, "平值"),
    (0.05, "5% 虚值"),
    (0.08, "8% 虚值"),
    (0.10, "10% 虚值"),
)

class OptionOverlayRequest(BaseModel):
    underlying_code: str = "510300"
    position_value: FiniteFloat = 500_000.0
    otm_call_pct: FiniteFloat = 0.05
    otm_put_pct: FiniteFloat = 0.08
    days: int = 30


def _load_b3_model_json() -> dict[str, Any]:
    path = dh.MODEL_JSON_PATH
    if not path.exists():
        return {}
    return kit.cached_sig("derivatives-b3-model", path.stat().st_mtime_ns,
                          lambda: kit.clean_json(json.loads(path.read_text(encoding="utf-8"))))


def _load_commodity_cta_live() -> dict[str, Any]:
    from invest.platform.runtime import paths
    path = paths.DATA_ROOT / "回测" / "cta_full30_live_signals.json"
    if not path.is_file():
        return {}
    return kit.cached_sig("derivatives-cta-full30-live", path.stat().st_mtime_ns,
                          lambda: kit.clean_json(json.loads(path.read_text(encoding="utf-8"))))


def _build_variety_cards(live_dash: dict[str, Any], model_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """结合实时贴水快照与 11 年中金所真实回测结论，构建四大股指期货状态卡片。"""
    live_vars = live_dash.get("varieties") or {}
    emp_vars = (model_doc.get("b3_1_futures_basis") or {}).get("varieties") or {}

    cards: list[dict[str, Any]] = []
    for var in VARIETY_ORDER:
        lv = live_vars.get(var)
        if not lv:
            continue
        ev = emp_vars.get(var) or {}
        far = lv["far_quarter_contract"]
        main = lv["main_contract"]
        avg_div_11y = ev.get("avg_spot_dividend_yield")
        ev_strats = ev.get("strategies") or {}
        far_1x_ex = (ev_strats.get("far_quarter_1x") or {}).get("excess_cagr_vs_tri_net_div")
        main_1x_ex = (ev_strats.get("main_roll_1x") or {}).get("excess_cagr_vs_tri_net_div")
        far_ab = far.get("ann_basis_pct") or 0.0
        far_carry = far.get("div_adj_net_carry_est") or 0.0
        far_pct = lv.get("far_ann_basis_pit_5y_pct")

        if var == "IH":
            badge_label = "不推荐替代现货"
            badge_tone = "alert"
            far_metrics = (ev_strats.get("far_quarter_1x") or {}).get("metrics") or {}
            far_oos = (far_metrics.get("oos_2021_2026") or {}).get("cagr")
            tri = (ev.get("benchmarks") or {}).get("total_return_index") or {}
            tri_oos = (tri.get("oos_2021_2026") or {}).get("cagr")
            oos_excess = far_oos - tri_oos if far_oos is not None and tri_oos is not None else None
            avg_div_text = f"{avg_div_11y:.2%}" if avg_div_11y is not None else "—"
            excess_text = f"{far_1x_ex:+.2%}" if far_1x_ex is not None else "—"
            oos_text = f"{oos_excess:+.2%}" if oos_excess is not None else "—"
            verdict_text = (
                f"IH 11 年平均现货分红为 {avg_div_text}（当前滚动 {lv['rolling_252d_div_yield'] * 100:.2f}%），"
                f"扣除分红后 11 年远季净超额为 {excess_text}（样本外 21–26 为 {oos_text}）。"
                f"即便单日合约出现阶段贴水，长期净贴水红利微薄且盯市摩擦偏高，明确不推荐替代 510050 现货 ETF。"
            )
        elif var in ("IC", "IM"):
            if far_ab <= -0.06 and far_carry >= 0.05:
                badge_label = "深度贴水 · 适合替代宽基现货"
                badge_tone = "ok"
            elif far_ab <= -0.02 and far_carry >= 0.015:
                badge_label = "温和贴水 · 可分批替代"
                badge_tone = "warn"
            else:
                badge_label = "贴水收窄 · 观察持有现货"
                badge_tone = "live"
            verdict_text = (
                f"{var} 远季 {far['symbol']} 实时年化贴水 {far_ab * 100:+.2f}%"
                + (f"（PIT 5 年 {far_pct * 100:.1f}% 分位）" if far_pct is not None else "")
                + f"，扣分红 + 计 80% 闲置短债利息后预估净展期年化超额 {far_carry * 100:+.2f}%。"
                f"11 年实证净超额远季 {(far_1x_ex or 0.0) * 100:+.2f}% / 主力 {(main_1x_ex or 0.0) * 100:+.2f}%，"
                f"满足 50 万验资且单品种市值 ≥ {far['notional_1lot_rmb']:,.0f} 元时，适合 1:1 零杠杆替代部分宽基现货（{lv['etf_code']}）。"
            )
        else:  # IF
            if far_ab <= -0.06 and far_carry >= 0.05:
                badge_label = "阶段深贴水 · 可小幅战术替代"
                badge_tone = "warn"
            elif far_ab >= 0.02:
                badge_label = "升水 · 持有现货 ETF"
                badge_tone = "alert"
            else:
                badge_label = "温和基差 · 持有现货为主"
                badge_tone = "live"
            verdict_text = (
                f"IF 远季 {far['symbol']} 实时年化贴水 {far_ab * 100:+.2f}%，预估净展期超额 {far_carry * 100:+.2f}%。"
                f"但沪深 300 历史分红率较高（11 年均值 {(avg_div_11y or 0.0234) * 100:.2f}%），"
                f"11 年远季净超额 {(far_1x_ex or 0.0) * 100:+.2f}% / 主力 {(main_1x_ex or 0.0) * 100:+.2f}%，显著低于 IC/IM，仅在深度贴水窗口择机替代。"
            )

        cards.append({
            "variety": var,
            "name": lv["name"],
            "index_code": lv["index_code"],
            "etf_code": lv["etf_code"],
            "spot_close": lv["spot_close"],
            "rolling_252d_div_yield": lv["rolling_252d_div_yield"],
            "avg_div_11y": avg_div_11y,
            "main_contract": main,
            "far_contract": far,
            "main_pit_pct": lv.get("main_ann_basis_pit_5y_pct"),
            "far_pit_pct": far_pct,
            "pit_window_days": lv.get("pit_window_days"),
            "regime": lv["regime"],
            "badge_label": badge_label,
            "badge_tone": badge_tone,
            "verdict_text": verdict_text,
            "far_1x_excess_11y": far_1x_ex,
            "main_1x_excess_11y": main_1x_ex,
            "contracts": lv.get("contracts") or [],
        })
    return cards


def _build_futures_backtest_rows(model_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """从 phase2_b3_derivatives.json 动态提取 2015–2026 中金所真实单合约 11 年回测对照表。"""
    varieties = (model_doc.get("b3_1_futures_basis") or {}).get("varieties") or {}
    strat_labels = (
        ("main_roll_1x", "主力展期（1× 费率）"),
        ("main_roll_2x", "主力展期（2× 压测）"),
        ("far_quarter_1x", "远季展期（1× 费率）"),
        ("far_quarter_2x", "远季展期（2× 压测）"),
        ("far_switch_2pct_1x", "远季+升水>2%切现货（1×）"),
    )
    rows: list[dict[str, Any]] = []
    for var in ("IC", "IM", "IF", "IH"):
        v = varieties.get(var)
        if not v:
            continue
        tri_bm = (v.get("benchmarks") or {}).get("total_return_index") or {}
        tri_norm = (tri_bm.get("norm_2017_2026") or {}).get("cagr")
        tri_oos = (tri_bm.get("oos_2021_2026") or {}).get("cagr")
        decomp = v.get("return_decomposition_far_quarter_1x") or {}
        strats = v.get("strategies") or {}
        for idx, (skey, slabel) in enumerate(strat_labels):
            s = strats.get(skey)
            if not s:
                continue
            mf = (s.get("metrics") or {}).get("full") or {}
            mn = (s.get("metrics") or {}).get("norm_2017_2026") or {}
            mo = (s.get("metrics") or {}).get("oos_2021_2026") or {}
            rs = s.get("roll_stats") or {}
            norm_ex = (mn["cagr"] - tri_norm) if (mn.get("cagr") is not None and tri_norm is not None) else None
            oos_ex = (mo["cagr"] - tri_oos) if (mo.get("cagr") is not None and tri_oos is not None) else None
            rows.append({
                "variety": var,
                "variety_name": v["name"],
                "is_first": idx == 0,
                "date_range": f"{v['date_range'][0][:7]}–{v['date_range'][1][:7]}",
                "avg_div": v.get("avg_spot_dividend_yield"),
                "strategy_key": skey,
                "strategy_label": slabel,
                "full_cagr": mf.get("cagr"),
                "excess_vs_tri": s.get("excess_cagr_vs_tri_net_div"),
                "norm_excess": norm_ex,
                "oos_excess": oos_ex,
                "sharpe": mf.get("sharpe"),
                "max_dd": mf.get("max_dd"),
                "rolls_per_year": rs.get("rolls_per_year"),
                "ann_cost_drag": rs.get("ann_cost_drag"),
                "idle_contrib": decomp.get("idle_cash_80pct_contribution") if skey == "far_quarter_1x" else None,
                "pure_basis_contrib": decomp.get("pure_basis_roll_minus_div_and_cost") if skey == "far_quarter_1x" else None,
                "not_recommended": var == "IH",
            })
    return rows


def _build_core_integration_rows(model_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """提取融入主锚 core_band_rebal 的战术替代实证对比。"""
    ci = (model_doc.get("b3_1_futures_basis") or {}).get("core_band_rebal_integration") or {}
    order = (
        "official_core_band_rebal",
        "passive_500etf_band_1x",
        "passive_ic_main_band_1x",
        "passive_ic_main_band_2x",
        "passive_ic_far_band_1x",
        "passive_ic_far_band_2x",
        "passive_300etf_band_1x",
        "passive_if_main_band_1x",
        "passive_if_far_band_1x",
        "core_plus_15pct_ic_main_1x",
        "core_plus_15pct_ic_main_2x",
        "core_plus_15pct_ic_far_1x",
        "core_plus_15pct_ic_dyn_1x",
    )
    anchor_cagr = ((ci.get("official_core_band_rebal") or {}).get("metrics") or {}).get("full", {}).get("cagr")
    rows: list[dict[str, Any]] = []
    for key in order:
        item = ci.get(key)
        if not item:
            continue
        mf = (item.get("metrics") or {}).get("full") or {}
        mo = (item.get("metrics") or {}).get("oos_2021_2026") or {}
        rm = item.get("rebal_meta") or {}
        cagr = mf.get("cagr")
        rows.append({
            "key": key,
            "label": item["label"],
            "is_anchor": key == "official_core_band_rebal",
            "is_blend": key.startswith("core_plus_"),
            "full_cagr": cagr,
            "diff_vs_anchor": (cagr - anchor_cagr) if (cagr is not None and anchor_cagr is not None) else None,
            "sharpe": mf.get("sharpe"),
            "max_dd": mf.get("max_dd"),
            "oos_cagr": mo.get("cagr"),
            "oos_dd": mo.get("max_dd"),
            "rebal_count": rm.get("rebal_count"),
        })
    return rows


def _build_option_backtest_rows(model_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """从 phase2_b3_derivatives.json 动态提取 2015–2026 备兑与零成本领口实证对照表。"""
    etfs = (model_doc.get("b3_2_option_overlay") or {}).get("etfs") or {}
    strat_keys = (
        ("cc_5pct_1x", "备兑认购 5% 虚值（1×）"),
        ("cc_5pct_2x", "备兑认购 5% 虚值（2×压测）"),
        ("cc_8pct_1x", "备兑认购 8% 虚值（1×）"),
        ("cc_10pct_1x", "备兑认购 10% 虚值（1×）"),
        ("zcc_5pct_1x", "零成本领口 卖5%认购+买认沽（1×）"),
        ("zcc_8pct_1x", "零成本领口 卖8%认购+买认沽（1×）"),
        ("fxc_8c_8p_1x", "对称领口 卖8%认购+买8%认沽（1×）"),
    )
    rows: list[dict[str, Any]] = []
    for code in ("510300", "510500", "518880"):
        ev = etfs.get(code)
        if not ev:
            continue
        bh_full = (ev.get("buy_and_hold") or {}).get("full") or {}
        bh_oos = (ev.get("buy_and_hold") or {}).get("oos_2021_2026") or {}
        rows.append({
            "code": code,
            "label": ev["label"],
            "exchange_status": ev.get("exchange_option_status"),
            "is_bh": True,
            "strategy_label": "现货买入持有（基准）",
            "full_cagr": bh_full.get("cagr"),
            "excess_vs_bh": 0.0,
            "sharpe": bh_full.get("sharpe"),
            "max_dd": bh_full.get("max_dd"),
            "oos_cagr": bh_oos.get("cagr"),
            "ann_net_prem": None,
            "ann_opp_cost": None,
            "assign_rate": None,
            "is_trend_warn": False,
        })
        strats = ev.get("strategies") or {}
        for skey, slabel in strat_keys:
            s = strats.get(skey)
            if not s:
                continue
            mf = (s.get("metrics") or {}).get("full") or {}
            mo = (s.get("metrics") or {}).get("oos_2021_2026") or {}
            dec = s.get("decomposition") or {}
            ex = s.get("excess_cagr_vs_bh")
            rows.append({
                "code": code,
                "label": ev["label"],
                "exchange_status": ev.get("exchange_option_status"),
                "is_bh": False,
                "strategy_label": slabel,
                "full_cagr": mf.get("cagr"),
                "excess_vs_bh": ex,
                "sharpe": mf.get("sharpe"),
                "max_dd": mf.get("max_dd"),
                "oos_cagr": mo.get("cagr"),
                "ann_net_prem": dec.get("ann_net_call_premium"),
                "ann_opp_cost": dec.get("ann_bull_opp_cost"),
                "assign_rate": dec.get("call_assignment_rate"),
                "is_trend_warn": code == "518880" and skey.startswith("cc_5pct"),
            })
    return rows


def _build_black_swan_rows(model_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """提取四大极端黑天鹅压力测试窗口的回撤封顶对比。"""
    bs = (model_doc.get("b3_2_option_overlay") or {}).get("black_swan_stress") or {}
    code_names = {"510300": "沪深300ETF", "510500": "中证500ETF", "518880": "黄金ETF"}
    rows: list[dict[str, Any]] = []
    for wid in ("crash_2015", "bear_2018", "drop_2022", "gold_2026"):
        w = bs.get(wid)
        if not w:
            continue
        period = f"{w['period'][0]} 至 {w['period'][1]}"
        for code, res in (w.get("results") or {}).items():
            bh_dd = (res.get("buy_and_hold") or {}).get("max_dd")
            zcc5_dd = (res.get("zcc_5pct_1x") or {}).get("max_dd")
            rows.append({
                "window_id": wid,
                "window_label": w["label"],
                "period": period,
                "code": code,
                "name": code_names.get(code, code),
                "bh_dd": bh_dd,
                "cc5_dd": (res.get("cc_5pct_1x") or {}).get("max_dd"),
                "cc8_dd": (res.get("cc_8pct_1x") or {}).get("max_dd"),
                "zcc5_dd": zcc5_dd,
                "zcc8_dd": (res.get("zcc_8pct_1x") or {}).get("max_dd"),
                "fxc8_dd": (res.get("fxc_8c_8p_1x") or {}).get("max_dd"),
                "dd_saved_pp": (zcc5_dd - bh_dd) if (zcc5_dd is not None and bh_dd is not None) else None,
            })
    return rows


def _get_live_dashboard_payload(as_of: str = "") -> dict[str, Any]:
    req_day = as_of.strip() or None
    if req_day is None:
        raw = kit.cached(("derivatives-live-dashboard",), 120, dh.compute_live_derivatives_dashboard)
    else:
        raw = dh.compute_live_derivatives_dashboard(as_of_day=req_day)
    model_doc = _load_b3_model_json()
    cards = _build_variety_cards(raw, model_doc)
    enriched_verdicts = {
        c["variety"]: {
            "badge_label": c["badge_label"],
            "badge_tone": c["badge_tone"],
            "verdict_text": c["verdict_text"],
            "avg_div_11y": c["avg_div_11y"],
            "far_1x_excess_11y": c["far_1x_excess_11y"],
            "main_1x_excess_11y": c["main_1x_excess_11y"],
        }
        for c in cards
    }
    return kit.clean_json({**raw, "empirical_verdicts": enriched_verdicts})


def _collect_live_quotes_for_page(
    variety_cards: list[dict[str, Any]],
    cta_live: dict[str, Any],
    apex_allocator: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """批量拉取衍生品页所有在市合约（股指+现货指数+国债+30品种商品）的实时盘口报价。"""
    syms: list[str] = list(dl.VARIETY_TO_SPOT_SINA.values())
    for c in variety_cards:
        for ct in c.get("contracts") or []:
            if ct.get("symbol"):
                syms.append(str(ct["symbol"]))
    t_sym = ((cta_live or {}).get("treasury_t_live") or {}).get("symbol")
    if t_sym:
        syms.append(str(t_sym))
    if apex_allocator and apex_allocator.get("treasury_t_contract"):
        syms.append(str(apex_allocator["treasury_t_contract"]))
    # 补全中金所四大国债期货（T/TL/TF/TS）主力合约实时报价
    if dl.TREASURY_PATH.is_file():
        try:
            import pandas as pd
            t_df = pd.read_parquet(dl.TREASURY_PATH, columns=["trading_date", "variety", "symbol", "open_interest"])
            t_max = t_df["trading_date"].max()
            t_lat = t_df[t_df["trading_date"] == t_max].sort_values("open_interest", ascending=False)
            for prod in ("T", "TL", "TF", "TS"):
                sub_p = t_lat[t_lat["variety"] == prod]
                if len(sub_p) > 0:
                    syms.append(str(sub_p.iloc[0]["symbol"]))
        except Exception:
            pass
    for item in (cta_live or {}).get("signals") or []:
        if item.get("dominant_contract"):
            syms.append(str(item["dominant_contract"]))
    return dl.fetch_sina_futures_quotes(syms)


def _apply_live_quotes_to_cards(
    variety_cards: list[dict[str, Any]],
    qmap: dict[str, dict[str, Any]],
) -> None:
    """将实时盘口价格、涨跌幅与盘中实时基差/年化贴水回填进股指卡片和合约表（不改历史收盘字段）。"""
    for c in variety_cards:
        var = c["variety"]
        sp_q = qmap.get(dl.VARIETY_TO_SPOT_SINA.get(var, ""))
        live_spot = float(sp_q["last"]) if (sp_q and sp_q.get("last")) else None
        c["live_spot"] = live_spot
        c["live_spot_chg_pct"] = sp_q.get("change_pct") if sp_q else None
        c["live_quote_time"] = f"{sp_q['quote_date']} {sp_q['quote_time']}".strip() if sp_q else ""
        for ct in c.get("contracts") or []:
            sym = str(ct.get("symbol") or "").upper()
            q = qmap.get(sym)
            if not q:
                continue
            ct["live_price"] = q["last"]
            ct["live_change_pct"] = q.get("change_pct")
            ct["live_volume"] = q.get("volume")
            ct["live_oi"] = q.get("oi")
            ct["live_time"] = f"{q['quote_date']} {q['quote_time']}".strip()
            if live_spot and live_spot > 0:
                bp = round(float(q["last"]) - live_spot, 2)
                dte = max(int(ct.get("days_to_expiry") or 1), 1)
                ct["live_basis_points"] = bp
                ct["live_ann_basis_pct"] = round((bp / live_spot) * (365.0 / dte), 6)
        # 同步回远季与主力引用
        by_sym = {str(ct.get("symbol") or "").upper(): ct for ct in c.get("contracts") or []}
        for key in ("main_contract", "far_contract"):
            ref = c.get(key)
            if ref and str(ref.get("symbol") or "").upper() in by_sym:
                src = by_sym[str(ref["symbol"]).upper()]
                for fk in ("live_price", "live_change_pct", "live_basis_points", "live_ann_basis_pct", "live_time"):
                    if fk in src:
                        ref[fk] = src[fk]


@router.get("/derivatives")
def derivatives_page(request: Request, account: str = "", kline: str = ""):
    live_dash = kit.cached(("derivatives-live-dashboard",), 120, dh.compute_live_derivatives_dashboard)
    model_doc = _load_b3_model_json()
    variety_cards = _build_variety_cards(live_dash, model_doc)
    futures_bt_rows = _build_futures_backtest_rows(model_doc)
    core_int_rows = _build_core_integration_rows(model_doc)
    option_bt_rows = _build_option_backtest_rows(model_doc)
    black_swan_rows = _build_black_swan_rows(model_doc)

    initial_overlay = kit.cached(
        ("derivatives-default-overlay-510300-500k",),
        120,
        lambda: kit.clean_json(
            dh.calculate_option_overlay("510300", 500_000.0, otm_call_pct=0.05, otm_put_pct=0.08, days=30)
        ),
    )
    user_assets = _resolve_user_total_assets()
    if user_assets is not None and user_assets > 0:
        initial_shield = kit.cached(
            ("derivatives-cxsjc-shield", int(round(user_assets))),
            120,
            lambda: kit.clean_json(dh.compute_cxsjc_and_synlong_live(total_assets=user_assets)),
        )
    else:
        initial_shield = {
            "status": "NO_ASSETS",
            "message": "当前暂无在用实盘账户总资产，请在上方输入拟试算资金（任意正金额）。",
            "total_assets_rmb": None,
        }
    cta_live = json.loads(json.dumps(_load_commodity_cta_live()))
    from invest.modules.allocation import fund_portfolios as fp
    apex_default_cap = float(user_assets) if (user_assets and user_assets >= 500_000.0) else 3_000_000.0
    apex_allocator = dl.enrich_apex_plan_with_live_quotes(
        fp.apex_cta_execution_plan(fp.APEX_T_CTA1X, capital=apex_default_cap)
    )
    live_quotes = _collect_live_quotes_for_page(variety_cards, cta_live, apex_allocator)
    _apply_live_quotes_to_cards(variety_cards, live_quotes)
    for item in (cta_live or {}).get("signals") or []:
        dom_c = str(item.get("dominant_contract") or "").upper()
        q = live_quotes.get(dom_c)
        if q:
            item["live_price"] = q["last"]
            item["live_change_pct"] = q.get("change_pct")
            item["live_time"] = f"{q['quote_date']} {q['quote_time']}".strip()
    t_live_meta = (cta_live or {}).get("treasury_t_live") or {}
    t_dom_sym = str(t_live_meta.get("symbol") or "").upper()
    if t_dom_sym and t_dom_sym in live_quotes:
        tq = live_quotes[t_dom_sym]
        t_live_meta["live_price"] = tq["last"]
        t_live_meta["live_change_pct"] = tq.get("change_pct")
        t_live_meta["live_time"] = f"{tq['quote_date']} {tq['quote_time']}".strip()

    live_quote_latest_time = max(
        (f"{q.get('quote_date', '')} {q.get('quote_time', '')}".strip() for q in live_quotes.values() if q.get("quote_time")),
        default="",
    )
    initial_kline_sym = (kline or "").strip().upper() or "IC"
    try:
        initial_kline = kit.clean_json(dl.load_derivatives_kline(initial_kline_sym, limit=180, include_live=True))
    except Exception:
        initial_kline = {"symbol": initial_kline_sym, "bars": [], "display_name": initial_kline_sym}

    futures_paper_list = kit.clean_json(dp.list_all_futures_paper_summaries(include_live=True))
    hk_sfc = (
        kit.cached_sig(
            "alloc-live-radars",
            live_risk_radars.radar_signature(kit.files_sig),
            live_risk_radars.build_all_live_radars,
        ) or {}
    ).get("hk_sfc") or {}

    return page(
        request,
        "derivatives.html",
        account=account,
        live_dash=kit.clean_json(live_dash),
        model_meta=model_doc.get("meta") or {},
        eligibility=model_doc.get("investor_eligibility") or dh.INVESTOR_ELIGIBILITY,
        b3_1_assumptions=(model_doc.get("b3_1_futures_basis") or {}).get("assumptions") or {},
        b3_2_decl=(model_doc.get("b3_2_option_overlay") or {}).get("pricing_basis_declaration") or "",
        variety_cards=variety_cards,
        futures_bt_rows=futures_bt_rows,
        core_int_rows=core_int_rows,
        option_bt_rows=option_bt_rows,
        black_swan_rows=black_swan_rows,
        initial_overlay=initial_overlay,
        initial_shield=initial_shield,
        cta_live=cta_live,
        apex_allocator=kit.clean_json(apex_allocator),
        apex_schemes=[(k, v["label"]) for k, v in fp.APEX_CTA_SPECS.items()],
        option_underlyings=OPTION_UNDERLYINGS,
        quick_positions=QUICK_POSITIONS,
        otm_options=OTM_OPTIONS,
        live_quote_latest_time=live_quote_latest_time,
        live_quote_count=len(live_quotes),
        initial_kline=initial_kline,
        futures_paper_list=futures_paper_list,
        hk_sfc=kit.clean_json(hk_sfc),
    )


@router.get("/api/derivatives/dashboard")
@router.get("/api/m/derivatives/dashboard", dependencies=[Depends(device_from_request)])
def derivatives_dashboard_api(as_of: str = ""):
    return _get_live_dashboard_payload(as_of=as_of)


def _resolve_user_total_assets() -> float | None:
    """读取用户当前在用实盘账本真实总资产（已估值持仓市值 + 可用现金）；无实盘账本时返回 None，绝不伪造固定金额。"""
    from invest.app import server
    from invest.modules.portfolio.checkup import batch_checkup

    real_ids = [a["account_id"] for a in server._accounts() if a.get("account_type") == "REAL"]
    if not real_ids:
        return None
    snaps = batch_checkup(real_ids, server._today())
    total = 0.0
    for snap in snaps.values():
        totals = snap.get("totals") or {}
        mv = totals.get("market_value")
        if mv is None:
            mv = totals.get("valued_market_value") or 0.0
        cash = totals.get("cash") or 0.0
        val = float(mv) + float(cash)
        if val > 0:
            total += val
    return total if total > 0 else None


@router.get("/api/derivatives/option-shield")
@router.get("/api/m/derivatives/option-shield", dependencies=[Depends(device_from_request)])
def derivatives_option_shield_api(
    total_assets: float = 0.0,
    shield_pct: float = 0.12,
    cap_otm_pct: float = 0.10,
    synlong_pct: float = 0.10,
):
    if total_assets and total_assets > 0:
        assets = float(total_assets)
    else:
        resolved = _resolve_user_total_assets()
        if resolved is None:
            return kit.clean_json({
                "status": "NO_ASSETS",
                "message": "当前暂无在用实盘账户总资产，请在上方输入拟试算资金（任意正金额）。",
                "total_assets": None,
            })
        assets = resolved
    return kit.clean_json(
        dh.compute_cxsjc_and_synlong_live(
            total_assets=assets,
            shield_pct=shield_pct,
            cap_otm_pct=cap_otm_pct,
            synlong_pct=synlong_pct,
        )
    )


@router.get("/api/derivatives/option-carry-history")
@router.get("/api/m/derivatives/option-carry-history", dependencies=[Depends(device_from_request)])
def derivatives_option_carry_history_api():
    from invest.modules.data import strategy_sources as ss
    return kit.clean_json(ss.load_retail_option_carry_summary())


@router.get("/api/derivatives/commodity-cta-signals")
@router.get("/api/m/derivatives/commodity-cta-signals", dependencies=[Depends(device_from_request)])
def derivatives_commodity_cta_signals_api():
    """引擎 3：全市场 30 品种商品期货 CTA（<15万/手）周频三信号等权与实盘风控台。"""
    doc = _load_commodity_cta_live()
    if not doc:
        return {"status": "MISSING", "detail": "尚未生成 cta_full30_live_signals.json"}
    return kit.clean_json({"status": "OK", **doc})


@router.get("/api/derivatives/live-quotes")
@router.get("/api/m/derivatives/live-quotes", dependencies=[Depends(device_from_request)])
def derivatives_live_quotes_api(symbols: str = ""):
    """批量拉取指定或全页衍生品合约的实时盘口报价（新浪直连，5 秒短缓存）。"""
    if symbols.strip():
        req_syms = [s.strip() for s in symbols.split(",") if s.strip()]
        qmap = dl.fetch_sina_futures_quotes(req_syms)
    else:
        live_dash = kit.cached(("derivatives-live-dashboard",), 120, dh.compute_live_derivatives_dashboard)
        model_doc = _load_b3_model_json()
        cards = _build_variety_cards(live_dash, model_doc)
        cta_live = _load_commodity_cta_live()
        qmap = _collect_live_quotes_for_page(cards, cta_live, None)
    latest_time = max(
        (f"{q.get('quote_date', '')} {q.get('quote_time', '')}".strip() for q in qmap.values() if q.get("quote_time")),
        default="",
    )
    return kit.clean_json({
        "status": "OK",
        "count": len(qmap),
        "latest_quote_time": latest_time,
        "quotes": qmap,
    })


@router.get("/api/derivatives/kline")
@router.get("/api/m/derivatives/kline", dependencies=[Depends(device_from_request)])
def derivatives_kline_api(symbol: str = "IC", kind: str = "auto", limit: int = 180):
    """返回股指 / 国债 / 30 品种商品期货 K 线（OHLC + MA20/MA60 + 成交量/持仓量 + 年化基差 + 当日实时 K 线）。"""
    sym = symbol.strip()
    if not sym:
        raise HTTPException(422, "合约或品种代码不能为空")
    try:
        data = dl.load_derivatives_kline(sym, kind=kind, limit=limit, include_live=True)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return kit.clean_json({"status": "OK", **data})


@router.get("/api/derivatives/paper-ledger")
@router.get("/api/m/derivatives/paper-ledger", dependencies=[Depends(device_from_request)])
def derivatives_paper_ledger_api(scheme: str = ""):
    """返回全天候多引擎衍生品前向逐日盯市模拟账本（可按单方案或全量查询）。"""
    if scheme.strip():
        item = dp.get_futures_paper_summary(scheme.strip(), include_live=True)
        if not item:
            raise HTTPException(404, f"未知衍生品模拟方案：{scheme}")
        return kit.clean_json({"status": "OK", "account": item})
    return kit.clean_json({"status": "OK", "accounts": dp.list_all_futures_paper_summaries(include_live=True)})


@router.get("/api/derivatives/apex-allocator")
@router.get("/api/m/derivatives/apex-allocator", dependencies=[Depends(device_from_request)])
def derivatives_apex_allocator_api(
    scheme: str = "fund_bg_apex_t_cta1x",
    capital: float = 3_000_000.0,
):
    """全天候多引擎：按总本金一键测算现货账户 vs 期货账户实划现金与每周四 CTA 整手开平清单。"""
    from invest.modules.allocation import fund_portfolios as fp
    if scheme not in fp.APEX_CTA_SPECS:
        scheme = fp.APEX_CTA1X
    cap = max(float(capital or 0.0), 100_000.0)
    plan = dl.enrich_apex_plan_with_live_quotes(fp.apex_cta_execution_plan(scheme, capital=cap))
    boost_adap = fp.vanguard_boost_status(fp.VANGUARD_ADAP15, capital=cap)
    boost_fix = fp.vanguard_boost_status(fp.VANGUARD_FIX15, capital=cap)
    return kit.clean_json({"status": "OK", "plan": plan, "boost_adap": boost_adap, "boost_fix": boost_fix})


@router.get("/api/derivatives/treasury-futures-summary")
@router.get("/api/m/derivatives/treasury-futures-summary", dependencies=[Depends(device_from_request)])
def derivatives_treasury_futures_summary_api():
    """中金所国债期货（T/TL/TF/TS 2015–2026 真合约库）动态久期实证摘要与 500W+ 门槛披露。"""
    from invest.platform.runtime import paths
    import pandas as pd

    pq_path = paths.STD_ROOT / "derivatives" / "cffex_treasury_futures_daily.parquet"
    res_path = paths.DATA_ROOT / "回测" / "round22_cffex_treasury_futures_11y.json"
    out: dict[str, Any] = {
        "status": "OK" if pq_path.is_file() else "MISSING",
        "min_account_note": "1 手 10Y 国债期货 T 实际合约面值约 108–112 万元（如 T2703 约 110.5 万），适合 300 万以上全天候多引擎账户开通中金所期货账户参考（300 万档 1 手、500 万档 2 手）；300 万以下个人户请继续用场内国债 ETF（511010/511260/511090）。",
    }
    if pq_path.is_file():
        df = pd.read_parquet(pq_path, columns=["trading_date", "variety", "symbol", "close", "settle", "open_interest"])
        latest_dt = pd.Timestamp(df["trading_date"].max())
        out["as_of"] = latest_dt.strftime("%Y-%m-%d")
        out["total_rows"] = int(len(df))
        latest = df[df["trading_date"] == latest_dt.strftime("%Y-%m-%d")].sort_values("open_interest", ascending=False)
        dom = {}
        for prod in ("T", "TL", "TF", "TS"):
            sub = latest[latest["variety"] == prod]
            if len(sub) > 0:
                r = sub.iloc[0]
                dom[prod] = {
                    "contract": str(r["symbol"]),
                    "settle": float(r["settle"]),
                    "close": float(r["close"]),
                    "oi": float(r["open_interest"]),
                }
        out["dominant_contracts"] = dom
    if res_path.is_file():
        try:
            doc = json.loads(res_path.read_text(encoding="utf-8"))
            out["empirical_11y"] = {
                "dyn_dur_1x": (doc.get("standalone") or {}).get("DynDur_TTL_1x"),
                "dyn_dur_1_5x": (doc.get("standalone") or {}).get("DynDur_TTL_1.5x"),
                "spot_10y": (doc.get("standalone") or {}).get("Spot_10Y_CGB"),
            }
        except Exception:
            pass
    return kit.clean_json(out)


@router.post("/api/derivatives/option-overlay")
@router.post("/api/m/derivatives/option-overlay", dependencies=[Depends(device_from_request)])
def derivatives_option_overlay_api(req: OptionOverlayRequest):
    if req.days <= 0:
        raise HTTPException(422, "期限须大于零天")
    if req.position_value < 0:
        raise HTTPException(422, "持仓金额不能为负数")
    if req.otm_call_pct <= -1 or req.otm_put_pct >= 1:
        raise HTTPException(422, "期权行权价须大于零")
    try:
        result = dh.calculate_option_overlay(
            underlying_code=req.underlying_code,
            position_value=req.position_value,
            otm_call_pct=req.otm_call_pct,
            otm_put_pct=req.otm_put_pct,
            days=req.days,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    requested_days = req.days
    horizon_note = f"请求 {requested_days} 天，定价模块按至少 5 天匹配期限或估值。" if requested_days < 5 else None
    return kit.clean_json({**result, "requested_days": requested_days, "horizon_note": horizon_note})


# ==================== 衍生品模拟试做演练台账（持久化 + 逐日盯市） ====================
class DrillTradeRequest(BaseModel):
    product: str
    side: int = 1
    lots: int = 1
    futures_cash_wan: FiniteFloat = 39.0


_DRILL_SPECS = {
    "T": ("10年期国债期货", "treasury", 10000.0, 0.025, "cffex_treasury_futures_daily.parquet"),
    "IC": ("中证500股指期货", "index", 200.0, 0.15, "cffex_futures_daily.parquet"),
    "IM": ("中证1000股指期货", "index", 200.0, 0.15, "cffex_futures_daily.parquet"),
    "IF": ("沪深300股指期货", "index", 300.0, 0.14, "cffex_futures_daily.parquet"),
    "AU": ("沪金期货", "commodity", 1000.0, 0.12, "commodity_futures_daily.parquet"),
    "MA": ("甲醇期货", "commodity", 10.0, 0.12, "commodity_futures_daily.parquet"),
    "RB": ("螺纹钢期货", "commodity", 10.0, 0.12, "commodity_futures_daily.parquet"),
}


def _drill_ledger_path():
    from invest.platform.runtime import paths
    return paths.DATA_ROOT / "回测" / "derivatives_drill_ledger.json"


def _resolve_drill_market(product: str) -> tuple[str, float, str]:
    """解析该品种当前主力/远季合约代码与最新真实行情价。"""
    import pandas as pd
    from invest.platform.runtime import paths

    prod = product.upper().strip()
    spec = _DRILL_SPECS.get(prod)
    if not spec:
        raise HTTPException(422, f"暂不支持演练品种：{product}")
    _, kind, mult, _, fname = spec
    pq = paths.STD_ROOT / "derivatives" / fname
    contract = f"{prod}2703"
    price = 108.0 if prod == "T" else (6184.6 if prod == "IC" else 3000.0)
    as_of = str(kit.today())
    if pq.is_file():
        try:
            df = pd.read_parquet(pq)
            dcol = "trading_date" if "trading_date" in df.columns else "date"
            max_d = df[dcol].max()
            as_of = str(max_d)[:10]
            sub = df[df[dcol] == max_d].copy()
            sym_col = "symbol" if "symbol" in sub.columns else ("contract" if "contract" in sub.columns else "code")
            if "variety" in sub.columns:
                sub = sub[sub["variety"].astype(str).str.upper() == prod]
            elif "product" in sub.columns:
                sub = sub[sub["product"].astype(str).str.upper() == prod]
            else:
                sub = sub[sub[sym_col].astype(str).str.upper().str.match(rf"^{prod}\d")]
            if not sub.empty:
                oi_col = "open_interest" if "open_interest" in sub.columns else ("oi" if "oi" in sub.columns else None)
                if oi_col:
                    sub = sub.sort_values(oi_col, ascending=False)
                row = sub.iloc[0]
                contract = str(row[sym_col]).upper()
                px_raw = row.get("close") if pd.notna(row.get("close")) and float(row.get("close") or 0) > 0 else row.get("settle")
                if px_raw is not None and float(px_raw) > 0:
                    price = float(px_raw)
        except Exception:
            pass
    # 尝试叠加新浪实时盘口价
    try:
        q = dl.fetch_sina_futures_quotes([contract]).get(contract)
        if q and q.get("last") and float(q["last"]) > 0:
            price = float(q["last"])
            if q.get("quote_date"):
                as_of = str(q["quote_date"])[:10]
    except Exception:
        pass
    return contract, round(price, 4), as_of


def _load_drill_trades_mtm() -> dict[str, Any]:
    path = _drill_ledger_path()
    raw: dict[str, Any] = {"trades": []}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            raw = {"trades": []}
    trades = list(raw.get("trades") or [])
    enriched = []
    tot_pnl = 0.0
    tot_mgn = 0.0
    tot_notional = 0.0
    for t in trades:
        prod = str(t.get("product") or "IC").upper()
        spec = _DRILL_SPECS.get(prod, ("期货", "index", 200.0, 0.15, ""))
        _, cur_px, as_of = _resolve_drill_market(prod)
        entry_px = float(t.get("entry_price") or cur_px)
        lots = int(t.get("lots") or 1)
        side = 1 if int(t.get("side") or 1) >= 0 else -1
        mult = float(t.get("multiplier") or spec[2])
        mgn_rate = float(t.get("margin_rate") or spec[3])
        pnl = round((cur_px - entry_px) * mult * lots * side, 2)
        notional = round(cur_px * mult * lots, 0)
        mgn = round(notional * mgn_rate, 0)
        cash_rmb = float(t.get("futures_cash_rmb") or 390000.0)
        safe = round(cash_rmb / max(mgn, 1.0), 2)
        tot_pnl += pnl
        tot_mgn += mgn
        tot_notional += notional
        enriched.append({
            **t,
            "name": spec[0],
            "direction": "做多" if side > 0 else "做空",
            "last_price": cur_px,
            "last_day": as_of,
            "unrealized_pnl": pnl,
            "notional_rmb": notional,
            "margin_rmb": mgn,
            "safety_mult": safe,
        })
    return {
        "trades": enriched,
        "count": len(enriched),
        "total_pnl": round(tot_pnl, 2),
        "total_margin": round(tot_mgn, 0),
        "total_notional": round(tot_notional, 0),
    }


@router.get("/api/derivatives/drill-trades")
def derivatives_drill_trades_get():
    return kit.clean_json(_load_drill_trades_mtm())


@router.post("/api/derivatives/drill-trades")
def derivatives_drill_trades_add(req: DrillTradeRequest):
    from datetime import datetime
    from uuid import uuid4

    prod = req.product.upper().strip()
    if prod not in _DRILL_SPECS:
        raise HTTPException(422, f"暂不支持演练品种：{prod}")
    if req.lots <= 0 or req.lots > 100:
        raise HTTPException(422, "演练手数须在 1～100 手之间")
    name, kind, mult, mgn_rate, _ = _DRILL_SPECS[prod]
    contract, entry_px, as_of = _resolve_drill_market(prod)
    path = _drill_ledger_path()
    raw = {"trades": []}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            raw = {"trades": []}
    trade = {
        "id": uuid4().hex[:10],
        "product": prod,
        "contract": contract,
        "name": name,
        "kind": kind,
        "side": 1 if req.side >= 0 else -1,
        "lots": int(req.lots),
        "multiplier": mult,
        "margin_rate": mgn_rate,
        "entry_price": entry_px,
        "entry_day": as_of,
        "futures_cash_rmb": round(float(req.futures_cash_wan) * 10000.0, 2),
        "created_at_bj": datetime.now(kit.BJ).strftime("%Y-%m-%d %H:%M:%S"),
    }
    raw.setdefault("trades", []).insert(0, trade)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return kit.clean_json({"added": trade, **_load_drill_trades_mtm()})


@router.delete("/api/derivatives/drill-trades/{trade_id}")
def derivatives_drill_trades_delete(trade_id: str):
    path = _drill_ledger_path()
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["trades"] = [t for t in (raw.get("trades") or []) if t.get("id") != trade_id]
            path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return kit.clean_json(_load_drill_trades_mtm())
