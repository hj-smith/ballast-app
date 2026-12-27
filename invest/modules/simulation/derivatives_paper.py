"""全天候多引擎衍生品前向模拟盘（逐日盯市 + 周频换仓 + 实时盘中浮盈台账）。

用途：
解决此前全天候多引擎方案（`fund_bg_apex_t_cta1x` 等）模拟盘仅追踪 87% 现货与 13% 现金、缺乏衍生品前向逐日实证记录的缺口。
本模块独立持久化于 `N:\\投资系统\\数据\\回测\\derivatives_paper_ledger.json`，不触碰用户实盘账本 `业务.sqlite`：
1. 严格按真实中金所国债期货与 30 品种商品期货日线结算/收盘价逐日盯市（`pnl = (px_t - px_{t-1}) * multiplier * lots`）；
2. 每次建仓/调仓/换月均实扣手续费与 1-tick 单边滑点；
3. 支持随时叠加新浪盘中实时报价展示当日盘中浮盈与实时保证金安全垫，并可与现货模拟盘拼合展示「现货 + 期货全口径联合净值」。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from invest.modules.allocation import cta_futures_roll as cfr
from invest.modules.allocation import fund_portfolios as fp
from invest.modules.data import derivatives_live as dl
from invest.modules.simulation.pretrade_risk_gate import (
    OrderIntent,
    PreTradeRiskConfig,
    PreTradeRiskGate,
    TradingState,
)
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
LEDGER_PATH = DATA_ROOT / "回测" / "derivatives_paper_ledger.json"
DEFAULT_PAPER_CAPITAL = 3_000_000.0

# 国债期货 T 合约乘数 10,000 元/点（百元面值对应 100 万名义本金），最小变动 0.005 点（50 元），双边单手手续费保守 4 元
TREASURY_SPECS: dict[str, tuple[float, float, float, float, str]] = {
    "T":  (10000.0, 0.025, 0.005, 4.0, "10年期国债期货"),
    "TL": (10000.0, 0.035, 0.010, 4.0, "30年期国债期货"),
    "TF": (10000.0, 0.015, 0.005, 4.0, "5年期国债期货"),
    "TS": (20000.0, 0.010, 0.002, 4.0, "2年期国债期货"),
}
INDEX_FUTURES_SPECS: dict[str, tuple[float, float, float, float, str]] = {
    "IC": (200.0, 0.15, 0.2, 25.0, "中证500股指期货"),
    "IM": (200.0, 0.15, 0.2, 25.0, "中证1000股指期货"),
    "IF": (300.0, 0.15, 0.2, 30.0, "沪深300股指期货"),
    "IH": (300.0, 0.15, 0.2, 25.0, "上证50股指期货"),
}


def _atomic_write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _contract_meta(product: str, kind: str) -> tuple[float, float, float, float, str]:
    p = str(product or "").upper()
    if kind == "treasury" or p in TREASURY_SPECS:
        return TREASURY_SPECS.get(p, TREASURY_SPECS["T"])
    if kind == "index_futures" or p in INDEX_FUTURES_SPECS:
        return INDEX_FUTURES_SPECS.get(p, INDEX_FUTURES_SPECS["IC"])
    if p in cfr.UNIVERSE_30:
        mult, mgn, tick, _, _, _, cn = cfr.UNIVERSE_30[p]
        return float(mult), float(mgn), float(tick), 6.0, cn
    return 10.0, 0.14, 1.0, 6.0, p


def _load_price_tables() -> tuple[dict[tuple[str, str], float], dict[str, tuple[str, float]], list[str]]:
    """加载国债 + 30品种商品日线价格查找表：(date, contract) -> price，以及各合约最新(date, price)与共同交易日序。"""
    px_map: dict[tuple[str, str], float] = {}
    latest_map: dict[str, tuple[str, float]] = {}
    t_dates: set[str] = set()
    c_dates: set[str] = set()

    t_path = STD_ROOT / "derivatives" / "cffex_treasury_futures_daily.parquet"
    if t_path.is_file():
        df = pd.read_parquet(t_path, columns=["trading_date", "symbol", "close", "settle"])
        df["d"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        # 仅保留近 180 天加速日更
        max_d = df["d"].max()
        cutoff = (pd.Timestamp(max_d) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
        sub = df[df["d"] >= cutoff].sort_values("d")
        for r in sub.itertuples(index=False):
            p = float(r.settle) if (pd.notna(r.settle) and float(r.settle) > 0) else (float(r.close) if pd.notna(r.close) else 0.0)
            if p <= 0:
                continue
            sym = str(r.symbol).upper()
            d = str(r.d)
            px_map[(d, sym)] = p
            latest_map[sym] = (d, p)
            t_dates.add(d)

    c_path = STD_ROOT / "derivatives" / "cn_commodity_full30_contracts_daily.parquet"
    if c_path.is_file():
        df = pd.read_parquet(c_path, columns=["trading_date", "contract", "close", "settle"])
        df["d"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        max_d = df["d"].max()
        cutoff = (pd.Timestamp(max_d) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
        sub = df[df["d"] >= cutoff].sort_values("d")
        for r in sub.itertuples(index=False):
            p = float(r.close) if (pd.notna(r.close) and float(r.close) > 0) else (float(r.settle) if pd.notna(r.settle) else 0.0)
            if p <= 0:
                continue
            sym = str(r.contract).upper()
            d = str(r.d)
            px_map[(d, sym)] = p
            latest_map[sym] = (d, p)
            c_dates.add(d)

    # 加载中金所股指期货（IC/IM/IF/IH）日线结算/收盘价，支撑猛将增压期指免息版与全天候期指版真实盯市
    idx_path = STD_ROOT / "derivatives" / "cffex_futures_daily.parquet"
    if idx_path.is_file():
        df = pd.read_parquet(idx_path, columns=["trading_date", "symbol", "close", "settle"])
        df["d"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
        max_d = df["d"].max()
        cutoff = (pd.Timestamp(max_d) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
        sub = df[df["d"] >= cutoff].sort_values("d")
        for r in sub.itertuples(index=False):
            p = float(r.settle) if (pd.notna(r.settle) and float(r.settle) > 0) else (float(r.close) if pd.notna(r.close) else 0.0)
            if p <= 0:
                continue
            sym = str(r.symbol).upper()
            d = str(r.d)
            px_map[(d, sym)] = p
            latest_map[sym] = (d, p)

    # 严格截齐至国债与商品共同最新已结算日，杜绝把滞后1日的商品昨收误记为次日建仓成本
    if t_dates and c_dates:
        common_max = min(max(t_dates), max(c_dates))
        all_dates = sorted(d for d in (t_dates | c_dates) if d <= common_max)
    else:
        all_dates = sorted(t_dates | c_dates)

    return px_map, latest_map, all_dates


def _target_positions_for_scheme(
    scheme_id: str,
    total_capital: float,
    latest_map: dict[str, tuple[str, float]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """从 `fund_portfolios.apex_cta_execution_plan` 提取当前目标期货持仓字典。"""
    if scheme_id in fp.VANGUARD_BOOST_SPECS and fp.VANGUARD_BOOST_SPECS[scheme_id].get("mode") == "futures_basis":
        vb = fp.vanguard_boost_status(scheme_id, capital=total_capital)
        if not vb:
            return "", {}
        as_of = str(vb.get("as_of_day") or "")
        ic_sym = str(vb.get("futures_contract") or "IC2703").upper()
        ic_lots = int(vb.get("futures_lots_est") or 0)
        targets: dict[str, dict[str, Any]] = {}
        if ic_lots > 0:
            mult, mgn_rate, tick, comm, cn = _contract_meta("IC", "index_futures")
            px = latest_map.get(ic_sym, ("", 0.0))[1]
            if px <= 0 and vb.get("futures_contract_notional"):
                px = float(vb["futures_contract_notional"]) / mult
            targets[ic_sym] = {
                "product": "IC",
                "name": cn,
                "kind": "index_futures",
                "sector": "股指期货",
                "lots": ic_lots,
                "multiplier": mult,
                "margin_rate": mgn_rate,
                "tick_size": tick,
                "commission_per_lot": comm,
                "ref_price": px,
            }
        return as_of, targets

    plan = fp.apex_cta_execution_plan(scheme_id, capital=total_capital)
    if not plan:
        return "", {}
    as_of = str(plan.get("cta_as_of") or plan.get("treasury_t_as_of") or "")
    targets: dict[str, dict[str, Any]] = {}
    t_lots = int(plan.get("treasury_t_lots") or 0)
    t_sym = str(plan.get("treasury_t_contract") or "").strip().upper()
    if t_lots > 0 and t_sym and not plan.get("treasury_t_stale"):
        mult, mgn_rate, tick, comm, cn = _contract_meta("T", "treasury")
        px = latest_map.get(t_sym, ("", 0.0))[1]
        if px <= 0 and plan.get("treasury_t_lot_notional"):
            px = float(plan["treasury_t_lot_notional"]) / mult
        if px > 0:
            targets[t_sym] = {
                "contract": t_sym,
                "product": "T",
                "name": cn,
                "kind": "treasury",
                "sector": "rates",
                "lots": t_lots,
                "multiplier": mult,
                "margin_rate": mgn_rate,
                "tick_size": tick,
                "commission_per_lot": comm,
                "ref_price": round(px, 4),
            }
    if not plan.get("cta_stale"):
        for o in plan.get("cta_orders") or []:
            sym = str(o.get("contract") or "").strip().upper()
            prod = str(o.get("product") or "").strip().upper()
            lots = int(o.get("lots") or 0)
            if not sym or lots == 0:
                continue
            mult, mgn_rate, tick, comm, cn = _contract_meta(prod, "commodity")
            px = latest_map.get(sym, ("", 0.0))[1]
            if px <= 0 and o.get("lot_notional_rmb"):
                px = float(o["lot_notional_rmb"]) / mult
            if px <= 0:
                continue
            targets[sym] = {
                "contract": sym,
                "product": prod,
                "name": str(o.get("name") or cn),
                "kind": "commodity",
                "sector": str(o.get("sector") or ""),
                "lots": lots,
                "multiplier": mult,
                "margin_rate": mgn_rate,
                "tick_size": tick,
                "commission_per_lot": comm,
                "ref_price": round(px, 4),
            }
    return as_of, targets


def _load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.is_file():
        try:
            doc = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("accounts"), dict):
                return doc
        except Exception:
            pass
    return {"schema_version": 1, "updated_at_bj": "", "accounts": {}}


def _rebalance_account(
    acct: dict[str, Any],
    day_iso: str,
    signal_as_of: str,
    targets: dict[str, dict[str, Any]],
    px_map: dict[tuple[str, str], float],
    latest_map: dict[str, tuple[str, float]],
) -> None:
    positions: dict[str, dict[str, Any]] = acct.setdefault("positions", {})
    trades: list[dict[str, Any]] = acct.setdefault("trades", [])
    total_cap = float(acct.get("total_capital") or DEFAULT_PAPER_CAPITAL)
    # 盘前风控硬闸机（NautilusTrader RiskEngine 规范）：保证金占总资金硬上限 25%，单笔名义金额封顶
    gate = PreTradeRiskGate(
        PreTradeRiskConfig(
            trading_state=TradingState.ACTIVE,
            max_notional_per_order=max(total_cap * 1.5, 5_000_000.0),
            max_margin_ratio=0.25,
            max_orders_per_window=200,
        )
    )
    gate_stats = acct.setdefault(
        "risk_gate_summary",
        {"state": gate.trading_state.value, "checked": 0, "allowed": 0, "rejected": 0, "last_check_day": "", "rejections": []},
    )

    def _current_margin() -> float:
        m = 0.0
        for p in positions.values():
            p_px = float(p.get("last_price") or p.get("entry_price") or 0.0)
            m += abs(int(p["lots"])) * float(p["multiplier"]) * p_px * float(p["margin_rate"])
        return m

    all_syms = sorted(set(positions.keys()) | set(targets.keys()))
    # 先平/减仓释放保证金，再新开/加仓（与真实期货保证金释放顺序一致）
    def _order_priority(sym: str) -> tuple[int, str]:
        old_l = int(positions[sym]["lots"]) if sym in positions else 0
        new_l = int(targets[sym]["lots"]) if sym in targets else 0
        is_reduce = abs(new_l) < abs(old_l) or (old_l * new_l < 0)
        return (0 if is_reduce else 1, sym)

    for sym in sorted(all_syms, key=_order_priority):
        old = positions.get(sym)
        new = targets.get(sym)
        old_lots = int(old["lots"]) if old else 0
        new_lots = int(new["lots"]) if new else 0
        delta = new_lots - old_lots
        if delta == 0:
            continue
        meta = new or old
        mult = float(meta["multiplier"])
        tick = float(meta["tick_size"])
        comm = float(meta["commission_per_lot"])
        mgn_rate = float(meta["margin_rate"])
        exact_px = px_map.get((day_iso, sym))
        if exact_px is not None and exact_px > 0:
            px = exact_px
            px_date = day_iso
        else:
            lat_d, lat_p = latest_map.get(sym, ("", 0.0))
            px = lat_p or float(meta.get("ref_price") or meta.get("last_price") or 0.0)
            px_date = lat_d or day_iso
        if px <= 0:
            continue

        # 按“先平反向仓、再开新仓”拆分为严格合规的盘前风控子腿
        legs: list[tuple[str, int, int]] = []  # (side, qty, signed_cur)
        if old_lots > 0 and new_lots < 0:
            legs.append(("sell", old_lots, old_lots))
            legs.append(("short", abs(new_lots), 0))
        elif old_lots < 0 and new_lots > 0:
            legs.append(("cover", abs(old_lots), old_lots))
            legs.append(("buy", new_lots, 0))
        elif old_lots >= 0 and delta > 0:
            legs.append(("buy", delta, old_lots))
        elif old_lots > 0 and delta < 0:
            legs.append(("sell", abs(delta), old_lots))
        elif old_lots <= 0 and delta < 0:
            legs.append(("short", abs(delta), old_lots))
        elif old_lots < 0 and delta > 0:
            legs.append(("cover", delta, old_lots))

        approved_new_lots = old_lots
        running_margin = _current_margin()
        for side, qty, cur_signed in legs:
            intent = OrderIntent(
                symbol=sym,
                market="futures",
                side=side,
                quantity=float(qty),
                price=float(px),
                multiplier=mult,
                current_signed_qty=float(cur_signed),
                margin_rate=mgn_rate,
            )
            decision = gate.validate(
                intent,
                total_equity=total_cap,
                current_margin_used=running_margin,
            )
            gate_stats["checked"] = int(gate_stats.get("checked") or 0) + 1
            gate_stats["last_check_day"] = day_iso
            gate_stats["state"] = gate.trading_state.value
            if not decision.allowed:
                gate_stats["rejected"] = int(gate_stats.get("rejected") or 0) + 1
                rejs = gate_stats.setdefault("rejections", [])
                rejs.append({
                    "date": day_iso,
                    "contract": sym,
                    "side": side,
                    "qty": qty,
                    "reason": decision.reason,
                })
                if len(rejs) > 50:
                    gate_stats["rejections"] = rejs[-50:]
                break
            gate_stats["allowed"] = int(gate_stats.get("allowed") or 0) + 1
            if side in ("buy", "cover"):
                approved_new_lots += qty
            else:
                approved_new_lots -= qty
            if side in ("sell", "cover"):
                running_margin = max(0.0, running_margin - qty * mult * px * mgn_rate)
            else:
                running_margin += qty * mult * px * mgn_rate

        new_lots = approved_new_lots
        delta = new_lots - old_lots
        if delta == 0:
            continue

        # 实扣 1-tick 单边滑点 + 固定手续费
        trade_cost = round(abs(delta) * (tick * mult + comm), 2)
        acct["total_fees"] = round(float(acct.get("total_fees") or 0.0) + trade_cost, 2)
        acct["cash_balance"] = round(float(acct["cash_balance"]) - trade_cost, 2)

        realized_part = 0.0
        if old and old_lots != 0:
            # 若减仓或反手，结转平仓盈亏
            closed_lots = 0
            if old_lots * new_lots <= 0:
                closed_lots = old_lots
            elif abs(new_lots) < abs(old_lots):
                closed_lots = old_lots - new_lots
            if closed_lots != 0:
                # 逐日盯市账本下，前一日浮盈已计入 cash_balance，仅结算当日与前收盘差价
                prev_mark = float(old.get("last_price") or old.get("entry_price") or px)
                realized_part = round((px - prev_mark) * mult * closed_lots, 2)
                acct["cash_balance"] = round(float(acct["cash_balance"]) + realized_part, 2)
                acct["realized_pnl"] = round(float(acct.get("realized_pnl") or 0.0) + realized_part, 2)

        trades.append({
            "date": day_iso,
            "signal_as_of": signal_as_of,
            "contract": sym,
            "product": meta["product"],
            "name": meta["name"],
            "delta_lots": delta,
            "new_lots": new_lots,
            "exec_price": round(px, 4),
            "cost_rmb": trade_cost,
            "realized_pnl_rmb": realized_part,
        })
        if new_lots == 0:
            positions.pop(sym, None)
        else:
            entry_px = px if (old is None or old_lots * new_lots <= 0) else float(old["entry_price"])
            positions[sym] = {
                "contract": sym,
                "product": meta["product"],
                "name": meta["name"],
                "kind": meta["kind"],
                "sector": meta["sector"],
                "lots": new_lots,
                "multiplier": mult,
                "margin_rate": float(meta["margin_rate"]),
                "tick_size": tick,
                "commission_per_lot": comm,
                "entry_date": old["entry_date"] if (old and old_lots * new_lots > 0) else px_date,
                "entry_price": round(entry_px, 4),
                "last_price": round(px, 4),
                "last_date": px_date,
                "cum_pnl_rmb": float(old.get("cum_pnl_rmb") or 0.0) if (old and old_lots * new_lots > 0) else 0.0,
            }
    acct["last_signal_as_of"] = signal_as_of
    # 保留最近 240 笔调仓明细
    if len(trades) > 240:
        acct["trades"] = trades[-240:]


def _mark_to_market_day(
    acct: dict[str, Any],
    day_iso: str,
    px_map: dict[tuple[str, str], float],
) -> None:
    positions: dict[str, dict[str, Any]] = acct.get("positions") or {}
    daily_pnl = 0.0
    margin_used = 0.0
    notional_sum = 0.0
    for sym, pos in positions.items():
        lots = int(pos["lots"])
        mult = float(pos["multiplier"])
        prev_px = float(pos["last_price"])
        cur_px = px_map.get((day_iso, sym))
        if cur_px is not None and cur_px > 0:
            pnl_i = round((cur_px - prev_px) * mult * lots, 2)
            daily_pnl += pnl_i
            pos["cum_pnl_rmb"] = round(float(pos.get("cum_pnl_rmb") or 0.0) + pnl_i, 2)
            pos["last_price"] = round(cur_px, 4)
            pos["last_date"] = day_iso
        else:
            cur_px = prev_px
        notional_i = abs(lots) * mult * cur_px
        notional_sum += notional_i
        margin_used += notional_i * float(pos["margin_rate"])

    acct["cash_balance"] = round(float(acct["cash_balance"]) + daily_pnl, 2)
    acct["equity"] = round(float(acct["cash_balance"]), 2)
    acct["margin_used"] = round(margin_used, 2)
    acct["notional_sum"] = round(notional_sum, 2)
    acct["margin_ratio_pct"] = round(margin_used / max(acct["equity"], 1.0) * 100.0, 2)
    acct["safety_mult"] = round(acct["equity"] / max(margin_used, 1.0), 2) if margin_used > 0 else 99.0
    acct["last_marked_day"] = day_iso

    opening_fut = float(acct["opening_futures_cash"])
    total_cap = float(acct["total_capital"])
    cum_pnl = round(acct["equity"] - opening_fut, 2)
    acct["cum_pnl_rmb"] = cum_pnl
    acct["cum_return_on_fut_pct"] = round(cum_pnl / max(opening_fut, 1.0) * 100.0, 4)
    acct["cum_return_on_total_pct"] = round(cum_pnl / max(total_cap, 1.0) * 100.0, 4)

    hist: list[dict[str, Any]] = acct.setdefault("nav_history", [])
    rec = {
        "date": day_iso,
        "equity": acct["equity"],
        "daily_pnl": round(daily_pnl, 2),
        "cum_pnl": cum_pnl,
        "cum_return_on_total_pct": acct["cum_return_on_total_pct"],
        "margin_used": acct["margin_used"],
        "margin_ratio_pct": acct["margin_ratio_pct"],
        "position_count": len(positions),
    }
    if hist and hist[-1]["date"] == day_iso:
        hist[-1] = rec
    else:
        hist.append(rec)


def step_derivatives_paper_ledger(total_capital: float = DEFAULT_PAPER_CAPITAL) -> dict[str, Any]:
    """初始化并推进全部 `APEX_CTA_SPECS` 全天候衍生品模拟盘至最新真实交易所收盘日。"""
    px_map, latest_map, all_dates = _load_price_tables()
    if not all_dates:
        return {"ok": False, "reason": "no_derivatives_daily_data"}
    latest_day = all_dates[-1]
    ledger = _load_ledger()
    accounts: dict[str, Any] = ledger.setdefault("accounts", {})

    all_specs: dict[str, dict[str, Any]] = dict(fp.APEX_CTA_SPECS)
    for vid, vspec in fp.VANGUARD_BOOST_SPECS.items():
        if vspec.get("mode") == "futures_basis":
            all_specs[vid] = {**vspec, "cash_carve_pct": 0.10}

    for scheme_id, spec in all_specs.items():
        sig_as_of, targets = _target_positions_for_scheme(scheme_id, total_capital, latest_map)
        # 对 apex_fut15 同步叠加真实 IC 远季多头合约，承载其 0.5x 期指免息增压敞口
        if scheme_id == fp.APEX_FUT15:
            vb_ic = fp.vanguard_boost_status(fp.VANGUARD_FUT15, capital=total_capital)
            if vb_ic and int(vb_ic.get("futures_lots_est") or 0) > 0:
                ic_sym = str(vb_ic.get("futures_contract") or "IC2703").upper()
                mult, mgn_rate, tick, comm, cn = _contract_meta("IC", "index_futures")
                px_ic = latest_map.get(ic_sym, ("", 0.0))[1]
                targets[ic_sym] = {
                    "product": "IC",
                    "name": cn,
                    "kind": "index_futures",
                    "sector": "股指期货",
                    "lots": int(vb_ic["futures_lots_est"]),
                    "multiplier": mult,
                    "margin_rate": mgn_rate,
                    "tick_size": tick,
                    "commission_per_lot": comm,
                    "ref_price": px_ic,
                }
        acct = accounts.get(scheme_id)
        if acct is None:
            start_day = sig_as_of if (sig_as_of and sig_as_of in all_dates) else latest_day
            opening_fut = round(float(total_capital) * float(spec["cash_carve_pct"]), 2)
            acct = {
                "scheme_id": scheme_id,
                "label": spec["label"],
                "total_capital": float(total_capital),
                "cash_carve_pct": round(float(spec["cash_carve_pct"]) * 100.0, 1),
                "opening_futures_cash": opening_fut,
                "cash_balance": opening_fut,
                "equity": opening_fut,
                "total_fees": 0.0,
                "realized_pnl": 0.0,
                "cum_pnl_rmb": 0.0,
                "start_day": start_day,
                "last_marked_day": "",
                "last_signal_as_of": "",
                "positions": {},
                "trades": [],
                "nav_history": [],
            }
            accounts[scheme_id] = acct
            if targets:
                _rebalance_account(acct, start_day, sig_as_of or start_day, targets, px_map, latest_map)
            _mark_to_market_day(acct, start_day, px_map)

        # 逐日盯市推进至最新交易日
        last_marked = str(acct.get("last_marked_day") or acct["start_day"])
        pending_days = [d for d in all_dates if d > last_marked]
        for d in pending_days:
            _mark_to_market_day(acct, d, px_map)
        # 若已有新的一期信号，或国债期货主力发生换月（如 T2703 -> T2706），则在最新交易日执行换仓/移仓并重新核算保证金
        held_t = {s for s, p in (acct.get("positions") or {}).items() if p.get("kind") == "treasury"}
        tgt_t = {s for s, p in targets.items() if p.get("kind") == "treasury"}
        treasury_rolled = bool(tgt_t and held_t and held_t != tgt_t)
        if targets and ((sig_as_of and sig_as_of > str(acct.get("last_signal_as_of") or "")) or treasury_rolled):
            _rebalance_account(acct, latest_day, sig_as_of or latest_day, targets, px_map, latest_map)
            _mark_to_market_day(acct, latest_day, px_map)

    ledger["updated_at_bj"] = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
    ledger["latest_market_day"] = latest_day
    _atomic_write_json(ledger, LEDGER_PATH)
    return {
        "ok": True,
        "latest_market_day": latest_day,
        "account_count": len(accounts),
        "path": str(LEDGER_PATH),
    }


def get_futures_paper_summary(
    scheme_id: str,
    *,
    include_live: bool = True,
    spot_ending_nav: float | None = None,
    spot_opening_cash: float | None = None,
) -> dict[str, Any] | None:
    """获取指定全天候方案的衍生品模拟盘实时摘要（自动叠加盘中实时浮盈；若提供现货盘则附联合净值）。"""
    if scheme_id not in fp.APEX_CTA_SPECS and scheme_id != fp.VANGUARD_FUT15:
        return None
    if not LEDGER_PATH.is_file():
        step_derivatives_paper_ledger()
    ledger = _load_ledger()
    acct = (ledger.get("accounts") or {}).get(scheme_id)
    if not acct:
        step_derivatives_paper_ledger()
        ledger = _load_ledger()
        acct = (ledger.get("accounts") or {}).get(scheme_id)
    if not acct:
        return None

    out = json.loads(json.dumps(acct))
    pos_list: list[dict[str, Any]] = []
    syms = sorted((out.get("positions") or {}).keys())
    qmap = dl.fetch_sina_futures_quotes(syms) if (include_live and syms) else {}
    intraday_pnl = 0.0
    live_margin_used = 0.0
    live_notional_sum = 0.0
    latest_qt = ""
    for sym in syms:
        p = out["positions"][sym]
        q = qmap.get(sym)
        lots = int(p["lots"])
        mult = float(p["multiplier"])
        last_close = float(p["last_price"])
        cur_px = float(q["last"]) if (q and q.get("last")) else last_close
        qdate = str(q.get("quote_date") or "")[:10] if q else ""
        qtime = str(q.get("quote_time") or "") if q else ""
        eff_qdate, _ = dl._effective_trade_date_for_quote(str(p.get("kind") or ""), qdate, qtime) if q else ("", False)
        # 仅当盘口有效交易日晚于最后盯市日时计算盘中实时差价（避免同日收盘价重复计盈或混入建仓前涨跌）
        day_delta = round((cur_px - last_close) * mult * lots, 2) if (q and eff_qdate > str(p.get("last_date") or "")) else 0.0
        intraday_pnl += day_delta
        notional = round(abs(lots) * mult * cur_px, 0)
        margin = round(notional * float(p["margin_rate"]), 0)
        live_notional_sum += notional
        live_margin_used += margin
        if q and qtime and f"{qdate} {qtime}" > latest_qt:
            latest_qt = f"{qdate} {qtime}"
        roll_info = cfr.contract_roll_status(sym, out.get("last_marked_day") or None, kind=str(p.get("kind") or ""))
        pos_list.append({
            **p,
            "direction": "做多" if lots > 0 else "做空",
            "abs_lots": abs(lots),
            "live_price": cur_px,
            "live_change_pct": q.get("change_pct") if q else None,
            "intraday_pnl_rmb": day_delta,
            "total_pos_pnl_rmb": round(float(p.get("cum_pnl_rmb") or 0.0) + day_delta, 2),
            "notional_rmb": notional,
            "margin_rmb": margin,
            "is_live": bool(q),
            "delivery_ym": roll_info["delivery_ym"],
            "roll_deadline": roll_info["roll_deadline"],
            "days_to_roll": roll_info["days_to_roll"],
            "roll_status": roll_info["status"],
            "roll_need": roll_info["need_roll"],
            "roll_label": roll_info["label"],
        })
    pos_list.sort(key=lambda r: (0 if r["kind"] == "treasury" else 1, -r["margin_rmb"]))
    roll_alerts = [
        {
            "contract": r["contract"],
            "name": r["name"],
            "direction": r["direction"],
            "abs_lots": r["abs_lots"],
            "days_to_roll": r["days_to_roll"],
            "roll_deadline": r["roll_deadline"],
            "roll_status": r["roll_status"],
            "roll_label": r["roll_label"],
        }
        for r in pos_list
        if r.get("roll_status") in ("urgent", "roll_soon")
    ]
    roll_alerts.sort(key=lambda x: (0 if x["roll_status"] == "urgent" else 1, x["days_to_roll"] if x["days_to_roll"] is not None else 999))
    out["position_rows"] = pos_list
    out["roll_alerts"] = roll_alerts
    out["urgent_roll_count"] = sum(1 for x in roll_alerts if x["roll_status"] == "urgent")
    out["roll_soon_count"] = sum(1 for x in roll_alerts if x["roll_status"] == "roll_soon")
    out["intraday_pnl_rmb"] = round(intraday_pnl, 2)
    out["live_equity"] = round(float(out["equity"]) + intraday_pnl, 2)
    out["live_cum_pnl_rmb"] = round(out["live_equity"] - float(out["opening_futures_cash"]), 2)
    out["live_cum_return_on_total_pct"] = round(out["live_cum_pnl_rmb"] / max(float(out["total_capital"]), 1.0) * 100.0, 4)
    out["live_margin_used"] = round(live_margin_used, 2)
    out["live_notional_sum"] = round(live_notional_sum, 2)
    out["live_margin_ratio_pct"] = round(live_margin_used / max(out["live_equity"], 1.0) * 100.0, 2)
    out["live_safety_mult"] = round(out["live_equity"] / max(live_margin_used, 1.0), 2) if live_margin_used > 0 else 99.0
    out["live_quote_time"] = latest_qt
    out["observation_days"] = len(out.get("nav_history") or [])

    if spot_ending_nav is not None and spot_opening_cash is not None and spot_opening_cash > 0:
        # 现货模拟盘里已包含 13% 预留现金（零收益），叠加期货台账的净盈亏即为「现货+期货全口径联合净值」
        scale = float(spot_opening_cash) / max(float(out["total_capital"]), 1.0)
        fut_pnl_scaled = round(out["live_cum_pnl_rmb"] * scale, 2)
        combined_nav = round(float(spot_ending_nav) + fut_pnl_scaled, 2)
        combined_ret_pct = round((combined_nav / float(spot_opening_cash) - 1.0) * 100.0, 4)
        out["combined_with_spot"] = {
            "spot_opening_cash": round(float(spot_opening_cash), 2),
            "spot_ending_nav": round(float(spot_ending_nav), 2),
            "spot_return_pct": round((float(spot_ending_nav) / float(spot_opening_cash) - 1.0) * 100.0, 4),
            "futures_pnl_scaled_rmb": fut_pnl_scaled,
            "futures_contrib_pct": round(fut_pnl_scaled / float(spot_opening_cash) * 100.0, 4),
            "combined_nav": combined_nav,
            "combined_return_pct": combined_ret_pct,
        }
    return out


def list_all_futures_paper_summaries(*, include_live: bool = True) -> list[dict[str, Any]]:
    res = []
    for sid in (*fp.APEX_CTA_SPECS, fp.VANGUARD_FUT15):
        item = get_futures_paper_summary(sid, include_live=include_live)
        if item:
            res.append(item)
    return res
