"""组合高级分析：账本现金与持仓重建、风险模型和调仓方案。"""
from __future__ import annotations

import sqlite3
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from invest.app import kit
from invest.modules.data import classify_asset_sleeve, get_security, latest_asset_price, load_asset_price_series
from invest.modules.data.bars import DAILY_ROOT, _read_partitions
from invest.modules.data.corporate_actions import STD_CORPORATE_ACTIONS_PATH, load_corporate_actions
from invest.modules.data.index_bars import load_index_daily
from invest.modules.data.rates import treasury_yield
from invest.modules.ledger import Account, AccountState, Fill, apply_fill, load_seed, load_state, merge_actions
from invest.modules.ledger.core import apply_cash_dividend, compute_fees, sellable_qty
from invest.modules.ledger.rules import BrokerProfile
from invest.modules.screening.features import ex_date_factors
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT

ZERO = Decimal(0)
DEMO = "内置演示"
EXTERNAL = {"CASH_ADJUST", "DEPOSIT", "WITHDRAW", "WITHDRAWAL"}
INTERNAL = {"BUY_PRINCIPAL", "SELL_PROCEEDS", "FEE", "DIVIDEND", "DIVIDEND_TAX"}
CASH_ACTION = "CASH_DIVIDEND"
FRACTIONAL_TYPES = {"OTC_FUND", "GOLD_ACCUM"}
SLEEVE_LABELS = {"STOCK": "A 股权益", "GOLD": "黄金", "US_EQ": "美股", "BOND": "债券", "CB": "可转债", "CASH": "现金", "OTHER": "其他"}
TARGET_SCHEMA = """CREATE TABLE IF NOT EXISTS portfolio_target_weight (
    scope TEXT, security_id TEXT, weight TEXT NOT NULL, PRIMARY KEY(scope, security_id))"""


def list_accounts():
    if not ACCOUNTS_DB.exists():
        return [], []
    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "ledger_account" not in tables:
            return [], []
        if "account_profile" in tables:
            rows = conn.execute("SELECT a.account_id, a.account_type, a.cash, p.name FROM ledger_account a "
                                "LEFT JOIN account_profile p USING (account_id) "
                                "WHERE p.deleted_at IS NULL ORDER BY a.account_id")
        else:
            rows = conn.execute("SELECT account_id, account_type, cash, NULL FROM ledger_account ORDER BY account_id")
        usable = [(identity, kind, Decimal(cash), name or identity) for identity, kind, cash, name in rows]
    users = [row for row in usable if row[1] == "REAL" or
             (row[1] == "PAPER" and not row[0].startswith(("SIM:", "PORT:")))]
    simulated = [row for row in usable if row[1] == "PAPER" and row[0].startswith("SIM:")]
    return users, simulated


def _rules():
    return kit.cached("portfolio-pro-fee-rules", 3600, lambda: load_seed(SEED_ROOT / "A股交易规则种子.csv"))


def _market(ids, start, end):
    """批量扫描年度分区，保留原价用于账本，复权价仅用于收益样本。"""
    source = (_read_partitions(DAILY_ROOT, start, end, [("security_id", "in", sorted(ids))])
              if ids else pd.DataFrame())
    raw = {sid: pd.Series(dtype=float) for sid in ids}
    if not source.empty:
        source = source.loc[source.trading_date.between(start, end) & source.close.gt(0)]
        for sid, part in source.groupby("security_id"):
            raw[sid] = part.set_index("trading_date").close.astype(float).sort_index()
    exists = STD_CORPORATE_ACTIONS_PATH.exists()
    all_actions = kit.cached(("portfolio-pro-actions", end), 300, load_corporate_actions) if ids and exists else pd.DataFrame()
    selected = all_actions[all_actions.security_id.isin(ids)] if not all_actions.empty else all_actions
    actions = defaultdict(list)
    for row in merge_actions(selected.to_dict("records")):
        if row["implemented"] and row["ex_date"] is not None and row["ex_date"] <= end:
            actions[row["security_id"]].append(row)
    adjusted = {}
    for sid, series in raw.items():
        steps = np.ones(len(series))
        events = [r for r in actions[sid] if not series.empty and r["ex_date"] > series.index[0]]
        if events:
            for factor in ex_date_factors(list(series.index), series.to_numpy(), pd.DataFrame(events)):
                steps[factor["position"]] *= factor["price_k"]
        adjusted[sid] = series * steps.cumprod()
    index = load_index_daily("000300", start, end).set_index("trading_date").close.astype(float)
    return raw, adjusted, actions, index.where(index.gt(0)).dropna(), exists


def _demo(spec, raw, actions, rules):
    """明确标识的内存演示，股价与公司行动来自本地数据。"""
    ids, end = spec
    common = sorted(set(raw[ids[0]].index) & set(raw[ids[1]].index))
    start = common[0] if common else end
    state = AccountState(Account(DEMO, "PAPER", opening_cash=Decimal("100000"), opening_as_of=start), rules=rules)
    if len(common) < 3:
        return state
    for i, sid in enumerate(ids):
        day = common[i + 1]
        fill = Fill(f"演示{i}", None, sid, "SSE", "MAIN", "STOCK", "BUY", 1000,
                    Decimal(str(raw[sid].loc[day])), day, datetime.combine(day, datetime.min.time(), kit.BJ), "PAPER")
        apply_fill(state, fill, [], calendar)
        for action in actions[sid]:
            if action["action_type"] == CASH_ACTION and action["ex_date"] > day and action["cash_per_share"]:
                apply_cash_dividend(state, sid, action["cash_per_share"], action["ex_date"],
                                    action["pay_date"] or action["ex_date"])
    return state.advance_to(end)


def _lots(state):
    """当前批次（包括零余额）与逐笔卖出分摊还原登记日数量。"""
    fills = {fill.fill_id: fill for fill in state.fills}
    sales = defaultdict(list)
    for item in state.lot_close_allocations:
        sales[item.lot_id].append((fills[item.fill_id].trading_date, item.qty, item.cost_released))
    for lot in state.lots:
        yield lot, sorted(sales[lot.lot_id], key=lambda sale: sale[0])


def dividend_rate(acquired, disposed):
    """按自然月与周年，月末及闰日由日历偏移处理。"""
    start = pd.Timestamp(acquired)
    if disposed <= (start + pd.DateOffset(months=1)).date():
        return Decimal("0.20")
    if disposed <= (start + pd.DateOffset(years=1)).date():
        return Decimal("0.10")
    return ZERO


def dividends(states, actions, holdings, end):
    rows, missing, unbooked = [], set(), set()
    remaining_net = defaultdict(Decimal)
    for state in states:
        booked = defaultdict(Decimal)
        for item in state.receivables:
            booked[item.security_id, item.ex_date] += item.amount
        gross_by_action = defaultdict(Decimal)
        for lot, sales in _lots(state):
            security = holdings[lot.security_id]
            if security["instrument_type"] in FRACTIONAL_TYPES:
                continue
            for action in actions[lot.security_id]:
                if action["action_type"] != CASH_ACTION or not action["cash_per_share"]:
                    continue
                ex = action["ex_date"]
                record = action["record_date"] or ex - timedelta(days=1)
                if lot.acquired_trading_date is None:
                    if (lot.security_id, ex) not in booked:
                        continue
                    missing.add(security["code"])
                    continue
                if lot.acquired_trading_date > record:
                    continue
                pieces = [(day, qty, cost) for day, qty, cost in sales if record < day <= end]
                if lot.qty_remaining:
                    pieces.append((None, lot.qty_remaining, lot.cost_basis))
                for sold, qty, cost in pieces:
                    if security["instrument_type"] == "STOCK":
                        rate = dividend_rate(lot.acquired_trading_date, sold or end)
                    else:
                        rate = None
                    gross = action["cash_per_share"] * qty
                    net = None if rate is None else gross * (1 - rate)
                    gross_by_action[(lot.security_id, ex)] += gross
                    if sold is None:
                        if net is None:
                            missing.add(security["code"])
                        else:
                            remaining_net[lot.security_id] += net
                    basis = None if cost is None or lot.basis_status != "CONFIRMED" else cost / qty
                    rows.append(dict(account=state.account.account_id, code=security["code"], name=security["name"],
                                     acquired=lot.acquired_trading_date, ex=ex, lot=lot.lot_id, sold=sold, qty=qty,
                                     gross=gross, rate=rate, tax=None if rate is None else gross * rate,
                                     net=net, basis=basis, net_basis=None if basis is None or net is None else basis - net / qty))
        for (sid, ex), gross in gross_by_action.items():
            if ex >= state.account.opening_as_of and booked.get((sid, ex)) != gross:
                unbooked.add(holdings[sid]["code"])
    return rows, missing, unbooked, remaining_net


def xirr(flows):
    """求 Σ CF/(1+r)^(天数/365)=0。在 log(1+r) 上做带括区的牛顿迭代。"""
    flows = sorted((day, float(amount)) for day, amount in flows.items() if amount)
    if len(flows) < 2 or min(v for _, v in flows) >= 0 or max(v for _, v in flows) <= 0:
        return None
    t = np.array([(day - flows[0][0]).days / 365 for day, _ in flows])
    cf = np.array([amount for _, amount in flows])

    def evaluate(x):
        exponent = -x * t
        pv = np.exp(exponent - exponent.max()) * cf
        scale = np.abs(pv).sum()
        return pv.sum() / scale, -(pv * t).sum() / scale

    grid = np.r_[-32., np.linspace(-10, 10, 81), 32.]
    values = [evaluate(x)[0] for x in grid]
    brackets = [(lo, hi) for lo, hi, a, b in zip(grid[:-1], grid[1:], values[:-1], values[1:])
                if a * b <= 0]
    if not brackets:
        return None
    lo, hi = min(brackets, key=lambda pair: abs(sum(pair)))
    sign = np.sign(evaluate(lo)[0])
    x = min(max(0.0, lo), hi)
    for _ in range(100):
        value, slope = evaluate(x)
        if abs(value) < 1e-13:
            return float(np.expm1(x))
        if np.sign(value) == sign:
            lo = x
        else:
            hi = x
        step = x - value / slope if slope else lo
        x = step if lo < step < hi else (lo + hi) / 2
    return None


def _sessions(start, end):
    return list(calendar.trading_days_between("SSE", start, end))


def _prices(raw, sessions):
    """缺价最多沿用 10 个开市日，非交易日取最近开市日估值。"""
    return {sid: series.reindex(sessions).ffill(limit=10) for sid, series in raw.items()}


def returns(states, prices, index, sessions, end, unbooked):
    """日末流量口径：先用 (日末资产 − 外部流量) / 旧份额定价，再申赎。"""
    result = dict(twr=None, twr_annual=None, xirr=None, max_drawdown=None, curve=[], reason=None)
    if unbooked:
        return dict(result, reason=f"分红权益与账本未对齐：{'、'.join(sorted(unbooked))}")
    start = min(state.account.opening_as_of for state in states)
    cash_events, external, qty_events, accrual = (defaultdict(Decimal), defaultdict(Decimal),
                                                 defaultdict(list), defaultdict(Decimal))
    for state in states:
        account = state.account
        opening = account.opening_as_of
        if any(lot.origin == "OPENING" for lot in state.lots):
            return dict(result, reason="有快照期初持仓，缺可核对的期初资产与完整流水")
        if any(fill.trading_date < opening for fill in state.fills) or any(m.effective_date < opening for m in state.cash_movements):
            return dict(result, reason="账本存在期初日期之前的成交或资金流水")
        if any(m.movement_type not in EXTERNAL | INTERNAL for m in state.cash_movements):
            return dict(result, reason="账本存在未分类现金流水")
        if account.opening_cash + sum((m.signed_amount for m in state.cash_movements), ZERO) != state.cash:
            return dict(result, reason="账本现金余额与流水未对齐")
        external[opening] += account.opening_cash
        cash_events[opening] += account.opening_cash
        expected = defaultdict(int)
        for fill in state.fills:
            qty = fill.qty if fill.side == "BUY" else -fill.qty
            qty_events[fill.trading_date].append((fill.security_id, qty))
            if fill.trading_date <= end:
                expected[fill.security_id] += qty
        for lot, sales in _lots(state):
            if lot.origin == "BONUS":
                ex_date = date.fromisoformat(lot.lot_id.split(":", 2)[1])
                qty = lot.qty_remaining + sum(sale[1] for sale in sales)
                qty_events[ex_date].append((lot.security_id, qty))
                if ex_date <= end:
                    expected[lot.security_id] += qty
        actual = defaultdict(int)
        for lot in state.lots:
            actual[lot.security_id] += lot.qty_remaining
        if {k: v for k, v in expected.items() if v} != {k: v for k, v in actual.items() if v}:
            return dict(result, reason="期末批次与历史成交、送转数量未对齐")
        for movement in state.cash_movements:
            cash_events[movement.effective_date] += movement.signed_amount
            if movement.movement_type in EXTERNAL:
                external[movement.effective_date] += movement.signed_amount
        dividend_days = {m.ref: m.effective_date for m in state.cash_movements if m.movement_type == "DIVIDEND"}
        for item in state.receivables:
            accrual[item.ex_date] += item.amount
            if item.ref in dividend_days:
                accrual[dividend_days[item.ref]] -= item.amount

    days = sorted(d for d in set(sessions) | cash_events.keys() | qty_events.keys() | accrual.keys() | {end}
                  if start <= d <= end)
    cash, receivable, units, nav = ZERO, ZERO, ZERO, Decimal(1)
    quantities = defaultdict(int)
    nav_path = []
    missing = None
    for day in days:
        cash += cash_events[day]
        receivable += accrual[day]
        for sid, delta in qty_events[day]:
            quantities[sid] += delta
        position = bisect_right(sessions, day) - 1
        marks = [(qty, prices[sid].iloc[position] if position >= 0 else np.nan)
                 for sid, qty in quantities.items() if qty]
        if any(pd.isna(price) for _, price in marks):
            missing = missing or day
            continue
        equity = cash + receivable + sum((qty * Decimal(str(price)) for qty, price in marks), ZERO)
        if missing:
            continue
        flow = external[day]
        before = equity - flow
        if units > 0:
            nav = before / units
            if nav <= 0 or equity < 0:
                missing = day
                continue
        elif flow <= 0 or equity <= 0:
            if equity != 0 or flow != 0:
                missing = day
            continue
        else:
            # 首次入金是期初本金。同日成交损益归首日，不进入申赎金额。
            units = flow / nav
            nav *= equity / flow
            nav_path.append((day, float(nav)))
            continue
        units = equity / nav
        nav_path.append((day, float(nav)))
    investor = {day: -amount for day, amount in external.items() if day <= end}
    terminal_marks = [(qty, prices[sid].iloc[-1] if sessions else np.nan)
                      for sid, qty in quantities.items() if qty]
    if not any(pd.isna(price) for _, price in terminal_marks):
        terminal = cash + receivable + sum((qty * Decimal(str(price)) for qty, price in terminal_marks), ZERO)
        investor[end] = investor.get(end, ZERO) + terminal
        result["xirr"] = xirr(investor)
    if missing:
        return dict(result, reason=f"{missing} 起有缺价或非正单位净值，无法完整链接 TWR")
    if not nav_path:
        return dict(result, reason="没有可计份额的期初本金或外部入金")
    baseline = index.loc[:nav_path[0][0]]
    benchmark_start = baseline.iloc[-1] if not baseline.empty else None
    peak = 1.0
    drawdown = 0.0
    for day, unit in nav_path:
        peak = max(peak, unit)
        drawdown = max(drawdown, 1 - unit / peak)
        price = index.get(day)
        if price is None and day not in sessions:
            latest = index.loc[:day]
            price = latest.iloc[-1] if not latest.empty else None
        result["curve"].append([str(day), unit, float(price / benchmark_start)
                                if benchmark_start is not None and price is not None else None])
    elapsed = (nav_path[-1][0] - nav_path[0][0]).days
    twr_annual = nav_path[-1][1] ** (365 / elapsed) - 1 if elapsed else None
    return dict(result, twr=nav_path[-1][1] - 1, twr_annual=twr_annual, max_drawdown=drawdown)


def _beta(asset, benchmark):
    pair = pd.concat([asset, benchmark], axis=1).dropna()
    if len(pair) < 2 or pair.iloc[:, 1].var() <= 0:
        return None
    return float(pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var())


def _var(portfolio, equity):
    """正值表示损失，历史 CVaR 精确积最差 (1−p) 的经验概率质量。"""
    normal = NormalDist()
    rows = []
    for horizon in (1, 10):
        rolling = portfolio if horizon == 1 else (1 + portfolio).rolling(horizon).apply(np.prod, raw=True) - 1
        losses = np.sort(-rolling.dropna().to_numpy())[::-1]
        for confidence in (.95, .99):
            tail = 1 - confidence
            hist_var = hist_cvar = normal_var = normal_cvar = None
            if len(losses):
                mass = len(losses) * tail
                full = min(int(mass), len(losses) - 1)
                hist_var = float(losses[max(0, int(np.ceil(mass - 1e-12)) - 1)])
                hist_cvar = float((losses[:full].sum() + (mass - full) * losses[full]) / mass)
            sample = portfolio.dropna()
            if len(sample) >= 2:
                mean = -horizon * sample.mean()
                sigma = horizon ** .5 * sample.std()
                z = normal.inv_cdf(confidence)
                normal_var = float(mean + sigma * z)
                normal_cvar = float(mean + sigma * normal.pdf(z) / tail)
            rows.append(dict(horizon=horizon, confidence=confidence, count=len(losses),
                             rates=[hist_var, hist_cvar, normal_var, normal_cvar],
                             amounts=[None if value is None else float(equity) * value
                                      for value in (hist_var, hist_cvar, normal_var, normal_cvar)]))
    return rows


def risk(holdings, adjusted, index, sessions, equity, rf):
    ids = [h["sid"] for h in holdings]
    changes = pd.DataFrame({sid: adjusted[sid].reindex(sessions).pct_change(fill_method=None) for sid in ids}, index=sessions)
    market = index.reindex(sessions).pct_change(fill_method=None)
    matrix, high = [], []
    for i, sid in enumerate(ids):
        for j, other in enumerate(ids):
            pair = changes[[sid, other]].dropna()
            left, right = pair.iloc[:, 0], pair.iloc[:, 1]
            value = float(left.corr(right)) if len(pair) >= 2 and left.nunique() > 1 and right.nunique() > 1 else np.nan
            finite = value if np.isfinite(value) else None
            matrix.append([i, j, finite, len(pair)])
            if j > i and finite is not None and finite > .75:
                high.append((holdings[i], holdings[j], finite))
    betas = {sid: _beta(changes[sid], market) for sid in ids}
    portfolio = pd.Series(np.nan, index=sessions, dtype=float)
    if equity is not None and equity > 0 and ids:
        weights = [float(h["value"] / equity) for h in holdings]
        portfolio = changes.mul(weights, axis=1).sum(axis=1, min_count=len(ids))
    sample = portfolio.dropna()
    volatility = float(sample.std() * np.sqrt(252)) if len(sample) >= 2 else None
    sharpe = float((sample.mean() * 252 - rf) / volatility) if volatility and rf is not None else None
    return dict(matrix=matrix, high=high, betas=betas, beta=_beta(portfolio, market), count=len(sample),
                benchmark_count=int(pd.concat([portfolio, market], axis=1).dropna().shape[0]),
                volatility=volatility, sharpe=sharpe, var=_var(portfolio, equity),
                vine_stress=_vine_conditional_stress(sample, equity))


_VINE_ASSETS_CACHE: pd.DataFrame | None = None
_VINE_STRESS_CACHE: dict[tuple, dict] = {}


def _load_vine_macro_returns() -> pd.DataFrame | None:
    global _VINE_ASSETS_CACHE
    if _VINE_ASSETS_CACHE is not None:
        return _VINE_ASSETS_CACHE
    p = Path(r"N:\投资系统\数据\std\other_assets\long_horizon_extended.parquet")
    if not p.is_file():
        return None
    try:
        df = pd.read_parquet(p, columns=["trading_date", "hs300_tri", "gold_cny_tr", "ndx100_cny_tr"])
        df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
        df = df.set_index("trading_date").sort_index().ffill().pct_change().dropna()
        df.columns = ["hs300", "gold", "ndx"]
        _VINE_ASSETS_CACHE = df
        return df
    except Exception:
        return None


def _vine_conditional_stress(portfolio_ret: pd.Series, equity: Decimal | None) -> dict | None:
    """基于 skfolio VineCopula 的跨资产联合尾部条件压力测试（两日累计，已过 107 个月样本外 5%/1% 尾部命中率校准）。"""
    if equity is None or equity <= 0 or len(portfolio_ret) < 60:
        return None
    eq_f = float(equity)
    key = (len(portfolio_ret), str(portfolio_ret.index[-1]), round(float(portfolio_ret.mean()), 7), round(eq_f, 0))
    if key in _VINE_STRESS_CACHE:
        return _VINE_STRESS_CACHE[key]
    macro = _load_vine_macro_returns()
    if macro is None:
        return None
    try:
        import warnings
        from skfolio.distribution import VineCopula

        p_ser = portfolio_ret.copy()
        p_ser.index = [d.date() if hasattr(d, "date") else d for d in p_ser.index]
        df = pd.concat([macro, p_ser.rename("portfolio")], axis=1).dropna()
        if len(df) < 60:
            return None
        two = ((1.0 + df).rolling(2).apply(np.prod, raw=True) - 1.0).dropna()
        if len(two) < 50:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vc = VineCopula(central_assets=["hs300", "gold"], n_jobs=1, random_state=7).fit(two)
            scenarios = [
                ("沪深 300 两日 -3%", {"hs300": -0.03}),
                ("沪深 300 两日 -5%", {"hs300": -0.05}),
                ("股金双杀：沪深 300 -3% 且黄金 -8%", {"hs300": -0.03, "gold": -0.08}),
                ("中美共振：沪深 300 -3% 且纳指 -5%", {"hs300": -0.03, "ndx": -0.05}),
            ]
            rows = []
            for label, cond in scenarios:
                sim = pd.DataFrame(vc.sample(n_samples=6000, conditioning=cond), columns=two.columns)
                p_sim = np.asarray(sim["portfolio"], dtype=float)
                p_sim = p_sim[np.isfinite(p_sim)]
                if p_sim.size < 100:
                    continue
                med = float(np.median(p_sim))
                q05 = float(np.quantile(p_sim, 0.05))
                q01 = float(np.quantile(p_sim, 0.01))
                es05 = float(p_sim[p_sim <= q05].mean())
                es01 = float(p_sim[p_sim <= q01].mean())
                rows.append({
                    "name": label,
                    "median_ret": med,
                    "median_rmb": med * eq_f,
                    "cvar5_ret": es05,
                    "cvar5_rmb": es05 * eq_f,
                    "cvar1_ret": es01,
                    "cvar1_rmb": es01 * eq_f,
                })
        if not rows:
            return None
        out = {
            "rows": rows,
            "sample_days": int(len(two)),
            "start_date": str(two.index[0]),
            "end_date": str(two.index[-1]),
        }
        if len(_VINE_STRESS_CACHE) > 32:
            _VINE_STRESS_CACHE.clear()
        _VINE_STRESS_CACHE[key] = out
        return out
    except Exception:
        return None


def stress(holdings, equity, betas, custom=-.10):
    scenarios = [("沪深 300 单日下跌", -.07), ("连续暴跌", -.20), ("高波动流动性冲击", -.30), ("自定义", custom)]
    missing = [h["code"] for h in holdings if betas[h["sid"]] is None or h["value"] is None]
    rows = []
    for name, shock in scenarios:
        loss = drawdown = None
        if holdings and not missing and equity is not None and equity > 0:
            loss = -sum(float(h["value"]) * max(-1., betas[h["sid"]] * shock) for h in holdings)
            drawdown = loss / float(equity)
        rows.append(dict(name=name, shock=shock, loss=loss, drawdown=drawdown))
    return rows, missing


def attribution(holdings, adjusted, index, sessions):
    """Brinson–Fachler 单期分解，期初的固定持有数量权重对比同池等权代理。"""
    if not holdings or any(h["value"] is None for h in holdings):
        return None
    ids = [h["sid"] for h in holdings]
    levels = pd.DataFrame({sid: adjusted[sid].reindex(sessions) for sid in ids}, index=sessions).dropna()
    if len(levels) < 2:
        return None
    paired = levels.index.intersection(index.index)
    if len(paired) >= 2:
        levels = levels.loc[paired]
    start, end = levels.index[0], levels.index[-1]
    # 后复权价的首末比是总收益近似；跨证券权重须用同日原价。
    values = np.array([float(h["qty"]) * h["raw"].loc[start] for h in holdings])
    wp = values / values.sum()
    wb = np.full(len(ids), 1 / len(ids))
    returns_ = (levels.iloc[-1] / levels.iloc[0] - 1).to_numpy()
    proxy = float(wb @ returns_)
    portfolio = float(wp @ returns_)
    groups = defaultdict(list)
    for position, holding in enumerate(holdings):
        groups[holding["group"]].append(position)
    rows = []
    for group, positions in sorted(groups.items()):
        p, b, r = wp[positions], wb[positions], returns_[positions]
        p_weight, b_weight = p.sum(), b.sum()
        rp, rb = p @ r / p_weight, b @ r / b_weight
        effect = [(p_weight - b_weight) * (rb - proxy), b_weight * (rp - rb), (p_weight - b_weight) * (rp - rb)]
        rows.append(dict(group=group, wp=float(p_weight), wb=float(b_weight), rp=float(rp), rb=float(rb),
                         effects=[float(x) for x in effect], total=float(sum(effect))))
    actual = float(index[end] / index[start] - 1) if start in index and end in index else None
    return dict(rows=rows, start=start, end=end, portfolio=portfolio, proxy=proxy,
                active=portfolio - proxy, actual=actual, basis=None if actual is None else proxy - actual,
                active_index=None if actual is None else portfolio - actual)


def _account_holdings(state, securities, raw, prices, day):
    lots = defaultdict(list)
    for lot in state.lots:
        if lot.qty_remaining:
            lots[lot.security_id].append(lot)
    rows = []
    for sid, items in lots.items():
        security = securities[sid]
        qty = sum(lot.qty_remaining for lot in items)
        type_ = security["instrument_type"]
        sleeve = classify_asset_sleeve({**security, "security_id": sid})
        fractional = type_ in FRACTIONAL_TYPES
        price_note = None
        if fractional:
            price, price_date, price_note = latest_asset_price(security, day)
            group = "场外基金" if type_ == "OTC_FUND" else "积存金"
            unit = "份" if type_ == "OTC_FUND" else "克"
        else:
            recent = prices[sid].iloc[-1] if len(prices[sid]) else np.nan
            price = None if pd.isna(recent) else Decimal(str(recent))
            price_date = raw[sid].index[-1] if not raw[sid].empty else None
            board = security["board"]
            board_label = {"MAIN": "主板", "STAR": "科创板", "CHINEXT": "创业板", "BSE": "北交所"}.get(board, board)
            group = f"股票 · {board_label}" if type_ == "STOCK" else type_
            unit = "股" if type_ == "STOCK" else "份"
        cost = sum((lot.cost_basis for lot in items), ZERO) if all(
            lot.basis_status == "CONFIRMED" and lot.cost_basis is not None for lot in items) else None
        rows.append(dict(sid=sid, code=security["code"], name=security["name"], group=group,
                         security=security, qty=qty, raw=raw[sid], price=price, sleeve=sleeve,
                         price_date=price_date, price_note=price_note, unit=unit, fractional=fractional,
                         sellable=sellable_qty(state, sid, day),
                         value=None if price is None else qty * price, cost=cost,
                         sellable_unknown=sum(lot.qty_remaining for lot in items if lot.sellable_from is None)))
    return rows


def _exposure(holdings, cash, receivable):
    value = sum((h["value"] for h in holdings), ZERO) if all(h["value"] is not None for h in holdings) else None
    equity = None if value is None else cash + receivable + value
    return value, equity


def analyze(identities, end):
    demo = identities == (DEMO,)
    rules = _rules()
    market_start = end - timedelta(days=380)
    securities = kit.securities().set_index("security_id").to_dict("index")
    if demo:
        ids = {sid for sid, item in securities.items() if item["code"] in ("600036", "600941") and item["exchange"] == "SSE"}
        spec = (sorted(ids), end)
        start = market_start
    else:
        with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
            states = [load_state(conn, identity, rules) for identity in identities]
        start = min([market_start, *(state.account.opening_as_of for state in states)])
        ids = {lot.security_id for state in states for lot in state.lots} | {
            fill.security_id for state in states for fill in state.fills}
    start -= timedelta(days=30)
    securities = {sid: get_security(sid, end) for sid in ids}
    fractional = {sid for sid, security in securities.items() if security["instrument_type"] in FRACTIONAL_TYPES}
    raw, adjusted, actions, index, action_coverage = _market(ids - fractional, start, end)
    for sid in fractional:
        raw[sid], total_return = load_asset_price_series(securities[sid], start, end)
        adjusted[sid] = total_return.reindex(raw[sid].index).dropna()
    if demo:
        states = [_demo(spec, raw, actions, rules)] if len(ids) == 2 else []
    for state in states:
        state.advance_to(end)
    sessions = _sessions(start, end)
    prices = _prices(raw, sessions)
    accounts, combined = [], {}
    for state in states:
        rows = _account_holdings(state, securities, raw, prices, end)
        receivable = sum((item.amount for item in state.receivables if not item.settled and item.ex_date <= end), ZERO)
        value, equity = _exposure(rows, state.cash, receivable)
        accounts.append(dict(identity=state.account.account_id, cash=state.cash, receivable=receivable,
                             value=value, equity=equity, holdings=rows))
        for row in rows:
            sid = row["sid"]
            if sid not in combined:
                combined[sid] = row.copy()
                continue
            total = combined[sid]
            for field in ("qty", "sellable", "sellable_unknown", "value", "cost"):
                total[field] = None if total[field] is None or row[field] is None else total[field] + row[field]
    holdings = sorted(combined.values(), key=lambda row: (row["value"] is None, -(row["value"] or ZERO), row["code"]))
    cash = sum((a["cash"] for a in accounts), ZERO)
    receivable = sum((a["receivable"] for a in accounts), ZERO)
    value, equity = _exposure(holdings, cash, receivable)
    dividend_rows, unknown, unbooked, remaining_net = dividends(states, actions, securities, end)
    unknown |= {h["code"] for h in holdings if not h["fractional"] and (not action_coverage or not actions[h["sid"]])}
    unknown |= {securities[lot.security_id]["code"] for state in states for lot in state.lots
                if lot.qty_remaining and lot.acquired_trading_date is None and lot.security_id not in fractional}
    for h in holdings:
        h["weight"] = h["value"] / value if value else None
        h["nav_weight"] = h["value"] / equity if h["value"] is not None and equity is not None and equity > 0 else None
        h["original_basis"] = h["cost"] / h["qty"] if h["cost"] is not None else None
        h["net_basis"] = ((h["cost"] - remaining_net[h["sid"]]) / h["qty"]
                          if h["cost"] is not None and not h["fractional"] and h["code"] not in unknown else None)
    weights = [h["weight"] for h in holdings] if value else []
    risk_start = end - timedelta(days=365)
    # 用窗口前一交易日收盘价算窗口首日收益。
    recent = [d for d in sessions if d >= risk_start]
    prefix = [d for d in sessions if d < risk_start][-1:]
    rate = treasury_yield(end)["value"] if holdings else None
    risk_data = risk(holdings, adjusted, index, prefix + recent, equity if value is not None else None,
                     float(rate) if rate is not None else None)
    performance = returns(states, prices, index, sessions, end, unbooked) if states else dict(
        twr=None, twr_annual=None, xirr=None, max_drawdown=None, curve=[], reason="本地行情没有可用的演示标的")
    return dict(accounts=accounts, holdings=holdings, cash=cash, receivable=receivable, value=value, equity=equity,
                end=end, risk_start=risk_start, hhi=sum(w*w for w in weights) if weights else None,
                top5=sum(weights[:5]) if weights else None, risk=risk_data, rate=rate, performance=performance,
                attribution=attribution(holdings, adjusted, index, recent), dividend_rows=dividend_rows,
                dividend_unknown=sorted(unknown), unbooked=sorted(unbooked), rules=rules)


def load_targets(scope):
    if scope is None or not ACCOUNTS_DB.exists():
        return {}
    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='portfolio_target_weight'").fetchone()
        if not exists:
            return {}
        return {sid: Decimal(weight) for sid, weight in conn.execute(
            "SELECT security_id, weight FROM portfolio_target_weight WHERE scope=?", (scope,))}


def save_targets(scope, targets):
    with closing(sqlite3.connect(ACCOUNTS_DB)) as conn, conn:
        conn.execute(TARGET_SCHEMA)
        conn.execute("DELETE FROM portfolio_target_weight WHERE scope=?", (scope,))
        conn.executemany("INSERT INTO portfolio_target_weight VALUES (?, ?, ?)",
                         [(scope, sid, str(weight)) for sid, weight in targets.items()])


def rebalance(model, targets, cash_change):
    """先卖后买，按目标缺口优先分配现金，手续费在成交量确定时复算。"""
    holdings = model["holdings"]
    if not holdings or model["equity"] is None:
        return dict(reason="完整持仓价格不可用")
    if any(not ZERO <= weight <= 1 for weight in targets.values()) or sum(targets.values()) > 1:
        return dict(reason="目标权重需在 0% 至 100% 之间，且合计最多 100%")
    equity = model["equity"] + cash_change
    if equity <= 0:
        return dict(reason="现金变动后的组合净资产须为正")
    state = AccountState(Account("调仓测算", "PAPER", opening_cash=ZERO, opening_as_of=model["end"]), rules=model["rules"])
    broker = BrokerProfile()

    def fee(holding, shares):
        if not shares:
            return ZERO
        security = holding["security"]
        sid, day = holding["sid"], model["end"]
        instrument = state.rules.rule_instrument_type(sid, security["exchange"], holding["code"],
                                                     security["instrument_type"], day, security=security)
        fill = Fill(sid, None, sid, security["exchange"], security["board"], instrument,
                    "BUY" if shares > 0 else "SELL", abs(shares), holding["price"], day,
                    datetime.combine(day, datetime.min.time(), kit.BJ), "PAPER")
        return sum((item.amount for item in compute_fees(fill, state, broker, state.rules)), ZERO)

    cash = model["cash"] + cash_change
    rows = []
    for h in holdings:
        weight = targets[h["sid"]]
        difference = weight * equity - h["value"]
        desired = 0 if h.get("fractional") else int(difference / (h["price"] * 100)) * 100
        shares = -min(-desired, h["sellable"] // 100 * 100) if desired < 0 else 0
        fees = fee(h, shares)
        cash -= shares * h["price"] + fees
        rows.append(dict(holding=h, weight=weight, difference=difference, desired=desired,
                         shares=shares, fees=fees, sell_limited=desired < shares))
    for row in sorted(rows, key=lambda item: item["difference"], reverse=True):
        if row["desired"] <= 0:
            continue
        holding = row["holding"]
        lot_cost = 100 * holding["price"]
        lo, hi = 0, min(row["desired"] // 100, max(0, int(cash / lot_cost)))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if mid * lot_cost + fee(holding, mid * 100) <= cash:
                lo = mid
            else:
                hi = mid - 1
        row["shares"] = lo * 100
        row["fees"] = fee(holding, row["shares"])
        cash -= lo * lot_cost + row["fees"]
    fees = sum((row["fees"] for row in rows), ZERO)
    final_equity = equity - fees
    for row in rows:
        h = row["holding"]
        row["amount"] = abs(row["shares"]) * h["price"]
        row["actual"] = (h["qty"] + row["shares"]) * h["price"] / final_equity
        row["deviation"] = row["actual"] - row["weight"]
    return dict(rows=rows, cash=cash, fees=fees, reason=None)
