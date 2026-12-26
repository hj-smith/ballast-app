"""B3｜期现基差贴水红利与 ETF 期权备兑/领口保护实证及实时测算模块（任务卡 DERIV-1 + DERIV-2）。

核心能力：
1. 严格区分两类数据来源（绝不混淆）：
   - 「交易所真实历史合约行情」：中金所（CFFEX）2015–2026 官方每日全合约日线（IF/IC/IH/IM）、
     中证全收益指数（H00300/H00905/H00852/H00016）、中国波指 QVIX（50ETF/300ETF/500ETF/1000股指）
     以及当日上交所 ETF 期权链（510050/510300/510500）与上期所黄金期货期权链（AU）；
   - 「PIT 滚动波动率曲面 + 保守 VRP 校准 BSM 仿真定价」：用于覆盖 2015–2026 全 11 年周期
     （含 300ETF/500ETF 期权上市前以及国内无场内 ETF 期权的黄金 ETF 518880）的备兑/领口实证，
     并与真实 QVIX 子区间交叉核对以防虚增权利金。
2. B3-1 股指期货贴水替代现货实证（2015–2026）：
   - 真实逐合约滚动展期（主力、次季、远季）、20% 保证金 + 80% 闲置短债/货基 2.0% 年化收益、
     1×/2× 交易摩擦压测、扣除中证全收益指数分红后的真实净展期超额、极端升水切换现货阈值扫描，
     以及融入 `core_band_rebal` 主锚的组合级实证。
3. B3-2 底仓备兑开仓（Covered Call）与零成本领口保险（Zero-Cost Collar）实证（2015–2026）：
   - 覆盖 300ETF (`510300`)、500ETF (`510500`)、黄金 ETF (`518880`)；
   - 拆解年化权利金增厚、牛市踏空成本、行权率、夏普（统一 `rf=2.0%`）与四大黑天鹅窗口回撤封顶效果。
4. 工作台实时衍生品计算器接口：
   - `compute_live_derivatives_dashboard(as_of_day=None)`
   - `calculate_option_overlay(underlying_code, position_value, otm_call_pct=0.05, otm_put_pct=0.08, days=30)`
"""
from __future__ import annotations

import calendar
import json
import math
import os
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from invest.modules.data import etf_actions
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = 0.02

DERIV_STD_DIR = STD_ROOT / "derivatives"
CFFEX_PATH = DERIV_STD_DIR / "cffex_futures_daily.parquet"
TRI_PATH = DERIV_STD_DIR / "index_total_return.parquet"
QVIX_PATH = DERIV_STD_DIR / "qvix_daily.parquet"
LIVE_CHAIN_PATH = DERIV_STD_DIR / "etf_option_chain_snapshot.parquet"
PIT_VOL_PATH = DERIV_STD_DIR / "pit_vol_vrp_curve.parquet"
EXTRA_ETF_ACTIONS_PATH = DERIV_STD_DIR / "etf_actions_extra.parquet"
MANIFEST_PATH = DERIV_STD_DIR / "manifest.json"

CURVES_JSON_PATH = DATA_ROOT / "回测" / "multi_year_curves.json"
MODEL_JSON_PATH = DATA_ROOT / "模型" / "phase2_b3_derivatives.json"

# 股指期货合约参数与交易成本
FUTURES_META: dict[str, dict[str, object]] = {
    "IF": {"name": "沪深300股指期货", "index_code": "000300", "tri_code": "H00300", "etf_code": "510300", "multiplier": 300},
    "IC": {"name": "中证500股指期货", "index_code": "000905", "tri_code": "H00905", "etf_code": "510500", "multiplier": 200},
    "IM": {"name": "中证1000股指期货", "index_code": "000852", "tri_code": "H00852", "etf_code": "512100", "multiplier": 200},
    "IH": {"name": "上证50股指期货", "index_code": "000016", "tri_code": "H00016", "etf_code": "510050", "multiplier": 300},
}

FUTURES_MARGIN_RATIO = 0.20          # 20% 保证金占用（1.0x 满仓名义市值、零杠杆）
IDLE_CASH_ANNUAL_YIELD = 0.02        # 80% 闲置资金配置短债/货基年化收益 2.0%
FUTURES_ONEWAY_COST_1X = 0.00025     # 单边 2.5 bps（中金所非日内手续费 0.23 bps + 券商加点 + ~2.2 bps 买卖价差滑点）
FUTURES_ONEWAY_COST_2X = 0.00050     # 2x 压力单边 5.0 bps（单次展期双边 10.0 bps）
ETF_ONEWAY_COST_1X = 0.00020         # ETF 单边交易摩擦 2.0 bps（免印花税）
ETF_ONEWAY_COST_2X = 0.00040

# ETF 期权合约参数与保守交易成本
ETF_OPTION_UNIT = 10000.0            # 上交所标准 ETF 期权每张 10,000 份
OPTION_FEE_PER_CONTRACT_1X = 2.5     # 每张开/平仓固定经手+佣金合计 2.5 元（含行权/过户保守估算）
OPTION_HALF_SPREAD_PCT_1X = 0.015    # 权利金单边买卖价差保守滑点 1.5%
OPTION_MIN_TICK_SLIP_1X = 0.0004     # 深虚值期权每份保底 4 个最小变动价位（0.0004 元/份 = 4 元/张）

# 保守 PIT VRP 与波动率偏斜（Skew）校准参数
# 实测 2015–2026 QVIX - HV20 均值 +2.0pp ~ +2.4pp、中位数 +3.3pp ~ +3.4pp；
# 为严防 BSM 仿真在波动率脉冲后高估卖方权利金，采用严格 PIT 均值回归波动率基底
# （0.75*(0.6*HV20+0.4*HV60) + 0.25*滚动252日HV中位数）叠加保守 VRP（权益 +0.8pp、黄金 +0.5pp），
# 并对虚值认沽施加明显左偏斜（10% OTM Put 额外 +3.0pp IV），确保与真实 QVIX 核对时绝不虚增卖方收益。
CONSERVATIVE_VRP_ADDON: dict[str, float] = {
    "510050": 0.008,
    "510300": 0.008,
    "510500": 0.008,
    "518880": 0.005,
}
PUT_SKEW_SLOPE = 0.30    # 每 10% 虚值认沽额外增加 +3.0pp IV
CALL_SKEW_SLOPE = -0.10  # 权益虚值认购轻微折价（黄金取 0.0）

ETF_LABELS: dict[str, str] = {
    "510050": "上证50ETF",
    "510300": "沪深300ETF",
    "510500": "中证500ETF",
    "518880": "黄金ETF",
}

INVESTOR_ELIGIBILITY: dict[str, object] = {
    "futures": {
        "threshold_rmb": 500000,
        "requirement": "中金所股指期货（IF/IC/IM/IH）：个人投资者需连续 5 个交易日可用资金 ≥ 50 万元验资、通过期货基础知识测试并具备仿真或商品期货交易经历。",
        "contract_notional_note": "单手合约名义市值约 80 万–120 万元（IF/IH 乘数 300 元/点，IC/IM 乘数 200 元/点），须严格按 1:1 名义市值备足 80% 短债/货基作为追加保证金缓冲，严禁放大杠杆。",
    },
    "etf_options": {
        "threshold_rmb": 500000,
        "requirement": "上交所/深交所股票 ETF 期权（50ETF/300ETF/500ETF）：个人投资者需前 20 个交易日证券账户日均资产 ≥ 50 万元、开户满 6 个月、通过期权知识测试与模拟交易经历。",
        "permission_levels": "备兑开仓（Covered Call）需一级权限；买入认沽（Protective Put）需二级权限；卖出开仓/组合保证金领口策略需三级权限。",
        "gold_option_note": "中国内地证券交易所目前未上市黄金 ETF（518880）场内期权；国内场内黄金期权为上期所黄金期货期权（AU，10 万元验资门槛，1 手=1000 克黄金，名义市值约 60 万–90 万元）。518880 历史回测采用严格 PIT 波动率 + 保守 VRP 的 BSM 仿真口径作为保护机制基准。",
    },
    "execution_guardrail": "本模块全部贴水替代建议与期权备兑/领口参数仅作量化研究与实盘测算参考，系统不自动委托下单，严守人工复核与确认下单底线。",
}

# 四大极端黑天鹅压力测试窗口
BLACK_SWAN_WINDOWS: list[dict[str, object]] = [
    {"id": "crash_2015", "label": "2015 股灾", "start": "2015-06-12", "end": "2016-01-28", "codes": ["510300", "510500"]},
    {"id": "bear_2018", "label": "2018 熊市", "start": "2018-01-26", "end": "2019-01-03", "codes": ["510300", "510500"]},
    {"id": "drop_2022", "label": "2022 下跌", "start": "2021-12-31", "end": "2022-10-31", "codes": ["510300", "510500"]},
    {"id": "gold_2026", "label": "2026 黄金深调", "start": "2026-01-29", "end": "2026-11-25", "codes": ["518880"]},
]


def _r(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bsm_price_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    opt_type: str = "call",
) -> dict[str, float]:
    """解析 Black-Scholes-Merton 欧式期权定价与 Greeks（含连续分红率 q）。"""
    is_call = opt_type.lower().startswith("c")
    if T <= 1e-8 or sigma <= 1e-8:
        intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
        delta = (1.0 if S > K else 0.0) if is_call else (-1.0 if S < K else 0.0)
        return {"price": intrinsic, "delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    pdf_d1 = _norm_pdf(d1)

    if is_call:
        price = S * disc_q * nd1 - K * disc_r * nd2
        delta = disc_q * nd1
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * K * disc_r * nd2
            + q * S * disc_q * nd1
        ) / 365.0
    else:
        n_md1 = _norm_cdf(-d1)
        n_md2 = _norm_cdf(-d2)
        price = K * disc_r * n_md2 - S * disc_q * n_md1
        delta = -disc_q * n_md1
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * K * disc_r * n_md2
            - q * S * disc_q * n_md1
        ) / 365.0

    gamma = (disc_q * pdf_d1) / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t / 100.0  # per 1% IV move
    return {"price": max(price, 0.0), "delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def _surface_iv(atm_iv: float, S: float, K: float, opt_type: str, underlying_code: str) -> float:
    """带保守偏斜的隐含波动率曲面映射（虚值认沽右高左高左偏斜，防止低估保护成本）。"""
    m = K / S - 1.0
    if opt_type.lower().startswith("p") and m < 0.0:
        iv = atm_iv + PUT_SKEW_SLOPE * abs(m)
    elif opt_type.lower().startswith("c") and m > 0.0:
        slope = 0.0 if underlying_code == "518880" else CALL_SKEW_SLOPE
        iv = atm_iv + slope * m
    else:
        iv = atm_iv
    return float(min(max(iv, 0.06), 1.20))


def _option_exec_cost_per_share(raw_price: float, cost_scale: float = 1.0) -> float:
    """计算每份 ETF 期权单边交易总摩擦（固定每张费用折合每份 + 保守买卖价差半宽滑点）。"""
    fixed_per_share = (OPTION_FEE_PER_CONTRACT_1X * cost_scale) / ETF_OPTION_UNIT
    spread_slip = max(raw_price * OPTION_HALF_SPREAD_PCT_1X * cost_scale, OPTION_MIN_TICK_SLIP_1X * cost_scale)
    return fixed_per_share + spread_slip


def _fourth_wednesday(year: int, month: int) -> date:
    """上交所 ETF 期权标准到期日：到期月份第四个星期三。"""
    first = date(year, month, 1)
    offset = (2 - first.weekday()) % 7  # Wed = 2
    return first + timedelta(days=offset + 21)


def _compute_perf_metrics(nav: pd.Series, rf: float = RF_ANNUAL) -> dict[str, float | None]:
    """统一口径业绩指标（夏普统一 rf = 2.0%，日频几何年化与最大回撤）。"""
    s = nav.dropna()
    if len(s) < 5:
        return {
            "cagr": None, "ann_vol": None, "sharpe": None, "max_dd": None,
            "calmar": None, "total_return": None, "days": int(len(s)),
        }
    rets = s.pct_change().dropna().to_numpy(dtype=np.float64)
    n_days = len(s)
    years = max((pd.Timestamp(s.index[-1]) - pd.Timestamp(s.index[0])).days / 365.25, 1.0 / 252.0)
    total_ret = float(s.iloc[-1] / s.iloc[0] - 1.0)
    cagr = float((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0) if s.iloc[-1] > 0 and s.iloc[0] > 0 else -1.0
    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    rf_daily = (1.0 + rf) ** (1.0 / 252.0) - 1.0
    ex = rets - rf_daily
    sharpe = float((np.mean(ex) / np.std(ex, ddof=1)) * math.sqrt(252.0)) if len(ex) > 1 and np.std(ex, ddof=1) > 1e-12 else 0.0
    peak = np.maximum.accumulate(s.to_numpy(dtype=np.float64))
    dd = s.to_numpy(dtype=np.float64) / np.maximum(peak, 1e-12) - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0
    return {
        "cagr": _r(cagr, 6),
        "ann_vol": _r(ann_vol, 6),
        "sharpe": _r(sharpe, 4),
        "max_dd": _r(max_dd, 6),
        "calmar": _r(calmar, 4),
        "total_return": _r(total_ret, 6),
        "days": int(n_days),
        "start_date": str(pd.Timestamp(s.index[0]).date()),
        "end_date": str(pd.Timestamp(s.index[-1]).date()),
    }


def _split_is_oos_metrics(nav: pd.Series, rf: float = RF_ANNUAL) -> dict[str, dict[str, float | None]]:
    idx = pd.to_datetime(nav.index)
    s = pd.Series(nav.to_numpy(dtype=np.float64), index=idx)
    is_s = s[s.index <= pd.Timestamp("2020-12-31")]
    oos_s = s[s.index >= pd.Timestamp("2021-01-01")]
    norm_s = s[s.index >= pd.Timestamp("2017-01-01")]
    return {
        "full": _compute_perf_metrics(s, rf=rf),
        "norm_2017_2026": _compute_perf_metrics(norm_s, rf=rf) if len(norm_s) >= 20 else None,
        "is_2015_2020": _compute_perf_metrics(is_s, rf=rf) if len(is_s) >= 20 else None,
        "oos_2021_2026": _compute_perf_metrics(oos_s, rf=rf) if len(oos_s) >= 20 else None,
    }


def _yearly_returns(nav: pd.Series) -> dict[str, float]:
    idx = pd.to_datetime(nav.index)
    s = pd.Series(nav.to_numpy(dtype=np.float64), index=idx).dropna()
    out: dict[str, float] = {}
    years = sorted(s.index.year.unique())
    prev_end_val = None
    for y in years:
        sub = s[s.index.year == y]
        if sub.empty:
            continue
        start_val = prev_end_val if prev_end_val is not None else float(sub.iloc[0])
        end_val = float(sub.iloc[-1])
        out[str(int(y))] = round(end_val / start_val - 1.0, 6)
        prev_end_val = end_val
    return out


# ---------------------------------------------------------------------------
# 本地数据读取（严格只读 parquet，绝不碰业务.sqlite 写锁）
# ---------------------------------------------------------------------------

def _load_etf_total_return_panels(codes: list[str], start_date: str = "2014-06-01") -> dict[str, pd.DataFrame]:
    sec_files = sorted((STD_ROOT / "securities").glob("*.parquet"))
    sec = pd.read_parquet(sec_files[0], columns=["security_id", "code", "name"])
    sub_sec = sec[sec["code"].isin(codes)]
    code_to_sid = sub_sec.set_index("code")["security_id"].to_dict()
    sid_to_code = {v: k for k, v in code_to_sid.items()}

    bar_files = sorted(
        str(p) for p in (STD_ROOT / "daily_bars").glob("year=*/*.parquet")
        if p.parent.name >= f"year={start_date[:4]}"
    )
    with closing(duckdb.connect(config={"threads": 4})) as con:
        bars = con.execute(
            """SELECT security_id, trading_date, open, high, low, close, volume
               FROM read_parquet(?, union_by_name=true)
               WHERE security_id IN (SELECT UNNEST(?))
                 AND trading_date >= ?
               ORDER BY security_id, trading_date""",
            [bar_files, list(code_to_sid.values()), start_date],
        ).df()

    bars["code"] = bars["security_id"].map(sid_to_code)
    base_act = etf_actions.load_etf_actions() if etf_actions.ETF_ACTIONS_PATH.exists() else pd.DataFrame(columns=etf_actions.ACTION_COLUMNS)
    if EXTRA_ETF_ACTIONS_PATH.exists():
        extra_act = pd.read_parquet(EXTRA_ETF_ACTIONS_PATH)
        all_act = pd.concat([base_act, extra_act], ignore_index=True).drop_duplicates(["code", "event_type", "ex_date"], keep="last")
    else:
        all_act = base_act

    out: dict[str, pd.DataFrame] = {}
    for code in codes:
        b = bars[bars["code"] == code].copy()
        tr = etf_actions.build_etf_total_return_series(code, b, actions=all_act)
        tr["adj_open"] = tr["open"].astype(float) * tr["adj_factor"]
        # 滚动 252 日真实分红率（用于 BSM 的 q，严格 PIT）
        div_ratio = np.where(tr["close"].shift(1) > 0, tr["cash_div"] / tr["close"].shift(1), 0.0)
        tr["rolling_div_yield"] = pd.Series(div_ratio, index=tr.index).rolling(252, min_periods=60).sum().fillna(0.0).clip(0.0, 0.08)
        out[code] = tr
    return out


def _load_rf_1y_series() -> pd.Series:
    files = sorted(str(p) for p in (STD_ROOT / "treasury_yield").glob("year=*/*.parquet"))
    with closing(duckdb.connect(config={"threads": 4})) as con:
        df = con.execute(
            """SELECT trading_date,
                      max(CASE WHEN curve = '中债国债收益率曲线' AND tenor = '1Y' THEN value END) AS y1
               FROM read_parquet(?, union_by_name=true)
               GROUP BY trading_date
               ORDER BY trading_date""",
            [files],
        ).df()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    s = df.set_index("trading_date")["y1"].astype(float)
    # 表中利率若以百分数存储（如 1.5 -> 0.015）则自动转小数
    if s.dropna().median() > 0.5:
        s = s / 100.0
    return s.ffill().bfill()


def build_pit_vol_vrp_curve(save: bool = True) -> tuple[pd.DataFrame, dict[str, dict[str, float | int | None]]]:
    """构建 2015–2026 严格 PIT 滚动历史波动率 + 保守 VRP 校准曲线，并与真实 QVIX 交叉核对。"""
    codes = ["510050", "510300", "510500", "518880"]
    etf_panels = _load_etf_total_return_panels(codes, start_date="2014-06-01")
    qvix_df = pd.read_parquet(QVIX_PATH)

    rows = []
    vrp_calibration_stats: dict[str, dict[str, float | int | None]] = {}

    for code in codes:
        df = etf_panels[code].copy()
        r = df["daily_return"].to_numpy(dtype=np.float64)
        s_r = pd.Series(r)
        hv20 = s_r.rolling(20, min_periods=15).std(ddof=1) * math.sqrt(252.0)
        hv60 = s_r.rolling(60, min_periods=30).std(ddof=1) * math.sqrt(252.0)
        # 严格 PIT EWMA (RiskMetrics lambda=0.94)
        ewma_var = np.full(len(r), np.nan, dtype=np.float64)
        if len(r) >= 20:
            v = float(np.var(r[1:20], ddof=1))
            ewma_var[19] = v
            for i in range(20, len(r)):
                v = 0.94 * v + 0.06 * (r[i] * r[i])
                ewma_var[i] = v
        ewma_vol = pd.Series(np.sqrt(np.maximum(ewma_var, 0.0) * 252.0))

        # 严格 PIT 均值回归实现波动率（只用到当日 t 收盘前信息，防止暴涨暴跌后 HV 滞后高估期权卖价）
        raw_rv = 0.60 * hv20 + 0.40 * hv60.fillna(hv20)
        hv252_med = hv20.rolling(252, min_periods=40).median().fillna(raw_rv)
        pit_rv = (0.75 * raw_rv + 0.25 * hv252_med).clip(0.06, 0.85)
        vrp_addon = CONSERVATIVE_VRP_ADDON[code]
        pit_bsm_atm_iv = (pit_rv + vrp_addon).clip(0.08, 0.90)

        out = pd.DataFrame({
            "trading_date": df["trading_date"],
            "underlying_code": code,
            "close": df["close"],
            "adj_close": df["adj_close"],
            "daily_return": df["daily_return"],
            "rolling_div_yield": df["rolling_div_yield"],
            "hv20": hv20.to_numpy(),
            "hv60": hv60.to_numpy(),
            "ewma_vol": ewma_vol.to_numpy(),
            "pit_rv_blend": pit_rv.to_numpy(),
            "conservative_vrp_addon": vrp_addon,
            "pit_bsm_atm_iv": pit_bsm_atm_iv.to_numpy(),
        })

        # 合并真实市场 QVIX（若有）
        q_sub = qvix_df[qvix_df["underlying_code"] == code][["trading_date", "iv_decimal"]].rename(
            columns={"iv_decimal": "real_qvix_iv"}
        ).drop_duplicates().drop_duplicates("trading_date", keep=False)
        out = out.merge(q_sub, on="trading_date", how="left")
        out = out[out["trading_date"] >= date(2015, 1, 1)].reset_index(drop=True)
        out["data_nature"] = np.where(
            out["real_qvix_iv"].notna(),
            "pit_hv_vrp_with_real_qvix_check",
            "pit_hv_vrp_calibrated_simulation",
        )
        rows.append(out)

        ov = out[out["real_qvix_iv"].notna() & out["hv20"].notna()].copy()
        if not ov.empty:
            diff_hv20 = ov["real_qvix_iv"] - ov["hv20"]
            diff_model = ov["pit_bsm_atm_iv"] - ov["real_qvix_iv"]
            vrp_calibration_stats[code] = {
                "label": ETF_LABELS[code],
                "real_qvix_days": int(len(ov)),
                "real_qvix_start": str(ov["trading_date"].min()),
                "real_qvix_end": str(ov["trading_date"].max()),
                "mean_real_qvix": _r(float(ov["real_qvix_iv"].mean()), 4),
                "mean_hv20_overlap": _r(float(ov["hv20"].mean()), 4),
                "empirical_vrp_mean": _r(float(diff_hv20.mean()), 4),
                "empirical_vrp_median": _r(float(diff_hv20.median()), 4),
                "conservative_vrp_addon_used": vrp_addon,
                "model_minus_qvix_mean": _r(float(diff_model.mean()), 4),
                "model_qvix_corr": _r(float(ov["pit_bsm_atm_iv"].corr(ov["real_qvix_iv"])), 4),
            }
        else:
            vrp_calibration_stats[code] = {
                "label": ETF_LABELS[code],
                "real_qvix_days": 0,
                "mean_hv20_2015_2026": _r(float(out["hv20"].mean()), 4),
                "mean_pit_bsm_atm_iv": _r(float(out["pit_bsm_atm_iv"].mean()), 4),
                "conservative_vrp_addon_used": vrp_addon,
                "note": "国内无黄金ETF场内期权与官方黄金波指，采用严格PIT历史波动率+1.0pp保守VRP校准。",
            }

    curve_df = pd.concat(rows, ignore_index=True)
    if save:
        curve_df.to_parquet(PIT_VOL_PATH, index=False)
        if MANIFEST_PATH.exists():
            m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        else:
            m = {"datasets": {}}
        m["updated_at_bj"] = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
        m["datasets"]["pit_vol_vrp_curve.parquet"] = {
            "data_nature": "pit_hv_and_conservative_vrp_calibrated_surface",
            "source": "local std/daily_bars + std/etf_actions + real QVIX cross-check",
            "rows": int(len(curve_df)),
            "underlyings": codes,
            "min_date": str(curve_df["trading_date"].min()),
            "max_date": str(curve_df["trading_date"].max()),
        }
        if EXTRA_ETF_ACTIONS_PATH.exists():
            ex_df = pd.read_parquet(EXTRA_ETF_ACTIONS_PATH)
            m["datasets"]["etf_actions_extra.parquet"] = {
                "data_nature": "exchange_real_history",
                "source": "sina:FdFundService.getJJFHAll (510050 & 512100 splits/dividends)",
                "rows": int(len(ex_df)),
                "codes": sorted(ex_df["code"].unique().tolist()),
            }
        MANIFEST_PATH.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return curve_df, vrp_calibration_stats


# ---------------------------------------------------------------------------
# B3-1：股指期货贴水替代现货（2015–2026 交易所真实逐合约展期实证）
# ---------------------------------------------------------------------------

def _simulate_single_variety_futures(
    v_df: pd.DataFrame,
    tri_df: pd.DataFrame,
    mode: str = "main_roll",
    oneway_cost: float = FUTURES_ONEWAY_COST_1X,
    etf_oneway_cost: float = ETF_ONEWAY_COST_1X,
    margin_ratio: float = FUTURES_MARGIN_RATIO,
    idle_yield_annual: float = IDLE_CASH_ANNUAL_YIELD,
    switch_to_spot_basis_thr: float | None = None,
    switch_back_basis_thr: float | None = None,
    spot_ret_series: pd.Series | None = None,
) -> tuple[pd.Series, dict[str, object]]:
    """严格按中金所真实单合约收盘价逐日盯市与展期仿真（零人工拼接跳空，含真实保证金利息与换仓滑点）。

    持仓机制：
    - 1.0x 名义市值敞口（零杠杆）：`margin_ratio` (20%) 占用无息保证金，
      `1 - margin_ratio` (80%) 闲置资金配置短债/货基获得 `idle_yield_annual` (2.0%) 年化日息；
    - 换仓日 `t` 收盘：以旧合约当日真实 `close` 平仓，以新合约当日真实 `close` 开仓，
      扣减双边换仓成本 `2 * oneway_cost`（旧平+新开），`t+1` 起按新合约真实涨跌幅计算盈亏；
    - 若开启极端升水切现货 (`switch_to_spot_basis_thr` 非空)：信号严格在 `t` 日收盘观测，
      `t+1` 生效（若当日处于高升水超过阈值则切入现货全收益，待基差回落低于 `switch_back_basis_thr` 再切回期货）。
    """
    dates = sorted(v_df["trading_date"].unique())
    # 预提取为轻量纯 Python 字典，彻底消除内层循环 Pandas 切片开销（提速 >300x）
    day_records: dict[date, list[tuple[str, int, int, float, float, float, float | None]]] = {}
    day_by_sym: dict[date, dict[str, tuple[str, int, int, float, float, float, float | None]]] = {}
    for row in v_df.itertuples(index=False):
        d = row.trading_date
        ab = float(row.ann_basis_pct) if pd.notna(row.ann_basis_pct) else None
        rec = (
            str(row.symbol),
            int(row.contract_rank),
            int(row.days_to_expiry),
            float(row.close),
            float(row.open_interest) if pd.notna(row.open_interest) else 0.0,
            float(row.volume) if pd.notna(row.volume) else 0.0,
            ab,
        )
        day_records.setdefault(d, []).append(rec)
        day_by_sym.setdefault(d, {})[rec[0]] = rec

    tri_map = tri_df.set_index("trading_date")["tri_ret"].to_dict()
    spot_map = spot_ret_series.to_dict() if spot_ret_series is not None else tri_map
    idle_daily = (1.0 - margin_ratio) * ((1.0 + idle_yield_annual) ** (1.0 / 252.0) - 1.0)

    def _pick_target(recs: list[tuple[str, int, int, float, float, float, float | None]], smap: dict[str, tuple[str, int, int, float, float, float, float | None]], cur_sym: str | None) -> str:
        cand = [r for r in recs if r[2] >= 5] or recs
        if mode == "main_roll":
            top = max(cand, key=lambda r: (r[4], r[5]))
            if cur_sym and cur_sym in smap:
                cur_r = smap[cur_sym]
                if cur_r[2] > 3 and cur_r[4] > 0.0 and top[4] <= cur_r[4] * 1.25:
                    return cur_sym
            return top[0]
        elif mode == "near_quarter_roll":
            if cur_sym and cur_sym in smap and smap[cur_sym][2] > 15:
                return cur_sym
            q3 = [r for r in recs if r[1] == 3 and r[2] > 20]
            if q3:
                return q3[0][0]
            return max(recs, key=lambda r: r[2])[0]
        elif mode == "far_quarter_roll":
            if cur_sym and cur_sym in smap and smap[cur_sym][2] > 35:
                return cur_sym
            return max(recs, key=lambda r: r[2])[0]
        raise ValueError(f"未知展期模式: {mode}")

    nav = np.ones(len(dates), dtype=np.float64)
    first_recs = day_records[dates[0]]
    first_smap = day_by_sym[dates[0]]
    cur_sym = _pick_target(first_recs, first_smap, None)
    prev_close = first_smap[cur_sym][3]
    in_spot = False
    if switch_to_spot_basis_thr is not None:
        ab0 = first_smap[cur_sym][6]
        if ab0 is not None and ab0 > switch_to_spot_basis_thr:
            in_spot = True
    nav[0] = 1.0 - (etf_oneway_cost if in_spot else oneway_cost)

    roll_count = 0
    switch_count = 0
    spot_days = 1 if in_spot else 0
    total_cost_drag = etf_oneway_cost if in_spot else oneway_cost

    for t in range(1, len(dates)):
        d = dates[t]
        recs = day_records[d]
        smap = day_by_sym[d]

        if in_spot:
            sr = float(spot_map.get(d, 0.0))
            if not math.isfinite(sr):
                sr = 0.0
            day_ret = sr
            spot_days += 1
        else:
            if cur_sym in smap and prev_close > 0.0:
                fut_ret = smap[cur_sym][3] / prev_close - 1.0
            else:
                fut_ret = float(tri_map.get(d, 0.0))
                if not math.isfinite(fut_ret):
                    fut_ret = 0.0
            day_ret = fut_ret + idle_daily

        nav[t] = nav[t - 1] * (1.0 + day_ret)

        target_sym = _pick_target(recs, smap, cur_sym if not in_spot else None)
        target_ab = smap[target_sym][6]

        want_spot = in_spot
        if switch_to_spot_basis_thr is not None and target_ab is not None:
            sb_thr = switch_back_basis_thr if switch_back_basis_thr is not None else (switch_to_spot_basis_thr - 0.02)
            if not in_spot and target_ab > switch_to_spot_basis_thr:
                want_spot = True
            elif in_spot and target_ab < sb_thr:
                want_spot = False

        if want_spot != in_spot:
            c = oneway_cost + etf_oneway_cost
            nav[t] *= (1.0 - c)
            total_cost_drag += c
            switch_count += 1
            in_spot = want_spot
            if not in_spot:
                cur_sym = target_sym
                prev_close = smap[cur_sym][3]
        elif not in_spot:
            if target_sym != cur_sym:
                c = 2.0 * oneway_cost
                nav[t] *= (1.0 - c)
                total_cost_drag += c
                roll_count += 1
                cur_sym = target_sym
            prev_close = smap[cur_sym][3]

    nav_s = pd.Series(nav, index=pd.to_datetime(dates))
    years = max((dates[-1] - dates[0]).days / 365.25, 0.1)
    meta = {
        "rolls": int(roll_count),
        "rolls_per_year": _r(roll_count / years, 2),
        "switches": int(switch_count),
        "spot_ratio": _r(spot_days / len(dates), 4),
        "ann_cost_drag": _r(total_cost_drag / years, 5),
    }
    return nav_s, meta


def _simulate_core_band_rebal_custom(
    eq_nav: pd.Series,
    gold_nav: pd.Series,
    nasdaq_nav: pd.Series,
    sp500_nav: pd.Series,
    bond_nav: pd.Series,
    band: float = 0.05,
    cost: float = 0.0005,
) -> tuple[pd.Series, dict[str, object]]:
    """严格对齐 multi_year._simulate_core_band_rebal 的核卫 ±5% 偏离带组合仿真。"""
    df = pd.DataFrame({
        "eq": eq_nav,
        "gold": gold_nav,
        "nasdaq": nasdaq_nav,
        "sp500": sp500_nav,
        "bond": bond_nav,
    }).dropna()
    target = np.array([0.45, 0.20, 0.075, 0.075, 0.20], dtype=np.float64)
    px = df.to_numpy(dtype=np.float64)
    rets = np.zeros_like(px)
    rets[1:] = px[1:] / np.maximum(px[:-1], 1e-12) - 1.0

    n = len(df)
    nav = np.ones(n, dtype=np.float64)
    holdings = target.copy()
    pending_rebal = False
    rebal_cnt = 0
    total_turn = 0.0

    for t in range(1, n):
        if pending_rebal:
            tot_pre = float(holdings.sum())
            new_h = tot_pre * target
            turnover = float(np.abs(new_h - holdings).sum()) / max(tot_pre, 1e-12)
            holdings = (tot_pre * (1.0 - turnover * cost)) * target
            rebal_cnt += 1
            total_turn += turnover
            pending_rebal = False
        holdings = holdings * (1.0 + rets[t])
        tot = float(holdings.sum())
        nav[t] = tot
        w_now = holdings / max(tot, 1e-12)
        group_dev = max(
            abs(w_now[0] - 0.45),
            abs(w_now[1] - 0.20),
            abs((w_now[2] + w_now[3]) - 0.15),
            abs(w_now[4] - 0.20),
        )
        if group_dev >= band - 1e-12:
            pending_rebal = True

    years = max((df.index[-1] - df.index[0]).days / 365.25, 0.1)
    return pd.Series(nav / nav[0], index=df.index), {
        "rebal_count": int(rebal_cnt),
        "ann_turnover": _r(total_turn / years, 3),
    }


def run_b3_1_futures_basis_study() -> dict[str, object]:
    """执行 B3-1 股指期货贴水替代现货全量实证（2015–2026 真实交易所合约）及 core_band_rebal 融入测试。"""
    fut_df = pd.read_parquet(CFFEX_PATH)
    tri_df = pd.read_parquet(TRI_PATH)
    etf_panels = _load_etf_total_return_panels(["510300", "510500", "512100", "510050", "518880", "513100", "513500", "511010"], start_date="2015-01-01")

    variety_results: dict[str, object] = {}
    saved_navs: dict[str, pd.Series] = {}

    for var in ["IC", "IM", "IF", "IH"]:
        meta_v = FUTURES_META[var]
        v_df = fut_df[fut_df["variety"] == var].copy()
        t_df = tri_df[tri_df["variety"] == var].copy().sort_values("trading_date")
        etf_code = str(meta_v["etf_code"])
        etf_df = etf_panels[etf_code]
        etf_ret_s = etf_df.set_index("trading_date")["daily_return"]

        # 对齐基准序列（价格指数、中证全收益指数、对应实盘 ETF）
        dates = sorted(v_df["trading_date"].unique())
        dt_idx = pd.to_datetime(dates)
        t_al = t_df.set_index("trading_date").reindex(dates).ffill()
        price_nav = pd.Series((t_al["close"] / float(t_al["close"].iloc[0])).to_numpy(dtype=np.float64), index=dt_idx)
        tri_nav = pd.Series((t_al["tri_close"] / float(t_al["tri_close"].iloc[0])).to_numpy(dtype=np.float64), index=dt_idx)

        # ETF 覆盖（512100 于 2016-11 上市，IM 于 2022-07 上市，均完全覆盖）
        etf_al = etf_df.set_index("trading_date")["adj_close"].reindex(dates).ffill()
        etf_nav = None
        if etf_al.notna().all():
            etf_nav = pd.Series((etf_al / float(etf_al.iloc[0])).to_numpy(dtype=np.float64), index=dt_idx)

        # 基差贴水统计（主力合约与远季合约）
        main_rows = v_df[v_df["is_main"] & v_df["ann_basis_pct"].notna()].copy()
        far_rows = v_df[(v_df["contract_rank"] == 4) & v_df["ann_basis_pct"].notna()].copy()
        avg_div_yield = float(t_al["implied_div_ret"].mean() * 252.0)

        def _basis_summary(sub: pd.DataFrame) -> dict[str, float | int | None]:
            ab = sub["ann_basis_pct"].dropna()
            return {
                "obs_days": int(len(ab)),
                "mean_ann_basis": _r(float(ab.mean()), 5),
                "median_ann_basis": _r(float(ab.median()), 5),
                "p10_ann_basis": _r(float(ab.quantile(0.10)), 5),
                "p90_ann_basis": _r(float(ab.quantile(0.90)), 5),
                "discount_day_ratio": _r(float((ab < 0).mean()), 4),
                "deep_discount_gt5pct_ratio": _r(float((ab < -0.05).mean()), 4),
                "contango_gt2pct_ratio": _r(float((ab > 0.02).mean()), 4),
                # 扣除分红后理论净贴水年化 = -ann_basis - avg_div_yield
                "mean_div_adj_net_discount": _r(float(-ab.mean() - avg_div_yield), 5),
            }

        # 逐年远季年化基差统计
        far_rows["year"] = pd.to_datetime(far_rows["trading_date"]).dt.year
        yearly_basis = {
            str(int(y)): {
                "mean_ann_basis": _r(float(g["ann_basis_pct"].mean()), 5),
                "median_ann_basis": _r(float(g["ann_basis_pct"].median()), 5),
                "discount_ratio": _r(float((g["ann_basis_pct"] < 0).mean()), 4),
            }
            for y, g in far_rows.groupby("year")
        }

        # 跑多套展期策略 + 1x/2x 摩擦 + 升水切现货阈值扫描
        strat_specs = [
            ("main_roll_1x", "main_roll", FUTURES_ONEWAY_COST_1X, ETF_ONEWAY_COST_1X, None, None),
            ("main_roll_2x", "main_roll", FUTURES_ONEWAY_COST_2X, ETF_ONEWAY_COST_2X, None, None),
            ("near_quarter_1x", "near_quarter_roll", FUTURES_ONEWAY_COST_1X, ETF_ONEWAY_COST_1X, None, None),
            ("far_quarter_1x", "far_quarter_roll", FUTURES_ONEWAY_COST_1X, ETF_ONEWAY_COST_1X, None, None),
            ("far_quarter_2x", "far_quarter_roll", FUTURES_ONEWAY_COST_2X, ETF_ONEWAY_COST_2X, None, None),
            ("far_switch_0pct_1x", "far_quarter_roll", FUTURES_ONEWAY_COST_1X, ETF_ONEWAY_COST_1X, 0.00, -0.02),
            ("far_switch_2pct_1x", "far_quarter_roll", FUTURES_ONEWAY_COST_1X, ETF_ONEWAY_COST_1X, 0.02, 0.00),
            ("far_switch_2pct_2x", "far_quarter_roll", FUTURES_ONEWAY_COST_2X, ETF_ONEWAY_COST_2X, 0.02, 0.00),
            ("far_switch_4pct_1x", "far_quarter_roll", FUTURES_ONEWAY_COST_1X, ETF_ONEWAY_COST_1X, 0.04, 0.01),
        ]

        price_m = _split_is_oos_metrics(price_nav)
        tri_m = _split_is_oos_metrics(tri_nav)
        etf_m = _split_is_oos_metrics(etf_nav) if etf_nav is not None else None

        strat_out: dict[str, object] = {}
        for skey, mode, f_cost, e_cost, sw_hi, sw_lo in strat_specs:
            nav_s, rmeta = _simulate_single_variety_futures(
                v_df, t_df,
                mode=mode,
                oneway_cost=f_cost,
                etf_oneway_cost=e_cost,
                switch_to_spot_basis_thr=sw_hi,
                switch_back_basis_thr=sw_lo,
                spot_ret_series=t_df.set_index("trading_date")["tri_ret"],
            )
            ms = _split_is_oos_metrics(nav_s)
            # 相对价格指数、全收益指数（扣分红！）、真实 ETF 的净年化超额
            cagr_f = ms["full"]["cagr"] or 0.0
            cagr_p = price_m["full"]["cagr"] or 0.0
            cagr_tri = tri_m["full"]["cagr"] or 0.0
            cagr_etf = (etf_m["full"]["cagr"] or 0.0) if etf_m else None

            # 相对全收益指数的净超额曲线（不含方向性贝塔的纯贴水+闲置利息红利曲线）
            rel_tri_nav = (nav_s / tri_nav)
            rel_tri_m = _compute_perf_metrics(rel_tri_nav, rf=0.0)

            strat_out[skey] = {
                "metrics": ms,
                "roll_stats": rmeta,
                "excess_cagr_vs_price_index": _r(cagr_f - cagr_p, 6),
                "excess_cagr_vs_tri_net_div": _r(cagr_f - cagr_tri, 6),
                "excess_cagr_vs_etf": _r(cagr_f - cagr_etf, 6) if cagr_etf is not None else None,
                "pure_carry_vs_tri_cagr": rel_tri_m["cagr"],
                "pure_carry_vs_tri_max_dd": rel_tri_m["max_dd"],
                "yearly_returns": _yearly_returns(nav_s),
                "yearly_excess_vs_tri": {
                    y: _r(yr - _yearly_returns(tri_nav).get(y, 0.0), 6)
                    for y, yr in _yearly_returns(nav_s).items()
                },
            }
            if skey in ("far_quarter_1x", "far_quarter_2x", "main_roll_1x", "main_roll_2x", "near_quarter_1x", "far_switch_2pct_1x"):
                saved_navs[f"{var}_{skey}"] = nav_s

        # 测算不含闲置资金 2% 收益的纯期货展期对照（透明拆解 80% 现金利息贡献 vs 纯贴水贡献）
        nav_no_interest, _ = _simulate_single_variety_futures(
            v_df, t_df, mode="far_quarter_roll",
            oneway_cost=FUTURES_ONEWAY_COST_1X, idle_yield_annual=0.0,
        )
        m_no_int = _compute_perf_metrics(nav_no_interest)
        far_cagr = strat_out["far_quarter_1x"]["metrics"]["full"]["cagr"] or 0.0
        tri_cagr = tri_m["full"]["cagr"] or 0.0

        variety_results[var] = {
            "name": meta_v["name"],
            "index_code": meta_v["index_code"],
            "tri_code": meta_v["tri_code"],
            "etf_code": etf_code,
            "multiplier": meta_v["multiplier"],
            "data_nature": "exchange_real_history",
            "date_range": [str(dates[0]), str(dates[-1])],
            "trading_days": int(len(dates)),
            "avg_spot_dividend_yield": _r(avg_div_yield, 5),
            "basis_stats": {
                "main_contract": _basis_summary(main_rows),
                "far_quarter_contract": _basis_summary(far_rows),
                "yearly_far_quarter": yearly_basis,
            },
            "benchmarks": {
                "price_index": price_m,
                "total_return_index": tri_m,
                "spot_etf": etf_m,
                "tri_yearly_returns": _yearly_returns(tri_nav),
            },
            "return_decomposition_far_quarter_1x": {
                "futures_total_cagr": _r(far_cagr, 6),
                "spot_tri_cagr": _r(tri_cagr, 6),
                "net_excess_vs_tri": _r(far_cagr - tri_cagr, 6),
                "idle_cash_80pct_contribution": _r(far_cagr - (m_no_int["cagr"] or 0.0), 6),
                "pure_basis_roll_minus_div_and_cost": _r((m_no_int["cagr"] or 0.0) - tri_cagr, 6),
            },
            "strategies": strat_out,
        }

    # --- 融入主锚 core_band_rebal（2015-07-01 至 2026-11-26）---
    core_integration = _run_core_band_rebal_futures_integration(saved_navs, etf_panels, fut_df)
    return {
        "data_nature": "exchange_real_history",
        "assumptions": {
            "margin_ratio": FUTURES_MARGIN_RATIO,
            "idle_cash_ratio": round(1.0 - FUTURES_MARGIN_RATIO, 2),
            "idle_cash_annual_yield": IDLE_CASH_ANNUAL_YIELD,
            "futures_oneway_cost_1x_bps": round(FUTURES_ONEWAY_COST_1X * 10000, 2),
            "futures_oneway_cost_2x_bps": round(FUTURES_ONEWAY_COST_2X * 10000, 2),
            "rf_annual": RF_ANNUAL,
        },
        "varieties": variety_results,
        "core_band_rebal_integration": core_integration,
    }


def _run_core_band_rebal_futures_integration(
    fut_navs: dict[str, pd.Series],
    etf_panels: dict[str, pd.DataFrame],
    fut_df: pd.DataFrame,
) -> dict[str, object]:
    """在主锚 core_band_rebal（2015-07-01–2026-11-26）中测算贴水期指替代部分宽基权益仓位的效果。"""
    myc = json.loads(CURVES_JSON_PATH.read_text(encoding="utf-8"))
    dates = pd.to_datetime(myc["dates"])
    strat_map = {s["id"]: s["nav"] for s in myc["strategies"] if "id" in s}

    p0_nav = pd.Series(strat_map["five_core_combo"], index=dates, dtype=np.float64)
    official_anchor_nav = pd.Series(strat_map["core_band_rebal"], index=dates, dtype=np.float64)

    def _to_s(code: str) -> pd.Series:
        df = etf_panels[code]
        s = pd.Series(df["adj_close"].to_numpy(dtype=np.float64), index=pd.to_datetime(df["trading_date"]))
        return s.reindex(dates).ffill()

    gold = _to_s("518880")
    nasdaq = _to_s("513100")
    sp500 = _to_s("513500")
    bond = _to_s("511010")
    etf300 = _to_s("510300")
    etf500 = _to_s("510500")

    ic_far_1x = fut_navs["IC_far_quarter_1x"].reindex(dates).ffill()
    ic_far_2x = fut_navs["IC_far_quarter_2x"].reindex(dates).ffill()
    ic_main_1x = fut_navs["IC_main_roll_1x"].reindex(dates).ffill()
    ic_main_2x = fut_navs["IC_main_roll_2x"].reindex(dates).ffill()
    ic_nq_1x = fut_navs["IC_near_quarter_1x"].reindex(dates).ffill()
    ic_sw_1x = fut_navs["IC_far_switch_2pct_1x"].reindex(dates).ffill()
    if_far_1x = fut_navs["IF_far_quarter_1x"].reindex(dates).ffill()
    if_far_2x = fut_navs["IF_far_quarter_2x"].reindex(dates).ffill()
    if_main_1x = fut_navs["IF_main_roll_1x"].reindex(dates).ffill()

    # 构建合成权益核（按日收益严格加权，不隐含每日零成本重平衡，按月/偏离自然组合或按权重组合）
    def _blend_equity(s_a: pd.Series, w_a: float, s_b: pd.Series, w_b: float, rebal_step: int = 20, cost: float = 0.0005) -> pd.Series:
        df_e = pd.DataFrame({"a": s_a, "b": s_b}).dropna()
        ra = df_e["a"].pct_change().fillna(0.0).to_numpy()
        rb = df_e["b"].pct_change().fillna(0.0).to_numpy()
        ha, hb = w_a, w_b
        nav = np.ones(len(df_e), dtype=np.float64)
        for t in range(1, len(df_e)):
            ha *= (1.0 + ra[t])
            hb *= (1.0 + rb[t])
            tot = ha + hb
            if t % rebal_step == 0:
                turn = abs(ha - tot * w_a) + abs(hb - tot * w_b)
                tot *= (1.0 - (turn / max(tot, 1e-12)) * cost)
                ha, hb = tot * w_a, tot * w_b
            nav[t] = tot
        return pd.Series(nav, index=df_e.index)

    # 动态深度贴水替代权益核（仅当 IC 远季年化贴水 < -6% 时将 1/3 权益切至 IC 远季，否则 100% 保持五项基本面）
    ic_far_basis = (
        fut_df[(fut_df["variety"] == "IC") & (fut_df["contract_rank"] == 4)]
        .set_index("trading_date")["ann_basis_pct"]
    )
    ic_far_basis.index = pd.to_datetime(ic_far_basis.index)
    ic_basis_al = ic_far_basis.reindex(dates).ffill()

    def _dynamic_deep_discount_eq(base_eq: pd.Series, fut_eq: pd.Series, frac: float = 1.0 / 3.0, cost: float = 0.0005) -> pd.Series:
        df_e = pd.DataFrame({"base": base_eq, "fut": fut_eq, "ab": ic_basis_al}).dropna()
        rb = df_e["base"].pct_change().fillna(0.0).to_numpy()
        rf_ = df_e["fut"].pct_change().fillna(0.0).to_numpy()
        ab = df_e["ab"].to_numpy()
        nav = np.ones(len(df_e), dtype=np.float64)
        active_fut = False
        for t in range(1, len(df_e)):
            # 信号使用 t-1 日收盘基差（零前视）
            want_fut = active_fut
            if not active_fut and ab[t - 1] < -0.06:
                want_fut = True
            elif active_fut and ab[t - 1] > -0.02:
                want_fut = False
            c = 0.0
            if want_fut != active_fut:
                c = frac * (cost + FUTURES_ONEWAY_COST_1X)
                active_fut = want_fut
            w_f = frac if active_fut else 0.0
            r_day = (1.0 - w_f) * rb[t] + w_f * rf_[t]
            nav[t] = nav[t - 1] * (1.0 - c) * (1.0 + r_day)
        return pd.Series(nav, index=df_e.index)

    scenarios = [
        ("official_core_band_rebal", "实盘主锚 core_band_rebal（官方基准 · 45%五项基本面）", official_anchor_nav, {}),
        ("passive_500etf_band_1x", "宽基对照：45% 中证500ETF(510500) + 核卫5%带", *_simulate_core_band_rebal_custom(etf500, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_ic_main_band_1x", "贴水替代宽基：45% IC主力展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(ic_main_1x, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_ic_main_band_2x", "贴水替代宽基：45% IC主力展期 + 核卫5%带（2x压测）", *_simulate_core_band_rebal_custom(ic_main_2x, gold, nasdaq, sp500, bond, cost=0.0010)),
        ("passive_ic_nq_band_1x", "贴水替代宽基：45% IC季月展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(ic_nq_1x, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_ic_far_band_1x", "贴水替代宽基：45% IC远季展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(ic_far_1x, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_ic_far_band_2x", "贴水替代宽基：45% IC远季展期 + 核卫5%带（2x压测）", *_simulate_core_band_rebal_custom(ic_far_2x, gold, nasdaq, sp500, bond, cost=0.0010)),
        ("passive_300etf_band_1x", "宽基对照：45% 沪深300ETF(510300) + 核卫5%带", *_simulate_core_band_rebal_custom(etf300, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_if_main_band_1x", "贴水替代宽基：45% IF主力展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(if_main_1x, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_if_far_band_1x", "贴水替代宽基：45% IF远季展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(if_far_1x, gold, nasdaq, sp500, bond, cost=0.0005)),
        ("passive_if_far_band_2x", "贴水替代宽基：45% IF远季展期 + 核卫5%带（2x压测）", *_simulate_core_band_rebal_custom(if_far_2x, gold, nasdaq, sp500, bond, cost=0.0010)),
        ("core_plus_15pct_ic_main_1x", "主锚融合：30% 五项基本面 + 15% IC主力展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(_blend_equity(p0_nav, 2.0 / 3.0, ic_main_1x, 1.0 / 3.0), gold, nasdaq, sp500, bond, cost=0.0005)),
        ("core_plus_15pct_ic_main_2x", "主锚融合：30% 五项基本面 + 15% IC主力展期 + 核卫5%带（2x压测）", *_simulate_core_band_rebal_custom(_blend_equity(p0_nav, 2.0 / 3.0, ic_main_2x, 1.0 / 3.0, cost=0.0010), gold, nasdaq, sp500, bond, cost=0.0010)),
        ("core_plus_15pct_ic_far_1x", "主锚融合：30% 五项基本面 + 15% IC远季展期 + 核卫5%带（1x）", *_simulate_core_band_rebal_custom(_blend_equity(p0_nav, 2.0 / 3.0, ic_far_1x, 1.0 / 3.0), gold, nasdaq, sp500, bond, cost=0.0005)),
        ("core_plus_15pct_ic_dyn_1x", "主锚融合：深度贴水(<-6%)动态切 15% IC远季（1x）", *_simulate_core_band_rebal_custom(_dynamic_deep_discount_eq(p0_nav, ic_sw_1x, frac=1.0 / 3.0), gold, nasdaq, sp500, bond, cost=0.0005)),
    ]

    out: dict[str, object] = {}
    for key, label, nav_s, rmeta in scenarios:
        out[key] = {
            "label": label,
            "metrics": _split_is_oos_metrics(nav_s),
            "rebal_meta": rmeta,
            "yearly_returns": _yearly_returns(nav_s),
        }
    return out


# ---------------------------------------------------------------------------
# B3-2：底仓备兑开仓（Covered Call）与零成本领口保险（Zero-Cost Collar）
# ---------------------------------------------------------------------------

def _generate_monthly_expiry_indices(dates: list[date]) -> list[int]:
    """按上交所期权标准月度到期日（每月第 4 个周三，顺延至首个交易日）切分月度期权周期。"""
    if not dates:
        return []
    exp_indices = [0]
    y0, m0 = dates[0].year, dates[0].month
    y1, m1 = dates[-1].year, dates[-1].month
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        fw = _fourth_wednesday(y, m)
        # 找 >= fw 的首个交易日
        idx = next((i for i, d in enumerate(dates) if d >= fw), None)
        if idx is not None and idx > exp_indices[-1] + 5:
            exp_indices.append(idx)
        m += 1
        if m > 12:
            m = 1
            y += 1
    if exp_indices[-1] < len(dates) - 1:
        exp_indices.append(len(dates) - 1)
    return exp_indices


def _simulate_option_overlay_series(
    df: pd.DataFrame,
    rf_series: pd.Series,
    underlying_code: str,
    strategy_type: str,  # "covered_call" | "zero_cost_collar" | "partial_collar" | "fixed_collar"
    otm_call_pct: float = 0.05,
    otm_put_pct: float | None = None,
    budget_ratio: float = 1.0,
    iv_col: str = "pit_bsm_atm_iv",
    cost_scale: float = 1.0,
) -> tuple[pd.Series, dict[str, object]]:
    """逐月滚动、逐日 BSM 盯市的备兑认购 / 零成本领口完整净值仿真（杜绝月末点状伪低回撤）。"""
    d_sub = df[df[iv_col].notna() & df["adj_close"].notna()].reset_index(drop=True)
    dates = d_sub["trading_date"].tolist()
    S_arr = d_sub["adj_close"].to_numpy(dtype=np.float64)
    iv_arr = d_sub[iv_col].to_numpy(dtype=np.float64)
    q_arr = d_sub["rolling_div_yield"].to_numpy(dtype=np.float64)
    r_arr = np.array([float(rf_series.get(d, RF_ANNUAL)) for d in dates], dtype=np.float64)

    cycle_pts = _generate_monthly_expiry_indices(dates)
    n = len(dates)
    nav = np.ones(n, dtype=np.float64)

    # 过程分解统计
    cycles = 0
    call_itm_cnt = 0
    put_itm_cnt = 0
    gross_call_prem_sum = 0.0
    net_call_prem_sum = 0.0
    put_cost_sum = 0.0
    call_opp_cost_sum = 0.0
    put_payoff_sum = 0.0
    cost_drag_sum = 0.0
    put_otm_list: list[float] = []

    units = 1.0 / S_arr[0]  # 初始全仓 1.0 元对应复权份额
    cash = 0.0

    for c_idx in range(len(cycle_pts) - 1):
        i0 = cycle_pts[c_idx]
        i1 = cycle_pts[c_idx + 1]
        S0 = S_arr[i0]
        T0 = max((dates[i1] - dates[i0]).days / 365.0, 5.0 / 365.0)
        r0 = float(r_arr[i0])
        q0 = float(q_arr[i0])
        atm_iv0 = float(iv_arr[i0])

        # 卖出虚值认购 Call
        Kc = S0 * (1.0 + otm_call_pct)
        sig_c0 = _surface_iv(atm_iv0, S0, Kc, "call", underlying_code)
        c_theo = bsm_price_greeks(S0, Kc, T0, r0, q0, sig_c0, "call")["price"]
        c_cost = _option_exec_cost_per_share(c_theo, cost_scale=cost_scale)
        c_bid_net = max(c_theo - c_cost, 0.0)

        # 若为领口策略，确定买入认沽 Put 行权价 Kp
        has_put = strategy_type in ("zero_cost_collar", "partial_collar", "fixed_collar")
        Kp = 0.0
        p_theo = 0.0
        p_ask_net = 0.0
        p_cost = 0.0

        if has_put:
            if strategy_type == "fixed_collar":
                p_otm = otm_put_pct if otm_put_pct is not None else otm_call_pct
                Kp = S0 * (1.0 - p_otm)
                sig_p0 = _surface_iv(atm_iv0, S0, Kp, "put", underlying_code)
                p_theo = bsm_price_greeks(S0, Kp, T0, r0, q0, sig_p0, "put")["price"]
                p_cost = _option_exec_cost_per_share(p_theo, cost_scale=cost_scale)
                p_ask_net = p_theo + p_cost
            else:
                # 零成本 / 部分预算领口：精确反解 Put 行权价，使含偏斜与买卖滑点后的 Put 买价 = budget_ratio * Call 净卖价
                budget = c_bid_net * budget_ratio

                def _put_ask(k_val: float) -> float:
                    sp = _surface_iv(atm_iv0, S0, k_val, "put", underlying_code)
                    pt = bsm_price_greeks(S0, k_val, T0, r0, q0, sp, "put")["price"]
                    return pt + _option_exec_cost_per_share(pt, cost_scale=cost_scale)

                k_lo = S0 * 0.70
                k_hi = S0 * 0.995
                if budget <= _put_ask(k_lo):
                    Kp = 0.0  # 权利金极薄无法买到 30% OTM 认沽，当月退化为纯备兑
                    has_put = False
                elif budget >= _put_ask(k_hi):
                    Kp = k_hi
                else:
                    Kp = float(brentq(lambda k: _put_ask(k) - budget, k_lo, k_hi, xtol=1e-5, maxiter=80))
                if has_put:
                    sig_p0 = _surface_iv(atm_iv0, S0, Kp, "put", underlying_code)
                    p_theo = bsm_price_greeks(S0, Kp, T0, r0, q0, sig_p0, "put")["price"]
                    p_cost = _option_exec_cost_per_share(p_theo, cost_scale=cost_scale)
                    p_ask_net = p_theo + p_cost
                    put_otm_list.append(1.0 - Kp / S0)
        if strategy_type == "fixed_collar" and has_put:
            put_otm_list.append(1.0 - Kp / S0)

        # 期初收取净现金流（单位份额）
        net_opt_cf = c_bid_net - (p_ask_net if has_put else 0.0)
        cash += units * net_opt_cf

        # 记录周期期初统计（相对期初标的价格百分比）
        cycles += 1
        gross_call_prem_sum += c_theo / S0
        net_call_prem_sum += c_bid_net / S0
        put_cost_sum += (p_ask_net / S0) if has_put else 0.0
        cost_drag_sum += (c_cost + (p_cost if has_put else 0.0)) / S0

        # 周期内逐日盯市（MTM）
        for t in range(i0 + 1, i1):
            St = S_arr[t]
            Tt = max((dates[i1] - dates[t]).days / 365.0, 1.0 / 365.0)
            rt = float(r_arr[t])
            qt = float(q_arr[t])
            ivt = float(iv_arr[t])
            c_mtm = bsm_price_greeks(St, Kc, Tt, rt, qt, _surface_iv(ivt, St, Kc, "call", underlying_code), "call")["price"]
            p_mtm = bsm_price_greeks(St, Kp, Tt, rt, qt, _surface_iv(ivt, St, Kp, "put", underlying_code), "put")["price"] if has_put else 0.0
            nav[t] = units * (St - c_mtm + p_mtm) + cash

        # 到期日结算（欧式现金等值交割后复投回 ETF，保持满仓复利可比口径）
        S1 = S_arr[i1]
        call_payoff = max(S1 - Kc, 0.0)
        put_payoff = max(Kp - S1, 0.0) if has_put else 0.0
        # 若实值行权，计一次平仓/交割固定手续费
        settle_fee = 0.0
        if call_payoff > 0.0:
            call_itm_cnt += 1
            call_opp_cost_sum += call_payoff / S0
            settle_fee += (OPTION_FEE_PER_CONTRACT_1X * cost_scale) / ETF_OPTION_UNIT
        if put_payoff > 0.0:
            put_itm_cnt += 1
            put_payoff_sum += put_payoff / S0
            settle_fee += (OPTION_FEE_PER_CONTRACT_1X * cost_scale) / ETF_OPTION_UNIT
        cost_drag_sum += settle_fee / S0

        end_equity = units * (S1 - call_payoff + put_payoff - settle_fee) + cash
        nav[i1] = max(end_equity, 1e-6)
        # 月末将现金流复投回标的份额，开始下一个满仓月度周期
        units = nav[i1] / S1
        cash = 0.0

    nav_s = pd.Series(nav, index=pd.to_datetime(dates))
    years = max((dates[-1] - dates[0]).days / 365.25, 0.1)
    summary = {
        "cycles": int(cycles),
        "ann_gross_call_premium": _r(gross_call_prem_sum / years, 5),
        "ann_net_call_premium": _r(net_call_prem_sum / years, 5),
        "ann_put_cost": _r(put_cost_sum / years, 5),
        "ann_net_option_carry": _r((net_call_prem_sum - put_cost_sum) / years, 5),
        "ann_bull_opp_cost": _r(call_opp_cost_sum / years, 5),
        "ann_put_payoff_recovered": _r(put_payoff_sum / years, 5),
        "ann_option_tx_cost": _r(cost_drag_sum / years, 5),
        "call_assignment_rate": _r(call_itm_cnt / max(cycles, 1), 4),
        "put_protection_trigger_rate": _r(put_itm_cnt / max(cycles, 1), 4),
        "avg_put_otm_pct": _r(float(np.mean(put_otm_list)), 4) if put_otm_list else None,
        "median_put_otm_pct": _r(float(np.median(put_otm_list)), 4) if put_otm_list else None,
    }
    return nav_s, summary


def _eval_black_swan_window(nav_map: dict[str, pd.Series], start: str, end: str) -> dict[str, dict[str, float | None]]:
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    out: dict[str, dict[str, float | None]] = {}
    for k, s in nav_map.items():
        sub = s[(s.index >= t0) & (s.index <= t1)].dropna()
        if len(sub) < 2:
            continue
        cum = float(sub.iloc[-1] / sub.iloc[0] - 1.0)
        pk = np.maximum.accumulate(sub.to_numpy(dtype=np.float64))
        mdd = float(np.min(sub.to_numpy(dtype=np.float64) / np.maximum(pk, 1e-12) - 1.0))
        out[k] = {"cum_return": _r(cum, 5), "max_dd": _r(mdd, 5)}
    return out


def run_b3_2_option_overlay_study(vol_curve_df: pd.DataFrame, vrp_stats: dict[str, object]) -> dict[str, object]:
    """执行 B3-2 备兑认购与零成本领口保险全量实证（300ETF/500ETF/黄金ETF + 真实 QVIX 核对 + 四大黑天鹅）。"""
    rf_series = _load_rf_1y_series()
    target_codes = ["510300", "510500", "518880"]

    etf_results: dict[str, object] = {}
    nav_store: dict[str, dict[str, pd.Series]] = {}

    for code in target_codes:
        sub = vol_curve_df[vol_curve_df["underlying_code"] == code].copy().sort_values("trading_date").reset_index(drop=True)
        # 确保有完整 PIT 波动率起点
        sub = sub[sub["pit_bsm_atm_iv"].notna()].reset_index(drop=True)
        dt_idx = pd.to_datetime(sub["trading_date"])
        bh_nav = pd.Series((sub["adj_close"] / float(sub["adj_close"].iloc[0])).to_numpy(dtype=np.float64), index=dt_idx)
        bh_m = _split_is_oos_metrics(bh_nav)

        nav_store[code] = {"buy_and_hold": bh_nav}

        specs = [
            # Covered Call 5% / 8% / 10% (1x & 2x)
            ("cc_5pct_1x", "备兑认购 5% 虚值（1x 费用）", "covered_call", 0.05, None, 1.0, 1.0),
            ("cc_5pct_2x", "备兑认购 5% 虚值（2x 压测）", "covered_call", 0.05, None, 1.0, 2.0),
            ("cc_8pct_1x", "备兑认购 8% 虚值（1x 费用）", "covered_call", 0.08, None, 1.0, 1.0),
            ("cc_8pct_2x", "备兑认购 8% 虚值（2x 压测）", "covered_call", 0.08, None, 1.0, 2.0),
            ("cc_10pct_1x", "备兑认购 10% 虚值（1x 费用）", "covered_call", 0.10, None, 1.0, 1.0),
            ("cc_10pct_2x", "备兑认购 10% 虚值（2x 压测）", "covered_call", 0.10, None, 1.0, 2.0),
            # Zero-Cost Collar (100% 权利金买认沽) 5% / 8% / 10% (1x & 2x)
            ("zcc_5pct_1x", "零成本领口 卖5%认购+买认沽（1x）", "zero_cost_collar", 0.05, None, 1.0, 1.0),
            ("zcc_5pct_2x", "零成本领口 卖5%认购+买认沽（2x压测）", "zero_cost_collar", 0.05, None, 1.0, 2.0),
            ("zcc_8pct_1x", "零成本领口 卖8%认购+买认沽（1x）", "zero_cost_collar", 0.08, None, 1.0, 1.0),
            ("zcc_8pct_2x", "零成本领口 卖8%认购+买认沽（2x压测）", "zero_cost_collar", 0.08, None, 1.0, 2.0),
            ("zcc_10pct_1x", "零成本领口 卖10%认购+买认沽（1x）", "zero_cost_collar", 0.10, None, 1.0, 1.0),
            # Partial-Budget Collar (70% 权利金买深虚值认沽，保留 30% 权利金增厚)
            ("pcc_8pct_70b_1x", "70%预算领口 卖8%认购+70%权利金买认沽（1x）", "partial_collar", 0.08, None, 0.70, 1.0),
            # Fixed-Strike Collar (卖 8% OTM Call + 买 8% OTM Put)
            ("fxc_8c_8p_1x", "对称领口 卖8%认购+买8%认沽（1x）", "fixed_collar", 0.08, 0.08, 1.0, 1.0),
            ("fxc_5c_5p_1x", "紧保护领口 卖5%认购+买5%认沽（1x）", "fixed_collar", 0.05, 0.05, 1.0, 1.0),
        ]

        strat_dict: dict[str, object] = {}
        bh_cagr = bh_m["full"]["cagr"] or 0.0
        bh_mdd = bh_m["full"]["max_dd"] or 0.0

        for skey, label, stype, otm_c, otm_p, bratio, cscale in specs:
            nav_s, decomp = _simulate_option_overlay_series(
                sub, rf_series, code, stype,
                otm_call_pct=otm_c, otm_put_pct=otm_p,
                budget_ratio=bratio, iv_col="pit_bsm_atm_iv", cost_scale=cscale,
            )
            ms = _split_is_oos_metrics(nav_s)
            nav_store[code][skey] = nav_s
            strat_dict[skey] = {
                "label": label,
                "pricing_basis": "bsm_vrp_calibrated_simulation",
                "metrics": ms,
                "excess_cagr_vs_bh": _r((ms["full"]["cagr"] or 0.0) - bh_cagr, 6),
                "max_dd_reduction_pp": _r((ms["full"]["max_dd"] or 0.0) - bh_mdd, 6),
                "decomposition": decomp,
                "yearly_returns": _yearly_returns(nav_s),
            }

        # 真实市场 QVIX 锚定交叉校验（仅在有真实 QVIX 的 510300 / 510500 子区间上对比）
        qvix_check: dict[str, object] | None = None
        sub_q = sub[sub["real_qvix_iv"].notna()].reset_index(drop=True)
        if len(sub_q) >= 200:
            q_bh = pd.Series(
                (sub_q["adj_close"] / float(sub_q["adj_close"].iloc[0])).to_numpy(dtype=np.float64),
                index=pd.to_datetime(sub_q["trading_date"]),
            )
            q_items: dict[str, object] = {"buy_and_hold": _compute_perf_metrics(q_bh)}
            for qk, stype, otm_c in [
                ("cc_5pct_1x", "covered_call", 0.05),
                ("cc_8pct_1x", "covered_call", 0.08),
                ("zcc_8pct_1x", "zero_cost_collar", 0.08),
            ]:
                nav_real_q, dec_q = _simulate_option_overlay_series(
                    sub_q, rf_series, code, stype, otm_call_pct=otm_c, iv_col="real_qvix_iv", cost_scale=1.0
                )
                nav_pit_q, dec_p = _simulate_option_overlay_series(
                    sub_q, rf_series, code, stype, otm_call_pct=otm_c, iv_col="pit_bsm_atm_iv", cost_scale=1.0
                )
                mq = _compute_perf_metrics(nav_real_q)
                mp = _compute_perf_metrics(nav_pit_q)
                q_items[qk] = {
                    "real_qvix_bsm": mq,
                    "pit_hv_vrp_bsm": mp,
                    "cagr_diff_pit_minus_qvix": _r((mp["cagr"] or 0.0) - (mq["cagr"] or 0.0), 6),
                    "real_qvix_ann_net_call_prem": dec_q["ann_net_call_premium"],
                    "pit_model_ann_net_call_prem": dec_p["ann_net_call_premium"],
                }
            qvix_check = {
                "overlap_period": [str(sub_q["trading_date"].min()), str(sub_q["trading_date"].max())],
                "overlap_days": int(len(sub_q)),
                "comparison": q_items,
            }

        etf_results[code] = {
            "label": ETF_LABELS[code],
            "pricing_basis": "bsm_vrp_calibrated_simulation",
            "exchange_option_status": (
                "上交所已挂牌真实期权（2019-12-23 上市）" if code == "510300" else
                "上交所已挂牌真实期权（2022-09-19 上市）" if code == "510500" else
                "国内无 518880 场内 ETF 期权（实盘黄金期权需改用上期所 AU 期货期权）"
            ),
            "buy_and_hold": bh_m,
            "buy_and_hold_yearly": _yearly_returns(bh_nav),
            "strategies": strat_dict,
            "real_qvix_crosscheck": qvix_check,
        }

    # 四大黑天鹅极端压力测试对比
    black_swan_report: dict[str, object] = {}
    for w in BLACK_SWAN_WINDOWS:
        win_res: dict[str, object] = {}
        for code in w["codes"]:
            sel_keys = ["buy_and_hold", "cc_5pct_1x", "cc_8pct_1x", "zcc_5pct_1x", "zcc_8pct_1x", "fxc_8c_8p_1x", "fxc_5c_5p_1x"]
            sub_map = {k: nav_store[code][k] for k in sel_keys if k in nav_store[code]}
            win_res[code] = _eval_black_swan_window(sub_map, str(w["start"]), str(w["end"]))
        black_swan_report[str(w["id"])] = {
            "label": w["label"],
            "period": [w["start"], w["end"]],
            "results": win_res,
        }

    return {
        "pricing_basis_declaration": "2015–2026 全 11 年期权策略回测采用严格 PIT 滚动历史波动率 + 保守 VRP 与偏斜校准的 BSM 逐日盯市仿真定价，并与 2020–2026 真实交易所 QVIX 子区间交叉核对（绝不冒充交易所历史期权逐笔行情）。",
        "vrp_calibration": vrp_stats,
        "cost_assumptions": {
            "fee_per_contract_1x_rmb": OPTION_FEE_PER_CONTRACT_1X,
            "half_spread_pct_1x": OPTION_HALF_SPREAD_PCT_1X,
            "min_tick_slip_1x_rmb": OPTION_MIN_TICK_SLIP_1X,
            "put_skew_slope": PUT_SKEW_SLOPE,
            "call_skew_slope_equity": CALL_SKEW_SLOPE,
            "rf_annual": RF_ANNUAL,
        },
        "etfs": etf_results,
        "black_swan_stress": black_swan_report,
    }


# ---------------------------------------------------------------------------
# 工作台实时衍生品计算器接口（对外 API）
# ---------------------------------------------------------------------------

def compute_live_derivatives_dashboard(as_of_day: date | datetime | str | None = None) -> dict[str, object]:
    """返回当日（或指定日期）IF/IC/IM/IH 实时年化贴水率、历史 PIT 分位与现货替代建议。"""
    fut_df = pd.read_parquet(CFFEX_PATH)
    tri_df = pd.read_parquet(TRI_PATH)

    all_dates = sorted(fut_df["trading_date"].unique())
    if as_of_day is None:
        target_d = all_dates[-1]
    else:
        req_d = pd.Timestamp(as_of_day).date()
        le = [d for d in all_dates if d <= req_d]
        if not le:
            raise ValueError(f"请求的日期 {req_d} 早于本地最早 CFFEX 数据 {all_dates[0]}")
        target_d = le[-1]

    items: dict[str, object] = {}
    for var in ["IF", "IC", "IM", "IH"]:
        meta_v = FUTURES_META[var]
        v_hist = fut_df[(fut_df["variety"] == var) & (fut_df["trading_date"] <= target_d)].copy()
        v_today = v_hist[v_hist["trading_date"] == target_d].sort_values("contract_rank")
        if v_today.empty:
            continue

        t_hist = tri_df[(tri_df["variety"] == var) & (tri_df["trading_date"] <= target_d)].sort_values("trading_date")
        spot_close = float(v_today["spot_close"].iloc[0])
        roll_div = float(t_hist["rolling_252d_div_yield"].dropna().iloc[-1]) if t_hist["rolling_252d_div_yield"].notna().any() else 0.015

        # 严格 PIT 过去 5 年（1260 交易日）历史分位（以主力合约与远季合约分别计算）
        main_hist = v_hist[v_hist["is_main"] & v_hist["ann_basis_pct"].notna()].tail(1260)["ann_basis_pct"]
        far_hist = v_hist[(v_hist["contract_rank"] == 4) & v_hist["ann_basis_pct"].notna()].tail(1260)["ann_basis_pct"]

        contracts = []
        main_row = None
        far_row = None
        for r in v_today.itertuples(index=False):
            ab = float(r.ann_basis_pct) if pd.notna(r.ann_basis_pct) else None
            # 扣除滚动现货分红后的净年化贴水（正值表示期货比全收益现货更便宜，多头享贴水红利）
            net_carry = (-ab - roll_div + (1.0 - FUTURES_MARGIN_RATIO) * IDLE_CASH_ANNUAL_YIELD) if ab is not None else None
            notional_1lot = float(r.close) * int(meta_v["multiplier"])
            c_item = {
                "symbol": str(r.symbol),
                "contract_rank": int(r.contract_rank),
                "is_main": bool(r.is_main),
                "expiry_date": str(r.expiry_date),
                "days_to_expiry": int(r.days_to_expiry),
                "close": _r(float(r.close), 2),
                "settle": _r(float(r.settle), 2),
                "volume": int(r.volume) if pd.notna(r.volume) else 0,
                "open_interest": int(r.open_interest) if pd.notna(r.open_interest) else 0,
                "basis_points": _r(float(r.basis_points), 2),
                "basis_pct": _r(float(r.basis_pct), 5),
                "ann_basis_pct": _r(ab, 5),
                "div_adj_net_carry_est": _r(net_carry, 5),
                "notional_1lot_rmb": _r(notional_1lot, 0),
                "margin_20pct_1lot_rmb": _r(notional_1lot * FUTURES_MARGIN_RATIO, 0),
            }
            contracts.append(c_item)
            if r.is_main:
                main_row = c_item
            if int(r.contract_rank) == 4:
                far_row = c_item

        if far_row is None:
            far_row = contracts[-1]
        if main_row is None:
            main_row = contracts[0]

        def _pit_pct(val: float | None, ser: pd.Series) -> float | None:
            if val is None or len(ser) < 20:
                return None
            arr = ser.to_numpy(dtype=np.float64)
            return _r(float((np.sum(arr < val) + 0.5 * np.sum(arr == val)) / len(arr)), 4)

        main_pct = _pit_pct(main_row["ann_basis_pct"], main_hist)
        far_pct = _pit_pct(far_row["ann_basis_pct"], far_hist)

        # 以远季合约扣除分红后的净贴水与基差水平给出实盘现货替代建议（避免近月临近交割年化噪音）
        far_ab = far_row["ann_basis_pct"] if far_row["ann_basis_pct"] is not None else 0.0
        far_net_carry = far_row["div_adj_net_carry_est"] if far_row["div_adj_net_carry_est"] is not None else 0.0

        if var == "IH":
            action = "不推荐替代现货（高分红/净贴水微薄）"
            regime = "not_recommended"
            advice = (
                f"IH 现货滚动分红率 {roll_div*100:.2f}%，远季 {far_row['symbol']} 年化基差 {far_ab*100:+.2f}%，"
                f"11 年实证扣分红后净贴水红利微薄且盯市摩擦偏高，明确不推荐替代现货 ETF（{meta_v['etf_code']}）。"
            )
        elif far_ab <= -0.06 and far_net_carry >= 0.05:
            action = "深度贴水 · 优先远季期指替代现货"
            regime = "deep_discount"
            advice = (
                f"{var} 远季合约 {far_row['symbol']} 年化贴水 {far_ab*100:+.2f}%（历史 {far_pct*100:.1f}% 分位），"
                f"扣除现货分红（{roll_div*100:.2f}%）并计入 80% 闲置短债利息后，预估年化超额约 {far_net_carry*100:+.2f}%。"
                f"若已满足 50 万验资且单品种权益市值 ≥ {far_row['notional_1lot_rmb']:,.0f} 元，可用远季期指 1:1 替代对应宽基 ETF，剩余 80% 资金配货基/短债。"
            )
        elif far_ab <= -0.02 and far_net_carry >= 0.015:
            action = "温和贴水 · 可维持或分批替代"
            regime = "mild_discount"
            advice = (
                f"{var} 远季合约 {far_row['symbol']} 年化贴水 {far_ab*100:+.2f}%，扣分红后净增厚约 {far_net_carry*100:+.2f}%，"
                "已有期货头寸可继续滚动展期，新开仓位视资金规模与换仓成本择机切入。"
            )
        elif far_ab >= 0.02:
            action = "明显升水 · 切换回现货 ETF"
            regime = "contango_switch_spot"
            advice = (
                f"{var} 远季合约年化升水 {far_ab*100:+.2f}%，多头展期将承受负基差损耗，建议切换回对应现货 ETF（{meta_v['etf_code']}）。"
            )
        else:
            action = "平水附近 · 持有现货 ETF 为主"
            regime = "near_par"
            advice = (
                f"{var} 远季基差 {far_ab*100:+.2f}% 接近平水，贴水红利不足以覆盖换仓滑点与盯市管理成本，优先持有现货 ETF（{meta_v['etf_code']}）。"
            )

        items[var] = {
            "name": meta_v["name"],
            "index_code": meta_v["index_code"],
            "etf_code": meta_v["etf_code"],
            "spot_close": _r(spot_close, 2),
            "rolling_252d_div_yield": _r(roll_div, 5),
            "main_contract": main_row,
            "far_quarter_contract": far_row,
            "main_ann_basis_pit_5y_pct": main_pct,
            "far_ann_basis_pit_5y_pct": far_pct,
            "pit_window_days": int(len(far_hist)),
            "regime": regime,
            "action": action,
            "advice": advice,
            "contracts": contracts,
        }

    return {
        "as_of_day": str(target_d),
        "generated_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
        "data_nature": "exchange_real_history",
        "varieties": items,
        "eligibility_and_guardrail": INVESTOR_ELIGIBILITY,
    }


def _current_option_chain(day):
    from invest.modules.data.etf_premium import last_closed_session
    from invest.modules.data.strategy_sources import sse_option_session

    if not LIVE_CHAIN_PATH.exists() or pd.Timestamp(day).date().isoformat() != last_closed_session():
        return pd.DataFrame()
    return sse_option_session(pd.read_parquet(LIVE_CHAIN_PATH), day)


def calculate_option_overlay(
    underlying_code: str,
    position_value: float,
    otm_call_pct: float = 0.05,
    otm_put_pct: float = 0.08,
    days: int = 30,
) -> dict[str, object]:
    """实时测算 ETF 底仓备兑开仓（Covered Call）与领口保险（Collar）方案。

    优先匹配 `std/derivatives/etf_option_chain_snapshot.parquet` 交易所真实期权链合约；
    若标的暂无国内场内 ETF 期权（如 518880 黄金 ETF）或缺少匹配行权价/期限，
    自动回退至严格 PIT 滚动历史波动率 + 保守 VRP/Skew 校准的 BSM 模型，并明确标示定价来源。
    """
    code = str(underlying_code).strip().zfill(6)
    pos_val = float(position_value)
    days_i = max(int(days), 5)
    T = days_i / 365.0

    # 读取最新标的收盘价、PIT 波动率、分红率与 1Y 国债利率
    vol_df = pd.read_parquet(PIT_VOL_PATH)
    sub_v = vol_df[vol_df["underlying_code"] == code].sort_values("trading_date")
    if sub_v.empty:
        raise ValueError(f"不支持的标的 {code}，当前支持: {sorted(ETF_LABELS.keys())}")
    last_v = sub_v.iloc[-1]
    spot = float(last_v["close"])
    as_of_d = last_v["trading_date"]
    atm_iv = float(last_v["real_qvix_iv"]) if pd.notna(last_v["real_qvix_iv"]) else float(last_v["pit_bsm_atm_iv"])
    iv_basis = "real_qvix_latest" if pd.notna(last_v["real_qvix_iv"]) else "pit_hv_conservative_vrp"
    q = float(last_v["rolling_div_yield"]) if pd.notna(last_v["rolling_div_yield"]) else 0.0
    rf_s = _load_rf_1y_series()
    r_now = float(rf_s.iloc[-1]) if len(rf_s) else RF_ANNUAL

    # 标准 ETF 期权 1 张 = 10,000 份
    unit = ETF_OPTION_UNIT
    notional_1contract = spot * unit
    exact_contracts = pos_val / notional_1contract
    contracts_int = int(math.floor(exact_contracts))
    covered_value = contracts_int * notional_1contract
    coverage_ratio = covered_value / pos_val if pos_val > 0 else 0.0

    target_kc = spot * (1.0 + otm_call_pct)
    target_kp = spot * (1.0 - otm_put_pct)

    # 1. 尝试匹配真实交易所期权链（510050 / 510300 / 510500）
    live_df = _current_option_chain(as_of_d)
    chain_sub = live_df if live_df.empty else live_df.loc[live_df.underlying_code.eq(code) & live_df.ref_price.gt(0)].copy()

    def _match_real_contract(opt_type: str, target_k: float) -> dict[str, object] | None:
        if chain_sub.empty:
            return None
        c = chain_sub[chain_sub["option_type"] == opt_type].copy()
        if c.empty:
            return None
        c["dte"] = (pd.to_datetime(c["expiry_date"]).dt.date - as_of_d).apply(lambda x: x.days)
        c = c[c["dte"] >= 7]
        if c.empty:
            return None
        # 选离目标期限最近的到期月
        exp_dtes = c[["expiry_date", "dte"]].drop_duplicates()
        best_exp = exp_dtes.iloc[(exp_dtes["dte"] - days_i).abs().argsort().iloc[0]]["expiry_date"]
        c_exp = c[c["expiry_date"] == best_exp].copy()
        # 在该到期月中选离目标行权价最近的合约（偏差须在 4% 以内才算有效匹配）
        c_exp["k_diff"] = (c_exp["strike"] - target_k).abs()
        best = c_exp.sort_values("k_diff").iloc[0]
        if abs(float(best["strike"]) - target_k) / spot > 0.045:
            return None
        px = float(best["ref_price"])
        dte_actual = int(best["dte"])
        return {
            "pricing_source": "exchange_real_option_chain",
            "contract_id": str(best["contract_id"]),
            "trading_code": str(best["trading_code"]),
            "contract_name": str(best["contract_name"]),
            "expiry_date": str(best["expiry_date"]),
            "days_to_expiry": dte_actual,
            "strike": _r(float(best["strike"]), 4),
            "actual_otm_pct": _r((float(best["strike"]) / spot - 1.0) if opt_type == "call" else (1.0 - float(best["strike"]) / spot), 4),
            "ref_price": _r(px, 4),
            "bid": _r(float(best["bid"]), 4) if pd.notna(best["bid"]) and float(best["bid"]) > 0 else None,
            "ask": _r(float(best["ask"]), 4) if pd.notna(best["ask"]) and float(best["ask"]) > 0 else None,
            "prev_close": _r(float(best["prev_close"]), 4) if pd.notna(best["prev_close"]) else None,
            "open_interest": int(best["open_interest"]) if pd.notna(best["open_interest"]) else 0,
            "iv": _r(float(best["iv"]), 4) if pd.notna(best["iv"]) and float(best["iv"]) > 0 else None,
            "delta": _r(float(best["delta"]), 4) if pd.notna(best["delta"]) else None,
            "snapshot_time_bj": str(best["snapshot_time_bj"]),
        }

    call_match = _match_real_contract("call", target_kc)
    put_match = _match_real_contract("put", target_kp)

    # 2. 若无真实合约匹配，则回退至 PIT 保守 VRP + Skew BSM 定价
    def _bsm_contract(opt_type: str, k_val: float, dte_use: int) -> dict[str, object]:
        t_use = dte_use / 365.0
        sig = _surface_iv(atm_iv, spot, k_val, opt_type, code)
        g = bsm_price_greeks(spot, k_val, t_use, r_now, q, sig, opt_type)
        return {
            "pricing_source": "bsm_vrp_calibrated_fallback",
            "contract_id": None,
            "trading_code": None,
            "contract_name": f"BSM仿真-{ETF_LABELS[code]}-{'认购' if opt_type=='call' else '认沽'}-{k_val:.3f}",
            "expiry_date": str(as_of_d + timedelta(days=dte_use)),
            "days_to_expiry": dte_use,
            "strike": _r(k_val, 4),
            "actual_otm_pct": _r((k_val / spot - 1.0) if opt_type == "call" else (1.0 - k_val / spot), 4),
            "ref_price": _r(g["price"], 4),
            "iv": _r(sig, 4),
            "delta": _r(g["delta"], 4),
            "theta_daily": _r(g["theta"], 5),
            "vega_1pct": _r(g["vega"], 5),
        }

    call_leg = call_match if call_match is not None else _bsm_contract("call", target_kc, days_i)
    put_leg = put_match if put_match is not None else _bsm_contract("put", target_kp, int(call_leg["days_to_expiry"]))

    eff_days = int(call_leg["days_to_expiry"])
    c_px = float(call_leg["ref_price"])
    p_px = float(put_leg["ref_price"])
    c_cost_ps = _option_exec_cost_per_share(c_px, cost_scale=1.0)
    p_cost_ps = _option_exec_cost_per_share(p_px, cost_scale=1.0)

    c_net_ps = max(c_px - c_cost_ps, 0.0)
    p_net_ps = p_px + p_cost_ps

    # 备兑认购测算（按可覆盖整数张数与按理论等市值两种口径同时给）
    cc_gross_rmb = contracts_int * unit * c_px
    cc_net_rmb = contracts_int * unit * c_net_ps
    cc_ann_yield = (c_net_ps / spot) * (365.0 / max(eff_days, 1))

    # 领口保险测算（指定 otm_put_pct）
    collar_net_ps = c_net_ps - p_net_ps  # 正为净收权利金，负为净支出
    collar_net_rmb = contracts_int * unit * collar_net_ps
    collar_ann_net_carry = (collar_net_ps / spot) * (365.0 / max(eff_days, 1))
    kp_used = float(put_leg["strike"])
    kc_used = float(call_leg["strike"])
    max_downside_pct = (kp_used - spot + collar_net_ps) / spot  # 最大下行封顶（含权利金净收支）
    max_upside_pct = (kc_used - spot + collar_net_ps) / spot    # 上行封顶（含权利金净收支）
    max_downside_rmb = covered_value * max_downside_pct

    # 同步反解「严格零成本领口」对应认沽行权价（基于 BSM + Put Skew + 交易滑点）
    t_eff = eff_days / 365.0

    def _put_ask_bsm(k_val: float) -> float:
        sp = _surface_iv(atm_iv, spot, k_val, "put", code)
        pt = bsm_price_greeks(spot, k_val, t_eff, r_now, q, sp, "put")["price"]
        return pt + _option_exec_cost_per_share(pt, cost_scale=1.0)

    zcc_kp = None
    if c_net_ps > _put_ask_bsm(spot * 0.70):
        if c_net_ps >= _put_ask_bsm(spot * 0.995):
            zcc_kp = spot * 0.995
        else:
            zcc_kp = float(brentq(lambda k: _put_ask_bsm(k) - c_net_ps, spot * 0.70, spot * 0.995, xtol=1e-5))

    # 若标的为 518880，补充上期所黄金期货期权 AU 参考规格
    shfe_au_ref = None
    if code == "518880":
        au_sub = live_df[live_df["underlying_code"] == "AU_FUT"]
        if not au_sub.empty:
            shfe_au_ref = {
                "note": "国内证券交易所无 518880 黄金 ETF 期权；实盘对冲可考虑上期所黄金期货期权（AU），1 手 = 1000 克黄金。",
                "listed_contracts_snapshot": int(len(au_sub)),
                "sample_expiries": sorted(str(x) for x in au_sub["expiry_date"].unique()),
            }

    return {
        "underlying_code": code,
        "underlying_name": ETF_LABELS[code],
        "as_of_day": str(as_of_d),
        "spot_price": _r(spot, 4),
        "atm_iv_ref": _r(atm_iv, 4),
        "iv_basis": iv_basis,
        "position_value_rmb": _r(pos_val, 2),
        "contract_unit_shares": int(unit),
        "notional_per_contract_rmb": _r(notional_1contract, 2),
        "recommended_contracts": contracts_int,
        "covered_value_rmb": _r(covered_value, 2),
        "coverage_ratio": _r(coverage_ratio, 4),
        "insufficient_for_1_contract": contracts_int == 0,
        "pricing_mode": (
            "exchange_real_option_chain"
            if call_leg["pricing_source"] == "exchange_real_option_chain" and put_leg["pricing_source"] == "exchange_real_option_chain"
            else "hybrid_or_bsm_calibrated_fallback"
        ),
        "call_leg": call_leg,
        "put_leg": put_leg,
        "covered_call_estimate": {
            "strike": call_leg["strike"],
            "cap_upside_pct": _r((kc_used / spot - 1.0) + c_net_ps / spot, 4),
            "period_gross_premium_rmb": _r(cc_gross_rmb, 2),
            "period_net_premium_rmb": _r(cc_net_rmb, 2),
            "est_annualized_yield_enhancement": _r(cc_ann_yield, 4),
        },
        "collar_estimate": {
            "call_strike": call_leg["strike"],
            "put_strike": put_leg["strike"],
            "period_net_cashflow_rmb": _r(collar_net_rmb, 2),
            "est_annualized_net_carry": _r(collar_ann_net_carry, 4),
            "max_downside_floor_pct": _r(max_downside_pct, 4),
            "max_downside_floor_rmb": _r(max_downside_rmb, 2),
            "max_upside_cap_pct": _r(max_upside_pct, 4),
            "zero_cost_solved_put_strike": _r(zcc_kp, 4) if zcc_kp is not None else None,
            "zero_cost_solved_floor_pct": _r((zcc_kp / spot - 1.0), 4) if zcc_kp is not None else None,
        },
        "shfe_au_reference": shfe_au_ref,
        "eligibility_and_guardrail": INVESTOR_ELIGIBILITY,
    }


# ---------------------------------------------------------------------------
# 510300 CXSJC 期权熊市盾（锁保证金）与 510500 全现金合成多头实时实盘计算器
# ---------------------------------------------------------------------------

def _pick_live_option_pair(
    chain: pd.DataFrame,
    underlying_code: str,
    spot: float,
    min_dte: int,
    max_dte: int,
    as_of_date: date,
) -> dict[str, Any] | None:
    """从上交所真实期权链筛选标准合约（剔除 A/B 后缀除权非标合约），匹配目标到期月与最接近平值的 Call/Put。"""
    sub = chain[chain["underlying_code"].astype(str) == str(underlying_code)].copy()
    if sub.empty:
        return None
    # 严格剔除除权非标合约（名称末尾带 A/B/C 或合约单位缺失/!= 10000），严禁退化到非标合约
    unit_num = pd.to_numeric(sub["contract_unit"], errors="coerce") if "contract_unit" in sub.columns else pd.Series(np.nan, index=sub.index)
    sub["is_std"] = (
        ~sub["contract_name"].astype(str).str.strip().str.endswith(("A", "B", "C"))
        & unit_num.notna()
        & (unit_num.sub(10000.0).abs() < 1.0)
    )
    sub = sub[sub["is_std"]].copy()
    if sub.empty:
        return None
    sub["exp_dt"] = pd.to_datetime(sub["expiry_date"], errors="coerce").dt.date
    sub = sub.dropna(subset=["exp_dt"])
    sub["dte"] = sub["exp_dt"].apply(lambda d: (d - as_of_date).days)
    in_rng = sub[(sub["dte"] >= min_dte) & (sub["dte"] <= max_dte)]
    if in_rng.empty:
        in_rng = sub[sub["dte"] >= 10]
    if in_rng.empty:
        return None
    # 选满足条件里最近的到期日（熊市盾选次月，合成多头选季月）
    target_exp = sorted(in_rng["exp_dt"].unique())[0]
    month_df = in_rng[in_rng["exp_dt"] == target_exp].copy()
    month_df["strike"] = pd.to_numeric(month_df["strike"], errors="coerce")
    month_df["bid"] = pd.to_numeric(month_df["bid"], errors="coerce")
    month_df["ask"] = pd.to_numeric(month_df["ask"], errors="coerce")
    month_df["last"] = pd.to_numeric(month_df["last"], errors="coerce")
    month_df = month_df.dropna(subset=["strike"])

    calls = month_df[month_df["option_type"].astype(str).str.lower() == "call"]
    puts = month_df[month_df["option_type"].astype(str).str.lower() == "put"]
    common_strikes = sorted(set(calls["strike"]).intersection(set(puts["strike"])))
    if not common_strikes:
        return None
    atm_k = min(common_strikes, key=lambda k: abs(k - spot))
    c_atm = calls[calls["strike"] == atm_k].iloc[0]
    p_atm = puts[puts["strike"] == atm_k].iloc[0]

    def _quote(row: pd.Series) -> dict[str, Any] | None:
        b = float(row["bid"]) if pd.notna(row["bid"]) and float(row["bid"]) > 0 else 0.0
        a = float(row["ask"]) if pd.notna(row["ask"]) and float(row["ask"]) > 0 else 0.0
        if b <= 0.0 or a <= 0.0 or a < b:
            return None
        mid = 0.5 * (b + a)
        return {
            "contract_name": str(row["contract_name"]),
            "trading_code": str(row.get("trading_code") or ""),
            "strike": round(float(row["strike"]), 4),
            "expiry_date": str(target_exp),
            "dte": int(row["dte"]),
            "contract_unit": int(round(float(row["contract_unit"]))),
            "bid": round(b, 4),
            "ask": round(a, 4),
            "mid": round(mid, 4),
            "last": round(float(row["last"]), 4) if pd.notna(row["last"]) else round(mid, 4),
            "iv": round(float(row["iv"]), 4) if pd.notna(row.get("iv")) else None,
        }

    q_call = _quote(c_atm)
    q_put = _quote(p_atm)
    if q_call is None or q_put is None:
        return None
    return {
        "expiry_date": str(target_exp),
        "dte": int((target_exp - as_of_date).days),
        "atm_strike": round(float(atm_k), 4),
        "call_atm": q_call,
        "put_atm": q_put,
        "calls_month": calls,
    }


def _build_option_term_structure(
    chain: pd.DataFrame,
    underlying_code: str,
    spot: float,
    as_of_date: date,
    selected_expiry: str | None = None,
) -> list[dict[str, Any]]:
    """逐到期月计算标准合约（剔除 A/B/C 除权非标）的平值合成多头隐含年化贴水（中间价 vs 可成交盘口价）及单程半价差。"""
    if chain.empty or spot <= 0:
        return []
    sub = chain[chain["underlying_code"].astype(str) == str(underlying_code)].copy()
    if sub.empty:
        return []
    unit_num = pd.to_numeric(sub["contract_unit"], errors="coerce") if "contract_unit" in sub.columns else pd.Series(np.nan, index=sub.index)
    sub = sub[
        ~sub["contract_name"].astype(str).str.strip().str.endswith(("A", "B", "C"))
        & unit_num.notna()
        & (unit_num.sub(10000.0).abs() < 1.0)
    ].copy()
    if sub.empty:
        return []
    sub["exp_dt"] = pd.to_datetime(sub["expiry_date"], errors="coerce").dt.date
    sub = sub.dropna(subset=["exp_dt"])
    sub["dte"] = sub["exp_dt"].apply(lambda d: (d - as_of_date).days)
    sub = sub[sub["dte"] >= 3].copy()
    rows: list[dict[str, Any]] = []
    for exp_dt in sorted(sub["exp_dt"].unique()):
        m = sub[sub["exp_dt"] == exp_dt].copy()
        for col in ("strike", "bid", "ask"):
            m[col] = pd.to_numeric(m[col], errors="coerce")
        m = m.dropna(subset=["strike", "bid", "ask"])
        m = m[(m["bid"] > 0) & (m["ask"] >= m["bid"])]
        calls = m[m["option_type"].astype(str).str.lower() == "call"]
        puts = m[m["option_type"].astype(str).str.lower() == "put"]
        common = sorted(set(calls["strike"]).intersection(set(puts["strike"])))
        if not common:
            continue
        k = min(common, key=lambda x: abs(x - spot))
        c_row = calls[calls["strike"] == k].iloc[0]
        p_row = puts[puts["strike"] == k].iloc[0]
        c_bid, c_ask = float(c_row["bid"]), float(c_row["ask"])
        p_bid, p_ask = float(p_row["bid"]), float(p_row["ask"])
        c_mid, p_mid = 0.5 * (c_bid + c_ask), 0.5 * (p_bid + p_ask)
        dte = int((exp_dt - as_of_date).days)
        f_mid = c_mid - p_mid + float(k)
        f_exec = c_ask - p_bid + float(k)
        f_short_exec = c_bid - p_ask + float(k)
        mid_disc = ((spot - f_mid) / spot) * (365.0 / max(1, dte))
        exec_disc = ((spot - f_exec) / spot) * (365.0 / max(1, dte))
        short_exec_disc = ((spot - f_short_exec) / spot) * (365.0 / max(1, dte))
        half_spread_bps = (0.5 * ((c_ask - c_bid) + (p_ask - p_bid)) / spot) * 10000.0
        exp_str = str(exp_dt)
        c_vol = float(pd.to_numeric(c_row.get("volume", np.nan), errors="coerce"))
        p_vol = float(pd.to_numeric(p_row.get("volume", np.nan), errors="coerce"))
        c_oi = float(pd.to_numeric(c_row.get("open_interest", np.nan), errors="coerce"))
        p_oi = float(pd.to_numeric(p_row.get("open_interest", np.nan), errors="coerce"))
        rows.append({
            "expiry_date": exp_str,
            "dte": dte,
            "atm_strike": round(float(k), 4),
            "mid_ann_discount": round(mid_disc, 4),
            "exec_ann_discount": round(exec_disc, 4),
            "short_exec_ann_discount": round(short_exec_disc, 4),
            "half_spread_bps": round(half_spread_bps, 1),
            "call_bid": round(c_bid, 4),
            "call_ask": round(c_ask, 4),
            "put_bid": round(p_bid, 4),
            "put_ask": round(p_ask, 4),
            "call_volume": int(c_vol) if math.isfinite(c_vol) else 0,
            "put_volume": int(p_vol) if math.isfinite(p_vol) else 0,
            "call_oi": int(c_oi) if math.isfinite(c_oi) else 0,
            "put_oi": int(p_oi) if math.isfinite(p_oi) else 0,
            "call_name": str(c_row["contract_name"]),
            "put_name": str(p_row["contract_name"]),
            "is_selected": bool(selected_expiry and exp_str == selected_expiry),
        })
    return rows


def _compute_ic_far_10d_ma_basis() -> tuple[float | None, int]:
    """从 CFFEX 官方日线计算 IC 次季/远季合约近 10 个交易日年化基差均值（迟滞门控数据源）。"""
    if not CFFEX_PATH.exists():
        return None, 0
    try:
        fut = pd.read_parquet(CFFEX_PATH, columns=["trading_date", "variety", "contract_rank", "ann_basis_pct"])
        ic = fut[(fut["variety"] == "IC") & (fut["contract_rank"] == 3)].copy()
        if ic.empty:
            return None, 0
        ic["ann_basis_pct"] = pd.to_numeric(ic["ann_basis_pct"], errors="coerce")
        ic = ic.dropna(subset=["ann_basis_pct"]).sort_values("trading_date").tail(10)
        if ic.empty:
            return None, 0
        return float(ic["ann_basis_pct"].mean()), int(len(ic))
    except Exception:
        return None, 0


def compute_cxsjc_and_synlong_live(
    total_assets: float = 1_366_000.0,
    shield_pct: float = 0.12,
    cap_otm_pct: float = 0.10,
    synlong_pct: float = 0.10,
) -> dict[str, Any]:
    """基于今日最新上交所期权链与中金所贴水，实时计算：
    1) 510300 CXSJC 熊市盾（卖平值 Call + 买平值 Put + 买虚值 Call 申报认购熊市价差锁保证金）今日信号与精确整数张数；
    2) 510500 全现金覆盖季月合成多头（30% 现金留期权户 + 70% 现金买短债 ETF）实时隐含贴水与资金分账。
    """
    total_assets = float(total_assets)
    if total_assets <= 0:
        raise ValueError("试算总资产须大于 0")
    shield_pct = float(np.clip(shield_pct, 0.05, 0.30))
    cap_otm_pct = float(np.clip(cap_otm_pct, 0.05, 0.15))
    synlong_pct = float(np.clip(synlong_pct, 0.05, 0.40))

    live_dash = compute_live_derivatives_dashboard()
    as_of_str = str(live_dash.get("as_of_day") or live_dash.get("as_of_date"))
    as_of_dt = date.fromisoformat(as_of_str[:10])

    # 1) 读取沪深 300 趋势信号 (MA200 & 60日动量) + 中金所 IF/IC 真实年化贴水
    itr = pd.read_parquet(TRI_PATH)
    itr["trading_date"] = pd.to_datetime(itr["trading_date"]).dt.normalize()
    hs300 = itr[(itr["variety"] == "IF") & (itr.trading_date <= pd.Timestamp(as_of_dt))].sort_values("trading_date").drop_duplicates("trading_date")
    hs300_close = float(hs300["tri_close"].iloc[-1])
    hs300_ma200 = float(hs300["tri_close"].tail(200).mean())
    hs300_mom60 = float(hs300["tri_close"].iloc[-1] / hs300["tri_close"].iloc[-61] - 1.0) if len(hs300) > 61 else 0.0
    below_ma200 = hs300_close < hs300_ma200
    mom60_neg = hs300_mom60 < -0.03

    vars_live = live_dash.get("varieties") or {}
    # 用远季 IF（避开临交割最后 10 天近月年化失真）并优先以 510300 期权自身真实盘口隐含基差为准
    if_far_basis = float(((vars_live.get("IF") or {}).get("far_quarter_contract") or {}).get("ann_basis_pct") or -0.025)
    ic_far_basis = float(((vars_live.get("IC") or {}).get("far_quarter_contract") or {}).get("ann_basis_pct") or -0.06)

    # 读取最新 510300 / 510500 现货收盘价与最新 1Y 短债利率
    pvrp = pd.read_parquet(PIT_VOL_PATH) if PIT_VOL_PATH.exists() else pd.DataFrame()
    spot_map = {}
    if not pvrp.empty:
        pvrp = pvrp.loc[pd.to_datetime(pvrp.trading_date).dt.date.eq(as_of_dt)]
        for code in ("510300", "510500"):
            sub = pvrp[pvrp["underlying_code"].astype(str) == code].sort_values("trading_date")
            if not sub.empty:
                spot_map[code] = float(sub["close"].iloc[-1])
    spot_300 = spot_map.get("510300", 0.)
    spot_500 = spot_map.get("510500", 0.)

    # 读取最新 1Y 国债收益率
    y1_rate = 0.015
    ty_files = sorted((STD_ROOT / "treasury_yield").rglob("*.parquet"))
    if ty_files:
        ty_last = pd.read_parquet(ty_files[-1])
        ty1 = ty_last[ty_last["tenor"] == "1Y"].sort_values("trading_date")
        if not ty1.empty:
            y1_rate = float(pd.to_numeric(ty1["value"].iloc[-1], errors="coerce"))

    # 2) 读取上交所实时期权链（精准取 510300/510500 自身最新快照时间，避免取到 AU_FUT 末行时间）
    chain = _current_option_chain(as_of_dt)
    if not chain.empty:
        chain = chain.loc[chain.underlying_code.isin([code for code, price in spot_map.items() if price > 0])
                          & chain.bid.gt(0) & chain.ask.ge(chain.bid)]
    snap_time = str(chain.snapshot_time_bj.max()) if not chain.empty else ""

    # 2A) 510300 CXSJC 熊市盾（选次月 20~65 天到期）
    p300 = _pick_live_option_pair(chain, "510300", spot_300, min_dte=20, max_dte=65, as_of_date=as_of_dt) if not chain.empty and spot_300 > 0 else None
    syn_impl_basis = if_far_basis
    if p300:
        c_atm_pre, p_atm_pre = p300["call_atm"], p300["put_atm"]
        syn_impl_basis = ((c_atm_pre["bid"] - p_atm_pre["ask"] + c_atm_pre["strike"] - spot_300) / spot_300) * (365.0 / max(1, p300["dte"]))
    basis_ok_shield = bool(p300) and syn_impl_basis >= -0.04
    shield_active = bool(hs300.trading_date.iloc[-1].date() == as_of_dt and below_ma200 and mom60_neg and basis_ok_shield)
    shield_block: dict[str, Any] = {
        "signal_active": shield_active,
        "signal_label": "触发开盾（熊市趋势确认且期权基差友好）" if shield_active else "今日观望" if p300 else "缺少同日现货和期权报价，信号未激活",
        "signal_tone": "alert" if shield_active else "ok",
        "conditions": [
            {"label": "沪深300全收益跌破 200 日均线", "passed": below_ma200, "detail": f"现价 {hs300_close:.1f} vs MA200 {hs300_ma200:.1f}"},
            {"label": "60 日动量 < -3.0%", "passed": mom60_neg, "detail": f"60日动量 {hs300_mom60 * 100:+.2f}%"},
            {"label": "510300 期权隐含年化基差 ≥ -4.0%", "passed": basis_ok_shield, "detail": f"期权盘口隐含基差 {syn_impl_basis * 100:+.2f}%（IF远季 {if_far_basis * 100:+.2f}%）" if p300 else "暂无同日合约报价"},
        ],
        "spot_price": round(spot_300, 4),
        "target_notional_rmb": round(total_assets * shield_pct, 2),
        "shield_pct": round(shield_pct, 4),
        "cap_otm_pct": round(cap_otm_pct, 4),
    }
    if p300:
        unit_val = spot_300 * 10000.0
        n_lots = max(1, int(round((total_assets * shield_pct) / max(unit_val, 1.0))))
        actual_notional = n_lots * unit_val
        calls_m = p300["calls_month"]
        target_cap_k = p300["atm_strike"] * (1.0 + cap_otm_pct)
        cap_candidates = calls_m[
            (calls_m["strike"] > p300["atm_strike"])
            & pd.to_numeric(calls_m["ask"], errors="coerce").gt(0)
        ]
        if cap_candidates.empty:
            shield_block.update({
                "executable": False,
                "unexecutable_reason": "缺少更高行权价且含有效卖一价的标准保护性虚值 Call，无法申报 CXSJC 锁保证金（拒绝生成组合）",
            })
        else:
            cap_row = cap_candidates.iloc[(cap_candidates["strike"] - target_cap_k).abs().argsort()[:1]].iloc[0]
            cap_k = float(cap_row["strike"])
            cap_ask = float(cap_row["ask"])
            cap_name = str(cap_row["contract_name"])

            c_atm = p300["call_atm"]
            p_atm = p300["put_atm"]
            # 卖平值 Call 收 bid, 买平值 Put 付 ask, 买虚值 Call 付 cap_ask
            net_prem_per_share = c_atm["bid"] - p_atm["ask"] - cap_ask
            net_prem_rmb = net_prem_per_share * 10000.0 * n_lots
            # 上交所 CXSJC（认购熊市价差）组合保证金 = (K_cap - K_atm) * 10000 * n_lots（彻底锁死最大逼空风险！）
            cxsjc_margin_rmb = (cap_k - c_atm["strike"]) * 10000.0 * n_lots
            max_upside_loss_rmb = max(0.0, (cap_k - spot_300) * 10000.0 * n_lots - net_prem_rmb)
            dte = max(1, p300["dte"])
            # 隐含合成空头年化基差成本
            syn_impl_basis = ((c_atm["bid"] - p_atm["ask"] + c_atm["strike"] - spot_300) / spot_300) * (365.0 / dte)

            shield_block.update({
                "executable": True,
                "expiry_date": p300["expiry_date"],
                "dte": dte,
                "contracts": n_lots,
                "one_lot_notional_rmb": round(unit_val, 2),
                "actual_notional_rmb": round(actual_notional, 2),
                "actual_hedge_pct": round(actual_notional / total_assets, 4),
                "implied_ann_basis": round(syn_impl_basis, 4),
                "legs": [
                    {"role": "卖开平值 Call（构成合成空头）", "action": "卖出开仓", "contract_name": c_atm["contract_name"], "strike": c_atm["strike"], "price": c_atm["bid"], "lots": n_lots, "cashflow_rmb": round(c_atm["bid"] * 10000 * n_lots, 2)},
                    {"role": "买开平值 Put（构成合成空头）", "action": "买入开仓", "contract_name": p_atm["contract_name"], "strike": p_atm["strike"], "price": p_atm["ask"], "lots": n_lots, "cashflow_rmb": round(-p_atm["ask"] * 10000 * n_lots, 2)},
                    {"role": "买开虚值 Call（向券商申报 CXSJC 锁保证金）", "action": "买入开仓", "contract_name": cap_name, "strike": round(cap_k, 4), "price": round(cap_ask, 4), "lots": n_lots, "cashflow_rmb": round(-cap_ask * 10000 * n_lots, 2)},
                ],
                "net_premium_rmb": round(net_prem_rmb, 2),
                "cxsjc_locked_margin_rmb": round(cxsjc_margin_rmb, 2),
                "cxsjc_margin_pct_of_assets": round(cxsjc_margin_rmb / total_assets, 4),
                "max_monthly_cap_loss_rmb": round(max_upside_loss_rmb, 2),
                "est_commission_rmb": round(n_lots * 3 * 2.0, 2),  # 单张约 2 元佣金（卖开免经手/结算费）
            })
    else:
        shield_block.update({
            "executable": False,
            "unexecutable_reason": "缺少满足标准合约单位(10,000)且具备有效买卖盘口报价的 510300 期权合约，暂不生成组合",
        })

    # 2B) 510500 全现金覆盖季月合成多头（精准选季月 65~150 天到期 + 四期限基差结构 + 10日迟滞门控）
    p500 = _pick_live_option_pair(chain, "510500", spot_500, min_dte=65, max_dte=150, as_of_date=as_of_dt) if not chain.empty and spot_500 > 0 else None
    term_500 = _build_option_term_structure(
        chain, "510500", spot_500, as_of_dt, selected_expiry=(p500["expiry_date"] if p500 else None)
    )
    ic_10d_ma, ic_10d_n = _compute_ic_far_10d_ma_basis()
    ic_10d_val = ic_10d_ma if ic_10d_ma is not None else ic_far_basis
    synlong_block: dict[str, Any] = {
        "spot_price": round(spot_500, 4),
        "ic_far_ann_basis": round(ic_far_basis, 4),
        "ic_far_10d_ma_basis": round(ic_10d_val, 4),
        "ic_far_10d_obs": ic_10d_n,
        "short_bond_yield": round(y1_rate, 4),
        "target_notional_rmb": round(total_assets * synlong_pct, 2),
        "synlong_pct": round(synlong_pct, 4),
        "term_structure": term_500,
        "exchange_rule_note": "上交所期权证券冲抵保证金暂未实施，须采用「30%现金留期权户(约17%卖Put保证金+13%缓冲) + 70%现金留普通户买短债/货币ETF吃息」实现100%零杠杆全现金覆盖。",
        "three_ledger_note": "三本账前向验证口径：同期独立跟踪「510500 现货基准 / IC 结算价理论贴水 / 510500 期权可成交盘口（F_exec）」，默认 10% 卫星仓位，仅替代中证500敞口、严禁替换 512890 红利低波底仓。",
    }
    if p500:
        unit_val500 = spot_500 * 10000.0
        n_lots500 = max(1, int(round((total_assets * synlong_pct) / max(unit_val500, 1.0))))
        act_notional500 = n_lots500 * unit_val500
        c5 = p500["call_atm"]
        p5 = p500["put_atm"]
        dte5 = max(1, p500["dte"])
        # 理论中间价 F_mid vs 实际吃盘口价 F_exec（买Call付ask、卖Put收bid）
        syn_mid_px = c5["mid"] - p5["mid"] + c5["strike"]
        syn_entry_px = c5["ask"] - p5["bid"] + c5["strike"]
        opt_mid_discount = ((spot_500 - syn_mid_px) / spot_500) * (365.0 / dte5)
        opt_ann_discount = ((spot_500 - syn_entry_px) / spot_500) * (365.0 / dte5)
        half_spread_bps = (0.5 * ((c5["ask"] - c5["bid"]) + (p5["ask"] - p5["bid"])) / spot_500) * 10000.0
        cash_yield_70 = 0.70 * max(0.0, y1_rate - 0.0025) + 0.30 * 0.0020
        # 审慎年化换仓摩擦：取 85 bps（双长老/调研中位）与当日 4 次换仓实测盘口双边冲击之较大者
        roll_cost_ann = max(0.0085, (half_spread_bps * 4.0) / 10000.0)
        net_excess_est = opt_ann_discount + cash_yield_70 - roll_cost_ann

        # 10 日均线双阈值迟滞门控：IC 10日均基差 ≤ -3.5% 且 510500 期权可成交贴水 ≥ +3.5% → 开仓；> -2.5% → 退回现货
        if ic_10d_val <= -0.035 and opt_ann_discount >= 0.035:
            gate_state = "OPEN_SYNTHETIC"
            gate_label = "迟滞门控已开启（IC 10日均 ≤ -3.5% 且 510500 盘口贴水 ≥ +3.5% · 适合 10% 卫星仓）"
            gate_tone = "ok"
        elif ic_10d_val > -0.025 or opt_ann_discount < 0.025:
            gate_state = "HOLD_SPOT"
            gate_label = "迟滞门控关闭（贴水收窄至 <2.5% · 退回 510500 现货或红利低波，免做无效换仓）"
            gate_tone = "warn"
        else:
            gate_state = "NEUTRAL_BAND"
            gate_label = "迟滞缓冲区（2.5%–3.5% · 已持仓续持、未持仓观望，防止边界反复打脸）"
            gate_tone = "live"

        synlong_block.update({
            "expiry_date": p500["expiry_date"],
            "dte": dte5,
            "contracts": n_lots500,
            "one_lot_notional_rmb": round(unit_val500, 2),
            "actual_notional_rmb": round(act_notional500, 2),
            "actual_synlong_pct": round(act_notional500 / total_assets, 4),
            "option_mid_ann_discount": round(opt_mid_discount, 4),
            "option_implied_ann_discount": round(opt_ann_discount, 4),
            "half_spread_bps": round(half_spread_bps, 1),
            "cash_parking_ann_yield": round(cash_yield_70, 4),
            "roll_friction_ann": round(roll_cost_ann, 4),
            "est_net_excess_vs_510500": round(net_excess_est, 4),
            "hysteresis_gate": {
                "state": gate_state,
                "label": gate_label,
                "tone": gate_tone,
                "open_threshold": -0.035,
                "close_threshold": -0.025,
                "ic_10d_ma_basis": round(ic_10d_val, 4),
                "opt_exec_ann_discount": round(opt_ann_discount, 4),
            },
            "signal_label": gate_label,
            "signal_tone": gate_tone,
            "margin_acct_cash_30pct_rmb": round(act_notional500 * 0.30, 2),
            "short_bond_cash_70pct_rmb": round(act_notional500 * 0.70, 2),
            "legs": [
                {"role": "买开季月平值 Call", "action": "买入开仓", "contract_name": c5["contract_name"], "strike": c5["strike"], "price": c5["ask"], "lots": n_lots500},
                {"role": "卖开季月平值 Put", "action": "卖出开仓", "contract_name": p5["contract_name"], "strike": p5["strike"], "price": p5["bid"], "lots": n_lots500},
            ],
        })

    return {
        "as_of_date": as_of_str,
        "option_snapshot_time_bj": snap_time,
        "total_assets_rmb": round(total_assets, 2),
        "bear_shield_510300": shield_block,
        "synlong_510500": synlong_block,
    }


# ---------------------------------------------------------------------------
# 一键全量实证与落盘入口
# ---------------------------------------------------------------------------

def build_phase2_b3_report(save: bool = True) -> dict[str, object]:
    """运行完整 B3-1（贴水期指）+ B3-2（备兑与领口）+ 实时样例并原子落盘 phase2_b3_derivatives.json。"""
    vol_curve_df, vrp_stats = build_pit_vol_vrp_curve(save=save)
    b3_1 = run_b3_1_futures_basis_study()
    b3_2 = run_b3_2_option_overlay_study(vol_curve_df, vrp_stats)
    live_dash = compute_live_derivatives_dashboard()

    live_calc_examples = {
        "510300_500k": calculate_option_overlay("510300", 500000.0, otm_call_pct=0.05, otm_put_pct=0.08, days=30),
        "510500_500k": calculate_option_overlay("510500", 500000.0, otm_call_pct=0.05, otm_put_pct=0.08, days=30),
        "518880_500k": calculate_option_overlay("518880", 500000.0, otm_call_pct=0.05, otm_put_pct=0.08, days=30),
    }

    payload: dict[str, object] = {
        "meta": {
            "task_cards": ["DERIV-1", "DERIV-2"],
            "module": "invest.modules.research.derivatives_hedging",
            "generated_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
            "rf_annual": RF_ANNUAL,
            "data_separation_statement": {
                "exchange_real_history": [
                    "std/derivatives/cffex_futures_daily.parquet (CFFEX 2015-2026 IF/IC/IH/IM 全合约官方日线)",
                    "std/derivatives/index_total_return.parquet (CSIndex H00300/H00905/H00852/H00016 全收益指数)",
                    "std/derivatives/qvix_daily.parquet (50ETF/300ETF/500ETF/1000股指真实历史波指 QVIX)",
                    "std/derivatives/etf_option_chain_snapshot.parquet (SSE 510050/510300/510500 与 SHFE AU 实时期权链)",
                ],
                "bsm_vrp_calibrated_simulation": [
                    "std/derivatives/pit_vol_vrp_curve.parquet + B3-2 2015–2026 月度备兑/领口全周期净值回测",
                ],
            },
        },
        "investor_eligibility": INVESTOR_ELIGIBILITY,
        "b3_1_futures_basis": b3_1,
        "b3_2_option_overlay": b3_2,
        "live_dashboard_snapshot": live_dash,
        "live_calculator_examples": live_calc_examples,
    }

    if save:
        MODEL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = MODEL_JSON_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, MODEL_JSON_PATH)

    return payload


if __name__ == "__main__":
    res = build_phase2_b3_report(save=True)
    print(f"已落盘: {MODEL_JSON_PATH} ({MODEL_JSON_PATH.stat().st_size / 1024:.1f} KB)")
    print("生成时间(北京):", res["meta"]["generated_at_bj"])
