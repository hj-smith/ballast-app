"""20.8 年时代自适应全天候核心引擎（P-VM30 / LVBAP-30 / 低利率纯PIT转债温度计）。

单一事实源（Single Source of Truth）：
- 实时配置（`/allocation`、`/rebalance`、`/api/rebalance/staged`、`/api/m/allocation`、前向模拟盘 `portfolio_paper`）
  与 20.8 年历史回测曲线（`long_horizon_20y_curves.json`）共享同一套经双长老审定的零未来函数核心算法。
- 严格遵守：
  1. 全部海外资产（美股、国际金、美元金丝雀、海外商品）按 A 股收盘前 T-1 时区滞后对齐；
  2. 2015-01-01 前禁用 30 年国债（防早期未发行/流动性不足前视）；
  3. 黄金总额硬上限 <= 25%，海外美股 QDII 目标硬上限 <= 28.5%（留 1.5pp 漂移缓冲严守 <= 30%）；
  4. 无杠杆（权重严格非负且和为 1.0），无静态评级前视偏差，转债温度计严格采用截至当期的扩张分位（<=75% 满仓 / 75–85% 半仓 / >85% 休眠归零转原生国债）。
"""
from __future__ import annotations

import json
import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

EXTENDED_PATH = STD_ROOT / "other_assets" / "long_horizon_extended.parquet"
CB_DIR = STD_ROOT / "convertible_bonds"
B1_JSON_PATH = DATA_ROOT / "模型" / "phase2_b1_cb_strategy.json"

TRADING_DAYS = 243.0
RF_ANNUAL = 0.02
LONG_START = pd.Timestamp("2006-03-01")

ALL_COLS = [
    "csi_div_lowvol_tri",
    "sp500_cny_tr",
    "ndx100_cny_tr",
    "gold_cny_tr",
    "commodity_cny_tr",
    "bond30y_tr",
    "bond10y_tr",
    "bond5y_tr",
    "cash_1y_tr",
]

COL_TO_ETF: dict[str, tuple[str, str]] = {
    "csi_div_lowvol_tri": ("512890", "A股红利低波核心（波动率管理 + 200日大熊市刹车）"),
    "sp500_cny_tr": ("513500", "美股标普出海核心（QDII 硬上限 ≤28.5%，高溢价优先场外联接）"),
    "ndx100_cny_tr": ("513100", "美股纳指科技出海（QDII 硬上限 ≤28.5%，高溢价优先场外联接）"),
    "gold_cny_tr": ("518880", "黄金避险硬资产锚（总权重硬封顶 ≤25%）"),
    "commodity_cny_tr": ("159985", "境内商品防御池（豆粕核心，对冲股债双杀与滞胀）"),
    "bond30y_tr": ("511090", "30年超长国债（仅当1年趋势占优时由防御池按70/30动态激活）"),
    "bond10y_tr": ("511260", "10年国债利率防守（防御池趋势过滤与超长债配对压舱）"),
    "bond5y_tr": ("511010", "5年国债中久期稳健防守"),
    "cash_1y_tr": ("511360", "短融现金/短久期压舱（吸收组合波动率封顶溢出与利率上行防御）"),
}

OVERSEAS_SHIFT_COLS = (
    "sp500_cny_tr",
    "ndx100_cny_tr",
    "gold_cny_tr",
    "commodity_cny_tr",
    "japan_cny_tr",
    "germany_cny_tr",
    "ust20y_cny_tr",
    "usagg_cny_tr",
    "spy_usd_tr",
    "efa_usd_tr",
    "eem_usd_tr",
    "agg_usd_tr",
    "tip_usd_tr",
)

_PANEL_CACHE: dict[str, Any] = {"sig": None, "full": None, "ftrend": None, "P_full": None, "R_full": None, "CAN_CN": None, "CAN_US": None, "bridged_days": 0}
_CB_TEMP_CACHE: dict[str, Any] = {"sig": None, "df": None}

# 实时行情尾段自动桥接映射（当 std/daily_bars 日期新于 long_horizon_extended.parquet 时，用同源场内 ETF 复权收益无缝接续，永不陈旧）
_LIVE_TAIL_ETF_MAP: dict[str, str] = {
    "csi_div_lowvol_tri": "512890",
    "csi_div_tri": "510880",
    "hs300_tri": "510300",
    "sp500_cny_tr": "513500",
    "ndx100_cny_tr": "513100",
    "gold_cny_tr": "518880",
    "commodity_cny_tr": "159985",
    "bond30y_tr": "511090",
    "bond10y_tr": "511260",
    "bond5y_tr": "511010",
    "cash_1y_tr": "511360",
    "hsi_cny": "159920",
    "hk_div_proxy_cny_tr": "159920",
    "spy_usd_tr": "513500",
    "efa_usd_tr": "513030",
    "eem_usd_tr": "159920",
    "agg_usd_tr": "511260",
}


def _append_live_etf_tail(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """当 std/daily_bars 已有比 long_horizon_extended.parquet 更新的交易日时，用本地 ETF 复权日收益无缝接续尾段（零跳变、永不滞后）。"""
    bar_files = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    if not bar_files or df.empty:
        return df, 0
    last_dt = df.index[-1]
    # 按年份严格覆盖从面板末日所在年份至今的全部日线分区，防止 2028 年起 [-2:] 截断衔接基期
    latest_files = [
        str(p) for p in bar_files
        if not (p.parent.name.startswith("year=") and p.parent.name[5:].isdigit())
        or int(p.parent.name[5:]) >= last_dt.year
    ] or [str(p) for p in bar_files[-2:]]
    import duckdb
    from invest.modules.data import etf_actions

    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    etf_codes = sorted(set(_LIVE_TAIL_ETF_MAP.values()))
    sub = sec[sec["code"].isin(etf_codes) & sec["instrument_type"].eq("ETF")]
    sid_to_code = dict(zip(sub["security_id"], sub["code"]))
    if not sid_to_code:
        return df, 0
    # 多取 last_dt 前 10 天用于严密对齐基期
    start_q = (last_dt - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    with duckdb.connect(config={"threads": 4}) as con:
        bars = con.execute(
            """SELECT security_id, trading_date, close
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?))
                 AND trading_date >= ?
                 AND close IS NOT NULL AND close > 0
               ORDER BY trading_date""",
            [latest_files, list(sid_to_code.keys()), start_q],
        ).df()
    if bars.empty:
        return df, 0
    bars["code"] = bars["security_id"].map(sid_to_code)
    bars["trading_date"] = pd.to_datetime(bars["trading_date"]).dt.normalize()
    piv_raw = bars.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index().ffill()
    new_dates = piv_raw.index[piv_raw.index > last_dt]
    if len(new_dates) == 0:
        return df, 0

    all_acts = etf_actions.load_etf_actions()
    piv_adj: dict[str, pd.Series] = {}
    for code in piv_raw.columns:
        s_r = piv_raw[code].dropna()
        if len(s_r) < 2:
            continue
        adj_df = etf_actions.build_etf_total_return_series(
            str(code),
            pd.DataFrame({"trading_date": s_r.index, "close": s_r.to_numpy(dtype=np.float64)}),
            actions=all_acts,
        )
        if not adj_df.empty:
            piv_adj[str(code)] = pd.Series(
                adj_df["adj_close"].to_numpy(dtype=np.float64),
                index=pd.to_datetime(adj_df["trading_date"]).dt.normalize(),
            )
    adj_frame = pd.DataFrame(piv_adj).reindex(piv_raw.index).ffill()
    adj_rets = adj_frame.pct_change().fillna(0.0)

    # 同步衔接最新中债收益率（std/macro_public/bond_zh_us_yield.parquet）与真实 USD/CNY 汇率（CNY=X），防止 y10_cn/y30_cn 冻结在封存日
    yield_map: dict[str, pd.Series] = {}
    yield_path = STD_ROOT / "macro_public" / "bond_zh_us_yield.parquet"
    if yield_path.is_file():
        try:
            by = pd.read_parquet(yield_path)
            if "日期" in by.columns and not by.empty:
                by["trading_date"] = pd.to_datetime(by["日期"], errors="coerce").dt.normalize()
                by = by.dropna(subset=["trading_date"]).drop_duplicates("trading_date", keep="last").set_index("trading_date").sort_index()
                for src_col, dst_col in (
                    ("中国国债收益率5年", "y5_cn"),
                    ("中国国债收益率10年", "y10_cn"),
                    ("中国国债收益率30年", "y30_cn"),
                ):
                    if src_col in by.columns:
                        s_y = pd.to_numeric(by[src_col], errors="coerce").dropna() / 100.0
                        if not s_y.empty:
                            yield_map[dst_col] = s_y
        except Exception:
            pass

    fx_series: pd.Series | None = None
    gm_path = STD_ROOT / "global_bars" / "global_macro_futures_fx_daily.parquet"
    if gm_path.is_file():
        try:
            gm = pd.read_parquet(gm_path, columns=["symbol", "trading_date", "close"])
            fx = gm[gm["symbol"] == "CNY=X"].copy()
            if not fx.empty:
                fx["trading_date"] = pd.to_datetime(fx["trading_date"], errors="coerce").dt.normalize()
                fx = fx.dropna(subset=["trading_date", "close"]).drop_duplicates("trading_date", keep="last").set_index("trading_date").sort_index()
                s_fx = pd.to_numeric(fx["close"], errors="coerce").dropna()
                s_fx = s_fx[(s_fx > 5.0) & (s_fx < 9.0)]
                if not s_fx.empty:
                    fx_series = s_fx
        except Exception:
            pass

    ext_rows = []
    prev_row = df.iloc[-1].copy()
    for dt in new_dates:
        cur_row = prev_row.copy()
        for col, code in _LIVE_TAIL_ETF_MAP.items():
            if col in cur_row.index and code in adj_rets.columns:
                r_val = float(adj_rets.loc[dt, code])
                if np.isfinite(r_val) and abs(r_val) < 0.25:
                    cur_row[col] = float(prev_row[col]) * (1.0 + r_val)
        for dst_col, s_y in yield_map.items():
            if dst_col in cur_row.index:
                sub_y = s_y.loc[s_y.index <= dt]
                if not sub_y.empty and np.isfinite(sub_y.iloc[-1]):
                    cur_row[dst_col] = float(sub_y.iloc[-1])
        if fx_series is not None and "usdcny" in cur_row.index:
            # 严格海外 T-1 时区对齐（只取严格早于 A 股交易日 dt 的已收盘汇率，零跨时区前视）
            sub_fx = fx_series.loc[fx_series.index < dt]
            if not sub_fx.empty and np.isfinite(sub_fx.iloc[-1]):
                cur_row["usdcny"] = float(sub_fx.iloc[-1])
        ext_rows.append((dt, cur_row))
        prev_row = cur_row
    tail_df = pd.DataFrame({dt: r for dt, r in ext_rows}).T
    tail_df.index = pd.DatetimeIndex(tail_df.index)
    tail_df.index.name = df.index.name
    combined = pd.concat([df, tail_df], axis=0)
    return combined, len(new_dates)


def _m13612w(prices_arr: np.ndarray, t: int) -> np.ndarray:
    if t < 245:
        return np.zeros(prices_arr.shape[1], dtype=np.float64)
    p0 = prices_arr[t]
    r1 = p0 / prices_arr[t - 21] - 1.0
    r3 = p0 / prices_arr[t - 63] - 1.0
    r6 = p0 / prices_arr[t - 126] - 1.0
    r12 = p0 / prices_arr[t - 243] - 1.0
    return (12.0 * r1 + 4.0 * r3 + 2.0 * r6 + 1.0 * r12) / 19.0


def _sma_ratio(prices_arr: np.ndarray, t: int, win: int = 243) -> np.ndarray:
    if t < win:
        return np.ones(prices_arr.shape[1], dtype=np.float64)
    return prices_arr[t] / prices_arr[t - win + 1 : t + 1].mean(axis=0) - 1.0


def _ledoit_wolf_cov(R: np.ndarray) -> np.ndarray:
    X = R - R.mean(axis=0, keepdims=True)
    T, N = X.shape
    S = (X.T @ X) / max(T - 1, 1)
    F = np.diag(np.diag(S))
    tr_s2 = float(np.sum(S ** 2))
    tr_s = float(np.trace(S))
    num = (1.0 - 2.0 / N) * tr_s2 + tr_s ** 2
    den = (T + 1.0 - 2.0 / N) * (tr_s2 - (tr_s ** 2) / N)
    lam = float(np.clip(num / max(den, 1e-12), 0.10, 0.65))
    return (1.0 - lam) * S + lam * F


def _load_extended_panel() -> dict[str, Any]:
    """加载并缓存 2005–2026 长周期扩展面板（严格 T-1 海外滞后对齐 + 自动衔接最新场内 ETF 日线尾段 + 预计算多尺度饱和趋势）。"""
    if not EXTENDED_PATH.is_file():
        raise FileNotFoundError(f"缺少长周期扩展面板：{EXTENDED_PATH}")
    bar_files = sorted((STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    latest_bar_mt = bar_files[-1].stat().st_mtime_ns if bar_files else 0
    yield_p = STD_ROOT / "macro_public" / "bond_zh_us_yield.parquet"
    gm_p = STD_ROOT / "global_bars" / "global_macro_futures_fx_daily.parquet"
    sig = (
        EXTENDED_PATH.stat().st_mtime_ns,
        latest_bar_mt,
        yield_p.stat().st_mtime_ns if yield_p.is_file() else 0,
        gm_p.stat().st_mtime_ns if gm_p.is_file() else 0,
    )
    if _PANEL_CACHE["sig"] == sig and _PANEL_CACHE["full"] is not None:
        return _PANEL_CACHE

    df = pd.read_parquet(EXTENDED_PATH)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    df = df.sort_values("trading_date").drop_duplicates("trading_date", keep="last").set_index("trading_date")

    # 2006-03 起跑前冷启动预热（仅用于起始日前历史窗口，零前视）
    for col, proxy in [("csi_div_lowvol_tri", "csi_div_tri"), ("commodity_cny_tr", "gold_cny_tr")]:
        if col in df.columns and df[col].isna().any():
            fc = df[col].first_valid_index()
            ratio = df.loc[fc, col] / df.loc[fc, proxy]
            df[col] = df[col].fillna(df[proxy] * ratio)
    for bcol, ann in [("bond5y_tr", 0.028), ("bond10y_tr", 0.033), ("bond30y_tr", 0.040), ("cash_1y_tr", 0.020)]:
        if bcol in df.columns and df[bcol].isna().any():
            fc = df[bcol].first_valid_index()
            fc_pos = df.index.get_loc(fc)
            v0 = df.loc[fc, bcol]
            d_back = np.arange(fc_pos, 0, -1)
            df.iloc[:fc_pos, df.columns.get_loc(bcol)] = v0 / ((1.0 + ann / TRADING_DAYS) ** d_back)

    # 严格海外 T-1 时区对齐（A 股 15:00 收盘只看前一交易日海外收盘，零时区偷看）
    for oc in OVERSEAS_SHIFT_COLS:
        if oc in df.columns:
            df[oc] = df[oc].shift(1).bfill()

    # 自动衔接 std/daily_bars 最新交易日（场内 ETF 交易日 T 本身即对齐 A 股时钟，直接续接零跳变）
    df, bridged_days = _append_live_etf_tail(df)

    P_full = df[ALL_COLS].to_numpy(dtype=np.float64)
    R_full = np.zeros_like(P_full)
    R_full[1:] = P_full[1:] / P_full[:-1] - 1.0
    R_full = np.nan_to_num(R_full, nan=0.0)

    # Man AHL / AQR 多尺度饱和响应趋势（纯因果递推 EWMA + 滚动标准差）
    logP = np.log(np.maximum(P_full, 1e-8))
    df_lp = pd.DataFrame(logP)
    vol63_all = pd.DataFrame(R_full).ewm(span=63, min_periods=20).std().to_numpy()
    F_trend = np.zeros_like(logP)
    for sf, ss in [(8, 24), (16, 48), (32, 96), (64, 192)]:
        diff = df_lp.ewm(span=sf).mean().to_numpy() - df_lp.ewm(span=ss).mean().to_numpy()
        xr = diff / np.maximum(vol63_all * math.sqrt(ss), 1e-4)
        xs = pd.DataFrame(xr).rolling(252, min_periods=60).std().to_numpy()
        x = np.clip(xr / np.maximum(xs, 0.2), -3.5, 3.5)
        F_trend += (x * np.exp(-(x ** 2) / 4.0)) / 0.89
    F_trend /= 4.0
    F_trend = np.nan_to_num(F_trend, nan=0.0)

    CAN_CN = df[["hs300_tri", "sp500_cny_tr", "hk_div_proxy_cny_tr", "bond10y_tr"]].to_numpy(dtype=np.float64)
    CAN_US = df[["spy_usd_tr", "efa_usd_tr", "eem_usd_tr", "agg_usd_tr"]].to_numpy(dtype=np.float64)

    _PANEL_CACHE.update({
        "sig": sig,
        "full": df,
        "P_full": P_full,
        "R_full": R_full,
        "ftrend": F_trend,
        "CAN_CN": CAN_CN,
        "CAN_US": CAN_US,
        "bridged_days": bridged_days,
    })
    return _PANEL_CACHE


def _compute_single_day_vm(
    cache: dict[str, Any],
    tf: int,
    cur_dt: pd.Timestamp,
    *,
    use_canary: bool,
    tilt_amp: float,
    include_gc_def: bool,
    vol_cap: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """严格仅用 `<= tf` 数据计算单日 P-VM30 / LVBAP-30 目标权重与完整防御分解。"""
    P_full = cache["P_full"]
    R_full = cache["R_full"]
    F_trend = cache["ftrend"]
    CAN_CN = cache["CAN_CN"]
    CAN_US = cache["CAN_US"]
    col_i = {c: i for i, c in enumerate(ALL_COLS)}

    CORE = ["csi_div_lowvol_tri", "sp500_cny_tr", "ndx100_cny_tr", "gold_cny_tr"]
    base_core = (0.46, 0.15, 0.15, 0.16)
    w = np.zeros(len(ALL_COLS), dtype=np.float64)

    cmult = 1.0
    bad_canary = 0.0
    if use_canary:
        bad_canary = 0.65 * float((_m13612w(CAN_US, tf) <= 0).mean()) + 0.35 * float((_m13612w(CAN_CN, tf) <= 0).mean())
        if bad_canary >= 0.50:
            cmult = float(np.clip(1.0 - 0.90 * (bad_canary - 0.50), 0.55, 1.0))

    core_diag: dict[str, dict[str, float]] = {}
    for k, cn in enumerate(CORE):
        j = col_i[cn]
        bw = base_core[k]
        ft = float(F_trend[tf, j])
        if cn == "gold_cny_tr":
            g_mult = float(np.clip(1.0 + max(0.35, tilt_amp) * ft, 0.65, 1.45)) if tilt_amp > 0 else 1.0
            w[j] = bw * g_mult
            core_diag[cn] = {"mult": round(g_mult, 3), "trend": round(ft, 3)}
            continue
        tilt = float(np.clip(1.0 + tilt_amp * ft, 1.0 - tilt_amp, 1.0 + tilt_amp)) if tilt_amp > 0 else 1.0
        rv42 = float(np.var(R_full[max(0, tf - 42) : tf, j]))
        vol60 = float(np.std(R_full[max(0, tf - 60) : tf, j], ddof=1) * math.sqrt(TRADING_DAYS))
        ws = max(42, tf - 729)
        var_samples = [np.var(R_full[u - 42 : u, j]) for u in range(ws, tf + 1, 21)]
        med_v = float(np.median(var_samples)) if var_samples else rv42
        m = float(np.clip(med_v / max(rv42, 1e-8), 0.30, 1.15))
        if vol60 > 0.24:
            m = min(m, 0.24 / vol60)
        ma200 = float(P_full[max(0, tf - 199) : tf + 1, j].mean())
        dd1y = float(P_full[tf, j] / np.max(P_full[max(0, tf - 243) : tf + 1, j]) - 1.0)
        braked = bool(P_full[tf, j] < ma200 and dd1y < -0.15)
        if braked:
            m = min(m, 0.25)
        w[j] = bw * tilt * m * cmult
        core_diag[cn] = {
            "vol60": round(vol60, 4),
            "vm_mult": round(m, 3),
            "tilt": round(tilt, 3),
            "braked_200d": 1.0 if braked else 0.0,
        }

    # 硬护栏：黄金 <= 25%，海外美股 QDII 目标 <= 28.5%
    w[col_i["gold_cny_tr"]] = min(w[col_i["gold_cny_tr"]], 0.25)
    q_sum = w[col_i["sp500_cny_tr"]] + w[col_i["ndx100_cny_tr"]]
    if q_sum > 0.285:
        w[col_i["sp500_cny_tr"]] *= 0.285 / q_sum
        w[col_i["ndx100_cny_tr"]] *= 0.285 / q_sum

    # 剩余权重按 1 年趋势滤波防御池分配（2015 前禁用 30Y 国债）
    def_w = max(0.0, 1.0 - float(w.sum()))
    def_picks: list[str] = []
    def_mix = np.zeros(len(ALL_COLS), dtype=np.float64)
    if def_w > 1e-8:
        cands = ["cash_1y_tr", "bond5y_tr", "bond10y_tr"] + (["bond30y_tr"] if cur_dt >= pd.Timestamp("2015-01-01") else [])
        if include_gc_def:
            cands += ["gold_cny_tr", "commodity_cny_tr"]
        di = [col_i[c] for c in cands]
        sc = _sma_ratio(P_full[:, di], tf, 243)
        for idx_k in np.argsort(-sc)[:2]:
            if sc[idx_k] >= sc[0]:
                cn = cands[idx_k]
                def_picks.append(cn)
                if cn == "bond30y_tr":
                    w[col_i["bond30y_tr"]] += def_w * 0.35
                    w[col_i["bond10y_tr"]] += def_w * 0.15
                    def_mix[col_i["bond30y_tr"]] += 0.35
                    def_mix[col_i["bond10y_tr"]] += 0.15
                elif cn == "gold_cny_tr":
                    room = max(0.0, 0.25 - w[col_i["gold_cny_tr"]])
                    add_g = min(def_w * 0.30, room)
                    w[col_i["gold_cny_tr"]] += add_g
                    w[col_i["cash_1y_tr"]] += (def_w * 0.50 - add_g)
                    def_mix[col_i["gold_cny_tr"]] += add_g / max(def_w, 1e-8)
                    def_mix[col_i["cash_1y_tr"]] += (def_w * 0.50 - add_g) / max(def_w, 1e-8)
                elif cn == "commodity_cny_tr":
                    w[col_i["commodity_cny_tr"]] += def_w * 0.25
                    w[col_i["cash_1y_tr"]] += def_w * 0.25
                    def_mix[col_i["commodity_cny_tr"]] += 0.25
                    def_mix[col_i["cash_1y_tr"]] += 0.25
                else:
                    w[di[idx_k]] += def_w * 0.50
                    def_mix[di[idx_k]] += 0.50
            else:
                def_picks.append("cash_1y_tr")
                w[col_i["cash_1y_tr"]] += def_w * 0.50
                def_mix[col_i["cash_1y_tr"]] += 0.50
    else:
        def_mix[col_i["bond10y_tr"]] = 0.50
        def_mix[col_i["bond5y_tr"]] = 0.50

    if def_mix.sum() > 0:
        def_mix /= def_mix.sum()
    else:
        def_mix[col_i["bond10y_tr"]] = 0.50
        def_mix[col_i["bond5y_tr"]] = 0.50

    # 组合级 Ledoit-Wolf 收缩协方差波动率封顶
    r_idx = [col_i[c] for c in ["csi_div_lowvol_tri", "sp500_cny_tr", "ndx100_cny_tr", "gold_cny_tr", "commodity_cny_tr", "bond30y_tr", "bond10y_tr"]]
    cov_a = _ledoit_wolf_cov(R_full[max(0, tf - 63) : tf, r_idx]) * TRADING_DAYS
    pv = math.sqrt(max(float(w[r_idx] @ cov_a @ w[r_idx]), 1e-8))
    vol_capped = False
    if pv > vol_cap:
        vol_capped = True
        sc_v = vol_cap / pv
        ex = float(w[r_idx].sum()) * (1.0 - sc_v)
        w[r_idx] *= sc_v
        w[col_i["cash_1y_tr"]] += ex

    w = np.clip(w, 0.0, 1.0)
    w /= max(float(w.sum()), 1e-12)
    diag = {
        "as_of": cur_dt.strftime("%Y-%m-%d"),
        "canary_bad": round(bad_canary, 3),
        "canary_mult": round(cmult, 3),
        "ex_ante_vol": round(pv, 4),
        "vol_cap": vol_cap,
        "vol_capped": vol_capped,
        "def_picks": def_picks,
        "def_mix": {ALL_COLS[i]: float(def_mix[i]) for i in range(len(ALL_COLS)) if def_mix[i] > 1e-6},
        "qdii_total": round(float(w[col_i["sp500_cny_tr"]] + w[col_i["ndx100_cny_tr"]]), 4),
        "gold_total": round(float(w[col_i["gold_cny_tr"]]), 4),
        "core_diag": core_diag,
    }
    return w, diag


def load_cb_thermostat_series() -> pd.DataFrame | None:
    """计算严格因果的全市场可转债中位双低与扩张历史分位（零未来函数），带 mtime 缓存。"""
    files = sorted(CB_DIR.glob("year=*/part-000.parquet")) if CB_DIR.exists() else []
    if not files:
        return None
    sig = tuple((str(p), p.stat().st_mtime_ns) for p in files)
    if _CB_TEMP_CACHE["sig"] == sig and _CB_TEMP_CACHE["df"] is not None:
        return _CB_TEMP_CACHE["df"]

    import duckdb

    with duckdb.connect(config={"threads": 4}) as con:
        df = con.execute(
            """SELECT trading_date,
                      median(close + conv_premium_pct) AS med_dl,
                      count(*) AS n_bonds
               FROM read_parquet(?)
               WHERE close IS NOT NULL AND close > 0
                 AND conv_premium_pct IS NOT NULL AND conv_premium_pct > -50 AND conv_premium_pct < 500
               GROUP BY trading_date
               ORDER BY trading_date""",
            [[str(p) for p in files]],
        ).df()
    if df.empty:
        return None
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    df = df.set_index("trading_date").sort_index()
    vals = df["med_dl"].to_numpy(dtype=np.float64)
    pct = np.full(len(vals), 0.5, dtype=np.float64)
    for i in range(len(vals)):
        if i >= 60:
            pct[i] = float(np.mean(vals[: i + 1] <= vals[i]))
    df["dl_pct"] = pct
    _CB_TEMP_CACHE["sig"] = sig
    _CB_TEMP_CACHE["df"] = df
    return df


def live_cb_thermostat_state(as_of_day: date | None = None) -> dict[str, Any]:
    """返回截至 `as_of_day` 的纯因果可转债温度计状态（<=75% 满仓 1.0 / 75–85% 半仓 0.5 / >85% 休眠 0.0）。"""
    df = load_cb_thermostat_series()
    if df is not None and not df.empty:
        sub = df.loc[df.index <= pd.Timestamp(as_of_day)] if as_of_day is not None else df
        if not sub.empty:
            last_dt = sub.index[-1]
            med_dl = float(sub["med_dl"].iloc[-1])
            dl_pct = float(sub["dl_pct"].iloc[-1])
            n_bonds = int(sub["n_bonds"].iloc[-1])
            if dl_pct <= 0.75:
                alloc_frac, status = 1.0, "低估唤醒（满额 20% 纯PIT转债）"
            elif dl_pct <= 0.85:
                alloc_frac, status = 0.5, "温和过渡（半额 10% 转债 + 10% 国债）"
            else:
                alloc_frac, status = 0.0, "高估休眠（0% 转债，20% 全部自动归位原生国债）"
            return {
                "as_of": last_dt.strftime("%Y-%m-%d"),
                "median_double_low": round(med_dl, 2),
                "expanding_pctile": round(dl_pct, 4),
                "n_bonds": n_bonds,
                "alloc_frac": alloc_frac,
                "status": status,
                "source": "std_cb_causal_expanding",
            }
    if B1_JSON_PATH.is_file():
        obj = json.loads(B1_JSON_PATH.read_text(encoding="utf-8"))
        mt = (obj.get("live_scan") or {}).get("market_temperature") or {}
        b1_as_of = str(mt.get("as_of_day") or "")
        raw_pct = mt.get("double_low_hist_pctile")
        not_future = (as_of_day is None) or (bool(b1_as_of) and b1_as_of <= as_of_day.isoformat())
        if raw_pct is not None and not_future:
            pct = float(raw_pct)
            alloc_frac = 1.0 if pct <= 0.75 else (0.5 if pct <= 0.85 else 0.0)
            return {
                "as_of": b1_as_of,
                "median_double_low": mt.get("median_double_low"),
                "expanding_pctile": pct,
                "n_bonds": None,
                "alloc_frac": alloc_frac,
                "status": "高估休眠（0% 转债，20% 全部自动归位原生国债）" if alloc_frac == 0 else "温度计唤醒",
                "source": "b1_json_fallback",
            }
    return {
        "as_of": "",
        "median_double_low": None,
        "expanding_pctile": None,
        "n_bonds": None,
        "alloc_frac": 0.0,
        "status": "数据缺失保守休眠（0% 转债，归位原生国债）",
        "source": "fallback",
    }


def compute_live_vm_weights(scheme_id: str, as_of_day: date | None = None) -> dict[str, Any]:
    """计算 P-VM30 / LVBAP-30 / 低利率纯PIT转债温度计截至 `as_of_day` 的实时目标 ETF 权重与诊断信息。"""
    cache = _load_extended_panel()
    full = cache["full"]
    if as_of_day is not None:
        cutoff = pd.Timestamp(as_of_day)
        pos = int(full.index.searchsorted(cutoff, side="right")) - 1
    else:
        pos = len(full) - 1
    tf = max(250, min(pos, len(full) - 1))
    cur_dt = full.index[tf]

    if scheme_id == "lvbap30_adaptive":
        w_vec, diag = _compute_single_day_vm(cache, tf, cur_dt, use_canary=True, tilt_amp=0.45, include_gc_def=True, vol_cap=0.140)
        cb_state = None
        cb_weight = 0.0
    elif scheme_id == "lowrate_cb_reserve":
        w_base, diag = _compute_single_day_vm(cache, tf, cur_dt, use_canary=False, tilt_amp=0.0, include_gc_def=False, vol_cap=0.130)
        cb_state = live_cb_thermostat_state(as_of_day=as_of_day)
        alloc_frac = float(cb_state["alloc_frac"])
        cb_weight = 0.20 * alloc_frac
        bond_add = 0.20 * (1.0 - alloc_frac)
        w_vec = 0.80 * w_base
        col_i = {c: i for i, c in enumerate(ALL_COLS)}
        for cn, frac in diag["def_mix"].items():
            w_vec[col_i[cn]] += bond_add * frac
    else:
        # p_vm30_allweather
        w_vec, diag = _compute_single_day_vm(cache, tf, cur_dt, use_canary=False, tilt_amp=0.0, include_gc_def=False, vol_cap=0.130)
        cb_state = None
        cb_weight = 0.0

    # 过滤微尘仓位 (< 0.2%) 并重归一化（含 CB 权重）
    etf_weights: dict[str, float] = {}
    etf_notes: dict[str, str] = {}
    for i, cn in enumerate(ALL_COLS):
        wt = float(w_vec[i])
        if wt < 0.002:
            continue
        code, base_note = COL_TO_ETF[cn]
        etf_weights[code] = etf_weights.get(code, 0.0) + wt
        etf_notes[code] = base_note
    if cb_weight >= 0.002:
        etf_weights["511380"] = cb_weight
        etf_notes["511380"] = (
            f"纯PIT转债温度计唤醒（当前双低 {cb_state['median_double_low']} / 历史扩张分位 "
            f"{cb_state['expanding_pctile']*100:.1f}%；实盘按丹青 F1–F3 排雷篮子或 511380 执行）"
        )

    tot = sum(etf_weights.values()) or 1.0
    etf_weights = {c: round(v / tot, 6) for c, v in etf_weights.items()}
    # 对齐精确和为 1.0
    if etf_weights:
        top_c = max(etf_weights.items(), key=lambda kv: kv[1])[0]
        etf_weights[top_c] = round(etf_weights[top_c] + (1.0 - sum(etf_weights.values())), 6)

    if scheme_id == "lowrate_cb_reserve" and cb_state is not None:
        cb_tip = (
            f"转债温度计：双低 {cb_state['median_double_low']}（历史 {cb_state['expanding_pctile']*100:.1f}% 分位）→ {cb_state['status']}"
            if cb_state.get("expanding_pctile") is not None
            else cb_state["status"]
        )
        for bc in ("511090", "511260", "511010", "511360"):
            if bc in etf_notes and cb_weight < 0.002:
                etf_notes[bc] = f"{etf_notes[bc]}；含 20% 休眠转债舱位自动归位（{cb_tip}）"

    return {
        "scheme_id": scheme_id,
        "as_of": diag["as_of"],
        "bridged_days": int(cache.get("bridged_days") or 0),
        "etf_weights": etf_weights,
        "etf_notes": etf_notes,
        "diag": diag,
        "cb_state": cb_state,
    }


def _sim_weights_deadband(
    prices: pd.DataFrame,
    target_w_by_day: pd.DataFrame,
    cost_oneway: float = 0.0015,
    deadband: float = 0.04,
) -> pd.Series:
    """严格因果模拟：T 日收盘定权 → T+1 承担收益，含 Carver 交易死区缓冲与双边摩擦。"""
    cols = list(target_w_by_day.columns)
    P = prices[cols].to_numpy(dtype=np.float64)
    R = np.zeros_like(P)
    R[1:] = P[1:] / P[:-1] - 1.0
    R = np.nan_to_num(R, nan=0.0)
    W_tgt = target_w_by_day[cols].to_numpy(dtype=np.float64)
    n = len(prices)
    nav = np.ones(n, dtype=np.float64)
    w_cur = W_tgt[0].copy()

    for t in range(1, n):
        nav[t] = nav[t - 1] * (1.0 + float(np.dot(w_cur, R[t])))
        w_drift = w_cur * (1.0 + R[t])
        s = w_drift.sum()
        if s > 0:
            w_drift /= s
        tgt = W_tgt[t]
        if np.isfinite(tgt).all() and tgt.sum() > 0.5:
            diff = tgt - w_drift
            if deadband > 0:
                new_w = w_drift.copy()
                if np.any(np.abs(diff) > deadband):
                    for j in range(len(cols)):
                        if diff[j] > deadband:
                            new_w[j] = tgt[j] - deadband * 0.5
                        elif diff[j] < -deadband:
                            new_w[j] = tgt[j] + deadband * 0.5
                    new_w = np.clip(new_w, 0.0, 1.0)
                    if new_w.sum() > 0:
                        new_w /= new_w.sum()
                    turn = float(np.abs(new_w - w_drift).sum()) * 0.5
                    nav[t] *= (1.0 - turn * 2.0 * cost_oneway)
                    w_cur = new_w
                else:
                    w_cur = w_drift
            else:
                turn = float(np.abs(tgt - w_drift).sum()) * 0.5
                if turn > 1e-6:
                    nav[t] *= (1.0 - turn * 2.0 * cost_oneway)
                w_cur = tgt.copy()
        else:
            w_cur = w_drift
    return pd.Series(nav, index=prices.index)


def build_20y_adaptive_curves(full_dates: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """为 `long_horizon.py` 生成三套经双长老审定的 20.8 年完整逐日净值曲线（严格零未来函数）。"""
    cache = _load_extended_panel()
    full = cache["full"]
    df = full.loc[full.index >= LONG_START].copy()
    dates = df.index
    n = len(dates)
    offset = int(full.index.searchsorted(dates[0]))
    months = dates.month
    rebal = np.zeros(n, dtype=bool)
    rebal[0] = True
    for i in range(n - 1):
        if months[i] != months[i + 1]:
            rebal[i] = True

    W_pvm30 = pd.DataFrame(np.nan, index=dates, columns=ALL_COLS)
    W_lvbap = pd.DataFrame(np.nan, index=dates, columns=ALL_COLS)
    W_nat_def = pd.DataFrame(np.nan, index=dates, columns=ALL_COLS)

    for t in range(n):
        if not rebal[t]:
            continue
        tf = offset + t
        cur_dt = dates[t]
        w_p, diag_p = _compute_single_day_vm(cache, tf, cur_dt, use_canary=False, tilt_amp=0.0, include_gc_def=False, vol_cap=0.130)
        w_l, _ = _compute_single_day_vm(cache, tf, cur_dt, use_canary=True, tilt_amp=0.45, include_gc_def=True, vol_cap=0.140)
        W_pvm30.iloc[t] = w_p
        W_lvbap.iloc[t] = w_l
        dm = np.zeros(len(ALL_COLS), dtype=np.float64)
        for j, cn in enumerate(ALL_COLS):
            dm[j] = diag_p["def_mix"].get(cn, 0.0)
        W_nat_def.iloc[t] = dm / max(dm.sum(), 1e-12)

    W_pvm30 = W_pvm30.ffill()
    W_lvbap = W_lvbap.ffill()
    W_nat_def = W_nat_def.ffill()

    nav_pvm30 = _sim_weights_deadband(df, W_pvm30, cost_oneway=0.0015, deadband=0.04)
    nav_lvbap = _sim_weights_deadband(df, W_lvbap, cost_oneway=0.0015, deadband=0.04)
    nav_nat_def = _sim_weights_deadband(df, W_nat_def, cost_oneway=0.0008, deadband=0.04)

    # 低利率全天候 + 纯 PIT 转债温度计（80% P-VM30 + 20% 纯 PIT 转债温度计 C2 Pct 75/85）
    # 2018-01 前无大规模转债市场 → 20% 严守原生防守国债；2018-01 起优先接入已审定的纯 PIT F1-F3 转债温度计日收益曲线
    r_pvm = nav_pvm30.pct_change().fillna(0.0)
    r_def = nav_nat_def.pct_change().fillna(0.0)
    r_cb_reserve = r_def.copy()

    # 若本地存在纯 PIT 转债曲线缓存（由第 7 轮实证脚本生成），直接复用；否则按 511380/温度计降级衔接
    pit_cb_cache = DATA_ROOT / "回测" / "pure_pit_cb_c2_nav.parquet"
    if pit_cb_cache.is_file():
        cb_df = pd.read_parquet(pit_cb_cache)
        cb_s = pd.Series(cb_df["nav"].to_numpy(dtype=np.float64), index=pd.to_datetime(cb_df["trading_date"]).dt.normalize())
        cb_s = cb_s[~cb_s.index.duplicated(keep="last")].sort_index()
        cb_r = cb_s.pct_change().reindex(dates)
        mask = cb_r.notna() & (dates >= pd.Timestamp("2018-01-01"))
        r_cb_reserve.loc[mask] = cb_r.loc[mask]

    # 80/20 月度再平衡组合
    r_comb = 0.80 * r_pvm + 0.20 * r_cb_reserve
    nav_lowrate_cb = (1.0 + r_comb).cumprod()
    nav_lowrate_cb = nav_lowrate_cb / float(nav_lowrate_cb.iloc[0])

    return {
        "p_vm30_allweather": nav_pvm30.reindex(full_dates).ffill().bfill(),
        "lvbap30_adaptive": nav_lvbap.reindex(full_dates).ffill().bfill(),
        "lowrate_cb_reserve": nav_lowrate_cb.reindex(full_dates).ffill().bfill(),
    }
