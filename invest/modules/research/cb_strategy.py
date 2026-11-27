"""B1｜单券可转债「双低轮动 + 下修博弈」研究引擎与实时扫描模块（任务卡 CB-1 / CB-2）。

核心能力：
1. 基于 `std/convertible_bonds/` 全市场无幸存者偏差数据（含 2018–2026 已退市/强赎/到期可转债，
   共 985 只沪深公募可转债：在市 310 + 已退市 675），配对本地 `std/daily_bars`、`std/name_history`
   与 `std/financials` 构建严格 PIT 零前视日频研究面板；
2. 零前视正股信用排雷盾（ST/*ST 风险警示 + 正股 2 元面值退市红线 + PIT 财报资不抵债/连续亏损/高杠杆短债危机），
   绝不使用事后降级的静态评级充当历史回测过滤条件（静态评级仅作前视偏差警示对照）；
3. B1-1 信用排雷 + 双低轮动（`double_low = close + convert_premium_pct`）：双周/月度/周度 × Top10/Top20，
   含强赎公告次日开盘强制退出、千一往返（1x）与千二往返（2x）费率压力测试、2024 信用危机压力体检；
4. B1-2 高溢价低价债 + 临近回售期下修博弈：先检验 593 次真实主动下修事件的发生率与前后超额，
   再独立回测三套 PIT 下修潜伏策略的样本内外（2018–2021 / 2022–2026）表现；
5. B1-3 并入核卫大组合：复用 `multi_year_curves.json`（`core_band_rebal` 45/20/15/20，±5% 偏离带），
   实测 10%–20% 替换国债/权益/股债双替后的 2018–2026 组合年化、夏普与最大回撤改善；
6. `scan_live_cb_double_low(as_of_day=None)`：供工作台直接调用的当日双低前 30 表、强赎红灯预警与下修观察池。
"""
from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from invest.modules.backtest import multi_year as my
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = my.RF_ANNUAL  # 0.02

CB_STD_DIR = STD_ROOT / "convertible_bonds"
MODEL_JSON_PATH = DATA_ROOT / "模型" / "phase2_b1_cb_strategy.json"

BT_START = "2018-01-02"
IS_END = "2021-12-31"
OOS_START = "2022-01-04"
P1_OOS_START = "2021-01-04"  # 与 Phase 1 multi_year_curves 样本外起止对齐对照

# 费率口径：转债免印花税，千一往返（单边 5 bps = 0.0005），2x 压测为千二往返（单边 10 bps = 0.0010）
ONEWAY_COST_1X = 0.0005
ONEWAY_COST_2X = 0.0010

# 跨资产核卫再平衡单边费率（与 multi_year._simulate_core_band_rebal 对齐）
CORE_REBAL_COST_1X = 0.0005
CORE_REBAL_COST_2X = 0.0010

_JSON_CACHE: dict[str, object] = {"mtime": None, "payload": None}


def _r(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _as_date_str(d: date | datetime | str | None) -> str | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    return pd.Timestamp(d).date().isoformat()


def _load_pit_stock_credit_flags(stock_codes: list[str], trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """严格按 `available_at <= T` 从本地 `std/financials` 构建正股 PIT 财务信用排雷标记。

    命中以下任一条（非金融股）则标记 `fin_credit_risk = True`：
    1. 资不抵债：最近 PIT 归母净资产 `equity_parent <= 0`；
    2. 连续两年亏损或严重失血：最新年报/TTM 归母净利 `< 0` 且经营现金流 `< 0` 且资产负债率 `> 0.65`；
    3. 短债流动性危机：资产负债率 `> 0.78` 且货币资金/短期有息负债 `< 0.50`（或高负债 `> 0.75` 且 `ocf < 0`）。
    """
    fin_files = sorted(str(p) for p in (STD_ROOT / "financials").glob("year=*/*.parquet") if p.parent.name[5:] >= "2015")
    if not fin_files or not stock_codes:
        return pd.DataFrame(columns=["stock_code", "trading_date", "fin_credit_risk", "fin_risk_reason"])

    # 识别金融行业正股（银行/券商/保险高杠杆属行业常态，不套用工业负债率红线）
    fin_industry_codes: set[str] = set()
    if my.INDUSTRY_MAP_PATH.exists():
        ind_df = pd.read_csv(my.INDUSTRY_MAP_PATH, dtype=str)
        code_col = "code" if "code" in ind_df.columns else ind_df.columns[0]
        ind_col = next((c for c in ind_df.columns if "industry" in c.lower() or "行业" in c or "sw" in c.lower()), None)
        if ind_col:
            mask_fin = ind_df[ind_col].fillna("").isin(my.FINANCIAL_INDUSTRIES)
            fin_industry_codes = set(ind_df.loc[mask_fin, code_col].astype(str).str.zfill(6))

    with closing(duckdb.connect(config={"threads": 6})) as db:
        sec_df = db.execute(
            """SELECT DISTINCT code AS stock_code, security_id
               FROM read_parquet('N:/投资系统/数据/std/securities/securities.parquet')
               WHERE instrument_type = 'STOCK'"""
        ).df()
        sec_sub = sec_df[sec_df["stock_code"].isin(stock_codes)].drop_duplicates(subset=["stock_code"], keep="last")
        db.register("cb_sec", sec_sub)
        raw_fin = db.execute(
            """SELECT s.stock_code,
                      f.report_date::DATE AS report_period,
                      f.available_at,
                      f.version_seen_at,
                      f.pit_evidence,
                      f.std_item AS item_code,
                      f.value::DOUBLE AS value
               FROM read_parquet(?, union_by_name=true) f
               JOIN cb_sec s ON f.security_id = s.security_id
               WHERE f.scope = '合并'
                 AND f.value IS NOT NULL
                 AND f.available_at IS NOT NULL
                 AND f.std_item IN (
                   'equity_parent', 'total_assets', 'total_liabilities',
                   'net_income_parent', 'operating_cash_flow',
                   'monetary_funds', 'short_term_borrowings',
                   'current_portion_noncurrent_liabilities'
                 )
               QUALIFY row_number() OVER (
                   PARTITION BY s.stock_code, f.report_date, f.std_item, f.available_at
                   ORDER BY CASE COALESCE(f.accounting_standard, 'CAS')
                                WHEN 'CAS' THEN 0 WHEN 'CAS_SOURCE_DIFF' THEN 1
                                WHEN 'CAS_RESTATED' THEN 2 WHEN 'UNKNOWN' THEN 3
                                WHEN 'IFRS' THEN 4 ELSE 3 END ASC,
                            CASE WHEN f.source = 'sina' THEN 0 ELSE 1 END ASC,
                            f.version_seen_at DESC
               ) = 1""",
            [fin_files],
        ).df()

    if len(raw_fin) == 0:
        return pd.DataFrame(columns=["stock_code", "avail_date", "fin_credit_risk", "fin_risk_reason", "debt_ratio", "cash_to_sd"])

    avail_ts = pd.to_datetime(raw_fin["available_at"], utc=True).dt.tz_convert(BJ)
    seen_ts = pd.to_datetime(raw_fin["version_seen_at"], utc=True, errors="coerce").dt.tz_convert(BJ)
    keep_pit = raw_fin["pit_evidence"].eq("CURRENT_TABLE") | seen_ts.isna() | (seen_ts <= avail_ts + pd.Timedelta(hours=15))
    raw_fin = raw_fin.loc[keep_pit].copy()
    raw_fin["report_period"] = pd.to_datetime(raw_fin["report_period"]).dt.normalize()
    raw_fin["avail_date"] = avail_ts.loc[keep_pit].dt.tz_localize(None).dt.normalize()
    # Pivot per (stock_code, report_period, avail_date) taking latest disclosure for each period
    raw_fin = raw_fin.sort_values("avail_date").drop_duplicates(
        subset=["stock_code", "report_period", "item_code"], keep="last"
    )
    piv = raw_fin.pivot_table(
        index=["stock_code", "report_period"],
        columns="item_code",
        values="value",
        aggfunc="last",
    )
    avail_max = raw_fin.groupby(["stock_code", "report_period"])["avail_date"].max()
    piv["avail_date"] = avail_max
    piv = piv.reset_index().sort_values(["stock_code", "avail_date", "report_period"])

    for col in (
        "equity_parent", "total_assets", "total_liabilities",
        "net_income_parent", "operating_cash_flow",
        "monetary_funds", "short_term_borrowings",
        "current_portion_noncurrent_liabilities",
    ):
        if col not in piv.columns:
            piv[col] = np.nan

    piv["is_fin"] = piv["stock_code"].isin(fin_industry_codes)
    piv["debt_ratio"] = np.where(piv["total_assets"] > 0, piv["total_liabilities"] / piv["total_assets"], np.nan)
    short_debt = piv["short_term_borrowings"].fillna(0.0) + piv["current_portion_noncurrent_liabilities"].fillna(0.0)
    piv["cash_to_sd"] = np.where(short_debt > 0, piv["monetary_funds"] / short_debt, np.nan)

    # Track consecutive negative net_income across annual reports (Dec 31) strictly backwards
    piv["is_annual"] = piv["report_period"].dt.month == 12
    # Evaluate credit flags per disclosure row
    r_insolvent = (~piv["is_fin"]) & piv["equity_parent"].notna() & (piv["equity_parent"] <= 0)
    r_loss_bleed = (
        (~piv["is_fin"])
        & (piv["net_income_parent"] < 0)
        & (piv["operating_cash_flow"] < 0)
        & (piv["debt_ratio"] > 0.65)
    )
    r_short_debt = (
        (~piv["is_fin"])
        & (piv["debt_ratio"] > 0.78)
        & (piv["cash_to_sd"].notna())
        & (piv["cash_to_sd"] < 0.50)
    )
    r_high_lev_neg_ocf = (
        (~piv["is_fin"])
        & (piv["debt_ratio"] > 0.75)
        & (piv["operating_cash_flow"] < 0)
    )

    piv["fin_credit_risk"] = (r_insolvent | r_loss_bleed | r_short_debt | r_high_lev_neg_ocf).astype(bool)
    reasons = np.where(
        r_insolvent, "资不抵债",
        np.where(
            r_short_debt, "高杠杆短债危机",
            np.where(r_loss_bleed, "亏损且现金流失血", np.where(r_high_lev_neg_ocf, "高负债经营失血", "")),
        ),
    )
    piv["fin_risk_reason"] = reasons

    # Deduplicate same avail_date per stock (keep latest report_period)
    piv = piv.sort_values(["stock_code", "avail_date", "report_period"]).drop_duplicates(
        subset=["stock_code", "avail_date"], keep="last"
    )
    return piv[["stock_code", "avail_date", "fin_credit_risk", "fin_risk_reason", "debt_ratio", "cash_to_sd"]].copy()


def load_cb_research_panel(start_date: str = BT_START) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """加载沪深交易所公募可转债完整日频研究面板 + 基础档案 + 中证转债指数（严格 PIT）。"""
    basic = pd.read_parquet(CB_STD_DIR / "cb_basic.parquet")
    idx_df = pd.read_parquet(CB_STD_DIR / "cb_index_daily.parquet")
    idx_df["trading_date"] = pd.to_datetime(idx_df["trading_date"]).dt.normalize()

    bar_files = sorted(str(p) for p in (CB_STD_DIR / "cb_daily_bars").glob("year=*/*.parquet"))
    with closing(duckdb.connect(config={"threads": 6})) as db:
        panel = db.execute(
            """SELECT *
               FROM read_parquet(?, union_by_name=true)
               WHERE NOT starts_with(bond_code, '404')
                 AND trading_date >= CAST(? AS DATE)
               ORDER BY trading_date, bond_code""",
            [bar_files, start_date],
        ).df()

    panel["trading_date"] = pd.to_datetime(panel["trading_date"]).dt.normalize()
    for c in ("redeem_notice_date", "redeem_exec_date", "delist_date"):
        if c in panel.columns:
            panel[c] = pd.to_datetime(panel[c], errors="coerce").dt.normalize()

    # Attach PIT financial credit risk via merge_asof on avail_date <= trading_date
    stock_codes = sorted(panel["stock_code"].dropna().astype(str).unique().tolist())
    trading_days = pd.DatetimeIndex(sorted(panel["trading_date"].unique()))
    fin_flags = _load_pit_stock_credit_flags(stock_codes, trading_days)

    if len(fin_flags) > 0:
        p_sorted = panel.sort_values(["trading_date", "stock_code"]).reset_index(drop=True)
        f_sorted = fin_flags.sort_values(["avail_date", "stock_code"]).reset_index(drop=True)
        panel = pd.merge_asof(
            p_sorted,
            f_sorted,
            left_on="trading_date",
            right_on="avail_date",
            by="stock_code",
            direction="backward",
            allow_exact_matches=True,
        )
        panel["fin_credit_risk"] = panel["fin_credit_risk"].fillna(False).astype(bool)
        panel["fin_risk_reason"] = panel["fin_risk_reason"].fillna("")
    else:
        panel["fin_credit_risk"] = False
        panel["fin_risk_reason"] = ""
        panel["debt_ratio"] = np.nan
        panel["cash_to_sd"] = np.nan

    # Mark last observed trading day of each delisted bond so execution engine handles forced exit cleanly
    last_dt_map = panel.groupby("bond_code")["trading_date"].max().to_dict()
    panel["bond_last_obs_date"] = panel["bond_code"].map(last_dt_map)
    panel["is_last_trade_day"] = (
        panel["delist_date"].notna() & (panel["trading_date"] == panel["bond_last_obs_date"])
    )

    # Pure PIT credit shield composite:
    #   1) stock_is_st == True (PIT name_history)
    #   2) stock_close < 2.0 (PIT 1-yuan delisting redline 2x buffer)
    #   3) fin_credit_risk == True (PIT financials)
    panel["stock_low_price_risk"] = panel["stock_close"].notna() & (panel["stock_close"] < 2.0)
    panel["pit_credit_veto_basic"] = panel["stock_is_st"] | panel["stock_low_price_risk"]
    panel["pit_credit_veto_full"] = panel["pit_credit_veto_basic"] | panel["fin_credit_risk"]
    # Static post-event rating (for lookahead bias warning comparison ONLY, never used as main strategy)
    panel["static_rating_ge_aa_minus"] = panel["rating_score"].fillna(0) >= 7

    # Put ratio & redeem warning (strictly PIT)
    panel["stock_to_put_ratio"] = np.where(
        (panel["stock_close"] > 0) & (panel["put_trig_price"] > 0),
        panel["stock_close"] / panel["put_trig_price"],
        np.nan,
    )
    panel["stock_to_conv_ratio"] = np.where(
        (panel["stock_close"] > 0) & (panel["convert_price"] > 0),
        panel["stock_close"] / panel["convert_price"],
        np.nan,
    )
    panel["near_redeem_risk"] = (
        panel["is_redeem_announced"]
        | (panel["in_convert_period"] & (panel["redeem_days_30d"] >= 10) & (panel["close"] >= 130.0))
    )

    panel = panel.sort_values(["trading_date", "bond_code"]).reset_index(drop=True)
    return panel, basic, idx_df


def _build_price_matrices(panel: pd.DataFrame) -> tuple[list[pd.Timestamp], dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构建全市场 (T, N) 稠密行情与强制退出信号矩阵，支持高速无前视向量化撮合。"""
    days = sorted(panel["trading_date"].unique().tolist())
    codes = sorted(panel["bond_code"].unique().tolist())
    day_idx = {d: i for i, d in enumerate(days)}
    code_idx = {c: j for j, c in enumerate(codes)}

    n_t, n_c = len(days), len(codes)
    op_mat = np.full((n_t, n_c), np.nan, dtype=np.float64)
    cl_mat = np.full((n_t, n_c), np.nan, dtype=np.float64)
    redeem_ann_mat = np.zeros((n_t, n_c), dtype=bool)
    last_day_mat = np.zeros((n_t, n_c), dtype=bool)
    redeem_px_mat = np.full((n_t, n_c), np.nan, dtype=np.float64)

    ti = panel["trading_date"].map(day_idx).to_numpy(dtype=np.int32)
    ci = panel["bond_code"].map(code_idx).to_numpy(dtype=np.int32)
    op_mat[ti, ci] = panel["open"].to_numpy(dtype=np.float64)
    cl_mat[ti, ci] = panel["close"].to_numpy(dtype=np.float64)
    redeem_ann_mat[ti, ci] = panel["is_redeem_announced"].to_numpy(dtype=bool)
    last_day_mat[ti, ci] = panel["is_last_trade_day"].to_numpy(dtype=bool)
    redeem_px_mat[ti, ci] = panel["redeem_price"].to_numpy(dtype=np.float64)

    return days, code_idx, op_mat, cl_mat, redeem_ann_mat, last_day_mat, redeem_px_mat


def _simulate_cb_portfolio(
    days: list[pd.Timestamp],
    code_idx: dict[str, int],
    op_mat: np.ndarray,
    cl_mat: np.ndarray,
    redeem_ann_mat: np.ndarray,
    last_day_mat: np.ndarray,
    redeem_px_mat: np.ndarray,
    target_by_signal_day: dict[int, list[tuple[str, float]]],
    oneway_cost: float = ONEWAY_COST_1X,
    exec_mode: str = "next_open",
    cash_rf_annual: float = 0.0,
) -> dict:
    """严格 PIT 单券可转债撮合回测引擎：

    - 信号产生于 T 日收盘后，执行于 T+1 日开盘价（`exec_mode="next_open"`）或 T+1 日收盘价（`exec_mode="next_close"`）；
    - 持仓期间每日收盘检查强赎强制退出：若某持仓当日首次触发 `is_redeem_announced` 或为退市前倒数第 2 日/最后交易日，
      立即排队在次日开盘价强制卖出退出（扣费），若次日已摘牌停牌无法成交，则按最后交易日收盘价（或强赎赎回价）清算；
    - 交易费率：`oneway_cost` 单边计提，买/卖各扣一次（1x = 5bps/单边即千一往返；2x = 10bps/单边即千二往返）；
    - 返回日频收盘净值、开盘净值（供 B1-3 并入核卫次日开盘再平衡）、双边年化换手率、强赎强制退出次数与总交易笔数。
    """
    n_t = len(days)
    nav_close = np.ones(n_t, dtype=np.float64)
    nav_open = np.ones(n_t, dtype=np.float64)
    daily_cash_r = (1.0 + cash_rf_annual) ** (1.0 / 252.0) - 1.0 if cash_rf_annual > 0 else 0.0

    # holdings: code_col_idx -> units (number of bonds)
    holdings: dict[int, float] = {}
    last_known_px: dict[int, float] = {}
    cash = 1.0

    pending_targets: list[tuple[int, float]] | None = None
    pending_forced_exits: set[int] = set()

    total_turnover = 0.0
    rebal_count = 0
    forced_redeem_exits = 0
    delist_liquidations = 0
    avg_holdings_sum = 0.0
    active_days = 0

    for t in range(n_t):
        # 0. Cash interest accrual (0 for pure CB standalone comparability unless specified)
        if t > 0 and daily_cash_r > 0:
            cash *= 1.0 + daily_cash_r

        # Helper to read trade price at day t (open or close)
        def _trade_px(j: int, use_open: bool) -> float | None:
            px = op_mat[t, j] if use_open else cl_mat[t, j]
            if np.isfinite(px) and px > 0:
                return float(px)
            alt = cl_mat[t, j] if use_open else op_mat[t, j]
            if np.isfinite(alt) and alt > 0:
                return float(alt)
            return None

        # 1. Mark-to-market at open (before open rebalance)
        mv_open = cash
        for j, u in holdings.items():
            px = _trade_px(j, True)
            if px is not None:
                last_known_px[j] = px
                mv_open += u * px
            else:
                mv_open += u * last_known_px[j]
        nav_open[t] = mv_open

        # 2. Execute forced exits & scheduled rebalance at T open (or close if next_close)
        use_open = exec_mode == "next_open"
        if use_open:
            # First handle forced exits (redeem announced yesterday or delisting)
            if pending_forced_exits:
                for j in list(pending_forced_exits):
                    if j in holdings:
                        u = holdings.pop(j)
                        px = _trade_px(j, True)
                        if px is None:
                            # Delisted without trade on T: settle at redeem_price if available else last_known_px
                            rpx = redeem_px_mat[t - 1, j] if t > 0 else np.nan
                            px = float(rpx) if (np.isfinite(rpx) and rpx > 0 and rpx < last_known_px[j]) else last_known_px[j]
                            delist_liquidations += 1
                        proceeds = u * px
                        fee = proceeds * oneway_cost
                        cash += proceeds - fee
                        total_turnover += proceeds / max(mv_open, 1e-12)
                        forced_redeem_exits += 1
                pending_forced_exits.clear()

            # Execute scheduled rebalance
            if pending_targets is not None:
                # Revalue portfolio at current open
                cur_val = cash
                cur_mv: dict[int, float] = {}
                for j, u in holdings.items():
                    px = _trade_px(j, True)
                    p_use = px if px is not None else last_known_px[j]
                    cur_mv[j] = u * p_use
                    cur_val += cur_mv[j]

                # Filter target codes that actually trade on day T
                valid_tgts: list[tuple[int, float, float]] = []
                for j, w in pending_targets:
                    px = _trade_px(j, True)
                    if px is not None and w > 0:
                        valid_tgts.append((j, w, px))

                tgt_map: dict[int, float] = {}
                if valid_tgts:
                    sum_w = sum(w for _, w, _ in valid_tgts)
                    # Keep cash if strategy intentionally caps single-bond weight (sum_w < 1.0)
                    scale = 1.0 if sum_w <= 1.0 + 1e-9 else (1.0 / sum_w)
                    for j, w, _ in valid_tgts:
                        tgt_map[j] = cur_val * w * scale

                # Sell excess or exited positions first
                day_traded = 0.0
                for j in list(holdings.keys()):
                    px = _trade_px(j, True)
                    if px is None:
                        continue  # suspended, keep holding
                    cur_v = holdings[j] * px
                    tgt_v = tgt_map.get(j, 0.0)
                    if cur_v > tgt_v + 1e-9:
                        sell_v = cur_v - tgt_v
                        sell_u = sell_v / px
                        holdings[j] -= sell_u
                        if holdings[j] <= 1e-10 or tgt_v == 0.0:
                            holdings.pop(j, None)
                        cash += sell_v * (1.0 - oneway_cost)
                        day_traded += sell_v

                # Buy new or underweighted positions using available cash
                buy_reqs: list[tuple[int, float, float]] = []
                tot_buy_need = 0.0
                for j, _, px in valid_tgts:
                    cur_v = holdings.get(j, 0.0) * px
                    tgt_v = tgt_map.get(j, 0.0)
                    if tgt_v > cur_v + 1e-9:
                        need = tgt_v - cur_v
                        buy_reqs.append((j, need, px))
                        tot_buy_need += need

                if tot_buy_need > 0 and cash > 1e-12:
                    max_affordable = cash / (1.0 + oneway_cost)
                    ratio = min(1.0, max_affordable / tot_buy_need)
                    for j, need, px in buy_reqs:
                        buy_v = need * ratio
                        holdings[j] = holdings.get(j, 0.0) + buy_v / px
                        last_known_px[j] = px
                        cash -= buy_v * (1.0 + oneway_cost)
                        day_traded += buy_v

                total_turnover += day_traded / max(cur_val, 1e-12)
                rebal_count += 1
                pending_targets = None

        # 3. If exec_mode == "next_close", execute at T close instead
        if not use_open and (pending_forced_exits or pending_targets is not None):
            cur_val = cash
            for j, u in holdings.items():
                px = _trade_px(j, False)
                p_use = px if px is not None else last_known_px[j]
                cur_val += u * p_use

            if pending_forced_exits:
                for j in list(pending_forced_exits):
                    if j in holdings:
                        u = holdings.pop(j)
                        px = _trade_px(j, False)
                        if px is None:
                            px = last_known_px[j]
                            delist_liquidations += 1
                        proceeds = u * px
                        cash += proceeds * (1.0 - oneway_cost)
                        total_turnover += proceeds / max(cur_val, 1e-12)
                        forced_redeem_exits += 1
                pending_forced_exits.clear()

            if pending_targets is not None:
                valid_tgts = []
                for j, w in pending_targets:
                    px = _trade_px(j, False)
                    if px is not None and w > 0:
                        valid_tgts.append((j, w, px))
                tgt_map = {}
                if valid_tgts:
                    sum_w = sum(w for _, w, _ in valid_tgts)
                    scale = 1.0 if sum_w <= 1.0 + 1e-9 else (1.0 / sum_w)
                    for j, w, _ in valid_tgts:
                        tgt_map[j] = cur_val * w * scale

                day_traded = 0.0
                for j in list(holdings.keys()):
                    px = _trade_px(j, False)
                    if px is None:
                        continue
                    cur_v = holdings[j] * px
                    tgt_v = tgt_map.get(j, 0.0)
                    if cur_v > tgt_v + 1e-9:
                        sell_v = cur_v - tgt_v
                        holdings[j] -= sell_v / px
                        if holdings[j] <= 1e-10 or tgt_v == 0.0:
                            holdings.pop(j, None)
                        cash += sell_v * (1.0 - oneway_cost)
                        day_traded += sell_v

                buy_reqs = []
                tot_buy_need = 0.0
                for j, _, px in valid_tgts:
                    cur_v = holdings.get(j, 0.0) * px
                    tgt_v = tgt_map.get(j, 0.0)
                    if tgt_v > cur_v + 1e-9:
                        need = tgt_v - cur_v
                        buy_reqs.append((j, need, px))
                        tot_buy_need += need
                if tot_buy_need > 0 and cash > 1e-12:
                    max_affordable = cash / (1.0 + oneway_cost)
                    ratio = min(1.0, max_affordable / tot_buy_need)
                    for j, need, px in buy_reqs:
                        buy_v = need * ratio
                        holdings[j] = holdings.get(j, 0.0) + buy_v / px
                        last_known_px[j] = px
                        cash -= buy_v * (1.0 + oneway_cost)
                        day_traded += buy_v
                total_turnover += day_traded / max(cur_val, 1e-12)
                rebal_count += 1
                pending_targets = None

        # 4. Mark-to-market at T close & check end-of-day forced exit signals
        mv_close = cash
        for j in list(holdings.keys()):
            u = holdings[j]
            px = cl_mat[t, j]
            if np.isfinite(px) and px > 0:
                last_known_px[j] = float(px)
                mv_close += u * float(px)
                # If today is delisting last trade day, settle at today's close right away (cannot trade tomorrow)
                if last_day_mat[t, j]:
                    proceeds = u * float(px)
                    holdings.pop(j)
                    cash += proceeds * (1.0 - oneway_cost)
                    total_turnover += proceeds / max(mv_close, 1e-12)
                    delist_liquidations += 1
                    mv_close = mv_close - proceeds + proceeds * (1.0 - oneway_cost)
                elif redeem_ann_mat[t, j]:
                    # Announced redemption today -> queue forced exit at T+1 open
                    pending_forced_exits.add(j)
            else:
                mv_close += u * last_known_px[j]
                # If no price today and tomorrow also missing, queue exit
                if t + 1 < n_t and not np.isfinite(cl_mat[t + 1, j]):
                    pending_forced_exits.add(j)

        nav_close[t] = mv_close
        if len(holdings) > 0:
            avg_holdings_sum += len(holdings)
            active_days += 1

        # 5. Queue scheduled target portfolio from T close signal for T+1 execution
        if t in target_by_signal_day:
            raw_t = target_by_signal_day[t]
            pending_targets = [(code_idx[c], w) for c, w in raw_t if c in code_idx]

    years_span = (days[-1] - days[0]).days / 365.25
    ann_turnover_twoway = total_turnover / max(years_span, 1e-6)
    return {
        "nav_close": nav_close,
        "nav_open": nav_open,
        "ann_turnover_twoway": round(float(ann_turnover_twoway), 4),
        "rebal_count": int(rebal_count),
        "forced_redeem_exits": int(forced_redeem_exits),
        "delist_liquidations": int(delist_liquidations),
        "avg_holdings": round(float(avg_holdings_sum / max(active_days, 1)), 2),
    }


def _rebal_indices(days: list[pd.Timestamp], freq: str) -> set[int]:
    """生成严格基于交易日历的调仓信号日索引（T 日收盘出信号，T+1 日开盘成交）。"""
    n = len(days)
    if freq == "monthly":
        # 每月最后一个交易日收盘出信号 -> 次月首个交易日开盘成交（首日第 0 天同步建仓）
        idxs = {0}
        for i in range(n - 1):
            if days[i].month != days[i + 1].month:
                idxs.add(i)
        return idxs
    step = 10 if freq == "biweekly" else (5 if freq == "weekly" else 20)
    return set(range(0, n - 1, step))


def _select_double_low_targets(
    day_df: pd.DataFrame,
    top_n: int,
    credit_mode: str = "pit_full",
    max_price: float | None = 135.0,
    min_price: float = 80.0,
    min_avg_amt_5d: float = 5_000_000.0,
    exclude_near_redeem: bool = True,
) -> list[tuple[str, float]]:
    """按当日 PIT 截面筛出双低轮动目标组合（返回 [(bond_code, weight), ...]）。"""
    df = day_df
    mask = (
        df["close"].notna()
        & df["double_low"].notna()
        & (df["close"] >= min_price)
        & (df["convert_premium_pct"] > -15.0)
        & (~df["is_redeem_announced"])
        & (~df["is_last_trade_day"])
        & (df["remain_years"].fillna(5.0) >= 0.25)
    )
    if max_price is not None:
        mask &= df["close"] <= max_price
    if exclude_near_redeem:
        mask &= ~df["near_redeem_risk"]
    if min_avg_amt_5d > 0:
        mask &= df["avg_amount_5d"].fillna(0.0) >= min_avg_amt_5d

    if credit_mode == "pit_full":
        mask &= ~df["pit_credit_veto_full"]
    elif credit_mode == "pit_basic":
        mask &= ~df["pit_credit_veto_basic"]
    elif credit_mode == "static_rating_warn":
        # 仅作事后评级前视偏差警示对照
        mask &= (~df["pit_credit_veto_basic"]) & df["static_rating_ge_aa_minus"]
    elif credit_mode == "none":
        pass

    cand = df.loc[mask].sort_values(["double_low", "close"], ascending=[True, True]).head(top_n)
    if len(cand) == 0:
        return []
    w = 1.0 / len(cand)
    return [(str(c), w) for c in cand["bond_code"].tolist()]


def _select_downward_revision_targets(
    day_df: pd.DataFrame,
    variant: str = "b1_2a_put_ambush",
    top_n: int = 12,
    max_single_weight: float = 0.10,
) -> list[tuple[str, float]]:
    """B1-2 高溢价低价债 + 临近回售期下修博弈截面选券（严格 PIT，必过信用排雷）。"""
    df = day_df
    base_mask = (
        df["close"].notna()
        & df["convert_premium_pct"].notna()
        & (~df["is_redeem_announced"])
        & (~df["is_last_trade_day"])
        & (~df["pit_credit_veto_full"])
        & (df["avg_amount_5d"].fillna(0.0) >= 3_000_000.0)
        & (df["remain_years"].fillna(5.0) >= 0.25)
    )

    if variant == "b1_2a_put_ambush":
        # 低价(<115 且 >=88 防信用踩雷) + 高溢价(>30%) + 临近或处于回售期(有回售条款且 remain_years <= 2.5) + 正股低于转股价 85%
        mask = (
            base_mask
            & (df["close"] >= 88.0) & (df["close"] <= 115.0)
            & (df["convert_premium_pct"] >= 30.0)
            & df["has_put_clause"]
            & (df["remain_years"] <= 2.5)
            & (df["stock_to_conv_ratio"].fillna(1.0) <= 0.85)
        )
        cand = df.loc[mask].copy()
        if len(cand) > 0:
            # 综合打分：价格越低、越接近回售触发线（stock_to_put_ratio 低）排名越前
            cand["score"] = cand["close"] + 15.0 * cand["stock_to_put_ratio"].fillna(1.2)
            cand = cand.sort_values("score", ascending=True).head(top_n)
    elif variant == "b1_2b_put_triggered":
        # 严格处于回售期内且已开始累积触发回售天数（put_days_30d >= 5）
        mask = (
            base_mask
            & (df["close"] >= 88.0) & (df["close"] <= 115.0)
            & (df["convert_premium_pct"] >= 30.0)
            & df["in_put_period"]
            & (df["put_days_30d"] >= 5)
        )
        cand = df.loc[mask].sort_values(["close", "put_days_30d"], ascending=[True, False]).head(top_n)
    else:
        # b1_2c_bond_floor_short: 低价(<112) + 高溢价(>30%) + 剩余期限 0.25~2.5 年（债底到期/回售双保护）
        mask = (
            base_mask
            & (df["close"] >= 88.0) & (df["close"] <= 112.0)
            & (df["convert_premium_pct"] >= 30.0)
            & (df["remain_years"] <= 2.5)
        )
        cand = df.loc[mask].copy()
        if len(cand) > 0:
            cand["score"] = cand["close"] + 0.5 * cand["em_pure_bond_premium_pct"].fillna(10.0)
            cand = cand.sort_values("score", ascending=True).head(top_n)

    if len(cand) == 0:
        return []
    # 标的不够 top_n 时限制单券最高权重 max_single_weight，避免 2-3 只转债满仓集中
    w = min(1.0 / len(cand), max_single_weight)
    return [(str(c), w) for c in cand["bond_code"].tolist()]


def _summarize_curve(
    date_strs: list[str],
    nav: np.ndarray,
    bench_nav: list[float | None],
    extra: dict | None = None,
) -> dict:
    nav_list = [float(x) for x in nav]
    is_end_i = max(i for i, d in enumerate(date_strs) if d <= IS_END)
    oos_start_i = min(i for i, d in enumerate(date_strs) if d >= OOS_START)
    p1_oos_i = min(i for i, d in enumerate(date_strs) if d >= P1_OOS_START)
    years = sorted({int(d[:4]) for d in date_strs})

    m_full = my.compute_interval_metrics(date_strs, nav_list, bench_nav, 0, len(date_strs) - 1, rf=RF_ANNUAL)
    m_is = my.compute_interval_metrics(date_strs, nav_list, bench_nav, 0, is_end_i, rf=RF_ANNUAL)
    m_oos = my.compute_interval_metrics(date_strs, nav_list, bench_nav, oos_start_i, len(date_strs) - 1, rf=RF_ANNUAL)
    m_p1_oos = my.compute_interval_metrics(date_strs, nav_list, bench_nav, p1_oos_i, len(date_strs) - 1, rf=RF_ANNUAL)
    yearly, win_years = my.compute_yearly_returns(date_strs, nav_list, years)

    # 2024 信用危机专项压力区间体检（2024-05-20 ~ 2024-07-05，岭南/广汇/小盘低评级转债流动性冲击）
    c24_idx = [i for i, d in enumerate(date_strs) if "2024-05-20" <= d <= "2024-07-05"]
    crisis_2024 = None
    if len(c24_idx) >= 5:
        sub = nav[c24_idx[0]:c24_idx[-1] + 1]
        c_ret = float(sub[-1] / sub[0] - 1.0)
        c_dd = float(np.min(sub / np.maximum.accumulate(sub) - 1.0))
        crisis_2024 = {"return": _r(c_ret, 6), "max_dd": _r(c_dd, 6)}

    out = {
        "metrics_full": m_full,
        "metrics_is_2018_2021": m_is,
        "metrics_oos_2022_2026": m_oos,
        "metrics_oos_2021_2026": m_p1_oos,
        "yearly": yearly,
        "win_years": win_years,
        "crisis_2024_may_jul": crisis_2024,
    }
    if extra:
        out.update(extra)
    return out


def _analyze_downward_revision_events(panel: pd.DataFrame) -> dict:
    """对全市场 2018–2026 真实主动下修事件做第一性原理统计：触发概率、事前特征与前后 20D/60D 超额。"""
    adj = pd.read_parquet(CB_STD_DIR / "cb_price_adjustments.parquet")
    adj["effective_date"] = pd.to_datetime(adj["effective_date"]).dt.normalize()
    dw = adj[adj["adjust_type"] == "DOWNWARD_REVISION"].copy()

    # Build fast lookup per bond
    by_bond: dict[str, pd.DataFrame] = {}
    for bc, g in panel.groupby("bond_code", sort=False):
        by_bond[bc] = g.reset_index(drop=True)

    pre20_rets, post20_rets, post60_rets = [], [], []
    pre_in_put, pre_low_price_high_prem = 0, 0
    valid_ev = 0

    for _, row in dw.iterrows():
        bc = str(row["bond_code"])
        ed = row["effective_date"]
        g = by_bond.get(bc)
        if g is None:
            continue
        pos_arr = np.where(g["trading_date"].to_numpy() == ed.to_numpy())[0]
        if len(pos_arr) == 0:
            continue
        pos = int(pos_arr[0])
        if pos < 20:
            continue
        p0 = float(g["close"].iloc[pos])
        p_m20 = float(g["close"].iloc[pos - 20])
        if not (np.isfinite(p0) and np.isfinite(p_m20) and p_m20 > 0):
            continue
        valid_ev += 1
        pre20_rets.append(p0 / p_m20 - 1.0)
        if bool(g["in_put_period"].iloc[pos - 20]) or float(g["remain_years"].iloc[pos - 20]) <= 2.5:
            pre_in_put += 1
        if float(g["close"].iloc[pos - 20]) <= 115.0 and float(g["convert_premium_pct"].iloc[pos - 20]) >= 30.0:
            pre_low_price_high_prem += 1
        if pos + 20 < len(g):
            p_p20 = float(g["close"].iloc[pos + 20])
            if np.isfinite(p_p20):
                post20_rets.append(p_p20 / p0 - 1.0)
        if pos + 60 < len(g):
            p_p60 = float(g["close"].iloc[pos + 60])
            if np.isfinite(p_p60):
                post60_rets.append(p_p60 / p0 - 1.0)

    # Compute base-rate vs ambush-pool 60D downward revision hit rate (strictly forward check on historical sample)
    dw_dates_by_bond: dict[str, np.ndarray] = {}
    for bc, g in dw.groupby("bond_code"):
        dw_dates_by_bond[str(bc)] = g["effective_date"].sort_values().to_numpy(dtype="datetime64[D]")

    # Sample monthly cross-sections to evaluate 90-calendar-day forward downward revision probability
    sample_days = sorted(panel["trading_date"].unique())[::20]
    sub = panel[panel["trading_date"].isin(sample_days)].copy()
    hit_90d = np.zeros(len(sub), dtype=bool)
    bcs = sub["bond_code"].to_numpy()
    dts = sub["trading_date"].to_numpy(dtype="datetime64[D]")
    for k in range(len(sub)):
        arr = dw_dates_by_bond.get(bcs[k])
        if arr is not None:
            diff = (arr - dts[k]).astype(np.int64)
            if np.any((diff > 0) & (diff <= 90)):
                hit_90d[k] = True
    sub["hit_dw_90d"] = hit_90d

    m_ambush = (
        (~sub["pit_credit_veto_full"])
        & (sub["close"] >= 88.0) & (sub["close"] <= 115.0)
        & (sub["convert_premium_pct"] >= 30.0)
        & sub["has_put_clause"] & (sub["remain_years"] <= 2.5)
        & (sub["stock_to_conv_ratio"].fillna(1.0) <= 0.85)
    )
    m_put_trig = m_ambush & sub["in_put_period"] & (sub["put_days_30d"] >= 5)

    base_rate = float(sub["hit_dw_90d"].mean())
    ambush_rate = float(sub.loc[m_ambush, "hit_dw_90d"].mean()) if m_ambush.any() else 0.0
    trig_rate = float(sub.loc[m_put_trig, "hit_dw_90d"].mean()) if m_put_trig.any() else 0.0

    return {
        "total_downward_revisions_2018_2026": int(len(dw)),
        "valid_event_study_count": int(valid_ev),
        "pre20d_avg_return": _r(float(np.mean(pre20_rets)) if pre20_rets else None, 6),
        "pre20d_median_return": _r(float(np.median(pre20_rets)) if pre20_rets else None, 6),
        "pre20d_win_rate": _r(float(np.mean([x > 0 for x in pre20_rets])) if pre20_rets else None, 4),
        "post20d_avg_return": _r(float(np.mean(post20_rets)) if post20_rets else None, 6),
        "post20d_median_return": _r(float(np.median(post20_rets)) if post20_rets else None, 6),
        "post60d_avg_return": _r(float(np.mean(post60_rets)) if post60_rets else None, 6),
        "share_pre_low_price_high_prem": _r(pre_low_price_high_prem / max(valid_ev, 1), 4),
        "share_pre_near_put_2p5y": _r(pre_in_put / max(valid_ev, 1), 4),
        "hit_90d_prob_all_market": _r(base_rate, 4),
        "hit_90d_prob_b1_2a_ambush": _r(ambush_rate, 4),
        "hit_90d_prob_b1_2b_put_triggered": _r(trig_rate, 4),
        "lift_ambush_vs_market": _r(ambush_rate / max(base_rate, 1e-6), 2),
        "lift_put_trig_vs_market": _r(trig_rate / max(base_rate, 1e-6), 2),
        "sample_obs_all": int(len(sub)),
        "sample_obs_ambush": int(m_ambush.sum()),
        "sample_obs_put_trig": int(m_put_trig.sum()),
    }


def _simulate_core_with_cb(
    dates: pd.DatetimeIndex,
    stock_cl: pd.Series,
    etf_cl: pd.DataFrame,
    etf_op: pd.DataFrame,
    cb_cl: pd.Series,
    cb_op: pd.Series,
    weights: dict[str, float],
    band: float = 0.05,
    cost: float = CORE_REBAL_COST_1X,
) -> dict:
    """在 `multi_year._simulate_core_band_rebal` 完全一致的 ±5% 偏离带、次日开盘成交框架下，
    将 B1-1 双低转债（或中证转债对照）并入核卫大组合（stock / gold / us / bond / cb）。
    """
    df = pd.DataFrame(index=dates)
    df["stock"] = stock_cl.reindex(dates).ffill()
    df["gold"] = etf_cl["518880"].reindex(dates).ffill()
    df["ndx"] = etf_cl["513100"].reindex(dates).ffill()
    df["spx"] = etf_cl["513500"].reindex(dates).ffill()
    df["bond"] = etf_cl["511010"].reindex(dates).ffill()
    df["cb"] = cb_cl.reindex(dates).ffill()
    df = df.dropna()

    df_op = pd.DataFrame(index=df.index)
    df_op["stock"] = df["stock"]  # multi_year_curves.json 提供日频收盘净值，次日开盘按隔夜近似对齐
    for col, code in (("gold", "518880"), ("ndx", "513100"), ("spx", "513500"), ("bond", "511010")):
        df_op[col] = etf_op[code].reindex(df.index).fillna(df[col]) if code in etf_op.columns else df[col]
    df_op["cb"] = cb_op.reindex(df.index).fillna(df["cb"])

    w_stock = float(weights.get("stock", 0.45))
    w_gold = float(weights.get("gold", 0.20))
    w_us = float(weights.get("us", 0.15))
    w_bond = float(weights.get("bond", 0.20))
    w_cb = float(weights.get("cb", 0.0))
    target = np.array([w_stock, w_gold, w_us * 0.5, w_us * 0.5, w_bond, w_cb], dtype=np.float64)

    cl_mat = df.to_numpy(dtype=np.float64)
    op_mat = df_op.to_numpy(dtype=np.float64)
    overnight_r = np.zeros_like(cl_mat)
    intraday_r = np.zeros_like(cl_mat)
    overnight_r[1:] = op_mat[1:] / np.maximum(cl_mat[:-1], 1e-12) - 1.0
    intraday_r[1:] = cl_mat[1:] / np.maximum(op_mat[1:], 1e-12) - 1.0

    n = len(df)
    nav = np.ones(n, dtype=np.float64)
    holdings = target.copy()
    pending_rebal = False
    rebal_cnt = 0
    total_turn = 0.0

    for t in range(1, n):
        holdings = holdings * (1.0 + overnight_r[t])
        if pending_rebal:
            tot_pre = float(holdings.sum())
            new_h = tot_pre * target
            turnover = float(np.abs(new_h - holdings).sum()) / max(tot_pre, 1e-12)
            holdings = (tot_pre * (1.0 - turnover * cost)) * target
            total_turn += turnover
            rebal_cnt += 1
            pending_rebal = False
        holdings = holdings * (1.0 + intraday_r[t])
        tot = float(holdings.sum())
        nav[t] = tot
        w_now = holdings / max(tot, 1e-12)
        group_dev = max(
            abs(w_now[0] - w_stock),
            abs(w_now[1] - w_gold),
            abs((w_now[2] + w_now[3]) - w_us),
            abs(w_now[4] - w_bond),
            abs(w_now[5] - w_cb),
        )
        if group_dev >= band - 1e-12:
            pending_rebal = True

    years_span = (df.index[-1] - df.index[0]).days / 365.25
    return {
        "dates": [d.date().isoformat() for d in df.index],
        "nav": nav / nav[0],
        "rebal_count": int(rebal_cnt),
        "ann_turnover_twoway": round(float(total_turn / max(years_span, 1e-6)), 4),
    }


def _load_benchmarks_and_core_legs(days: list[pd.Timestamp], idx_df: pd.DataFrame) -> dict:
    """加载 2018–2026 对标基准（中证转债 000832、五年国债 511010、沪深300 000300、可转债ETF 511380）
    以及 `multi_year_curves.json` 中的 `core_band_rebal` 与 `five_core_combo`。
    所有 ETF 严格调用 `multi_year._load_etf_adj_panel` 加载总回报复权价格（含拆分/分红复权），
    确保核卫基线与 `multi_year_curves.json` 完全同源一致。
    """
    d_idx = pd.DatetimeIndex(days)
    start_str = days[0].date().isoformat()
    end_str = days[-1].date().isoformat()

    # 1. CSI CB Index 000832
    s_cb_idx = idx_df.set_index("trading_date")["close"].reindex(d_idx).ffill()
    s_cb_idx_op = idx_df.set_index("trading_date")["open"].reindex(d_idx).fillna(s_cb_idx)

    # 2. Authoritative total-return adjusted ETF panel (splits & dividends adjusted via std/etf_actions)
    etf_panel = my._load_etf_adj_panel(start_str, end_str)
    etf_cl = etf_panel["adj_close"].reindex(d_idx).ffill()
    etf_op_df = pd.DataFrame(etf_panel["adj_open"], index=etf_panel["days"], columns=etf_panel["codes"]).reindex(d_idx).fillna(etf_cl)

    with closing(duckdb.connect(config={"threads": 4})) as db:
        hs300_df = db.execute(
            """SELECT trading_date::DATE AS trading_date, close
               FROM read_parquet('N:/投资系统/数据/std/index_daily/year=20*/*.parquet', union_by_name=true)
               WHERE code = '000300' AND trading_date >= CAST(? AS DATE)""",
            [start_str],
        ).df()

    hs300_df["trading_date"] = pd.to_datetime(hs300_df["trading_date"]).dt.normalize()
    s_hs300 = hs300_df.set_index("trading_date")["close"].reindex(d_idx).ffill()

    # 3. multi_year_curves.json: core_band_rebal & five_core_combo
    myc = json.loads(my.CURVES_JSON_PATH.read_text(encoding="utf-8"))
    myc_dates = pd.to_datetime(myc["dates"])
    strat_map = {s["id"]: s["nav"] for s in myc["strategies"]}
    s_core_official = pd.Series(strat_map["core_band_rebal"], index=myc_dates, dtype=np.float64).reindex(d_idx).ffill()
    s_five_core = pd.Series(strat_map["five_core_combo"], index=myc_dates, dtype=np.float64).reindex(d_idx).ffill()

    return {
        "cb_idx_cl": s_cb_idx / s_cb_idx.iloc[0],
        "cb_idx_op": s_cb_idx_op / s_cb_idx.iloc[0],
        "bond_511010": etf_cl["511010"] / etf_cl["511010"].iloc[0],
        "hs300": s_hs300 / s_hs300.iloc[0],
        "cb_etf_511380": etf_cl["511380"],  # starts 2020-04-07
        "etf_cl": etf_cl,
        "etf_op": etf_op_df,
        "core_band_rebal_official": s_core_official / s_core_official.iloc[0],
        "five_core_combo": s_five_core / s_five_core.iloc[0],
    }


def scan_live_cb_double_low(as_of_day: date | datetime | str | None = None, top_n: int = 30) -> dict:
    """供工作台直接调用的当日可转债实时扫描接口：
    返回：
    1. `market_temperature`：全市场在市可转债估值温度（中位数价格、溢价率、双低值与历史分位）；
    2. `double_low_top30`：严格通过 PIT 信用排雷、非强赎、流动性合格的双低前 30 表；
    3. `redeem_red_alerts`：强赎倒计时红灯预警列表（已公告强赎 + 强赎计数 >= 10/15 + 临近到期 < 90 天）；
    4. `downward_revision_watchlist`：B1-2 高溢价低价 + 临近回售期下修博弈观察池（Top 20）；
    5. `credit_veto_excluded`：当日被信用排雷盾拦截的高危低价债警示清单。
    """
    panel, basic, _ = load_cb_research_panel(start_date="2020-01-01")
    all_days = sorted(panel["trading_date"].unique())
    req_str = _as_date_str(as_of_day)
    if req_str is None:
        target_ts = pd.Timestamp(all_days[-1])
    else:
        req_ts = pd.Timestamp(req_str)
        le_days = [d for d in all_days if d <= req_ts]
        target_ts = pd.Timestamp(le_days[-1]) if le_days else pd.Timestamp(all_days[0])

    day_df = panel[panel["trading_date"] == target_ts].copy()
    # Attach live snapshot fields (remaining scale & JSL redeem text) ONLY for live scan
    snap_cols = basic[[
        "bond_code", "stock_name", "orig_maturity_date",
        "jsl_remain_scale_yi", "jsl_redeem_status", "jsl_redeem_count_text", "jsl_last_trade_date",
    ]].drop_duplicates(subset=["bond_code"])
    day_df = day_df.merge(snap_cols, on="bond_code", how="left")

    # Compute market temperature & historical percentile (2020 ~ target_ts, strictly <= target_ts)
    hist_med = (
        panel[panel["trading_date"] <= target_ts]
        .groupby("trading_date")
        .agg(
            med_price=("close", "median"),
            med_prem=("convert_premium_pct", "median"),
            med_dl=("double_low", "median"),
        )
    )
    cur_med_px = float(day_df["close"].median())
    cur_med_prem = float(day_df["convert_premium_pct"].median())
    cur_med_dl = float(day_df["double_low"].median())
    dl_pctile = float((hist_med["med_dl"] <= cur_med_dl).mean())
    px_pctile = float((hist_med["med_price"] <= cur_med_px).mean())

    temperature = {
        "as_of_day": target_ts.date().isoformat(),
        "active_cb_count": int(len(day_df)),
        "median_price": _r(cur_med_px, 3),
        "median_premium_pct": _r(cur_med_prem, 2),
        "median_double_low": _r(cur_med_dl, 2),
        "double_low_hist_pctile": _r(dl_pctile, 4),
        "price_hist_pctile": _r(px_pctile, 4),
        "count_below_100": int((day_df["close"] < 100.0).sum()),
        "count_below_110": int((day_df["close"] < 110.0).sum()),
        "count_below_120": int((day_df["close"] < 120.0).sum()),
        "count_above_130": int((day_df["close"] >= 130.0).sum()),
        "count_credit_vetoed": int(day_df["pit_credit_veto_full"].sum()),
        "regime_label": (
            "极低估机会区" if dl_pctile <= 0.25 else
            "偏低估配置区" if dl_pctile <= 0.45 else
            "中性均衡区" if dl_pctile <= 0.65 else
            "偏高估防强赎区" if dl_pctile <= 0.85 else
            "高估拥挤区"
        ),
    }

    # Live redeem announced flag combines historical redeem_notice_date + JSL live snapshot
    is_live_latest = target_ts == pd.Timestamp(all_days[-1])
    jsl_announced = day_df["jsl_redeem_status"].fillna("").str.contains("已公告强赎|强赎|到期", regex=True) if is_live_latest else pd.Series(False, index=day_df.index)
    live_redeem_block = day_df["is_redeem_announced"] | jsl_announced

    # Live rating filter (strictly current-day known rating, ONLY applied in live scan, NEVER in historical backtest)
    live_low_rating = day_df["rating_score"].fillna(0) < 7  # 实时排雷：低于 AA-（A+/A/A-/BBB/BB/B/C）不进双低推荐主池
    live_credit_block = day_df["pit_credit_veto_full"] | live_low_rating

    # 1. Double-low Top 30 (strict PIT credit veto + live rating >= AA- + non-redeem + liquidity >= 500万)
    dl_mask = (
        day_df["double_low"].notna()
        & (day_df["close"] >= 80.0) & (day_df["close"] <= 135.0)
        & (day_df["convert_premium_pct"] > -15.0)
        & (~live_redeem_block)
        & (~day_df["near_redeem_risk"])
        & (~live_credit_block)
        & (day_df["remain_years"].fillna(5.0) >= 0.25)
        & (day_df["avg_amount_5d"].fillna(0.0) >= 5_000_000.0)
    )
    dl_df = day_df.loc[dl_mask].sort_values(["double_low", "close"], ascending=[True, True]).head(top_n)

    def _row_to_item(r: pd.Series, rank: int | None = None) -> dict:
        rem_scale = r["jsl_remain_scale_yi"] if pd.notna(r.get("jsl_remain_scale_yi")) else r["issue_scale_yi"]
        item = {
            "bond_code": str(r["bond_code"]),
            "bond_name": str(r["bond_name"]),
            "stock_code": str(r["stock_code"]),
            "stock_name": str(r.get("stock_name") or ""),
            "close": _r(r["close"], 3),
            "stock_close": _r(r["stock_close"], 3),
            "convert_price": _r(r["convert_price"], 3),
            "convert_value": _r(r["convert_value"], 2),
            "convert_premium_pct": _r(r["convert_premium_pct"], 2),
            "double_low": _r(r["double_low"], 2),
            "pure_bond_value": _r(r["em_pure_bond_value"], 2),
            "pure_bond_premium_pct": _r(r["em_pure_bond_premium_pct"], 2),
            "rating": r["rating_clean"] if pd.notna(r["rating_clean"]) else None,
            "remain_years": _r(r["remain_years"], 2),
            "scale_yi": _r(rem_scale, 2),
            "avg_amount_5d_wan": _r((r["avg_amount_5d"] or 0.0) / 1e4, 1),
            "redeem_days_30d": int(r["redeem_days_30d"]),
            "put_days_30d": int(r["put_days_30d"]),
            "in_put_period": bool(r["in_put_period"]),
        }
        if rank is not None:
            item["rank"] = rank
        return item

    top30_list = [_row_to_item(r, idx + 1) for idx, (_, r) in enumerate(dl_df.iterrows())]

    # 2. Redeem Red Alerts (已公告强赎 / 强赎计数 >= 10 / 临近到期 < 0.25 年)
    day_df["live_redeem_block"] = live_redeem_block.to_numpy()
    alert_mask = (
        day_df["live_redeem_block"]
        | (day_df["in_convert_period"] & (day_df["redeem_days_30d"] >= 10))
        | (day_df["remain_years"].fillna(5.0) < 0.25)
    )
    alert_df = day_df.loc[alert_mask].copy()
    alert_df["alert_level"] = np.where(
        alert_df["live_redeem_block"] | (alert_df["remain_years"].fillna(5.0) < 0.10),
        "RED_IMMEDIATE",
        "ORANGE_COUNTDOWN",
    )
    alert_df["_alert_rank"] = np.where(alert_df["alert_level"] == "RED_IMMEDIATE", 0, 1)
    alert_df = alert_df.sort_values(["_alert_rank", "redeem_days_30d", "close"], ascending=[True, False, False])
    redeem_alerts: list[dict] = []
    for _, r in alert_df.head(50).iterrows():
        it = _row_to_item(r)
        reasons = []
        if bool(r["is_redeem_announced"]) or (is_live_latest and "强赎" in str(r.get("jsl_redeem_status") or "")):
            reasons.append("已公告强赎/最后交易倒计时")
        if bool(r["in_convert_period"]) and int(r["redeem_days_30d"]) >= 10:
            reasons.append(f"强赎触发计数 {int(r['redeem_days_30d'])}/15")
        if pd.notna(r["remain_years"]) and float(r["remain_years"]) < 0.25:
            reasons.append(f"临近到期({float(r['remain_years'])*365:.0f}天)")
        it["alert_level"] = str(r["alert_level"])
        it["alert_reason"] = "；".join(reasons)
        it["jsl_redeem_status"] = r.get("jsl_redeem_status") if pd.notna(r.get("jsl_redeem_status")) else None
        it["last_trade_date"] = (
            pd.Timestamp(r["jsl_last_trade_date"]).date().isoformat()
            if pd.notna(r.get("jsl_last_trade_date")) else None
        )
        redeem_alerts.append(it)

    # 3. Downward Revision Watchlist (B1-2 观察池，实时同样要求评级 >= AA-)
    dw_mask = (
        (~live_redeem_block)
        & (~live_credit_block)
        & (day_df["close"] >= 88.0) & (day_df["close"] <= 118.0)
        & (day_df["convert_premium_pct"] >= 30.0)
        & day_df["has_put_clause"]
        & (day_df["remain_years"].fillna(5.0) <= 2.8)
        & (day_df["remain_years"].fillna(5.0) >= 0.25)
        & (day_df["stock_to_conv_ratio"].fillna(1.0) <= 0.85)
        & (day_df["avg_amount_5d"].fillna(0.0) >= 3_000_000.0)
    )
    dw_df = day_df.loc[dw_mask].copy()
    if len(dw_df) > 0:
        dw_df["ambush_score"] = dw_df["close"] + 15.0 * dw_df["stock_to_put_ratio"].fillna(1.2)
        dw_df = dw_df.sort_values("ambush_score", ascending=True).head(20)
    dw_watchlist = []
    for idx, (_, r) in enumerate(dw_df.iterrows()):
        it = _row_to_item(r, idx + 1)
        it["stock_to_put_ratio"] = _r(r["stock_to_put_ratio"], 3)
        it["stock_to_conv_ratio"] = _r(r["stock_to_conv_ratio"], 3)
        dw_watchlist.append(it)

    # 4. Credit Veto Excluded List (警惕低价陷阱：PIT财务/ST/面值 + 实时低评级<AA-)
    day_df["live_low_rating"] = live_low_rating.to_numpy()
    veto_df = day_df[live_credit_block].sort_values("close", ascending=True).head(30)
    veto_list = []
    for _, r in veto_df.iterrows():
        it = _row_to_item(r)
        rs = []
        if bool(r["stock_is_st"]):
            rs.append("正股ST/风险警示")
        if bool(r["stock_low_price_risk"]):
            rs.append(f"正股低价<{2.0}元({r['stock_close']:.2f})")
        if bool(r["fin_credit_risk"]):
            rs.append(f"财报信用雷({r['fin_risk_reason']})")
        if bool(r["live_low_rating"]):
            rs.append(f"实时评级<{ 'AA-' }({r['rating_clean'] or '无'})")
        it["veto_reasons"] = "；".join(rs)
        veto_list.append(it)

    return {
        "as_of_day": target_ts.date().isoformat(),
        "market_temperature": temperature,
        "double_low_top30": top30_list,
        "redeem_red_alerts": redeem_alerts,
        "downward_revision_watchlist": dw_watchlist,
        "credit_veto_excluded": veto_list,
    }


def build_phase2_b1_report(save: bool = True) -> dict:
    """运行 B1-1 双低轮动 + B1-2 下修博弈 + B1-3 并入核卫大组合全量 8 年实证，落盘 JSON。"""
    t0 = datetime.now(BJ)
    panel, basic, idx_df = load_cb_research_panel(start_date=BT_START)
    days, code_idx, op_mat, cl_mat, redeem_ann_mat, last_day_mat, redeem_px_mat = _build_price_matrices(panel)
    date_strs = [d.date().isoformat() for d in days]
    day_groups = {d: g for d, g in panel.groupby("trading_date", sort=False)}
    bm = _load_benchmarks_and_core_legs(days, idx_df)

    cb_idx_nav = [float(x) for x in bm["cb_idx_cl"].to_numpy()]
    bond_nav = [float(x) for x in bm["bond_511010"].to_numpy()]
    hs300_nav = [float(x) for x in bm["hs300"].to_numpy()]

    benchmarks_summary = {
        "csi_cb_000832": _summarize_curve(date_strs, bm["cb_idx_cl"].to_numpy(), hs300_nav, {"name": "中证转债指数 (000832)"}),
        "bond_511010": _summarize_curve(date_strs, bm["bond_511010"].to_numpy(), hs300_nav, {"name": "五年国债 ETF (511010)"}),
        "hs300_000300": _summarize_curve(date_strs, bm["hs300"].to_numpy(), hs300_nav, {"name": "沪深 300 指数 (000300)"}),
        "core_band_rebal_official": _summarize_curve(
            date_strs, bm["core_band_rebal_official"].to_numpy(), hs300_nav, {"name": "核卫固定权重±5%偏离带 (官方基准)"}
        ),
    }

    # --- B1-1: 双低轮动矩阵（频率 × 持仓数 × 排雷消融 × 1x/2x 费率） ---
    b1_1_specs = [
        # (key, label, freq, top_n, credit_mode, max_price, exec_mode)
        ("dl_biweekly_top10_pit", "双低双周 Top10（完整PIT排雷 · 主推候选）", "biweekly", 10, "pit_full", 135.0, "next_open"),
        ("dl_biweekly_top20_pit", "双低双周 Top20（完整PIT排雷 · 主推候选）", "biweekly", 20, "pit_full", 135.0, "next_open"),
        ("dl_monthly_top10_pit", "双低月度 Top10（完整PIT排雷）", "monthly", 10, "pit_full", 135.0, "next_open"),
        ("dl_monthly_top20_pit", "双低月度 Top20（完整PIT排雷 · 低换手主推）", "monthly", 20, "pit_full", 135.0, "next_open"),
        ("dl_weekly_top10_pit", "双低周度 Top10（完整PIT排雷 · 高频对照）", "weekly", 10, "pit_full", 135.0, "next_open"),
        ("dl_biweekly_top20_nocap", "双低双周 Top20（无135价格上限对照）", "biweekly", 20, "pit_full", None, "next_open"),
        ("dl_biweekly_top20_nextclose", "双低双周 Top20（次日收盘成交对照）", "biweekly", 20, "pit_full", 135.0, "next_close"),
        # 排雷消融对照（固定双周 Top20）
        ("ablation_bare_no_veto", "消融对照：裸双低（无信用排雷）", "biweekly", 20, "none", 135.0, "next_open"),
        ("ablation_st_price_only", "消融对照：仅正股ST+2元面值排雷", "biweekly", 20, "pit_basic", 135.0, "next_open"),
        ("ablation_static_rating_warn", "前视偏差警示对照：事后静态评级>=AA-（非PIT）", "biweekly", 20, "static_rating_warn", 135.0, "next_open"),
    ]

    b1_1_results: dict[str, dict] = {}
    b1_1_raw_curves: dict[str, dict] = {}
    for key, label, freq, top_n, credit_mode, max_px, exec_mode in b1_1_specs:
        r_idxs = _rebal_indices(days, freq)
        tgt_map = {
            i: _select_double_low_targets(
                day_groups[days[i]], top_n=top_n, credit_mode=credit_mode, max_price=max_px
            )
            for i in r_idxs
        }
        sim_1x = _simulate_cb_portfolio(
            days, code_idx, op_mat, cl_mat, redeem_ann_mat, last_day_mat, redeem_px_mat,
            tgt_map, oneway_cost=ONEWAY_COST_1X, exec_mode=exec_mode,
        )
        sim_2x = _simulate_cb_portfolio(
            days, code_idx, op_mat, cl_mat, redeem_ann_mat, last_day_mat, redeem_px_mat,
            tgt_map, oneway_cost=ONEWAY_COST_2X, exec_mode=exec_mode,
        )
        res_1x = _summarize_curve(
            date_strs, sim_1x["nav_close"], cb_idx_nav,
            {
                "label": label,
                "freq": freq,
                "top_n": top_n,
                "credit_mode": credit_mode,
                "max_price": max_px,
                "exec_mode": exec_mode,
                "ann_turnover_twoway": sim_1x["ann_turnover_twoway"],
                "rebal_count": sim_1x["rebal_count"],
                "forced_redeem_exits": sim_1x["forced_redeem_exits"],
                "delist_liquidations": sim_1x["delist_liquidations"],
                "avg_holdings": sim_1x["avg_holdings"],
            },
        )
        res_2x = _summarize_curve(date_strs, sim_2x["nav_close"], cb_idx_nav)
        res_1x["stress_2x"] = {
            "metrics_full": res_2x["metrics_full"],
            "metrics_is_2018_2021": res_2x["metrics_is_2018_2021"],
            "metrics_oos_2022_2026": res_2x["metrics_oos_2022_2026"],
        }
        b1_1_results[key] = res_1x
        b1_1_raw_curves[key] = {"1x": sim_1x, "2x": sim_2x}

    # Add 511380 CB ETF same-window comparison (2020-04-07 ~ 2026-11-26)
    etf_511380 = bm["cb_etf_511380"].dropna()
    etf_start_str = etf_511380.index[0].date().isoformat()
    etf_start_i = min(i for i, d in enumerate(date_strs) if d >= etf_start_str)
    s_511380_aligned = bm["cb_etf_511380"].reindex(pd.DatetimeIndex(days)).ffill()
    nav_511380_list = [None if pd.isna(x) else float(x / etf_511380.iloc[0]) for x in s_511380_aligned]
    etf_511380_cmp = {
        "window_start": date_strs[etf_start_i],
        "window_end": date_strs[-1],
        "cb_etf_511380": my.compute_interval_metrics(date_strs, nav_511380_list, cb_idx_nav, etf_start_i, len(date_strs) - 1, rf=RF_ANNUAL),
        "csi_cb_000832": my.compute_interval_metrics(date_strs, cb_idx_nav, cb_idx_nav, etf_start_i, len(date_strs) - 1, rf=RF_ANNUAL),
        "dl_biweekly_top20_pit": my.compute_interval_metrics(
            date_strs, [float(x) for x in b1_1_raw_curves["dl_biweekly_top20_pit"]["1x"]["nav_close"]],
            cb_idx_nav, etf_start_i, len(date_strs) - 1, rf=RF_ANNUAL,
        ),
        "dl_monthly_top20_pit": my.compute_interval_metrics(
            date_strs, [float(x) for x in b1_1_raw_curves["dl_monthly_top20_pit"]["1x"]["nav_close"]],
            cb_idx_nav, etf_start_i, len(date_strs) - 1, rf=RF_ANNUAL,
        ),
    }

    # --- B1-2: 高溢价低价债 + 临近回售期下修博弈 ---
    dw_event_study = _analyze_downward_revision_events(panel)
    b1_2_specs = [
        ("b1_2a_put_ambush_m_top12", "B1-2a 临近回售下修潜伏（月度 Top12，单券≤10%）", "monthly", "b1_2a_put_ambush", 12, 0.10),
        ("b1_2a_put_ambush_bw_top12", "B1-2a 临近回售下修潜伏（双周 Top12，单券≤10%）", "biweekly", "b1_2a_put_ambush", 12, 0.10),
        ("b1_2b_put_triggered_m_top10", "B1-2b 已触发回售红线强博弈（月度 Top10，单券≤10%）", "monthly", "b1_2b_put_triggered", 10, 0.10),
        ("b1_2c_bond_floor_short_m_top15", "B1-2c 低价高溢价临期债底（月度 Top15，单券≤10%）", "monthly", "b1_2c_bond_floor_short", 15, 0.10),
    ]
    b1_2_results: dict[str, dict] = {}
    b1_2_raw_curves: dict[str, dict] = {}
    for key, label, freq, variant, top_n, max_w in b1_2_specs:
        r_idxs = _rebal_indices(days, freq)
        tgt_map = {
            i: _select_downward_revision_targets(day_groups[days[i]], variant=variant, top_n=top_n, max_single_weight=max_w)
            for i in r_idxs
        }
        sim_1x = _simulate_cb_portfolio(
            days, code_idx, op_mat, cl_mat, redeem_ann_mat, last_day_mat, redeem_px_mat,
            tgt_map, oneway_cost=ONEWAY_COST_1X, exec_mode="next_open", cash_rf_annual=0.02,
        )
        sim_2x = _simulate_cb_portfolio(
            days, code_idx, op_mat, cl_mat, redeem_ann_mat, last_day_mat, redeem_px_mat,
            tgt_map, oneway_cost=ONEWAY_COST_2X, exec_mode="next_open", cash_rf_annual=0.02,
        )
        res_1x = _summarize_curve(
            date_strs, sim_1x["nav_close"], cb_idx_nav,
            {
                "label": label,
                "freq": freq,
                "variant": variant,
                "top_n": top_n,
                "max_single_weight": max_w,
                "idle_cash_rf": 0.02,
                "ann_turnover_twoway": sim_1x["ann_turnover_twoway"],
                "rebal_count": sim_1x["rebal_count"],
                "forced_redeem_exits": sim_1x["forced_redeem_exits"],
                "delist_liquidations": sim_1x["delist_liquidations"],
                "avg_holdings": sim_1x["avg_holdings"],
            },
        )
        res_2x = _summarize_curve(date_strs, sim_2x["nav_close"], cb_idx_nav)
        res_1x["stress_2x"] = {
            "metrics_full": res_2x["metrics_full"],
            "metrics_is_2018_2021": res_2x["metrics_is_2018_2021"],
            "metrics_oos_2022_2026": res_2x["metrics_oos_2022_2026"],
        }
        b1_2_results[key] = res_1x
        b1_2_raw_curves[key] = {"1x": sim_1x, "2x": sim_2x}

    # --- B1-3: 并入核卫大组合（2018–2026，复用 multi_year_curves.json core_band_rebal） ---
    # 选取双低月度 Top20（低换手稳健，适合个人实盘）与双低双周 Top20（高收益基准）两条实盘候选曲线
    d_idx = pd.DatetimeIndex(days)
    cb_main_key = "dl_biweekly_top20_pit"
    cb_lowturn_key = "dl_monthly_top20_pit"
    cb_main_cl_1x = pd.Series(b1_1_raw_curves[cb_main_key]["1x"]["nav_close"], index=d_idx)
    cb_main_op_1x = pd.Series(b1_1_raw_curves[cb_main_key]["1x"]["nav_open"], index=d_idx)
    cb_main_cl_2x = pd.Series(b1_1_raw_curves[cb_main_key]["2x"]["nav_close"], index=d_idx)
    cb_main_op_2x = pd.Series(b1_1_raw_curves[cb_main_key]["2x"]["nav_open"], index=d_idx)

    cb_lt_cl_1x = pd.Series(b1_1_raw_curves[cb_lowturn_key]["1x"]["nav_close"], index=d_idx)
    cb_lt_op_1x = pd.Series(b1_1_raw_curves[cb_lowturn_key]["1x"]["nav_open"], index=d_idx)
    cb_lt_cl_2x = pd.Series(b1_1_raw_curves[cb_lowturn_key]["2x"]["nav_close"], index=d_idx)
    cb_lt_op_2x = pd.Series(b1_1_raw_curves[cb_lowturn_key]["2x"]["nav_open"], index=d_idx)

    # 50% 双低月度 Top20 + 50% B1-2c 临期债底/下修博弈（对称零参数哑铃转债组合）
    b12c_cl_1x = pd.Series(b1_2_raw_curves["b1_2c_bond_floor_short_m_top15"]["1x"]["nav_close"], index=d_idx)
    b12c_op_1x = pd.Series(b1_2_raw_curves["b1_2c_bond_floor_short_m_top15"]["1x"]["nav_open"], index=d_idx)
    b12c_cl_2x = pd.Series(b1_2_raw_curves["b1_2c_bond_floor_short_m_top15"]["2x"]["nav_close"], index=d_idx)
    b12c_op_2x = pd.Series(b1_2_raw_curves["b1_2c_bond_floor_short_m_top15"]["2x"]["nav_open"], index=d_idx)

    def _blend_50_50(s1_cl: pd.Series, s1_op: pd.Series, s2_cl: pd.Series, s2_op: pd.Series, cost: float) -> tuple[pd.Series, pd.Series]:
        nav_c = np.ones(len(d_idx), dtype=np.float64)
        nav_o = np.ones(len(d_idx), dtype=np.float64)
        w1, w2 = 0.5, 0.5
        c1, o1 = s1_cl.to_numpy(), s1_op.to_numpy()
        c2, o2 = s2_cl.to_numpy(), s2_op.to_numpy()
        rebal_days = _rebal_indices(days, "monthly")
        pend = False
        for i in range(1, len(d_idx)):
            w1 *= o1[i] / max(c1[i - 1], 1e-12)
            w2 *= o2[i] / max(c2[i - 1], 1e-12)
            tot_o = w1 + w2
            nav_o[i] = tot_o
            if pend:
                trn = abs(w1 - 0.5 * tot_o) / max(tot_o, 1e-12) * 2.0
                tot_after = tot_o * (1.0 - trn * cost)
                w1 = w2 = 0.5 * tot_after
                pend = False
            w1 *= c1[i] / max(o1[i], 1e-12)
            w2 *= c2[i] / max(o2[i], 1e-12)
            nav_c[i] = w1 + w2
            if i in rebal_days:
                pend = True
        return pd.Series(nav_c, index=d_idx), pd.Series(nav_o, index=d_idx)

    cb_barbell_cl_1x, cb_barbell_op_1x = _blend_50_50(cb_lt_cl_1x, cb_lt_op_1x, b12c_cl_1x, b12c_op_1x, ONEWAY_COST_1X)
    cb_barbell_cl_2x, cb_barbell_op_2x = _blend_50_50(cb_lt_cl_2x, cb_lt_op_2x, b12c_cl_2x, b12c_op_2x, ONEWAY_COST_2X)
    b1_2_results["cb_barbell_50dl_50floor"] = _summarize_curve(
        date_strs, cb_barbell_cl_1x.to_numpy(), cb_idx_nav,
        {
            "label": "对称哑铃：50% B1-1 月度双低Top20 + 50% B1-2c 临期债底下修",
            "stress_2x": {
                "metrics_full": _summarize_curve(date_strs, cb_barbell_cl_2x.to_numpy(), cb_idx_nav)["metrics_full"],
                "metrics_is_2018_2021": _summarize_curve(date_strs, cb_barbell_cl_2x.to_numpy(), cb_idx_nav)["metrics_is_2018_2021"],
                "metrics_oos_2022_2026": _summarize_curve(date_strs, cb_barbell_cl_2x.to_numpy(), cb_idx_nav)["metrics_oos_2022_2026"],
            },
        },
    )

    core_specs = [
        ("core_base_repro", "基准核卫（45股/20金/15美/20债 · 重算校验）", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.20, "cb": 0.00}, "main"),
        ("replace_bond_10", "替国债10%（45股/20金/15美/10债/10双低转债）", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.10}, "main"),
        ("replace_bond_15", "替国债15%（45股/20金/15美/5债/15双低转债）", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.05, "cb": 0.15}, "main"),
        ("replace_bond_20", "替国债20%（45股/20金/15美/0债/20双低转债）", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.00, "cb": 0.20}, "main"),
        ("replace_stock_10", "替权益10%（35股/20金/15美/20债/10双低转债）", {"stock": 0.35, "gold": 0.20, "us": 0.15, "bond": 0.20, "cb": 0.10}, "main"),
        ("replace_stock_15", "替权益15%（30股/20金/15美/20债/15双低转债）", {"stock": 0.30, "gold": 0.20, "us": 0.15, "bond": 0.20, "cb": 0.15}, "main"),
        ("replace_stock_20", "替权益20%（25股/20金/15美/20债/20双低转债）", {"stock": 0.25, "gold": 0.20, "us": 0.15, "bond": 0.20, "cb": 0.20}, "main"),
        ("split_5_5_cb10", "股债各替5%（40股/20金/15美/15债/10双低转债）", {"stock": 0.40, "gold": 0.20, "us": 0.15, "bond": 0.15, "cb": 0.10}, "main"),
        ("split_10_10_cb20", "股债各替10%（35股/20金/15美/10债/20双低转债）", {"stock": 0.35, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.20}, "main"),
        # 月度低换手版并入对照
        ("replace_bond_10_monthly", "替国债10%（月度Top20低换手双低）", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.10}, "monthly"),
        ("replace_stock_10_monthly", "替权益10%（月度Top20低换手双低）", {"stock": 0.35, "gold": 0.20, "us": 0.15, "bond": 0.20, "cb": 0.10}, "monthly"),
        ("split_10_10_cb20_monthly", "股债各替10%（月度Top20低换手双低）", {"stock": 0.35, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.20}, "monthly"),
        # 哑铃转债（50%双低+50%债底下修）并入对照
        ("replace_bond_10_barbell", "替国债10%（50%双低+50%临期债底下修）", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.10}, "barbell"),
        ("split_10_10_cb20_barbell", "股债各替10%（50%双低+50%临期债底下修）", {"stock": 0.35, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.20}, "barbell"),
        # 被动中证转债指数对照（拆解 beta vs alpha）
        ("passive_cb_idx_bond10", "被动对照：替国债10%为中证转债000832", {"stock": 0.45, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.10}, "passive"),
        ("passive_cb_idx_split20", "被动对照：股债各替10%为中证转债000832", {"stock": 0.35, "gold": 0.20, "us": 0.15, "bond": 0.10, "cb": 0.20}, "passive"),
    ]

    b1_3_results: dict[str, dict] = {}
    b1_3_navs: dict[str, np.ndarray] = {}
    core_ref_nav = [float(x) for x in bm["core_band_rebal_official"].to_numpy()]

    for key, label, w_dict, src in core_specs:
        if src == "main":
            c_cl1, c_op1, c_cl2, c_op2 = cb_main_cl_1x, cb_main_op_1x, cb_main_cl_2x, cb_main_op_2x
        elif src == "monthly":
            c_cl1, c_op1, c_cl2, c_op2 = cb_lt_cl_1x, cb_lt_op_1x, cb_lt_cl_2x, cb_lt_op_2x
        elif src == "barbell":
            c_cl1, c_op1, c_cl2, c_op2 = cb_barbell_cl_1x, cb_barbell_op_1x, cb_barbell_cl_2x, cb_barbell_op_2x
        else:
            c_cl1, c_op1, c_cl2, c_op2 = bm["cb_idx_cl"], bm["cb_idx_op"], bm["cb_idx_cl"], bm["cb_idx_op"]

        s1 = _simulate_core_with_cb(
            d_idx, bm["five_core_combo"], bm["etf_cl"], bm["etf_op"], c_cl1, c_op1,
            w_dict, band=0.05, cost=CORE_REBAL_COST_1X,
        )
        s2 = _simulate_core_with_cb(
            d_idx, bm["five_core_combo"], bm["etf_cl"], bm["etf_op"], c_cl2, c_op2,
            w_dict, band=0.05, cost=CORE_REBAL_COST_2X,
        )
        r1 = _summarize_curve(
            s1["dates"], s1["nav"], core_ref_nav,
            {
                "label": label,
                "weights": w_dict,
                "cb_source": src,
                "rebal_count": s1["rebal_count"],
                "ann_turnover_twoway": s1["ann_turnover_twoway"],
            },
        )
        r2 = _summarize_curve(s2["dates"], s2["nav"], core_ref_nav)
        r1["stress_2x"] = {
            "metrics_full": r2["metrics_full"],
            "metrics_is_2018_2021": r2["metrics_is_2018_2021"],
            "metrics_oos_2022_2026": r2["metrics_oos_2022_2026"],
        }
        b1_3_results[key] = r1
        b1_3_navs[key] = s1["nav"]

    # Live scan snapshot as of latest trading day
    live_scan = scan_live_cb_double_low(as_of_day=None, top_n=30)

    # Compact curves for charting (weekly sampling + full daily for key curves)
    manifest = json.loads((CB_STD_DIR / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "meta": {
            "task_id": "CB-1_CB-2",
            "title": "B1｜单券可转债「双低轮动 + 下修博弈」实证与实时扫描",
            "generated_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": round((datetime.now(BJ) - t0).total_seconds(), 2),
            "data_cutoff": date_strs[-1],
            "backtest_start": date_strs[0],
            "backtest_end": date_strs[-1],
            "trading_days": len(date_strs),
            "is_window": f"{date_strs[0]} ~ {IS_END}",
            "oos_window": f"{OOS_START} ~ {date_strs[-1]}",
            "rf_annual": RF_ANNUAL,
            "cost_1x_roundtrip": ONEWAY_COST_1X * 2,
            "cost_2x_roundtrip": ONEWAY_COST_2X * 2,
            "exec_convention": "T日收盘出信号，T+1日开盘价成交；强赎公告日T触发T+1日开盘强制退出。",
            "pit_credit_shield": "100%严格PIT：正股ST/*ST（std/name_history）+ 正股<2.0元面值红线 + 正股PIT财报信用雷（std/financials available_at<=T）；绝不用事后静态评级做回测过滤。",
        },
        "data_coverage": manifest["coverage"],
        "calibration_check": manifest["calibration_check"],
        "benchmarks": benchmarks_summary,
        "cb_etf_511380_window_compare": etf_511380_cmp,
        "b1_1_double_low": b1_1_results,
        "b1_2_downward_revision": {
            "event_study": dw_event_study,
            "strategies": b1_2_results,
        },
        "b1_3_core_portfolio_integration": b1_3_results,
        "live_scan": live_scan,
        "curves_daily": {
            "dates": date_strs,
            "csi_cb_000832": [round(float(x), 5) for x in bm["cb_idx_cl"].to_numpy()],
            "bond_511010": [round(float(x), 5) for x in bm["bond_511010"].to_numpy()],
            "hs300_000300": [round(float(x), 5) for x in bm["hs300"].to_numpy()],
            "dl_biweekly_top20_pit": [round(float(x), 5) for x in b1_1_raw_curves["dl_biweekly_top20_pit"]["1x"]["nav_close"]],
            "dl_monthly_top20_pit": [round(float(x), 5) for x in b1_1_raw_curves["dl_monthly_top20_pit"]["1x"]["nav_close"]],
            "dl_biweekly_top10_pit": [round(float(x), 5) for x in b1_1_raw_curves["dl_biweekly_top10_pit"]["1x"]["nav_close"]],
            "b1_2a_put_ambush_m_top12": [round(float(x), 5) for x in b1_2_raw_curves["b1_2a_put_ambush_m_top12"]["1x"]["nav_close"]],
            "core_band_rebal_official": [round(float(x), 5) for x in bm["core_band_rebal_official"].to_numpy()],
            "core_replace_bond_10": [round(float(x), 5) for x in b1_3_navs["replace_bond_10"]],
            "core_replace_stock_10": [round(float(x), 5) for x in b1_3_navs["replace_stock_10"]],
            "core_split_10_10_cb20": [round(float(x), 5) for x in b1_3_navs["split_10_10_cb20"]],
        },
    }

    if save:
        MODEL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_phase2_b1_report() -> dict:
    """带文件 mtime 缓存地读取已落盘的 B1 实证 JSON（供工作台读取）。"""
    mtime = MODEL_JSON_PATH.stat().st_mtime
    if _JSON_CACHE["mtime"] != mtime or _JSON_CACHE["payload"] is None:
        _JSON_CACHE["payload"] = json.loads(MODEL_JSON_PATH.read_text(encoding="utf-8"))
        _JSON_CACHE["mtime"] = mtime
    return _JSON_CACHE["payload"]  # type: ignore[return-value]


if __name__ == "__main__":
    res = build_phase2_b1_report(save=True)
    print(f"Saved {MODEL_JSON_PATH} ({MODEL_JSON_PATH.stat().st_size / 1024:.1f} KB) in {res['meta']['elapsed_seconds']}s")
    print("\n=== Benchmarks (2018-2026) ===")
    for k, v in res["benchmarks"].items():
        m = v["metrics_full"]
        print(f"  {k:26s} CAGR={m['cagr']*100:+6.2f}% Sharpe={m['sharpe']:5.3f} MaxDD={m['max_dd']*100:+6.2f}%")
    print("\n=== B1-1 Double Low (1x / 2x) ===")
    for k, v in res["b1_1_double_low"].items():
        m = v["metrics_full"]
        m2 = v["stress_2x"]["metrics_full"]
        mi = v["metrics_is_2018_2021"]
        mo = v["metrics_oos_2022_2026"]
        print(
            f"  {k:28s} CAGR={m['cagr']*100:+6.2f}% Shp={m['sharpe']:5.3f} DD={m['max_dd']*100:+6.2f}% "
            f"| IS={mi['cagr']*100:+6.2f}% OOS={mo['cagr']*100:+6.2f}% "
            f"| 2x={m2['cagr']*100:+6.2f}%({m2['sharpe']:5.3f}) Turn={v['ann_turnover_twoway']:4.1f}x Exits={v['forced_redeem_exits']}"
        )
    print("\n=== B1-2 Downward Revision Event Study ===")
    print(" ", json.dumps(res["b1_2_downward_revision"]["event_study"], ensure_ascii=False))
    print("=== B1-2 Strategies ===")
    for k, v in res["b1_2_downward_revision"]["strategies"].items():
        m = v["metrics_full"]
        m2 = v["stress_2x"]["metrics_full"]
        mi = v["metrics_is_2018_2021"]
        mo = v["metrics_oos_2022_2026"]
        print(
            f"  {k:30s} CAGR={m['cagr']*100:+6.2f}% Shp={m['sharpe']:5.3f} DD={m['max_dd']*100:+6.2f}% "
            f"| IS={mi['cagr']*100:+6.2f}% OOS={mo['cagr']*100:+6.2f}% "
            f"| 2x={m2['cagr']*100:+6.2f}% Hold={v.get('avg_holdings', 0.0):.1f}"
        )
    print("\n=== B1-3 Core Portfolio Integration (2018-2026) ===")
    for k, v in res["b1_3_core_portfolio_integration"].items():
        m = v["metrics_full"]
        m2 = v["stress_2x"]["metrics_full"]
        mo = v["metrics_oos_2022_2026"]
        print(
            f"  {k:28s} CAGR={m['cagr']*100:+6.2f}% Shp={m['sharpe']:5.3f} DD={m['max_dd']*100:+6.2f}% "
            f"| OOS_Shp={mo['sharpe']:5.3f} 2x_Shp={m2['sharpe']:5.3f} Rebal={v['rebal_count']}"
        )
    print("\n=== Live Scan Summary ===")
    ls = res["live_scan"]
    print("  Temp:", ls["market_temperature"])
    print("  Top30 count:", len(ls["double_low_top30"]), "| Redeem alerts:", len(ls["redeem_red_alerts"]), "| DW watch:", len(ls["downward_revision_watchlist"]), "| Vetoed:", len(ls["credit_veto_excluded"]))
