"""共同算子（`设计/线2规则_v1.md` §0）。

口径：
- 全部只用截至交易日 t 收盘的**原价**日线，t 收盘后算出；不需要 t 之后的任何 K 线。
- `MAn`、`B`、`P`、`H60`、`L60`、`V`、`V5`、波动、成交额都按原价 / 原始成交量算。
- `retN` 用**后复权价**：由原价日线 + 公司行动表在逐除权日按交易所参考价口径求 `price_k`，
  再累乘成复权因子；不用新浪后复权因子。复权因子只在本函数内部用来算收益，复权价的**水平**
  依赖窗口起点，所以不作为特征对外（对外只有 retN，跨窗口不变）。
- `V`、`V5` 历史不足 20 根有效量（成交量 > 0）时记缺失，不置 1。
- 涨跌停用交易所精确价：前收 × (1 ± 限幅) 按申报价位（tick）四舍五入；前收在除权日用除权
  参考价（按 tick 取整后的公布价）。限幅由 `ledger.rules.limit_band` 按板块、ST、日期给出。
- 缺失一律 None（DataFrame 里是 NaN），不用 0 代替。

SCR-2 追加的算子（`设计/线2规则_v1.md` §0、§3、§4、§7）：
- `rsi14` 用 **Wilder 平滑**：种子是前 14 个变化量的简单均值，之后按 α = 1/14 递推（标准口径；
  源码 llm_trade 用简单滚动均值，两种口径的差值在例子 2 打印）。
- `macd_dif` / `macd_dea` / `macd_hist`：EMA12 − EMA26，DEA = EMA9(DIF)，柱 = 2 × (DIF − DEA)；
  EMA 以**输入窗口第一根**为种子（`adjust=False`），起算点固定故可复现。扫描窗口固定热身 400
  自然日（约 250 根），种子权重按 (1−α)^n 衰减，EMA26 在 250 根后小于 1e-8，与"从上市第一根
  起算"的稳态值相同到浮点精度以下。
- `macd_divergence`：最近 w 根收盘最小值 < 此前 w 根收盘最小值，且最近 w 根柱最小值 > 此前
  w 根柱最小值（w = 6，源码定义）；两边都不要求同一天、不要求柱为负。
- `limit_up_count10`：截至 t−1 的最近 10 个交易日里涨停收盘的次数，按每天**精确涨停价**判，
  不用"涨幅 ≥ 9.5%"近似。
- `range_pos120`：C[t−1] 在此前 120 个交易日（t−120 … t−1）收盘区间里的位置；**不含 t**，
  区间上下相等时记 0.5。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from invest.modules.data import (
    DAILY_ROOT,
    load_corporate_actions,
    reference_price,
)
from invest.modules.ledger import load_seed
from invest.platform.calendar import trading_days_between
from invest.platform.runtime.paths import SEED_ROOT

BAR_COLUMNS = ["security_id", "trading_date", "open", "high", "low", "close", "volume", "amount"]
# 公司行动多源并存时只用一个来源，避免同一次派息被算两遍：新浪 > 巨潮 > 东财。
ACTION_SOURCE_PRIORITY = ("sina", "cninfo", "eastmoney")
PRICE_SCALE = 1000          # 价格按 0.001 元取整成整数，避免浮点边界把半价取整算错

FEATURE_UNITS = {
    "open": "元", "high": "元", "low": "元", "close": "元", "volume": "股", "amount": "元",
    "prev_close": "元", "chg1": "比例",
    "ma5": "元", "ma10": "元", "ma20": "元", "ma60": "元",
    "ret1": "比例", "ret3": "比例", "ret5": "比例", "ret10": "比例", "ret20": "比例",
    "v_ratio": "倍", "v5_ratio": "倍", "p_pos": "比例", "bias20": "倍",
    "h60": "比例", "l60": "比例", "vol20_annual": "比例", "amount_ma20": "元",
    "vma5": "股", "up_limit": "元", "down_limit": "元", "limit_up_close": "布尔",
    "limit_down_close": "布尔", "bars_count": "根",
    "rsi14": "点", "rsi14_min3": "点", "macd_dif": "元", "macd_dea": "元", "macd_hist": "元",
    "macd_divergence": "布尔", "limit_up_count10": "次", "range_pos120": "比例",
}
FEATURE_COLUMNS = list(FEATURE_UNITS)


@dataclass(frozen=True)
class FeatureParams:
    """算子参数（规则文档 §0 的默认值；改参数不改口径）。"""
    ma_windows: tuple[int, ...] = (5, 10, 20, 60)
    ret_windows: tuple[int, ...] = (1, 3, 5, 10, 20)
    volume_window: int = 20
    volume_short_window: int = 5
    range_window: int = 60
    volatility_window: int = 20
    amount_window: int = 20
    trading_days_per_year: int = 252
    rsi_window: int = 14
    rsi_min_window: int = 3
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    divergence_window: int = 6
    limit_up_window: int = 10
    bottom_range_window: int = 120


def fmt_value(value, unit: str | None) -> str:
    """按单位把数值写成文字；缺失写"缺失"。"""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
        return "缺失"
    if unit == "比例":
        return f"{float(value) * 100:.2f}%"
    if unit == "元":
        return f"{float(value):.3f}元"
    if unit == "倍":
        return f"{float(value):.3f}倍"
    if unit == "股":
        return f"{float(value):.0f}股"
    if unit == "根":
        return f"{int(value)}根"
    if unit == "次":
        return f"{int(round(float(value)))}次"
    if unit == "点":
        return f"{float(value):.2f}点"
    if unit == "布尔":
        return "是" if bool(value) else "否"
    return f"{value}"


# ---------------------------------------------------------------------------
# 读数据


def load_bars(start: date, end: date, security_ids: set[str] | None = None) -> pd.DataFrame:
    """从 std 一次读 [start, end] 的日线（可只取给定证券），按证券、交易日升序。"""
    paths = [DAILY_ROOT / f"year={year}" / "part-000.parquet"
             for year in range(start.year, end.year + 1)]
    # 只取部分证券时让 pyarrow 在读文件时就过滤，不把全市场整年读进内存（模拟交易页从 3 秒降下来）。
    if security_ids is not None and not security_ids:
        return pd.DataFrame(columns=BAR_COLUMNS)
    filters = None if security_ids is None else [("security_id", "in", sorted(security_ids))]
    frames = [pd.read_parquet(path, columns=BAR_COLUMNS, filters=filters) for path in paths if path.exists()]
    frame = pd.concat(frames, ignore_index=True)
    frame["trading_date"] = pd.to_datetime(frame["trading_date"]).dt.date
    keep = (frame["trading_date"] >= start) & (frame["trading_date"] <= end)
    if security_ids is not None:
        keep &= frame["security_id"].isin(security_ids)
    return (frame[keep].sort_values(["security_id", "trading_date"]).reset_index(drop=True))


def load_actions(start: date, end: date) -> dict[str, pd.DataFrame]:
    """公司行动按证券分表：同一除权日的同类型行动只留优先级最高的来源。"""
    frame = load_corporate_actions(start=start, end=end)
    frame = frame[frame["ex_date"].notna()].copy()
    priority = {source: rank for rank, source in enumerate(ACTION_SOURCE_PRIORITY)}
    frame["_priority"] = frame["source"].map(priority).fillna(len(priority))
    frame = frame.sort_values(["security_id", "ex_date", "action_type", "_priority"])
    frame = frame.drop_duplicates(["security_id", "ex_date", "action_type"], keep="first")
    return {security_id: group.reset_index(drop=True)
            for security_id, group in frame.groupby("security_id", sort=False)}


# ---------------------------------------------------------------------------
# 限幅与申报价位（带缓存：同一天同一风险状态只查一次种子）


class LimitTable:
    def __init__(self, rules=None):
        self.rules = rules or load_seed(SEED_ROOT / "A股交易规则种子.csv")
        self._limits: dict[tuple, dict] = {}

    def limits(self, exchange: str, board: str, instrument_type: str, risk_status: str,
               day: date, limit_20pct: bool, listing_session: int | None) -> dict:
        key = (exchange, board, instrument_type, risk_status, day, limit_20pct,
               listing_session)
        if key not in self._limits:
            band = self.rules.limit_band(exchange, board, instrument_type, risk_status, day,
                                        listing_session, limit_20pct=limit_20pct)
            quantity = self.rules.quantity_rule(exchange, board, instrument_type, day)
            if band["status"] == "LIMITED" and quantity is not None:
                tick = int(round(float(quantity["price_tick"]) * PRICE_SCALE))
                self._limits[key] = {
                    "status": "LIMITED", "rule_id": band["rule_id"], "tick": tick,
                    "up": band["up_ratio"].as_integer_ratio(),
                    "down": band["down_ratio"].as_integer_ratio(),
                }
            else:
                self._limits[key] = {"status": band["status"], "rule_id": band["rule_id"],
                                     "tick": None, "up": None, "down": None}
        return self._limits[key]


def _rounded_limit(mills: int, num: int, den: int, tick: int) -> int:
    """mills × (1 ± num/den) 按 tick 四舍五入后的价格（单位同 mills）。"""
    numerator = 2 * mills * (den + num) + den * tick
    denominator = 2 * den * tick
    return (numerator // denominator) * tick


# ---------------------------------------------------------------------------
# 算子


def ex_date_factors(dates: list[date], closes: np.ndarray,
                    actions: pd.DataFrame | None) -> list[dict]:
    """逐除权日算 price_k 与除权参考价（交易所口径）；窗口第一根之前除权的跳过。"""
    factors: list[dict] = []
    if actions is None or actions.empty:
        return factors
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    for ex_date, group in actions.groupby("ex_date", sort=True):
        ex_day = pd.Timestamp(ex_date).date()
        position = int(index.searchsorted(pd.Timestamp(ex_day)))
        if position >= len(dates) or position == 0:
            continue
        pre_close = float(closes[position - 1])
        cash = _sum_of(group, "CASH_DIVIDEND", "cash_per_share")
        bonus = _sum_of(group, "BONUS_SHARE", "ratio_per_share")
        transfer = _sum_of(group, "TRANSFER_SHARE", "ratio_per_share")
        rights_ratio = _sum_of(group, "RIGHTS", "ratio_per_share")
        rights_prices = group.loc[group["action_type"] == "RIGHTS", "rights_price"].dropna()
        rights_price = float(rights_prices.iloc[0]) if len(rights_prices) else None
        reference, price_k = reference_price(pre_close, cash, bonus, transfer,
                                            rights_ratio, rights_price)
        factors.append({"position": position, "ex_date": ex_day, "pre_close": pre_close,
                        "cash": cash, "bonus": bonus, "transfer": transfer,
                        "rights_ratio": rights_ratio, "rights_price": rights_price,
                        "reference": reference, "price_k": price_k})
    return factors


def _adjustment(dates: list[date], closes: np.ndarray,
                actions: pd.DataFrame | None) -> tuple[np.ndarray, dict[int, float]]:
    """逐除权日的 price_k 累乘出复权因子；返回（因子, 除权日位置 → 取整后的除权参考价）。"""
    steps = np.ones(len(dates))
    refs: dict[int, float] = {}
    for item in ex_date_factors(dates, closes, actions):
        steps[item["position"]] *= item["price_k"]
        refs[item["position"]] = round(item["reference"], 2)
    return np.cumprod(steps), refs


def _sum_of(group: pd.DataFrame, action_type: str, column: str) -> float:
    rows = group.loc[group["action_type"] == action_type, column]
    return 0.0 if rows.empty or rows.isna().all() else float(rows.fillna(0.0).sum())


def _wilder_rsi(closes: np.ndarray, window: int) -> np.ndarray:
    """Wilder RSI：第 window 根用前 window 个变化量的简单均值做种子，其后 α = 1/window 递推。"""
    rsi = np.full(len(closes), np.nan)
    if len(closes) <= window:
        return rsi
    change = np.diff(closes)
    gain = np.where(change > 0.0, change, 0.0)
    loss = np.where(change < 0.0, -change, 0.0)
    avg_gain = float(gain[:window].mean())
    avg_loss = float(loss[:window].mean())
    for position in range(window, len(closes)):
        if position > window:
            avg_gain = (avg_gain * (window - 1) + gain[position - 1]) / window
            avg_loss = (avg_loss * (window - 1) + loss[position - 1]) / window
        rsi[position] = 100.0 if avg_loss == 0.0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return rsi


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    """EMA：以输入第一根为种子（adjust=False），起算点固定故可复现。"""
    return pd.Series(values).ewm(span=span, adjust=False).mean().to_numpy()


def _macd(closes: np.ndarray, fast: int, slow: int,
          signal: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dif = _ema(closes, fast) - _ema(closes, slow)
    dea = _ema(dif, signal)
    return dif, dea, 2.0 * (dif - dea)


def _macd_divergence(closes: np.ndarray, hist: np.ndarray, window: int) -> pd.Series:
    """MACD 底背离（源码定义）：最近 window 根收盘最小值创新低、柱最小值不创新低。"""
    close_series = pd.Series(closes)
    hist_series = pd.Series(hist)
    recent_close = close_series.rolling(window, min_periods=window).min()
    prior_close = close_series.shift(window).rolling(window, min_periods=window).min()
    recent_hist = hist_series.rolling(window, min_periods=window).min()
    prior_hist = hist_series.shift(window).rolling(window, min_periods=window).min()
    return (recent_close < prior_close) & (recent_hist > prior_hist)


def _listing_sessions(security: dict, day: date) -> int | None:
    """上市第几个交易日（只有上市 45 个自然日内才查日历，其余给 None）。"""
    list_date = security.get("list_date")
    if list_date is None or pd.isna(list_date):
        return None
    list_date = pd.Timestamp(list_date).date()
    if (day - list_date).days > 45:
        return None
    return len(trading_days_between(security["exchange"], list_date, day))


def build_features(bars: pd.DataFrame, actions: pd.DataFrame | None, security: dict,
                   limit_table: LimitTable, risk_status: np.ndarray | None = None,
                   params: FeatureParams | None = None) -> pd.DataFrame:
    """一只证券的逐日特征表（含 t 当日）。bars 必须按交易日升序、只含该证券。

    `risk_status` 是逐日风险警示状态（`filters.status_on` 给出），用来定当日限幅；缺历史请传 None
    元素，不要拿主数据当前状态回填。
    """
    p = params or FeatureParams()
    frame = bars.reset_index(drop=True).copy()
    dates = list(frame["trading_date"])
    closes = frame["close"].to_numpy(dtype="float64")
    count = len(frame)

    factor, refs = _adjustment(dates, closes, actions)
    adjusted = pd.Series(closes * factor)
    for window in p.ma_windows:
        frame[f"ma{window}"] = frame["close"].rolling(window, min_periods=window).mean()
    for window in p.ret_windows:
        frame[f"ret{window}"] = adjusted / adjusted.shift(window) - 1.0

    volume = frame["volume"].astype("float64")
    valid_volume = volume.where(volume > 0)
    vma_long = valid_volume.rolling(p.volume_window, min_periods=p.volume_window).mean()
    vma_short = valid_volume.rolling(p.volume_short_window,
                                     min_periods=p.volume_short_window).mean()
    frame["vma5"] = vma_short
    frame["v_ratio"] = volume / vma_long
    frame["v5_ratio"] = vma_short / vma_long

    span = frame["high"] - frame["low"]
    p_pos = (frame["close"] - frame["low"]) / span
    p_pos[span == 0.0] = 0.5
    frame["p_pos"] = p_pos
    frame["bias20"] = frame["close"] / frame["ma20"]
    frame["h60"] = frame["close"] / frame["high"].rolling(
        p.range_window, min_periods=p.range_window).max() - 1.0
    frame["l60"] = frame["close"] / frame["low"].rolling(
        p.range_window, min_periods=p.range_window).min() - 1.0
    daily_return = adjusted.pct_change()
    frame["vol20_annual"] = daily_return.rolling(
        p.volatility_window, min_periods=p.volatility_window).std() * np.sqrt(
        p.trading_days_per_year)
    frame["amount_ma20"] = frame["amount"].rolling(
        p.amount_window, min_periods=p.amount_window).mean()
    frame["bars_count"] = frame["close"].notna().cumsum()

    previous = np.full(count, np.nan)
    if count > 1:
        previous[1:] = closes[:-1]
    for position_index, reference in refs.items():
        previous[position_index] = reference
    frame["prev_close"] = previous
    with np.errstate(invalid="ignore", divide="ignore"):
        frame["chg1"] = frame["close"] / frame["prev_close"] - 1.0

    up_limit = np.full(count, np.nan)
    down_limit = np.full(count, np.nan)
    risk = (np.asarray(risk_status, dtype=object) if risk_status is not None
            else np.full(count, "NORMAL", dtype=object))
    list_date = security.get("list_date")
    list_date = None if list_date is None or pd.isna(list_date) else pd.Timestamp(list_date)
    limit_twenty = security.get("limit_20pct")
    limit_twenty = False if limit_twenty is None or pd.isna(limit_twenty) else bool(limit_twenty)
    for row in range(count):
        if np.isnan(previous[row]):
            continue
        if list_date is not None and (dates[row] - list_date.date()).days <= 45:
            listing_session = _listing_sessions(security, dates[row])
        else:
            listing_session = None
        limit = limit_table.limits(
            security["exchange"], security["board"], security["instrument_type"],
            risk[row], dates[row], limit_twenty, listing_session)
        if limit["status"] != "LIMITED":
            continue
        tick = limit["tick"]
        mills = int(round(previous[row] * PRICE_SCALE))
        up_num, up_den = limit["up"]
        down_num, down_den = limit["down"]
        up = max(mills + tick, _rounded_limit(mills, up_num, up_den, tick))
        down = max(tick, min(mills - tick, _rounded_limit(mills, -down_num, down_den, tick)))
        up_limit[row] = up / PRICE_SCALE
        down_limit[row] = down / PRICE_SCALE
    frame["up_limit"] = up_limit
    frame["down_limit"] = down_limit
    close_mills = np.rint(frame["close"].to_numpy(dtype="float64") * PRICE_SCALE)
    frame["limit_up_close"] = close_mills >= np.rint(up_limit * PRICE_SCALE)
    frame["limit_down_close"] = close_mills <= np.rint(down_limit * PRICE_SCALE)
    frame.loc[np.isnan(up_limit), "limit_up_close"] = False
    frame.loc[np.isnan(down_limit), "limit_down_close"] = False

    rsi = _wilder_rsi(closes, p.rsi_window)
    frame["rsi14"] = rsi
    frame["rsi14_min3"] = pd.Series(rsi).rolling(
        p.rsi_min_window, min_periods=p.rsi_min_window).min().to_numpy()
    dif, dea, hist = _macd(closes, p.macd_fast, p.macd_slow, p.macd_signal)
    frame["macd_dif"] = dif
    frame["macd_dea"] = dea
    frame["macd_hist"] = hist
    frame["macd_divergence"] = _macd_divergence(closes, hist, p.divergence_window)
    lag_close = frame["close"].shift(1)
    low_window = lag_close.rolling(p.bottom_range_window,
                                   min_periods=p.bottom_range_window).min()
    high_window = lag_close.rolling(p.bottom_range_window,
                                    min_periods=p.bottom_range_window).max()
    span_window = high_window - low_window
    range_position = (lag_close - low_window) / span_window
    range_position[span_window == 0.0] = 0.5
    frame["range_pos120"] = range_position
    prior_limit = frame["limit_up_close"].astype("float64").shift(1)
    frame["limit_up_count10"] = prior_limit.rolling(
        p.limit_up_window, min_periods=p.limit_up_window).sum()

    keep = ["trading_date", *FEATURE_COLUMNS]
    return frame[keep].reset_index(drop=True)


def snapshot(row: pd.Series, asof: date) -> dict:
    """一行特征 → 带单位与 asof 的快照（磁盘上存 JSON 用）。"""
    features = {}
    for column in FEATURE_COLUMNS:
        value = row[column]
        if isinstance(value, (np.bool_, bool)):
            value = bool(value)
        elif isinstance(value, (np.integer, int)):
            value = int(value)
        elif value is not None and not isinstance(value, str):
            value = None if pd.isna(value) else float(value)
        features[column] = {"value": value, "unit": FEATURE_UNITS[column]}
    return {"asof": asof.isoformat(), "features": features}
