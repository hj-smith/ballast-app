"""共同过滤（`设计/线2规则_v1.md` §0）。

参数全部可改（`FilterParams`）；每条过滤按固定先后顺序判，第一个不通过的就是这一行的剔除原因，
所以各原因的剔除数相加等于池子大小。风险状态与退市整理期都用 `name_history` 的当日历史：
查不到历史（None）的证券排除并计 `NO_RISK_HISTORY`，不当正常股。

换手率、总市值的历史本期没有；缺失不拦，因此这两条目前不参与判定（参数留着，第 2 期接股本）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invest.modules.data import load_name_history

NO_DAY_BAR = "NO_BAR"                    # 当日池里有这只、但没有行情（停牌 / 未上市 / 已退市）
NOT_MAIN_BOARD = "NOT_MAIN_BOARD"
NO_RISK_HISTORY = "NO_RISK_HISTORY"
RISK_WARNING = "RISK_WARNING"
DELISTING_PERIOD = "DELISTING_PERIOD"
SUSPENDED = "SUSPENDED"
CLOSE_TOO_LOW = "CLOSE_TOO_LOW"
BARS_TOO_FEW = "BARS_TOO_FEW"
VOLATILITY_TOO_HIGH = "VOLATILITY_TOO_HIGH"
AMOUNT_TOO_LOW = "AMOUNT_TOO_LOW"
V_TOO_HIGH = "V_TOO_HIGH"
VOLUME_SHORT_ZERO = "VOLUME_SHORT_ZERO"
LIMIT_DOWN_RECENT = "LIMIT_DOWN_RECENT"
REASONS = (NOT_MAIN_BOARD, NO_RISK_HISTORY, RISK_WARNING, DELISTING_PERIOD, SUSPENDED,
           CLOSE_TOO_LOW, BARS_TOO_FEW, VOLATILITY_TOO_HIGH, AMOUNT_TOO_LOW, V_TOO_HIGH,
           VOLUME_SHORT_ZERO, LIMIT_DOWN_RECENT)


@dataclass(frozen=True)
class FilterParams:
    exchanges: tuple[str, ...] = ("SSE", "SZSE")
    boards: tuple[str, ...] = ("MAIN",)
    instrument_types: tuple[str, ...] = ("STOCK",)
    min_close: float = 2.0
    min_bars: int = 60
    max_annual_volatility: float = 0.80
    min_amount_ma20: float = 50_000_000.0
    max_v_ratio: float = 4.2
    turnover_bounds: tuple[float, float] = (0.005, 0.20)
    min_market_cap: float = 3_000_000_000.0
    min_volume_short: float = 0.0
    limit_down_lookback: int = 5
    exempt_limit_down: bool = False      # 龙回头豁免"最近 5 根不得有跌停"


_NAME_INDEX: dict[str, dict] | None = None


def day_ordinals(dates) -> np.ndarray:
    """交易日序列 → 自 0001-01-01 起的天数（整数比较，比 datetime 快）。"""
    return np.array([day.toordinal() for day in dates], dtype="int64")


def name_index() -> dict[str, dict]:
    """名称与风险警示历史按证券分开存成整数区间（整份 parquet 只读一次）。"""
    global _NAME_INDEX
    if _NAME_INDEX is None:
        frame = load_name_history()
        _NAME_INDEX = {}
        for security_id, group in frame.groupby("security_id", sort=False):
            start = np.array([pd.Timestamp(value).date().toordinal()
                              for value in group["valid_from"]], dtype="int64")
            end = np.array([0 if pd.isna(value) else pd.Timestamp(value).date().toordinal()
                            for value in group["valid_to"]], dtype="int64")
            _NAME_INDEX[security_id] = {
                "start": start, "end": end,
                "risk": group["risk_status"].to_numpy(),
                "delisting": group["delisting_period"].to_numpy(dtype=bool),
            }
    return _NAME_INDEX


def status_on(index: dict[str, dict], security_id: str,
              ordinals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐日风险状态与退市整理期标记；区间左闭右开，口径同 `name_history.risk_status_on`。"""
    risk = np.full(len(ordinals), None, dtype=object)
    delisting = np.full(len(ordinals), None, dtype=object)
    entry = index.get(security_id)
    if entry is None:
        return risk, delisting
    for position in range(len(entry["start"])):
        hit = ordinals >= entry["start"][position]
        if entry["end"][position]:
            hit &= ordinals < entry["end"][position]
        risk[hit] = entry["risk"][position]
        delisting[hit] = bool(entry["delisting"][position])
    return risk, delisting


def check(frame: pd.DataFrame, security: dict, risk: np.ndarray,
          delisting: np.ndarray, params: FilterParams | None = None) -> pd.Series:
    """逐行判共同过滤；通过为 None，不通过写第一个不通过的条目名。"""
    p = params or FilterParams()
    count = len(frame)
    checks: list[tuple[str, np.ndarray]] = []

    def add(key: str, failed):
        checks.append((key, failed if isinstance(failed, np.ndarray)
                       else np.full(count, failed, dtype=bool)))

    volume = frame["volume"]
    add(NOT_MAIN_BOARD, security["exchange"] not in p.exchanges
        or security["board"] not in p.boards
        or security["instrument_type"] not in p.instrument_types)
    add(NO_RISK_HISTORY, risk == None)                                   # noqa: E711
    add(RISK_WARNING, (risk != None) & (risk != "NORMAL"))               # noqa: E711
    add(DELISTING_PERIOD, delisting == True)                             # noqa: E712
    add(SUSPENDED, (frame["close"].isna() | (volume.fillna(0) <= 0)).to_numpy())
    add(CLOSE_TOO_LOW, ~(frame["close"] > p.min_close).to_numpy())
    add(BARS_TOO_FEW, ~(frame["bars_count"] >= p.min_bars).to_numpy())
    add(VOLATILITY_TOO_HIGH, ~(frame["vol20_annual"] <= p.max_annual_volatility).to_numpy())
    add(AMOUNT_TOO_LOW, ~(frame["amount_ma20"] >= p.min_amount_ma20).to_numpy())
    add(V_TOO_HIGH, ~(frame["v_ratio"] <= p.max_v_ratio).to_numpy())
    add(VOLUME_SHORT_ZERO,
        ~(volume.rolling(5, min_periods=5).mean() > p.min_volume_short).to_numpy())
    recent_limit_down = (frame["limit_down_close"].astype("float64")
                         .rolling(p.limit_down_lookback, min_periods=1).max() >= 1.0).to_numpy()
    add(LIMIT_DOWN_RECENT, recent_limit_down if not p.exempt_limit_down
        else np.zeros(count, dtype=bool))

    reason = np.full(count, None, dtype=object)
    undecided = np.ones(count, dtype=bool)
    for key, failed in checks:
        hit = undecided & failed
        reason[hit] = key
        undecided &= ~hit
    return pd.Series(reason, index=frame.index)
