"""八条规则的登记与七条判定（`设计/线2规则_v1.md` §1 趋势突破、§2 缩量回踩支撑、§3 底部首板、
§4 龙回头、§5 价值低吸、§6 海龟通道突破、§7 超跌反转、§8 主升浪；§5 只登记不判定）。

每条规则算一组条件（逐日布尔序列），全部满足才算命中；命中时给出每个条件的实际值与阈值。
参数是规则文档里的可改默认值，存在 `rule_def.params_json` 里；含义变了要换版本号（`@1` → `@2`）。

与源码的差别写在各自版本说明里。两条要记的：
- 涨停一律用交易所**精确涨停价**（`features.up_limit`），不用源码的"涨幅 ≥ 9.5%"近似；
- 底部首板的"底部"是**掌门定义**（120 日下 30% + MA60×1.05），两套源码都没有，待回测检验。

窗口参数（120 日收盘区间、10 日涨停计数、RSI 14、MACD 12/26/9、底背离 6+6）由
`features.FeatureParams` 决定；规则参数里同名的 `bottom_window` / `no_limit_window` 只是登记口径，
改窗口要动 `FeatureParams`（算子名 `range_pos120` / `limit_up_count10` 随之不再对号，同 `ma5` 那样）。

规则自带的过滤口径放在 `Rule.filter_params`（None = 共同过滤默认值），扫描时按规则各算一次；
`value_dip@1` 的状态是 `WAITING_DATA`，扫描时整条跳过并在 `scan_run.excluded_json` 里记一条。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Callable

import pandas as pd

from invest.modules.screening.features import fmt_value
from invest.modules.screening.filters import FilterParams


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    unit: str | None
    threshold: str
    passed: pd.Series
    actual: pd.Series | Callable[[int], str]

    def reason(self, position: int) -> dict:
        actual = (self.actual(position) if callable(self.actual)
                  else fmt_value(self.actual.iloc[position], self.unit))
        return {"condition": self.label, "unit": self.unit, "actual": actual,
                "threshold": self.threshold}


def _cond(key: str, label: str, threshold: str, unit: str | None, passed,
          actual) -> Condition:
    if not isinstance(passed, pd.Series):
        passed = pd.Series(passed)
    if passed.dtype != bool:
        passed = passed.fillna(False).astype(bool)
    return Condition(key=key, label=label, unit=unit, threshold=threshold,
                     passed=passed, actual=actual)


def _ratio(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


# ---------------------------------------------------------------------------
# 1. 趋势突破


TREND_PARAMS = {
    "ma_short": 20, "ma_long": 60,
    "ma_ratio_min": 1.0, "ma_ratio_max": 1.055,
    "ret20_min": 0.03, "ret20_max": 0.30,
    "ret5_min": 0.0, "ret5_max": 0.07, "ret5_floor": -0.08,
    "bias_max": 1.13, "v_min": 1.2, "v_max": 1.8, "p_min": 0.52,
    "h60_floor": -0.03, "v_alt_min": 0.8,
}


def _trend_breakout(frame: pd.DataFrame, p: dict) -> list[Condition]:
    return [
        _cond("close_over_ma20", f"C ≥ MA{p['ma_short']}", "≥ 1.000", "倍",
              frame["close"] >= frame["ma20"], frame["close"] / frame["ma20"]),
        _cond("ma_spread", f"MA{p['ma_short']}/MA{p['ma_long']} 区间",
              f"≥ {p['ma_ratio_min']:.3f} 且 ≤ {p['ma_ratio_max']:.3f}", "倍",
              (frame["ma20"] / frame["ma60"] >= p["ma_ratio_min"])
              & (frame["ma20"] / frame["ma60"] <= p["ma_ratio_max"]),
              frame["ma20"] / frame["ma60"]),
        _cond("ret20", "20 日涨幅", f"≥ {_ratio(p['ret20_min'])} 且 ≤ {_ratio(p['ret20_max'])}",
              "比例",
              frame["ret20"].between(p["ret20_min"], p["ret20_max"]), frame["ret20"]),
        _cond("ret5", "5 日涨幅",
              f"≥ {_ratio(p['ret5_min'])} 且 ≤ {_ratio(p['ret5_max'])}", "比例",
              frame["ret5"].between(p["ret5_min"], p["ret5_max"]), frame["ret5"]),
        _cond("not_limit_up", "当日未涨停收盘", "否", "布尔",
              ~frame["limit_up_close"], frame["limit_up_close"]),
        _cond("bias20", "B = C/MA20", f"≤ {p['bias_max']:.3f}", "倍",
              frame["bias20"] <= p["bias_max"], frame["bias20"]),
        _cond("volume_ratio", "V 量比", f"≥ {p['v_min']:.3f} 且 ≤ {p['v_max']:.3f}", "倍",
              frame["v_ratio"].between(p["v_min"], p["v_max"]), frame["v_ratio"]),
        _cond("p_pos", "P = (C−L)/(H−L)", f"≥ {_ratio(p['p_min'])}", "比例",
              frame["p_pos"] >= p["p_min"], frame["p_pos"]),
        _cond("h60_or_volume", "离 60 日最高价的回撤 / 量能",
              f"H60 < {_ratio(p['h60_floor'])} 或 V ≥ {p['v_alt_min']:.3f}", None,
              (frame["h60"] < p["h60_floor"]) | (frame["v_ratio"] >= p["v_alt_min"]),
              lambda position: (f"H60={fmt_value(frame['h60'].iloc[position], '比例')}，"
                                f"V={fmt_value(frame['v_ratio'].iloc[position], '倍')}")),
    ]


# ---------------------------------------------------------------------------
# 2. 缩量回踩支撑


SUPPORT_PARAMS = {
    "ma_ratio_min": 0.98, "ret10_floor": -0.08,
    "dist_ma20_max": 0.03, "dist_ma60_max": 0.04,
    "v_max": 0.58, "ret1_max": 0.010, "p_min": 0.68,
    "shadow_body_multiple": 1.5, "shadow_span_min": 0.25,
    "flat_body_ratio": 0.2, "flat_p_min": 0.45, "rebound_p_min": 0.5,
}


def _support_pullback(frame: pd.DataFrame, p: dict) -> list[Condition]:
    span = frame["high"] - frame["low"]
    body = (frame["close"] - frame["open"]).abs()
    lower_shadow = frame[["open", "close"]].min(axis=1) - frame["low"]
    near_ma20 = (frame["close"] / frame["ma20"] - 1.0).abs()
    near_ma60 = (frame["close"] / frame["ma60"] - 1.0).abs()
    half_down = (frame["prev_close"] - frame["down_limit"]) / 2.0
    candle = ((frame["close"] >= frame["open"])
              | (frame["p_pos"] >= p["rebound_p_min"])
              | (lower_shadow >= (body * p["shadow_body_multiple"]).combine(
                  span * p["shadow_span_min"], max))
              | ((body <= span * p["flat_body_ratio"]) & (frame["p_pos"] >= p["flat_p_min"])))
    return [
        _cond("ma_spread", "MA20/MA60", f"≥ {p['ma_ratio_min']:.3f}", "倍",
              frame["ma20"] / frame["ma60"] >= p["ma_ratio_min"], frame["ma20"] / frame["ma60"]),
        _cond("ret10", "10 日涨幅", f"> {_ratio(p['ret10_floor'])}", "比例",
              frame["ret10"] > p["ret10_floor"], frame["ret10"]),
        _cond("support_distance", "离 MA20 / MA60 的距离",
              f"≤ {_ratio(p['dist_ma20_max'])} 或 ≤ {_ratio(p['dist_ma60_max'])}", None,
              (near_ma20 <= p["dist_ma20_max"]) | (near_ma60 <= p["dist_ma60_max"]),
              lambda position: (f"|C/MA20−1|={fmt_value(near_ma20.iloc[position], '比例')}，"
                                f"|C/MA60−1|={fmt_value(near_ma60.iloc[position], '比例')}")),
        _cond("volume_ratio", "V 量比", f"≤ {p['v_max']:.3f}", "倍",
              frame["v_ratio"] <= p["v_max"], frame["v_ratio"]),
        _cond("ret1", "当日涨幅", f"≤ {_ratio(p['ret1_max'])}", "比例",
              frame["ret1"] <= p["ret1_max"], frame["ret1"]),
        _cond("p_pos", "P", f"≥ {_ratio(p['p_min'])}", "比例",
              frame["p_pos"] >= p["p_min"], frame["p_pos"]),
        _cond("change_floor", "当日涨跌幅", "跌幅小于当日跌停幅度的一半", "比例",
              frame["close"] > frame["prev_close"] - half_down, frame["chg1"]),
        _cond("pullback_candle", "回踩蜡烛（阳线/平收或长下影或窄实体）",
              "阳线/平收，或 P ≥ 50%，或下影 ≥ max(实体×1.5, 振幅×25%)，"
              "或实体 ≤ 振幅×20% 且 P ≥ 45%", None, candle,
              lambda position: (
                  f"实体={fmt_value(body.iloc[position], '元')}，"
                  f"下影={fmt_value(lower_shadow.iloc[position], '元')}，"
                  f"振幅={fmt_value(span.iloc[position], '元')}，"
                  f"P={fmt_value(frame['p_pos'].iloc[position], '比例')}")),
    ]


# ---------------------------------------------------------------------------
# 6. 海龟通道突破


TURTLE_PARAMS = {"entry_window": 20, "exit_window": 10}


def _turtle_breakout(frame: pd.DataFrame, p: dict) -> list[Condition]:
    window = p["entry_window"]
    prior_high = frame["high"].shift(1).rolling(window, min_periods=window).max()
    return [
        _cond("channel_break", f"C > 此前 {window} 日最高价的最大值（不含当日）",
              f"> 0（严格大于此前 {window} 日最高价）", None,
              frame["close"] > prior_high,
              lambda position: (
                  f"C={fmt_value(frame['close'].iloc[position], '元')}，"
                  f"此前{window}日最高={fmt_value(prior_high.iloc[position], '元')}"
                  f"（{'高出' if frame['close'].iloc[position] > prior_high.iloc[position] else '未高出'} "
                  f"{fmt_value(frame['close'].iloc[position] / prior_high.iloc[position] - 1.0, '比例')}）")),
    ]


# ---------------------------------------------------------------------------
# 8. 主升浪（排除放量滞涨）


MAIN_WAVE_PARAMS = {
    "dist_ma5_max": 0.06, "bias_max": 1.18,
    "ret20_min": 0.26, "ret10_min": 0.10,
    "ret5_min": 0.04, "ret5_max": 0.10,
    "v_min": 1.1, "v_max": 2.7, "v5_min": 1.05, "p_min": 0.55,
    "v_strong": 1.6, "turnover_min": 0.05,
    "stall_v_min": 2.5, "stall_p_max": 0.35, "stall_ret5_max": 0.12,
}


def _main_wave(frame: pd.DataFrame, p: dict) -> list[Condition]:
    stack = ((frame["close"] > frame["ma5"]) & (frame["ma5"] > frame["ma10"])
             & (frame["ma10"] > frame["ma20"]) & (frame["ma20"] > frame["ma60"]))
    stall = ((frame["v_ratio"] >= p["stall_v_min"])
             & ((frame["close"] <= frame["open"]) | (frame["p_pos"] < p["stall_p_max"]))
             & (frame["ret5"] < p["stall_ret5_max"]))
    return [
        _cond("ma_stack", "均线多头排列", "C > MA5 > MA10 > MA20 > MA60", None, stack,
              lambda position: (
                  f"C={fmt_value(frame['close'].iloc[position], '元')}，"
                  f"MA5={fmt_value(frame['ma5'].iloc[position], '元')}，"
                  f"MA10={fmt_value(frame['ma10'].iloc[position], '元')}，"
                  f"MA20={fmt_value(frame['ma20'].iloc[position], '元')}，"
                  f"MA60={fmt_value(frame['ma60'].iloc[position], '元')}")),
        _cond("distance_ma5", "|C/MA5 − 1|", f"≤ {_ratio(p['dist_ma5_max'])}", "比例",
              (frame["close"] / frame["ma5"] - 1.0).abs() <= p["dist_ma5_max"],
              (frame["close"] / frame["ma5"] - 1.0).abs()),
        _cond("bias20", "B = C/MA20", f"≤ {p['bias_max']:.3f}", "倍",
              frame["bias20"] <= p["bias_max"], frame["bias20"]),
        _cond("ret20", "20 日涨幅", f"≥ {_ratio(p['ret20_min'])}", "比例",
              frame["ret20"] >= p["ret20_min"], frame["ret20"]),
        _cond("ret10", "10 日涨幅", f"≥ {_ratio(p['ret10_min'])}", "比例",
              frame["ret10"] >= p["ret10_min"], frame["ret10"]),
        _cond("ret5", "5 日涨幅",
              f"≥ {_ratio(p['ret5_min'])} 且 ≤ {_ratio(p['ret5_max'])}", "比例",
              frame["ret5"].between(p["ret5_min"], p["ret5_max"]), frame["ret5"]),
        _cond("not_limit_up", "当日未涨停收盘", "否", "布尔",
              ~frame["limit_up_close"], frame["limit_up_close"]),
        _cond("volume_ratio", "V 量比", f"≥ {p['v_min']:.3f} 且 ≤ {p['v_max']:.3f}", "倍",
              frame["v_ratio"].between(p["v_min"], p["v_max"]), frame["v_ratio"]),
        _cond("volume_short", "V5 = 5 日均量/20 日均量", f"≥ {p['v5_min']:.3f}", "倍",
              frame["v5_ratio"] >= p["v5_min"], frame["v5_ratio"]),
        _cond("p_pos", "P", f"≥ {_ratio(p['p_min'])}", "比例",
              frame["p_pos"] >= p["p_min"], frame["p_pos"]),
        _cond("volume_strong", "换手 ≥ 5% 或 V ≥ 1.6（换手率本期无数据，按 V 判）",
              f"V ≥ {p['v_strong']:.3f}", "倍",
              frame["v_ratio"] >= p["v_strong"], frame["v_ratio"]),
        _cond("no_volume_stall", "排除放量滞涨",
              f"不成立：V ≥ {p['stall_v_min']:.1f} 且 收阴或 P < "
              f"{_ratio(p['stall_p_max'], 0)} 且 5 日涨幅 < {_ratio(p['stall_ret5_max'], 0)}",
              None, ~stall,
              lambda position: (
                  f"V={fmt_value(frame['v_ratio'].iloc[position], '倍')}，"
                  f"C−O={fmt_value((frame['close'] - frame['open']).iloc[position], '元')}，"
                  f"P={fmt_value(frame['p_pos'].iloc[position], '比例')}，"
                  f"ret5={fmt_value(frame['ret5'].iloc[position], '比例')}")),
    ]


# ---------------------------------------------------------------------------
# 3. 底部首板


BOTTOM_FIRST_PARAMS = {
    "no_limit_window": 10, "bottom_window": 120, "bottom_position_max": 0.30,
    "ma60_tolerance": 1.05,
    "ret5_max": 0.13, "ret20_max": 0.24, "bias_max": 1.14,
    "v_min": 1.2, "v_max": 3.2, "ma20_ma60_max": 1.025,
}


def _bottom_first_limit(frame: pd.DataFrame, p: dict) -> list[Condition]:
    prior_close = frame["close"].shift(1)
    prior_ma60 = frame["ma60"].shift(1)
    prior_ret5 = frame["ret5"].shift(1)
    prior_ret20 = frame["ret20"].shift(1)
    return [
        _cond("limit_up_close", "当日涨停收盘（精确涨停价）", "是", "布尔",
              frame["limit_up_close"], frame["limit_up_close"]),
        _cond("no_recent_limit_up", f"前 {p['no_limit_window']} 个交易日无涨停收盘", "= 0", "次",
              frame["limit_up_count10"] == 0, frame["limit_up_count10"]),
        _cond("bottom_position",
              f"C[t−1] 位于此前 {p['bottom_window']} 日收盘区间的位置（底部为掌门定义）",
              f"≤ {_ratio(p['bottom_position_max'])}", "比例",
              frame["range_pos120"] <= p["bottom_position_max"], frame["range_pos120"]),
        _cond("below_ma60", "C[t−1] 相对 MA60[t−1]", f"≤ {p['ma60_tolerance']:.3f} 倍", "倍",
              prior_close <= prior_ma60 * p["ma60_tolerance"], prior_close / prior_ma60),
        _cond("ret5_prior", "5 日涨幅（t−1）", f"≤ {_ratio(p['ret5_max'])}", "比例",
              prior_ret5 <= p["ret5_max"], prior_ret5),
        _cond("ret20_prior", "20 日涨幅（t−1）", f"≤ {_ratio(p['ret20_max'])}", "比例",
              prior_ret20 <= p["ret20_max"], prior_ret20),
        _cond("bias20", "B = C/MA20", f"≤ {p['bias_max']:.3f}", "倍",
              frame["bias20"] <= p["bias_max"], frame["bias20"]),
        _cond("volume_ratio", "V 量比", f"≥ {p['v_min']:.3f} 且 ≤ {p['v_max']:.3f}", "倍",
              frame["v_ratio"].between(p["v_min"], p["v_max"]), frame["v_ratio"]),
        _cond("ma_spread", "MA20/MA60", f"≤ {p['ma20_ma60_max']:.3f}", "倍",
              frame["ma20"] / frame["ma60"] <= p["ma20_ma60_max"],
              frame["ma20"] / frame["ma60"]),
        _cond("close_over_ma20", "C ≥ MA20", "≥ 1.000", "倍",
              frame["close"] >= frame["ma20"], frame["close"] / frame["ma20"]),
    ]


# ---------------------------------------------------------------------------
# 4. 龙回头


DRAGON_PARAMS = {
    "limit_up_min": 2, "ret1_max": -0.05,
    "dist_ma5_max": 0.04, "dist_ma10_max": 0.05,
    "v_min": 0.7, "v5_min": 0.9, "p_min": 0.90,
}


def _dragon_pullback(frame: pd.DataFrame, p: dict) -> list[Condition]:
    near_ma5 = (frame["close"] / frame["ma5"] - 1.0).abs()
    near_ma10 = (frame["close"] / frame["ma10"] - 1.0).abs()
    return [
        _cond("recent_limit_up", "前 10 个交易日涨停收盘次数",
              f"≥ {p['limit_up_min']} 次", "次",
              frame["limit_up_count10"] >= p["limit_up_min"], frame["limit_up_count10"]),
        _cond("ret1", "当日涨幅", f"≤ {_ratio(p['ret1_max'])}", "比例",
              frame["ret1"] <= p["ret1_max"], frame["ret1"]),
        _cond("near_ma", "靠近 MA5 / MA10",
              f"|C/MA5−1| ≤ {_ratio(p['dist_ma5_max'])} 或 |C/MA10−1| ≤ {_ratio(p['dist_ma10_max'])}",
              None, (near_ma5 <= p["dist_ma5_max"]) | (near_ma10 <= p["dist_ma10_max"]),
              lambda position: (f"|C/MA5−1|={fmt_value(near_ma5.iloc[position], '比例')}，"
                                f"|C/MA10−1|={fmt_value(near_ma10.iloc[position], '比例')}")),
        _cond("volume_ratio", "V 量比", f"≥ {p['v_min']:.3f}", "倍",
              frame["v_ratio"] >= p["v_min"], frame["v_ratio"]),
        _cond("volume_short", "V5 = 5 日均量/20 日均量", f"≥ {p['v5_min']:.3f}", "倍",
              frame["v5_ratio"] >= p["v5_min"], frame["v5_ratio"]),
        _cond("p_pos", "P", f"≥ {_ratio(p['p_min'], 0)}", "比例",
              frame["p_pos"] >= p["p_min"], frame["p_pos"]),
    ]


# ---------------------------------------------------------------------------
# 7. 超跌反转（超跌 + RSI 超卖 + MACD 底背离 + 放量承接，四项同时成立）


OVERSOLD_PARAMS = {
    "ret5_floor": -0.08, "ret10_floor": -0.12, "rsi_oversold": 30.0,
    "v_min": 1.5, "p_min": 0.5,
}


def _oversold_reversal(frame: pd.DataFrame, p: dict) -> list[Condition]:
    return [
        _cond("oversold", "超跌",
              f"ret5 ≤ {_ratio(p['ret5_floor'])} 或 ret10 ≤ {_ratio(p['ret10_floor'])}", None,
              (frame["ret5"] <= p["ret5_floor"]) | (frame["ret10"] <= p["ret10_floor"]),
              lambda position: (f"ret5={fmt_value(frame['ret5'].iloc[position], '比例')}，"
                                f"ret10={fmt_value(frame['ret10'].iloc[position], '比例')}")),
        _cond("rsi_oversold", "最近 3 个交易日 RSI14 的最小值（Wilder）",
              f"≤ {p['rsi_oversold']:.0f}", "点",
              frame["rsi14_min3"] <= p["rsi_oversold"], frame["rsi14_min3"]),
        _cond("macd_divergence", "MACD 底背离（最近 6 根收盘新低、柱不新低）", "是", "布尔",
              frame["macd_divergence"], frame["macd_divergence"]),
        _cond("volume_support", "放量承接",
              f"V ≥ {p['v_min']:.1f} 且 P ≥ {_ratio(p['p_min'], 0)} 且 C ≥ O", None,
              (frame["v_ratio"] >= p["v_min"]) & (frame["p_pos"] >= p["p_min"])
              & (frame["close"] >= frame["open"]),
              lambda position: (f"V={fmt_value(frame['v_ratio'].iloc[position], '倍')}，"
                                f"P={fmt_value(frame['p_pos'].iloc[position], '比例')}，"
                                f"C−O={fmt_value((frame['close'] - frame['open']).iloc[position], '元')}")),
    ]


# ---------------------------------------------------------------------------
# 5. 价值低吸（只登记；线 1 估值序列接上前不运行）


VALUE_DIP_PARAMS = {
    "lookback_years": 5, "min_history_years": 3, "quantile_max": 0.20,
    "l60_floor": -0.12, "ret3_floor": -0.05,
    "v_min": 1.5, "turnover_min": 0.015, "rsi_oversold": 30.0,
}


def _value_dip(frame: pd.DataFrame, p: dict) -> list[Condition]:
    """本期不判定：给一条恒不通过的条件，实际值写明原因（扫描时整条跳过）。"""
    return [_cond("waiting_data", "状态 WAITING_DATA：等线 1 财报与估值序列", "不参与判定",
                  None, pd.Series(False, index=frame.index, dtype=bool),
                  lambda position: "状态 WAITING_DATA，等线 1 估值序列")]


# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    rule_id: str
    version: int
    description: str
    params: dict
    build: Callable[[pd.DataFrame, dict], list[Condition]]
    status: str = "ACTIVE"
    filter_params: FilterParams | None = None          # 规则自带过滤口径（None = 共同过滤默认值）

    @property
    def params_json(self) -> str:
        return json.dumps(self.params, sort_keys=True, ensure_ascii=False)

    @property
    def rule_hash(self) -> str:
        payload = {"rule_id": self.rule_id, "version": self.version, "params": self.params,
                   "conditions": self.description}
        if self.filter_params is not None:              # 自带过滤口径也是规则含义的一部分
            payload["filter_params"] = asdict(self.filter_params)
        return hashlib.sha1(json.dumps(payload, sort_keys=True,
                                       ensure_ascii=False).encode("utf-8")).hexdigest()


RULES = {rule.rule_id: rule for rule in (
    Rule("trend_breakout@1", 1, "趋势突破：C≥MA20、MA20/MA60≤1.055、20 日涨幅 3%~30%、"
         "5 日涨幅 0%~7%、未涨停、B≤1.13、V 1.2~1.8、P≥0.52、（H60<-3% 或 V≥0.8）",
         TREND_PARAMS, _trend_breakout),
    Rule("support_pullback@1", 1, "缩量回踩支撑：MA20≥0.98×MA60、10 日涨幅>-8%、贴近 MA20/MA60、"
         "V≤0.58、当日涨幅≤1%、P≥0.68、跌幅小于跌停幅度一半、回踩蜡烛",
         SUPPORT_PARAMS, _support_pullback),
    Rule("turtle_breakout@1", 1, "海龟通道突破：C 严格大于此前 20 日最高价的最大值（不含当日）；"
         "退出为 C 小于此前 10 日最低价的最小值（规则自带，不参与命中）",
         TURTLE_PARAMS, _turtle_breakout),
    Rule("main_wave@1", 1, "主升浪：C>MA5>MA10>MA20>MA60、|C/MA5−1|≤6%、B≤1.18、"
         "20 日涨幅≥26%、10 日≥10%、5 日 4%~10%、未涨停、V 1.1~2.7、V5≥1.05、P≥0.55、"
         "V≥1.6；排除放量滞涨",
         MAIN_WAVE_PARAMS, _main_wave),
    Rule("bottom_first_limit@1", 1, "底部首板：t 日涨停收盘且前 10 个交易日无涨停；底部（掌门定义，"
         "待回测检验）为 C[t−1] 位于此前 120 日收盘区间下 30% 且 C[t−1]≤MA60[t−1]×1.05；"
         "不过热：ret5[t−1]≤13%、ret20[t−1]≤24%、B≤1.14、V 1.2~3.2、MA20/MA60≤1.025、C≥MA20",
         BOTTOM_FIRST_PARAMS, _bottom_first_limit),
    Rule("dragon_pullback@1", 1, "龙回头：前 10 个交易日涨停收盘 ≥ 2 次、ret1≤−5%、贴近 MA5（≤4%）"
         "或 MA10（≤5%）、V≥0.7、V5≥0.9、P≥0.90；自带过滤口径豁免\"最近 5 根不得有跌停\"，"
         "其余共同过滤照常",
         DRAGON_PARAMS, _dragon_pullback, filter_params=FilterParams(exempt_limit_down=True)),
    Rule("oversold_reversal@1", 1, "超跌反转：超跌（ret5≤−8% 或 ret10≤−12%）、最近 3 日 RSI14 最小值"
         "（Wilder）≤30、MACD 底背离（6+6 根）、放量承接（V≥1.5 且 P≥0.5 且 C≥O）四项同时成立；"
         "新版本，非源码原样",
         OVERSOLD_PARAMS, _oversold_reversal),
    Rule("value_dip@1", 1, "价值低吸：PE(TTM) 处于自身过去 5 年日度序列 ≤20% 分位（银行保险用 PB）、"
         "L60≤−12%、ret3>−5%、V≥1.5 或换手≥1.5%、反转迹象。状态 WAITING_DATA：等线 1 财报与估值"
         "序列，本期不实现判定，扫描时整条跳过并在 run 里记明原因",
         VALUE_DIP_PARAMS, _value_dip, status="WAITING_DATA"),
)}


def get(rule_id: str) -> Rule:
    if rule_id not in RULES:
        raise KeyError(f"没有规则 {rule_id}；本卡已实现：{'、'.join(sorted(RULES))}")
    return RULES[rule_id]


def evaluate(rule: Rule, frame: pd.DataFrame) -> tuple[pd.Series, list[Condition]]:
    """逐日判定：返回（命中序列, 条件表）。"""
    conditions = rule.build(frame, rule.params)
    hit = pd.Series(True, index=frame.index, dtype=bool)
    for condition in conditions:
        hit &= condition.passed
    return hit, conditions


def reasons_at(conditions: list[Condition], position: int) -> list[dict]:
    """命中行的命中原因：每个条件的实际值与阈值。"""
    return [condition.reason(position) for condition in conditions]
