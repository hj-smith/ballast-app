"""前向模拟交易引擎，按配置目录同步可撮合的方案，保留各独立选股盘。

独立表族 `port_paper_*` 存于 `业务.sqlite`（与旧短线 `strategy_*` 表族完全解耦）：
- port_paper_account : 模拟账户定义与最新资金/推进状态
- port_paper_position: 当前持仓明细（按收盘价逐日重估）
- port_paper_order   : 挂单队列（盘后生成，次一交易日开盘撮合）
- port_paper_fill    : 历史成交与真实交易费用明细
- port_paper_nav     : 逐日净值曲线（含单位净值）

真实 A 股撮合规则：
- 整手约束：主板/创业板/ETF 按 100 股（份）整手，科创板 688 开头 200 股起（超出 200 股按 1 股递增）；
- 撮合顺序：开盘价撮合，先卖后买；停牌/无成交、一字/开盘涨停不买、一字/开盘跌停不卖，只顺延被阻塞的那只证券并写明原因；
- 成交状态：足额 FILLED；资金或持仓不足只成交一部分记 PARTIAL（`filled_qty` 为已成股数，余量原因写进 reason），不再标成 FILLED；
- 交易费用：前向模拟盘按“券商免五比例”计费——股票买 0.03%（佣金+过户费）、卖 0.08%（0.05% 印花税 + 0.03% 佣金），ETF 买卖各 0.02%（免印花税）；
  另同时计算 11 年回测含滑点口径（买 0.12% / 卖 0.23%）与传统“单笔最低 5 元佣金”差额供透明对照；
- 除权除息与 ETF 拆分：除权日按前一日收盘持仓，送转股与 ETF 拆分份额当日入账、参考价除权；现金分红先计入在途应收（`receivable_cash`，计入总净值但不可买股），到 `pay_date` 才转入可用现金；
- 调仓触发：到达周期交易日数（如 10/15/20 交易日）或偏离带策略任一大类偏离目标权重 ≥ band_threshold（如 ±5%）；
  主锚组合对股票仓做小资金浓缩 + 第二轮余款逐手补齐，保持股票实买接近 45% 目标且现金 ≤ 2%；
- 日结口径：目标交易日必须已过收盘时点且全市场闭市日线已落盘（收盘后抓取的有效行情 ≥ 1000 行），否则返回 NO_MARKET_DATA，不撮合、不写净值；
  已收盘但漏跑的交易日按日历顺序逐日补算，每个信号日只用该日及之前的数据（历史重放不读未来）。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import math
from itertools import groupby
from math import isfinite
from numbers import Real
from decimal import Decimal
import importlib.util
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable

import duckdb
import pandas as pd

from invest.modules.allocation import engine as alloc_engine
from invest.modules.allocation.lots import domestic_qty, sell_qty as domestic_sell_qty
from invest.modules.data.etf_premium import CROSS_BORDER_ETFS
from invest.modules.data.index_bars import load_index_daily
from invest.modules.screening import alpha_rules
from invest.modules.simulation.opening_auction import execution_review, reference_auction as _reference_auction, trade_amount
from invest.modules.simulation.paper_premium import fill_review, premium_review, split_events, split_factor, split_quantity
from invest.platform.calendar.trading_calendar import (
    is_trading_day,
    next_trading_day,
    session_close_utc,
    trading_days_between,
)
from invest.platform.runtime import paths

BJ = timezone(timedelta(hours=8))
ADAPTIVE_ML_SNAPSHOT_PATH = Path(alpha_rules.__file__).resolve().parent / "adaptive_ml_snapshot.json"

DEFAULT_OPENING_CASH = 1_000_000.0
STOCK_BUY_FEE_RATE = 0.0003      # 前向模拟盘免五比例：0.03% 佣金 + 过户费
STOCK_SELL_FEE_RATE = 0.0008     # 前向模拟盘免五比例：0.05% 印花税 + 0.03% 佣金
ETF_FEE_RATE = 0.0002            # 前向模拟盘免五比例：ETF 买卖各 0.02%（免印花税）
BACKTEST_BUY_FEE_RATE = 0.0012   # 11 年回测含滑点参考口径：买入 0.12%
BACKTEST_SELL_FEE_RATE = 0.0023  # 11 年回测含滑点参考口径：卖出 0.23%
MIN_COMMISSION = 5.0             # 传统券商单笔最低佣金 5 元对照口径（用于量化差异）
NN_STALE_TRADING_DAYS = 30       # 神经篮子超过 30 个交易日无新推理即提示停盘观察

_STATIC_CLASS_WEIGHTS: dict[str, dict[str, float]] = {
    "online_adaptive_allweather": {"STOCK": 0.45, "GOLD": 0.17, "US_EQ": 0.18, "BOND": 0.20},
    "dividend_global_fortress": {"STOCK": 0.50, "GOLD": 0.20, "US_EQ": 0.20, "BOND": 0.10},
    "core_band_rebal": {"STOCK": 0.45, "GOLD": 0.20, "US_EQ": 0.15, "BOND": 0.20},
    "core_balanced": {"STOCK": 0.45, "GOLD": 0.20, "US_EQ": 0.15, "BOND": 0.20},
    "core_aggressive": {"STOCK": 0.55, "GOLD": 0.20, "US_EQ": 0.15, "BOND": 0.10},
    "quadrant_permanent": {"CN_DIV": 0.25, "GOLD": 0.25, "US_EQ": 0.25, "BOND": 0.25},
    "dual_core_nn_balanced": {"STOCK": 0.45, "GOLD": 0.20, "US_EQ": 0.15, "BOND": 0.20},
}

FIVE_CORE_RULE_IDS = (
    "lowvol_cash_large@1",
    "lowturn_fcf_dividend@1",
    "dividend_lowvol_hold@1",
    "gross_quality_accrual@1",
    "fscore_deep_value@1",
)

_ESTABLISHED_PORTFOLIOS: tuple[dict, ...] = (
    # 最优先：20.8 年双长老盲审新方案实盘前瞻模拟盘（3 个）
    {
        "account_id": "PORT:p_vm30_allweather",
        "name": "极简波动率管理全天候·P-VM30（20.8年双审主力）",
        "category": "20.8年双审主力",
        "strategy_kind": "allocation",
        "strategy_ref": "p_vm30_allweather",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:lvbap30_adaptive",
        "name": "时代自适应全天候 2.0·LVBAP-30（低回撤旗舰）",
        "category": "20.8年双审旗舰",
        "strategy_kind": "allocation",
        "strategy_ref": "lvbap30_adaptive",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:p_vm30_allsec30",
        "name": "波管全天候 × 全行业四维30股（P-VM30×AllSec-Int30）",
        "category": "20.6年选股融合",
        "strategy_kind": "allocation",
        "strategy_ref": "p_vm30_allsec30",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:p_vm30_dual_ai_v2",
        "name": "波管全天候 × 二代AI静活双核（16年OOS双审前向）",
        "category": "16年AI前向验证",
        "strategy_kind": "allocation",
        "strategy_ref": "p_vm30_dual_ai_v2",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:p_vm30_dual_ai_v4_km",
        "name": "波管全天候 × 四代Kronos-MASTER双核（52F+3种子TabICLv2平行前向）",
        "category": "19年AI平行前向",
        "strategy_kind": "allocation",
        "strategy_ref": "p_vm30_dual_ai_v4_km",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:ballast_alpha_max",
        "name": "进取复利旗舰 · Alpha-Max（0%死债 · ValBoom等权20股前向）",
        "category": "进攻复利旗舰",
        "strategy_kind": "allocation",
        "strategy_ref": "ballast_alpha_max",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:lvbap30_allsec30",
        "name": "时代自适应 2.0 × 全行业四维30股（低回撤选股融合）",
        "category": "20.6年选股融合",
        "strategy_kind": "allocation",
        "strategy_ref": "lvbap30_allsec30",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:lowrate_cb_reserve",
        "name": "低利率全天候+纯PIT转债温度计（休眠正凸性）",
        "category": "低利率破局增强",
        "strategy_kind": "allocation",
        "strategy_ref": "lowrate_cb_reserve",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    # 第零组：时代自适应旗舰、前向对照与 AI 投委会模拟盘（5 个）
    {
        "account_id": "PORT:online_adaptive_allweather",
        "name": "全天候在线策略竞争（五引擎零写死旗舰）",
        "category": "时代自适应旗舰",
        "strategy_kind": "allocation",
        "strategy_ref": "online_adaptive_allweather",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:dividend_global_fortress",
        "name": "红利现金流堡垒×全球双锚（±5%带对照）",
        "category": "前向对照",
        "strategy_kind": "allocation",
        "strategy_ref": "dividend_global_fortress",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:ai_committee_neon",
        "name": "AI 投委会动态决策盘（Neon前向）",
        "category": "AI 前向实盘",
        "strategy_kind": "allocation",
        "strategy_ref": "ai_committee_neon",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:convex_four_engine",
        "name": "四维红利转债对照（511380+温度门控）",
        "category": "实验对照",
        "strategy_kind": "allocation",
        "strategy_ref": "convex_four_engine",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:rate_cycle_allweather",
        "name": "宏观利率周期质量红利（实验对照）",
        "category": "实验对照",
        "strategy_kind": "allocation",
        "strategy_ref": "rate_cycle_allweather",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": 0.05,
    },
    # 第一组：跨资产与自适应配置模拟盘（9 个）
    {
        "account_id": "PORT:core_band_rebal",
        "name": "核卫固定权重+5%偏离带（实盘主锚）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_band_rebal",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:hmm_regime_adaptive",
        "name": "三态高斯混合宏观择态（GMM 辅助）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "hmm_regime_adaptive",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:hrp_graph_12y",
        "name": "45%债封顶层次风险平价（防守型）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "hrp_graph_12y",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:dual_core_nn_balanced",
        "name": "静活双核核卫平衡（影子观察）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "dual_core_nn_balanced",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:core_balanced",
        "name": "核卫平衡配置（月度再平衡）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_balanced",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:quadrant_permanent",
        "name": "纯ETF四象限永久组合",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "quadrant_permanent",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 60,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:global_rp_trend",
        "name": "全球16资产风险平价+趋势",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "global_rp_trend",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:core_defensive_rp",
        "name": "核卫稳健风险平价",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_defensive_rp",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:core_aggressive",
        "name": "核卫进取配置",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_aggressive",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    # 第二组：实证选股单规则模拟盘（8 个，含最新 20.6 年全行业四维多因子 30 股）
    {
        "account_id": "PORT:rule:allsec_int30@1",
        "name": "全行业四维多因子 30 股（20.6年双审去微盘）",
        "category": "20.6年双审选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "allsec_int30@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 60,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:lowvol_cash_large@1",
        "name": "中大盘低波现金流",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "lowvol_cash_large@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:lowturn_fcf_dividend@1",
        "name": "低换手现金流红利",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "lowturn_fcf_dividend@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 15,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:dividend_lowvol_hold@1",
        "name": "持续红利低波·低换手",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "dividend_lowvol_hold@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 15,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:lowvol_cash_sectorcap@1",
        "name": "行业分散低波现金流",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "lowvol_cash_sectorcap@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:gross_quality_accrual@1",
        "name": "毛利质量与低应计",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "gross_quality_accrual@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:fscore_deep_value@1",
        "name": "财务健康F分深度价值",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "fscore_deep_value@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:dividend_lowvol_smooth@1",
        "name": "纯现金红利低波·平滑风控",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "dividend_lowvol_smooth@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    # 第三组：核心合成与小神经网络影子盘（2 个）
    {
        "account_id": "PORT:five_core_equity",
        "name": "五项基本面等权纯股组合",
        "category": "合成与影子盘",
        "strategy_kind": "five_core",
        "strategy_ref": "five_core_equity",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 15,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:nn_shadow_12m",
        "name": "三小神经网络12个月影子盘",
        "category": "合成与影子盘",
        "strategy_kind": "nn_shadow",
        "strategy_ref": "nn4_all",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 0,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:ai_deep_v2_stock",
        "name": "三小神经 v2 去微盘中大盘纯股（30股前向）",
        "category": "合成与影子盘",
        "strategy_kind": "ai_stock_shadow",
        "strategy_ref": "ai_deep_v2_stock",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:ai_v4_km_stock",
        "name": "四代Kronos双核+牛市Beta纯股（30股前向）",
        "category": "合成与影子盘",
        "strategy_kind": "ai_stock_shadow",
        "strategy_ref": "ai_v4_km_stock",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:alpha_max_valboom_stock",
        "name": "ValBoom_Eq3 景气估值共振纯股（20股前向）",
        "category": "合成与影子盘",
        "strategy_kind": "ai_stock_shadow",
        "strategy_ref": "alpha_max_valboom_stock",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:jepa_pa_v2_nn_stock",
        "name": "纯自研三架构 JEPA 世界模型纯股（12股前向）",
        "category": "自研世界模型前向",
        "strategy_kind": "ai_stock_shadow",
        "strategy_ref": "jepa_pa_v2_nn_stock",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:jepa_pa_v2_tree_stock",
        "name": "纯自研 70F 价格行为+现金回收树纯股（12股前向）",
        "category": "自研世界模型前向",
        "strategy_kind": "ai_stock_shadow",
        "strategy_ref": "jepa_pa_v2_tree_stock",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
)

DUAL_MONTHLY = frozenset(("dual_track_5050_v2", "dual_track_5050_vb4", "dual_track_7030_vb4"))
MONTHLY_ALLOCATIONS = DUAL_MONTHLY.union(
    ref for ref in alloc_engine.fund_portfolios.CATALOG
    if not alloc_engine.SCHEMES.get(ref, {}).get("paper_unavailable")
)

PREMIUM_GATE_PAIR_REFS: tuple[str, ...] = (
    "fund_bg_pub12_iv20",
    "fund_bg_dual_core_1x",
    "fund_bg_jepa_pa_v5",
    "fund_bg_vanguard_fix15",
    "fund_bg_vanguard_adap15",
    "fund_bg_vanguard_fut15",
    "fund_bg_apex_cta1x",
    "fund_bg_apex_t_cta1x",
    "fund_bg_apex_cta15",
    "fund_bg_apex_fut15",
)
PREMIUM_GATE_SUFFIX = ":pg5"
PREMIUM_GATE_THRESHOLD = 0.05  # 5% 场内溢价门禁（与实盘调仓页完全同口径）


def is_premium_gate_account(account_id: str | None) -> bool:
    return str(account_id or "").endswith(PREMIUM_GATE_SUFFIX)


def paired_premium_account_id(account_id: str | None) -> str | None:
    aid = str(account_id or "")
    if aid.endswith(PREMIUM_GATE_SUFFIX):
        base = aid[: -len(PREMIUM_GATE_SUFFIX)]
        ref = base[5:] if base.startswith("PORT:") else ""
        return base if ref in PREMIUM_GATE_PAIR_REFS else None
    if aid.startswith("PORT:"):
        ref = aid[5:]
        return f"{aid}{PREMIUM_GATE_SUFFIX}" if ref in PREMIUM_GATE_PAIR_REFS else None
    return None


def default_portfolios() -> tuple[dict, ...]:
    established = {item["strategy_ref"] for item in _ESTABLISHED_PORTFOLIOS if item["strategy_kind"] == "allocation"}
    additions = []
    for ref, scheme in alloc_engine.SCHEMES.items():
        if ref in established or scheme.get("paper_unavailable"):
            continue
        if ref in alloc_engine.fund_portfolios.CATALOG:
            category = alloc_engine.fund_portfolios.scheme_category(ref)
        else:
            category = "跨资产配置"
        period = 0 if ref in MONTHLY_ALLOCATIONS else 20
        fp_mod = alloc_engine.fund_portfolios
        open_cash = 3_000_000.0 if ref in (fp_mod.VANGUARD_FUT15, fp_mod.APEX_FUT15) else DEFAULT_OPENING_CASH
        band_val = 0.05 if ref == "erp_gravity_balanced" else None
        additions.append(dict(account_id=f"PORT:{ref}", name=scheme["short"], category=category,
                              strategy_kind="allocation", strategy_ref=ref, opening_cash=open_cash,
                              rebalance_days=period, band_threshold=band_val))
        if ref in PREMIUM_GATE_PAIR_REFS:
            additions.append(dict(account_id=f"PORT:{ref}{PREMIUM_GATE_SUFFIX}",
                                  name=f"{scheme['short']}（5%溢价留现）", category=category,
                                  strategy_kind="allocation", strategy_ref=ref, opening_cash=open_cash,
                                  rebalance_days=period, band_threshold=band_val))
    return tuple(sorted((*_ESTABLISHED_PORTFOLIOS, *additions),
                        key=lambda item: (item["strategy_ref"] != alloc_engine.DEFAULT_SCHEME,
                                          is_premium_gate_account(item["account_id"]))))


DEFAULT_PORTFOLIOS = default_portfolios()
DEFAULT_ORDER_INDEX = {item["account_id"]: idx for idx, item in enumerate(DEFAULT_PORTFOLIOS)}
ALLOCATION_POLICIES = {
    item["strategy_ref"]: item
    for item in DEFAULT_PORTFOLIOS
    if item["strategy_kind"] == "allocation" and not is_premium_gate_account(item["account_id"])
}


def rebalance_label(account: dict) -> str:
    days = account["rebalance_days"]
    band = account["band_threshold"]
    if not days and not band and account["strategy_ref"] == "nn4_all":
        return "每月选 25 只，新名单发布后按持仓差额调仓"
    if not days and not band and account["strategy_ref"] in alloc_engine.fund_portfolios.CATALOG:
        return "每月首个交易日收盘核对，新目标发布后按差额调仓"
    if not days and not band and account["strategy_ref"] in DUAL_MONTHLY:
        return "每月首个交易日收盘核对两轨比例，合并相同证券后调仓"
    if band:
        trigger = f"大类权重偏离达 {band * 100:g} 个百分点"
        if days and account["strategy_ref"] != "quadrant_permanent":
            return f"{trigger}时调仓，股票每 {days} 个交易日轮换"
        return f"每 {days} 个交易日或{trigger}时调仓" if days else f"{trigger}时调仓"
    return f"每 {days} 个交易日检查调仓" if days else "按手动指令调仓"


def scheme_rule(ref: str) -> str:
    if ref in ALLOCATION_POLICIES:
        return rebalance_label(ALLOCATION_POLICIES[ref])
    if ref == "nn4_all":
        return rebalance_label(DEFAULT_PORTFOLIOS[DEFAULT_ORDER_INDEX["PORT:nn_shadow_12m"]])
    return alloc_engine.SCHEMES.get(ref, {}).get("paper_unavailable", "")


def allocation_coverage(portfolios: list[dict]) -> dict:
    registered = {item["strategy_ref"] for item in portfolios
                  if item["strategy_kind"] == "allocation" and item["account_id"] == "PORT:" + item["strategy_ref"]}
    missing = [dict(scheme=ref, name=scheme["short"], reason=scheme.get("paper_unavailable") or "等待可用的收盘信号与行情")
               for ref, scheme in alloc_engine.SCHEMES.items() if ref not in registered]
    return dict(total=len(alloc_engine.SCHEMES), created=len(alloc_engine.SCHEMES)-len(missing), missing=missing)


def signal_files():
    fp = alloc_engine.fund_portfolios
    return (*dict.fromkeys((
                *fp.table_sources(fp.TARGETS),
                *fp.table_sources(fp.SELECTION),
                *(
                    peer.with_name(name)
                    for _label, mapping in fp.OPTIONAL_TABLE_GROUPS
                    for peer, (name, _) in mapping.items()
                ),
            )),
            alloc_engine.ALPHA_MAX_LIVE_SNAPSHOT_PATH, alloc_engine.NN_V2_LIVE_SNAPSHOT_PATH,
            alloc_engine.NN_V4_KM_LIVE_SNAPSHOT_PATH, ADAPTIVE_ML_SNAPSHOT_PATH, alloc_engine.NN_SHADOW_LIVE_PATH)


def model_status(day: date, *, latest: bool = False) -> dict:
    session = day.isoformat()
    monthly = alloc_engine.fund_portfolios
    expected = {(key, capital) for key in monthly.CATALOG for capital in (1000000, 3000000)}
    missing = expected.copy()
    fallbacks = []
    last = None
    alerts = []
    try:
        table = monthly.table(monthly.TARGETS)
        dates = table.index.get_level_values("date")
        visible = dates <= pd.Timestamp(day)
        if visible.any():
            last = dates[visible].max().date().isoformat()
        current = table.loc[visible & (dates >= pd.Timestamp(day.replace(day=1)))]
        valid = current["last"] < current.index.get_level_values("date")
        iv_schemes = set(monthly.ROTATIONS).union(monthly.IV_OBSERVATIONS)
        rotation = current.index.get_level_values("scheme").isin(iv_schemes)
        if rotation.any():
            valid.loc[rotation] &= current.loc[rotation].apply(monthly.rotation_ready, axis=1)
        keys = current.index.droplevel("date")
        unique = ~keys.duplicated(keep=False)
        missing -= set(keys[valid & unique])
        for scheme, capital, decision in current.index[rotation & ~valid & unique]:
            if scheme == monthly.PROMOTED_ROTATION and monthly.public_fallback(current, capital, decision, scheme=scheme) is not None:
                missing.discard((scheme, capital))
                fallbacks.append((scheme, capital, decision.date().isoformat()))
                alerts.append(f"{monthly.CATALOG[scheme][0]} {capital // 10000} 万元档隐波数据无效，"
                              f"本期目标使用 {decision.date()} 同档零隐波母目标。")
    except alloc_engine.SignalUnavailable as exc:
        alerts.append(str(exc))
    if missing:
        alerts.append(f"{session[:7]} 有 {len(missing)} 组方案与本金档尚缺有效月度目标。")
    snapshots = []
    for title, path, field in (
        ("Alpha-Max", alloc_engine.ALPHA_MAX_LIVE_SNAPSHOT_PATH, "as_of_rebal_date"),
        ("二代双核", alloc_engine.NN_V2_LIVE_SNAPSHOT_PATH, "rebal_date"),
        ("四代双核", alloc_engine.NN_V4_KM_LIVE_SNAPSHOT_PATH, "rebal_date"),
    ):
        doc = alloc_engine.snapshot_as_of(path, day) or {}
        stamp = str(doc.get(field) or "")[:10]
        snapshots.append(dict(name=title, signal=stamp or None, generated=doc.get("generated_at_utc")))
        if stamp[:7] != session[:7]:
            alerts.append(f"{title} 最近可核对名单为 {stamp or '暂无'}，未确认当月更新。")
    if ADAPTIVE_ML_SNAPSHOT_PATH.is_file():
        doc = alloc_engine._load_adaptive_snapshot(None if latest else day)
        stamp = doc["as_of_rebal"]
        snapshots.append(dict(name="三小神经", signal=stamp, prices=doc["as_of_close"],
                              published=doc.get("published_bj"), trained_through=doc.get("trained_through")))
        if stamp[:7] != session[:7]:
            alerts.append(f"三小神经仍沿用 {stamp} 名单，收盘价更新不代表模型重新打分。")
    else:
        alerts.append("三小神经名单缺失。")
    return dict(as_of=session, targets=len(expected)-len(missing), expected=len(expected), latest_target=last,
                missing=sorted(missing), fallbacks=fallbacks, models=snapshots, alerts=alerts)

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS port_paper_quote_gap (
        account_id TEXT NOT NULL,
        month TEXT NOT NULL,
        code TEXT NOT NULL,
        PRIMARY KEY (account_id, month, code)
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_account (
        account_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        strategy_kind TEXT NOT NULL,
        strategy_ref TEXT NOT NULL,
        opening_cash REAL NOT NULL,
        cash REAL NOT NULL,
        rebalance_days INTEGER NOT NULL,
        band_threshold REAL,
        status TEXT NOT NULL,
        start_day TEXT NOT NULL,
        current_day TEXT,
        last_rebal_day TEXT,
        created_at TEXT NOT NULL,
        receivable_cash REAL NOT NULL DEFAULT 0.0
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_position (
        account_id TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        instrument_type TEXT NOT NULL,
        qty INTEGER NOT NULL,
        avg_cost REAL NOT NULL,
        last_price REAL NOT NULL,
        market_value REAL NOT NULL,
        updated_day TEXT NOT NULL,
        PRIMARY KEY (account_id, code)
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_order (
        order_id TEXT PRIMARY KEY,
        account_id TEXT NOT NULL,
        signal_day TEXT NOT NULL,
        exec_day TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        status TEXT NOT NULL,
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL,
        filled_qty INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_fill (
        fill_id TEXT PRIMARY KEY,
        account_id TEXT NOT NULL,
        trading_date TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        price REAL NOT NULL,
        fee REAL NOT NULL,
        reason TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_nav (
        account_id TEXT NOT NULL,
        trading_date TEXT NOT NULL,
        nav REAL NOT NULL,
        cash REAL NOT NULL,
        market_value REAL NOT NULL,
        unit_nav REAL NOT NULL,
        receivable_cash REAL NOT NULL DEFAULT 0.0,
        PRIMARY KEY (account_id, trading_date)
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_corp_action (
        account_id TEXT NOT NULL,
        code TEXT NOT NULL,
        ex_date TEXT NOT NULL,
        qty_before INTEGER NOT NULL,
        cash_per_share REAL NOT NULL,
        share_ratio REAL NOT NULL,
        cash_amount REAL NOT NULL,
        shares_added INTEGER NOT NULL,
        pay_date TEXT,
        settled INTEGER NOT NULL DEFAULT 1,
        corrected_through TEXT,
        PRIMARY KEY (account_id, code, ex_date)
    )""",
)

_SEC_META_CACHE: dict[str, dict] | None = None

MIN_MARKET_ROWS = 1000   # 一个交易日的全市场闭市日线至少这么多行，才算已落盘可结算


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(paths.BUSINESS_DB if db_path is None else db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    with conn:
        for sql in SCHEMA:
            conn.execute(sql)
        migrations = (
            ("port_paper_order", "filled_qty", "INTEGER NOT NULL DEFAULT 0"),
            ("port_paper_account", "receivable_cash", "REAL NOT NULL DEFAULT 0.0"),
            ("port_paper_nav", "receivable_cash", "REAL NOT NULL DEFAULT 0.0"),
            ("port_paper_corp_action", "pay_date", "TEXT"),
            ("port_paper_corp_action", "settled", "INTEGER NOT NULL DEFAULT 1"),
            ("port_paper_corp_action", "corrected_through", "TEXT"),
        )
        for table, col, ddl in migrations:
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def _now_iso() -> str:
    return datetime.now(BJ).isoformat(timespec="seconds")


def market_day_rows(day: date, closed_only: bool = False) -> int:
    """本地全市场日线在 `day` 当天的有效行数；`closed_only=True` 只认收盘时点后落盘的行。"""
    path = paths.STD_ROOT / "daily_bars" / f"year={day.year}" / "part-000.parquet"
    if not path.exists():
        return 0
    with closing(duckdb.connect()) as db:
        if closed_only:
            close_utc = session_close_utc("SSE", day)
            return int(db.execute(
                """SELECT COUNT(*) FROM read_parquet(?)
                   WHERE trading_date = ? AND close IS NOT NULL AND fetched_at >= ?""",
                [str(path), day, close_utc],
            ).fetchone()[0])
        return int(db.execute(
            "SELECT COUNT(*) FROM read_parquet(?) WHERE trading_date = ? AND close IS NOT NULL",
            [str(path), day],
        ).fetchone()[0])


def market_day_ready(day: date, now_utc: datetime | None = None) -> bool:
    """收盘完备门禁：当前时刻已过交易所收盘时点，且闭市后抓取的有效收盘行数 ≥ MIN_MARKET_ROWS。"""
    cur = now_utc or datetime.now(timezone.utc)
    if cur < session_close_utc("SSE", day):
        return False
    return market_day_rows(day, closed_only=True) >= MIN_MARKET_ROWS


def latest_bar_date() -> date:
    """最近一个已过收盘且全市场收盘日线真正到账的交易日。"""
    now_utc = datetime.now(timezone.utc)
    for file in reversed(sorted((paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))):
        with closing(duckdb.connect()) as db:
            rows = db.execute(
                """SELECT trading_date FROM read_parquet(?)
                   WHERE close IS NOT NULL
                   GROUP BY trading_date HAVING COUNT(*) >= ?
                   ORDER BY trading_date DESC""",
                [str(file), MIN_MARKET_ROWS],
            ).fetchall()
        for (raw_day,) in rows:
            d = raw_day if isinstance(raw_day, date) else pd.Timestamp(raw_day).date()
            if now_utc >= session_close_utc("SSE", d) and market_day_rows(d, closed_only=True) >= MIN_MARKET_ROWS:
                return d
    raise RuntimeError(f"没有任何一天的全市场闭市日线行数达到 {MIN_MARKET_ROWS}")


def _security_meta_by_code() -> dict[str, dict]:
    """按 6 位证券代码映射当前主数据（security_id, name, instrument_type, board, limit_20pct, risk_status）。"""
    global _SEC_META_CACHE
    if _SEC_META_CACHE is not None:
        return _SEC_META_CACHE
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    cur = sec[sec["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    cur.loc[cur["instrument_type"].eq("LOF") & cur["code"].eq("160216"), "instrument_type"] = "ETF"
    cur = cur[cur["instrument_type"].isin(["STOCK", "ETF"])]
    mapping: dict[str, dict] = {}
    for row in cur.itertuples(index=False):
        mapping[str(row.code)] = {
            "security_id": str(row.security_id),
            "code": str(row.code),
            "name": str(row.name).strip(),
            "instrument_type": str(row.instrument_type),
            "board": str(row.board or ""),
            "limit_20pct": bool(row.limit_20pct) if pd.notna(row.limit_20pct) else False,
            "risk_status": str(row.risk_status or "NORMAL"),
        }
    _SEC_META_CACHE = mapping
    return mapping


def _instrument_type_of(code: str) -> str:
    meta = _security_meta_by_code().get(code)
    if meta:
        return meta["instrument_type"]
    return "ETF" if code.startswith(("51", "15", "56", "58", "50")) else "STOCK"


def _asset_bucket(code: str, instrument_type: str) -> str:
    """大类归桶：用于 ±5% 偏离带再平衡判定。"""
    if instrument_type == "STOCK":
        return "STOCK"
    if code == "518880":
        return "GOLD"
    if code == "160216":
        return "OTHER"
    if code in ("513100", "513500"):
        return "US_EQ"
    if code in ("511010", "511260", "511220", "511090"):
        return "BOND"
    if code in ("511380",):
        return "CB"
    if code in ("511360", "511880"):
        return "CASH"
    if code in ("510880", "512890"):
        return "CN_DIV"
    return code


def calc_buy_lots(code: str, instrument_type: str, price: float, target_amount: float) -> int:
    """A 股整手买入股数：科创板 688 开头 200 股起（1 股递增），其余股票与 ETF 100 股（份）整手。"""
    return domestic_qty(code, instrument_type, price, target_amount)


def calc_sell_diff_lots(code: str, instrument_type: str, held_qty: int, target_qty: int) -> int:
    """调仓减持按可卖数量换算，目标为零时整笔清仓。"""
    return domestic_sell_qty(code, instrument_type, held_qty, target_qty)


def calc_fee(instrument_type: str, side: str, amount: float) -> float:
    """前向模拟盘交易费（免五按比例口径）：股票买 0.03%、卖 0.08%（含 0.05% 印花税）；ETF 买卖各 0.02% 免印花税。

    注：本口径与 11 年回测含滑点费率（买 0.12% / 卖 0.23%）及传统券商“单笔最低 5 元佣金”口径不同，
    差额可通过 `calc_fee_min5_diff` 与 `calc_fee_backtest_equiv` 对照校验。
    """
    if amount <= 0:
        return 0.0
    if instrument_type == "ETF":
        rate = ETF_FEE_RATE
    else:
        rate = STOCK_BUY_FEE_RATE if side == "BUY" else STOCK_SELL_FEE_RATE
    return trade_amount(amount, rate)


def calc_fee_backtest_equiv(side: str, amount: float) -> float:
    """11 年回测含滑点口径（买 0.12% / 卖 0.23%）对应费用，用于与前向净值透明对照。"""
    if amount <= 0:
        return 0.0
    return trade_amount(amount, BACKTEST_BUY_FEE_RATE if side == "BUY" else BACKTEST_SELL_FEE_RATE)


def calc_fee_min5_diff(instrument_type: str, side: str, amount: float) -> float:
    """单笔成交若改按 A 股传统“佣金最低 5 元”口径，比免五按比例口径多出的佣金（元）。"""
    if amount <= 0:
        return 0.0
    comm = calc_fee(instrument_type, "BUY", amount)
    return round(max(0.0, MIN_COMMISSION - comm), 2)


def _limit_ratio(code: str, instrument_type: str, meta: dict | None) -> float:
    if instrument_type == "ETF":
        if meta and meta.get("limit_20pct"):
            return 0.20
        return 0.10
    if meta and meta.get("risk_status", "NORMAL") != "NORMAL":
        return 0.05
    if code.startswith(("688", "300", "301")) or (meta and meta.get("board") in ("STAR", "CHINEXT")):
        return 0.20
    if meta and meta.get("board") == "BSE":
        return 0.30
    return 0.10


def _bar_frame(codes, meta_map, start, end):
    sid_to_code = {meta_map[code]["security_id"]: code for code in codes if code in meta_map}
    if not sid_to_code:
        return pd.DataFrame()
    sources = (paths.STD_ROOT / "daily_bars" / f"year={year}" / "part-000.parquet"
               for year in range(start.year, end.year + 1))
    files = [str(source) for source in sources if source.exists()]
    if not files:
        return pd.DataFrame()

    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT security_id, trading_date, open, high, low, close, volume, amount
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?))
                 AND trading_date BETWEEN ? AND ?
               ORDER BY trading_date""",
            [files, list(sid_to_code.keys()), start, end],
        ).df()

    if "160216" in sid_to_code.values():
        history = alloc_engine.fund_portfolios.commodity_prices()
        commodity = history.loc[pd.to_datetime(history.trading_date).dt.date.between(start, end)].copy()
        commodity["security_id"] = meta_map["160216"]["security_id"]
        df = pd.concat([df.loc[df.security_id.ne(meta_map["160216"]["security_id"])], commodity[df.columns]],
                       ignore_index=True)
    df["code"] = df["security_id"].map(sid_to_code)
    df["d"] = pd.to_datetime(df["trading_date"]).dt.date
    return df


def load_review_bars(codes, start: date, end: date) -> dict[str, dict]:
    frame = _bar_frame(codes, _security_meta_by_code(), start, end)
    prices = {}
    for row in frame.itertuples():
        if _finite_number(row.volume) and row.volume > 0:
            vol = float(row.volume)
            prices.setdefault(row.d.isoformat(), {})[row.code] = {
                "close": float(row.close) if _finite_number(row.close) else None,
                "volume": int(vol) if vol.is_integer() else vol,
                "amount": float(row.amount) if _finite_number(row.amount) else None,
                "low": float(row.low) if _finite_number(row.low) else None,
                "high": float(row.high) if _finite_number(row.high) else None,
            }
    return prices


def load_bars_for_day(codes: list[str] | set[str], day: date) -> dict[str, dict]:
    """读取 `day` 当日开高低收成交量与前一交易日收盘价（用于一字涨跌停判定）。"""
    code_list = sorted({str(code) for code in codes if code})
    if not code_list:
        return {}
    meta_map = _security_meta_by_code()
    df = _bar_frame(code_list, meta_map, day - timedelta(days=400), day)
    if df.empty:
        return {}
    result: dict[str, dict] = {}
    for code, grp in df.groupby("code"):
        meta = meta_map[code]
        prev_rows = grp[(grp["d"] < day) & grp["close"].notna()]
        prev_close = float(prev_rows.iloc[-1]["close"]) if not prev_rows.empty else None
        prev_close_date = prev_rows.iloc[-1]["d"].isoformat() if not prev_rows.empty else None
        today_rows = grp[grp["d"] == day]
        if today_rows.empty:
            result[code] = {
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board": meta["board"],
                "limit_20pct": meta["limit_20pct"],
                "risk_status": meta["risk_status"],
                "prev_close": prev_close,
                "prev_close_date": prev_close_date,
                "open": None,
                "high": None,
                "low": None,
                "close": None,
                "volume": 0.0,
                "amount": 0.0,
            }
        else:
            row = today_rows.iloc[-1]
            result[code] = {
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board": meta["board"],
                "limit_20pct": meta["limit_20pct"],
                "risk_status": meta["risk_status"],
                "prev_close": prev_close,
                "prev_close_date": prev_close_date,
                "open": float(row["open"]) if pd.notna(row["open"]) else None,
                "high": float(row["high"]) if pd.notna(row["high"]) else None,
                "low": float(row["low"]) if pd.notna(row["low"]) else None,
                "close": float(row["close"]) if pd.notna(row["close"]) else None,
                "volume": float(row["volume"]) if pd.notna(row["volume"]) else 0.0,
                "amount": float(row["amount"]) if pd.notna(row["amount"]) else 0.0,
            }

    # 若前收盘日与 day 之间隔着除权除息/ETF 拆分事件（停牌跨除权日复牌），复牌涨跌停与参考价需按复牌前累计事件复权
    yesterday = day - timedelta(days=1)
    gap_codes = [
        (c, date.fromisoformat(b["prev_close_date"]))
        for c, b in result.items()
        if b["prev_close"] is not None and b["prev_close_date"] is not None
        and date.fromisoformat(b["prev_close_date"]) < yesterday
    ]
    if gap_codes:
        min_prev = min(d for _, d in gap_codes)
        if trading_days_between("SSE", min_prev + timedelta(days=1), yesterday):
            gap_events = _events_in_window([c for c, _ in gap_codes], min_prev, yesterday)
            for c, pdate in gap_codes:
                evs = [ev for ev in gap_events.get(c, []) if ev["ex_date"] > pdate]
                if not evs:
                    continue
                px = float(result[c]["prev_close"])
                digits = 3 if result[c]["instrument_type"] == "ETF" else 2
                for ev in evs:
                    px = (px - float(ev["cash_per_share"])) / (1.0 + float(ev["share_ratio"]))
                result[c]["prev_close_raw"] = result[c]["prev_close"]
                result[c]["prev_close"] = round(px, digits)
    return result


_ACTION_PRIORITY = {"sina": 0, "cninfo": 1, "eastmoney": 2}


def _load_etf_action_table() -> pd.DataFrame:
    """读取权威 ETF 拆分与分红事件表（若 `etf_actions.py` 已落盘）。"""
    if importlib.util.find_spec("invest.modules.data.etf_actions") is not None:
        from invest.modules.data import etf_actions
        df = etf_actions.load_etf_actions()
        if df is not None and not df.empty:
            return df
    path = paths.STD_ROOT / "etf_actions" / "actions.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def _parse_day_str(val) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val.isoformat()
    return pd.Timestamp(val).date().isoformat()


def load_corporate_actions_for_day(codes: list[str] | set[str], day: date) -> dict[str, dict]:
    """`day` 当天除权除息/ETF 拆分合份事件：{code: {cash_per_share, share_ratio, split_ratio, rounding_mode, pay_date}}。

    - ETF 权威拆分/合份与分红优先读取 `std/etf_actions/actions.parquet`（支持 `split_ratio < 1` 缩股合份与 `floor`/`ceil` 取整）；
    - 按 `(code, ex_date, event_kind)`（分红 `'cash'` vs 股本变动 `'split'`）与通用 `std/corporate_actions` 严格去重，
      避免同一 ETF 分红在两张表被累加两次；
    - `pay_date` 缺省按交易所下一交易日记录，供 `receivable_cash` 到账日区分使用。
    """
    code_set = {str(c) for c in codes if c}
    if not code_set:
        return {}
    default_pay = next_trading_day("SSE", day).isoformat()
    out: dict[str, dict] = {}
    etf_cash_codes: set[str] = set()
    etf_split_codes: set[str] = set()
    etf_pay_explicit: set[str] = set()

    # 1) ETF 权威拆分/合份与分红事件表优先入账
    etf_df = _load_etf_action_table()
    if not etf_df.empty:
        etf_df = etf_df.copy()
        etf_df["code"] = etf_df["code"].astype(str)
        etf_df["_ex"] = pd.to_datetime(etf_df["ex_date"]).dt.date
        sub = etf_df[(etf_df["code"].isin(code_set)) & (etf_df["_ex"] == day)]
        for row in sub.itertuples(index=False):
            code = str(row.code)
            entry = out.setdefault(code, {
                "cash_per_share": 0.0, "share_ratio": 0.0, "split_ratio": 1.0,
                "rounding_mode": "floor", "pay_date": default_pay,
            })
            split_ratio = getattr(row, "split_ratio", None)
            if split_ratio is not None and pd.notna(split_ratio) and float(split_ratio) > 0 and abs(float(split_ratio) - 1.0) > 1e-9:
                sr = float(split_ratio)
                entry["split_ratio"] *= sr
                entry["share_ratio"] = entry["split_ratio"] - 1.0
                rmode = getattr(row, "rounding_mode", None)
                if isinstance(rmode, str) and rmode.strip() in ("floor", "ceil"):
                    entry["rounding_mode"] = rmode.strip()
                etf_split_codes.add(code)
            cash_div = getattr(row, "cash_div", None)
            if cash_div is not None and pd.notna(cash_div) and float(cash_div) > 0:
                entry["cash_per_share"] += float(cash_div)
                etf_cash_codes.add(code)
                p_str = _parse_day_str(getattr(row, "pay_date", None))
                if p_str:
                    entry["pay_date"] = p_str
                    etf_pay_explicit.add(code)

    # 2) 股票与未被权威 ETF 表覆盖的通用事件（按 新浪 > 巨潮 > 东财 去重，绝不与 ETF 权威表重复累加）
    meta_map = _security_meta_by_code()
    sid_to_code = {meta_map[c]["security_id"]: c for c in code_set if c in meta_map}
    if sid_to_code:
        with closing(duckdb.connect()) as db:
            df = db.execute(
                """SELECT security_id, action_type, cash_per_share, ratio_per_share, CAST(pay_date AS DATE) AS pay_date, source
                   FROM read_parquet(?)
                   WHERE CAST(ex_date AS DATE) = ?
                     AND action_type IN ('CASH_DIVIDEND', 'BONUS_SHARE', 'TRANSFER_SHARE')
                     AND plan_status LIKE '实施%'
                     AND security_id IN (SELECT UNNEST(?))""",
                [str(paths.STD_ROOT / "corporate_actions" / "corporate_actions.parquet"), day, list(sid_to_code)],
            ).df()
        if not df.empty:
            df["priority"] = df["source"].map(_ACTION_PRIORITY).fillna(9)
            df["missing_pay"] = df["action_type"].eq("CASH_DIVIDEND") & df["pay_date"].isna()
            df = df.sort_values(["missing_pay", "priority"], kind="stable").drop_duplicates(["security_id", "action_type"])
            for row in df.itertuples(index=False):
                code = sid_to_code[row.security_id]
                if row.action_type == "CASH_DIVIDEND":
                    if code in etf_cash_codes:
                        if code not in etf_pay_explicit:
                            p_str = _parse_day_str(row.pay_date)
                            if p_str:
                                out[code]["pay_date"] = p_str
                        continue
                    entry = out.setdefault(code, {
                        "cash_per_share": 0.0, "share_ratio": 0.0, "split_ratio": 1.0,
                        "rounding_mode": "floor", "pay_date": default_pay,
                    })
                    entry["cash_per_share"] += float(row.cash_per_share) if pd.notna(row.cash_per_share) else 0.0
                    p_str = _parse_day_str(row.pay_date)
                    if p_str:
                        entry["pay_date"] = p_str
                else:
                    if code in etf_split_codes:
                        continue
                    entry = out.setdefault(code, {
                        "cash_per_share": 0.0, "share_ratio": 0.0, "split_ratio": 1.0,
                        "rounding_mode": "floor", "pay_date": default_pay,
                    })
                    add_ratio = float(row.ratio_per_share) if pd.notna(row.ratio_per_share) else 0.0
                    entry["share_ratio"] += add_ratio
                    entry["split_ratio"] = 1.0 + entry["share_ratio"]

    return {
        code: {
            "cash_per_share": round(ev["cash_per_share"], 6),
            "share_ratio": round(ev["share_ratio"], 10),
            "split_ratio": round(ev["split_ratio"], 10),
            "rounding_mode": ev["rounding_mode"],
            "pay_date": ev["pay_date"],
        }
        for code, ev in out.items()
        if ev["cash_per_share"] > 0 or abs(ev["share_ratio"]) > 1e-9
    }


def _events_in_window(codes: list[str] | set[str], start_excl: date, end_incl: date) -> dict[str, list[dict]]:
    """停牌跨多个交易日时，收集 `(start_excl, end_incl]` 期间的除权/拆分事件以修正复牌参考价。"""
    if start_excl >= end_incl or not codes:
        return {}
    out: dict[str, list[dict]] = {}
    for d in trading_days_between("SSE", start_excl + timedelta(days=1), end_incl):
        evs = load_corporate_actions_for_day(codes, d)
        for code, ev in evs.items():
            out.setdefault(code, []).append({**ev, "ex_date": d})
    return out


def _ex_reference_close(bar: dict, event: dict) -> float:
    """除权除息/拆分参考价 = (前收盘 − 每股现金红利) ÷ (1 + 每股送转/拆分增量比例)。"""
    digits = 3 if (bar.get("instrument_type") or _instrument_type_of(bar["code"])) == "ETF" else 2
    return round((bar["prev_close"] - event["cash_per_share"]) / (1.0 + event["share_ratio"]), digits)


def _nn_basket_age(rebal, day):
    return max(0, len(trading_days_between("SSE", rebal, day)) - 1)


def _nn_signal_ready(day, doc=None):
    if not ADAPTIVE_ML_SNAPSHOT_PATH.is_file():
        return False
    if doc is None:
        doc = alloc_engine._load_adaptive_snapshot(day)
    rebal = date.fromisoformat(doc["as_of_rebal"])
    picks = doc["latest_picks"].get("nn4_all", [])
    return (rebal.replace(day=1) == day.replace(day=1)
            and rebal <= date.fromisoformat(doc["as_of_close"]) <= day
            and _nn_basket_age(rebal, day) <= NN_STALE_TRADING_DAYS
            and len(picks) == len({pick["code"] for pick in picks}) == 25)


def _nn_snapshot_meta(day: date, snap: dict) -> dict:
    rebal = date.fromisoformat(str(snap["as_of_rebal"]))
    if rebal > day:
        raise ValueError(f"神经篮子快照调仓日 {rebal} 晚于信号日 {day}，历史重放不得使用未来篮子")
    return {
        "signal_day": day.isoformat(),
        "basket_rebalance_day": rebal.isoformat(),
        "carried": rebal != day,
        "snapshot_close_day": snap["as_of_close"],
        "published_bj": snap.get("published_bj"),
        "stale_days": _nn_basket_age(rebal, day),
    }


def _optimize_stock_sleeve(
    stock_items: list[dict],
    stock_budget: float,
    total_stock_weight: float,
    held_codes: set[str],
) -> list[dict]:
    """小资金股票池浓缩 + 第二轮余款按低配比例逐手补齐，防止 40+ 只向下取整少买 5–8%。"""
    active = [dict(it) for it in stock_items if float(it.get("close") or 0.0) > 0 and float(it.get("weight") or 0.0) > 0]
    if not active or stock_budget <= 0 or total_stock_weight <= 0:
        return []

    def min_lot_cost(it: dict) -> float:
        lot = 200 if str(it["code"]).startswith(("688", "689")) else 100
        return float(it["close"]) * lot

    # 1. 小资金浓缩：按权重最小/未持有/单手最贵优先剔除不足 1 手标的，并等比归一保持股票大类总权重
    while len(active) > 1:
        raw_sum = sum(float(it["weight"]) for it in active)
        unaffordable = [
            it for it in active
            if stock_budget * (float(it["weight"]) / raw_sum) < min_lot_cost(it)
        ]
        if not unaffordable:
            break
        victim = min(
            unaffordable,
            key=lambda it: (
                float(it["weight"]),
                1 if str(it["code"]) in held_codes else 0,
                -min_lot_cost(it),
                str(it["code"]),
            ),
        )
        active.remove(victim)

    raw_sum = sum(float(it["weight"]) for it in active) or 1.0
    for it in active:
        it["weight"] = total_stock_weight * (float(it["weight"]) / raw_sum)
        target_amt = stock_budget * (it["weight"] / total_stock_weight)
        it["qty"] = calc_buy_lots(str(it["code"]), "STOCK", float(it["close"]), target_amt)

    # 2. 第二轮余款按相对低配比例贪心逐手补齐（严格不超 stock_budget）
    rem = stock_budget - sum(int(it["qty"]) * float(it["close"]) for it in active)
    while rem > 0:
        best_it = None
        best_step = 0
        best_cost = 0.0
        best_score = None
        for it in active:
            code = str(it["code"])
            px = float(it["close"])
            star = code.startswith(("688", "689"))
            step_lot = (1 if int(it["qty"]) >= 200 else 200) if star else 100
            step_cost = step_lot * px
            if step_cost > rem + 1e-6:
                continue
            target_amt = stock_budget * (it["weight"] / total_stock_weight)
            shortfall = (target_amt - int(it["qty"]) * px) / max(target_amt, 1.0)
            score = (shortfall, it["weight"], -step_cost, code)
            if best_score is None or score > best_score:
                best_score = score
                best_it = it
                best_step = step_lot
                best_cost = step_cost
        if best_it is None:
            break
        best_it["qty"] = int(best_it["qty"]) + best_step
        rem -= best_cost

    return [it for it in active if int(it["qty"]) > 0]


def compute_target_basket(
    strategy_kind: str,
    strategy_ref: str,
    capital: float,
    day: date,
    held_codes: set[str] | None = None,
    held_values: dict[str, float] | None = None,
    *,
    latest_release: bool = False,
) -> dict:
    """计算策略在信号日 `day` 收盘的目标持仓篮子（整手股数、目标权重与大类权重）。

    `day` 就是信号日：只读 ≤ day 的数据，改动 day 之后的数据，目标逐项不变。
    返回里的 `signal_day` 与 `snapshot`（神经篮子沿用的调仓日、快照制作日）可用来对账。
    """
    held_codes = set(held_codes or ())
    items: list[dict] = []
    class_weights: dict[str, float] = {}
    buffer_codes: set[str] = set()
    pending_codes: set[str] = set()
    snapshot_meta: dict = {}

    if strategy_kind == "allocation":
        scheme = alloc_engine.SCHEMES[strategy_ref]
        if scheme.get("paper_unavailable"):
            raise alloc_engine.SignalUnavailable(scheme["paper_unavailable"])
        if strategy_ref in DUAL_MONTHLY:
            required = [(alloc_engine.ALPHA_MAX_LIVE_SNAPSHOT_PATH, "as_of_rebal_date")]
            if strategy_ref == "dual_track_5050_v2":
                required.append((alloc_engine.NN_V2_LIVE_SNAPSHOT_PATH, "rebal_date"))
            for path, field in required:
                snapshot = alloc_engine.snapshot_as_of(path, day) or {}
                if str(snapshot.get(field) or "")[:7] != day.isoformat()[:7]:
                    raise alloc_engine.SignalUnavailable(f"双轨本月选股名单尚未更新，当前为 {snapshot.get(field) or '待核'}。")
        data = alloc_engine.compute_live_allocation(strategy_ref, capital=capital, as_of_day=day,
                                                    held_codes=held_codes, current_funds=True)
        if strategy_ref in alloc_engine.fund_portfolios.CATALOG and data.get("gate_note"):
            snapshot_meta = {"monthly": data["gate_note"].split("，按 ")[0]}
        pending_codes = {row["code"] for row in data["etf_rows"] + data["stock_picks"]
                         if row.get("pending_quote") or not row.get("close")}
        if data["has_nn_sleeve"]:
            snapshot_meta = _nn_snapshot_meta(day, alloc_engine._load_adaptive_snapshot(day))
        elif strategy_ref == "ai_committee_neon" and data.get("ai_decision_meta"):
            snapshot_meta = dict(data["ai_decision_meta"])
        for row in data["etf_rows"]:
            code = str(row["code"])
            qty = int(row["shares"])
            weight = float(row["weight"])
            bucket = _asset_bucket(code, "ETF")
            class_weights[bucket] = class_weights.get(bucket, 0.0) + weight
            if code in pending_codes:
                continue
            items.append({
                "code": code,
                "name": str(row["name"]).strip(),
                "instrument_type": "ETF",
                "weight": weight,
                "close": float(row["close"]),
                "qty": qty,
                "note": f"目标权重 {weight * 100:.1f}%" + (f" · {row['note']}" if row.get("note") else ""),
            })
        stock_w_total = float(data["stock_weight"])
        if stock_w_total > 0:
            class_weights["STOCK"] = class_weights.get("STOCK", 0.0) + stock_w_total
            raw_stocks = [
                {
                    "code": str(pick["code"]),
                    "name": str(pick["name"]).strip(),
                    "instrument_type": "STOCK",
                    "weight": float(pick["total_weight"]),
                    "close": float(pick["close"]),
                    "qty": int(pick["shares"]),
                    "note": f"穿透权重 {float(pick['total_weight']) * 100:.2f}%（{'+'.join(pick['sources'])}）",
                }
                for pick in data["stock_picks"]
                if pick["code"] not in pending_codes
            ]
            priced_weight = sum(item["weight"] for item in raw_stocks)
            frozen = sum((held_values or {}).get(pick["code"], 0.) for pick in data["stock_picks"]
                         if pick["code"] in pending_codes)
            stock_budget = max(0., min(capital * priced_weight, capital * stock_w_total - frozen))
            items.extend(
                _optimize_stock_sleeve(raw_stocks, stock_budget * 0.9995, priced_weight, held_codes)
            )

    elif strategy_kind == "alpha_rule":
        res = alpha_rules.scan_rule(strategy_ref, day)
        top = res["top"]
        buf = res["buffer"]
        target_weight = float(res["target_weight"])
        capacity = int(res["params"]["top_k"])
        sector_cap = res["params"].get("sector_cap")
        by_code: dict[str, dict] = {}
        for row in top + buf:
            by_code[str(row["code"])] = row
        buffer_codes = set(by_code.keys())

        if target_weight <= 0 or not top:
            chosen_codes: list[str] = []
        elif held_codes:
            # 缓冲区保留机制：严格计入单行业上限 sector_cap（与回测一致，不留第 3 只同行业）
            sectors: dict[str, int] = {}
            kept: list[str] = []
            for c, row in by_code.items():
                if c in held_codes and len(kept) < capacity:
                    ind = str(row.get("industry") or "")
                    if sector_cap is None or sectors.get(ind, 0) < int(sector_cap):
                        kept.append(c)
                        sectors[ind] = sectors.get(ind, 0) + 1
            for row in top:
                c = str(row["code"])
                if c not in kept and len(kept) < capacity:
                    ind = str(row.get("industry") or "")
                    if sector_cap is None or sectors.get(ind, 0) < int(sector_cap):
                        kept.append(c)
                        sectors[ind] = sectors.get(ind, 0) + 1
            chosen_codes = kept
        else:
            chosen_codes = [str(row["code"]) for row in top[:capacity]]

        if chosen_codes:
            per_w = target_weight / len(chosen_codes)
            class_weights["STOCK"] = target_weight
            raw_stocks = []
            for code in chosen_codes:
                row = by_code[code]
                close = float(row["close"])
                in_top = any(str(t["code"]) == code for t in top)
                raw_stocks.append({
                    "code": code,
                    "name": str(row["name"]).strip(),
                    "instrument_type": "STOCK",
                    "weight": per_w,
                    "close": close,
                    "qty": 0,
                    "note": f"{'Top入选' if in_top else '缓冲区保留'} · 排名#{int(row['rank'])} · 目标权重 {per_w * 100:.1f}%",
                })
            items.extend(
                _optimize_stock_sleeve(raw_stocks, capital * target_weight * 0.9995, target_weight, held_codes)
            )

    elif strategy_kind == "five_core":
        merged: dict[str, dict] = {}
        per_rule_w = 1.0 / len(FIVE_CORE_RULE_IDS)
        for rid in FIVE_CORE_RULE_IDS:
            res = alpha_rules.scan_rule(rid, day)
            label = alpha_rules.ALPHA_RULES[rid]["short"]
            top = res["top"]
            if not top:
                continue
            each_w = per_rule_w / len(top)
            for row in top:
                code = str(row["code"])
                entry = merged.get(code)
                if entry is None:
                    merged[code] = {
                        "code": code,
                        "name": str(row["name"]).strip(),
                        "close": float(row["close"]),
                        "weight": each_w,
                        "sources": [label],
                    }
                else:
                    entry["weight"] += each_w
                    if label not in entry["sources"]:
                        entry["sources"].append(label)
        total_w = sum(x["weight"] for x in merged.values()) or 1.0
        class_weights["STOCK"] = 1.0
        raw_stocks = [
            {
                "code": entry["code"],
                "name": entry["name"],
                "instrument_type": "STOCK",
                "weight": entry["weight"] / total_w,
                "close": entry["close"],
                "qty": 0,
                "note": f"五项等权合成 {(entry['weight'] / total_w) * 100:.2f}%（{'+'.join(entry['sources'])}）",
            }
            for entry in sorted(merged.values(), key=lambda x: (-x["weight"], x["code"]))
        ]
        items.extend(_optimize_stock_sleeve(raw_stocks, capital * 0.9995, 1.0, held_codes))

    elif strategy_kind == "nn_shadow":
        doc = alloc_engine._load_adaptive_snapshot(None if latest_release else day)
        if strategy_ref == "nn4_all" and not _nn_signal_ready(day, doc):
            raise alloc_engine.SignalUnavailable("三小神经本月名单尚缺，等待新名单。")
        snapshot_meta = _nn_snapshot_meta(day, doc)
        picks = doc["latest_picks"][strategy_ref]
        codes = [str(p["code"]) for p in picks]
        bars = load_bars_for_day(codes, day)
        per_w = 1.0 / len(picks) if picks else 0.0
        class_weights["STOCK"] = 1.0 if picks else 0.0
        for p in picks:
            code = str(p["code"])
            bar = bars.get(code)
            if not bar or not bar.get("close") or not bar.get("volume"):
                pending_codes.add(code)
                continue
            close = float(bar["close"])
            qty = calc_buy_lots(code, "STOCK", close, capital * per_w)
            items.append({
                "code": code,
                "name": str(p["name"]).strip(),
                "instrument_type": "STOCK",
                "weight": per_w,
                "close": close,
                "qty": qty,
                "note": f"三小神经 Top#{int(p['rank'])} · 等权 {per_w * 100:.1f}%",
            })
    elif strategy_kind == "ai_stock_shadow":
        if strategy_ref == "ai_deep_v2_stock":
            snap_path = alloc_engine.NN_V2_LIVE_SNAPSHOT_PATH
            label = "三小神经v2纯股"
        elif strategy_ref == "ai_v4_km_stock":
            snap_path = alloc_engine.NN_V4_KM_LIVE_SNAPSHOT_PATH
            label = "四代Kronos双核+Beta纯股"
        elif strategy_ref == "alpha_max_valboom_stock":
            snap_path = alloc_engine.ALPHA_MAX_LIVE_SNAPSHOT_PATH
            label = "ValBoom_Eq3纯股20"
        elif strategy_ref == "jepa_pa_v2_nn_stock":
            snap_path = alloc_engine.JEPA_V2_LIVE_SNAPSHOT_PATH
            label = "纯自研JEPA神经世界模型12股"
        elif strategy_ref == "jepa_pa_v2_tree_stock":
            snap_path = alloc_engine.JEPA_V2_LIVE_SNAPSHOT_PATH
            label = "纯自研70F价格行为现金回收树12股"
        else:
            raise ValueError(f"未知 AI 纯股影子策略: {strategy_ref}")
        if not snap_path.is_file():
            raise alloc_engine.SignalUnavailable(f"{label}实时选股快照缺失，等待生成。")
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
        if strategy_ref == "ai_deep_v2_stock":
            models = doc.get("models") or {}
            block = models.get("NNv2_Neut_Q") or models.get("Dual_v2_Neut_Q") or {}
            picks = block.get("top30") or []
        elif strategy_ref == "ai_v4_km_stock":
            models = doc.get("models") or {}
            block = models.get("Dual_v4_KM_BullOnly05") or models.get("Dual_v4_KM_3SeedDet") or {}
            picks = block.get("top30") or block.get("picks") or []
        elif strategy_ref == "jepa_pa_v2_nn_stock":
            models = doc.get("models") or {}
            block = models.get("JEPA_NN3_Pure") or {}
            picks = block.get("top12") or block.get("top30") or []
        elif strategy_ref == "jepa_pa_v2_tree_stock":
            models = doc.get("models") or {}
            block = models.get("PA70_Tree_Pure") or {}
            picks = block.get("top12") or block.get("top30") or []
        else:
            picks = doc.get("picks") or []
        if not picks:
            raise alloc_engine.SignalUnavailable(f"{label}实时选股名单为空，等待更新。")
        codes = [str(p["code"]).strip() for p in picks if p.get("code")]
        bars = load_bars_for_day(codes, day)
        per_w = 1.0 / len(codes)
        class_weights["STOCK"] = 1.0
        raw_stocks = []
        for idx, p in enumerate(picks, 1):
            code = str(p.get("code") or "").strip()
            if not code:
                continue
            bar = bars.get(code)
            if not bar or not bar.get("close") or not bar.get("volume"):
                pending_codes.add(code)
                continue
            raw_stocks.append({
                "code": code,
                "name": str(p.get("name") or code).strip(),
                "instrument_type": "STOCK",
                "weight": per_w,
                "close": float(bar["close"]),
                "qty": 0,
                "note": f"{label} Top#{int(p.get('rank') or idx)} · 等权 {per_w * 100:.2f}%",
            })
        if raw_stocks:
            items.extend(_optimize_stock_sleeve(raw_stocks, capital * 0.9995, 1.0, held_codes))
    else:
        raise ValueError(f"未知策略类型: {strategy_kind}")

    return {
        "items": items,
        "buffer_codes": buffer_codes,
        "pending_codes": sorted(pending_codes),
        "class_weights": class_weights,
        "signal_day": day.isoformat(),
        "snapshot": snapshot_meta,
    }


def _executable_open(planned_day: str, created_at: str) -> str:
    created = datetime.fromisoformat(created_at).astimezone(BJ)
    cutoff = created.replace(hour=9, minute=25, second=0, microsecond=0)
    earliest = created.date() if created >= cutoff else created.date() - timedelta(days=1)
    if planned_day > earliest.isoformat():
        return planned_day
    return next_trading_day("SSE", earliest).isoformat()


def _monthly_scheme(kind, ref):
    return ((kind == "allocation" and ref in MONTHLY_ALLOCATIONS)
            or (kind == "nn_shadow" and ref == "nn4_all"))


def _quote_scope(codes, ref):
    scope = set(codes)
    if scope and ref in alloc_engine.fund_portfolios.CATALOG:
        for _name, peers in alloc_engine.fund_portfolios.EXPOSURES.values():
            if not scope.isdisjoint(peers):
                scope.update(peers)
    return scope


def _boost_leverage(strategy_ref: str, day: date) -> tuple[float, float, float]:
    """返回 `(当前生效现货总倍率, 最高允许现货倍率, 年化融资利率)`；非增压方案恒为 `(1.0, 1.0, 0.0)`。
    注：
    - 两融增压（`vanguard_adap15 / fix15`、`apex_cta15`）：现货腿按 `spot_pct * spot_lev` 建仓，实扣 6% 年息；
    - 期指免息版（`vanguard_fut15`、`apex_fut15`）：零两融借款，现货腿严格按自有资金扣留期货保证金后的占比建仓（90% / 85%），
      额外 0.5x 敞口由 `derivatives_paper.py` 真实股指期货合约（IC2703）逐日盯市承载。
    """
    fp = alloc_engine.fund_portfolios
    spec = fp.VANGUARD_BOOST_SPECS.get(strategy_ref)
    if spec:
        if spec.get("mode") == "futures_basis":
            return 0.90, 1.0, 0.0
        st = fp.vanguard_boost_status(strategy_ref, as_of_day=day)
        active = float(st["active_leverage"]) if st else float(spec["target_lev"])
        return active, float(spec["target_lev"]), float(spec["annual_borrow_rate"])
    aspec = fp.APEX_CTA_SPECS.get(strategy_ref)
    if aspec:
        if float(aspec.get("annual_borrow_rate") or 0.0) <= 0 and float(aspec.get("spot_lev") or 1.0) > 1.01:
            # apex_fut15：85% 现货自有 + 15% 期货保证金现金，额外 0.5x 走股指期货合约，零负现金
            return float(aspec["spot_pct"]), 1.0, 0.0
        eff_spot_lev = round(float(aspec["spot_pct"]) * float(aspec["spot_lev"]), 4)
        return eff_spot_lev, max(1.0, eff_spot_lev), float(aspec["annual_borrow_rate"])
    return 1.0, 1.0, 0.0


def _over_premium_cross_border_codes(
    conn: sqlite3.Connection, codes: list[str] | set[str], day: date
) -> dict[str, float]:
    """对跨境 ETF 按当日收盘价与最近已知官方单位净值（as_of < day，无前视）计算溢价率，返回 > 5% 的代码映射。"""
    xb = sorted({str(c) for c in codes if str(c) in CROSS_BORDER_ETFS})
    if not xb:
        return {}
    has_nav = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='etf_nav'").fetchone()
    if not has_nav:
        return {}
    bars = load_bars_for_day(xb, day)
    day_str = day.isoformat()
    over: dict[str, float] = {}
    for code in xb:
        cls = float((bars.get(code) or {}).get("close") or 0.0)
        if cls <= 0.0:
            continue
        row = conn.execute(
            "SELECT unit_nav FROM etf_nav WHERE code = ? AND as_of < ? AND unit_nav > 0 ORDER BY as_of DESC LIMIT 1",
            (code, day_str),
        ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT unit_nav FROM etf_nav WHERE code = ? AND as_of <= ? AND unit_nav > 0 ORDER BY as_of DESC LIMIT 1",
                (code, day_str),
            ).fetchone()
        nav = float(row[0]) if (row and row[0]) else 0.0
        if nav > 0.0:
            prem = cls / nav - 1.0
            if prem > PREMIUM_GATE_THRESHOLD:
                over[code] = round(prem, 6)
    return over


def _queue_initial_orders(
    conn: sqlite3.Connection,
    account_id: str,
    strategy_kind: str,
    strategy_ref: str,
    opening_cash: float,
    start_day: date,
    target_provider: Callable | None = None,
    created_at_override: str | None = None,
) -> int:
    active_lev, _, _ = _boost_leverage(strategy_ref, start_day)
    target_cap = round(float(opening_cash) * active_lev, 2)
    basket = (
        target_provider(strategy_kind, strategy_ref, target_cap, start_day, set())
        if target_provider
        else compute_target_basket(strategy_kind, strategy_ref, target_cap, start_day, set(),
                                   latest_release=strategy_kind == "nn_shadow" and start_day == latest_bar_date())
    )
    missing = set(basket.get("pending_codes", []))
    over_prem = (
        _over_premium_cross_border_codes(conn, [item["code"] for item in basket["items"]], start_day)
        if is_premium_gate_account(account_id)
        else {}
    )
    all_pending = sorted(missing | set(over_prem))
    if _monthly_scheme(strategy_kind, strategy_ref) and all_pending:
        _save_quote_gaps(conn, account_id, start_day, all_pending)
        if missing:
            conn.execute("UPDATE port_paper_account SET last_rebal_day=NULL WHERE account_id=?", (account_id,))
    blocked = _quote_scope(missing, strategy_ref) | set(over_prem)
    exec_day = next_trading_day("SSE", start_day).isoformat()
    eff_from = str((basket.get("snapshot") or {}).get("effective_from_day") or "")
    if eff_from and eff_from > exec_day:
        exec_day = eff_from
    signal_day = start_day.isoformat()
    now_iso = created_at_override or _now_iso()
    exec_day = _executable_open(exec_day, now_iso)
    created = 0
    for item in basket["items"]:
        if item["qty"] <= 0 or item["code"] in blocked:
            continue
        order_id = f"{account_id}:{signal_day}:BUY:{item['code']}"
        conn.execute(
            """INSERT OR IGNORE INTO port_paper_order
               (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, 'PENDING', ?, ?)""",
            (
                order_id,
                account_id,
                signal_day,
                exec_day,
                item["code"],
                item["name"],
                int(item["qty"]),
                f"建仓委托 · {item['note']}{_snapshot_note(basket)}",
                now_iso,
            ),
        )
        created += 1
    return created


def create_portfolio(
    account_id: str,
    name: str,
    category: str,
    strategy_kind: str,
    strategy_ref: str,
    opening_cash: float = DEFAULT_OPENING_CASH,
    rebalance_days: int = 20,
    band_threshold: float | None = None,
    start_day: date | None = None,
    db_path: Path | str | None = None,
    target_provider: Callable | None = None,
    created_at_override: str | None = None,
) -> dict:
    """幂等创建单个组合模拟账户，并在 `start_day` 写入起始净值与次一交易日开盘整手建仓委托。"""
    day = start_day or latest_bar_date()
    day_str = day.isoformat()
    now_iso = created_at_override or _now_iso()
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        existing = conn.execute(
            "SELECT account_id FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if existing:
            pending_cnt = conn.execute(
                "SELECT COUNT(*) FROM port_paper_order WHERE account_id = ? AND status = 'PENDING'",
                (account_id,),
            ).fetchone()[0]
            return {"account_id": account_id, "name": name, "created": False, "orders_queued": pending_cnt}

        with conn:
            conn.execute(
                """INSERT INTO port_paper_account
                   (account_id, name, category, strategy_kind, strategy_ref, opening_cash, cash,
                    rebalance_days, band_threshold, status, start_day, current_day, last_rebal_day, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)""",
                (
                    account_id,
                    name,
                    category,
                    strategy_kind,
                    strategy_ref,
                    float(opening_cash),
                    float(opening_cash),
                    int(rebalance_days),
                    None if band_threshold is None else float(band_threshold),
                    day_str,
                    day_str,
                    day_str,
                    now_iso,
                ),
            )
            conn.execute(
                """INSERT OR IGNORE INTO port_paper_nav
                   (account_id, trading_date, nav, cash, market_value, unit_nav)
                   VALUES (?, ?, ?, ?, 0.0, 1.0)""",
                (account_id, day_str, float(opening_cash), float(opening_cash)),
            )
            orders_queued = _queue_initial_orders(
                conn,
                account_id,
                strategy_kind,
                strategy_ref,
                float(opening_cash),
                day,
                target_provider=target_provider,
                created_at_override=now_iso,
            )
    return {"account_id": account_id, "name": name, "created": True, "orders_queued": orders_queued}


def ensure_default_portfolios(
    start_day: date | None = None,
    db_path: Path | str | None = None,
    target_provider: Callable | None = None,
    include_batch_only: bool = True,
) -> list[dict]:
    """按目录补建独立的百万模拟盘，复用原户，缺信号的方案单独重试。"""
    day = start_day or latest_bar_date()
    results = []
    catalog = alloc_engine.fund_portfolios
    batch_only = {catalog.NASDAQ_TILT, *catalog.MAINLINE_OBS, *catalog.V2_FAMILY_OBS}
    for spec in DEFAULT_PORTFOLIOS:
        if not include_batch_only and spec["strategy_ref"] in batch_only:
            continue
        spec_start = day
        spec_cash = spec["opening_cash"]
        spec_created_at = None
        base_cur_day: str | None = None
        if is_premium_gate_account(spec["account_id"]):
            base_id = paired_premium_account_id(spec["account_id"])
            if base_id:
                with closing(_connect(db_path)) as conn:
                    init_schema(conn)
                    base_row = conn.execute(
                        "SELECT start_day, current_day, opening_cash FROM port_paper_account WHERE account_id = ?",
                        (base_id,),
                    ).fetchone()
                    if base_row and base_row["start_day"]:
                        spec_start = date.fromisoformat(str(base_row["start_day"]))
                        spec_cash = float(base_row["opening_cash"])
                        base_cur_day = str(base_row["current_day"] or base_row["start_day"])
                        if spec_start < datetime.now(BJ).date():
                            spec_created_at = f"{spec_start.isoformat()}T15:30:00+08:00"
        try:
            res = create_portfolio(
                **{**spec, "opening_cash": spec_cash},
                start_day=spec_start,
                db_path=db_path,
                target_provider=target_provider,
                created_at_override=spec_created_at,
            )
            if res.get("created") and base_cur_day and base_cur_day > spec_start.isoformat():
                step_portfolio(
                    spec["account_id"],
                    date.fromisoformat(base_cur_day),
                    db_path=db_path,
                    target_provider=target_provider,
                )
        except alloc_engine.SignalUnavailable as exc:
            res = dict(account_id=spec["account_id"], name=spec["name"], created=False, orders_queued=0,
                       status="WAITING_SIGNAL", message=str(exc))
        results.append(res)
    # 对齐既有默认账户的命名与轮动周期配置（不动资金、净值、持仓与挂单）
    with closing(_connect(db_path)) as conn:
        with conn:
            for spec in DEFAULT_PORTFOLIOS:
                conn.execute(
                    """UPDATE port_paper_account
                       SET name = ?, category = ?, rebalance_days = ?, band_threshold = ?
                       WHERE account_id = ?
                         AND (name != ? OR category != ? OR rebalance_days != ? OR COALESCE(band_threshold, -1.0) != ?)""",
                    (
                        spec["name"],
                        spec["category"],
                        int(spec["rebalance_days"]),
                        spec["band_threshold"],
                        spec["account_id"],
                        spec["name"],
                        spec["category"],
                        int(spec["rebalance_days"]),
                        -1.0 if spec["band_threshold"] is None else float(spec["band_threshold"]),
                    ),
                )
    return results


def toggle_portfolio(account_id: str, db_path: Path | str | None = None) -> str:
    """一键暂停或恢复模拟账户。"""
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        row = conn.execute(
            "SELECT status FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"未找到模拟账户: {account_id}")
        new_status = "PAUSED" if row["status"] == "RUNNING" else "RUNNING"
        with conn:
            conn.execute(
                "UPDATE port_paper_account SET status = ? WHERE account_id = ?",
                (new_status, account_id),
            )
    return new_status


def _has_open(bar: dict | None) -> bool:
    price = bar.get("open") if bar else None
    return price is not None and isfinite(price) and price > 0 and bar.get("volume", 0) > 0


def _check_limit_blocked(side: str, bar: dict) -> str | None:
    """检查停牌、无参考价、开盘一字涨停不买、开盘一字跌停不卖。

    `bar["prev_close"]` 应已是除权除息后的参考价；复牌首日取停牌前最后收盘价，
    连参考价都没有（新上市首日或行情缺失）就不撮合，等有参考价再成交。
    """
    if not _has_open(bar):
        return "停牌/无行情"
    prev_close = bar.get("prev_close")
    open_px = float(bar["open"])
    if prev_close is None or prev_close <= 0:
        return "无前收盘参考价（新上市首日或行情缺失），无法判定涨跌停"
    inst_type = bar.get("instrument_type") or _instrument_type_of(bar["code"])
    lim = _limit_ratio(bar["code"], inst_type, bar)
    digits = 3 if inst_type == "ETF" else 2
    eps = 0.0005 if inst_type == "ETF" else 0.005
    upper = round(prev_close * (1.0 + lim), digits)
    lower = round(prev_close * (1.0 - lim), digits)
    if side == "BUY" and open_px >= upper - eps:
        return f"开盘涨停({open_px:.{digits}f}≥{upper:.{digits}f})无法买入"
    if side == "SELL" and open_px <= lower + eps:
        return f"开盘跌停({open_px:.{digits}f}≤{lower:.{digits}f})无法卖出"
    return None


def _should_rebalance(
    account: sqlite3.Row,
    positions: dict[str, dict],
    nav: float,
    day: date,
    target_class_weights: dict[str, float] | None,
) -> tuple[bool, str, str]:
    """判定是否触发再平衡，返回 `(是否触发, 模式 'full'|'stock_only'|'', 原因)`。

    - 偏离带模式：按**可投资持仓市值合计**（剔除整手取整残留现金）计算各大类内部相对权重，
      防止因 100 万整手取整留下约 6.76% 现金余款导致每日高频误触发再平衡；
    - 兼有偏离带与定期周期（如 `core_band_rebal`）时：未破偏离带但到达定期周期，
      只对股票仓内部按实证规则轮动（`stock_only`），ETF 大类仓位保持不动。
    """
    rebal_days = int(account["rebalance_days"] or 0)
    if account["account_id"] == "PORT:core_band_rebal" and rebal_days == 0:
        rebal_days = 20
    band = account["band_threshold"]
    last_rebal = date.fromisoformat(account["last_rebal_day"] or account["start_day"])
    total_mv = sum(pos["market_value"] for pos in positions.values())

    if band is not None and float(band) > 0 and nav > 0 and target_class_weights:
        denom = total_mv if total_mv > 0 else nav
        actual_buckets: dict[str, float] = {}
        for code, pos in positions.items():
            bucket = _asset_bucket(code, pos["instrument_type"])
            actual_buckets[bucket] = actual_buckets.get(bucket, 0.0) + pos["market_value"] / denom
        all_buckets = set(actual_buckets) | set(target_class_weights)
        worst_bucket = ""
        worst_drift = 0.0
        for b in all_buckets:
            drift = abs(actual_buckets.get(b, 0.0) - target_class_weights.get(b, 0.0))
            if drift > worst_drift:
                worst_drift = drift
                worst_bucket = b
        if worst_drift >= float(band) - 1e-12:
            return True, "full", (
                f"偏离带触发（{worst_bucket} 占持仓 {actual_buckets.get(worst_bucket, 0.0) * 100:.2f}% "
                f"vs 目标 {target_class_weights.get(worst_bucket, 0.0) * 100:.2f}%，"
                f"偏离 {worst_drift * 100:.2f}% ≥ ±{float(band) * 100:.0f}%）"
            )

    if rebal_days > 0 and day > last_rebal:
        elapsed = len(trading_days_between("SSE", last_rebal, day)) - 1
        if elapsed >= rebal_days:
            if band is not None and float(band) > 0 and target_class_weights and "STOCK" in target_class_weights:
                return True, "stock_only", f"股票仓到达 {rebal_days} 交易日轮动周期（大类未破偏离带，ETF 保持不动）"
            return True, "full", f"到达 {rebal_days} 交易日再平衡周期"

    return False, "", ""


def _snapshot_note(basket: dict) -> str:
    snap = basket.get("snapshot") or {}
    if not snap:
        return ""
    if "monthly" in snap:
        return " · " + snap["monthly"]
    if "decision_id" in snap:
        return f" · AI投委会决议 {snap['decision_id']}（盘前生效日 {snap.get('effective_from_day', '')}）"
    if "basket_rebalance_day" in snap:
        published = f"，北京时间 {snap['published_bj']} 发布" if snap.get("published_bj") else ""
        return f" · {'沿用' if snap.get('carried') else '当期'}{snap['basket_rebalance_day']}调仓篮子（估值日 {snap.get('signal_day', '')}{published}）"
    return ""


def _buy_cost(kind: str, qty: int, price: float) -> float:
    gross = trade_amount(qty, price)
    return round(gross + calc_fee(kind, "BUY", gross), 2)


def _affordable_buy_qty(code: str, inst_type: str, price: float, req_qty: int, cash: float) -> int:
    """现金能买到的股数（不超过委托数，含手续费，按整手取整）。"""
    fee_rate = ETF_FEE_RATE if inst_type == "ETF" else STOCK_BUY_FEE_RATE
    if _buy_cost(inst_type, req_qty, price) <= cash:
        return req_qty
    qty = min(req_qty, calc_buy_lots(code, inst_type, price, (cash + .01) / (1.0 + fee_rate)))
    star = inst_type == "STOCK" and code.startswith(("688", "689"))
    while qty > 0 and _buy_cost(inst_type, qty, price) > cash:
        qty -= 1 if star else 100   # 费用四舍五入差几分钱时少买一手，保证现金非负
        if star and qty < 200:
            qty = 0
    return max(qty, 0)


def restore_position_costs(conn, account_id, positions):
    """用成交与送转重新计算移动均价，恢复旧仓四位小数舍入前的持仓成本。"""
    if not positions:
        return
    costs = {}
    tainted = set()
    for code, side, qty, price, fee in conn.execute(
        """SELECT code, side, qty, price, fee FROM (
               SELECT code, side, qty, price, fee, trading_date AS day, rowid AS seq
               FROM port_paper_fill WHERE account_id = ?
               UNION ALL
               SELECT code, 'SPLIT', shares_added, 0, 0, ex_date, 0
               FROM port_paper_corp_action WHERE account_id = ? AND shares_added <> 0
           ) ORDER BY day, seq""", (account_id, account_id)
    ):
        if code in tainted:
            continue
        held, cost = costs.get(code, (0, 0.0))
        if side == "SPLIT":
            if _finite_number(qty):
                costs[code] = held + qty, cost
            else:
                tainted.add(code)
        elif not _valid_fill_values(side, qty, price, fee):
            tainted.add(code)
        elif side == "BUY":
            costs[code] = held + qty, cost + round(trade_amount(qty, price) + fee, 2)
        elif side == "SELL":
            if held <= 0 or qty > held:
                tainted.add(code)
            else:
                costs[code] = held - qty, cost * (held - qty) / held
    for position in positions:
        if position["code"] in tainted:
            continue
        qty, cost = costs.get(position["code"], (0, 0.0))
        if qty == position["qty"] and qty > 0:
            position["avg_cost"] = cost / qty


def _queue_differences(conn, account_id, day, positions, basket, reason, stock_only=False, *, complete=True):
    blocked = {row[0] for row in conn.execute(
        "SELECT code FROM port_paper_order WHERE account_id=? AND status='PENDING'", (account_id,))}
    blocked.update(basket.get("pending_codes", []))
    day_str = day.isoformat()
    created_at = _now_iso()
    effective = str((basket.get("snapshot") or {}).get("effective_from_day") or "")
    planned = max(effective, next_trading_day("SSE", day).isoformat())
    execution = _executable_open(planned, created_at)
    targets = {item["code"]: item for item in basket["items"] if item["qty"] > 0}
    count = 0
    for code in sorted((positions.keys() | targets.keys()) - blocked):
        current = positions.get(code)
        target = targets.get(code)
        security = current or target
        kind = security["instrument_type"]
        if stock_only and kind != "STOCK":
            continue
        held = current["qty"] if current else 0
        desired = target["qty"] if target else 0
        if desired < held:
            side = "SELL"
            quantity = calc_sell_diff_lots(code, kind, held, desired)
            action = "超配减仓" if desired else "清仓(跌出目标/缓冲区)"
        else:
            side = "BUY"
            difference = desired - held
            if kind == "STOCK" and code.startswith(("688", "689")):
                quantity = difference if difference >= 200 else 0
            else:
                quantity = difference // 100 * 100
            action = "低配补仓" if held else "新入选建仓"
        if quantity:
            note = f"{reason} · {action}{_snapshot_note(basket)}"
            count += conn.execute(
                """INSERT OR IGNORE INTO port_paper_order
                   (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)""",
                (f"{account_id}:{day_str}:{side}:{code}", account_id, day_str, execution,
                 code, security["name"], side, quantity, note, created_at)).rowcount
    if complete:
        conn.execute("UPDATE port_paper_account SET last_rebal_day=? WHERE account_id=?", (day_str, account_id))
    return count


def _quote_gaps(conn, account_id, day):
    return {row[0] for row in conn.execute(
        "SELECT code FROM port_paper_quote_gap WHERE account_id=? AND month=?",
        (account_id, day.isoformat()[:7]))}


def _save_quote_gaps(conn, account_id, day, codes):
    month = day.isoformat()[:7]
    conn.execute("DELETE FROM port_paper_quote_gap WHERE account_id=? AND month=?", (account_id, month))
    conn.executemany("INSERT INTO port_paper_quote_gap (account_id,month,code) VALUES (?,?,?)",
                     [(account_id, month, code) for code in codes])


def _monthly_due(account, day, conn=None):
    if not _monthly_scheme(account["strategy_kind"], account["strategy_ref"]) or account["rebalance_days"] != 0:
        return False
    if (account["last_rebal_day"] or account["start_day"])[:7] < day.isoformat()[:7]:
        return True
    # 杠杆/全天候多引擎方案：每周首个交易日或当前杠杆与目标挡位偏差 >= 0.25 时自动调齐（避免长期卡在 1.0x）
    # 5% 溢价留现盘若因海外 ETF 溢价超限主动留现，杠杆偏低属预期行为，由 _quote_gaps 每日盯溢价回落即可
    fp = alloc_engine.fund_portfolios
    if (
        not is_premium_gate_account(account["account_id"])
        and (account["strategy_ref"] in fp.VANGUARD_BOOST_SPECS or account["strategy_ref"] in fp.APEX_CTA_SPECS)
        and conn is not None
    ):
        prev_day_s = str(account["current_day"] or account["start_day"])
        is_new_week = pd.Timestamp(day).to_period("W") != pd.Timestamp(prev_day_s).to_period("W")
        if is_new_week or account["strategy_ref"] != fp.VANGUARD_ADAP15:
            active_lev, _, _ = _boost_leverage(account["strategy_ref"], day)
            row = conn.execute(
                "SELECT nav, market_value FROM port_paper_nav WHERE account_id=? ORDER BY trading_date DESC LIMIT 1",
                (account["account_id"],),
            ).fetchone()
            if row and float(row["nav"]) > 0 and float(row["market_value"]) > 0:
                cur_lev = float(row["market_value"]) / float(row["nav"])
                if abs(cur_lev - active_lev) >= 0.25:
                    return True
    return conn is not None and bool(_quote_gaps(conn, account["account_id"], day))


def _monthly_orders(conn, account, day, nav, positions, target_provider):
    active_lev, _, _ = _boost_leverage(account["strategy_ref"], day)
    target_cap = round(float(nav) * active_lev, 2)
    args = (account["strategy_kind"], account["strategy_ref"], target_cap, day, set(positions))
    try:
        basket = (target_provider(*args) if target_provider else
                  compute_target_basket(*args, held_values={code: pos["market_value"] for code, pos in positions.items()},
                                        latest_release=account["strategy_kind"] == "nn_shadow" and day == latest_bar_date()))
    except alloc_engine.SignalUnavailable as exc:
        return dict(rebal_orders=0, rebal_reason=f"已估值，等待本月目标和行情。{exc}", waiting_signal=True)
    gaps = _quote_gaps(conn, account["account_id"], day)
    raw_missing = set(basket.get("pending_codes", []))
    pg5 = is_premium_gate_account(account["account_id"])
    over_prem = (
        _over_premium_cross_border_codes(conn, [item["code"] for item in basket["items"]], day)
        if pg5
        else {}
    )
    if over_prem:
        # 5% 溢价门禁仅拦截买入/加仓并保留预算为现金，不转配其他资产，不阻断正常减仓
        adjusted_items = []
        for item in basket["items"]:
            c = item["code"]
            if c in over_prem:
                held_q = int((positions.get(c) or {}).get("qty") or 0)
                if int(item["qty"]) > held_q:
                    item = {**item, "qty": held_q}
            adjusted_items.append(item)
        basket = {**basket, "items": adjusted_items}
    missing = raw_missing | set(over_prem)
    reason = "本月新目标"
    is_new_month = (account["last_rebal_day"] or account["start_day"])[:7] < day.isoformat()[:7]
    if gaps and not is_new_month:
        reason = "补齐本月待定目标"
        scope = _quote_scope(gaps, account["strategy_ref"])
        basket = {**basket, "items": [item for item in basket["items"] if item["code"] in scope]}
        positions = {code: pos for code, pos in positions.items() if code in scope}
        missing &= scope
    if missing != gaps:
        _save_quote_gaps(conn, account["account_id"], day, missing)
    waiting = bool(missing)
    if waiting:
        blocked_codes = _quote_scope(raw_missing, account["strategy_ref"]) | set(over_prem)
        basket = {**basket, "pending_codes": sorted(blocked_codes)}
        reason += f" · {len(missing)} 只等待行情或溢价恢复"
    count = _queue_differences(
        conn, account["account_id"], day, positions, basket, reason,
        complete=not bool(raw_missing),
    )
    return dict(rebal_orders=count, rebal_reason=reason, snapshot=basket.get("snapshot", {}), waiting_signal=waiting)


def _advance_one_day(
    conn: sqlite3.Connection,
    account_id: str,
    day: date,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None,
    target_provider: Callable | None,
    actions_provider: Callable[[list[str], date], dict[str, dict]] | None,
) -> dict:
    """推进账户一个已确认行情到账的交易日：除权除息 → 撮合 → 收盘估值写净值 → 触发再平衡挂单。"""
    day_str = day.isoformat()
    acct = conn.execute("SELECT * FROM port_paper_account WHERE account_id = ?", (account_id,)).fetchone()
    pending_rows = conn.execute(
        """SELECT * FROM port_paper_order
           WHERE account_id = ? AND status = 'PENDING' AND exec_day <= ?
           ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, order_id""",
        (account_id, day_str),
    ).fetchall()
    positions: dict[str, dict] = {
        r["code"]: {
            "code": r["code"],
            "name": r["name"],
            "instrument_type": r["instrument_type"],
            "qty": int(r["qty"]),
            "avg_cost": float(r["avg_cost"]),
            "last_price": float(r["last_price"]),
            "market_value": float(r["market_value"]),
            "updated_day": r["updated_day"],
        }
        for r in conn.execute("SELECT * FROM port_paper_position WHERE account_id = ?", (account_id,)).fetchall()
        if int(r["qty"]) > 0
    }

    restore_position_costs(conn, account_id, positions.values())
    intraday = {row["code"]: row for row in conn.execute(
        """SELECT code, MAX(name) AS name, MAX(price) AS price, SUM(CASE WHEN side='BUY' THEN qty ELSE -qty END) AS qty
           FROM port_paper_fill WHERE account_id=? AND trading_date=? GROUP BY code""",
        (account_id, day_str))}
    needed_codes = sorted({r["code"] for r in pending_rows} | set(positions) | set(intraday))
    bars = bars_provider(needed_codes, day) if bars_provider else load_bars_for_day(needed_codes, day)
    bars = {code: dict(bar) for code, bar in bars.items()}   # 复权改价只作用于本次撮合，不污染调用方的行情
    events = (actions_provider or load_corporate_actions_for_day)(needed_codes, day) if needed_codes else {}
    for code, event in events.items():   # 涨跌停与参考价按除权除息后的前收盘校验
        bar = bars.get(code)
        if bar and bar.get("prev_close"):
            bar["prev_close_raw"] = bar["prev_close"]
            bar["prev_close"] = _ex_reference_close(bar, event)
    next_day_str = next_trading_day("SSE", day).isoformat()

    cash = float(acct["cash"])
    receivable_cash = float(acct["receivable_cash"] if "receivable_cash" in acct.keys() else 0.0)
    filled_buys = filled_sells = blocked_count = partial_count = cancelled_count = 0
    total_fees = fees_min5_diff = fees_backtest_equiv = dividend_cash = settled_dividend_cash = 0.0
    shares_added_total = 0

    def defer(order, why: str) -> None:
        conn.execute(
            "UPDATE port_paper_order SET exec_day = ?, reason = ? WHERE order_id = ?",
            (next_day_str, f"{order['reason']} · {day_str} {why}，顺延次日", order["order_id"]),
        )

    def settle(order, exec_qty: int, why: str) -> str:
        req_qty = int(order["qty"])
        status = "FILLED" if exec_qty >= req_qty else "PARTIAL"
        reason = order["reason"] if status == "FILLED" else (
            f"{order['reason']} | {day_str} 部分成交 {exec_qty}/{req_qty}，余 {req_qty - exec_qty} 未成：{why}")
        conn.execute(
            "UPDATE port_paper_order SET status = ?, filled_qty = ?, reason = ? WHERE order_id = ?",
            (status, exec_qty, reason, order["order_id"]),
        )
        return status

    with conn:
        # ⓪a 结算已到派息日（pay_date <= day）的在途现金红利（从 receivable_cash 转入可用 cash）
        due_rows = conn.execute(
            """SELECT code, ex_date, cash_amount FROM port_paper_corp_action
               WHERE account_id = ? AND settled = 0 AND cash_amount > 0
                 AND COALESCE(pay_date, ex_date) <= ?""",
            (account_id, day_str),
        ).fetchall()
        for due in due_rows:
            amt = float(due["cash_amount"])
            cash = round(cash + amt, 2)
            receivable_cash = round(max(0.0, receivable_cash - amt), 2)
            settled_dividend_cash += amt
            conn.execute(
                "UPDATE port_paper_corp_action SET settled = 1 WHERE account_id = ? AND code = ? AND ex_date = ?",
                (account_id, due["code"], due["ex_date"]),
            )

        # ⓪b 除权日按前一日收盘持仓：送转/ETF 拆分份额当日入账（总成本不变，均价摊薄）；
        #     现金红利若 pay_date <= day 直接入可用现金，否则先计入在途应收 receivable_cash（计净值但不可买股）
        changed_positions = []
        for code, event in sorted(events.items()):
            pos = positions.get(code)
            current_qty = pos["qty"] if pos else 0
            qty0 = current_qty - (intraday[code]["qty"] if code in intraday else 0)
            if qty0 <= 0:
                continue
            already_ca = conn.execute(
                "SELECT 1 FROM port_paper_corp_action WHERE account_id = ? AND code = ? AND ex_date = ?",
                (account_id, code, day_str),
            ).fetchone()
            if already_ca:
                continue
            cash_amount = round(qty0 * float(event["cash_per_share"]), 2)
            ratio = float(event["share_ratio"])
            split_mult = float(event.get("split_ratio") or (1.0 + ratio))
            rounding_mode = str(event.get("rounding_mode") or "floor")
            instrument = pos["instrument_type"] if pos else _instrument_type_of(code)
            if instrument == "ETF" and abs(split_mult - 1.0) > 1e-9:
                from invest.modules.data import etf_actions
                new_qty = etf_actions.apply_etf_split_shares(qty0, split_mult, rounding_mode)
                added = new_qty - qty0
            else:
                exact = round(qty0 * ratio)
                added = int(exact) if abs(qty0 * ratio - exact) < 1e-6 else int(qty0 * ratio + 1e-9)
            pay_day = str(event.get("pay_date") or next_day_str)
            if cash_amount > 0:
                if pay_day <= day_str:
                    cash = round(cash + cash_amount, 2)
                    settled_flag = 1
                    settled_dividend_cash += cash_amount
                else:
                    receivable_cash = round(receivable_cash + cash_amount, 2)
                    settled_flag = 0
            else:
                settled_flag = 1
            if added != 0:
                new_total_qty = current_qty + added
                if new_total_qty < 0:
                    raise ValueError(f"{code} 合份后数量小于当日已卖数量，请核对成交与折算记录")
                if new_total_qty == 0:
                    positions.pop(code, None)
                else:
                    if not pos:
                        pos = positions[code] = dict(code=code, name=intraday[code]["name"],
                                                     instrument_type=instrument, avg_cost=0.,
                                                     last_price=bars.get(code, {}).get("prev_close_raw") or
                                                     intraday[code]["price"] * split_mult + event["cash_per_share"])
                    pos["avg_cost"] = qty0 * pos["avg_cost"] / new_total_qty
                    pos["qty"] = new_total_qty
                    if code in intraday:
                        changed_positions.append(pos)
            dividend_cash += cash_amount
            shares_added_total += added
            conn.execute(
                """INSERT INTO port_paper_corp_action
                   (account_id, code, ex_date, pay_date, qty_before, cash_per_share, share_ratio,
                    cash_amount, shares_added, settled)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (account_id, code, day_str, pay_day, qty0, float(event["cash_per_share"]), ratio,
                 cash_amount, added, settled_flag),
            )
        if changed_positions:
            restore_position_costs(conn, account_id, changed_positions)

        # ① 撮合当日可执行委托（先卖后买）；只顺延被阻塞的那只证券，其余照常成交
        active_lev, max_lev, borrow_rate = _boost_leverage(acct["strategy_ref"], day)
        # 增压两融账户：负债（cash < 0）按实际自然日计扣 6% 年化融资利息
        if cash < 0.0 and borrow_rate > 0.0:
            prev_dt = date.fromisoformat(str(acct["current_day"] or acct["start_day"]))
            cal_days = max(1, (day - prev_dt).days)
            interest = round(abs(cash) * borrow_rate * cal_days / 365.0, 2)
            cash = round(cash - interest, 2)
        blocked_sells: list[str] = []
        for order in pending_rows:
            if _executable_open(day_str, order["created_at"]) > day_str:
                defer(order, "委托生成时已过开盘集合竞价")
                blocked_count += 1
                continue
            code = order["code"]
            side = order["side"]
            req_qty = int(order["qty"])
            bar = bars.get(code)
            block_reason = _check_limit_blocked(side, bar)
            if block_reason:
                blocked_count += 1
                if side == "SELL":
                    blocked_sells.append(code)
                defer(order, f"{block_reason}")
                continue

            open_px = float(bar["open"])
            inst_type = bar.get("instrument_type") or _instrument_type_of(code)
            sec_name = bar.get("name") or order["name"]

            if side == "SELL":
                pos = positions.get(code)
                if not pos or pos["qty"] <= 0:
                    conn.execute(
                        "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                        (f"{day_str} 无可卖持仓", order["order_id"]),
                    )
                    cancelled_count += 1
                    continue
                exec_qty = min(req_qty, pos["qty"])
                gross = trade_amount(exec_qty, open_px)
                fee = calc_fee(inst_type, "SELL", gross)
                cash = round(cash + gross - fee, 2)
                total_fees += fee
                fees_min5_diff += calc_fee_min5_diff(inst_type, "SELL", gross)
                fees_backtest_equiv += calc_fee_backtest_equiv("SELL", gross)
                remain = pos["qty"] - exec_qty
                if remain <= 0:
                    positions.pop(code, None)
                else:
                    pos["qty"] = remain
                    pos["last_price"] = open_px
                    pos["market_value"] = trade_amount(remain, open_px)
                    pos["updated_day"] = day_str
                conn.execute(
                    """INSERT OR REPLACE INTO port_paper_fill
                       (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                       VALUES (?, ?, ?, ?, ?, 'SELL', ?, ?, ?, ?)""",
                    (f"FILL:{order['order_id']}:{day_str}", account_id, day_str, code, sec_name,
                     exec_qty, open_px, fee, order["reason"]),
                )
                if settle(order, exec_qty, "持仓不足") == "PARTIAL":
                    partial_count += 1
                filled_sells += 1
            else:
                def _open_mv_step() -> float:
                    tot_v = 0.0
                    for pc, p in positions.items():
                        pb = bars.get(pc)
                        px_o = float(pb["open"]) if (pb and pb.get("open") and float(pb["open"]) > 0) else float(p["last_price"])
                        tot_v += trade_amount(int(p["qty"]), px_o)
                    return tot_v

                if active_lev > 1.0:
                    est_mv = _open_mv_step()
                    est_eq = max(cash + receivable_cash + est_mv, 0.0)
                    buying_power = cash + (active_lev - 1.0 + 0.03) * est_eq
                elif active_lev < 1.0:
                    est_mv = _open_mv_step()
                    est_eq = max(cash + receivable_cash + est_mv, 0.0)
                    reserved_cash = max(0.0, (1.0 - active_lev) * est_eq)
                    buying_power = max(0.0, cash - reserved_cash)
                else:
                    buying_power = cash
                exec_qty = _affordable_buy_qty(code, inst_type, open_px, req_qty, buying_power)
                if exec_qty < req_qty and blocked_sells:
                    blocked_count += 1
                    defer(order, f"卖出款待回笼（{','.join(blocked_sells)} 被阻塞，现金仅够 {exec_qty}/{req_qty}）")
                    continue
                if exec_qty <= 0:
                    conn.execute(
                        "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                        (f"{day_str} 可用现金不足1手", order["order_id"]),
                    )
                    cancelled_count += 1
                    continue
                gross = trade_amount(exec_qty, open_px)
                fee = calc_fee(inst_type, "BUY", gross)
                cash = round(cash - gross - fee, 2)
                total_fees += fee
                fees_min5_diff += calc_fee_min5_diff(inst_type, "BUY", gross)
                fees_backtest_equiv += calc_fee_backtest_equiv("BUY", gross)
                pos = positions.get(code)
                if pos:
                    new_qty = pos["qty"] + exec_qty
                    total_cost = pos["qty"] * pos["avg_cost"] + gross + fee
                    pos["qty"] = new_qty
                    pos["avg_cost"] = total_cost / new_qty
                    pos["last_price"] = open_px
                    pos["market_value"] = trade_amount(new_qty, open_px)
                    pos["updated_day"] = day_str
                else:
                    positions[code] = {
                        "code": code,
                        "name": sec_name,
                        "instrument_type": inst_type,
                        "qty": exec_qty,
                        "avg_cost": (gross + fee) / exec_qty,
                        "last_price": open_px,
                        "market_value": gross,
                        "updated_day": day_str,
                    }
                conn.execute(
                    """INSERT OR REPLACE INTO port_paper_fill
                       (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                       VALUES (?, ?, ?, ?, ?, 'BUY', ?, ?, ?, ?)""",
                    (f"FILL:{order['order_id']}:{day_str}", account_id, day_str, code, sec_name,
                     exec_qty, open_px, fee, order["reason"]),
                )
                if settle(order, exec_qty, "可用现金不足") == "PARTIAL":
                    partial_count += 1
                filled_buys += 1

        # ② 收盘价重估全部持仓并写净值（当日停牌用最后已知价；除权/拆分当日停牌按精确公式折算保持市值守恒）
        conn.execute("DELETE FROM port_paper_position WHERE account_id = ?", (account_id,))
        total_mv = 0.0
        for code, pos in sorted(positions.items()):
            bar = bars.get(code)
            if bar and bar.get("close"):
                close_px = float(bar["close"])
            elif code in events:
                ev = events[code]
                close_px = (float(pos["last_price"]) - float(ev["cash_per_share"])) / (1.0 + float(ev["share_ratio"]))
            else:
                close_px = float(pos["last_price"])
            pos["last_price"] = close_px
            pos["market_value"] = trade_amount(pos["qty"], close_px)
            pos["updated_day"] = day_str
            total_mv += pos["market_value"]
            conn.execute(
                """INSERT INTO port_paper_position
                   (account_id, code, name, instrument_type, qty, avg_cost, last_price, market_value, updated_day)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (account_id, pos["code"], pos["name"], pos["instrument_type"], pos["qty"],
                 pos["avg_cost"], pos["last_price"], pos["market_value"], pos["updated_day"]),
            )

        total_mv = round(total_mv, 2)
        nav = round(cash + receivable_cash + total_mv, 2)
        unit_nav = round(nav / float(acct["opening_cash"]), 6)
        conn.execute(
            """INSERT OR REPLACE INTO port_paper_nav
               (account_id, trading_date, nav, cash, receivable_cash, market_value, unit_nav)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (account_id, day_str, nav, cash, receivable_cash, total_mv, unit_nav),
        )
        # 净值归零保护：极端负债导致净资产 <= 0 时强制停机并撤掉未成买单，禁止负净值继续滚单
        if nav <= 0.0:
            conn.execute(
                "UPDATE port_paper_order SET status='CANCELLED', reason=? WHERE account_id=? AND status='PENDING' AND side='BUY'",
                (f"{day_str} 净资产归零保护停机", account_id),
            )
            conn.execute(
                "UPDATE port_paper_account SET cash = ?, receivable_cash = ?, current_day = ?, status = 'PAUSED' WHERE account_id = ?",
                (cash, receivable_cash, day_str, account_id),
            )
            return {
                "account_id": account_id, "trading_date": day_str, "status": "STOPPED_ZERO_EQUITY",
                "filled_buys": filled_buys, "filled_sells": filled_sells, "partial": partial_count,
                "cancelled": cancelled_count, "blocked": blocked_count, "dividend_cash": round(dividend_cash, 2),
                "settled_dividend_cash": round(settled_dividend_cash, 2), "shares_added": shares_added_total,
                "fees": round(total_fees, 2), "fees_min5_diff": round(fees_min5_diff, 2),
                "fees_backtest_equiv": round(fees_backtest_equiv, 2),
                "nav": nav, "cash": cash, "receivable_cash": receivable_cash, "market_value": total_mv,
                "unit_nav": unit_nav, "rebal_orders": 0, "rebal_reason": "净资产归零保护停机",
                "signal_day": day_str, "snapshot": {},
            }
        conn.execute(
            "UPDATE port_paper_account SET cash = ?, receivable_cash = ?, current_day = ? WHERE account_id = ?",
            (cash, receivable_cash, day_str, account_id),
        )

        # ③ 周期或偏离带触发再平衡：生成次一交易日差额委托（先卖超配/跌出缓冲区，再买低配/新入选）。
        rebal_orders = 0
        rebal_reason = ""
        snapshot_meta: dict = {}
        monthly = {}

        def basket_for(cap: float = nav):
            args = (acct["strategy_kind"], acct["strategy_ref"], cap, day, set(positions))
            if target_provider is not None:
                return target_provider(*args)
            return compute_target_basket(*args, held_values={code: pos["market_value"] for code, pos in positions.items()})

        static_cw = (
            _STATIC_CLASS_WEIGHTS.get(acct["strategy_ref"])
            if (target_provider is None and acct["strategy_kind"] == "allocation")
            else None
        )
        need_band_check = acct["band_threshold"] is not None and float(acct["band_threshold"]) > 0
        pre_basket = basket_for() if (need_band_check and static_cw is None) else None
        band_weights = static_cw if static_cw is not None else (pre_basket["class_weights"] if pre_basket else None)
        trigger, rebal_mode, rebal_reason = _should_rebalance(acct, positions, nav, day, band_weights)
        if trigger and target_provider is None and acct["strategy_ref"] == "nn4_all" and not _nn_signal_ready(day):
            trigger, rebal_reason = False, "三小神经名单未就绪或已过期，继续估值，暂缓轮动。"
        if _monthly_due(acct, day, conn):
            monthly = _monthly_orders(conn, acct, day, nav, positions, target_provider)
        elif trigger:
            basket = pre_basket or basket_for()
            if rebal_mode == "stock_only":
                stock_mv = sum(p["market_value"] for p in positions.values() if p["instrument_type"] == "STOCK")
                stock_target_w = (basket["class_weights"].get("STOCK") or 0.0)
                if stock_mv > 0 and stock_target_w > 0:
                    # 仅在股票仓内部轮动；若有多余可用现金，一并补到目标权重（不挪用 ETF 与在途红利）
                    fee_buf = 0.002 * nav
                    stock_budget = min(nav * stock_target_w, stock_mv + max(0.0, cash - fee_buf)) if stock_mv < nav * stock_target_w else stock_mv
                    basket = basket_for(stock_budget / stock_target_w)
            snapshot_meta = basket.get("snapshot") or {}
            rebal_orders = _queue_differences(conn, account_id, day, positions, basket, rebal_reason,
                                               rebal_mode == "stock_only")

    return {
        "account_id": account_id,
        "trading_date": day_str,
        "status": "OK",
        "filled_buys": filled_buys,
        "filled_sells": filled_sells,
        "partial": partial_count,
        "cancelled": cancelled_count,
        "blocked": blocked_count,
        "dividend_cash": round(dividend_cash, 2),
        "settled_dividend_cash": round(settled_dividend_cash, 2),
        "shares_added": shares_added_total,
        "fees": round(total_fees, 2),
        "fees_min5_diff": round(fees_min5_diff, 2),
        "fees_backtest_equiv": round(fees_backtest_equiv, 2),
        "nav": nav,
        "cash": cash,
        "receivable_cash": receivable_cash,
        "market_value": total_mv,
        "unit_nav": unit_nav,
        "rebal_orders": rebal_orders,
        "rebal_reason": rebal_reason,
        "signal_day": day_str,
        "snapshot": snapshot_meta,
        **monthly,
    }


def step_portfolio(
    account_id: str,
    day: date,
    db_path: Path | str | None = None,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
    target_provider: Callable | None = None,
    ready_provider: Callable[[date], bool] | None = None,
    actions_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
) -> dict:
    """推进单个组合模拟账户到交易日 `day`。

    账户 `current_day` 之后到 `day` 之间所有已收盘的交易日按日历顺序逐日补算（每天各用当天的行情和信号）；
    任何一天全市场日线没到账就停在那天，返回 NO_MARKET_DATA，不撮合、不写净值、不顺延委托。
    """
    day_str = day.isoformat()
    if not is_trading_day("SSE", day):
        return {"account_id": account_id, "trading_date": day_str, "status": "NON_TRADING_DAY"}

    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        acct = conn.execute("SELECT * FROM port_paper_account WHERE account_id = ?", (account_id,)).fetchone()
        if not acct:
            raise KeyError(f"未找到模拟账户: {account_id}")
        if acct["status"] != "RUNNING":
            return {"account_id": account_id, "trading_date": day_str, "status": "PAUSED"}
        if day_str < acct["start_day"]:
            return {"account_id": account_id, "trading_date": day_str, "status": "BEFORE_START"}

        current = date.fromisoformat(acct["current_day"] or acct["start_day"])
        if day <= current:
            already = next((row for row in _performance(conn, account_id).get(account_id, [])
                            if row["trading_date"] == day_str), None)
            if already:
                monthly = {}
                if day == current and _monthly_due(acct, day, conn):
                    with conn:
                        positions = {row["code"]: dict(row) for row in conn.execute(
                            "SELECT * FROM port_paper_position WHERE account_id=? AND qty>0", (account_id,))}
                        monthly = _monthly_orders(conn, acct, day, float(already["nav"]), positions, target_provider)
                return {"account_id": account_id, "trading_date": day_str, "status": "ALREADY_STEPPED",
                        "nav": float(already["nav"]), **monthly}
            return {"account_id": account_id, "trading_date": day_str, "status": "BEFORE_CURRENT_DAY",
                    "current_day": current.isoformat()}

        ready = ready_provider or market_day_ready
        results: list[dict] = []
        for d in trading_days_between("SSE", current + timedelta(days=1), day):
            if not ready(d):
                return {
                    "account_id": account_id,
                    "trading_date": d.isoformat(),
                    "requested_day": day_str,
                    "status": "NO_MARKET_DATA",
                    "stepped_days": [r["trading_date"] for r in results],
                    "message": f"{d.isoformat()} 全市场日线未落盘（不足 {MIN_MARKET_ROWS} 行）："
                               "未撮合、未写净值，委托仍停在原执行日",
                }
            results.append(_advance_one_day(conn, account_id, d, bars_provider, target_provider, actions_provider))

    last = results[-1]
    totals = {key: sum(r[key] for r in results)
              for key in ("filled_buys", "filled_sells", "partial", "cancelled", "blocked", "shares_added", "rebal_orders")}
    return {**last, **totals,
            "fees": round(sum(r["fees"] for r in results), 2),
            "fees_min5_diff": round(sum(r["fees_min5_diff"] for r in results), 2),
            "fees_backtest_equiv": round(sum(r["fees_backtest_equiv"] for r in results), 2),
            "dividend_cash": round(sum(r["dividend_cash"] for r in results), 2),
            "settled_dividend_cash": round(sum(r["settled_dividend_cash"] for r in results), 2),
            "stepped_days": [r["trading_date"] for r in results]}


def step_all_portfolios(
    day: date | None = None,
    db_path: Path | str | None = None,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
    target_provider: Callable | None = None,
    ready_provider: Callable[[date], bool] | None = None,
    actions_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
) -> list[dict]:
    """每日盘后补建可执行的方案，再推进运行中的模拟盘。"""
    target_day = day or latest_bar_date()
    if not is_trading_day("SSE", target_day):
        return []
    waiting = []
    if (ready_provider or market_day_ready)(target_day):
        registrations = ensure_default_portfolios(
            start_day=target_day, db_path=db_path, target_provider=target_provider, include_batch_only=False
        )
        waiting = [item for item in registrations if item.get("status") == "WAITING_SIGNAL"]
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        ids = [
            r["account_id"]
            for r in conn.execute(
                "SELECT account_id FROM port_paper_account WHERE status = 'RUNNING' ORDER BY rowid"
            ).fetchall()
        ]
    return waiting + [
        step_portfolio(aid, target_day, db_path=db_path, bars_provider=bars_provider,
                       target_provider=target_provider, ready_provider=ready_provider,
                       actions_provider=actions_provider)
        for aid in ids
    ]


def post_missing_dividend(conn, code, record_date, ex_date, pay_date, per_share):
    """补登已核实的纯现金分红，保留原始收盘快照和历史委托。调用方负责事务。"""
    if not (record_date < ex_date <= pay_date and per_share > 0):
        raise ValueError("请使用已实施的现金分红及对应的登记日、除息日和发放日")
    rows = conn.execute(
        """WITH bought AS (
               SELECT account_id, SUM(CASE WHEN side='BUY' THEN qty ELSE -qty END) AS qty
               FROM port_paper_fill WHERE code=? AND trading_date<=? GROUP BY account_id
           ), issued AS (
               SELECT account_id, SUM(shares_added) AS qty
               FROM port_paper_corp_action WHERE code=? AND ex_date<=? GROUP BY account_id
           )
           SELECT a.account_id, a.current_day, bought.qty + COALESCE(issued.qty,0) AS entitled
           FROM port_paper_account a JOIN bought USING (account_id) LEFT JOIN issued USING (account_id)
           WHERE a.current_day>=? AND NOT EXISTS (
               SELECT 1 FROM port_paper_corp_action c
               WHERE c.account_id=a.account_id AND c.code=? AND c.ex_date=?
           )""", (code, record_date, code, record_date, ex_date, code, ex_date)).fetchall()
    posted = []
    for row in rows:
        quantity = int(row["entitled"])
        if quantity <= 0:
            continue
        account = row["account_id"]
        through = row["current_day"]
        paid = pay_date <= through
        amount = round(per_share * quantity, 2)
        conn.execute(
            """INSERT INTO port_paper_corp_action
               (account_id,code,ex_date,pay_date,qty_before,cash_per_share,share_ratio,cash_amount,
                shares_added,settled,corrected_through) VALUES (?,?,?,?,?,?,0,?,0,?,?)""",
            (account, code, ex_date, pay_date, quantity, per_share, amount, int(paid), through))
        conn.execute(
            """UPDATE port_paper_account SET cash=ROUND(cash+?,2),
               receivable_cash=ROUND(receivable_cash+?,2) WHERE account_id=?""",
            (amount if paid else 0., 0. if paid else amount, account))
        posted.append(dict(account_id=account, code=code, ex_date=ex_date, qty=quantity, amount=amount))
    return posted


_TIMED_FILLS = """
    SELECT f.*, f.rowid AS sequence,
           o.qty AS requested_qty, o.status AS order_status,
           datetime(o.created_at, '+8 hours') AS order_time_bj,
           CASE WHEN julianday(a.created_at) <= julianday(o.created_at)
                  AND julianday(o.created_at) < julianday(f.trading_date || 'T09:25:00+08:00')
                THEN 0 ELSE 1 END AS replay
    FROM port_paper_fill f
    JOIN port_paper_account a ON a.account_id = f.account_id
    LEFT JOIN port_paper_order o
      ON o.account_id = f.account_id AND f.fill_id = 'FILL:' || o.order_id || ':' || f.trading_date
"""


def _finite_number(value) -> bool:
    return isinstance(value, (Real, Decimal)) and not isinstance(value, bool) and isfinite(float(value))


def _valid_fill_values(side, qty, price, fee) -> bool:
    return (
        side in ("BUY", "SELL")
        and _finite_number(qty) and qty > 0
        and _finite_number(price) and price > 0
        and _finite_number(fee) and fee >= 0
    )


def _fill_detail(row):
    item = dict(row)
    del item["sequence"]
    item["replay"] = bool(row["replay"])
    side_ok = row["side"] in ("BUY", "SELL")
    qty_ok = _finite_number(row["qty"]) and row["qty"] > 0
    price_ok = _finite_number(row["price"]) and row["price"] > 0
    fee_ok = _finite_number(row["fee"]) and row["fee"] >= 0
    if not qty_ok:
        item["qty"] = None if not _finite_number(row["qty"]) else row["qty"]
    if not price_ok:
        item["price"] = None if not _finite_number(row["price"]) else row["price"]
    if not fee_ok:
        item["fee"] = None if not _finite_number(row["fee"]) else row["fee"]
    if side_ok and qty_ok and price_ok and fee_ok:
        gross = trade_amount(row["qty"], row["price"])
        item["net_cash"] = round((gross if row["side"] == "SELL" else -gross) - row["fee"], 2)
    else:
        item["net_cash"] = None
    if row["order_status"] == "PARTIAL" and side_ok and qty_ok and price_ok and _finite_number(row["requested_qty"]) and row["requested_qty"] >= row["qty"]:
        remaining = row["requested_qty"] - row["qty"]
        unit = "份" if _instrument_type_of(row["code"]) == "ETF" else "股"
        reason = "可用现金不足" if row["side"] == "BUY" else "可卖持仓不足"
        item["unfilled_qty"] = remaining
        item["partial_note"] = (
            f"部分成交 · 原委托 {row['requested_qty']:,} {unit}，成交 {row['qty']:,} {unit}。"
            f"{reason}，余 {remaining:,} {unit}不再挂单。"
            f"未成交部分按成交价折合 {trade_amount(remaining, row['price']):,.2f} 元，未计入收支。"
        )
    return item


def _performance(conn, account_id=None):
    rows = conn.execute(
        f"""WITH fills AS (
               SELECT account_id, trading_date,
                      SUM(CASE WHEN typeof(fee) IN ('integer', 'real') AND fee >= 0 AND fee < 1e308 THEN fee ELSE 0 END) AS fees,
                      COUNT(*) AS trades, SUM(replay) AS replay
               FROM ({_TIMED_FILLS})
               WHERE (? IS NULL OR account_id = ?)
               GROUP BY account_id, trading_date
           )
           SELECT n.*, a.opening_cash, COALESCE(f.replay, 0) AS replay, COALESCE(f.fees, 0) AS fees,
                  COALESCE(f.trades, 0) AS trades
           FROM port_paper_nav n JOIN port_paper_account a USING (account_id)
           LEFT JOIN fills f USING (account_id, trading_date)
           WHERE (? IS NULL OR n.account_id = ?)
           ORDER BY n.account_id, n.trading_date""",
        (account_id, account_id, account_id, account_id),
    )
    adjustments = {}
    for event in conn.execute(
        """SELECT account_id,ex_date,pay_date,cash_amount,corrected_through FROM port_paper_corp_action
           WHERE corrected_through IS NOT NULL AND (? IS NULL OR account_id=?)""", (account_id, account_id)):
        adjustments.setdefault(event["account_id"], []).append(event)
    histories = {}
    for row in rows:
        item = dict(row)
        day = item["trading_date"]
        for event in adjustments.get(row["account_id"], ()):
            if event["ex_date"] <= day <= event["corrected_through"]:
                field = "cash" if (event["pay_date"] or event["ex_date"]) <= day else "receivable_cash"
                item[field] = round(item[field] + event["cash_amount"], 2)
                item["nav"] = round(item["nav"] + event["cash_amount"], 2)
                item["unit_nav"] = round(item["nav"] / item["opening_cash"], 6)
        histories.setdefault(row["account_id"], []).append(item)
    return histories


def _return_summary(history, start_day=None, index_prices=None):
    empty = dict(valuation_day=None, previous_day=None, daily_pnl=None, daily_return=None,
                 total_pnl=0., total_fees=0., replay_count=0, observation_start=start_day,
                 observation_pnl=None, observation_return=None, observation_days=0,
                 max_drawdown=None, current_drawdown=None, ret_5d=None, ret_20d=None,
                 win_rate=None, annual_vol=None, sharpe=None, return_over_dd=None,
                 excess_return=None)
    if not history:
        return empty
    latest = history[-1]
    anchor = next((row for row in reversed(history) if row["replay"]), history[0])
    previous = history[-2] if len(history) > 1 else None
    observed = latest["trading_date"] > anchor["trading_date"]
    window = [row for row in history if row["trading_date"] >= anchor["trading_date"]]
    navs = [float(row["nav"]) for row in window if row.get("nav") is not None and row["nav"] > 0]

    max_dd = cur_dd = ret_5d = ret_20d = win_rate = ann_vol = sharpe = ret_over_dd = excess_ret = None
    obs_ret = latest["nav"] / anchor["nav"] - 1 if observed and anchor["nav"] > 0 else None
    if len(navs) >= 2:
        peak = navs[0]
        worst_dd = 0.0
        for v in navs[1:]:
            if v > peak:
                peak = v
            dd = v / peak - 1.0
            if dd < worst_dd:
                worst_dd = dd
        max_dd = round(worst_dd, 6)
        cur_dd = round(navs[-1] / peak - 1.0, 6)
        daily_rets = [navs[i] / navs[i - 1] - 1.0 for i in range(1, len(navs))]
        win_rate = round(sum(1 for r in daily_rets if r > 0) / len(daily_rets), 4)
        if len(navs) >= 6:
            ret_5d = round(navs[-1] / navs[-6] - 1.0, 6)
        if len(navs) >= 21:
            ret_20d = round(navs[-1] / navs[-21] - 1.0, 6)
        if len(daily_rets) >= 5:
            mean_r = sum(daily_rets) / len(daily_rets)
            var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
            std_r = math.sqrt(var_r) if var_r > 0 else 0.0
            ann_vol = round(std_r * math.sqrt(242.0), 6)
            if std_r > 1e-12:
                sharpe = round(((mean_r - 0.02 / 242.0) / std_r) * math.sqrt(242.0), 3)
        if obs_ret is not None and max_dd < -1e-6:
            ret_over_dd = round(obs_ret / abs(max_dd), 3)
        if obs_ret is not None and index_prices:
            d0, d1 = anchor["trading_date"], latest["trading_date"]
            p0, p1 = index_prices.get(d0), index_prices.get(d1)
            if p0 and p1 and p0 > 0:
                excess_ret = round(obs_ret - (p1 / p0 - 1.0), 6)

    return {
        "valuation_day": latest["trading_date"],
        "previous_day": previous["trading_date"] if previous else None,
        "daily_pnl": round(latest["nav"] - previous["nav"], 2) if previous else None,
        "daily_return": latest["nav"] / previous["nav"] - 1 if previous and previous["nav"] > 0 else None,
        "total_pnl": round(latest["nav"] - latest["opening_cash"], 2),
        "total_fees": round(sum(row["fees"] for row in history), 2),
        "replay_count": sum(row["replay"] for row in history),
        "observation_start": anchor["trading_date"],
        "observation_pnl": round(latest["nav"] - anchor["nav"], 2) if observed else None,
        "observation_return": obs_ret,
        "observation_days": sum(row["trading_date"] > anchor["trading_date"] for row in history),
        "max_drawdown": max_dd,
        "current_drawdown": cur_dd,
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "win_rate": win_rate,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "return_over_dd": ret_over_dd,
        "excess_return": excess_ret,
    }


def observation_series(history, index_code="000300"):
    if not history:
        return [], None
    start = _return_summary(history)["observation_start"]
    window = [row for row in history if row["trading_date"] >= start]
    first_buy = next((row["trading_date"] for row in window if row["trades"]), None)
    anchor = start if window[0]["replay"] else first_buy
    prices = {}
    if anchor:
        index = load_index_daily(index_code, date.fromisoformat(anchor), date.fromisoformat(window[-1]["trading_date"]))
        prices = {row.trading_date.isoformat(): row for row in index.itertuples()}
    base = None
    if anchor in prices:
        base = prices[anchor].close if window[0]["replay"] else prices[anchor].open
    complete = base is not None and pd.notna(base) and base > 0 and all(
        day in prices and pd.notna(prices[day].close) and prices[day].close > 0
        for day in (row["trading_date"] for row in window) if day >= anchor)
    series = []
    for row in window:
        day = row["trading_date"]
        benchmark = None
        if complete:
            benchmark = float(prices[day].close / base) if day >= anchor else 1.0
        series.append({"date": day, "normalized_nav": row["nav"] / window[0]["nav"],
                       "benchmark_normalized": benchmark})
    return series, (f"{anchor} 收盘" if window[0]["replay"] else f"{anchor} 开盘") if complete else None


def _portfolio_labels(account):
    name, category = account["name"], account["category"]
    ref = account["strategy_ref"]
    if ref == alloc_engine.DEFAULT_SCHEME and account["account_id"] == f"PORT:{ref}":
        category = "当前预填"
        current = alloc_engine.SCHEMES[ref]["short"]
        if name == f"{current} · 观察":
            name = current
    return dict(name=name, category=category)


def _fill_summary(batches, close_day):
    total = unsettled = 0
    fees = 0.
    latest = None
    for day, count, fee in batches:
        total += count
        if day > close_day:
            unsettled += count
            if _finite_number(fee) and fee >= 0:
                fees += fee
            latest = max(day, latest or day)
    return dict(fill_count=total, unsettled_count=unsettled, unsettled_fees=round(fees, 2), intraday_day=latest)


_LIVE_QUOTE_LOCK = threading.Lock()
_LIVE_QUOTE_CACHE: dict[str, tuple[float, dict]] = {}  # code -> (monotonic_ts, bar)
_LIVE_QUOTE_DAY: str = ""
_LIVE_QUOTE_TTL_SECONDS = 20.0


def _live_intraday_quotes(codes: list[str], day: date) -> dict[str, dict]:
    """带 20 秒 TTL 缓存的盘中并发实时行情拉取，专供模拟盘实时估值使用（不写库）。"""
    global _LIVE_QUOTE_DAY
    day_s = day.isoformat()
    uniq = sorted({str(c).strip() for c in codes if str(c).strip()})
    if not uniq:
        return {}
    now_m = time.monotonic()
    with _LIVE_QUOTE_LOCK:
        if _LIVE_QUOTE_DAY != day_s:
            _LIVE_QUOTE_CACHE.clear()
            _LIVE_QUOTE_DAY = day_s
        cached = {c: _LIVE_QUOTE_CACHE[c][1] for c in uniq
                  if c in _LIVE_QUOTE_CACHE and (now_m - _LIVE_QUOTE_CACHE[c][0]) < _LIVE_QUOTE_TTL_SECONDS}
    missing = [c for c in uniq if c not in cached]
    if missing:
        batches = [missing[i:i + 60] for i in range(0, len(missing), 60)]
        fetched: dict[str, dict] = {}
        if len(batches) == 1:
            fetched.update(fetch_live_morning_open_bars(batches[0], day))
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
                for part in pool.map(lambda b: fetch_live_morning_open_bars(b, day), batches):
                    fetched.update(part)
        stamp = time.monotonic()
        with _LIVE_QUOTE_LOCK:
            if _LIVE_QUOTE_DAY == day_s:
                for c, bar in fetched.items():
                    _LIVE_QUOTE_CACHE[c] = (stamp, bar)
        cached.update(fetched)
    return cached


def _live_quote_clock(quotes: dict[str, dict], codes: list[str]) -> str | None:
    best = ""
    for c in codes:
        ts = str((quotes.get(c) or {}).get("ts") or "")
        if len(ts) >= 14 and ts > best:
            best = ts
    if len(best) >= 14:
        return f"{best[8:10]}:{best[10:12]}:{best[12:14]}"
    return None


def _should_apply_live_overlay(now_bj: datetime) -> date | None:
    """仅在交易日 09:25 起允许对尚未收盘日结的模拟盘叠加实时盘中估值。"""
    today = now_bj.date()
    if (now_bj.hour, now_bj.minute) < (9, 25):
        return None
    if not is_trading_day("SSE", today):
        return None
    return today


def list_portfolios(db_path: Path | str | None = None, *, live_quotes: bool | None = None,
                    now_bj: datetime | None = None) -> list[dict]:
    """列出全部组合模拟账户及其最新净值、累计收益、持仓数、待执行委托数与成交数。"""
    use_live = (db_path is None) if live_quotes is None else bool(live_quotes)
    live_day = _should_apply_live_overlay(now_bj or datetime.now(BJ)) if use_live else None
    live_day_s = live_day.isoformat() if live_day else ""

    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        accts = conn.execute("SELECT * FROM port_paper_account ORDER BY rowid").fetchall()
        waiting = {row["account_id"]: _monthly_due(row, date.fromisoformat(row["current_day"] or row["start_day"]))
                   for row in accts}
        gaps = {}
        for account, code in conn.execute(
            """SELECT g.account_id, g.code FROM port_paper_quote_gap g
               JOIN port_paper_account a ON a.account_id=g.account_id
               WHERE g.month=substr(COALESCE(a.current_day, a.start_day),1,7) ORDER BY g.code"""
        ):
            gaps.setdefault(account, []).append(code)
        pos_counts = dict(
            conn.execute(
                "SELECT account_id, COUNT(*) FROM port_paper_position WHERE qty > 0 GROUP BY account_id"
            ).fetchall()
        )
        pos_by_acct: dict[str, list[tuple[str, int, float]]] = {}
        if live_day:
            for aid, code, qty, last_px in conn.execute(
                "SELECT account_id, code, qty, last_price FROM port_paper_position WHERE qty > 0"
            ):
                pos_by_acct.setdefault(aid, []).append((code, int(qty), float(last_px or 0.0)))
        pending = {row[0]: (row[1], row[2]) for row in conn.execute(
            "SELECT account_id, COUNT(*), MIN(exec_day) FROM port_paper_order WHERE status='PENDING' GROUP BY account_id")}
        daily_fills = {}
        for account, day, count, fee in conn.execute(
            "SELECT account_id, trading_date, COUNT(*), SUM(fee) FROM port_paper_fill GROUP BY account_id, trading_date"
        ):
            daily_fills.setdefault(account, []).append((day, count, fee))
        histories = _performance(conn)

    # 若当前处于交易日 09:25 后且存在尚未完成当日收盘日结的模拟盘，批量拉取实时盘中价
    live_bars: dict[str, dict] = {}
    if live_day:
        need_codes: set[str] = set()
        for a in accts:
            aid = a["account_id"]
            h = histories.get(aid, [])
            if h and h[-1]["trading_date"] < live_day_s and pos_by_acct.get(aid):
                for code, _, _ in pos_by_acct[aid]:
                    need_codes.add(code)
        if need_codes:
            live_bars = _live_intraday_quotes(list(need_codes), live_day)

    # 一次性读取沪深 300 收盘序列，供所有模拟盘计算同观察期超额收益
    all_dates = [row["trading_date"] for h in histories.values() for row in h if row.get("trading_date")]
    index_prices: dict[str, float] = {}
    if all_dates:
        try:
            idx_df = load_index_daily("000300", date.fromisoformat(min(all_dates)), date.fromisoformat(max(all_dates)))
            for r in idx_df.itertuples():
                if pd.notna(r.close) and float(r.close) > 0:
                    index_prices[r.trading_date.isoformat()] = float(r.close)
        except Exception:
            index_prices = {}

    items = []
    for a in accts:
        aid = a["account_id"]
        opening = float(a["opening_cash"])
        history = histories.get(aid, [])
        nav_row = history[-1] if history else None
        close_day = nav_row["trading_date"] if nav_row else ""
        fill_info = _fill_summary(daily_fills.get(aid, ()), close_day)

        is_live_quote = False
        live_quote_time = None
        eval_history = history
        if live_day and nav_row and close_day < live_day_s and live_bars:
            held_rows = pos_by_acct.get(aid) or []
            if held_rows and all(code in live_bars for code, _, _ in held_rows):
                live_mv = round(sum(
                    qty * float(live_bars[code]["close"])
                    for code, qty, _ in held_rows
                ), 2)
                # 若早盘 09:35 已有盘中成交，使用最新账户现金与应收；否则沿用昨收现金与应收
                use_intraday_acct = bool(fill_info["intraday_day"])
                live_cash = float(a["cash"]) if use_intraday_acct else float(nav_row["cash"])
                live_recv = float(a["receivable_cash"]) if use_intraday_acct else float(nav_row["receivable_cash"])
                live_nav = round(live_mv + live_cash + live_recv, 2)
                live_row = {
                    "trading_date": live_day_s,
                    "opening_cash": opening,
                    "nav": live_nav,
                    "unit_nav": round(live_nav / opening, 6) if opening > 0 else 1.0,
                    "market_value": live_mv,
                    "cash": live_cash,
                    "receivable_cash": live_recv,
                    "fees": float(fill_info["unsettled_fees"]) if use_intraday_acct else 0.0,
                    "trades": int(fill_info["unsettled_count"]) if use_intraday_acct else 0,
                    "replay": False,
                }
                eval_history = [*history, live_row]
                nav_row = live_row
                is_live_quote = True
                live_quote_time = _live_quote_clock(live_bars, [c for c, _, _ in held_rows])

        ending_nav = float(nav_row["nav"]) if nav_row else opening
        mv = float(nav_row["market_value"]) if nav_row else 0.0
        cash = float(nav_row["cash"]) if nav_row else opening
        receivable = float(nav_row["receivable_cash"]) if nav_row else 0.
        total_return = (ending_nav / opening - 1.0) if opening > 0 else 0.0
        is_default = aid in DEFAULT_ORDER_INDEX
        items.append({
            "account_id": aid,
            **_portfolio_labels(a),
            "strategy_kind": a["strategy_kind"],
            "strategy_ref": a["strategy_ref"],
            "opening_cash": opening,
            "cash": cash,
            "receivable_cash": receivable,
            "market_value": mv,
            "ending_nav": ending_nav,
            "unit_nav": float(nav_row["unit_nav"]) if nav_row else 1.0,
            "total_return": total_return,
            **_return_summary(eval_history, a["start_day"], index_prices=index_prices),
            "is_live_quote": is_live_quote,
            "live_quote_time": live_quote_time,
            "position_ratio": (mv / ending_nav) if ending_nav > 0 else 0.0,
            "rebalance_days": int(a["rebalance_days"]),
            "rebalance_rule": rebalance_label(a),
            "band_threshold": a["band_threshold"],
            "status": a["status"],
            "start_day": a["start_day"],
            "current_day": a["current_day"],
            "last_rebal_day": a["last_rebal_day"],
            "created_at": a["created_at"],
            "position_count": int(pos_counts.get(aid, 0)),
            "pending_count": pending.get(aid, (0, None))[0],
            "next_exec_day": pending.get(aid, (0, None))[1],
            "waiting_signal": waiting[aid] or aid in gaps,
            "waiting_codes": gaps.get(aid, []),
            **fill_info,
            "is_default": is_default,
            "sort_key": (0, DEFAULT_ORDER_INDEX[aid]) if is_default else (1, a["created_at"]),
        })
    items.sort(key=lambda x: x["sort_key"])
    return items


def _opening_auction_warning(fills) -> str:
    buys = [row for row in fills if row["side"] == "BUY"]
    if not buys:
        return ""
    day = min(row["trading_date"] for row in buys)
    orders = {}
    for row in buys:
        if row["trading_date"] == day:
            quantity, prices = orders.setdefault(row["code"], (0, set()))
            prices.add(round(row["price"] * 100))
            orders[row["code"]] = quantity + row["qty"], prices
    path = paths.STD_ROOT / "opening_auction" / f"{day}.parquet"
    if not path.is_file():
        return f"{day} 首日买入尚无开盘分笔核对，模拟按开盘价成交，实盘可能无法足量买入。"
    tape = pd.read_parquet(path)
    opening = tape[(tape["day"] == day) & (tape["time"] == "09:25") & (tape["source"] == "tdx")]
    checked = exceeded = over_half = 0
    for code, (quantity, prices) in orders.items():
        records = opening[opening["code"] == code]
        if len(records) != 1:
            continue
        record = records.iloc[0]
        lots = record["auction_lots"]
        if pd.isna(lots) or lots < 0 or pd.isna(record["price"]) or prices != {round(record["price"] * 100)}:
            continue
        checked += 1
        over_half += int(quantity > lots * 50)
        exceeded += int(quantity > lots * 100)
    if not checked:
        return f"{day} 首日买入未匹配到同价开盘分笔，实际可成交量未核实。"
    result = f"{over_half} 只模拟买入量超过当时显示成交量的一半，其中 {exceeded} 只超过全部显示量。"
    return (f"{day} 首日买入 {len(orders)} 只，按通达信 09:25 分笔核对了 {checked} 只。"
            f"{result}显示量不代表可买量。仅核首日，模拟收益按原账计算。")


def _pnl_by_security(positions, fills, dividends, account_pnl):
    rows = {}

    def entry(code, name):
        return rows.setdefault(code, dict(code=code, name=name, qty=0, market_value=0., bought=0.,
                                          sold=0., fees=0., dividend=0., trades=0))

    for position in positions:
        entry(position["code"], position["name"]).update(qty=position["qty"], market_value=position["market_value"])
    for trade in fills:
        if not _valid_fill_values(trade["side"], trade["qty"], trade["price"], trade["fee"]):
            continue
        row = entry(trade["code"], trade["name"])
        field = "bought" if trade["side"] == "BUY" else "sold"
        row[field] += trade_amount(trade["qty"], trade["price"])
        row["fees"] += trade["fee"]
        row["trades"] += 1
    for event in dividends:
        entry(event["code"], event["code"])["dividend"] += event["cash_amount"]
    for row in rows.values():
        for field in ("bought", "sold", "fees", "dividend"):
            row[field] = round(row[field], 2)
        row["pnl"] = round(row["market_value"] + row["sold"] - row["bought"] + row["dividend"] - row["fees"], 2)
    ordered = sorted(rows.values(), key=lambda row: (-row["pnl"], row["code"]))
    total = round(sum(row["pnl"] for row in ordered), 2)
    closed = [row for row in ordered if not row["qty"]]
    return dict(rows=ordered, total=total, closed_count=len(closed),
                closed_pnl=round(sum(row["pnl"] for row in closed), 2), difference=round(account_pnl - total, 2))


def _pending_estimates(orders: list[dict], positions: list[dict], cash: float, close_day: str) -> list[dict]:
    if not orders:
        return []
    quotes = load_bars_for_day({item["code"] for item in orders}, date.fromisoformat(close_day)) if close_day else {}
    reference, first, issues = _reference_auction(close_day, quotes)
    held = {row["code"]: int(row["qty"]) for row in positions}
    units = {row["code"]: row.get("updated_day") or close_day for row in positions}
    splits = split_events({item["code"] for item in orders if item["instrument_type"] == "ETF"})
    estimates = []
    available = cash
    cash_only = cash
    blocked_sales = False
    for exec_day, group in groupby(orders, key=lambda item: item["exec_day"]):
        buys = sells = fees = 0.
        missing = reduced = 0
        checked = exceeded = total = 0
        prior_day = close_day and close_day < exec_day
        checked_amounts, missing_amounts, excess_amounts = [], [], []
        first_times = {}
        projected = available
        bought = {}
        for item in group:
            code, side, kind = item["code"], item["side"], item["instrument_type"]
            price = quotes.get(code, {}).get("close")
            priced = pd.notna(price) and isfinite(price) and price > 0
            qty = int(item["qty"])
            total += 1
            volume = reference.get(code) if prior_day else None
            if code in splits and prior_day:
                events = splits[code]
                held[code] = split_quantity(events, held.get(code, 0), units.get(code, close_day), exec_day)
                units[code] = exec_day
                if priced:
                    price /= float(split_factor(events, close_day, exec_day))
                if volume:
                    volume = split_quantity(events, volume, close_day, exec_day)
            excess = max(0, qty - volume) if volume else None
            item.update(reference_shares=volume, reference_fraction=qty / volume if volume else None,
                        reference_excess_qty=excess, reference_excess_amount=None,
                        reference_first=first.get(code) if prior_day else None,
                        reference_issue=issues.get(code) if prior_day else "缺少执行日前的估价日")
            if prior_day and priced:
                amounts = checked_amounts if volume else missing_amounts
                amounts.append(trade_amount(qty, price))
                if excess:
                    item["reference_excess_amount"] = trade_amount(excess, price)
                    excess_amounts.append(item["reference_excess_amount"])
            if volume:
                checked += 1
                exceeded += int(qty > volume)
            elif item["reference_first"]:
                clock = item["reference_first"]
                first_times[clock] = first_times.get(clock, 0) + 1
            if side == "SELL":
                qty = min(held.get(code, 0), qty)
                held[code] = held.get(code, 0) - qty
                blocked_sales = blocked_sales or qty > 0
            item.update(estimate_qty=qty, estimate_price=None, estimate_amount=None, estimate_fee=None,
                        projected_qty=None, cash_only_qty=None)
            if not priced:
                if side == "SELL" and qty == 0:
                    item.update(estimate_amount=0., estimate_fee=0., projected_qty=0)
                    continue
                missing += 1
                projected = None
                if side == "BUY":
                    cash_only = None
                continue
            gross = trade_amount(qty, price)
            charge = calc_fee(kind, side, gross)
            item.update(estimate_price=price, estimate_amount=gross, estimate_fee=charge)
            fees += charge
            if side == "SELL":
                sells += gross
                item["projected_qty"] = qty
                if projected is not None:
                    projected = round(projected + gross - charge, 2)
            else:
                buys += gross
                if projected is not None:
                    filled = _affordable_buy_qty(code, kind, price, qty, projected)
                    item["projected_qty"] = filled
                    bought[code] = bought.get(code, 0) + filled
                    projected = round(projected - _buy_cost(kind, filled, price), 2)
                if cash_only is not None:
                    affordable = _affordable_buy_qty(code, kind, price, qty, cash_only)
                    if blocked_sales and affordable < qty:
                        affordable = 0
                    item["cash_only_qty"] = affordable
                    cash_only = round(cash_only - _buy_cost(kind, affordable, price), 2)
                    reduced += int(affordable < qty)
        balance = round(available + sells - buys - fees, 2) if available is not None and not missing else None
        estimates.append(dict(exec_day=exec_day, close_day=close_day or None, starting_cash=available,
                              auction_checked=checked, auction_missing=total - checked, auction_exceeded=exceeded,
                              auction_checked_amount=round(sum(checked_amounts), 2) if checked_amounts else None,
                              auction_missing_amount=round(sum(missing_amounts), 2) if missing_amounts else None,
                              auction_excess_amount=round(sum(excess_amounts), 2) if excess_amounts else None,
                              auction_excess_priced=len(excess_amounts),
                              auction_unpriced=total - len(checked_amounts) - len(missing_amounts) if prior_day else 0,
                              auction_first_times=[dict(time=clock, count=count) for clock, count in sorted(first_times.items())],
                              buys=round(buys, 2), sells=round(sells, 2), fees=round(fees, 2), missing=missing,
                              balance=balance, projected_balance=projected, cash_only_balance=cash_only, blocked_sales=blocked_sales,
                              cash_only_reduced=reduced if cash_only is not None else None))
        available = projected
        for code, qty in bought.items():
            held[code] = held.get(code, 0) + qty
    return estimates


def portfolio_detail(account_id: str, db_path: Path | str | None = None, *, include_history=False,
                     live_quotes: bool | None = None, now_bj: datetime | None = None) -> dict | None:
    """读取单个组合模拟盘完整详情：账户、净值序列（含沪深300对照）、持仓、明日挂单、历史成交。"""
    use_live = (db_path is None) if live_quotes is None else bool(live_quotes)
    live_day = _should_apply_live_overlay(now_bj or datetime.now(BJ)) if use_live else None
    live_day_s = live_day.isoformat() if live_day else ""
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        acct = conn.execute(
            "SELECT * FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if not acct:
            return None
        gaps = _quote_gaps(conn, account_id, date.fromisoformat(acct["current_day"] or acct["start_day"]))
        positions = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_position
                   WHERE account_id = ? AND qty > 0
                   ORDER BY market_value DESC, code""",
                (account_id,),
            ).fetchall()
        ]
        restore_position_costs(conn, account_id, positions)
        pending_orders = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_order
                   WHERE account_id = ? AND status = 'PENDING'
                   ORDER BY exec_day, CASE side WHEN 'SELL' THEN 0 ELSE 1 END, order_id""",
                (account_id,),
            ).fetchall()
        ]
        nav_rows = _performance(conn, account_id).get(account_id, [])
        all_fills = conn.execute(
            _TIMED_FILLS + " WHERE f.account_id = ? ORDER BY f.trading_date DESC, sequence DESC",
            (account_id,),
        ).fetchall()
        recent_fills = [_fill_detail(row) for row in all_fills[:30]]
        fills = [row for row in all_fills if nav_rows and row["trading_date"] <= nav_rows[-1]["trading_date"]]
        partial_orders = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_order
                   WHERE account_id = ? AND status = 'PARTIAL'
                   ORDER BY exec_day DESC, order_id LIMIT 20""",
                (account_id,),
            ).fetchall()
        ]
        corp_actions = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_corp_action
                   WHERE account_id = ? ORDER BY ex_date DESC, code LIMIT 20""",
                (account_id,),
            ).fetchall()
        ]
        close_day = nav_rows[-1]["trading_date"] if nav_rows else ""
        for order in pending_orders:
            order["instrument_type"] = _instrument_type_of(order["code"])
        estimates = _pending_estimates(pending_orders, positions, float(acct["cash"]), close_day)
        cross_review = ""
        history = [] if include_history else None
        if acct["strategy_kind"] == "allocation":
            cross_fills = fill_review(conn, all_fills, close_day, load_review_bars, history=history)
            scenario = premium_review(positions, pending_orders, db_path, close_day=close_day, gaps=gaps,
                                      conn=conn, load_bars=load_review_bars)
            cross_review = "\n\n".join(filter(None, (scenario, cross_fills)))
        fill_summary = _fill_summary(((row["trading_date"], 1, row["fee"]) for row in all_fills), close_day)
        trade_day = fill_summary["intraday_day"] or ""
        intraday = bool(trade_day)
        booked_dividends = [dict(row) for row in conn.execute(
            """SELECT code,ex_date,pay_date,qty_before,cash_per_share,cash_amount,corrected_through
               FROM port_paper_corp_action WHERE account_id=? AND cash_amount>0 AND ex_date<=?
               ORDER BY ex_date DESC,code""", (account_id, max(trade_day, close_day)))]
        dividends = [entry for entry in booked_dividends if entry["ex_date"] <= close_day]
        for entry in dividends:
            entry["paid"] = (entry["pay_date"] or entry["ex_date"]) <= close_day

    opening = float(acct["opening_cash"])
    last_nav = nav_rows[-1] if nav_rows else None
    is_live_quote = False
    live_quote_time = None
    eval_nav_rows = nav_rows
    if live_day and last_nav and close_day < live_day_s and positions:
        live_bars = _live_intraday_quotes([p["code"] for p in positions], live_day)
        if any(p["code"] in live_bars for p in positions):
            for p in positions:
                bar = live_bars.get(p["code"])
                if bar and bar.get("close"):
                    live_px = float(bar["close"])
                    prev_px = float(bar.get("prev_close") or p.get("last_price") or 0.0)
                    p["last_price"] = live_px
                    p["market_value"] = round(int(p["qty"]) * live_px, 2)
                    if prev_px > 0:
                        p["day_pnl"] = round((live_px - prev_px) * int(p["qty"]), 2)
                        p["day_pct"] = live_px / prev_px - 1.0
            live_mv = round(sum(float(p["market_value"]) for p in positions), 2)
            live_cash = float(acct["cash"]) if intraday else float(last_nav["cash"])
            live_recv = float(acct["receivable_cash"]) if intraday else float(last_nav["receivable_cash"])
            live_nav = round(live_mv + live_cash + live_recv, 2)
            live_row = {
                "trading_date": live_day_s,
                "opening_cash": opening,
                "nav": live_nav,
                "unit_nav": round(live_nav / opening, 6) if opening > 0 else 1.0,
                "market_value": live_mv,
                "cash": live_cash,
                "receivable_cash": live_recv,
                "fees": float(fill_summary["unsettled_fees"]) if intraday else 0.0,
                "trades": int(fill_summary["unsettled_count"]) if intraday else 0,
                "replay": False,
            }
            eval_nav_rows = [*nav_rows, live_row]
            last_nav = live_row
            is_live_quote = True
            live_quote_time = _live_quote_clock(live_bars, [p["code"] for p in positions])

    ending_nav = float(last_nav["nav"]) if last_nav else opening
    cash = float(last_nav["cash"]) if last_nav else opening
    receivable = float(last_nav["receivable_cash"]) if last_nav else 0.
    mv = float(last_nav["market_value"]) if last_nav else 0.0
    total_return = (ending_nav / opening - 1.0) if opening > 0 else 0.0
    summary = _return_summary(eval_nav_rows, acct["start_day"])
    holdings_nav = (sum(pos["market_value"] for pos in positions) + acct["cash"] + acct["receivable_cash"]
                    if (intraday and not is_live_quote) else ending_nav)

    nn_stale_warning = ""
    nn_auction_warning = ""
    if acct["strategy_kind"] == "allocation":
        nn_auction_warning = execution_review(all_fills, intraday_cash=acct["cash"] if intraday else None)
    nn_meta = None
    small_cap_return = None
    small_cap_start = None
    if acct["strategy_kind"] == "nn_shadow" or acct["strategy_ref"] == "dual_core_nn_balanced":
        ref_day = date.fromisoformat(str(acct["current_day"] or acct["start_day"]))
        import re
        for fill in recent_fills:
            if fill["trading_date"] > ref_day.isoformat():
                continue
            match = re.search(r"(?:沿用|当期)(\d{4}-\d{2}-\d{2})调仓篮子", fill["reason"] or "")
            if match:
                rebal = date.fromisoformat(match[1])
                age = _nn_basket_age(rebal, ref_day)
                nn_meta = dict(basket_rebalance_day=rebal.isoformat(), stale_days=age)
                if age > NN_STALE_TRADING_DAYS:
                    nn_stale_warning = f"最近成交使用的名单已沿用 {age} 个交易日，请核对最新信号。"
                break
        if nn_meta is None:
            nn_stale_warning = "近期成交未记录名单日期，历史盈亏仍按模拟账本显示。"
        if acct["strategy_ref"] == "nn4_all":
            nn_auction_warning = _opening_auction_warning(fills)
            small, small_cap_start = observation_series(nav_rows, "000852")
            if len(small) > 1 and small[-1]["benchmark_normalized"] is not None:
                small_cap_return = small[-1]["benchmark_normalized"] - 1

    observed_series, benchmark_start = observation_series(nav_rows)
    bench_map = {row["date"]: row["benchmark_normalized"] for row in observed_series}
    valid_fills = [row for row in fills if _valid_fill_values(row["side"], row["qty"], row["price"], row["fee"])]
    min5_extra = sum(calc_fee_min5_diff(_instrument_type_of(row["code"]), row["side"], trade_amount(row["qty"], row["price"]))
                     for row in valid_fills)
    backtest_extra = sum(calc_fee_backtest_equiv(row["side"], trade_amount(row["qty"], row["price"])) - row["fee"]
                         for row in valid_fills)

    nav_series = [
        {
            "date": r["trading_date"],
            "nav": float(r["nav"]),
            "cash": float(r["cash"]),
            "receivable_cash": float(r.get("receivable_cash") or 0.0),
            "market_value": float(r["market_value"]),
            "normalized_nav": float(r["nav"]) / opening,
            "benchmark_normalized": bench_map.get(r["trading_date"]),
        }
        for r in nav_rows
    ]

    benchmark_return = None
    if len(observed_series) > 1 and observed_series[-1]["benchmark_normalized"] is not None:
        benchmark_return = observed_series[-1]["benchmark_normalized"] - 1

    for p in positions:
        cost_total = float(p["avg_cost"]) * int(p["qty"])
        mv_i = float(p["market_value"])
        pnl = mv_i - cost_total
        p["unrealized_pnl"] = round(pnl, 2)
        p["unrealized_pct"] = (pnl / cost_total) if cost_total > 0 else 0.0
        p["weight"] = (mv_i / holdings_nav) if holdings_nav > 0 else 0.0

    buy_pending = sum(1 for o in pending_orders if o["side"] == "BUY")
    sell_pending = sum(1 for o in pending_orders if o["side"] == "SELL")
    floating = round(sum(item["unrealized_pnl"] for item in positions), 2)

    return {
        "account": {**dict(acct), **_portfolio_labels(acct)},
        **summary,
        "is_live_quote": is_live_quote,
        "live_quote_time": live_quote_time,
        "pnl_by_security": _pnl_by_security(positions, all_fills, booked_dividends, holdings_nav - opening),
        **fill_summary,
        "observation_series": observed_series,
        "observation_benchmark_return": benchmark_return,
        "benchmark_start": benchmark_start,
        "floating_pnl": floating,
        "other_pnl": None if intraday else round(ending_nav - opening - floating, 2) + 0.0,
        "min5_pnl": round(ending_nav - opening - min5_extra, 2),
        "backtest_cost_pnl": round(ending_nav - opening - backtest_extra, 2),
        "ending_nav": ending_nav,
        "cash": cash,
        "receivable_cash": receivable,
        "market_value": mv,
        "total_return": total_return,
        "position_ratio": (mv / ending_nav) if ending_nav > 0 else 0.0,
        "nn_stale_warning": nn_stale_warning,
        "nn_auction_warning": nn_auction_warning,
        "premium_review": cross_review,
        "premium_history": history,
        "waiting_codes": sorted(gaps),
        "nn_meta": nn_meta,
        "small_cap_return": small_cap_return,
        "small_cap_start": small_cap_start,
        "holdings": positions,
        "pending_orders": pending_orders,
        "pending_estimates": estimates,
        "buy_pending_count": buy_pending,
        "sell_pending_count": sell_pending,
        "recent_fills": recent_fills,
        "partial_orders": partial_orders,
        "corp_actions": corp_actions,
        "dividends": dividends,
        "dividend_income": round(sum(entry["cash_amount"] for entry in dividends), 2),
        "nav_series": nav_series,
    }


def _qt_symbol(code: str) -> str:
    c = str(code).strip()
    if c.startswith(("5", "6", "9")):
        return f"sh{c}"
    if c.startswith(("4", "8")):
        return f"bj{c}"
    return f"sz{c}"


def fetch_live_morning_open_bars(codes: list[str], day: date) -> dict[str, dict]:
    """盘中 09:35 批量从腾讯实时行情抓取当日真实开盘价与现价（严格校对当日日期防陈旧快照）。"""
    import requests

    target_ymd = day.strftime("%Y%m%d")
    uniq = sorted({str(c).strip() for c in codes if str(c).strip()})
    out: dict[str, dict] = {}
    if not uniq:
        return out

    for i in range(0, len(uniq), 50):
        batch = uniq[i:i + 50]
        q_str = ",".join(_qt_symbol(c) for c in batch)
        try:
            resp = requests.get(f"https://qt.gtimg.cn/q={q_str}", timeout=10)
            resp.encoding = "gbk"
        except Exception:
            continue
        for line in resp.text.strip().splitlines():
            if "~" not in line:
                continue
            parts = line.split("~")
            if len(parts) < 35:
                continue
            code = str(parts[2]).strip()
            ts = str(parts[30]).strip()
            if not ts.startswith(target_ymd):
                continue
            try:
                now_px = float(parts[3])
                prev_px = float(parts[4])
                open_px = float(parts[5])
                vol = float(parts[6])
            except (TypeError, ValueError):
                continue
            if open_px <= 0 or prev_px <= 0:
                continue
            inst_type = _instrument_type_of(code)
            out[code] = {
                "code": code,
                "name": str(parts[1]).strip(),
                "instrument_type": inst_type,
                "open": open_px,
                "close": now_px if now_px > 0 else open_px,
                "prev_close": prev_px,
                "volume": vol,
                "ts": ts,
            }
    return out


def fill_pending_orders_at_morning_open(day: date | None = None) -> dict:
    """交易日开盘后按真实开盘价撮合当日待执行模拟委托，补采仍使用开盘价，不提前推进 current_day 与收盘净值。

    盘后 16:10 官方 `step_all_portfolios(day)` 会自动跳过已成交委托，仅按交易所正式收盘价重估持仓、写入当日官方净值并推进 `current_day`。
    """
    from datetime import datetime, timezone, timedelta

    bj_now = datetime.now(timezone(timedelta(hours=8)))
    day = day or bj_now.date()
    day_str = day.isoformat()
    if not is_trading_day("SSE", day):
        return {"day": day_str, "skipped": True, "reason": "非交易日"}

    with closing(_connect()) as conn:
        init_schema(conn)
        acct_rows = conn.execute(
            """SELECT DISTINCT a.account_id
               FROM port_paper_account a
               JOIN port_paper_order o ON o.account_id = a.account_id
               WHERE a.status = 'RUNNING' AND o.status = 'PENDING' AND o.exec_day <= ?
               ORDER BY a.account_id""",
            (day_str,),
        ).fetchall()
        acct_ids = [r["account_id"] for r in acct_rows]
        if not acct_ids:
            return {"day": day_str, "accounts": 0, "filled_buys": 0, "filled_sells": 0, "note": "今日无待撮合开盘委托"}

        # 一次性拉齐所有涉及标的（待买/待卖 + 现有持仓）的实时开盘价
        all_codes: set[str] = set()
        for aid in acct_ids:
            for r in conn.execute(
                "SELECT code FROM port_paper_order WHERE account_id = ? AND status = 'PENDING' AND exec_day <= ?",
                (aid, day_str),
            ).fetchall():
                all_codes.add(r["code"])
            for r in conn.execute(
                "SELECT code FROM port_paper_position WHERE account_id = ? AND qty > 0",
                (aid,),
            ).fetchall():
                all_codes.add(r["code"])

        bars_all = fetch_live_morning_open_bars(sorted(all_codes), day)
        if not bars_all:
            return {"day": day_str, "accounts": len(acct_ids), "filled_buys": 0, "filled_sells": 0, "error": "实时开盘行情暂未获取到当日数据，保持PENDING等盘后撮合"}

        processed_at = _now_iso()[:19].replace("T", " ")
        next_day_str = next_trading_day("SSE", day).isoformat()
        tot_buys = tot_sells = tot_deferred = tot_cancelled = tot_partial = 0
        details: list[dict] = []

        for account_id in acct_ids:
            acct = conn.execute("SELECT * FROM port_paper_account WHERE account_id = ?", (account_id,)).fetchone()
            pending_rows = conn.execute(
                """SELECT * FROM port_paper_order
                   WHERE account_id = ? AND status = 'PENDING' AND exec_day <= ?
                   ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, order_id""",
                (account_id, day_str),
            ).fetchall()
            if not pending_rows:
                continue
            positions: dict[str, dict] = {
                r["code"]: {
                    "code": r["code"],
                    "name": r["name"],
                    "instrument_type": r["instrument_type"],
                    "qty": int(r["qty"]),
                    "avg_cost": float(r["avg_cost"]),
                    "last_price": float(r["last_price"]),
                    "market_value": float(r["market_value"]),
                    "updated_day": r["updated_day"],
                }
                for r in conn.execute("SELECT * FROM port_paper_position WHERE account_id = ?", (account_id,)).fetchall()
                if int(r["qty"]) > 0
            }
            restore_position_costs(conn, account_id, positions.values())
            needed = sorted({r["code"] for r in pending_rows} | set(positions.keys()))
            bars = {c: dict(bars_all[c]) for c in needed if c in bars_all}
            events = load_corporate_actions_for_day(needed, day) if needed else {}
            if events or any(_executable_open(day_str, order["created_at"]) > day_str for order in pending_rows):
                tot_deferred += len(pending_rows)
                details.append({"account_id": account_id, "filled_buys": 0, "filled_sells": 0,
                                "deferred": len(pending_rows), "cancelled": 0, "partial": 0,
                                "cash_after": acct["cash"], "note": "涉及权益事件或迟到委托，交由盘后按时序结算"})
                continue

            cash = float(acct["cash"])
            receivable_cash = float(acct["receivable_cash"] if "receivable_cash" in acct.keys() else 0.0)
            a_buys = a_sells = a_def = a_can = a_part = 0
            blocked_sells: list[str] = []
            unquoted_sells: list[str] = []

            with conn:
                # 幂等除权除息检查（与盘后共用同一唯一记录，不重复入账）
                due_rows = conn.execute(
                    """SELECT code, ex_date, cash_amount FROM port_paper_corp_action
                       WHERE account_id = ? AND settled = 0 AND cash_amount > 0
                         AND COALESCE(pay_date, ex_date) <= ?""",
                    (account_id, day_str),
                ).fetchall()
                for due in due_rows:
                    amt = float(due["cash_amount"])
                    cash = round(cash + amt, 2)
                    receivable_cash = round(max(0.0, receivable_cash - amt), 2)
                    conn.execute(
                        "UPDATE port_paper_corp_action SET settled = 1 WHERE account_id = ? AND code = ? AND ex_date = ?",
                        (account_id, due["code"], due["ex_date"]),
                    )
                if due_rows:
                    conn.execute("UPDATE port_paper_account SET cash = ?, receivable_cash = ? WHERE account_id = ?",
                                 (cash, receivable_cash, account_id))

                for order in pending_rows:
                    code = order["code"]
                    side = order["side"]
                    req_qty = int(order["qty"])
                    bar = bars.get(code)
                    if not _has_open(bar):
                        # 实时行情暂缺该标的，留 PENDING 交给 16:10 官方盘后撮合，绝不误取消
                        a_def += 1
                        if side == "SELL":
                            unquoted_sells.append(code)
                        continue
                    block_reason = _check_limit_blocked(side, bar)
                    if block_reason:
                        a_def += 1
                        if side == "SELL":
                            blocked_sells.append(code)
                        conn.execute(
                            "UPDATE port_paper_order SET exec_day = ?, reason = ? WHERE order_id = ?",
                            (next_day_str, f"{order['reason']} · {processed_at} {block_reason}，顺延次日", order["order_id"]),
                        )
                        continue

                    open_px = float(bar["open"])
                    inst_type = bar.get("instrument_type") or _instrument_type_of(code)
                    sec_name = bar.get("name") or order["name"]
                    fill_reason = f"{order['reason']} [按开盘价模拟，处理时间 {processed_at} 北京时间]"

                    if side == "SELL":
                        pos = positions.get(code)
                        if not pos or pos["qty"] <= 0:
                            conn.execute(
                                "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                                (f"{processed_at} 无可卖持仓", order["order_id"]),
                            )
                            a_can += 1
                            continue
                        exec_qty = min(req_qty, pos["qty"])
                        gross = trade_amount(exec_qty, open_px)
                        fee = calc_fee(inst_type, "SELL", gross)
                        cash = round(cash + gross - fee, 2)
                        remain = pos["qty"] - exec_qty
                        if remain <= 0:
                            positions.pop(code, None)
                        else:
                            pos["qty"] = remain
                            pos["last_price"] = float(bar["close"])
                            pos["market_value"] = trade_amount(remain, float(bar["close"]))
                            pos["updated_day"] = day_str
                        conn.execute(
                            """INSERT OR REPLACE INTO port_paper_fill
                               (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                               VALUES (?, ?, ?, ?, ?, 'SELL', ?, ?, ?, ?)""",
                            (f"FILL:{order['order_id']}:{day_str}", account_id, day_str, code, sec_name,
                             exec_qty, open_px, fee, fill_reason),
                        )
                        st_o = "FILLED" if exec_qty >= req_qty else "PARTIAL"
                        if st_o == "PARTIAL":
                            a_part += 1
                        conn.execute(
                            "UPDATE port_paper_order SET status = ?, filled_qty = ?, reason = ? WHERE order_id = ?",
                            (st_o, exec_qty, fill_reason, order["order_id"]),
                        )
                        a_sells += 1
                    else:
                        open_lev, _, _ = _boost_leverage(acct["strategy_ref"], day)
                        if open_lev != 1.0:
                            open_mv = sum(
                                trade_amount(
                                    int(p["qty"]),
                                    float(bars[pc]["open"]) if (pc in bars and bars[pc].get("open") and float(bars[pc]["open"]) > 0) else float(p["last_price"]),
                                )
                                for pc, p in positions.items()
                            )
                            open_eq = max(cash + receivable_cash + open_mv, 0.0)
                            if open_lev > 1.0:
                                open_bp = cash + (open_lev - 1.0 + 0.03) * open_eq
                            else:
                                open_bp = max(0.0, cash - max(0.0, (1.0 - open_lev) * open_eq))
                        else:
                            open_bp = cash
                        exec_qty = _affordable_buy_qty(code, inst_type, open_px, req_qty, open_bp)
                        if exec_qty < req_qty and (blocked_sells or unquoted_sells):
                            a_def += 1
                            if not unquoted_sells:
                                conn.execute(
                                    "UPDATE port_paper_order SET exec_day = ?, reason = ? WHERE order_id = ?",
                                    (next_day_str, f"{order['reason']} · {processed_at} 卖出款待回笼，顺延次日", order["order_id"]),
                                )
                            continue
                        if exec_qty <= 0:
                            conn.execute(
                                "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                                (f"{processed_at} 可用现金不足1手", order["order_id"]),
                            )
                            a_can += 1
                            continue
                        gross = trade_amount(exec_qty, open_px)
                        fee = calc_fee(inst_type, "BUY", gross)
                        cash = round(cash - gross - fee, 2)
                        pos = positions.get(code)
                        mark_px = float(bar["close"])
                        if pos:
                            new_qty = pos["qty"] + exec_qty
                            total_cost = pos["qty"] * pos["avg_cost"] + gross + fee
                            pos["qty"] = new_qty
                            pos["avg_cost"] = total_cost / new_qty
                            pos["last_price"] = mark_px
                            pos["market_value"] = trade_amount(new_qty, mark_px)
                            pos["updated_day"] = day_str
                        else:
                            positions[code] = {
                                "code": code,
                                "name": sec_name,
                                "instrument_type": inst_type,
                                "qty": exec_qty,
                                "avg_cost": (gross + fee) / exec_qty,
                                "last_price": mark_px,
                                "market_value": trade_amount(exec_qty, mark_px),
                                "updated_day": day_str,
                            }
                        conn.execute(
                            """INSERT OR REPLACE INTO port_paper_fill
                               (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                               VALUES (?, ?, ?, ?, ?, 'BUY', ?, ?, ?, ?)""",
                            (f"FILL:{order['order_id']}:{day_str}", account_id, day_str, code, sec_name,
                             exec_qty, open_px, fee, fill_reason),
                        )
                        st_o = "FILLED" if exec_qty >= req_qty else "PARTIAL"
                        if st_o == "PARTIAL":
                            a_part += 1
                        conn.execute(
                            "UPDATE port_paper_order SET status = ?, filled_qty = ?, reason = ? WHERE order_id = ?",
                            (st_o, exec_qty, fill_reason, order["order_id"]),
                        )
                        a_buys += 1

                # 更新盘中持仓表与现金（绝不提前改 current_day 或写 port_paper_nav，留待 16:10 正式收盘定盘）
                if a_buys > 0 or a_sells > 0:
                    conn.execute("DELETE FROM port_paper_position WHERE account_id = ?", (account_id,))
                    for code, pos in sorted(positions.items()):
                        b = bars.get(code)
                        if b and b.get("close"):
                            pos["last_price"] = float(b["close"])
                            pos["market_value"] = trade_amount(pos["qty"], pos["last_price"])
                            pos["updated_day"] = day_str
                        conn.execute(
                            """INSERT INTO port_paper_position
                               (account_id, code, name, instrument_type, qty, avg_cost, last_price, market_value, updated_day)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (account_id, pos["code"], pos["name"], pos["instrument_type"], pos["qty"],
                             pos["avg_cost"], pos["last_price"], pos["market_value"], pos["updated_day"]),
                        )
                    conn.execute(
                        "UPDATE port_paper_account SET cash = ?, receivable_cash = ? WHERE account_id = ?",
                        (cash, receivable_cash, account_id),
                    )

            tot_buys += a_buys
            tot_sells += a_sells
            tot_deferred += a_def
            tot_cancelled += a_can
            tot_partial += a_part
            details.append({
                "account_id": account_id,
                "filled_buys": a_buys,
                "filled_sells": a_sells,
                "deferred": a_def,
                "cancelled": a_can,
                "partial": a_part,
                "cash_after": cash,
            })

        return {
            "day": day_str,
            "accounts": len(acct_ids),
            "quotes_fetched": len(bars_all),
            "filled_buys": tot_buys,
            "filled_sells": tot_sells,
            "deferred": tot_deferred,
            "cancelled": tot_cancelled,
            "partial": tot_partial,
            "details": details,
        }
