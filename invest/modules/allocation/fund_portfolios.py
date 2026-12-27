from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import logging
from math import isfinite
import threading

import pandas as pd

from invest.modules.allocation.signal_history import SignalUnavailable
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT


CURVES = DATA_ROOT / "回测" / "tilt_portfolio_curves.parquet"
ENTRY_WINDOWS = DATA_ROOT / "回测" / "monthly_entries"
ENTRY_LABELS = ["股票", "标普500", "纳斯达克100", "黄金", "商品", "国债", "现金利息", "交易费用"]
logger = logging.getLogger(__name__)
PROXY = DATA_ROOT / "回测" / "tilt_portfolio_proxy.parquet"
TARGETS = DATA_ROOT / "回测" / "tilt_portfolio_targets.parquet"
LIVE_TARGETS_NAME = "live_monthly_targets.parquet"
SELECTION = DATA_ROOT / "回测" / "tilt_portfolio_selection.parquet"
LOF = STD_ROOT / "other_assets" / "commodity_lofs.parquet"
FINGERPRINTS = {
    CURVES: "086bd1f15231b7730e2e7e243b7099e7dc1cf484607419d1f7ff71c4c8b1512b",
    PROXY: "73f8f418d63d165464e11287f7affe2a70b46d510a1279741745b52994b2b542",
    TARGETS: "f02abd721d2a75eee43c04796d09a53e4255d0ab5566e423cd4c16eea813ae79",
    SELECTION: "0be7fb9914c4656cde69c60a73d02d2e081822b18a58e75f9f75529d3ff3f673",
}
HIGH52_TABLES = {
    CURVES: ("high52_portfolio_curves.parquet", "f721cb0ee45f9b6ef635dff71f4d9b657c4e6ab83da24922848bd04902d3c35a"),
    PROXY: ("high52_portfolio_proxy.parquet", "f0c1a2de4258040c4d9db83e21c56b12b503c97152fc4ccf151b6f390fe11276"),
    TARGETS: ("high52_portfolio_targets.parquet", "4773c2aea192de9a5d3243fbf1fbebff196ba5cfaf5f6d54083a16af96c248b2"),
    SELECTION: ("high52_portfolio_selection.parquet", "4c62105b46d48d10646479459d28b39bfc2312e77fa6ebf6ff6f9a82e4ac4196"),
}
R124_TABLES = {
    CURVES: ("r124_portfolio_curves.parquet", "0488f45e2acc0ab2faedaf12ceea99585e2d69162f11f317d3d88ad7f04c18c7"),
    PROXY: ("r124_portfolio_proxy.parquet", "7c8a0b2c9a5d085f27ae3dd4dc7554f0927783bcf14d03e789188e983171f704"),
    TARGETS: ("r124_verified_targets.parquet", "bdf01d8bbdaf4bc6c92a2a68b386c167e955e1b825304c61d9f0c8dbdb90ccdb"),
    SELECTION: ("r124_portfolio_selection.parquet", "47bf8d40b937be9a162fa638a88f8f9e6a4a924ee33b9a1b1893b39a8dfe21fe"),
}
R130_TABLES = {
    CURVES: ("r130_portfolio_curves.parquet", "a903e7af75264da4ed17082567ad884ede660cdb83d2efb964199a5f0c93651e"),
    PROXY: ("r130_portfolio_proxy.parquet", "8af3e95c68e5ecd3eefacd51293f65b4fec7f4120ff937e431c87bc1bfa9110c"),
    TARGETS: ("r130_verified_targets.parquet", "7608b96950d319cc019be554fa4a8959c12ab012c6b378b3c33e97294e0c7d19"),
    SELECTION: ("r130_portfolio_selection.parquet", "11f1d37ed1c504d0c0e3424567c0f32cbc0974d179c4d6c881617c78ff697dd9"),
}
R132_TABLES = {
    CURVES: ("r132_portfolio_curves.parquet", "f4d6d1c1d84031fe7a7e5476833b1dbdcb9b09ea5e5298a2c3d7a78e6150684f"),
    PROXY: ("r132_portfolio_proxy.parquet", "e4922c93d3ec5d51ab20ff65780687cd22c1ed560898016e4e8729ac62e44535"),
    TARGETS: ("r132_verified_targets.parquet", "41aa34adff2f735b78cd6807ba7ef55db567c73e7b70a77dcbcd904983cbe5a3"),
    SELECTION: ("r132_portfolio_selection.parquet", "8efa2356e99dc51111e3e91c7e3266527c6ce67030c9a8e70e764b15319d05c9"),
}
JEPA_PA_V2_TABLES = {
    CURVES: ("jepa_pa_v2_portfolio_curves.parquet", "4800e218ede046a4b1fc4c6bfb89da1f1618c459036fa9eec8bef15356d522fd"),
    PROXY: ("jepa_pa_v2_portfolio_proxy.parquet", "b569c085785c169174fce6fbe97614f719a3fa9e18366edfddfc6a2b24cebb47"),
    TARGETS: ("jepa_pa_v2_verified_targets.parquet", "1cb40b238e9a068af5e53ba6397684007c6fdb70bd62690723da5d74fac713c2"),
    SELECTION: ("jepa_pa_v2_portfolio_selection.parquet", "2e377f6c7725facaecd9014c74487868b69bd01d49ff9bebc658202b098987aa"),
}
JEPA_PA_V45_TABLES = {
    CURVES: ("jepa_pa_v45_portfolio_curves.parquet", "4861c967dbd148dcd6d0451b6b9e20c86c68d39975f789d2f349951c5128d648"),
    PROXY: ("jepa_pa_v45_portfolio_proxy.parquet", "0f1ad18c6c871d52bb6807700ef968335a20ce3acc9b0a7d65261260755bba74"),
    TARGETS: ("jepa_pa_v45_verified_targets.parquet", "94cb57f84c0b789b33ac8ba8d48a1957d2e3373b5b67257bf5cfb068ef967d5c"),
    SELECTION: ("jepa_pa_v45_portfolio_selection.parquet", "addcccbedebdb6ac35ce387ffb78dbf62be66aaa5bf8bbfe61025f11e8e0b773"),
}
JEPA_PA_V5_TABLES = {
    CURVES: ("jepa_pa_v5_portfolio_curves.parquet", "8d71f0af9032958383d32c68e4e027e74a9807f10b0a15932326b7ed7758564e"),
    PROXY: ("jepa_pa_v5_portfolio_proxy.parquet", "d531ce55b7665207e49b9a5dbc91516dcbbf83c580526faa1cff8b66ae0e640c"),
    TARGETS: ("jepa_pa_v5_verified_targets.parquet", "fb9f498137bb65e99c94b7c69d2ffaa87c1afe12b3e8d82457e4b29989ca0e9d"),
    SELECTION: ("jepa_pa_v5_portfolio_selection.parquet", "ec2f9cfdcb788733f8be3d8d3c3495f24fc160e6cf6e4625039879ed7bbc4d18"),
}
VANGUARD_BOOST_TABLES = {
    CURVES: ("vanguard_boost_portfolio_curves.parquet", "ae8047721ef6198f737b302c414d7ca213279d560ea1aa311824e2236ebd6db9"),
    PROXY: ("vanguard_boost_portfolio_proxy.parquet", "41e64f6f7f98f21534f02b29c255406b4b16c4a78636e1a220001a52ed3720d9"),
    TARGETS: ("vanguard_boost_verified_targets.parquet", "0ad45d24d5bab17dc5c883a8329c76594da6970864ebd8d12e5e0a52ed94679a"),
    SELECTION: ("vanguard_boost_portfolio_selection.parquet", "63e2062e2465980df9a91e41c71d8ccb3b482fc8ecb844eab7a189498e827654"),
}
APEX_CTA_TABLES = {
    CURVES: ("apex_cta_portfolio_curves.parquet", "ff826a62cddd5942658455b4d59353cb3fc04fb170fe07f25ef523ea67535eec"),
    PROXY: ("apex_cta_portfolio_proxy.parquet", "64119ec55986c720aa4adb50fdbc72d876b03718ef79d4a0888dde20274f5d81"),
    TARGETS: ("apex_cta_verified_targets.parquet", "ded5976bc9df5c9d26b2bf3c491174550d79fd0537a3dc95eed18d7d0ae98a07"),
    SELECTION: ("apex_cta_portfolio_selection.parquet", "2c9c90cbfcfd191bc516017537e0509cbb8d311313dca47af7cb30f422cf98e2"),
}
APEX_T_CTA_TABLES = {
    CURVES: ("apex_t_cta_portfolio_curves.parquet", "c0e99d173b98870d3238ecd153161ee2218bfa9d0538a60c00df7e9cd7376aba"),
    PROXY: ("apex_t_cta_portfolio_proxy.parquet", "c25c0e16c3ace86b268173e926276130b52690e9ab99d8f328d78c15a8f707cb"),
    TARGETS: ("apex_t_cta_verified_targets.parquet", "4ad83fef9e34644a02dd9126f816f29a2fc9164a5609e1a30a3125030554156d"),
    SELECTION: ("apex_t_cta_portfolio_selection.parquet", "3c2cc979128cda6b139e94d19cc209a7227b141312aa657f06bb95971579f39d"),
}
OPTIONAL_TABLE_GROUPS = (
    ("高点观察", HIGH52_TABLES),
    ("半年逆向观察", R130_TABLES),
    ("AH折价换H观察", R132_TABLES),
    ("自研世界模型v2观察", JEPA_PA_V2_TABLES),
    ("自研世界模型v4.5观察", JEPA_PA_V45_TABLES),
    ("自研世界模型v5双池观察", JEPA_PA_V5_TABLES),
    ("猛将增压观察", VANGUARD_BOOST_TABLES),
    ("全天候多引擎观察", APEX_CTA_TABLES),
    ("全天候纯净国债商品观察", APEX_T_CTA_TABLES),
)
CATALOG = {
    "fund_core": ("只调 A 股", "按股票波动调节 A 股仓位，美股和黄金保持基础比例，余量配国债。", "#007d72"),
    "fund_three": ("三比一组合", "只调 A 股与商品留现金按三比一合并目标。", "#c05a18"),
    "fund_two": ("二比一组合", "只调 A 股与商品留现金按二比一合并目标。", "#6559b7"),
    "fund_fixed15": ("只调 A 股加国债", "以 85% 只调 A 股和 15% 十年国债为起点，股票调仓缓冲会影响实际比例。", "#3269bb"),
    "fund_blend": ("各半组合", "只调 A 股与商品留现金各占一半，合并后调仓。", "#ad487e"),
    "fund_side": ("保股重配", "沿用只调 A 股的股票目标，其余按商品留现金方案分配。", "#217149"),
    "fund_relay": ("三类分调", "分别调整 A 股、美股和黄金，余量配国债。", "#bc7019"),
    "fund_full": ("完整风险预算", "根据各类资产的波动、相关性和近期走势，每月分配 A 股、美股、黄金、广义商品和国债。与商品留现金使用相同的股票目标。", "#1c879e"),
    "fund_reserve": ("商品留现金", "先算完整风险预算，再把广义商品基金的资金留作现金。仍持有黄金，A 股、美股和国债目标不变。现金比例每月变化。", "#73519a"),
    "fund_diagonal": ("简化风险预算", "按各类资产自身波动分配，去除资产间相关性。", "#7d8836"),
    "fund_static": ("固定低股", "股票 20%，美股和黄金各 15%，商品 10%，国债 40%。", "#8c684e"),
    "fund_stockbond": ("A 股与十年国债", "按股票波动调节 A 股仓位，剩余资金投向十年国债。", "#436bad"),
    "fund_asym": ("下行波动与慢趋势", "用 A 股下跌波动调仓，在海外与黄金中按半年趋势倾斜。", "#b55350"),
    "fund_price": ("价格自适应", "用价格和波动的历史变化，估计 A 股相对债券的表现及风险。", "#577c98"),
    "fund_adaptive": ("期指信息自适应", "2017 年起加入期指基差、成交量与持仓分布，按已到期预测误差调节学习速度。只持有现货。", "#8058ac"),
    "fund_reference": ("原双轨重建", "原双轨各半的统一账户回放，按两侧当月股票目标合并。", "#767c8c"),
    "fund_merged": ("增强双轨重建", "沿用双轨大类权重，两部分的 A 股都按 Alpha-Max 评分选取。", "#318397"),
    "fund_vm": ("防御版重建", "用防御组合管理各类资产，按 Alpha-Max 评分选取 A 股。", "#957143"),
    "fund_attack": ("进攻版重建", "股票 56.5%，纳指 20%，标普 8.5%，黄金 15%。", "#be414e"),
    "fund_boost": ("放宽股仓", "只调 A 股的股票上限放宽至 75%，超过 56.5% 的部分按比例缩减美股和黄金。", "#885324"),
}
FOCUS_RULE = ("按当月目标权重从高到低保留前 15 只，在股票仓内按原比例分配。"
              "同权时优先该本金档模型账户已持有的股票，再按代码排序。"
              "选原全量可保留这 15 只的原比例，另选精选档会改为等权。集中持股可能加深回撤，尚未证实稳定增益。")
for base, color in (("reference", "#006b94"), ("core", "#008a4a"), ("three", "#a04d89"), ("boost", "#c14b31")):
    name, description, _ = CATALOG[f"fund_{base}"]
    CATALOG[f"fund_focus_{base}"] = (f"{name} · 前15股", description + FOCUS_RULE, color)

PEER_RULE = ("试验方案。按目标权重取前 15 只，平手先保留模型持仓，再优先选较少与其他候选股一起下跌的股票，最后按代码排序。"
             "使用决策前第二个交易日及之前共 21 日收益，缺失按零计，可能低估停牌股风险。"
             "保留完整清单可沿用原比例。历史补测未证实稳定增益。")
for base, color in (("reference", "#26657a"), ("core", "#7d7520"), ("three", "#774cb0"), ("boost", "#a73a5e")):
    name, description, _ = CATALOG[f"fund_{base}"]
    CATALOG[f"fund_peer_{base}"] = (f"{name} · 同跌较少优先", description + PEER_RULE, color)

MARKET_RULE = ("试验方案。按原权重取前 15 股，同权优先保留模型持仓。持有状态也相同时，先看近 21 日是否都有成交，"
               "再比较扣除沪深 300 涨跌影响后的共同下跌程度，越低越优先。敏感度用截至决策前第二个交易日的 63 日数据估计。"
               "仅用来排序，仍承担大盘风险。近五年重启未稳定胜过原同跌版。")
for base, color in (("reference", "#396ea3"), ("core", "#478655"), ("three", "#c46237"), ("boost", "#963961")):
    name, description, _ = CATALOG[f"fund_{base}"]
    CATALOG[f"fund_market_{base}"] = (f"{name} · 扣除大盘后比同跌", description + MARKET_RULE, color)

SHARED_RULE = ("试验方案。沿用扣除大盘后比同跌的前 15 股选择规则和本方案自己的模型持仓。"
               "防御和进攻两侧共同选中的股票先乘 {factor}，再把全部入选股按比例调回原股票总仓位。"
               "可能提高单股集中度。仅完整清单沿用上述权重，历史补测尚未确认稳定增益。")
for base, color in (("reference", "#227285"), ("core", "#54711b"), ("three", "#8056ad"), ("boost", "#ba4733")):
    name, description, _ = CATALOG[f"fund_{base}"]
    CATALOG[f"fund_shared_{base}"] = (f"{name} · 共同选股 1.5 倍", description + SHARED_RULE.format(factor="1.5"), color)
for base, color in (("reference", "#1e5a78"), ("core", "#768020"), ("three", "#b43482"), ("boost", "#823d23")):
    name, description, _ = CATALOG[f"fund_{base}"]
    CATALOG[f"fund_hard_{base}"] = (f"{name} · 共同选股 2 倍", description + SHARED_RULE.format(factor="2"), color)

WEIGHT_RULES = {
    "depth": ("防御支持分级", "两侧共同入选时，按防御侧命中一至三组分别乘 5/3、7/3、3。", "#147d6d"),
    "four": ("共同选股 4 倍", "两侧共同入选的股票先乘 4。", "#ac5729"),
    "six": ("共同选股 6 倍", "两侧共同入选的股票先乘 6，集中度可能明显上升。", "#923c67"),
    "bound": ("4 倍 · 单股限 10%", "共同入选先乘 4，单股目标最多占总资产 10%，多余权重按比例分给其他入选股。成交及涨跌后可能超出。", "#476cb3"),
    "mix": ("共同选股与趋势均分", "共同入选与趋势靠前各加 1.5 倍原权重，均满足时共乘 4。", "#138682"),
    "joint": ("共同选股与趋势相乘", "共同入选与趋势靠前分别乘 2，均满足时共乘 4。", "#864aa0"),
    "public": ("公募重仓优先", "同原权重组内，先按样本基金前十大股票中持有该股的基金数从多到少排序，同数再看 21 日涨幅。只取季末后 126 个自然日内、公告后至少过一个交易日的一季报和四季报样本。实价段 139 个月有 62 个月可用，其余按 21 日涨幅排序。", "#2564a0"),
    "w126": ("126 日趋势均分", "同原权重组内，按近 126 个交易日涨幅排序。三种底仓的实价回撤均比 21 日均分版深。", "#925a28"),
    "w147": ("147 日趋势均分", "同原权重组内，按近 147 个交易日涨幅排序。此窗口为事后补测。", "#547424"),
}
TREND_RULE = "在入选股的同原权重组内，按近 21 日涨幅取前列，名额等于组内共同入选数。行情截至决策前第二个交易日，无成交日按零计。"
PATH_RULES = ("public", "w126", "w147")
PATH_WEIGHT = ("排序名额等于组内共同入选数。共同入选与排序靠前各加 1.5 倍原权重，同时满足共乘 4。"
               "行情和公告可用日截至决策前第二个交易日，无成交日涨幅按零计。")
WEIGHTED = {}
for base in ("three", "boost", "core", "reference"):
    for variant, (label, rule, color) in WEIGHT_RULES.items():
        if base == "reference" and variant in ("mix", "joint", "bound", *PATH_RULES):
            continue
        if variant == "w147" and base != "boost":
            continue
        name, description, _ = CATALOG[f"fund_{base}"]
        if variant in ("mix", "joint"):
            rule += TREND_RULE
        if variant in PATH_RULES:
            rule += PATH_WEIGHT
        if (variant == "public" and base == "core") or (variant == "w126" and base != "boost"):
            rule += "此底仓为看过首轮结果后的补测。"
        scheme = f"fund_{variant}_{base}"
        WEIGHTED[scheme] = variant
        CATALOG[scheme] = (f"{name} · {label}", description + "试验方案。沿用扣除大盘后比同跌的前 15 股规则，优先保留本模型持仓。"
                           + rule + "分配后调回原股票总预算，倍数不代表杠杆。仅完整清单沿用该比例。尚未确认稳定增益。", color)


NASDAQ_TILT = "fund_iv2015"
HIGH52 = "fund_iv2052"
HIGH52_FEB = "fund_iv205202"
HIGH52_RULE = ("在原配权重相同的股票中，按观察日收盘价与过去 52 周最高收盘价的比值，从高低两端配对。"
               "离高点较远的一只让出自身权重的 25% 给较近的一只。只看复权收盘，期内有效成交不足 200 天、"
               "观察日未成交、同分或未配对的股票保持原权重。")
PROMOTED_ROTATION = "fund_bg_pub12_iv20"
PROMOTED_FALLBACK = "fund_bg_pub12_base"
R130_CONTRARIAN = "fund_bg_pub12_iv20_c126"
R132_AH30 = "fund_bg_pub12_iv20_ah30"
JEPA_PA_V2 = "fund_bg_jepa_pa_v2"
JEPA_PA_V45 = "fund_bg_jepa_pa_v45"
JEPA_PA_V5 = "fund_bg_jepa_pa_v5"
VANGUARD_ADAP15 = "fund_bg_vanguard_adap15"
VANGUARD_FIX15 = "fund_bg_vanguard_fix15"
VANGUARD_FUT15 = "fund_bg_vanguard_fut15"
DUAL_CORE_1X = "fund_bg_dual_core_1x"
APEX_CTA1X = "fund_bg_apex_cta1x"
APEX_CTA15 = "fund_bg_apex_cta15"
APEX_FUT15 = "fund_bg_apex_fut15"
APEX_T_CTA1X = "fund_bg_apex_t_cta1x"
DATALAKE_R3 = "fund_bg_pub12_datalake_r3"
VANGUARD_BOOST_SPECS = {
    VANGUARD_ADAP15: {
        "target_lev": 1.50,
        "annual_borrow_rate": 0.060,
        "mode": "low_churn_adaptive",
        "dd_cut": -0.075,
        "dd_recover": -0.025,
        "vol_cap": 0.21,
        "vol_recover": 0.18,
        "label": "猛将增压 · 低频顺风1.5倍",
        "futures_alt": False,
    },
    VANGUARD_FIX15: {
        "target_lev": 1.50,
        "annual_borrow_rate": 0.060,
        "mode": "monthly_fixed",
        "label": "猛将增压 · 常驻1.5倍两融",
        "futures_alt": False,
    },
    VANGUARD_FUT15: {
        "target_lev": 1.50,
        "annual_borrow_rate": 0.000,
        "mode": "futures_basis",
        "label": "猛将增压 · 期指免息1.5倍（300万+对照）",
        "futures_alt": True,
    },
}
APEX_CTA_SPECS = {
    APEX_T_CTA1X: {
        "spot_pct": 0.87,
        "cash_carve_pct": 0.13,
        "spot_lev": 1.00,
        "annual_borrow_rate": 0.000,
        "cta_notional_pct": 0.45,
        "treasury_t_notional_pct": 0.50,
        "sniper_pct": 0.00,
        "min_capital_rmb": 3_000_000.0,
        "label": "全天候纯净六引擎 · 默认+商品+国债期货（不借钱）",
        "tone": "top",
    },
    APEX_CTA1X: {
        "spot_pct": 0.88,
        "cash_carve_pct": 0.12,
        "spot_lev": 1.00,
        "annual_borrow_rate": 0.000,
        "cta_notional_pct": 0.45,
        "sniper_pct": 0.00,
        "min_capital_rmb": 3_000_000.0,
        "label": "全天候五引擎 · 不借钱（双核+商品多空）",
        "tone": "ok",
    },
    APEX_CTA15: {
        "spot_pct": 0.88,
        "cash_carve_pct": 0.12,
        "spot_lev": 1.50,
        "annual_borrow_rate": 0.060,
        "cta_notional_pct": 0.50,
        "sniper_pct": 0.00,
        "min_capital_rmb": 3_000_000.0,
        "label": "全天候五引擎 · 常驻1.5倍两融+商品多空",
        "tone": "info",
    },
    APEX_FUT15: {
        "spot_pct": 0.85,
        "cash_carve_pct": 0.15,
        "spot_lev": 1.50,
        "annual_borrow_rate": 0.000,
        "cta_notional_pct": 0.50,
        "sniper_pct": 0.25,
        "min_capital_rmb": 3_000_000.0,
        "label": "全天候六引擎 · 300万+期指免息+商品多空",
        "tone": "top",
    },
}
DUAL_CORE_MERGED_SCHEMES = frozenset((
    VANGUARD_ADAP15, VANGUARD_FIX15, VANGUARD_FUT15,
    DUAL_CORE_1X, APEX_CTA1X, APEX_CTA15, APEX_FUT15,
))
R124_SCHEMES = frozenset((
    "fund_bg_pub12_iv20", "fund_bg_pub12_base", "fund_bg_r108a12_iv20", "fund_bg_r108a12_spd",
    R130_CONTRARIAN, R132_AH30, JEPA_PA_V2, JEPA_PA_V45, JEPA_PA_V5,
    VANGUARD_ADAP15, VANGUARD_FIX15, VANGUARD_FUT15,
    DUAL_CORE_1X, APEX_T_CTA1X, APEX_CTA1X, APEX_CTA15, APEX_FUT15, DATALAKE_R3,
))
ROTATION_EXECUTION = (
    "跨境 ETF 已知同日溢价超过 5% 时暂停新增买入、先留现金（成交当日事后溢价仍可能变动）。"
    "当日净值未公布时，溢价未知，仍按市价估算，有历史数据时列出最近一次已知溢价和日期供参考。"
    "隐波数据缺失或距观察日超过 7 个自然日时，自动采用同日同档零隐波母目标（保持同底仓 12 股与单股上限 12%，仅黄金调整归零）。"
    "若该目标也未核实，模拟盘等待补齐。"
)
ROTATIONS = {
    "fund_bg_pub12_iv20": ("美股黄金", 20, "#0f5cc0"),
    "fund_iv05": ("美股黄金", 5, "#427992"),
    "fund_iv10": ("美股黄金", 10, "#007f88"),
    "fund_iv15": ("美股黄金", 15, "#4364b0"),
    "fund_iv20": ("美股黄金", 20, "#7444ae"),
    "fund_iv25": ("美股黄金", 25, "#b34877"),
    "fund_gvz10": ("黄金单项", 10, "#ae7020"),
    "fund_gvz20": ("黄金单项", 20, "#ab452d"),
    NASDAQ_TILT: ("美股黄金", 20, "#315895"),
    HIGH52: ("美股黄金", 20, "#905023"),
    HIGH52_FEB: ("美股黄金", 20, "#12675c"),
}
ROTATION_CHOICES = [{"id": "fund_public_core", "label": "公募原方案"}]
for scheme, (kind, points, color) in ROTATIONS.items():
    formula = "标普三个月隐波（VIX3M）分位减去黄金隐波（GVZ）分位" if kind == "美股黄金" else "50% 减去黄金隐波（GVZ）分位"
    is_promoted = scheme == PROMOTED_ROTATION
    title = f"{kind}隐波 {points} 点" if is_promoted else f"{kind}隐波 {points} 点 · 观察"
    label = f"{'联动' if kind == '美股黄金' else '黄金'} {points} 点{'（默认）' if is_promoted else ''}"
    split = "保留标普和纳指的相对比例。"
    if scheme == "fund_bg_pub12_iv20":
        title = "进攻门控 · 隐波20精选12"
        label = "进攻门控·隐波20精选12（默认）"
        split = ("采用进攻双平滑门控大类预算（股票上限 75%，逆风平滑向三比一靠拢），"
                 "并将美股预算的 15% 从标普 500 转给纳指 100（纳指占美股 85.18%）。"
                 "A 股沿用公募重仓优先规则（零新增机器学习依赖），精选前 12 只个股，调仓目标单股上限 12%（月内涨跌可能漂移）。")
    if scheme == NASDAQ_TILT:
        title = "联动 20 点 · 纳指增配观察"
        label = "联动 20 点 · 增配纳指"
        split = ("美股总预算与联动 20 点相同。每月把美股预算的 15% 从标普 500 转给纳指 100，"
                 "纳指在美股中的占比由 70.18% 提高至 85.18%。持仓更集中，纳指落后时可能亏得更多。")
    if scheme in (HIGH52, HIGH52_FEB):
        label = "52 周高点" if scheme == HIGH52 else "52 周高点 · 二月原配"
        title = f"{label} · 观察"
        split += HIGH52_RULE
        if scheme == HIGH52_FEB:
            split += "二月正常调仓，只跳过高点加减权。这个月份的优势可能出于偶然。"
        split += "与隐波 20 点相比，2021 年 12 月重启及 2024 年以来的扣费年化均较低。"
    lead = "当前默认方案。" if is_promoted else "研究观察。"
    tail = (
        f"{ROTATION_EXECUTION}全持股数高原（9–15 股）相对进攻双平滑门控预计长期年化增量约 0.8–0.9 个百分点。"
        "全期差值不代表未来收益保证，个别年份或高股仓回撤期可能落后。上代「美股黄金隐波 20 点」「进攻双平滑门控」「公募原方案」永久保留可选。"
        if is_promoted else "系数不是固定仓位，历史增益尚未获前瞻验证。"
    )
    stock_intro = (
        ""
        if scheme == "fund_bg_pub12_iv20"
        else "A 股沿用公募重仓优先的前 15 股规则，按本方案模型持仓选股。"
    )
    CATALOG[scheme] = (
        title,
        f"{lead}{stock_intro}每月取{formula}，"
        f"用近三个月均值乘 {points} 个百分点，再按美股与黄金总预算等比缩放。正值从美股转向黄金，负值反向，"
        f"调整以可用份额为限，极端月份黄金目标可降至零。{split}分位按 252 个共同交易日计算，只用境内观察日之前的海外收盘。"
        f"{tail}",
        color,
    )
    WEIGHTED[scheme] = "public"
    ROTATION_CHOICES.append({"id": scheme, "label": label})


R124_OBS = {
    "fund_bg_pub12_base": (
        "进攻门控 · 12股无隐波基准 · 观察",
        "进攻12股基准",
        "研究观察暨新默认零隐波降级伴侣。采用与当前默认完全相同的进攻双平滑门控大类预算（股票上限 75%）、纳指增配 15%（纳指占美股 85.18%）、公募重仓前 12 股与调仓目标单股上限 12%（月内涨跌可能漂移），仅关闭海外隐波联动（黄金调整恒为 0）。当境外隐波数据缺失或超期 7 个自然日时，默认方案自动退回本目标而不触发额外大额股票买卖。",
        "#475569",
    ),
    "fund_bg_r108a12_iv20": (
        "进攻门控 · 多模态12股 · 观察",
        "多模态12股",
        "研究观察。保持与当前默认「进攻门控 · 隐波20精选12」完全一致的大类预算、隐波 20 点联动、纳指增配 15% 与调仓目标单股上限 12%（月内涨跌可能漂移），仅将 A 股选股替换为严格 T-2 重训的 63F 多模态 3D 跨股网络融合前 12 股（缺数时自动回退至同底仓公募 12 股）。相对零新增 ML 默认的微弱年化差（+0.1～+0.3 点）不具统计显著性，仅作手选与模拟盘前瞻观察。",
        "#7c3aed",
    ),
    "fund_bg_r108a12_spd": (
        "进攻门控 · 多模态平滑护盾 · 观察",
        "多模态平滑护盾",
        "研究观察。在「进攻门控 · 多模态12股」基础上叠加 8 资产 SPD 黎曼流形平滑斜坡护盾（分位 70%–95% 线性降股仓最多 25%，消除硬阈值阶跃），用于控制极端相关性突变期回撤（100 万/300 万实价最大回撤约 −13.5% / −13.3%），但牛市年化略让渡约 0.3–0.5 个百分点，适合偏低回撤需求的手选观察。",
        "#0f766e",
    ),
    R130_CONTRARIAN: (
        "进攻门控 · 半年逆向非股 · 观察",
        "半年逆向非股",
        "研究观察（不升预填）。完全保持当前默认「进攻门控 · 隐波20精选12」的 A 股总预算与公募重仓 12 股（单股上限 12%）不变，仅在非 A 股子仓（实盘主要在纳指 100 与黄金之间，十年国债极少激活）按严格 A 股交易日历 T−2 截断的 126 日指数加权夏普做轻量逆向镜像下降调权（步长 −0.35，倍率限 [0.40, 2.00]，非股总预算守恒；数据超期 7 日或收益率冻结自动退回原比例）。前向模拟严格沿用 5% 跨境溢价拦截。风险提示：本机制不具“危机减回撤”普适性，2020 年疫情与 2026 年 6 月回撤均较默认加深，19 年代理超额近零（约 +0.03～+0.07 点），剔除 2015–2016 年后超额微弱且未达统计显著，且减仓纳指后可能因溢价超 5% 暂时买不回；仅作手选与独立模拟户前向观察。",
        "#0369a1",
    ),
    R132_AH30: (
        "进攻门控 · AH折价换H（仅港股模拟盘换H）· 观察",
        "AH折价换H(模拟盘)",
        "研究观察（当前仅在港股通独立模拟盘 HK_PORT:fund_bg_pub12_iv20_ah30 自动换持 H 股；A 股配置页与实盘调仓单仍按 A 股代码和人民币股数列示，如已开通港股通需按标注的对应 H 股代码手动改买）。完全沿用当前默认「进攻门控 · 隐波20精选12」的大类预算、隐波 20 点、纳指增配 15% 与公募重仓 12 股名单；仅当入选 A 股属于已入通 A+H 双重上市标的且 T−2 汇率折算 A/H 溢价 ≥30%（满足港股每手门槛）时，在港股模拟盘切换为对应 H 股持有（溢价回落至 <20% 再换回 A 股）。实扣港股双边 0.10% 印花税+征费+滑点及除净日 20%/28% 红利税，100 万/300 万 11.5 年 +19.83%/−14.62%、+19.42%/−13.07%（300 万回撤压浅 1.13 点）。诚实提示：2023–2026 A 股强牛期略落后纯 A 默认，全期未达独立统计显著。",
        "#0e7490",
    ),
    JEPA_PA_V2: (
        "进攻门控 · 自研JEPA-PA世界模型v2 · 观察",
        "自研JEPA-PA v2",
        "自研可进化世界模型 v2 正式观察方案。100% 淘汰老一代 11 模，采用自研三架构 JEPA 世界模型（ResGate/WaveNet/TabM + 20 日全分辨率日频 K 线价格行为张量 + 防坍塌几何约束）与 70 维价格行为+企业现金回收非线性树双头协同开源表格基础模型，精选 12 只 A 股（单股封顶 12%），并叠加平滑宏观护盾。100 万/300 万真实整手扣费 + 5% QDII 溢价门禁账本年化 +18.19%/+18.32%、最大回撤 −12.84%/−12.63%（全场最浅）、19 年全周期夏普 1.14（全场第一）；反号安慰剂大亏 −9.39%。支持每月自动推理、每半年 RTX 3090 自动重训体检熔断与季度前沿升级迭代。",
        "#d97706",
    ),
    JEPA_PA_V45: (
        "进攻门控 · 自研JEPA-PA v4.5宏观门控 · 观察",
        "自研JEPA-PA v4.5",
        "自研世界模型 v4.5 宏观门控与全球 60D 正交残差观察方案（与 v2 并行前向赛马）。100% 淘汰老一代 11 模：利用严格 T−2 全球宏观压力（VIX + 标普 500 20D，仅做门控绝不硬加 alpha）在自研防守与进攻三架构神经主干之间动态调权，并叠加全球 10 大市场 2,981 万行 60 天威科夫大周期 256 维 JEPA 大底座的零相关自适应正交残差（无增量自动归零）与平滑宏观护盾，12 股、单股封顶 12%。100 万/300 万 5% QDII 溢价门禁正式账本内生年化 +19.93%/+20.08%、最大回撤 −13.76%/−11.89%、夏普 1.44/1.47、19 年年化 +17.16%/+16.46%（夏普 1.22/1.19）、3 年滚动双资金胜率 88/103；经 2026 全年 12 个月冻结逐月重放审计与反号/随机噪声法医安慰剂核验通过，按 6.3 Astra 终审与 v2 并行影子实证。",
        "#b45309",
    ),
    JEPA_PA_V5: (
        "进攻门控 · 自研JEPA-PA v5双池锐矛 · 观察",
        "自研JEPA-PA v5双池",
        "自研世界模型 v5 前向观察方案（暂不替换现役默认）。用自研 v4.5 稳健底座与跨股神经网络各挑前 8 只尖子股，合并去重后最多持 12 只（部分月份两池重叠或经单股上限/整手取整后实际落地约 9～12 只，单股封顶 12%），大类仓位与现役默认一致。100 万/300 万 11.5 年年化 +20.50%/+20.47%、最大回撤 −14.60%/−14.54%、夏普 1.44/1.46；但近 3 年年化 +30.11% 低于现役默认（+35.58%），目前放前向模拟盘观察，待实盘持续跑赢后再评估升级。",
        "#c2410c",
    ),
    VANGUARD_ADAP15: (
        "猛将增压 · 低频顺风1.5倍（两融）",
        "猛将顺风1.5x",
        "高倍率进攻方案（均衡推荐 · 需融资融券账户）。以“自研新版旗舰 + 现役默认”各占一半的双核高夏普底盘为基础，顺风保持 1.5 倍仓位，当底盘近 2 日回撤超 7.5% 或 20 日年化波动达 21% 时自动退回 1.0 倍无杠杆避险，待企稳后再恢复 1.5 倍（11 年仅切换 30 次，平均每年 2～3 次）。按真实固定负债与自然日 6% 融资息核算：100 万/300 万 11.5 年年化 +24.86%/+24.81%、最大回撤 −19.25%/−19.38%、近 3 年年化 +43.9%（累计 +198%）、19 年全周期（含 2008 危机）最大回撤压在 −26.3%，全期最低维持担保比例 266%（远高于 140% 警戒线 / 130% 平仓线）。",
        "#16a34a",
    ),
    VANGUARD_FIX15: (
        "猛将增压 · 常驻1.5倍（两融）",
        "猛将常驻1.5x",
        "高倍率进攻方案（高攻常驻 · 需融资融券账户）。以“自研新版旗舰 + 现役默认”各半的双核底盘常驻 1.5 倍仓位，每月初再平衡，无须择时切换。按真实固定负债与自然日 6% 融资息核算：100 万/300 万 11.5 年年化 +26.95%/+26.55%（11 年 15.6 倍）、最大回撤 −22.15%/−21.07%、近 3 年年化 +48.2%（累计 +225%，2024 +76.9%、2025 +41.1%、2026 +27.6%）、历史两年翻倍率 26.6%，全期最低维持担保比例 266%。风险提示：极端大熊市（如 2008 年）19 年代理回撤可达 −39.0%，请确保风险承受力匹配。",
        "#2563eb",
    ),
    VANGUARD_FUT15: (
        "猛将增压 · 期指免息1.5倍（300万+对照）",
        "猛将期指1.5x",
        "300 万以上高净值进阶对照方案（需中金所股指期货账户）。与常驻 1.5 倍采用完全相同的双核 1.5 倍目标敞口，但以股指期货（如中证 500 IC / 中证 1000 IM）替代两融负债，免除每年 6% 融资利息（回测按零息保守测算，尚未计入中证 500/1000 长期贴水额外增益）。100 万/300 万 11.5 年年化 +30.75%/+30.34%（11 年 22.0 倍）、最大回撤 −20.62%/−19.27%、夏普 1.41、近 3 年年化 +52.6%（累计 +254%）、近 2 年累计 +100% 实打实翻倍，19 年全周期年化 +24.7%/+24.1%。",
        "#7c3aed",
    ),
    DUAL_CORE_1X: (
        "双核纯现货 · 不借钱基准（自研新版+现役默认各半）",
        "双核纯现货1.0x",
        "不借钱、不开期货的双核纯现货旗舰底盘。将“自研新版双池旗舰”与“现役默认”各占 50% 合并成统一账户，每月初再平衡，兼顾自研模型的长周期稳健与现役默认的近三年爆发力。100 万/300 万 11.5 年年化 +19.93%/+19.66%、最大回撤 −14.1%/−13.4%、夏普 1.35，近 8.4 年年化 +22.8%/+22.2%（夏普 1.46/1.44），适合希望风格最均衡、零杠杆稳健复利的个人账户。",
        "#0284c7",
    ),
    APEX_T_CTA1X: (
        "全天候纯净六引擎 · 默认+商品+国债期货（不借钱）",
        "纯净全天候1.0x",
        "100% 零老 v5 依赖的纯净全天候方案（不借钱 · 建议 300 万+并开通商品与国债期货账户）。87% 资金直接配置现役默认「进攻门控·隐波20精选12」现货底盘（调仓单自动按 87% 现货权重生成），13% 实划真现金至期货户同步运行每周自动更新的 Top-12 商品多空（严控总保证金 ≤85% 期货现金）与常驻 50% 中金所 10 年期国债期货（T 主力合约）。诚实说明：严格 T-1 统一口径下 300 万档 8.4 年年化约 24.25% / 回撤 -12.20% / 夏普 1.71（相对现货 HAC t≈+1.24，超额不显著，定位为跨资产分散降波器）；当前模拟盘仅追踪 87% 现货与 13% 现金，期货周频盈亏请对照衍生品台账。",
        "#047857",
    ),
    APEX_CTA1X: (
        "全天候五引擎 · 不借钱（双核底盘+30品种商品多空）",
        "五引擎不借钱",
        "零借钱机构级全天候组合（需 300 万+ 并开通商品期货账户）。88% 资金配置双核纯现货底盘，12% 实划真现金至期货户运行 30 品种商品期货多空趋势（绝不用股债 ETF 充抵保证金，峰值保证金仅占总资金约 9%）。2018-08 起叠加真实商品逐合约实测：8.4 年年化 +24.52%、最大回撤仅 −14.4%、夏普飙升至 1.63（2022 全球股债双杀大熊市逆势赚 +4.1%，2026 年 +28.0%）；2018-08 前无全量商品合约段严格沿用双核底盘（零编造）。注：模拟盘同步追踪 88% 现货底仓与 12% 保留现金，商品期货周频开平手数见衍生品工具箱与调仓配平卡。",
        "#059669",
    ),
    APEX_CTA15: (
        "全天候五引擎 · 常驻1.5倍两融+商品多空",
        "五引擎两融1.5x",
        "高倍率全天候进攻旗舰（需 300 万+、两融与商品期货账户）。88% 资金运行双核底盘常驻 1.5 倍两融（实扣自然日 6% 息），12% 实划现金运行 50% 30 品种商品期货多空趋势（两者相关性仅 +0.05）。2018-08 起真实逐合约全扣费实测：8.4 年年化 +32.35%（10.4 倍）、最大回撤压在 −20.3%、夏普 1.51，近 2 年累计 +103% 实打实翻倍，2022 熊市仍正收益 +1.9%，2026 年 +35.8%。注：模拟盘同步追踪现货两融腿与 12% 保留现金，商品期货周频手数见配平算盘。",
        "#1d4ed8",
    ),
    APEX_FUT15: (
        "全天候六引擎 · 期指免息1.5倍+商品多空（300万+终极）",
        "六引擎终极1.5x",
        "300 万/500 万+ 全天候终极形态（需中金所股指期货与商品期货账户）。85% 资金运行双核底盘（额外 0.5 倍以股指期货替代免除 6% 融资息），15% 实划真现金运行 50% 30 品种商品期货多空趋势与 25% 顺势深贴水股指期货狙击（仅中证 500 站上 60 日线且年化贴水超 4% 时开仓）。2018-08 起全合约实测：8.4 年年化 +34.83%（12.2 倍）、最大回撤 −22.8%、夏普 1.54、双倍交易费率压测仍达 +33.64%，近 2 年累计 +116%，2022 熊市大赚 +4.6%，2026 年 +40.5%。",
        "#6d28d9",
    ),
    DATALAKE_R3: (
        "数据湖三源纯规则 · 严滞10日观察",
        "数据湖三源观察",
        "经 2026-12-25 持衡长老（Astra）与明镜长老（Opus 5.6）双独立盲审有条件放行的前向观察模拟方案（纯规则、零 GPU 依赖，绝不替代现役默认）。在现役默认「进攻门控·隐波20精选12」12 股底盘上叠加三路严格因果正交数据湖信号：① FRED 严滞 10 自然日纯 2 通道全球宏观护盾（美联储净流动性 WALCL−WTREGEN−RRP + 10 年实际利率 DFII10，显式单位、动态日期、零 3 年截断项，陈旧超 25 日自动置中性不补造）；② 仅「归属于上市公司股东的净利润」单一指标业绩预告（同日正负冲突显式记 0，每日追加式不覆盖快照留档，冻结权重 0.20）；③ 严格 T−2 近 20 日 5 分钟高阶矩微结构 HF4（四列各自有效日 ≥10、超 10 交易日陈旧自动跳过，冻结权重 0.25）并严守单股 12% 上限。严滞 10 日历史实测：100 万/300 万 11.5 年年化 19.89%/19.70%、最大回撤 −13.43%/−12.97%、夏普 1.45/1.46（相对默认 HAC t≈1.3 尚未过双侧 5% 收益检验，2008–2014 早期代理期落后约 1.2–1.4 个百分点）；定位独立前向观察户并逐月落盘哈希审计与双源对照，12/36 个月成对复盘。",
        "#0f766e",
    ),
}
IV_OBSERVATIONS = (
    "fund_bg_r108a12_iv20", "fund_bg_r108a12_spd", R130_CONTRARIAN, R132_AH30,
    JEPA_PA_V2, JEPA_PA_V45, JEPA_PA_V5,
    VANGUARD_ADAP15, VANGUARD_FIX15, VANGUARD_FUT15,
    DUAL_CORE_1X, APEX_T_CTA1X, APEX_CTA1X, APEX_CTA15, APEX_FUT15, DATALAKE_R3,
)

for scheme, (title, _short_label, description, color) in R124_OBS.items():
    CATALOG[scheme] = (title, description, color)
    WEIGHTED[scheme] = "public"
    ROTATION_CHOICES.append({"id": scheme, "label": _short_label})


MAINLINE_OBS = {
    "fund_main_towdro": (
        "换手锚定 WDRO · 观察",
        "换手 WDRO",
        "研究观察。沿用公募重仓优先选股规则（按本方案各自持仓优先级排序），在月度配权中以 60 日 Ledoit-Wolf 收缩协方差、动态波动 Wasserstein 模糊半径与前月实持股换手锚定凸规划求解最优权重（低信念或高相关性标的权重可自然归零，单月目标 7–15 只、月均约 10 只），换手率较公募原方案低约 10%、交易成本低约 8%–9%，近一年及 2021 重启段略落后于原方案。历史增益尚未获前瞻验证。",
        "#0f766e",
    ),
    "fund_main_breadth": (
        "行业宽度增强 · 观察",
        "行业宽度",
        "研究观察。在 25% 行业支柱原有动量、估值、景气三项基础上新增 60 日行业上涨宽度（行业内跑赢全市场中位数的股票占比）构成四维等权行业评分，其余股票打分、大类预算与月度 15 股规则同公募原方案。长周期 19 年代理与 2020–2026 占优，窄幅主题行情可能略弱，尚未获前瞻验证。",
        "#1d4ed8",
    ),
    "fund_main_online": (
        "在线双专家 · 观察",
        "在线专家",
        "研究观察。将股票机器学习支柱拆分为时序神经族（CNN+GRU+Transformer）与表格模型族（ResGate+TabM+LightGBM），以严格因果 6 个月半衰期 Discounted Hedge 在线动态调整两族权重，其余行业/估值支柱与 15 股规则同公募原方案。历史增益尚未获前瞻验证。",
        "#0369a1",
    ),
    "fund_main_synergy": (
        "宽度在线 WDRO 协同 · 观察",
        "三引擎协同",
        "研究观察。同步集成四维行业宽度增强、6 个月半衰期时序-表格在线双专家与换手锚定 Wasserstein DRO 凸规划配权（低信念标的权重可自然归零，单月目标 7–15 只、月均约 10 只），19 年代理历史年化高于公募原方案（15.02% 对 13.64%），但在近一年及 2024–2026 窄幅轮动期明显弱于原方案且尚未获前瞻验证。",
        "#6d28d9",
    ),
    "fund_main_top12": (
        "高信念 12 股精选 · 观察",
        "12 股精选",
        "研究观察。保持公募重仓优先的全部信号与大类预算不变，仅将月度选股集中至最高信念前 12 只个股，在保持同级回撤下放大头部共识弹性。集中度高于 15 股版，单票波动影响更大，尚未获前瞻验证。",
        "#b45309",
    ),
    "fund_main_boost_gate": (
        "进攻双平滑门控 · 观察",
        "进攻门控",
        "研究观察。保持公募重仓优先 15 股规则不变，以严格因果强势股票信号在放宽股仓（进攻）与三比一（稳健）两套跨资产预算间做零新增参数的连续线性插值，顺风释放股仓弹性、逆风平滑回撤。历史增益尚未获前瞻验证。",
        "#be123c",
    ),
}
MAINLINE_CHOICES = [{"id": "fund_public_core", "label": "公募原方案"}]
for scheme, (title, short_label, description, color) in MAINLINE_OBS.items():
    CATALOG[scheme] = (title, description, color)
    MAINLINE_CHOICES.append({"id": scheme, "label": short_label})


V2_FAMILY_OBS = {
    "fund_v2_reserve": (
        "商品留现金 2.0 · 观察",
        "留现金 2.0",
        "研究观察。在商品留现金底盘上对 30 年国债（511090）原始预算封顶 20%（余量转配 10 年国债，受 8 个百分点股仓缓冲缩放影响，实价段月度目标历史最高 22.1%、19 年代理历史最高 22.35%，按 2026-12-01 久期估算 +100bp 利率冲击较原版压降约 40%）；股票端升级为 75% 现役神经支柱 + 25% 63F 多模态 3D 跨股网络静态融合（折合进攻端选股总分约 7.5%）+ 状态自适应行业宽度门控 + 自适应下行换手 WDRO 配权（单月目标 7–15 只、月均约 10 只）。19 年全代理 9.92% / −7.34%，11.5 年实价 11.13% / −7.27%（100 万）、11.22% / −7.56%（300 万），尚未获前瞻验证。",
        "#0d9488",
    ),
    "fund_v2_blend": (
        "各半组合 2.0 · 观察",
        "各半 2.0",
        "研究观察。只调 A 股与商品留现金按各半合并，其中仅对商品留现金分支的 30 年国债原始预算封顶 20%（余量转配 10 年国债，合并后无总上限，实价段月度目标历史最高约 20.0%、19 年代理历史最高 30.4%）；股票端升级为 75% 现役神经支柱 + 25% 63F 多模态 3D 跨股网络静态融合（折合进攻端总分约 7.5%）+ 状态自适应行业宽度门控 + 自适应下行换手 WDRO 配权（单月目标 7–15 只、月均约 10 只）。19 年全代理 13.16% / −16.87%，11.5 年实价 15.16% / −11.22%（100 万）、15.34% / −11.19%（300 万），尚未获前瞻验证。",
        "#0284c7",
    ),
    "fund_v2_three": (
        "三比一组合 2.0 · 观察",
        "三比一 2.0",
        "研究观察。只调 A 股与商品留现金按三比一合并，其中仅对商品留现金分支的 30 年国债原始预算封顶 20%（余量转配 10 年国债，合并后无总上限，实价段月度目标历史最高约 20.0%、19 年代理历史最高 35.4%）；股票端升级为 75% 现役神经支柱 + 25% 63F 多模态 3D 跨股网络静态融合（折合进攻端总分约 7.5%）+ 状态自适应行业宽度门控 + 自适应下行换手 WDRO 配权（单月目标 7–15 只、月均约 10 只）。19 年全代理 14.68% / −23.90%，11.5 年实价 17.49% / −13.18%（100 万）、17.44% / −12.75%（300 万），尚未获前瞻验证。",
        "#2563eb",
    ),
    "fund_v2_smooth": (
        "主力平滑门控 2.0 · 观察",
        "平滑门控 2.0",
        "研究观察。以严格因果强势股票信号在只调 A 股与三比一（仅对商品留现金分支 30 年国债原始预算封顶 20%，合并后无总上限，实价段月度目标历史最高约 20.0%、19 年代理历史最高 36.2%）间零新增参数连续插值；股票端采用 75% 现役神经支柱 + 25% 63F 多模态 3D 跨股网络静态融合（折合进攻端总分约 7.5%）+ 状态自适应行业宽度门控 + 自适应下行换手 WDRO 配权（单月目标 7–15 只、月均约 10 只）。19 年全代理 15.53% / −26.32%，11.5 年实价 18.77% / −14.91%（100 万）、18.68% / −13.40%（300 万），尚未获前瞻验证。",
        "#4f46e5",
    ),
    "fund_v2_mm63": (
        "63F 多模态选股 2.0 · 观察",
        "多模态选股 2.0",
        "研究观察。保持公募重仓优先大类预算（未新增 30 年国债封顶）、行业支柱与 15 股规则不变，仅将双侧股票神经支柱升级为 75% 现役模型 + 25% 63F 多模态 3D 跨股网络静态融合（保留完整 Kronos 支柱，折合进攻端总分约 7.5%，单月固定 15 只）。19 年全代理 14.22% / −30.79%，11.5 年实价 17.53% / −13.86%（100 万）、17.74% / −13.26%（300 万），双档回撤浅于公募原方案，尚未获前瞻验证。",
        "#7c3aed",
    ),
    "fund_v2_core": (
        "核心全协同 2.0 · 观察",
        "核心协同 2.0",
        "研究观察。沿用只调 A 股原大类预算（未新增 30 年国债封顶），同步集成 75% 现役神经支柱 + 25% 63F 多模态 3D 跨股网络静态融合（折合进攻端总分约 7.5%）、状态自适应行业宽度门控与自适应下行换手 WDRO 配权（单月目标 7–15 只、月均约 10 只）。19 年全代理 16.01% / −31.68%，11.5 年实价 19.22% / −16.44%（100 万）、19.32% / −15.61%（300 万），实价回撤深于公募原方案且尚未获前瞻验证。",
        "#9333ea",
    ),
    "fund_v2_boost": (
        "进攻双平滑 2.0 · 观察",
        "进攻平滑 2.0",
        "研究观察。以严格因果强势股票信号在放宽股仓与三比一（仅对商品留现金分支 30 年国债原始预算封顶 20%，合并后无总上限，实价段月度目标历史最高 12.0%、19 年代理历史最高 36.0%）间连续插值；股票端采用 75% 现役神经支柱 + 25% 63F 多模态 3D 跨股网络静态融合（折合进攻端总分约 7.5%）+ 状态自适应行业宽度门控 + 自适应下行换手 WDRO 配权（单月目标 7–15 只、月均约 10 只）。19 年全代理 17.62% / −25.29%，11.5 年实价 20.70% / −17.05%（100 万）、20.51% / −15.49%（300 万），波动较高且尚未获前瞻验证。",
        "#e11d48",
    ),
}
V2_FAMILY_CHOICES = [{"id": "fund_public_core", "label": "公募原方案"}]
for scheme, (title, short_label, description, color) in V2_FAMILY_OBS.items():
    CATALOG[scheme] = (title, description, color)
    V2_FAMILY_CHOICES.append({"id": scheme, "label": short_label})


EXPOSURES = {
    "513500": ("标普500", ("513500", "513650", "159612", "159655")),
    "513100": ("纳斯达克100", ("513100", "159941", "513300", "513110")),
    "518880": ("黄金现货", ("518880", "518800", "159934", "159937")),
    "511090": ("三十年国债", ("511090", "511130")),
    "511260": ("十年国债", ("511260",)),
    "511010": ("五年国债", ("511010",)),
    "160216": ("广义商品", ("160216",)),
}
SWITCH = "2015-06-01"
LEARNED = {"fund_price", "fund_adaptive"}


def _verified_bytes(path, fingerprint):
    content = path.read_bytes()
    if sha256(content).hexdigest() != fingerprint:
        raise SignalUnavailable(f"{path.name} 与已发布数据不符。")
    return content


def _verified_table(path, fingerprint):
    return pd.read_parquet(BytesIO(_verified_bytes(path, fingerprint)))


_CACHE_LOCK = threading.Lock()
_READ_CACHE = {}
_STANDINGS_CACHE = {}
_READ_STATE = threading.local()


def _optional_peers(path, mapping):
    if path not in mapping:
        return ()
    return (CURVES, PROXY, TARGETS, SELECTION) if path in (CURVES, PROXY, TARGETS, SELECTION) else (path,)


def _read(path, modified):
    key = (path, modified)
    with _CACHE_LOCK:
        cached = _READ_CACHE.get(key)
    if cached is not None:
        _READ_STATE.transient = False
        return cached
    data = _verified_table(path, FINGERPRINTS[path])
    filename, fingerprint = R124_TABLES[path]
    extras = [_verified_table(path.with_name(filename), fingerprint)]
    transient_error = False
    active_groups = [(label, mapping, _optional_peers(path, mapping))
                     for label, mapping in OPTIONAL_TABLE_GROUPS if path in mapping]
    total_opt = sum(len(peers) for _, _, peers in active_groups)
    raw_stamps = (modified[2:2 + total_opt] if isinstance(modified, tuple) and len(modified) >= 2 + total_opt
                  else (True,) * total_opt)
    offset = 0
    for label, mapping, peers in active_groups:
        peer_stamps = raw_stamps[offset:offset + len(peers)]
        offset += len(peers)
        opt_frame = None
        for peer, stamp in zip(peers, peer_stamps):
            peer_name, peer_fp = mapping[peer]
            if stamp is None:
                logger.warning("跳过不可用的%s数据 %s，文件不存在", label, peer_name)
                opt_frame = None
                break
            if type(stamp) is object:
                transient_error = True
                logger.warning("跳过暂时不可读的%s数据 %s，属性读取失败", label, peer_name)
                opt_frame = None
                break
            peer_path = peer.with_name(peer_name)
            try:
                if peer == path:
                    opt_frame = _verified_table(peer_path, peer_fp)
                else:
                    _verified_bytes(peer_path, peer_fp)
            except SignalUnavailable as error:
                logger.warning("跳过不可用的%s数据 %s，%s", label, peer_name, error)
                opt_frame = None
                break
            except OSError as error:
                transient_error = True
                logger.warning("跳过暂时不可读的%s数据 %s，%s", label, peer_name, error)
                opt_frame = None
                break
        if opt_frame is not None:
            extras.append(opt_frame)
    if path in (TARGETS, SELECTION):
        frames = [data, *extras]
        combined = pd.concat(frames, ignore_index=True)
        if path == TARGETS:
            live_path = path.with_name(LIVE_TARGETS_NAME)
            live_stamp = (modified[2 + total_opt]
                          if isinstance(modified, tuple) and len(modified) > 2 + total_opt
                          else (True if live_path.is_file() else None))
            if type(live_stamp) is object:
                transient_error = True
                logger.warning("跳过暂时不可读的动态月度目标 %s", LIVE_TARGETS_NAME)
            elif live_stamp is not None and live_path.is_file():
                try:
                    live_df = pd.read_parquet(live_path)
                    if not live_df.empty and {"scheme", "capital", "date", "last"}.issubset(live_df.columns):
                        sealed_max = pd.to_datetime(combined["date"]).max()
                        sealed_schemes = set(combined["scheme"].dropna().astype(str).unique())
                        live_df = live_df.copy()
                        live_df["date"] = pd.to_datetime(live_df["date"])
                        live_df["last"] = pd.to_datetime(live_df["last"])
                        valid_live = live_df[
                            live_df["scheme"].isin(CATALOG)
                            & live_df["capital"].isin((1000000, 3000000))
                            & ((live_df["date"] > sealed_max) | (~live_df["scheme"].isin(sealed_schemes)))
                            & (live_df["last"] < live_df["date"])
                        ]
                        if not valid_live.empty:
                            combined = pd.concat([combined, valid_live], ignore_index=True)
                            combined = combined.drop_duplicates(subset=["scheme", "capital", "date"], keep="first")
                except OSError as error:
                    transient_error = True
                    logger.warning("跳过暂时不可读的动态月度目标 %s，%s", LIVE_TARGETS_NAME, error)
                except Exception as error:
                    logger.warning("跳过异常动态月度目标 %s，%s", LIVE_TARGETS_NAME, error)
        result = combined.set_index(["scheme", "capital", "date"]).sort_index()
    else:
        result = data.set_index("date")
        for frame in extras:
            result = result.join(frame.set_index("date"), validate="1:1")
    _READ_STATE.transient = transient_error
    if not transient_error:
        with _CACHE_LOCK:
            if len(_READ_CACHE) >= 8:
                _READ_CACHE.clear()
            _READ_CACHE[key] = result
    return result


def table_sources(path):
    sources = [path, path.with_name(R124_TABLES[path][0])]
    for _label, mapping in OPTIONAL_TABLE_GROUPS:
        if path in mapping:
            sources.append(path.with_name(mapping[path][0]))
    if path == TARGETS:
        sources.append(path.with_name(LIVE_TARGETS_NAME))
    return tuple(sources)


def _table_signature(path):
    stamps = []
    for source in (path, path.with_name(R124_TABLES[path][0])):
        try:
            stat = source.stat()
        except OSError as error:
            raise SignalUnavailable(f"本机无法读取 {source.name}。") from error
        stamps.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
    for _label, mapping in OPTIONAL_TABLE_GROUPS:
        for peer in _optional_peers(path, mapping):
            opt = peer.with_name(mapping[peer][0])
            try:
                stat = opt.stat()
            except FileNotFoundError:
                stamps.append(None)
            except OSError:
                stamps.append(object())
            else:
                stamps.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
    if path == TARGETS:
        live_opt = path.with_name(LIVE_TARGETS_NAME)
        try:
            stat = live_opt.stat()
        except FileNotFoundError:
            stamps.append(None)
        except OSError:
            stamps.append(object())
        else:
            stamps.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
    return tuple(stamps)


def table(path):
    if not path.is_file():
        raise SignalUnavailable(f"本机缺少 {path.name}。")
    return _read(path, _table_signature(path))


def _rank_defaults(curves, schemes):
    years = (curves.index[-1] - curves.index[0]).days / 365.2425
    result = {}
    for amount in (1000000, 3000000):
        paths = curves[[f"{scheme}_{amount}" for scheme in schemes]].set_axis(schemes, axis=1)
        recent = paths.loc[paths.index[-1] - pd.DateOffset(years=3):]
        result[amount] = pd.DataFrame({
            "annual": (paths.iloc[-1] / paths.iloc[0]) ** (1 / years) - 1,
            "drawdown": (paths / paths.cummax() - 1).min(),
            "recent": (recent / recent.cummax() - 1).min(),
            "complete": paths.gt(0).all(),
        })
    eligible = pd.concat([
        stats.complete & stats.drawdown.ge(stats.at["fund_reference", "drawdown"])
        for stats in result.values()
    ], axis=1).all(axis=1)
    for stats in result.values():
        stats["place"] = stats.annual.where(eligible).rank(method="min", ascending=False)
    return result


def _default_standings(path, modified):
    key = (path, modified)
    with _CACHE_LOCK:
        cached = _STANDINGS_CACHE.get(key)
    if cached is not None:
        return cached
    _READ_STATE.transient = False
    curves = _read(path, modified)
    comparable = [key for key in CATALOG if key not in LEARNED
                  and all(f"{key}_{amount}" in curves for amount in (1000000, 3000000))]
    active = [key for key in comparable if (key not in ROTATIONS or key == PROMOTED_ROTATION) and key not in MAINLINE_OBS and key not in V2_FAMILY_OBS and key not in R124_OBS]
    result = _rank_defaults(curves, active), _rank_defaults(curves, comparable)
    if not getattr(_READ_STATE, "transient", False):
        with _CACHE_LOCK:
            _STANDINGS_CACHE.clear()
            _STANDINGS_CACHE[key] = result
    return result


def default_reason(scheme, capital):
    amount = tier(capital)
    curves = table(CURVES)
    scores, combined = _default_standings(CURVES, _table_signature(CURVES))
    ranks = [stats.at[scheme, "place"] for stats in scores.values()]
    if any(pd.isna(place) for place in ranks):
        position = "当前预填未满足最新双档条件。"
    else:
        overall = [int(stats.at[scheme, "place"]) for stats in combined.values()]
        leaders = dict.fromkeys(stats["place"].idxmin() for stats in combined.values())
        names = "、".join(CATALOG[key][0] for key in leaders)
        position = (f"本方案在预填候选中两档分别排第 {int(ranks[0])}、第 {int(ranks[1])}。"
                    f"计入其余研究观察方案后共 {len(combined[amount])} 套，按同一条件，本方案分别排第 {overall[0]}、第 {overall[1]}。"
                    f"历史领先方案为{names}。其余观察方案可手选和模拟，尚未切换预填。")
    selected = scores[amount].loc[scheme]
    old = scores[amount].loc["fund_reference"]
    disclosure = (
        f"{ROTATION_EXECUTION}本方案零新增机器学习依赖（股票上限 75%、精选前 12 股、调仓目标单股上限 12%，月内涨跌可能漂移）；"
        "相对进攻双平滑门控预计长期净增约 0.8–0.9 个百分点/年，个别年份或高股仓回撤期可能落后。"
        "上代默认「美股黄金隐波 20 点」「进攻双平滑门控」及「只调 A 股 · 公募重仓优先」永久保留可选，存量账户与持仓不会自动切换。"
        if scheme == PROMOTED_ROTATION else ""
    )
    return (f"默认依据为 {curves.index[0]:%Y-%m-%d} 至 {curves.index[-1]:%Y-%m-%d} 的场内实价回测。"
            f"在 {len(scores[amount])} 套同起点预填候选中，要求 100 万和 300 万两档最大回撤都不深于同费重建的双轨，再比较扣费年化。{position}"
            f"{amount // 10000} 万元档年化 {selected.annual:.2%}，最大回撤 {selected.drawdown:.2%}，双轨为 {old.annual:.2%}、{old.drawdown:.2%}。"
            f"近三年回撤 {selected.recent:.2%}，双轨 {old.recent:.2%}。{disclosure}按历史结果筛选，未来排名可能变化。")


def tier(capital):
    return 3000000 if capital > 2000000 else 1000000


def _entry_detail(path, fingerprint, history):
    detail = json.loads(path.read_bytes())
    if detail["source_sha256"] != fingerprint:
        raise ValueError("明细与建仓历史版本不符，请重新生成")
    contributions = path.parent.name == "contributions"
    if contributions and detail["labels"] != ENTRY_LABELS:
        raise ValueError("损益项目或顺序不符")
    for basis, periods in history["windows"].items():
        for term, rows in periods.items():
            parts = detail["windows"][basis][term]
            for index, (row, part) in enumerate(zip(rows, parts, strict=True)):
                if contributions:
                    profit = round(row["final"] * 100) - history["capital"] * 100
                    if (len(part) != len(ENTRY_LABELS) or not all(type(value) is int for value in part)
                            or part[-1] != -round(row["fees"] * 100) or abs(profit - sum(part)) > 4):
                        logger.warning("建仓损益与原账不符 %s %s %s %s", path, basis, term, row["start"])
                        parts[index] = None
                elif part is None:
                    if row["dd"] != 0:
                        raise ValueError("缺少回撤区间")
                elif not (row["start"] <= part["peak"] < part["trough"] <= row["end"]
                          and (part["recovery"] is None or part["trough"] < part["recovery"] <= row["end"])
                          and type(part["loss_cents"]) is int and part["loss_cents"] > 0
                          and type(part["days"]) is int and part["days"] > 0
                          and part["days"] == (date.fromisoformat(part["recovery"] or row["end"])
                                               - date.fromisoformat(part["peak"])).days):
                    raise ValueError("回撤日期或金额与建仓区间不符")
    return {"windows": detail["windows"], "labels": detail["labels"]} if contributions else {"windows": detail["windows"]}


@lru_cache(maxsize=24)
def _entry_history(source, details):
    data = json.loads(source)
    if not isinstance(data, dict) or not isinstance(data.get("windows"), dict):
        raise ValueError("建仓区间格式不符")
    for periods in data["windows"].values():
        if not isinstance(periods, dict) or not periods:
            raise ValueError("建仓期限格式不符")
        for rows in periods.values():
            if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
                raise ValueError("建仓明细缺失")
    if details is not None:
        data["comparisons"] = cash_entry_comparisons(data["windows"])
        fingerprint = sha256(source).hexdigest()
        for detail, _stamp in details:
            try:
                data[detail.parent.name] = _entry_detail(detail, fingerprint, data)
            except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                logger.warning("无法读取建仓明细 %s %s", detail, error)
    return data


@lru_cache(maxsize=64)
def _post_study_tail_return(scheme: str, capital: int, from_day_iso: str) -> tuple[str, float, float, float, float] | None:
    """用本地真实收盘日线把 2026-12-09 截面的当月组合持仓逐日盯市延续到最新收盘日（月内无调仓）。"""
    try:
        bars_dir = STD_ROOT / "daily_bars"
        year_dirs = sorted(bars_dir.glob("year=*")) if bars_dir.is_dir() else []
        if not year_dirs:
            return None
        df = pd.read_parquet(year_dirs[-1] / "part-000.parquet", columns=["security_id", "trading_date", "close"])
        df["td"] = df["trading_date"].astype(str).str.slice(0, 10)
        sub_all = df[df["td"] >= from_day_iso].copy()
        if sub_all.empty:
            return None
        max_day = str(sub_all["td"].max())
        if max_day <= from_day_iso:
            return None
        sec_files = sorted((STD_ROOT / "securities").glob("*.parquet"))
        if not sec_files:
            return None
        sec_df = pd.read_parquet(sec_files[-1], columns=["security_id", "code"])
        sid_to_code = dict(zip(sec_df["security_id"].astype(str), sec_df["code"].astype(str)))
        sub_all["code"] = sub_all["security_id"].astype(str).map(sid_to_code)
        sub_all = sub_all.dropna(subset=["code"])

        def _basket_tail(target_scheme: str) -> tuple[float, float] | None:
            try:
                t_obj = target(target_scheme, max_day, capital)
            except Exception:
                return None
            if not isinstance(t_obj, dict):
                return None
            eq_scale = float(t_obj.get("equity") or 0.0)
            w_map: dict[str, float] = {}
            for grp_k, sc in (("funds", 1.0), ("stocks", eq_scale)):
                g = t_obj.get(grp_k)
                if isinstance(g, dict):
                    for k, v in g.items():
                        val = float(v.get("weight", 0.0) if isinstance(v, dict) else (v or 0.0)) * sc
                        if val > 0:
                            c = str(k).split(".")[-1] if "." in str(k) and str(k).split(".")[-1].isdigit() else str(k).split(".")[0]
                            w_map[c] = w_map.get(c, 0.0) + val
                elif isinstance(g, list):
                    for item in g:
                        if isinstance(item, dict):
                            c = str(item.get("code") or item.get("security_id") or "").split(".")[0]
                            val = float(item.get("weight") or 0.0)
                            if c and val > 0:
                                w_map[c] = w_map.get(c, 0.0) + val
            if not w_map:
                return None
            piv = sub_all[sub_all["code"].isin(w_map)].pivot_table(index="td", columns="code", values="close", aggfunc="last").sort_index().ffill()
            if from_day_iso not in piv.index or len(piv) < 2:
                return None
            base = piv.loc[from_day_iso]
            valid_codes = [c for c in w_map if c in piv.columns and pd.notna(base.get(c)) and float(base[c]) > 0]
            if not valid_codes:
                return None
            w_sum = sum(w_map[c] for c in valid_codes)
            cash_w = max(0.0, 1.0 - w_sum)
            norm = piv[valid_codes].div(base[valid_codes])
            port_idx = sum(norm[c] * w_map[c] for c in valid_codes) + cash_w
            end_mult = float(port_idx.iloc[-1])
            tail_dd = float((port_idx / port_idx.cummax() - 1.0).min())
            return end_mult, tail_dd

        main_tail = _basket_tail(scheme)
        if main_tail is None:
            return None
        ref_tail = _basket_tail("fund_reference") or main_tail
        return max_day, main_tail[0], main_tail[1], ref_tail[0], ref_tail[1]
    except Exception:
        return None


def cash_entries(scheme, capital, *, with_details=False):
    if scheme not in CATALOG:
        return None
    amount = tier(capital)
    path = ENTRY_WINDOWS / f"{scheme}_{amount}.json"
    if not path.is_file():
        return None
    details = []
    if with_details:
        for key in ("contributions", "drawdowns"):
            detail = ENTRY_WINDOWS / key / path.name
            try:
                stat = detail.stat()
            except FileNotFoundError:
                continue
            except OSError as error:
                logger.warning("无法读取建仓明细 %s %s", detail, error)
            else:
                details.append((detail, (stat.st_mtime_ns, stat.st_size, stat.st_ino)))
    try:
        data = _entry_history(path.read_bytes(), tuple(details) if with_details else None)
        if data["scheme"] == scheme and data["capital"] == amount:
            out = deepcopy(data)
            tail = _post_study_tail_return(scheme, amount, str(out["end"])) if (out.get("end") and out.get("windows")) else None
            if tail is not None:
                new_end, mult, tail_dd, ref_mult, ref_tail_dd = tail
                out["end"] = new_end
                for basis_name, periods in (out.get("windows") or {}).items():
                    for row in periods.get("0") or []:
                        if not isinstance(row, dict) or "net" not in row:
                            continue
                        row["end"] = new_end
                        row["net"] = round((1.0 + float(row["net"])) * mult - 1.0, 10)
                        if "held" in row and row["held"] is not None:
                            row["held"] = round((1.0 + float(row["held"])) * mult - 1.0, 10)
                        row["final"] = round(float(amount) * (1.0 + row["net"]), 2)
                        if "dd" in row and row["dd"] is not None:
                            row["dd"] = round(min(float(row["dd"]), tail_dd), 10)
                        if "held_dd" in row and row["held_dd"] is not None:
                            row["held_dd"] = round(min(float(row["held_dd"]), tail_dd), 10)
                        if "reference" in row and row["reference"] is not None:
                            row["reference"] = round((1.0 + float(row["reference"])) * ref_mult - 1.0, 10)
                        if "reference_dd" in row and row["reference_dd"] is not None:
                            row["reference_dd"] = round(min(float(row["reference_dd"]), ref_tail_dd), 10)
            return out
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        logger.warning("无法读取建仓历史 %s %s", path, error)
    return None


def cash_entry_comparisons(windows):
    def compare(rows):
        better = [row for row in rows if row["net"] > row["reference"]]
        return {
            "better": len(better),
            "better_within_drawdown": sum(row["dd"] >= row["reference_dd"] for row in better),
            "deeper": sum(row["dd"] < row["reference_dd"] for row in rows),
            "best": max(rows, key=lambda row: row["net"])["start"],
            "worst": min(rows, key=lambda row: row["net"])["start"],
            "deepest": min(rows, key=lambda row: row["dd"])["start"],
        }

    return {
        basis: {term: compare(rows) for term, rows in periods.items() if term != "0" and rows}
        for basis, periods in windows.items()
    }


def basis(scheme, capital=1000000):
    execution = ("股票按开盘价模拟。" if scheme in ("fund_static", "fund_diagonal")
                 else "股票使用日均价和 14 个交易日的分时样本。")
    if scheme in ROTATIONS or scheme in MAINLINE_OBS or scheme in V2_FAMILY_OBS or scheme in R124_OBS or scheme in {"fund_public_core", "fund_joint_three", "fund_public_three", "fund_public_boost",
                  "fund_w147_boost", "fund_reference"}:
        execution += ("调仓信号后第一个交易日卖股，第二个交易日买股。买入限价为申报前收盘价上浮 5% 后按分向下取整。"
                      "日线回测要求全天最高价低于限价，分时样本按窗口最高价判断。模拟盘另按开盘价先卖后买。")
    period = ("2017-01-03 首次预测，按当天场内账户净值归一，股票目标最高 72%。"
              if scheme in LEARNED else "2008 年起非股票用指数与利率代理，2015-06-01 起按场内基金账户的扣费收益接续，两段独立建仓。")
    if scheme in ROTATIONS:
        period += "当前默认方案。" if scheme == PROMOTED_ROTATION else "手选研究观察方案。"
        period += ("隐波历史不足时不调整美股与黄金之间的比例。回测含境外期权数据补缺，场内股票与基金佣金分别为万分之二点五、万分之二，"
                   "每笔最低五元，另计历史印花税、单边 12 个基点滑点和冲击成本。模拟盘从建户后开始撮合，按模拟账户费率计费。")
        if scheme in (NASDAQ_TILT, "fund_bg_pub12_iv20"):
            period += "美股预算中，纳指 100 占 85.18%，标普 500 占 14.82%，较原比例向纳指增配 15 个百分点，集中度更高。"
        if scheme == "fund_bg_pub12_iv20":
            period += "股票上限 75%（进攻双平滑门控），精选前 12 股，调仓目标单股上限 12%（月内涨跌可能漂移）。"
    elif scheme in MAINLINE_OBS or scheme in V2_FAMILY_OBS or scheme in R124_OBS:
        period += ("研究观察方案。场内股票与基金佣金分别为万分之二点五、万分之二，每笔最低五元，另计历史印花税、单边 12 个基点滑点和冲击成本。"
                   "模拟盘从建户后开始撮合，按模拟账户费率计费。")
    if scheme in WEIGHTED or scheme in MAINLINE_OBS or scheme in V2_FAMILY_OBS or scheme in ("fund_reference", "fund_core", "fund_three", "fund_boost") or scheme.startswith(("fund_focus_", "fund_peer_", "fund_market_", "fund_shared_", "fund_hard_")):
        period += "代理段的股票统一按日均价模拟，旧版开盘价回放另存。"
    elif scheme not in LEARNED:
        period += "代理段的股票按开盘价模拟。"
    return (f"{tier(capital)//10000} 万元起投，A 股整手、按月调仓。" + period +
            "场内段基金按日均价模拟。" + execution + "同类基金替换用于当前配置，未计入历史成绩。")


def history():
    fund = table(CURVES)
    proxy = table(PROXY)
    first = fund.index[0]
    early = proxy.loc[proxy.index < first].div(proxy.loc[first])
    combined = pd.concat([early, fund], join="inner")
    for scheme in LEARNED:
        columns = [f"{scheme}_{amount}" for amount in (1000000, 3000000)]
        combined.loc[combined.index < "2017-01-03", columns] = float("nan")
    return combined.div(combined.bfill().iloc[0])


def scheme_category(key: str) -> str:
    """电脑端与手机端统一的 6 层清晰方案分类（主力与多引擎置顶，早期研究收拢到底部）。"""
    if key in (PROMOTED_ROTATION, DUAL_CORE_1X, JEPA_PA_V5):
        return "主力旗舰（不借钱）"
    if key in VANGUARD_BOOST_SPECS:
        return "两融与期指增压"
    if key in APEX_CTA_SPECS:
        return "全天候多引擎（+商品多空）"
    if key in (JEPA_PA_V45, JEPA_PA_V2):
        return "自研世界模型演进"
    if key in R124_OBS or key in ROTATIONS:
        return "进攻门控与海外对照"
    return "经典底盘与历史研究"


SCHEME_CATEGORY_ORDER = (
    "主力旗舰（不借钱）",
    "两融与期指增压",
    "全天候多引擎（+商品多空）",
    "自研世界模型演进",
    "进攻门控与海外对照",
    "经典底盘与历史研究",
)


def schemes():
    stock_rule = ("A 股沿用 Alpha-Max 评分，模型预测占 50%，公司与交易特征占 25%，行业景气与估值占 25%。"
                  "股票资金分三组，每组 20 只，每月轮换一组。同一只股票入选几组，就占 60 个名额中的几份。")
    wdro_stock_rule = ("A 股先以候选池生成初始排序与信念分，再经换手锚定 Wasserstein DRO 凸规划求解当月个股权重"
                       "（低信念或高相关性标的权重可自然归零，单股目标不超过股票仓的 15%）。")
    wdro_schemes = {"fund_main_towdro", "fund_main_synergy"} | (set(V2_FAMILY_OBS) - {"fund_v2_mm63"})
    return {key: dict(short=name, name=name, category=scheme_category(key), style="月度调仓 · 场内基金与个股",
                      period_label="2017 年起" if key in LEARNED else "2008–2026 拼接",
                      desc=(description if key.endswith("_reference") or key in ROTATIONS or key in R124_OBS
                            else (wdro_stock_rule + description if key in wdro_schemes else stock_rule + description)),
                      raw_note=basis(key),
                      metrics_11y=dict(cagr=None, sharpe=None, calmar=None, max_dd=None,
                                       win_years="—", oos_cagr=None, oos_dd=None),
                      forward_expect="见历史区间与持有风险",
                      **({"paper_unavailable": "含港股通 H 股换持，走独立 A+H 混合原生模拟账本（HK_PORT:fund_bg_pub12_iv20_ah30），不混入纯 A 股模拟盘。"} if key == R132_AH30 else {}))
            for key, (name, description, color) in CATALOG.items()}


def rotation_ready(row):
    observed = row.get("us_day")
    shift = row.get("shift")
    return (pd.notna(observed) and pd.notna(shift) and isfinite(shift)
            and 1 <= (row["last"] - observed).days <= 7)


def fallback_scheme_for(scheme):
    return PROMOTED_FALLBACK if scheme == "fund_bg_pub12_iv20" else "fund_public_core"


def public_fallback(targets, capital, decision, scheme=None):
    base = fallback_scheme_for(scheme or PROMOTED_ROTATION)
    key = (base, capital, decision)
    if key not in targets.index:
        return None
    matches = targets.loc[[key]]
    if len(matches) != 1 or not matches.iloc[0]["last"] < decision:
        return None
    return matches.iloc[0].rename(decision)


def target(scheme, session, capital=1000000):
    all_targets = table(TARGETS)
    bucket = (scheme, tier(capital))
    if bucket not in all_targets.index:
        raise SignalUnavailable(f"{CATALOG[scheme][0]} 暂无 {tier(capital) // 10000} 万元档月度目标。")
    available = all_targets.loc[bucket]
    stamp = pd.Timestamp(session)
    index = available.index.searchsorted(stamp, side="right") - 1
    if index < 0 or (scheme in LEARNED and stamp < pd.Timestamp("2017-01-03")):
        raise SignalUnavailable(f"{CATALOG[scheme][0]} 暂无 {session[:7]} 的月度目标。")
    decision_day = available.index[index]
    if int((available.index == decision_day).sum()) != 1:
        raise SignalUnavailable(f"{CATALOG[scheme][0]} 在 {decision_day.date()} 存在重复月度目标，尚未核实。")
    row = available.iloc[index]
    observation = {}
    if scheme in ROTATIONS or scheme in IV_OBSERVATIONS:
        if row["last"] < row.name and rotation_ready(row):
            observation = dict(us_day=row.us_day.date().isoformat(), gold_shift=float(row["shift"]),
                               degraded=False, promoted=scheme == PROMOTED_ROTATION)
        elif scheme == PROMOTED_ROTATION:
            decision = row.name
            row = public_fallback(all_targets, tier(capital), decision, scheme=scheme)
            if row is None:
                raise SignalUnavailable(f"{decision.date()} 隐波数据无效，同日同本金档零隐波母目标尚未核实。")
            observation = dict(us_day=None, gold_shift=0.0, degraded=True, promoted=True)
        else:
            raise SignalUnavailable(f"{CATALOG[scheme][0]} 暂缺有效的境外观察数据。")
        if scheme in (NASDAQ_TILT, PROMOTED_ROTATION, *IV_OBSERVATIONS):
            observation["nasdaq_tilt"] = True
        if scheme in (HIGH52, HIGH52_FEB):
            observation["high52"] = "二月沿用原股票权重" if scheme == HIGH52_FEB and row.name.month == 2 else "按 52 周高点调整股票权重"
        if scheme == R130_CONTRARIAN:
            sr_obs = row.get("sr_obs_day")
            sr_deg = bool(row.get("sr_degraded")) if pd.notna(row.get("sr_degraded")) else False
            if pd.isna(sr_obs) or sr_obs > row["last"] or (row["last"] - sr_obs).days > 7:
                sr_deg = True
            observation["sr_obs_day"] = sr_obs.date().isoformat() if pd.notna(sr_obs) else None
            observation["sr_degraded"] = sr_deg
            observation["contrarian_c126"] = True
        if scheme == R132_AH30:
            raw_sw = row.get("ah_swaps")
            observation["ah_swaps"] = json.loads(raw_sw) if isinstance(raw_sw, str) and raw_sw else {}
    raw_src = row.get("stock_source")
    if isinstance(raw_src, str) and raw_src.strip():
        observation["stock_source"] = raw_src.strip()
    raw_fb = row.get("fallback_flag")
    if raw_fb is not None and pd.notna(raw_fb):
        observation["fallback_flag"] = bool(raw_fb)
    return dict(date=row.name.date().isoformat(), last=row["last"].date().isoformat(),
                carried=row.name.to_period("M") != stamp.to_period("M"), tier=tier(capital),
                equity=float(row.equity), cash=float(row.cash),
                funds={key: value for key, value in json.loads(row.funds).items() if value > 1e-12},
                stocks=json.loads(row.stocks), **observation)


def rotation_note(plan):
    if "gold_shift" not in plan:
        return ""
    shift = plan["gold_shift"]
    gold = plan["funds"].get("518880", 0.)
    us = sum(plan["funds"].get(code, 0.) for code in ("513500", "513100"))
    if plan.get("degraded"):
        action = "上期目标按同底仓零隐波母目标比例重算" if plan.get("carried") else "本期目标自动按同底仓零隐波母目标比例执行"
        return (f"境外隐波数据缺失、日期无效或超过 7 个自然日，{action}。"
                f"采用 {plan['date']} 同档目标，黄金调整 0.000 个百分点。"
                f"目标为美股 {us:.2%}、黄金 {gold:.2%}。盘中价格和整手取整会影响实际占比。")
    change = f"黄金较无隐波母目标{'增加' if shift > 0 else '减少'} {abs(shift) * 100:.3f} 个百分点" if shift else "黄金比例不变"
    replay = "该目标按历史数据重算，模拟从建户后开始。" if plan["date"] <= "2026-12-01" else ""
    split = ""
    if plan.get("nasdaq_tilt") and us:
        nasdaq = plan["funds"]["513100"]
        split = (f"纳指占美股预算的 {nasdaq / us:.2%}。按整个账户计算，纳指占 {nasdaq:.2%}，"
                 f"标普占 {us - nasdaq:.2%}，较原美股结构向纳指转移 {us * 15:.2f} 个百分点。")
    prefix = "当前默认方案。" if plan.get("promoted") else "研究观察。"
    if plan.get("high52"):
        prefix += plan["high52"] + "，股票总预算不变。"
    if plan.get("contrarian_c126"):
        if plan.get("sr_degraded"):
            prefix += "非股半年逆向信号超期或冻结，本期非股比例退回默认母目标。"
        else:
            obs_txt = f"（A 股交易日历 T−2 截断至 {plan['sr_obs_day']}）" if plan.get("sr_obs_day") else ""
            prefix += f"非 A 股子仓按 126 日指数加权夏普逆向再平衡{obs_txt}，A 股 12 股与总股仓不变；不宣传危机减回撤（2020 回撤变差、19 年超额近零）。"
    if "ah_swaps" in plan:
        swaps = plan["ah_swaps"]
        if swaps:
            items = "、".join(
                f"{ac}→港股 {info['hk_code']}.HK（{info.get('hk_name', '')}，T−2 溢价 {info['prem']:+.1%}，每手 {info['lot_size']} 股，红利税 {int(round(info['div_tax']*100))}%）"
                for ac, info in swaps.items()
            )
            prefix += (
                f"当前 A 股配置与实盘调仓清单仍按 A 股代码和人民币股数列示，真实换 H 目前仅在港股通独立模拟盘"
                f"（HK_PORT:fund_bg_pub12_iv20_ah30）自动执行；本期触发 A/H 折价换 H 股（≥30% 门槛）{len(swaps)} 只：{items}"
                f"（已开通港股通可按上述对应 H 股手动改买），其余个股与 ETF 保持纯 A 股配置。"
            )
        else:
            prefix += "当前仅在港股通独立模拟盘（HK_PORT:fund_bg_pub12_iv20_ah30）执行换 H；本期入选 12 股中无满足 ≥30% A/H 溢价门槛的港股通标的，全部沿用 A 股持有。"
    extra_warn = ""
    if plan.get("fallback_flag"):
        extra_warn += "【降级提示：本期专属选股池缺失或回退至规则底池，请注意核查 AI 池状态。】"
    elif plan.get("stock_source") == "jepa_pa_v45_proxy":
        extra_warn += "【注：v5 当前沿用 v4.5 同源 AI 选股池并叠加方向感知危机护盾，并非独立新选股模型。】"
    return (f"{prefix}{extra_warn}{replay}{change}。"
            f"目标为美股 {us:.2%}、黄金 {gold:.2%}。{split}盘中价格和整手取整会影响实际占比。")


def mainline_note(scheme, plan):
    if scheme not in MAINLINE_OBS and scheme not in V2_FAMILY_OBS:
        return ""
    tag = "全家族 2.0 研究观察" if scheme in V2_FAMILY_OBS else "主线研究观察"
    replay = "该目标按历史数据重算，模拟从建户后开始。" if plan["date"] <= "2026-12-01" else ""
    b30 = plan["funds"].get("511090", 0.0)
    b30_txt = f"、30 年国债 {b30:.2%}" if b30 > 1e-6 else ""
    return (f"{tag}。{replay}本期目标配置 {len(plan['stocks'])} 只个股，股票目标 {plan['equity']:.2%}、现金 {plan['cash']:.2%}{b30_txt}。"
            "盘中价格和整手取整会影响实际占比。")


def sleeve_weights(plan):
    weights = dict(STOCK=plan["equity"], CASH=plan["cash"])
    for code, weight in plan["funds"].items():
        sleeve = {"513500": "US_EQ", "513100": "US_EQ", "518880": "GOLD", "160216": "OTHER"}.get(code, "BOND")
        weights[sleeve] = weights.get(sleeve, 0.) + weight
    return weights


def selection_notes(scheme, plan):
    if plan.get("degraded"):
        scheme = fallback_scheme_for(scheme)
    variant = WEIGHTED.get(scheme)
    if not variant and not scheme.startswith(("fund_peer_", "fund_market_", "fund_shared_", "fund_hard_")):
        return "", {}
    shared = scheme.startswith(("fund_shared_", "fund_hard_"))
    multiplier = "2" if scheme.startswith("fund_hard_") else "1.5"
    adjusted = bool(variant) or shared or scheme.startswith("fund_market_")
    comparison = "共同选股 2 倍版" if variant else "扣除大盘版" if shared else "原同跌版" if adjusted else "原版"
    if variant in PATH_RULES:
        comparison = "21 日趋势均分版"
    missing = "本期逐股排序依据待核，仍按已发布的月度目标换算。"
    try:
        rows = table(SELECTION).loc[[(scheme, plan["tier"], pd.Timestamp(plan["date"]))]]
    except (SignalUnavailable, KeyError):
        return missing, {}
    if set(rows.code) != set(plan["stocks"]) or not rows.code.is_unique:
        return missing, {}
    notes = {}
    for row in rows.itertuples():
        held = "模型已持有" if row.existing else "模型未持有"
        if row.taken < row.pool:
            rule = f"同权且持有状态相同的 {row.pool} 只取 {row.taken} 只，排第 {row.place}"
        elif row.changed and row.existing:
            rule = "同权时优先保留模型持仓，本组全选，无需比较分值"
        else:
            rule = "本方案中同权且持有状态相同的股票全部入选，无需比较分值"
        if row.promoted:
            rule += "，同组若按代码排序会落选"
        if row.changed:
            rule += f"，{comparison}未入选"
        dates = f"截至 {row.observed.date()}，有效成交 {row.sessions}/21 日"
        gap = "，缺失按零计，可能低估同跌程度" if row.sessions < 21 else ""
        score = f"同跌分值 {row.isolated:.3f}{gap}" if row.sessions else "无有效成交，历史排序按零计算，不能判断同跌程度"
        if adjusted:
            score = f"扣除大盘后的同跌分值 {row.isolated:.3f}" if row.sessions else "无有效成交，不能判断同跌程度"
            if row.sessions < 21:
                score += "，同组内排在完整成交记录之后"
        notes[row.code] = f"{held}。{rule}。{dates}，{score}。"
        if variant:
            reason = "防御与进攻共同选中" if row.shared else "仅一侧选中"
            if variant == "depth" and row.shared:
                reason += f"，防御侧命中 {int(row.defense_count)} 组"
            if variant in ("mix", "joint"):
                reason += f"，21 日涨幅 {row.trend:.2%}，同权 {int(row.count_group)} 只排第 {int(row.rank_trend)}，趋势名额 {int(row.seats)}"
            if variant in PATH_RULES:
                if variant == "public" and row.reports:
                    reason += f"，{int(row.fund_count)} 只样本基金重仓"
                reason += (f"，{int(row.window)} 日涨幅 {row.momentum:.2%}，同权 {int(row.count_group)} 只排第 "
                           f"{int(row.rank_trend)}，排序名额 {int(row.seats)}")
            reason += f"，分配前乘 {row.factor:.4g}。"
            if scheme in (HIGH52, HIGH52_FEB):
                if scheme == HIGH52_FEB and plan["date"][5:7] == "02":
                    reason += "二月保留原配权重。"
                elif pd.isna(row.peak_ratio):
                    reason += f"52 周内有效成交 {int(row.sessions52)} 天，未满足配对条件，保留原配权重。"
                else:
                    adjustment = round((row.peak_scale - 1) * 100)
                    action = f"原配权重调整 {adjustment:+d}%" if adjustment else "保留原配权重"
                    reason += f"收盘价为 52 周最高收盘价的 {row.peak_ratio:.2%}，{action}。"
            if row.capped:
                reason += "调仓目标单股已封顶至总资产 12%（月内涨跌可能漂移）。" if scheme in R124_SCHEMES else "单股目标已调至本期总资产的 10%。"
            sw = (plan.get("ah_swaps") or {}).get(row.code)
            if sw:
                reason += (
                    f"【仅港股模拟盘换H】本清单按 A 股代码列示；港股通模拟盘（HK_PORT:fund_bg_pub12_iv20_ah30）"
                    f"自动换持港股 {sw['hk_code']}.HK（T−2 A/H 溢价 {sw['prem']:+.1%}，每手 {sw['lot_size']} 股，"
                    f"红利税 {int(round(sw['div_tax']*100))}%），开通港股通可手动改买该 H 股。"
                )
            notes[row.code] = reason + notes[row.code]
        elif shared:
            factor = f"防御与进攻共同选中，分配前乘 {multiplier}。" if row.shared else "仅一侧选中，分配前乘 1。"
            notes[row.code] = factor + notes[row.code]
    added = "、".join(rows.loc[rows.changed, "code"])
    diff = f"较{comparison}多选 {added}，少选 {rows.previous.iloc[0].replace(',', '、')}" if added else f"与{comparison}名单一致"
    ranking = ("先选 21 日均有成交的股票，再选扣除沪深 300 影响后同跌分值较低的股票" if adjusted
               else "优先取同跌分值较低的股票")
    pick_count = len(rows)
    note = (f"本期模型前 {pick_count} 股{diff}。同权先保留模型持仓。持有状态也相同时，{ranking}。"
            "模型持仓来自该本金档的回测账户，与个人持仓分开。")
    if variant:
        note += f"两侧共同选中 {int(rows.shared.sum())} 只。{WEIGHT_RULES[variant][1]}"
        if variant in ("mix", "joint"):
            note += TREND_RULE
        if variant in PATH_RULES:
            note += PATH_WEIGHT
            if variant == "public":
                if rows.reports.iloc[0]:
                    note += f"本期采用 {int(rows.reports.iloc[0])} 份样本报告，最晚可用日为 {rows.latest.iloc[0].date()}。"
                else:
                    note += "本期无符合规则的样本报告，按 21 日涨幅排序。"
            if added:
                note += "两方案按各自模型原持仓选股，名单差异在分配权重前已产生。"
        if scheme in (HIGH52, HIGH52_FEB):
            note += "二月沿用原权重。" if scheme == HIGH52_FEB and plan["date"][5:7] == "02" else HIGH52_RULE
        note += "按原股票预算分摊。另选精选清单会改为等权。"
    elif shared:
        note += f"两侧共同选中 {int(rows.shared.sum())} 只，原权重先乘 {multiplier}，再按股票总预算分摊。另选精选清单会改为等权。"
    return note, notes


def commodity_prices():
    frame = pd.read_parquet(LOF, filters=[("code", "==", "160216")])
    return frame.sort_values("trading_date").drop_duplicates("trading_date", keep="last")


def choose_funds(funds, quotes, session, held=()):
    from invest.modules.portfolio.rebalance_diff import CROSS_BORDER_PREMIUM_BLOCK

    results = []
    for anchor, weight in funds.items():
        exposure, codes = EXPOSURES[anchor]
        choices = []
        for code in codes:
            quote = quotes.get(code, {})
            price = quote.get("close")
            if (quote.get("price_date") != session or quote.get("is_suspended") or quote.get("is_missing_price")
                    or price is None or not isfinite(price) or price <= 0):
                continue
            same_day_prem = quote.get("nav_date") == session or quote.get("iopv_date") == session
            premium = quote.get("premium") if same_day_prem else None
            premium_basis = quote.get("premium_basis") if same_day_prem else None
            foreign = anchor in ("513100", "513500", "160216")
            ready = not foreign or premium is None or premium <= CROSS_BORDER_PREMIUM_BLOCK
            choices.append(dict(code=code, held=code in held, ready=ready, amount=quote.get("amt20") or 0.,
                                price_date=session, nav_date=quote.get("nav_date"), iopv_date=quote.get("iopv_date"),
                                premium=premium, premium_basis=premium_basis,
                                historical_premium=quote.get("historical_premium")))
        if not choices:
            raise SignalUnavailable(f"{exposure} 暂无 {session} 的有效收盘行情。")
        def priority(item):
            premium = item["premium"]
            state = 2 if not item["ready"] else 1 if foreign and premium is None else 0
            spread = premium if premium is not None else item["historical_premium"]
            return (not item["ready"], not item["held"], state, spread if foreign and spread is not None else float("inf"),
                    -item["amount"], item["code"])
        choices.sort(key=priority)
        chosen = choices[0]
        is_iopv = chosen.get("premium_basis") == "same_date_iopv"
        if not chosen["ready"]:
            otc_tip = ""
            if anchor in ("513100", "513500"):
                try:
                    from invest.modules.data import otc_funds as _otc_mod
                    _omap = _otc_mod.load_otc_fund_map()
                    _cands = ("000834", "008971", "017091", "270042", "040046") if anchor == "513100" else ("050025", "017641", "019305", "006075")
                    _open_list = []
                    _all_tiny_cap = True
                    for _oc in _cands:
                        _info = _omap.get(_oc)
                        if not _info:
                            continue
                        _st = str(_info.get("purchase_status") or "")
                        _lim = _info.get("daily_limit")
                        if ("暂停" in _st) or (_lim is not None and float(_lim) <= 0):
                            continue
                        if _lim is not None and float(_lim) > 0:
                            if float(_lim) > 100:
                                _all_tiny_cap = False
                            _open_list.append(f"{_oc}(限额{int(float(_lim))}元/日)")
                        else:
                            _all_tiny_cap = False
                            _open_list.append(_oc)
                    if _open_list:
                        _lbl = "纳指 100" if anchor == "513100" else "标普 500"
                        _cap_note = "；均属极小额限购，大额预算建议先留现金/短债等场内溢价回落至 5% 以内" if _all_tiny_cap else "，满 7 天免惩罚费"
                        otc_tip = f"；当前可申购的 0% 溢价场外{_lbl}联接：{'、'.join(_open_list[:3])}（已剔除暂停申购品种{_cap_note}）"
                    else:
                        otc_tip = "；当前主流场外联接均处于暂停申购状态，预算先留现金/短债等待场内溢价回落至 5% 以内"
                except Exception:
                    otc_tip = "；可改走当前开放申购的 0% 溢价场外指数联接，或先留现金/货基等待溢价回落"
            if is_iopv:
                reason = f"按 {session} 交易所 IOPV 估算溢价 {chosen['premium']:+.2%}（超过 5%，暂停新增买入，列出目标差额{otc_tip}）"
            else:
                reason = f"同日溢价超过 5%，暂停新增买入，列出目标差额{otc_tip}"
        elif foreign and chosen["premium"] is None:
            reason = f"按市价估算，净值日 {chosen['nav_date'] or '暂无'}，当日溢价未知"
        elif chosen["held"]:
            reason = f"沿用持仓（{session} IOPV 溢价 {chosen['premium']:+.2%}）" if is_iopv else "沿用持仓"
        elif foreign:
            reason = f"同日交易所 IOPV 溢价较低（{chosen['premium']:+.2%}）" if is_iopv else "同日溢价较低"
        else:
            reason = "近 20 日成交额优先"
        if foreign and chosen["premium"] is None and chosen["historical_premium"] is not None:
            basis = f"{chosen['nav_date']} 收盘价与同日净值相比" if chosen["nav_date"] else "最近一次已知溢价（日期待核）"
            reason = (f"按 {session} 市价估算，当日溢价未知。"
                      f"{basis}为 {chosen['historical_premium']:+.2%}，仅作历史参考")
        results.append(dict(exposure=exposure, anchor=anchor, weight=weight, code=chosen["code"],
                            reason=reason, choices=choices))
    return results


def _load_live_dual_core_returns(
    *,
    after_ts: pd.Timestamp,
    as_of_day: date | None = None,
    db_path=None,
) -> pd.Series:
    """从只读业务库读取前向模拟盘（PORT:fund_bg_dual_core_1x，缺失日期回退 50/50 v5+pub12）日收益尾段。"""
    import sqlite3
    from contextlib import closing
    from invest.platform.runtime.paths import BUSINESS_DB

    db = db_path or BUSINESS_DB
    if not db.is_file():
        return pd.Series(dtype=float)
    as_of_iso = as_of_day.isoformat() if as_of_day is not None else "9999-12-31"
    after_iso = after_ts.date().isoformat()
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3.0)) as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='port_paper_nav'"
            ).fetchone()
            if not has_tbl:
                return pd.Series(dtype=float)

            def _read_ret(account_id: str) -> pd.Series:
                rows = conn.execute(
                    "SELECT trading_date, unit_nav FROM port_paper_nav "
                    "WHERE account_id=? AND trading_date<=? AND unit_nav IS NOT NULL AND unit_nav>0 "
                    "ORDER BY trading_date",
                    (account_id, as_of_iso),
                ).fetchall()
                if len(rows) < 2:
                    return pd.Series(dtype=float)
                s = pd.Series(
                    [float(r[1]) for r in rows],
                    index=pd.to_datetime([r[0] for r in rows]).normalize(),
                    dtype=float,
                )
                s = s[~s.index.duplicated(keep="last")].sort_index()
                ret = s.pct_change().dropna()
                return ret.loc[ret.index > after_ts]

            r_dual = _read_ret(f"PORT:{DUAL_CORE_1X}")
            r_v5 = _read_ret(f"PORT:{JEPA_PA_V5}")
            r_def = _read_ret(f"PORT:{PROMOTED_ROTATION}")
            # 优先使用直接双核净值，缺口日用 50/50 合并，仍缺的过渡日（如双核刚建户前）用现役默认补齐防 9 日跳空
            r_blend = pd.Series(dtype=float)
            if not r_v5.empty and not r_def.empty:
                common = r_v5.index.intersection(r_def.index)
                if len(common) > 0:
                    r_blend = 0.5 * r_v5.loc[common] + 0.5 * r_def.loc[common]
            merged = r_dual.copy() if not r_dual.empty else pd.Series(dtype=float)
            if not r_blend.empty:
                merged = merged.combine_first(r_blend) if not merged.empty else r_blend.copy()
            if not r_def.empty:
                merged = merged.combine_first(r_def) if not merged.empty else r_def.copy()
            if merged.empty:
                return pd.Series(dtype=float)
            merged = merged.sort_index()
            return merged.loc[merged.index > pd.Timestamp(after_iso)]
    except Exception:
        return pd.Series(dtype=float)


def vanguard_boost_status(
    scheme_id: str,
    as_of_day: date | None = None,
    capital: float = 1_000_000.0,
) -> dict | None:
    """计算「猛将增压」三档方案的实时挡位、两融资金拆解与 300 万+ 股指期货免息替代算盘（严格 T-2 因果）。"""
    spec = VANGUARD_BOOST_SPECS.get(scheme_id)
    if not spec:
        return None
    own_equity = max(float(capital or 0.0), 0.0)
    target_lev = float(spec["target_lev"])
    borrow_rate = float(spec["annual_borrow_rate"])
    mode = str(spec["mode"])

    # 基于双核底盘（50% 自研 v5 + 50% 现役默认）计算严格 T-2 回撤与 20 日波动率；
    # 封存曲线末日之后自动无缝拼接前向模拟盘（PORT:fund_bg_dual_core_1x 或 v5/pub12 50/50）实盘净值，永不冻结在封存日
    base_dd = 0.0
    base_vol20 = 0.13
    obs_day_str = ""
    active_lev = 1.0 if mode == "low_churn_adaptive" else target_lev
    ref_day = as_of_day or datetime.now(timezone(timedelta(hours=8))).date()
    try:
        curves = table(CURVES)
        col_v5 = f"{JEPA_PA_V5}_1000000"
        col_def = f"{PROMOTED_ROTATION}_1000000"
        if col_v5 in curves.columns and col_def in curves.columns:
            sub = curves[[col_v5, col_def]].dropna()
            if as_of_day is not None:
                sub = sub.loc[sub.index <= pd.Timestamp(as_of_day)]
            if len(sub) >= 30:
                r_base = 0.5 * sub[col_v5].pct_change().fillna(0.0) + 0.5 * sub[col_def].pct_change().fillna(0.0)
                sealed_last = sub.index[-1]
                # 衔接前向模拟盘实盘日收益（严格只读，零锁库）并全面检测首段/中间/尾段/空表断档
                live_tail = _load_live_dual_core_returns(after_ts=sealed_last, as_of_day=as_of_day)
                gap_days_head = 0
                gap_days_internal = 0
                if not live_tail.empty:
                    gap_days_head = int((live_tail.index[0] - sealed_last).days)
                    if len(live_tail) >= 2:
                        diffs = pd.Series(live_tail.index).diff().dropna().dt.days
                        gap_days_internal = int(diffs.max()) if not diffs.empty else 0
                    r_base = pd.concat([r_base, live_tail]).sort_index()
                    r_base = r_base[~r_base.index.duplicated(keep="last")]
                tail_stale_days = int((ref_day - r_base.index[-1].date()).days)
                stale_or_gapped = (
                    (live_tail.empty and (ref_day - sealed_last.date()).days > 10)
                    or gap_days_head > 10
                    or gap_days_internal > 10
                    or tail_stale_days > 10
                )
                nav_base = (1.0 + r_base).cumprod()
                dd_raw = nav_base / nav_base.cummax() - 1.0
                vol20_s = r_base.rolling(20, min_periods=10).std() * (252.0 ** 0.5)
                # 严格 T-2 滞后：真实观测日为倒数第 3 个交易日
                dd_lag2 = dd_raw.shift(2).fillna(0.0)
                vol_lag2 = vol20_s.shift(2).fillna(0.13)
                obs_day_str = r_base.index[-3].date().isoformat() if len(r_base) >= 3 else r_base.index[-1].date().isoformat()
                base_dd = float(dd_lag2.iloc[-1])
                base_vol20 = float(vol_lag2.iloc[-1])
                if mode == "low_churn_adaptive":
                    dd_cut = float(spec["dd_cut"])
                    dd_rec = float(spec["dd_recover"])
                    vol_cap = float(spec["vol_cap"])
                    vol_rec = float(spec["vol_recover"])
                    cur_l = target_lev
                    weeks = r_base.index.to_period("W")
                    months = r_base.index.to_period("M")
                    for i in range(1, len(r_base)):
                        if weeks[i] != weeks[i - 1] or months[i] != months[i - 1]:
                            d_i = float(dd_lag2.iloc[i])
                            v_i = float(vol_lag2.iloc[i])
                            if d_i <= dd_cut or v_i >= vol_cap:
                                cur_l = 1.0
                            elif d_i >= dd_rec and v_i <= vol_rec:
                                cur_l = target_lev
                    # 空表、首段断档、中间断档或尾段停更超 10 自然日均强制退回 1.00 倍无杠杆防守
                    active_lev = 1.0 if stale_or_gapped else cur_l
                else:
                    # 常驻 1.5 倍两融与期指免息 1.5 倍不依赖回撤切换开关，恒按目标倍率运行
                    active_lev = target_lev
    except Exception:
        active_lev = 1.0 if mode == "low_churn_adaptive" else target_lev

    target_gross = round(own_equity * active_lev, 2)
    borrow_amount = round(max(target_gross - own_equity, 0.0), 2)
    est_collateral_pct = round((target_gross / borrow_amount) * 100.0, 1) if borrow_amount > 1.0 else None
    est_annual_interest = round(borrow_amount * borrow_rate, 2)
    est_daily_interest = round(est_annual_interest / 365.0, 2)

    if mode == "low_churn_adaptive":
        if active_lev > 1.01:
            regime_label = f"顺风增压档 · {active_lev:.2f} 倍"
            tone = "ok"
            action_note = (
                f"当前双核底盘回撤 {base_dd * 100:+.2f}%、20 日波动 {base_vol20 * 100:.1f}%，未触及避险线"
                f"（回撤超 7.5% 或波动超 21%），保持 {active_lev:.2f} 倍顺风增压。"
            )
        else:
            regime_label = "逆风避险档 · 自动退回 1.00 倍无杠杆"
            tone = "warn"
            action_note = (
                f"当前双核底盘回撤 {base_dd * 100:+.2f}%、20 日波动 {base_vol20 * 100:.1f}%，已触发风控，"
                "自动清零融资退回 1.00 倍无杠杆防守，待回撤收窄至 2.5% 以内且波动回落至 18% 以下再恢复 1.5 倍。"
            )
    elif mode == "futures_basis":
        regime_label = f"300 万+ 期指免息 · {active_lev:.2f} 倍"
        tone = "info"
        action_note = "证券自有底仓 90% + 期货账户实划保证金现金 10%（合计 100% 自有，零两融利息），额外 0.5 倍敞口以中证 500/1000 远季贴水股指期货承载。"
    else:
        regime_label = f"常驻增压 · {active_lev:.2f} 倍两融"
        tone = "info"
        action_note = "常驻 1.50 倍双核敞口、每月初随净值再平衡，无须择时切换；请留意维持担保比例安全垫。"

    # 300 万+ 股指期货替代估算（优先读取中金所远季主力 IC 合约最新结算价，缺数据时按 120 万/手估算）
    contract_notional = 1_200_000.0
    futures_contract = "IC2703"
    try:
        cffex_p = STD_ROOT / "derivatives" / "cffex_futures_daily.parquet"
        if cffex_p.is_file():
            cdf = pd.read_parquet(cffex_p, columns=["trading_date", "symbol", "settle", "close", "open_interest"])
            max_d = cdf["trading_date"].max()
            sub_ic = cdf[(cdf["trading_date"] == max_d) & cdf["symbol"].astype(str).str.startswith("IC")]
            if not sub_ic.empty:
                best_ic = sub_ic.sort_values("open_interest", ascending=False).iloc[0]
                px_ic = float(best_ic["settle"] if pd.notna(best_ic["settle"]) and float(best_ic["settle"]) > 0 else best_ic["close"])
                if px_ic > 0:
                    futures_contract = str(best_ic["symbol"]).upper()
                    contract_notional = round(px_ic * 200.0, 2)
    except Exception:
        pass
    futures_ready = (mode == "futures_basis") and (own_equity >= 2_400_000.0) and (borrow_amount >= contract_notional * 0.80)
    ic_lots = int(round(borrow_amount / contract_notional)) if futures_ready else 0
    futures_margin_est = round(ic_lots * contract_notional * 0.15, 2)
    if mode == "futures_basis":
        futures_cash_carve_pct = 10.0 if futures_ready else 0.0
        futures_cash = round(own_equity * 0.10, 2) if futures_ready else 0.0
        spot_own = round(own_equity - futures_cash, 2)
        active_lev = round((spot_own + ic_lots * contract_notional) / max(own_equity, 1.0), 2) if futures_ready else 1.0
        target_gross = round(spot_own + ic_lots * contract_notional, 2) if futures_ready else round(own_equity, 2)
        borrow_amount = round(ic_lots * contract_notional, 2) if futures_ready else 0.0
    else:
        futures_cash_carve_pct = 0.0
        futures_cash = 0.0
        spot_own = round(own_equity, 2)
    saved_interest_yr = round(borrow_amount * 0.060, 2) if mode == "futures_basis" else round((own_equity * max(target_lev - 1.0, 0.0)) * 0.060, 2)
    if mode != "futures_basis":
        futures_summary = ""
    elif futures_ready:
        futures_summary = (
            f"当前自有资金 {own_equity / 10000:.1f} 万：证券底仓 {spot_own / 10000:.1f} 万（{100 - futures_cash_carve_pct:.0f}%）+ "
            f"期货户实划 {futures_cash / 10000:.1f} 万（{futures_cash_carve_pct:.0f}%），开多 {ic_lots} 手 {futures_contract}"
            f"（单手名义约 {contract_notional / 10000:.1f} 万，占用保证金约 {futures_margin_est / 10000:.1f} 万，安全垫 {futures_cash / max(futures_margin_est, 1.0):.2f} 倍，实际全口径敞口约 {active_lev:.2f} 倍），"
            f"每年省下约 {saved_interest_yr / 10000:.2f} 万元两融利息。"
        )
    else:
        futures_summary = (
            f"当前自有资金 {own_equity / 10000:.1f} 万未达 1 手 {futures_contract} 门槛"
            f"（1 手名义约 {contract_notional / 10000:.1f} 万、15% 保证金约 {contract_notional * 0.15 / 10000:.1f} 万，需约 240～300 万元以上才够按 0.5x 敞口与 1.5 倍以上安全垫开仓）。"
            f"本次不下期货单，全部按 1.00 倍纯现货执行；如需在当前资金档实现 1.5 倍增压，请切换「猛将增压 · 两融版」。"
        )

    return {
        "scheme_id": scheme_id,
        "label": spec["label"],
        "mode": mode,
        "as_of_day": obs_day_str,
        "target_leverage": target_lev,
        "active_leverage": active_lev,
        "regime_label": regime_label,
        "tone": tone,
        "action_note": action_note,
        "reason": action_note,
        "base_dd_pct": round(base_dd * 100.0, 2),
        "base_vol20_pct": round(base_vol20 * 100.0, 1),
        "annual_borrow_rate_pct": round(borrow_rate * 100.0, 2),
        "capital": round(own_equity, 2),
        "own_equity": round(own_equity, 2),
        "spot_own": spot_own,
        "futures_cash_carve_pct": futures_cash_carve_pct,
        "futures_cash": futures_cash,
        "futures_contract": futures_contract,
        "futures_contract_notional": contract_notional,
        "target_gross": target_gross,
        "borrow_amount": borrow_amount,
        "est_collateral_pct": est_collateral_pct,
        "est_annual_interest": est_annual_interest,
        "est_daily_interest": est_daily_interest,
        "futures_ready": futures_ready,
        "futures_lots_est": ic_lots,
        "futures_margin_est": futures_margin_est,
        "saved_interest_yr": saved_interest_yr,
        "futures_summary": futures_summary,
    }


def apex_cta_execution_plan(
    scheme_id: str,
    capital: float = 3_000_000.0,
) -> dict | None:
    """生成「全天候多引擎」现货账户 vs 期货账户实划现金一键配平算盘与每周四 30 品种商品 CTA 具体开平手数。"""
    spec = APEX_CTA_SPECS.get(scheme_id)
    if not spec:
        return None
    tot = max(float(capital or 0.0), 0.0)
    spot_pct = float(spec["spot_pct"])
    cash_pct = float(spec["cash_carve_pct"])
    spot_lev = float(spec["spot_lev"])
    borrow_rate = float(spec["annual_borrow_rate"])
    cta_pct = float(spec["cta_notional_pct"])
    treasury_t_pct = float(spec.get("treasury_t_notional_pct") or 0.0)
    sniper_pct = float(spec["sniper_pct"])

    spot_own = round(tot * spot_pct, 2)
    spot_gross = round(spot_own * spot_lev, 2)
    spot_borrow = round(max(spot_gross - spot_own, 0.0), 2)
    futures_cash = round(tot * cash_pct, 2)
    cta_subacct = round(tot * cta_pct, 2)
    # 读取最新商品期货周频信号与真实中金所 T 主力合约，强制校验时效（>10 自然日视为过期，禁止输出误导性可执行手数）与真实保证金硬约束
    cta_path = DATA_ROOT / "回测" / "cta_full30_live_signals.json"
    cta_as_of = ""
    cta_stale = True
    cta_orders: list[dict] = []
    cta_skipped: list[str] = []
    cta_margin_sum = 0.0
    t_live: dict = {}
    if cta_path.is_file():
        try:
            doc = json.loads(cta_path.read_text(encoding="utf-8"))
            t_live = doc.get("treasury_t_live") or {}
        except Exception:
            doc = {}
    else:
        doc = {}

    bj_today = datetime.now(timezone(timedelta(hours=8))).date()
    t_lot_notional = float(t_live.get("lot_notional_rmb") or 0.0)
    treasury_t_contract = str(t_live.get("symbol") or "").strip()
    treasury_t_as_of = str(t_live.get("trading_date") or "").strip()
    # 缺代码、缺日期、缺有效合约报价或日期超限（非 0<=age<=10）一律判停，严禁凭 110 万占位价出手数
    t_stale = True
    if treasury_t_contract and treasury_t_as_of and t_lot_notional > 100_000.0:
        try:
            t_age = (bj_today - date.fromisoformat(treasury_t_as_of[:10])).days
            t_stale = not (0 <= t_age <= 10)
        except ValueError:
            t_stale = True
    treasury_t_target_notional = round(tot * treasury_t_pct, 2)
    treasury_t_lots = (
        int(round(treasury_t_target_notional / t_lot_notional))
        if (not t_stale and treasury_t_target_notional >= 500_000.0)
        else 0
    )
    treasury_t_actual_notional = round(treasury_t_lots * t_lot_notional, 2) if treasury_t_lots > 0 else 0.0
    treasury_t_notional = treasury_t_actual_notional if treasury_t_lots > 0 else treasury_t_target_notional
    treasury_t_margin = round(treasury_t_actual_notional * 0.025, 2)
    est_collateral_pct = round((spot_gross / spot_borrow) * 100.0, 1) if spot_borrow > 1.0 else None
    est_annual_interest = round(spot_borrow * borrow_rate, 2)
    total_gross_exposure_pct = round((spot_pct * spot_lev + cta_pct + treasury_t_pct + sniper_pct) * 100.0, 1)
    meets_threshold = tot >= 3_000_000.0

    if doc:
        try:
            cta_as_of = str(doc.get("as_of") or "")
            if cta_as_of:
                try:
                    cta_age = (bj_today - date.fromisoformat(cta_as_of[:10])).days
                    cta_stale = not (0 <= cta_age <= 10)
                except ValueError:
                    cta_stale = True
            sigs = doc.get("signals") or []
            # 仅在信号新鲜（北京时间 0<=年龄<=10 天）时用连续权重从真实本金一次性取整，严格守住单品种<=25%、板块<=40%、总保证金<=期货现金*85%
            if not cta_stale and cta_subacct > 0:
                max_cta_mgn = max(0.0, futures_cash * 0.85 - treasury_t_margin)
                has_cont_w = any("target_weight" in it for it in sigs)
                scale = cta_subacct / 1_500_000.0
                for item in sigs:
                    if item.get("stale"):
                        continue
                    notional_1 = float(item.get("lot_notional_rmb") or 0.0)
                    mgn_1 = float(item.get("lot_margin_rmb") or 0.0)
                    if notional_1 <= 0 or mgn_1 <= 0:
                        continue
                    if notional_1 > cta_subacct * 0.25:
                        cta_skipped.append(f"{item.get('name', item.get('product'))}(单手{notional_1 / 10000:.1f}万超25%限)")
                        continue
                    if has_cont_w:
                        w_c = float(item.get("target_weight") or 0.0)
                        if abs(w_c) < 1e-9:
                            continue
                        raw_lots = w_c * cta_subacct / notional_1
                        scaled = int(round(raw_lots))
                    else:
                        base_lots = int(item.get("lots_150w") or 0)
                        if base_lots == 0:
                            continue
                        scaled = int(round(base_lots * scale))
                    if scaled == 0:
                        continue
                    # 整手后单品种名义不得超过子账户 25%
                    max_lots_single = max(1, int((cta_subacct * 0.25) // notional_1))
                    if abs(scaled) > max_lots_single:
                        scaled = max_lots_single if scaled > 0 else -max_lots_single
                    mgn_need = round(abs(scaled) * mgn_1, 2)
                    cta_orders.append({
                        "product": str(item.get("product") or ""),
                        "name": str(item.get("name") or ""),
                        "sector": str(item.get("sector") or ""),
                        "contract": str(item.get("dominant_contract") or ""),
                        "direction": "做多" if scaled > 0 else "做空",
                        "lots": scaled,
                        "abs_lots": abs(scaled),
                        "signal": round(float(item.get("sig_combined") or 0.0), 3),
                        "notional_rmb": round(abs(scaled) * notional_1, 0),
                        "margin_rmb": round(mgn_need, 0),
                        "lot_margin_rmb": mgn_1,
                        "lot_notional_rmb": notional_1,
                        "exec_window": str(item.get("next_exec_window_bj") or "周四 20:55–21:05"),
                    })
                cta_orders.sort(key=lambda r: abs(r["signal"]), reverse=True)
                # 硬预算守恒：最多 12 个品种 + 整手后复验单板块保证金 <= cta_subacct * 22% * 40% + 总保证金 <= 期货现金 * 85%
                cta_orders = cta_orders[:12]
                max_sector_mgn = cta_subacct * 0.22 * 0.40
                while True:
                    sec_mgn: dict[str, float] = {}
                    for r in cta_orders:
                        sec = r["sector"] or "其他"
                        sec_mgn[sec] = sec_mgn.get(sec, 0.0) + float(r["margin_rmb"])
                    over_secs = [s for s, mv in sec_mgn.items() if mv > max_sector_mgn + 1e-6]
                    if not over_secs:
                        break
                    sec_fix = max(over_secs, key=lambda s: sec_mgn[s])
                    cands = [r for r in cta_orders if (r["sector"] or "其他") == sec_fix and r["abs_lots"] > 0]
                    if not cands:
                        break
                    weakest = min(cands, key=lambda r: abs(r["signal"]))
                    nl = weakest["abs_lots"] - 1
                    if nl <= 0:
                        cta_skipped.append(f"{weakest['name']}(板块保证金上限缩手)")
                        cta_orders.remove(weakest)
                    else:
                        sign = 1 if weakest["lots"] > 0 else -1
                        weakest["lots"] = sign * nl
                        weakest["abs_lots"] = nl
                        weakest["notional_rmb"] = round(nl * weakest["lot_notional_rmb"], 0)
                        weakest["margin_rmb"] = round(nl * weakest["lot_margin_rmb"], 0)
                while True:
                    raw_mgn = sum(float(r["margin_rmb"]) for r in cta_orders)
                    if raw_mgn <= max_cta_mgn + 1e-6 or not cta_orders:
                        break
                    weakest = min(cta_orders, key=lambda r: abs(r["signal"]))
                    nl = weakest["abs_lots"] - 1
                    if nl <= 0:
                        cta_skipped.append(f"{weakest['name']}(保证金预算缩手)")
                        cta_orders.remove(weakest)
                    else:
                        sign = 1 if weakest["lots"] > 0 else -1
                        weakest["lots"] = sign * nl
                        weakest["abs_lots"] = nl
                        weakest["notional_rmb"] = round(nl * weakest["lot_notional_rmb"], 0)
                        weakest["margin_rmb"] = round(nl * weakest["lot_margin_rmb"], 0)
                cta_margin_sum = sum(float(r["margin_rmb"]) for r in cta_orders)
        except Exception as exc:
            logger.warning("读取商品期货信号失败 %s: %s", cta_path, exc)
            cta_stale = True

    actual_total_margin = round(cta_margin_sum + treasury_t_margin, 2)
    peak_mgn = actual_total_margin if actual_total_margin > 0 else round(tot * (cta_pct * 0.20 + treasury_t_pct * 0.025 + sniper_pct * 0.15), 2)
    mgn_safe_mult = round(futures_cash / max(peak_mgn, 1.0), 2)

    # 300 万+ 股指期货替代手数（IC/IM 按 120 万/手估算）
    ic_replace_lots = int(round(spot_borrow / 1_200_000.0)) if (scheme_id == APEX_FUT15 and spot_borrow >= 600_000.0) else 0
    sniper_notional = round(tot * sniper_pct, 2)

    if not meets_threshold:
        threshold_note = (
            f"当前试算资金 {tot / 10000:.1f} 万元低于 300 万元商品期货整手分散门槛（易因单手门槛过高导致保证金超支或品种集中），"
            "建议 300 万以下先用现役默认或纯现货方案，资金达 300 万后再评估期货腿。"
        )
    elif cta_stale:
        threshold_note = (
            f"【信号待刷新 · 暂不出手数】商品期货周频信号停在 {cta_as_of or '未知'}（已超 10 天未更新），"
            f"下方仅展示资金分账框架（期货户实划 {futures_cash / 10000:.1f} 万元现金，证券户留 {spot_own / 10000:.1f} 万元执行现货），请勿照旧手数下单。"
        )
    else:
        t_note = (
            f"并常驻做多中金所 10 年期国债期货 {treasury_t_contract} {treasury_t_lots} 手"
            f"（目标名义 {treasury_t_target_notional / 10000:.0f} 万、整手实际名义 {treasury_t_actual_notional / 10000:.1f} 万、保证金约 {treasury_t_margin / 10000:.1f} 万），"
            if treasury_t_lots > 0
            else ("国债期货 T 信号待刷新（暂不出手数），" if treasury_t_pct > 0 else "")
        )
        threshold_note = (
            f"资金已达 300 万门槛：请从总资金实划 {futures_cash / 10000:.1f} 万元真现金进入期货账户"
            f"（覆盖本期 CTA 实测保证金 {cta_margin_sum / 10000:.1f} 万元，{t_note}合计保证金 {actual_total_margin / 10000:.1f} 万元，实测安全垫 {mgn_safe_mult:.2f} 倍，绝不用股债 ETF 充抵），"
            f"其余 {spot_own / 10000:.1f} 万元留在证券账户执行现货。"
        )

    return {
        "scheme_id": scheme_id,
        "label": spec["label"],
        "tone": spec["tone"],
        "total_capital": round(tot, 2),
        "spot_pct": round(spot_pct * 100.0, 1),
        "cash_carve_pct": round(cash_pct * 100.0, 1),
        "spot_lev": spot_lev,
        "spot_own": spot_own,
        "spot_gross": spot_gross,
        "spot_borrow": spot_borrow,
        "total_gross_exposure_pct": total_gross_exposure_pct,
        "est_collateral_pct": est_collateral_pct,
        "annual_borrow_rate_pct": round(borrow_rate * 100.0, 2),
        "est_annual_interest": est_annual_interest,
        "futures_cash": futures_cash,
        "cta_notional_pct": round(cta_pct * 100.0, 1),
        "cta_subacct": cta_subacct,
        "treasury_t_notional_pct": round(treasury_t_pct * 100.0, 1),
        "treasury_t_target_notional": treasury_t_target_notional,
        "treasury_t_actual_notional": treasury_t_actual_notional,
        "treasury_t_notional": treasury_t_notional,
        "treasury_t_contract": treasury_t_contract,
        "treasury_t_as_of": treasury_t_as_of,
        "treasury_t_stale": t_stale,
        "treasury_t_lot_notional": round(t_lot_notional, 0),
        "treasury_t_lots": treasury_t_lots,
        "treasury_t_margin": treasury_t_margin,
        "peak_margin": peak_mgn,
        "margin_safe_mult": mgn_safe_mult,
        "cta_as_of": cta_as_of,
        "cta_stale": cta_stale,
        "cta_orders": cta_orders,
        "cta_order_count": len(cta_orders),
        "cta_margin_sum": round(cta_margin_sum, 0),
        "cta_skipped": cta_skipped,
        "ic_replace_lots": ic_replace_lots,
        "sniper_notional": sniper_notional,
        "meets_threshold": meets_threshold,
        "threshold_note": threshold_note,
    }
