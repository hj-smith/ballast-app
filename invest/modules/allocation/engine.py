"""跨资产配置实时引擎：基于本地标准日线计算 10 套实盘主锚、估值重力增强、静态经典与活态辅助/观察跨资产配置方案今日目标权重。"""
from __future__ import annotations

import json
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from invest.app.kit import cached
from invest.modules.allocation import fund_portfolios
from invest.modules.allocation.lots import domestic_qty, execution_summary as summarize_lots, stock_reference
from invest.modules.allocation.signal_history import BJ, SignalUnavailable, cutoff_at, snapshot_as_of
from invest.modules.screening.alpha_rules import scan_rule
from invest.platform.runtime import paths

ADAPTIVE_SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "screening" / "adaptive_ml_snapshot.json"
NN_SHADOW_LIVE_PATH = paths.DATA_ROOT / "回测" / "nn_shadow_live_snapshot.json"
NN_V2_LIVE_SNAPSHOT_PATH = paths.DATA_ROOT / "回测" / "nn_v2_live_snapshot.json"
ROUND11B_RESULTS_PATH = paths.DATA_ROOT / "回测" / "round11b_nn_v2_20y_results.json"
NN_V4_KM_LIVE_SNAPSHOT_PATH = paths.DATA_ROOT / "回测" / "nn_v4_km_live_snapshot.json"
JEPA_V2_LIVE_SNAPSHOT_PATH = paths.DATA_ROOT / "回测" / "jepa_pa_v2_live_snapshot.json"
ROUND16_V4_KM_RESULTS_PATH = paths.DATA_ROOT / "回测" / "round16_v4_km_3seed_results.json"
ROUND21_V4_BULL05_RESULTS_PATH = paths.DATA_ROOT / "回测" / "round21_v4_bullonly05_results.json"
ALPHA_MAX_LIVE_SNAPSHOT_PATH = paths.DATA_ROOT / "回测" / "alpha_max_valboom_live_snapshot.json"
HK_V2_LOWBETA_LIVE_SNAPSHOT_PATH = paths.DATA_ROOT / "回测" / "hk_v2_lowbeta_live_snapshot.json"
ROUND19_HK_V2_DELAYED1D_RESULTS_PATH = paths.DATA_ROOT / "回测" / "round19_hk_v2_delayed1d_results.json"

FIVE_CORE_RULES = (
    ("lowvol_cash_large@1", "中大盘低波", 0.25),
    ("lowturn_fcf_dividend@1", "低换手现金红利", 0.25),
    ("dividend_lowvol_hold@1", "持续红利低波", 0.15),
    ("gross_quality_accrual@1", "毛利质量低应计", 0.20),
    ("fscore_deep_value@1", "F分深度价值", 0.15),
)

ALLSEC30_RULES = (
    ("allsec_int30@1", "全行业四维30股", 1.00),
)

DIVIDEND_CASH_RULES = (
    ("lowturn_fcf_dividend@1", "低换手现金红利", 0.50),
    ("dividend_lowvol_hold@1", "持续红利低波", 0.50),
)

RATE_LOW_RULES = (
    ("lowturn_fcf_dividend@1", "低换手现金红利", 0.375),
    ("dividend_lowvol_hold@1", "持续红利低波", 0.375),
    ("gross_quality_accrual@1", "毛利质量低应计", 0.25),
)

RATE_HIGH_RULES = (
    ("lowturn_fcf_dividend@1", "低换手现金红利", 0.175),
    ("dividend_lowvol_hold@1", "持续红利低波", 0.175),
    ("gross_quality_accrual@1", "毛利质量低应计", 0.65),
)

GLOBAL_ETFS = [
    ("510880", "红利ETF", "A股红利", "CN_EQ"),
    ("510300", "沪深300ETF", "A股大盘", "CN_EQ"),
    ("159920", "恒生ETF", "港股大盘", "CN_EQ"),
    ("513100", "纳指ETF", "美国科技", "GL_EQ"),
    ("513500", "标普500ETF", "美国大盘", "GL_EQ"),
    ("513030", "德国DAX ETF", "欧洲核心", "GL_EQ"),
    ("513520", "日经225 ETF", "日本核心", "GL_EQ"),
    ("518880", "黄金ETF", "黄金避险", "GOLD"),
    ("159985", "豆粕ETF", "农产品", "COMM"),
    ("159980", "有色ETF", "工业金属", "COMM"),
    ("159981", "能源化工ETF", "能源化工", "COMM"),
    ("511010", "五年国债ETF", "利率债", "BOND"),
    ("511260", "十年国债ETF", "长久期债", "BOND"),
    ("511220", "城投债ETF", "信用债", "BOND"),
    ("511380", "可转债ETF", "股债混合", "CB"),
    ("511880", "银华日利ETF", "现金锚", "CASH"),
]

# 20.8 年双审新方案扩展实盘 ETF（不改原 16 资产全球风平池，避免历史方案漂移）
EXTRA_ALLOC_ETFS = [
    ("512890", "红利低波ETF", "A股红利低波", "CN_EQ"),
    ("511090", "30年国债ETF", "超长久期债", "BOND"),
    ("511360", "短融ETF", "短久期现金锚", "CASH"),
]
GLOBAL_ETF_CODES = frozenset(c for c, _, _, _ in GLOBAL_ETFS)

HRP_ASSET_CODES = (
    "510300", "510880", "159920", "513100", "513500", "513030", "518880", "511010", "511220",
)
HRP_BOND_CODES = ("511010", "511220")
AR_ASSET_CODES = (
    "510300", "510880", "159920", "513100", "513500", "513030", "513520", "518880", "511010",
)

HMM_STATE_WEIGHTS = {
    "顺风态": np.array([0.55, 0.15, 0.20, 0.10], dtype=np.float64),
    "均衡态": np.array([0.45, 0.20, 0.15, 0.20], dtype=np.float64),
    "防守态": np.array([0.20, 0.28, 0.12, 0.40], dtype=np.float64),
}

_SCHEME_BASE_DESCS: dict[str, str] = {
    "p_vm30_allweather": "20.8 年双长老盲审核心主力（极简零挑冠、全 ETF 免挑个股、零未来函数 T-1 海外对齐）：以红利低波（512890）、标普/纳指（513500/513100，QDII 硬上限 ≤28.5% 严守 30% 限购红线）、黄金（518880，硬封顶 ≤25%）为四核心，月度执行 Moreira–Muir 42 日方差倒数缩放 + 60 日波动上限 + 200 日大熊市刹车，闲置防御权重由 1 年趋势过滤在 30Y/10Y/5Y 国债与短融现金间动态路由，再叠加 Ledoit–Wolf 组合波动率封顶（13%）。2008/2015/2018/2022 四次危机全面控回撤；未来 5–10 年个人实盘最可能预期：年化 6.5%–8.5%（范围 4.5%–10.5%）、最大回撤 −11% 至 −16%。",
    "lvbap30_adaptive": "20.8 年时代自适应全天候 2.0 旗舰（在 P-VM30 波动率底座上叠加美中双金丝雀预警、Man AHL 多尺度饱和趋势与黄金/商品防御池，严守黄金 ≤25%、QDII ≤28.5%、无杠杆与 4% 交易死区缓冲）：20.8 年将最大回撤由静态全天候 −43.4% 压缩 66% 至 −14.7%，卡玛比升至 0.815，7 因子跨越回归验证为「低成本非对称尾部危机保险」（下行 β 0.512 vs 上行 β 0.780）。未来 5–10 年个人实盘最可能预期：年化 6.5%–9.0%（范围 4.5%–11.0%）、最大回撤 −10% 至 −15%。",
    "p_vm30_allsec30": "20.6 年双盲审「ETF×个股双轨融合主力」：外壳完全沿用 P-VM30 极简波动率管理全天候（美股 QDII ≤28.5% + 黄金 ≤25% + 30Y/10Y/5Y 国债与短融动态防御 + 13% 组合波动封顶），将 A 股核心腿由红利低波 ETF 升级为经 5,564 股 20.6 年实证与持衡+明镜双盲审通过的「全行业四维多因子 30 股（AllSec-Int30，剔除后30%小市值壳股、申万行业内中性化、季频财报对齐低换手）」。20.6 年全周期年化 +11.85%、夏普 1.05；100 万整百股实盘模拟 +10.37%（+0.27pp 超 ETF），300 万整百股 +10.67%（+0.57pp 超 ETF）。支持在配置页一键切精选 8/10/15/30 股或退回极简 ETF；未来 5–10 年实盘最可能预期：年化 7.0%–9.5%（范围 5.0%–11.5%）、最大回撤 −11% 至 −16%。",
    "p_vm30_dual_ai_v2": "16 年全样本外 RTX 3090 深度学习 × 跨资产波管外壳（持衡 + 明镜双长老独立复算放行上线前向模拟盘）：外壳沿用 P-VM30 极简波动率管理全天候（QDII ≤28.5% / 黄金 ≤25% / 国债短融动态防御 / 13% 波动封顶），A 股核心腿由 50% 六架构 AI 集成（ResGate+1D-CNN+GRU+MASTER+TabM+LightGBM，剔除后 40% 微盘、行业+市值联合 OLS 正交、零缺失标签偏差）+ 50% 全行业四维基本面等权融合（Top-30、单行业 ≤4、中位市值 329–344 亿、零 30 亿以下微盘）。三相位 11.4 年纯 PIT 年化 +11.88% / 回撤 −10.0% / 夏普 1.13（三相位全胜纯 ETF；装壳相对 Ridge+四支柱配对差 +1.45pp, t=2.83）；100 万三相位整手 +11.31% / −9.5%，300 万 +11.98% / −9.8%。双长老诚实预期：未来相对纯 ETF 约 +0.5～+1.0pp/年（组合最可能年化 6.5%–9.0%、回撤 −10%～−15%），已建 100 万前向模拟盘逐日对照验证，建议先观察前向对照后再逐步转真金白银。",
    "p_vm30_dual_ai_v4_km": "19 年真闭卷 RTX 3090 四代异构双核 + 单参数牛市上行 Beta（持衡+明镜双长老复核放行升级平行前向）：52 特征 Kronos-small K 线嵌入 + 6 行业龙头图特征 + 完整 MASTER 跨股注意力 + 3 种子确定性 TabICLv2 + 四支柱 50/50 融合，仅在沪深 300 处于明确牛市态时叠加 +5% 上行 Beta（防守态自动归零，全池 0 只 <30 亿微盘，中位市值 483 亿蓝筹）；统一 T-1 时钟 19 年 +10.52% / 夏普 0.94、11.4 年纯 PIT +12.32% / 回撤 −10.5% / 夏普 1.14（100 万三相位整百股 +11.13%、300 万 +11.58%，双长老诚实配对增量 +0.24~+0.38pp, t=1.8~2.0）；叠加每日 18:30 gemini-4-hydrogen 脱敏公告排雷闸，与现役二代双核平行赛马、不动二代主锚。",
    "ballast_alpha_max": "【进取复利旗舰 · 0% 死债不装波管壳 · 双盲审整改定稿（单行业≤4 / 浮点1e-9精确并列）】面向能承受权益波动、追求中长期跑赢优秀主动基金与高复利增长的进攻资金：彻底卸下 27% 1.5% 长期死债与 13% 低波刹车壳，采用「56.5% A 股景气估值共振 20 股（50% AI6+Strict_38F_6Kronos + 25% 四支柱 + 25% 零调参并列均秩 ValBoom_Eq3，单行业硬上限 4 只 / 20% 封顶、有效行业数 N_eff=6.25、中位市值 477 亿大盘蓝筹零微盘）+ 20.0% 纳指 ETF（513100）+ 8.5% 标普 500（513500，严守 QDII ≤28.5% 红线）+ 15.0% 黄金 ETF（518880）+ 0% 债券」。双盲审独立复算 100% 逐位确认（95 组配置复验）：19 年全周期（2008–2026）+13.46% / 夏普 0.76；近 10 年 +18.70%（−16.3%, 夏普 1.26；100 万真实整手 11.4Y +15.23% / 10Y +17.53%、300 万 11.4Y +15.74% / 10Y +18.10%）；近 5 年 +19.73%（100W 整手 +19.66%）/ 回撤 −11.8%；近 3 年 +23.23%（100W 整手 +22.98%）/ 回撤 −11.8%；行业 60D 真实预测 IC +0.058 (t=2.4)，剔除银行后超额反升、18/18 安慰剂全胜、反号差 +8.89pp/年。诚实风控与口径披露：① 不装波管壳在 2008 年级极端大熊市会真实承受 −55.6% 级回撤（需防 −10% 级回撤的压舱底仓请留给 P-VM30 防御主力，双轨分仓）；② 2011–2026 全样本及 Strict_38F_6Kronos 严格满足 end60 < t，2008–2009 早期回填按 t 日收盘评估、t+1 日开盘成交；未来 5–10 年实盘最可能预期：年化 11.0%–16.0%（范围 6.0%–20.0%）、最大回撤 −18% 至 −35%。",
    "dual_track_5050_vb4": "【双长老一致放行 · 双轨 50/50 增强（20/20 蓝筹全合单 · 0% 择时气囊）】将 50% 收益增强防御轨（P-VM30 × ValBoom_Eq3 cap=4）与 50% 进取复利轨（Alpha-Max，0% 死债）直接跨轨净额轧差合单为一套可执行清单：全账户只买 1 篮子完全重合的 20 只中大盘蓝筹（中位市值 477 亿零微盘）+ 轧差后的 5 只 ETF，彻底消除 100 万账户分管两套股票名单的碎股余款拖累！真实预热同口径 19 年 +13.10% / −38.5% / 夏普 0.92（相对双轨默认 +0.83pp/年, t=2.66, p=0.028**）；近 10 年 +16.79% / −13.0% / 夏普 1.31；近 5 年 +18.05% / −9.9%；近 3 年 +21.09%；100 万合并账户真实整百股 10 年 +15.14%（2× 摩擦压测 +14.79%）、300 万 10 年 +15.77%（2× +15.38%）。风险提示：单边换手高于默认双轨（防御腿 240% vs 150%）、前三大行业更集中（48.5% vs 34.3%），可直接用于「持仓回测对比」与「一键差额调仓」。",
    "dual_track_7030_vb4": "【双长老一致放行 · 双轨 70/30 稳健增强（20/20 蓝筹全合单 · 0% 择时气囊）】70% 防御轨（P-VM30 × ValBoom4）+ 30% 进取轨（Alpha-Max）跨轨净额轧差合单，把 2008 级历史极限回撤由 50/50 的 −38.5% 进一步压降至 −30.4%，同时近 10 年仍保持 +16.04% / 最大回撤 −11.7% / 夏普 1.33，近 5 年 +17.41% / −9.3%、近 3 年 +20.32%、19 年 +12.88% / 夏普 0.99；两轨同样 100% 共享同一套 20 只大蓝筹，适合既要稳压回撤又想显著跑赢常规稳健方案的个人实盘资金。",
    "dual_track_5050_v2": "原双轨基准。Dual_v2 与 Alpha-Max 各占一半，两侧都能持有股票。原 19 年归档最大回撤约 38.6%，未来仍可能更深。",
    "hk_connect_v2_lowbeta": "【零 QDII 研究可选腿 · 港股通 2.0 双桶低 Beta】针对已开通港股通（50 万验资、0 占用 30% QDII 红线、0 场内溢价）的跨市场分散需求：纯 PIT 规则双桶（9 只 0% 税注销式回购优质成长 + 6 只高 FCF 红利，单行业 ≤4）叠加 15% 低 Beta 护栏，按长老整改严格次日（+1 日）延迟执行与逐除净日实扣 H 股 20% / 红筹 28% 红利税 + 港元汇率 + 0.50% 双边摩擦，11.4 年税后人民币年化 +9.69% / 最大回撤 −13.6% / 夏普 0.63（2021–24 恒指腰斩熊市逆势 +5.59%/年；不含低 Beta 的激进 9G6V 档为 +11.15% / −21.8%）。重要披露：① 709 只历史池基于 2026 现存港股通名单（存在约 1.5–3.0pp 幸存偏差折价）；② 港股通 15 股等权每手实盘门槛约 35 万元；定位为独立可选的港币现金流研究配置腿，不强行稀释纯 A 主力。",
    "lvbap30_allsec30": "20.6 年低回撤自适应「ETF×个股融合旗舰」：将时代自适应 2.0（LVBAP-30，含双金丝雀预警 + Man AHL 饱和趋势 + 黄金/商品防御池）的 A 股核心腿升级为「全行业四维多因子 30 股（AllSec-Int30）」，兼顾个股四维基本面超额与 LVBAP-30 的非对称尾部危机保护。20.6 年最大回撤压控在 −14%～−15% 区间，支持按资金量一键浓缩为 8/10/15/30 股；未来 5–10 年实盘最可能预期：年化 7.0%–9.5%（范围 5.0%–11.5%）、最大回撤 −10% 至 −15%。",
    "lowrate_cb_reserve": "低利率破局增强版（80% P-VM30 主力底仓 + 20% 纯 PIT 可转债温度计休眠舱）：为应对国内 10Y 国债步入 1.5%–1.8% 低利率常态而设，严格采用零静态评级前视偏差的纯因果全市场转债双低扩张分位门控（≤75% 分位满额 20% 启动、75–85% 半额、>85% 自动休眠归零转回原生国债）。当市场像当前处于历史 >90% 极度拥挤区时，自动 0% 转债零高位接盘，静候熊市双击窗口；未来 5–10 年实盘最可能预期：年化 6.5%–8.5%（范围 4.5%–10.5%）、最大回撤 −9% 至 −14%。",
    "online_adaptive_allweather": "时代自适应旗舰（不写死单一风格、零事后挑冠、已剔除美股 QDII 溢价扩张虚增）：45% A 股「五引擎在线竞争核」（将全部 5 条冻结基本面规则平等入池，每月严格按 <=T-1 滚动 2 年风险调整表现与 60 日逆波风险预算动态竞争配权，单引擎上限 44%，并辅以 200D 温和趋势缩放和平滑阻尼，2017–2020 自动重仓质量成长、2022–2026 自动切向红利低波，未来风格切换可自动跟随）+ 18% 去溢价美股（11.7% 纳指 + 6.3% 标普，场内高溢价自动提醒切场外联接）+ 17% 黄金（518880）+ 20% 十年/五年国债，±5% 偏离带低换手。未来 5–10 年个人实盘最可能预期：年化 6.0%–8.0%（范围 4.5%–10.0%）、最大回撤 −10% 至 −14%。",
    "dividend_global_fortress": "前向对照方案（已剔除 2022-12 起美股 ETF 溢价扩张水分；须知红利双核包含历史红利周期暴露，非严格冻结样本外）：50% 红利现金流精锐双核（低换手现金红利 25% + 持续红利低波 25%，约 20 只跨行业高息股）+ 20% 黄金（518880）+ 20% 去溢价美股（纳指 13% + 标普 7%）+ 10% 十年国债（511260），±5% 偏离带。未来 5–10 年个人实盘最可能预期：年化 6.0%–8.0%（范围 4.5%–9.5%）、最大回撤 −11% 至 −15%。",
    "convex_four_engine": "盲审整改版对照：已按持衡与明镜长老要求将转债回测严格对齐实盘可买 511380（消除与 B1 单券 6.1%/年 的执行错配）并剔除美股溢价水分；同时实盘增加 B1 双低温度门控——当转债全市场双低历史分位 ≥ 80%（当前 94.9% 极度拥挤）时自动将转债仓降为 0% 转入十年国债，避免在高位接盘。未来 5–10 年实盘最可能预期：年化 5.5%–7.5%（范围 4.0%–9.0%）、最大回撤 −11% 至 −15%。",
    "rate_cycle_allweather": "实验对照（盲审实证简单 10Y 利率单阈值切换弱于固定混合，已由「全天候在线策略竞争」替代）：按中债 10Y 国债收益率相对 2 年均线在红利双核与毛利质量之间切换，叠加 20% 去溢价美股 + 20% 黄金 200D 护盾 + 12% 十年国债，仅保留作前向实验对照。",
    "ai_committee_neon": "由本机官方 Antigravity 外部执行器（Gemini 4 Neon）驱动的四席 AI 投委会动态方案：已按两位长老盲审整改完毕——完整接入 A1 全量 2177 只排雷名单、A2 PIT ERP、B1 转债温度、B2 申万行业与产业链雷达、B3 期指基差五大实时事实源；护栏升级为「精确有界单纯形投影 + 显式 0.0 保留 + 单股 ≤ 8% 精确闭合」（20,000 次随机压力测试 0 违例）；严格遵守盘后生成次日开盘生效时间戳纪律，仅作 100 万前向实盘跟踪验证，绝不伪造历史 LLM 回测。",
    "core_band_rebal": "以 45% 五项基本面组合 + 20% 黄金（518880）+ 15% 美股（纳指 513100 7.5% + 标普 513500 7.5%）+ 20% 五年国债（511010）作为固定锚定权重；仅在任一资产权重偏离目标超过 ±5 个百分点时触发调仓，免去频繁噪声换手。扣除过去十一年黄金/美股超级顺风贝塔后，未来 5–10 年个人实盘最可能预期：年化 5.5%–6.0%（范围 4%–7.5%）、最大回撤 −14% 至 −15%。",
    "erp_gravity_balanced": "在 45/20/15/20 核卫主锚基础上叠加全市场严格 PIT 滚动 5 年 ERP 估值重力（A2-2）：五项基本面股票核在 35%–55% 连续逆周期映射，黄金固定 20%、美股固定 15%（纳指/标普各 7.5%），五年国债 10%–30% 镜像吸收股债跷跷板，叠加 ±5% 偏离带再平衡。作为可选增强方案不替代置顶主锚，未来 5–10 年个人实盘最可能预期：年化 6.0%–6.5%（范围 4.5%–8.0%）、最大回撤 −13% 至 −15%。",
    "hmm_regime_adaptive": "基于近 2 年 A 股 60 日趋势与 40 日波动、黄金趋势及股债相关性 4 维宏观观测，在线拟合无状态转移矩阵的三态对角协方差高斯混合模型（GMM），平滑混合顺风/均衡/防守权重。相对固定权重增量统计显著性弱且对月内调仓相位敏感，未来 5–10 年实盘最可能年化约 5.5%（4%–7.5%）、最大回撤约 −15%，仅作辅助参考。",
    "hrp_graph_12y": "对本地 9 类跨资产最近 120 日协方差与相关矩阵执行 Ward 层次聚类与递归二分逆方差配权（国债与城投债合计上限 45%）。实证查明多数月份触发 45% 债券上限约束，未来 5–10 年实盘最可能年化约 4.0%（3%–5.5%）、最大回撤约 −12%。",
    "dual_core_nn_balanced": "股票核心由静态五项基本面组合（22.5%）与三小神经网络集成（22.5%）各占一半，再搭配 20% 黄金、15% 美股与 20% 国债。风险提示：小神经网络存在 2020 单年集中与 2021 后微盘暴露风险、单策略容量约 500 万元，未来 5–10 年实盘最可能年化约 5.5%（3.5%–8%）、最大回撤约 −20%，建议先用虚拟影子盘观察 12 个月，暂不推荐实盘。",
    "core_balanced": "以 A 股五项基本面组合（45%）搭配黄金（20%）、美股（纳指 10% + 标普 5%）与国债（十年 10% + 五年 10%）形成四维保护，每 20 交易日固定再平衡。实盘执行建议优先采用置顶的“核卫固定权重 + 5% 偏离带再平衡”以减少月度噪声换手。",
    "quadrant_permanent": "完全使用场内高流动性 ETF（25% 红利 + 25% 黄金 + 25% 美股 + 25% 国债），无需个股研究，覆盖繁荣、滞胀、通缩与汇率四象限，按固定配比再平衡吸收资产间波动红利。",
    "global_rp_trend": "覆盖 A 股、港股、美欧日权益、黄金、豆粕有色能化商品、国债信用债与可转债六大簇，先按大类逆波风险平价（债上限 35%），跌破 120 日均线权益温和减仓至 55% 转配债金。",
    "core_defensive_rp": "将 A 股五项基本面组合与黄金、国债、纳指、德国 DAX 按 60 日波动率倒数动态平衡风险预算，单类上限 40%，适合低回撤稳健资金。",
    "core_aggressive": "提高 A 股五项基本面组合权重至 55%，同时保留 45% 黄金、美股与国债作为跨周期安全垫，适合能承受较大净值波动的长期资金。",
}


DEFAULT_SCHEME = "fund_bg_pub12_iv20"

SCHEMES = {
    "p_vm30_allweather": {
        "name": "极简波动率管理全天候（P-VM30 · 20.8年双审主力 · 全ETF）",
        "short": "极简波管全天候(P-VM30)",
        "category": "20.8年双审主力",
        "period_label": "20.8 年全周期（2006–2026）",
        "style": "20.8年双审主力 · 波动率管理+200D刹车",
        "desc": _SCHEME_BASE_DESCS["p_vm30_allweather"],
        "forward_expect": "年化 6.5%–8.5%（4.5%–10.5%） / 回撤 −11%～−16%",
        "raw_note": "待读取 20.8 年干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "lvbap30_adaptive": {
        "name": "时代自适应全天候 2.0（LVBAP-30 · 20.8年低回撤旗舰 · 全ETF）",
        "short": "时代自适应2.0(LVBAP-30)",
        "category": "20.8年双审旗舰",
        "period_label": "20.8 年全周期（2006–2026）",
        "style": "20.8年低回撤旗舰 · 尾部保险+金丝雀",
        "desc": _SCHEME_BASE_DESCS["lvbap30_adaptive"],
        "forward_expect": "年化 6.5%–9.0%（4.5%–11.0%） / 回撤 −10%～−15%",
        "raw_note": "待读取 20.8 年干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "p_vm30_allsec30": {
        "name": "波管全天候 × 全行业四维选股（P-VM30 × AllSec-Int30 · 20.6年双审）",
        "short": "波管×全行业四维30股",
        "category": "20.6年选股融合",
        "period_label": "20.6 年全周期（2006–2026）",
        "style": "20.6年双审 · 去微盘四维个股核",
        "desc": _SCHEME_BASE_DESCS["p_vm30_allsec30"],
        "forward_expect": "年化 7.0%–9.5%（5.0%–11.5%） / 回撤 −11%～−16%",
        "raw_note": "20.6年全周期 +11.85% / 夏普(rf=2%) 1.05 / 300万整手 +10.67%（+0.57pp超ETF）",
        "metrics_11y": {
            "cagr": 0.1185, "sharpe": 1.05, "calmar": 0.71, "max_dd": -0.167,
            "win_years": "17/21", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "p_vm30_dual_ai_v2": {
        "name": "波管全天候 × 二代AI静活双核（P-VM30 × Dual-AI v2 · 19年真闭卷OOS含08危机）",
        "short": "波管×AI静活双核v2",
        "category": "19年AI双审前向",
        "period_label": "19 年全样本外（2008–2026，含 08 危机）",
        "style": "双审放行前向 · 六模AI+四支柱中大盘",
        "desc": _SCHEME_BASE_DESCS["p_vm30_dual_ai_v2"],
        "forward_expect": "年化 6.5%–9.0%（相对ETF +0.5～+1.0pp） / 回撤 −10%～−15%",
        "raw_note": "19年含08危机 +10.49% / 08年仅跌−8.9%；11.4年纯PIT +11.88% / 夏普 1.13 / 回撤 −10.0%",
        "metrics_11y": {
            "cagr": 0.1188, "sharpe": 1.13, "calmar": 1.19, "max_dd": -0.100,
            "win_years": "11/16胜ETF", "roll_3y": None, "is_cagr": None, "oos_cagr": 0.1096, "oos_dd": -0.133,
        },
    },
    "p_vm30_dual_ai_v4_km": {
        "name": "波管全天候 × 四代Kronos双核+牛市Beta（P-VM30 × Dual-AI v4-KM+Bull05 · 19年OOS）",
        "short": "波管×Kronos双核v4+Beta",
        "category": "19年AI平行前向",
        "period_label": "19 年全样本外（2008–2026 · 双审升级版）",
        "style": "双审放行升级 · 52F+3种子TabICLv2+单参数牛市Beta",
        "desc": _SCHEME_BASE_DESCS["p_vm30_dual_ai_v4_km"],
        "forward_expect": "年化 7.0%–9.5%（较原v4 +0.24~+0.38pp · 483亿蓝筹） / 回撤 −10%～−15%",
        "raw_note": "统一T-1时钟：19年 +10.52% / 夏普 0.94；11.4年纯PIT +12.32% / 回撤 −10.5% / 夏普 1.14（100万整手 +11.13% / 300万 +11.58%）",
        "metrics_11y": {
            "cagr": 0.1232, "sharpe": 1.141, "calmar": 1.17, "max_dd": -0.105,
            "win_years": "双审单参数升级", "roll_3y": None, "is_cagr": None, "oos_cagr": 0.1052, "oos_dd": -0.147,
        },
    },
    "ballast_alpha_max": {
        "name": "进取复利旗舰 · Alpha-Max（0% 死债不装壳 · ValBoom等权20股·单行业≤4）",
        "short": "进取复利旗舰(Alpha-Max)",
        "category": "进攻复利旗舰",
        "period_label": "19 年全周期（2008–2026 · 双审定稿 cap=4）",
        "style": "双审放行进攻旗舰 · 0%死债 · 单行业≤4(N_eff=6.25)+纳指+黄金",
        "desc": _SCHEME_BASE_DESCS["ballast_alpha_max"],
        "forward_expect": "年化 11.0%–16.0%（范围 6%–20% · 477亿蓝筹单行业≤4） / 常规回撤 −16%～−35%（08极端 −55.6%）",
        "raw_note": "双审定稿(cap=4)：10Y +18.70% (-16.3%, Sh 1.26) | 5Y +19.73% | 3Y +23.23% | 19Y +13.46%；100W整手11.4Y +15.23%(10Y +17.53%) / 300W +15.74%(10Y +18.10%)",
        "metrics_11y": {
            "cagr": 0.1870, "sharpe": 1.26, "calmar": 1.15, "max_dd": -0.163,
            "win_years": "双审放行·18/18胜安慰剂", "roll_3y": None, "is_cagr": None, "oos_cagr": 0.1346, "oos_dd": -0.556,
        },
    },
    "dual_track_5050_vb4": {
        "name": "双轨 50/50 增强 · ValBoom4防 + Alpha-Max进（20/20蓝筹全合单 · 0%择时）",
        "short": "双轨50/50增强(20股合单)",
        "category": "双轨确定性",
        "period_label": "19 年真预热（2008–2026 · 双长老放行）",
        "style": "50%增强防御+50%进取 · 20/20全合单免碎股 · 0%择时气囊",
        "desc": _SCHEME_BASE_DESCS["dual_track_5050_vb4"],
        "forward_expect": "年化 10.0%–14.5%（100W合单10Y +15.14% / 300W +15.77%） / 常规回撤 −12%～−20%（08极端 −38.5%）",
        "raw_note": "10Y +16.79% (-13.0%, Sh 1.31) | 5Y +18.05% (-9.9%) | 3Y +21.09% | 19Y +13.10% (-38.5%, Sh 0.92)；100W合单整手10Y +15.14% (2× +14.79%)",
        "metrics_11y": {
            "cagr": 0.1679, "sharpe": 1.31, "calmar": 1.29, "max_dd": -0.130,
            "win_years": "双长老放行·t=2.66**", "roll_3y": None, "is_cagr": None, "oos_cagr": 0.1310, "oos_dd": -0.385,
        },
    },
    "dual_track_7030_vb4": {
        "name": "双轨 70/30 稳健增强 · 70% ValBoom4防 + 30% Alpha-Max（20股全合单）",
        "short": "双轨70/30稳健(20股合单)",
        "category": "双轨确定性",
        "period_label": "19 年真预热（2008–2026 · 双长老放行）",
        "style": "70%增强防御+30%进取 · 20/20全合单 · 极限回撤压至−30%",
        "desc": _SCHEME_BASE_DESCS["dual_track_7030_vb4"],
        "forward_expect": "年化 9.5%–13.5%（20股全合单免碎股） / 常规回撤 −10%～−16%（08极端 −30.4%）",
        "raw_note": "10Y +16.04% (-11.7%, Sh 1.33) | 5Y +17.41% (-9.3%) | 3Y +20.32% | 19Y +12.88% (-30.4%, Sh 0.99)",
        "metrics_11y": {
            "cagr": 0.1604, "sharpe": 1.33, "calmar": 1.37, "max_dd": -0.117,
            "win_years": "稳健高夏普1.33", "roll_3y": None, "is_cagr": None, "oos_cagr": 0.1288, "oos_dd": -0.304,
        },
    },
    "dual_track_5050_v2": {
        "name": "双轨 50/50 · Dual_v2 防御与 Alpha-Max 进攻各半",
        "short": "双轨 50/50（原基准）",
        "category": "双轨配置",
        "period_label": "10 年归档",
        "style": "50%低换手Dual_v2防+50%进取 · 自动跨轨轧差零对敲",
        "desc": _SCHEME_BASE_DESCS["dual_track_5050_v2"],
        "forward_expect": "2026 年 12 月 11 日原估计为年化 9%～13%、常规回撤 12%～18%。区间未经前向验证，实际亏损可能超出。",
        "raw_note": "10Y +15.42% (-12.9%, Sh 1.23) | 5Y +16.15% (-9.4%) | 3Y +18.54% | 19Y +12.12% (-38.6%, Sh 0.86)",
        "metrics_11y": {
            "cagr": 0.1542, "sharpe": 1.23, "calmar": 1.20, "max_dd": -0.129,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "hk_connect_v2_lowbeta": {
        "paper_unavailable": "港股通需按两地交易日、港股每手股数及港币汇率撮合。当前仅提供配置估算，未计入模拟收益。",
        "name": "港股通 2.0 双桶低Beta·零QDII（9免税回购+6高FCF红利 · 研究可选腿）",
        "short": "港股通2.0低Beta(零QDII)",
        "category": "零QDII港股研究腿",
        "period_label": "11.4 年延迟+1日税后净值（2015–2026）",
        "style": "零QDII港股分散 · 0%税回购+20%/28%税后+低Beta",
        "desc": _SCHEME_BASE_DESCS["hk_connect_v2_lowbeta"],
        "forward_expect": "扣幸存折价后预期 6.0%–8.5%（零QDII额度 · 15股门槛约35万） / 回撤 −14%～−22%",
        "raw_note": "长老延迟+1日税后实测：11.4年 +9.69% / 回撤 −13.6% / 夏普 0.63（21–24熊市 +5.59%/年；不含低Beta 9G6V档 +11.15% / −21.8%）",
        "metrics_11y": {
            "cagr": 0.0969, "sharpe": 0.629, "calmar": 0.71, "max_dd": -0.136,
            "win_years": "21–24熊市+5.6%", "roll_3y": None, "is_cagr": None, "oos_cagr": 0.0559, "oos_dd": -0.136,
        },
    },
    "lvbap30_allsec30": {
        "name": "时代自适应 2.0 × 全行业四维选股（LVBAP-30 × AllSec-Int30 · 低回撤）",
        "short": "自适应2.0×四维30股",
        "category": "20.6年选股融合",
        "period_label": "20.6 年全周期（2006–2026）",
        "style": "20.6年低回撤 · 金丝雀+四维个股",
        "desc": _SCHEME_BASE_DESCS["lvbap30_allsec30"],
        "forward_expect": "年化 7.0%–9.5%（5.0%–11.5%） / 回撤 −10%～−15%",
        "raw_note": "20.6年全周期双盲审 · 个股四维超额叠加非对称尾部保护",
        "metrics_11y": {
            "cagr": 0.1190, "sharpe": 1.04, "calmar": 0.80, "max_dd": -0.149,
            "win_years": "17/21", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "lowrate_cb_reserve": {
        "name": "低利率全天候 + 纯PIT转债温度计（80% P-VM30 + 20% 休眠正凸性）",
        "short": "低利率转债温度计",
        "category": "低利率破局增强",
        "period_label": "20.8 年全周期（2006–2026）",
        "style": "低利率破局 · 过热自动休眠归国债",
        "desc": _SCHEME_BASE_DESCS["lowrate_cb_reserve"],
        "forward_expect": "年化 6.5%–8.5%（4.5%–10.5%） / 回撤 −9%～−14%",
        "raw_note": "待读取 20.8 年干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "online_adaptive_allweather": {
        "name": "全天候在线策略竞争（五引擎自适应 · 零写死 · 去溢价）",
        "short": "在线策略竞争全天候",
        "category": "时代自适应旗舰",
        "period_label": "11 年干净重算（去美股溢价）",
        "style": "时代自适应 · 五引擎在线竞争",
        "desc": _SCHEME_BASE_DESCS["online_adaptive_allweather"],
        "forward_expect": "年化 6.0%–8.0%（4.5%–10.0%） / 回撤 −10%～−14%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "dividend_global_fortress": {
        "name": "红利现金流堡垒 × 全球双锚（±5% 偏离带 · 去溢价对照）",
        "short": "红利现金流堡垒",
        "category": "前向对照",
        "period_label": "11 年干净重算（去美股溢价）",
        "style": "红利风格对照 · 50%红利现金流",
        "desc": _SCHEME_BASE_DESCS["dividend_global_fortress"],
        "forward_expect": "年化 6.0%–8.0%（4.5%–9.5%） / 回撤 −11%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "ai_committee_neon": {
        "name": "AI 投委会动态决策盘（Antigravity Neon · 前向实盘验证）",
        "short": "AI 投委会(Neon前向)",
        "category": "AI 前向实盘",
        "period_label": "前向实盘验证（无伪回测）",
        "style": "AI 四席投委会 · 有界单纯形护栏",
        "desc": _SCHEME_BASE_DESCS["ai_committee_neon"],
        "forward_expect": "前向模拟盘逐日验证（盘前生效）",
        "raw_note": "严格前向验证，不编造历史 LLM 回测",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "前向", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "convex_four_engine": {
        "name": "四维红利转债对照（已对齐实盘 511380 · B1 温度门控）",
        "short": "四维红利转债对照",
        "category": "实验对照",
        "period_label": "11 年干净重算（511380+去溢价）",
        "style": "转债温度门控 · 对齐511380",
        "desc": _SCHEME_BASE_DESCS["convex_four_engine"],
        "forward_expect": "年化 5.5%–7.5%（4.0%–9.0%） / 回撤 −11%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "rate_cycle_allweather": {
        "name": "宏观利率周期质量红利（实验对照 · 已由在线竞争替代）",
        "short": "利率周期对照",
        "category": "实验对照",
        "period_label": "11 年干净重算（去美股溢价）",
        "style": "实验对照 · 单利率阈值",
        "desc": _SCHEME_BASE_DESCS["rate_cycle_allweather"],
        "forward_expect": "年化 5.5%–7.0%（4.0%–9.0%） / 回撤 −12%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "core_band_rebal": {
        "name": "核卫固定权重 + 5% 偏离带再平衡（实盘主锚推荐）",
        "short": "核卫固定权重 + 5% 偏离带",
        "category": "实盘主锚",
        "period_label": "11 年干净重算",
        "style": "实盘主锚推荐 · ±5%偏离带",
        "desc": _SCHEME_BASE_DESCS["core_band_rebal"],
        "forward_expect": "年化 5.5%–6.0%（4%–7.5%） / 回撤 −14%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "erp_gravity_balanced": {
        "name": "ERP 估值重力 × 核卫平衡增强（35%–55% 股债跷跷板 · 可选增强）",
        "short": "ERP 估值重力增强（A2-2）",
        "category": "可选增强",
        "period_label": "11 年干净重算",
        "style": "可选增强 · 35–55%股债跷跷板",
        "desc": _SCHEME_BASE_DESCS["erp_gravity_balanced"],
        "forward_expect": "年化 6.0%–6.5%（4.5%–8.0%） / 回撤 −13%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "hmm_regime_adaptive": {
        "name": "三态高斯混合宏观择态（GMM，辅助参考）",
        "short": "三态高斯混合择态（GMM）",
        "category": "活态辅助",
        "period_label": "11 年干净重算",
        "style": "辅助参考 · 宏观三态择态",
        "desc": _SCHEME_BASE_DESCS["hmm_regime_adaptive"],
        "forward_expect": "年化约 5.5%（4%–7.5%） / 回撤约 −15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "hrp_graph_12y": {
        "name": "45% 债券封顶层次风险平价（防守型）",
        "short": "45% 债券封顶层次风险平价",
        "category": "活态辅助",
        "period_label": "11 年干净重算",
        "style": "防守型 · 45%债上限",
        "desc": _SCHEME_BASE_DESCS["hrp_graph_12y"],
        "forward_expect": "年化约 4.0%（3%–5.5%） / 回撤约 −12%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "dual_core_nn_balanced": {
        "name": "静活双核核卫平衡（影子盘观察，暂不推荐实盘）",
        "short": "静活双核核卫（影子盘观察）",
        "category": "影子盘观察",
        "period_label": "9 年干净重算",
        "style": "影子盘观察 · 暂不推荐实盘",
        "desc": _SCHEME_BASE_DESCS["dual_core_nn_balanced"],
        "forward_expect": "年化约 5.5%（3.5%–8%） / 回撤约 −20%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "core_balanced": {
        "name": "核卫平衡配置（45% 五项基本面组合 + 20% 黄金 + 15% 美股 + 20% 国债 · 月度再平衡）",
        "short": "核卫平衡（月度再平衡）",
        "category": "静态经典",
        "period_label": "11 年干净重算",
        "style": "静态对照 · 月度固定再平衡",
        "desc": _SCHEME_BASE_DESCS["core_balanced"],
        "forward_expect": "年化 5.5%–6.0%（4%–7.5%） / 回撤 −14%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "quadrant_permanent": {
        "name": "纯 ETF 四象限永久组合（25% 红利 + 25% 黄金 + 25% 美股 + 25% 国债）",
        "short": "四象限永久组合",
        "category": "静态经典",
        "period_label": "11 年干净重算",
        "style": "极简零参数 · 免挑个股",
        "desc": _SCHEME_BASE_DESCS["quadrant_permanent"],
        "forward_expect": "年化约 4.5%–5.0% / 回撤 −14%～−16%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "global_rp_trend": {
        "name": "全球 16 资产风险平价 + 温和趋势防崩",
        "short": "全球16资产风险平价",
        "category": "静态经典",
        "period_label": "11 年干净重算",
        "style": "多资产分散 · 趋势防崩",
        "desc": _SCHEME_BASE_DESCS["global_rp_trend"],
        "forward_expect": "年化约 3.5%–4.5% / 回撤 −12%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "core_defensive_rp": {
        "name": "核卫稳健风险平价（五项基本面组合 + 黄金 + 国债 + 美欧逆波配权）",
        "short": "核卫稳健风险平价",
        "category": "静态经典",
        "period_label": "11 年干净重算",
        "style": "稳健防守 · 逆波配权",
        "desc": _SCHEME_BASE_DESCS["core_defensive_rp"],
        "forward_expect": "年化约 3.8%–4.5% / 回撤 −12%～−15%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
    "core_aggressive": {
        "name": "核卫进取配置（55% 五项基本面组合 + 20% 黄金 + 15% 美股 + 10% 国债）",
        "short": "核卫进取",
        "category": "静态经典",
        "period_label": "11 年干净重算",
        "style": "高弹性 · 55%选股核心",
        "desc": _SCHEME_BASE_DESCS["core_aggressive"],
        "forward_expect": "年化约 6.0%–6.5% / 回撤 −17%～−20%",
        "raw_note": "待读取干净回测文件",
        "metrics_11y": {
            "cagr": None, "sharpe": None, "calmar": None, "max_dd": None,
            "win_years": "—", "roll_3y": None, "is_cagr": None, "oos_cagr": None, "oos_dd": None,
        },
    },
}


_SYNCED_META: dict[str, str] = {"computed_at": "", "data_cutoff": ""}


def _sync_schemes_from_clean_metrics() -> dict[str, str]:
    """从 clean_11y_metrics.json 动态同步全部跨资产方案干净重算指标。"""
    from invest.modules.backtest import multi_year

    if not multi_year.CLEAN_METRICS_PATH.exists():
        return dict(_SYNCED_META)
    data = multi_year.load_clean_11y_metrics(rebuild_if_missing=False)
    schemes_map = data.get("schemes", {})
    computed_at = data.get("computed_at", "")
    data_cutoff = data.get("data_cutoff", "")
    _SYNCED_META["computed_at"] = computed_at
    _SYNCED_META["data_cutoff"] = data_cutoff

    def _fmt_dd(val: float | None) -> str:
        if val is None:
            return "—"
        return f"−{abs(val) * 100:.2f}%"

    for sid, sc in SCHEMES.items():
        clean = schemes_map.get(sid)
        if not clean:
            continue
        sc["period_label"] = clean["period_label"]
        sc["computed_at"] = computed_at
        sc["data_cutoff"] = data_cutoff
        sc["metrics_11y"] = {
            "cagr": clean["cagr"],
            "sharpe": clean["sharpe"],
            "calmar": clean["calmar"],
            "max_dd": clean["max_dd"],
            "win_years": clean["win_years"],
            "roll_3y": clean["roll_3y"],
            "is_cagr": clean["is_cagr"],
            "oos_cagr": clean["oos_cagr"],
            "oos_dd": clean["oos_dd"],
        }
        cagr_s = f"{clean['cagr']:+.2%}" if clean["cagr"] is not None else "—"
        sh_s = f"{clean['sharpe']:.2f}" if clean["sharpe"] is not None else "—"
        dd_s = _fmt_dd(clean["max_dd"])
        oos_s = f"{clean['oos_cagr']:+.2%}" if clean["oos_cagr"] is not None else "—"
        sc["raw_note"] = f"{clean['period_label']} {cagr_s} / 夏普(rf=2%) {sh_s} / 回撤 {dd_s}（截至 {data_cutoff}）"
        prefix_map = {
            "core_band_rebal": "实盘主锚 · ±5%偏离带",
            "hmm_regime_adaptive": "辅助参考",
            "hrp_graph_12y": "防守型 · 45%债上限",
            "dual_core_nn_balanced": "影子盘观察 · 暂不推荐实盘",
            "core_balanced": "静态对照 · 月度固定再平衡",
            "quadrant_permanent": "极简零参数 · 免挑个股",
            "global_rp_trend": f"多资产分散 · {clean['win_years']}年正收益",
            "core_defensive_rp": "稳健防守 · 逆波配权",
            "core_aggressive": f"高弹性 · 年化{cagr_s}",
        }
        sc["style"] = f"{prefix_map.get(sid, sc['category'])} · 夏普 {sh_s}"
        sc["desc"] = (
            f"{_SCHEME_BASE_DESCS[sid]} "
            f"{clean['period_label']}（截至 {data_cutoff}）年化 {cagr_s}、夏普(rf=2%) {sh_s}、最大回撤 {dd_s}、样本外年化 {oos_s}。"
        )

    # 同步 A2-2 ERP 估值重力增强方案 11 年干净实证指标（来自 phase1_a2_erp_allocation.json）
    from invest.modules.research import erp_allocation

    erp_doc = erp_allocation._load_erp_model_json()
    if erp_doc and "erp_gravity_balanced" in SCHEMES:
        a2_strat = next(
            (s for s in (erp_doc.get("backtest_11y") or {}).get("strategies", []) if s.get("id") == "erp_a2_2_core_tilt"),
            None,
        )
        if a2_strat:
            erp_meta = erp_doc.get("meta") or {}
            erp_cutoff = str(erp_meta.get("data_cutoff") or data_cutoff)
            erp_gen = str(erp_meta.get("generated_at") or computed_at)
            mf = a2_strat["metrics_full"]
            mi = a2_strat["metrics_is"]
            mo = a2_strat["metrics_oos"]
            sc = SCHEMES["erp_gravity_balanced"]
            sc["period_label"] = "11 年干净重算"
            sc["computed_at"] = erp_gen
            sc["data_cutoff"] = erp_cutoff
            sc["metrics_11y"] = {
                "cagr": mf["cagr"],
                "sharpe": mf["sharpe"],
                "calmar": mf["calmar"],
                "max_dd": mf["max_dd"],
                "win_years": a2_strat["win_years"],
                "roll_3y": a2_strat["roll_3y_win"],
                "is_cagr": mi["cagr"],
                "oos_cagr": mo["cagr"],
                "oos_dd": mo["max_dd"],
            }
            cagr_s = f"{mf['cagr']:+.2%}"
            sh_s3 = f"{mf['sharpe']:.3f}"
            dd_s = _fmt_dd(mf["max_dd"])
            oos_s = f"{mo['cagr']:+.2%}"
            oos_dd_s = _fmt_dd(mo["max_dd"])
            sc["raw_note"] = f"11 年干净重算 {cagr_s} / 夏普(rf=2%) {sh_s3} / 回撤 {dd_s} / OOS回撤 {oos_dd_s}（截至 {erp_cutoff}）"
            sc["style"] = f"可选增强 · 35–55%股债跷跷板 · 夏普 {sh_s3}"
            sc["desc"] = (
                f"{_SCHEME_BASE_DESCS['erp_gravity_balanced']} "
                f"11 年干净重算（截至 {erp_cutoff}）年化 {cagr_s}、夏普(rf=2%) {sh_s3}、最大回撤 {dd_s}、"
                f"样本外年化 {oos_s}（OOS 最大回撤 {oos_dd_s}）。"
            )

    # 同步 20.8 年双审新方案（P-VM30 / LVBAP-30 / 低利率转债温度计）全周期指标
    from invest.modules.backtest import long_horizon

    lh_doc = long_horizon.load_long_horizon_20y(rebuild_if_missing=False)
    if lh_doc:
        lh_meta = lh_doc.get("meta") or {}
        lh_cutoff = str(lh_meta.get("end_date") or data_cutoff)
        lh_gen = str(lh_meta.get("generated_at_bj") or computed_at)
        lh_span = lh_meta.get("years_span") or 20.8
        lh_strats = lh_doc.get("strategies") or {}
        for sid in ("p_vm30_allweather", "lvbap30_adaptive", "lowrate_cb_reserve", "p_vm30_allsec30", "lvbap30_allsec30"):
            st = lh_strats.get(sid)
            if not st or sid not in SCHEMES:
                continue
            m20 = st.get("metrics_20y") or {}
            sc = SCHEMES[sid]
            sc["period_label"] = f"{lh_span} 年全周期（2006–{lh_cutoff[:4]}）"
            sc["computed_at"] = lh_gen
            sc["data_cutoff"] = lh_cutoff
            cagr_v = m20.get("cagr")
            dd_v = m20.get("max_dd")
            sh_v = m20.get("sharpe")
            cal_v = (cagr_v / abs(dd_v)) if (cagr_v is not None and dd_v and dd_v < 0) else None
            sc["metrics_11y"] = {
                "cagr": cagr_v,
                "sharpe": sh_v,
                "calmar": cal_v,
                "max_dd": dd_v,
                "win_years": m20.get("win_years") or "—",
                "roll_3y": None,
                "is_cagr": None,
                "oos_cagr": None,
                "oos_dd": None,
            }
            cagr_s = f"{cagr_v:+.2%}" if cagr_v is not None else "—"
            sh_s = f"{sh_v:.2f}" if sh_v is not None else "—"
            dd_s = _fmt_dd(dd_v)
            sc["raw_note"] = f"{lh_span}年零未来函数 {cagr_s} / 夏普(rf=2%) {sh_s} / 回撤 {dd_s}（截至 {lh_cutoff}）"
            sc["style"] = f"{sc['category']} · {lh_span}年夏普 {sh_s}"
            sc["desc"] = (
                f"{_SCHEME_BASE_DESCS[sid]} "
                f"{lh_span} 年全周期（2006-03 至 {lh_cutoff}）年化 {cagr_s}、夏普(rf=2%) {sh_s}、最大回撤 {dd_s}、正收益年份 {m20.get('win_years') or '—'}。"
            )
    if ROUND11B_RESULTS_PATH.is_file() and "p_vm30_dual_ai_v2" in SCHEMES:
        try:
            r11b = json.loads(ROUND11B_RESULTS_PATH.read_text(encoding="utf-8"))
            pb = (r11b.get("part_b_portfolios") or {}).get("Dual_v2_Neut_in_PVM30") or {}
            m11 = pb.get("11y") or {}
            m16 = pb.get("16y") or {}
            if m11.get("cagr") is not None:
                sc = SCHEMES["p_vm30_dual_ai_v2"]
                c11, dd11, sh11 = float(m11["cagr"]), float(m11["mdd"]), float(m11["sharpe"])
                c16, dd16, sh16 = float(m16.get("cagr", c11)), float(m16.get("mdd", dd11)), float(m16.get("sharpe", sh11))
                sc["metrics_11y"] = {
                    "cagr": c11, "sharpe": sh11, "calmar": (c11 / abs(dd11)) if dd11 < 0 else None,
                    "max_dd": dd11, "win_years": "11/16胜ETF", "roll_3y": None,
                    "is_cagr": None, "oos_cagr": c16, "oos_dd": dd16,
                }
                sc["raw_note"] = (
                    f"11.4年纯PIT三相位 {c11:+.2%} / 夏普 {sh11:.2f} / 回撤 {_fmt_dd(dd11)}；"
                    f"16年OOS {c16:+.2%} / 夏普 {sh16:.2f} / 回撤 {_fmt_dd(dd16)}"
                )
        except Exception:
            pass
    if ROUND21_V4_BULL05_RESULTS_PATH.is_file() and "p_vm30_dual_ai_v4_km" in SCHEMES:
        try:
            r21 = json.loads(ROUND21_V4_BULL05_RESULTS_PATH.read_text(encoding="utf-8"))
            if r21.get("pvm_11y") is not None:
                sc = SCHEMES["p_vm30_dual_ai_v4_km"]
                c11, dd11, sh11 = float(r21["pvm_11y"]) / 100.0, float(r21["pvm_11y_mdd"]) / 100.0, float(r21["pvm_11y_sh"])
                c19, dd19, sh19 = float(r21["pvm_19y"]) / 100.0, float(r21["pvm_19y_mdd"]) / 100.0, float(r21["pvm_19y_sh"])
                sc["metrics_11y"] = {
                    "cagr": c11, "sharpe": sh11, "calmar": (c11 / abs(dd11)) if dd11 < 0 else None,
                    "max_dd": dd11, "win_years": "双审单参数升级", "roll_3y": None,
                    "is_cagr": None, "oos_cagr": c19, "oos_dd": dd19,
                }
                sc["raw_note"] = (
                    f"统一T-1时钟（双审升级+BullOnly05）：19年 {c19:+.2%} / 夏普 {sh19:.2f}；"
                    f"11.4年纯PIT {c11:+.2%} / 夏普 {sh11:.2f} / 回撤 {_fmt_dd(dd11)}"
                    f"（100万整手 +{r21.get('lot_100w', 11.13):.2f}% / 300万 +{r21.get('lot_300w', 11.58):.2f}%，中位市值 {r21.get('median_mcap_yi', 483):.0f} 亿）"
                )
        except Exception:
            pass
    elif ROUND16_V4_KM_RESULTS_PATH.is_file() and "p_vm30_dual_ai_v4_km" in SCHEMES:
        try:
            r16 = json.loads(ROUND16_V4_KM_RESULTS_PATH.read_text(encoding="utf-8"))
            m = (r16.get("models") or {}).get("Dual_v4_KM_3SeedDet") or {}
            if m.get("pvm_11y") is not None:
                sc = SCHEMES["p_vm30_dual_ai_v4_km"]
                c11, dd11, sh11 = float(m["pvm_11y"]) / 100.0, float(m["pvm_11y_mdd"]) / 100.0, float(m["pvm_11y_sh"])
                c19, dd19, sh19 = float(m["pvm_19y"]) / 100.0, float(m["pvm_19y_mdd"]) / 100.0, float(m["pvm_19y_sh"])
                sc["metrics_11y"] = {
                    "cagr": c11, "sharpe": sh11, "calmar": (c11 / abs(dd11)) if dd11 < 0 else None,
                    "max_dd": dd11, "win_years": "3种子确定性", "roll_3y": None,
                    "is_cagr": None, "oos_cagr": c19, "oos_dd": dd19,
                }
                sc["raw_note"] = (
                    f"统一T-1时钟：19年 {c19:+.2%} / 夏普 {sh19:.2f}；"
                    f"11.4年纯PIT {c11:+.2%} / 夏普 {sh11:.2f} / 回撤 {_fmt_dd(dd11)}（纯股 +{m.get('stk_11y', 0):.2f}%，中位市值 {m.get('median_mcap_yi', 662):.0f} 亿）"
                )
        except Exception:
            pass
    if ALPHA_MAX_LIVE_SNAPSHOT_PATH.is_file() and "ballast_alpha_max" in SCHEMES:
        try:
            am = json.loads(ALPHA_MAX_LIVE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
            mm = am.get("metrics") or {}
            if mm.get("cagr_10y") is not None:
                sc = SCHEMES["ballast_alpha_max"]
                c10 = float(mm["cagr_10y"]) / 100.0
                dd10 = float(mm["mdd_10y"]) / 100.0
                sh10 = float(mm.get("sh_10y") or 1.24)
                c19 = float(mm.get("cagr_19y") or 13.28) / 100.0
                dd19 = float(mm.get("mdd_19y") or -55.7) / 100.0
                sc["metrics_11y"] = {
                    "cagr": c10, "sharpe": sh10, "calmar": (c10 / abs(dd10)) if dd10 < 0 else None,
                    "max_dd": dd10, "win_years": "三时代全胜基准", "roll_3y": None,
                    "is_cagr": None, "oos_cagr": c19, "oos_dd": dd19,
                }
                sc["raw_note"] = (
                    f"10Y +{mm['cagr_10y']:.2f}% ({mm['mdd_10y']:.1f}%, Sh {sh10:.2f}) | "
                    f"5Y +{mm.get('cagr_5y', 20.2):.2f}% ({mm.get('mdd_5y', -12.2):.1f}%) | "
                    f"3Y +{mm.get('cagr_3y', 23.37):.2f}% ({mm.get('mdd_3y', -12.2):.1f}%) | "
                    f"19Y +{mm.get('cagr_19y', 13.28):.2f}% ({mm.get('mdd_19y', -55.7):.1f}%)；"
                    f"100W整手10Y +{mm.get('lot100w_10y', 16.96):.2f}% / 300W +{mm.get('lot300w_10y', 17.45):.2f}%"
                )
        except Exception:
            pass
    if ROUND19_HK_V2_DELAYED1D_RESULTS_PATH.is_file() and "hk_connect_v2_lowbeta" in SCHEMES:
        try:
            rhk = json.loads(ROUND19_HK_V2_DELAYED1D_RESULTS_PATH.read_text(encoding="utf-8"))
            mb = rhk.get("HK2_9G6V_BAB15_Delayed1d") or {}
            mg = rhk.get("HK2_9G6V_Delayed1d") or {}
            if mb.get("cagr") is not None:
                sc = SCHEMES["hk_connect_v2_lowbeta"]
                c11, dd11, sh11 = float(mb["cagr"]) / 100.0, float(mb["mdd"]) / 100.0, float(mb["sharpe"])
                bear = float(mb.get("bear_21_24_cagr") or 0.0) / 100.0
                sc["metrics_11y"] = {
                    "cagr": c11, "sharpe": sh11, "calmar": (c11 / abs(dd11)) if dd11 < 0 else None,
                    "max_dd": dd11, "win_years": f"21–24熊市{bear:+.1%}", "roll_3y": None,
                    "is_cagr": None, "oos_cagr": bear, "oos_dd": dd11,
                }
                sc["raw_note"] = (
                    f"长老延迟+1日税后实测：11.4年 {c11:+.2%} / 回撤 {_fmt_dd(dd11)} / 夏普 {sh11:.2f}"
                    f"（21–24熊市 {bear:+.2%}/年；激进9G6V档 +{mg.get('cagr', 11.15):.2f}% / {mg.get('mdd', -21.75):.1f}%）"
                )
        except Exception:
            pass
    return dict(_SYNCED_META)


_sync_schemes_from_clean_metrics()
SCHEMES.update(fund_portfolios.schemes())


def _load_adaptive_snapshot(as_of_day: date | None = None) -> dict:
    data = json.loads(ADAPTIVE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    update = snapshot_as_of(NN_SHADOW_LIVE_PATH, as_of_day)
    if update and update["as_of_rebal"] > data["as_of_rebal"]:
        data.update(update)
    return data


def portfolio_schemes():
    return {**SCHEMES, "nn4_all": {
        "name": "三小神经网络 Top 25（纯股研究方案）",
        "short": "三小神经 Top 25 · 纯股",
        "category": "纯股研究",
        "style": "全市场选股 · 25 只等权 · 仅供手选预览",
        "desc": "与三小神经模拟盘使用同一份目标名单，每只目标 4%。整手、资金和现有持仓会影响实际权重。小盘股波动和交易冲击风险较高。",
        "period_label": "纯排名整手回测 · 100 万元起投",
        "raw_note": "持仓回测沿用模拟盘的纯排名选股，月度调仓。多年度研究的留任版给前月目标加 0.12 分，两者分开统计。早年财报滞后、退市股覆盖不全。",
        "forward_expect": "短期模拟收益不作年化预测",
    }}


def nn4_preview(capital):
    from invest.modules.data.multi_asset_nav import _last_market_day
    from invest.modules.simulation.portfolio_paper import NN_STALE_TRADING_DAYS
    from invest.platform.calendar import trading_days_between

    day = _last_market_day("SSE", datetime.now(BJ))
    if not ADAPTIVE_SNAPSHOT_PATH.is_file():
        raise SignalUnavailable("三小神经名单缺失，暂不生成调仓单。")
    snapshot = _load_adaptive_snapshot()
    rebal = date.fromisoformat(snapshot["as_of_rebal"])
    close_day = date.fromisoformat(snapshot["as_of_close"])
    picks = snapshot["latest_picks"].get("nn4_all", [])
    if not rebal <= close_day <= day or len(picks) != 25 or len({item["code"] for item in picks}) != 25:
        raise SignalUnavailable("三小神经名单日期异常或不足 25 只不同股票，暂不生成调仓单。")
    age = len(trading_days_between("SSE", rebal, day)) - 1
    if age > NN_STALE_TRADING_DAYS:
        raise SignalUnavailable(f"三小神经名单已沿用 {age} 个交易日，等待新名单。仍可查看历史回测。")
    targets = [dict(code=item["code"], name=item["name"], weight=0.04,
                    sources=[f"三小神经第 {item['rank']} 名"]) for item in picks]
    rows, stamp, _, _ = _penetrate_stock_picks(1., 0., capital, as_of_day=day, explicit_picks=targets)
    if len(rows) != 25 or any(row["price_date"] != day.isoformat() for row in rows):
        raise SignalUnavailable(f"三小神经 25 股缺少 {day} 的完整收盘价，暂不生成调仓单。")
    published = snapshot.get("published_bj")
    release = f"名单于北京时间 {published} 发布。" if published else ""
    return dict(as_of=stamp, stock_picks=rows, etf_rows=[], execution_summary={"stock_as_of": stamp},
                note=f"纯股研究预览 · 选股截面 {rebal}，距今 {age} 个交易日。{release}参考价为 {stamp} 收盘。"
                     "目标 25 股等权，请核对科创板、创业板权限。实际股数受整手和资金限制。短期模拟收益不代表未来表现。")


def _load_nn_v2_live_picks(
    model_key: str = "Dual_v2_Neut_Q",
    as_of_day: date | None = None,
    *,
    snap_path: Path | None = None,
    source_label: str = "二代AI静活双核(AI6+四支柱)",
    reason_prefix: str = "RTX 3090 六模AI+四支柱双核融合",
) -> tuple[list[dict], dict]:
    """读取经 RTX 3090 19 年全样本外训练与双长老复算通过的 AI 静活双核实盘冻结篮子（单相位 Top-30，单行业 ≤4）。
    实盘日（无历史回放泄漏）自动叠加 `gemini-4-hydrogen` 脱敏公告 8 条硬排雷闸与有界 ±10% 语义微调。
    """
    use_path = snap_path or NN_V2_LIVE_SNAPSHOT_PATH
    doc = snapshot_as_of(use_path, as_of_day)
    if not doc:
        return [], {"stale_or_early": True}
    try:
        rebal_dt = str(doc.get("rebal_date") or "")
        m = (doc.get("models") or {}).get(model_key) or {}
        rows = m.get("top30") or m.get("picks") or []

        # Strictly live-only semantic gate overlay (never applied to historical dates before gate timestamp!)
        from invest.modules.research import semantic_gate as sg
        gate_doc = sg.gate_as_of(as_of_day)
        gate_items = (gate_doc or {}).get("items") or {}

        out = []
        vetoed_codes = []
        for it in rows:
            code = str(it["code"])
            g_it = gate_items.get(code)
            if g_it and g_it.get("hard_veto") and g_it.get("grounded"):
                vetoed_codes.append(f"{code}({g_it.get('veto_rule', 'VETO')})")
                continue
            base_w = float(it.get("weight") or (1.0 / max(len(rows), 1)))
            sem_tag = ""
            srcs = [source_label]
            if g_it and g_it.get("grounded"):
                sem = float(g_it.get("semantic_score") or 0.0)
                # Bounded ±10% semantic tilt (strictly cannot override shell or sector caps)
                base_w = base_w * (1.0 + 0.10 * max(-1.0, min(1.0, sem)))
                if abs(sem) >= 0.15:
                    sem_tag = f" · Hydrogen公告闸通过（语义 {sem:+.2f}）"
                    srcs.append(f"Hydrogen闸({sem:+.2f})")
                else:
                    sem_tag = " · Hydrogen公告闸通过"
                    srcs.append("Hydrogen闸通过")
            out.append({
                "code": code,
                "name": str(it["name"]).strip(),
                "industry": str(it.get("industry") or "未知"),
                "weight_in_a": base_w,
                "sources": srcs,
                "reason": f"{reason_prefix} Top-{it.get('rank', '')}（市值 {it.get('mcap_yi', 0):.0f} 亿，行业市值双正交{sem_tag}）",
            })
        w_sum = sum(x["weight_in_a"] for x in out)
        if w_sum > 0:
            for x in out:
                x["weight_in_a"] = round(x["weight_in_a"] / w_sum, 6)
        return out, {
            "as_of": doc.get("as_of"),
            "rebal_date": rebal_dt,
            "top30_median_mcap_yi": m.get("top30_median_mcap_yi"),
            "merged_3ph_count": m.get("merged_3ph_count"),
            "merged_3ph_median_mcap_yi": m.get("merged_3ph_median_mcap_yi"),
            "semantic_gate_status": gate_doc.get("status") if gate_doc else None,
            "semantic_gate_updated_at": gate_doc.get("updated_at") if gate_doc else None,
            "semantic_gate_model": gate_doc.get("model") if gate_doc else None,
            "semantic_gate_scored": sum(bool(gate_items.get(str(item["code"]), {}).get("grounded")) for item in rows),
            "semantic_gate_vetoed": vetoed_codes,
        }
    except Exception:
        return [], {}


def _fit_diag_gmm(
    z: np.ndarray,
    n_components: int = 3,
    n_init: int = 5,
    max_iter: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """纯 NumPy 精确实现 3 态对角协方差高斯混合 EM，零外部机器学习库依赖。"""
    n_samples, n_dim = z.shape
    log_2pi = float(np.log(2.0 * np.pi))
    best_ll = -np.inf
    best_params = None
    score_1d = z[:, 0] - 1.2 * z[:, 1]
    q_idx = [
        int(np.argsort(score_1d)[int(q * (n_samples - 1))])
        for q in (0.15, 0.50, 0.85)
    ]

    for init_i in range(n_init):
        if init_i == 0:
            means = z[q_idx].copy()
        else:
            rng = np.random.default_rng(seed + init_i * 17)
            pick = rng.choice(n_samples, size=n_components, replace=False)
            means = z[pick].copy()
        variances = np.ones((n_components, n_dim), dtype=np.float64)
        weights = np.full(n_components, 1.0 / n_components, dtype=np.float64)
        prev_ll = -np.inf

        for _ in range(max_iter):
            diff = z[:, None, :] - means[None, :, :]
            log_prob = (
                np.log(np.maximum(weights, 1e-12))[None, :]
                - 0.5 * (
                    n_dim * log_2pi
                    + np.sum(np.log(variances), axis=1)[None, :]
                    + np.sum((diff * diff) / variances[None, :, :], axis=2)
                )
            )
            max_lp = np.max(log_prob, axis=1, keepdims=True)
            log_norm = max_lp + np.log(np.sum(np.exp(log_prob - max_lp), axis=1, keepdims=True))
            ll = float(np.sum(log_norm))
            resp = np.exp(log_prob - log_norm)

            nk = np.sum(resp, axis=0) + 1e-10
            weights = nk / float(n_samples)
            means = (resp.T @ z) / nk[:, None]
            diff = z[:, None, :] - means[None, :, :]
            variances = np.maximum(
                np.sum(resp[:, :, None] * (diff * diff), axis=0) / nk[:, None],
                1e-3,
            )
            if abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll

        if prev_ll > best_ll:
            best_ll = prev_ll
            best_params = (weights.copy(), means.copy(), variances.copy())

    return best_params


def _predict_diag_gmm_proba(
    z_row: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    n_dim = z_row.shape[0]
    diff = z_row[None, :] - means
    log_prob = (
        np.log(np.maximum(weights, 1e-12))
        - 0.5 * (
            n_dim * np.log(2.0 * np.pi)
            + np.sum(np.log(variances), axis=1)
            + np.sum((diff * diff) / variances, axis=1)
        )
    )
    log_prob = log_prob - np.max(log_prob)
    probs = np.exp(log_prob)
    return probs / np.sum(probs)


def _compute_hmm_regime(piv: pd.DataFrame, as_of: str) -> dict:
    """基于本地近 2 年 4 维宏观观测序列实时拟合 3 态对角高斯混合模型并输出概率与目标权重。"""
    needed = ("510300", "510880", "518880", "513100", "513500", "511010")
    if all(c in piv.columns for c in needed):
        ret = piv[list(needed)].pct_change().dropna()
        eq_ret = 0.5 * ret["510300"] + 0.5 * ret["510880"]
        gold_ret = ret["518880"]
        bond_ret = ret["511010"]
        obs = pd.DataFrame(index=ret.index)
        obs["eq_tr"] = (1.0 + eq_ret).rolling(60).apply(lambda x: np.prod(x) - 1.0, raw=True)
        obs["eq_vol"] = eq_ret.rolling(40).std() * np.sqrt(252.0)
        obs["gold_tr"] = (1.0 + gold_ret).rolling(60).apply(lambda x: np.prod(x) - 1.0, raw=True)
        obs["sb_corr"] = eq_ret.rolling(60).corr(bond_ret)
        obs = obs.dropna().tail(504)
        if len(obs) >= 180:
            arr = obs.to_numpy(dtype=np.float64)
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0) + 1e-6
            z = (arr - mu) / sd
            weights, means, variances = _fit_diag_gmm(z, n_components=3, n_init=5, max_iter=120, seed=42)
            risk_score = means[:, 0] - 1.2 * means[:, 1]
            order = list(np.argsort(-risk_score))
            raw_probs = _predict_diag_gmm_proba(z[-1], weights, means, variances)
            ordered = np.array([raw_probs[order[0]], raw_probs[order[1]], raw_probs[order[2]]], dtype=np.float64)
            ordered = ordered / ordered.sum()
            p_bull, p_norm, p_bear = float(ordered[0]), float(ordered[1]), float(ordered[2])
            w_t = (
                p_bull * HMM_STATE_WEIGHTS["顺风态"]
                + p_norm * HMM_STATE_WEIGHTS["均衡态"]
                + p_bear * HMM_STATE_WEIGHTS["防守态"]
            )
            w_t = w_t / w_t.sum()
            state_names = ("顺风态", "均衡态", "防守态")
            dom_state = state_names[int(np.argmax(ordered))]
            latest_obs = obs.iloc[-1]
            return {
                "as_of": as_of,
                "source": "live_gmm_em",
                "sample_days": int(len(obs)),
                "state": dom_state,
                "probs": {"顺风态": p_bull, "均衡态": p_norm, "防守态": p_bear},
                "weights": {
                    "A股选股": float(w_t[0]),
                    "黄金": float(w_t[1]),
                    "美股": float(w_t[2]),
                    "国债": float(w_t[3]),
                },
                "obs": {
                    "eq_tr": float(latest_obs["eq_tr"]),
                    "eq_vol": float(latest_obs["eq_vol"]),
                    "gold_tr": float(latest_obs["gold_tr"]),
                    "sb_corr": float(latest_obs["sb_corr"]),
                },
            }

    fb = _load_adaptive_snapshot()["hmm_fallback"]
    if not as_of or fb["date"] > as_of:
        return {"as_of": as_of, "source": "unavailable", "sample_days": 0,
                "state": "历史数据不足", "probs": {}, "weights": {}, "obs": None}
    probs = {k: float(v) for k, v in fb["probs"].items()}
    s_p = sum(probs.values()) or 1.0
    probs = {k: v / s_p for k, v in probs.items()}
    dom_state = max(probs.items(), key=lambda kv: kv[1])[0]
    w_t = (
        probs["顺风态"] * HMM_STATE_WEIGHTS["顺风态"]
        + probs["均衡态"] * HMM_STATE_WEIGHTS["均衡态"]
        + probs["防守态"] * HMM_STATE_WEIGHTS["防守态"]
    )
    w_t = w_t / w_t.sum()
    return {
        "as_of": fb["date"],
        "source": "snapshot",
        "sample_days": 0,
        "state": dom_state,
        "probs": probs,
        "weights": {
            "A股选股": float(w_t[0]),
            "黄金": float(w_t[1]),
            "美股": float(w_t[2]),
            "国债": float(w_t[3]),
        },
        "obs": None,
    }


def _hrp_weights(cov: np.ndarray, corr: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """图论层次风险平价（HRP）：相关距离矩阵 → Ward 层次聚类 → 准对角化 → 递归二分逆方差分配。"""
    n = cov.shape[0]
    corr_c = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr_c, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr_c), 0.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="ward")
    sort_ix = [int(i) for i in leaves_list(link)]

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            c0, c1 = cl[:mid], cl[mid:]

            def cluster_var(idx: list[int]) -> float:
                sub = cov[np.ix_(idx, idx)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-10)
                ivp /= ivp.sum()
                return float(ivp @ sub @ ivp)

            v0, v1 = cluster_var(c0), cluster_var(c1)
            alpha = 1.0 - v0 / max(v0 + v1, 1e-12)
            w[c0] *= alpha
            w[c1] *= (1.0 - alpha)
            if len(c0) > 1:
                next_clusters.append(c0)
            if len(c1) > 1:
                next_clusters.append(c1)
        clusters = next_clusters
    return w / w.sum(), sort_ix


def _compute_hrp_live(piv: pd.DataFrame, etfs: dict, as_of: str) -> dict:
    """对 9 类跨资产最近 120 日真实收益协方差矩阵实时运行图论 HRP（债券合计上限 45%）。"""
    cols = [c for c in HRP_ASSET_CODES if c in piv.columns]
    ret = piv[cols].pct_change().dropna().tail(120)
    sub = ret.to_numpy(dtype=np.float64)
    cov = np.cov(sub, rowvar=False) * 252.0
    corr = np.corrcoef(sub, rowvar=False)
    w, sort_ix = _hrp_weights(cov, corr)

    bond_idx = [i for i, c in enumerate(cols) if c in HRP_BOND_CODES]
    b_sum = float(w[bond_idx].sum()) if bond_idx else 0.0
    if b_sum > 0.45:
        w[bond_idx] *= 0.45 / b_sum
        other = [i for i in range(len(cols)) if i not in bond_idx]
        w[other] *= 0.55 / float(w[other].sum())
    w = w / float(w.sum())

    weights = {c: float(wt) for c, wt in zip(cols, w)}
    cluster_order = [etfs[cols[i]]["name"] for i in sort_ix if cols[i] in etfs]
    return {
        "as_of": as_of,
        "window_days": int(len(ret)),
        "weights": weights,
        "bond_total": float(sum(weights[c] for c in cols if c in HRP_BOND_CODES)),
        "cluster_order": cluster_order,
    }


def _compute_risk_gauge(piv: pd.DataFrame, as_of: str) -> dict:
    """随机矩阵吸收率系统风险仪表：9 类跨资产 120 日相关矩阵前 2 主特征值占比及 15 日 vs 252 日突跃。"""
    cols = [c for c in AR_ASSET_CODES if c in piv.columns]
    ret = piv[cols].pct_change().dropna()
    mat = ret.to_numpy(dtype=np.float64)
    ar_vals = []
    for i in range(120, len(mat) + 1):
        sub = mat[i - 120 : i]
        sd = sub.std(axis=0)
        ok = sd > 1e-7
        z = (sub[:, ok] - sub[:, ok].mean(axis=0)) / sd[ok]
        cmat = (z.T @ z) / float(len(z))
        eig = np.linalg.eigvalsh(cmat)
        ar_vals.append(float((eig[-1] + eig[-2]) / max(float(eig.sum()), 1e-8)))

    ar_arr = np.asarray(ar_vals, dtype=np.float64)
    ar_now = float(ar_arr[-1])
    ar_fast = float(ar_arr[-15:].mean())
    slow_win = ar_arr[-252:] if len(ar_arr) >= 252 else ar_arr
    ar_slow = float(slow_win.mean())
    ar_std = float(slow_win.std())
    ar_shift = float((ar_fast - ar_slow) / (ar_std + 1e-6))
    brake_ratio = float(np.clip((ar_shift - 0.8) / 1.8, 0.0, 1.0) * 0.45)

    if ar_shift >= 1.2:
        level, tone = "高耦合警戒", "alert"
        advice = "跨资产相关性显著收紧，建议降低权益弹性，增加国债与黄金对冲。"
    elif ar_shift >= 0.6:
        level, tone = "耦合升温", "warn"
        advice = "跨市场共振有所抬头，保持核卫平衡并控制单一风险资产敞口。"
    elif ar_shift <= -0.8:
        level, tone = "低耦合分散", "ok"
        advice = "跨资产走势分化充分、分散红利充足，按目标权重正常再平衡。"
    else:
        level, tone = "正常分散", "ok"
        advice = "系统耦合度位于近一年常态区间，按当前方案目标权重正常执行。"

    return {
        "as_of": as_of,
        "asset_count": len(cols),
        "ar_now": ar_now,
        "ar_fast_15d": ar_fast,
        "ar_slow_252d": ar_slow,
        "ar_shift": ar_shift,
        "brake_ratio": brake_ratio,
        "level": level,
        "tone": tone,
        "advice": advice,
    }


def _cap_weights(raw_w: np.ndarray, max_weight: float = 0.40) -> np.ndarray:
    """迭代水漫封顶配权：确保单项权重严格 <= max_weight 且总和严格等于 1.0。"""
    w = np.asarray(raw_w, dtype=np.float64).copy()
    s = float(w.sum())
    if s <= 0:
        return np.full(len(w), 1.0 / max(len(w), 1), dtype=np.float64)
    w /= s
    fixed = np.zeros(len(w), dtype=bool)
    while True:
        over = (~fixed) & (w > max_weight + 1e-12)
        if not np.any(over):
            break
        fixed |= over
        w[fixed] = max_weight
        rem = 1.0 - float(w[fixed].sum())
        free = ~fixed
        if (not np.any(free)) or rem <= 0.0:
            break
        s_free = float(w[free].sum())
        if s_free > 0.0:
            w[free] = w[free] * (rem / s_free)
        else:
            w[free] = rem / int(free.sum())
    return w / max(float(w.sum()), 1e-12)


def _bar_files_for_day(as_of_day: date | None, lookback_years: int) -> list[str]:
    """按请求日年份精确定位所需年度 daily_bars 分区文件，避免历史日期加载截断。"""
    ref_year = (as_of_day or datetime.now(BJ).date()).year
    min_year = str(ref_year - lookback_years)
    max_year = str(ref_year)
    files = sorted(
        str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet")
        if min_year <= p.parent.name[5:] <= max_year
    )
    return files or sorted(str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))


def _lookup_asof_close(codes: list[str], as_of_day: date, quote_days=None, no_volume=None) -> dict[str, float]:
    """查询指定证券截至 as_of_day 的真实最新收盘价，严禁读取未来价格。"""
    if not codes:
        return {}
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    sub = sec[sec["code"].isin(codes) & sec["instrument_type"].eq("STOCK")]
    sid_to_code = dict(zip(sub["security_id"], sub["code"]))
    if not sid_to_code:
        return {}
    files = _bar_files_for_day(as_of_day, 1)
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT security_id, close, trading_date, volume
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?))
                 AND trading_date <= ?
                 AND close > 0
               QUALIFY row_number() OVER (PARTITION BY security_id ORDER BY trading_date DESC) = 1""",
            [files, list(sid_to_code.keys()), as_of_day.isoformat()],
        ).df()
    if quote_days is not None:
        quote_days.update({sid_to_code[row.security_id]: str(row.trading_date)[:10] for row in df.itertuples(index=False)})
    if no_volume is not None:
        no_volume.update(sid_to_code[row.security_id] for row in df.itertuples(index=False) if row.volume == 0)
    return {
        sid_to_code[row.security_id]: float(row.close)
        for row in df.itertuples(index=False)
        if row.security_id in sid_to_code
    }


def _live_five_core_vol60(as_of_day: date | None = None) -> float:
    """读取五项基本面组合截至 as_of_day 的最近 60 个交易日真实日波动率（与回测一致）。"""
    from invest.modules.backtest import multi_year

    cutoff = as_of_day.isoformat() if as_of_day is not None else None
    if multi_year.CURVES_JSON_PATH.exists():
        data = multi_year.load_multi_year_data(rebuild_if_missing=False)
        dates = data.get("dates", [])
        st = next((x for x in data.get("strategies", []) if x["id"] == "five_core_combo"), None)
        if st and dates:
            nav = st["nav"]
            pairs = [
                (d, v) for d, v in zip(dates, nav)
                if v is not None and (cutoff is None or d <= cutoff)
            ]
            if len(pairs) >= 61:
                s = pd.Series([p[1] for p in pairs[-61:]], dtype=np.float64)
                vol = float(s.pct_change().dropna().std())
                if np.isfinite(vol) and vol > 0:
                    return max(vol, 0.0015)

    # 若曲线早于 as_of_day，则从最近 5 核篮子成分股近 60 日日线按权重估算组合日波
    basket = _build_five_core_basket(as_of_day)
    codes_w = {item["code"]: float(item["weight"]) for item in basket["items"] if item.get("weight", 0) > 0}
    if codes_w:
        sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet").sort_values("valid_from").drop_duplicates("security_id", keep="last")
        sub = sec[sec["code"].isin(list(codes_w)) & sec["instrument_type"].eq("STOCK")]
        sid_map = dict(zip(sub["security_id"], sub["code"]))
        files = _bar_files_for_day(as_of_day, 1)
        end_str = cutoff or "2099-12-31"
        with closing(duckdb.connect(config={"threads": 4})) as db:
            df = db.execute(
                """SELECT security_id, trading_date, close FROM read_parquet(?)
                   WHERE trading_date <= ? AND security_id IN (SELECT UNNEST(?))""",
                [files, end_str, list(sid_map)],
            ).df()
        if not df.empty:
            df["code"] = df["security_id"].map(sid_map)
            piv = df.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index().ffill()
            rets = piv.pct_change().dropna(how="all").tail(60)
            if len(rets) >= 20:
                cols = [c for c in rets.columns if c in codes_w]
                w_vec = np.array([codes_w[c] for c in cols], dtype=np.float64)
                w_vec /= w_vec.sum()
                port_r = rets[cols].fillna(0.0).to_numpy(dtype=np.float64) @ w_vec
                vol = float(np.std(port_r, ddof=1))
                if np.isfinite(vol) and vol > 0:
                    return max(vol, 0.0015)
    return 0.0091


def _load_recent_etfs(as_of_day: date | None = None, *, include_peers=False) -> dict:
    """从本地标准库读取跨资产 ETF 截至 as_of_day 近 3 年日线（含拆股/分红复权处理）。"""
    all_etfs = list(GLOBAL_ETFS) + list(EXTRA_ALLOC_ETFS)
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    if include_peers:
        labels = sec.loc[sec.instrument_type.eq("ETF")].set_index("code").name.to_dict()
        for anchor, (exposure, peers) in fund_portfolios.EXPOSURES.items():
            if len(peers) > 1:
                group = next(entry[3] for entry in all_etfs if entry[0] == anchor)
                all_etfs.extend((code, labels[code], exposure, group) for code in peers[1:] if code in labels)
    codes = [c for c, _, _, _ in all_etfs]
    sub = sec[sec["code"].isin(codes) & sec["instrument_type"].eq("ETF")].set_index("code").reindex(codes)
    sid_to_code = dict(zip(sub["security_id"], sub.index))

    files = _bar_files_for_day(as_of_day, 3)
    cutoff_clause = "AND trading_date <= ?" if as_of_day is not None else ""
    params: list = [files, list(sid_to_code.keys())]
    if as_of_day is not None:
        params.append(as_of_day.isoformat())
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            f"""SELECT security_id, trading_date, open, close, amount, volume
                FROM read_parquet(?)
                WHERE security_id IN (SELECT UNNEST(?)) {cutoff_clause}
                ORDER BY trading_date""",
            params,
        ).df()

    df["code"] = df["security_id"].map(sid_to_code)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    piv_raw = df.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index().ffill()
    # 统一接入权威 std/etf_actions/actions.parquet 构造复权总回报收盘价，用于均线/动量/波动/协方差计算
    from invest.modules.data import etf_actions

    all_etf_actions = etf_actions.load_etf_actions(end=as_of_day)
    piv_adj_cols: dict[str, pd.Series] = {}
    for code in piv_raw.columns:
        s_raw = piv_raw[code].dropna()
        if s_raw.empty:
            continue
        ser_df = etf_actions.build_etf_total_return_series(
            str(code),
            pd.DataFrame({"trading_date": s_raw.index, "close": s_raw.to_numpy(dtype=np.float64)}),
            actions=all_etf_actions,
        )
        if not ser_df.empty:
            piv_adj_cols[str(code)] = pd.Series(
                ser_df["adj_close"].to_numpy(dtype=np.float64),
                index=pd.to_datetime(ser_df["trading_date"]).dt.normalize(),
            )
    piv = pd.DataFrame(piv_adj_cols).reindex(piv_raw.index).ffill() if piv_adj_cols else piv_raw.copy()
    latest_day = str(piv_raw.index[-1].date()) if len(piv_raw) else ""
    quote_dates = df.loc[df["close"].gt(0)].groupby("code").trading_date.max()
    no_volume = set(df.loc[df.trading_date.eq(piv_raw.index[-1]) & df.volume.eq(0), "code"]) if len(piv_raw) else set()

    snap = {}
    for code, name, role, grp in all_etfs:
        if code not in piv.columns:
            continue
        s = piv[code].dropna()
        s_raw = piv_raw[code].dropna()
        if len(s) < 20:
            continue
        close = float(s_raw.iloc[-1])
        ret20 = float(s.iloc[-1] / s.iloc[-21] - 1.0) if len(s) > 20 else 0.0
        ret60 = float(s.iloc[-1] / s.iloc[-61] - 1.0) if len(s) > 60 else 0.0
        vol60 = float(s.pct_change().tail(60).std())
        ann_vol = vol60 * np.sqrt(252)
        ma120 = float(s.tail(120).mean()) if len(s) >= 120 else float(s.mean())
        above_ma120 = float(s.iloc[-1]) >= ma120
        ma200 = float(s.tail(200).mean()) if len(s) >= 200 else ma120
        above_ma200 = float(s.iloc[-1]) >= ma200
        snap[code] = {
            "code": code, "name": name, "role": role, "group": grp,
            "price_date": quote_dates.at[code].date().isoformat(),
            "no_volume": code in no_volume,
            "close": close, "ret20": ret20, "ret60": ret60,
            "vol60": vol60, "ann_vol": ann_vol, "ma120": ma120,
            "above_ma120": above_ma120, "ma200": ma200, "above_ma200": above_ma200,
        }

    hmm_regime = _compute_hmm_regime(piv, latest_day)
    hrp_live = _compute_hrp_live(piv, snap, latest_day)
    risk_gauge = _compute_risk_gauge(piv, latest_day)
    return {
        "as_of": latest_day,
        "etfs": snap,
        "hmm_regime": hmm_regime,
        "hrp_live": hrp_live,
        "risk_gauge": risk_gauge,
    }


def _live_online_five_weights(as_of_day: date | None = None) -> tuple[tuple[tuple[str, str, float], ...], dict]:
    """严格按 <= as_of_day 的本地 5 条基本面曲线计算「在线强收缩策略竞争」实时权重（与回测 100% 同源）。"""
    from invest.modules.backtest import multi_year

    rule_meta = (
        ("lowvol_cash_large@1", "中大盘低波"),
        ("lowturn_fcf_dividend@1", "低换手现金红利"),
        ("dividend_lowvol_hold@1", "持续红利低波"),
        ("gross_quality_accrual@1", "毛利质量低应计"),
        ("fscore_deep_value@1", "F分深度价值"),
    )
    fallback_rules = tuple((rid, lbl, 0.20) for rid, lbl in rule_meta)
    if not multi_year.CURVES_JSON_PATH.exists():
        return fallback_rules, {"source": "equal_fallback", "weights": {lbl: 0.20 for _, lbl in rule_meta}}
    try:
        curves = multi_year.load_multi_year_data(rebuild_if_missing=False)
        dates = pd.to_datetime(curves.get("dates") or [])
        by_id = {s["id"]: s for s in (curves.get("strategies") or [])}
        series_map = {}
        for rid, _ in rule_meta:
            if rid not in by_id:
                return fallback_rules, {"source": "equal_fallback", "weights": {lbl: 0.20 for _, lbl in rule_meta}}
            s = pd.Series([np.nan if v is None else float(v) for v in by_id[rid]["nav"]], index=dates).ffill()
            if as_of_day is not None:
                s = s.loc[s.index <= pd.Timestamp(as_of_day)]
            series_map[rid] = s
        df = pd.DataFrame(series_map).dropna(how="all").ffill()
        if len(df) < 80:
            return fallback_rules, {"source": "equal_fallback", "weights": {lbl: 0.20 for _, lbl in rule_meta}}
        ret_df = df.pct_change().fillna(0.0)
        ma200 = df.rolling(200, min_periods=60).mean()
        vol60 = ret_df.rolling(60, min_periods=20).std() * np.sqrt(252.0)
        w_cur = np.full(len(rule_meta), 1.0 / len(rule_meta), dtype=np.float64)
        for t_i in range(1, len(df)):
            rv = ret_df.iloc[t_i].to_numpy(dtype=np.float64)
            dr = w_cur * (1.0 + rv)
            if dr.sum() > 0:
                w_cur = dr / dr.sum()
            if t_i % 20 == 0 and t_i >= 60:
                win = ret_df.iloc[max(0, t_i - 504) : t_i + 1]
                mu = win.mean().to_numpy(dtype=np.float64) * 252.0
                sd = win.std(ddof=1).to_numpy(dtype=np.float64) * np.sqrt(252.0)
                sh = np.clip(np.where(sd > 1e-6, (mu - 0.02) / np.where(sd > 1e-6, sd, 1.0), 0.0), -1.5, 2.5)
                v60 = np.clip(np.where(np.isfinite(vol60.iloc[t_i].to_numpy(dtype=np.float64)), vol60.iloc[t_i].to_numpy(dtype=np.float64), 0.20), 0.08, 0.45)
                inv_v = (1.0 / v60) / np.sum(1.0 / v60)
                w_perf = np.exp(1.5 * (sh - np.mean(sh)))
                w_perf /= w_perf.sum()
                w_tgt = 0.40 * inv_v + 0.60 * w_perf
                above = (df.iloc[t_i] >= ma200.iloc[t_i]).to_numpy(dtype=bool)
                w_tgt = w_tgt * np.where(above, 1.0, 0.65)
                if w_tgt.sum() > 0:
                    w_tgt /= w_tgt.sum()
                for _ in range(10):
                    w_tgt = np.clip(w_tgt, 0.05, 0.44)
                    w_tgt /= w_tgt.sum()
                w_cur = 0.60 * w_cur + 0.40 * w_tgt
                w_cur /= w_cur.sum()
        rules_out = tuple((rid, lbl, round(float(w), 4)) for (rid, lbl), w in zip(rule_meta, w_cur))
        return rules_out, {
            "source": "online_shrunk_5engine",
            "as_of": str(df.index[-1].date()),
            "weights": {lbl: round(float(w), 4) for (_, lbl), w in zip(rule_meta, w_cur)},
        }
    except Exception:
        return fallback_rules, {"source": "equal_fallback", "weights": {lbl: 0.20 for _, lbl in rule_meta}}


def _live_cb_temperature() -> dict:
    """读取 B1 可转债市场温度分位（用于转债温度门控：高估拥挤 >=80% 分位自动归 0 防高位接盘）。"""
    b1_path = paths.DATA_ROOT / "模型" / "phase2_b1_cb_strategy.json"
    if not b1_path.exists():
        return {"double_low_hist_pctile": None, "median_double_low": None, "overheated": False}
    try:
        obj = json.loads(b1_path.read_text(encoding="utf-8"))
        mt = (obj.get("live_scan") or {}).get("market_temperature") or {}
        pctile = mt.get("double_low_hist_pctile")
        pct_f = float(pctile) if pctile is not None else None
        return {
            "as_of": mt.get("as_of_day"),
            "median_double_low": mt.get("median_double_low"),
            "double_low_hist_pctile": pct_f,
            "overheated": bool(pct_f is not None and pct_f >= 0.80),
        }
    except Exception:
        return {"double_low_hist_pctile": None, "median_double_low": None, "overheated": False}


def _live_rate_cycle_state(as_of_day: date | None = None) -> dict:
    """读取中债 10Y 国债收益率相对 2 年均线位置，判定低利率红利期或利率回升扩张期。"""
    files = sorted(str(p) for p in (paths.STD_ROOT / "treasury_yield").glob("year=*/*.parquet"))
    if not files:
        return {"regime": "low_rate", "label": "低利率红利重估期", "y10": None, "y10_ma": None}
    cutoff_clause = "AND trading_date <= ?" if as_of_day is not None else ""
    params: list = [files]
    if as_of_day is not None:
        params.append(as_of_day.isoformat())
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            f"SELECT trading_date, value AS y10 FROM read_parquet(?) "
            f"WHERE tenor = '10Y' AND value IS NOT NULL {cutoff_clause} ORDER BY trading_date",
            params,
        ).df()
    if df.empty:
        return {"regime": "low_rate", "label": "低利率红利重估期", "y10": None, "y10_ma": None}
    s = df.drop_duplicates("trading_date")["y10"].astype(float)
    cur = float(s.iloc[-1])
    ma = float(s.tail(500).mean()) if len(s) >= 120 else cur
    low_rate = cur < ma
    return {
        "regime": "low_rate" if low_rate else "high_rate",
        "label": "低利率红利重估期（75%红利/25%质量）" if low_rate else "利率回升扩张期（65%质量/35%红利）",
        "y10": round(cur, 6),
        "y10_ma": round(ma, 6),
    }


def _build_rule_basket(rules: tuple[tuple[str, str, float], ...], as_of_day: date | None = None) -> dict:
    """按指定实证规则组穿透当日入选个股，按规则内等权与规则间权重合并去重并归一化。"""
    merged: dict[str, dict] = {}
    as_of = ""
    for rule_id, label, rule_weight in rules:
        res = scan_rule(rule_id, day=as_of_day)
        day = str(res.get("day") or "")
        if day > as_of:
            as_of = day
        top = res.get("top") or []
        if not top:
            continue
        per_w = rule_weight / len(top)
        for item in top:
            code = str(item["code"])
            entry = merged.get(code)
            if entry is None:
                merged[code] = {
                    "code": code,
                    "name": str(item["name"]).strip(),
                    "industry": str(item.get("industry") or "未知"),
                    "close": float(item["close"]),
                    "weight": per_w,
                    "sources": [label],
                }
            else:
                entry["weight"] += per_w
                if label not in entry["sources"]:
                    entry["sources"].append(label)

    total_w = sum(item["weight"] for item in merged.values()) or 1.0
    items = [{**item, "weight": item["weight"] / total_w} for item in merged.values()]
    items.sort(key=lambda x: (-x["weight"], x["code"]))
    return {"as_of": as_of, "items": items}


def _build_five_core_basket(as_of_day: date | None = None) -> dict:
    """穿透五项基本面组合指定日（默认最新日）入选个股，按规则内等权与规则间固定权重合并去重并归一化。"""
    return _build_rule_basket(FIVE_CORE_RULES, as_of_day=as_of_day)


def _calc_stock_lots(code: str, close: float | None, target_amount: float) -> tuple[int, float, str]:
    row = dict(code=code, close=close, target_amount=target_amount)
    stock_reference(row, None)
    return row["shares"], row["actual_amount"], row["note"]


def _hk_prices_in_cny(codes: list[str], as_of_day: date | None, quote_days=None) -> dict[str, float]:
    folder = paths.STD_ROOT / "hk_connect"
    bar_path = folder / "hk_daily_raw.parquet"
    fx_path = folder / "sgt_fx.parquet"
    if not bar_path.is_file() or not fx_path.is_file():
        return {}
    cutoff = cutoff_at(as_of_day)
    through = cutoff.date() - timedelta(days=1) if cutoff.hour < 17 else cutoff.date()
    fx = pd.read_parquet(fx_path, columns=["trading_date", "mid_fx", "currency"])
    available = fx[(pd.to_datetime(fx["trading_date"]).dt.date <= through) & fx.currency.eq("HKD") & (fx.mid_fx > 0)]
    if available.empty:
        return {}
    rate = float(available.sort_values("trading_date").mid_fx.iloc[-1])
    with closing(duckdb.connect()) as connection:
        rows = connection.execute(
            """SELECT code, close, date FROM read_parquet(?)
               WHERE code IN (SELECT UNNEST(?)) AND CAST(date AS DATE) <= ? AND close > 0
               QUALIFY ROW_NUMBER() OVER (PARTITION BY code ORDER BY date DESC) = 1""",
            [str(bar_path), codes, through],
        ).fetchall()
    if quote_days is not None:
        quote_days.update({str(code).zfill(5): str(day)[:10] for code, _, day in rows})
    return {str(code).zfill(5): round(float(close) * rate, 2) for code, close, _ in rows}


def _penetrate_stock_picks(
    five_weight: float,
    nn_weight: float,
    capital: float,
    as_of_day: date | None = None,
    *,
    custom_rules: tuple[tuple[str, str, float], ...] | None = None,
    custom_basket_key: str = "five",
    explicit_picks: list[dict] | None = None,
) -> tuple[list[dict], str, bool, str | None]:
    """合并穿透指定股票规则篮子（或 AI 投委会直选清单 / 双核小神经观察名单），计算权重与整手执行明细。"""
    if explicit_picks is not None:
        if five_weight <= 0 or not explicit_picks:
            return [], (as_of_day.isoformat() if as_of_day else ""), True, None
        codes = [str(it["code"]) for it in explicit_picks]
        day_eff = as_of_day or datetime.now(BJ).date()
        quote_days = {}
        no_volume = set()
        px_map = _lookup_asof_close(codes, day_eff, quote_days, no_volume)
        valid = []
        hk_codes = [str(item["code"]).zfill(5) for item in explicit_picks if item.get("is_hk")]
        hk_px_map = _hk_prices_in_cny(hk_codes, as_of_day, quote_days) if hk_codes else {}
        if set(hk_codes) - hk_px_map.keys():
            raise SignalUnavailable("港股历史价格或港币汇率不完整，暂不提供估值")
        hk_lots = {}
        if hk_codes and as_of_day is None:
            metadata = pd.read_parquet(paths.STD_ROOT / "hk_connect" / "hk_meta.parquet", columns=["code", "lot_size"])
            hk_lots = metadata.dropna().set_index("code").lot_size.to_dict()
        for it in explicit_picks:
            code = str(it["code"])
            if it.get("is_hk"):
                px = hk_px_map.get(code.zfill(5), 0.)
                valid.append((it, float(px)))
            else:
                px = px_map.get(code)
                valid.append((it, float(px) if px and px > 0 else None))
        if not valid:
            return [], day_eff.isoformat(), True, None
        def pick_weight(item):
            weight = item.get("weight_in_a")
            if weight is None:
                weight = item.get("weight")
            return float(weight) if weight is not None else 0.1

        w_sum = sum(pick_weight(it) for it, _ in valid) or 1.0
        picks = []
        for it, px in valid:
            sleeve_w = pick_weight(it) / w_sum
            total_w = sleeve_w * five_weight
            target_amt = capital * total_w
            code = str(it["code"])
            picks.append({
                "code": str(it["code"]),
                "name": str(it.get("name") or it["code"]),
                "industry": str(it.get("industry") or "未知"),
                "sources": list(it.get("sources") or (["AI投委会(Neon)"] + list(it.get("rules") or []))),
                "sleeve_weight": sleeve_w,
                "total_weight": total_w,
                "target_amount": target_amt,
                "close": px,
                "price_date": quote_days.get(code.zfill(5) if it.get("is_hk") else code),
                "lot_size": hk_lots.get(code.zfill(5)),
                "is_hk": bool(it.get("is_hk")),
                "no_volume": code in no_volume,
                "selection_note": str(it.get("reason") or ""),
            })
            stock_reference(picks[-1], as_of_day.isoformat() if as_of_day else None)
        picks.sort(key=lambda x: (-x["total_weight"], x["code"]))
        return picks, max(quote_days.values(), default=""), True, None

    stock_weight = five_weight + nn_weight
    if stock_weight <= 0:
        return [], "", True, None

    merged: dict[str, dict] = {}
    as_of = ""
    nn_available = True
    nn_unavailable_reason: str | None = None

    if five_weight > 0:
        rules_use = custom_rules or FIVE_CORE_RULES
        basket = cached(
            (f"alloc-basket-{custom_basket_key}", as_of_day.isoformat() if as_of_day else "latest"),
            600,
            lambda: _build_rule_basket(rules_use, as_of_day=as_of_day),
        )
        as_of = basket["as_of"]
        for item in basket["items"]:
            merged[item["code"]] = {
                "code": item["code"],
                "name": item["name"],
                "industry": item["industry"],
                "total_weight": five_weight * item["weight"],
                "sources": list(item["sources"]),
            }

    effective_nn_weight = 0.0
    if nn_weight > 0:
        snap = _load_adaptive_snapshot(as_of_day)
        snap_rebal = str(snap.get("as_of_rebal") or "")
        snap_close = str(snap.get("as_of_close") or snap_rebal)
        req_str = as_of_day.isoformat() if as_of_day is not None else snap_close
        if as_of_day is not None and snap_rebal and req_str < snap_rebal:
            nn_available = False
            nn_unavailable_reason = f"请求日 {req_str} 早于小神经网络有效调仓日 {snap_rebal}，无可用历史神经篮子（已禁止读取未来名单与价格）"
        else:
            nn_list = snap["latest_picks"]["nn4_all"]
            if nn_list:
                effective_nn_weight = nn_weight
                per_nn = nn_weight / len(nn_list)
                nn_label = "三小神经网络观察名单"
                for item in nn_list:
                    code = str(item["code"])
                    entry = merged.get(code)
                    if entry is None:
                        merged[code] = {
                            "code": code,
                            "name": str(item["name"]).strip(),
                            "industry": str(item.get("industry") or "未知"),
                            "total_weight": per_nn,
                            "sources": [nn_label],
                        }
                    else:
                        entry["total_weight"] += per_nn
                        if nn_label not in entry["sources"]:
                            entry["sources"].append(nn_label)
            else:
                nn_available = False
                nn_unavailable_reason = f"请求日 {req_str} 无可用小神经网络成分行情"

    if merged:
        dates = {}
        no_volume = set()
        prices = _lookup_asof_close(list(merged), as_of_day or datetime.now(BJ).date(), dates, no_volume)
        for code, entry in merged.items():
            entry.update(close=prices.get(code), price_date=dates.get(code), no_volume=code in no_volume)
        as_of = max(dates.values(), default="")
    effective_stock_weight = (five_weight if five_weight > 0 else 0.0) + effective_nn_weight
    raw_sum = sum(item["total_weight"] for item in merged.values())
    if raw_sum <= 0 or effective_stock_weight <= 0:
        return [], as_of, nn_available, nn_unavailable_reason
    picks = []
    for item in merged.values():
        sleeve_w = item["total_weight"] / raw_sum
        total_w = sleeve_w * effective_stock_weight
        target_amt = capital * total_w
        shares, actual_amt, note = _calc_stock_lots(item["code"], item["close"], target_amt)
        picks.append({
            "code": item["code"],
            "name": item["name"],
            "industry": item["industry"],
            "sources": item["sources"],
            "sleeve_weight": sleeve_w,
            "total_weight": total_w,
            "target_amount": target_amt,
            "close": item["close"],
            "price_date": item["price_date"],
            "no_volume": item.get("no_volume", False),
            "shares": shares,
            "actual_amount": actual_amt,
            "note": note,
        })
    picks.sort(key=lambda x: (-x["total_weight"], x["code"]))
    return picks, as_of, nn_available, nn_unavailable_reason


def _fund_schemes(capital):
    from invest.modules.backtest.multi_year import for_capital, load_multi_year_data

    dataset = for_capital(load_multi_year_data(rebuild_if_missing=False), capital)
    result = {}
    for record in dataset["strategies"]:
        key = record["id"]
        if key in fund_portfolios.CATALOG:
            profile = dict(record["metrics_full"], win_years=record["win_years"],
                           oos_cagr=record["metrics_oos"]["cagr"], oos_dd=record["metrics_oos"]["max_dd"],
                           is_cagr=record["metrics_is"]["cagr"], roll_3y=record["roll_3y_win"])
            result[key] = dict(SCHEMES[key], metrics_11y=profile, data_cutoff=record["end_date"],
                               raw_note=fund_portfolios.basis(key, capital))
    return result


def _commodity_quote(session):
    history = fund_portfolios.commodity_prices()
    closes = history.loc[pd.to_datetime(history.trading_date) <= pd.Timestamp(session), "close"]
    if closes.empty or str(history.at[closes.index[-1], "trading_date"])[:10] != session:
        raise SignalUnavailable(f"国泰商品 LOF 缺少 {session} 收盘价。")
    return dict(name="国泰商品LOF", role="商品基金", group="COMM", close=float(closes.iloc[-1]),
                price_date=session, ret60=float(closes.iloc[-1] / closes.iloc[-61] - 1) if len(closes) > 60 else None,
                ann_vol=float(closes.pct_change().tail(60).std() * np.sqrt(252)),
                above_ma120=bool(closes.iloc[-1] >= closes.tail(120).mean()))


def _monthly_target_note(plan, session):
    notice = ""
    if plan["carried"]:
        source = "公募" if plan.get("degraded") else "隐波" if plan.get("us_day") else ""
        notice = (f"{session[:7]} 尚无新目标，仅预览 {plan['date']} 的{source}目标。"
                  "模拟盘等待当月目标发布。")
    overseas = ""
    if plan.get("degraded"):
        overseas = "，隐波数据无效，采用同日同档零隐波母目标"
    elif plan.get("us_day"):
        overseas = f"，海外隐波截至 {plan['us_day']}"
    return (f"{notice}月度目标 {plan['date']}，大类信号截至 {plan['last']}{overseas}，按 {session} 收盘价换算。"
            f"资金就近选用 {plan['tier']//10000} 万元档，调仓按当前金额计算。"
            f"股票目标 {plan['equity']:.2%}，含月度 8 个百分点调仓缓冲，目标现金 {plan['cash']:.2%}。")


def compute_live_allocation(scheme_id: str, capital: float = 1_000_000.0, as_of_day: date | None = None,
                            *, held_codes=(), current_funds=False) -> dict:
    """计算指定方案指定交易日（默认最新日）各资产目标权重、穿透个股整手买入清单与资金守恒汇总。"""
    clean_meta = _sync_schemes_from_clean_metrics()
    if scheme_id not in SCHEMES:
        scheme_id = "core_band_rebal"
    day_key = as_of_day.isoformat() if as_of_day is not None else "latest"
    from invest.modules.data.etf_premium import last_closed_session
    use_pool = scheme_id in fund_portfolios.CATALOG and (
        as_of_day is None or (current_funds and as_of_day.isoformat() == last_closed_session()))
    market = cached(("alloc-etf-snap", day_key, use_pool), 300,
                    lambda: _load_recent_etfs(as_of_day, include_peers=True) if use_pool else _load_recent_etfs(as_of_day))
    etfs = market["etfs"]
    hmm_regime = market["hmm_regime"]
    hrp_live = market["hrp_live"]
    risk_gauge = market["risk_gauge"]
    rows = []
    five_weight = 0.0
    nn_weight = 0.0
    erp_gravity = None
    vm_diag = None
    custom_rules = None
    custom_basket_key = "five"
    explicit_picks = None
    ai_decision_meta = None
    gate_note = ""
    fund_choices = []

    def add_etf(code: str, weight: float, note: str = ""):
        info = etfs.get(code)
        if not info or weight <= 0:
            return
        amt = capital * weight
        stale = (not info.get("close") or info.get("price_date", market["as_of"]) != market["as_of"]
                 or info.get("no_volume", False))
        shares = 0 if stale else domestic_qty(code, "ETF", info["close"], amt)
        actual_amt = round(shares * info["close"], 2) if shares else 0.
        final_note = note
        if stale:
            final_note = "当日无成交量，保留目标金额" if info.get("no_volume") else "缺当日收盘价，保留目标金额"
        elif shares == 0 and info["close"] > 0:
            short_tip = f"当前资金不足 1 手（100 份约需 {info['close'] * 100:,.0f} 元），余款并入现金"
            final_note = f"{note}；{short_tip}" if note else short_tip
        rows.append({
            "code": code, "name": info["name"], "role": info["role"], "group": info["group"],
            "weight": weight, "amount": amt, "target_amount": amt,
            "close": info["close"], "price_date": info.get("price_date"), "pending_quote": stale,
            "shares": shares, "actual_amount": actual_amt,
            "ann_vol": info["ann_vol"], "ret60": info["ret60"],
            "trend": "站上120日线" if info["above_ma120"] else "低于120日线",
            "note": final_note, "is_stock_sleeve": False, "href": None,
        })

    def add_stock_sleeve(
        weight: float,
        note: str,
        code: str = "五项基本面组合",
        name: str = "A股五项基本面组合引擎",
        ann_vol: float = 0.145,
        href: str = "/alpha-rules",
        trend: str = "已自动穿透个股清单",
        kind: str = "five",
    ):
        nonlocal five_weight, nn_weight
        if kind == "nn":
            nn_weight += weight
        else:
            five_weight += weight
        rows.append({
            "code": code, "name": name, "role": "进攻核心", "group": "STOCK_ALPHA",
            "weight": weight, "amount": capital * weight, "target_amount": capital * weight,
            "close": None, "shares": None, "actual_amount": None,
            "ann_vol": ann_vol, "ret60": None, "trend": trend,
            "note": note, "is_stock_sleeve": True, "href": href,
        })

    catalog = SCHEMES
    if scheme_id in fund_portfolios.CATALOG:
        catalog = {**SCHEMES, **_fund_schemes(capital)}
    scheme = catalog[scheme_id]
    if scheme_id in fund_portfolios.CATALOG:
        expected_session = as_of_day.isoformat() if as_of_day is not None else last_closed_session()
        session = expected_session
        post_close_notice = ""
        if not session or session != market["as_of"]:
            can_fallback = False
            if as_of_day is None and session and market.get("as_of") and session > market["as_of"]:
                try:
                    from invest.platform.calendar import trading_days_between
                    span = trading_days_between("SSE", date.fromisoformat(market["as_of"]), date.fromisoformat(session))
                    if len(span) == 2:
                        can_fallback = True
                except Exception:
                    pass
            if can_fallback:
                session = str(market["as_of"])
                post_close_notice = f"【{expected_session} 收盘行情入库中，当前展示上一完整收盘日（{session}）配置与调仓参考】"
            else:
                raise SignalUnavailable(f"基金行情截至 {market['as_of']}，缺少 {session} 的完整收盘价。")
        plan = fund_portfolios.target(scheme_id, session, capital)
        if plan["carried"] and as_of_day is not None:
            raise SignalUnavailable(f"当月尚无新目标，最近一期为 {plan['date']}。")
        gate_note = post_close_notice + _monthly_target_note(plan, session)
        gate_note += fund_portfolios.rotation_note(plan)
        gate_note += fund_portfolios.mainline_note(scheme_id, plan)
        if "160216" in plan["funds"]:
            etfs = {**etfs, "160216": _commodity_quote(session)}
        if use_pool:
            from invest.modules.portfolio.rebalance_diff import fetch_market_snapshots

            universe = [code for key in plan["funds"] for code in fund_portfolios.EXPOSURES[key][1]]
            quotes, _ = fetch_market_snapshots(universe)
            fund_choices = fund_portfolios.choose_funds(plan["funds"], quotes, session, held_codes)
            gate_note += " " + "；".join(
                f"{item['exposure']} {item['code']}（{item['reason']}）" for item in fund_choices)
        pending = {item["code"] for item in fund_choices if not item["choices"][0]["ready"]}
        selected = [(item["code"], item["weight"], item["reason"]) for item in fund_choices]
        for code, weight, reason in selected or [(key, value, "") for key, value in plan["funds"].items()]:
            if etfs.get(code, {}).get("price_date") != session:
                raise SignalUnavailable(f"{code} 缺少 {session} 的收盘价。")
            add_etf(code, weight, reason)
            if code in pending:
                rows[-1].update(shares=0, actual_amount=0., pending_quote=True, premium_blocked=True,
                                reference_shares=rows[-1]["shares"])
        securities = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet",
                                     columns=["code", "name", "valid_from", "instrument_type"])
        current = securities.loc[securities.instrument_type.eq("STOCK") &
                                 (pd.to_datetime(securities.valid_from) <= pd.Timestamp(session))]
        names = current.sort_values("valid_from").drop_duplicates("code", keep="last").set_index("code").name
        sw_map_path = Path(__file__).resolve().parents[1] / "screening" / "sw_industry_map.csv"
        sw_industries = cached(
            ("sw-industry-map", int(sw_map_path.stat().st_mtime) if sw_map_path.is_file() else 0),
            3600,
            lambda: (
                dict(
                    zip(
                        sw_df["证券代码"].astype(str).str.strip().str.zfill(6),
                        sw_df["industry"].astype(str).str.strip(),
                    )
                )
                if (sw_map_path.is_file() and (sw_df := pd.read_csv(sw_map_path, dtype=str)) is not None)
                else {}
            ),
        )
        selection_summary, selection_notes = fund_portfolios.selection_notes(scheme_id, plan)
        if selection_summary:
            gate_note += " " + selection_summary
        explicit_picks = [
            dict(
                code=code,
                name=names.get(code, code),
                industry=sw_industries.get(str(code).strip().zfill(6), "未知"),
                weight=weight,
                sources=[scheme["short"]],
                reason=selection_notes.get(code, ""),
            )
            for code, weight in plan["stocks"].items()
        ]
        add_stock_sleeve(plan["equity"], gate_note, code="月度股票组合", name=scheme["short"],
                         href=f"/holdings-backtest?target_scheme={scheme_id}", ann_vol=None)
    elif scheme_id in ("p_vm30_allweather", "lvbap30_adaptive", "lowrate_cb_reserve", "p_vm30_allsec30", "lvbap30_allsec30", "p_vm30_dual_ai_v2", "p_vm30_dual_ai_v4_km"):
        from invest.modules.allocation import adaptive_20y

        vm_base_id = (
            "p_vm30_allweather" if scheme_id in ("p_vm30_allsec30", "p_vm30_dual_ai_v2", "p_vm30_dual_ai_v4_km")
            else ("lvbap30_adaptive" if scheme_id == "lvbap30_allsec30" else scheme_id)
        )
        vm = cached(
            ("alloc-20y-vm-v2", vm_base_id, day_key),
            300,
            lambda: adaptive_20y.compute_live_vm_weights(vm_base_id, as_of_day=as_of_day),
        )
        vm_diag = {
            "as_of": vm.get("as_of"),
            "bridged_days": vm.get("bridged_days", 0),
            **(vm.get("diag") or {}),
            "cb_state": vm.get("cb_state"),
        }
        use_allsec_leg = scheme_id in ("p_vm30_allsec30", "lvbap30_allsec30")
        use_dual_ai_v2_leg = scheme_id == "p_vm30_dual_ai_v2"
        use_dual_ai_v4_leg = scheme_id == "p_vm30_dual_ai_v4_km"
        for code, wt in sorted(vm["etf_weights"].items(), key=lambda kv: -kv[1]):
            if use_dual_ai_v4_leg and code == "512890" and float(wt) > 0:
                ai_picks, ai_meta = _load_nn_v2_live_picks(
                    "Dual_v4_KM_BullOnly05",
                    as_of_day=as_of_day,
                    snap_path=NN_V4_KM_LIVE_SNAPSHOT_PATH,
                    source_label="四代Kronos双核+牛市Beta(52F+Tab50+Bull05)",
                    reason_prefix="RTX 3090 52F Kronos-MASTER+3种子TabICLv2+单参数牛市Beta",
                )
                if ai_picks:
                    explicit_picks = ai_picks
                    med_mc = ai_meta.get("top30_median_mcap_yi") or 483
                    g_note = ""
                    if ai_meta.get("semantic_gate_status") == "OK":
                        v_cnt = len(ai_meta.get("semantic_gate_vetoed") or [])
                        g_note = f"；公告评分 {ai_meta['semantic_gate_updated_at']}，本篮子覆盖 {ai_meta['semantic_gate_scored']} 只（否决 {v_cnt} 只）"
                    gate_note = g_note or "；当前无有效公告评分，沿用冻结权重"
                    add_stock_sleeve(
                        float(wt),
                        f"19年OOS双审升级四代双核 Top-30（52特征 Kronos-small + 完整 MASTER + 3种子 TabICLv2 + 四支柱 50/50 + 单参数牛市上行 Beta +5%，单行业≤4、中位市值 {med_mc:.0f} 亿蓝筹零微盘{g_note}；按 P-VM30 外壳核定动态仓位）",
                        code="四代Kronos双核+Beta30股",
                        name="A股四代Kronos双核+牛市Beta",
                        ann_vol=0.145,
                        href="/backtest",
                        trend=f"冻结篮子 {ai_meta.get('rebal_date', '')} · 中位市值 {med_mc:.0f} 亿" + (" · Hydrogen闸已审" if g_note else ""),
                    )
                else:
                    raise SignalUnavailable("信号时点没有可核验的四代双核名单，暂不生成委托")
                continue
            if use_dual_ai_v2_leg and code == "512890" and float(wt) > 0:
                ai_picks, ai_meta = _load_nn_v2_live_picks("Dual_v2_Neut_Q", as_of_day=as_of_day)
                if ai_picks:
                    explicit_picks = ai_picks
                    med_mc = ai_meta.get("top30_median_mcap_yi") or 329
                    g_note = ""
                    if ai_meta.get("semantic_gate_status") == "OK":
                        v_cnt = len(ai_meta.get("semantic_gate_vetoed") or [])
                        g_note = f"；公告评分 {ai_meta['semantic_gate_updated_at']}，本篮子覆盖 {ai_meta['semantic_gate_scored']} 只（否决 {v_cnt} 只）"
                    gate_note = g_note or "；当前无有效公告评分，沿用冻结权重"
                    add_stock_sleeve(
                        float(wt),
                        f"19年OOS双审放行「二代AI静活双核 Top-30」（50% 六模AI集成 + 50% 四支柱，单行业≤4、中位市值 {med_mc:.0f} 亿零微盘{g_note}；按 P-VM30 外壳核定动态仓位）",
                        code="二代AI静活双核30股",
                        name="A股二代AI静活双核（AI6+四支柱）",
                        ann_vol=0.145,
                        href="/backtest",
                        trend=f"冻结篮子 {ai_meta.get('rebal_date', '')} · 中位市值 {med_mc:.0f} 亿" + (f" · Hydrogen闸已审" if g_note else ""),
                    )
                else:
                    raise SignalUnavailable("信号时点没有可核验的二代双核名单，暂不生成委托")
                continue
            if use_allsec_leg and code == "512890" and float(wt) > 0:
                custom_rules = ALLSEC30_RULES
                custom_basket_key = "allsec30"
                add_stock_sleeve(
                    float(wt),
                    "20.6年双盲审全行业四维多因子 30 股（AllSec-Int30，去后30%微盘壳股、申万行业内中性化、季频财报对齐低换手；按波管外壳动态核定仓位）",
                    code="全行业四维30股",
                    name="A股全行业四维多因子（AllSec-Int30）",
                    ann_vol=0.145,
                    href="/alpha-rules#alpha-live",
                )
                continue
            use_code = code if code in etfs else ("511880" if code == "511360" else ("510880" if code == "512890" else ("511260" if code == "511090" else code)))
            add_etf(use_code, float(wt), vm["etf_notes"].get(code, ""))
    elif scheme_id == "online_adaptive_allweather":
        o_rules, o_meta = cached(("alloc-online-5eng", day_key), 300, lambda: _live_online_five_weights(as_of_day))
        custom_rules = o_rules
        custom_basket_key = "online5"
        w_desc = " / ".join(f"{lbl}{w*100:.0f}%" for _, lbl, w in o_rules)
        add_stock_sleeve(
            0.45,
            f"45% 五引擎在线竞争自适应核（零写死、随时代动态倾斜：{w_desc}）",
            code="五引擎在线竞争核",
            name="A股五引擎在线竞争核（零写死）",
            ann_vol=0.138,
            href="/alpha-rules#alpha-live",
        )
        add_etf("518880", 0.17, "17% 黄金避险锚（±5% 偏离带再平衡）")
        add_etf("513100", 0.117, "11.7% 纳指科技出海（场内高溢价时实盘优先走场外联接）")
        add_etf("513500", 0.063, "6.3% 标普大盘出海（美股合计 18%，去溢价净值口径）")
        if "511260" in etfs:
            add_etf("511260", 0.14, "14% 十年国债利率防守")
            add_etf("511010", 0.06, "6% 五年国债稳健压舱")
        else:
            add_etf("511010", 0.20, "20% 国债利率防守")
    elif scheme_id == "convex_four_engine":
        custom_rules = DIVIDEND_CASH_RULES
        custom_basket_key = "div_cash"
        g_up = bool((etfs.get("518880") or {}).get("above_ma200", True))
        g_w = 0.18 if g_up else 0.081
        cb_temp = _live_cb_temperature()
        # 温度门控：全市场可转债双低处于历史 >=80% 高估分位（如当前 94.9%）时自动清零转入十年国债，防高位接盘！
        cb_w = 0.0 if cb_temp.get("overheated") else 0.15
        b_w = round(max(0.05, 1.0 - (0.40 + cb_w + 0.14 + 0.06 + g_w)), 4)
        add_stock_sleeve(
            0.40,
            "40% 红利现金流精锐双核（50% 低换手现金红利 + 50% 持续红利低波，约20只跨行业高息股）",
            code="红利现金流双核",
            name="A股红利现金流精锐双核",
            ann_vol=0.125,
            href="/alpha-rules#alpha-live",
        )
        if cb_w > 0:
            add_etf("511380", cb_w, "15% 可转债ETF 511380（严格对齐回测标的，双低温度合理）")
        add_etf("518880", g_w, "18% 黄金避险（站上200日线满额）" if g_up else "黄金跌破200日线触发慢速锁盈护盾，半仓转入十年国债")
        add_etf("513100", 0.14, "14% 纳指科技出海（场内高溢价优先走场外联接）")
        add_etf("513500", 0.06, "6% 标普大盘出海（美股合计 20%，去溢价净值口径）")
        cb_note = (
            f"十年国债利率防守（含转债双低 {cb_temp.get('median_double_low')} / 历史 {cb_temp['double_low_hist_pctile']*100:.1f}% 分位过热触发门控归0回流）"
            if cb_temp.get("overheated") and cb_temp.get("double_low_hist_pctile") is not None
            else "十年国债利率防守（含黄金护盾避险回流）"
        )
        add_etf("511260" if "511260" in etfs else "511010", b_w, cb_note)
    elif scheme_id == "dividend_global_fortress":
        custom_rules = DIVIDEND_CASH_RULES
        custom_basket_key = "div_cash"
        add_stock_sleeve(
            0.50,
            "50% 红利现金流精锐双核（50% 低换手现金红利 + 50% 持续红利低波，±5% 偏离带再平衡）",
            code="红利现金流双核",
            name="A股红利现金流精锐双核",
            ann_vol=0.125,
            href="/alpha-rules#alpha-live",
        )
        add_etf("518880", 0.20, "20% 黄金避险主锚（偏离超 ±5% 触发再平衡）")
        add_etf("513100", 0.13, "13% 纳指科技出海（场内高溢价优先走场外联接）")
        add_etf("513500", 0.07, "7% 标普大盘出海（美股合计 20%，去溢价净值口径）")
        add_etf("511260" if "511260" in etfs else "511010", 0.10, "10% 十年国债利率压舱")
    elif scheme_id == "rate_cycle_allweather":
        rc = cached(("alloc-rate-cycle", day_key), 300, lambda: _live_rate_cycle_state(as_of_day))
        custom_rules = RATE_LOW_RULES if rc["regime"] == "low_rate" else RATE_HIGH_RULES
        custom_basket_key = f"rate_{rc['regime']}"
        g_up = bool((etfs.get("518880") or {}).get("above_ma200", True))
        g_w = 0.20 if g_up else 0.09
        b_w = round(max(0.08, 1.0 - (0.48 + 0.14 + 0.06 + g_w)), 4)
        y10_txt = f"当前10Y国债 {rc['y10']*100:.2f}% vs 2年均线 {rc['y10_ma']*100:.2f}%" if rc.get("y10") else "宏观利率周期判定"
        add_stock_sleeve(
            0.48,
            f"48% 宏观利率周期自适应双核 · {rc['label']}（{y10_txt}）",
            code="利率周期精锐双核",
            name="A股利率周期质量红利双核",
            ann_vol=0.135,
            href="/alpha-rules#alpha-live",
        )
        add_etf("518880", g_w, "20% 黄金避险（站上200日线满额）" if g_up else "黄金跌破200日线半仓锁盈，转入十年国债")
        add_etf("513100", 0.14, "14% 纳指科技出海（美股合计 20%）")
        add_etf("513500", 0.06, "6% 标普大盘出海（美股合计 20%）")
        add_etf("511260" if "511260" in etfs else "511010", b_w, "十年国债利率防守（吸收黄金趋势防守资金）")
    elif scheme_id == "ai_committee_neon":
        from invest.modules.research import ai_committee

        doc = ai_committee.load_decision_for_signal_day(as_of_day)
        if doc and doc.get("ok"):
            ai_decision_meta = {
                "decision_id": doc.get("decision_id"),
                "as_of": doc.get("as_of"),
                "generated_at": doc.get("generated_at"),
                "effective_from_day": doc.get("effective_from_day"),
            }
            ta = doc.get("target_allocation") or {}
            explicit_picks = doc.get("selected_stocks") or []
            a_w = float(ta["a_share"]) if ta.get("a_share") is not None else 0.45
            add_stock_sleeve(
                a_w,
                f"AI 投委会（{doc.get('model')} · {doc.get('as_of')} · 生效日 {doc.get('effective_from_day')}）· {doc.get('headline') or ''}",
                code="AI投委会精锐股",
                name="AI 投委会（Neon）直选精锐股",
                ann_vol=0.14,
                href="/ai-committee",
            )
            if ta.get("gold") is not None and float(ta["gold"]) > 0:
                add_etf("518880", float(ta["gold"]), "AI 投委会核定黄金避险仓")
            if ta.get("us_ndx") is not None and float(ta["us_ndx"]) > 0:
                add_etf("513100", float(ta["us_ndx"]), "AI 投委会核定纳指科技仓（QDII护栏≤30%）")
            if ta.get("us_spx") is not None and float(ta["us_spx"]) > 0:
                add_etf("513500", float(ta["us_spx"]), "AI 投委会核定标普大盘仓（QDII护栏≤30%）")
            if ta.get("bond_10y") is not None and float(ta["bond_10y"]) > 0:
                add_etf("511260" if "511260" in etfs else "511010", float(ta["bond_10y"]), "AI 投委会核定十年国债防守仓")
            if ta.get("bond_5y") is not None and float(ta["bond_5y"]) > 0:
                add_etf("511010", float(ta["bond_5y"]), "AI 投委会核定五年国债防守仓")
            if ta.get("cb") is not None and float(ta["cb"]) > 0:
                add_etf("511380", float(ta["cb"]), "AI 投委会核定可转债正凸性仓")
        elif as_of_day is None:
            custom_rules = FIVE_CORE_RULES
            custom_basket_key = "five"
            add_stock_sleeve(0.45, "AI 投委会尚未生成首期决议，暂按五核平衡兜底（可在 AI 投委会页一键触发）")
            add_etf("518880", 0.15, "黄金默认避险")
            add_etf("513100", 0.12, "纳指默认配置")
            add_etf("513500", 0.08, "标普默认配置")
            add_etf("511260" if "511260" in etfs else "511010", 0.20, "十年国债默认防守")
        else:
            raise SignalUnavailable(
                f"AI 投委会截至 {as_of_day.isoformat()} 暂无可用决议，冻结调仓维持现仓（绝不按空篮子清仓）。"
            )
    elif scheme_id == "core_band_rebal":
        add_stock_sleeve(
            0.45,
            "45% 固定目标主锚（仅当权重偏离超 ±5% 偏离带触发调仓）：中大盘低波(25%)+低换手现金流红利(25%)+持续红利(15%)+毛利质量低应计(20%)+F分价值(15%)",
            href="/alpha-rules#alpha-live",
        )
        add_etf("518880", 0.20, "20% 固定目标锚，黄金避险，偏离超 ±5% 触发再平衡")
        add_etf("513100", 0.075, "7.5% 固定目标锚，纳指科技出海（美股合计 15%）")
        add_etf("513500", 0.075, "7.5% 固定目标锚，标普大盘出海（美股合计 15%）")
        add_etf("511010", 0.20, "20% 固定目标锚，五年国债利率防守，偏离超 ±5% 触发再平衡")
    elif scheme_id == "erp_gravity_balanced":
        from invest.modules.research import erp_allocation

        erp_gravity = cached(
            ("alloc-erp-a2-2", day_key),
            300,
            lambda: erp_allocation.compute_erp_gravity_weights(as_of_day=as_of_day, mode="a2_2"),
        )
        row_notes = {r["code"]: r["note"] for r in erp_gravity["rows"]}
        etf_w = erp_gravity["etf_weights"]
        add_stock_sleeve(
            float(erp_gravity["stock_weight"]),
            row_notes.get("五项基本面组合", "ERP 估值重力（A2-2）动态权益核心（35%–55%）"),
            href="/alpha-rules#alpha-live",
        )
        add_etf("518880", float(etf_w["518880"]), row_notes.get("518880", "黄金避险锚（锁定 20%）"))
        add_etf("513100", float(etf_w["513100"]), row_notes.get("513100", "美股科技出海分散锚（7.5%）"))
        add_etf("513500", float(etf_w["513500"]), row_notes.get("513500", "美股大盘出海分散锚（7.5%）"))
        add_etf("511010", float(etf_w["511010"]), row_notes.get("511010", "股债跷跷板镜像吸收仓（10%–30%）"))
    elif scheme_id == "hmm_regime_adaptive":
        if not hmm_regime["weights"]:
            raise SignalUnavailable("信号日可用样本不足，不能用未来三态快照生成模拟委托")
        hw = hmm_regime["weights"]
        probs = hmm_regime["probs"]
        state_note = (
            f"当前主态：{hmm_regime['state']}（顺风 {probs['顺风态']*100:.1f}% / "
            f"均衡 {probs['均衡态']*100:.1f}% / 防守 {probs['防守态']*100:.1f}%）"
        )
        add_stock_sleeve(
            hw["A股选股"],
            f"三态 GMM 宏观概率平滑核定股票核心权重（辅助参考） · {state_note}",
            code="五项基本面组合",
            name="A股五项基本面组合",
            href="/alpha-rules",
        )
        add_etf("518880", hw["黄金"], "三态 GMM 宏观择态动态黄金防守锚")
        add_etf("513100", hw["美股"] * 0.5, "三态 GMM 宏观择态美股科技出海")
        add_etf("513500", hw["美股"] * 0.5, "三态 GMM 宏观择态美股大盘出海")
        add_etf("511010", hw["国债"], "三态 GMM 宏观择态利率债防守仓")
    elif scheme_id == "dual_core_nn_balanced":
        add_stock_sleeve(
            0.225,
            "股票核心静态一半：中大盘低波 + 低换手现金流红利 + 持续红利 + 毛利质量低应计 + F分价值",
            code="五项基本面组合",
            name="A股五项基本面组合（静态半核）",
            ann_vol=0.145,
            href="/alpha-rules#alpha-live",
            trend="已自动穿透个股清单",
            kind="five",
        )
        add_stock_sleeve(
            0.225,
            "股票核心活态一半（影子盘观察，暂不推荐实盘；单策略容量约 500 万，存在 2020 集中与微盘暴露风险）",
            code="小神经网络选股",
            name="三小神经网络选股引擎（影子盘观察）",
            ann_vol=0.224,
            href="/alpha-rules#adaptive-ml",
            trend="已自动穿透 25 只观察名单",
            kind="nn",
        )
        add_etf("518880", 0.20, "滞胀与信用避险锚")
        add_etf("513100", 0.10, "全球科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        if "511260" in etfs:
            add_etf("511260", 0.10, "长久期国债防守")
            add_etf("511010", 0.10, "中久期国债防守")
        else:
            add_etf("511010", 0.20, "国债利率防守")
    elif scheme_id == "hrp_graph_12y":
        for code, wt in sorted(hrp_live["weights"].items(), key=lambda kv: -kv[1]):
            if code == "510300":
                tag = "Ward 层次聚类 + 递归二分（A股权益簇，可替换为五项基本面组合）"
            elif code in HRP_BOND_CODES:
                tag = f"Ward 层次聚类 + 递归二分（历史 100% 触发 45% 债券上限，当前 {hrp_live['bond_total']*100:.1f}%）"
            else:
                tag = "Ward 层次聚类 + 递归二分逆方差配权（45% 债券封顶约束）"
            add_etf(code, wt, tag)
    elif scheme_id == "core_balanced":
        add_stock_sleeve(0.45, "中大盘低波(25%)+低换手现金流红利(25%)+持续红利(15%)+毛利质量低应计(20%)+F分价值(15%)")
        add_etf("518880", 0.20, "滞胀与信用避险锚")
        add_etf("513100", 0.10, "全球科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        if "511260" in etfs:
            add_etf("511260", 0.10, "长久期国债防守")
            add_etf("511010", 0.10, "中久期国债防守")
        else:
            add_etf("511010", 0.20, "国债利率防守")
    elif scheme_id == "quadrant_permanent":
        add_etf("510880", 0.25, "A股高息价值象限")
        add_etf("518880", 0.25, "黄金避险象限")
        add_etf("513100", 0.125, "美国科技象限")
        add_etf("513500", 0.125, "美国大盘象限")
        add_etf("511010", 0.25, "国债利率防守象限")
    elif scheme_id == "core_aggressive":
        add_stock_sleeve(0.55, "A股五项基本面组合选股引擎")
        add_etf("518880", 0.20, "黄金避险锚")
        add_etf("513100", 0.10, "美国科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        add_etf("511010", 0.10, "国债安全垫")
    elif scheme_id == "core_defensive_rp":
        # 实时逆波风险平价（采用五项基本面组合近 60 日真实波动率 + 迭代水漫 40% 上限）
        stock_vol60 = cached(
            ("alloc-five-core-vol60", day_key),
            600,
            lambda: _live_five_core_vol60(as_of_day),
        )
        items = [
            ("STOCK", stock_vol60),
            ("518880", max(etfs["518880"]["vol60"], 0.0018)),
            ("511010", max(etfs["511010"]["vol60"], 0.0018)),
            ("513100", max(etfs["513100"]["vol60"], 0.0018)),
            ("513030", max(etfs["513030"]["vol60"], 0.0018)),
        ]
        inv = np.array([1.0 / v for _, v in items], dtype=np.float64)
        w = _cap_weights(inv, max_weight=0.40)
        add_stock_sleeve(float(w[0]), "按60日真实滚动波动倒数动态核定风险预算", ann_vol=stock_vol60 * np.sqrt(252.0))
        add_etf("518880", float(w[1]), "逆波风险平价")
        add_etf("511010", float(w[2]), "逆波风险平价（严格迭代上限40%）")
        add_etf("513100", float(w[3]), "逆波风险平价")
        add_etf("513030", float(w[4]), "逆波风险平价")
    elif scheme_id == "ballast_alpha_max":
        # 进取复利旗舰 · Alpha-Max（0% 死债不装波管壳）：56.5% ValBoom_TieFix_Eq3 Top-20 + 20% 纳指 + 8.5% 标普 + 15% 黄金
        am_picks: list[dict] = []
        am_rebal = market["as_of"]
        am_med_mc = 862.0
        am_top_inds = ""
        am_doc = snapshot_as_of(ALPHA_MAX_LIVE_SNAPSHOT_PATH, as_of_day)
        if am_doc:
            try:
                am_rebal = str(am_doc.get("as_of_rebal_date") or am_rebal)
                raw_picks = am_doc.get("picks") or []
                mcs = [float(x.get("mcap_yi") or 0) for x in raw_picks if float(x.get("mcap_yi") or 0) > 0]
                if mcs:
                    am_med_mc = float(np.median(mcs))
                ti = [str(x.get("industry") or "") for x in (am_doc.get("top_industries_now") or [])[:5] if x.get("industry")]
                if ti:
                    am_top_inds = "、".join(ti)
                for it in raw_picks:
                    w_s = float(it.get("weight_in_sleeve") or (1.0 / max(len(raw_picks), 1)))
                    am_picks.append({
                        "code": str(it.get("code") or ""),
                        "name": str(it.get("name") or ""),
                        "industry": str(it.get("industry") or "未知"),
                        "weight": w_s,
                        "weight_in_a": w_s,
                        "sources": ["Alpha-Max·ValBoom_Eq3", str(it.get("industry") or "")],
                        "reason": (
                            f"ValBoom_Eq3 景气估值共振 Top-20 · 行业 {it.get('industry', '')} · "
                            f"总市值 {float(it.get('mcap_yi') or 0):.0f} 亿 · 综合分 {float(it.get('score') or 0):+.2f}"
                        ),
                    })
            except Exception:
                am_picks = []
        if am_picks:
            explicit_picks = am_picks
            add_stock_sleeve(
                0.565,
                f"进取复利旗舰 A 股核（0% 死债不装波管壳 · 双审整改 cap=4）：50% AI6+Strict_38F_6Kronos + 25% 四支柱 + 25% 1e-9 精确并列均秩 ValBoom_Eq3 Top-20（单行业≤4 / 20%硬顶、有效行业数 N_eff=6.25、中位市值 {am_med_mc:.0f} 亿零微盘；当期领衔行业：{am_top_inds or '大盘蓝筹'}）",
                code="Alpha-Max景气20股",
                name="A股景气估值共振 20 股（ValBoom_Eq3·单行业≤4）",
                ann_vol=0.215,
                href="/backtest",
                trend=f"冻结篮子 {am_rebal} · 单行业≤4 · 中位市值 {am_med_mc:.0f} 亿",
            )
        else:
            raise SignalUnavailable("信号时点没有可核验的 Alpha-Max 名单，暂不生成委托")
        add_etf("513100", 0.200, "全球科技成长引擎（纳斯达克 100 · QDII 合计 28.5% ≤ 30% 红线）")
        add_etf("513500", 0.085, "美股宽基压舱（标普 500 · 与纳指合计 28.5%）")
        add_etf("518880", 0.150, "黄金宏观对冲腿（无信用风险 · 替代 1.5% 长期死债）")
    elif scheme_id in ("dual_track_5050_vb4", "dual_track_7030_vb4", "dual_track_5050_v2"):
        # 确定性双轨跨轨净额轧差合单（供 /allocation、/rebalance 单次与多期 cvxpy 调仓、手机端与模拟盘统一调用）
        dt_cfg = {
            "dual_track_5050_vb4": (0.50, 0.50, True, "双轨 50/50 增强（ValBoom4防+Alpha-Max进·20股全合单）"),
            "dual_track_7030_vb4": (0.70, 0.30, True, "双轨 70/30 稳健（70% ValBoom4防+30% Alpha-Max·20股全合单）"),
            "dual_track_5050_v2":  (0.50, 0.50, False, "双轨 50/50（Dual_v2 防御与 Alpha-Max 进攻各半）"),
        }[scheme_id]
        wd_t, wa_t, use_vb4, dt_label = dt_cfg
        d_sub = compute_live_allocation("p_vm30_dual_ai_v2", capital=capital, as_of_day=as_of_day)
        a_sub = compute_live_allocation("ballast_alpha_max", capital=capital, as_of_day=as_of_day)
        if not use_vb4:
            gate_note = d_sub["gate_note"]

        # 1) 跨双轨净额合并 ETF 权重（自动抵销重合纳指/标普/黄金，零对敲）
        etf_merged: dict[str, float] = {}
        etf_tracks: dict[str, set[str]] = {}
        for tag_t, w_t, sub_obj in (("防御轨", wd_t, d_sub), ("进攻轨", wa_t, a_sub)):
            for r_e in sub_obj.get("etf_rows") or []:
                c_e = str(r_e["code"])
                w_e = float(r_e.get("weight") or 0.0) * w_t
                if w_e <= 0:
                    continue
                etf_merged[c_e] = etf_merged.get(c_e, 0.0) + w_e
                etf_tracks.setdefault(c_e, set()).add(tag_t)
        for c_e, w_e in sorted(etf_merged.items(), key=lambda kv: -kv[1]):
            trk_str = "双轨重合自动轧差" if len(etf_tracks.get(c_e, set())) > 1 else next(iter(etf_tracks.get(c_e, {"双轨"})), "双轨")
            add_etf(c_e, w_e, f"{dt_label} · {trk_str}")

        # 2) 跨双轨合并 A 股个股篮子（ValBoom4 模式 20/20 全合单；Dual_v2 模式按真实权重合并重合蓝筹）
        merged_stk_w = float(d_sub.get("stock_weight") or 0.0) * wd_t + float(a_sub.get("stock_weight") or 0.0) * wa_t
        merged_picks: list[dict] = []
        if use_vb4:
            a_pks = a_sub.get("stock_picks") or []
            a_wsum = sum(float(x.get("total_weight") or x.get("weight") or 0.0) for x in a_pks) or 1.0
            for pk in a_pks:
                w_in = float(pk.get("total_weight") or pk.get("weight") or 0.0) / a_wsum
                merged_picks.append({
                    "code": str(pk["code"]),
                    "name": str(pk["name"]),
                    "industry": str(pk.get("industry") or "未知"),
                    "weight": w_in,
                    "weight_in_a": w_in,
                    "sources": ["双轨20/20全合单", str(pk.get("industry") or "")],
                    "reason": f"{dt_label} · 两轨共用同源 ValBoom_Eq3 蓝筹（单行业≤4，省碎股拖累）",
                })
        else:
            s_acc: dict[str, dict] = {}
            for tag_t, w_t, sub_obj in (("防御Dual_v2", wd_t, d_sub), ("进攻Alpha-Max", wa_t, a_sub)):
                for pk in sub_obj.get("stock_picks") or []:
                    c_s = str(pk["code"])
                    w_tot = float(pk.get("total_weight") or 0.0) * w_t
                    if w_tot <= 0:
                        continue
                    rec = s_acc.setdefault(c_s, {
                        "code": c_s,
                        "name": str(pk["name"]),
                        "industry": str(pk.get("industry") or "未知"),
                        "w_tot": 0.0,
                        "sources": [],
                    })
                    rec["w_tot"] += w_tot
                    if tag_t not in rec["sources"]:
                        rec["sources"].append(tag_t)
            tot_s_w = sum(x["w_tot"] for x in s_acc.values()) or 1.0
            for rec in sorted(s_acc.values(), key=lambda x: -x["w_tot"]):
                w_in = rec["w_tot"] / tot_s_w
                sh_txt = "双轨重合自动轧差" if len(rec["sources"]) > 1 else rec["sources"][0]
                merged_picks.append({
                    "code": rec["code"],
                    "name": rec["name"],
                    "industry": rec["industry"],
                    "weight": w_in,
                    "weight_in_a": w_in,
                    "sources": rec["sources"],
                    "reason": f"{dt_label} · {sh_txt}",
                })
        if merged_picks and merged_stk_w > 0:
            explicit_picks = merged_picks
            add_stock_sleeve(
                merged_stk_w,
                f"{dt_label}，防御 {int(round(wd_t*100))}% + 进攻 {int(round(wa_t*100))}%，合并后共 {len(merged_picks)} 只股票{gate_note}",
                code="双轨合单蓝筹",
                name=f"双轨跨轨合单 A 股核心（{len(merged_picks)} 股）",
                ann_vol=0.175 if wd_t >= 0.5 else 0.195,
                href="/backtest",
                trend=f"防 {int(round(wd_t*100))}% / 进 {int(round(wa_t*100))}% · {'20/20全合单' if use_vb4 else '两套选股轧差'}",
            )
    elif scheme_id == "hk_connect_v2_lowbeta":
        # 零 QDII 港股通 2.0 双桶低 Beta 研究可选腿（9 只 0% 税注销回购成长 + 6 只高 FCF 红利，每手约 35 万门槛）
        hk_picks: list[dict] = []
        hk_as_of = market["as_of"]
        hk_doc = snapshot_as_of(HK_V2_LOWBETA_LIVE_SNAPSHOT_PATH, as_of_day)
        if hk_doc:
            try:
                hk_as_of = str(hk_doc.get("as_of") or hk_as_of)
                raw_top15 = hk_doc.get("top15") or []
                w_each = 1.0 / max(len(raw_top15), 1)
                for it in raw_top15:
                    tax_pct = int(round(float(it["div_tax_rate"] if it.get("div_tax_rate") is not None else 0.2) * 100))
                    hk_picks.append({
                        "code": str(it.get("code") or ""),
                        "name": str(it.get("name") or ""),
                        "industry": str(it.get("industry") or "港股通"),
                        "weight": w_each,
                        "weight_in_a": w_each,
                        "is_hk": True,
                        "target_amount": round(capital * w_each, 2),
                        "close": None,
                        "shares": None,
                        "actual_amount": 0.0,
                        "rule_label": str(it.get("bucket") or "港股通2.0双桶"),
                        "sources": [str(it.get("bucket") or "港股通2.0双桶"), f"红利税{tax_pct}%"],
                        "reason": (
                            f"港股通2.0 {it.get('bucket', '')} · 税后ATSY {float(it.get('atsy_net_pct') or 0):.2f}% · "
                            f"Beta {float(it.get('beta_sym') or 0):.2f} · 市值 {float(it.get('mcap_hkd_yi') or 0):.0f}亿港元（零QDII额度）"
                        ),
                    })
            except Exception:
                hk_picks = []
        add_stock_sleeve(
            1.0,
            f"零 QDII 港股通 2.0 双桶低 Beta 15 股（{hk_as_of}：9 免税注销回购成长 + 6 高 FCF 红利 + 15% 低 Beta；15 股每手实盘门槛约 35 万元，建议作跨市场分散腿）",
            code="港股通2.0低Beta15股",
            name="港股通 2.0 双桶低 Beta（零 QDII 研究腿）",
            ann_vol=0.140,
            href="/backtest",
            trend=f"冻结篮子 {hk_as_of} · 零 QDII · 门槛约 35 万",
        )
        if not hk_picks:
            raise SignalUnavailable("信号日没有可用的港股通冻结名单")
        explicit_picks = hk_picks
    elif scheme_id == "global_rp_trend":
        grp_order = ("CN_EQ", "GL_EQ", "GOLD", "COMM", "BOND", "CB")
        grp_vols, grp_members = {}, {}
        for grp in grp_order:
            members = [c for c, info in etfs.items() if c in GLOBAL_ETF_CODES and info["group"] == grp]
            if not members:
                continue
            inv = np.array([1.0 / max(etfs[c]["vol60"], 0.0018) for c in members])
            inv = inv / inv.sum()
            grp_vols[grp] = max(float(sum(w_i * etfs[c]["vol60"] for c, w_i in zip(members, inv))), 0.0022)
            grp_members[grp] = list(zip(members, inv))
        g_inv = {g: 1.0 / v for g, v in grp_vols.items()}
        s_inv = sum(g_inv.values())
        g_w = {g: v / s_inv for g, v in g_inv.items()}
        if g_w.get("BOND", 0.0) > 0.35:
            ex = g_w["BOND"] - 0.35
            g_w["BOND"] = 0.35
            rest = [g for g in g_w if g != "BOND"]
            s_r = sum(g_w[g] for g in rest)
            for g in rest:
                g_w[g] += ex * (g_w[g] / s_r)
        raw_w = {}
        safe_extra = 0.0
        for g, gw in g_w.items():
            for c, w_i in grp_members[g]:
                bw = gw * float(w_i)
                if g in ("BOND", "GOLD"):
                    raw_w[c] = raw_w.get(c, 0.0) + bw
                else:
                    mult = 1.0 if etfs[c]["above_ma120"] else 0.55
                    raw_w[c] = raw_w.get(c, 0.0) + bw * mult
                    safe_extra += bw * (1.0 - mult)
        bonds = [c for c, _ in grp_members.get("BOND", [])]
        golds = [c for c, _ in grp_members.get("GOLD", [])]
        for c in bonds:
            raw_w[c] = raw_w.get(c, 0.0) + safe_extra * 0.70 / len(bonds)
        for c in golds:
            raw_w[c] = raw_w.get(c, 0.0) + safe_extra * 0.30 / len(golds)
        tot = sum(raw_w.values()) or 1.0
        for c, wt in sorted(raw_w.items(), key=lambda kv: -kv[1]):
            tag = "趋势正常" if etfs[c]["above_ma120"] else "破120日线温和减仓"
            if etfs[c]["group"] in ("BOND", "GOLD"):
                tag = "避险与再平衡底座"
            add_etf(c, wt / tot, tag)

    rows.sort(key=lambda r: -r["weight"])
    etf_rows = [r for r in rows if not r["is_stock_sleeve"]]
    stock_picks, stock_as_of, nn_available, nn_unavailable_reason = _penetrate_stock_picks(
        five_weight,
        nn_weight,
        capital,
        as_of_day=as_of_day,
        custom_rules=custom_rules,
        custom_basket_key=custom_basket_key,
        explicit_picks=explicit_picks,
    )
    if nn_weight > 0 and not nn_available:
        for r in rows:
            if r.get("is_stock_sleeve") and "神经" in str(r.get("name", "")):
                r["trend"] = "无可用历史神经篮子"
                r["note"] = nn_unavailable_reason or "历史神经篮子不可用"
    execution_summary = summarize_lots(capital, etf_rows, stock_picks, stock_as_of, market["as_of"], five_weight + nn_weight)

    tax_cliff_advisory = {
        "policy_ref": "财税〔2015〕101号（个人差异化红利税 FIFO）",
        "bracket_30d": "持股 ≤30 天卖出补扣 20% 红利税（Ballast 季频三相位实盘实测 11.4 年 20% 罚税为 0 元）",
        "bracket_365d": "持股 31–365 天扣 10%，满 366 天全免 0%；对持仓满 290–365 天且当年累收股息 ≥1.5% 的蓝筹，延后越过第 366 天再卖可全额追回税损（300W 账户 11.4 年实测追回 100% 税损至 0.00pp）",
        "hk_tax_note": "港股通收息扣 20%（H股）/ 28%（红筹），但注销式回购为 0% 税，故港股通 2.0 优先选 0% 税回购成长龙头",
    }

    stock_weight = five_weight + (nn_weight if nn_available else 0.0)
    equity_note = None
    if scheme_id in ("dual_track_5050_v2", DEFAULT_SCHEME):
        us_weight = sum(item["weight"] for item in etf_rows if item["group"] == "GL_EQ")
        domestic = stock_weight + sum(item["weight"] for item in etf_rows if item["group"] == "CN_EQ")
        equity = domestic + us_weight
        equity_note = (
            f"截至 {market['as_of']}，模型目标中 A 股占 {domestic:.2%}，海外股票占 {us_weight:.2%}，合计 {equity:.2%}。"
            f"若两者按人民币计价同时下跌 10%，其他资产不变，组合约跌 {equity * .1:.2%}。"
            "按调仓前的模型目标估算，未使用个人持仓。"
        )
    return {
        "scheme_id": scheme_id,
        "scheme": scheme,
        "rotation_choices": fund_portfolios.ROTATION_CHOICES if scheme_id in (DEFAULT_SCHEME, "fund_public_core") or scheme_id in fund_portfolios.ROTATIONS or scheme_id in fund_portfolios.R124_OBS else [],
        "mainline_choices": fund_portfolios.MAINLINE_CHOICES if scheme_id in (DEFAULT_SCHEME, "fund_public_core") or scheme_id in fund_portfolios.MAINLINE_OBS else [],
        "v2_family_choices": fund_portfolios.V2_FAMILY_CHOICES if scheme_id in (DEFAULT_SCHEME, "fund_public_core") or scheme_id in fund_portfolios.V2_FAMILY_OBS else [],
        "default_reason": fund_portfolios.default_reason(scheme_id, capital) if scheme_id == DEFAULT_SCHEME and as_of_day is None else None,
        "fund_choices": fund_choices,
        "equity_note": equity_note,
        "as_of": market["as_of"],
        "gate_note": gate_note,
        "capital": capital,
        "rows": rows,
        "etf_rows": etf_rows,
        "stock_picks": stock_picks,
        "stock_weight": stock_weight,
        "has_nn_sleeve": nn_weight > 0,
        "nn_available": nn_available,
        "nn_unavailable_reason": nn_unavailable_reason,
        "execution_summary": execution_summary,
        "tax_cliff_advisory": tax_cliff_advisory,
        "all_schemes": catalog,
        "clean_metrics_meta": clean_meta,
        "etf_count": len(etfs),
        "risk_gauge": risk_gauge,
        "hmm_regime": hmm_regime,
        "erp_gravity": erp_gravity,
        "vm_diag": vm_diag,
        "ai_decision_meta": ai_decision_meta,
        "hrp_summary": {
            "as_of": hrp_live["as_of"],
            "window_days": hrp_live["window_days"],
            "bond_total": hrp_live["bond_total"],
            "cluster_order": hrp_live["cluster_order"],
        },
    }
