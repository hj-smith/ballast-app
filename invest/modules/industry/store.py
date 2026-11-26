"""行业与产业链数据仓库（IND-1），落地调研 D §6.1 的表结构。

口径纪律（调研 D §1.7，写死在表结构里）：
1. 带 value 的数值必须带 source；缺值写 NULL，绝不填 0。
2. 同一指标多口径并列：`ind_score`、`ind_prosperity_metric` 的主键都带 basis 与 as_of，
   "国产化率 2%（存量金额）/ 15%（验证品类数）"可以同时存在、互不覆盖。
3. 二手来源只做检索线索：进打分的数在 source 里写明"二手/待核验"，页面同时显示。
4. `ind_edge.cost_share` 是价值量递推的唯一输入；拿不到就 `share_basis='缺'`，
   递推时跳过并记缺口，不用 0 或 1 顶替。
5. 一家公司横跨多个环节时，只挂主环节（`primary_node=1`），标"分摊不可用"，
   不按想象的比例拆收入。

表都在 `数据/业务.sqlite`（BUSINESS_DB），不加 Neo4j、不加新服务：产业链规模在 10⁴ 条边量级，
SQLite 的递归/迭代足够（调研 D §6.1）。
"""
from __future__ import annotations

import csv
import io
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from invest.platform.runtime.paths import BUSINESS_DB

BJ = timezone(timedelta(hours=8))


def now_text() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


SCHEMA = """
CREATE TABLE IF NOT EXISTS ind_industry (
    industry_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    note        TEXT,
    source      TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ind_node (
    node_id      TEXT PRIMARY KEY,
    industry_id  TEXT NOT NULL,
    name         TEXT NOT NULL,
    tier         TEXT,
    depth        INTEGER NOT NULL,
    status       TEXT,
    status_as_of TEXT,
    note         TEXT,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ind_node_industry ON ind_node(industry_id, depth);
CREATE TABLE IF NOT EXISTS ind_edge (
    src         TEXT NOT NULL,
    dst         TEXT NOT NULL,
    edge_type   TEXT NOT NULL,
    cost_share  REAL,
    share_basis TEXT,
    as_of       TEXT,
    source      TEXT,
    conf        TEXT,
    PRIMARY KEY (src, dst, edge_type)
);
CREATE TABLE IF NOT EXISTS ind_company (
    code           TEXT NOT NULL,
    node_id        TEXT NOT NULL,
    revenue_share  REAL,
    basis          TEXT,
    as_of          TEXT,
    source         TEXT,
    primary_node   INTEGER NOT NULL DEFAULT 1,
    note           TEXT,
    PRIMARY KEY (code, node_id)
);
CREATE TABLE IF NOT EXISTS ind_score (
    node_id TEXT NOT NULL,
    dim     TEXT NOT NULL,
    value   REAL,
    basis   TEXT NOT NULL,
    source  TEXT,
    conf    TEXT,
    as_of   TEXT,
    PRIMARY KEY (node_id, dim, basis)
);
CREATE TABLE IF NOT EXISTS ind_link (
    code              TEXT NOT NULL,
    counterparty_code TEXT NOT NULL DEFAULT '',
    counterparty_name TEXT NOT NULL,
    relation          TEXT NOT NULL,
    ratio             REAL,
    period            TEXT NOT NULL,
    source            TEXT,
    created_at        TEXT NOT NULL,
    PRIMARY KEY (code, counterparty_code, relation, period)
);
CREATE TABLE IF NOT EXISTS ind_theme (
    theme_id   TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    note       TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ind_theme_member (
    theme_id TEXT NOT NULL,
    code     TEXT NOT NULL,
    source   TEXT,
    PRIMARY KEY (theme_id, code)
);
CREATE TABLE IF NOT EXISTS ind_prosperity_metric (
    metric_name TEXT NOT NULL,
    industry    TEXT NOT NULL,
    basis       TEXT NOT NULL,
    unit        TEXT,
    as_of       TEXT NOT NULL,
    value       REAL,
    source      TEXT,
    note        TEXT,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (metric_name, industry, basis, as_of)
);
CREATE TABLE IF NOT EXISTS etf_holding_snapshot (
    code         TEXT NOT NULL,
    holding_code TEXT NOT NULL,
    holding_name TEXT,
    weight       REAL,
    as_of        TEXT NOT NULL,
    source       TEXT,
    PRIMARY KEY (code, holding_code, as_of)
);
CREATE TABLE IF NOT EXISTS etf_share_flow (
    code       TEXT NOT NULL,
    as_of      TEXT NOT NULL,
    shares     REAL,
    net_amount REAL,
    nav        REAL,
    source     TEXT,
    note       TEXT,
    PRIMARY KEY (code, as_of)
);
CREATE TABLE IF NOT EXISTS etf_nav (
    code     TEXT NOT NULL,
    as_of    TEXT NOT NULL,
    unit_nav REAL,
    iopv     REAL,
    source   TEXT,
    nav_chg  REAL,
    PRIMARY KEY (code, as_of)
);
CREATE TABLE IF NOT EXISTS etf_fee (
    code        TEXT PRIMARY KEY,
    index_code  TEXT,
    mgmt_fee    REAL,
    custody_fee REAL,
    source      TEXT,
    as_of       TEXT,
    note        TEXT
);
CREATE TABLE IF NOT EXISTS cb_monitor (
    code                 TEXT PRIMARY KEY,
    name                 TEXT,
    price                REAL,
    conv_premium         REAL,
    double_low           REAL,
    conv_price           REAL,
    stock_price          REAL,
    redeem_trigger_count INTEGER,
    redeem_status        TEXT,
    revision_status      TEXT,
    as_of                TEXT,
    source               TEXT,
    note                 TEXT
);
"""

# ---------------------------------------------------------------- 预置：5 条中国核心高价值产业链
SEED_INDUSTRY = dict(
    industry_id="photoresist", name="半导体光刻胶与国产设备",
    note="上游树脂/光引发剂/单体/溶剂 → 中游光刻胶与国产刻蚀/薄膜/CMP/量测设备 → 下游晶圆代工。",
    source="调研D《行业与产业链研究》§7 示范行业 + 国产半导体设备扩充",
)

# (node_id, 名称, tier, depth, status, 备注)
SEED_NODES = [
    ("pr-foundry", "晶圆代工（终端）", "downstream", 0, "能用不能打",
     "终端按 100 元归一，资本开支驱动上游设备与材料放量，先进制程仍受光刻机与高阶材料制约。"),
    ("pr-arf", "ArF 光刻胶（193nm）", "midstream", 1, "卡死",
     "国产化率口径有争议：存量金额约 2%、已通过验证品类数约 15%，两个口径并列存 ind_score。"),
    ("pr-krf", "KrF 光刻胶（248nm）", "midstream", 1, "能用不能打", "已批量供货，高端配方仍依赖进口。"),
    ("pr-i", "i线 / G线光刻胶", "midstream", 1, "真替代", "国产化程度最高的一档，价格竞争激烈。"),
    ("pr-euv", "EUV 光刻胶（13.5nm）", "midstream", 1, "卡死", "国内无量产，A 股没有可映射公司（缺口）。"),
    ("pr-etch", "刻蚀与薄膜沉积设备", "midstream", 1, "能用不能打",
     "半导体设备价值量占比最高的核心环节之一，国产介质/硅刻蚀与 PECVD 加速放量。"),
    ("pr-cmp", "CMP 抛光 / 涂胶显影 / 量检测设备", "midstream", 1, "卡死",
     "前道量检测与高端涂胶显影国产化率低，技术壁垒与毛利率双高。"),
    ("pr-resin", "光刻胶树脂（酚醛/丙烯酸酯）", "upstream", 2, "能用不能打", "高纯度窄分布树脂依赖进口。"),
    ("pr-pag", "光引发剂 / 光敏剂（PAG）", "upstream", 2, "能用不能打", "单体与 PAG 是向上追一层的卡点。"),
    ("pr-monomer", "光刻胶单体", "upstream", 2, "能用不能打", "高纯单体出口与进口双向流动。"),
    ("pr-solvent", "电子级溶剂（PGMEA 等）", "upstream", 2, "能用不能打", "电子级纯度门槛高，国产替代推进中。"),
]

# (代码, 环节, 备注)；一家公司只挂主环节（主营构成未取得，分摊不可用）
SEED_COMPANIES = [
    ("688981", "pr-foundry", "晶圆代工龙头，设备与材料核心终端客户。"),
    ("688347", "pr-foundry", "特色工艺晶圆代工。"),
    ("300346", "pr-arf", "ArF/KrF 光刻胶 + 前驱体 + 特气，只挂主环节光刻胶。"),
    ("603650", "pr-arf", "KrF/ArF 光刻胶平台，参股北京科华。"),
    ("603306", "pr-arf", "参股徐州博康（ArF 单体与光刻胶）。"),
    ("300236", "pr-arf", "ArF/KrF 光刻胶与电镀液。"),
    ("300655", "pr-krf", "i线/KrF 光刻胶与超净高纯试剂。"),
    ("002371", "pr-etch", "国产半导体设备平台龙头（刻蚀/PVD/CVD/氧化扩散）。"),
    ("688012", "pr-etch", "电容/电感等离子体刻蚀机全球一线。"),
    ("688072", "pr-etch", "国产 PECVD / ALD / SACVD 薄膜沉积龙头。"),
    ("688120", "pr-cmp", "国产 CMP 化学机械抛光设备龙头。"),
    ("688037", "pr-cmp", "前道涂胶显影设备（Track）国产破局者。"),
    ("688361", "pr-cmp", "半导体前道明/暗场量检测设备龙头。"),
    ("605589", "pr-resin", "电子级树脂（酚醛/环氧）。"),
    ("300429", "pr-pag", "光引发剂（PAG）与光刻胶专用化学品。"),
    ("300637", "pr-pag", "光引发剂系列。"),
    ("688550", "pr-monomer", "光刻胶单体与 OLED 材料。"),
    ("002643", "pr-monomer", "液晶与光刻胶单体材料。"),
    ("603026", "pr-solvent", "电子级溶剂（DMC 等）。"),
]

SEED_EDGE_SOURCE = "成本占比未取得（招股书/年报『营业成本构成』待录），按调研D §1.2 记缺口不填 0"
SEED_EDGES = [
    ("pr-resin", "pr-arf"), ("pr-resin", "pr-krf"), ("pr-resin", "pr-i"),
    ("pr-pag", "pr-arf"), ("pr-pag", "pr-krf"), ("pr-pag", "pr-i"),
    ("pr-monomer", "pr-arf"), ("pr-monomer", "pr-krf"), ("pr-monomer", "pr-i"),
    ("pr-solvent", "pr-arf"), ("pr-solvent", "pr-krf"), ("pr-solvent", "pr-i"),
    ("pr-arf", "pr-foundry"), ("pr-krf", "pr-foundry"), ("pr-i", "pr-foundry"),
    ("pr-euv", "pr-foundry"), ("pr-etch", "pr-foundry"), ("pr-cmp", "pr-foundry"),
]

# 六维打分（0-1）：示范值，权重未校准，来源标二手（调研 D §1.5 明确要求这么标）
SEED_SCORE_SOURCE = "调研D §1.5 六维打分卡示范值（二手线索，待一手核验；权重 0.30/0.25/0.20/0.15/0.10 未校准）"
SEED_SCORES = {
    # node: (S 供给集中度, G 国产化缺口, D 替代难度, R 需求刚性, X 地缘暴露)
    "pr-arf": (0.90, 0.85, 0.90, 0.80, 0.85),
    "pr-krf": (0.75, 0.60, 0.80, 0.75, 0.70),
    "pr-i": (0.55, 0.30, 0.60, 0.65, 0.45),
    "pr-euv": (0.98, 1.00, 0.98, 0.70, 0.95),
    "pr-etch": (0.82, 0.65, 0.88, 0.92, 0.88),
    "pr-cmp": (0.88, 0.80, 0.90, 0.85, 0.85),
    "pr-resin": (0.70, 0.65, 0.70, 0.65, 0.60),
    "pr-pag": (0.85, 0.80, 0.75, 0.70, 0.80),
    "pr-monomer": (0.80, 0.70, 0.75, 0.60, 0.75),
    "pr-solvent": (0.60, 0.55, 0.50, 0.55, 0.50),
    "pr-foundry": (0.80, 0.30, 0.85, 0.95, 0.60),
}
SCORE_BASIS = "示范口径（CR3 全球份额/国产化率/认证周期/成本占比/进口来源，逐项待补一手来源）"

# 其余 4 条中国核心高价值产业链（全部映射真实在市 A 股代码）
EXTRA_CHAINS = [
    {
        "industry": dict(
            industry_id="ai_compute",
            name="AI 算力服务器与光模块",
            note="上游算力芯片/高速PCB/光芯片 → 中游 800G/1.6T 光模块与液冷电源 → 下游 AI 服务器整机与集群。利润高度集中在上游算力芯片、高端光芯片与高速光模块。",
            source="核心高价值产业链预置（全球 AI 算力资本开支 + 国产替代双主线）",
        ),
        "nodes": [
            ("ai-server", "AI 服务器整机与算力集群（终端）", "downstream", 0, "真替代",
             "整机出货量大但毛利率偏薄（约 8%–12%），议价权受上游 GPU 与北美/国内云厂双向挤压。"),
            ("ai-optical", "800G / 1.6T 高速光模块与光引擎", "midstream", 1, "真替代",
             "中国厂商占据全球 60%+ 市场份额，是 AI 基础设施中利润兑现最快、ROE 最高的出海明珠。"),
            ("ai-cooling", "液冷散热与高密电源", "midstream", 1, "能用不能打",
             "单机柜功率跃升至 100kW+ 后液冷成为刚需，冷板/CDU/快接头渗透率快速抬升。"),
            ("ai-chip", "AI 算力芯片（GPU / DCU / ASIC）", "upstream", 2, "卡死",
             "全链最高利润池与最强卡脖子环节：海外先进制程与 HBM 封锁下，国产算力芯片承担自主可控核心。"),
            ("ai-laser", "高速光芯片（EML / CW 激光器）", "upstream", 2, "卡死",
             "100G/200G EML 光芯片长期由美日厂商主导，国产突破后毛利率可达 45%–60%。"),
            ("ai-pcb", "高速高频 PCB 与覆铜板", "upstream", 2, "真替代",
             "AI 服务器 UB/OAM 板层数跃升至 20 层+，高端 M8/M9 材料与工艺壁垒显著抬升毛利率。"),
        ],
        "companies": [
            ("601138", "ai-server", "全球 AI 服务器 ODM 核心龙头。"),
            ("000977", "ai-server", "国内 AI 服务器整机出货领先。"),
            ("603019", "ai-server", "国产液冷服务器与算力基础设施龙头。"),
            ("300308", "ai-optical", "全球 800G/1.6T 高速光模块绝对龙头。"),
            ("300502", "ai-optical", "北美高速光模块核心供应商，净利率业内领先。"),
            ("300394", "ai-optical", "高速光引擎与光器件一站式平台。"),
            ("002281", "ai-optical", "国内数通与电信光模块/光芯片垂直一体龙头。"),
            ("002837", "ai-cooling", "数据中心全链条液冷温控核心厂商。"),
            ("688256", "ai-chip", "国产云端 AI 训练与推理芯片代表。"),
            ("688041", "ai-chip", "国产高端 CPU 与 DCU 协处理器龙头。"),
            ("688498", "ai-laser", "国产高速 DFB/EML/CW 光芯片稀缺标的。"),
            ("002463", "ai-pcb", "北美 AI 服务器与 800G 交换机高层 PCB 龙头。"),
            ("300476", "ai-pcb", "高阶 HDI 与 AI 算力板核心供应商。"),
            ("600183", "ai-pcb", "高频高速覆铜板国产龙头。"),
        ],
        "edges": [
            ("ai-chip", "ai-server"), ("ai-pcb", "ai-server"), ("ai-cooling", "ai-server"),
            ("ai-laser", "ai-optical"), ("ai-pcb", "ai-optical"), ("ai-optical", "ai-server"),
        ],
        "scores": {
            "ai-chip": (0.95, 0.85, 0.95, 0.98, 0.95),
            "ai-laser": (0.88, 0.82, 0.85, 0.88, 0.80),
            "ai-pcb": (0.68, 0.35, 0.65, 0.82, 0.45),
            "ai-optical": (0.76, 0.20, 0.72, 0.90, 0.65),
            "ai-cooling": (0.65, 0.35, 0.62, 0.82, 0.35),
            "ai-server": (0.70, 0.25, 0.55, 0.92, 0.55),
        },
    },
    {
        "industry": dict(
            industry_id="power_grid",
            name="电力电网与特高压/储能",
            note="上游特高压一次设备与储能电芯 → 中游电网智能调度/二次设备与储能逆变器（PCS） → 下游清洁能源发电消纳。利润集中于二次控制保护、高端变压器出海与头部电芯/PCS。",
            source="核心高价值产业链预置（新型电力系统 + 全球电网更新周期）",
        ),
        "nodes": [
            ("pg-utility", "清洁能源发电与电网消纳（终端）", "downstream", 0, "真替代",
             "风光装机占比持续提升倒逼特高压跨区外送与储能调峰资本开支，基荷水核电现金流稳健。"),
            ("pg-dispatch", "电网二次设备与智能调度自动化", "midstream", 1, "真替代",
             "电网最核心利润池：调度系统、继电保护与柔性直流控保壁垒极高，格局高度集中、毛利稳健。"),
            ("pg-pcs", "储能逆变器（PCS）与系统集成", "midstream", 1, "真替代",
             "海外大储与工商储毛利率显著高于国内，头部厂商凭借渠道与构网型技术赚取超额利润。"),
            ("pg-switch", "特高压变压器 / 换流阀 / GIS 开关", "upstream", 2, "真替代",
             "特高压直流/交流核心一次设备，国内核准加速叠加欧美电网老化替换潮，出海弹性显著。"),
            ("pg-cell", "储能电芯与电池系统", "upstream", 2, "真替代",
             "中国供应链具全球绝对成本与技术优势，行业出清后头部龙头凭借良率与海外认证维持高 ROE。"),
        ],
        "companies": [
            ("600900", "pg-utility", "全球最大水电龙头，清洁能源消纳与高股息标杆。"),
            ("601985", "pg-utility", "国内核电运营双寡头之一，基荷电源稳定增长。"),
            ("600406", "pg-dispatch", "电网二次设备与特高压直流控保绝对龙头。"),
            ("002028", "pg-dispatch", "民企输配电设备与海外变电总包领军者。"),
            ("000400", "pg-dispatch", "特高压换流阀与智能配网核心央企平台。"),
            ("601877", "pg-dispatch", "低压电器与户用光伏/电网配套龙头。"),
            ("300274", "pg-pcs", "全球光伏与大型储能逆变器及系统集成绝对龙头。"),
            ("688390", "pg-pcs", "户用与工商业储能逆变器出海代表。"),
            ("600089", "pg-switch", "特高压变压器全球产能龙头。"),
            ("601179", "pg-switch", "特高压换流变、GIS 开关核心国家队。"),
            ("600312", "pg-switch", "超特高压高压开关（GIS）核心龙头。"),
            ("300750", "pg-cell", "全球动力与储能电芯绝对霸主，规模与技术壁垒深厚。"),
            ("002594", "pg-cell", "新能源整车与刀片储能电池垂直一体化龙头。"),
        ],
        "edges": [
            ("pg-switch", "pg-dispatch"), ("pg-cell", "pg-pcs"),
            ("pg-dispatch", "pg-utility"), ("pg-pcs", "pg-utility"), ("pg-switch", "pg-utility"),
        ],
        "scores": {
            "pg-dispatch": (0.85, 0.15, 0.85, 0.95, 0.20),
            "pg-switch": (0.78, 0.25, 0.78, 0.90, 0.30),
            "pg-pcs": (0.72, 0.15, 0.68, 0.85, 0.55),
            "pg-cell": (0.80, 0.10, 0.75, 0.88, 0.60),
            "pg-utility": (0.75, 0.10, 0.70, 0.95, 0.15),
        },
    },
    {
        "industry": dict(
            industry_id="biopharma_cxo",
            name="创新药与 CXO",
            note="上游高端生命科学仪器与 CXO/CDMO 卖水人 → 中游临床 CRO 与原研出海 Biotech → 下游综合创新药企与医院终端。真利润池在具有全球 FIC/BIC 分子专利的创新药与高粘性 CDMO。",
            source="核心高价值产业链预置（全球 License-out 出海 + 高端医疗器械国产替代）",
        ),
        "nodes": [
            ("bio-pharma", "综合创新药企与商业化终端", "downstream", 0, "能用不能打",
             "具备全球临床推进与商业化放量能力的 Big Pharma，通过新品放量与海外授权重构估值。"),
            ("bio-biotech", "原研 Biotech（ADC / 双抗 / 肿瘤出海）", "midstream", 1, "能用不能打",
             "研发壁垒与失败风险双高，跑通海外 FDA 获批或大额 BD License-out 后享有 75%–85% 专利高毛利。"),
            ("bio-cro", "临床 CRO 与注册服务", "midstream", 1, "真替代",
             "绑定国内与多中心临床管线景气度，随投融资周期与创新药临床开工率共振。"),
            ("bio-cdmo", "临床前 CXO 与商业化 CDMO", "upstream", 2, "真替代",
             "中国工程师红利打造的全球产能枢纽（小分子/多肽/ADC），利润率高但面临地缘法案扰动。"),
            ("bio-equip", "高端医疗影像与生命科学仪器", "upstream", 2, "能用不能打",
             "超高端 CT/MR/内镜/测序仪曾高度依赖外资，国产龙头已步入高端突破与全球化放量阶段。"),
        ],
        "companies": [
            ("600276", "bio-pharma", "国内创新药综合龙头，肿瘤/自免/代谢管线密集出海。"),
            ("600196", "bio-pharma", "创新药、生物类似药与医疗器械综合平台。"),
            ("000661", "bio-pharma", "生长激素与生物制药核心厂商。"),
            ("688235", "bio-biotech", "国产创新药全球化商业兑现标杆（泽布替尼等）。"),
            ("688506", "bio-biotech", "双抗 ADC 出海重磅 BD 标杆。"),
            ("688180", "bio-biotech", "PD-1 获 FDA 批准出海的本土原研药企。"),
            ("300347", "bio-cro", "国内临床 CRO 龙头。"),
            ("603259", "bio-cdmo", "全球一体化 CRDMO 龙头（TIDES 多肽管线高速放量）。"),
            ("300759", "bio-cdmo", "实验室化学与小分子/大分子一体化 CXO 龙头。"),
            ("002821", "bio-cdmo", "小分子与多肽 CDMO 商业化生产领军者。"),
            ("300760", "bio-equip", "国内医疗器械与生命信息/IVD 绝对龙头。"),
            ("688271", "bio-equip", "国产高端医学影像设备（CT/MR/PET-CT）破局龙头。"),
        ],
        "edges": [
            ("bio-cdmo", "bio-biotech"), ("bio-cdmo", "bio-pharma"),
            ("bio-equip", "bio-cdmo"), ("bio-equip", "bio-pharma"),
            ("bio-cro", "bio-biotech"), ("bio-cro", "bio-pharma"),
            ("bio-biotech", "bio-pharma"),
        ],
        "scores": {
            "bio-biotech": (0.82, 0.65, 0.92, 0.90, 0.68),
            "bio-equip": (0.84, 0.60, 0.85, 0.88, 0.62),
            "bio-cdmo": (0.78, 0.25, 0.78, 0.85, 0.82),
            "bio-cro": (0.68, 0.20, 0.65, 0.80, 0.45),
            "bio-pharma": (0.72, 0.45, 0.78, 0.92, 0.40),
        },
    },
    {
        "industry": dict(
            industry_id="soe_dividend",
            name="高股息央国企能源与通信公用事业",
            note="上游高分红煤炭与油气资源 → 中游水电/核电基荷电源与核心交通干线 → 下游三大电信运营商。核心价值在于极低资本开支期的自由现金流与类债高股息，是低利率时代的压舱石。",
            source="核心高价值产业链预置（低利率周期 + 央国企市值管理与分红率提升）",
        ),
        "nodes": [
            ("soe-telecom", "三大电信运营商（网络与算力基础设施终端）", "downstream", 0, "真替代",
             "5G 资本开支见顶回落，折旧摊销步入下行周期，分红派息率向 70%+ 靠拢且叠加云与算力增量。"),
            ("soe-power", "水电 / 核电基荷电源", "midstream", 1, "真替代",
             "独占稀缺流域与核电牌照，折旧期满后毛利率与自由现金流极高，堪称 A 股永续通胀挂钩债券。"),
            ("soe-infra", "核心干线铁路与远洋航运", "midstream", 1, "真替代",
             "西煤东运重载干线与全球集运龙头，在手现金充沛、高分红特征鲜明。"),
            ("soe-coal", "动力煤与长协煤资源龙头", "upstream", 2, "真替代",
             "国内能源安全底座，长协机制平滑煤价波动，头部煤企资本开支低、股息率常年居全市场前列。"),
            ("soe-oil", "海上与陆上油气资源开采", "upstream", 2, "真替代",
             "低桶油完全成本铸就高安全边际，叠加央企分红考核与估值重塑。"),
        ],
        "companies": [
            ("600941", "soe-telecom", "全球最大电信运营商，分红率超 70% 的现金牛。"),
            ("601728", "soe-telecom", "天翼云与算力网络双驱动的高股息运营商。"),
            ("600050", "soe-telecom", "混改标杆，算网数智与稳健派息兼备。"),
            ("600900", "soe-power", "坐拥六座巨型梯级水电站，现金流永续标杆。"),
            ("601985", "soe-power", "国内核电运营龙头，新机组核准贡献长期增量。"),
            ("003816", "soe-power", "国内装机规模最大的纯核电运营商。"),
            ("601006", "soe-infra", "西煤东运核心干线铁路，高股息防御标杆。"),
            ("601919", "soe-infra", "全球头部集装箱航运与港口巨头，在手净现金丰厚。"),
            ("601088", "soe-coal", "煤电运一体化央企巨擘，A 股红利绝对核心。"),
            ("601225", "soe-coal", "优质动力煤高分红龙头，吨煤成本业内领先。"),
            ("600938", "soe-oil", "全球低成本海上油气开采龙头，高分红高 ROE。"),
            ("601857", "soe-oil", "国内最大油气生产与天然气基础设施巨头。"),
            ("600028", "soe-oil", "炼化与成品油终端渠道龙头，高股息低 PB。"),
        ],
        "edges": [
            ("soe-coal", "soe-infra"), ("soe-coal", "soe-power"),
            ("soe-oil", "soe-infra"), ("soe-power", "soe-telecom"),
            ("soe-infra", "soe-telecom"),
        ],
        "scores": {
            "soe-power": (0.90, 0.05, 0.92, 0.98, 0.10),
            "soe-telecom": (0.95, 0.05, 0.90, 0.96, 0.18),
            "soe-coal": (0.78, 0.10, 0.80, 0.92, 0.25),
            "soe-oil": (0.85, 0.45, 0.82, 0.94, 0.65),
            "soe-infra": (0.82, 0.08, 0.78, 0.88, 0.35),
        },
    },
]

# 题材池（代码均在本机 securities 主数据里核过）
SEED_THEMES = {
    "AI算力": ("算力硬件链：光模块、PCB、服务器、国产算力芯片。",
               ["300308", "300502", "300394", "601138", "000977", "002463", "002281", "688256", "688041", "603019"]),
    "光刻胶": ("半导体材料国产替代。", ["300346", "603650", "300655", "300236", "300429", "688550", "002643"]),
    "高股息银行": ("高分红、低估值的大型银行。",
                    ["601398", "601939", "601288", "601988", "600036", "601166", "601328", "600016"]),
    "红利央企": ("现金流稳定的央企红利资产。",
                 ["601088", "600028", "601857", "600900", "601006", "600941", "601390", "601668"]),
    "新能源": ("锂电、光伏、储能。",
               ["300750", "002594", "601012", "002460", "300274", "002129", "600438", "601865"]),
}
SEED_THEME_SOURCE = "人工预置（调研常用题材池），成分股可在页面维护"

# 预置 ETF 前十大重仓：天天基金 fund.eastmoney.com/<code>.html 股票持仓，报告期 2026Q3，
# 抓取于 2026-11-19；接口 FundMNInverstPosition 复核一致。
SEED_HOLDINGS_AS_OF = "2026-09-30"
SEED_HOLDINGS = {
    "510300": [("300308", "中际旭创", 3.56), ("600519", "贵州茅台", 3.09), ("300750", "宁德时代", 3.03),
               ("601318", "中国平安", 2.23), ("300502", "新易盛", 2.13), ("600036", "招商银行", 2.01),
               ("601899", "紫金矿业", 1.93), ("603259", "药明康德", 1.63), ("000333", "美的集团", 1.53),
               ("600900", "长江电力", 1.37)],
    "510500": [("688498", "源杰科技", 1.66), ("300604", "长川科技", 1.09), ("688120", "华海清科", 0.92),
               ("688347", "华虹宏力", 0.89), ("300857", "协创数据", 0.88), ("688361", "中科飞测", 0.87),
               ("002281", "光迅科技", 0.83), ("002436", "兴森科技", 0.72), ("688002", "睿创微纳", 0.69),
               ("002008", "大族激光", 0.68)],
    "512890": [("601009", "南京银行", 2.97), ("601229", "上海银行", 2.89), ("000001", "平安银行", 2.78),
               ("601857", "中国石油", 2.68), ("601838", "成都银行", 2.58), ("600919", "江苏银行", 2.55),
               ("601825", "沪农商行", 2.48), ("601998", "中信银行", 2.35), ("000651", "格力电器", 2.32),
               ("601577", "长沙银行", 2.28)],
}
SEED_HOLDING_SOURCE = ("天天基金 fund.eastmoney.com/{code}.html 股票持仓（报告期 2026Q3，"
                       "FundMNInverstPosition 复核），抓取于 2026-11-19")

# 预置单位净值：天天基金 api.fund.eastmoney.com/f10/lsjz，抓取于 2026-11-19 收盘后
SEED_NAV = {
    "510300": ("2026-11-19", 4.0594), "510500": ("2026-11-19", 6.2894),
    "512890": ("2026-11-19", 1.2687), "510050": ("2026-11-19", 2.8919),
    "159915": ("2026-11-19", 2.3087), "588000": ("2026-11-19", 1.3440),
}
SEED_NAV_SOURCE = "天天基金 api.fund.eastmoney.com/f10/lsjz（场内单位净值，抓取于 2026-11-19）"

# 跟踪指数映射（指数日线在本机 index_daily 里核过：000300/000905/399006 有数据）
SEED_FEE_PAIRS = {"510300": "000300", "159919": "000300", "510500": "000905", "159915": "399006"}


def connect() -> sqlite3.Connection:
    BUSINESS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(BUSINESS_DB, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def session():
    """一次读写一个连接，提交后立刻关（不留待 GC 的连接，长跑的服务端才稳）。"""
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_schema() -> None:
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        _migrate(conn)
        _seed(conn)
        conn.commit()
    finally:
        conn.close()


def _migrate(conn) -> None:
    """老库补列：etf_nav.nav_chg（基金公布日增长率，分红除息日不会被当成下跌）。"""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(etf_nav)")}
    if "nav_chg" not in columns:
        conn.execute("ALTER TABLE etf_nav ADD COLUMN nav_chg REAL")


def _rows(conn, sql: str, params=()) -> list[dict]:
    return [dict(row) for row in conn.execute(sql, params)]


def _seed(conn) -> None:
    """幂等补齐预置数据（含 5 条核心产业链）；用户已有改动不覆盖。"""
    _seed_chain(conn)
    _seed_extra_chains(conn)
    if conn.execute("SELECT COUNT(*) FROM ind_theme").fetchone()[0] == 0:
        _seed_themes(conn)
    if conn.execute("SELECT COUNT(*) FROM etf_holding_snapshot").fetchone()[0] == 0:
        _seed_holdings(conn)
    if conn.execute("SELECT COUNT(*) FROM etf_nav").fetchone()[0] == 0:
        _seed_nav(conn)
    if conn.execute("SELECT COUNT(*) FROM etf_fee").fetchone()[0] == 0:
        _seed_fee_pairs(conn)


def _seed_chain(conn) -> None:
    stamp = now_text()
    item = SEED_INDUSTRY
    conn.execute("INSERT OR IGNORE INTO ind_industry VALUES (?,?,?,?,?)",
                 (item["industry_id"], item["name"], item["note"], item["source"], stamp))
    # 若原示范库里仍是旧简称"光刻胶产业链"，同步升级为"半导体光刻胶与国产设备"
    conn.execute(
        "UPDATE ind_industry SET name=?, note=? WHERE industry_id=? AND name='光刻胶产业链'",
        (item["name"], item["note"], item["industry_id"]),
    )
    for node_id, name, tier, depth, status, note in SEED_NODES:
        conn.execute("INSERT OR IGNORE INTO ind_node VALUES (?,?,?,?,?,?,?,?,?)",
                     (node_id, item["industry_id"], name, tier, depth, status, "2026-11-26", note, stamp))
    for code, node_id, note in SEED_COMPANIES:
        conn.execute("INSERT OR IGNORE INTO ind_company VALUES (?,?,?,?,?,?,?,?)",
                     (code, node_id, None, "主营构成未取得：整家公司只挂主环节，分摊不可用",
                      "2026-09-30", "本地证券主数据 + 公开主营业务（待年报『主营构成』核验）", 1, note))
    for src, dst in SEED_EDGES:
        conn.execute("INSERT OR IGNORE INTO ind_edge VALUES (?,?,?,?,?,?,?,?)",
                     (src, dst, "material_input", None, "缺", "2026-09-30", SEED_EDGE_SOURCE, "低"))
    for node_id, values in SEED_SCORES.items():
        for dim, value in zip("SGDRX", values):
            conn.execute("INSERT OR IGNORE INTO ind_score VALUES (?,?,?,?,?,?,?)",
                         (node_id, dim, value, SCORE_BASIS, SEED_SCORE_SOURCE, "低", "2026-11-26"))


def _seed_extra_chains(conn) -> None:
    """幂等写入其余 4 条核心高价值产业链（已存在的行业跳过，不覆盖用户编辑）。"""
    stamp = now_text()
    existing = {row[0] for row in conn.execute("SELECT industry_id FROM ind_industry")}
    for spec in EXTRA_CHAINS:
        item = spec["industry"]
        if item["industry_id"] in existing:
            continue
        conn.execute("INSERT OR IGNORE INTO ind_industry VALUES (?,?,?,?,?)",
                     (item["industry_id"], item["name"], item["note"], item["source"], stamp))
        for node_id, name, tier, depth, status, note in spec["nodes"]:
            conn.execute("INSERT OR IGNORE INTO ind_node VALUES (?,?,?,?,?,?,?,?,?)",
                         (node_id, item["industry_id"], name, tier, depth, status, "2026-11-26", note, stamp))
        for code, node_id, note in spec["companies"]:
            conn.execute("INSERT OR IGNORE INTO ind_company VALUES (?,?,?,?,?,?,?,?)",
                         (code, node_id, None, "主营构成未取得：整家公司只挂主环节，分摊不可用",
                          "2026-09-30", "本地证券主数据 + 公开主营业务", 1, note))
        for src, dst in spec["edges"]:
            conn.execute("INSERT OR IGNORE INTO ind_edge VALUES (?,?,?,?,?,?,?,?)",
                         (src, dst, "material_input", None, "缺", "2026-09-30", SEED_EDGE_SOURCE, "低"))
        for node_id, values in spec["scores"].items():
            for dim, value in zip("SGDRX", values):
                conn.execute("INSERT OR IGNORE INTO ind_score VALUES (?,?,?,?,?,?,?)",
                             (node_id, dim, value, SCORE_BASIS, SEED_SCORE_SOURCE, "低", "2026-11-26"))


def _seed_themes(conn) -> None:
    stamp = now_text()
    for name, (note, codes) in SEED_THEMES.items():
        theme_id = f"theme-{uuid.uuid5(uuid.NAMESPACE_DNS, name).hex[:8]}"
        conn.execute("INSERT OR IGNORE INTO ind_theme VALUES (?,?,?,?)", (theme_id, name, note, stamp))
        for code in codes:
            conn.execute("INSERT OR IGNORE INTO ind_theme_member VALUES (?,?,?)",
                         (theme_id, code, SEED_THEME_SOURCE))


def _seed_holdings(conn) -> None:
    for code, rows in SEED_HOLDINGS.items():
        source = SEED_HOLDING_SOURCE.format(code=code)
        for holding_code, name, weight in rows:
            conn.execute("INSERT OR IGNORE INTO etf_holding_snapshot VALUES (?,?,?,?,?,?)",
                         (code, holding_code, name, weight, SEED_HOLDINGS_AS_OF, source))


def _seed_nav(conn) -> None:
    for code, (as_of, nav) in SEED_NAV.items():
        conn.execute("INSERT OR IGNORE INTO etf_nav (code, as_of, unit_nav, iopv, source) "
                     "VALUES (?,?,?,?,?)",
                     (code, as_of, nav, None, SEED_NAV_SOURCE))


def _seed_fee_pairs(conn) -> None:
    for code, index_code in SEED_FEE_PAIRS.items():
        conn.execute("INSERT OR IGNORE INTO etf_fee VALUES (?,?,?,?,?,?,?)",
                     (code, index_code, None, None, "指数映射预置（费率待录入）", None,
                      "管理费/托管费未取得官方费率表，先在页面录入"))


# ---------------------------------------------------------------- 产业链
def industries() -> list[dict]:
    with session() as conn:
        return _rows(conn, "SELECT * FROM ind_industry ORDER BY created_at, industry_id")


def industry(industry_id: str) -> dict | None:
    with session() as conn:
        rows = _rows(conn, "SELECT * FROM ind_industry WHERE industry_id=?", (industry_id,))
    return rows[0] if rows else None


def nodes(industry_id: str | None = None) -> list[dict]:
    sql = "SELECT * FROM ind_node"
    params = ()
    if industry_id:
        sql += " WHERE industry_id=?"
        params = (industry_id,)
    with session() as conn:
        return _rows(conn, sql + " ORDER BY depth, name", params)


def node(node_id: str) -> dict | None:
    with session() as conn:
        rows = _rows(conn, "SELECT * FROM ind_node WHERE node_id=?", (node_id,))
    return rows[0] if rows else None


def edges(industry_id: str | None = None) -> list[dict]:
    sql = ("SELECT e.* FROM ind_edge e "
           "JOIN ind_node n ON n.node_id=e.src ")
    params = ()
    if industry_id:
        sql += "WHERE n.industry_id=? "
        params = (industry_id,)
    with session() as conn:
        return _rows(conn, sql + "ORDER BY e.src, e.dst", params)


def companies(node_id: str | None = None, industry_id: str | None = None) -> list[dict]:
    sql = ("SELECT c.* FROM ind_company c JOIN ind_node n ON n.node_id=c.node_id ")
    where, params = [], []
    if node_id:
        where.append("c.node_id=?")
        params.append(node_id)
    if industry_id:
        where.append("n.industry_id=?")
        params.append(industry_id)
    if where:
        sql += "WHERE " + " AND ".join(where) + " "
    with session() as conn:
        return _rows(conn, sql + "ORDER BY c.node_id, c.code", params)


def scores() -> list[dict]:
    with session() as conn:
        return _rows(conn, "SELECT * FROM ind_score ORDER BY node_id, dim")


def add_industry(name: str, note: str = "", source: str = "用户录入") -> str:
    industry_id = f"ind-{uuid.uuid4().hex[:8]}"
    with session() as conn:
        conn.execute("INSERT INTO ind_industry VALUES (?,?,?,?,?)",
                     (industry_id, name, note, source, now_text()))
    return industry_id


def add_node(industry_id: str, name: str, tier: str, depth: int, status: str = "", note: str = "") -> str:
    node_id = f"{industry_id}-n{uuid.uuid4().hex[:6]}"
    with session() as conn:
        conn.execute("INSERT INTO ind_node VALUES (?,?,?,?,?,?,?,?,?)",
                     (node_id, industry_id, name, tier, depth, status, now_text()[:10], note, now_text()))
        # 新环节自动与上一层的现有环节连边，成本占比留缺，等用户填
        parents = [r["node_id"] for r in _rows(
            conn, "SELECT node_id FROM ind_node WHERE industry_id=? AND depth=?", (industry_id, depth - 1))]
        for parent in parents:
            conn.execute("INSERT OR IGNORE INTO ind_edge VALUES (?,?,?,?,?,?,?,?)",
                         (node_id, parent, "material_input", None, "缺", now_text()[:10],
                          "新增环节自动连边，成本占比待录", "低"))
    return node_id


def add_company(code: str, node_id: str, revenue_share: float | None = None,
                basis: str = "", source: str = "用户录入", note: str = "") -> None:
    with session() as conn:
        conn.execute("INSERT OR REPLACE INTO ind_company VALUES (?,?,?,?,?,?,?,?)",
                     (code, node_id, revenue_share, basis or ("主营构成" if revenue_share is not None else "未取得"),
                      now_text()[:10], source, 1, note))


def set_edge_cost(src: str, dst: str, cost_share: float | None, source: str,
                  share_basis: str = "招股书/年报营业成本构成") -> None:
    with session() as conn:
        conn.execute("UPDATE ind_edge SET cost_share=?, share_basis=?, source=?, as_of=?, conf=? "
                     "WHERE src=? AND dst=?",
                     (cost_share, share_basis if cost_share is not None else "缺", source,
                      now_text()[:10], "中" if cost_share is not None else "低", src, dst))


# ---------------------------------------------------------------- 题材池
def themes() -> list[dict]:
    with session() as conn:
        rows = _rows(conn, "SELECT * FROM ind_theme ORDER BY name")
        for row in rows:
            row["members"] = [m["code"] for m in _rows(
                conn, "SELECT code FROM ind_theme_member WHERE theme_id=? ORDER BY code", (row["theme_id"],))]
        return rows


def add_theme(name: str, note: str = "") -> str:
    theme_id = f"theme-{uuid.uuid4().hex[:8]}"
    with session() as conn:
        conn.execute("INSERT INTO ind_theme VALUES (?,?,?,?)", (theme_id, name, note, now_text()))
    return theme_id


def add_theme_member(theme_id: str, code: str) -> None:
    with session() as conn:
        conn.execute("INSERT OR IGNORE INTO ind_theme_member VALUES (?,?,?)",
                     (theme_id, code, "用户维护"))


def remove_theme_member(theme_id: str, code: str) -> None:
    with session() as conn:
        conn.execute("DELETE FROM ind_theme_member WHERE theme_id=? AND code=?", (theme_id, code))


# ---------------------------------------------------------------- 景气指标台账
def prosperity(industry: str | None = None) -> list[dict]:
    sql, params = "SELECT * FROM ind_prosperity_metric", ()
    if industry:
        sql += " WHERE industry=?"
        params = (industry,)
    with session() as conn:
        return _rows(conn, sql + " ORDER BY industry, metric_name, basis, as_of", params)


def add_prosperity(metric_name: str, industry: str, basis: str, unit: str, as_of: str,
                   value: float | None, source: str, note: str = "") -> None:
    with session() as conn:
        conn.execute("INSERT OR REPLACE INTO ind_prosperity_metric VALUES (?,?,?,?,?,?,?,?,?)",
                     (metric_name, industry, basis, unit, as_of, value, source, note, now_text()))


def import_prosperity_csv(text: str) -> int:
    """CSV 表头：metric_name, industry, basis, unit, as_of, value, source, note"""
    count = 0
    for row in csv.DictReader(io.StringIO(text)):
        if not (row.get("metric_name") or "").strip():
            continue
        value = (row.get("value") or "").strip()
        add_prosperity(row["metric_name"].strip(), (row.get("industry") or "").strip(),
                       (row.get("basis") or "未标口径").strip(), (row.get("unit") or "").strip(),
                       (row.get("as_of") or "").strip(), float(value) if value else None,
                       (row.get("source") or "CSV 导入").strip(), (row.get("note") or "").strip())
        count += 1
    return count


# ---------------------------------------------------------------- 供应链客户/供应商
def links(code: str | None = None) -> list[dict]:
    sql, params = "SELECT * FROM ind_link", ()
    if code:
        sql += " WHERE code=?"
        params = (code,)
    with session() as conn:
        return _rows(conn, sql + " ORDER BY code, relation, ratio DESC NULLS LAST", params)


def add_link(code: str, counterparty_code: str, counterparty_name: str, relation: str,
             ratio: float | None, period: str, source: str = "用户录入") -> None:
    with session() as conn:
        conn.execute("INSERT OR REPLACE INTO ind_link VALUES (?,?,?,?,?,?,?,?)",
                     (code, counterparty_code or "", counterparty_name, relation, ratio,
                      period, source, now_text()))


def import_links_csv(text: str) -> int:
    """CSV 表头：code, counterparty_code, counterparty_name, relation(customer/supplier), ratio, period, source"""
    count = 0
    for row in csv.DictReader(io.StringIO(text)):
        if not (row.get("code") or "").strip():
            continue
        ratio = (row.get("ratio") or "").strip()
        add_link(row["code"].strip(), (row.get("counterparty_code") or "").strip(),
                 (row.get("counterparty_name") or "").strip(),
                 (row.get("relation") or "customer").strip(),
                 float(ratio) if ratio else None, (row.get("period") or "").strip(),
                 (row.get("source") or "CSV 导入").strip())
        count += 1
    return count


# ---------------------------------------------------------------- ETF 持仓
def holdings(codes: list[str] | None = None) -> list[dict]:
    sql, params = "SELECT * FROM etf_holding_snapshot", ()
    if codes:
        sql += f" WHERE code IN ({','.join('?' * len(codes))})"
        params = tuple(codes)
    with session() as conn:
        return _rows(conn, sql + " ORDER BY code, weight DESC", params)


def save_holdings(code: str, as_of: str, rows: list[dict], source: str) -> None:
    with session() as conn:
        conn.execute("DELETE FROM etf_holding_snapshot WHERE code=? AND as_of=?", (code, as_of))
        for row in rows:
            conn.execute("INSERT INTO etf_holding_snapshot VALUES (?,?,?,?,?,?)",
                         (code, row["holding_code"], row.get("holding_name", ""), row["weight"],
                          as_of, source))


# ---------------------------------------------------------------- ETF 份额与净值
def share_flows(code: str | None = None) -> list[dict]:
    sql, params = "SELECT * FROM etf_share_flow", ()
    if code:
        sql += " WHERE code=?"
        params = (code,)
    with session() as conn:
        return _rows(conn, sql + " ORDER BY as_of DESC, code", params)


def add_share_flow(code: str, as_of: str, shares: float | None, net_amount: float | None,
                   nav: float | None, source: str, note: str = "") -> None:
    with session() as conn:
        conn.execute("INSERT OR REPLACE INTO etf_share_flow VALUES (?,?,?,?,?,?,?)",
                     (code, as_of, shares, net_amount, nav, source, note))


def import_share_flow_csv(text: str) -> int:
    """CSV 表头：code, as_of, shares, net_amount, nav, source, note"""
    count = 0
    for row in csv.DictReader(io.StringIO(text)):
        if not (row.get("code") or "").strip() or not (row.get("as_of") or "").strip():
            continue
        def number(key):
            value = (row.get(key) or "").strip()
            return float(value) if value else None
        add_share_flow(row["code"].strip(), row["as_of"].strip(), number("shares"),
                       number("net_amount"), number("nav"),
                       (row.get("source") or "CSV 导入").strip(), (row.get("note") or "").strip())
        count += 1
    return count


def navs(codes: list[str] | None = None) -> list[dict]:
    sql, params = "SELECT * FROM etf_nav", ()
    if codes:
        sql += f" WHERE code IN ({','.join('?' * len(codes))})"
        params = tuple(codes)
    with session() as conn:
        return _rows(conn, sql + " ORDER BY as_of DESC, code", params)


def save_nav(code: str, as_of: str, unit_nav: float | None, source: str,
             iopv: float | None = None, nav_chg: float | None = None) -> None:
    """写单位净值：手工补 IOPV 时不要冲掉抓取时存下的日增长率（TE 要用）。"""
    with session() as conn:
        conn.execute(
            "INSERT INTO etf_nav (code, as_of, unit_nav, iopv, source, nav_chg) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(code, as_of) DO UPDATE SET "
            "unit_nav=COALESCE(excluded.unit_nav, etf_nav.unit_nav), "
            "iopv=COALESCE(excluded.iopv, etf_nav.iopv), "
            "nav_chg=COALESCE(excluded.nav_chg, etf_nav.nav_chg), "
            "source=excluded.source",
            (code, as_of, unit_nav, iopv, source, nav_chg))


# ---------------------------------------------------------------- ETF 费率与指数映射
def fees() -> list[dict]:
    with session() as conn:
        return _rows(conn, "SELECT * FROM etf_fee ORDER BY code")


def set_fee(code: str, index_code: str | None, mgmt_fee: float | None, custody_fee: float | None,
            source: str = "用户录入", note: str = "") -> None:
    with session() as conn:
        conn.execute("INSERT OR REPLACE INTO etf_fee VALUES (?,?,?,?,?,?,?)",
                     (code, index_code, mgmt_fee, custody_fee, source, now_text()[:10], note))


# ---------------------------------------------------------------- 可转债
def cbs() -> list[dict]:
    with session() as conn:
        return _rows(conn, "SELECT * FROM cb_monitor ORDER BY double_low IS NULL, double_low")


def add_cb(row: dict) -> None:
    price = row.get("price")
    premium = row.get("conv_premium")
    double_low = row.get("double_low")
    if double_low is None and price is not None and premium is not None:
        double_low = price + premium * 100
    with session() as conn:
        conn.execute("INSERT OR REPLACE INTO cb_monitor VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (row["code"], row.get("name", ""), price, premium, double_low,
                      row.get("conv_price"), row.get("stock_price"),
                      row.get("redeem_trigger_count"), row.get("redeem_status", ""),
                      row.get("revision_status", ""), row.get("as_of", now_text()[:10]),
                      row.get("source", "用户录入"), row.get("note", "")))


def delete_cb(code: str) -> None:
    with session() as conn:
        conn.execute("DELETE FROM cb_monitor WHERE code=?", (code,))


def import_cb_csv(text: str) -> int:
    """CSV 表头：code,name,price,conv_premium,conv_price,stock_price,redeem_trigger_count,
    redeem_status,revision_status,as_of,source,note（conv_premium 传小数，如 0.35 表示 35%）"""
    count = 0
    for row in csv.DictReader(io.StringIO(text)):
        if not (row.get("code") or "").strip():
            continue
        def number(key, integer=False):
            value = (row.get(key) or "").strip()
            if not value:
                return None
            return int(float(value)) if integer else float(value)
        add_cb(dict(code=row["code"].strip(), name=(row.get("name") or "").strip(),
                    price=number("price"), conv_premium=number("conv_premium"),
                    conv_price=number("conv_price"), stock_price=number("stock_price"),
                    redeem_trigger_count=number("redeem_trigger_count", True),
                    redeem_status=(row.get("redeem_status") or "").strip(),
                    revision_status=(row.get("revision_status") or "").strip(),
                    as_of=(row.get("as_of") or "").strip(),
                    source=(row.get("source") or "CSV 导入").strip(),
                    note=(row.get("note") or "").strip()))
        count += 1
    return count
