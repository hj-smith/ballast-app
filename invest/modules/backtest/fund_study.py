from hashlib import sha256
from io import BytesIO
from math import sqrt

import pandas as pd

from invest.modules.allocation import fund_portfolios
from invest.platform.runtime.paths import DATA_ROOT


SUMMARY = DATA_ROOT / "回测" / "round60_summary.parquet"
VERIFIED = "8f1e857a9af9b86caec5b98be9a1d1f679aaaa6c8efc84854d77132d4781411e"
INTRADAY = DATA_ROOT / "回测" / "round61_all_summary.parquet"
INTRADAY_VERIFIED = "f71c15b2b4a7fad9a150e834c56f6072478c7265ec7a8b5b9a2ec895a848a3a3"
ALTERNATIVES = DATA_ROOT / "回测" / "round62_summary.parquet"
ALTERNATIVES_VERIFIED = "3acf13e7be8b2e1f66c1cf20947d847d243281f5b0a7b156adcfd545fa335a8b"
FOCUS = DATA_ROOT / "回测" / "round68_summary.parquet"
FOCUS_VERIFIED = "347c6b8a548db36058973bdd4617d13e1f6e43e9485c441d153f90769c06a221"
PEERS = DATA_ROOT / "回测" / "round69_peer_summary.parquet"
PEERS_VERIFIED = "8c547607c3a48f861951df7f983e6ae721348a6415a1d76690ae9316bcfa0fc8"
ORDERS = DATA_ROOT / "回测" / "round69_extra_summary.parquet"
ORDERS_VERIFIED = "6725de13a8684d1e752ef86581479a6905fcfe197cc396035f3a1a4c57396625"
VOL_DISPLAY_FACTOR = sqrt(252 / 242)
MARKET = DATA_ROOT / "回测" / "round70_index_summary.parquet"
MARKET_VERIFIED = "3ba73922ea0e27b9772da0e4c86590fe3440c3472e488860453603aa720d2dfe"
SHARED = DATA_ROOT / "回测" / "round71_choices_study.parquet"
SHARED_VERIFIED = "546b78c9746d4d7d55427c781d581d0e72f3e9d46b243f1c5cdf4321e2a72a45"
WEIGHTED = DATA_ROOT / "回测" / "round73_study.parquet"
WEIGHTED_VERIFIED = "fc0c67233b51e4cbf34708ec90e12b21a95e759e0d561ebe41e2a047e4d5915e"
MATCHED = DATA_ROOT / "回测" / "round73_matched_study.parquet"
MATCHED_VERIFIED = "fe96ad9d310115495985b6ee4bface7709fdbf181c90c1f17606e2c618ccad86"
ROTATION = DATA_ROOT / "回测" / "tilt_rotation_study.parquet"
ROTATION_VERIFIED = "a9973aedc684886c988567522eaecf2b5d1e64bea5bf94f810be6bbb3fb9e5a7"
HIGH52 = DATA_ROOT / "回测" / "high52_rotation_study.parquet"
HIGH52_VERIFIED = "db3acf9e0b79d32357a93b07aa6aedcec7239432ddaebfff6f1d249ecb7c4e06"
MAINLINE = DATA_ROOT / "回测" / "mainline_obs_study.parquet"
MAINLINE_VERIFIED = "283ea6e36cad2f916e83c3602c0ec97920eb461446837b82ec6b88af1851c210"
V2_FAMILY = DATA_ROOT / "回测" / "v2_family_study.parquet"
V2_FAMILY_VERIFIED = "cc76f7ee6530846db35059abe954d2d062155803f645d25290cd87cdd22a8acc"
R124_STUDY = DATA_ROOT / "回测" / "r124_study.parquet"
R124_STUDY_VERIFIED = "be3ba205578cd6f3ad9bd09ad7e77f830ed4a4060c142a269487916f7fc49876"
R130_STUDY = DATA_ROOT / "回测" / "r130_study.parquet"
R130_STUDY_VERIFIED = "bd3bfe2037b6c0d9b04500672672193caf6b0a2cca1869ac71afc797ea7a4a2d"
R132_STUDY = DATA_ROOT / "回测" / "r132_study.parquet"
R132_STUDY_VERIFIED = "7dc99f646b9668dadd535e2ddf7c869978b25e2a284f3d53ad9b8953cc3bcb54"
INTRADAY_METHODS = {
    "reference": "原双轨重建",
    "merged": "增强双轨重建",
    "attack": "进攻版重建",
    "core": "只调 A 股",
    "three": "三比一组合",
    "blend": "各半组合",
    "side": "保股重配",
    "full": "完整风险预算",
    "vm": "防御版重建",
}
INTRADAY_CASES = {
    "normal": ("盘中抽样", "保留各方案原有风险设置。另列三类分调和商品留现金。"),
    "risk10": ("盘中抽样 · 目标 10%", "按历史波动降仓后重新下单，目标波动 10%，实际波动仍有差异。"),
    "risk85": ("盘中抽样 · 目标 8.5%", "按历史波动降仓后重新下单，目标波动 8.5%，实际波动仍有差异。"),
    "double": ("盘中抽样 · 双倍冲击", "将冲击与滑点成本加倍。"),
    "restart": ("盘中抽样 · 2021 年重启", "从 2021 年 12 月开始重新建仓。"),
    "daily": ("全日均价", "全部交易日按全日均价模拟，作为分时成交的对照。"),
}
METHODS = {
    "reference": "原双轨重建",
    "relay": "三类分调",
    "full": "完整风险预算",
    "core": "只调 A 股",
    "diagonal": "简化风险预算",
    "static": "固定低股",
    "merged": "增强双轨重建",
}
CASES = {
    "normal": ("原始仓位", "沿用各方案的风险设置。三类分调分别管理 A 股、美股与黄金。完整风险预算还纳入商品和债券。"),
    "cashcommodity": ("商品留现金", "商品预算保留现金，原信号仍含商品。未配置商品的方案保持原样。"),
    "same_risk": ("目标波动 6%", "按既往波动降低仓位后重新下单，只减仓、不加杠杆。实际波动仍有差异。"),
    "double": ("双倍冲击", "模拟交易冲击加倍，其他费用沿用原规则。"),
    "defer": ("卖款延后", "基金卖款延后四个交易日。股票只在信号后第二个交易日买，随后到账的资金不会补买。"),
    "recent": ("2023 年重启", "从三十年国债基金纳入组合的月份空仓重启，历史较短。"),
}


def _load_table(path, fingerprint):
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    if sha256(content).hexdigest() != fingerprint:
        return None
    return pd.read_parquet(BytesIO(content)).set_index("book")


def _groups(frame, cases, methods, *, intraday=False):
    groups = []
    for capital in (1000000, 3000000):
        for case, (label, note) in cases.items():
            selected = methods
            if intraday:
                if case == "normal":
                    selected = {**methods, "relay": "三类分调", "reserve": "商品留现金"}
                if case != "daily":
                    note += "股票仅 2026 年 14 日有分时抽样，其余及缺失记录按全日均价模拟。"
                note += "三比一和各半按只调 A 股与完整预算商品留现金的目标合并。保股重配沿用前者的 A 股目标，剩余资金按后者分配。"
            rows = []
            for method, name in selected.items():
                row = frame.loc[f"{capital}_{case}_{method}"]
                rows.append({
                    "name": name,
                    "scheme": f"fund_{method}",
                    "annual": f"{row.cagr:.2%}",
                    "drawdown": f"{row.drawdown:.2%}",
                    "worst_year": f"{row.worst12:.2%}",
                    "below_peak": f"{row.longest} 日",
                    "quarter": f"{row.recent3:.2%}",
                    "year": f"{row.recent12:.2%}",
                    "vol": f"{row.vol * VOL_DISPLAY_FACTOR:.2%}",
                })
            groups.append({
                "capital": f"{capital // 10000} 万",
                "case": label,
                "note": note,
                "period": f"{row.start.date()} 至 {row.end.date()}",
                "rows": rows,
            })
    return groups


def load():
    frame = _load_table(SUMMARY, VERIFIED)
    if frame is None:
        return None
    groups = _groups(frame, CASES, METHODS)
    v2_family = _load_table(V2_FAMILY, V2_FAMILY_VERIFIED)
    if v2_family is not None:
        v2_methods = {scheme.removeprefix("fund_"): fund_portfolios.CATALOG[scheme][0]
                      for scheme in ("fund_public_core", *fund_portfolios.V2_FAMILY_OBS)}
        groups[:0] = _groups(v2_family, {
            "normal": ("全家族 2.0 · 研究观察", "覆盖全家族 2.0 七档研究观察方案：其中含商品留现金分支的五档（商品留现金 2.0、各半组合 2.0、三比一组合 2.0、主力平滑门控 2.0、进攻双平滑 2.0）对该分支 30 年国债原始预算封顶 20%（合并后无总上限），63F 多模态选股 2.0 与核心全协同 2.0 沿用只调 A 股原预算，与公募原方案同起点对照。历史领先仍需前瞻检验。"),
            "restart": ("全家族 2.0 · 2021 年重启", "2021 年 12 月从现金重新建仓，与全期样本重叠。"),
            "double": ("全家族 2.0 · 双倍交易摩擦", "将滑点和冲击成本加倍。点击方案查看常规成本曲线。"),
        }, v2_methods)
    mainline = _load_table(MAINLINE, MAINLINE_VERIFIED)
    if mainline is not None:
        m_methods = {scheme.removeprefix("fund_"): fund_portfolios.CATALOG[scheme][0]
                     for scheme in ("fund_public_core", *fund_portfolios.MAINLINE_OBS)}
        groups[:0] = _groups(mainline, {
            "normal": ("主线前沿 · 研究观察", "与公募重仓优先同起点，对照换手锚定 WDRO、行业宽度、在线双专家、三引擎协同、12 股精选与进攻双平滑门控六套主线候选。历史领先仍需前瞻检验。"),
            "restart": ("主线前沿 · 2021 年重启", "2021 年 12 月从现金重新建仓，与全期样本重叠。"),
            "double": ("主线前沿 · 双倍交易摩擦", "将滑点和冲击成本加倍。点击方案查看常规成本曲线。"),
        }, m_methods)
    rotation = _load_table(ROTATION, ROTATION_VERIFIED)
    if rotation is not None:
        high52 = _load_table(HIGH52, HIGH52_VERIFIED)
        if high52 is not None:
            rotation = pd.concat([rotation, high52], verify_integrity=True)
        methods = {scheme.removeprefix("fund_"): fund_portfolios.CATALOG[scheme][0]
                   for scheme in ("fund_public_core", *fund_portfolios.ROTATIONS)
                   if scheme != "fund_bg_pub12_iv20" and (high52 is not None or scheme not in (fund_portfolios.HIGH52, fund_portfolios.HIGH52_FEB))}
        groups[:0] = _groups(rotation, {
            "normal": ("美股与黄金 · 隐波观察", "股票采用公募优先规则。联动比较美股与黄金隐波分位，黄金单项只用黄金分位。纳指增配沿用联动 20 点，将美股预算的 15% 从标普转给纳指。52 周高点只在同权股票之间调配，二月原配版在二月跳过这一步。"),
            "restart": ("美股与黄金 · 2021 年重启", "2021 年 12 月从现金重新建仓，与全期样本重叠。"),
            "double": ("美股与黄金 · 双倍交易摩擦", "将滑点和冲击成本加倍。点击方案查看常规成本曲线。"),
        }, methods)
    r124 = _load_table(R124_STUDY, R124_STUDY_VERIFIED)
    if r124 is not None:
        r130 = _load_table(R130_STUDY, R130_STUDY_VERIFIED)
        if r130 is not None:
            r124 = pd.concat([r124, r130], verify_integrity=True)
        r132 = _load_table(R132_STUDY, R132_STUDY_VERIFIED)
        if r132 is not None:
            r124 = pd.concat([r124, r132], verify_integrity=True)
        r124_list = ["fund_bg_pub12_iv20", "fund_bg_pub12_base", "fund_bg_r108a12_iv20", "fund_bg_r108a12_spd"]
        if r130 is not None:
            r124_list.append(fund_portfolios.R130_CONTRARIAN)
        if r132 is not None:
            r124_list.append(fund_portfolios.R132_AH30)
        r124_list.extend(("fund_iv20", "fund_main_boost_gate", "fund_public_core"))
        r124_methods = {scheme.removeprefix("fund_"): fund_portfolios.CATALOG[scheme][0] for scheme in r124_list}
        groups[:0] = _groups(r124, {
            "normal": ("新默认与进攻门控对照", "三方独立盲审一致放行的新默认「进攻门控 · 隐波20精选12」（零新增 ML、股票上限 75%、精选前 12 股、调仓目标单股上限 12%）及其零隐波降级伴侣、严格 T-2 多模态 12 股和平滑 SPD 护盾，同起点对照上代默认与进攻双平滑门控。"),
            "restart": ("新默认与进攻门控 · 2021 年重启", "2021 年 12 月从现金重新建仓，与全期样本重叠。"),
            "double": ("新默认与进攻门控 · 双倍交易摩擦", "将滑点和冲击成本加倍。点击方案查看常规成本曲线。"),
        }, r124_methods)
    study = _load_table(INTRADAY, INTRADAY_VERIFIED)
    evidence = "首组 354 项比较校正后均未达 5% 显著水平。"
    if study is not None:
        groups.extend(_groups(study, INTRADAY_CASES, INTRADAY_METHODS, intraday=True))
        evidence += "盘中抽样及全日均价另组检验，新组合未显著胜过增强双轨。"
    alternatives = _load_table(ALTERNATIVES, ALTERNATIVES_VERIFIED)
    if alternatives is not None:
        methods = {name: fund_portfolios.CATALOG[f"fund_{name}"][0]
                   for name in ("reference", "merged", "core", "three", "two", "fixed15", "stockbond",
                                "asym", "price", "adaptive")}
        groups.extend(_groups(alternatives, {
            "normal": ("股债与自适应", "两种自适应方案在 2017 年前沿用下行波动与慢趋势。股票以日均价和 14 日分时样本回放。"),
        }, methods))
        groups.extend(_groups(alternatives, {
            "risk10": ("股债与自适应 · 目标 10%", "统一目标波动，按历史信息重算每次下单。2017 年前沿用基础规则。"),
        }, {key: value for key, value in methods.items() if key != "stockbond"}))
        evidence += "股债与自适应的 988 项比较经校正后均未达 5% 显著水平。"
    focus = _load_table(FOCUS, FOCUS_VERIFIED)
    if focus is not None:
        bases = ("reference", "core", "three", "boost")
        methods = {key: fund_portfolios.CATALOG[f"fund_{key}"][0]
                   for base in bases for key in (base, "focus_" + base)}
        focus = focus[focus.method.isin(bases) & focus.route.isin(["old", "keep15"])].copy()
        focus.index = (focus.capital.astype(str) + "_" + focus.case + "_" +
                       focus.route.map({"old": "", "keep15": "focus_"}) + focus.method)
        groups.extend(_groups(focus, {
            "normal": ("原比例前 15 股", "每对保留相同大类目标，比较全量和按权重选前 15 只。按模型持仓处理同权，集中版保留原比例。"),
            "risk10": ("原比例前 15 股 · 目标 10%", "双方按历史波动分别调整仓位并重新整手下单。实际风险仍有差异。"),
            "restart": ("原比例前 15 股 · 2021 年重启", "从 2021 年 12 月空仓起步。区间已经用于研究，与全期重叠。"),
        }, methods))
        evidence += "持股数量等 4,166 项比较校正后，没有显著的正向增益。"
        peers = _load_table(PEERS, PEERS_VERIFIED)
        orders = _load_table(ORDERS, ORDERS_VERIFIED)
        if peers is not None and orders is not None:
            peer_rows = pd.concat([peers, orders])
            peer_rows = peer_rows.loc[peer_rows.route.eq("isolated")].copy()
            peer_rows.index = peer_rows.capital.astype(str) + "_" + peer_rows.case + "_peer_" + peer_rows.method
            methods = {key: fund_portfolios.CATALOG[f"fund_{key}"][0]
                       for base in bases for key in ("focus_" + base, "peer_" + base)}
            groups.extend(_groups(pd.concat([focus, peer_rows]), {
                "normal": ("前 15 股 · 同跌排序", "同权且持有状态相同才改顺序。对照按代码升序，试验优先选近期较少共同下跌的股票。"),
                "risk10": ("同跌排序 · 目标 10%", "按过去波动设定仓位，实际波动可高于或低于 10%。"),
                "restart": ("同跌排序 · 2021 年重启", "2021 年 12 月起空仓重建，与全期重叠。"),
            },methods))
            evidence += "同跌排序为事后补测，6,312 项比较校正后无显著差异。"
    market = _load_table(MARKET, MARKET_VERIFIED)
    if market is not None:
        market = market[market.route.isin(["isolated", "residual"])].copy()
        market.index = (market.capital.astype(str) + "_" + market.case + "_" +
                        market.route.map({"isolated": "peer_", "residual": "market_"}) + market.method)
        methods = {key: fund_portfolios.CATALOG[f"fund_{key}"][0]
                   for base in ("three", "boost", "core", "reference") for key in ("peer_" + base, "market_" + base)}
        groups.extend(_groups(market, {
            "normal": ("扣除大盘后比同跌", "同权先保留模型持仓。新排序优先完整成交记录，再比较剔除沪深 300 影响后的共同下跌。"),
            "risk10": ("扣除大盘 · 目标 10%", "原研究按 242 日年化设定目标，约合展示口径的 10.2%。实际波动随持仓而变。"),
            "restart": ("扣除大盘 · 2021 年重启", "2021 年 12 月空仓重建。与全期重叠，三比一与放宽股仓均落后原同跌版。"),
        }, methods))
        evidence += "扣除大盘的排序经过事后修订，合计 12,570 项检验校正后未确认稳定增益。"
        shared = _load_table(SHARED, SHARED_VERIFIED)
        if shared is not None:
            shared.index = shared.capital.astype(str) + "_" + shared.case + "_" + shared.route + "_" + shared.method
            methods = {key: fund_portfolios.CATALOG[f"fund_{key}"][0]
                       for base in ("three", "boost", "core", "reference") for key in ("market_" + base, "shared_" + base, "hard_" + base)}
            groups.extend(_groups(pd.concat([market, shared]), {
                "normal": ("共同选股加权", "共同选中的股票先乘 1.5 或 2，随后分摊原股票预算。各版按自己的模拟持仓选股，名单可能不同。放宽股仓的单股最高目标分别为 10.55% 和 12.16%。"),
                "risk10": ("共同选股 · 目标 10%", "使用同一风险目标逐月重新下单。实际波动、单只权重及回撤会有差异。"),
                "restart": ("共同选股 · 2021 年重启", "2021 年 12 月空仓起步。与全期重合，已用于研究。"),
            }, methods))
            evidence += "共同选股加权来自换股时点的事后补测，收益差仍需后续数据检验。"
    weighted = _load_table(WEIGHTED, WEIGHTED_VERIFIED)
    if weighted is not None:
        weighted.index = weighted.capital.astype(str) + "_" + weighted.case + "_" + weighted.route + "_" + weighted.method
        methods = {key: fund_portfolios.CATALOG[f"fund_{key}"][0]
                   for base in ("three", "boost", "core", "reference")
                   for key in (variant + "_" + base for variant in ("hard", *fund_portfolios.WEIGHT_RULES))
                   if f"fund_{key}" in fund_portfolios.CATALOG}
        groups.extend(_groups(weighted, {
            "normal": ("集中度与趋势", "同一底仓按各自持仓取前 15 只，倍数仅改变股内比例。趋势在原权重相同的股票中比较。双轨重建的趋势与限额回放同 4 倍，合并展示。"),
            "risk10": ("集中度 · 目标 10%", "按过去波动重算仓位，实际风险仍有差异。仅限本表，配置与主图对应常规方案。"),
            "restart": ("集中度 · 2021 年重启", "从 2021 年 12 月空仓重算，与全期重叠。单股上限约束目标，持有中可能超出。"),
        }, methods))
        evidence += ("公募优先在实价段 139 个月中有 62 个月可用一季报或四季报样本，每期 11 至 128 份，其余按 21 日涨幅排序。"
                     "147 日、126 日的三比一和只调 A 股、公募优先的只调 A 股均为补测。"
                     "126 日与 147 日各底仓实价回撤比对应 21 日均分版深 0.72 至 1.43 个百分点。")
    matched = _load_table(MATCHED, MATCHED_VERIFIED)
    if matched is not None:
        matched.index = matched.capital.astype(str) + "_" + matched.case + "_" + matched.route + "_" + matched.method
        methods = {key: fund_portfolios.CATALOG[f"fund_{key}"][0] for key in
                   (variant + "_boost" for variant in ("hard", *fund_portfolios.WEIGHT_RULES))}
        groups.extend(_groups(matched, {
            "risk13": ("放宽股仓 · 目标 13%", "用各自滞后波动缩仓后重新成交。目标按 242 日折算，约合展示口径的 13.27%。实际波动另列。点击方案查看常规曲线。"),
        }, methods))
    return {
        "groups": groups,
        "basis": "表格列出不同条件下的场内基金模拟。主图和区间排行采用所选本金档的常规情景，2008 年起非股票用指数和利率代理，2015-06-01 起接续基金实价。切换本金只影响双轨重建与风险预算系列，持仓回测和调仓建议按账户金额另算。",
        "risk": "年化波动与区间曲线均按 252 个交易日展示。历史仓位按研究时的 242 日年化口径计算，目标 6%、8.5%、10% 分别约合展示口径的 6.12%、8.67%、10.20%。最差一年按滚动十二个月计算。未回前高为连续低于此前最高净值的最长交易日数。简化预算不估计资产间相关性。基金按日均价模拟，含跨境折溢价。股票按整手，首组六项条件按开盘价模拟。" + evidence,
    }
