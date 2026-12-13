from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite

import pandas as pd

from invest.modules.allocation.signal_history import SignalUnavailable
from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT


CURVES = DATA_ROOT / "回测" / "round71_choices_curves.parquet"
PROXY = DATA_ROOT / "回测" / "round71_choices_proxy.parquet"
TARGETS = DATA_ROOT / "回测" / "round71_choices_targets.parquet"
SELECTION = DATA_ROOT / "回测" / "round71_choices_selection.parquet"
LOF = STD_ROOT / "other_assets" / "commodity_lofs.parquet"
FINGERPRINTS = {
    CURVES: "6782f6e70e867739a4a42d625230e30212c642c956fd82201abf3feaa7f71ae3",
    PROXY: "a34c0dcd50906f579842ed647db2b401a19a811ee4ff19405913133d06b1475f",
    TARGETS: "09ef36dba02004d6301d1cfc683ea9181babe5c081b5bf880df3680b8fde0289",
    SELECTION: "4a2adb777924835e7834ed1327b07815b0a57c3171b9ab355c3963963ada5232",
}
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


@lru_cache(maxsize=4)
def _read(path, modified):
    content = path.read_bytes()
    if sha256(content).hexdigest() != FINGERPRINTS[path]:
        raise SignalUnavailable(f"{path.name} 与已发布数据不符。")
    data = pd.read_parquet(BytesIO(content))
    if path in (TARGETS, SELECTION):
        return data.set_index(["scheme", "capital", "date"]).sort_index()
    return data.set_index("date")


def table(path):
    if not path.is_file():
        raise SignalUnavailable(f"本机缺少 {path.name}。")
    return _read(path, path.stat().st_mtime_ns)


def tier(capital):
    return 3000000 if capital > 2000000 else 1000000


def basis(scheme, capital=1000000):
    execution = ("股票按开盘价模拟。" if scheme in ("fund_static", "fund_diagonal")
                 else "股票使用日均价和 14 个交易日的分时样本。")
    period = ("2017-01-03 首次预测，按当天场内账户净值归一，股票目标最高 72%。"
              if scheme in LEARNED else "2008 年起非股票用指数与利率代理，2015-06-01 起按场内基金账户的扣费收益接续，两段独立建仓。")
    if scheme in ("fund_reference", "fund_core", "fund_three", "fund_boost") or scheme.startswith(("fund_focus_", "fund_peer_", "fund_market_", "fund_shared_", "fund_hard_")):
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
    combined = pd.concat([early, fund])
    for scheme in LEARNED:
        columns = [f"{scheme}_{amount}" for amount in (1000000, 3000000)]
        combined.loc[combined.index < "2017-01-03", columns] = float("nan")
    return combined.div(combined.bfill().iloc[0])


def schemes():
    stock_rule = ("A 股沿用 Alpha-Max 评分，模型预测占 50%，公司与交易特征占 25%，行业景气与估值占 25%。"
                  "股票资金分三组，每组 20 只，每月轮换一组。同一只股票入选几组，就占 60 个名额中的几份。")
    return {key: dict(short=name, name=name, category="双轨与风险预算", style="月度调仓 · 场内基金与个股",
                      period_label="2017 年起" if key in LEARNED else "2008–2026 拼接",
                      desc=description if key.endswith("_reference") else stock_rule + description, raw_note=basis(key),
                      metrics_11y=dict(cagr=None, sharpe=None, calmar=None, max_dd=None,
                                       win_years="—", oos_cagr=None, oos_dd=None),
                      forward_expect="见历史区间与持有风险")
            for key, (name, description, color) in CATALOG.items()}


def target(scheme, session, capital=1000000):
    available = table(TARGETS).loc[scheme, tier(capital)]
    stamp = pd.Timestamp(session)
    index = available.index.searchsorted(stamp, side="right") - 1
    if index < 0 or (scheme in LEARNED and stamp < pd.Timestamp("2017-01-03")):
        raise SignalUnavailable(f"{CATALOG[scheme][0]} 暂无 {session[:7]} 的月度目标。")
    row = available.iloc[index]
    return dict(date=row.name.date().isoformat(), last=row["last"].date().isoformat(),
                carried=row.name.to_period("M") != stamp.to_period("M"), tier=tier(capital),
                equity=float(row.equity), cash=float(row.cash),
                funds={key: value for key, value in json.loads(row.funds).items() if value > 1e-12},
                stocks=json.loads(row.stocks))


def sleeve_weights(plan):
    weights = dict(STOCK=plan["equity"], CASH=plan["cash"])
    for code, weight in plan["funds"].items():
        sleeve = {"513500": "US_EQ", "513100": "US_EQ", "518880": "GOLD", "160216": "OTHER"}.get(code, "BOND")
        weights[sleeve] = weights.get(sleeve, 0.) + weight
    return weights


def selection_notes(scheme, plan):
    if not scheme.startswith(("fund_peer_", "fund_market_", "fund_shared_", "fund_hard_")):
        return "", {}
    shared = scheme.startswith(("fund_shared_", "fund_hard_"))
    multiplier = "2" if scheme.startswith("fund_hard_") else "1.5"
    adjusted = shared or scheme.startswith("fund_market_")
    comparison = "扣除大盘版" if shared else "原同跌版" if adjusted else "原版"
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
        if shared:
            factor = f"防御与进攻共同选中，分配前乘 {multiplier}。" if row.shared else "仅一侧选中，分配前乘 1。"
            notes[row.code] = factor + notes[row.code]
    added = "、".join(rows.loc[rows.changed, "code"])
    diff = f"较{comparison}多选 {added}，少选 {rows.previous.iloc[0].replace(',', '、')}" if added else f"与{comparison}名单一致"
    ranking = ("先选 21 日均有成交的股票，再选扣除沪深 300 影响后同跌分值较低的股票" if adjusted
               else "优先取同跌分值较低的股票")
    note = (f"本期模型前 15 股{diff}。同权先保留模型持仓。持有状态也相同时，{ranking}。"
            "模型持仓来自该本金档的回测账户，与个人持仓分开。")
    if shared:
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
            premium = quote.get("premium") if quote.get("nav_date") == session else None
            foreign = anchor in ("513100", "513500", "160216")
            ready = not foreign or premium is None or premium <= CROSS_BORDER_PREMIUM_BLOCK
            choices.append(dict(code=code, held=code in held, ready=ready, amount=quote.get("amt20") or 0.,
                                price_date=session, nav_date=quote.get("nav_date"), premium=premium,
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
        reason = ("同日溢价超过 5%，列出目标差额" if not chosen["ready"]
                  else f"按市价估算，净值日 {chosen['nav_date'] or '暂无'}，当日溢价未知" if foreign and chosen["premium"] is None
                  else "沿用持仓" if chosen["held"]
                  else "同日溢价较低" if foreign else "近 20 日成交额优先")
        results.append(dict(exposure=exposure, anchor=anchor, weight=weight, code=chosen["code"],
                            reason=reason, choices=choices))
    return results
