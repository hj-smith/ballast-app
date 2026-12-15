"""VAL-4 公司估值：研究输入、资产路由和方法编排。"""
from __future__ import annotations

from decimal import Decimal
from datetime import date, datetime, time, timedelta, timezone
import json
from uuid import uuid4

import pandas as pd

from invest.modules.data import get_security, load_daily
from invest.modules.data.financials import current_shares, load_financials, statement_asof, ttm
from invest.modules.portfolio.dividends import _actions, _ttm_from
from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.runtime.paths import RAW_ROOT
from .domain import A_SHARE_ERP
from .inputs import discount_inputs
from .models import (bank_equity_bridge, coupled_growth_dcf, epv, equity_bridge,
                     implied_roe_from_pb, justified_pb, multistage_ddm, pe,
                     reverse_coupled_dcf, ri, wacc)
from .result import OperatorResult
from .routing import ROUTING, route
from .store import PIT_LABEL, asset_override, freeze, load_latest_valuation, save_valuation

BJ = timezone(timedelta(hours=8))
ZERO, ONE = Decimal(0), Decimal(1)
BRIDGE_BALANCE_ITEMS = {
    "short_term_borrowings", "long_term_borrowings", "bonds_payable",
    "current_portion_noncurrent_liabilities", "lease_liabilities",
    "other_equity_instruments", "minority_equity",
}


def _instant(as_of):
    """公司估值的日期输入表示北京时间日终；显式时刻只用已收盘行情。"""
    if isinstance(as_of, str):
        as_of = date.fromisoformat(as_of) if len(as_of) == 10 else datetime.fromisoformat(as_of)
    if isinstance(as_of, datetime):
        return as_of.replace(tzinfo=BJ) if as_of.tzinfo is None else as_of
    return datetime.combine(as_of, time.max, BJ)


def _snapshots(folder):
    latest = {}
    for path in (RAW_ROOT / "sw" / folder).rglob("*.parquet"):
        meta = json.loads(path.with_suffix(".parquet.meta.json").read_text(encoding="utf-8"))
        symbol = meta["params"].get("symbol", "ALL")
        if symbol not in latest or meta["fetched_at"] > latest[symbol][0]["fetched_at"]:
            latest[symbol] = meta, path
    return latest


def asset_class(security_id, as_of, params=None):
    """返回类别和依据；研究模式用最新官方快照，不将当前映射称作历史成分。"""
    settings = {**DEFAULT_PARAMS, **(params or {})}
    on_date = _instant(as_of).astimezone(BJ).date()
    override = asset_override(security_id, on_date)
    if override:
        return {"asset_class": override["asset_class"], "basis": {"source": "valuation_asset_override", **override}}
    security = get_security(security_id, on_date)
    if security["instrument_type"] != "STOCK":
        return {"asset_class": security["instrument_type"], "basis": {
            "source": security["source"], "instrument_type": security["instrument_type"],
            "observed_at": security["fetched_at"], "notes": "证券类型路由，非ETF品种保留独立类别"}}
    for symbol, (meta, path) in _snapshots("financial_classification").items():
        frame = pd.read_parquet(path)
        if security["code"] in set(frame["证券代码"].astype(str).str.zfill(6)):
            return {"asset_class": {"801780": "BANK", "801194": "INSURER"}[symbol],
                    "basis": {"source": "申万官方", "symbol": symbol, "raw_ref": str(path),
                              "snapshot_at": meta["fetched_at"], "notes": "当前官方分类，不是历史成分"}}
    info = _snapshots("index_level_1_info")
    names = {}
    if info:
        frame = pd.read_parquet(info["ALL"][1])
        names = dict(zip(frame["行业代码"].str.split(".").str[0], frame["行业名称"]))
    membership = _snapshots("index_level_1_cons")
    for symbol, (meta, path) in membership.items():
        if security["code"] in set(pd.read_parquet(path)["证券代码"].astype(str).str.zfill(6)):
            industry = names.get(symbol)
            category = ("BANK" if symbol == "801780" else "OTHER_FINANCIAL" if symbol == "801790"
                        else "CYCLICAL" if industry in settings["cyclical_industries"] else "GENERIC")
            return {"asset_class": category, "basis": {"source": "申万官方一级成分",
                "sw_l1": symbol, "industry": industry, "raw_ref": str(path),
                "snapshot_at": meta["fetched_at"], "notes": "研究口径：最新官方快照，不是历史成分"}}
    return {"asset_class": "GENERIC" if membership else "UNKNOWN", "basis": {
        "source": "最新申万官方快照以外", "notes": "未归入已保存金融/周期成分" if membership else "缺官方分类快照"}}


class _Inputs:
    """单次研究输入与引用；空项保留，显式参数情景单列。"""
    def __init__(self, security_id, instant, settings):
        self.security_id, self.instant, self.settings = security_id, instant, settings
        self.refs = {}
        self.frame = load_financials(security_id)
        self.on_date = instant.astimezone(BJ).date()
        self.periods = sorted(set(self.frame.loc[
            self.frame.available_at.notna() & (self.frame.available_at <= instant), "report_date"]), reverse=True)
        self.period = self.periods[0] if self.periods else None

    def record(self, key, reference):
        scenario = self.settings["input_scenarios"].get(key)
        if scenario is not None:
            reference = {"value": Decimal(str(scenario)), "source": "用户参数情景",
                         "pit_evidence": "SCENARIO", "available_at": None,
                         "std_item": key, "report_date": self.period, "original": reference,
                         "notes": "显式假设值，未改源数据；不是已披露事实"}
        self.refs[key] = reference or {"value": None, "std_item": key, "status": "MISSING_INPUT",
                                      "source": None, "available_at": None, "pit_evidence": None}
        return self.refs[key].get("value")

    def statement(self, item, period=None):
        period = period or self.period
        key = item if period == self.period else f"{item}@{period}"
        if key not in self.refs:
            reference = statement_asof(self.security_id, item, period, self.instant, "research") if period else None
            if period and item in BRIDGE_BALANCE_ITEMS and (reference is None or reference["value"] is None):
                report = statement_asof(self.security_id, "total_assets", period, self.instant, "research")
                if report and report["value"] is not None:
                    reference = {"value": ZERO, "std_item": item, "report_date": period,
                        "source": report["source"], "available_at": report["available_at"],
                        "pit_evidence": report["pit_evidence"], "unit": "元", "status": "UNLISTED_ZERO",
                        "notes": "该期报表未列示，按 0", "original": reference,
                        "report_presence_ref": report}
            # 按科目给出的显式情景覆盖全部期，引用保留每一期原始值。
            if key != item and item in self.settings["input_scenarios"]:
                reference = {"value": Decimal(str(self.settings["input_scenarios"][item])),
                    "source": "用户参数情景", "pit_evidence": "SCENARIO", "available_at": None,
                    "std_item": item, "report_date": period, "original": reference}
            self.record(key, reference)
        return self.refs[key]["value"]

    def flow(self, item):
        key = item + "_ttm"
        if key not in self.refs:
            reference = ttm(self.security_id, item, self.instant) if self.period else None
            if reference:
                reference = {**reference, "std_item": item, "available_at": max(
                    (pd.Timestamp(row["available_at"]) for row in reference.get("inputs", [])
                     if row and row.get("available_at") is not None), default=None)}
            if reference and reference.get("report_date") != self.period:
                reference = {**reference, "value": None, "status": "MISSING_INPUT",
                             "notes": "TTM报告期与最新财报不一致，不借用旧期数值"}
            self.record(key, reference)
        return self.refs[key]["value"]

    def derive(self, key, deps, formula, calculate, **notes):
        missing = [name for name in deps if self.refs[name]["value"] is None]
        reference = {"value": None if missing else calculate(*[self.refs[name]["value"] for name in deps]),
                     "formula": formula, "input_refs": deps, "source": "研究派生",
                     "report_date": self.period, "available_at": max(
                         (pd.Timestamp(self.refs[name]["available_at"]) for name in deps
                          if self.refs[name].get("available_at") is not None), default=None),
                     "pit_evidence": "DERIVED_RESEARCH", "status": "MISSING_INPUT" if missing else "OK",
                     "missing": missing, **notes}
        return self.record(key, reference)

    def common_book(self, period=None):
        period = period or self.period
        self.statement("equity_parent", period)
        self.statement("other_equity_instruments", period)
        suffix = "" if period == self.period else f"@{period}"
        key = "common_book" + suffix
        return self.derive(key, ["equity_parent" + suffix, "other_equity_instruments" + suffix],
                           "归母权益−其他权益工具", lambda a, b: a - b)


def _research_shares(security_id, instant, future_days):
    on_date = instant.astimezone(BJ).date()
    security = get_security(security_id, on_date)
    if security["delist_date"] is not None and security["delist_date"] <= on_date:
        return None  # 退市后无当前上市股本；current_shares只接收当日上市证券。
    shares = current_shares(security_id, instant)
    if shares is not None:
        return shares
    calendar = trading_days_between("SSE", on_date + timedelta(days=1), on_date + timedelta(days=30))
    last_date = calendar[future_days - 1] if future_days else on_date
    candidates = []
    for path in (RAW_ROOT / "tencent" / "spot_quotes_http").rglob("*.bin.meta.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(metadata["fetched_at"])
        if instant < fetched_at and fetched_at.astimezone(BJ).date() <= last_date:
            candidates.append(fetched_at)
    for fetched_at in sorted(set(candidates)):
        shares = current_shares(security_id, fetched_at)
        if shares is not None:
            delay = len(trading_days_between("SSE", on_date + timedelta(days=1), shares["fetched_at"].astimezone(BJ).date()))
            return {**shares, "future_trading_days": delay,
                    "notes": f"股本快照晚于 as_of {delay} 个交易日；研究口径获准使用，不作正式历史输入"}
    return None


def _assemble(security_id, instant, settings, classification):
    book = _Inputs(security_id, instant, settings)
    refs = book.refs
    bars = load_daily(security_id, book.on_date - timedelta(days=365), book.on_date)
    if len(bars):
        bars = bars[bars.trading_date.map(lambda d: session_close_utc("SSE", d) <= instant)]
    last = bars.iloc[-1].to_dict() if len(bars) else None
    book.record("price", None if last is None else {**last, "value": Decimal(str(last["close"])),
        "unit": "元/股", "report_date": last["trading_date"], "std_item": "close",
        "available_at": session_close_utc("SSE", last["trading_date"]), "pit_evidence": "DAILY_STD"})
    shares = (_research_shares(security_id, instant, settings["shares_future_days"])
              if get_security(security_id, book.on_date)["instrument_type"] == "STOCK" else None)
    book.record("shares", None if shares is None else {**shares,
        "std_item": "current_shares", "report_date": shares["date"], "available_at": shares["fetched_at"],
        "pit_evidence": "OBSERVED_QUOTE"})
    actions = _actions(security_id)
    book.record("dividend_ttm", None if not actions else {
        "value": _ttm_from(actions, book.on_date), "std_item": "cash_dividend_per_share",
        "report_date": book.on_date, "source": "公司行动已实施，按除息日近365天",
        "available_at": None, "pit_evidence": "CURRENT_ACTION_TABLE", "unit": "元/股",
        "inputs": [a for a in actions if a["action_type"] == "CASH_DIVIDEND" and a["implemented"]
                   and a["ex_date"] is not None and book.on_date - timedelta(days=365) < a["ex_date"] <= book.on_date]})
    if classification["asset_class"] not in ("BANK", "INSURER", "GENERIC", "CYCLICAL", "OTHER_FINANCIAL"):
        return book
    book.common_book()
    for item in ("preferred_equity", "perpetual_equity"):
        book.statement(item)
    book.flow("net_income_parent")
    previous = date(book.period.year - 1, book.period.month, book.period.day) if book.period else None
    if previous:
        book.common_book(previous)
    prior_key = f"common_book@{previous}"
    if prior_key not in refs:
        book.record(prior_key, None)
    book.derive("average_common_book", ["common_book", prior_key], "(最近普通权益+四季度前普通权益)/2", lambda a, b: (a + b) / 2)
    profit = refs["net_income_parent_ttm"]["value"]
    if classification["asset_class"] == "BANK":
        distributions = [book.flow(item) for item in ("perpetual_equity_distribution", "preferred_equity_distribution")]
        known = all(v is not None for v in distributions)
        distribution_note = "已扣TTM永续/优先分配"
        if not known:
            annuals = [p for p in book.periods if p.month == 12]
            if annuals:
                annual = annuals[0]
                annual_values = [book.statement(item, annual) for item in (
                    "perpetual_equity_distribution", "preferred_equity_distribution")]
                if all(v is not None for v in annual_values):
                    distributions, known = annual_values, True
                    distribution_note = "近似：用最近年报全年分配"
                    refs["annual_distribution"] = {"value": sum(annual_values, ZERO),
                        "report_date": annual, "source": "最近已入库可见年报分配",
                        "available_at": None, "pit_evidence": "DERIVED_RESEARCH",
                        "input_refs": [f"{item}@{annual}" for item in (
                            "perpetual_equity_distribution", "preferred_equity_distribution")],
                        "notes": distribution_note}
        book.record("common_profit_ttm", {"value": profit - sum(distributions, ZERO) if profit is not None and known else profit,
            "std_item": "common_profit_ttm", "source": "TTM普通股利润桥", "report_date": book.period,
            "available_at": None, "pit_evidence": "DERIVED_RESEARCH",
            "input_refs": ["net_income_parent_ttm", "perpetual_equity_distribution_ttm", "preferred_equity_distribution_ttm", "annual_distribution"],
            "notes": distribution_note if known else "近似：未扣永续 / 优先分配（TTM及最近年报分配均缺失）"})
    else:
        book.record("common_profit_ttm", {"value": profit, "std_item": "common_profit_ttm",
            "report_date": book.period, "source": "net_income_parent_ttm", "available_at": None,
            "pit_evidence": "DERIVED_RESEARCH", "notes": "近似：未扣其他权益工具分配"})
    average = refs["average_common_book"]["value"]
    book.derive("roe_ttm", ["common_profit_ttm", "average_common_book"], "TTM普通股利润/平均普通股权益",
                lambda p, b: p / b if b != ZERO else None)
    book.derive("bvps", ["common_book", "shares"], "B0/当前股数", lambda b, s: b / s)
    book.derive("eps", ["common_profit_ttm", "shares"], "TTM普通股利润/当前股数", lambda p, s: p / s)
    # RI/PB的ROE1必须与期初B0配对；先用平均权益ROE，再以预测利润不变换算。
    book.derive("roe1", ["roe_ttm", "average_common_book", "common_book"],
                "ROE_TTM×平均权益/B0（下一年利润保持TTM的研究预测）", lambda r, a, b: r * a / b if b != ZERO else None)
    discount = discount_inputs(security_id, instant, settings["beta_choice"], settings)
    regression = discount.intermediates["regression"]
    notes = "回归 β 解释力弱" if regression.intermediates.get("r_squared", 1) < 0.1 else regression.reason
    coe_value = discount.value
    if classification["asset_class"] == "BANK" and coe_value is not None and coe_value < settings["bank_coe_floor"]:
        coe_value = settings["bank_coe_floor"]
        floor_note = f"A股银行股权折现率下限 {settings['bank_coe_floor'] * 100:.2f}%（替代偏低国债+美元ERP口径）"
        notes = f"{notes}；{floor_note}" if notes else floor_note
    book.record("discount", {"value": coe_value, "source": "VAL-3 discount_inputs",
        "available_at": None, "pit_evidence": "MARKET_INPUTS", "std_item": "coe",
        "report_date": book.on_date, "operator": discount, "notes": notes})
    if classification["asset_class"] in ("GENERIC", "CYCLICAL"):
        _operating_inputs(book)
    return book


def _operating_inputs(book):
    refs = book.refs
    debt_items = ("short_term_borrowings", "long_term_borrowings", "bonds_payable",
                  "current_portion_noncurrent_liabilities", "lease_liabilities")
    for item in (*debt_items, "minority_equity", "monetary_funds"):
        book.statement(item)
    for item in ("revenue", "income_before_tax", "interest_expense", "income_tax_expense"):
        book.flow(item)
    book.derive("debt", list(debt_items), "短借+长借+债券+一年内到期非流动负债+租赁",
                lambda *v: sum(v, ZERO), notes="一年内到期非流动负债未必全部有息；报表在库的桥项未列示按0")
    previous = date(book.period.year - 1, book.period.month, book.period.day) if book.period else None
    if previous:
        for item in debt_items:
            book.statement(item, previous)
        book.derive("debt_previous", [f"{item}@{previous}" for item in debt_items], "四季度前同项债务之和", lambda *v: sum(v, ZERO))
    else:
        book.record("debt_previous", None)
    book.derive("average_debt", ["debt", "debt_previous"], "(本期+四季度前有息负债)/2", lambda a, b: (a + b) / 2)
    book.derive("operating_cash", ["revenue_ttm"], "TTM营收×经营必需现金比例", lambda r: r * book.settings["operating_cash_ratio"])
    cash = book.derive("cash_addable", ["monetary_funds", "operating_cash"], "货币资金−经营必需现金−受限现金情景", lambda c, o: c - o - book.settings["restricted_cash"],
        notes="情景：未单拆受限现金；货币资金不等同现金等价物")
    if cash is not None and cash < ZERO:
        refs["cash_addable"]["notes"] += "；可加回现金为负，保留负值"
    book.derive("tax_rate", ["income_tax_expense_ttm", "income_before_tax_ttm"], "TTM所得税/TTM利润总额", lambda t, p: t / p if p != ZERO else None)
    book.derive("ebit", ["income_before_tax_ttm", "interest_expense_ttm"], "利润总额+财务费用下利息费用", lambda p, i: p + i,
                notes="EBIT近似；利息为财务费用下明细，不代表合并全部利息")
    book.derive("nopat", ["ebit", "tax_rate"], "EBIT×(1−税率)", lambda e, t: e * (ONE - t))
    capital = book.derive("invested_capital", ["common_book", "minority_equity", "debt", "cash_addable"],
                         "普通权益+少数权益+有息负债−可加回现金", lambda b, m, d, c: b + m + d - c)
    book.derive("roic", ["nopat", "invested_capital"], "NOPAT/投入资本", lambda n, c: n / c if c > ZERO else None)
    if capital is not None and capital <= ZERO:
        refs["roic"].update(status="NOT_APPLICABLE", notes="投入资本≤0，ROIC无意义")
    interest, debt_avg = refs["interest_expense_ttm"]["value"], refs["average_debt"]["value"]
    treasury = refs["discount"]["operator"].intermediates["treasury"]["value"]
    actual = interest is not None and debt_avg is not None and debt_avg > ZERO
    book.record("pretax_debt_cost", {"value": interest / debt_avg if actual else (
        treasury + book.settings["debt_spread"] if treasury is not None else None),
        "source": "TTM利息/平均有息负债" if actual else "情景：十年国债+债务利差",
        "pit_evidence": "DERIVED_RESEARCH" if actual else "SCENARIO", "available_at": None,
        "report_date": book.period, "std_item": "pretax_debt_cost",
        "notes": "利息费用明细近似融资成本" if actual else "缺可用利息或平均债务，采用参数情景"})
    book.derive("equity_market_value", ["price", "shares"], "现价×当前总股数", lambda p, s: p * s)
    weighted = wacc(*[refs[k]["value"] for k in ("equity_market_value", "debt", "discount", "pretax_debt_cost", "tax_rate")])
    book.record("wacc", {"value": weighted.value, "operator": weighted, "source": "市场价值加权WACC",
        "available_at": None, "pit_evidence": "DERIVED_RESEARCH", "report_date": book.period,
        "std_item": "wacc", "notes": "股权用A股现价×全部普通股数（含H股），同价情景；未另估少数权益市场权重"})


def _missing_result(names, reason=""):
    return OperatorResult(None, "CNY_PER_SHARE", status="MISSING_INPUT",
                          reason=reason or "缺少输入：" + "、".join(names), input_refs={"required": names})


def _method_rows(book, classification):
    refs, settings = book.refs, book.settings
    category = classification["asset_class"]
    price = refs["price"]["value"]
    rows = []

    def value(key):
        return refs[key]["value"] if key in refs else None

    def add(method, role, result, per_share=None):
        if per_share is None and result.unit == "CNY_PER_SHARE" and result.status == "SOLVED":
            per_share = result.value
        result.assumptions.update({"mode": "research", "pit_label": PIT_LABEL,
            "roe": refs.get("common_profit_ttm", {}).get("notes"),
            "forecast": "以历史TTM为基准的预测情景；不读取下一年实际财报",
            "book_timing": "以最新财报期末普通股权益为B0，未滚动至估值日，价格为估值日已收盘现价"})
        result.sources["valuation_run_inputs"] = "同run.inputs按科目键追溯"
        rows.append({"method": method, "role": role, "per_share": per_share,
                     "discount_premium": (per_share / price - ONE) if per_share is not None and price else None,
                     "result": result})

    dividend = pe(value("dividend_ttm"), price)
    dividend.unit, dividend.formula = "RATIO", "近12月已实施现金分红/现价"
    add("DIVIDEND_YIELD", "辅证", dividend)
    if category == "ETF":
        for method in sorted({method for owner, method in ROUTING if owner == "ETF" and not route(owner, method).intermediates["allowed"]}):
            add(method, "禁用", route("ETF", method))
        return rows
    if category not in ("BANK", "INSURER", "GENERIC", "CYCLICAL", "OTHER_FINANCIAL"):
        add("SPECIAL_METHOD", "禁用", OperatorResult(None, "APPLICABILITY", "NOT_APPLICABLE",
            reason="该证券类型需专项方法，第4期；不套企业或基金默认法"))
        return rows
    pb = pe(price, value("bvps"))
    pb.formula = "PB=现价/普通股BVPS"
    add("PB", "辅证", pb)
    if category != "CYCLICAL":
        add("PE", "辅证", pe(price, value("eps")))
    r, g = value("discount"), settings["g"]
    treasury = refs["discount"]["operator"].intermediates["treasury"]["value"]
    policy = {"government_bond": treasury}
    metadata = {"input_refs": {"refs": ["roe1", "bvps", "discount"]},
                "assumptions": {"roe1_conversion": refs["roe1"]["formula"], "roe_ttm": value("roe_ttm")}}
    if category == "OTHER_FINANCIAL":
        add("FINANCIAL_SPECIAL", "禁用", OperatorResult(None, "APPLICABILITY", "NOT_APPLICABLE",
            reason="券商等其他金融仅PB/PE辅证，专项方法第4期"))
        for (owner, method), entry in sorted(ROUTING.items()):
            if owner == "BANK" and entry.rule_id in ("R1", "R2", "R4", "R5") and not entry.allowed:
                disabled = route("BANK", method)
                disabled.input_refs["asset_class"] = "OTHER_FINANCIAL"
                add(method, "禁用", disabled)
        return rows
    pb_result = justified_pb(value("roe1"), r, g, policy=policy, **metadata)
    fair = pb_result.value * value("bvps") if pb_result.value is not None and value("bvps") is not None else None
    if fair is None and pb_result.status == "SOLVED":
        pb_result.status, pb_result.reason = "MISSING_INPUT", "缺少普通股每股账面权益"
    add("JUSTIFIED_PB", "主锚" if category in ("BANK", "INSURER") else "辅证", pb_result, fair)
    add("RI", "主锚" if category in ("BANK", "INSURER") else "辅证",
        ri(value("bvps"), value("roe1"), r, g, policy=policy, **metadata))
    pb_grid = []
    for terminal_g in settings["g_sensitivity"]:
        cell = ri(value("bvps"), value("roe1"), r, terminal_g, policy=policy)
        pb_grid.append({"g": terminal_g, "per_share": cell.value, "status": cell.status,
                        "rule_id": cell.rule_id, "reason": cell.reason})
    add("PB_RI_SENSITIVITY", "辅证", OperatorResult(None, "TABLE", intermediates={"grid": pb_grid},
        formula="同B0/ROE1/CoE，永续增长率敏感性"))
    if category in ("BANK", "INSURER"):
        add("IMPLIED_ROE", "辅证", implied_roe_from_pb(pb.value, r, g, policy=policy,
            input_refs={"refs": ["price", "bvps", "discount"]}))
        _bank_methods(book, category, add, policy)
        if category == "INSURER":
            for method in ("EV", "NBV"):
                add(method, "辅证", _missing_result([method], "保险EV/NBV首期无输入，第2期解析附注；未用企业经营EV替代保险内含价值"))
    elif category == "GENERIC":
        _industrial_methods(book, add, policy)
    elif category == "CYCLICAL":
        _cyclical_methods(book, add, policy)
    for (owner, method), entry in sorted(ROUTING.items()):
        if owner == category and not entry.allowed:
            add(method, "禁用", route(category, method))
    return rows
DEFAULT_PARAMS = {
    "g": Decimal("0.03"),
    "g_sensitivity": (Decimal("0.02"), Decimal("0.03"), Decimal("0.04")),
    "beta_choice": "ONE",
    "operating_cash_ratio": Decimal("0.02"),
    "debt_spread": Decimal("0.01"),
    "bank_years": 3,
    "industrial_years": 5,
    # 显式期利润情景：回落 −5%/年、持平、增长 +5%/年（12-08 重标定，原 0/5/10% 没有回落情景）
    "fcff_growths": (Decimal("-0.05"), Decimal("0"), Decimal("0.05")),
    "bank_terminal_payouts": ("STEADY", Decimal("0.80")),
    "cyclical_industries": ("煤炭", "有色金属", "钢铁", "石油石化", "基础化工", "建筑材料"),
    "normalization_years": 10,
    "normalization_min_years": 5,
    "growth_lower": Decimal("-0.10"),
    "growth_upper": Decimal("0.50"),
    "growth_tolerance": Decimal("1e-12"),
    "input_scenarios": {},
    "restricted_cash": Decimal("0"),
    "non_operating_assets": Decimal("0"),
    "terminal_roe": None,
    "shares_future_days": 5,
    "bank_coe_floor": Decimal("0.11"),
    "erp_anchor": A_SHARE_ERP,
}


def effective_terminal_params(
    settings: dict,
    treasury: Decimal | None,
    *,
    explicit_g: bool = False,
    explicit_grid: bool = False,
) -> tuple[Decimal, tuple[Decimal, ...], bool]:
    """默认永续增长率不高于当期 10 年国债无风险利率；敏感性网格同步压至不高于无风险利率。"""
    raw_g = Decimal(str(settings["g"]))
    raw_grid = tuple(Decimal(str(x)) for x in settings["g_sensitivity"])
    capped = bool(treasury is not None and not explicit_g and raw_g > treasury)
    eff_g = treasury if capped else raw_g
    if explicit_grid:
        eff_grid = raw_grid
    elif treasury is not None and any(x > treasury for x in raw_grid):
        step = Decimal("0.005")
        pts = [max(ZERO, eff_g - step * 2), max(ZERO, eff_g - step), eff_g]
        eff_grid = tuple(dict.fromkeys(pts))
    else:
        eff_grid = raw_grid
    return eff_g, eff_grid, capped


def _bank_methods(book, category, add, policy):
    refs, settings = book.refs, book.settings
    keys = ("bvps", "eps", "roe_ttm", "roe1", "dividend_ttm", "discount")
    missing = [key for key in keys if refs[key]["value"] is None]
    labels = settings["bank_terminal_payouts"]
    if missing:
        for label in labels:
            add(f"DDM_{label}", "主锚" if category == "BANK" else "辅证", _missing_result(missing))
            add(f"EQUITY_BRIDGE_{label}", "辅证", _missing_result(missing))
        return
    b0, eps, roe_ttm, roe1, d0, r = [refs[key]["value"] for key in keys]
    if eps <= ZERO or b0 <= ZERO:
        for label in labels:
            add(f"DDM_{label}", "主锚" if category == "BANK" else "辅证", OperatorResult(
                None, "CNY_PER_SHARE", "NOT_APPLICABLE", reason="非正普通股盈利/权益，不套本持续盈利DDM情景"))
        return
    payout = d0 / eps
    growth = roe_ttm * (ONE - payout)
    b, earnings, dividends, path = b0, [], [], []
    for t in range(1, settings["bank_years"] + 1):
        e, d = eps * (ONE + growth) ** t, d0 * (ONE + growth) ** t
        b = b + e - d
        earnings.append(e)
        dividends.append(d)
        path.append(b)
    terminal_roe = settings["terminal_roe"] if settings["terminal_roe"] is not None else roe1
    terminal_eps = terminal_roe * b
    steady = ONE - settings["g"] / terminal_roe if terminal_roe != ZERO else None
    for label in labels:
        terminal_payout = steady if label == "STEADY" else Decimal(str(label))
        metadata = {"assumptions": {"growth": growth, "explicit_payout": payout,
            "terminal_roe": terminal_roe, "terminal_payout": terminal_payout,
            "D0": d0, "equity_base": "最新报告期B0，预测利润/分红同增速，逐期权益由清洁盈余生成",
            "regulatory_capital": "第2期接RWA/监管资本；80%只是情景，不证明可分配",
            "roe_ttm_to_roe1": refs["roe1"]["formula"]},
            "input_refs": {"refs": list(keys)}}
        result = multistage_ddm(dividends, terminal_eps, terminal_payout, r, settings["g"], policy=policy, **metadata)
        add(f"DDM_{label}", "主锚" if category == "BANK" else "辅证", result)
        bridge = bank_equity_bridge(b0, earnings, dividends, terminal_eps, book_path=path,
            terminal_payout=terminal_payout, terminal_equity_growth=settings["g"], unit="BOOK_CNY_PER_SHARE", **metadata)
        bridge.intermediates["explicit_earnings"] = earnings
        bridge.intermediates["explicit_dividends"] = dividends
        bridge.intermediates["historical_dividend0"] = d0
        bridge.intermediates["explicit_bridge_residuals"] = [path[i] - ((b0 if i == 0 else path[i-1]) + earnings[i] - dividends[i]) for i in range(len(path))]
        add(f"EQUITY_BRIDGE_{label}", "辅证", bridge)


def _bridge(book, ev):
    refs, settings = book.refs, book.settings
    def v(key):
        return refs[key]["value"]
    result = equity_bridge(ev, v("debt"), v("cash_addable"), v("minority_equity"),
        v("other_equity_instruments"), ZERO, settings["non_operating_assets"],
        settings["restricted_cash"], v("operating_cash"), input_refs={"refs": [
            "debt", "cash_addable", "minority_equity", "other_equity_instruments", "operating_cash"]},
        assumptions={"capital_instruments": "其他权益工具总额扣一次；优先/永续分项仅展示，不重复扣减",
            "cash": "受限现金和其他非经营资产为显式参数情景；默认0，不能视为已核实附注",
            "restricted_cash": settings["restricted_cash"], "non_operating_assets": settings["non_operating_assets"]})
    return result


def _ev_per_share(book, result):
    bridge = _bridge(book, result.value)
    result.intermediates["equity_bridge"] = bridge
    result.input_refs["bridge_inputs"] = bridge.input_refs
    if result.status != "SOLVED":
        return None
    if bridge.status != "SOLVED":
        result.status, result.reason = bridge.status, bridge.reason
        return None
    shares = book.refs["shares"]["value"]
    if shares is None:
        result.status, result.reason = "MISSING_INPUT", "缺少当前总股数"
        return None
    return bridge.value / shares


def _industrial_methods(book, add, policy):
    refs, settings = book.refs, book.settings
    def v(key):
        return refs[key]["value"]
    names = ("nopat", "roic", "wacc", "shares", "price")
    capital = v("invested_capital")
    if capital is not None and capital <= ZERO:
        result = OperatorResult(None, "CNY", "NOT_APPLICABLE", reason="投入资本≤0，ROIC无意义，不套增长/再投资耦合")
        add("REVERSE_DCF", "辅证", result)
        for growth in settings["fcff_growths"]:
            add(f"FCFF_DCF_{growth}", "主锚", OperatorResult(None, "CNY", "NOT_APPLICABLE", reason=result.reason))
    else:
        adjustment = _bridge(book, ZERO)
        reverse = reverse_coupled_dcf(v("price"), v("shares"), v("nopat"), settings["industrial_years"],
            v("roic"), v("wacc"), settings["g"], common_equity_adjustment=adjustment.value,
            lower=settings["growth_lower"], upper=settings["growth_upper"], tolerance=settings["growth_tolerance"],
            policy=policy, input_refs={"refs": list(names)}, assumptions={"bridge": adjustment})
        add("REVERSE_DCF", "辅证", reverse)
        for growth in settings["fcff_growths"]:
            result = coupled_growth_dcf(v("nopat"), growth, settings["industrial_years"], v("roic"),
                v("wacc"), settings["g"], policy=policy, input_refs={"refs": list(names)})
            add(f"FCFF_DCF_{growth}", "主锚", result, _ev_per_share(book, result))
    result = epv(v("nopat"), v("wacc"), policy=policy, input_refs={"refs": ["nopat", "wacc"]})
    add("EPV", "辅证", result, _ev_per_share(book, result))
    if capital is not None and capital <= ZERO:
        add("FCFF_SENSITIVITY", "辅证", OperatorResult(None, "TABLE", "NOT_APPLICABLE",
            reason="投入资本≤0，ROIC无意义，增长再投资敏感性不适用"))
        return
    # 永续增长敏感性调用同一个耦合正向函数，不改变折现率或β来迎合域。
    sensitivity = []
    for growth in settings["fcff_growths"]:
        for terminal_g in settings["g_sensitivity"]:
            result = coupled_growth_dcf(v("nopat"), growth, settings["industrial_years"], v("roic"), v("wacc"), terminal_g, policy=policy)
            per_share = _ev_per_share(book, result)
            sensitivity.append({"explicit_growth": growth, "g": terminal_g, "per_share": per_share,
                                "status": result.status, "rule_id": result.rule_id, "reason": result.reason})
    # 辅证网格不重复进入主锚价格区间。
    growth_txt = "/".join(f"{Decimal(str(x)) * 100:+.0f}%" for x in settings["fcff_growths"])
    g_txt = "/".join(f"{Decimal(str(x)) * 100:.2f}%" for x in settings["g_sensitivity"])
    add("FCFF_SENSITIVITY", "辅证", OperatorResult(None, "TABLE", intermediates={"grid": sensitivity},
        formula=f"显式{growth_txt}×永续{g_txt}；同一增长再投资耦合函数"))


def _cyclical_methods(book, add, policy):
    refs, settings = book.refs, book.settings
    annuals = sorted({period for period in book.periods if period.month == 12}, reverse=True)[:settings["normalization_years"]]
    margins, roes, details = [], [], []
    for period in sorted(annuals):
        fields = ("revenue", "income_before_tax", "interest_expense", "net_income_parent")
        vals = {item: book.statement(item, period) for item in fields}
        b = book.common_book(period)
        prior = book.common_book(date(period.year - 1, 12, 31))
        margin = ((vals["income_before_tax"] + vals["interest_expense"]) / vals["revenue"]
                  if all(vals[k] is not None for k in ("income_before_tax", "interest_expense", "revenue")) and vals["revenue"] != ZERO else None)
        roe = (vals["net_income_parent"] / ((b + prior) / 2)
               if vals["net_income_parent"] is not None and b is not None and prior is not None and b + prior > ZERO else None)
        if margin is not None:
            margins.append(margin)
        if roe is not None:
            roes.append(roe)
        details.append({"year": period.year, "ebit_margin": margin, "roe": roe,
                        "input_refs": [f"{item}@{period}" for item in fields],
                        "book_refs": [f"common_book@{period}", f"common_book@{period.year - 1}-12-31"]})
    refs["normalization"] = {"value": None, "annuals": details, "source": "同公司已入库年报",
        "pit_evidence": "CURRENT_TABLE", "available_at": None, "report_date": book.period,
        "notes": "等权平均率，不用历史元金额均值；ROE未扣其他权益工具分配；覆盖不证明完整周期"}
    for method, values in (("NORMALIZED_EBIT_EPV", margins), ("NORMALIZED_ROE_EPV", roes)):
        count = len(values)
        intermediates = {"coverage_years": count, "requested_years": settings["normalization_years"], "annuals": details}
        if count < settings["normalization_min_years"]:
            add(method, "主锚", OperatorResult(None, "CNY", "NOT_APPLICABLE",
                intermediates=intermediates, reason=f"可比年报不足{settings['normalization_min_years']}年"))
            continue
        average = sum(values, ZERO) / count
        intermediates["average_rate"] = average
        if method == "NORMALIZED_EBIT_EPV":
            revenue, tax = refs["revenue_ttm"]["value"], refs["tax_rate"]["value"]
            nopat = average * revenue * (ONE - tax) if revenue is not None and tax is not None else None
            result = epv(nopat, refs["wacc"]["value"], policy=policy)
            result.formula = "平均年报EBIT率×TTM营业收入×(1−当前TTM税率)/WACC，过普通股桥"
            result.intermediates["normalized_nopat"] = nopat
            per_share = _ev_per_share(book, result)
        else:
            b0, r, shares = refs["common_book"]["value"], refs["discount"]["value"], refs["shares"]["value"]
            result = epv(average * b0 if b0 is not None else None, r, policy=policy)
            result.formula = "平均年报普通股ROE×B0/CoE（普通股利润零增长资本化，不走EV桥）"
            result.intermediates["normalized_common_profit"] = average * b0 if b0 is not None else None
            per_share = result.value / shares if result.value is not None and shares is not None else None
            if result.status == "SOLVED" and shares is None:
                result.status, result.reason = "MISSING_INPUT", "缺当前总股数"
        result.intermediates.update(intermediates)
        result.assumptions["normalization"] = "按代码卡EBIT率路径与ROE路径并列；当期TTM税率情景；无自动周期有效性结论"
        add(method, "主锚", result, per_share)


def value_company(security_id, as_of, params=None):
    """组装本地研究输入、计算适用方法并落库；返回run及results方法表。"""
    explicit = params or {}
    settings = {**DEFAULT_PARAMS, **explicit}
    instant = _instant(as_of)
    classification = asset_class(security_id, instant, settings)
    book = _assemble(security_id, instant, settings, classification)
    discount_ref = book.refs.get("discount") or {}
    discount_op = discount_ref.get("operator")
    treasury = discount_op.intermediates["treasury"]["value"] if discount_op is not None and "treasury" in discount_op.intermediates else None
    eff_g, eff_grid, capped = effective_terminal_params(
        settings,
        treasury,
        explicit_g=("g" in explicit),
        explicit_grid=("g_sensitivity" in explicit),
    )
    settings["g"] = eff_g
    settings["g_sensitivity"] = eff_grid
    settings["g_capped_by_rf"] = capped
    rows = _method_rows(book, classification)
    run = freeze({"run_id": uuid4().hex, "security_id": security_id, "as_of": instant.isoformat(),
        "asset_class": classification["asset_class"], "asset_basis": classification["basis"],
        "params": settings, "inputs": book.refs, "pit_label": PIT_LABEL,
        "created_at": datetime.now(BJ).isoformat(), "results": rows})
    save_valuation(run)
    return run


def value_many(security_ids, as_of):
    return [value_company(security_id, as_of) for security_id in security_ids]


def valuation_summary(security_id):
    """体检页一行；只汇总成功主锚的每股值，反解失败保留状态/理由。"""
    run = load_latest_valuation(security_id)
    if run is None:
        return {"security_id": security_id, "status": "MISSING_INPUT", "reason": "尚无估值运行"}
    refs = run["inputs"]
    price = refs["price"]["value"]
    anchors = [row["per_share"] for row in run["results"]
               if row["role"] == "主锚" and row["result"]["status"] == "SOLVED" and row["per_share"] is not None]
    low, high = (min(anchors), max(anchors)) if anchors else (None, None)
    position = ("低于" if price < low else "高于" if price > high else "区间内") if price is not None and anchors else None
    implied_name = "IMPLIED_ROE" if run["asset_class"] in ("BANK", "INSURER") else "REVERSE_DCF"
    implied = next((row["result"] for row in run["results"] if row["method"] == implied_name), None)
    scenario = "；含显式输入情景" if run["params"]["input_scenarios"] else ""
    statuses = [row["result"]["status"] for row in run["results"] if row["role"] == "主锚"]
    status = ("SOLVED" if anchors else "MISSING_INPUT" if "MISSING_INPUT" in statuses else
              statuses[0] if statuses else "NOT_APPLICABLE")
    return {"security_id": security_id, "asset_class": run["asset_class"], "price": price,
        "price_date": refs["price"].get("trading_date"), "value_low": low, "value_high": high,
        "price_position": position, "implied_growth": implied["value"] if implied and implied_name == "REVERSE_DCF" else None,
        "implied_roe": implied["value"] if implied and implied_name == "IMPLIED_ROE" else None,
        "implied_status": implied["status"] if implied else "NOT_APPLICABLE",
        "implied_reason": implied["reason"] if implied else "该类别未使用此方法",
        "assumptions": f"研究口径；β={run['params']['beta_choice']}；ERP={run['params'].get('erp_anchor', 'Damodaran')}；永续g={run['params']['g']}；TTM利润维持情景，财报期末B0未滚动至估值日{scenario}",
        "created_at": run["created_at"], "run_id": run["run_id"],
        "status": status}
