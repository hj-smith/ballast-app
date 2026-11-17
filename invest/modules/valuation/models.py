"""Decimal 纯函数估值；金额、每股和总量由 unit 显式声明。

FinanceToolkit 2.3.4 薄封装：Gordon、单期 RI、合理 PB。
其 DCF 使用 math.fsum，EPV 强转 float，多阶段 DDM 无独立终期 EPS；
反解没有本项目的增长/再投资与状态契约，因此这些函数按设计公式自行实现。
未复制 FinRobot 源码；路由和公式直接依据已经裁决的设计说明。
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Sequence

import pandas as pd
from financetoolkit.models import intrinsic_model as toolkit

from .domain import DEFAULT_ERP, DEFAULT_G, check_domain
from .result import OperatorResult

ZERO = Decimal("0")
ONE = Decimal("1")


def _result(
    formula: str, inputs: dict[str, Any], unit: str,
    *, input_refs: dict | None = None, assumptions: dict | None = None,
    sources: dict | None = None,
) -> OperatorResult:
    return OperatorResult(
        None, unit, formula=formula, input_refs={**inputs, **(input_refs or {})},
        assumptions=assumptions or {},
        sources={"design": "设计说明 v0.4 §5.4", **(sources or {})},
    )


def _missing(result: OperatorResult, inputs: dict[str, Any]) -> bool:
    """缺数是业务结果；不填零，也不捕获计算异常。"""
    names = [key for key, value in inputs.items()
             if value is None or (isinstance(value, (tuple, list)) and any(v is None for v in value))]
    if names:
        result.status, result.reason = "MISSING_INPUT", "缺少输入：" + "、".join(names)
    return bool(names)


def _domain(result: OperatorResult, r: Decimal, g: Decimal, policy: dict) -> bool:
    checked = check_domain(r, g, **policy)
    result.intermediates["domain"] = checked
    if checked.status != "SOLVED":
        result.status, result.rule_id, result.reason = checked.status, checked.rule_id, checked.reason
        return False
    return True


def cost_of_equity(
    government_bond: Decimal | None, beta: Decimal = ONE, erp: Decimal = DEFAULT_ERP,
    **metadata,
) -> OperatorResult:
    """同币种十年国债与总 ERP；5.5% 仅占位，不取数，不重复叠加国家溢价。"""
    inputs = {"government_bond": government_bond, "beta": beta, "erp": erp}
    out = _result("CoE=十年国债+β×总ERP", inputs, "RATIO", **metadata)
    out.assumptions["erp_default_is_placeholder"] = erp == DEFAULT_ERP
    if _missing(out, inputs):
        return out
    out.value = government_bond + beta * erp
    return out


def gordon(
    dividend0: Decimal | None, r: Decimal | None, g: Decimal = DEFAULT_G,
    *, unit: str = "CNY_PER_SHARE", policy: dict | None = None, **metadata,
) -> OperatorResult:
    """输入上期股利 D0；下一期股利 D1=D0×(1+g)。"""
    inputs = {"dividend0": dividend0, "r": r, "g": g}
    out = _result("V0=D0×(1+g)/(r−g)", inputs, unit, **metadata)
    if _missing(out, inputs) or not _domain(out, r, g, policy or {}):
        return out
    out.value = toolkit.get_gordon_growth_model(dividend0, r, g)
    out.intermediates["dividend1"] = dividend0 * (ONE + g)
    out.sources["implementation"] = "FinanceToolkit get_gordon_growth_model，Decimal 薄封装"
    return out


def justified_pb(
    roe1: Decimal | None, r: Decimal | None, g: Decimal = DEFAULT_G,
    *, policy: dict | None = None, **metadata,
) -> OperatorResult:
    inputs = {"roe1": roe1, "r": r, "g": g}
    out = _result("PB=(ROE1−g)/(r−g)", inputs, "MULTIPLE", **metadata)
    if _missing(out, inputs) or not _domain(out, r, g, policy or {}):
        return out
    # object Series 保留 Decimal，不将标量送进只接受 .where 的接口。
    roe_series, r_series, g_series = (pd.Series([v], dtype=object) for v in (roe1, r, g))
    out.value = toolkit.get_justified_price_to_book(roe_series, r_series, g_series).iloc[0]
    out.sources["implementation"] = "FinanceToolkit get_justified_price_to_book，Decimal Series 薄封装"
    return out


def residual_income(
    earnings: Decimal | None, book_begin: Decimal | None, r: Decimal | None,
    *, unit: str = "CNY", **metadata,
) -> OperatorResult:
    inputs = {"earnings": earnings, "book_begin": book_begin, "r": r}
    out = _result("RI_t=E_t−r×B_(t−1)", inputs, unit, **metadata)
    if _missing(out, inputs):
        return out
    out.value = toolkit.get_residual_income(
        pd.Series([earnings], dtype=object), r, book_begin,
    ).iloc[0]
    out.sources["implementation"] = "FinanceToolkit get_residual_income，Decimal 薄封装"
    return out


def ri(
    book0: Decimal | None, roe1: Decimal | None, r: Decimal | None,
    g: Decimal = DEFAULT_G, *, unit: str = "CNY_PER_SHARE",
    policy: dict | None = None, **metadata,
) -> OperatorResult:
    inputs = {"book0": book0, "roe1": roe1, "r": r, "g": g}
    out = _result("V0=B0×(ROE1−g)/(r−g)，B1=B0+E1−D1", inputs, unit, **metadata)
    if _missing(out, inputs) or not _domain(out, r, g, policy or {}):
        return out
    pb = justified_pb(roe1, r, g, policy=policy)
    e1 = roe1 * book0
    d1 = (roe1 - g) * book0
    out.value = book0 * pb.value
    out.intermediates.update({"earnings1": e1, "dividend1": d1, "book1": book0 + e1 - d1,
                              "pb": pb.value, "ri1": e1 - r * book0})
    return out


def multistage_ddm(
    dividends: Sequence[Decimal] | None, terminal_eps: Decimal | None,
    terminal_payout: Decimal | None, r: Decimal | None, g: Decimal = DEFAULT_G,
    *, unit: str = "CNY_PER_SHARE", policy: dict | None = None, **metadata,
) -> OperatorResult:
    """terminal_eps 是第 T+1 期预测 EPS，直接输入，不从历史派息率反除。"""
    inputs = {"dividends": None if dividends is None else tuple(dividends),
              "terminal_eps": terminal_eps, "terminal_payout": terminal_payout, "r": r, "g": g}
    out = _result("V0=ΣD_t/(1+r)^t+[EPS_(T+1)×payout/(r−g)]/(1+r)^T", inputs, unit, **metadata)
    out.assumptions["terminal_payout_scenario"] = terminal_payout
    if _missing(out, inputs) or not _domain(out, r, g, policy or {}):
        return out
    pvs = tuple(d / (ONE + r) ** t for t, d in enumerate(dividends, 1))
    terminal_dividend = terminal_eps * terminal_payout
    terminal_value = terminal_dividend / (r - g)
    terminal_pv = terminal_value / (ONE + r) ** len(dividends)
    explicit_pv = sum(pvs, ZERO)
    out.value = explicit_pv + terminal_pv
    out.intermediates.update({"dividend_pvs": pvs, "explicit_pv": explicit_pv,
                              "terminal_dividend": terminal_dividend, "terminal_value": terminal_value,
                              "terminal_pv": terminal_pv})
    return out


def bank_equity_bridge(
    book0: Decimal | None, earnings: Sequence[Decimal] | None,
    dividends: Sequence[Decimal] | None, terminal_earnings: Decimal | None,
    *, book_path: Sequence[Decimal] | None = None,
    equity_growth_path: Sequence[Decimal] | None = None,
    terminal_payout: Decimal | None = None, terminal_equity_growth: Decimal | None = None,
    tolerance: Decimal = Decimal("0.00000001"), unit: str = "CNY_PER_SHARE", **metadata,
) -> OperatorResult:
    """给出逐期权益残差与终期隐含 ROE；book_path 为各期末权益。

    增长路径指普通股权益增长，不能用 RWA 增长代替。未输入的路径不声称已检查。
    资本充足性本卡不检查，终期 80% 派息只作为情景。
    """
    inputs = {"book0": book0, "earnings": None if earnings is None else tuple(earnings),
              "dividends": None if dividends is None else tuple(dividends),
              "terminal_earnings": terminal_earnings}
    out = _result("B_t=B_(t−1)+E_t−D_t；ROE_(T+1)=E_(T+1)/B_T", inputs, unit, **metadata)
    out.input_refs.update({"book_path": book_path, "equity_growth_path": equity_growth_path,
                           "terminal_payout": terminal_payout,
                           "terminal_equity_growth": terminal_equity_growth})
    out.assumptions.update({"terminal_payout_scenario": terminal_payout,
                            "regulatory_capital_checked": False})
    if _missing(out, {**inputs, **({"book_path": tuple(book_path)} if book_path is not None else {}),
                       **({"equity_growth_path": tuple(equity_growth_path)} if equity_growth_path is not None else {})}):
        return out
    book = book0
    path, residuals, growth_residuals = [], [], []
    for i in range(len(earnings)):
        next_book = book + earnings[i] - dividends[i]
        if book_path is not None:
            residuals.append(book_path[i] - next_book)
        if equity_growth_path is not None:
            growth_residuals.append(next_book - book * (ONE + equity_growth_path[i]))
        path.append(next_book)
        book = next_book
    out.value = book
    out.intermediates.update({"book_path": tuple(path), "book_residuals": tuple(residuals),
                              "growth_residuals": tuple(growth_residuals)})
    if book == ZERO:
        out.value, out.status, out.reason = None, "NO_SOLUTION", "终期普通股权益为零，隐含 ROE 无定义"
        return out
    implied_roe = terminal_earnings / book
    out.intermediates["terminal_implied_roe"] = implied_roe
    if terminal_payout is not None:
        terminal_dividend = terminal_earnings * terminal_payout
        out.intermediates.update({"terminal_dividend": terminal_dividend,
                                  "terminal_book": book + terminal_earnings - terminal_dividend,
                                  "terminal_implied_equity_growth": (terminal_earnings - terminal_dividend) / book})
        if terminal_equity_growth is not None:
            growth_residuals.append(terminal_earnings - terminal_dividend - book * terminal_equity_growth)
            out.intermediates["terminal_growth_residual"] = growth_residuals[-1]
    if any(abs(x) > tolerance for x in residuals + growth_residuals):
        out.status, out.rule_id, out.reason = "POLICY_NOT_APPLICABLE", "C21", "给定权益或增长路径与清洁盈余桥不一致"
        out.value = None
    else:
        out.reason = "已核对给定的权益/增长路径；监管资本约束留待后续接入"
    return out


def multistage_ri(
    book0: Decimal | None, earnings: Sequence[Decimal] | None,
    dividends: Sequence[Decimal] | None, r: Decimal | None, g: Decimal = DEFAULT_G,
    *, terminal_roe: Decimal | None = None, terminal_pb: Decimal | None = None,
    unit: str = "CNY_PER_SHARE", policy: dict | None = None, **metadata,
) -> OperatorResult:
    """terminal_pb 给定时尾项只计 V_T−B_T；否则使用预测 terminal_roe。"""
    inputs = {"book0": book0, "earnings": None if earnings is None else tuple(earnings),
              "dividends": None if dividends is None else tuple(dividends), "r": r, "g": g}
    out = _result("V0=B0+ΣRI_t/(1+r)^t+尾项/(1+r)^T；PB尾项=(PB_T−1)×B_T", inputs, unit, **metadata)
    out.input_refs.update({"terminal_roe": terminal_roe, "terminal_pb": terminal_pb})
    required = inputs if terminal_pb is not None else {**inputs, "terminal_roe": terminal_roe}
    if _missing(out, required) or not _domain(out, r, g, policy or {}):
        return out
    book, rows = book0, []
    for i in range(len(earnings)):
        income = residual_income(earnings[i], book, r, unit=unit).value
        next_book = book + earnings[i] - dividends[i]
        rows.append({"book_begin": book, "earnings": earnings[i], "dividend": dividends[i],
                     "ri": income, "ri_pv": income / (ONE + r) ** (i + 1), "book_end": next_book})
        book = next_book
    if terminal_pb is not None:
        terminal_ri, tail = None, (terminal_pb - ONE) * book
    else:
        terminal_ri = (terminal_roe - r) * book
        tail = terminal_ri / (r - g)
    explicit_pv = sum((row["ri_pv"] for row in rows), ZERO)
    tail_pv = tail / (ONE + r) ** len(earnings)
    out.value = book0 + explicit_pv + tail_pv
    out.intermediates.update({"periods": rows, "book_terminal": book, "explicit_ri_pv": explicit_pv,
                              "terminal_ri": terminal_ri, "tail": tail, "tail_pv": tail_pv})
    return out


def _ratio(numerator: Decimal | None, denominator: Decimal | None, formula: str, **metadata) -> OperatorResult:
    inputs = {"numerator": numerator, "denominator": denominator}
    out = _result(formula, inputs, "MULTIPLE", **metadata)
    if _missing(out, inputs):
        return out
    if denominator == ZERO:
        out.status, out.reason = "NO_SOLUTION", "分母为零，比率无定义"
    else:
        out.value = numerator / denominator
    return out


def pe(price: Decimal | None, eps: Decimal | None, **metadata) -> OperatorResult:
    """只算比率，是否可用由 route 决定；负盈利保留符号。"""
    return _ratio(price, eps, "PE=价格/EPS", **metadata)


def ev_ebitda(ev: Decimal | None, ebitda: Decimal | None, **metadata) -> OperatorResult:
    return _ratio(ev, ebitda, "EV/EBITDA=经营价值/EBITDA", **metadata)


def fcff_dcf(
    fcffs: Sequence[Decimal] | None, terminal_fcff: Decimal | None,
    wacc: Decimal | None, g: Decimal = DEFAULT_G,
    *, unit: str = "CNY", policy: dict | None = None, **metadata,
) -> OperatorResult:
    """FCFF 为合并经营现金流；terminal_fcff 是 T+1 期，返回 EV，桥单独调用。"""
    inputs = {"fcffs": None if fcffs is None else tuple(fcffs),
              "terminal_fcff": terminal_fcff, "wacc": wacc, "g": g}
    out = _result("EV=ΣFCFF_t/(1+WACC)^t+[FCFF_(T+1)/(WACC−g)]/(1+WACC)^T", inputs, unit, **metadata)
    if _missing(out, inputs) or not _domain(out, wacc, g, policy or {}):
        return out
    pvs = tuple(cf / (ONE + wacc) ** t for t, cf in enumerate(fcffs, 1))
    terminal_value = terminal_fcff / (wacc - g)
    terminal_pv = terminal_value / (ONE + wacc) ** len(fcffs)
    out.value = sum(pvs, ZERO) + terminal_pv
    out.intermediates.update({"fcff_pvs": pvs, "explicit_pv": sum(pvs, ZERO),
                              "terminal_value": terminal_value, "terminal_pv": terminal_pv})
    return out


def equity_bridge(
    ev: Decimal | None, debt: Decimal | None, cash_addable: Decimal | None,
    minority_interest: Decimal | None, preferred_capital: Decimal | None,
    perpetual_capital: Decimal | None, non_operating_assets: Decimal | None,
    cash_restricted: Decimal | None, cash_operating: Decimal | None,
    *, unit: str = "CNY", **metadata,
) -> OperatorResult:
    """债务输入不扣现金；净债务=债务−可加回现金，后续不再加现金。

    三类现金须互斥；非经营资产不含上述现金。没有的桥项显式传 Decimal('0')。
    """
    inputs = {"ev": ev, "debt": debt, "cash_addable": cash_addable,
              "minority_interest": minority_interest, "preferred_capital": preferred_capital,
              "perpetual_capital": perpetual_capital, "non_operating_assets": non_operating_assets,
              "cash_restricted": cash_restricted, "cash_operating": cash_operating}
    out = _result("普通股价值=EV−(债务−可加回现金)−少数权益−优先资本−永续资本+非经营资产", inputs, unit, **metadata)
    if _missing(out, inputs):
        return out
    net_debt = debt - cash_addable
    after_net_debt = ev - net_debt
    after_minority = after_net_debt - minority_interest
    after_preferred = after_minority - preferred_capital
    after_perpetual = after_preferred - perpetual_capital
    out.value = after_perpetual + non_operating_assets
    out.intermediates.update({**inputs, "cash_total": cash_addable + cash_restricted + cash_operating,
                              "net_debt": net_debt, "after_net_debt": after_net_debt,
                              "after_minority": after_minority, "after_preferred": after_preferred,
                              "after_perpetual": after_perpetual, "common_equity": out.value})
    return out


def epv(
    normalized_nopat: Decimal | None, wacc: Decimal | None,
    *, unit: str = "CNY", policy: dict | None = None, **metadata,
) -> OperatorResult:
    """正常化税后经营利润已由调用方确定；零增长、维持性再投资等于折旧。"""
    inputs = {"normalized_nopat": normalized_nopat, "wacc": wacc}
    out = _result("EPV=正常化NOPAT/WACC（零增长经营价值）", inputs, unit, **metadata)
    if _missing(out, inputs) or not _domain(out, wacc, ZERO, policy or {}):
        return out
    out.value = normalized_nopat / wacc
    out.assumptions["growth"] = ZERO
    return out


def growth_dcf(
    nopat0: Decimal | None, growth: Decimal | None,
    reinvestments: Sequence[Decimal] | None, roic: Decimal | None,
    wacc: Decimal | None, g: Decimal = DEFAULT_G,
    *, unit: str = "CNY", policy: dict | None = None, **metadata,
) -> OperatorResult:
    """显式期增长 NOPAT，逐期再投资=净资本支出+营运资金增加，由情景预测给出。

    稳定期再投资由 g/ROIC 决定；与反解完全共用本函数。
    本参数化的 NOPAT 按同一增长率保持符号，不声称覆盖亏损转盈模型。
    """
    inputs = {"nopat0": nopat0, "growth": growth,
              "reinvestments": None if reinvestments is None else tuple(reinvestments),
              "roic": roic, "wacc": wacc, "g": g}
    out = _result("NOPAT_t=NOPAT0×(1+x)^t；FCFF_t=NOPAT_t−再投资_t；FCFF_(T+1)=NOPAT_T×(1+g)×(1−g/ROIC)", inputs, unit, **metadata)
    if _missing(out, inputs) or not _domain(out, wacc, g, policy or {}):
        return out
    if growth <= -ONE:
        out.status, out.reason = "NO_SOLUTION", "本经营增长模型要求 1+x>0"
        return out
    if roic <= ZERO or g > roic:
        out.status, out.rule_id, out.reason = "POLICY_NOT_APPLICABLE", "R7", "稳定期需正 ROIC 且增长不超过 ROIC（再投资不超过 NOPAT）"
        return out
    nopats = tuple(nopat0 * (ONE + growth) ** t for t in range(1, len(reinvestments) + 1))
    fcffs = tuple(nopats[i] - reinvestments[i] for i in range(len(reinvestments)))
    terminal_nopat = nopat0 * (ONE + growth) ** len(reinvestments) * (ONE + g)
    terminal_fcff = terminal_nopat * (ONE - g / roic)
    ev = fcff_dcf(fcffs, terminal_fcff, wacc, g, unit=unit, policy=policy)
    out.value = ev.value
    out.intermediates.update({**ev.intermediates, "nopats": nopats, "fcffs": fcffs,
                              "terminal_nopat": terminal_nopat, "terminal_fcff": terminal_fcff,
                              "terminal_reinvestment": terminal_nopat * g / roic})
    return out


def reverse_dcf(
    price: Decimal | None, shares: Decimal | None, nopat0: Decimal | None,
    reinvestments: Sequence[Decimal] | None, roic: Decimal | None,
    wacc: Decimal | None, g: Decimal = DEFAULT_G,
    *, common_equity_adjustment: Decimal | None,
    lower: Decimal = Decimal("-0.10"), upper: Decimal = Decimal("0.50"),
    tolerance: Decimal = Decimal("0.000000000001"), unit: str = "RATIO",
    policy: dict | None = None, **metadata,
) -> OperatorResult:
    """反解显式期增长 x；common_equity_adjustment 来自完整权益桥的普通股价值−EV。

    固定再投资金额的正 NOPAT 模型对 x 单调，初期 FCFF 可为负。
    nopat0≤0 仅代表本参数化方法不适用，不代表其他亏损转盈 DCF 无解。
    """
    inputs = {"price": price, "shares": shares, "nopat0": nopat0,
              "reinvestments": None if reinvestments is None else tuple(reinvestments),
              "roic": roic, "wacc": wacc, "g": g,
              "common_equity_adjustment": common_equity_adjustment}
    out = _result("求 x 使 [growth_dcf(x)+完整权益桥调整]/股数=价格（二分）", inputs, unit, **metadata)
    out.assumptions.update({"lower": lower, "upper": upper, "tolerance": tolerance,
                            "explicit_reinvestment": "逐期金额固定的输入情景"})
    if _missing(out, inputs) or not _domain(out, wacc, g, policy or {}):
        return out
    if nopat0 <= ZERO or not reinvestments:
        out.status, out.rule_id, out.reason = "NOT_APPLICABLE", "R7", "本简化反解要求正 NOPAT 基数及显式预测期；不适用于固定非正基数模型"
        return out
    first = growth_dcf(nopat0, lower, reinvestments, roic, wacc, g, policy=policy)
    if first.status != "SOLVED":
        out.status, out.rule_id, out.reason = first.status, first.rule_id, first.reason
        return out

    def model_price(x):
        return (growth_dcf(nopat0, x, reinvestments, roic, wacc, g, policy=policy).value
                + common_equity_adjustment) / shares

    lo, hi = lower, upper
    p_lo, p_hi = model_price(lo), model_price(hi)
    # x→−1 时 NOPAT→0；此开边界以下的价格数学上无根。
    price_floor = (common_equity_adjustment - sum(
        (v / (ONE + wacc) ** t for t, v in enumerate(reinvestments, 1)), ZERO)) / shares
    out.intermediates.update({"price_lower": p_lo, "price_upper": p_hi,
                              "price_open_floor": price_floor})
    if price <= price_floor:
        out.status, out.reason = "NO_SOLUTION", "目标价格不高于本单调模型的开放下界，数学上无根"
        return out
    if price < p_lo or price > p_hi:
        out.status = "OUT_OF_RANGE"
        out.reason = "目标低于搜索区间" if price < p_lo else "目标高于搜索区间"
        return out
    if price == p_lo or price == p_hi:
        out.value = lo if price == p_lo else hi
    else:
        iterations = 0
        while hi - lo > tolerance:
            mid = (lo + hi) / 2
            p_mid = model_price(mid)
            iterations += 1
            if p_mid == price:
                lo = hi = mid
            elif p_mid < price:
                lo = mid
            else:
                hi = mid
        out.value = (lo + hi) / 2
        out.intermediates["iterations"] = iterations
    out.intermediates.update({"growth": out.value, "model_price": model_price(out.value),
                              "price_residual": model_price(out.value) - price,
                              "forward_result": growth_dcf(nopat0, out.value, reinvestments, roic, wacc, g, policy=policy)})
    out.reason = "方程求根成功；不代表经济情景已获验证"
    return out


def sensitivity(model, rates: Sequence[Decimal], growths: Sequence[Decimal], **inputs) -> dict:
    """估值网格逐点调用同一正向函数；模型接收 r 或 wacc，由 rate_parameter 指定。"""
    rate_parameter = inputs.pop("rate_parameter", "r")
    return {(r, g): model(**{**inputs, rate_parameter: r, "g": g})
            for r in rates for g in growths}


# VAL-4：只追加；显式期增长与再投资耦合，不改变 VAL-1 固定金额情景。
def wacc(equity_market_value, debt, coe, pretax_debt_cost, tax_rate, **metadata):
    inputs = {"equity_market_value": equity_market_value, "debt": debt, "coe": coe,
              "pretax_debt_cost": pretax_debt_cost, "tax_rate": tax_rate}
    out = _result("WACC=E/(E+D)×CoE+D/(E+D)×Kd×(1−税率)", inputs, "RATIO", **metadata)
    if _missing(out, inputs):
        return out
    if equity_market_value + debt <= ZERO:
        out.status, out.reason = "NOT_APPLICABLE", "市场股权与债务合计非正，WACC 权重无意义"
        return out
    total = equity_market_value + debt
    out.value = equity_market_value / total * coe + debt / total * pretax_debt_cost * (ONE - tax_rate)
    out.intermediates.update({"equity_weight": equity_market_value / total, "debt_weight": debt / total})
    return out


def implied_roe_from_pb(pb, r, g=DEFAULT_G, *, policy=None, **metadata):
    inputs = {"pb": pb, "r": r, "g": g}
    out = _result("隐含长期ROE=g+PB×(r−g)", inputs, "RATIO", **metadata)
    if _missing(out, inputs) or not _domain(out, r, g, policy or {}):
        return out
    out.value = g + pb * (r - g)
    return out


def coupled_growth_dcf(nopat0, growth, years, roic, wacc, g=DEFAULT_G, *, policy=None, **metadata):
    """显式每期再投资=x/ROIC×NOPAT_t；终期仍使用 g/ROIC。"""
    inputs = {"nopat0": nopat0, "growth": growth, "years": years, "roic": roic, "wacc": wacc, "g": g}
    out = _result("NOPAT_t=NOPAT0×(1+x)^t；再投资_t=x/ROIC×NOPAT_t；FCFF_t=NOPAT_t−再投资_t", inputs, "CNY", **metadata)
    if _missing(out, inputs) or not _domain(out, wacc, g, policy or {}):
        return out
    if roic <= ZERO:
        out.status, out.rule_id, out.reason = "NOT_APPLICABLE", "R7", "非正 ROIC，增长再投资耦合不适用"
        return out
    reinvestments = tuple(growth / roic * nopat0 * (ONE + growth) ** t for t in range(1, years + 1))
    forward = growth_dcf(nopat0, growth, reinvestments, roic, wacc, g, policy=policy)
    out.value, out.status, out.rule_id, out.reason = forward.value, forward.status, forward.rule_id, forward.reason
    out.intermediates.update({**forward.intermediates, "reinvestments": reinvestments})
    out.assumptions["reinvestment_coupling"] = "显式x/ROIC，终期g/ROIC；ROIC保持当前研究情景"
    return out


def reverse_coupled_dcf(price, shares, nopat0, years, roic, wacc, g=DEFAULT_G, *,
                        common_equity_adjustment, lower=Decimal("-0.10"), upper=Decimal("0.50"),
                        tolerance=Decimal("1e-12"), policy=None, **metadata):
    """对同一耦合函数求根；按驻点拆分单调区间，记录全部区间内根。"""
    inputs = {"price": price, "shares": shares, "nopat0": nopat0, "years": years,
              "roic": roic, "wacc": wacc, "g": g, "common_equity_adjustment": common_equity_adjustment}
    out = _result("求x：[coupled_growth_dcf(x)+普通股桥调整]/股数=价格", inputs, "RATIO", **metadata)
    out.assumptions.update({"lower": lower, "upper": upper, "tolerance": tolerance,
                            "root_choice": "区间内多根并列，主值取最小增长根；不是经济可行性证明"})
    if _missing(out, inputs) or not _domain(out, wacc, g, policy or {}):
        return out
    if nopat0 <= ZERO or roic <= ZERO:
        out.status, out.rule_id, out.reason = "NOT_APPLICABLE", "R7", "本耦合模型要求正 NOPAT 与正 ROIC"
        return out
    probe = coupled_growth_dcf(nopat0, lower, years, roic, wacc, g, policy=policy)
    if probe.status != "SOLVED":
        out.status, out.rule_id, out.reason = probe.status, probe.rule_id, probe.reason
        return out

    def model_price(x):
        return (coupled_growth_dcf(nopat0, x, years, roic, wacc, g, policy=policy).value
                + common_equity_adjustment) / shares

    # 令 y=1+x；EV=N0 Σ[y^t(1+1/ROIC−y/ROIC)/(1+w)^t]+尾项系数×y^T。
    # 导数的系数按升幂排列；正实驻点用于分区，根值再以 Decimal 二分求精。
    import numpy as np
    coefficients = [ZERO] * (years + 2)
    for t in range(1, years + 1):
        scale = nopat0 / (ONE + wacc) ** t
        coefficients[t] += scale * (ONE + ONE / roic)
        coefficients[t + 1] -= scale / roic
    coefficients[years] += nopat0 * (ONE + g) * (ONE - g / roic) / (wacc - g) / (ONE + wacc) ** years
    derivative = [Decimal(t) * coefficients[t] for t in range(1, len(coefficients))]
    stationary = sorted(Decimal(str(root.real)) - ONE for root in np.polynomial.polynomial.polyroots(
        [float(x) for x in derivative]) if abs(root.imag) < 1e-9 and float(ONE + lower) < root.real < float(ONE + upper))
    knots = [lower, *stationary, upper]
    roots = []
    for lo, hi in zip(knots, knots[1:]):
        flo, fhi = model_price(lo) - price, model_price(hi) - price
        if abs(flo) <= Decimal("1e-10"):
            roots.append(lo)
        if flo * fhi < ZERO:
            while hi - lo > tolerance:
                mid = (lo + hi) / 2
                fm = model_price(mid) - price
                if flo * fm <= ZERO:
                    hi = mid
                else:
                    lo, flo = mid, fm
            roots.append((lo + hi) / 2)
    if abs(model_price(knots[-1]) - price) <= Decimal("1e-10"):
        roots.append(knots[-1])
    out.intermediates.update({"stationary_growths": stationary,
                              "search_prices": [{"growth": x, "price": model_price(x)} for x in knots],
                              "roots": roots})
    if not roots:
        out.status, out.reason = "OUT_OF_RANGE", "给定增长搜索区间内无根；不外推为全域数学无解"
        return out
    out.value = min(roots)
    out.intermediates.update({"model_price": model_price(out.value),
                              "price_residual": model_price(out.value) - price,
                              "forward_result": coupled_growth_dcf(nopat0, out.value, years, roic, wacc, g, policy=policy)})
    out.reason = "方程回代通过；多根、再投资及经济可行性仍需研究判断"
    return out
