"""VAL-1：设计 §5.4 金样和核心权益/状态口径，可直接复跑。"""
from decimal import Decimal, ROUND_HALF_EVEN

from invest.modules.valuation import (
    bank_equity_bridge, check_domain, cost_of_equity, epv, equity_bridge, ev_ebitda, fcff_dcf,
    gordon, growth_dcf, justified_pb, multistage_ddm, multistage_ri, pe,
    residual_income, reverse_dcf, ri, route, sensitivity,
)

D = Decimal
Q8 = D("0.00000001")
count = 0


def check(label, actual, expected):
    global count
    print(f"{label}：实际 {actual} / 期望 {expected}")
    if isinstance(expected, Decimal):
        assert isinstance(actual, Decimal), (label, type(actual))
        assert actual.quantize(Q8, rounding=ROUND_HALF_EVEN) == expected.quantize(Q8, rounding=ROUND_HALF_EVEN), label
    else:
        assert actual == expected, label
    count += 1


def main():
    r, g = D("0.09"), D("0.03")
    print("一、RI / DDM 金样（B0 为估值基准日普通股权益）")
    single = ri(D("38"), D("0.15"), r, g)
    check("RI 状态", single.status, "SOLVED")
    for name, expected in (("earnings1", "5.70"), ("dividend1", "4.56"), ("book1", "39.14"), ("pb", "2")):
        check(name, single.intermediates[name], D(expected))
    check("RI 价值", single.value, D("76"))
    ddm = gordon(D("4.56") / (1 + g), r, g)
    check("DDM 价值", ddm.value, D("76"))
    check("错用 B1 的反例", ri(D("39.14"), D("0.15"), r, g).value, D("78.28"))
    check("合理 PB", justified_pb(D("0.15"), r, g).value, D("2"))
    check("单期 RI", residual_income(D("57"), D("380"), r).value, D("22.8"))

    print("二、银行多阶段 DDM 与权益桥")
    dividends = (D("2.16"), D("2.2896"), D("2.40408"))
    earnings = tuple(d / D("0.35") for d in dividends)
    e4 = earnings[-1] * (1 + g)
    bank = multistage_ddm(dividends, e4, D("0.8"), r, g)
    check("显式股利现值", bank.intermediates["explicit_pv"], D("5.7651527495"))
    check("终值现值", bank.intermediates["terminal_pv"], D("72.8412413930"))
    check("银行 DDM 总值", bank.value, D("78.6063941425"))
    check("终期派息为情景", bank.assumptions["terminal_payout_scenario"], D("0.8"))
    check("不提高终期派息", multistage_ddm(dividends, e4, D("0.35"), r, g).value, D("37.6331958589"))
    bridge = bank_equity_bridge(D("38.0952380952"), earnings, dividends, e4, terminal_payout=D("0.8"))
    check("B3", bridge.value, D("50.8235009524"))
    check("E4", e4, D("7.074864"))
    check("隐含 ROE4（百分数）", bridge.intermediates["terminal_implied_roe"] * 100, D("13.92045779"))
    consistent = bank_equity_bridge(
        D("38.0952380952"), earnings, dividends, e4,
        book_path=bridge.intermediates["book_path"], terminal_payout=D("0.8"),
    )
    check("权益路径自洽", consistent.status, "SOLVED")
    inconsistent = bank_equity_bridge(
        D("38.0952380952"), earnings, dividends, e4,
        terminal_payout=D("0.8"), terminal_equity_growth=D("0.03"),
    )
    check("假设增长与保留利润不相容", inconsistent.status, "POLICY_NOT_APPLICABLE")
    check("零历史股利仍可直接使用终期 EPS", multistage_ddm((D("0"),), D("1"), D("0.8"), r).value,
          D("0.8") / (r - g) / (1 + r))

    print("三、可用域：数学域与政策阈值分开")
    check("ERP 默认占位 5.5% 计算 CoE", cost_of_equity(D("0.02")).value, D("0.075"))
    check("ERP 与 beta 可改", cost_of_equity(D("0.02"), D("1.2"), D("0.06")).value, D("0.092"))
    check("9% / 7.6%", check_domain(r, D("0.076")).status, "POLICY_NOT_APPLICABLE")
    check("9% / 9%", check_domain(r, r).status, "NO_SOLUTION")
    check("无效折现因子", check_domain(D("-1"), D("-2")).status, "NO_SOLUTION")
    check("利差恰好到下限", check_domain(r, D("0.0675")).status, "SOLVED")
    check("国债情景上限", check_domain(r, D("0.05"), government_bond=D("0.01")).status,
          "POLICY_NOT_APPLICABLE")
    check("1 / 1.5%（倍，显示约 66.67）", D("1") / D("0.015"), D("66.66666666666666666666666667"))
    grid = sensitivity(ri, (r,), (g, D("0.076"), r), book0=D("38"), roe1=D("0.15"))
    for gg, expected in ((g, "SOLVED"), (D("0.076"), "POLICY_NOT_APPLICABLE"), (r, "NO_SOLUTION")):
        check(f"敏感性共用可用域 g={gg}", grid[r, gg].status, expected)

    print("四、FCFF → 普通股完整价值桥（合成金额示例）")
    fcff = fcff_dcf((D("100"), D("110")), D("120"), D("0.10"), g)
    check("FCFF 折现 EV", fcff.value,
          D("100") / D("1.10") + D("110") / D("1.10") ** 2 + D("120") / D("0.07") / D("1.10") ** 2)
    common = equity_bridge(D("1000"), D("300"), D("40"), D("30"), D("20"), D("10"), D("50"), D("15"), D("25"))
    for key, expected in (("ev", "1000"), ("debt", "300"), ("cash_addable", "40"),
                          ("cash_restricted", "15"), ("cash_operating", "25"), ("cash_total", "80"),
                          ("net_debt", "260"), ("after_net_debt", "740"), ("minority_interest", "30"),
                          ("after_minority", "710"), ("preferred_capital", "20"), ("after_preferred", "690"),
                          ("perpetual_capital", "10"), ("after_perpetual", "680"), ("non_operating_assets", "50")):
        check(key, common.intermediates[key], D(expected))
    check("普通股价值（只加可加回现金）", common.value, D("730"))
    check("缺少桥项不补零", equity_bridge(D("1000"), None, D("40"), D("30"), D("20"), D("10"), D("50"), D("15"), D("25")).status,
          "MISSING_INPUT")

    print("五、反向 DCF：NOPAT 增长与再投资耦合（合成往返例）")
    reinvestments = (D("20"),) * 5
    args = dict(nopat0=D("100"), reinvestments=reinvestments, roic=D("0.15"), wacc=r, g=g)
    known_growth = D("0.05")
    forward = growth_dcf(growth=known_growth, **args)
    target = (forward.value + D("30")) / D("10")
    solved = reverse_dcf(target, D("10"), common_equity_adjustment=D("30"), **args)
    check("反解状态", solved.status, "SOLVED")
    check("反解增长", solved.value, known_growth)
    check("反解误差 < 1e-6", abs(solved.value - known_growth) < D("0.000001"), True)
    other_growth = D("0.07321")
    other_target = (growth_dcf(growth=other_growth, **args).value + D("30")) / D("10")
    check("非二分点增长验证收敛", reverse_dcf(other_target, D("10"),
          common_equity_adjustment=D("30"), **args).value, other_growth)
    check("稳定期 FCFF 耦合", forward.intermediates["terminal_fcff"],
          D("100") * D("1.05") ** 5 * D("1.03") * (1 - g / D("0.15")))
    high_target = (growth_dcf(growth=D("0.60"), **args).value + D("30")) / D("10")
    check("需要增长大于 50%", reverse_dcf(high_target, D("10"), common_equity_adjustment=D("30"), **args).status,
          "OUT_OF_RANGE")
    check("数学无根（低于开放下界）", reverse_dcf(D("-1000"), D("10"), common_equity_adjustment=D("30"), **args).status,
          "NO_SOLUTION")
    bad_args = {**args, "nopat0": D("-5")}
    check("固定非正基数方法不适用", reverse_dcf(target, D("10"), common_equity_adjustment=D("30"), **bad_args).status,
          "NOT_APPLICABLE")
    negative_first_args = {**args, "reinvestments": (D("200"), D("20"), D("20"), D("20"), D("20"))}
    negative_first = growth_dcf(growth=known_growth, **negative_first_args)
    check("初期负 FCFF", negative_first.intermediates["fcffs"][0], D("-95"))
    check("初期负 FCFF 仍能反解", reverse_dcf(negative_first.value / D("10"), D("10"),
          common_equity_adjustment=D("0"), **negative_first_args).value, known_growth)
    check("反解使用同一政策检查", reverse_dcf(target, D("10"), common_equity_adjustment=D("30"),
          **{**args, "g": D("0.076")}).status, "POLICY_NOT_APPLICABLE")
    for endpoint in (D("-0.1"), D("0.5")):
        endpoint_price = (growth_dcf(growth=endpoint, **args).value + D("30")) / D("10")
        check(f"搜索端点 {endpoint}", reverse_dcf(endpoint_price, D("10"),
              common_equity_adjustment=D("30"), **args).value, endpoint)

    print("六、多阶段 RI 与 DDM 同一权益路径、PB 尾项不重复权益")
    b0 = D("38")
    es, ds = (D("5.70"),), (D("4.56"),)
    terminal_roe = D("0.15")
    ri_multi = multistage_ri(b0, es, ds, r, g, terminal_roe=terminal_roe)
    pb_multi = multistage_ri(b0, es, ds, r, g, terminal_pb=D("2"))
    ddm_multi = multistage_ddm(ds, D("39.14") * terminal_roe, D("0.8"), r, g)
    check("RI 多阶段与 DDM 相同", ri_multi.value, ddm_multi.value)
    check("PB 尾项与 RI 尾项相同", pb_multi.value, ri_multi.value)
    check("PB 尾项只计 V_T−B_T", pb_multi.intermediates["tail"], D("39.14"))
    check("EPV 零增长", epv(D("90"), D("0.10")).value, D("900"))
    check("PE 只作比率", pe(D("20"), D("2")).value, D("10"))
    check("EV/EBITDA 只作比率", ev_ebitda(D("1000"), D("100")).value, D("10"))
    check("比率零分母数学无定义", pe(D("20"), D("0")).status, "NO_SOLUTION")
    check("缺数", ri(None, D("0.15"), r).status, "MISSING_INPUT")

    print("七、资产路由")
    for asset, method, rule in (("BANK", "FCFF_DCF", "R1"), ("CYCLICAL", "SINGLE_YEAR_PE", "R3"),
                                ("ETF", "RI", "R8"), ("ETF", "FCFF_DCF", "R8"),
                                ("ETF", "UNKNOWN_ENTERPRISE_METHOD", "R8")):
        routed = route(asset, method)
        check(f"{asset} × {method} 状态", routed.status, "NOT_APPLICABLE")
        check(f"{asset} × {method} 规则", routed.rule_id, rule)
        print(f"路由理由：{routed.reason}")
    for asset, method, role in (("BANK", "DDM", "适用"), ("GENERIC", "FCFF_DCF", "适用"),
                                ("CYCLICAL", "FCFF_DCF", "辅证"), ("ETF", "LOOK_THROUGH", "适用")):
        check(f"{asset} × {method} 角色", route(asset, method).intermediates["role"], role)
    print(f"验收全部通过：{count} 项；Decimal 金样统一比较到小数点后 8 位。")


if __name__ == "__main__":
    main()
