"""VAL-4：本地真实样本、手算配对、反解回代、快照读回与离线回归。

不联网、不写行情/财报std。日期输入为北京时间日终；当前财报表值属研究口径。
今晚全市场财报/行动回补前，多数证券仍缺财报，按 MISSING_INPUT 展示。
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from invest.modules.data import resolve
from invest.modules.data.financials import field_mapping, load_financials
from invest.modules.valuation.company import DEFAULT_PARAMS, asset_class, value_company, value_many, valuation_summary
from invest.modules.valuation.models import coupled_growth_dcf, reverse_coupled_dcf
from invest.modules.valuation.store import load_latest_valuation
from invest.platform.runtime.paths import SYSTEM_ROOT

D = Decimal
AS_OF = date(2026, 11, 17)
WORK = SYSTEM_ROOT / "scratch" / "VAL-4"
CODES = ("600036", "601318", "600519", "601088", "510880")
EXPECTED_CLASSES = ("BANK", "INSURER", "GENERIC", "CYCLICAL", "ETF")
CHECKS = 0


def check(label, actual, expected):
    global CHECKS
    print(f"{label}：实际={actual} / 期望={expected}", flush=True)
    assert actual == expected, label
    CHECKS += 1


def close(label, actual, expected, tolerance=D("1e-8")):
    print(f"{label}：实际={actual} / 手算期望={expected} / 误差={abs(actual - expected)}", flush=True)
    check(label + "误差符合", abs(actual - expected) <= tolerance, True)


def method(run, name):
    return next(row for row in run["results"] if row["method"] == name)


def show_table(code, run):
    print(f"\n{code} 类别={run['asset_class']}；依据={run['asset_basis']}", flush=True)
    print("方法 | 角色 | 状态/规则 | 每股价值 | 相对现价折溢价（价值/现价−1） | 关键中间量 | 假设/理由", flush=True)
    for row in run["results"]:
        result = row["result"]
        mid = result["intermediates"]
        chosen = {k: mid[k] for k in ("pb", "model_price", "price_residual", "coverage_years", "average_rate",
                  "normalized_nopat", "normalized_common_profit", "explicit_pv", "terminal_pv", "terminal_dividend",
                  "book_path", "explicit_bridge_residuals", "terminal_implied_roe", "terminal_growth_residual", "grid") if k in mid}
        if "equity_bridge" in mid:
            chosen["普通股桥"] = {"status": mid["equity_bridge"]["status"], "value": mid["equity_bridge"]["value"]}
        if result["unit"] in ("MULTIPLE", "RATIO"):
            chosen["算子值"] = result["value"]
        print(f"{row['method']} | {row['role']} | {result['status']}/{result['rule_id']} | "
              f"{row['per_share']} | {row['discount_premium']} | {chosen} | "
              f"{result['assumptions']}；{result['reason']}", flush=True)
    if "discount" in run["inputs"]:
        discount = run["inputs"]["discount"]
        operator = discount["operator"]
        regression = operator["intermediates"]["regression"]
        print("三种β/CoE并列：", {"ONE": D(1), "REGRESSION": regression["value"],
            "INDUSTRY": operator["intermediates"]["industry"]["value"],
            "CoE": operator["intermediates"]["coe_scenarios"],
            "R²": regression["intermediates"].get("r_squared"), "n": regression["intermediates"]["n"],
            "说明": discount["notes"]}, flush=True)


def bank_checks(run):
    refs = run["inputs"]
    b0, average = refs["common_book"]["value"], refs["average_common_book"]["value"]
    roe, roe1, r, g = [refs[k]["value"] for k in ("roe_ttm", "roe1", "discount")] + [run["params"]["g"]]
    bvps, price = refs["bvps"]["value"], refs["price"]["value"]
    print("\n招行手算输入：", {"B0": b0, "平均普通权益": average, "ROE_TTM": roe, "预测ROE1": roe1,
          "CoE": r, "g": g, "BVPS": bvps, "现价": price}, flush=True)
    close("平均权益ROE换算到B0", roe1, roe * average / b0)
    close("合理PB=(ROE1−g)/(r−g)", method(run, "JUSTIFIED_PB")["result"]["value"], (roe1 - g) / (r - g))
    close("合理PB每股价值", method(run, "JUSTIFIED_PB")["per_share"], bvps * (roe1 - g) / (r - g))
    close("RI与合理PB同权益基准", method(run, "RI")["per_share"], method(run, "JUSTIFIED_PB")["per_share"])
    close("隐含长期ROE=g+PB×(r−g)", method(run, "IMPLIED_ROE")["result"]["value"], g + price / bvps * (r - g))
    check("分配全年近似说明", refs["common_profit_ttm"]["notes"], "近似：用最近年报全年分配")
    close("最近年报永续/优先分配", refs["annual_distribution"]["value"], D("6307000000"))
    for label in ("STEADY", "0.80"):
        result = method(run, "EQUITY_BRIDGE_" + label)["result"]
        print("权益桥检查", label, result, flush=True)
        check("显式清洁盈余桥残差" + label, all(abs(x) <= D("1e-8") for x in result["intermediates"]["explicit_bridge_residuals"]), True)
    check("稳态终期权益桥", method(run, "EQUITY_BRIDGE_STEADY")["result"]["status"], "SOLVED")
    check("80%终期派息标情景不相容", method(run, "EQUITY_BRIDGE_0.80")["result"]["status"], "POLICY_NOT_APPLICABLE")
    check("金融FCFF禁用R1", method(run, "FCFF_DCF")["result"]["rule_id"], "R1")


def industrial_checks(run):
    result = method(run, "REVERSE_DCF")["result"]
    check("茅台反向DCF成功", result["status"], "SOLVED")
    x = result["value"]
    refs = run["inputs"]
    forward = coupled_growth_dcf(refs["nopat"]["value"], x, run["params"]["industrial_years"],
                                refs["roic"]["value"], refs["wacc"]["value"], run["params"]["g"])
    adjustment = result["input_refs"]["common_equity_adjustment"]
    model_price = (forward.value + adjustment) / refs["shares"]["value"]
    print("\n茅台隐含显式5年增长", x, "同耦合正向回代每股价值", model_price, flush=True)
    close("茅台反解回代现价（元）", model_price, refs["price"]["value"], D("0.01"))
    for i, (nopat, reinvestment) in enumerate(zip(forward.intermediates["nopats"], forward.intermediates["reinvestments"]), 1):
        close(f"第{i}年再投资=x/ROIC×NOPAT", reinvestment, x / refs["roic"]["value"] * nopat)
    check("桥项报表空值按0并引用", refs["short_term_borrowings"]["notes"], "该期报表未列示，按 0")
    check("无需补零参数情景", run["params"]["input_scenarios"], {})
    close("零增长EPV的EV配对", method(run, "EPV")["result"]["value"], refs["nopat"]["value"] / refs["wacc"]["value"])
    check("敏感网格数量", len(method(run, "FCFF_SENSITIVITY")["result"]["intermediates"]["grid"]), 9)
    # 对耦合模型的转折分支验证：保证根搜索不错误假定全区间单调。
    params = dict(price=D("108"), shares=D("1"), nopat0=D("10"), years=5, roic=D("0.08"),
                  wacc=D("0.09"), g=D("0.03"), common_equity_adjustment=D("0"))
    reverse = reverse_coupled_dcf(**params)
    print("耦合非单调分支搜索：", {"status": reverse.status, "roots": reverse.intermediates["roots"],
          "stationary_growths": reverse.intermediates["stationary_growths"]}, flush=True)
    check("非单调区间两根完整列出", len(reverse.intermediates["roots"]), 2)
    for root in reverse.intermediates["roots"]:
        calculated = coupled_growth_dcf(D(10), root, 5, D("0.08"), D("0.09"), D("0.03"))
        close("非单调分支根回代", calculated.value, D("108"), D("1e-8"))


def cyclic_checks(run):
    for name in ("NORMALIZED_EBIT_EPV", "NORMALIZED_ROE_EPV"):
        row = method(run, name)
        print("神华正常化", name, "每股价值", row["per_share"], "覆盖年数", row["result"]["intermediates"]["coverage_years"], flush=True)
        check(name + "正常化可用", row["result"]["status"], "SOLVED")
        check(name + "覆盖至少5年", row["result"]["intermediates"]["coverage_years"] >= 5, True)
    check("周期单年PE禁用", method(run, "SINGLE_YEAR_PE")["result"]["rule_id"], "R3")


def ta_comparison(security_id):
    run = value_company(security_id, date(2026, 11, 16))
    refs = run["inputs"]
    check("TA分析日现价", refs["price"]["value"], D("43.40"))
    pb = method(run, "PB")["result"]["value"]
    yield_actual = method(run, "DIVIDEND_YIELD")["result"]["value"]
    roe = refs["roe_ttm"]["value"]
    print("\n疑点6并排：指标 | 本系统实际 | TA报告 | 差值 | 判断", flush=True)
    print(f"PB | {pb} | 0.93 | {pb-D('0.93')} | 四舍五入一致；使用普通权益/当前总股数", flush=True)
    print(f"近12月实际股息率 | {yield_actual:.8%} | 4.8% | {yield_actual-D('0.048'):.8%} | 口径差：本系统已实施分红；TA为2026E EPS×35%预测", flush=True)
    print(f"普通股ROE(TTM) | {roe:.8%} | 13.8% | {roe-D('0.138'):.8%} | 口径差：本系统TTM利润扣最近年报分配/平均普通权益；TA年化13.8%无完整复算依据，不能判为同口径正确", flush=True)
    close("PB显示两位与TA一致", pb.quantize(D("0.01")), D("0.93"))
    close("TA预测股息算术", D("5.98") * D("0.35") / D("43.4"), D("0.04822580645161290322580645161"))
    print("股本引用：", refs["shares"], "利润桥：", refs["common_profit_ttm"], flush=True)
    check("后续股本快照差在授权5个交易日内", refs["shares"].get("future_trading_days", 0) <= 5, True)
    return run


def regressions():
    # 原VAL-2入口会联网抓财报/公司行动/腾讯/东财，无离线开关；只调用其可离线复用的原始字段核对。
    import examples_val2
    print("\nexamples_val2.py：跳过 restandardize（避免写std）和全部联网段；复用原raw_check对已入库四只最新新科目验收。", flush=True)
    entries = field_mapping().iloc[146:]
    for code in CODES[:4]:
        frame = load_financials(resolve("SSE", code, AS_OF))
        keys = ["asset_class", "source", "statement", "std_item"]
        new_keys = pd.MultiIndex.from_frame(entries[keys])
        frame = frame[(frame.source == "sina") & pd.MultiIndex.from_frame(frame[keys]).isin(new_keys)]
        recent = frame[frame.report_date == max(frame.report_date)].sort_values("version_seen_at").drop_duplicates(
            ["security_id", "report_date", "statement", "std_item", "source"], keep="last")
        checked = examples_val2.raw_check(recent, entries)
        check(code + "原VAL-2离线字段检查非空", len(checked) > 0, True)
    for filename, arguments in (("examples_valuation.py", []), ("examples_val3.py", ["--market-only"])):
        path = WORK / (Path(filename).stem + ".log")
        with path.open("w", encoding="utf-8") as log:
            completed = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SYSTEM_ROOT / filename), *arguments],
                                       cwd=SYSTEM_ROOT, stdout=log, stderr=subprocess.STDOUT)
        print("回归完整输出：", path, flush=True)
        check(filename + "退出码", completed.returncode, 0)
        text = path.read_text(encoding="utf-8")
        check(filename + "不符标记数", text.count("[不符]"), 0)
        print("\n".join(text.splitlines()[-3:]), flush=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    print("默认参数（每次运行原样快照）：", DEFAULT_PARAMS, flush=True)
    print("说明：今晚财报与公司行动全市场回补前，多数证券缺财报返回MISSING_INPUT；五只样本已入库。回归β这一年对沪深300普遍低，默认β=1情景。", flush=True)
    runs = {}
    for code, expected in zip(CODES, EXPECTED_CLASSES):
        sid = resolve("SSE", code, AS_OF)
        classified = asset_class(sid, AS_OF)
        check(code + "资产路由", classified["asset_class"], expected)
        run = value_company(sid, AS_OF)
        check(code + "落库读回与内存一致", load_latest_valuation(sid) == run, True)
        # 完整快照另存JSON证据，终端只打印方法表与关键中间量。
        runs[code] = run
        show_table(code, run)
    bank_checks(runs["600036"])
    industrial_checks(runs["600519"])
    cyclic_checks(runs["601088"])
    check("保险EV缺失明示", method(runs["601318"], "EV")["result"]["status"], "MISSING_INPUT")
    check("ETF企业法禁用R8", method(runs["510880"], "FCFF_DCF")["result"]["rule_id"], "R8")
    ta = ta_comparison(runs["600036"]["security_id"])
    print("\n五只体检页summary：", flush=True)
    for code, run in runs.items():
        print(code, valuation_summary(run["security_id"]), flush=True)
    # 批量接口用ETF验证落库与返回，不重复计算公司模型。
    many = value_many([runs["510880"]["security_id"]], AS_OF)
    check("value_many返回运行数", len(many), 1)
    check("value_many读回一致", many[0] == load_latest_valuation(many[0]["security_id"]), True)
    (WORK / "company_runs.json").write_text(json.dumps({**runs, "TA_20261116": ta}, ensure_ascii=False,
        default=str, indent=2), encoding="utf-8")
    regressions()
    print(f"VAL-4 全部验收通过，共{CHECKS}项（另含原VAL-2字段对照及VAL-1/3回归）；全程不联网。", flush=True)


if __name__ == "__main__":
    main()
