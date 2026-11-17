"""VAL-2：真实raw重标准化、夜间同路径、总股数与原验收回归。

默认串行联网并写std，请在本卡授权的北京时间15:45前运行。
结果与原始输出位于scratch/VAL-2，旧财报逐字段比较，不生成数据备份。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import requests

from invest.modules.data import ingest_corporate_actions, resolve, universe
from invest.modules.data.financials import (
    BJ, KEY, current_shares, fetch_sina_financials, field_mapping,
    financial_asset_classes, ingest_financials, load_financials, restandardize_financials,
)
from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import RAW_ROOT, SYSTEM_ROOT

WORK = SYSTEM_ROOT / "scratch" / "VAL-2"
CODES = ("600519", "601088", "600036", "601318")


def check(label, actual, expected):
    print(f"{label}：实际={actual} / 期望={expected}", flush=True)
    assert actual == expected, label


def raw_check(frame, entries):
    """独立按原始字段取值，不调用标准化内部_pick。"""
    compared = []
    for row in frame.to_dict("records"):
        path = Path(row["raw_ref"])
        raw = pd.read_parquet(path)
        period = row["report_date"].strftime("%Y%m%d")
        original = raw[raw["报告日"].astype(str).str[:8] == period].iloc[0]
        expression = entries.loc[(entries.source == "sina")
                                 & (entries.asset_class == row["asset_class"])
                                 & (entries.std_item == row["std_item"]), "source_field"].iloc[0]
        value = original[expression]
        expected = None if pd.isna(value) else Decimal(str(value))
        check(f'{row["security_id"]} {period} {expression}', row["value"], expected)
        compared.append({"security_id": row["security_id"], "report_date": period,
                         "std_item": row["std_item"], "source_field": expression,
                         "value": str(expected), "raw_ref": str(path)})
    return compared


def restandardize():
    before = load_financials()
    entries = field_mapping().iloc[146:]
    check("本次追加映射行数", len(entries), 51)
    check("映射唯一维度", int(field_mapping().duplicated(
        ["asset_class", "source", "statement", "source_field", "std_item"]).sum()), 0)
    print("重标准化前行数", len(before), "初始期望=228703（复跑含本卡已新增行）", flush=True)
    added = restandardize_financials()
    after = load_financials()
    # 同时比较所有字段，包含业务键、值、版本、来源引用与时点。
    old = after[pd.MultiIndex.from_frame(after[KEY]).isin(pd.MultiIndex.from_frame(before[KEY]))]
    pd.testing.assert_frame_equal(before.reset_index(drop=True), old.reset_index(drop=True))
    check("原有全部行逐字段相同", len(old), len(before))
    new = after[~pd.MultiIndex.from_frame(after[KEY]).isin(pd.MultiIndex.from_frame(before[KEY]))]
    allowed = pd.MultiIndex.from_frame(entries[["asset_class", "source", "statement", "std_item"]])
    check("新增只属于本卡新科目", bool(pd.MultiIndex.from_frame(
        new[["asset_class", "source", "statement", "std_item"]]).isin(allowed).all()), True)
    check("新增行数", len(after) - len(before), added)
    check("原105只全部仍覆盖", set(before.security_id) - set(after.security_id), set())
    print("重标准化后行数", len(after), "新增科目", sorted(new.std_item.unique()), flush=True)
    result = {"before_rows": len(before), "after_rows": len(after), "added_rows": added,
              "old_rows_identical_all_columns": True, "security_count": before.security_id.nunique(),
              "new_items": sorted(new.std_item.unique())}
    # 首次验收证据只写一次；复跑另存结果，避免抹去228703行基准的实测证据。
    target = WORK / ("restandardize.json" if not (WORK / "restandardize.json").exists()
                     else "restandardize_rerun.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def collect_examples():
    today = datetime.now(BJ).date()
    stocks = universe(today)
    classes = financial_asset_classes()
    selected = stocks[stocks.code.isin(CODES)].copy()
    selected["asset_class"] = selected.code.map(lambda c: classes.get(c, ("GENERIC", ""))[0])
    selected["classification_ref"] = selected.code.map(
        lambda c: classes.get(c, ("GENERIC", "申万银行/保险官方成分之外;工商映射"))[1])
    frames, collected = [], []
    for security in selected.sort_values("code").to_dict("records"):
        frame = fetch_sina_financials(security)
        rows = ingest_financials(frame)
        frame.to_parquet(WORK / f'sina_{security["code"]}.parquet', index=False)
        print(f'夜间同路径 {security["code"]} {security["asset_class"]} 新增标准行={rows}', flush=True)
        frames.append(frame)
        collected.append({"code": security["code"], "asset_class": security["asset_class"],
                          "normalized_rows": len(frame), "rows_added": rows})
    fresh = pd.concat(frames, ignore_index=True)
    entries = field_mapping().iloc[146:]
    new_keys = pd.MultiIndex.from_frame(entries[["asset_class", "source", "statement", "std_item"]])
    added = fresh[pd.MultiIndex.from_frame(fresh[["asset_class", "source", "statement", "std_item"]]).isin(new_keys)]
    comparisons = []
    for security in selected.to_dict("records"):
        part = added[added.security_id == security["security_id"]]
        recent = part[part.report_date == max(part.report_date)]
        check(f'{security["code"]}新增科目有值', bool(recent.value.notna().any()), True)
        comparisons.extend(raw_check(recent, entries))
    actions = ingest_corporate_actions(selected.security_id.tolist(), ("sina",))
    print("公司行动夜间同路径", actions, flush=True)
    check("示例公司行动抓取失败数", actions["sources"]["sina"]["failed"], 0)
    return selected, collected, comparisons, actions


def shares_examples(selected):
    # 获取与每日作业完全相同的快照格式；函数本身只读已落raw，不联网。
    codes = [*CODES, "601899"]
    url = "https://qt.gtimg.cn/"
    params = {"q": ",".join("sh" + c for c in codes)}
    requested = datetime.now(timezone.utc)
    response = requests.get(url, params=params, timeout=30)
    ref = write_http_bytes("tencent", "spot_quotes_http", url, params, response.content,
                           requested, response.status_code)
    response.raise_for_status()
    print("腾讯快照raw", ref, flush=True)
    output = []
    for code in codes:
        sid = resolve("SSE", code, datetime.now(BJ).date())
        now = datetime.now(timezone.utc)
        current = current_shares(sid, now)
        check(f"{code}当前股本状态", current["status"], "OK")
        # 东财个股信息同一接口，f84=总股本、f85=流通股；每次间隔至少6秒。
        url = "https://push2.eastmoney.com/api/qt/stock/get"
        params = {"secid": "1." + code, "fields": "f57,f58,f84,f85,f86", "fltt": "2", "invt": "2"}
        requested = datetime.now(timezone.utc)
        response = requests.get(url, params=params, timeout=30)
        raw_ref = write_http_bytes("eastmoney", "stock_individual_info_em_http", url, params,
                                   response.content, requested, response.status_code)
        response.raise_for_status()
        em = json.loads(response.text, parse_float=Decimal)["data"]
        check(f"{code}腾讯总股数/东财f84", current["value"], Decimal(str(em["f84"])))
        print(code, "总股本（股）", current, "流通A股（股）", em["f85"], flush=True)
        result = {"code": code, **current, "eastmoney": em, "eastmoney_raw_ref": str(raw_ref)}
        if code in CODES:
            raw = pd.read_parquet(WORK / f"sina_{code}.parquet")
            income_ref = raw[raw.statement == "income"].iloc[0].raw_ref
            income = pd.read_parquet(income_ref)
            annuals = income[income["报告日"].astype(str).str[4:8] == "1231"]
            annual = annuals.sort_values("报告日", ascending=False).iloc[0]
            field = ("归属于母公司的净利润" if code in ("600036", "601318")
                     else "归属于母公司所有者的净利润")
            profit, eps = Decimal(str(annual[field])), Decimal(str(annual["基本每股收益"]))
            weighted = profit / eps
            difference = abs(weighted / current["value"] - 1)
            print(f"{code} 最近年报{annual['报告日']} 净利/EPS近似股数={weighted}，"
                  f"当前股数={current['value']}，相差={difference:.4%} / 期望≤2%或解释", flush=True)
            result.update(annual_date=annual["报告日"], annual_profit=profit, annual_eps=eps,
                          weighted_shares_approx=weighted, difference=difference, annual_raw_ref=income_ref)
            if difference > Decimal("0.02"):
                if code == "600036":
                    perpetual = Decimal(str(annual["应付永续债利息"]))
                    preferred = Decimal(str(annual["减:应付优先股股利"]))
                    ordinary_weighted = (profit - perpetual - preferred) / eps
                    ordinary_difference = abs(ordinary_weighted / current["value"] - 1)
                    reason = (f"银行归母净利含其他权益工具收益；年报列示永续债分配{perpetual}元、"
                              f"优先股分配{preferred}元。扣除后净利/EPS={ordinary_weighted}股，"
                              f"与当前总股数相差{ordinary_difference:.4%}。")
                    check("招商银行普通股利润口径近似对照≤2%", ordinary_difference <= Decimal("0.02"), True)
                    result.update(ordinary_weighted_shares_approx=ordinary_weighted,
                                  perpetual_distribution=perpetual, preferred_distribution=preferred)
                elif code == "601318":
                    reported_weighted = Decimal("17556000000")
                    reason = ("2025年报附注八57（印刷页309）：基本EPS分母为17,556百万股，"
                              "年初18,210百万股扣除核心人员计划28、长期服务计划523、"
                              "注销库存股34及回购股份69百万股的加权影响；"
                              "当前18,107,641,995股为已发行总股数，两者口径不同。")
                    check("平安净利/EPS与年报加权股数（EPS四舍五入）", abs(weighted / reported_weighted - 1) < Decimal("0.001"), True)
                    result.update(annual_weighted_shares=reported_weighted,
                                  eps_note_url="https://static.cninfo.com.cn/finalpage/2026-03-27/1225038263.PDF",
                                  eps_note_page=309)
                elif code == "601088":
                    issued_2026 = Decimal("1820914349")
                    opening = Decimal("19868519955")
                    reason = ("2026年发行股份购买资产新增1,363,248,446股，配套融资新增457,665,903股；"
                              "2026-04-09公告（临2026-028）第7、16页确认总股本21,689,434,304股，"
                              "较2025年19,868,519,955股增加1,820,914,349股。")
                    check("神华发行后总股数", current["value"], opening + issued_2026)
                    check("神华2025净利/EPS与发行前股数", abs(weighted / opening - 1) < Decimal("0.02"), True)
                    result.update(opening_shares=opening, issued_2026=issued_2026,
                                  share_change_url="https://static.cninfo.com.cn/finalpage/2026-04-09/1225086585.PDF")
                else:
                    reason = "年报加权股数与当前已发行股数所属时点不同，需结合增发或回购原始披露解释。"
                print(code, "差异说明：", reason, flush=True)
                result["difference_reason"] = reason
        else:
            # 紫金面值0.1元：明确使用股数，不从股本金额乘除猜数。
            print("紫金矿业面值0.1元；此处直接读取股数，未使用股本金额。", flush=True)
        output.append(result)
        time.sleep(6)
    # 对同一as_of，新增未来采集快照不能倒灌；日期也必须来自原行情。
    past = datetime(2026, 11, 16, 0, tzinfo=timezone.utc)
    check("早于本地快照采集的as_of", current_shares(resolve("SSE", "600036", past.date()), past), None)
    return output


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    baseline = restandardize()
    selected, collected, comparisons, actions = collect_examples()
    shares = shares_examples(selected)
    regression = {}
    for script in ("examples_financials.py", "examples_corporate_actions.py"):
        target = WORK / (Path(script).stem + ".log")
        with target.open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SYSTEM_ROOT / script)],
                                    cwd=SYSTEM_ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"回归 {script} 完整输出={target}", flush=True)
        check(f"回归{script}退出码", result.returncode, 0)
        text = target.read_text(encoding="utf-8")
        check(f"回归{script}实际/期望不符数", text.count("[不符]"), 0)
        regression[script] = {"returncode": result.returncode, "log": str(target)}
        if script == "examples_corporate_actions.py":
            differences = [line.strip() for line in text.splitlines() if line.startswith("SEC00000014 2024-06-13")]
            print("公司行动原验收已记录的宝钢复权因子源差异", differences, flush=True)
            regression[script]["known_source_differences"] = differences
    summary = {"restandardize": baseline, "fresh": collected, "raw_comparisons": comparisons,
               "corporate_actions": actions, "shares": shares, "regression": regression,
               "finished_at": datetime.now(BJ).isoformat(), "all_passed": True}
    (WORK / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("VAL-2 全部验收通过", summary["finished_at"], flush=True)


if __name__ == "__main__":
    main()
