"""INV-019 验收：风险状态口径统一、名称与 ST 历史接进模拟撮合、*ST 档位修复。

跑法：
  .venv\\Scripts\\python.exe -X utf8 -B examples_st_history.py
"""
from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd

from invest.modules.data import (
    STD_SECURITIES_PATH, get_security, observed_from, resolve, risk_status_on,
)
from invest.modules.ledger import Account, AccountState, load_seed
from invest.modules.simulation import (
    DailyBar, Event, EventCapacity, Scenario, Security, events_for_day, make_order, match_order,
)
from invest.platform import calendar
from invest.platform.runtime.paths import SEED_ROOT, SYSTEM_ROOT

D = Decimal
DAY = date(2026, 11, 16)
RULES = load_seed(SEED_ROOT / "A股交易规则种子.csv")


def show(name: str, actual: object, expected: object) -> None:
    mark = "对上" if actual == expected else "不符"
    print(f"{name}\n  实际 {actual}\n  期望 {expected}  [{mark}]")
    assert actual == expected, name


def six_percent_up(security: Security, day: date):
    """前收盘 10 元、当日开盘涨 6%（10.6）的一根 bar，OPEN 情景买 100 股。"""
    bar = DailyBar(day, D("10.6"), D("10.7"), D("10.5"), D("10.6"), 100000, D("1060000"))
    state = AccountState(Account("ST历史示例", "BACKTEST", opening_cash=D("100000"),
                                 opening_as_of=day), rules=RULES)
    order = make_order("示例委托", "ST历史示例", security, "BUY", 100,
                       calendar.session_open_utc(security.exchange, day) - timedelta(minutes=1))
    opened = next(item for item in events_for_day(security.exchange, day)
                  if item.event == Event.OPEN)
    return match_order(order, opened, Scenario.OPEN_SCENARIO, bar, D("10"), state,
                       EventCapacity(), D("100000"))


def band_of(security: Security, day: date) -> dict:
    """按当日名称历史的风险状态取涨跌幅档位，返回种子行。"""
    risk = risk_status_on(security.security_id, day)
    return RULES.limit_band(security.exchange, security.board, security.instrument_type,
                            "NORMAL" if risk is None else risk, day)


def status_scope() -> None:
    print("1) 主数据风险状态口径：只剩 *ST / ST / NORMAL，退市整理期另用布尔列")
    std = pd.read_parquet(STD_SECURITIES_PATH)
    show("   risk_status 取值集合", sorted(std["risk_status"].unique()),
         ["*ST", "NORMAL", "ST"])
    show("   旧口径 STAR_ST / DELISTING 残留行数",
         int(std["risk_status"].isin(["STAR_ST", "DELISTING"]).sum()), 0)
    show("   delisting_period=True 的行数 = 名称带“退”的行数",
         int(std["delisting_period"].sum()),
         int(std["name"].astype(str).str.contains("退").sum()))
    print(f"   其中 delisting_period=True 的证券只数 "
          f"{std.loc[std['delisting_period'], 'security_id'].nunique()} 只"
          f"（全部记 NORMAL：{int((std.loc[std['delisting_period'], 'risk_status'] != 'NORMAL').sum())} 行不是 NORMAL）")
    for status in ("*ST", "ST", "NORMAL"):
        print(f"   {status:<7}{int((std['risk_status'] == status).sum())} 行")
    print()


def capped_then_lifted() -> None:
    print("2) 戴帽期涨 6% 判封板、摘帽后同样涨幅正常成交（档位来源 = 种子 record_id）")
    cases = (
        ("深市 000070 特发信息（2024-05-14 起 ST特信，2025-07-09 摘帽）",
         "SZSE", "000070", date(2024, 8, 1), date(2025, 8, 1)),
        ("沪市 600360 华微电子（2024-05-06 起 ST华微，2026-05-20 摘帽）",
         "SSE", "600360", date(2024, 8, 1), date(2026, 6, 1)),
    )
    for label, exchange, code, capped_day, lifted_day in cases:
        security_id = resolve(exchange, code, DAY)
        security = Security(security_id, exchange, "MAIN",
                            st_observed_from=observed_from(security_id))
        print(f"   {label}（{security_id}）")
        for day, expect_status, expect_rule, expect_reason, expect_qty in (
            (capped_day, "ST", "L_MAINST5", "LIMIT_LOCKED", 0),
            (lifted_day, "NORMAL", "L_MAIN10", "FILLED", 100),
        ):
            risk = risk_status_on(security_id, day)
            band = band_of(security, day)
            attempt = six_percent_up(security, day)
            print(f"      {day} 当日风险状态 {risk}；档位 {band['rule_id']}"
                  f"（涨跌幅 ±{band['up_ratio']}，来源 {band['source_ref'][:46]}…）")
            show(f"      {day} 风险状态", risk, expect_status)
            show(f"      {day} 档位 record_id", band["rule_id"], expect_rule)
            show(f"      {day} 涨 6% 买入的判定 / 成交股数",
                 (attempt.reason, attempt.filled_qty), (expect_reason, expect_qty))
            show(f"      {day} attempt 记录的 ST 来源", attempt.st_history, "NAME_HISTORY")
        print("      手算：前收 10 元，ST 档位 5% → 涨停价 10.50，开盘 10.60 已封板；"
              "10% 档位涨停价 11.00，10.60 可成交。")
    print()


def star_st_band() -> None:
    print("3) 当前 *ST 股票现在能匹配到 ST 档位（修 bug 的证据）")
    security_id = resolve("SSE", "600543", DAY)
    record = get_security(security_id, DAY)
    show("   600543 当日名称 / risk_status",
         (record["name"], record["risk_status"]), ("*ST莫高", "*ST"))
    old = RULES.limit_band("SSE", "MAIN", "STOCK", "STAR_ST", date(2026, 6, 1))
    show("   旧口径 STAR_ST 匹配不到任何档位（本卡修的 bug）",
         (old["status"], old["rule_id"]), ("UNKNOWN", None))
    print("      旧口径下 *ST 股的撮合判定直接是 LIMIT_UNKNOWN，模拟里根本不能成交；"
          "改成 *ST 后落到种子里的 ST 行。")
    for day, expected in ((date(2026, 6, 1), "L_MAINST5"), (DAY, "L_MAINST10")):
        band = RULES.limit_band("SSE", "MAIN", "STOCK", record["risk_status"], day)
        show(f"   按主数据 risk_status 取 {day} 档位", band["rule_id"], expected)
        show(f"   {day} 档位涨跌幅", band["up_ratio"],
             D("0.05") if expected == "L_MAINST5" else D("0.10"))
    print()


def history_coverage() -> None:
    print("4) 没有历史覆盖记 UNAVAILABLE，有覆盖记 NAME_HISTORY")
    covered = resolve("SSE", "600036", DAY)
    show("   600036 历史覆盖起点 observed_from", observed_from(covered), date(2003, 1, 1))
    show("   覆盖起点之前 2001-06-01 的名称历史", risk_status_on(covered, date(2001, 6, 1)), None)
    covered_attempt = six_percent_up(Security(covered, "SSE", "MAIN"), DAY)
    show("   600036 当日 attempt 的 ST 来源 / 档位",
         (covered_attempt.st_history, covered_attempt.limit_rule_id), ("NAME_HISTORY", "L_MAIN10"))
    covered_old = six_percent_up(Security(covered, "SSE", "MAIN"), date(2001, 6, 1))
    show("   2001-06-01 attempt 的 ST 来源 / 原因（没有历史覆盖）",
         (covered_old.st_history, covered_old.reason), ("UNAVAILABLE", "LIMIT_UNKNOWN"))
    unknown = "SEC99999999"
    show("   主数据里没有的证券 risk_status_on", risk_status_on(unknown, DAY), None)
    unknown_attempt = six_percent_up(Security(unknown, "SSE", "MAIN"), DAY)
    show("   没有历史覆盖的证券：attempt 的 ST 来源 / 按 NORMAL 取档",
         (unknown_attempt.st_history, unknown_attempt.limit_rule_id), ("UNAVAILABLE", "L_MAIN10"))
    print()


def regressions() -> None:
    print("5) 回归：SIM-1、SIM-2、证券主数据、ETF 分类、导入的例子（几分钟，前两个要联网刷新）")
    for name in ("examples_simulation.py", "examples_simulation_run.py", "examples_securities.py",
                 "examples_etf_class.py", "examples_imports.py"):
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SYSTEM_ROOT / name)],
                                cwd=SYSTEM_ROOT, capture_output=True, text=True,
                                encoding="utf-8")
        lines = (result.stdout or "").strip().splitlines()
        print(f"   {name} 末行：{lines[-1] if lines else '(无输出)'}")
        if result.returncode:
            print((result.stderr or "").strip()[-2000:])
        show(f"   {name} 退出码 / 输出里的不符数",
             (result.returncode, (result.stdout or "").count("[不符]")), (0, 0))
    print()


def main() -> None:
    status_scope()
    capped_then_lifted()
    star_st_band()
    history_coverage()
    regressions()
    print("验收通过：口径、戴帽期封板、摘帽后成交、*ST 档位修复、历史覆盖记录与五组回归全部对上。")


if __name__ == "__main__":
    main()
