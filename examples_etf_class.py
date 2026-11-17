"""INV-017 ETF分类、统一规则子类、CSV导入与20%撮合验收；账户均为编造。"""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import sqlite3

import pandas as pd

from invest.modules.data import STD_SECURITIES_PATH, get_security, refresh_securities, resolve, universe
from invest.modules.ledger import load_seed, load_state
from invest.modules.simulation import AccountSpec, DailyBar, Intent, Scenario, Security, load_run, run
from invest.platform import calendar
from invest.platform.runtime.paths import ACCOUNTS_DB, SEED_ROOT
from examples_imports import etf_fills

DAY = date(2026, 11, 16)
D = Decimal
RULES = load_seed(SEED_ROOT / "A股交易规则种子.csv")


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def coverage():
    previous = pd.read_parquet(STD_SECURITIES_PATH)
    summary = refresh_securities()
    today = datetime.now(timezone(timedelta(hours=8))).date()
    frame = universe(today, ("ETF",))
    check("在市ETF总数", len(frame), 1721)
    classes = Counter(frame["rule_class"].fillna("UNKNOWN"))
    print("各类别只数：", dict(classes))
    unknown = frame[frame["rule_class"].isna()]
    check("裁决后仅深市19只在市分类未知", dict(Counter(unknown["exchange"])), {"SZSE": 19})
    ordinary = frame[frame["rule_class_source"].isin((
        "SSE_SUBCLASS_08_NOT_ON_SWING_LIST", "SSE_SUBCLASS_35_NOT_ON_SWING_LIST"))]
    check("沪市08/35不在回转名单只数", len(ordinary), 32)
    check("沪市08/35未命中回转名单：类别/20%标记",
          (set(ordinary["rule_class"]), set(ordinary["limit_20pct"])), ({"ETF_DOMESTIC_EQUITY"}, {False}))
    check("沪市08/35未命中回转名单：再卖出延迟/日限幅",
          {(RULES.resale_delay("SSE", "ETF", row.rule_class, today), RULES.limit_band(
              "SSE", "ETF", row.rule_class, "NORMAL", today, limit_20pct=row.limit_20pct)["up_ratio"])
           for row in ordinary.itertuples()}, {(1, D("0.10"))})
    on_swing = frame[frame["rule_class_source"].isin((
        "SSE_SUBCLASS:08+SSE_SWING_TRADE", "SSE_SUBCLASS:35+SSE_SWING_TRADE"))]
    print("沪市08/35命中回转名单的代码：", on_swing["code"].tolist())
    print(f"分类留空 {len(unknown)} 只：", unknown[["exchange", "code", "name"]].to_dict("records"))
    source_counts = Counter(
        "UNKNOWN" if row.rule_class is None else
        "NAME_RULE" if row.rule_class_source.startswith("NAME_RULE") else
        "官方名单" if "SWING_TRADE" in row.rule_class_source or "SWING_LIST" in row.rule_class_source else "官方字段"
        for row in frame.itertuples())
    print("分类来源只数：", dict(source_counts))
    print("20%标记只数：", Counter("UNKNOWN" if value is None else str(value)
                                    for value in frame["limit_20pct"]))
    missing_limit = frame[frame["limit_20pct"].isna()]
    print("20%标记仍未知代码：", missing_limit["code"].tolist())
    check("分类与来源覆盖总数", (sum(classes.values()), sum(source_counts.values())), (1721, 1721))
    check("留空分类不写伪造来源", all(str(value).startswith("UNKNOWN") for value in unknown["rule_class_source"]), True)
    check("限幅未知来源", set(missing_limit["limit_20pct_source"]), {"UNKNOWN"})
    std = pd.read_parquet(STD_SECURITIES_PATH)
    check("类别改错保留全部版本边界", std[["security_id", "valid_from", "valid_to"]].equals(
        previous[["security_id", "valid_from", "valid_to"]]), True)
    etf_versions = std[std.instrument_type == "ETF"]
    check("全部历史版本类别/20%标记及来源一致的异常证券数",
          {column: int((etf_versions.groupby("security_id")[column].nunique(dropna=False) > 1).sum())
           for column in ("rule_class", "limit_20pct", "rule_class_source", "limit_20pct_source")},
          {"rule_class": 0, "limit_20pct": 0, "rule_class_source": 0, "limit_20pct_source": 0})
    known = frame.loc[frame.rule_class.notna(), "security_id"]
    check("已确认类别的ETF历史版本缺类别数",
          int(etf_versions.loc[etf_versions.security_id.isin(known), "rule_class"].isna().sum()), 0)
    ordinary_versions = etf_versions[etf_versions.security_id.isin(ordinary.security_id)]
    check("沪市08/35全部历史版本类别及标记",
          (set(ordinary_versions.rule_class), set(ordinary_versions.limit_20pct)),
          ({"ETF_DOMESTIC_EQUITY"}, {False}))
    closed = std[(std.instrument_type == "ETF") & std.delist_date.notna()]
    check("保留17只摘牌ETF", closed.security_id.nunique(), 17)
    print("摘牌ETF分类仍未知代码：", sorted(closed.loc[closed.rule_class.isna(), "code"].unique().tolist()))
    name_sources = frame.loc[frame["rule_class_source"].str.startswith("NAME_RULE"), "rule_class_source"]
    check("名称判定可追溯到官方全称公告", all("SZSE_ANNOUNCEMENT:" in source for source in name_sources), True)
    check("股票不赋ETF规则类别", std[std.instrument_type == "STOCK"]["rule_class"].notna().sum(), 0)
    print("刷新分类摘要：", summary["etf_rule_classes"])


def samples():
    for exchange, code, kind, delay, limit in (
        ("SSE", "513650", "ETF_CROSS_BORDER_ELIGIBLE", 0, "0.10"),
        ("SSE", "510300", "ETF_DOMESTIC_EQUITY", 1, "0.10"),
        ("SSE", "511010", "ETF_BOND", 0, "0.10"),
        ("SSE", "518880", "ETF_GOLD", 0, "0.10"),
        ("SSE", "511990", "ETF_MONEY_TRADED", 0, "0.10"),
        ("SZSE", "159981", "ETF_COMMODITY_FUTURES", 0, "0.10"),
        ("SSE", "517000", "ETF_DOMESTIC_EQUITY", 1, "0.10"),
        ("SSE", "588000", "ETF_DOMESTIC_EQUITY", 1, "0.20"),
    ):
        identity = resolve(exchange, code, DAY)
        record = get_security(identity, DAY)
        mapped = RULES.rule_instrument_type(identity, exchange, code, "ETF", DAY)
        band = RULES.limit_band(exchange, "ETF", mapped, "NORMAL", DAY,
                               limit_20pct=record["limit_20pct"])
        check(f"{code} 类别/再卖出延迟/涨跌幅", (
            record["rule_class"], RULES.resale_delay(exchange, "ETF", mapped, DAY), band["up_ratio"]),
            (kind, delay, D(limit)))
        print(f"  分类来源 {record['rule_class_source']}；限幅来源 {record['limit_20pct_source']}；规则子类 {mapped}")
    identity = resolve("SSE", "588000", DAY)
    before = get_security(identity, date(2021, 1, 4))
    after = get_security(identity, date(2023, 4, 10))
    check("20%成员属性在规则生效日前后不变", (before["limit_20pct"], after["limit_20pct"]), (True, True))
    check("沪市种子缺口保持未知", RULES.limit_band("SSE", "ETF", "ETF_DOMESTIC_EQUITY", "NORMAL",
          date(2021, 1, 4), limit_20pct=before["limit_20pct"])["status"], "UNKNOWN")
    check("跨境T+0切换仍由规则日期决定", [RULES.resale_delay("SSE", "ETF", "ETF_CROSS_BORDER_ELIGIBLE", day)
          for day in (date(2015, 1, 16), date(2015, 1, 19))], [1, 0])
    check("限幅旧调用兼容", RULES.limit_band("SSE", "ETF", "ETF_DOMESTIC_EQUITY", "NORMAL", DAY)["up_ratio"], D("0.10"))
    check("显式未知限幅", RULES.limit_band("SZSE", "ETF", "ETF_DOMESTIC_EQUITY", "NORMAL", DAY,
          limit_20pct=None)["status"], "UNKNOWN")


def simulation_limit():
    identity = resolve("SSE", "588000", DAY)
    prior = calendar.trading_days_between("SSE", DAY - timedelta(days=60), DAY - timedelta(days=1))[-20:]
    history = [DailyBar(day, D(10), D(10), D(10), D(10), 1000000, D(10000000)) for day in prior]
    history.append(DailyBar(DAY, D("11.5"), D("11.5"), D("11.5"), D("11.5"), 1000000, D(11500000)))
    intent = Intent(prior[-1], identity, "BUY", calendar.session_close_utc("SSE", prior[-1]), qty=100)
    run_id = run([intent], AccountSpec(D(100000)), Scenario.OPEN_SCENARIO, DAY, DAY,
                 securities={identity: Security(identity, "SSE", "ETF", "ETF")},
                 bars={identity: history}, security_codes={identity: "588000"})
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        state = load_state(conn, f"SIM:{run_id}", RULES)
        attempts = conn.execute("SELECT reason, json_extract(detail_json, '$.limit_rule_id') "
                                "FROM sim_attempt WHERE run_id=?", (run_id,)).fetchall()
    check("主数据20%标记穿过runner和matcher，15%价格可成交", len(state.fills), 1)
    check("撮合实际选用20%种子行", attempts, [("FILLED", "L_ETF20_SH")])
    params = load_run(run_id)["params"]
    check("模拟保留原资产类别与独立20%标记", params["rule_instrument_types"][identity][0],
          {"from": DAY.isoformat(), "instrument_type": "ETF_DOMESTIC_EQUITY", "limit_20pct": True})


def main():
    coverage()
    samples()
    etf_fills()
    simulation_limit()
    print("验收通过：ETF分类覆盖、八只抽样、全部历史版本、CSV导入与20%撮合全部实际 = 期望。")


if __name__ == "__main__":
    main()
