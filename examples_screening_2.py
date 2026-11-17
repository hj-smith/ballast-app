"""SCR-2 验收：底部首板、龙回头、超跌反转三条规则、新算子、价值低吸登记与回归。

跑法：`.venv\\Scripts\\python.exe -X utf8 -B examples_screening_2.py`

例子写的合成日线只在本进程里算，不落库；真实扫描的 run / 候选是筛选业务事实，按实现约定进业务库。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from invest.modules.data import get_security, resolve
from invest.modules.screening import (
    FEATURE_COLUMNS,
    LimitTable,
    build_features,
    connect,
    evaluate,
    features,
    filters,
    load_candidates,
    load_errors,
    load_run,
    reasons_at,
    register_rules,
    rule_defs,
    scan,
    scan_range,
)
from invest.modules.screening import rules as rules_module
# 池子口径照扫描的 `_pool`（私有函数，例子照用，免得重写一遍池子逻辑）
from invest.modules.screening.scan import WARMUP_CALENDAR_DAYS, _pool
from invest.platform import calendar
from invest.platform.runtime.paths import SYSTEM_ROOT

DAY = date(2026, 11, 16)
YEAR_START = date(2025, 11, 17)
# 扇 4 条：价值低吸也交进去，用来看它被整条跳过并在 run 里记明原因
RULE_IDS = ["bottom_first_limit@1", "dragon_pullback@1", "oversold_reversal@1",
            "value_dip@1"]
NEW_FEATURES = ["rsi14", "rsi14_min3", "macd_dif", "macd_dea", "macd_hist", "macd_divergence",
                "limit_up_count10", "range_pos120"]
FAILURES: list[str] = []


def check(label: str, actual, expected) -> None:
    ok = actual == expected
    print(f"{label}：实际 {actual} / 期望 {expected} [{'对上' if ok else '不符'}]")
    if not ok:
        FAILURES.append(label)


def show(label: str, text) -> None:
    print(f"{label}：{text}")


def same_value(left, right, tolerance: float = 1e-9) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    return abs(float(left) - float(right)) <= tolerance * max(1.0, abs(float(left)))


def fake_security() -> dict:
    return {"security_id": "SEC99999999", "exchange": "SSE", "board": "MAIN",
            "instrument_type": "STOCK", "list_date": date(2000, 1, 4), "limit_20pct": None}


def synthetic(closes, highs, lows, opens, volumes, start=date(2026, 1, 5)) -> pd.DataFrame:
    """按给定的逐根 OHLCV 造日线（跳过周末的连续日期）。"""
    days, cursor = [], start
    while len(days) < len(closes):
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return pd.DataFrame({
        "security_id": "SEC99999999", "trading_date": days,
        "open": [float(value) for value in opens], "high": [float(value) for value in highs],
        "low": [float(value) for value in lows], "close": [float(value) for value in closes],
        "volume": [float(value) for value in volumes],
        "amount": np.array(volumes, dtype="float64") * np.array(closes, dtype="float64"),
    })


def build(frame: pd.DataFrame, security: dict | None = None) -> pd.DataFrame:
    return build_features(frame, None, security or fake_security(), LimitTable(),
                          np.array(["NORMAL"] * len(frame), dtype=object))


def with_margin(closes, margin=0.05):
    closes = np.asarray(closes, dtype="float64")
    return closes + margin, closes - margin


# ---------------------------------------------------------------------------


def check_incremental() -> None:
    print("\n1) 逐日增量 = 批量（防未来函数）：草稿算子与新规则，截至 t 单独算 vs 整段一次算")
    identities = [("SSE", "600036"), ("SSE", "601318"), ("SZSE", "000333"),
                  ("SZSE", "002643"), ("SSE", "600019")]
    days = calendar.trading_days_between("SSE", date(2026, 10, 28), DAY)[-5:]
    start = date(2026, 4, 1)
    actions = features.load_actions(start, DAY)
    table = LimitTable()
    names = filters.name_index()
    mismatches: list[str] = []
    compared = 0
    hit_compared = 0
    for exchange, code in identities:
        security_id = resolve(exchange, code, DAY)
        bars = features.load_bars(start, DAY, {security_id})
        security = get_security(security_id, DAY)
        ordinals = filters.day_ordinals(bars["trading_date"])
        risk, _ = filters.status_on(names, security_id, ordinals)
        full = build_features(bars, actions.get(security_id), security, table, risk)
        for day in days:
            cut = int(np.searchsorted(np.array(bars["trading_date"]), day, side="right"))
            part = build_features(bars.iloc[:cut], actions.get(security_id), security, table,
                                  risk[:cut])
            batch_row = full.loc[full["trading_date"] == day, FEATURE_COLUMNS].iloc[0]
            part_row = part[FEATURE_COLUMNS].iloc[-1]
            compared += 1
            for column in FEATURE_COLUMNS:
                if not same_value(batch_row[column], part_row[column]):
                    mismatches.append(f"{code} {day} {column} "
                                      f"批量={batch_row[column]} 增量={part_row[column]}")
            for rule_id in RULE_IDS:
                rule = rules_module.get(rule_id)
                batch_hit, _ = evaluate(rule, full)
                part_hit, _ = evaluate(rule, part)
                hit_compared += 1
                if bool(batch_hit.loc[full["trading_date"] == day].iloc[0]) != bool(
                        part_hit.iloc[-1]):
                    mismatches.append(f"{code} {day} {rule_id} 命中不一致")
    show("比较的组合数（证券×日）", f"{compared}，逐特征比较 {compared * len(FEATURE_COLUMNS)} 个"
                                     f"（含新算子 {len(NEW_FEATURES)} 个）")
    show("同时核对的规则命中判定",
         f"{hit_compared} 次（4 条请求的规则各取整段 / 截至 t 的最后一根比，含恒不命中的价值低吸）")
    check("增量与批量结果全同（差异条数）", len(mismatches), 0)
    for line in mismatches[:5]:
        show("  差异", line)

    print(" 1.1 MACD 的 EMA 起算点：扫描热身 400 自然日 vs 从全部历史开始，看 t 的 DIF 差多少")
    security_id = resolve("SSE", "600036", DAY)
    security = get_security(security_id, DAY)
    long_actions = features.load_actions(date(2023, 6, 1), DAY)
    diffs: dict[str, tuple[int, float]] = {}
    for label, begin in (("扫描热身（400 自然日）", DAY - timedelta(
                              days=WARMUP_CALENDAR_DAYS)),
                         ("往前 2 年", date(2024, 11, 1)),
                         ("往前 3 年半（数据最早处）", date(2023, 6, 1))):
        mine = features.load_bars(begin, DAY, {security_id})
        mine_risk, _ = filters.status_on(names, security_id,
                                         filters.day_ordinals(mine["trading_date"]))
        frame = build_features(mine, long_actions.get(security_id), security, table, mine_risk)
        diffs[label] = (len(frame), float(frame["macd_dif"].iloc[-1]))
        show(label, f"{len(frame)} 根 → DIF {frame['macd_dif'].iloc[-1]:.12f}")
    difference = abs(diffs["扫描热身（400 自然日）"][1]
                     - diffs["往前 3 年半（数据最早处）"][1])
    show("两者之差", f"{difference:.2e}（EMA 种子按 (1−α)^n 衰减）")
    check("扫描热身与从全部历史起算的 DIF 差 < 1e-8", difference < 1e-8, True)


def check_rsi_hand() -> None:
    print("\n2) RSI14 Wilder 手算：20 根合成收盘")
    changes = [1.0, -0.5] * 7 + [1.0] * 5
    closes = [10.0]
    for change in changes:
        closes.append(closes[-1] + change)
    show("合成收盘", "；".join(f"{value:.2f}" for value in closes))
    frame = build(synthetic(closes, *with_margin(closes), closes, [100000] * len(closes)))
    ours = frame["rsi14"].to_numpy(dtype="float64")

    gains = [1.0] * 7 + [0.0] * 7                  # 前 14 个变化量：7 涨 +1.00、7 跌 −0.50
    losses = [0.0] * 7 + [0.5] * 7
    avg_gain = sum(gains) / 14.0
    avg_loss = sum(losses) / 14.0
    hand: list[float] = [float("nan")] * 14
    hand.append(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
    print(f"  手算 t=14：平均涨 = 7×1.00/14 = {avg_gain:.6f}，"
          f"平均跌 = 7×0.50/14 = {avg_loss:.6f}，"
          f"RSI = 100 − 100/(1 + {avg_gain / avg_loss:.6f}) = {hand[14]:.6f}")
    for step in range(15, 20):
        prev_gain, prev_loss = avg_gain, avg_loss
        avg_gain = (prev_gain * 13.0 + 1.0) / 14.0   # 这 5 根各 +1.00，无下跌
        avg_loss = (prev_loss * 13.0 + 0.0) / 14.0
        hand.append(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
        print(f"  手算 t={step}：平均涨 = ({prev_gain:.6f}×13 + 1.00)/14 = {avg_gain:.6f}，"
              f"平均跌 = ({prev_loss:.6f}×13 + 0)/14 = {avg_loss:.6f}，"
              f"RSI = {hand[step]:.6f}")
    check("手算 RSI14[14] 与程序一致（差 < 1e-12）",
          abs(hand[14] - ours[14]) < 1e-12, True)
    check("手算 RSI14[19] 与程序一致（差 < 1e-12）",
          abs(hand[19] - ours[19]) < 1e-12, True)

    series = pd.Series(closes)
    change = series.diff()
    simple_gain = change.clip(lower=0.0).rolling(14, min_periods=14).mean()
    simple_loss = (-change.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    simple = 100.0 - 100.0 / (1.0 + simple_gain / simple_loss)
    show("源码口径（14 个变化量的简单滚动均值）RSI14[19]", f"{float(simple.iloc[19]):.6f}")
    show("差值（Wilder − 简单均值口径）", f"{ours[19] - float(simple.iloc[19]):.6f}")
    check("Wilder 与简单均值口径确实不同（差 > 0.5）",
          abs(ours[19] - float(simple.iloc[19])) > 0.5, True)


def check_limit_up_count() -> None:
    print("\n3) 精确涨停计数：一次 9.6%（未到 10% 涨停价）与一次真涨停")
    closes = [10.00] * 20 + [10.96, 10.00, 11.00, 10.00, 10.00]
    highs, lows = with_margin(closes, 0.05)
    frame = build(synthetic(closes, highs, lows, closes, [100000] * len(closes)))
    for row in frame.tail(5).itertuples():
        print(f"  {row.trading_date} C={row.close:.2f} 涨幅={row.chg1 * 100:.2f}% "
              f"涨停价={row.up_limit:.2f} 涨停收盘={'是' if row.limit_up_close else '否'} "
              f"前10日涨停次数={row.limit_up_count10:.0f}")
    show("9.6% 那天（10.00 → 10.96，涨停价 11.00）涨停收盘判定",
         f"{bool(frame['limit_up_close'].iloc[20])}")
    show("真涨停那天（10.00 → 11.00）涨停收盘判定",
         f"{bool(frame['limit_up_close'].iloc[22])}")
    show("次一日（第 24 根）的前 10 日涨停次数（9.6% 那天不计、只数真涨停）",
         f"{frame['limit_up_count10'].iloc[23]:.0f}")
    approximate = int((frame["chg1"].tail(11) >= 0.095).sum())
    show("若用源码的\"涨幅 ≥ 9.5%\"近似口则会数成", f"{approximate} 次")
    check("前 10 日涨停次数（真涨停次一日）", int(frame["limit_up_count10"].iloc[23]), 1)
    check("9.6% 那天不算涨停", bool(frame["limit_up_close"].iloc[20]), False)
    check("近似口径会把 9.6% 也数进去（近似 2 次 / 精确 1 次）", approximate, 2)


def rule_case(rule_id: str, frame: pd.DataFrame, label: str) -> bool:
    rule = rules_module.get(rule_id)
    hit, conditions = evaluate(rule, frame)
    position = len(frame) - 1
    print(f"  {label}：{rule_id} 命中 = {bool(hit.iloc[position])}")
    for item in reasons_at(conditions, position):
        print(f"    · {item['condition']}：实际 {item['actual']} / 阈值 {item['threshold']}")
    return bool(hit.iloc[position])


def check_rules() -> None:
    print("\n4) 三条规则手算样：合成日线，恰好命中 / 差一点不命中")

    print(" 4.1 底部首板：前 60 根 10.00 元、随后 60 根 9.00 元（区间下沿），最后一根 9.90 元涨停")
    closes = [10.0] * 60 + [9.0] * 60 + [9.90]
    highs, lows = with_margin(closes, 0.05)
    volumes = [100000.0] * 120 + [140000.0]
    frame = build(synthetic(closes, highs, lows, closes, volumes))
    hit = rule_case("bottom_first_limit@1", frame, "恰好命中")
    check("底部首板恰好命中", hit, True)
    closes_miss = list(closes)
    closes_miss[115] = 9.90                       # 5 天前已经涨停过一次 → 不是首板
    highs_miss, lows_miss = with_margin(closes_miss, 0.05)
    frame = build(synthetic(closes_miss, highs_miss, lows_miss, closes_miss, volumes))
    hit = rule_case("bottom_first_limit@1", frame, "差一点（前 10 日已有 1 次涨停）")
    check("底部首板差一点不命中", hit, False)

    print(" 4.2 龙回头：61 根 10.00 元、随后连涨停（11.00、12.10）、"
          "回落后最后一根 10.25 元（−5.53%）、量持平")
    closes = [10.0] * 61 + [11.00, 12.10, 11.60, 11.20, 10.90, 10.60, 10.55, 10.85, 10.25]
    highs, lows = with_margin(closes, 0.05)
    highs[-1], lows[-1] = 10.26, 10.15            # P = (10.25−10.15)/(10.26−10.15) = 0.909
    volumes = [100000.0] * len(closes)
    frame = build(synthetic(closes, highs, lows, closes, volumes))
    hit = rule_case("dragon_pullback@1", frame, "恰好命中")
    check("龙回头恰好命中", hit, True)
    closes_miss = list(closes)
    closes_miss[62] = 11.90                       # 第二个涨停差 0.20 元没封住 → 只有 1 次
    frame = build(synthetic(closes_miss, highs, lows, closes_miss, volumes))
    hit = rule_case("dragon_pullback@1", frame, "差一点（前 10 日只有 1 次涨停）")
    check("龙回头差一点不命中", hit, False)

    print(" 4.3 超跌反转：86 根 12.00 元后缓跌到 11.20、再急跌 6 根到 8.60，随后低位再创新低"
          "（8.45）并回抬，最后一根放量收阳 8.80")
    closes = ([12.0] * 86
              + [11.80, 11.60, 11.40, 11.20, 10.70, 10.20, 9.75, 9.35, 8.95, 8.60,
                 8.76, 8.60, 8.50, 8.45, 8.60, 8.80])
    highs, lows = with_margin(closes, 0.05)
    opens = list(closes)
    opens[-1] = 8.65                              # 最后一根阳线
    highs[-1], lows[-1] = 8.85, 8.60              # P = 0.20/0.25 = 0.800
    volumes = [100000.0] * (len(closes) - 1) + [170000.0]
    frame = build(synthetic(closes, highs, lows, opens, volumes))
    hit = rule_case("oversold_reversal@1", frame, "恰好命中")
    check("超跌反转恰好命中", hit, True)
    quiet = [100000.0] * len(closes)
    frame = build(synthetic(closes, highs, lows, opens, quiet))
    hit = rule_case("oversold_reversal@1", frame, "差一点（V = 1.00 < 1.50，不是放量承接）")
    check("超跌反转差一点不命中", hit, False)


def check_register_and_scan() -> None:
    print("\n5) 真实扫描")
    conn = connect()
    register_rules(conn, [rules_module.get(rule_id) for rule_id in sorted(rules_module.RULES)])
    conn.close()
    defs = rule_defs()
    show("rule_def 现状", "；".join(f"{row.rule_id}={row.status}"
                                     for row in defs.itertuples()))
    show("价值低吸", f"value_dip@1 状态 "
                     f"{defs.loc[defs['rule_id'] == 'value_dip@1', 'status'].iloc[0]}——"
                     f"等线 1 财报与估值序列，扫描时不参与判定")
    show("龙回头自带的过滤口径",
         f"{rules_module.get('dragon_pullback@1').filter_params}（豁免最近 5 根跌停）")

    print(" 5.1 单日全市场扫描 2026-11-16")
    started = time.time()
    run_id = scan(RULE_IDS, DAY)
    elapsed = time.time() - started
    run = load_run(run_id)
    print(f"  run={run_id} 状态={run['status']} 数据截止={run['data_through']} "
          f"用时 {elapsed:.1f} 秒")
    show("池子大小 / 已评 / 命中 / 错误",
         f"{run['pool_count']} / {run['evaluated_count']} / {run['hit_count']} / "
         f"{run['error_count']}")
    show("各过滤剔除数（按原因）", json.dumps(run["excluded"], ensure_ascii=False))
    check("剔除数加已评等于池子",
          run["evaluated_count"] + sum(run["excluded"].values()), run["pool_count"])
    waiting_keys = {key: value for key, value in run["excluded"].items()
                    if key.startswith("WAITING_DATA:")}
    show("run 里记的 WAITING_DATA 条目", json.dumps(waiting_keys, ensure_ascii=False))
    check("run 里写明价值低吸整条跳过", waiting_keys, {"WAITING_DATA:value_dip@1": 0})
    candidates = load_candidates(run_id)
    check("候选行数与 run 的命中计数一致", len(candidates), run["hit_count"])
    check("value_dip@1 一条候选都没有", int((candidates["rule_id"] == "value_dip@1").sum()), 0)
    show("各规则命中数", json.dumps(
        {key: int(value) for key, value in candidates.groupby("rule_id").size().items()},
        ensure_ascii=False))
    for row in candidates.head(3).itertuples():
        reasons = json.loads(row.hit_reason)
        print(f"    · {row.rule_id} {row.security_id}（信号 {row.signal_at}）")
        print(f"      {reasons[1]['condition']}：实际 {reasons[1]['actual']} / "
              f"阈值 {reasons[1]['threshold']}；共 {len(reasons)} 个条件全部满足")

    print(" 5.2 2025-11-17 至 2026-11-16 一年（scan_range）")
    started = time.time()
    run_ids = scan_range(RULE_IDS, YEAR_START, DAY)
    elapsed = time.time() - started
    runs = [load_run(item) for item in run_ids]
    totals = {rule_id: 0 for rule_id in RULE_IDS}
    by_day: dict[str, dict[str, int]] = {}
    dragon_candidates: set[tuple[str, str]] = set()
    for item in runs:
        mine = load_candidates(item["run_id"])
        by_day[item["trading_date"]] = {key: int(value)
                                        for key, value in mine.groupby("rule_id").size().items()}
        for row in mine.itertuples():
            totals[row.rule_id] += 1
            if row.rule_id == "dragon_pullback@1":
                dragon_candidates.add((row.trading_date, row.security_id))
    show("交易日数 / 总耗时", f"{len(run_ids)} / {elapsed:.1f} 秒")
    for rule_id in RULE_IDS:
        show(f"  {rule_id} 命中总数与日均",
             f"{totals[rule_id]} / {totals[rule_id] / len(run_ids):.2f}")
        top = sorted(by_day.items(), key=lambda item: (-item[1].get(rule_id, 0), item[0]))[:5]
        show("    命中最多的 5 天",
             "；".join(f"{day} {counts.get(rule_id, 0)}" for day, counts in top))
    check("每日 run 的池子与剔除计数自洽",
          all(item["evaluated_count"] + sum(item["excluded"].values()) == item["pool_count"]
              for item in runs), True)
    check("每天一个 run，互不覆盖", len({item["run_id"] for item in runs}), len(run_ids))
    error_rows = sum(len(load_errors(item["run_id"])) for item in runs)
    show("一年里的 scan_error 行数", error_rows)

    print(" 5.3 龙回头自带的过滤豁免：全年对账（默认口径 / 豁免口径 / 落库数）")
    pool = _pool(YEAR_START, DAY)
    history_start = YEAR_START - timedelta(days=WARMUP_CALENDAR_DAYS)
    bars = features.load_bars(history_start, DAY, set(pool["security_id"]))
    actions = features.load_actions(history_start, DAY)
    by_security = {security_id: frame.reset_index(drop=True)
                   for security_id, frame in bars.groupby("security_id", sort=False)}
    table = LimitTable()
    names = filters.name_index()
    rule = rules_module.get("dragon_pullback@1")
    blocked = 0
    exempted = 0
    strict_only = 0
    for security in pool.to_dict("records"):
        mine = by_security.get(security["security_id"])
        if mine is None:
            continue
        ordinals = filters.day_ordinals(mine["trading_date"])
        risk, delisting = filters.status_on(names, security["security_id"], ordinals)
        frame = build_features(mine, actions.get(security["security_id"]), security, table, risk)
        strict = filters.check(frame, security, risk, delisting)
        exempt = filters.check(frame, security, risk, delisting, rule.filter_params)
        hit, _ = evaluate(rule, frame)
        in_window = np.array([YEAR_START <= day <= DAY for day in frame["trading_date"]],
                             dtype=bool)
        hit = hit.to_numpy() & in_window
        no_strict = strict.isna().to_numpy()
        strict_only += int((hit & no_strict).sum())
        exempted += int((hit & exempt.isna().to_numpy()).sum())
        blocked += int((hit & ~no_strict
                        & (strict.to_numpy() == filters.LIMIT_DOWN_RECENT)).sum())
    show("默认（最严）口径下的龙回头命中", f"{strict_only} 次")
    show("豁免口径下的龙回头命中",
         f"{exempted} 次（其中被\"近 5 根有跌停\"挡掉的 {blocked} 次）")
    show("一年 run 里落库的龙回头候选", f"{len(dragon_candidates)} 次")
    check("落库条数与豁免口径的命中数一致", len(dragon_candidates), exempted)
    check("豁免口径 = 默认口径 + 被跌停过滤挡掉的", exempted, strict_only + blocked)


def check_regression() -> None:
    print("\n6) 回归：SCR-1 的例子、SIM-1、SIM-2")
    scripts = ["examples_screening.py", "examples_simulation.py", "examples_simulation_run.py"]
    for script in scripts:
        started = time.time()
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SYSTEM_ROOT / script)],
                                capture_output=True, text=True, encoding="utf-8")
        tail = [line for line in result.stdout.strip().splitlines() if line.strip()][-1:]
        print(f"  {script}：退出码 {result.returncode}，用时 {time.time() - started:.1f} 秒，"
              f"末行 {tail[0] if tail else '（无输出）'}")
        if result.returncode != 0:
            print(result.stdout[-3000:])
            print(result.stderr[-3000:])
        check(f"回归 {script} 退出码", result.returncode, 0)


def main() -> None:
    check_incremental()
    check_rsi_hand()
    check_limit_up_count()
    check_rules()
    check_register_and_scan()
    check_regression()
    print("\n命中数只是机器运行结果，不构成规则有效性判断。")
    if FAILURES:
        print(f"验收未通过：{len(FAILURES)} 项不符 —— {FAILURES}")
        raise SystemExit(1)
    print("验收通过：SCR-2 全部例子与回归实际 = 期望。")


if __name__ == "__main__":
    main()
