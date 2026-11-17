"""SCR-1 验收：共同算子、共同过滤、四条量价规则、真实扫描与回归。

跑法：`.venv\\Scripts\\python.exe -X utf8 -B examples_screening.py`

例子写的编造账户进示例库；这里扫出的 run / 候选是筛选业务事实，按实现约定进业务库。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from invest.modules.data import get_security, resolve
from invest.modules.screening import (
    FEATURE_COLUMNS,
    LimitTable,
    build_features,
    evaluate,
    ex_date_factors,
    features,
    filters,
    load_candidates,
    load_errors,
    load_run,
    reasons_at,
    scan,
    scan_range,
)
from invest.modules.screening import rules as rules_module
from invest.platform import calendar
from invest.platform.runtime.paths import STD_ROOT, SYSTEM_ROOT

DAY = date(2026, 11, 16)
RULE_IDS = ["trend_breakout@1", "support_pullback@1", "turtle_breakout@1", "main_wave@1"]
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
    frame = pd.DataFrame({
        "security_id": "SEC99999999", "trading_date": days,
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": volumes, "amount": np.array(volumes, dtype="float64") * np.array(closes),
    })
    return frame


def with_margin(closes, margin=0.05):
    closes = np.asarray(closes, dtype="float64")
    return closes + margin, closes - margin


def build(frame: pd.DataFrame, security: dict | None = None) -> pd.DataFrame:
    return build_features(frame, None, security or fake_security(), LimitTable(),
                          np.array(["NORMAL"] * len(frame), dtype=object))


# ---------------------------------------------------------------------------


def check_incremental() -> None:
    print("\n1) 逐日增量 = 批量（防未来函数）：同一证券、同一 t，用截至 t 的数据单独算 vs 整段一次算")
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
            part_bars = bars.iloc[:cut]
            part = build_features(part_bars, actions.get(security_id), security, table,
                                  risk[:cut])
            batch_row = full.loc[full["trading_date"] == day, FEATURE_COLUMNS].iloc[0]
            part_row = part[FEATURE_COLUMNS].iloc[-1]
            compared += 1
            for column in FEATURE_COLUMNS:
                if not same_value(batch_row[column], part_row[column]):
                    mismatches.append(f"{code} {day} {column} "
                                      f"批量={batch_row[column]} 增量={part_row[column]}")
            for rule_id, rule in rules_module.RULES.items():
                batch_hit, _ = evaluate(rule, full.loc[full["trading_date"] == day])
                part_hit, _ = evaluate(rule, part.iloc[[-1]])
                hit_compared += 1
                if bool(batch_hit.iloc[0]) != bool(part_hit.iloc[0]):
                    mismatches.append(f"{code} {day} {rule_id} 命中不一致")
    show("比较的组合数（证券×日）", f"{compared}，逐特征比较 {compared * len(FEATURE_COLUMNS)} 个")
    show("同时核对的规则命中判定", f"{hit_compared} 次")
    check("增量与批量结果全同（差异条数）", len(mismatches), 0)
    for line in mismatches[:5]:
        show("  差异", line)


def check_adjusted_return() -> None:
    print("\n2) 后复权收益：600036 跨 2026-07-10 除息日")
    security_id = resolve("SSE", "600036", DAY)
    start = date(2026, 5, 6)
    bars = features.load_bars(start, DAY, {security_id})
    actions = features.load_actions(start, DAY)[security_id]
    security = get_security(security_id, DAY)
    names = filters.name_index()
    ordinals = filters.day_ordinals(bars["trading_date"])
    risk, _ = filters.status_on(names, security_id, ordinals)
    frame = build_features(bars, actions, security, LimitTable(), risk)
    ours = [item for item in ex_date_factors(list(bars["trading_date"]),
                                            bars["close"].to_numpy(), actions)
            if item["ex_date"] == date(2026, 7, 10)]
    show("除权日的公司行动", f"每股现金 {ours[0]['cash']}；前收 {ours[0]['pre_close']}；"
                             f"参考价 {ours[0]['reference']:.6f}；price_k {ours[0]['price_k']:.6f}")
    factor_path = STD_ROOT / "adj_factor" / "year=2026" / "part-000.parquet"
    factor = pd.read_parquet(factor_path)
    mine = factor[factor["security_id"] == security_id].sort_values("trading_date")
    factor_dates = pd.to_datetime(mine["trading_date"])
    before = mine[factor_dates <= pd.Timestamp(date(2026, 7, 9))]["hfq_factor"].iloc[-1]
    at = mine[factor_dates <= pd.Timestamp(date(2026, 7, 10))]["hfq_factor"].iloc[-1]
    sina_k = float(at) / float(before)
    relative = ours[0]["price_k"] / sina_k - 1.0
    show("新浪后复权因子比值", f"{sina_k:.6f}（{before:.6f}→{at:.6f}）")
    check("用公司行动算的 price_k 与新浪因子比值之差 < 万分之五", abs(relative) < 5e-4, True)
    row = frame.loc[frame["trading_date"] == date(2026, 7, 10)].iloc[0]
    closes = frame.set_index("trading_date")["close"]
    adjusted = row["ret5"]
    raw = closes[date(2026, 7, 10)] / closes[date(2026, 7, 3)] - 1.0
    show("复权 ret5 / 原价 ret5", f"{adjusted * 100:.4f}% / {raw * 100:.4f}%，"
                                  f"差值 {(adjusted - raw) * 100:.4f} 个百分点")
    check("复权 ret5 与新浪因子口径一致（<万分之五）",
          abs((1 + adjusted) / (1 + raw) / sina_k - 1) < 5e-4, True)
    check("原价 ret5 与复权 ret5 不同", abs(adjusted - raw) > 1e-4, True)


def limit_case(label: str, security_id: str, day: date, ratio: Decimal) -> None:
    bars = features.load_bars(day - timedelta(days=90), day, {security_id})
    actions = features.load_actions(day - timedelta(days=90), day)
    security = get_security(security_id, day)
    names = filters.name_index()
    ordinals = filters.day_ordinals(bars["trading_date"])
    risk, _ = filters.status_on(names, security_id, ordinals)
    frame = build_features(bars, actions.get(security_id), security, LimitTable(), risk)
    row = frame.iloc[-1]
    tick = Decimal("0.001") if security["instrument_type"].startswith("ETF") else Decimal("0.01")
    previous = Decimal(str(round(float(row["prev_close"]), 3)))
    raw = previous * (1 + ratio)
    expected = raw.quantize(tick, rounding=ROUND_HALF_UP)
    show(label, f"当日风险状态 {risk[-1]}；前收 {previous} × (1 + {ratio}) = {raw} "
                f"→ 按 {tick} 取整 {expected}")
    check(f"{label}：up_limit",
          Decimal(str(round(float(row["up_limit"]), 3))), expected)
    check(f"{label}：涨停收盘判定",
          bool(row["limit_up_close"]), Decimal(str(row["close"])) >= expected)
    lower = previous * (1 - ratio)
    check(f"{label}：down_limit",
          Decimal(str(round(float(row["down_limit"]), 3))),
          max(tick, min(previous - tick, lower.quantize(tick, rounding=ROUND_HALF_UP))))


def check_limit_prices() -> None:
    print("\n3) 精确涨停价（前收 × (1 ± 限幅) 按 tick 四舍五入）")
    limit_case("主板普通股 600036 2026-11-16", resolve("SSE", "600036", DAY), DAY,
               Decimal("0.10"))
    limit_case("主板 *ST（SEC00000037 *ST九鼎）2026-05-20", "SEC00000037",
               date(2026, 5, 20), Decimal("0.05"))
    limit_case("ETF 513650 2026-11-16", resolve("SSE", "513650", DAY), DAY, Decimal("0.10"))


def rule_case(rule_id: str, frame: pd.DataFrame, label: str) -> None:
    rule = rules_module.get(rule_id)
    hit, conditions = evaluate(rule, frame)
    position = len(frame) - 1
    print(f"  {label}：{rule_id} 命中 = {bool(hit.iloc[position])}")
    for item in reasons_at(conditions, position):
        print(f"    · {item['condition']}：实际 {item['actual']} / 阈值 {item['threshold']}")
    return bool(hit.iloc[position])


def check_rules() -> None:
    print("\n4) 四条规则手算样：合成日线，恰好命中 / 差一点不命中")
    print(" 4.1 趋势突破：60 根 10.00 元起步，最后 5 根 10.20/10.25/10.30/10.35/10.40；"
          "均量 10 万，最后一根 14 万（V=1.40）")
    closes = [10.0] * 65 + [10.2, 10.25, 10.30, 10.35, 10.40]
    highs, lows = with_margin(closes, 0.05)
    lows = lows.copy()
    lows[-1] = 10.30                       # P = (10.40−10.30)/(10.45−10.30) = 0.667
    highs[-1] = 10.45
    opens = closes.copy()
    volumes = [100000] * 69 + [140000]
    frame = build(synthetic(closes, highs, lows, opens, volumes))
    hit = rule_case("trend_breakout@1", frame, "恰好命中")
    check("趋势突破恰好命中", hit, True)
    volumes_miss = [100000] * 69 + [100000]
    frame = build(synthetic(closes, highs, lows, opens, volumes_miss))
    hit = rule_case("trend_breakout@1", frame, "差一点（V=1.00 < 1.20）")
    check("趋势突破差一点不命中", hit, False)

    print(" 4.2 缩量回踩支撑：70 根横盘 10.00，最后一根 O 10.00/H 10.02/L 9.95/C 10.00，"
          "量 5 万（V≈0.51）")
    closes = [10.0] * 70
    highs, lows = with_margin(closes, 0.02)
    opens = closes.copy()
    highs[-1], lows[-1] = 10.02, 9.95
    volumes = [100000] * 69 + [50000]
    frame = build(synthetic(closes, highs, lows, opens, volumes))
    hit = rule_case("support_pullback@1", frame, "恰好命中")
    check("缩量回踩恰好命中", hit, True)
    volumes_miss = [100000] * 69 + [100000]
    frame = build(synthetic(closes, highs, lows, opens, volumes_miss))
    hit = rule_case("support_pullback@1", frame, "差一点（V=1.00 > 0.58）")
    check("缩量回踩差一点不命中", hit, False)

    print(" 4.3 海龟通道突破：69 根 10.00（最高 10.10），最后一根 C 10.50/H 10.60/L 10.20")
    closes = [10.0] * 69 + [10.50]
    highs, lows = with_margin(closes, 0.10)
    highs[-1], lows[-1] = 10.60, 10.20
    opens = closes.copy()
    volumes = [100000] * 70
    frame = build(synthetic(closes, highs, lows, opens, volumes))
    hit = rule_case("turtle_breakout@1", frame, "恰好命中")
    check("海龟突破恰好命中", hit, True)
    closes_miss = [10.0] * 69 + [10.10]     # 正好等于此前 20 日最高价，不严格大于
    highs_miss, lows_miss = with_margin(closes_miss, 0.10)
    highs_miss[-1], lows_miss[-1] = 10.15, 10.00
    frame = build(synthetic(closes_miss, highs_miss, lows_miss, closes_miss, volumes))
    hit = rule_case("turtle_breakout@1", frame, "差一点（C 10.10 = 此前最高价，不严格大于）")
    check("海龟突破差一点不命中", hit, False)

    print(" 4.4 主升浪：50 根 10.00，随后每日 +1.32% 二十根（20 日涨幅 30%），"
          "最后一根量 20 万（V≈1.91）")
    closes = [10.0] * 50 + list(np.round(10.0 * np.power(1.0132, np.arange(1, 21)), 4))
    highs, lows = with_margin(closes, 0.05)
    lows[-1] = closes[-1] - 0.15
    highs[-1] = closes[-1] + 0.10
    opens = closes.copy()
    volumes = [100000] * 69 + [200000]
    frame = build(synthetic(closes, highs, lows, opens, volumes))
    hit = rule_case("main_wave@1", frame, "恰好命中")
    check("主升浪恰好命中", hit, True)
    volumes_miss = [100000] * 69 + [115000]
    frame = build(synthetic(closes, highs, lows, opens, volumes_miss))
    hit = rule_case("main_wave@1", frame, "差一点（V=1.15 合格，V5=1.03 < 1.05）")
    check("主升浪差一点不命中", hit, False)


def check_name_history() -> None:
    print("\n5) 真实扫描：先核对共同过滤的风险状态口径")
    from invest.modules.data import name_on, risk_status_on
    index = filters.name_index()
    risky = sorted(sid for sid, entry in index.items()
                   if any(value != "NORMAL" for value in entry["risk"]))
    plain = sorted(sid for sid, entry in index.items()
                   if not any(value != "NORMAL" for value in entry["risk"]))
    picked = risky[::max(1, len(risky) // 20)][:20]
    picked_plain = plain[::max(1, len(plain) // 20)][:20]
    probes: list[tuple[str, date]] = []
    for security_id in picked:
        entry = index[security_id]
        position = next(item for item in range(len(entry["start"]))
                        if entry["risk"][item] != "NORMAL")
        start = entry["start"][position]
        end = entry["end"][position] or start + 90
        probes.append((security_id, date.fromordinal(min(start + 30, end - 1))))
    for security_id in picked_plain:
        for day in (date(2023, 6, 1), date(2024, 3, 15), date(2025, 8, 20), date(2026, 4, 1),
                    DAY):
            probes.append((security_id, day))
    mismatches = []
    for security_id, day in probes:
        risk, delisting = filters.status_on(index, security_id, np.array([day.toordinal()]))
        name = name_on(security_id, day)
        expected_delisting = None if name is None else ("退" in name)
        if risk[0] != risk_status_on(security_id, day) or delisting[0] != expected_delisting:
            mismatches.append(f"{security_id} {day} 缓存={risk[0]}/{delisting[0]} "
                              f"公开={risk_status_on(security_id, day)}/{expected_delisting}")
    show("核对的（证券×日）对数", f"{len(probes)}（其中风险警示期 {len(picked)} 只、普通股 "
                                    f"{len(picked_plain)} 只）")
    check("缓存口径与 risk_status_on / name_on 不符条数", len(mismatches), 0)
    for line in mismatches[:5]:
        show("  差异", line)


def check_real_scan() -> None:
    print("\n  5.1 单日全市场扫描")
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
    candidates = load_candidates(run_id)
    errors = load_errors(run_id)
    check("候选行数与 run 的命中计数一致", len(candidates), run["hit_count"])
    show("各规则命中数",
         json.dumps({key: int(value) for key, value in
                     candidates.groupby("rule_id").size().items()}, ensure_ascii=False))
    print("  前 5 个候选：")
    for row in candidates.head(5).itertuples():
        reasons = json.loads(row.hit_reason)
        print(f"    · {row.rule_id} {row.security_id}（信号 {row.signal_at}）")
        print(f"      {reasons[0]['condition']}：实际 {reasons[0]['actual']} / "
              f"阈值 {reasons[0]['threshold']}；共 {len(reasons)} 个条件全部满足")

    print("  5.2 再扫 2025-11-17 至 2026-11-16 一年（scan_range）")
    started = time.time()
    run_ids = scan_range(RULE_IDS, date(2025, 11, 17), DAY)
    elapsed = time.time() - started
    runs = [load_run(item) for item in run_ids]
    totals = {rule_id: 0 for rule_id in RULE_IDS}
    for item in runs:
        for row in load_candidates(item["run_id"]).itertuples():
            totals[row.rule_id] += 1
    show("交易日数 / 总耗时", f"{len(run_ids)} / {elapsed:.1f} 秒")
    for rule_id in RULE_IDS:
        show(f"  {rule_id} 命中总数与日均",
             f"{totals[rule_id]} / {totals[rule_id] / len(run_ids):.2f}")
    check("每条规则都能算出日均命中数（非负）",
          all(value >= 0 for value in totals.values()), True)
    check("每日 run 的池子与剔除计数自洽",
          all(item["evaluated_count"] + sum(item["excluded"].values()) == item["pool_count"]
              for item in runs), True)
    check("每天一个 run，互不覆盖", len({item["run_id"] for item in runs}), len(run_ids))


def check_regression() -> None:
    print("\n6) 回归：SIM-1、SIM-2、证券主数据、导入的例子")
    scripts = ["examples_simulation.py", "examples_simulation_run.py",
               "examples_securities.py", "examples_imports.py"]
    for script in scripts:
        started = time.time()
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SYSTEM_ROOT / script)],
                                capture_output=True, text=True, encoding="utf-8")
        tail = [line for line in result.stdout.strip().splitlines() if line.strip()][-1:]
        print(f"  {script}：退出码 {result.returncode}，用时 {time.time() - started:.1f} 秒，"
              f"末行 {tail[0] if tail else '（无输出）'}")
        if result.returncode != 0:
            print(result.stdout[-2000:])
            print(result.stderr[-2000:])
        check(f"回归 {script} 退出码", result.returncode, 0)


def main() -> None:
    check_incremental()
    check_adjusted_return()
    check_limit_prices()
    check_rules()
    check_name_history()
    check_real_scan()
    check_regression()
    print("\n命中数只是机器运行结果，不构成规则有效性判断。")
    if FAILURES:
        print(f"验收未通过：{len(FAILURES)} 项不符 —— {FAILURES}")
        raise SystemExit(1)
    print("验收通过：SCR-1 全部例子与回归实际 = 期望。")


if __name__ == "__main__":
    main()
