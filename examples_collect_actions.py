"""INV-020：编造账户、隔离示例库，真实新浪/巨潮请求；默认等价 --only corporate_actions --sample 5。"""
import argparse
import json
import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from invest.modules.data import resolve, universe
from invest.modules.data import corporate_actions as actions
from invest.modules.data.collect import jobs, runner
from invest.modules.data.collect.config import CollectConfig
from invest.modules.ledger import Account, AccountState, Lot, init_schema, save_state
from invest.platform.calendar import trading_days_between
from invest.platform.runtime.paths import ACCOUNTS_DB, SYSTEM_ROOT

DAY = date(2026, 11, 16)
ROOT = SYSTEM_ROOT / "scratch" / "INV-020"


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}", flush=True)
    assert actual == expected, label


def main():
    parser = argparse.ArgumentParser(description="每日公司行动采集验收")
    parser.add_argument("--only", default="corporate_actions")
    parser.add_argument("--sample", type=int, default=5)
    parser.add_argument("--verify-saved", action="store_true", help="离线复核已保存采集记录与同日行动表去重")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    check("示例入口使用示例账户库", ACCOUNTS_DB.name, "示例业务.sqlite")
    # 独立示例账本只放本卡的编造账户，避免其他卡示例持仓挤占 --sample 5。
    account_db = ROOT / "示例业务.sqlite"
    ids = [resolve("SSE", code, DAY) for code in ("600036", "600941")]
    state = AccountState(Account("INV-020-编造持仓", "REAL", opening_cash=Decimal("10000"),
                                 opening_as_of=DAY))
    state.lots = [Lot(f"INV-020-{i}", sid, "OPENING", DAY, DAY, 100,
                      Decimal("1000"), "CONFIRMED") for i, sid in enumerate(ids)]
    with sqlite3.connect(account_db) as conn:
        init_schema(conn)
        save_state(conn, state)
    std_path = ROOT / "corporate_actions.parquet"
    # 每次验收以空的隔离 std 开始，既看得到增量，也不改正式行动表。
    if not args.verify_saved:
        pd.DataFrame(columns=actions.CORPORATE_ACTION_COLUMNS).to_parquet(std_path, index=False)
    config = CollectConfig()
    order = config.jobs
    check("默认作业顺序", order.index("news") < order.index("corporate_actions")
          < min(order.index(name) for name in ("fund_flow", "concept_cons", "industry_cons")), True)
    with patch.object(jobs, "ACCOUNTS_DB", account_db), \
            patch.object(actions, "STD_CORPORATE_ACTIONS_PATH", std_path), \
            patch.object(runner, "RUNLOG_ROOT", ROOT / "runlog"):
        if args.verify_saved:
            result = json.loads((ROOT / "runlog" / f"daily_{DAY}.json").read_text(encoding="utf-8"))
        else:
            result = runner.run_daily(DAY, args.only.split(","), args.sample, config)
        stat = result["jobs"][0]
        detail = stat["detail"]
        check("重点取到招行、中国移动", set(ids).issubset(detail["selected_security_ids"]), True)
        slot = (len(trading_days_between("SSE", date(1990, 12, 19), DAY)) - 1) % 20
        check("轮转组号", detail["rotation_slot"], slot)
        selected = detail["selected_security_ids"]
        check("非重点按稳定编号取组", all(int(sid[3:]) % 20 == slot
              for sid in selected if sid not in ids), True)
        stocks = universe(DAY, ("STOCK",))
        check("ETF 不调", set(selected).issubset(set(stocks.security_id)), True)
        check("来源仅新浪、巨潮", detail["sources"], ["sina", "cninfo"])
        check("逐来源请求数", stat["attempted"], len(selected) * 2)
        first_frame = pd.read_parquet(std_path)
        first_rows = len(first_frame)
        # raw_ref 是实际 SDK 原表；每只新浪两张、巨潮一张。
        raw_refs = pd.read_parquet(std_path).raw_ref.dropna().unique()
        print(f"首次 std 行数增量：实际 {first_rows} / 期望 大于 0；"
              f"HTTP raw 文件数 {stat['raw_http_files']}；有行动行引用的 SDK raw 文件数 {len(raw_refs)}")
        check("行动表有新增", first_rows > 0, True)
        check("引用的原表均存在", all(Path(ref).exists() for ref in raw_refs), True)
        check("首次逐项成败均记入 runlog", stat["ok"] + stat["failed"], stat["attempted"])
        for item in stat["items"]:
            if item["status"] == "failed":
                check(f"失败原文 {item['key']} 已保存", bool(item["error"]), True)
        if args.verify_saved:
            print("离线复核已保存记录；同日行动表使用真实已采集行重复合并，不新增网络请求。")
            actions._write_actions(first_frame)
        else:
            second = runner.run_daily(DAY, args.only.split(","), args.sample, config)
            second_stat = second["jobs"][0]
            check("重跑逐项成败均记入 runlog", second_stat["ok"] + second_stat["failed"],
                  second_stat["attempted"])
        after = pd.read_parquet(std_path)
        prior_pairs = set(zip(first_frame.security_id, first_frame.source))
        prior_rows = after[[pair in prior_pairs for pair in zip(after.security_id, after.source)]]
        check("同日重跑已有来源行数不变", len(prior_rows), first_rows)
        check("重写同日完整行动表行数不变", actions._write_actions(after), len(after))
        print(f"重跑总行数：实际 {len(after)} / 期望 {first_rows} + 首次来源失败后补入的行动行")
        seconds_per_security = stat["seconds"] / len(selected)
        full_seconds = detail["scheduled_count"] * seconds_per_security
        # INV-004 交回：已通过作业 78.97 分钟，其余留给东财三项。
        remaining = 120 - 78.97 - full_seconds / 60
        estimate = {"priority_count": detail["priority_count"],
                    "rotating_count": detail["rotating_count"],
                    "seconds_per_security": seconds_per_security,
                    "actions_minutes": full_seconds / 60,
                    "existing_passed_minutes": 78.97,
                    "eastmoney_remaining_minutes": remaining,
                    "sample_failed": stat["failed"], "offline_verification": args.verify_saved}
        (ROOT / "estimate.json").write_text(json.dumps(estimate, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"耗时估算（估）：{json.dumps(estimate, ensure_ascii=False)}")
        check("已验证作业加公司行动仍在两小时预算内", remaining > 0, True)
        print("东财三项完整耗时沿用 INV-004 待源恢复核验；不能据此声称全套实跑已在两小时内。")
    print("INV-020 例子全部对上。")


if __name__ == "__main__":
    main()
