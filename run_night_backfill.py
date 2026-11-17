"""夜间全市场回补（北京时间 18:00 起，一次性计划任务 InvestNightBackfill 启动）：
① 全市场股票公司行动（新浪，INV-015 的 ingest_corporate_actions，每 200 只写一次 std）；
② 全市场股票财报三表（新浪，FIN-1 的 fetch_sina_financials，逐只落 scratch、每 200 只入 std 一次）。
可断点续跑：已落盘的证券跳过。单只失败照原文记进日志并继续（逐只串行作业的正常结果）。
输出写 数据\\runlog\\夜间回补_<北京日期>.log。东财不调（白天每日作业要用，且限流）。"""
import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone

import pandas as pd

from invest.modules.data import ingest_corporate_actions, universe
from invest.modules.data.financials import fetch_sina_financials, financial_asset_classes, ingest_financials
from invest.platform.runtime.paths import DATA_ROOT, SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))
TODAY = datetime.now(BJ).date()
LOG = DATA_ROOT / "runlog" / f"夜间回补_{TODAY:%Y-%m-%d}.log"
WORK = SYSTEM_ROOT / "scratch" / "night_backfill" / f"{TODAY:%Y-%m-%d}"
LOG.parent.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)


def say(text):
    print(f"{datetime.now(BJ):%Y-%m-%d %H:%M:%S} {text}")


stocks = universe(TODAY, ("STOCK",))
say(f"开始：在市股票 {len(stocks)} 只")

# ① 公司行动（新浪）
done_path = WORK / "actions_done.json"
done = set(json.loads(done_path.read_text(encoding="utf-8"))) if done_path.exists() else set()
todo = [sid for sid in stocks.security_id if sid not in done]
say(f"① 公司行动：待取 {len(todo)} 只（已完成 {len(done)}）")
for start in range(0, len(todo), 200):
    batch = todo[start:start + 200]
    began = time.perf_counter()
    result = ingest_corporate_actions(batch, ("sina",))
    stats = result["sources"]["sina"]
    for sid, error in stats["errors"].items():
        say(f"   公司行动失败 {sid}：{error}")
    done.update(batch)
    done_path.write_text(json.dumps(sorted(done)), encoding="utf-8")
    say(f"   公司行动 {len(done)}/{len(stocks)}：本批成功 {stats['ok']} 失败 {stats['failed']}，写 std {result['rows_written']} 行，"
        f"{time.perf_counter() - began:.0f} 秒")
say("① 公司行动完成")

# ② 财报三表（新浪）
classes = financial_asset_classes()
stocks["asset_class"] = stocks.code.map(lambda c: classes.get(c, ("GENERIC", ""))[0])
stocks["classification_ref"] = stocks.code.map(
    lambda c: classes.get(c, ("GENERIC", "申万银行/保险官方成分之外;工商映射"))[1])
pending, failed = [], 0
for n, security in enumerate(stocks.to_dict("records"), 1):
    target = WORK / f"fin_{security['code']}.parquet"
    if target.exists():
        continue
    try:
        frame = fetch_sina_financials(security)
    except Exception as error:   # 单只失败：原文进日志，继续下一只
        failed += 1
        say(f"   财报失败 {security['code']}：{type(error).__name__}: {error}")
        say("   " + traceback.format_exc().strip().splitlines()[-1])
        continue
    frame.to_parquet(target, index=False)
    pending.append(target)
    if len(pending) >= 200:
        rows = ingest_financials(pd.concat([pd.read_parquet(p) for p in pending], ignore_index=True))
        say(f"   财报 {n}/{len(stocks)}：入 std 新版本 {rows} 行，累计失败 {failed}")
        pending = []
if pending:
    rows = ingest_financials(pd.concat([pd.read_parquet(p) for p in pending], ignore_index=True))
    say(f"   财报收尾：入 std 新版本 {rows} 行")
say(f"② 财报完成，失败 {failed} 只。全部结束。")
