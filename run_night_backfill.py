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
# 参数：--run-name <名>（续跑时用同一个名，默认今天日期）；--stop-at "YYYY-MM-DD HH:MM"（北京时间，到点收尾退出，可续跑）
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
RUN_NAME = args.get("--run-name", f"{TODAY:%Y-%m-%d}")
STOP_AT = datetime.strptime(args["--stop-at"], "%Y-%m-%d %H:%M").replace(tzinfo=BJ) if "--stop-at" in args else None
LOG = DATA_ROOT / "runlog" / f"夜间回补_{RUN_NAME}.log"
WORK = SYSTEM_ROOT / "scratch" / "night_backfill" / RUN_NAME
LOG.parent.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)


def say(text):
    print(f"{datetime.now(BJ):%Y-%m-%d %H:%M:%S} {text}")


def time_up() -> bool:
    return STOP_AT is not None and datetime.now(BJ) >= STOP_AT


def ingest_files(paths, label):
    rows = ingest_financials(pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True))
    say(f"   财报{label}：{len(paths)} 只入 std，新版本 {rows} 行")


stocks = universe(TODAY, ("STOCK",))
say(f"开始：在市股票 {len(stocks)} 只；工作目录 {WORK.name}；"
    + (f"到 {STOP_AT:%m-%d %H:%M} 收尾停止" if STOP_AT else "跑到结束"))

# ① 公司行动（新浪）
done_path = WORK / "actions_confirmed.json"
legacy_done = WORK / "actions_done.json"
if done_path.exists():
    done = set(json.loads(done_path.read_text(encoding="utf-8")))
elif legacy_done.exists():
    done = set(json.loads(legacy_done.read_text(encoding="utf-8")))
    failed_in_log = {parts[1].split("：", 1)[0] for line in LOG.read_text(encoding="utf-8").splitlines()
                     if len(parts := line.split("公司行动失败 ", 1)) == 2}
    done -= failed_in_log
else:
    done = set()
todo = [sid for sid in stocks.security_id if sid not in done]
say(f"① 公司行动：待取 {len(todo)} 只（已完成 {len(done)}）")
for start in range(0, len(todo), 200):
    if time_up():
        say(f"到点停止（公司行动阶段，已完成 {len(done)} 只），用同一工作目录名续跑")
        sys.exit(0)
    batch = todo[start:start + 200]
    began = time.perf_counter()
    result = ingest_corporate_actions(batch, ("sina",))
    stats = result["sources"]["sina"]
    for sid, error in stats["errors"].items():
        say(f"   公司行动失败 {sid}：{error}")
    done.update(set(batch) - stats["errors"].keys())
    done_path.write_text(json.dumps(sorted(done)), encoding="utf-8")
    say(f"   公司行动 {len(done)}/{len(stocks)}：本批成功 {stats['ok']} 失败 {stats['failed']}，写 std {result['rows_written']} 行，"
        f"{time.perf_counter() - began:.0f} 秒")
say(f"① 公司行动：成功 {len(done)}/{len(stocks)}，剩余失败 {len(stocks) - len(done)} 只可续跑")

# ② 财报三表（新浪）
classes = financial_asset_classes()
stocks["asset_class"] = stocks.code.map(lambda c: classes.get(c, ("GENERIC", ""))[0])
stocks["classification_ref"] = stocks.code.map(
    lambda c: classes.get(c, ("GENERIC", "申万银行/保险官方成分之外;工商映射"))[1])
ingested_path = WORK / "fin_ingested.json"
ingested = set(json.loads(ingested_path.read_text(encoding="utf-8"))) if ingested_path.exists() else set()


def flush(paths, label):
    ingest_files(paths, label)
    ingested.update(p.name for p in paths)
    ingested_path.write_text(json.dumps(sorted(ingested)), encoding="utf-8")


# 上次被停时已抓下、还没入 std 的文件先补入（入 std 同值不生新版本）
leftover = [p for p in sorted(WORK.glob("fin_*.parquet")) if p.name not in ingested]
for start in range(0, len(leftover), 200):
    flush(leftover[start:start + 200], f"补入上次未入的 {start + 1}—{start + len(leftover[start:start + 200])}")

pending, failed = [], 0
for n, security in enumerate(stocks.to_dict("records"), 1):
    target = WORK / f"fin_{security['code']}.parquet"
    if target.exists():
        continue
    if time_up():
        if pending:
            flush(pending, "到点收尾")
        say(f"到点停止（财报阶段，已落盘 {len(ingested)} 只），用同一工作目录名续跑")
        sys.exit(0)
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
        flush(pending, f" {n}/{len(stocks)}（累计失败 {failed}）")
        pending = []
if pending:
    flush(pending, "收尾")
say(f"② 财报完成，失败 {failed} 只。全部结束。")
