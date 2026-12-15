"""收盘后每日采集命令行入口（不创建计划任务）。"""
import argparse
import os
from datetime import date, datetime
from zoneinfo import ZoneInfo

# 台式机算力分配（门规 v3.99.2）：在加载数值库前封顶线程数，避免占满台式机 24 核
DEFAULT_MAX_THREADS = int(os.environ.get("INVEST_MAX_THREADS", "4"))
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_env_key, str(DEFAULT_MAX_THREADS))
import pyarrow as _pa
_pa.set_cpu_count(DEFAULT_MAX_THREADS)
_pa.set_io_thread_count(DEFAULT_MAX_THREADS)

from invest.modules.data.collect import run_daily


def main():
    parser = argparse.ArgumentParser(description="全市场每日采集")
    parser.add_argument("--date", type=date.fromisoformat,
                        default=datetime.now(ZoneInfo("Asia/Shanghai")).date(), help="交易日期 YYYY-MM-DD")
    parser.add_argument("--jobs", "--only", dest="jobs", help="逗号分隔作业名；concept=concept_cons")
    parser.add_argument("--sample", type=int, help="每类只取前 N 只证券/板块；全量快照不截断")
    args = parser.parse_args()
    result = run_daily(args.date, args.jobs.split(",") if args.jobs else None, args.sample)
    if args.sample is None:
        from invest.modules.jobs import auto_heal

        failed_jobs = [
            {"step": j.get("job", "collect"), "name": f"采集:{j.get('job', 'collect')}",
             "error": f"失败 {j.get('failed')} 项（ok={j.get('ok')}）", "retries": 0}
            for j in (result.get("jobs") or [])
            if j.get("failed")
        ]
        if failed_jobs:
            auto_heal.record_failure("daily_collect", args.date, failed_jobs, result.get("runlog"))
        else:
            auto_heal.resolve_source("daily_collect", args.date)
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
