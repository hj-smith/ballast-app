"""收盘后每日采集命令行入口（不创建计划任务）。"""
import argparse
from datetime import date, datetime
from zoneinfo import ZoneInfo

from invest.modules.data.collect import run_daily


def main():
    parser = argparse.ArgumentParser(description="全市场每日采集")
    parser.add_argument("--date", type=date.fromisoformat,
                        default=datetime.now(ZoneInfo("Asia/Shanghai")).date(), help="交易日期 YYYY-MM-DD")
    parser.add_argument("--jobs", "--only", dest="jobs", help="逗号分隔作业名；concept=concept_cons")
    parser.add_argument("--sample", type=int, help="每类只取前 N 只证券/板块；全量快照不截断")
    args = parser.parse_args()
    result = run_daily(args.date, args.jobs.split(",") if args.jobs else None, args.sample)
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
