"""全市场历史回补入口：默认 2023-05-01 至最近已收盘交易日。"""
import argparse
import json
from datetime import date

from invest.modules.data import backfill_history, latest_history_day


def main():
    parser = argparse.ArgumentParser(description="全市场股票与 ETF 原价日线历史回补")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2023, 5, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument("--only-missing", action="store_true", help="重用 raw 已取区间，只补 std 缺失业务键")
    parser.add_argument("--sample", type=int, default=None, metavar="N", help="各板块、ETF 与退市证券分层取样")
    args = parser.parse_args()
    result = backfill_history(args.start, args.end or latest_history_day(), args.only_missing, args.sample)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
