"""交易日 09:35 北京时间开盘实时撮合脚本：按真实开盘价先行撮合模拟盘 PENDING 委托（不提前写入收盘净值，留待 16:10 官方盘后定盘）。"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from invest.modules.simulation import portfolio_paper as pp


def main() -> None:
    bj_now = datetime.now(timezone(timedelta(hours=8)))
    res = pp.fill_pending_orders_at_morning_open(bj_now.date())
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
