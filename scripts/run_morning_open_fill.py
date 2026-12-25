"""交易日 09:35 北京时间开盘实时撮合脚本：按真实开盘价先行撮合模拟盘 PENDING 委托（不提前写入收盘净值，留待 16:10 官方盘后定盘）。"""
from __future__ import annotations

import io
import json
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# pythonw.exe 下 sys.stdout/stderr 为 None，提前绑定安全缓冲防止三方库写流崩溃
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

from invest.modules.simulation import portfolio_paper as pp

RUNLOG_PATH = Path(r"N:\投资系统\数据\runlog\morning_open_fill_latest.json")


def main() -> None:
    bj_now = datetime.now(timezone(timedelta(hours=8)))
    RUNLOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = pp.fill_pending_orders_at_morning_open(bj_now.date())
        # 若首次实时开盘行情拉取为空（开盘首分钟抖动），等待 3 秒重试一次
        if isinstance(res, dict) and res.get("error") and int(res.get("accounts") or 0) > 0:
            import time
            time.sleep(3)
            res = pp.fill_pending_orders_at_morning_open(bj_now.date())
        fill_err = str(res.get("error") or "").strip() if isinstance(res, dict) else ""
        open_fill_ok = not bool(fill_err)
        fill_status = "ok" if open_fill_ok else "deferred_quote_unavailable"
        # 早间同步补刷一次场外基金（含隔夜次早才公布 T-1/T-2 净值的 QDII）与到期定投，不因网络波动阻断开盘撮合
        try:
            from scripts.refresh_otc_navs import run_refresh
            otc_res = run_refresh(include_etf_nav=False, include_catalog=True)
            out = {
                "ran_at_bj": bj_now.strftime("%Y-%m-%d %H:%M:%S"),
                "ok": open_fill_ok,
                "status": fill_status,
                "open_fill": res,
                "otc_nav_refresh": {
                    "updated_at_bj": otc_res.get("updated_at_bj"),
                    "held_count": len(otc_res.get("held_multi_assets", {}).get("updated") or []),
                    "otc_catalog_as_of": otc_res.get("otc_catalog", {}).get("as_of"),
                    "error_count": len(otc_res.get("errors") or []),
                },
            }
            if fill_err:
                out["error"] = fill_err
        except Exception as exc:
            out = {
                "ran_at_bj": bj_now.strftime("%Y-%m-%d %H:%M:%S"),
                "ok": False if not open_fill_ok else True,
                "status": fill_status,
                "open_fill": res,
                "otc_nav_refresh_error": f"{type(exc).__name__}: {exc}",
            }
            if fill_err:
                out["error"] = fill_err
        RUNLOG_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
    except Exception as exc:
        err_doc = {
            "ran_at_bj": bj_now.strftime("%Y-%m-%d %H:%M:%S"),
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        RUNLOG_PATH.write_text(json.dumps(err_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
