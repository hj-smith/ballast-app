"""场外基金净值、积存金克价、晚间 ETF 官方净值与到期定投多窗口自动刷新脚本。

针对场外基金公布时差（境内基金当晚 20:00-22:30 公布 T 日净值；跨境 QDII T+1 晚间至 T+2 早间公布）：
- Windows 计划任务 `InvestOtcNavEvening` 于每晚 21:30 与 23:15（北京时间）自动运行；
- `InvestMorningOpenFill` 于每个交易日 09:35（北京时间）附带调用，补齐隔夜刚发布的 QDII 净值；
- 同步执行已到期且官方净值已到位的 `otc_dca` 定时定投自动调仓；
- 刷新结果写入 `N:\\投资系统\\数据\\runlog\\otc_nav_latest.json`，若出现错误则上报 `auto_heal` 并触发 Webhook 唤醒。
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BJ = timezone(timedelta(hours=8))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run_refresh(*, include_etf_nav: bool = True, include_catalog: bool = True) -> dict[str, Any]:
    from invest.modules.allocation import engine as alloc_engine
    from invest.modules.data import multi_asset_nav, otc_funds
    from invest.modules.data.etf_premium import MONITOR_ETF_CODES
    from invest.modules.industry import etf
    from invest.modules.jobs import auto_heal
    from invest.modules.portfolio import otc_dca
    from invest.platform.runtime.paths import DATA_ROOT

    now_bj = datetime.now(BJ)
    today = now_bj.date()
    summary: dict[str, Any] = {
        "updated_at_bj": now_bj.strftime("%Y-%m-%d %H:%M:%S"),
        "day": today.isoformat(),
        "held_multi_assets": {},
        "dca_extra_funds": [],
        "otc_dca": {},
        "otc_catalog": {},
        "etf_nav": {},
        "errors": [],
    }
    failures: list[dict[str, Any]] = []

    # 1. 刷新全部实盘持仓中的场外基金与积存金
    try:
        held_res = multi_asset_nav.refresh_held_multi_assets()
        summary["held_multi_assets"] = held_res
        for err in held_res.get("errors") or []:
            msg = f"{err.get('code')}: {err.get('error')}"
            summary["errors"].append(msg)
            failures.append({"step": f"held:{err.get('code')}", "name": f"持仓场外净值:{err.get('code')}", "error": msg, "retries": 0})
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        summary["errors"].append(msg)
        failures.append({"step": "held_multi_assets", "name": "持仓场外基金与积存金", "error": msg, "retries": 0})

    # 2. 刷新已启用定投计划里尚无底仓的场外基金净值，并推进到期且官方净值已到位的定投计划
    try:
        active_plans = [p for p in otc_dca.list_plans() if p.get("enabled")]
        for plan in active_plans:
            code = str(plan.get("code") or "").strip()
            if code and code.isdigit() and len(code) == 6:
                try:
                    multi_asset_nav.ensure_otc_fund(code, str(plan.get("name") or ""))
                    summary["dca_extra_funds"].append({"code": code, "ok": True})
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    summary["dca_extra_funds"].append({"code": code, "ok": False, "error": err_msg})
                    summary["errors"].append(f"dca:{code}: {err_msg}")
                    failures.append({"step": f"dca:{code}", "name": f"定投场外净值:{code}", "error": err_msg, "retries": 0})
        summary["otc_dca"] = otc_dca.run_due_dca_plans(today)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        summary["errors"].append(msg)
        failures.append({"step": "otc_dca", "name": "场外定投净值与执行", "error": msg, "retries": 0})

    # 3. 刷新全站 37 只核心场外基金名录与净值历史（std/otc_funds/nav_history.parquet & catalog.json）
    if include_catalog:
        try:
            cat = otc_funds.refresh_otc_funds() or {}
            summary["otc_catalog"] = {
                "as_of": cat.get("as_of"),
                "count": cat.get("count"),
                "error_count": cat.get("error_count", 0),
                "errors": (cat.get("errors") or [])[:5],
            }
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            summary["errors"].append(msg)
            failures.append({"step": "otc_catalog", "name": "核心场外基金净值库", "error": msg, "retries": 0})

    # 4. 刷新核心场内与跨境 QDII ETF 晚间官方单位净值
    if include_etf_nav:
        try:
            codes = sorted(set(MONITOR_ETF_CODES) | set(etf.ETF_UNIVERSE) | {c for c, *_ in alloc_engine.GLOBAL_ETFS})
            rows = etf.fetch_nav(codes, pages=1)
            ok_n = sum(1 for r in rows if r.get("ok"))
            bad = [r for r in rows if not r.get("ok")]
            summary["etf_nav"] = {"ok": ok_n, "total": len(codes), "failed": len(bad), "errors": bad[:5]}
            if bad and ok_n == 0:
                msg = f"ETF 官方净值全部失败（{len(bad)}/{len(codes)}）"
                summary["errors"].append(msg)
                failures.append({"step": "etf_nav", "name": "ETF晚间官方净值", "error": msg, "retries": 0})
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            summary["errors"].append(msg)
            failures.append({"step": "etf_nav", "name": "ETF晚间官方净值", "error": msg, "retries": 0})

    runlog_path = DATA_ROOT / "runlog" / "otc_nav_latest.json"
    _atomic_write_json(runlog_path, summary)

    if failures:
        auto_heal.record_failure("otc_nav_refresh", today, failures, runlog_path)
    else:
        auto_heal.resolve_source("otc_nav_refresh", today)

    return summary


def main() -> int:
    res = run_refresh()
    print(json.dumps({
        "updated_at_bj": res["updated_at_bj"],
        "held_count": len(res.get("held_multi_assets", {}).get("updated") or []),
        "otc_catalog_as_of": res.get("otc_catalog", {}).get("as_of"),
        "etf_nav": res.get("etf_nav"),
        "error_count": len(res.get("errors") or []),
    }, ensure_ascii=False, indent=2))
    return 1 if res.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
