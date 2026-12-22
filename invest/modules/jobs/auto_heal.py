"""自动更新失败兜底与上升掌门修复工单机制。

设计原则：
1. 第一层兜底：各采集与研究步骤内置瞬断重试（指数退避）与多源降级，避免单次网络抖动导致误报；
2. 第二层上报：若重试耗尽仍失败，原子写入结构化工单 `N:\\投资系统\\数据\\runlog\\auto_heal_latest.json`、
   追加历史流水 `auto_heal_queue.jsonl`，并生成可读工单 `掌门待修工单.md`；
3. 自动清零：当同一作业下次全绿跑通时自动将对应来源的 OPEN 工单标记为 RESOLVED；
4. 全站可见：首页 `/`、`/data` 数据健康横幅与 `/api/system/auto-heal` 实时透出未闭环异常；
   Ballast 掌门巡检或定时调度优先读取 `auto_heal_latest.json` 自动介入诊断修复。
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from invest.platform.runtime.paths import DATA_ROOT

BJ = timezone(timedelta(hours=8))
RUNLOG_ROOT = DATA_ROOT / "runlog"
LATEST_PATH = RUNLOG_ROOT / "auto_heal_latest.json"
QUEUE_PATH = RUNLOG_ROOT / "auto_heal_queue.jsonl"
TICKET_MD_PATH = RUNLOG_ROOT / "掌门待修工单.md"


def _now_bj() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def _load_state(latest_path: Path | None = None) -> dict[str, Any]:
    path = latest_path or LATEST_PATH
    if not path.is_file():
        return {"schema": "ballast.auto_heal.v1", "updated_at_bj": None, "sources": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("sources"), dict):
            return data
        raise ValueError("auto_heal_latest.json 结构缺失 sources 字典")
    except Exception as exc:
        # 绝不静默清空覆写损坏状态文件：先原样另存 .corrupt 并写入一条显式 OPEN 告警工单
        corrupt_path = path.with_name(f"{path.stem}.corrupt.{datetime.now(BJ).strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        try:
            corrupt_path.write_bytes(path.read_bytes())
        except OSError:
            pass
        now_s = _now_bj()
        return {
            "schema": "ballast.auto_heal.v1",
            "updated_at_bj": now_s,
            "sources": {
                "auto_heal_state": {
                    "source": "auto_heal_state",
                    "day": now_s[:10],
                    "status": "OPEN",
                    "escalated_at_bj": now_s,
                    "resolved_at_bj": None,
                    "runlog": str(corrupt_path),
                    "failures": [{
                        "step": "load_state",
                        "name": "自愈状态文件损坏",
                        "error": f"{type(exc).__name__}: {exc}（已备份原件至 {corrupt_path.name}）",
                        "retries": 0,
                    }],
                }
            },
        }


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _render_ticket_md(state: dict[str, Any]) -> str:
    open_items = [
        (src, rec) for src, rec in sorted((state.get("sources") or {}).items())
        if rec.get("status") == "OPEN"
    ]
    lines = [
        "# Ballast 自动更新异常 · 掌门待修工单",
        "",
        f"> 更新时间（北京时间）：{state.get('updated_at_bj') or _now_bj()}",
        f"> 当前未闭环异常来源数：**{len(open_items)}**",
        "",
    ]
    if not open_items:
        lines.append("当前全部自动更新作业均已恢复正常，无未闭环工单。")
        return "\n".join(lines) + "\n"

    for src, rec in open_items:
        lines.append(f"## [{src}] 交易日 {rec.get('day')}（上报于 {rec.get('escalated_at_bj')}）")
        if rec.get("runlog"):
            lines.append(f"- 日志文件：`{rec['runlog']}`")
        if rec.get("webhook_error"):
            lines.append(f"- Webhook 唤醒失败：`{rec['webhook_error']}`")
        lines.append(f"- 失败项数：{len(rec.get('failures') or [])}")
        for f in rec.get("failures") or []:
            step = f.get("step") or "unknown"
            name = f.get("name") or step
            label = f"{name}（{step}）" if name != step else step
            err = f.get("error") or "未知错误"
            retries = f.get("retries", 0)
            lines.append(f"  - **{label}**（重试 {retries} 次后仍失败）：`{err}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def record_failure(
    source: str,
    day: date | str,
    failures: list[dict[str, Any]],
    runlog_path: Path | str | None = None,
    *,
    latest_path: Path | None = None,
    queue_path: Path | None = None,
    ticket_path: Path | None = None,
) -> dict[str, Any]:
    """登记自动更新失败工单并触发上报（原子落盘 + 可选外部唤醒钩子）。"""
    now_str = _now_bj()
    day_str = day.isoformat() if isinstance(day, date) else str(day)[:10]
    clean_failures = [
        {
            "step": str(f.get("step") or f.get("name") or "unknown"),
            "name": str(f.get("name") or f.get("step") or "unknown"),
            "error": str(f.get("error") or "未知错误"),
            "retries": int(f.get("retries") or 0),
        }
        for f in failures
    ]
    incident = {
        "source": source,
        "day": day_str,
        "status": "OPEN",
        "escalated_at_bj": now_str,
        "resolved_at_bj": None,
        "runlog": str(runlog_path) if runlog_path else None,
        "failures": clean_failures,
        "webhook_error": None,
    }

    lp = latest_path or LATEST_PATH
    qp = queue_path or QUEUE_PATH
    tp = ticket_path or TICKET_MD_PATH

    # 生产工单（未传测试用 latest_path 时）同步通过本地 webhook.txt 唤醒 Ballast 掌门自动修复；失败记入 webhook_error 不吞错
    if latest_path is None:
        webhook_file = DATA_ROOT / "反馈" / "webhook.txt"
        if webhook_file.is_file():
            url = webhook_file.read_text(encoding="utf-8").strip()
            if url:
                sig = hashlib.sha256(
                    json.dumps([(f["step"], f["error"][:120]) for f in clean_failures], ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:8]
                names = "、".join(f["name"] for f in clean_failures)
                payload = json.dumps({
                    "id": f"autoheal-{source}-{day_str}-{sig}",
                    "source": "auto_heal",
                    "day": day_str,
                    "summary": f"自动更新失败[{source} {day_str}]：{names}（共 {len(clean_failures)} 项）",
                    "ticket": str(tp),
                    "runlog": str(runlog_path) if runlog_path else "",
                }, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=payload,
                    method="POST",
                    headers={"Content-Type": "application/json", "User-Agent": "Ballast-AutoHeal/1.0"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=15):
                        pass
                except Exception as exc:
                    incident["webhook_error"] = f"{type(exc).__name__}: {exc}"

    state = _load_state(lp)
    state["updated_at_bj"] = now_str
    state.setdefault("sources", {})[source] = incident
    _write_atomic(lp, json.dumps(state, ensure_ascii=False, indent=2))
    _write_atomic(tp, _render_ticket_md(state))

    qp.parent.mkdir(parents=True, exist_ok=True)
    with qp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "OPEN", **incident}, ensure_ascii=False) + "\n")
    return incident


def resolve_source(
    source: str,
    day: date | str,
    *,
    latest_path: Path | None = None,
    queue_path: Path | None = None,
    ticket_path: Path | None = None,
) -> bool:
    """当某来源作业全绿通过时，自动闭环其历史 OPEN 工单。"""
    lp = latest_path or LATEST_PATH
    qp = queue_path or QUEUE_PATH
    tp = ticket_path or TICKET_MD_PATH
    state = _load_state(lp)
    existing = (state.get("sources") or {}).get(source)
    if not existing or existing.get("status") != "OPEN":
        return False
    now_str = _now_bj()
    day_str = day.isoformat() if isinstance(day, date) else str(day)[:10]
    existing["status"] = "RESOLVED"
    existing["resolved_at_bj"] = now_str
    existing["resolved_day"] = day_str
    state["updated_at_bj"] = now_str
    _write_atomic(lp, json.dumps(state, ensure_ascii=False, indent=2))
    _write_atomic(tp, _render_ticket_md(state))
    qp.parent.mkdir(parents=True, exist_ok=True)
    with qp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "RESOLVED", "source": source, "day": day_str, "resolved_at_bj": now_str}, ensure_ascii=False) + "\n")
    return True


def open_incidents(*, latest_path: Path | None = None) -> list[dict[str, Any]]:
    state = _load_state(latest_path)
    return [
        rec for _, rec in sorted((state.get("sources") or {}).items())
        if rec.get("status") == "OPEN"
    ]


def health_alert_lines(*, latest_path: Path | None = None) -> list[str]:
    """生成供首页 `/` 与 `/data` 展示的未闭环上报预警文案。"""
    alerts: list[str] = []
    for rec in open_incidents(latest_path=latest_path):
        src = rec.get("source")
        day_s = rec.get("day")
        names = "、".join(f.get("name") or f.get("step") or "?" for f in (rec.get("failures") or []))
        alerts.append(f"【自动更新失败·已上报掌门】{src}（{day_s}）存在未恢复失败项：{names}（见 掌门待修工单.md）")
    return alerts
