"""Ballast 数据湖后台长跑任务与云端备份进度/异常监控模块。

覆盖四条无人值守数据湖流水线（纯本地零网络阻塞读取，不干扰在跑任务）：
1. `BallastVenvooV2Colab`：Colab High-RAM CPU 10 年 L2 v2 流式压缩 + 30 TB Google Drive 冷备；
2. `BallastBaostock5mBackfill`：国内直连 2020–2021 零幸存者偏差 A 股 5 分钟 K 线补采；
3. `BallastBackup115Sync`：115 网盘 OpenList WebDAV 增量冷备；
4. `BallastDataLakeDaily`：每日 22:10 BJ 衍生品 + 另类数据湖 + NAS/115 同步。

供 `/api/system/data-lake-status`、`_data_status()` 健康告警栏与每日巡检复用；
发现进程意外退出或日志停滞超阈值时自动上报 `auto_heal`（故障恢复后自动清零）。
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from invest.platform.runtime.paths import DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
LOGS_DIR = DATA_ROOT.parent / "scratch" / "data_lake" / "logs"
COLAB_LOG = LOGS_DIR / "colab_venvoo.log"
COLAB_115_COLD_LOG = LOGS_DIR / "colab_115_cold.log"
COLAB_115_COLD_JSON = LOGS_DIR / "colab_115_cold_latest.json"
BAOSTOCK_LOG = LOGS_DIR / "baostock_5m.log"
BACKUP_115_LOG = LOGS_DIR / "backup_115.log"
BACKUP_115_JSON = DATA_ROOT / "runlog" / "backup_115_latest.json"
DAILY_JSON = DATA_ROOT / "runlog" / "data_lake_daily_latest.json"
BAOSTOCK_ROOT = DATA_ROOT / "raw" / "baostock_5m"
VENVOO_V2_DAILY = STD_ROOT / "l2_daily_microstructure_v2"

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_COLAB_DAY_RE = re.compile(r"\[(\d{4})\]\s+(\d+)/(\d+)\s+(\d{8})\s+stocks=(\d+)")
_COLAB_STAGE_RE = re.compile(r"\[stage\s+(\d{8})\]\s+(.+)")
_COLAB_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+BJ\]")
_BAO_PROG_RE = re.compile(r"\[w\d+\]\s+(\d+)/(\d+)\s+\((\d{4}):([^)]+)\)\s+ok=(\d+)\s+cached=(\d+)\s+empty=(\d+)\s+err=(\d+)")
_B115_DONE_RE = re.compile(r"115_BACKUP_DONE:\s*(\{.*\})")


def _tail_lines(path: Path, max_lines: int = 80, max_bytes: int = 32768) -> list[str]:
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        return text.splitlines()[-max_lines:]
    except Exception:
        return []


def _file_age_minutes(path: Path, now: datetime) -> float | None:
    if not path.is_file():
        return None
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=BJ)
    return round(max(0.0, (now - mtime).total_seconds() / 60.0), 1)


def _scheduled_task_states(names: tuple[str, ...]) -> dict[str, str]:
    """一次 PowerShell 无窗查询多个计划任务状态，失败时静默降级为 unknown。"""
    ps_list = ",".join(f"'{n}'" for n in names)
    cmd = [
        "powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command",
        f"Get-ScheduledTask -TaskName {ps_list} -ErrorAction SilentlyContinue | "
        "Select-Object TaskName,@{n='State';e={$_.State.ToString()}} | ConvertTo-Json -Compress",
    ]
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=12, creationflags=_CREATE_NO_WINDOW,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return {}
        data = json.loads(p.stdout.strip())
        if isinstance(data, dict):
            data = [data]
        return {str(r.get("TaskName")): str(r.get("State")) for r in data if isinstance(r, dict)}
    except Exception:
        return {}


def inspect_data_lake_workers(
    *,
    now: datetime | None = None,
    update_auto_heal: bool = False,
    query_tasks: bool = True,
) -> dict[str, Any]:
    """检查数据湖长跑采集与双云备份状态，返回结构化进度与异常告警列表。"""
    now_bj = now.astimezone(BJ) if now else datetime.now(BJ)
    task_names = (
        "BallastVenvooV2Colab",
        "BallastBaostock5mBackfill",
        "BallastBackup115Sync",
        "BallastDataLakeDaily",
        "Ballast115RawColdBackup",
    )
    states = _scheduled_task_states(task_names) if query_tasks else {}
    alerts: list[str] = []

    # 1. BallastVenvooV2Colab
    v_lines = _tail_lines(COLAB_LOG, 120)
    v_state = states.get("BallastVenvooV2Colab", "unknown")
    v_age_min = _file_age_minutes(COLAB_LOG, now_bj)
    v_last_ts = ""
    v_last_done: dict[str, Any] = {}
    v_last_stage = ""
    v_finished = False
    v_has_error = ""
    for ln in v_lines:
        m_ts = _COLAB_TS_RE.match(ln)
        if m_ts:
            v_last_ts = m_ts.group(1)
        m_day = _COLAB_DAY_RE.search(ln)
        if m_day:
            v_last_done = {
                "year": m_day.group(1),
                "done_in_chunk": int(m_day.group(2)),
                "chunk_size": int(m_day.group(3)),
                "last_day": m_day.group(4),
                "stocks": int(m_day.group(5)),
            }
        m_st = _COLAB_STAGE_RE.search(ln)
        if m_st:
            v_last_stage = f"{m_st.group(1)}: {m_st.group(2)[:80]}"
        if "ALL YEARS DONE" in ln or "Pipeline Complete" in ln:
            v_finished = True
        if "Traceback" in ln or "RuntimeError:" in ln or "FATAL" in ln:
            v_has_error = ln[-140:]
    local_v2_days = len(list(VENVOO_V2_DAILY.rglob("*.parquet"))) if VENVOO_V2_DAILY.is_dir() else 0

    # 读取 backup_115_latest.json 实时进度：块间 115 同步子进程可能跑 60+ 分钟，期间主日志静默属正常
    b115_live: dict[str, Any] = {}
    b115_live_error: str | None = None
    b115_live_age_min = _file_age_minutes(BACKUP_115_JSON, now_bj)
    if BACKUP_115_JSON.is_file():
        try:
            parsed_b115 = json.loads(BACKUP_115_JSON.read_text(encoding="utf-8"))
            if isinstance(parsed_b115, dict):
                b115_live = parsed_b115
            else:
                b115_live_error = "backup_115_latest.json 结构非 JSON 对象"
                alerts.append(f"115 实时进度回执损坏：{b115_live_error}")
        except Exception as exc:
            b115_live_error = f"{type(exc).__name__}: {exc}"
            alerts.append(f"115 实时进度回执损坏（无法解析 backup_115_latest.json）：{b115_live_error}")
    in_post_chunk_115_sync = any(
        ("115/NAS SYNC" in ln or "Running backup_to_115.py" in ln) for ln in v_lines[-5:]
    )
    if in_post_chunk_115_sync and b115_live_error is None and b115_live and b115_live_age_min is not None and b115_live_age_min <= 15.0:
        v_age_min = min(v_age_min, b115_live_age_min) if v_age_min is not None else b115_live_age_min
        _prog = b115_live.get("progress") or "—"
        _up = b115_live.get("uploaded")
        _up_gb = b115_live.get("uploaded_gb")
        _err = b115_live.get("err")
        _up_txt = f"{_up} 个" if _up is not None else "—"
        _gb_txt = f"{float(_up_gb):.2f} GB" if _up_gb is not None else "—"
        _err_txt = str(_err) if _err is not None else "—"
        v_last_stage = f"块后 115 同步中（{_prog}，已传 {_up_txt} / {_gb_txt}，err={_err_txt}）"

    v_status = "running" if v_state == "Running" else ("done" if v_finished else "stopped")
    if v_state == "Running" and v_age_min is not None and v_age_min > 25.0:
        v_status = "stalled"
        alerts.append(f"BallastVenvooV2Colab 日志已停滞 {v_age_min:.0f} 分钟（最后阶段：{v_last_stage or v_last_ts}）")
    elif v_state not in ("Running", "unknown") and not v_finished:
        v_status = "stopped_unexpected"
        alerts.append(f"BallastVenvooV2Colab 任务未运行（状态 {v_state}，未完结，最后进度 {v_last_done.get('last_day') or '无'}）")
    if v_has_error and v_status != "running":
        alerts.append(f"BallastVenvooV2Colab 报错：{v_has_error}")

    # 2. BallastBaostock5mBackfill
    b_lines = _tail_lines(BAOSTOCK_LOG, 100)
    b_state = states.get("BallastBaostock5mBackfill", "unknown")
    b_age_min = _file_age_minutes(BAOSTOCK_LOG, now_bj)
    b_prog: dict[str, Any] = {}
    b_finished = False
    b_timeouts = 0
    for ln in b_lines:
        m_p = _BAO_PROG_RE.search(ln)
        if m_p:
            b_prog = {
                "idx": int(m_p.group(1)),
                "total": int(m_p.group(2)),
                "year": m_p.group(3),
                "code": m_p.group(4),
                "ok": int(m_p.group(5)),
                "cached": int(m_p.group(6)),
                "empty": int(m_p.group(7)),
                "err": int(m_p.group(8)),
            }
        if "ALL_DONE" in ln or "Backfill complete" in ln or (b_prog and b_prog["idx"] >= b_prog["total"] > 0):
            b_finished = True
        if "timed out" in ln or "接收数据异常" in ln:
            b_timeouts += 1
    bao_files = len(list(BAOSTOCK_ROOT.rglob("*.parquet"))) if BAOSTOCK_ROOT.is_dir() else 0

    b_status = "running" if b_state == "Running" else ("done" if b_finished else "stopped")
    if b_state == "Running" and b_age_min is not None and b_age_min > 30.0:
        b_status = "stalled"
        alerts.append(f"BallastBaostock5mBackfill 日志已停滞 {b_age_min:.0f} 分钟（进度 {b_prog.get('idx', '?')}/{b_prog.get('total', '?')}）")
    elif b_state not in ("Running", "unknown") and not b_finished:
        b_status = "stopped_unexpected"
        alerts.append(f"BallastBaostock5mBackfill 任务未运行（状态 {b_state}，已落盘 {bao_files} 文件）")

    # 3. 115 网盘冷备摘要
    b115_lines = _tail_lines(BACKUP_115_LOG, 40)
    b115_summary: dict[str, Any] = {}
    for ln in reversed(b115_lines):
        m_115 = _B115_DONE_RE.search(ln)
        if m_115:
            try:
                b115_summary = json.loads(m_115.group(1))
            except Exception as exc:
                b115_summary = {"parse_error": f"{type(exc).__name__}: {exc}"}
                alerts.append(f"115 网盘完成摘要解析失败：{type(exc).__name__}: {exc}")
            break
    b115_age_h = round((_file_age_minutes(BACKUP_115_LOG, now_bj) or 0.0) / 60.0, 1) if BACKUP_115_LOG.is_file() else None
    if b115_summary and not b115_summary.get("parse_error") and not b115_summary.get("ok"):
        alerts.append(f"115 网盘最近一次备份存在异常（err={b115_summary.get('err')}）")
    if b115_live and b115_live.get("err") is not None and int(b115_live.get("err")) > 0:
        alerts.append(f"115 网盘当前同步存在失败项（err={b115_live.get('err')}）")

    # 4. 每日数据湖例行任务
    daily_meta: dict[str, Any] = {}
    if DAILY_JSON.is_file():
        try:
            d_doc = json.loads(DAILY_JSON.read_text(encoding="utf-8"))
            if isinstance(d_doc, dict):
                daily_meta = {
                    "ran_at_bj": d_doc.get("ran_at_bj") or "",
                    "ok": d_doc.get("ok"),
                    "steps": list((d_doc.get("steps") or {}).keys()),
                }
            else:
                daily_meta = {"parse_error": "data_lake_daily_latest.json 结构非 JSON 对象"}
                alerts.append("每日数据湖回执损坏：data_lake_daily_latest.json 结构非 JSON 对象")
        except Exception as exc:
            daily_meta = {"parse_error": f"{type(exc).__name__}: {exc}"}
            alerts.append(f"每日数据湖回执损坏（无法解析 data_lake_daily_latest.json）：{type(exc).__name__}: {exc}")

    # 5. 6.6 TB 原始逐笔慢速冷备（Google Drive 30TB -> 115 官方开放接口 + 阿里云 OSS）
    c115_state = states.get("Ballast115RawColdBackup", "unknown")
    c115_age_min = _file_age_minutes(COLAB_115_COLD_JSON, now_bj)
    c115_meta: dict[str, Any] = {}
    c115_err: str | None = None
    if COLAB_115_COLD_JSON.is_file():
        try:
            parsed_c115 = json.loads(COLAB_115_COLD_JSON.read_text(encoding="utf-8"))
            if isinstance(parsed_c115, dict):
                c115_meta = parsed_c115
            else:
                c115_err = "colab_115_cold_latest.json 结构非 JSON 对象"
                alerts.append(f"6.6TB 115冷备回执损坏：{c115_err}")
        except Exception as exc:
            c115_err = f"{type(exc).__name__}: {exc}"
            alerts.append(f"6.6TB 115冷备回执损坏：{c115_err}")
    c115_status = "running" if c115_state == "Running" else ("idle_caught_up" if c115_meta.get("state") == "idle_caught_up" else "stopped")
    if c115_state == "Running" and c115_age_min is not None and c115_age_min > 75.0:
        c115_status = "stalled"
        alerts.append(f"Ballast115RawColdBackup 回执已停滞 {c115_age_min:.0f} 分钟")
    elif c115_state not in ("Running", "unknown") and c115_meta.get("state") not in ("idle_caught_up",):
        c115_status = "stopped_unexpected"
        alerts.append(f"Ballast115RawColdBackup 任务未运行（状态 {c115_state}）")

    result = {
        "checked_at_bj": now_bj.strftime("%Y-%m-%d %H:%M:%S"),
        "ok": len(alerts) == 0,
        "alert_count": len(alerts),
        "alerts": alerts,
        "venvoo_v2_colab": {
            "task_state": v_state,
            "status": v_status,
            "log_age_min": v_age_min,
            "last_ts_bj": v_last_ts,
            "last_done": v_last_done,
            "last_stage": v_last_stage,
            "local_v2_daily_files": local_v2_days,
        },
        "baostock_5m": {
            "task_state": b_state,
            "status": b_status,
            "log_age_min": b_age_min,
            "progress": b_prog,
            "local_parquet_files": bao_files,
            "recent_timeouts": b_timeouts,
        },
        "backup_115": {
            "task_state": states.get("BallastBackup115Sync", "unknown"),
            "log_age_hours": b115_age_h,
            "live_age_min": b115_live_age_min,
            "live_progress": b115_live,
            "parse_error": b115_live_error,
            "last_done": b115_summary,
        },
        "raw_115_cold_backup": {
            "task_state": c115_state,
            "status": c115_status,
            "receipt_age_min": c115_age_min,
            "parse_error": c115_err,
            "latest": c115_meta,
            "remote_dir": "/Ballast数据湖/venvoo_raw_10y/",
        },
        "daily_data_lake": {
            "task_state": states.get("BallastDataLakeDaily", "unknown"),
            "last_run": daily_meta,
        },
    }

    if update_auto_heal:
        try:
            from invest.modules.jobs import auto_heal
            today_d: date = now_bj.date()
            if alerts:
                auto_heal.record_failure("data_lake_workers", today_d, alerts, COLAB_LOG if COLAB_LOG.is_file() else None)
            else:
                auto_heal.resolve_source("data_lake_workers", today_d)
        except Exception:
            pass

    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="检查 Ballast 数据湖长跑任务与备份监控状态")
    ap.add_argument("--update-auto-heal", action="store_true", help="将异常/恢复状态同步写入 auto_heal")
    args = ap.parse_args()
    print(json.dumps(inspect_data_lake_workers(update_auto_heal=args.update_auto_heal), ensure_ascii=False, indent=2))
