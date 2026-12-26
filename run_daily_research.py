"""每日研究作业（RUN-1）：全市场采集完成后按顺序把当天研究跑一遍，结果直接进工作台。

跑法：`.venv\\Scripts\\python.exe -X utf8 -B run_daily_research.py --day 2026-11-17`

步骤（每步独立：失败照记原文、继续下一步）：
⓪ 收盘门禁：北京时间（UTC+8）15:05 收盘门禁，防止本机非北京时区（如太平洋夏令时）把定时任务提前到北京 15:00 撞上收盘；
① 等采集完成：读 `数据\\runlog\\daily_<day>.json`，一旦 `snapshot` 作业已结束且当天全市场日线已落盘（≥1000 行）就立即放行，
   不傻等排在最后的 59 分钟个股新闻（`news`）或分钟线；若整轮采集已非 `running` 但当日日线仍未落盘则记失败；
② 国债增量：中债全期限收益率，当天一次请求；
③ 指数增量：000300 / 000905 / 000852 / 399006 / 000016 的当天日线，官方源缺行自动切新浪 / 腾讯 / 东财兜底，
   从本地最后有效日补齐到当天；目标日仍缺行就记失败并写明缺口，零新增只有在已落盘时才算成功；
④ 新披露财报：交易所清单 + 当晚三表，排在扫描与模拟之前，当晚披露才进得了当天的扫描。三表走新浪，
   18:00 起夜间回补在用，这一步要 18:00 前跑或 `--skip`；
⑤ 扫描：当天对全部已登记规则扫一次（`scan_range` 单日，mode=RANGE）并跑实证规则入库；WAITING_DATA 的规则
   由扫描自己跳过并记进 `excluded_json`。用 RANGE 而不是 DAY：模拟账户推进只认 mode=RANGE 的当日扫描（见 SIM-7）；
⑥ 推进模拟账户并核对已发布的月度目标和模型名单；
   组合盘当日行情没落盘（NO_MARKET_DATA）整步记失败，不推进、不写净值；
⑦ 持仓估值：正式账本里 account_type = 'REAL' 的账户的持仓 `value_many`；
⑧ 每日结论：每个 REAL 账户 `daily_view`（模型调用，记 token）；没有 REAL 账户记“未建真实户”，有账户无持仓记“无持仓”；
⑨ 候选评级：LLM-3 的 `candidate_review.review_candidates` 在就按每规则前 10 只跑一次，不在就记“待 LLM-3”；
⑩ 策略快照刷新：轻量刷新第 1–2 期全部 6 个新策略模块（A1/A2/A3/B1/B2/B3）的当日实时快照，单模块容错隔离并原子写回；
⑪ 写 `数据\\runlog\\research_<day>.json`：每步开始 / 结束时刻、成功与否、关键条数、原文错误、步骤指纹。

同一天重跑：runlog 里已成功且步骤指纹（人工修订号 + 实现源码哈希）和现在一致的步骤跳过；失败的、指纹变了的重做，
旧版成功日志不会再顶掉新增的 ALPHA 扫描和 18 盘模拟；`--skip 步骤名…` 按步骤名跳过，`--wait-minutes` 改等采集的上限。
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from contextlib import closing
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import sqlite3
import sys
import time
import traceback
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path

# pythonw 无控制台运行时 sys.stdout/stderr 为 None，会导致 AKShare/tqdm 报 'NoneType' has no attribute 'write'
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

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

from invest.modules.data.disclosures import fetch_disclosures, ingest_new_disclosures
from invest.modules.data.index_bars import IndexBarsGap, ingest_index_bars, load_index_daily
from invest.modules.data.rates import ingest_treasury_yield
from invest.modules.jobs.phase12_live_refresh import run_phase12_live_refresh
from invest.modules.ledger import init_schema, load_seed, load_state
from invest.modules.research.daily_view import daily_view
from invest.modules.screening import alpha_rules
from invest.modules.screening.rules import RULES
from invest.modules.screening.scan import (
    DEFAULT_RULE_IDS, load_candidates, load_run, rule_defs, scan_range,
)
from invest.modules.simulation import portfolio_paper
from invest.modules.simulation.paper import step_all
from invest.modules.valuation import value_many
from invest.platform.calendar import is_trading_day
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, SEED_ROOT, STD_ROOT, SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))
MARKET_CLOSE_GATE_BJ = dtime(15, 5)   # 北京时间 15:05 收盘门禁，防太平洋夏令时提前开跑
RUNLOG_ROOT = DATA_ROOT / "runlog"
INDEX_CODES = ("000300", "000905", "000852", "399006", "000016")
POLL_SECONDS = 60
STATUS_OK = "成功"
STATUS_FAILED = "失败"
STATUS_SKIPPED = "跳过"
STATUS_CARRIED = "跳过（已成功）"   # 上次运行沿用下来的成功记录
STATUS_WAITING = "待 LLM-3"

# 明镜 P1-5 规则生命周期：11 年回测亏 80%–99.7% 的旧短线规则默认停用（历史旧盘保留只读对照，不再每日扫描与烧 token 评级）
DISABLED_CLASSIC_RULES = frozenset({
    "trend_breakout@1", "support_pullback@1", "turtle_breakout@1", "main_wave@1",
    "bottom_first_limit@1", "dragon_pullback@1", "oversold_reversal@1", "value_dip@1",
})

# 步骤依赖的底层实现文件；文件改了即自动失效步骤指纹，不再沿用旧成功记录
STEP_MODULE_FILES = {
    "wait_collect": ("invest/modules/simulation/portfolio_paper.py",),
    "treasury": ("invest/modules/data/rates.py",),
    "index_bars": ("invest/modules/data/index_bars.py",),
    "disclosures": ("invest/modules/data/disclosures.py", "invest/modules/data/financials.py"),
    "scan": ("invest/modules/screening/alpha_rules.py", "invest/modules/screening/scan.py"),
    "monthly_targets": ("invest/modules/allocation/monthly_roll.py", "invest/modules/allocation/fund_portfolios.py"),
    "paper": ("invest/modules/simulation/portfolio_paper.py", "invest/modules/allocation/engine.py",
              "invest/modules/allocation/fund_portfolios.py", "invest/modules/allocation/signal_history.py"),
    "candidate_review": ("invest/modules/research/candidate_review.py", "invest/modules/screening/alpha_rules.py"),
    "phase12_live_refresh": (
        "invest/modules/jobs/phase12_live_refresh.py",
        "invest/modules/data/strategy_sources.py",
        "invest/modules/research/dca_kelly.py",
        "invest/modules/research/erp_allocation.py",
    ),
    "multi_year_refresh": (
        "invest/modules/backtest/multi_year.py",
        "invest/modules/backtest/long_horizon.py",
        "invest/modules/allocation/adaptive_20y.py",
    ),
    "multi_assets": ("invest/modules/data/multi_asset_nav.py", "invest/modules/data/otc_funds.py", "invest/modules/industry/etf.py"),
    "otc_dca": ("invest/modules/portfolio/otc_dca.py",),
    "hk_connect": ("invest/modules/data/hk_connect.py", "invest/modules/simulation/hk_paper.py"),
    "public_feeds": ("invest/modules/data/public_feeds.py",),
    "reference_refresh": ("invest/modules/data/name_history.py", "invest/modules/data/erp.py"),
    "intraday_fingerprint": ("invest/modules/data/intraday_fingerprint.py",),
    "semantic_gate": ("invest/modules/research/semantic_gate.py",),
    "ai_committee": ("invest/modules/research/ai_committee.py",),
    "ai_ledger_settle": ("invest/modules/research/ai_prediction_ledger.py",),
}

# 强依赖上游：前一步失败时直接阻断下游，不在缺行情/缺扫描上盲跑
STEP_DEPS = {
    "scan": ("wait_collect",),
    "monthly_targets": ("wait_collect",),
    "paper": ("wait_collect",),
    "candidate_review": ("scan",),
    "phase12_live_refresh": ("wait_collect",),
    "multi_year_refresh": ("wait_collect", "index_bars"),
    "ai_ledger_settle": ("wait_collect", "index_bars"),
}

# 步骤实现修订号
STEP_REVISIONS = {
    "wait_collect": "4", "treasury": "1", "index_bars": "2", "disclosures": "3",
    "scan": "4",       # 4：规则生命周期（停用亏 80%–99.7% 旧短线）+ 输入数据指纹
    "monthly_targets": "1",  # 1：全 97 套方案月度目标自动滚算（T-2 因果 + Cboe 隐波刷新）
    "paper": "6",      # 6：ETF 双源分红去重 + 缩股合份与相反取整规则 + 浓缩补齐
    "valuation": "3", "daily_view": "2", "candidate_review": "4",
    "phase12_live_refresh": "2", "multi_year_refresh": "2", "multi_assets": "3",
    "otc_dca": "1",
    "hk_connect": "1", "public_feeds": "1", "reference_refresh": "1", "intraday_fingerprint": "1", "semantic_gate": "1", "ai_committee": "1",
    "ai_ledger_settle": "1",
}

# 允许自动退避重试的瞬断型步骤（先自动兜底重试，耗尽再上报掌门工单）
RETRYABLE_STEPS = frozenset({
    "treasury", "index_bars", "disclosures", "multi_assets",
    "hk_connect", "public_feeds", "monthly_targets", "reference_refresh",
})
RETRY_BACKOFF_SECONDS = (5.0, 15.0)

DEFAULT_MAX_MEMORY_GB = 12.0
_JOB_HANDLE = None


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _memory_mb() -> dict[str, float]:
    """读取本进程当前私有提交内存与进程全周期峰值提交内存（MB）。"""
    if sys.platform != "win32":
        return {"private_mb": 0.0, "peak_commit_mb": 0.0, "working_set_mb": 0.0}
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return {"private_mb": 0.0, "peak_commit_mb": 0.0, "working_set_mb": 0.0}
    mb = 1024.0 * 1024.0
    return {
        "private_mb": round(counters.PrivateUsage / mb, 1),
        "peak_commit_mb": round(counters.PeakPagefileUsage / mb, 1),
        "working_set_mb": round(counters.WorkingSetSize / mb, 1),
    }


def apply_memory_limit(max_memory_gb: float) -> dict[str, object]:
    """通过 Windows Job Object 为本进程施加硬性提交内存上限，防失控挤垮整机与 WSL。"""
    global _JOB_HANDLE
    if max_memory_gb <= 0:
        return {"enabled": False, "limit_gb": 0.0, "status": "disabled"}
    if sys.platform != "win32":
        return {"enabled": False, "limit_gb": max_memory_gb, "status": "non_win32"}
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return {"enabled": False, "limit_gb": max_memory_gb, "status": f"CreateJobObjectW_err={ctypes.get_last_error()}"}
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JobObjectExtendedLimitInformation = 9
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(max_memory_gb * 1024 * 1024 * 1024)
    if not kernel32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)):
        err = kernel32.GetLastError()
        kernel32.CloseHandle(job)
        return {"enabled": False, "limit_gb": max_memory_gb, "status": f"SetInformationJobObject_err={err}"}
    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        err = kernel32.GetLastError()
        kernel32.CloseHandle(job)
        return {"enabled": False, "limit_gb": max_memory_gb, "status": f"AssignProcessToJobObject_err={err}"}
    _JOB_HANDLE = job
    return {"enabled": True, "limit_gb": round(float(max_memory_gb), 2), "status": "ok"}


def rule_lifecycle(rule_id: str) -> str:
    """读取规则生命周期状态：ACTIVE / WATCH / DISABLED。"""
    lifecycle_map = getattr(alpha_rules, "RULE_LIFECYCLE", None) or {}
    if rule_id in lifecycle_map:
        return str(lifecycle_map[rule_id])
    if rule_id in alpha_rules.ALPHA_RULES:
        return str(alpha_rules.ALPHA_RULES[rule_id].get("status", "ACTIVE"))
    if rule_id in DISABLED_CLASSIC_RULES:
        return "DISABLED"
    if rule_id in RULES:
        return str(getattr(RULES[rule_id], "status", "ACTIVE"))
    return "ACTIVE"


def active_alpha_rule_ids() -> list[str]:
    return [rid for rid in alpha_rules.ALPHA_RULES if rule_lifecycle(rid) != "DISABLED"]


class StepFailed(Exception):
    """步骤没做成：带着已有的明细进 runlog，原文进 error。"""

    def __init__(self, message, detail):
        super().__init__(message)
        self.detail = detail


def say(text):
    print(f"{datetime.now(BJ):%Y-%m-%d %H:%M:%S} {text}", flush=True)


def collection_record(day):
    path = RUNLOG_ROOT / f"daily_{day.isoformat()}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def failed_jobs(collected):
    """采集里失败的作业名与失败条数，记进研究 runlog。"""
    return [{"job": job["job"], "失败条数": job["failed"]}
            for job in (collected["jobs"] if collected else []) if job["failed"]]


def ensure_market_closed_gate(day: date, wait_minutes: int = 0, now_bj: datetime | None = None) -> None:
    """北京时间（UTC+8）15:05 收盘门禁：防止本机非北京时区（如太平洋夏令时）提前开跑。"""
    if not is_trading_day("SSE", day):
        return
    now = now_bj.astimezone(BJ) if now_bj is not None else datetime.now(BJ)
    if day > now.date():
        raise RuntimeError(f"未到交易日 {day}（当前北京时间 {now:%Y-%m-%d %H:%M:%S}），禁止提前执行日结研究")
    if day == now.date() and now.time() < MARKET_CLOSE_GATE_BJ:
        gate = datetime.combine(day, MARKET_CLOSE_GATE_BJ, tzinfo=BJ)
        remain = (gate - now).total_seconds()
        if remain > wait_minutes * 60:
            raise RuntimeError(
                f"未到北京时间 15:05 收盘门禁（当前北京时间 {now:%Y-%m-%d %H:%M:%S}，需等待 {remain / 60:.1f} 分钟 > 上限 {wait_minutes} 分钟）"
            )
        say(f"未到北京时间 15:05 收盘门禁（当前 {now:%H:%M:%S}），等待 {remain:.0f} 秒至 {gate:%H:%M:%S}")
        time.sleep(remain)


def _snapshot_finished(collected: dict | None) -> bool:
    if not collected:
        return False
    return any(job.get("job") == "snapshot" and job.get("ok", 0) > 0 for job in collected.get("jobs", []))


def step_wait_collect(day, options):
    """等当天日线快照完成且全市场日线真正落盘（≥1000 行），不傻等排在最后的 59 分钟个股新闻。

    若采集已提前结束（status != running），直接核对日线行数；没落盘则报失败。
    """
    ensure_market_closed_gate(day, options.wait_minutes)
    path = RUNLOG_ROOT / f"daily_{day.isoformat()}.json"
    deadline = time.monotonic() + options.wait_minutes * 60
    polls = 0
    is_trade = is_trading_day("SSE", day)
    while True:
        collected = collection_record(day)
        status = collected["status"] if collected else "无记录"
        if collected and (
            status != "running"
            or (is_trade and _snapshot_finished(collected) and portfolio_paper.market_day_rows(day) >= portfolio_paper.MIN_MARKET_ROWS)
        ):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等满 {options.wait_minutes} 分钟仍未完成：{path} 的 status 是 {status}")
        say(f"采集 status={status}，{POLL_SECONDS} 秒后重看（已轮询 {polls} 次）")
        time.sleep(POLL_SECONDS)
        polls += 1
    done_jobs = [job["job"] for job in (collected.get("jobs", []) if collected else [])]
    detail = {"采集记录": path.name, "采集状态": status,
              "已完成采集作业": done_jobs,
              "采集失败作业": failed_jobs(collected), "轮询次数": polls}
    if is_trade:
        rows = portfolio_paper.market_day_rows(day)
        detail["当日日线行数"] = rows
        if rows < portfolio_paper.MIN_MARKET_ROWS:
            raise StepFailed(f"采集已结束（{status}）但 {day} 全市场日线只有 {rows} 行，未达 "
                             f"{portfolio_paper.MIN_MARKET_ROWS} 行：行情没有落盘", detail)
    return STATUS_OK, detail


def step_treasury(day, options):
    result = ingest_treasury_yield(day, day)
    detail = {"条数": result["rows"], "起": str(result["start"]), "止": str(result["end"])}
    if not result["rows"]:
        raise StepFailed(f"中债 {day} 国债收益率缺失", detail)
    return STATUS_OK, detail


def step_index_bars(day, options):
    """官方源缺行自动兜底，从本地最后有效日补到当天；目标日仍缺行 IndexBarsGap 原文进 runlog。"""
    try:
        counts = ingest_index_bars(INDEX_CODES, day, day)
    except IndexBarsGap as gap:
        raise StepFailed(str(gap), {"每只新增条数": gap.counts, "缺口": gap.gaps}) from gap
    return STATUS_OK, {"每只新增条数": counts, "合计": sum(counts.values()),
                       "说明": "新增为 0 的指数本地目标日已落盘，不是漏采"}


def step_scan(day, options):
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过扫描"}
    registered = sorted(rule_id for rule_id in rule_defs()["rule_id"] if rule_id in RULES)
    classic_ids = registered if registered else list(DEFAULT_RULE_IDS)
    active_classic = [rid for rid in classic_ids if rule_lifecycle(rid) == "ACTIVE"]
    disabled_classic = [rid for rid in classic_ids if rule_lifecycle(rid) == "DISABLED"]

    detail: dict = {
        "已停用规则": disabled_classic,
        "启用经典规则": active_classic,
    }
    if active_classic:
        run_ids = scan_range(active_classic, day, day)
        if run_ids:
            run_id = run_ids[0]
            run = load_run(run_id)
            candidates = load_candidates(run_id)
            counts = candidates["rule_id"].value_counts().to_dict() if len(candidates) else {}
            waiting = sorted(key.split(":", 1)[1] for key in run["excluded"]
                             if key.startswith("WAITING_DATA:"))
            detail.update({
                "run_id": run_id, "运行模式": run["mode"], "运行状态": run["status"],
                "池子": run["pool_count"], "评估": run["evaluated_count"],
                "命中": run["hit_count"], "出错": run["error_count"],
                "每规则命中": {rule_id: int(counts.get(rule_id, 0)) for rule_id in active_classic},
                "WAITING_DATA 跳过": waiting,
            })
    alpha_res = alpha_rules.scan_alpha_to_db(day)
    detail["实证规则扫描"] = alpha_res
    return STATUS_OK, detail


def step_paper(day, options):
    """推进模拟账户并保留每个待更新方案和输入信号的状态。"""
    results = step_all(day)
    rows = [{"account": row.account_id, "交易日": row.trading_date.isoformat(),
             "新委托数": row.orders_created, "成交数": row.entries + row.exits,
             "买入成交": row.entries, "卖出成交": row.exits,
             "跳过数": len(row.skipped),
             "跳过明细": [f"{security_id}:{reason}" for security_id, reason in row.skipped],
             "净值": None if row.nav is None else str(row.nav), "说明": row.note}
            for row in results]
    port_results = portfolio_paper.step_all_portfolios(day)
    waiting = [row["account_id"] for row in port_results if row.get("waiting_signal") or row["status"] == "WAITING_SIGNAL"]
    detail = {"账户数": len(results), "每账户": rows,
              "待更新组合": waiting, "模型信号": portfolio_paper.model_status(day, latest=day == portfolio_paper.latest_bar_date()),
              "组合模拟盘数": len(port_results), "组合模拟盘": port_results,
              "组合盘状态计数": {status: sum(1 for r in port_results if r["status"] == status)
                          for status in sorted({r["status"] for r in port_results})}}
    no_data = [r for r in port_results if r["status"] == "NO_MARKET_DATA"]
    if no_data:
        raise StepFailed(f"{len(no_data)} 个组合模拟盘因 {no_data[0]['trading_date']} 全市场日线未落盘没有推进"
                         "（未撮合、未写净值）", detail)
    return STATUS_OK, detail


def step_disclosures(day, options):
    listed = fetch_disclosures(day)
    ingested = ingest_new_disclosures(day)
    detail = {"清单条数": listed["rows"], "来源条数": listed["sources"],
              "对不上身份": len(listed["unmatched"]),
              "抓三表证券数": ingested["securities"], "新增行": ingested["rows_added"],
              "证据分类": ingested["rows_added_by_evidence"], "抓取失败": ingested["failed"]}
    if ingested["failed"]:
        raise StepFailed(f"{len(ingested['failed'])} 只证券的财报抓取失败", detail)
    return STATUS_OK, detail


def real_accounts():
    """读取未删除的真实账户。旧资料没有回收站表时，仍可使用。"""
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        init_schema(conn)
        has_profile = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_profile'").fetchone()
        profile = "LEFT JOIN account_profile p USING (account_id)" if has_profile else ""
        active = "AND p.deleted_at IS NULL" if has_profile else ""
        rows = conn.execute(f"SELECT a.account_id FROM ledger_account a {profile} "
                            f"WHERE a.account_type='REAL' {active} ORDER BY a.account_id").fetchall()
    return [row[0] for row in rows]


def held_ids(account_id):
    conn = sqlite3.connect(BUSINESS_DB)
    state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
    conn.close()
    return sorted({lot.security_id for lot in state.lots if lot.qty_remaining})


def step_multi_assets(day, options):
    """刷新持仓/目录/定投场外基金净值、积存金 Au99.99 克价，以及全量监控 ETF 的官方单位净值与收盘 IOPV。"""
    from invest.modules.allocation import engine as alloc_engine
    from invest.modules.data import multi_asset_nav, otc_funds, refresh_held_multi_assets
    from invest.modules.data.etf_premium import CROSS_BORDER_ETFS, MONITOR_ETF_CODES
    from invest.modules.industry import etf
    from invest.modules.portfolio import otc_dca

    result = refresh_held_multi_assets()
    # 同步刷新全量 OTC_UNIVERSE 目录净值（晚间官方净值公布后再补刷一遍）
    otc_univ_res = {}
    try:
        otc_univ_res = otc_funds.refresh_otc_funds() or {}
    except Exception as exc:
        otc_univ_res = {"error": str(exc)}

    # 同时拉取已启用定投计划里尚无底仓的场外基金净值（写入 user_nav/<code>.parquet）
    dca_otc_codes = sorted({
        p["code"] for p in otc_dca.list_plans(as_of=day)
        if p.get("enabled") and p.get("instrument_type") == "OTC_FUND"
    })
    dca_otc_refreshed = 0
    dca_otc_errors = []
    for code in dca_otc_codes:
        try:
            multi_asset_nav.ensure_otc_fund(code)
            dca_otc_refreshed += 1
        except Exception as exc:
            dca_otc_errors.append({"code": code, "error": f"{type(exc).__name__}: {exc}"})

    etf_codes = sorted(set(MONITOR_ETF_CODES) | set(CROSS_BORDER_ETFS) | set(etf.ETF_UNIVERSE) | {c for c, *_ in alloc_engine.GLOBAL_ETFS})
    nav_rows = etf.fetch_nav(etf_codes, pages=1)
    nav_saved = sum(int(r.get("saved", 0)) for r in nav_rows if isinstance(r, dict))
    iopv_res = etf.fetch_iopv(etf_codes)
    detail = {
        "持仓场外更新": len(result["updated"]),
        "缺口": result["errors"],
        "目录场外刷新": {"count": otc_univ_res.get("count"), "as_of": otc_univ_res.get("as_of"), "error": otc_univ_res.get("error")},
        "定投场外净值补充": dca_otc_refreshed,
        "定投场外缺口": dca_otc_errors,
        "ETF_官方净值刷新": {"标的数": len(etf_codes), "写入条数": nav_saved},
        "ETF_IOPV刷新": {"条数": iopv_res["saved"], "日期": iopv_res["latest_date"], "错误": iopv_res["errors"]},
    }
    if result["errors"] or dca_otc_errors:
        raise StepFailed(f"{len(result['errors']) + len(dca_otc_errors)} 只场外资产没取到价格", detail)
    return STATUS_OK, detail


def step_otc_dca(day, options):
    """盘后场外净值落盘后，自动核对并结算全部启用中的场外基金/积存金定时定投计划（幂等、严守官方真实净值）。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过场外定投结算"}
    from invest.modules.portfolio import otc_dca

    res = otc_dca.run_due_dca_plans(as_of=day, dry_run=False)
    if res["failed"] > 0:
        raise StepFailed(f"{res['failed']} 笔到期定投自动记账失败", res)
    return STATUS_OK, {
        "检查计划": res["plans_checked"],
        "本次入账": res["applied"],
        "待官方净值": res["waiting_nav"],
        "已记跳过": res["skipped"],
    }


def step_valuation(day, options):
    """每日刷新全部真实持仓、现役默认组合前12股、自选股以及同行对照库（valuation_run）的估值、PE/PB/股息率。"""
    from invest.modules.allocation import engine as alloc_engine, fund_portfolios
    from invest.modules.data import get_security, resolve

    accounts = real_accounts()
    detail = {"账户": len(accounts), "估值只数": 0, "每账户": [], "扩展刷新数": 0}
    valued_ids: set[str] = set()
    for account in accounts:
        ids = [sid for sid in held_ids(account)
               if get_security(sid, day)["instrument_type"] not in ("OTC_FUND", "GOLD_ACCUM")]
        if not ids:
            detail["每账户"].append({"account": account, "只数": 0, "说明": "无场内持仓"})
            continue
        runs = value_many(ids, day)
        valued_ids.update(ids)
        detail["估值只数"] += len(ids)
        detail["每账户"].append({"account": account, "只数": len(ids), "估值运行": len(runs)})

    # 额外覆盖（按最旧估值优先，每日最多补刷 10 只以控时）：现役默认组合 Top-12 + 自选股 + valuation_run 同行对照库
    extra_priority: dict[str, str] = {}
    try:
        plan = fund_portfolios.target(alloc_engine.DEFAULT_SCHEME, day.isoformat(), 1000000)
        for code in (plan.get("stocks") or {}):
            hit = resolve(code, day)
            if hit:
                extra_priority[hit["security_id"]] = "0000-00-00"
    except Exception:
        pass
    if BUSINESS_DB.is_file():
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "valuation_run" in tables:
                for sid, max_asof in conn.execute("SELECT security_id, MAX(as_of) FROM valuation_run GROUP BY security_id"):
                    asof_d = str(max_asof)[:10] if max_asof else "0000-00-00"
                    if sid and asof_d < day.isoformat():
                        extra_priority[str(sid)] = min(extra_priority.get(str(sid), "9999-99-99"), asof_d)
            for wt in ("user_watchlist", "invest_watchlist"):
                if wt in tables:
                    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({wt})")}
                    c_col = "security_id" if "security_id" in cols else ("code" if "code" in cols else None)
                    if c_col:
                        for (val,) in conn.execute(f"SELECT DISTINCT {c_col} FROM {wt}"):
                            if val:
                                if str(val).startswith("SEC"):
                                    extra_priority[str(val)] = "0000-00-00"
                                else:
                                    hit = resolve(str(val), day)
                                    if hit:
                                        extra_priority[hit["security_id"]] = "0000-00-00"

    ordered_extra = [sid for sid, _dt in sorted(extra_priority.items(), key=lambda kv: (kv[1], kv[0])) if sid not in valued_ids]
    todo_extra = []
    for sid in ordered_extra:
        if len(todo_extra) >= 10:
            break
        try:
            if get_security(sid, day)["instrument_type"] not in ("OTC_FUND", "GOLD_ACCUM"):
                todo_extra.append(sid)
        except Exception:
            continue
    if todo_extra:
        runs_extra = value_many(todo_extra, day)
        detail["扩展刷新数"] = len(runs_extra)
        detail["估值只数"] += len(todo_extra)

    if not accounts and not todo_extra:
        return STATUS_SKIPPED, {"账户": 0, "说明": "未建真实户且无待更新估值标的"}
    return STATUS_OK, detail


def step_public_feeds(day, options):
    """盘后多渠道采集公开宏观（两融/PMI/CPI/PPI/中美利差/全球VIX与外汇）、上交所 ETF 份额、龙虎榜机构、东财人气、机构调研、券商一致预期与衍生品期货周更信号。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过公开多渠道采集"}
    from invest.modules.allocation import cta_futures_roll
    from invest.modules.data import public_feeds

    res = public_feeds.refresh_all_public_feeds(day, include_consensus=True)
    # 每个交易日同步刷新国债期货/30品种商品期货日线与4套衍生品前向模拟账本逐日盯市（周四/五或触及换月红线重建CTA信号），失败上报 auto_heal
    try:
        from invest.modules.jobs import auto_heal
        d_res = cta_futures_roll.refresh_derivatives_and_cta_signals(day)
        res["derivatives_cta"] = d_res
        d_fails: list[str] = []
        for sub_k in ("cffex_treasury", "commodity_30", "cta_signals", "derivatives_paper"):
            sub_v = d_res.get(sub_k) if isinstance(d_res, dict) else None
            if isinstance(sub_v, dict) and (sub_v.get("error") or sub_v.get("ok") is False):
                d_fails.append(f"{sub_k}: {sub_v.get('error') or sub_v.get('reason') or 'failed'}")
        if d_fails:
            auto_heal.record_failure("derivatives_daily", day, d_fails, None)
        else:
            auto_heal.resolve_source("derivatives_daily", day)
    except Exception as exc:
        res["derivatives_cta"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            from invest.modules.jobs import auto_heal
            auto_heal.record_failure("derivatives_daily", day, [f"exception: {type(exc).__name__}: {exc}"], None)
        except Exception:
            pass
    # Q4（1/15–2/15）与 Q1（4/15–5/15）季报披露窗自动增量刷新 PIT 公募前十重仓股（其余时段秒级跳过）
    try:
        from invest.modules.data import public_fund_holdings
        res["public_fund_holdings"] = public_fund_holdings.refresh_public_fund_holdings_pit(day)
    except Exception as exc:
        res["public_fund_holdings"] = {"error": f"{type(exc).__name__}: {exc}"}
    # 同步核查后台数据湖长跑线（venvoo v2 Colab / BaoStock 5m / 115 备份）进度并将停滞/异常上报 auto_heal
    try:
        from invest.modules.jobs.data_lake_monitor import inspect_data_lake_workers
        res["data_lake_workers"] = inspect_data_lake_workers(update_auto_heal=True)
    except Exception as exc:
        res["data_lake_workers"] = {"error": f"{type(exc).__name__}: {exc}"}
    if res["ok_channels"] == 0:
        raise StepFailed(f"全部公开多渠道采集失败：{res['errors']}", res)
    return STATUS_OK, res


def step_reference_refresh(day, options):
    """周期性自动刷新 ST/退市曾用名库（每 7 天）与 Damodaran ERP 风险溢价库（每 30 天或跨年缺项）。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过基准参考库刷新"}
    from invest.modules.data import erp, name_history

    detail: dict = {}
    errors: list[str] = []

    # 1. ST/退市与更名历史（每周刷新一次）
    nh_path = STD_ROOT / "name_history" / "name_history.parquet"
    nh_age_days = (time.time() - nh_path.stat().st_mtime) / 86400.0 if nh_path.is_file() else 999.0
    if nh_age_days >= 7.0:
        try:
            detail["name_history"] = name_history.refresh_name_history()
        except Exception as exc:
            detail["name_history"] = {"error": str(exc)}
            errors.append(f"name_history: {exc}")
    else:
        detail["name_history"] = {"status": "fresh", "age_days": round(nh_age_days, 1)}

    # 2. Damodaran 权益风险溢价 ERP（当年缺失或超过 30 天自动检查一次）
    erp_dir = STD_ROOT / "equity_risk_premium"
    erp_year_file = erp_dir / f"year={day.year}" / "part-000.parquet"
    erp_files = sorted(erp_dir.rglob("*.parquet")) if erp_dir.is_dir() else []
    erp_age = (time.time() - max(p.stat().st_mtime for p in erp_files)) / 86400.0 if erp_files else 999.0
    if (not erp_year_file.is_file()) or erp_age >= 30.0:
        try:
            detail["erp"] = erp.ingest_equity_risk_premium()
        except Exception as exc:
            detail["erp"] = {"error": str(exc)}
            errors.append(f"erp: {exc}")
    else:
        detail["erp"] = {"status": "fresh", "age_days": round(erp_age, 1)}

    if errors:
        raise StepFailed("; ".join(errors), detail)
    return STATUS_OK, detail


def step_daily_view(day, options):
    accounts = real_accounts()
    if not accounts:
        return STATUS_SKIPPED, {"账户": 0, "说明": "未建真实户（ledger_account 没有 account_type=REAL）"}
    detail = {"账户": len(accounts), "结论条数": 0, "输入token": 0, "输出token": 0, "每账户": []}
    for account in accounts:
        if not held_ids(account):
            detail["每账户"].append({"account": account, "结论条数": 0, "证券": [], "说明": "无持仓"})
            continue
        rows = daily_view(account, day)
        detail["结论条数"] += len(rows)
        detail["输入token"] += sum(row["input_tokens"] or 0 for row in rows)
        detail["输出token"] += sum(row["output_tokens"] or 0 for row in rows)
        detail["每账户"].append({"account": account, "结论条数": len(rows),
                                 "证券": [row["security_id"] for row in rows]})
    return STATUS_OK, detail


def step_candidate_review(day, options):
    """LLM-3 交回前只记“待 LLM-3”；只评 ACTIVE 规则，消费 summarize_reviews 严防 FAILED 误记成功。"""
    if importlib.util.find_spec("invest.modules.research.candidate_review") is None:
        return STATUS_WAITING, {"说明": "待 LLM-3：candidate_review 模块尚未交回"}
    from invest.modules.research import candidate_review as cr

    active_rules = active_alpha_rule_ids()
    pre = cr.summarize_reviews(day, rules=active_rules, top_n=10)
    retry_rules = [
        rid for rid, info in pre.get("by_rule", {}).items()
        if info.get("failed", 0) > 0 or info.get("unrated", 0) > 0
    ]

    rows = []
    if retry_rules or pre.get("total_candidates", 0) == 0:
        kwargs = {"rules": retry_rules or active_rules, "top_n": 10}
        sig = inspect.signature(cr.review_candidates)
        if "skip_succeeded" in sig.parameters:
            kwargs["skip_succeeded"] = True
        rows = cr.review_candidates(day, **kwargs) or []

    post = cr.summarize_reviews(day, rules=active_rules, top_n=10)
    row_failed = [r for r in rows if cr.review_status(r) == "failed"]
    row_succeeded = [r for r in rows if cr.review_status(r) == "succeeded"]
    failed_count = max(int(post.get("failed", 0)), len(row_failed))
    succeeded_count = max(int(post.get("succeeded", 0)), len(row_succeeded))
    unrated_count = int(post.get("unrated", 0))

    counts = {}
    for row in rows:
        counts[row["rule_id"]] = counts.get(row["rule_id"], 0) + 1
    detail = {
        "候选总数": post.get("total_candidates", len(rows)),
        "成功数": succeeded_count,
        "失败数": failed_count,
        "未评数": unrated_count,
        "空命中规则": post.get("empty_rules", []),
        "本次重跑规则": retry_rules or active_rules,
        "本次条数": len(rows),
        "每规则条数": dict(sorted(counts.items())),
        "失败明细": post.get("failures", []) or [
            {"candidate_id": r.get("candidate_id"), "rule_id": r.get("rule_id"),
             "error": (r.get("output") or {}).get("error")}
            for r in row_failed
        ],
        "输入token": sum((row.get("input_tokens") or 0) for row in rows),
        "输出token": sum((row.get("output_tokens") or 0) for row in rows),
    }
    if failed_count > 0 or unrated_count > 0:
        raise StepFailed(
            f"候选评级未全部完成：失败 {failed_count} 条、未评 {unrated_count} 条（成功 {succeeded_count} 条），绝不误报完全成功",
            detail,
        )
    return STATUS_OK, detail


def step_phase12_live_refresh(day, options):
    """盘后轻量刷新第 1–2 期全部 6 个新策略模块（A1/A2/A3/B1/B2/B3）当日快照，单模块容错隔离。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过第 1–2 期盘后快照刷新"}
    summary = run_phase12_live_refresh(day)
    if summary["failed_count"] > 0:
        failed_desc = "; ".join(
            f"{m}={summary['modules'][m]['error']}" for m in summary["failed_modules"]
        )
        raise StepFailed(
            f"第 1–2 期快照刷新部分失败（成功 {summary['ok_count']}/{summary['total_modules']}）：{failed_desc}",
            summary,
        )
    return STATUS_OK, summary


def step_monthly_targets(day, options):
    """每月初首交易日自动按 T−2 跑 RTX 3090 AI 选股推理（半年重训/季度探针/月度上下文）并滚算全 97 套方案月度目标与 3 份实盘快照，月内已齐则直接跳过。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过月度目标滚算"}
    from invest.modules.allocation import monthly_roll

    res = monthly_roll.ensure_monthly_targets(day, refresh_cboe=True, run_ai_pool=True)
    return STATUS_OK, res


def step_multi_year_refresh(day, options):
    """盘后滚动刷新 11 年（multi_year_curves.json）与 20.8 年（long_horizon_20y_curves.json）多资产回测曲线。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过多年度回测曲线刷新"}
    from invest.modules.backtest import long_horizon as lh, multi_year as my

    target_str = day.isoformat()
    need_11y = True
    cur_last = ""
    if my.CURVES_JSON_PATH.exists():
        try:
            cur = json.loads(my.CURVES_JSON_PATH.read_text(encoding="utf-8"))
            cur_last = (cur.get("dates") or [""])[-1]
            if cur_last >= target_str:
                need_11y = False
        except Exception:
            pass

    detail: dict = {}
    if need_11y:
        out = my.recompute_clean_11y(save=True)
        m = out.get("meta") or {}
        detail.update({
            "窗口": f"{m.get('start_date')}..{m.get('end_date')}",
            "交易日": m.get("trading_days"),
            "策略数": len(out.get("strategies") or []),
        })
    else:
        detail["截至"] = cur_last

    # 同步刷新 20.8 年长周期曲线包（隔离单测目录：仅当与 CURVES_JSON_PATH 同目录且底层原件存在时触发）
    if lh.LONG_CURVES_PATH.parent == my.CURVES_JSON_PATH.parent and lh.LONG_ASSETS_PATH.is_file():
        lh_last = ""
        if lh.LONG_CURVES_PATH.exists():
            try:
                lh_cur = json.loads(lh.LONG_CURVES_PATH.read_text(encoding="utf-8"))
                lh_last = (lh_cur.get("dates") or [""])[-1]
            except Exception:
                pass
        if need_11y or lh_last < target_str:
            lh_out = lh.build_long_horizon_20y(save=True)
            lm = lh_out.get("meta") or {}
            detail["20年长周期"] = f"{lm.get('start_date')}..{lm.get('end_date')} ({lm.get('trading_days')}日)"
        else:
            detail["20年长周期"] = f"已覆盖至 {lh_last}"
    return STATUS_OK, detail


def step_hk_connect(day: date, _options):
    """盘后增量刷新港股通行情、汇率、入通清单、逐日回购与南向持股，并推进原生港股通与 A+H 混合模拟盘。"""
    from invest.modules.data.hk_connect import refresh_hk_connect_daily
    from invest.modules.simulation.hk_paper import ensure_all_hk_paper_accounts, step_hk_portfolios

    refreshed = refresh_hk_connect_daily(day)
    accts = ensure_all_hk_paper_accounts(start_day=day)
    stepped = step_hk_portfolios(day)
    errs = refreshed.get("errors") or {}
    detail = {"刷新": refreshed, "建户": accts, "推进": stepped}
    if errs:
        msg = "；".join(f"{k}: {v}" for k, v in errs.items())
        raise StepFailed(f"港股通部分子源刷新失败：{msg}", detail)
    return STATUS_OK, detail


def step_intraday_fingerprint(day: date, _options):
    """每日收盘后滚存活跃 1600 只 A 股的 5 分钟 K 线 8 维主力微结构指纹（供 v5 价格行为多模态）。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过 5 分钟微结构指纹滚存"}
    from invest.modules.data.intraday_fingerprint import refresh_intraday_fingerprints

    res = refresh_intraday_fingerprints(target_day=day, max_stocks=1600, workers=12)
    status = STATUS_OK if res.get("ok") else STATUS_WAITING
    return status, {
        "覆盖股数": res.get("stocks_fetched", 0),
        "写入交易日": res.get("days_written", {}),
        "耗时秒": res.get("elapsed_s"),
    }


def step_semantic_gate(day: date, _options):
    """每日收盘后用云端 Helium/Hydrogen 对 AI 双核与自研 JEPA-PA Top-30 最新公告跑五层脱敏排雷与 6 维前向语义滚存。"""
    from invest.modules.research import semantic_gate as sg

    res = sg.run_live_gate_for_dual_v2(days_back=30, save=True)
    status = STATUS_OK if res.get("status") in ("OK", "NO_ANNOUNCEMENTS") else STATUS_WAITING
    return status, {
        "状态": res.get("status"),
        "模型": res.get("model"),
        "已审标的": res.get("scored_count", 0),
        "原文锚定率": res.get("grounding_rate"),
        "硬排雷否决": res.get("veto_count", 0),
        "耗时秒": res.get("elapsed_seconds"),
    }


def step_ai_ledger_settle(day: date, _options):
    """盘后零大模型自动结算已到期的 AI 观点台账（核对真实标的收益与沪深 300 超额 Alpha）。"""
    from invest.modules.research.ai_prediction_ledger import settle_matured_predictions, summarize_ai_ledger

    res = settle_matured_predictions(as_of_date=day)
    summary = summarize_ai_ledger(limit=5)
    return STATUS_OK, {
        "本次结算": res.get("settled", 0),
        "缺价跳过": res.get("skipped_no_price", 0),
        "累计观点": summary.get("total_predictions", 0),
        "累计已结算": summary.get("settled_count", 0),
    }


def step_ai_committee(day: date, _options):
    """盘后全部 6 模块快照刷新完成后，召开当日 AI 投委会动态研判并落盘（同交易日命中缓存自动跳过）。"""
    if not is_trading_day("SSE", day):
        return STATUS_SKIPPED, {"说明": "非交易日，跳过 AI 投委会研判"}
    from invest.modules.research import ai_committee

    try:
        doc = ai_committee.run_committee_decision(force=False)
    except Exception as exc:
        return STATUS_WAITING, {"说明": f"AI 投委会暂未完成（网关/模型不可用，不阻塞核心日更）：{exc}"}
    return STATUS_OK, {
        "截至": doc.get("as_of"),
        "模型": doc.get("model"),
        "状态": "ok" if doc.get("ok") else "degraded",
    }


CLOUD_LLM_STEPS = frozenset({"daily_view", "candidate_review", "semantic_gate", "ai_committee"})

STEPS = (
    ("wait_collect", "等采集完成", step_wait_collect),
    ("treasury", "国债增量", step_treasury),
    ("index_bars", "指数增量", step_index_bars),
    ("disclosures", "新披露财报", step_disclosures),
    ("scan", "扫描", step_scan),
    ("monthly_targets", "全方案月度目标滚算", step_monthly_targets),
    ("paper", "推进模拟账户", step_paper),
    ("ai_ledger_settle", "AI观点到期自动验真结算", step_ai_ledger_settle),
    ("multi_assets", "场外基金净值与积存金克价", step_multi_assets),
    ("otc_dca", "场外定时定投自动调仓", step_otc_dca),
    ("hk_connect", "港股通行情与原生模拟盘", step_hk_connect),
    ("public_feeds", "多渠道公开宏观与微观数据", step_public_feeds),
    ("intraday_fingerprint", "5分钟主力微结构指纹滚存(v5)", step_intraday_fingerprint),
    ("reference_refresh", "ST名录与ERP基准刷新", step_reference_refresh),
    ("valuation", "持仓与同行估值刷新", step_valuation),
    # 核心零云端大模型计算全部前置完成，确保断网/云端大模型停服时仍可独立收官
    ("multi_year_refresh", "多年度回测曲线刷新", step_multi_year_refresh),
    ("phase12_live_refresh", "策略快照刷新", step_phase12_live_refresh),
    # 可选云端文本研究步骤置后，可用 --core-only 或 BALLAST_DISABLE_CLOUD_LLM=1 整组关闭
    ("daily_view", "每日结论", step_daily_view),
    ("candidate_review", "候选评级", step_candidate_review),
    ("semantic_gate", "Helium脱敏公告排雷与前向语义滚存(v6)", step_semantic_gate),
    ("ai_committee", "AI投委会动态研判", step_ai_committee),
)


def _input_stamp(key: str, day: date | None) -> str:
    """关键输入水位印记：行情、指数或上游扫描变化时，下游步骤自动重做。"""
    if day is None:
        return ""
    parts = [day.isoformat()]
    if key in ("wait_collect", "scan", "paper", "phase12_live_refresh"):
        parts.append(f"bars={portfolio_paper.market_day_rows(day)}")
    if key == "phase12_live_refresh":
        from invest.modules.backtest.multi_year import CURVES_JSON_PATH

        for dataset in ("treasury_yield", "index_daily"):
            source = STD_ROOT / dataset / f"year={day.year}" / "part-000.parquet"
            parts.append(f"{dataset}={source.stat().st_mtime_ns if source.is_file() else 'missing'}")
        parts.append(f"curves={CURVES_JSON_PATH.stat().st_mtime_ns if CURVES_JSON_PATH.is_file() else 'missing'}")
    if key == "paper":
        for path in portfolio_paper.signal_files():
            parts.append(f"{path.name}={path.stat().st_mtime_ns if path.is_file() else 'missing'}")
    if key in ("index_bars", "scan", "phase12_live_refresh"):
        try:
            idx = load_index_daily("000300", day - timedelta(days=10), day)
            parts.append(f"idx300={idx.trading_date.max() if not idx.empty else 'none'}")
        except Exception:
            parts.append("idx300=err")
    if key in ("paper", "candidate_review") and BUSINESS_DB.exists():
        with closing(sqlite3.connect(f"file:{BUSINESS_DB}?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT run_id, started_at, hit_count FROM scan_run WHERE trading_date=? ORDER BY started_at DESC LIMIT 1",
                (day.isoformat(),),
            ).fetchone()
            parts.append(f"scan={row}" if row else "scan=none")
    return "|".join(parts)


def step_fingerprint(key, function, day: date | None = None):
    """步骤指纹：人工修订号 + 步骤函数源码 + 依赖核心模块哈希 + 当日输入数据水位。"""
    h = hashlib.sha1()
    h.update(inspect.getsource(function).encode("utf-8"))
    for rel in STEP_MODULE_FILES.get(key, ()):
        fpath = SYSTEM_ROOT / rel
        if fpath.exists():
            h.update(fpath.read_bytes())
    h.update(_input_stamp(key, day).encode("utf-8"))
    return f"{STEP_REVISIONS[key]}:{h.hexdigest()[:12]}"


def load_record(day):
    path = RUNLOG_ROOT / f"research_{day.isoformat()}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description="每日研究作业（采集完成后跑当天研究）")
    parser.add_argument("--day", type=date.fromisoformat,
                        default=datetime.now(BJ).date(), help="交易日 YYYY-MM-DD")
    parser.add_argument("--skip", nargs="*", default=[], help="跳过的步骤名，可多个")
    parser.add_argument("--wait-minutes", type=int, default=180, help="等采集完成的上限分钟数")
    parser.add_argument("--max-memory-gb", type=float, default=DEFAULT_MAX_MEMORY_GB,
                        help="Windows Job Object 硬性提交内存上限（GB），0 表示禁用")
    parser.add_argument("--force-non-trading", action="store_true",
                        help="非交易日仍强制执行各步骤（默认非交易日立即跳过退出）")
    parser.add_argument("--core-only", action="store_true",
                        help="仅运行零云端大模型核心步骤（跳过 daily_view/candidate_review/semantic_gate/ai_committee）")
    options = parser.parse_args()
    if options.core_only or os.environ.get("BALLAST_DISABLE_CLOUD_LLM", "").strip() in ("1", "true", "TRUE", "yes"):
        options.skip = list(dict.fromkeys([*options.skip, *sorted(CLOUD_LLM_STEPS)]))
    day = options.day
    mem_limit = apply_memory_limit(options.max_memory_gb)
    began = datetime.now(BJ)
    from invest.platform.calendar import CalendarCoverageError, refresh_cn_calendar
    try:
        day_is_trading = is_trading_day("SSE", day)
    except CalendarCoverageError:
        refresh_cn_calendar()
        day_is_trading = is_trading_day("SSE", day)
    if not day_is_trading and not options.force_non_trading:
        RUNLOG_ROOT.mkdir(parents=True, exist_ok=True)
        path = RUNLOG_ROOT / f"research_{day.isoformat()}.json"
        record = {
            "day": day.isoformat(),
            "status": "non_trading_day",
            "started_at": began.isoformat(),
            "finished_at": datetime.now(BJ).isoformat(),
            "seconds": round((datetime.now(BJ) - began).total_seconds(), 3),
            "max_threads": DEFAULT_MAX_THREADS,
            "memory_limit": mem_limit,
            "memory": _memory_mb(),
            "steps": [],
            "说明": "非交易日，直接跳过全部盘后研究步骤",
            "runlog": str(path),
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        say(f"非交易日 {day}，跳过全部盘后研究步骤并立即退出（runlog：{path}）")
        return 0

    ensure_market_closed_gate(day, options.wait_minutes)
    previous = load_record(day)
    previous_steps = {step["step"]: step for step in previous.get("steps", [])}
    stale = []
    record = {"day": day.isoformat(), "started_at": began.isoformat(),
              "wait_minutes": options.wait_minutes, "skip": options.skip,
              "max_threads": DEFAULT_MAX_THREADS,
              "memory_limit": mem_limit,
              "上次记录": bool(previous), "指纹变化重做": stale, "steps": []}
    step_statuses: dict[str, str] = {}
    say(f"开始：交易日 {day}；内存上限 {mem_limit}；--skip {options.skip or '无'}")
    for key, label, function in STEPS:
        started = datetime.now(BJ)
        fingerprint = step_fingerprint(key, function, day)
        say(f"{label}（{key}）开始")
        if key in options.skip:
            step_statuses[key] = "跳过（--skip）"
            record["steps"].append({"step": key, "名称": label, "status": "跳过（--skip）",
                                    "fingerprint": fingerprint,
                                    "started_at": started.isoformat(),
                                    "finished_at": datetime.now(BJ).isoformat(),
                                    "seconds": 0.0, "detail": {}, "error": None})
            say(f"{label}：--skip，跳过")
            continue
        failed_upstreams = [dep for dep in STEP_DEPS.get(key, ()) if step_statuses.get(dep) == STATUS_FAILED]
        if failed_upstreams:
            err_msg = f"因强依赖上游步骤 {', '.join(failed_upstreams)} 失败而阻断，不继续执行"
            step_statuses[key] = STATUS_FAILED
            record["steps"].append({"step": key, "名称": label, "status": STATUS_FAILED,
                                    "fingerprint": fingerprint,
                                    "started_at": started.isoformat(),
                                    "finished_at": datetime.now(BJ).isoformat(),
                                    "seconds": 0.0, "detail": {"阻断上游": failed_upstreams},
                                    "error": err_msg, "traceback": None})
            say(f"{label}：{STATUS_FAILED}；{err_msg}")
            continue
        previous_step = previous_steps.get(key, {})
        if previous_step.get("status") in (STATUS_OK, STATUS_CARRIED):
            waiting = key == "paper" and (previous_step.get("detail") or {}).get("待更新组合")
            if previous_step.get("fingerprint") == fingerprint and not waiting:
                step_statuses[key] = previous_step["status"]
                record["steps"].append({**previous_step, "本次": "沿用上次成功记录"})
                say(f"{label}：runlog 已成功且实现与输入未变，跳过")
                continue
            stale.append(key)
        clock = time.perf_counter()
        retries_used = 0
        max_attempts = (1 + len(RETRY_BACKOFF_SECONDS)) if key in RETRYABLE_STEPS else 1
        while True:
            try:
                status, detail = function(day, options)
                error = error_trace = None
                break
            except Exception as exc:            # 一步失败先对瞬断步骤做自动退避重试，耗尽后照原文记下并继续下一步
                if retries_used < max_attempts - 1:
                    wait_s = RETRY_BACKOFF_SECONDS[retries_used]
                    retries_used += 1
                    say(f"{label} 第 {retries_used} 次异常（{type(exc).__name__}: {exc}），{wait_s:.0f} 秒后自动重试兜底…")
                    time.sleep(wait_s)
                    continue
                status, detail = STATUS_FAILED, getattr(exc, "detail", {})
                error, error_trace = f"{type(exc).__name__}: {exc}", traceback.format_exc()
                break
        gc.collect()
        _pa.default_memory_pool().release_unused()
        if status in (STATUS_OK, STATUS_CARRIED) and key in ("wait_collect", "index_bars"):
            fingerprint = step_fingerprint(key, function, day)
        mem_now = _memory_mb()
        step_statuses[key] = status
        record["steps"].append({"step": key, "名称": label, "status": status,
                                "fingerprint": fingerprint,
                                "retries": retries_used,
                                "started_at": started.isoformat(),
                                "finished_at": datetime.now(BJ).isoformat(),
                                "seconds": round(time.perf_counter() - clock, 3),
                                "end_private_mb": mem_now["private_mb"],
                                "process_peak_commit_mb": mem_now["peak_commit_mb"],
                                "detail": detail, "error": error, "traceback": error_trace})
        say(f"{label}：{status}，{time.perf_counter() - clock:.0f} 秒，内存 {mem_now['private_mb']:.0f}MB（峰值 {mem_now['peak_commit_mb']:.0f}MB）"
            + (f"；错误原文 {error}" if error else "")
            + (f"；{json.dumps(detail, ensure_ascii=False, default=str)}" if detail else ""))
    final_mem = _memory_mb()
    collected = collection_record(day)
    record.update({
        "finished_at": datetime.now(BJ).isoformat(),
        "seconds": round((datetime.now(BJ) - began).total_seconds(), 3),
        "memory": final_mem,
        "采集状态": (collected or {}).get("status"),
        "采集失败作业": failed_jobs(collected),
        "输入token": sum(step["detail"].get("输入token") or 0 for step in record["steps"]),
        "输出token": sum(step["detail"].get("输出token") or 0 for step in record["steps"]),
    })
    path = RUNLOG_ROOT / f"research_{day.isoformat()}.json"
    record["runlog"] = str(path)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp_path.replace(path)

    # 兜底上报闭环：有任何步骤失败则自动写掌门待修工单；全绿则自动闭环历史工单
    from invest.modules.jobs import auto_heal

    failed_steps = [
        {"step": st["step"], "name": st["名称"], "error": st.get("error") or "未知错误", "retries": st.get("retries", 0)}
        for st in record["steps"]
        if st["status"] == STATUS_FAILED
    ]
    if failed_steps:
        auto_heal.record_failure("daily_research", day, failed_steps, path)
    else:
        auto_heal.resolve_source("daily_research", day)

    say(f"结束：{[(step['名称'], step['status']) for step in record['steps']]}；峰值提交内存 {final_mem['peak_commit_mb']:.0f}MB")
    say(f"runlog：{path}")
    return 1 if failed_steps else 0


if __name__ == "__main__":
    raise SystemExit(main())
