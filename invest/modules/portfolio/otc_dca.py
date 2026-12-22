"""场外基金 / 积存金定时定投自动调仓引擎（每日 / 每周 / 每周多天 / 每两周 / 每月 / 每 N 交易日）。

设计原则：
1. 严格使用官方真实净值（`std/otc_funds/nav_history.parquet` / `std/other_assets/gold_au9999.parquet`）确认份额，
   若跨境 QDII 联接等基金当日官方净值尚未公布（如 T+2），标记 `WAITING_NAV` 自动顺延等待官方净值落盘后再补记，绝不猜测净值；
2. 严格幂等：`otc_dca_run` 以 `(plan_id, scheduled_date)` 唯一约束防重复入账；
3. 复用 `invest.modules.imports.position_edit.adjust_position` 统一写入真实账户账本，
   支持 `snapshot`（自动增加份额与成本、账户现金不动）和 `trade`（按成交记录买入并扣减账户现金）两种记账方式；
4. 挂入 `run_daily_research.py`（紧随 `step_multi_assets` 场外净值刷新之后），每日盘后全自动核对并结算到期定投。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pandas as pd

from invest.modules.imports.position_edit import PositionEdit, adjust_position
from invest.modules.ledger import AccountState, CashMovement, Lot, init_schema, load_seed, load_state, save_state, total_qty
from invest.platform import calendar
from invest.platform.runtime.paths import BUSINESS_DB, SEED_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
OTC_NAV_PATH = STD_ROOT / "otc_funds" / "nav_history.parquet"
GOLD_AU9999_PATH = STD_ROOT / "other_assets" / "gold_au9999.parquet"

ScheduleType = Literal["daily", "weekly", "weekdays", "biweekly", "monthly", "interval_days"]
WEEKDAY_LABELS = {1: "周一", 2: "周二", 3: "周三", 4: "周四", 5: "周五"}


def _conn(db_path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or BUSINESS_DB)
    conn.row_factory = sqlite3.Row
    ensure_dca_schema(conn)
    return conn


def ensure_dca_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS otc_dca_plan (
            plan_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            security_id TEXT NOT NULL,
            code TEXT NOT NULL,
            name TEXT NOT NULL DEFAULT '',
            instrument_type TEXT NOT NULL DEFAULT 'OTC_FUND',
            amount TEXT NOT NULL,
            fee_rate TEXT NOT NULL DEFAULT '0.0015',
            mode TEXT NOT NULL DEFAULT 'snapshot',
            schedule_type TEXT NOT NULL DEFAULT 'weekly',
            weekdays_json TEXT NOT NULL DEFAULT '[]',
            month_day INTEGER,
            interval_days INTEGER,
            holiday_policy TEXT NOT NULL DEFAULT 'next_trading_day',
            start_date TEXT NOT NULL,
            end_date TEXT,
            enabled INTEGER NOT NULL DEFAULT 1,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            deleted_at TEXT
        )"""
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(otc_dca_plan)").fetchall()}
    if "deleted_at" not in cols:
        conn.execute("ALTER TABLE otc_dca_plan ADD COLUMN deleted_at TEXT")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS otc_dca_run (
            run_id TEXT PRIMARY KEY,
            plan_id TEXT NOT NULL,
            scheduled_date TEXT NOT NULL,
            exec_date TEXT NOT NULL,
            status TEXT NOT NULL,
            amount TEXT NOT NULL,
            fee TEXT NOT NULL DEFAULT '0',
            nav TEXT,
            nav_date TEXT,
            shares_added TEXT,
            qty_before TEXT,
            qty_after TEXT,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(plan_id, scheduled_date)
        )"""
    )
    conn.commit()


def format_schedule_label(plan: dict[str, Any]) -> str:
    st = plan.get("schedule_type") or "weekly"
    wds = sorted({int(x) for x in (plan.get("weekdays") or []) if 1 <= int(x) <= 5})
    wd_str = "、".join(WEEKDAY_LABELS[d] for d in wds) if wds else "周一"
    if st == "daily":
        return "每个交易日"
    if st == "weekly":
        return f"每周 {WEEKDAY_LABELS[wds[0]] if wds else '周一'}"
    if st == "weekdays":
        return f"每周 {wd_str}"
    if st == "biweekly":
        return f"每两周 {WEEKDAY_LABELS[wds[0]] if wds else '周一'}"
    if st == "monthly":
        md = int(plan.get("month_day") or 1)
        return "每月最后交易日" if md == 0 else f"每月 {md} 日"
    if st == "interval_days":
        n = max(1, int(plan.get("interval_days") or 5))
        return f"每 {n} 个交易日"
    return st


def _is_sse_trading_day(d: date) -> bool:
    return calendar.is_trading_day("SSE", d)


def _next_sse_trading_day(d: date) -> date:
    if calendar.is_trading_day("SSE", d):
        return d
    return calendar.next_trading_day("SSE", d)


def _last_sse_trading_day_of_month(year: int, month: int) -> date:
    nxt = date(year + (1 if month == 12 else 0), 1 if month == 12 else month + 1, 1)
    probe = nxt - timedelta(days=1)
    while probe.month == month and not _is_sse_trading_day(probe):
        probe -= timedelta(days=1)
    return probe


def generate_scheduled_dates(
    plan: dict[str, Any],
    up_to: date,
) -> list[tuple[date, date]]:
    """生成从 `start_date` 到 `up_to`（含）之间所有应执行的 `(scheduled_date, exec_date)` 列表。"""
    start_d = date.fromisoformat(str(plan["start_date"])[:10])
    end_raw = plan.get("end_date")
    cap_d = min(up_to, date.fromisoformat(str(end_raw)[:10])) if end_raw else up_to
    if cap_d < start_d:
        return []

    st = plan["schedule_type"]
    policy = plan.get("holiday_policy") or "next_trading_day"
    wds = sorted({int(x) for x in (plan.get("weekdays") or []) if 1 <= int(x) <= 5})
    out: list[tuple[date, date]] = []

    if st == "daily":
        cur = start_d
        while cur <= cap_d:
            if _is_sse_trading_day(cur):
                out.append((cur, cur))
            cur += timedelta(days=1)
        return out

    if st == "interval_days":
        step = max(1, int(plan.get("interval_days") or 5))
        tdays: list[date] = []
        cur = start_d
        while cur <= cap_d:
            if _is_sse_trading_day(cur):
                tdays.append(cur)
            cur += timedelta(days=1)
        for idx in range(0, len(tdays), step):
            out.append((tdays[idx], tdays[idx]))
        return out

    if st in ("weekly", "weekdays"):
        target_wds = wds[:1] if st == "weekly" else (wds or [1])
        cur = start_d
        while cur <= cap_d:
            if cur.isoweekday() in target_wds:
                if _is_sse_trading_day(cur):
                    out.append((cur, cur))
                elif policy == "next_trading_day":
                    ex = _next_sse_trading_day(cur)
                    if ex <= cap_d:
                        out.append((cur, ex))
            cur += timedelta(days=1)
        return out

    if st == "biweekly":
        target_wd = wds[0] if wds else start_d.isoweekday()
        # 从 start_date 起找首个匹配的星期几作为第 0 周锚点
        offset = (target_wd - start_d.isoweekday()) % 7
        cur = start_d + timedelta(days=offset)
        while cur <= cap_d:
            if _is_sse_trading_day(cur):
                out.append((cur, cur))
            elif policy == "next_trading_day":
                ex = _next_sse_trading_day(cur)
                if ex <= cap_d:
                    out.append((cur, ex))
            cur += timedelta(days=14)
        return out

    if st == "monthly":
        md = int(plan.get("month_day") if plan.get("month_day") is not None else start_d.day)
        y, m = start_d.year, start_d.month
        while date(y, m, 1) <= cap_d:
            if md == 0:
                sched = _last_sse_trading_day_of_month(y, m)
                ex = sched
            else:
                # 限制在当月最大日数内
                nxt = date(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1)
                last_day_num = (nxt - timedelta(days=1)).day
                sched = date(y, m, min(md, last_day_num))
                if _is_sse_trading_day(sched):
                    ex = sched
                elif policy == "next_trading_day":
                    ex = _next_sse_trading_day(sched)
                else:
                    ex = None
            if ex is not None and start_d <= sched and ex <= cap_d:
                out.append((sched, ex))
            if m == 12:
                y, m = y + 1, 1
            else:
                m += 1
        return out

    raise ValueError(f"不支持的定投周期类型：{st}")


def next_scheduled_date(plan: dict[str, Any], after_day: date) -> date | None:
    """预测 `after_day` 之后的下一次定投执行日（用于页面展示；仅在已落盘交易日历范围内计算，绝不猜测未公布节假日）。"""
    max_covered = calendar.trading_calendar._cn_days("SSE")[-1]
    if after_day >= max_covered:
        return None
    horizon = min(after_day + timedelta(days=65), max_covered)
    start_orig = date.fromisoformat(str(plan["start_date"])[:10])
    probe_plan = {**plan, "start_date": min(start_orig, after_day).isoformat()}
    for sched, ex in generate_scheduled_dates(probe_plan, horizon):
        if ex > after_day and sched >= start_orig:
            return ex
    return None


def _row_to_plan(row: sqlite3.Row) -> dict[str, Any]:
    wds = json.loads(row["weekdays_json"] or "[]")
    plan = {
        "plan_id": row["plan_id"],
        "account_id": row["account_id"],
        "security_id": row["security_id"],
        "code": row["code"],
        "name": row["name"],
        "instrument_type": row["instrument_type"],
        "amount": float(Decimal(row["amount"])),
        "fee_rate": float(Decimal(row["fee_rate"])),
        "mode": row["mode"],
        "schedule_type": row["schedule_type"],
        "weekdays": wds,
        "month_day": row["month_day"],
        "interval_days": row["interval_days"],
        "holiday_policy": row["holiday_policy"],
        "start_date": row["start_date"],
        "end_date": row["end_date"],
        "enabled": bool(row["enabled"]),
        "note": row["note"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "deleted_at": row["deleted_at"] if "deleted_at" in row.keys() else None,
    }
    plan["schedule_label"] = format_schedule_label(plan)
    return plan


def _is_all_account_scope(account_id: str | None) -> bool:
    val = (account_id or "").strip()
    return val in ("", "ALL_REAL", "ALL", "全部")


def _lookup_latest_nav(
    code: str,
    instrument_type: str,
    *,
    otc_nav_path: Path | None = None,
    gold_path: Path | None = None,
) -> tuple[float | None, str | None]:
    """查询本地已落盘的最近一日官方单位净值或金价（仅用于展示定投浮盈，不触发联网）。"""
    try:
        if instrument_type == "GOLD_ACCUM":
            gp = gold_path or GOLD_AU9999_PATH
            if not gp.is_file():
                return None, None
            df = pd.read_parquet(gp)
            if df.empty:
                return None, None
            d_col = "trading_date" if "trading_date" in df.columns else "date"
            p_col = "close" if "close" in df.columns else "price"
            df = df.dropna(subset=[p_col]).sort_values(d_col)
            if df.empty:
                return None, None
            row = df.iloc[-1]
            val = float(row[p_col])
            return (val, pd.Timestamp(row[d_col]).date().isoformat()) if val > 0 else (None, None)

        clean_code = str(code).zfill(6)
        if otc_nav_path is None:
            user_p = STD_ROOT / "otc_funds" / "user_nav" / f"{clean_code}.parquet"
            if user_p.is_file():
                udf = pd.read_parquet(user_p)
                if not udf.empty and "unit_nav" in udf.columns:
                    d_col = "trading_date" if "trading_date" in udf.columns else "nav_date"
                    udf = udf.dropna(subset=["unit_nav"]).sort_values(d_col)
                    if not udf.empty:
                        row = udf.iloc[-1]
                        val = float(row["unit_nav"])
                        if val > 0:
                            return val, pd.Timestamp(row[d_col]).date().isoformat()

        np_path = otc_nav_path or OTC_NAV_PATH
        if not np_path.is_file():
            return None, None
        df = pd.read_parquet(np_path, filters=[("code", "==", clean_code)])
        if df.empty or "unit_nav" not in df.columns:
            return None, None
        d_col = "nav_date" if "nav_date" in df.columns else "trading_date"
        df = df.dropna(subset=["unit_nav"]).sort_values(d_col)
        if df.empty:
            return None, None
        row = df.iloc[-1]
        val = float(row["unit_nav"])
        return (val, pd.Timestamp(row[d_col]).date().isoformat()) if val > 0 else (None, None)
    except Exception:
        return None, None


def list_plans(
    account_id: str = "",
    *,
    include_deleted: bool = False,
    only_deleted: bool = False,
    db_path: Path | None = None,
    as_of: date | None = None,
) -> list[dict[str, Any]]:
    today = as_of or datetime.now(BJ).date()
    all_scope = _is_all_account_scope(account_id)
    with closing(_conn(db_path)) as conn:
        clauses: list[str] = []
        params: list[Any] = []
        if not all_scope:
            clauses.append("account_id=?")
            params.append(account_id.strip())
        if only_deleted:
            clauses.append("deleted_at IS NOT NULL")
        elif not include_deleted:
            clauses.append("deleted_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "deleted_at DESC, updated_at DESC" if only_deleted else ("enabled DESC, updated_at DESC" if not all_scope else "account_id, enabled DESC, updated_at DESC")
        rows = conn.execute(f"SELECT * FROM otc_dca_plan {where} ORDER BY {order}", params).fetchall()
        plans = []
        for r in rows:
            p = _row_to_plan(r)
            stats = conn.execute(
                """SELECT
                       SUM(CASE WHEN status='APPLIED' THEN 1 ELSE 0 END) AS applied_cnt,
                       SUM(CASE WHEN status='APPLIED' THEN CAST(amount AS REAL) ELSE 0 END) AS applied_amt,
                       SUM(CASE WHEN status='APPLIED' THEN CAST(shares_added AS REAL) ELSE 0 END) AS applied_shares,
                       SUM(CASE WHEN status='WAITING_NAV' THEN 1 ELSE 0 END) AS waiting_cnt,
                       MAX(CASE WHEN status='APPLIED' THEN exec_date END) AS last_exec
                   FROM otc_dca_run WHERE plan_id=?""",
                (p["plan_id"],),
            ).fetchone()
            recent = conn.execute(
                "SELECT * FROM otc_dca_run WHERE plan_id=? ORDER BY scheduled_date DESC LIMIT 20",
                (p["plan_id"],),
            ).fetchall()
            applied_amt = round(float(stats["applied_amt"] or 0.0), 2)
            applied_shares = round(float(stats["applied_shares"] or 0.0), 4)
            avg_nav = round(applied_amt / applied_shares, 4) if applied_shares > 0 else None
            latest_nav, latest_nav_date = _lookup_latest_nav(p["code"], p["instrument_type"]) if db_path is None else (None, None)
            est_value = round(applied_shares * latest_nav, 2) if (applied_shares > 0 and latest_nav) else None
            est_pnl = round(est_value - applied_amt, 2) if est_value is not None else None
            est_pnl_pct = round(est_pnl / applied_amt, 4) if (est_pnl is not None and applied_amt > 0) else None
            nxt = next_scheduled_date(p, today) if (p["enabled"] and not p.get("deleted_at")) else None
            p["applied_count"] = int(stats["applied_cnt"] or 0)
            p["applied_amount"] = applied_amt
            p["applied_shares"] = applied_shares
            p["avg_nav"] = avg_nav
            p["latest_nav"] = latest_nav
            p["latest_nav_date"] = latest_nav_date
            p["est_value"] = est_value
            p["est_pnl"] = est_pnl
            p["est_pnl_pct"] = est_pnl_pct
            p["waiting_count"] = int(stats["waiting_cnt"] or 0)
            p["last_exec_date"] = stats["last_exec"]
            p["next_exec_date"] = nxt.isoformat() if nxt is not None else None
            p["recent_runs"] = [dict(x) for x in recent]
            plans.append(p)
        return plans


def upsert_plan(
    *,
    account_id: str,
    code: str,
    security_id: str = "",
    name: str = "",
    instrument_type: str = "OTC_FUND",
    amount: Decimal | float | str,
    fee_rate: Decimal | float | str = Decimal("0.0015"),
    mode: Literal["snapshot", "trade"] = "snapshot",
    schedule_type: ScheduleType = "weekly",
    weekdays: list[int] | None = None,
    month_day: int | None = None,
    interval_days: int | None = None,
    holiday_policy: Literal["next_trading_day", "skip"] = "next_trading_day",
    start_date: str | date,
    end_date: str | date | None = None,
    enabled: bool = True,
    note: str = "",
    plan_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    amt_d = Decimal(str(amount))
    fee_d = Decimal(str(fee_rate))
    if amt_d <= 0:
        raise ValueError("每期定投金额必须大于 0。")
    if fee_d < 0:
        raise ValueError("申购费率不能为负数。")
    if mode not in ("snapshot", "trade"):
        raise ValueError("记账方式仅支持 snapshot 或 trade。")
    if schedule_type not in ("daily", "weekly", "weekdays", "biweekly", "monthly", "interval_days"):
        raise ValueError(f"不支持的定投频率：{schedule_type}")

    clean_wds = sorted({int(x) for x in (weekdays or []) if 1 <= int(x) <= 5})
    if schedule_type in ("weekly", "weekdays", "biweekly") and not clean_wds:
        raise ValueError("按周/多天/双周定投时，请至少选择周一至周五中的一天。")
    if schedule_type == "monthly":
        md = 1 if month_day is None else int(month_day)
        if not (0 <= md <= 31):
            raise ValueError("每月定投日期请填写 1~31 号（或 0 表示月末最后交易日）。")
        month_day = md
    if schedule_type == "interval_days":
        iv = 5 if interval_days is None else int(interval_days)
        if iv < 1:
            raise ValueError("间隔交易日数须为大于等于 1 的整数。")
        interval_days = iv

    start_iso = start_date.isoformat() if isinstance(start_date, date) else str(start_date)[:10]
    date.fromisoformat(start_iso)
    end_iso = None
    if end_date:
        end_iso = end_date.isoformat() if isinstance(end_date, date) else str(end_date)[:10]
        if end_iso < start_iso:
            raise ValueError("结束日期不能早于开始日期。")

    clean_code = str(code).strip().split(".")[0]
    resolved_sid = security_id.strip()
    resolved_name = name.strip()
    resolved_type = instrument_type.strip() or "OTC_FUND"
    if not resolved_sid:
        from invest.modules.imports.staging import match_security
        is_otc = resolved_type == "OTC_FUND"
        sid, reason = match_security(clean_code, resolved_name, date.fromisoformat(start_iso), fund=is_otc, off_exchange=is_otc)
        if not sid:
            raise ValueError(reason or f"无法识别证券代码 {clean_code}")
        resolved_sid = sid
    if not resolved_name:
        from invest.modules.data import get_security
        sec = get_security(resolved_sid, date.fromisoformat(start_iso))
        if sec:
            resolved_name = sec.get("name") or clean_code
            resolved_type = sec.get("instrument_type") or resolved_type
        else:
            resolved_name = clean_code

    # 线上新建/保存场外基金定投时，若本地尚未落盘该基金逐日净值，顺手预拉一次官方历史净值
    if db_path is None and resolved_type == "OTC_FUND" and clean_code.isdigit() and len(clean_code) == 6:
        user_nav_file = STD_ROOT / "otc_funds" / "user_nav" / f"{clean_code}.parquet"
        if not user_nav_file.is_file():
            try:
                from invest.modules.data import ensure_otc_fund
                fetched = ensure_otc_fund(clean_code, resolved_name, fetch_nav=True)
                if fetched and fetched.get("name"):
                    resolved_name = fetched["name"]
            except Exception:
                pass

    now_iso = datetime.now(BJ).isoformat()
    pid = (plan_id or "").strip() or f"DCA:{uuid4().hex[:12]}"
    with closing(_conn(db_path)) as conn:
        exists = conn.execute("SELECT created_at FROM otc_dca_plan WHERE plan_id=?", (pid,)).fetchone()
        created_at = exists["created_at"] if exists else now_iso
        conn.execute(
            """INSERT INTO otc_dca_plan (
                   plan_id, account_id, security_id, code, name, instrument_type,
                   amount, fee_rate, mode, schedule_type, weekdays_json,
                   month_day, interval_days, holiday_policy, start_date, end_date,
                   enabled, note, created_at, updated_at
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(plan_id) DO UPDATE SET
                   account_id=excluded.account_id,
                   security_id=excluded.security_id,
                   code=excluded.code,
                   name=excluded.name,
                   instrument_type=excluded.instrument_type,
                   amount=excluded.amount,
                   fee_rate=excluded.fee_rate,
                   mode=excluded.mode,
                   schedule_type=excluded.schedule_type,
                   weekdays_json=excluded.weekdays_json,
                   month_day=excluded.month_day,
                   interval_days=excluded.interval_days,
                   holiday_policy=excluded.holiday_policy,
                   start_date=excluded.start_date,
                   end_date=excluded.end_date,
                   enabled=excluded.enabled,
                   note=excluded.note,
                   updated_at=excluded.updated_at""",
            (
                pid, account_id, resolved_sid, clean_code, resolved_name, resolved_type,
                str(amt_d), str(fee_d), mode, schedule_type, json.dumps(clean_wds),
                month_day, interval_days, holiday_policy, start_iso, end_iso,
                1 if enabled else 0, note.strip(), created_at, now_iso,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM otc_dca_plan WHERE plan_id=?", (pid,)).fetchone()
    return _row_to_plan(row)


def toggle_plan(plan_id: str, enabled: bool | None = None, *, db_path: Path | None = None) -> dict[str, Any]:
    with closing(_conn(db_path)) as conn:
        row = conn.execute("SELECT * FROM otc_dca_plan WHERE plan_id=?", (plan_id,)).fetchone()
        if not row:
            raise LookupError(f"未找到定投计划 {plan_id}")
        new_flag = (not bool(row["enabled"])) if enabled is None else bool(enabled)
        conn.execute(
            "UPDATE otc_dca_plan SET enabled=?, updated_at=? WHERE plan_id=?",
            (1 if new_flag else 0, datetime.now(BJ).isoformat(), plan_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM otc_dca_plan WHERE plan_id=?", (plan_id,)).fetchone()
    return _row_to_plan(row)


def delete_plan(plan_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    """软删除定投计划（移入回收站并永久保留全部运行历史，可一键恢复）。"""
    now_iso = datetime.now(BJ).isoformat()
    with closing(_conn(db_path)) as conn:
        row = conn.execute("SELECT plan_id FROM otc_dca_plan WHERE plan_id=?", (plan_id,)).fetchone()
        if not row:
            raise LookupError(f"未找到定投计划 {plan_id}")
        conn.execute(
            "UPDATE otc_dca_plan SET deleted_at=?, enabled=0, updated_at=? WHERE plan_id=?",
            (now_iso, now_iso, plan_id),
        )
        conn.commit()
    return {"deleted": True, "recoverable": True, "plan_id": plan_id, "deleted_at": now_iso}


def restore_plan(plan_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    """从回收站恢复定投计划及其完整历史运行记录。"""
    now_iso = datetime.now(BJ).isoformat()
    with closing(_conn(db_path)) as conn:
        row = conn.execute("SELECT plan_id FROM otc_dca_plan WHERE plan_id=?", (plan_id,)).fetchone()
        if not row:
            raise LookupError(f"未找到定投计划 {plan_id}")
        conn.execute(
            "UPDATE otc_dca_plan SET deleted_at=NULL, updated_at=? WHERE plan_id=?",
            (now_iso, plan_id),
        )
        conn.commit()
        restored = conn.execute("SELECT * FROM otc_dca_plan WHERE plan_id=?", (plan_id,)).fetchone()
    return _row_to_plan(restored)


def _lookup_official_nav(
    code: str,
    instrument_type: str,
    exec_day: date,
    *,
    otc_nav_path: Path | None = None,
    gold_path: Path | None = None,
) -> tuple[Decimal | None, str | None]:
    """按严格交易日查找官方真实单位净值（场外基金）或 Au99.99 克价（积存金）；缺失返回 None。"""
    target_ts = pd.Timestamp(exec_day)
    if instrument_type == "GOLD_ACCUM":
        gp = gold_path or GOLD_AU9999_PATH
        if not gp.is_file():
            return None, None
        df = pd.read_parquet(gp)
        d_col = "trading_date" if "trading_date" in df.columns else "date"
        p_col = "close" if "close" in df.columns else "price"
        df[d_col] = pd.to_datetime(df[d_col]).dt.normalize()
        hit = df.loc[df[d_col] == target_ts]
        if hit.empty:
            return None, None
        val = float(hit[p_col].iloc[-1])
        return (Decimal(str(val)), exec_day.isoformat()) if val > 0 else (None, None)

    clean_code = str(code).zfill(6)
    # 1. 优先读 user_nav/<code>.parquet（用户持仓与定投场外基金的专属逐日官方净值）
    if otc_nav_path is None:
        user_p = STD_ROOT / "otc_funds" / "user_nav" / f"{clean_code}.parquet"
        if user_p.is_file():
            udf = pd.read_parquet(user_p)
            if not udf.empty and "unit_nav" in udf.columns:
                d_col = "trading_date" if "trading_date" in udf.columns else "nav_date"
                udf[d_col] = pd.to_datetime(udf[d_col]).dt.normalize()
                hit = udf.loc[udf[d_col] == target_ts]
                if not hit.empty:
                    val = float(hit["unit_nav"].iloc[-1])
                    if val > 0:
                        return Decimal(str(val)), exec_day.isoformat()

    # 2. 回退查全市场常用场外目录 nav_history.parquet
    np_path = otc_nav_path or OTC_NAV_PATH
    if not np_path.is_file():
        return None, None
    df = pd.read_parquet(np_path, filters=[("code", "==", clean_code)])
    if df.empty:
        return None, None
    d_col = "nav_date" if "nav_date" in df.columns else "trading_date"
    df[d_col] = pd.to_datetime(df[d_col]).dt.normalize()
    hit = df.loc[df[d_col] == target_ts]
    if hit.empty:
        return None, None
    val = float(hit["unit_nav"].iloc[-1])
    return (Decimal(str(val)), exec_day.isoformat()) if val > 0 else (None, None)


def _current_holding_qty(account_id: str, security_id: str, *, db_path: Path | None = None) -> Decimal:
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        init_schema(conn)
        state = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
        return total_qty(state, security_id)


def _create_initial_otc_lot(
    account_id: str,
    security_id: str,
    shares: Decimal,
    cost_basis: Decimal,
    exec_day: date,
    mode: str,
    total_spend: Decimal,
    *,
    lot_id: str | None = None,
    db_path: Path | None = None,
) -> None:
    """当账户尚无该场外基金底仓时，按首笔定投确认份额建首条 Lot（trade 模式同步扣现金）。"""
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        init_schema(conn)
        state: AccountState = load_state(conn, account_id, load_seed(SEED_ROOT / "A股交易规则种子.csv"))
        final_lot_id = lot_id or f"DCA:{uuid4().hex[:12]}"
        sellable_from = calendar.next_trading_day("SSE", exec_day)
        state.lots.append(
            Lot(final_lot_id, security_id, "OPENING", None, sellable_from, shares, cost_basis, "CONFIRMED")
        )
        if mode == "trade":
            state.cash_movements.append(
                CashMovement("BUY_SETTLE", -total_spend, exec_day, final_lot_id)
            )
        save_state(conn, state)


def _ledger_already_posted(account_id: str, dca_ref: str, *, db_path: Path | None = None) -> bool:
    """幂等核对账本中是否已落盘对应定投期次，防止账本写入成功但运行记录失败后重跑重复加仓。"""
    with closing(sqlite3.connect(db_path or BUSINESS_DB)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "ledger_position_lot" in tables:
            hit = conn.execute(
                "SELECT 1 FROM ledger_position_lot WHERE account_id=? AND lot_id=? LIMIT 1",
                (account_id, dca_ref),
            ).fetchone()
            if hit:
                return True
        if "imports_batch" in tables:
            hit = conn.execute(
                "SELECT 1 FROM imports_batch WHERE account_id=? AND raw_name LIKE ? LIMIT 1",
                (account_id, f"%[{dca_ref}]%"),
            ).fetchone()
            if hit:
                return True
    return False


def run_due_dca_plans(
    as_of: date | None = None,
    *,
    account_id: str = "",
    plan_id: str = "",
    dry_run: bool = False,
    db_path: Path | None = None,
    otc_nav_path: Path | None = None,
    gold_path: Path | None = None,
) -> dict[str, Any]:
    """核对并结算所有到期定投计划（幂等、严守官方真实净值）。"""
    today = as_of or datetime.now(BJ).date()
    summary: dict[str, Any] = {
        "as_of": today.isoformat(),
        "dry_run": dry_run,
        "plans_checked": 0,
        "applied": 0,
        "waiting_nav": 0,
        "skipped": 0,
        "failed": 0,
        "items": [],
    }
    with closing(_conn(db_path)) as conn:
        clauses = ["enabled = 1", "deleted_at IS NULL"]
        params: list[Any] = []
        if not _is_all_account_scope(account_id):
            clauses.append("account_id = ?")
            params.append(account_id.strip())
        if plan_id:
            clauses.append("plan_id = ?")
            params.append(plan_id)
        rows = conn.execute(
            f"SELECT * FROM otc_dca_plan WHERE {' AND '.join(clauses)} ORDER BY account_id, plan_id",
            params,
        ).fetchall()

    plans = [_row_to_plan(r) for r in rows]
    summary["plans_checked"] = len(plans)
    refreshed_codes: set[str] = set()

    for plan in plans:
        due = generate_scheduled_dates(plan, today)
        if not due:
            continue
        with closing(_conn(db_path)) as conn:
            done_rows = conn.execute(
                "SELECT scheduled_date, status FROM otc_dca_run WHERE plan_id=?",
                (plan["plan_id"],),
            ).fetchall()
            done_map = {r["scheduled_date"]: r["status"] for r in done_rows}

        amt = Decimal(str(plan["amount"]))
        fee_rate = Decimal(str(plan["fee_rate"]))
        # 公募申购外扣法：净申购金额 = 申购金额 / (1 + 费率)，申购费 = 申购金额 - 净申购金额
        net_amt = (amt / (Decimal(1) + fee_rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        fee = (amt - net_amt).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        precision = Decimal("0.0001") if plan["instrument_type"] == "GOLD_ACCUM" else Decimal("0.01")

        for sched_d, exec_d in due:
            sched_iso = sched_d.isoformat()
            exec_iso = exec_d.isoformat()
            if done_map.get(sched_iso) == "APPLIED":
                summary["skipped"] += 1
                continue

            nav, nav_day = _lookup_official_nav(
                plan["code"],
                plan["instrument_type"],
                exec_d,
                otc_nav_path=otc_nav_path,
                gold_path=gold_path,
            )
            if (
                (nav is None or nav <= 0)
                and db_path is None
                and otc_nav_path is None
                and plan["instrument_type"] == "OTC_FUND"
                and str(plan["code"]).isdigit()
                and len(str(plan["code"])) == 6
                and plan["code"] not in refreshed_codes
            ):
                refreshed_codes.add(plan["code"])
                try:
                    from invest.modules.data import ensure_otc_fund
                    ensure_otc_fund(plan["code"], plan["name"], fetch_nav=True)
                    nav, nav_day = _lookup_official_nav(
                        plan["code"],
                        plan["instrument_type"],
                        exec_d,
                        otc_nav_path=otc_nav_path,
                        gold_path=gold_path,
                    )
                except Exception:
                    pass
            if nav is None or nav <= 0:
                summary["waiting_nav"] += 1
                item = {
                    "plan_id": plan["plan_id"],
                    "account_id": plan["account_id"],
                    "code": plan["code"],
                    "name": plan["name"],
                    "scheduled_date": sched_iso,
                    "exec_date": exec_iso,
                    "status": "WAITING_NAV",
                    "note": f"等待 {exec_iso} 官方净值/克价公布后再自动确认份额",
                }
                summary["items"].append(item)
                if not dry_run:
                    _record_run(plan["plan_id"], sched_iso, exec_iso, "WAITING_NAV", amt, fee, None, None, None, None, None, item["note"], db_path=db_path)
                continue

            shares = (net_amt / nav).quantize(precision, rounding=ROUND_DOWN)
            if shares <= 0:
                summary["failed"] += 1
                note = f"按 {exec_iso} 净值 {nav} 换算确认份额为 0"
                summary["items"].append({"plan_id": plan["plan_id"], "scheduled_date": sched_iso, "status": "FAILED", "note": note})
                if not dry_run:
                    _record_run(plan["plan_id"], sched_iso, exec_iso, "FAILED", amt, fee, nav, nav_day, shares, None, None, note, db_path=db_path)
                continue

            qty_before = _current_holding_qty(plan["account_id"], plan["security_id"], db_path=db_path)
            qty_after = qty_before + shares
            dca_ref = f"DCA:{plan['plan_id']}:{sched_iso}"
            note_txt = f"自动定投（{plan['schedule_label']} · {sched_iso}）金额 {amt:.2f} 元 / 净值 {nav} [{dca_ref}]"

            if dry_run:
                summary["applied"] += 1
                summary["items"].append({
                    "plan_id": plan["plan_id"],
                    "account_id": plan["account_id"],
                    "code": plan["code"],
                    "name": plan["name"],
                    "scheduled_date": sched_iso,
                    "exec_date": exec_iso,
                    "status": "READY",
                    "amount": float(amt),
                    "fee": float(fee),
                    "nav": float(nav),
                    "shares_added": float(shares),
                    "qty_before": float(qty_before),
                    "qty_after": float(qty_after),
                    "note": note_txt,
                })
                continue

            if _ledger_already_posted(plan["account_id"], dca_ref, db_path=db_path):
                _record_run(
                    plan["plan_id"], sched_iso, exec_iso, "APPLIED", amt, fee, nav, nav_day,
                    shares, qty_before, qty_before, f"账本已存在本期记录，幂等补齐状态 [{dca_ref}]", db_path=db_path,
                )
                summary["skipped"] += 1
                continue

            try:
                if qty_before > 0:
                    edit = PositionEdit(
                        account=plan["account_id"],
                        security_id=plan["security_id"],
                        expected_qty=qty_before,
                        action="add",
                        mode=plan["mode"],
                        unit="qty",
                        value=shares,
                        price=nav,
                        fee=fee,
                        traded_on=exec_d if plan["mode"] == "trade" else None,
                        note=note_txt,
                        preview=False,
                    )
                    adjust_position(edit, today, db_path=db_path)
                else:
                    _create_initial_otc_lot(
                        plan["account_id"],
                        plan["security_id"],
                        shares,
                        amt,
                        exec_d,
                        plan["mode"],
                        amt,
                        lot_id=dca_ref,
                        db_path=db_path,
                    )
                actual_after = _current_holding_qty(plan["account_id"], plan["security_id"], db_path=db_path)
                _record_run(
                    plan["plan_id"], sched_iso, exec_iso, "APPLIED", amt, fee, nav, nav_day,
                    shares, qty_before, actual_after, note_txt, db_path=db_path,
                )
                summary["applied"] += 1
                summary["items"].append({
                    "plan_id": plan["plan_id"],
                    "account_id": plan["account_id"],
                    "code": plan["code"],
                    "name": plan["name"],
                    "scheduled_date": sched_iso,
                    "exec_date": exec_iso,
                    "status": "APPLIED",
                    "amount": float(amt),
                    "fee": float(fee),
                    "nav": float(nav),
                    "shares_added": float(shares),
                    "qty_before": float(qty_before),
                    "qty_after": float(actual_after),
                    "note": note_txt,
                })
            except Exception as exc:
                summary["failed"] += 1
                err_txt = f"自动记账失败：{exc}"
                _record_run(
                    plan["plan_id"], sched_iso, exec_iso, "FAILED", amt, fee, nav, nav_day,
                    shares, qty_before, qty_before, err_txt, db_path=db_path,
                )
                summary["items"].append({
                    "plan_id": plan["plan_id"],
                    "account_id": plan["account_id"],
                    "code": plan["code"],
                    "name": plan["name"],
                    "scheduled_date": sched_iso,
                    "exec_date": exec_iso,
                    "status": "FAILED",
                    "note": err_txt,
                })

    return summary


def _record_run(
    plan_id: str,
    scheduled_date: str,
    exec_date: str,
    status: str,
    amount: Decimal,
    fee: Decimal,
    nav: Decimal | None,
    nav_date: str | None,
    shares_added: Decimal | None,
    qty_before: Decimal | None,
    qty_after: Decimal | None,
    note: str,
    *,
    db_path: Path | None = None,
) -> None:
    now_iso = datetime.now(BJ).isoformat()
    with closing(_conn(db_path)) as conn:
        conn.execute(
            """INSERT INTO otc_dca_run (
                   run_id, plan_id, scheduled_date, exec_date, status,
                   amount, fee, nav, nav_date, shares_added, qty_before, qty_after, note, created_at
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(plan_id, scheduled_date) DO UPDATE SET
                   exec_date=excluded.exec_date,
                   status=excluded.status,
                   amount=excluded.amount,
                   fee=excluded.fee,
                   nav=excluded.nav,
                   nav_date=excluded.nav_date,
                   shares_added=excluded.shares_added,
                   qty_before=excluded.qty_before,
                   qty_after=excluded.qty_after,
                   note=excluded.note,
                   created_at=excluded.created_at""",
            (
                f"RUN:{uuid4().hex[:12]}",
                plan_id,
                scheduled_date,
                exec_date,
                status,
                str(amount),
                str(fee),
                str(nav) if nav is not None else None,
                nav_date,
                str(shares_added) if shares_added is not None else None,
                str(qty_before) if qty_before is not None else None,
                str(qty_after) if qty_after is not None else None,
                note,
                now_iso,
            ),
        )
        conn.commit()
