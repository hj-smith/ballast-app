# -*- coding: utf-8 -*-
"""公募基金 Q4/Q1 前十大重仓股 PIT 自动刷新器（严格对齐 R124 封存基金篮子与零未来函数口径）。

用途：
  - 解决 `round73_disclosures.parquet` 仅覆盖至 2026-03-31 导致 2027-02 月度滚算公募家数断档的风险；
  - 仅在每年四季报披露窗（01-15..02-15，对应上一年 `12-31`）与一季报披露窗（04-15..05-15，对应当年 `03-31`）增量抓取；
  - 严格写入当前真实发现日期作为 `available`（绝不倒签在报告日，确保 100% Point-In-Time 零未来泄露）；
  - 落盘至 `N:\\投资系统\\数据\\回测\\public_fund_holdings.parquet`，由 `monthly_roll._load_public_fund_counts` 自动优先读取。
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

BJ = timezone(timedelta(hours=8))
DATA_ROOT = Path(os.environ.get("BALLAST_DATA_ROOT", r"N:\投资系统\数据"))
OUT_PATH = DATA_ROOT / "回测" / "public_fund_holdings.parquet"
SEED_PATH = DATA_ROOT / "回测" / "round73_disclosures.parquet"


def target_report_period_for_day(day: date) -> tuple[str, str] | None:
    """仅在 Q4（1/15–2/15）与 Q1（4/15–5/15）官方季报披露窗返回目标 `(year_str, period_iso)`，其余日期返回 None。"""
    md = (day.month, day.day)
    if (1, 15) <= md <= (2, 15):
        yr = day.year - 1
        return str(yr), f"{yr}-12-31"
    if (4, 15) <= md <= (5, 15):
        yr = day.year
        return str(yr), f"{yr}-03-31"
    return None


def _seed_fund_codes() -> list[str]:
    if not SEED_PATH.is_file():
        return []
    df = pd.read_parquet(SEED_PATH, columns=["fund"])
    return sorted({str(x).zfill(6) for x in df["fund"].dropna().tolist() if str(x).strip()})


def refresh_public_fund_holdings_pit(day: date | None = None, *, force: bool = False) -> dict[str, Any]:
    """在 Q4/Q1 披露窗增量抓取公募样本前十大重仓股，以当日为 `available` 写入 PIT parquet。"""
    day = day or datetime.now(BJ).date()
    target = target_report_period_for_day(day)
    if target is None and not force:
        return {"skipped": True, "reason": "非 Q4/Q1 公募季报披露窗（仅 01-15..02-15 与 04-15..05-15 刷新）"}
    if target is None:
        yr = day.year - 1 if day.month < 4 else day.year
        target = (str(yr), f"{yr}-12-31" if day.month < 4 else f"{yr}-03-31")

    year_str, period_iso = target
    quarter_tag = "4季度" if period_iso.endswith("-12-31") else "1季度"
    funds = _seed_fund_codes()
    if not funds:
        return {"skipped": True, "reason": f"缺少基准公募基金列表：{SEED_PATH}"}

    existing = pd.read_parquet(OUT_PATH) if OUT_PATH.is_file() else pd.DataFrame(
        columns=["fund", "code", "weight", "rank", "period", "disclosure", "available"]
    )
    already_funds = set(
        existing.loc[existing["period"].astype(str).str.slice(0, 10) == period_iso, "fund"]
        .astype(str).str.zfill(6).tolist()
    )
    todo_funds = [f for f in funds if f not in already_funds]
    if not todo_funds:
        return {"skipped": True, "period": period_iso, "funds_covered": len(already_funds), "reason": "当期已全覆盖"}

    import akshare as ak

    today_bj = datetime.now(BJ).date()
    avail_iso = max(day, today_bj).isoformat()
    fetched_at_bj = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
    new_rows: list[dict[str, Any]] = []
    ok_funds = 0
    err_funds = 0
    for fcode in todo_funds:
        try:
            df_h = ak.fund_portfolio_hold_em(symbol=fcode, date=year_str)
            if df_h is None or df_h.empty:
                continue
            q_col = "季度" if "季度" in df_h.columns else None
            c_col = "股票代码" if "股票代码" in df_h.columns else None
            w_col = "占净值比例" if "占净值比例" in df_h.columns else None
            if not (q_col and c_col):
                continue
            sub = df_h[df_h[q_col].astype(str).str.contains(quarter_tag, na=False)].head(10)
            if sub.empty:
                continue
            ok_funds += 1
            for rk, (_, r) in enumerate(sub.iterrows(), start=1):
                raw_code = str(r[c_col]).strip().split(".")[0]
                # 严禁对 5 位港股代码（如 00700 腾讯）做 zfill(6) 撞成 A 股 000700：只收原始 6 位数字 A 股代码
                if not (len(raw_code) == 6 and raw_code.isdigit() and raw_code.startswith(("00", "30", "60", "68"))):
                    continue
                code6 = raw_code
                wt = pd.to_numeric(r[w_col], errors="coerce") if w_col else float("nan")
                new_rows.append({
                    "fund": fcode,
                    "code": code6,
                    "weight": float(wt) if pd.notna(wt) else 0.0,
                    "rank": int(rk),
                    "period": period_iso,
                    "query_day": day.isoformat(),
                    "disclosure": avail_iso,
                    "available": avail_iso,
                    "fetched_at_bj": fetched_at_bj,
                })
        except Exception:
            err_funds += 1

    if new_rows:
        add_df = pd.DataFrame(new_rows)
        merged = pd.concat([existing, add_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["fund", "code", "period"], keep="first")
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT_PATH.with_suffix(".tmp.parquet")
        merged.to_parquet(tmp, index=False)
        os.replace(tmp, OUT_PATH)

    return {
        "skipped": False,
        "period": period_iso,
        "todo_funds": len(todo_funds),
        "ok_funds": ok_funds,
        "err_funds": err_funds,
        "added_rows": len(new_rows),
        "total_funds_covered": len(already_funds) + ok_funds,
        "out_path": str(OUT_PATH),
    }
