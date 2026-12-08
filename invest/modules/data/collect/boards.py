"""行业与概念板块及成分股采集（非 push2 稳健源：新浪板块 + 同花顺行业/概念）。

根因：东财 `push2delay.eastmoney.com` / `push2.eastmoney.com` 板块列表接口返回 502 / 限流。
改用新浪行业/概念板块清单（`stock_sector_spot`）+ 成分明细（`stock_sector_detail`）以及
同花顺行业汇总/概念名称接口，带重试退避，并写入 raw 与 `std/boards/`。
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone

import akshare as ak
import pandas as pd

from invest.platform.calendar import trading_days_between
from invest.platform.persistence.files import write_parquet
from invest.platform.runtime.paths import STD_ROOT


def _retry(fn, attempts: int = 3, pause: float = 1.5):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if i + 1 < attempts:
                time.sleep(pause * (i + 1))
    raise last


def _run_sina_boards(ctx, kind: str, spot_indicator: str) -> None:
    names = ctx.item(
        f"板块清单（新浪{kind}）", "sina", f"stock_sector_spot_{kind}",
        lambda: _retry(lambda: ak.stock_sector_spot(indicator=spot_indicator)),
        {"indicator": spot_indicator},
    )
    if names is None or names.empty:
        return
    ctx.detail["universe_count"] = len(names)
    chosen = names
    if kind == "concept" and len(names) > ctx.config.concept_batch_size:
        day_idx = len(trading_days_between("SSE", date(1990, 12, 19), ctx.trade_date)) - 1
        start = day_idx * ctx.config.concept_batch_size % len(names)
        chosen = names.iloc[[(start + i) % len(names) for i in range(ctx.config.concept_batch_size)]]
        ctx.detail["rotation_start"] = start
    if ctx.sample is not None:
        chosen = chosen.head(ctx.sample)
    ctx.detail["scheduled_count"] = len(chosen)
    ctx.detail["header_items"] = 2

    parts = []
    for row in chosen.itertuples(index=False):
        label = str(getattr(row, "label"))
        board_name = str(getattr(row, "板块"))
        df = ctx.item(
            f"{board_name}({label})", "sina", f"stock_sector_detail_{kind}",
            lambda s=label: _retry(lambda: ak.stock_sector_detail(sector=s)),
            {"sector": label, "board": board_name},
        )
        if df is not None and not df.empty:
            part = df[["symbol", "code", "name"]].copy()
            part["board_code"] = label
            part["board_name"] = board_name
            part["trading_date"] = ctx.trade_date
            part["source"] = "sina"
            parts.append(part)

    if parts:
        combined = pd.concat(parts, ignore_index=True).drop_duplicates(["board_code", "code"])
        root = STD_ROOT if ctx.sample is None else STD_ROOT / "samples"
        out_path = root / "boards" / kind / f"day={ctx.trade_date.isoformat()}.parquet"
        if ctx.sample is None and out_path.exists():
            previous = pd.read_parquet(out_path)
            previous = previous[~previous["board_code"].isin(combined["board_code"])]
            combined = pd.concat([previous, combined], ignore_index=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(combined, out_path)
        ctx.detail["std_path"] = str(out_path)
        ctx.detail["board_count"] = int(combined["board_code"].nunique())
        ctx.detail["cons_rows"] = len(combined)


def run_industry(ctx) -> None:
    """行业板块清单（同花顺汇总 + 新浪行业成分）采集。"""
    ctx.item(
        "行业板块汇总（同花顺）", "ths", "stock_board_industry_summary_ths",
        lambda: _retry(ak.stock_board_industry_summary_ths),
    )
    _run_sina_boards(ctx, "industry", "新浪行业")


def run_concept(ctx) -> None:
    """概念板块清单（同花顺概念 + 新浪概念成分）采集。"""
    ctx.item(
        "概念板块清单（同花顺）", "ths", "stock_board_concept_name_ths",
        lambda: _retry(ak.stock_board_concept_name_ths),
    )
    _run_sina_boards(ctx, "concept", "概念")
