"""最小 raw 写入：把 SDK 返回的表原样落盘。

依据《冲突裁决_v0.1》C08：AKShare 等 SDK 返回的表记 level="SDK_FRAME"，
不是 HTTP 原文，不与 HTTP_BYTES、FILE 混称。

落盘位置：`数据/raw/<source>/<endpoint>/dt=<北京日期>/<时分秒>.parquet`，
旁边同名 `.json` 记 endpoint、params、level、fetched_at（UTC）、行数。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from invest.platform.runtime.paths import RAW_ROOT

BJ = timezone(timedelta(hours=8))


def write_sdk_frame(source: str, endpoint: str, params: dict, df: pd.DataFrame) -> Path:
    """写一份 SDK 返回表，返回 Parquet 路径。"""
    fetched_at = datetime.now(timezone.utc)
    folder = RAW_ROOT / source / endpoint / f"dt={fetched_at.astimezone(BJ):%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{fetched_at.astimezone(BJ):%H%M%S}.parquet"
    df.to_parquet(path, index=False)
    meta = {
        "endpoint": endpoint,
        "params": params,
        "level": "SDK_FRAME",
        "fetched_at": fetched_at.isoformat(),
        "rows": int(len(df)),
    }
    path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path
