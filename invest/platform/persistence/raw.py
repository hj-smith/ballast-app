"""原始层只追加写入：UTC 时间戳、内容 SHA256 与同名 meta。"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from invest.platform.runtime.paths import RAW_ROOT


def _write(source: str, endpoint: str, params: dict, content: bytes, ext: str,
           level: str, requested_at: datetime, row_count: int | None,
           http_status: int | None = None) -> Path:
    fetched_at = datetime.now(timezone.utc)
    sha = hashlib.sha256(content).hexdigest()
    folder = RAW_ROOT / source / endpoint / f"dt={fetched_at:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{fetched_at:%Y%m%dT%H%M%S%fZ}_{sha[:8]}.{ext}"
    path.write_bytes(content)
    meta = {
        "ingest_id": str(uuid4()), "source": source,
        "endpoint": params.get("url", endpoint) if level == "HTTP_BYTES" else endpoint,
        "dataset": endpoint, "params": params, "level": level,
        "requested_at": requested_at.isoformat(), "fetched_at": fetched_at.isoformat(),
        "http_status": http_status, "bytes": len(content), "sha256": sha,
        "parser": f"{source}.{endpoint}/v1", "row_count": row_count, "rows": row_count,
        "status": "ok" if http_status is None or http_status < 400 else "error",
    }
    path.with_suffix(path.suffix + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def write_sdk_frame(source: str, endpoint: str, params: dict, df: pd.DataFrame) -> Path:
    """保留 SDK_FRAME 层级；签名与旧调用一致，原始表不改列、不换单位。"""
    requested_at = datetime.now(timezone.utc)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return _write(source, endpoint, params, buf.getvalue(), "parquet", "SDK_FRAME",
                  requested_at, len(df))


def write_http_bytes(source: str, dataset: str, url: str, params: dict,
                     content: bytes, requested_at: datetime, http_status: int) -> Path:
    """HTTP 原文与 SDK 表分别标注；URL 写进元数据，dataset 决定目录。"""
    return _write(source, dataset, {"url": url, **params}, content, "bin", "HTTP_BYTES",
                  requested_at, None, http_status)
