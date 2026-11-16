"""raw 层写入器 —— 严格照《本地数据库_设计草案》§2.1 落盘。

路径：data/raw/<source>/<dt=YYYY-MM-DD>/<utc_ts>_<sha256前8位>.<ext>
同目录同名 .meta.json。

只追加不修改。抓到什么就存什么：
- 有 HTTP 返回的（AKShare / 直接 requests）→ 存 HTTP 原始 body（未解析，最能重放）；
- 无 HTTP 返回的（如 mootdx 二进制协议）→ 存函数返回的 DataFrame CSV，并在 meta 里
  标 payload_kind=dataframe_csv（承认这不是原始字节，只是最接近的一层）。

dt 用 UTC 日期（与本目录里 utc_ts 同一时区），北京时间见 meta.requested_at_bj。
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

RAW_BASE = Path(r"G:/Claude/投资系统/数据/raw")

_EXT_BY_KIND = {
    "json": ".json",
    "xls": ".xls",
    "xlsx": ".xlsx",
    "csv": ".csv",
    "text": ".txt",
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def cst(dt: datetime) -> str:
    return dt.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def _guess_kind(content: bytes, content_type: str = "") -> str:
    ct = (content_type or "").lower()
    if "json" in ct:
        return "json"
    if "spreadsheet" in ct or "ms-excel" in ct or ct.endswith("xls"):
        return "xls"
    head = content[:200].lstrip()
    if head[:1] in (b"{", b"["):
        return "json"
    if head[:5] == b"<?xml" or head[:1] == b"<":
        return "text"
    if head[:4] == b"PK\x03\x04":  # xlsx / zip
        return "xlsx"
    return "bin"


class RawSession:
    """把 requests 的响应体顺手存下来；用法:

        with RawSession() as cap:
            df = ak.stock_zh_a_hist_min_em(...)
        recs = cap.save(source="akshare.stock_zh_a_hist_min_em", params={...},
                        row_count=len(df), status="ok")
    """

    def __init__(self, keep: int = 400, max_bytes_per_resp: int = 60 * 1024 * 1024):
        self.responses: list[dict[str, Any]] = []
        self.keep = keep
        self.max_bytes = max_bytes_per_resp
        self._orig = None
        self.requested_at = utc_now()

    def __enter__(self) -> "RawSession":
        self.requested_at = utc_now()
        self.responses = []
        orig = requests.Session.request
        self._orig = orig

        def patched(session_self, method, url, **kwargs):  # noqa: ANN001
            resp = orig(session_self, method, url, **kwargs)
            try:
                body = resp.content
                if len(self.responses) < self.keep and len(body) <= self.max_bytes:
                    self.responses.append(
                        {
                            "method": method,
                            "url": resp.url,
                            "http_status": resp.status_code,
                            "content_type": resp.headers.get("Content-Type", ""),
                            "content": body,
                        }
                    )
            except Exception:  # 记录原始返回本身不该影响取数，失败就不要这条
                pass
            return resp

        requests.Session.request = patched
        return self

    def __exit__(self, *exc) -> None:
        if self._orig is not None:
            requests.Session.request = self._orig
            self._orig = None

    # ---- 落盘 ----
    def save(
        self,
        *,
        source: str,
        params: dict | None = None,
        row_count: int | None = None,
        status: str = "ok",
        error: str | None = None,
        parser: str = "none/v0",
        df: pd.DataFrame | None = None,
        endpoint: str | None = None,
    ) -> list[dict]:
        fetched_at = utc_now()
        dt = self.requested_at.strftime("%Y-%m-%d")
        out_dir = RAW_BASE / source.split(".")[0] / f"dt={dt}"
        out_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict] = []

        items: list[tuple[bytes, str, str, int | None]] = []
        for r in self.responses:
            kind = _guess_kind(r["content"], r["content_type"])
            items.append((r["content"], _EXT_BY_KIND.get(kind, ".bin"), r["url"] or "", r["http_status"]))
        if not items:
            if df is None:
                items.append((b"", ".bin", endpoint or "", None))
            else:
                csv_bytes = df.to_csv(index=True).encode("utf-8")
                items.append((csv_bytes, ".csv", endpoint or "", None))

        for idx, (content, ext, url, http_status) in enumerate(items):
            sha = hashlib.sha256(content).hexdigest()
            ts = self.requested_at.strftime("%Y%m%dT%H%M%S%fZ")[:23].replace("T", "T")
            base = f"{ts}_{sha[:8]}"
            if idx:
                base = f"{base}_{idx:02d}"
            path = out_dir / f"{base}{ext}"
            n = 1
            while path.exists():  # 同毫秒同内容，不覆盖已有证据
                path = out_dir / f"{base}_{n}{ext}"
                n += 1
            path.write_bytes(content)
            payload_kind = "http_body" if self.responses else "dataframe_csv"
            meta = {
                "ingest_id": str(uuid.uuid4()),
                "source": source,
                "endpoint": url,
                "params": params or {},
                "requested_at": iso(self.requested_at),
                "requested_at_bj": cst(self.requested_at),
                "fetched_at": iso(fetched_at),
                "http_status": http_status,
                "bytes": len(content),
                "sha256": sha,
                "parser": parser,
                "row_count": row_count,
                "status": status,
                "error": error,
                "payload_kind": payload_kind,
                "captured_responses": len(self.responses),
                "rel_path": str(path.relative_to(RAW_BASE)).replace("\\", "/"),
            }
            meta_path = path.with_suffix(path.suffix + ".meta.json")
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            records.append({"path": str(path), "meta": meta})
        return records


def save_from_df(
    *,
    source: str,
    df: pd.DataFrame,
    params: dict | None = None,
    status: str = "ok",
    error: str | None = None,
    parser: str = "none/v0",
    requested_at: datetime | None = None,
) -> list[dict]:
    """没有 HTTP 返回的源（mootdx 等）用这个：把返回的 DataFrame 原样存 CSV。"""
    cap = RawSession()
    if requested_at is not None:
        cap.requested_at = requested_at
    records = cap.save(
        source=source,
        params=params,
        row_count=len(df),
        status=status,
        error=error,
        parser=parser,
        df=df,
    )
    return records


def latest_raw_files(source_prefix: str, limit: int = 5) -> list[Path]:
    """调试用：列最近落的 raw 文件。"""
    files: Iterable[Path] = sorted(RAW_BASE.glob(f"**/*"), key=lambda p: p.stat().st_mtime)
    out = [p for p in files if p.is_file() and not p.name.endswith(".meta.json")]
    out = [p for p in out if source_prefix in str(p)]
    return out[-limit:]
