"""标准数据文件整体替换写入：先写同目录临时文件，写完一次性替换原文件。

读的人要么看到旧的完整文件，要么看到新的完整文件；写到一半被中断（关机、进程被杀）
只留下临时文件，原文件不坏。Windows 上原文件正被别的进程读着时替换会被拒，
等读完再换（读一次不到一秒）。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _replace(tmp: Path, path: Path) -> None:
    for _ in range(120):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25)
    os.replace(tmp, path)


def write_parquet(data: pd.DataFrame | pa.Table, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    if isinstance(data, pa.Table):
        pq.write_table(data, tmp)
    else:
        data.to_parquet(tmp, index=False)
    _replace(tmp, path)
