"""CSV 入口：保留原始字节与全部列，解析结果共用暂存与确认。"""
import csv
import hashlib
import io
from pathlib import Path

from .formats import FORMATS, identify_format
from .staging import stage_rows


def import_csv(path, account_id, statement_kind, format_id=None):
    content = Path(path).read_bytes()
    encodings = FORMATS[format_id or "generic"].encodings
    for encoding in encodings[:-1]:
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        encoding = encodings[-1]
        text = content.decode(encoding)
    reader = csv.DictReader(io.StringIO(text))
    detected = format_id or identify_format(reader.fieldnames or [])
    return stage_rows(account_id, list(reader), statement_kind, detected,
                      file_sha256=hashlib.sha256(content).hexdigest(),
                      raw_content=content, raw_name=Path(path).name, encoding=encoding)


def add_manual_rows(account_id, rows: list[dict]):
    """手工持仓与 CSV 共用 POSITION_SNAPSHOT 暂存模型。"""
    return stage_rows(account_id, rows, "POSITION_SNAPSHOT", "generic", source_kind="MANUAL")
