"""持仓、成交文件入口：保留原始字节与全部列，解析结果共用暂存与确认。

能读：csv / txt（逗号、制表符、分号都行，表头前的说明行自动跳过）、xlsx；
券商常给的 ".xls" 多半其实是制表符文本，按文本读；真正的老式二进制 xls 请另存为 xlsx。
"""
import csv
import hashlib
import io
from pathlib import Path

import pandas as pd

from .formats import COMMON, FORMATS, identify_format
from .staging import stage_rows

OLE2 = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
CODE_HEADERS = set(COMMON["code"])
NAME_HEADERS = set(COMMON["name"])
DETAILS = {alias for field, aliases in COMMON.items() if field not in ("code", "name") for alias in aliases}


def _is_header(cells):
    headers = {str(cell).strip() for cell in cells if cell is not None}
    return bool(headers & CODE_HEADERS or (headers & NAME_HEADERS and headers & DETAILS))


def _cell(value):
    # 同花顺/通达信导出常把代码写成 ="600036" 防止 Excel 去掉前导 0。
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith('="') and text.endswith('"'):
        text = text[2:-1]
    return text


def _text_rows(content, encodings):
    for encoding in encodings[:-1]:
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        encoding = encodings[-1]
        text = content.decode(encoding)
    lines = text.splitlines()
    start, delimiter = next(
        ((i, delimiter) for i, line in enumerate(lines) for delimiter in ",\t;"
         if line.strip() and _is_header(next(csv.reader([line], delimiter=delimiter)))),
        (0, max(",\t;", key=lambda d: lines[0].count(d)) if lines else ","),
    )
    body = "\n".join(lines[start:])
    reader = csv.DictReader(io.StringIO(body), delimiter=delimiter)
    headers = [(name or "").strip() for name in reader.fieldnames or []]
    rows = [{(key or "").strip(): _cell(value) for key, value in row.items()} for row in reader]
    return headers, rows, encoding


def import_csv(path, account_id, statement_kind, format_id=None):
    path = Path(path)
    content = path.read_bytes()
    if content[:8] == OLE2:
        raise ValueError(f"{path.name} 是老式二进制 xls，请在券商软件或 Excel 里另存为 xlsx 或 csv 再导入")
    if content[:4] == b"PK\x03\x04":
        sheet = pd.read_excel(io.BytesIO(content), dtype=str, header=None)
        sheet = sheet.astype(object).where(sheet.notna(), None)
        start = next((i for i, row in sheet.iterrows() if _is_header(row)), 0)
        headers = [str(cell).strip() if cell is not None else "" for cell in sheet.iloc[start]]
        rows = [{header: _cell(cell) for header, cell in zip(headers, row) if header}
                for _, row in sheet.iloc[start + 1:].iterrows() if any(cell is not None for cell in row)]
        encoding = None
    else:
        headers, rows, encoding = _text_rows(content, FORMATS[format_id or "generic"].encodings)
    detected = format_id or identify_format(headers)
    return stage_rows(account_id, rows, statement_kind, detected,
                      file_sha256=hashlib.sha256(content).hexdigest(),
                      raw_content=content, raw_name=path.name, encoding=encoding)


def add_manual_rows(account_id, rows: list[dict]):
    """手工持仓与 CSV 共用 POSITION_SNAPSHOT 暂存模型。"""
    return stage_rows(account_id, rows, "POSITION_SNAPSHOT", "generic", source_kind="MANUAL")
