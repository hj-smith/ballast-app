"""持仓截图本机 CPU OCR；两行布局、算术核对后送入导入暂存区。"""
import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from rapidocr_onnxruntime import RapidOCR

from invest.modules.data import lookup_by_name, universe
from .staging import BJ, _connect, _json, stage_rows

NUMBER = r"[+\-]?[\d,]+(?:\.\d+)?"
NUMERIC_FIELDS = ("market_value", "unrealized_pnl", "qty", "sellable_qty", "cost_price", "price")


@lru_cache(maxsize=1)
def _engine():
    return RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1,
                    det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False,
                    text_score=0.0)


def _clean(text):
    text = text.replace("−", "-").replace("，", ",")
    # 只修复千分位加两位小数的明确形状，不改三位小数价格。
    return re.sub(r"(\d)[.,](\d{3})[.,](\d{2})(?!\d)", r"\1,\2.\3", text)


def _lines(result):
    lines = []
    for box, text, score in sorted(result or [], key=lambda item: sum(p[1] for p in item[0]) / 4):
        y = sum(point[1] for point in box) / 4
        height = max(point[1] for point in box) - min(point[1] for point in box)
        if not lines or abs(y - lines[-1]["y"]) > height * 0.5:
            lines.append({"y": y, "cells": []})
        lines[-1]["cells"].append((min(point[0] for point in box), text, float(score)))
    return [(" ".join(_clean(cell[1]) for cell in sorted(line["cells"])),
             min(cell[2] for cell in line["cells"])) for line in lines]


def _parse(lines):
    rows = []
    for index, (text, top_score) in enumerate(lines):
        top = re.fullmatch(rf"(.+?)\s+({NUMBER})\s+({NUMBER})", text)
        if top is None or not re.search(r"[\u3400-\u9fffA-Za-z]", top[1]):
            continue
        name = top[1].strip()
        code = re.search(r"\s+(\d{6})$", name)
        if code:
            name = name[:code.start()].strip()
        bottom, bottom_score = lines[index + 1] if index + 1 < len(lines) else ("", 0.0)
        detail = re.fullmatch(rf"({NUMBER})\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})", bottom)
        numbers = [top[2], top[3], *(detail.groups() if detail else [None] * 4)]
        row = {key: None if value is None else str(Decimal(value.replace(",", "")))
               for key, value in zip(NUMERIC_FIELDS, numbers)}
        row.update(name=name, code=code[1] if code else None,
                   ocr_confidence=min(top_score, bottom_score) if detail else 0.0,
                   name_confidence=top_score, ocr_row=text + "\n" + bottom)
        rows.append(row)
    return rows


def _evaluate(raw, securities):
    values = {field: raw[field] for field in NUMERIC_FIELDS}
    complete = all(value is not None for value in values.values())
    checks = {"market_value": False, "unrealized_pnl": False, "quantity": False}
    if complete:
        market, pnl, qty, available, cost, price = (Decimal(values[field]) for field in NUMERIC_FIELDS)
        tolerance = Decimal("0.011") * abs(qty)
        checks = {"market_value": abs(market - qty * price) <= tolerance,
                  "unrealized_pnl": abs(pnl - (price - cost) * qty) <= tolerance,
                  "quantity": qty > 0 and qty == qty.to_integral_value()
                  and available == available.to_integral_value() and 0 <= available <= qty}
    confidence = min(raw["ocr_confidence"], 0.99 if all(checks.values()) else 0.64)
    candidates = lookup_by_name(raw["name"], datetime.now(BJ).date()) if not raw["code"] else []
    if raw["code"]:
        matches = securities[securities.code == raw["code"]]
    elif candidates:
        matches = securities[securities.security_id.isin(candidates)]
    else:
        compact = re.sub(r"\s+", "", raw["name"])
        matches = securities[securities.name.map(lambda name: re.sub(r"\s+", "", name)) == compact]
    ambiguous = len(candidates) > 1
    reason = "名称别名存在多个候选：" + ", ".join(candidates) if ambiguous else "主数据无唯一精确匹配"
    matched = matches.iloc[0] if not ambiguous and len(matches) == 1 and raw["name_confidence"] >= 0.7 else None
    values.update(name=raw["name"], code=raw["code"] if matched is None else matched["code"],
                  security_id=None if matched is None else matched["security_id"],
                  exchange=None if matched is None else matched["exchange"], confidence=confidence)
    states = {}
    for field in NUMERIC_FIELDS:
        certain = values[field] is not None and confidence >= 0.7
        states[field] = {"status": "CONFIRMED" if certain else "PENDING",
                         "confidence": confidence, "raw_text": raw[field],
                         "reason": "本机 OCR 与算术核对通过" if certain else "识别或算术一致性待核对",
                         "unit": "股/份" if field in ("qty", "sellable_qty") else "元"}
        if not certain:
            values[field] = None
        elif field in ("qty", "sellable_qty"):
            values[field] = int(Decimal(values[field]))
    for field in ("security_id", "code", "exchange", "name"):
        certain = raw["name_confidence"] >= 0.7 and (field == "name" or matched is not None)
        states[field] = {"status": "CONFIRMED" if certain else "PENDING",
                         "confidence": raw["name_confidence"] if certain else 0.0,
                         "reason": "原文名称/主数据唯一精确匹配" if certain else reason}
    for field, state in states.items():
        state["value"] = values[field]
    raw["arithmetic_checks"] = checks
    status = "CONFIRMED" if all(state["status"] == "CONFIRMED" for state in states.values()) else "PENDING"
    return values, states, status


def import_screenshots(paths: list[str], account_id) -> str:
    """每次调用生成一个暂存批次；多图合并预览，每张原图按 SHA256 去重。"""
    securities = universe(datetime.now(BJ).date(), instrument_types=("STOCK", "ETF"))
    materials, rows, seen = [], [], set()
    conn = _connect()
    for item in conn.execute("SELECT raw_fields FROM imports_row r JOIN imports_batch b USING(batch_id) "
                             "WHERE b.account_id=? AND b.source_kind='IMAGE'", (account_id,)):
        seen.add(json.loads(item[0])["image_sha256"])
    conn.close()
    for filename in paths:
        path = Path(filename)
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        started = perf_counter()
        result, _ = _engine()(content)
        elapsed = perf_counter() - started
        lines = _lines(result)
        text = "\n".join(line[0] for line in lines)
        print(f"本机 CPU 识别：{path.name}，耗时 {elapsed:.3f} 秒")
        materials.append({"name": path.name, "sha256": digest, "ocr_text": text,
                          "ocr_result": result, "elapsed_seconds": elapsed})
        parsed = _parse(lines)
        # 无法组成持仓行时也保留材料供人工核对。
        if not parsed:
            parsed = [{**dict.fromkeys(NUMERIC_FIELDS), "name": "", "code": None,
                       "ocr_confidence": 0.0, "name_confidence": 0.0, "ocr_row": text}]
        for raw in parsed:
            raw.update(image_sha256=digest, image_name=path.name, ocr_text=text,
                       elapsed_seconds=elapsed, duplicate_image=digest in seen)
            rows.append(raw)
        seen.add(digest)
    # 单图保留原图 hash；多图批次 hash 由有序原图 hash 列表生成。
    digest = materials[0]["sha256"] if len(materials) == 1 else hashlib.sha256(
        "\n".join(material["sha256"] for material in materials).encode()).hexdigest()
    batch = stage_rows(account_id, rows, "POSITION_SNAPSHOT", "generic", file_sha256=digest,
                       raw_name=", ".join(material["name"] for material in materials),
                       raw_content=_json(materials).encode("utf-8"), encoding="utf-8", source_kind="IMAGE")
    conn = _connect()
    with conn:
        stored = conn.execute("SELECT row_id FROM imports_row WHERE batch_id=? ORDER BY line_number", (batch,)).fetchall()
        duplicate_batch = conn.execute("SELECT status FROM imports_batch WHERE batch_id=?", (batch,)).fetchone()[0] == "DUPLICATE_FILE"
        for record, raw in zip(stored, rows):
            values, states, status = _evaluate(raw, securities)
            if duplicate_batch or raw["duplicate_image"]:
                status = "DUPLICATE"
            conn.execute("UPDATE imports_row SET raw_fields=?, normalized_fields=?, field_states=?, row_status=?, reason=? WHERE row_id=?",
                         (_json(raw), _json(values), _json(states), status,
                          "重复图片" if status == "DUPLICATE" else
                          states["security_id"]["reason"] if states["security_id"]["status"] == "PENDING" else None, record[0]))
    conn.close()
    return batch
