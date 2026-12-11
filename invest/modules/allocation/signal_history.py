"""按首次可见时刻保存独立版本，日期查询使用北京时间收盘截止点。"""
import hashlib
import json
import logging
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

BJ = timezone(timedelta(hours=8))


class SignalUnavailable(ValueError):
    pass


def cutoff_at(day: date | None) -> datetime:
    now = datetime.now(BJ)
    return min(now, datetime.combine(day, time(15), tzinfo=BJ)) if day else now


def write_json(path: Path, doc: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as output:
        json.dump(doc, output, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        os.replace(output.name, path)
    finally:
        Path(output.name).unlink(missing_ok=True)


def _current(path):
    with path.open("rb") as source:
        doc = json.load(source)
        recorded = datetime.fromtimestamp(os.fstat(source.fileno()).st_mtime, timezone.utc)
    doc["recorded_at_utc"] = recorded.isoformat()
    return doc


def _available(doc):
    times = []
    for key in ("generated_at_utc", "recorded_at_utc"):
        if doc.get(key):
            instant = datetime.fromisoformat(doc[key])
            times.append(instant if instant.tzinfo else instant.replace(tzinfo=timezone.utc))
    return max(times) if times else None


def snapshot_visible(doc, day):
    cutoff = cutoff_at(day)
    dates = [doc[key] for key in ("rebal_date", "as_of", "as_of_rebal_date") if doc.get(key)]
    available = _available(doc)
    return bool(available and available <= cutoff and dates and
                all(date.fromisoformat(str(value)[:10]) <= cutoff.date() for value in dates))


def _folder(path):
    return path.parent / "signal_history" / path.stem


def archive_current(path):
    if not path.is_file():
        return
    doc = _current(path)
    stamp = _available(doc).astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    digest = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]
    history = _folder(path) / f"{stamp}_{digest}.json"
    if not history.exists():
        write_json(history, doc)


def save_snapshot(path, doc):
    archive_current(path)
    write_json(path, {**doc, "generated_at_utc": datetime.now(timezone.utc).isoformat()})
    archive_current(path)


def snapshot_as_of(path, day):
    if path.is_file():
        doc = _current(path)
        if snapshot_visible(doc, day):
            return doc
    if day:
        for version in sorted(_folder(path).glob("*.json"), reverse=True):
            try:
                doc = json.loads(version.read_text("utf8"))
                if snapshot_visible(doc, day):
                    return doc
            except (ValueError, OSError):
                logging.exception("无法核对历史名单 %s", version)
    return None
