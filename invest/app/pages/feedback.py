"""一键反馈：网页右下角按钮和手机 App 都往这里交，收到后 webhook 唤醒掌门处理。

- 每条反馈一个文件夹 `数据/反馈/<时间>_<编号>/`：feedback.json + screenshot.png（有截图时）。
- `数据/反馈/反馈台账.json` 是总表：状态（新/处理中/已处理/要你决定）和处理结果，掌门处理完回写。
- webhook 地址放 `数据/反馈/webhook.txt`（不进仓库）。手机独立模式没有配对令牌也能交反馈，所以这个接口不要求登录。
"""
from __future__ import annotations

import base64
import json
import threading
import urllib.request
import uuid
from datetime import datetime

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from invest.app import kit
from invest.platform.runtime.paths import DATA_ROOT

router = APIRouter()
NAV = [dict(group='设置', title='反馈记录', path='/feedback', section='feedback', order=90,
            icon='<path d="M2.5 3.5h11v7h-6l-3 2.5v-2.5h-2z"/>')]
ROOT = DATA_ROOT / "反馈"
LEDGER = ROOT / "反馈台账.json"
STATUS_LABELS = {"new": "新反馈", "doing": "处理中", "done": "已处理", "ask": "要你决定"}
_lock = threading.Lock()


class FeedbackBody(BaseModel):
    text: str = ""
    source: str = "web"          # web / android / ios
    page: str = ""               # 网页地址或 App 页面名
    appVersion: str = ""
    mode: str = ""               # 手机：独立 / 高级（连电脑）
    device: str = ""
    screenshot: str = ""         # PNG/JPEG 的 base64，可带 data: 前缀
    context: dict = {}           # 最近的报错、页面状态等


def ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def _wake(item: dict) -> None:
    hook = ROOT / "webhook.txt"
    if not hook.exists():
        return
    data = json.dumps({"id": item["id"], "source": item["source"], "summary": item["text"][:200],
                       "folder": item["folder"]}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(hook.read_text(encoding="utf-8").strip(), data=data, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "Ballast-Feedback/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            item["woke"] = resp.status
    except Exception as exc:  # 唤醒失败不影响反馈入账，台账里记下原因，心跳时补看
        item["woke"] = f"失败：{exc}"
    with _lock:
        rows = ledger()
        for row in rows:
            if row["id"] == item["id"]:
                row["woke"] = item["woke"]
        LEDGER.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


@router.post("/api/feedback")
def submit(body: FeedbackBody, request: Request):
    now = datetime.now(kit.BJ)
    fid = now.strftime("%m%d%H%M") + "-" + uuid.uuid4().hex[:4]
    folder = ROOT / f"{now:%Y%m%d_%H%M%S}_{fid}"
    folder.mkdir(parents=True, exist_ok=True)
    shot = ""
    if body.screenshot:
        raw = body.screenshot.split(",", 1)[-1]
        shot = "screenshot.jpg" if body.screenshot.startswith("data:image/jpeg") else "screenshot.png"
        (folder / shot).write_bytes(base64.b64decode(raw))
    record = body.model_dump(exclude={"screenshot"})
    record.update(id=fid, at=now.strftime("%Y-%m-%d %H:%M:%S"), screenshot=shot,
                  ua=request.headers.get("user-agent", ""))
    (folder / "feedback.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    item = {"id": fid, "at": record["at"], "source": body.source, "page": body.page, "text": body.text,
            "appVersion": body.appVersion, "folder": folder.name, "screenshot": bool(shot),
            "status": "new", "result": "", "woke": ""}
    with _lock:
        rows = ledger()
        rows.insert(0, item)
        LEDGER.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    threading.Thread(target=_wake, args=(item,), daemon=True).start()
    return {"id": fid, "status": "new", "message": "收到，已通知掌门处理"}


@router.get("/api/feedback/{fid}")
def status(fid: str):
    row = next((r for r in ledger() if r["id"] == fid), None)
    return row or {"id": fid, "status": "unknown"}


@router.get("/api/feedback")
def recent(limit: int = 30):
    return [{k: r[k] for k in ("id", "at", "source", "text", "status", "result")} for r in ledger()[:limit]]


@router.get("/feedback/shot/{folder}")
def screenshot(folder: str):
    path = next((ROOT / folder).glob("screenshot.*"))
    return FileResponse(path)


@router.get("/feedback", response_class=HTMLResponse)
def feedback_page(request: Request, account: str = ""):
    return kit.page(request, "feedback.html", account, rows=ledger(),
                    STATUS=STATUS_LABELS)
