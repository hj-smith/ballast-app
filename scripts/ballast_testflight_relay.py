"""拉取 Ballast（iPhone TestFlight）最新截图/崩溃反馈，入账本地反馈台账并 POST 到 T3 Webhook 自动唤醒掌门。

计划任务 `Ballast TestFlight 反馈转交` 每 2 分钟运行一次：
    C:\\Python314\\pythonw.exe -X utf8 -B "N:\\投资系统\\系统\\scripts\\ballast_testflight_relay.py"
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, r"N:\Claude\知行交接\工具")
import 苹果后台  # noqa: E402

APP_ID = "6844508533"
FEEDBACK_ROOT = Path(r"N:\投资系统\数据\反馈")
TF_DIR = FEEDBACK_ROOT / "TestFlight"
STATE_PATH = TF_DIR / "已转交.json"
LEDGER_PATH = FEEDBACK_ROOT / "反馈台账.json"
WEBHOOK_PATH = FEEDBACK_ROOT / "webhook.txt"
BJ = timezone(timedelta(hours=8))


def _load_seen() -> set[str]:
    if not STATE_PATH.is_file():
        return set()
    return set(json.loads(STATE_PATH.read_text(encoding="utf-8")))


def _save_seen(seen: set[str]) -> None:
    TF_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(sorted(seen), ensure_ascii=False, indent=2), encoding="utf-8")


def _load_ledger() -> list[dict]:
    if not LEDGER_PATH.is_file():
        return []
    return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))


def _save_ledger(rows: list[dict]) -> None:
    FEEDBACK_ROOT.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def _fetch_items(kind: str) -> list[tuple[str, dict]]:
    endpoint = (
        f"/v1/apps/{APP_ID}/betaFeedbackScreenshotSubmissions?limit=20&sort=-createdDate"
        if kind == "screenshot"
        else f"/v1/apps/{APP_ID}/betaFeedbackCrashSubmissions?limit=20&sort=-createdDate"
    )
    resp = 苹果后台.call("GET", endpoint)
    return [(kind, item) for item in reversed(resp.get("data") or [])]


def _post_webhook(payload: dict) -> int | str:
    if not WEBHOOK_PATH.is_file():
        return "未配置 webhook.txt"
    url = WEBHOOK_PATH.read_text(encoding="utf-8").strip()
    if not url:
        return "webhook.txt 为空"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "Ballast-TestFlight-Relay/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return resp.status
    except Exception as exc:
        return f"失败：{exc}"


def sync_once(*, wake: bool = True, default_status: str = "new", default_result: str = "") -> int:
    seen = _load_seen()
    items = _fetch_items("screenshot") + _fetch_items("crash")
    forwarded = 0
    for kind, item in items:
        tf_id = item["id"]
        if tf_id in seen:
            continue
        attrs = item.get("attributes") or {}
        when = datetime.fromisoformat(attrs["createdDate"].replace("Z", "+00:00")).astimezone(BJ)
        short_id = f"tf-{tf_id[:8]}"
        folder_name = f"{when:%Y%m%d_%H%M%S}_{short_id}"
        folder = FEEDBACK_ROOT / folder_name
        folder.mkdir(parents=True, exist_ok=True)

        shots: list[str] = []
        for idx, s in enumerate(attrs.get("screenshots") or []):
            url = (
                s["url"]
                .replace("{w}", str(s.get("width", 1320)))
                .replace("{h}", str(s.get("height", 2868)))
                .replace("{f}", "png")
            )
            fname = "screenshot.png" if idx == 0 else f"screenshot_{idx}.png"
            out_path = folder / fname
            urllib.request.urlretrieve(url, out_path)
            shots.append(str(out_path))

        comment = (attrs.get("comment") or "").strip()
        if not comment:
            comment = "（TestFlight 崩溃反馈，无附言）" if kind == "crash" else "（TestFlight 截图反馈，无附言）"
        device = f"{attrs.get('deviceModel') or 'iPhone'} · iOS {attrs.get('osVersion') or ''}".strip(" ·")
        app_ver = str(attrs.get("appPlatform") or "IOS")

        record = {
            "id": short_id,
            "testflight_id": tf_id,
            "kind": kind,
            "at": when.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "ios-testflight",
            "page": f"TestFlight ({kind})",
            "text": comment,
            "appVersion": app_ver,
            "mode": "TestFlight",
            "device": device,
            "screenshot": "screenshot.png" if shots else "",
            "screenshots": shots,
            "attributes": attrs,
        }
        (folder / "feedback.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        woke: int | str = "skipped"
        if wake:
            woke = _post_webhook({
                "id": tf_id,
                "short_id": short_id,
                "source": "ios-testflight",
                "kind": kind,
                "when_bj": record["at"],
                "device": device,
                "summary": comment[:240],
                "folder": folder_name,
                "screenshots": shots,
            })

        rows = _load_ledger()
        if not any(r.get("id") == short_id for r in rows):
            rows.insert(0, {
                "id": short_id,
                "at": record["at"],
                "source": "ios-testflight",
                "page": record["page"],
                "text": comment,
                "appVersion": app_ver,
                "folder": folder_name,
                "screenshot": bool(shots),
                "status": default_status,
                "result": default_result,
                "woke": woke,
            })
            _save_ledger(rows)

        seen.add(tf_id)
        _save_seen(seen)
        forwarded += 1
        print(f"[{record['at']}] 已入账 {short_id} ({kind}) woke={woke}: {comment[:60]}")
    return forwarded


def main() -> int:
    parser = argparse.ArgumentParser(description="Ballast TestFlight 反馈自动转发至 T3 Webhook")
    parser.add_argument("--seed-only", action="store_true", help="仅补录历史未转交条目至本地台账与已转交清单，不重复唤醒 webhook")
    args = parser.parse_args()
    if args.seed_only:
        sync_once(wake=False, default_status="doing", default_result="补录历史 TestFlight 反馈，掌门已介入处理")
    else:
        sync_once(wake=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
