"""外部 CLI 执行器公共基础设施（参考 Praxis cli-sessions.ts / process-tree.ts / auth-env.ts）。

提供：
1. `clean_cli_env()`：剥离宿主隔离环境变量，由用户独立登录的官方 CLI 自行鉴权；
2. `stop_process_tree()`：Windows 使用 `taskkill /T /F` 彻底清理进程树，防止孤儿 CLI 进程泄漏；
3. `CliSessionStore`：线程安全的 `--resume` 会话游标存储，按 `(provider, key)` + 配置指纹 + 消息前缀哈希匹配，
   实现多轮追问增量续接；若底层 CLI 会话已过期自动回退冷启动重建。
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_STRIP_ENV_PREFIXES = ("ANTIGRAVITY_", "AGY_", "T3_", "T3CODE_", "SSH_", "CLAUDE_CODE_")
_STRIP_ENV_EXACT = {
    "GEMINI_HOME",
    "LH_DESKTOP_API_SECRET",
    "LH_DESKTOP_SERVER",
    "ELECTRON_RUN_AS_NODE",
    "DSH_PERMISSION_MODE",
    "CLAUDE_AGENT_SDK_VERSION",
    "CLAUDECODE",
}


def clean_cli_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env.keys()):
        if k in _STRIP_ENV_EXACT or any(k.startswith(pfx) for pfx in _STRIP_ENV_PREFIXES):
            env.pop(k, None)
    return env


def creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def stop_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None or not proc.pid:
        return
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot") or r"C:\Windows"
        taskkill = str(Path(system_root) / "System32" / "taskkill.exe")
        try:
            subprocess.run(
                [taskkill, "/T", "/F", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=creation_flags(),
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass


def _short_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def hash_cli_config(model: str, system_prompt: str, tools: list[dict[str, Any]] | None = None, extra: Any = None) -> str:
    tool_brief = []
    for t in tools or []:
        fn = t.get("function") or {}
        tool_brief.append({
            "name": fn.get("name"),
            "description": fn.get("description"),
            "parameters": fn.get("parameters"),
        })
    return _short_hash({"model": model, "system": system_prompt, "tools": tool_brief, "extra": extra})


def hash_conversation_messages(messages: list[dict[str, Any]]) -> list[str]:
    hashes: list[str] = []
    for m in messages:
        role = str(m.get("role") or "user")
        if role == "system":
            continue
        hashes.append(_short_hash({"role": role, "content": m.get("content")}))
    return hashes


@dataclass
class CliSessionEntry:
    provider: str
    key: str
    cli_session_id: str
    model: str
    config_hash: str
    message_hashes: list[str]
    updated_at: float


@dataclass
class CliSessionMatch:
    cli_session_id: str
    synced_count: int


class CliSessionStore:
    """进程内线程安全的 CLI 会话游标存储（对齐 Praxis `CliSessionStore`）。"""

    def __init__(self, max_entries: int = 128) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], CliSessionEntry] = {}
        self._max_entries = max_entries

    def get(self, provider: str, key: str) -> CliSessionEntry | None:
        with self._lock:
            return self._entries.get((provider, key))

    def set(self, entry: CliSessionEntry) -> None:
        with self._lock:
            self._entries[(entry.provider, entry.key)] = entry
            if len(self._entries) > self._max_entries:
                oldest = min(self._entries.items(), key=lambda item: item[1].updated_at)[0]
                self._entries.pop(oldest, None)

    def delete(self, provider: str, key: str) -> None:
        with self._lock:
            self._entries.pop((provider, key), None)

    def match(
        self,
        provider: str,
        key: str | None,
        model: str,
        config_hash: str,
        message_hashes: list[str],
    ) -> CliSessionMatch | None:
        if not key:
            return None
        entry = self.get(provider, key)
        if entry is None:
            return None
        if entry.model != model or entry.config_hash != config_hash:
            return None
        if not entry.message_hashes or len(message_hashes) <= len(entry.message_hashes):
            return None
        if message_hashes[: len(entry.message_hashes)] != entry.message_hashes:
            return None
        return CliSessionMatch(cli_session_id=entry.cli_session_id, synced_count=len(entry.message_hashes))


DEFAULT_SESSION_STORE = CliSessionStore()


def is_session_lost_error(detail: str) -> bool:
    import re
    return bool(re.search(
        r"(?:conversation|session)(?:\s+id)?(?:\s+['\"][^'\"]+['\"]|\s+[\w-]+)?\s+(?:was\s+)?(?:not found|does not exist|expired)",
        detail or "",
        re.I,
    ))


def now_ts() -> float:
    return time.time()
