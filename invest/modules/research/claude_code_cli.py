"""Claude Code 官方外部执行器（对齐 Praxis `learnharness/src/agent/claude-code/` 实现）。

严格调用本机官方 `claude.exe`：
- `--input-format stream-json --output-format stream-json --verbose --include-partial-messages`
- `--tools "" --strict-mcp-config --mcp-config <file> --setting-sources user --disable-slash-commands --permission-prompts none`
- 通过本地 `McpToolBridge` 在单进程内原生调用 Ballast 投研工具，并支持 `--resume` 增量续接与流式 `text_delta`。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from time import perf_counter
from typing import Any

from invest.modules.research.cli_sessions import (
    DEFAULT_SESSION_STORE,
    CliSessionEntry,
    clean_cli_env,
    creation_flags,
    hash_cli_config,
    hash_conversation_messages,
    is_session_lost_error,
    now_ts,
    stop_process_tree,
)
from invest.modules.research.mcp_tool_bridge import (
    EventCallback,
    McpToolBridge,
    ToolExecutor,
)

CLAUDE_CODE_CATALOG: list[dict[str, Any]] = [
    {"id": "claude-opus-5-5", "label": "Claude Opus 5.5（官方 Claude Code CLI）", "context": 200_000,
     "limit_output": 32768, "levels": ["low", "medium", "high", "max"], "reasoning": True},
    {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5（官方 Claude Code CLI）", "context": 200_000,
     "limit_output": 32768, "levels": ["low", "medium", "high"], "reasoning": True},
    {"id": "claude-haiku-4-5", "label": "Claude Haiku 4.5（官方 Claude Code 轻量）", "context": 200_000,
     "limit_output": 16384, "levels": ["low", "medium", "high"], "reasoning": True},
]

_AUTH_ERR_RE = re.compile(r"authentication_failed|not logged in|please login|invalid api key|unauthorized", re.I)


class ClaudeCodeCliError(RuntimeError):
    """官方 Claude Code CLI 异常；retryable=True 时自动触发全局备用通道降级。"""

    def __init__(self, message: str, *, code: str = "cli_error", retryable: bool = True):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def resolve_binary() -> str | None:
    override = (os.environ.get("BALLAST_CLAUDE_BIN") or "").strip()
    if override and Path(override).is_file():
        return override
    home = Path.home()
    for cand in (home / ".local" / "bin" / "claude.exe", home / ".local" / "bin" / "claude"):
        if cand.is_file():
            return str(cand)
    found = shutil.which("claude")
    return found if found and Path(found).is_file() else None


def inspect_installation(timeout: int = 10) -> dict[str, Any]:
    binary = resolve_binary()
    if not binary:
        return {
            "ok": False, "state": "not-found", "binary": None, "models": [],
            "error": "未找到官方 Claude Code CLI（claude.exe），请先安装 Claude Code。",
        }
    t0 = perf_counter()
    try:
        proc = subprocess.run(
            [binary, "--version"],
            cwd=tempfile.gettempdir(),
            env=clean_cli_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creation_flags(),
        )
    except Exception as exc:
        return {
            "ok": False, "state": "check-failed", "binary": binary, "models": [],
            "latency_ms": int((perf_counter() - t0) * 1000),
            "error": f"检测 Claude Code CLI 失败：{exc}",
        }
    latency_ms = int((perf_counter() - t0) * 1000)
    ver = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode == 0 and ver:
        return {
            "ok": True, "state": "ready", "binary": binary,
            "models": CLAUDE_CODE_CATALOG, "model_count": len(CLAUDE_CODE_CATALOG),
            "latency_ms": latency_ms, "note": f"官方 Claude Code CLI 已就绪（{ver}）",
        }
    return {
        "ok": False, "state": "check-failed", "binary": binary, "models": [],
        "latency_ms": latency_ms, "error": ver or f"claude --version 退出码 {proc.returncode}",
    }


def list_models() -> list[dict[str, Any]]:
    return [dict(m) for m in CLAUDE_CODE_CATALOG]


def _split_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    sys_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            txt = m.get("content")
            if isinstance(txt, str) and txt.strip():
                sys_parts.append(txt.strip())
        else:
            rest.append(m)
    return "\n\n".join(sys_parts), rest


def _format_user_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    t = str(part.get("text") or "").strip()
                    if t:
                        blocks.append({"type": "text", "text": f"[{role}]\n{t}" if role != "user" else t})
                elif part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if url.startswith("data:"):
                        header, _, b64 = url.partition(",")
                        mime = header[5:].split(";")[0].strip().lower() if header.startswith("data:") else "image/jpeg"
                        blocks.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": mime, "data": b64},
                        })
        else:
            t = str(content or "").strip()
            if t:
                prefix = "[助手]\n" if role == "assistant" else (f"[工具 {m.get('name') or ''}]\n" if role == "tool" else "")
                blocks.append({"type": "text", "text": prefix + t})
    return blocks or [{"type": "text", "text": "请回答。"}]


def post_chat(
    p: dict[str, Any],
    model: str,
    messages: list[dict[str, Any]],
    *,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 4000,
    opts: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    executor: ToolExecutor | None = None,
    session_key: str | None = None,
    on_event: EventCallback | None = None,
) -> dict[str, Any]:
    binary = resolve_binary()
    if not binary:
        raise ClaudeCodeCliError("未安装官方 Claude Code CLI（claude.exe）", code="not_found", retryable=True)

    opts = opts or {}
    timeout = int(opts.get("timeout") or p.get("default_timeout") or 240)
    effort = str(opts.get("reasoning") or "medium").strip().lower()
    if effort not in ("low", "medium", "high", "max"):
        effort = "medium"
    use_mcp = bool(tools and executor is not None and opts.get("tools_enabled", True) and json_schema is None)

    system_prompt, non_system = _split_messages(messages)
    if json_schema is not None:
        system_prompt += "\n\n只输出一个严格符合以下 JSON Schema 的 JSON 对象，不要输出其他任何说明文字：\n" + json.dumps(json_schema, ensure_ascii=False)

    config_hash = hash_cli_config(model, system_prompt, tools if use_mcp else None, extra={"schema": bool(json_schema)})
    msg_hashes = hash_conversation_messages(messages)
    can_resume = bool(session_key and json_schema is None)
    matched = DEFAULT_SESSION_STORE.match("claude-code", session_key, model, config_hash, msg_hashes) if can_resume else None

    def _run_once(resume_id: str | None, synced_count: int) -> dict[str, Any]:
        bridge: McpToolBridge | None = None
        proc: subprocess.Popen[str] | None = None
        stderr_lines: list[str] = []
        started = perf_counter()

        def _emit(ev: dict[str, Any]) -> None:
            if on_event is not None:
                try:
                    on_event(ev)
                except Exception:
                    pass

        with tempfile.TemporaryDirectory(prefix="ballast-claude-", ignore_cleanup_errors=True) as td:
            tmp = Path(td)
            sys_file = tmp / "system.txt"
            sys_file.write_text(system_prompt or "你是 Ballast 个人投资研究助手，用简体中文回答。", encoding="utf-8")
            mcp_file = tmp / "mcp.json"
            allowed_tools: list[str] = []
            try:
                if use_mcp:
                    bridge = McpToolBridge(
                        tools or [],
                        executor,  # type: ignore[arg-type]
                        client="claude-code",
                        on_event=on_event,
                    ).start()
                    mcp_file.write_text(bridge.mcp_config_json(), encoding="utf-8")
                    allowed_tools = bridge.allowed_tools
                else:
                    mcp_file.write_text('{"mcpServers":{}}', encoding="utf-8")

                settings_json = json.dumps({
                    "disableAllHooks": True,
                    "outputStyle": "default",
                    "env": {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"},
                })
                args = [
                    binary,
                    "-p",
                    "--input-format", "stream-json",
                    "--output-format", "stream-json",
                    "--verbose",
                    "--include-partial-messages",
                    "--model", model,
                    "--effort", effort,
                    "--system-prompt-file", str(sys_file),
                    "--tools", "",
                    "--strict-mcp-config",
                    "--mcp-config", str(mcp_file),
                    "--setting-sources", "user",
                    "--settings", settings_json,
                    "--disable-slash-commands",
                    "--permission-prompts", "none",
                ]
                if not can_resume and not resume_id:
                    args.append("--no-session-persistence")
                if resume_id:
                    args.extend(["--resume", resume_id])
                if allowed_tools:
                    args.extend(["--allowedTools", ",".join(allowed_tools)])

                target_msgs = non_system[synced_count:] if resume_id else non_system
                frame = json.dumps({
                    "type": "user",
                    "message": {"role": "user", "content": _format_user_content(target_msgs)},
                }, ensure_ascii=False) + "\n"

                proc = subprocess.Popen(
                    args,
                    cwd=str(tmp),
                    env=clean_cli_env(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=creation_flags(),
                )
                err_thread = threading.Thread(target=lambda: stderr_lines.extend(proc.stderr or []), daemon=True)
                err_thread.start()
                timed_out = threading.Event()
                watchdog = threading.Timer(timeout + 15, lambda: (timed_out.set(), stop_process_tree(proc)))
                watchdog.daemon = True
                watchdog.start()

                cli_session_id = resume_id or ""
                text_chunks: list[str] = []
                result_text = ""
                in_tok = out_tok = 0
                is_err = False
                err_msg = ""

                pipe_error: OSError | None = None
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(frame)
                    proc.stdin.flush()
                    proc.stdin.close()
                    for raw in proc.stdout:
                        s = raw.strip()
                        if not s:
                            continue
                        try:
                            obj = json.loads(s)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        otype = obj.get("type")
                        if obj.get("session_id"):
                            cli_session_id = str(obj["session_id"])
                        if otype == "stream_event":
                            ev = obj.get("event") or {}
                            if ev.get("type") == "content_block_delta":
                                delta = ev.get("delta") or {}
                                if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                                    text_chunks.append(delta["text"])
                                    _emit({"type": "text_delta", "delta": delta["text"]})
                        elif otype == "result":
                            is_err = bool(obj.get("is_error"))
                            result_text = str(obj.get("result") or "")
                            usage = obj.get("usage") or {}
                            in_tok = int(usage.get("input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0)
                            out_tok = int(usage.get("output_tokens") or 0)
                            if is_err:
                                err_msg = result_text or str(obj.get("error") or "Claude Code CLI error")
                    proc.wait(timeout=10)
                except OSError as exc:
                    pipe_error = exc
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        stop_process_tree(proc)
                finally:
                    watchdog.cancel()
                    err_thread.join(timeout=2.0)

                elapsed = perf_counter() - started
                stderr_txt = "".join(stderr_lines).strip()
                if timed_out.is_set():
                    raise ClaudeCodeCliError(f"Claude Code CLI 超时（>{timeout}s）", code="timeout", retryable=True)
                if pipe_error is not None:
                    detail = stderr_txt or f"子进程退出码 {proc.returncode}"
                    raise ClaudeCodeCliError(
                        f"Claude Code CLI 管道断开（{pipe_error}）：{detail}",
                        code="broken_pipe",
                        retryable=True,
                    ) from pipe_error
                combined_err = f"{err_msg}\n{stderr_txt}".strip()
                if _AUTH_ERR_RE.search(combined_err):
                    raise ClaudeCodeCliError("官方 Claude Code CLI 尚未登录或鉴权失败", code="not_signed_in", retryable=True)
                if proc.returncode != 0 or is_err:
                    raise ClaudeCodeCliError(combined_err or f"Claude Code CLI 退出码 {proc.returncode}", code="exec_failed", retryable=True)

                content = result_text or "".join(text_chunks)
                tool_trace = list(bridge.tool_trace) if bridge is not None else []
                return {
                    "content": content,
                    "tool_calls": [],
                    "tool_trace": tool_trace,
                    "rounds": 1 + len(tool_trace),
                    "cli_session_id": cli_session_id,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "reasoning_tokens": None,
                    "actual_model": f"claude-code/{model}",
                    "finish_reason": "stop",
                    "elapsed_seconds": elapsed,
                }
            finally:
                stop_process_tree(proc)
                if bridge is not None:
                    bridge.close()

    resumed_used = False
    try:
        if matched is not None:
            resumed_used = True
            res = _run_once(matched.cli_session_id, matched.synced_count)
        else:
            res = _run_once(None, 0)
    except ClaudeCodeCliError as exc:
        if resumed_used and session_key and is_session_lost_error(str(exc)):
            DEFAULT_SESSION_STORE.delete("claude-code", session_key)
            resumed_used = False
            res = _run_once(None, 0)
        else:
            raise

    if can_resume and session_key and res.get("cli_session_id") and res.get("content"):
        next_hashes = msg_hashes + hash_conversation_messages([{"role": "assistant", "content": res["content"]}])
        DEFAULT_SESSION_STORE.set(CliSessionEntry(
            provider="claude-code",
            key=session_key,
            cli_session_id=res["cli_session_id"],
            model=model,
            config_hash=config_hash,
            message_hashes=next_hashes,
            updated_at=now_ts(),
        ))

    return {
        "content": res["content"],
        "tool_calls": [],
        "tool_trace": res["tool_trace"],
        "rounds": res["rounds"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        "reasoning_tokens": None,
        "actual_model": res["actual_model"],
        "finish_reason": "stop",
        "elapsed_seconds": res["elapsed_seconds"],
        "params": {
            "effort": effort,
            "timeout": timeout,
            "tools_enabled": use_mcp,
            "executor": "claude-code-mcp" if use_mcp else "claude-code",
            "resumed": resumed_used,
        },
        "provider_id": p["id"],
        "provider_name": p["name"],
        "fallback_used": False,
        "fallback_reason": None,
    }
