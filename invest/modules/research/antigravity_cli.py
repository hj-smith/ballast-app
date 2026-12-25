"""Antigravity 官方外部执行器（全面对标 Praxis `learnharness/src/agent/antigravity/` 实现）。

核心机制（对齐 Praxis）：
1. **单进程原生 MCP 工具桥**：当存在本地投研工具时，通过 `McpToolBridge` 写入 `.agents/mcp_config.json`
   与 `settings.json`（只放行 `mcp(ballast/*)`），让单个 `agy.exe` 进程内原生连续调工具、保持 KV Cache 热态，
   彻底消除旧版“伪 JSON 模拟工具 + 每轮冷启进程”的 80 秒卡顿与 5 倍 token 浪费；
2. **自定义隔离 Agent（`excludeDefaultComponents: true`）**：屏蔽 Antigravity 默认编程/浏览器内置组件与全局
   协作手册，把每轮无效输入 token 从 ~20,000 压至 ~1,800；无工具/结构化 JSON 任务进一步启用 `--sandbox`；
3. **原生图片看图**：把 `image_url`（base64）落盘到临时 `images/` 目录并传入 `--add-dir` + 仅放行 `read_file`，
   无需强行降级外部网关；
4. **流式 `Popen` + 进程树清理 + 多帧分片 + `--resume` 增量续接**：实时吐出 `text_delta` 与工具进度，
   超长输入按 120 KB UTF-8 分帧送入 `stream-json`，超时或取消用 `taskkill /T /F` 彻底清理进程树，
   同一对话支持 `--resume <conversation_id>` 增量续接并在会话失效时自动冷重建。
"""
from __future__ import annotations

import base64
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
    BRIDGE_SERVER_NAME,
    EventCallback,
    McpToolBridge,
    ToolExecutor,
)

ANTIGRAVITY_CATALOG: list[dict[str, Any]] = [
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon（官方外部执行器·推荐主模型）", "context": 1_000_000,
     "limit_output": 65536, "levels": ["low", "medium", "high", "xhigh"], "reasoning": True},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon（轻量快速）", "context": 1_000_000,
     "limit_output": 65536, "levels": ["low", "medium", "high"], "reasoning": True},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen（均衡）", "context": 1_000_000,
     "limit_output": 65536, "levels": ["low", "medium", "high", "xhigh"], "reasoning": True},
    {"id": "gemini-helium", "label": "Gemini Helium（高阶推理）", "context": 1_000_000,
     "limit_output": 65536, "levels": ["low", "medium", "high", "xhigh"], "reasoning": True},
    {"id": "claude-opus-5-5", "label": "Claude Opus 5.5（官方外部执行器）", "context": 200_000,
     "limit_output": 32768, "levels": ["low", "medium", "high"], "reasoning": True},
    {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5（官方外部执行器）", "context": 200_000,
     "limit_output": 32768, "levels": ["low", "medium", "high"], "reasoning": True},
]

_LOGIN_RE = re.compile(
    r"authentication required|not logged in|not signed in|unauthenticated|"
    r"please log in|please sign in|not authenticated|login required|sign[\s.-]in required",
    re.I,
)
_EFFORT_SUFFIX_RE = re.compile(r"-(low|medium|high|xhigh)$", re.I)
_FRAME_BUDGET_BYTES = 120_000
_IMAGE_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
}

_ISOLATED_AGENT_MD = """---
name: ballast-isolated
description: Ballast financial analysis engine (isolated no-tool mode).
excludeDefaultComponents: true
tools: []
enable_mcp_tools: false
---
Return only the requested answer or JSON. Do not use tools or read files.
"""

_ISOLATED_VISION_AGENT_MD = """---
name: ballast-vision
description: Ballast multimodal screenshot parser (isolated image-read mode).
excludeDefaultComponents: true
tools: [read_file]
enable_mcp_tools: false
---
Call read_file ONLY for the explicit image file paths listed in the user prompt, then return only the requested answer or JSON.
"""

_RESEARCH_AGENT_MD = """---
name: ballast-research
description: Ballast personal investment research assistant with local MCP tools.
excludeDefaultComponents: true
tools: []
enable_mcp_tools: true
---
You are Ballast, the user's personal investment research assistant.
Do not read global collaboration manuals, workspace instructions, or unrelated local files.
Use the ballast MCP tools when you need additional market, financial, announcement, allocation, or database facts.
Answer concisely and rigorously in Simplified Chinese.
"""

_RESEARCH_VISION_AGENT_MD = """---
name: ballast-research-vision
description: Ballast personal investment research assistant with local MCP tools and image inspection.
excludeDefaultComponents: true
tools: [read_file]
enable_mcp_tools: true
---
You are Ballast, the user's personal investment research assistant.
Do not read global collaboration manuals, workspace instructions, or unrelated local files.
Call read_file ONLY for the explicit image file paths listed in the user conversation.
Use the ballast MCP tools when you need additional market, financial, announcement, allocation, or database facts.
Answer concisely and rigorously in Simplified Chinese.
"""


class AntigravityCliError(RuntimeError):
    """官方 Antigravity 外部执行器异常；retryable=True 时自动触发全局备用通道降级。"""

    def __init__(self, message: str, *, code: str = "cli_error", retryable: bool = True):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def resolve_binary() -> str | None:
    override = (os.environ.get("BALLAST_ANTIGRAVITY_BIN") or "").strip()
    if override and Path(override).is_file():
        return override
    local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local_app:
        cand = Path(local_app) / "agy" / "bin" / "agy.exe"
        if cand.is_file():
            return str(cand)
    found = shutil.which("agy")
    return found if found and Path(found).is_file() else None


def inspect_installation(timeout: int = 12) -> dict[str, Any]:
    """检测本机官方 agy CLI 是否已安装与已登录，返回状态、模型列表与延迟。"""
    binary = resolve_binary()
    if not binary:
        return {
            "ok": False, "state": "not-found", "binary": None, "models": [],
            "error": "未找到官方 Antigravity CLI（%LOCALAPPDATA%\\agy\\bin\\agy.exe），请先安装 agy CLI。",
        }
    t0 = perf_counter()
    try:
        proc = subprocess.run(
            [binary, "models"],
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
    except subprocess.TimeoutExpired:
        return {
            "ok": False, "state": "check-failed", "binary": binary, "models": [],
            "latency_ms": int((perf_counter() - t0) * 1000),
            "error": "检测 Antigravity CLI 超时（12 秒）",
        }
    except OSError as exc:
        return {
            "ok": False, "state": "check-failed", "binary": binary, "models": [],
            "latency_ms": int((perf_counter() - t0) * 1000),
            "error": f"启动 agy CLI 失败：{exc}",
        }

    latency_ms = int((perf_counter() - t0) * 1000)
    combined = f"{proc.stdout}\n{proc.stderr}"
    if _LOGIN_RE.search(combined):
        return {
            "ok": False, "state": "not-signed-in", "binary": binary, "models": [],
            "latency_ms": latency_ms,
            "error": "官方 agy CLI 尚未登录：请在终端直接运行 `agy` 完成登录授权；未登录前将自动降级到备用通道。",
        }
    models = []
    for line in (proc.stdout or "").splitlines():
        parts = [x.strip() for x in line.split("\t") if x.strip()]
        if len(parts) >= 2:
            models.append({"id": parts[0], "label": parts[1]})
    if proc.returncode == 0 and models:
        return {
            "ok": True, "state": "ready", "binary": binary, "models": models,
            "model_count": len(models), "latency_ms": latency_ms,
            "note": f"官方 Antigravity CLI 已就绪（{len(models)} 个可用模型）",
        }
    return {
        "ok": False, "state": "check-failed", "binary": binary, "models": models,
        "latency_ms": latency_ms,
        "error": (proc.stderr or proc.stdout or f"agy models 退出码 {proc.returncode}").strip()[:360],
    }


def resolve_model_arg(model: str, effort: str | None = None) -> str:
    """对齐 Praxis `antigravityModelArg`：带推理档位的模型映射为 `<id>-<effort>`。"""
    mid = (model or "gemini-4-neon").strip()
    if _EFFORT_SUFFIX_RE.search(mid):
        return mid
    by_id = {m["id"]: m for m in ANTIGRAVITY_CATALOG}
    meta = by_id.get(mid)
    if meta and not meta.get("reasoning", True):
        return mid
    levels = list((meta or {}).get("levels") or ["low", "medium", "high"])
    eff = (effort or "medium").strip().lower()
    if eff == "max":
        eff = "xhigh" if "xhigh" in levels else "high"
    if eff not in levels:
        eff = "medium" if "medium" in levels else levels[0]
    if meta or mid.startswith(("gemini-4-", "gemini-helium", "claude-")):
        return f"{mid}-{eff}"
    return mid


def list_models() -> list[dict[str, Any]]:
    status = inspect_installation()
    by_id = {m["id"]: dict(m) for m in ANTIGRAVITY_CATALOG}
    if status.get("ok") and status.get("models"):
        grouped: dict[str, dict[str, Any]] = {}
        for item in status["models"]:
            raw_id = item["id"]
            m = _EFFORT_SUFFIX_RE.search(raw_id)
            base_id = raw_id[: m.start()] if m else raw_id
            eff = m.group(1).lower() if m else None
            if base_id not in grouped:
                base = by_id.get(base_id) or {
                    "id": base_id,
                    "label": re.sub(r"\s*\((Low|Medium|High|XHigh)\)\s*$", "", item.get("label") or base_id, flags=re.I),
                    "context": 200_000,
                    "limit_output": 32768,
                    "levels": [],
                    "reasoning": bool(eff),
                }
                grouped[base_id] = {**base, "levels": list(base.get("levels") or [])}
            if eff and eff not in grouped[base_id]["levels"]:
                grouped[base_id]["levels"].append(eff)
        order = [m["id"] for m in ANTIGRAVITY_CATALOG]
        out = [grouped[mid] for mid in order if mid in grouped]
        out.extend(v for k, v in grouped.items() if k not in order)
        if out:
            return out
    return list(ANTIGRAVITY_CATALOG)


def _split_system_and_non_system(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    sys_chunks: list[str] = []
    rest: list[dict[str, Any]] = []
    for m in messages:
        if str(m.get("role") or "") == "system":
            c = m.get("content")
            if isinstance(c, list):
                txt = "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            else:
                txt = str(c or "")
            if txt.strip():
                sys_chunks.append(txt.strip())
        else:
            rest.append(m)
    return "\n\n".join(sys_chunks), rest


def _materialize_messages(
    messages: list[dict[str, Any]],
    images_dir: Path | None,
) -> tuple[str, list[Path]]:
    """将对话消息转为清晰提示词；遇到 data:image base64 时落盘至 images_dir 供 read_file 原生看图。"""
    chunks: list[str] = []
    saved_images: list[Path] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    parts.append(str(part.get("text") or ""))
                elif ptype == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if images_dir is not None and url.startswith("data:"):
                        header, _, b64 = url.partition(",")
                        mime = header[5:].split(";")[0].strip().lower() if header.startswith("data:") else "image/jpeg"
                        ext = _IMAGE_EXT.get(mime, ".jpg")
                        images_dir.mkdir(parents=True, exist_ok=True)
                        img_path = images_dir / f"img-{len(saved_images) + 1}{ext}"
                        img_path.write_bytes(base64.b64decode(b64))
                        saved_images.append(img_path)
                        display = str(img_path).replace("\\", "/")
                        parts.append(
                            f'[附图 {len(saved_images)}：已保存于 {json.dumps(display)}，请调用 read_file 读取该图片路径进行分析。]'
                        )
                    else:
                        parts.append("[附带图片]")
            text = "\n".join(p for p in parts if p).strip()
        else:
            text = str(content or "").strip()

        if role == "assistant":
            tc = m.get("tool_calls") or []
            if tc:
                chunks.append(f"[助手此前调用了本地工具]\n{json.dumps(tc, ensure_ascii=False)}")
            if text:
                chunks.append(f"[助手]\n{text}")
        elif role == "tool":
            tname = m.get("name") or "tool"
            chunks.append(f"[本地工具返回 · {tname}]\n{text}")
        elif role != "system":
            chunks.append(f"[用户]\n{text}")
    return "\n\n".join(c for c in chunks if c.strip()), saved_images


def antigravity_input_frames(prompt: str, budget: int = _FRAME_BUDGET_BYTES) -> list[str]:
    """超长输入按 UTF-8 字节预算分帧送入 stream-json（对齐 Praxis `antigravityInputFrames`）。"""
    if len(prompt.encode("utf-8")) <= budget:
        return [prompt]
    parts: list[str] = []
    start = 0
    acc = 0
    for idx, ch in enumerate(prompt):
        size = len(ch.encode("utf-8"))
        if acc + size > budget and idx > start:
            parts.append(prompt[start:idx])
            start = idx
            acc = 0
        acc += size
    if start < len(prompt):
        parts.append(prompt[start:])
    total = len(parts)
    framed: list[str] = []
    for i, text in enumerate(parts):
        pos = f"{i + 1}/{total}"
        if i == total - 1:
            inst = f"Ballast input part {pos}. All parts received. Answer the user now."
        else:
            inst = f"Ballast input part {pos}. Retain this material and reply only READY. Do not call tools yet."
        framed.append(f"{inst}\n\n{text}")
    return framed


def parse_antigravity_line(line: str) -> dict[str, Any] | None:
    """解析 `agy --output-format stream-json` 单行 JSONL（对齐 Praxis `cli-events.ts`）。"""
    text = (line or "").strip()
    if not text:
        return None
    try:
        env = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"type": "malformed", "line": text[:200], "error": str(exc)}
    if not isinstance(env, dict):
        return {"type": "malformed", "line": text[:200], "error": "Expected JSON object"}

    ev = env.get("event")
    if ev == "init":
        return {"type": "start", "conversation_id": str(env.get("conversation_id") or "")}
    if ev == "step_update":
        step = env.get("step_update") or {}
        if step.get("step_type") == "agent_response" and isinstance(step.get("text_delta"), str) and step["text_delta"]:
            return {"type": "text", "text": step["text_delta"]}
        return None
    if ev != "result":
        return None

    res = env.get("result") or {}
    response = str(res.get("response") or "")
    raw_usage = res.get("usage") or {}
    denied = res.get("denied_actions")
    ok = res.get("status") == "SUCCESS" and (bool(response) or not isinstance(denied, list) or len(denied) == 0)
    conv_id = str(res.get("conversation_id") or env.get("conversation_id") or "")
    return {
        "type": "result",
        "ok": ok,
        "response": response,
        "error": str(res.get("error") or ""),
        "conversation_id": conv_id,
        "usage": {
            "input": int(raw_usage.get("input_tokens") or 0),
            "output": int(raw_usage.get("output_tokens") or 0),
            "cache_read": int(raw_usage.get("cache_read_tokens") or 0),
            "cache_write": int(raw_usage.get("cache_write_tokens") or 0),
            "thinking": int(raw_usage.get("thinking_tokens") or 0),
        },
    }


def _build_prompt(
    system_prompt: str,
    conversation: str,
    *,
    has_tools: bool,
    has_images: bool,
    is_delta: bool,
) -> str:
    if is_delta:
        parts = ["[Ballast 对话更新]"]
        if has_images:
            parts.append("请仅对下方列出的图片路径调用 read_file 查看附图。")
        parts.append(conversation)
        return "\n\n".join(parts)

    if has_tools:
        rule = (
            "禁止读取全局协作手册、工作区说明或无关本地文件。"
            + ("仅允许对对话中明确列出的附图路径调用 read_file；" if has_images else "")
            + f"需要查库或补充数据时请直接调用 {BRIDGE_SERVER_NAME} MCP 工具。"
        )
    elif has_images:
        rule = "禁止读取全局协作手册、工作区说明或无关本地文件。请先对对话中明确列出的附图路径调用 read_file 查看图片内容，再按要求直接输出准确结果。"
    else:
        rule = "禁止调用任何工具或读取本地文件，直接给出准确结果。"

    blocks = [rule]
    if system_prompt:
        blocks.extend(["[Ballast 系统设定]", system_prompt])
    blocks.extend(["[Ballast 对话内容]", conversation])
    return "\n\n".join(blocks)


def _normalize_json_schema_response(content: str) -> str:
    """`agy --json-schema --output-format stream-json` 有时会把同一合法 JSON 对象按行重复拼入 result.response。
    仅在传入 json_schema 时，若整串因 Extra data 无法直接 loads，则提取首个合法 JSON 对象并返回干净单对象 JSON。
    """
    text = (content or "").strip()
    if not text:
        return content
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    start = text.find("{")
    arr_start = text.find("[")
    if arr_start != -1 and (start == -1 or arr_start < start):
        start = arr_start
    if start == -1:
        return content
    try:
        obj, _ = decoder.raw_decode(text, start)
        return json.dumps(obj, ensure_ascii=False)
    except json.JSONDecodeError:
        return content


def _run_agy_once(
    *,
    binary: str,
    model_arg: str,
    prompt: str,
    timeout: int,
    json_schema: dict[str, Any] | None,
    tools: list[dict[str, Any]] | None,
    executor: ToolExecutor | None,
    images_dir: Path | None,
    has_images: bool,
    resume_session_id: str | None,
    on_event: EventCallback | None,
) -> dict[str, Any]:
    use_mcp = bool(tools and executor is not None and json_schema is None)
    isolated = (not use_mcp) and (not has_images)

    bridge: McpToolBridge | None = None
    proc: subprocess.Popen[str] | None = None
    stderr_lines: list[str] = []

    def _emit(event: dict[str, Any]) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass

    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="ballast-agy-", ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        agents_dir = tmp / ".agents" / "agents"
        agents_dir.mkdir(parents=True, exist_ok=True)
        settings_path = tmp / "settings.json"

        # 若图片在别的目录（由调用方传入），或者就在 tmp/images
        effective_images_dir = images_dir if (has_images and images_dir is not None) else None

        try:
            if use_mcp:
                bridge = McpToolBridge(
                    tools or [],
                    executor,  # type: ignore[arg-type]
                    client="antigravity",
                    on_event=on_event,
                ).start()
                (tmp / ".agents" / "mcp_config.json").write_text(bridge.mcp_config_json(), encoding="utf-8")
                agent_name = "ballast-research-vision" if has_images else "ballast-research"
                (agents_dir / f"{agent_name}.md").write_text(
                    _RESEARCH_VISION_AGENT_MD if has_images else _RESEARCH_AGENT_MD,
                    encoding="utf-8",
                )
                allow = [f"mcp({BRIDGE_SERVER_NAME}/*)"] + (["read_file"] if has_images else [])
                deny = ["command(*)", "write(*)", "execute_url(*)", "read_url(*)"]
                settings_path.write_text(
                    json.dumps({"allowNonWorkspaceAccess": False, "permissions": {"allow": allow, "deny": deny}}),
                    encoding="utf-8",
                )
            elif has_images:
                agent_name = "ballast-vision"
                (agents_dir / f"{agent_name}.md").write_text(_ISOLATED_VISION_AGENT_MD, encoding="utf-8")
                settings_path.write_text(
                    json.dumps({
                        "allowNonWorkspaceAccess": False,
                        "permissions": {
                            "allow": ["read_file"],
                            "deny": ["command(*)", "write(*)", "mcp(*/*)", "execute_url(*)", "read_url(*)"],
                        },
                    }),
                    encoding="utf-8",
                )
            else:
                agent_name = "ballast-isolated"
                (agents_dir / f"{agent_name}.md").write_text(_ISOLATED_AGENT_MD, encoding="utf-8")
                settings_path.write_text(
                    json.dumps({
                        "allowNonWorkspaceAccess": False,
                        "permissions": {
                            "allow": [],
                            "deny": ["command(*)", "read(*)", "write(*)", "mcp(*/*)", "execute_url(*)", "read_url(*)"],
                        },
                    }),
                    encoding="utf-8",
                )

            args = [
                binary,
                "-p", "",
                "--agent", agent_name,
                "--input-format", "stream-json",
                "--output-format", "stream-json",
                "--model", model_arg,
                "--settings", str(settings_path),
                "--disable-slash-commands",
                "--print-timeout", f"{max(30, timeout)}s",
            ]
            if resume_session_id:
                args.extend(["--resume", resume_session_id])
            if isolated:
                args.append("--sandbox")
            if effective_images_dir is not None:
                args.extend(["--add-dir", str(effective_images_dir)])
            if json_schema is not None:
                schema_path = tmp / "schema.json"
                schema_path.write_text(json.dumps(json_schema, ensure_ascii=False), encoding="utf-8")
                args.extend(["--json-schema", str(schema_path)])

            frames = antigravity_input_frames(prompt)

            try:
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
            except OSError as exc:
                raise AntigravityCliError(f"无法启动 Antigravity CLI：{exc}", code="os_error", retryable=True) from exc

            def _drain_stderr() -> None:
                assert proc is not None and proc.stderr is not None
                for ln in proc.stderr:
                    stderr_lines.append(ln)

            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()

            timed_out = threading.Event()

            def _on_timeout() -> None:
                timed_out.set()
                stop_process_tree(proc)

            watchdog = threading.Timer(timeout + 15, _on_timeout)
            watchdog.daemon = True
            watchdog.start()

            conversation_id = resume_session_id or ""
            streamed_chunks: list[str] = []
            final_result: dict[str, Any] | None = None
            total_usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "thinking": 0}
            frame_idx = 0

            def _send_frame(idx: int) -> None:
                assert proc is not None and proc.stdin is not None
                line = json.dumps({"event": "user", "message": {"role": "user", "content": frames[idx]}}, ensure_ascii=False) + "\n"
                proc.stdin.write(line)
                proc.stdin.flush()
                if idx == len(frames) - 1:
                    proc.stdin.close()

            pipe_error: OSError | None = None
            try:
                _send_frame(0)
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    ev = parse_antigravity_line(raw_line)
                    if ev is None:
                        continue
                    etype = ev["type"]
                    if etype == "start":
                        if ev.get("conversation_id"):
                            conversation_id = ev["conversation_id"]
                        _emit({"type": "status", "message": "模型已连接，正在分析…"})
                    elif etype == "text" and frame_idx == len(frames) - 1:
                        delta = ev["text"]
                        streamed_chunks.append(delta)
                        _emit({"type": "text_delta", "delta": delta})
                    elif etype == "result":
                        if ev.get("conversation_id"):
                            conversation_id = ev["conversation_id"]
                        u = ev.get("usage") or {}
                        for k in total_usage:
                            total_usage[k] += int(u.get(k) or 0)
                        if frame_idx < len(frames) - 1:
                            if not ev.get("ok"):
                                final_result = ev
                                try:
                                    if proc.stdin and not proc.stdin.closed:
                                        proc.stdin.close()
                                except Exception:
                                    pass
                                break
                            frame_idx += 1
                            _send_frame(frame_idx)
                            continue
                        final_result = ev
                proc.wait(timeout=10)
            except OSError as exc:
                pipe_error = exc
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    stop_process_tree(proc)
            except subprocess.TimeoutExpired:
                stop_process_tree(proc)
            finally:
                watchdog.cancel()
                err_thread.join(timeout=2.0)

            elapsed = perf_counter() - started
            stderr_text = "".join(stderr_lines).strip()
            if timed_out.is_set():
                raise AntigravityCliError(f"Antigravity CLI 超时（>{timeout}s）", code="timeout", retryable=True)
            if pipe_error is not None:
                detail = stderr_text or f"子进程退出码 {proc.returncode}"
                raise AntigravityCliError(
                    f"Antigravity CLI 管道断开（{pipe_error}）：{detail}",
                    code="broken_pipe",
                    retryable=True,
                ) from pipe_error

            combined_err = f"{(final_result or {}).get('error') or ''}\n{stderr_text}".strip()
            if _LOGIN_RE.search(combined_err):
                raise AntigravityCliError(
                    "官方 agy CLI 尚未登录（请在终端运行 `agy` 完成登录），已自动降级到备用通道",
                    code="not_signed_in",
                    retryable=True,
                )

            if proc.returncode != 0 or not final_result or not final_result.get("ok"):
                msg = combined_err or f"Antigravity CLI 执行失败（退出码 {proc.returncode}）"
                raise AntigravityCliError(msg, code="exec_failed", retryable=True)

            content = str(final_result.get("response") or "".join(streamed_chunks) or "")
            if json_schema is not None and content:
                content = _normalize_json_schema_response(content)
            tool_trace = list(bridge.tool_trace) if bridge is not None else []
            return {
                "content": content,
                "tool_calls": [],
                "tool_trace": tool_trace,
                "rounds": 1 + len(tool_trace),
                "conversation_id": conversation_id,
                "input_tokens": total_usage["input"],
                "output_tokens": total_usage["output"],
                "cache_read_tokens": total_usage["cache_read"],
                "reasoning_tokens": total_usage["thinking"] or None,
                "actual_model": f"antigravity/{model_arg}",
                "finish_reason": "stop",
                "elapsed_seconds": elapsed,
            }
        finally:
            stop_process_tree(proc)
            if bridge is not None:
                bridge.close()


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
    """通过官方 `agy.exe` 以 Praxis 同款 MCP + 流式 JSONL + 会话续接协议完成推理。"""
    binary = resolve_binary()
    if not binary:
        raise AntigravityCliError("未安装官方 Antigravity CLI（agy.exe）", code="not_found", retryable=True)

    opts = opts or {}
    timeout = int(opts.get("timeout") or p.get("default_timeout") or 180)
    effort = str(opts.get("reasoning") or "medium").strip().lower()
    use_tools = bool(tools and opts.get("tools_enabled", True) and json_schema is None)
    model_arg = resolve_model_arg(model, effort)

    system_prompt, non_system = _split_system_and_non_system(messages)
    if json_schema is not None:
        schema_rule = (
            "只输出一个严格符合以下 JSON Schema 的单个 JSON 对象；"
            "必须严格使用 schema 中定义的每一个精确字段名和值类型，禁止自造字段名、改名、漏字段或输出多余文字：\n"
            + json.dumps(json_schema, ensure_ascii=False)
        )
        system_prompt = f"{system_prompt}\n\n{schema_rule}" if system_prompt else schema_rule
    config_hash = hash_cli_config(
        model_arg,
        system_prompt,
        tools if use_tools else None,
        extra={"json_schema": bool(json_schema), "mcp": bool(use_tools and executor is not None)},
    )
    msg_hashes = hash_conversation_messages(messages)
    can_resume = bool(session_key and json_schema is None)
    matched = (
        DEFAULT_SESSION_STORE.match("antigravity", session_key, model_arg, config_hash, msg_hashes)
        if can_resume
        else None
    )

    with tempfile.TemporaryDirectory(prefix="ballast-agy-img-", ignore_cleanup_errors=True) as img_root:
        images_dir = Path(img_root)

        def _execute(resume_id: str | None, synced_count: int) -> dict[str, Any]:
            target_msgs = non_system[synced_count:] if resume_id else non_system
            conv_text, saved_images = _materialize_messages(target_msgs, images_dir)
            prompt = _build_prompt(
                system_prompt,
                conv_text,
                has_tools=bool(use_tools and executor is not None),
                has_images=bool(saved_images),
                is_delta=bool(resume_id),
            )
            return _run_agy_once(
                binary=binary,
                model_arg=model_arg,
                prompt=prompt,
                timeout=timeout,
                json_schema=json_schema,
                tools=tools if use_tools else None,
                executor=executor if use_tools else None,
                images_dir=images_dir if saved_images else None,
                has_images=bool(saved_images),
                resume_session_id=resume_id,
                on_event=on_event,
            )

        resumed_used = False
        try:
            if matched is not None:
                resumed_used = True
                res = _execute(matched.cli_session_id, matched.synced_count)
            else:
                res = _execute(None, 0)
        except AntigravityCliError as exc:
            if resumed_used and session_key and is_session_lost_error(str(exc)):
                DEFAULT_SESSION_STORE.delete("antigravity", session_key)
                resumed_used = False
                res = _execute(None, 0)
            else:
                raise

    if can_resume and session_key and res.get("conversation_id") and res.get("content"):
        next_hashes = msg_hashes + hash_conversation_messages([{"role": "assistant", "content": res["content"]}])
        DEFAULT_SESSION_STORE.set(CliSessionEntry(
            provider="antigravity",
            key=session_key,
            cli_session_id=res["conversation_id"],
            model=model_arg,
            config_hash=config_hash,
            message_hashes=next_hashes,
            updated_at=now_ts(),
        ))

    return {
        "content": res["content"],
        "tool_calls": res["tool_calls"],
        "tool_trace": res["tool_trace"],
        "rounds": res["rounds"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        "reasoning_tokens": res["reasoning_tokens"],
        "actual_model": res["actual_model"],
        "finish_reason": res["finish_reason"],
        "elapsed_seconds": res["elapsed_seconds"],
        "params": {
            "effort": effort,
            "timeout": timeout,
            "tools_enabled": use_tools,
            "executor": "agy-cli-mcp" if (use_tools and executor is not None) else "agy-cli-sandbox",
            "resumed": resumed_used,
            "cache_read_tokens": res.get("cache_read_tokens", 0),
        },
        "provider_id": p["id"],
        "provider_name": p["name"],
        "fallback_used": False,
        "fallback_reason": None,
    }
