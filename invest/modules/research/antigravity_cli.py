"""Antigravity 官方外部执行器（参考 Praxis learnharness/src/agent/antigravity 实现）。

严格遵守门规红线：
- 只直接调用本机官方独立二进制 `%LOCALAPPDATA%\\agy\\bin\\agy.exe`（绝不经 magpie/codex/pi/opencode/workbuddy 等非官方外壳转发）；
- 自动清理子进程环境中可能残留的宿主隔离变量，由用户自己独立登录的 `agy` 会话负责鉴权；
- 协议与 Praxis `stream.ts` / `cli-events.ts` 一致：`-p "" --input-format stream-json --output-format stream-json`，
  支持 `--model`、`--effort`、`--json-schema`、`--disable-slash-commands`，并返回 token 统计与耗时。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

ANTIGRAVITY_CATALOG: list[dict[str, Any]] = [
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon（官方外部执行器·推荐主模型）", "context": 1_000_000,
     "limit_output": 65536, "levels": ["low", "medium", "high", "xhigh"], "reasoning": True},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon（轻量快速）", "context": 1_000_000,
     "limit_output": 65536, "levels": ["low", "medium", "high"], "reasoning": True},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen（均衡）", "context": 1_000_000,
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
_STRIP_ENV_PREFIXES = ("ANTIGRAVITY_", "AGY_", "T3_", "T3CODE_", "SSH_")
_STRIP_ENV_EXACT = {
    "GEMINI_HOME",
    "LH_DESKTOP_API_SECRET",
    "LH_DESKTOP_SERVER",
    "ELECTRON_RUN_AS_NODE",
    "DSH_PERMISSION_MODE",
    "CLAUDE_AGENT_SDK_VERSION",
}
_VALID_EFFORTS = {"low", "medium", "high", "xhigh"}
_EFFORT_SUFFIX_RE = re.compile(r"-(low|medium|high|xhigh)$", re.I)


class AntigravityCliError(RuntimeError):
    """官方 Antigravity 外部执行器异常；retryable=True 时自动触发全局备用通道降级。"""

    def __init__(self, message: str, *, code: str = "cli_error", retryable: bool = True):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def resolve_binary() -> str | None:
    for env_key in ("BALLAST_ANTIGRAVITY_BIN", "PRAXIS_ANTIGRAVITY_BIN"):
        override = (os.environ.get(env_key) or "").strip()
        if override and Path(override).is_file():
            return override
    local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local_app:
        cand = Path(local_app) / "agy" / "bin" / "agy.exe"
        if cand.is_file():
            return str(cand)
    found = shutil.which("agy")
    return found if found and Path(found).is_file() else None


def clean_cli_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env.keys()):
        if k in _STRIP_ENV_EXACT or any(k.startswith(pfx) for pfx in _STRIP_ENV_PREFIXES):
            env.pop(k, None)
    return env


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
            creationflags=_creation_flags(),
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
    if meta or mid.startswith(("gemini-4-", "claude-")):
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
            base_id = raw_id[:m.start()] if m else raw_id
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


def _format_messages(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    """将 OpenAI messages（含多轮 tool 结果）拼成干净清晰的提示词文本。"""
    chunks: list[str] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text") or ""))
                elif isinstance(p, dict) and p.get("type") == "image_url":
                    parts.append("[附带图片：请通过多模态视觉通道处理]")
            text = "\n".join(parts).strip()
        else:
            text = str(content or "").strip()

        if role == "system":
            chunks.append(f"[系统设定]\n{text}")
        elif role == "assistant":
            tc = m.get("tool_calls") or []
            if tc:
                calls_txt = json.dumps(tc, ensure_ascii=False)
                chunks.append(f"[助手此前调用了本地工具]\n{calls_txt}")
            if text:
                chunks.append(f"[助手]\n{text}")
        elif role == "tool":
            tname = m.get("name") or "tool"
            chunks.append(f"[本地工具返回 · {tname}]\n{text}")
        else:
            chunks.append(f"[用户]\n{text}")

    if tools:
        tool_brief = []
        for t in tools:
            fn = t.get("function") or {}
            tool_brief.append({
                "name": fn.get("name"),
                "description": fn.get("description"),
                "parameters": fn.get("parameters"),
            })
        chunks.append(
            "[可用本地投研工具协议]\n"
            "如果你需要查询数据库或计算指标，请仅输出一个 JSON 对象（不要加其他文字）：\n"
            '{"tool_calls":[{"name":"工具名","arguments":{...}}]}\n'
            "如果已有足够信息，请直接用简体中文输出最终答案（不要输出 tool_calls JSON）。\n"
            "可用工具列表：\n" + json.dumps(tool_brief, ensure_ascii=False)
        )
    return "\n\n".join(c for c in chunks if c.strip())


def _try_extract_tool_calls(text: str) -> list[dict[str, Any]]:
    raw = (text or "").strip()
    if not raw:
        return []
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
    if not raw.startswith("{") or '"tool_calls"' not in raw:
        return []
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return []
    calls = obj.get("tool_calls") if isinstance(obj, dict) else None
    if not isinstance(calls, list) or not calls:
        return []
    out = []
    for idx, c in enumerate(calls):
        if not isinstance(c, dict) or not c.get("name"):
            continue
        args = c.get("arguments")
        args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
        out.append({
            "id": f"agy_tc_{idx + 1}",
            "type": "function",
            "function": {"name": str(c["name"]), "arguments": args_str},
        })
    return out


def post_chat(
    p: dict[str, Any],
    model: str,
    messages: list[dict[str, Any]],
    *,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 4000,
    opts: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """通过官方 `agy.exe` 以 stream-json 非交互协议执行一轮推理。"""
    # 若消息包含图片（base64 image_url），官方文本 CLI 不支持图像，主动抛 retryable 交由备用多模态通道处理
    for m in messages:
        if isinstance(m.get("content"), list):
            if any(isinstance(part, dict) and part.get("type") == "image_url" for part in m["content"]):
                raise AntigravityCliError("Antigravity 文本外部执行器不支持图像输入，自动切换多模态通道", code="no_vision", retryable=True)

    binary = resolve_binary()
    if not binary:
        raise AntigravityCliError("未安装官方 Antigravity CLI（agy.exe）", code="not_found", retryable=True)

    opts = opts or {}
    timeout = int(opts.get("timeout") or p.get("default_timeout") or 180)
    effort = str(opts.get("reasoning") or "medium").strip().lower()
    use_tools = bool(tools and opts.get("tools_enabled", True) and json_schema is None)
    prompt = _format_messages(messages, tools=tools if use_tools else None)

    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="ballast-agy-") as tmpdir:
        tmp = Path(tmpdir)
        settings_path = tmp / "settings.json"
        settings_path.write_text(json.dumps({"permissions": {"allow": []}}), encoding="utf-8")

        model_arg = resolve_model_arg(model, effort)
        args = [
            binary,
            "-p", "",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--model", model_arg,
            "--settings", str(settings_path),
            "--disable-slash-commands",
            "--print-timeout", f"{max(30, timeout)}s",
        ]
        if json_schema is not None:
            schema_path = tmp / "schema.json"
            schema_path.write_text(json.dumps(json_schema, ensure_ascii=False), encoding="utf-8")
            args.extend(["--json-schema", str(schema_path)])

        frame = json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}, ensure_ascii=False) + "\n"
        try:
            proc = subprocess.run(
                args,
                cwd=str(tmp),
                env=clean_cli_env(),
                input=frame,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + 15,
                creationflags=_creation_flags(),
            )
        except subprocess.TimeoutExpired as exc:
            raise AntigravityCliError(f"Antigravity CLI 超时（>{timeout}s）", code="timeout", retryable=True) from exc
        except OSError as exc:
            raise AntigravityCliError(f"无法启动 Antigravity CLI：{exc}", code="os_error", retryable=True) from exc

    elapsed = perf_counter() - started
    streamed_chunks: list[str] = []
    result_obj: dict[str, Any] | None = None
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            env = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(env, dict):
            continue
        ev = env.get("event")
        if ev == "step_update":
            step = env.get("step_update") or {}
            if step.get("step_type") == "agent_response" and isinstance(step.get("text_delta"), str):
                streamed_chunks.append(step["text_delta"])
        elif ev == "result":
            res = env.get("result")
            if isinstance(res, dict):
                result_obj = res

    combined_err = f"{(result_obj or {}).get('error') or ''}\n{proc.stderr or ''}".strip()
    if _LOGIN_RE.search(combined_err):
        raise AntigravityCliError(
            "官方 agy CLI 尚未登录（请在终端运行 `agy` 完成登录），已自动降级到备用通道",
            code="not_signed_in",
            retryable=True,
        )

    if proc.returncode != 0 or not result_obj or result_obj.get("status") != "SUCCESS":
        msg = combined_err or f"Antigravity CLI 执行失败（退出码 {proc.returncode}）"
        raise AntigravityCliError(msg[:360], code="exec_failed", retryable=True)

    content = str(result_obj.get("response") or "".join(streamed_chunks) or "")
    usage = result_obj.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    tool_calls = _try_extract_tool_calls(content) if use_tools else []
    if tool_calls:
        content = ""

    return {
        "content": content,
        "tool_calls": tool_calls,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": None,
        "actual_model": f"antigravity/{model_arg}",
        "finish_reason": "tool_calls" if tool_calls else "stop",
        "elapsed_seconds": elapsed,
        "params": {"effort": effort, "timeout": timeout, "tools_enabled": use_tools, "executor": "agy-cli"},
        "provider_id": p["id"],
        "provider_name": p["name"],
        "fallback_used": False,
        "fallback_reason": None,
    }
