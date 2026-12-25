"""模型调用：服务商、模型参数、任务路由与备用降级通道都在 数据\\设置\\模型.json，工作台"模型设置"页里改。

所有服务商都走 OpenAI 兼容的 /chat/completions；主通道遇到 429 限流、5xx 或超时/连接异常时，
若已配置不同的全局备用通道则自动降级重试一次，并记录最近 30 条调用状态供设置页查看。
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from time import perf_counter

import requests

from invest.platform.runtime.paths import DATA_ROOT
from invest.modules.research.ai_prediction_ledger import DATA_NOT_INSTRUCTIONS_GUARD

BJ = timezone(timedelta(hours=8))
SETTINGS_FILE = DATA_ROOT / "设置" / "模型.json"
RECENT_LOG_FILE = DATA_ROOT / "设置" / "llm_recent.json"
RECENT_MAX = 30
DEFAULT_TIMEOUT = 120
MIN_TIMEOUT = 15
MAX_TIMEOUT = 600

# 常见服务商的 OpenAI 兼容地址；json_mode：schema = 支持 json_schema 严格输出，object = 只支持 json_object。
PRESETS = [
    {"id": "antigravity", "name": "Antigravity 官方外部执行器 (agy CLI)", "base_url": "cli://antigravity",
     "json_mode": "schema",
     "models": ["gemini-4-neon", "gemini-helium", "gemini-4-carbon", "claude-opus-5-5", "claude-sonnet-5-5"]},
    {"id": "claude_code", "name": "Claude Code 官方外部执行器 (claude CLI)", "base_url": "cli://claude-code",
     "json_mode": "schema",
     "models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"]},
    {"id": "magpie", "name": "本机 Magpie 网关", "base_url": "http://127.0.0.1:3425/v1", "json_mode": "schema",
     "models": ["opencode-go/deepseek-v4.1-flash"]},
    {"id": "deepseek", "name": "DeepSeek 官方", "base_url": "https://api.deepseek.com/v1", "json_mode": "object",
     "models": ["deepseek-chat", "deepseek-reasoner"]},
    {"id": "dashscope", "name": "阿里云百炼（通义千问）", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
     "json_mode": "object", "models": ["qwen-plus", "qwen-max"]},
    {"id": "moonshot", "name": "月之暗面 Kimi", "base_url": "https://api.moonshot.cn/v1", "json_mode": "object",
     "models": ["kimi-latest"]},
    {"id": "zhipu", "name": "智谱 GLM", "base_url": "https://open.bigmodel.cn/api/paas/v4", "json_mode": "object",
     "models": ["glm-4-plus"]},
    {"id": "siliconflow", "name": "硅基流动", "base_url": "https://api.siliconflow.cn/v1", "json_mode": "object",
     "models": ["deepseek-ai/DeepSeek-V3"]},
    {"id": "openrouter", "name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "json_mode": "schema",
     "models": []},
    {"id": "openai", "name": "OpenAI", "base_url": "https://api.openai.com/v1", "json_mode": "schema", "models": []},
    {"id": "gemini", "name": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
     "json_mode": "schema", "models": []},
    {"id": "anthropic", "name": "Anthropic Claude", "base_url": "https://api.anthropic.com/v1", "json_mode": "object",
     "models": []},
    {"id": "ollama", "name": "本机 Ollama", "base_url": "http://127.0.0.1:11434/v1", "json_mode": "object", "models": []},
]

# 思考强度：default = 不传参数，用服务商自己的默认；off = 关闭思考；其余是 reasoning_effort 的档位。
LEVEL_NAMES = {"default": "默认（不传）", "off": "关闭", "minimal": "最低", "low": "低", "medium": "中",
               "high": "高", "xhigh": "很高", "max": "最高", "ultra": "极限"}
FALLBACK_LEVELS = ["low", "medium", "high"]

TASKS = {
    "daily_view": "持仓每日结论（每只持仓 + 组合）",
    "candidate_review": "今日候选评级",
    "ai_debate": "个股多角色红蓝军辩论与自由追问",
    "ai_committee": "AI 投委会动态择时与调仓决策",
    "report_reading": "长篇财报与公告精读对比",
    "nl_screening": "自然语言转选股条件",
    "vision_import": "持仓截图与图表多模态识别",
    "semantic_gate": "公告排雷与脱敏语义打标（轻量批量）",
}

TASK_LABELS_EXTRA = {
    "manual_test": "设置页手动测试",
}


def clamp_timeout(value, default=DEFAULT_TIMEOUT):
    if value in (None, ""):
        return default
    return max(MIN_TIMEOUT, min(MAX_TIMEOUT, int(value)))


def clamp_temperature(value):
    if value in (None, ""):
        return None
    return round(max(0.0, min(2.0, float(value))), 3)


def _is_antigravity_provider(p) -> bool:
    return bool(p and (p.get("id") == "antigravity" or str(p.get("base_url") or "").startswith("cli://antigravity")))


def _is_claude_code_provider(p) -> bool:
    return bool(p and (p.get("id") == "claude_code" or str(p.get("base_url") or "").startswith("cli://claude-code")))


def _is_mcp_cli_provider(p) -> bool:
    return _is_antigravity_provider(p) or _is_claude_code_provider(p)


def _default():
    agy = dict(
        PRESETS[0],
        api_key="",
        enabled=True,
        default_timeout=240,
        models=["gemini-4-neon", "gemini-helium", "gemini-4-carbon", "claude-opus-5-5", "claude-sonnet-5-5"],
        model_opts={
            "gemini-4-neon": {
                "reasoning": "high",
                "context": 1000000,
                "limit_output": 65536,
                "levels": ["low", "medium", "high", "xhigh"],
                "timeout": 300,
                "tools_enabled": True,
            },
            "gemini-helium": {
                "reasoning": "low",
                "context": 1000000,
                "limit_output": 65536,
                "levels": ["low", "medium", "high", "xhigh"],
                "timeout": 180,
                "tools_enabled": False,
            },
            "gemini-4-hydrogen": {
                "reasoning": "low",
                "context": 1000000,
                "limit_output": 65536,
                "levels": ["low", "medium", "high", "xhigh"],
                "timeout": 180,
                "tools_enabled": False,
            },
            "gemini-4-carbon": {
                "reasoning": "medium",
                "context": 1000000,
                "limit_output": 65536,
                "levels": ["low", "medium", "high"],
                "timeout": 180,
                "tools_enabled": True,
            },
            "claude-opus-5-5": {
                "reasoning": "high",
                "context": 200000,
                "limit_output": 32768,
                "levels": ["low", "medium", "high"],
                "timeout": 300,
                "tools_enabled": True,
            },
            "claude-sonnet-5-5": {
                "reasoning": "medium",
                "context": 200000,
                "limit_output": 32768,
                "levels": ["low", "medium", "high"],
                "timeout": 240,
                "tools_enabled": True,
            },
        },
    )
    magpie = dict(
        PRESETS[2],
        api_key="",
        enabled=True,
        default_timeout=DEFAULT_TIMEOUT,
        # 12-25 升级：退役 gpt-6.2-sol，全局备用通道统一升级至 codex/gpt-6.3-astra。
        models=[
            "codex/gpt-6.3-astra",
            "opencode-go/deepseek-v4.1-flash",
            "workbuddy/deepseek-v4.1-flash",
        ],
        model_opts={
            "codex/gpt-6.3-astra": {
                "reasoning": "high",
                "context": 872000,
                "limit_output": 128000,
                "levels": ["low", "medium", "high", "xhigh", "max"],
                "timeout": 600,
                "tools_enabled": True,
            },
            "opencode-go/deepseek-v4.1-flash": {
                "reasoning": "low",
                "context": 1000000,
                "limit_output": 384000,
                "levels": ["low", "high", "max"],
                "timeout": 120,
                "tools_enabled": True,
            },
            "workbuddy/deepseek-v4.1-flash": {
                "reasoning": "low",
                "context": 1000000,
                "limit_output": 128000,
                "levels": ["none", "low", "high", "max"],
                "timeout": 120,
                "tools_enabled": True,
            },
        },
    )
    tasks = {
        task: (
            {"provider": "antigravity", "model": "gemini-helium"} if task in ("vision_import", "semantic_gate")
            else {"provider": "antigravity", "model": "gemini-4-neon"}
        )
        for task in TASKS
    }
    return {
        "providers": [agy, magpie],
        "tasks": tasks,
        "fallback": {"enabled": True, "provider": "magpie", "model": "codex/gpt-6.3-astra"},
    }


def _first_available_choice(providers):
    for p in providers:
        if p.get("enabled", True) and p.get("models"):
            return {"provider": p["id"], "model": p["models"][0]}
    for p in providers:
        if p.get("models"):
            return {"provider": p["id"], "model": p["models"][0]}
    return {"provider": "", "model": ""}


def normalize_settings(raw):
    """向后兼容补齐老版 模型.json 中缺少的新字段（服务商开关、默认超时、5 类任务路由、全局备用通道）。"""
    data = copy.deepcopy(raw) if isinstance(raw, dict) else _default()
    providers = []
    for item in data.get("providers") or []:
        p = dict(item)
        p.setdefault("api_key", "")
        p.setdefault("json_mode", "object")
        p.setdefault("models", [])
        p.setdefault("model_opts", {})
        p["enabled"] = bool(p.get("enabled", True))
        p["default_timeout"] = clamp_timeout(p.get("default_timeout"), DEFAULT_TIMEOUT)
        providers.append(p)
    data["providers"] = providers

    raw_tasks = dict(data.get("tasks") or {})
    provider_ids = {p["id"] for p in providers}
    default_choice = raw_tasks.get("daily_view")
    if not (isinstance(default_choice, dict) and default_choice.get("provider") in provider_ids and default_choice.get("model")):
        default_choice = _first_available_choice(providers)

    tasks = {}
    for task in TASKS:
        choice = raw_tasks.get(task)
        if isinstance(choice, dict) and choice.get("provider") and choice.get("model"):
            tasks[task] = {"provider": choice["provider"], "model": choice["model"]}
        else:
            tasks[task] = dict(default_choice)
    # 保留可能存在的自定义扩展任务键
    for task, choice in raw_tasks.items():
        if task not in tasks:
            tasks[task] = choice
    data["tasks"] = tasks

    fb = data.get("fallback") or {}
    fb_pid = str(fb.get("provider") or "")
    fb_model = str(fb.get("model") or "")
    fb_enabled = bool(fb.get("enabled") and fb_pid and fb_model)
    data["fallback"] = {"enabled": fb_enabled, "provider": fb_pid, "model": fb_model}
    return data


def load_settings():
    if not SETTINGS_FILE.exists():
        return _default()
    return normalize_settings(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))


def save_settings(settings):
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


def export_settings(include_keys=False):
    """导出当前设置 JSON；默认脱敏清空明文密钥。"""
    data = load_settings()
    if not include_keys:
        for p in data["providers"]:
            p["api_key"] = ""
    return json.dumps(data, ensure_ascii=False, indent=2)


def import_settings(data, preserve_existing_keys=True):
    """导入设置 JSON，校验基础结构并按需保留本机已有密钥。"""
    if not isinstance(data, dict) or not isinstance(data.get("providers"), list) or not data["providers"]:
        raise ValueError("导入的 JSON 必须包含非空的 providers 服务商列表。")
    for item in data["providers"]:
        if not isinstance(item, dict) or not str(item.get("id") or "").strip() or not str(item.get("base_url") or "").strip():
            raise ValueError("每个服务商必须包含有效的 id 与 base_url。")
    incoming = normalize_settings(data)
    if preserve_existing_keys and SETTINGS_FILE.exists():
        existing_keys = {p["id"]: p.get("api_key", "") for p in load_settings()["providers"] if p.get("api_key")}
        for p in incoming["providers"]:
            if not p.get("api_key") and p["id"] in existing_keys:
                p["api_key"] = existing_keys[p["id"]]
    save_settings(incoming)
    return incoming


def reset_settings(keep_keys=True):
    """恢复默认预设；默认保留同代号服务商的已有密钥。"""
    fresh = _default()
    if keep_keys and SETTINGS_FILE.exists():
        existing_keys = {p["id"]: p.get("api_key", "") for p in load_settings()["providers"] if p.get("api_key")}
        for p in fresh["providers"]:
            if p["id"] in existing_keys:
                p["api_key"] = existing_keys[p["id"]]
    save_settings(fresh)
    return fresh


def provider(settings, provider_id):
    return next(p for p in settings["providers"] if p["id"] == provider_id)


def enabled_providers(settings):
    return [p for p in settings["providers"] if p.get("enabled", True)]


def fallback_target(settings=None):
    """返回启用的全局备用通道 (provider, model)；未启用或不可用时返回 None。"""
    settings = settings if settings is not None else load_settings()
    fb = settings.get("fallback") or {}
    if not fb.get("enabled") or not fb.get("provider") or not fb.get("model"):
        return None
    p = next((item for item in settings["providers"] if item["id"] == fb["provider"]), None)
    if p is None or not p.get("enabled", True):
        return None
    return p, fb["model"]


def task_target(task):
    """某项任务当前用的服务商和模型；老配置缺新任务或所选服务商已停用时平滑回退到可用通道。"""
    settings = load_settings()
    tasks = settings["tasks"]
    choice = tasks.get(task) or tasks.get("daily_view")
    if choice:
        p = next((item for item in settings["providers"] if item["id"] == choice["provider"]), None)
        if p is not None and p.get("enabled", True) and choice.get("model"):
            return p, choice["model"]
    for p in enabled_providers(settings):
        if p.get("models"):
            return p, p["models"][0]
    if choice:
        p = next((item for item in settings["providers"] if item["id"] == choice["provider"]), None)
        if p is not None and choice.get("model"):
            raise ValueError(f"任务「{TASKS.get(task, task)}」所选服务商「{p['name']}」已停用且无其他启用通道。")
    raise KeyError(f"未配置任务「{task}」的模型。")


def task_label(task):
    p, model = task_target(task)
    return f"{p['name']} · {model}"


def _headers(p):
    return {"Authorization": f"Bearer {p['api_key']}"} if p.get("api_key") else {}


def model_opts(p, model):
    """某个模型的设置：context 上下文、max_output 单次最多输出、limit_output 模型输出上限、
    reasoning 思考强度、levels 服务商报的可选档位、temperature 温度、timeout 超时秒数、tools_enabled 本地工具开关。"""
    default_timeout = clamp_timeout(p.get("default_timeout"), DEFAULT_TIMEOUT)
    stored = (p.get("model_opts") or {}).get(model) or {}
    out = {
        "context": None,
        "max_output": None,
        "limit_output": None,
        "reasoning": "default",
        "levels": [],
        "temperature": None,
        "timeout": default_timeout,
        "tools_enabled": True,
        **stored,
    }
    out["timeout"] = clamp_timeout(stored.get("timeout"), default_timeout)
    out["temperature"] = clamp_temperature(stored.get("temperature"))
    out["tools_enabled"] = True if stored.get("tools_enabled") is None else bool(stored.get("tools_enabled"))
    return out


def level_choices(opts):
    return ["default", "off"] + (opts["levels"] or FALLBACK_LEVELS)


def list_models(p):
    """服务商 /models 返回的模型，带上下文、输出上限和思考档位（服务商给了才有）。"""
    if _is_antigravity_provider(p):
        from invest.modules.research import antigravity_cli
        return antigravity_cli.list_models()
    if _is_claude_code_provider(p):
        from invest.modules.research import claude_code_cli
        return claude_code_cli.list_models()
    timeout = min(clamp_timeout(p.get("default_timeout"), 20), 60)
    response = requests.get(p["base_url"].rstrip("/") + "/models", headers=_headers(p), timeout=timeout)
    response.raise_for_status()
    out = []
    for item in response.json()["data"]:
        levels = item.get("reasoning_levels") or [x["effort"] for x in item.get("supported_reasoning_levels") or []]
        out.append({"id": item["id"], "label": item.get("display_name") or "",
                    "context": item.get("context_length") or item.get("context_window") or item.get("max_input_tokens"),
                    "limit_output": item.get("max_output_tokens") or (item.get("top_provider") or {}).get("max_completion_tokens"),
                    "levels": levels, "reasoning": item.get("reasoning")})
    return sorted(out, key=lambda m: m["id"])


def test_provider(p):
    """一键检测服务商连通性与握手延迟（优先检测 /models；外部执行器直测官方 CLI）。"""
    if _is_antigravity_provider(p):
        from invest.modules.research import antigravity_cli
        return antigravity_cli.inspect_installation()
    if _is_claude_code_provider(p):
        from invest.modules.research import claude_code_cli
        return claude_code_cli.inspect_installation()
    url = p["base_url"].rstrip("/") + "/models"
    timeout = min(clamp_timeout(p.get("default_timeout"), 15), 25)
    start = perf_counter()
    try:
        resp = requests.get(url, headers=_headers(p), timeout=timeout)
        latency_ms = int((perf_counter() - start) * 1000)
        if resp.status_code in (401, 403):
            return {"ok": False, "latency_ms": latency_ms, "status_code": resp.status_code,
                    "error": f"HTTP {resp.status_code} 鉴权失败，请检查 API Key"}
        if resp.status_code in (404, 405):
            # 部分兼容网关不开放 /models，尝试根地址握手
            base_resp = requests.get(p["base_url"].rstrip("/"), headers=_headers(p), timeout=timeout)
            latency_ms = int((perf_counter() - start) * 1000)
            return {"ok": True, "latency_ms": latency_ms, "status_code": base_resp.status_code,
                    "model_count": None, "note": "网关可达（未提供 /models 列表接口）"}
        resp.raise_for_status()
        body = resp.json()
        data = body.get("data") if isinstance(body, dict) else None
        count = len(data) if isinstance(data, list) else None
        return {"ok": True, "latency_ms": latency_ms, "status_code": resp.status_code, "model_count": count}
    except Exception as exc:
        latency_ms = int((perf_counter() - start) * 1000)
        text = f"{type(exc).__name__}: {exc}"
        if getattr(exc, "response", None) is not None:
            text += " " + exc.response.text[:200]
        return {"ok": False, "latency_ms": latency_ms, "error": text[:400]}


def reasoning_params(p, level):
    """思考强度换成各家的请求参数。"""
    if level == "default":
        return {}
    if level == "off":
        if p["id"] in ("openai", "gemini"):
            return {"reasoning_effort": "none"}
        if p["id"] == "dashscope":
            return {"enable_thinking": False}
        return {"thinking": {"type": "disabled"}}
    if p["id"] == "openrouter":
        return {"reasoning": {"effort": level}}
    if p["id"] == "dashscope":
        return {"enable_thinking": True}
    return {"reasoning_effort": level}


def effective_max_tokens(opts, default):
    """单次最多输出：设置页填了用填的；没填就放到模型自己的输出上限（写完自然停，不多花钱）；
    模型没报上限时用程序给的数，且不少于 16000（思考也算输出）。"""
    n = opts["max_output"] or opts["limit_output"] or max(default, 16000)
    return min(n, opts["limit_output"]) if opts["limit_output"] else n


def effective_timeout(p, opts):
    return clamp_timeout(opts.get("timeout"), clamp_timeout(p.get("default_timeout"), DEFAULT_TIMEOUT))


def _message_chars(message):
    content = message.get("content")
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    total += len(part.get("text") or "")
                elif part.get("type") == "image_url":
                    total += 1500
        return total
    total = len(content or "")
    if message.get("tool_calls"):
        total += len(json.dumps(message["tool_calls"], ensure_ascii=False))
    return total


def load_recent_calls(limit=RECENT_MAX):
    """读取最近模型调用日志（按最新在前排序）。"""
    if not RECENT_LOG_FILE.exists():
        return []
    try:
        rows = json.loads(RECENT_LOG_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return rows[:limit] if isinstance(rows, list) else []


def clear_recent_calls():
    if RECENT_LOG_FILE.exists():
        RECENT_LOG_FILE.write_text("[]", encoding="utf-8")


def _record_call(entry):
    try:
        rows = load_recent_calls(RECENT_MAX)
        rows.insert(0, entry)
        RECENT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        RECENT_LOG_FILE.write_text(json.dumps(rows[:RECENT_MAX], ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _error_summary(exc):
    text = f"{type(exc).__name__}: {exc}"
    resp = getattr(exc, "response", None)
    if resp is not None:
        snippet = (resp.text or "").strip().replace("\n", " ")
        if snippet:
            text += f" | {snippet}"
    return text


def _fallback_reason(exc):
    """判断异常是否满足触发全局备用降级的条件：429 限流、5xx 服务端错、超时、连接错误或外部执行器未登录/异常。"""
    from invest.modules.research.antigravity_cli import AntigravityCliError
    from invest.modules.research.claude_code_cli import ClaudeCodeCliError

    if isinstance(exc, (AntigravityCliError, ClaudeCodeCliError)) and exc.retryable:
        return f"外部执行器降级（{exc}）"
    if isinstance(exc, requests.Timeout):
        return f"主通道超时（{type(exc).__name__}）"
    if isinstance(exc, requests.ConnectionError):
        return f"主通道连接异常（{type(exc).__name__}）"
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        if status == 429:
            return "主通道触发 HTTP 429 限流"
        if status is not None and 500 <= status < 600:
            return f"主通道服务异常（HTTP {status}）"
    return None


def _post_chat(p, model, messages, json_schema=None, max_tokens=4000, opts=None, tools=None, tool_choice=None,
               *, executor=None, session_key=None, on_event=None):
    opts = opts if opts is not None else model_opts(p, model)
    if _is_antigravity_provider(p):
        from invest.modules.research import antigravity_cli
        return antigravity_cli.post_chat(
            p, model, messages, json_schema=json_schema, max_tokens=max_tokens, opts=opts,
            tools=tools, executor=executor, session_key=session_key, on_event=on_event,
        )
    if _is_claude_code_provider(p):
        from invest.modules.research import claude_code_cli
        return claude_code_cli.post_chat(
            p, model, messages, json_schema=json_schema, max_tokens=max_tokens, opts=opts,
            tools=tools, executor=executor, session_key=session_key, on_event=on_event,
        )
    max_tokens = effective_max_tokens(opts, max_tokens)
    timeout = effective_timeout(p, opts)
    if opts.get("context"):
        # 输入 + 输出不能超过上下文：输出上限让给输入，剩多少给多少。
        estimate = int(sum(_message_chars(m) for m in messages) * 0.6)
        max_tokens = min(max_tokens, opts["context"] - estimate)
    thinking_on = opts.get("reasoning", "default") not in ("default", "off")
    params = {"max_tokens": max_tokens, **reasoning_params(p, opts.get("reasoning", "default"))}
    if opts.get("temperature") is not None and not thinking_on:
        params["temperature"] = clamp_temperature(opts["temperature"])
    payload = {"model": model, "messages": messages, **params}
    if tools and opts.get("tools_enabled", True):
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
    if json_schema is not None:
        if p.get("json_mode", "schema") == "schema":
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": json_schema}}
        else:
            payload["response_format"] = {"type": "json_object"}
            suffix = "\n只输出一个 JSON 对象，结构照这个 JSON Schema：\n" + json.dumps(json_schema, ensure_ascii=False)
            first = dict(messages[0])
            if isinstance(first.get("content"), list):
                first["content"] = [*first["content"], {"type": "text", "text": suffix}]
            else:
                first["content"] = (first.get("content") or "") + suffix
            messages = [first] + messages[1:]
            payload["messages"] = messages
    start = perf_counter()
    response = requests.post(p["base_url"].rstrip("/") + "/chat/completions", json=payload,
                             headers=_headers(p), timeout=timeout)
    response.raise_for_status()
    body = response.json()
    usage = body.get("usage") or {}
    choice = body["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    tool_calls = message.get("tool_calls") or []
    finish_reason = choice.get("finish_reason")
    regenerated_on_length = False

    # 借鉴 TradingAgents 1.0.4：若推理模型把首轮输出预算耗在思考上导致正文为空且 finish_reason == "length"，
    # 自动将 max_tokens 翻倍（受限于 limit_output / context 余量）免费自救重试一次。
    if not content.strip() and not tool_calls and finish_reason == "length":
        cap = opts.get("limit_output") or (max_tokens * 2)
        if opts.get("context"):
            estimate = int(sum(_message_chars(m) for m in messages) * 0.6)
            cap = min(cap, max(opts["context"] - estimate, max_tokens))
        retry_max = min(max_tokens * 2, cap)
        if retry_max > max_tokens:
            retry_payload = {**payload, "max_tokens": retry_max}
            retry_resp = requests.post(
                p["base_url"].rstrip("/") + "/chat/completions",
                json=retry_payload,
                headers=_headers(p),
                timeout=timeout,
            )
            retry_resp.raise_for_status()
            body = retry_resp.json()
            usage = body.get("usage") or {}
            choice = body["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []
            finish_reason = choice.get("finish_reason")
            params = {**params, "max_tokens": retry_max}
            regenerated_on_length = True

    return {"content": content,
            "tool_calls": tool_calls,
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "actual_model": body.get("model", model), "finish_reason": finish_reason,
            "regenerated_on_length": regenerated_on_length,
            "elapsed_seconds": perf_counter() - start,
            "params": {**params, "timeout": timeout, "tools_enabled": bool(opts.get("tools_enabled", True))},
            "provider_id": p["id"], "provider_name": p["name"],
            "fallback_used": False, "fallback_reason": None}


def raw_chat(p, model, messages, json_schema=None, max_tokens=4000, opts=None, tools=None, tool_choice=None,
             *, task=None, allow_fallback=True, record=True, executor=None, session_key=None, on_event=None):
    """底层单次对话请求；支持自动备用降级与最近 30 条调用记录。"""
    task_key = task or "raw_chat"
    task_name = TASKS.get(task_key) or TASK_LABELS_EXTRA.get(task_key) or task_key
    started = perf_counter()
    now_str = lambda: datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
    try:
        reply = _post_chat(p, model, messages, json_schema=json_schema, max_tokens=max_tokens,
                           opts=opts, tools=tools, tool_choice=tool_choice,
                           executor=executor, session_key=session_key, on_event=on_event)
    except Exception as exc:
        reason = _fallback_reason(exc) if allow_fallback else None
        fb = fallback_target() if reason else None
        if fb and (fb[0]["id"], fb[1]) != (p["id"], model):
            fb_p, fb_model = fb
            fb_opts = model_opts(fb_p, fb_model)
            try:
                reply = _post_chat(fb_p, fb_model, messages, json_schema=json_schema, max_tokens=max_tokens,
                                   opts=fb_opts, tools=tools, tool_choice=tool_choice,
                                   executor=executor, session_key=session_key, on_event=on_event)
            except Exception as fb_exc:
                if record:
                    _record_call({
                        "time": now_str(), "task": task_key, "task_label": task_name,
                        "provider": fb_p["name"], "model": fb_model, "actual_model": fb_model,
                        "primary_model": f"{p['name']} · {model}",
                        "elapsed_seconds": round(perf_counter() - started, 2),
                        "input_tokens": None, "output_tokens": None,
                        "fallback_used": True, "fallback_reason": reason,
                        "ok": False, "error": f"备用通道亦失败：{_error_summary(fb_exc)}",
                    })
                raise
            reply["fallback_used"] = True
            reply["fallback_reason"] = reason
            reply["primary_model"] = f"{p['name']} · {model}"
            if record:
                _record_call({
                    "time": now_str(), "task": task_key, "task_label": task_name,
                    "provider": fb_p["name"], "model": fb_model, "actual_model": reply["actual_model"],
                    "primary_model": f"{p['name']} · {model}",
                    "elapsed_seconds": round(perf_counter() - started, 2),
                    "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"],
                    "fallback_used": True, "fallback_reason": reason,
                    "ok": True, "error": "",
                })
            return reply
        if record:
            _record_call({
                "time": now_str(), "task": task_key, "task_label": task_name,
                "provider": p["name"], "model": model, "actual_model": model,
                "primary_model": "",
                "elapsed_seconds": round(perf_counter() - started, 2),
                "input_tokens": None, "output_tokens": None,
                "fallback_used": False, "fallback_reason": None,
                "ok": False, "error": _error_summary(exc),
            })
        raise

    if record:
        _record_call({
            "time": now_str(), "task": task_key, "task_label": task_name,
            "provider": p["name"], "model": model, "actual_model": reply["actual_model"],
            "primary_model": "",
            "elapsed_seconds": round(reply["elapsed_seconds"], 2),
            "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"],
            "fallback_used": False, "fallback_reason": None,
            "ok": True, "error": "",
        })
    return reply


def chat(messages, task, json_schema=None, max_tokens=4000, tools=None, tool_choice=None):
    """按任务取服务商和模型调用；返回内容、输入/输出 token、实际模型及秒数。"""
    p, model = task_target(task)
    return raw_chat(p, model, messages, json_schema=json_schema, max_tokens=max_tokens,
                    tools=tools, tool_choice=tool_choice, task=task)


def chat_json(messages, task, json_schema=None, max_tokens=4000):
    """按任务调用结构化 JSON 输出并解析返回；保留原始 reply 元数据并附加 data 字段。"""
    import re
    reply = chat(messages, task, json_schema=json_schema, max_tokens=max_tokens)
    text = (reply["content"] or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=0)
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    return {**reply, "data": parsed}


def _append_openai_tool_results(convo, trace, content, calls, executor, on_event=None):
    convo.append({"role": "assistant", "content": content or None, "tool_calls": calls})
    for call in calls:
        fn = call.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            args = {}
        if on_event is not None:
            on_event({"type": "tool_start", "name": name, "arguments": args})
        outcome = executor(name, args)
        entry = {"name": name, "label": outcome.get("label", name),
                 "arguments": args, "summary": outcome.get("summary", ""),
                 "ok": bool(outcome.get("ok", True))}
        trace.append(entry)
        if on_event is not None:
            on_event({"type": "tool_end", **entry})
        convo.append({"role": "tool", "tool_call_id": call.get("id") or name, "name": name,
                      "content": json.dumps(outcome.get("data"), ensure_ascii=False, default=str)})


def chat_with_tools(messages, task, tools, executor, max_rounds=8, max_tokens=4000, provider_model=None,
                    *, session_key=None, on_event=None):
    """支持工具调用的多轮研究对话：
    - 官方 CLI 执行器（Antigravity / Claude Code）通过本地 MCP Tool Bridge 在单个进程内原生完成全部工具调用与流式输出；
    - OpenAI 兼容网关沿用标准 function-calling 多轮循环；
    - 模型关闭本地工具或接口不支持工具参数时自动回退单轮问答。"""
    p, model = provider_model if provider_model is not None else task_target(task)
    opts = model_opts(p, model)
    convo = list(messages)
    trace = []
    total_in = total_out = 0
    total_elapsed = 0.0
    actual_model = model
    finish_reason = None
    content = ""
    fallback_used = False
    fallback_reason = None

    if not opts.get("tools_enabled", True):
        reply = raw_chat(p, model, convo, max_tokens=max_tokens, task=task,
                         session_key=session_key, on_event=on_event)
        trace.append({"name": "tools_disabled", "label": "本地工具已关闭", "arguments": {},
                      "summary": f"模型 {model} 在设置中关闭了本地工具调用，已基于事实包直接作答", "ok": True})
        if reply.get("fallback_used"):
            trace.append({"name": "fallback_channel", "label": "备用通道降级", "arguments": {},
                          "summary": f"{reply['fallback_reason']}，已自动切换至 {reply['actual_model']}", "ok": True})
        return {**reply, "tool_trace": trace, "rounds": 1}

    # 官方外部执行器（Antigravity / Claude Code）：单进程原生 MCP 工具桥，一次完成全部工具调用与最终回答
    if _is_mcp_cli_provider(p):
        reply = raw_chat(
            p, model, convo, max_tokens=max_tokens, tools=tools, tool_choice="auto",
            task=task, executor=executor, session_key=session_key, on_event=on_event,
        )
        if not reply.get("tool_calls"):
            cli_trace = list(reply.get("tool_trace") or [])
            if reply.get("fallback_used"):
                cli_trace.insert(0, {
                    "name": "fallback_channel", "label": "备用通道降级", "arguments": {},
                    "summary": f"{reply['fallback_reason']}，已自动切换至 {reply['actual_model']}", "ok": True,
                })
            return {
                "content": reply.get("content") or "",
                "input_tokens": reply.get("input_tokens") or 0,
                "output_tokens": reply.get("output_tokens") or 0,
                "reasoning_tokens": reply.get("reasoning_tokens"),
                "actual_model": reply.get("actual_model") or model,
                "finish_reason": reply.get("finish_reason") or "stop",
                "elapsed_seconds": reply.get("elapsed_seconds") or 0.0,
                "tool_trace": cli_trace,
                "rounds": reply.get("rounds") or (1 + len(cli_trace)),
                "fallback_used": bool(reply.get("fallback_used")),
                "fallback_reason": reply.get("fallback_reason"),
            }
        # 若主 CLI 降级到了 OpenAI 兼容备用网关且首轮返回了 tool_calls，无缝续跑 OpenAI 多轮工具循环
        fallback_used = bool(reply.get("fallback_used"))
        fallback_reason = reply.get("fallback_reason")
        if fallback_used:
            trace.append({"name": "fallback_channel", "label": "备用通道降级", "arguments": {},
                          "summary": f"{fallback_reason}，已自动切换至 {reply['actual_model']}", "ok": True})
            fb = fallback_target()
            if fb:
                p, model = fb
        total_in += reply["input_tokens"] or 0
        total_out += reply["output_tokens"] or 0
        total_elapsed += reply["elapsed_seconds"]
        actual_model = reply["actual_model"]
        finish_reason = reply["finish_reason"]
        content = reply["content"] or ""
        calls = reply.get("tool_calls") or []
        _append_openai_tool_results(convo, trace, content, calls, executor, on_event)

    for round_idx in range(max_rounds):
        try:
            reply = raw_chat(p, model, convo, max_tokens=max_tokens, tools=tools, tool_choice="auto",
                             task=task, on_event=on_event)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if round_idx == 0 and status in (400, 404, 422):
                reply = raw_chat(p, model, convo, max_tokens=max_tokens, task=task, on_event=on_event)
                trace.append({"name": "fallback", "label": "普通模式", "arguments": {},
                              "summary": f"当前模型接口不支持工具参数（HTTP {status}），已基于事实包直接作答", "ok": True})
                return {**reply, "tool_trace": trace, "rounds": 1}
            raise

        if reply.get("fallback_used") and not fallback_used:
            fallback_used = True
            fallback_reason = reply.get("fallback_reason")
            trace.append({"name": "fallback_channel", "label": "备用通道降级", "arguments": {},
                          "summary": f"{fallback_reason}，已自动切换至 {reply['actual_model']}", "ok": True})
            fb = fallback_target()
            if fb:
                p, model = fb

        total_in += reply["input_tokens"] or 0
        total_out += reply["output_tokens"] or 0
        total_elapsed += reply["elapsed_seconds"]
        actual_model = reply["actual_model"]
        finish_reason = reply["finish_reason"]
        content = reply["content"] or ""
        calls = reply.get("tool_calls") or []
        if not calls:
            return {"content": content, "input_tokens": total_in, "output_tokens": total_out,
                    "reasoning_tokens": reply.get("reasoning_tokens"), "actual_model": actual_model,
                    "finish_reason": finish_reason, "elapsed_seconds": total_elapsed,
                    "tool_trace": trace, "rounds": round_idx + 1,
                    "fallback_used": fallback_used, "fallback_reason": fallback_reason}

        _append_openai_tool_results(convo, trace, content, calls, executor, on_event)

    # 达到最大工具轮次后，用已获取的数据直接收口输出最终回答。
    convo.append({"role": "user", "content": "请基于以上已经查询和计算好的结果，直接给出清晰、完整的最终回答。"})
    reply = raw_chat(p, model, convo, max_tokens=max_tokens, task=task)
    if reply.get("fallback_used") and not fallback_used:
        fallback_used = True
        fallback_reason = reply.get("fallback_reason")
    total_in += reply["input_tokens"] or 0
    total_out += reply["output_tokens"] or 0
    total_elapsed += reply["elapsed_seconds"]
    return {"content": reply["content"] or "", "input_tokens": total_in, "output_tokens": total_out,
            "reasoning_tokens": reply.get("reasoning_tokens"), "actual_model": reply["actual_model"],
            "finish_reason": reply["finish_reason"], "elapsed_seconds": total_elapsed,
            "tool_trace": trace, "rounds": max_rounds + 1,
            "fallback_used": fallback_used, "fallback_reason": fallback_reason}
