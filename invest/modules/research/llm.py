"""模型调用：服务商和每项任务用哪个模型都在 数据\\设置\\模型.json，工作台"模型设置"页里改。

所有服务商都走 OpenAI 兼容的 /chat/completions；不重试。
"""
from __future__ import annotations

import json
from time import perf_counter

import requests

from invest.platform.runtime.paths import DATA_ROOT

SETTINGS_FILE = DATA_ROOT / "设置" / "模型.json"

# 常见服务商的 OpenAI 兼容地址；json_mode：schema = 支持 json_schema 严格输出，object = 只支持 json_object。
PRESETS = [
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
}


def _default():
    magpie = dict(PRESETS[0], api_key="", model_opts={"opencode-go/deepseek-v4.1-flash": {"reasoning": "off"}})
    return {"providers": [magpie],
            "tasks": {task: {"provider": "magpie", "model": magpie["models"][0]} for task in TASKS}}


def load_settings():
    if not SETTINGS_FILE.exists():
        return _default()
    return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))


def save_settings(settings):
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


def provider(settings, provider_id):
    return next(p for p in settings["providers"] if p["id"] == provider_id)


def task_target(task):
    """某项任务当前用的服务商和模型。"""
    settings = load_settings()
    choice = settings["tasks"][task]
    return provider(settings, choice["provider"]), choice["model"]


def task_label(task):
    p, model = task_target(task)
    return f"{p['name']} · {model}"


def _headers(p):
    return {"Authorization": f"Bearer {p['api_key']}"} if p.get("api_key") else {}


def model_opts(p, model):
    """某个模型的设置：context 上下文、max_output 单次最多输出（空 = 程序默认）、limit_output 模型输出上限、
    reasoning 思考强度、levels 服务商报的可选档位。"""
    return {"context": None, "max_output": None, "limit_output": None, "reasoning": "default", "levels": [],
            **p.get("model_opts", {}).get(model, {})}


def level_choices(opts):
    return ["default", "off"] + (opts["levels"] or FALLBACK_LEVELS)


def list_models(p):
    """服务商 /models 返回的模型，带上下文、输出上限和思考档位（服务商给了才有）。"""
    response = requests.get(p["base_url"].rstrip("/") + "/models", headers=_headers(p), timeout=20)
    response.raise_for_status()
    out = []
    for item in response.json()["data"]:
        levels = item.get("reasoning_levels") or [x["effort"] for x in item.get("supported_reasoning_levels") or []]
        out.append({"id": item["id"], "label": item.get("display_name") or "",
                    "context": item.get("context_length") or item.get("context_window") or item.get("max_input_tokens"),
                    "limit_output": item.get("max_output_tokens") or (item.get("top_provider") or {}).get("max_completion_tokens"),
                    "levels": levels, "reasoning": item.get("reasoning")})
    return sorted(out, key=lambda m: m["id"])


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
    """单次最多输出：填了用填的；没填用程序默认，开思考时至少 16000（思考也占输出）；不超过模型上限。"""
    n = opts["max_output"] or (max(default, 16000) if opts["reasoning"] not in ("default", "off") else default)
    return min(n, opts["limit_output"]) if opts["limit_output"] else n


def raw_chat(p, model, messages, json_schema=None, max_tokens=4000, opts=None):
    opts = opts or model_opts(p, model)
    max_tokens = effective_max_tokens(opts, max_tokens)
    if opts["context"]:
        estimate = int(sum(len(m["content"]) for m in messages) * 0.6)
        if estimate + max_tokens > opts["context"]:
            raise ValueError(f"输入约 {estimate} token + 输出上限 {max_tokens} 超过 {model} 的上下文 {opts['context']}，"
                             "换上下文更长的模型或调小单次最多输出")
    params = {"max_tokens": max_tokens, **reasoning_params(p, opts["reasoning"])}
    payload = {"model": model, "messages": messages, **params}
    if json_schema is not None:
        if p.get("json_mode", "schema") == "schema":
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": json_schema}}
        else:
            payload["response_format"] = {"type": "json_object"}
            messages = [dict(messages[0], content=messages[0]["content"] + "\n只输出一个 JSON 对象，结构照这个 JSON Schema：\n"
                             + json.dumps(json_schema, ensure_ascii=False))] + messages[1:]
            payload["messages"] = messages
    start = perf_counter()
    response = requests.post(p["base_url"].rstrip("/") + "/chat/completions", json=payload,
                             headers=_headers(p), timeout=600)
    response.raise_for_status()
    body = response.json()
    usage = body["usage"]
    return {"content": body["choices"][0]["message"]["content"],
            "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "actual_model": body.get("model", model), "finish_reason": body["choices"][0]["finish_reason"],
            "elapsed_seconds": perf_counter() - start, "params": params}


def chat(messages, task, json_schema=None, max_tokens=4000):
    """按任务取服务商和模型调用；返回内容、输入/输出 token、实际模型及秒数。"""
    p, model = task_target(task)
    return raw_chat(p, model, messages, json_schema=json_schema, max_tokens=max_tokens)
