"""Magpie OpenAI 兼容网关的单次调用；不重试。"""
from __future__ import annotations

from time import perf_counter

import requests

DEFAULT_MODEL = "opencode-go/deepseek-v4.1-flash"
BASE_URL = "http://127.0.0.1:3425/v1"


def chat(messages, model=DEFAULT_MODEL, json_schema=None, max_tokens=4000, thinking=None):
    """返回内容、输入/输出 token、实际模型及秒数；thinking 可显式传 enabled。"""
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               "thinking": {"type": "disabled"} if thinking is None else thinking}
    if json_schema is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "daily_view", "strict": True, "schema": json_schema}}
    start = perf_counter()
    response = requests.post(BASE_URL + "/chat/completions", json=payload, timeout=240)
    response.raise_for_status()
    body = response.json()
    return {"content": body["choices"][0]["message"]["content"],
            "input_tokens": body["usage"]["prompt_tokens"],
            "output_tokens": body["usage"]["completion_tokens"],
            "actual_model": body["model"], "finish_reason": body["choices"][0]["finish_reason"],
            "elapsed_seconds": perf_counter() - start}
