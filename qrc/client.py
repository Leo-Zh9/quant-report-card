import json
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from .llama import URL

THINK = re.compile(r"<think>.*?</think>", re.S)


def chat(messages: list, max_tokens: int, tools: list | None = None, template_kwargs: dict | None = None) -> dict:
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1, "seed": 0}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    r = requests.post(f"{URL}/v1/chat/completions", json=body, timeout=1800)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        args = c["function"].get("arguments") or "{}"
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            args = {"__unparsed__": args}
        calls.append({"name": c["function"]["name"], "arguments": args})
    return {
        "content": THINK.sub("", msg.get("content") or "").strip(),
        "tool_calls": calls,
        "finish_reason": data["choices"][0].get("finish_reason"),
        "prompt_tokens": data.get("usage", {}).get("prompt_tokens"),
        "completion_tokens": data.get("usage", {}).get("completion_tokens"),
    }


def run_all(fn, items: list, workers: int) -> list:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))
