"""Small standard-library OpenRouter client for full-grid evaluation."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def load_env(path: Path) -> None:
    """Load simple KEY=VALUE entries without replacing environment overrides."""
    if not path.exists():
        return
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"invalid environment entry at {path}:{number}")
        key, value = (part.strip() for part in line.split("=", 1))
        if not key:
            raise ValueError(f"empty environment key at {path}:{number}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def config_from_env(model: str | None, max_tokens: int | None, effort: str | None) -> dict[str, Any]:
    config = {
        "api_key": os.environ.get("OPENROUTER_API_KEY", "").strip(),
        "model": model or os.environ.get("OPENROUTER_MODEL", "").strip(),
        "base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
        "site_url": os.environ.get("OPENROUTER_SITE_URL", "").strip(),
        "app_name": os.environ.get("OPENROUTER_APP_NAME", "Sudoku full-grid benchmark"),
        "max_tokens": max_tokens if max_tokens is not None else int(os.environ.get("OPENROUTER_MAX_TOKENS", "8192")),
        "reasoning_effort": effort if effort is not None else os.environ.get("OPENROUTER_REASONING_EFFORT", "").strip(),
        "temperature": float(os.environ.get("OPENROUTER_TEMPERATURE", "0")),
        "timeout": float(os.environ.get("OPENROUTER_TIMEOUT_SECONDS", "180")),
        "max_retries": int(os.environ.get("OPENROUTER_MAX_RETRIES", "5")),
        "request_delay": float(os.environ.get("OPENROUTER_REQUEST_DELAY_SECONDS", "0.25")),
    }
    if not config["model"]:
        raise ValueError("specify --model-id or OPENROUTER_MODEL")
    if config["max_tokens"] <= 0 or config["timeout"] <= 0:
        raise ValueError("OpenRouter max tokens and timeout must be positive")
    if config["max_retries"] < 0 or config["request_delay"] < 0:
        raise ValueError("OpenRouter retries and request delay must be non-negative")
    return config


def model_info(config: dict[str, Any]) -> dict[str, Any]:
    """Read the public catalog; this does not perform billed inference."""
    with urlopen(f"{config['base_url']}/models", timeout=config["timeout"]) as response:
        models = json.loads(response.read().decode("utf-8"))["data"]
    for model in models:
        if model["id"] == config["model"]:
            return model
    raise ValueError(f"model is not in the OpenRouter catalog: {config['model']}")


def estimate_cost(
    model: dict[str, Any], count: int, input_tokens: int, output_tokens: int, max_tokens: int
) -> dict[str, Any]:
    pricing = model["pricing"]
    prompt_rate = float(pricing["prompt"])
    completion_rate = float(pricing["completion"])
    request_rate = float(pricing.get("request", "0"))
    if min(prompt_rate, completion_rate, request_rate) < 0:
        raise ValueError("model catalog does not provide fixed non-negative pricing")
    def total(tokens: int) -> float:
        return count * (input_tokens * prompt_rate + tokens * completion_rate + request_rate)
    return {
        "model_id": model["id"],
        "examples": count,
        "estimated_input_tokens_per_case": input_tokens,
        "estimated_billed_output_tokens_per_case": output_tokens,
        "max_output_tokens_per_case": max_tokens,
        "input_usd_per_million": prompt_rate * 1_000_000,
        "output_usd_per_million": completion_rate * 1_000_000,
        "estimated_cost_usd": total(output_tokens),
        "cost_at_output_cap_usd": total(max_tokens),
        "caveat": "Output includes reasoning tokens. Input is estimated, not a hard bound; excludes retries, caching discounts, and credit-purchase fees.",
    }


def request_body(messages: list[dict[str, str]], config: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    supported = model.get("supported_parameters", [])
    body = {
        "model": config["model"],
        "messages": messages,
        "max_tokens": config["max_tokens"],
        "stream": False,
        "provider": {"allow_fallbacks": False, "require_parameters": True},
    }
    if "temperature" in supported:
        body["temperature"] = config["temperature"]
    if config["reasoning_effort"]:
        if "reasoning" not in supported:
            raise ValueError(f"{config['model']} does not advertise reasoning support")
        body["reasoning"] = {"effort": config["reasoning_effort"], "exclude": True}
    # Deliberately no response_format: the task requires plain digits, not JSON.
    return body


def generate(
    messages: list[dict[str, str]], config: dict[str, Any], model: dict[str, Any]
) -> dict[str, Any]:
    if not config["api_key"]:
        raise ValueError("OPENROUTER_API_KEY is missing from the environment")
    payload = json.dumps(request_body(messages, config, model)).encode("utf-8")
    headers = {"Authorization": f"Bearer {config['api_key']}", "Content-Type": "application/json"}
    if config["site_url"]:
        headers["HTTP-Referer"] = config["site_url"]
    if config["app_name"]:
        headers["X-Title"] = config["app_name"]
    for attempt in range(config["max_retries"] + 1):
        try:
            request = Request(f"{config['base_url']}/chat/completions", data=payload, headers=headers, method="POST")
            with urlopen(request, timeout=config["timeout"]) as response:
                body = json.loads(response.read().decode("utf-8"))
            break
        except HTTPError as error:
            # Only explicit rate-limit/server errors are retried. A network
            # timeout may already have been billed, so propagate it for review.
            if (error.code != 429 and error.code < 500) or attempt == config["max_retries"]:
                raise RuntimeError(f"OpenRouter HTTP {error.code}; no prediction saved") from error
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            delay = float(retry_after) if retry_after.isdigit() else 2**attempt
            time.sleep(min(delay, 60.0))
    if body.get("error"):
        raise RuntimeError("OpenRouter returned an API error; no prediction saved")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("OpenRouter response has no choices; no prediction saved")
    choice = choices[0]
    if choice.get("error"):
        raise RuntimeError("OpenRouter returned a generation error; no prediction saved")
    message = choice.get("message", {})
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str))
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise RuntimeError("OpenRouter response content is not text")
    # Empty, refused, and truncated answers count as failures, not paid retries.
    return {
        "raw_output": content,
        "generated_text": content,
        "generated_token_ids": None,
        "response_id": body.get("id"),
        "response_model": body.get("model"),
        "response_provider": body.get("provider"),
        "finish_reason": choice.get("finish_reason"),
        "refusal": message.get("refusal"),
        "usage": body.get("usage") or {},
    }


def summarize_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    usages = [record.get("usage") or {} for record in records]
    costs = [usage["cost"] for usage in usages if isinstance(usage.get("cost"), (int, float))]
    return {
        "prompt_tokens": sum(usage.get("prompt_tokens", 0) or 0 for usage in usages),
        "completion_tokens": sum(usage.get("completion_tokens", 0) or 0 for usage in usages),
        "reasoning_tokens": sum((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for usage in usages),
        "reported_cost_usd": sum(costs) if costs else None,
        "examples_with_reported_cost": len(costs),
        "note": "Reported usage covers saved responses only; failed/retried requests may incur additional charges.",
    }
