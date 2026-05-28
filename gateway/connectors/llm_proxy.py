"""
LLM Proxy — Raw HTTP Forwarder
===============================
Forwards OpenAI-format requests to the real LLM provider.
Handles both synchronous and streaming (SSE) responses.

This is NOT a connector/adapter — it forwards the ENTIRE OpenAI request
as-is (with masked content). The existing LLM adapters in llm.py
construct their own request bodies. This module preserves the agent's
original request shape.

Supported targets:
  - OpenAI API (api.openai.com)
  - Any OpenAI-compatible API (Ollama, vLLM, LiteLLM, etc.)
  - Anthropic (via OpenAI compatibility layer or native)
  - Azure OpenAI
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Optional, Generator

logger = logging.getLogger(__name__)


@dataclass
class ProxyTarget:
    """Where to forward the request."""
    base_url: str           # e.g. "https://api.openai.com/v1"
    api_key: str            # Bearer token
    provider: str = "openai"  # for logging
    connection_id: str = ""  # id of the ConnectionConfig this target came from (empty for pass-through)
    extra_headers: dict = None

    def __post_init__(self):
        self.base_url = self.base_url.rstrip("/")
        if self.extra_headers is None:
            self.extra_headers = {}


@dataclass
class ProxyResponse:
    """Response from the forwarded LLM call."""
    status_code: int
    body: dict
    latency_ms: float
    provider: str
    model: str = ""


# ──────────────────────────────────────────────────────────────────
# OpenAI ↔ Anthropic Translator
# ──────────────────────────────────────────────────────────────────
#
# Agents talk to us in OpenAI format (messages=[{role,content}]). Anthropic's
# native Messages API expects a different shape (system prompt is a separate
# field, no 'system' role in messages, different response structure).
# These helpers bridge the two so Anthropic connections "just work".

def _openai_to_anthropic_request(openai_body: dict) -> dict:
    """
    Convert OpenAI /chat/completions body → Anthropic /v1/messages body.

    Handles full translation including:
    - system role → top-level system field
    - tools (OpenAI function calling) → Anthropic tools format
    - tool_choice → Anthropic tool_choice
    - assistant messages with tool_calls → Anthropic tool_use content blocks
    - tool role messages → Anthropic tool_result content blocks
    """
    messages_in = openai_body.get("messages", [])
    system_parts = []
    messages_out = []

    for m in messages_in:
        role = m.get("role")
        content = m.get("content", "")

        if role == "system":
            system_parts.append(content if isinstance(content, str) else json.dumps(content))

        elif role == "assistant":
            # Check if this assistant message contains tool_calls (OpenAI format)
            tool_calls = m.get("tool_calls", [])
            if tool_calls:
                # Convert OpenAI tool_calls → Anthropic tool_use content blocks
                blocks = []
                # Include any text content first
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    args_str = fn.get("arguments", "{}")
                    try:
                        args = json.loads(args_str) if isinstance(args_str, str) else args_str
                    except (json.JSONDecodeError, ValueError):
                        args = {"raw": args_str}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": args,
                    })
                messages_out.append({"role": "assistant", "content": blocks})
            else:
                messages_out.append({"role": role, "content": content})

        elif role == "tool":
            # OpenAI tool result → Anthropic tool_result content block
            tool_call_id = m.get("tool_call_id", "")
            tool_content = content if isinstance(content, str) else json.dumps(content)
            messages_out.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": tool_content,
                }],
            })

        elif role == "function":
            # Legacy OpenAI function result → same as tool result
            fn_name = m.get("name", "")
            messages_out.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": fn_name,  # best effort — legacy format lacks IDs
                    "content": content if isinstance(content, str) else json.dumps(content),
                }],
            })

        elif role == "user":
            messages_out.append({"role": role, "content": content})

    # Merge consecutive same-role messages (Anthropic requires alternating roles)
    merged = []
    for msg in messages_out:
        if merged and merged[-1]["role"] == msg["role"]:
            # Merge content
            prev = merged[-1]["content"]
            curr = msg["content"]
            if isinstance(prev, str) and isinstance(curr, str):
                merged[-1]["content"] = prev + "\n\n" + curr
            elif isinstance(prev, list) and isinstance(curr, list):
                merged[-1]["content"] = prev + curr
            elif isinstance(prev, str) and isinstance(curr, list):
                merged[-1]["content"] = [{"type": "text", "text": prev}] + curr
            elif isinstance(prev, list) and isinstance(curr, str):
                merged[-1]["content"] = prev + [{"type": "text", "text": curr}]
        else:
            merged.append(msg)

    result = {
        "model": openai_body.get("model", "claude-sonnet-4-20250514"),
        "messages": merged or [{"role": "user", "content": ""}],
        "max_tokens": openai_body.get("max_tokens", 1024),
    }

    if system_parts:
        result["system"] = "\n\n".join(system_parts)
    if "temperature" in openai_body:
        result["temperature"] = openai_body["temperature"]
    if openai_body.get("stream"):
        result["stream"] = True

    # ── Convert tools (OpenAI → Anthropic format) ──
    openai_tools = openai_body.get("tools", [])
    if openai_tools:
        anthropic_tools = []
        for t in openai_tools:
            if t.get("type") == "function":
                fn = t["function"]
                anthropic_tools.append({
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                })
        if anthropic_tools:
            result["tools"] = anthropic_tools

    # ── Convert tool_choice ──
    tc = openai_body.get("tool_choice")
    if tc and openai_tools:
        if tc == "auto":
            result["tool_choice"] = {"type": "auto"}
        elif tc == "none":
            result["tool_choice"] = {"type": "none"}
        elif tc == "required":
            result["tool_choice"] = {"type": "any"}
        elif isinstance(tc, dict) and tc.get("type") == "function":
            result["tool_choice"] = {"type": "tool", "name": tc["function"]["name"]}

    return result


def _anthropic_to_openai_response(anthropic_body: dict, model: str) -> dict:
    """
    Convert Anthropic Messages API response → OpenAI /chat/completions body.

    Handles:
    - text content blocks → message.content
    - tool_use content blocks → message.tool_calls (OpenAI function calling format)
    - stop_reason mapping: end_turn→stop, tool_use→tool_calls
    """
    content_blocks = anthropic_body.get("content", [])
    text_parts = []
    tool_calls = []

    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            # Convert Anthropic tool_use → OpenAI tool_calls format
            tool_calls.append({
                "id": block.get("id", ""),
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {})),
                },
            })

    text = "".join(text_parts)
    usage = anthropic_body.get("usage", {}) or {}

    # Map Anthropic stop_reason → OpenAI finish_reason
    stop_reason = anthropic_body.get("stop_reason", "end_turn")
    if stop_reason == "tool_use":
        finish_reason = "tool_calls"
    elif stop_reason == "end_turn":
        finish_reason = "stop"
    elif stop_reason == "max_tokens":
        finish_reason = "length"
    else:
        finish_reason = stop_reason

    message = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = tool_calls

    return {
        "id": anthropic_body.get("id", "chatcmpl-unknown"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": anthropic_body.get("model", model),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


def forward_chat_completion(
    target: ProxyTarget,
    request_body: dict,
    timeout: int = 120,
) -> ProxyResponse:
    """
    Forward a /chat/completions request to the real LLM.

    Args:
        target: Where to send it (URL, key, headers).
        request_body: The full OpenAI request body (with masked messages).
        timeout: HTTP timeout in seconds.

    Returns:
        ProxyResponse with the LLM's response.
    """
    # Route Anthropic to its native /v1/messages API with OpenAI↔Anthropic translation
    if target.provider == "anthropic":
        return _forward_to_anthropic(target, request_body, timeout)

    url = f"{target.base_url}/chat/completions"
    body = json.dumps(request_body).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {target.api_key}",
    }
    headers.update(target.extra_headers)

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")

    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            latency = (time.time() - start) * 1000

            model = data.get("model", request_body.get("model", "unknown"))
            return ProxyResponse(
                status_code=resp.status,
                body=data,
                latency_ms=round(latency, 1),
                provider=target.provider,
                model=model,
            )
    except urllib.error.HTTPError as e:
        latency = (time.time() - start) * 1000
        error_body = e.read().decode() if e.fp else str(e)
        logger.error(
            "LLM proxy error %d from %s (%.0fms): %s",
            e.code, target.provider, latency, error_body[:200],
        )
        # Return error as a structured response so the proxy route
        # can forward it to the agent in OpenAI error format
        try:
            error_json = json.loads(error_body)
        except (json.JSONDecodeError, ValueError):
            error_json = {"error": {"message": error_body, "type": "proxy_error", "code": e.code}}

        return ProxyResponse(
            status_code=e.code,
            body=error_json,
            latency_ms=round(latency, 1),
            provider=target.provider,
        )
    except Exception as e:
        latency = (time.time() - start) * 1000
        logger.error("LLM proxy connection failed to %s: %s", target.provider, e)
        return ProxyResponse(
            status_code=502,
            body={"error": {"message": f"Gateway failed to reach LLM: {e}", "type": "proxy_error"}},
            latency_ms=round(latency, 1),
            provider=target.provider,
        )


def _forward_to_anthropic(
    target: ProxyTarget,
    openai_body: dict,
    timeout: int = 120,
) -> ProxyResponse:
    """
    Forward an OpenAI-format request to Anthropic's native Messages API,
    translating request + response so the caller stays OpenAI-compatible.
    """
    anthropic_body = _openai_to_anthropic_request(openai_body)
    # Strip stream flag; streaming handled separately
    anthropic_body.pop("stream", None)

    url = f"{target.base_url}/v1/messages"
    body = json.dumps(anthropic_body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-api-key": target.api_key,
        "anthropic-version": "2023-06-01",
    }
    headers.update(target.extra_headers)

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read())
            latency = (time.time() - start) * 1000
            translated = _anthropic_to_openai_response(raw, openai_body.get("model", ""))
            return ProxyResponse(
                status_code=resp.status,
                body=translated,
                latency_ms=round(latency, 1),
                provider=target.provider,
                model=translated.get("model", ""),
            )
    except urllib.error.HTTPError as e:
        latency = (time.time() - start) * 1000
        err_body = e.read().decode() if e.fp else str(e)
        logger.error(
            "Anthropic proxy error %d (%.0fms): %s", e.code, latency, err_body[:200]
        )
        try:
            err_json = json.loads(err_body)
            # Wrap Anthropic error into OpenAI error shape for consistent agent handling
            ant_err = err_json.get("error", err_json) if isinstance(err_json, dict) else {}
            openai_err = {"error": {
                "message": ant_err.get("message") or err_body[:500],
                "type": ant_err.get("type") or "anthropic_error",
                "code": e.code,
            }}
        except (json.JSONDecodeError, ValueError):
            openai_err = {"error": {"message": err_body, "type": "anthropic_error", "code": e.code}}
        return ProxyResponse(
            status_code=e.code,
            body=openai_err,
            latency_ms=round(latency, 1),
            provider=target.provider,
        )
    except Exception as e:
        latency = (time.time() - start) * 1000
        logger.error("Anthropic proxy connection failed: %s", e)
        return ProxyResponse(
            status_code=502,
            body={"error": {"message": f"Gateway failed to reach Anthropic: {e}", "type": "proxy_error"}},
            latency_ms=round(latency, 1),
            provider=target.provider,
        )


def forward_chat_completion_stream(
    target: ProxyTarget,
    request_body: dict,
    timeout: int = 120,
) -> Generator[str, None, None]:
    """
    Forward a streaming /chat/completions request.

    Yields raw SSE lines from the LLM. The caller (stream_processor)
    handles unmasking tokens in the chunks.

    Yields:
        Individual SSE lines like 'data: {"choices": [...]}'
    """
    # Anthropic streaming needs a different protocol (event-stream with
    # content_block_delta events). For now we fall back to non-streaming for
    # Anthropic and emit the full response as a single SSE chunk.
    if target.provider == "anthropic":
        resp = _forward_to_anthropic(target, {**request_body, "stream": False}, timeout)
        content = ""
        try:
            content = resp.body["choices"][0]["message"]["content"]
        except Exception:
            content = json.dumps(resp.body)
        chunk = {
            "id": resp.body.get("id", "chatcmpl-anthropic"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": resp.body.get("model", request_body.get("model", "")),
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": None,
            }],
        }
        yield f"data: {json.dumps(chunk)}"
        # Emit the finish marker
        finish = {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        yield f"data: {json.dumps(finish)}"
        yield "data: [DONE]"
        return

    url = f"{target.base_url}/chat/completions"

    # Ensure streaming is on
    request_body["stream"] = True
    body = json.dumps(request_body).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {target.api_key}",
    }
    headers.update(target.extra_headers)

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)

        # Read SSE stream line by line
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if line:
                yield line

        resp.close()

    except urllib.error.HTTPError as e:
        error_body = e.read().decode() if e.fp else str(e)
        logger.error("LLM stream error %d: %s", e.code, error_body[:200])
        # Yield an error event so the client knows what happened
        error_data = json.dumps({
            "error": {"message": error_body[:500], "type": "proxy_stream_error", "code": e.code}
        })
        yield f"data: {error_data}"
        yield "data: [DONE]"

    except Exception as e:
        logger.error("LLM stream connection failed: %s", e)
        error_data = json.dumps({
            "error": {"message": str(e), "type": "proxy_stream_error"}
        })
        yield f"data: {error_data}"
        yield "data: [DONE]"


def forward_models_list(target: ProxyTarget, timeout: int = 15) -> ProxyResponse:
    """Forward a GET /models request to list available models."""
    url = f"{target.base_url}/models"
    headers = {
        "Authorization": f"Bearer {target.api_key}",
    }
    headers.update(target.extra_headers)

    req = urllib.request.Request(url, headers=headers, method="GET")

    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            latency = (time.time() - start) * 1000
            return ProxyResponse(
                status_code=resp.status,
                body=data,
                latency_ms=round(latency, 1),
                provider=target.provider,
            )
    except Exception as e:
        latency = (time.time() - start) * 1000
        return ProxyResponse(
            status_code=502,
            body={"error": {"message": str(e), "type": "proxy_error"}},
            latency_ms=round(latency, 1),
            provider=target.provider,
        )
