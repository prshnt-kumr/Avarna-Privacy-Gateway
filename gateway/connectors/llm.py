"""
LLM Connector Adapters
======================
Standard interface for calling any LLM provider.
Each adapter takes masked text (no real PII) and returns the LLM response.

Supported: OpenAI, Anthropic, Google Gemini, Azure OpenAI, Ollama, HuggingFace, Custom.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


class LLMResponse:
    """Standard response from any LLM adapter."""
    def __init__(self, text: str, model: str, provider: str,
                 tokens_used: int = 0, raw: Optional[dict] = None):
        self.text = text
        self.model = model
        self.provider = provider
        self.tokens_used = tokens_used
        self.raw = raw or {}


class BaseLLMAdapter(ABC):
    """Abstract LLM adapter — all providers implement this."""

    @abstractmethod
    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        """Send prompt to LLM. Returns LLMResponse."""
        ...

    @abstractmethod
    def test_connection(self) -> tuple[bool, str]:
        """Test the connection. Returns (success, message)."""
        ...


# ─── OpenAI ─────────────────────────────────────────────────────────

class OpenAIAdapter(BaseLLMAdapter):
    def __init__(self, api_key: str, model: str = "gpt-4",
                 endpoint: str = "https://api.openai.com/v1", **kwargs):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint.rstrip("/")

    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        import urllib.request

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {prompt}"})
        else:
            messages.append({"role": "user", "content": prompt})

        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 1024),
        }).encode()

        req = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())

        text = data["choices"][0]["message"]["content"]
        tokens = data.get("usage", {}).get("total_tokens", 0)
        return LLMResponse(text=text, model=self.model, provider="openai",
                           tokens_used=tokens, raw=data)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.call("Say 'connection OK' in exactly two words.",
                             system_prompt="You are a test bot.")
            return True, f"Connected to {self.model}: {resp.text[:50]}"
        except Exception as e:
            return False, str(e)


# ─── Anthropic ──────────────────────────────────────────────────────

class AnthropicAdapter(BaseLLMAdapter):
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514",
                 endpoint: str = "https://api.anthropic.com", **kwargs):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint.rstrip("/")

    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        import urllib.request

        user_content = f"Context:\n{context}\n\nQuestion: {prompt}" if context else prompt

        body = json.dumps({
            "model": self.model,
            "max_tokens": kwargs.get("max_tokens", 1024),
            "system": system_prompt or "You are a helpful assistant.",
            "messages": [{"role": "user", "content": user_content}],
        }).encode()

        req = urllib.request.Request(
            f"{self.endpoint}/v1/messages",
            data=body,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())

        text = data["content"][0]["text"]
        tokens = data.get("usage", {}).get("input_tokens", 0) + \
                 data.get("usage", {}).get("output_tokens", 0)
        return LLMResponse(text=text, model=self.model, provider="anthropic",
                           tokens_used=tokens, raw=data)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.call("Say 'connection OK' in exactly two words.")
            return True, f"Connected to {self.model}: {resp.text[:50]}"
        except Exception as e:
            return False, str(e)


# ─── Google Gemini ──────────────────────────────────────────────────

class GoogleGeminiAdapter(BaseLLMAdapter):
    def __init__(self, api_key: str, model: str = "gemini-pro",
                 endpoint: str = "https://generativelanguage.googleapis.com/v1beta",
                 **kwargs):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint.rstrip("/")

    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        import urllib.request

        content = f"{system_prompt}\n\n{context}\n\n{prompt}" if context else prompt

        body = json.dumps({
            "contents": [{"parts": [{"text": content}]}],
        }).encode()

        url = f"{self.endpoint}/models/{self.model}:generateContent?key={self.api_key}"
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())

        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return LLMResponse(text=text, model=self.model, provider="google", raw=data)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.call("Say 'connection OK' in exactly two words.")
            return True, f"Connected to {self.model}: {resp.text[:50]}"
        except Exception as e:
            return False, str(e)


# ─── Azure OpenAI ───────────────────────────────────────────────────

class AzureOpenAIAdapter(BaseLLMAdapter):
    def __init__(self, api_key: str, model: str = "gpt-4",
                 endpoint: str = "", **kwargs):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.api_version = kwargs.get("api_version", "2024-02-01")

    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        import urllib.request

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        user_content = f"Context:\n{context}\n\nQuestion: {prompt}" if context else prompt
        messages.append({"role": "user", "content": user_content})

        body = json.dumps({"messages": messages, "max_tokens": 1024}).encode()
        url = f"{self.endpoint}/openai/deployments/{self.model}/chat/completions?api-version={self.api_version}"
        req = urllib.request.Request(url, data=body, headers={
            "api-key": self.api_key,
            "Content-Type": "application/json",
        })
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())

        text = data["choices"][0]["message"]["content"]
        return LLMResponse(text=text, model=self.model, provider="azure_openai", raw=data)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.call("Say 'connection OK' in exactly two words.")
            return True, f"Connected: {resp.text[:50]}"
        except Exception as e:
            return False, str(e)


# ─── Ollama (Local) ─────────────────────────────────────────────────

class OllamaAdapter(BaseLLMAdapter):
    def __init__(self, model: str = "llama3",
                 endpoint: str = "http://localhost:11434", **kwargs):
        self.model = model
        self.endpoint = endpoint.rstrip("/")

    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        import urllib.request

        content = f"{context}\n\n{prompt}" if context else prompt
        body = json.dumps({
            "model": self.model,
            "prompt": content,
            "system": system_prompt,
            "stream": False,
        }).encode()

        req = urllib.request.Request(
            f"{self.endpoint}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())

        return LLMResponse(text=data["response"], model=self.model,
                           provider="ollama", raw=data)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.call("Say hello.")
            return True, f"Connected to Ollama ({self.model}): {resp.text[:50]}"
        except Exception as e:
            return False, str(e)


# ─── Custom (any OpenAI-compatible API) ─────────────────────────────

class CustomLLMAdapter(BaseLLMAdapter):
    def __init__(self, api_key: str = "", model: str = "",
                 endpoint: str = "", **kwargs):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.headers = kwargs.get("headers", {})

    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        import urllib.request

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        user_content = f"Context:\n{context}\n\n{prompt}" if context else prompt
        messages.append({"role": "user", "content": user_content})

        body = json.dumps({"model": self.model, "messages": messages}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.headers)

        req = urllib.request.Request(
            f"{self.endpoint}/chat/completions", data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())

        text = data["choices"][0]["message"]["content"]
        return LLMResponse(text=text, model=self.model, provider="custom", raw=data)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.call("Say 'connection OK'.")
            return True, f"Connected: {resp.text[:50]}"
        except Exception as e:
            return False, str(e)


# ─── Mock (for testing without real LLM) ────────────────────────────

class MockLLMAdapter(BaseLLMAdapter):
    def call(self, prompt: str, context: str = "",
             system_prompt: str = "", **kwargs) -> LLMResponse:
        if context:
            text = (f"Based on the context provided, here is what I found "
                    f"regarding your query: {prompt}. The documents contain "
                    f"relevant information. Please review the details.")
        else:
            text = (f"Based on your request, I recommend the following "
                    f"regarding: {prompt}")
        return LLMResponse(text=text, model="mock", provider="mock")

    def test_connection(self) -> tuple[bool, str]:
        return True, "Mock adapter always succeeds"


# ─── Factory ────────────────────────────────────────────────────────

ADAPTER_MAP = {
    "openai": OpenAIAdapter,
    "anthropic": AnthropicAdapter,
    "google": GoogleGeminiAdapter,
    "azure_openai": AzureOpenAIAdapter,
    "ollama": OllamaAdapter,
    "huggingface": CustomLLMAdapter,
    "custom": CustomLLMAdapter,
    "mock": MockLLMAdapter,
}


def create_llm_adapter(provider: str, api_key: str = "",
                        model: str = "", endpoint: str = "",
                        **kwargs) -> BaseLLMAdapter:
    """Factory: create the right adapter for a provider."""
    adapter_cls = ADAPTER_MAP.get(provider, CustomLLMAdapter)
    init_kwargs = {"model": model, "endpoint": endpoint, **kwargs}
    if api_key:
        init_kwargs["api_key"] = api_key
    # Filter out empty strings for adapters that don't need certain params
    init_kwargs = {k: v for k, v in init_kwargs.items() if v}
    return adapter_cls(**init_kwargs)
