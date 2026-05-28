"""
PrivacyOpenAI — Drop-in OpenAI Wrapper
=======================================
Wraps the OpenAI Python SDK so every chat completion call is
automatically privacy-protected. Just swap the import:

BEFORE:
    from openai import OpenAI
    client = OpenAI()
    response = client.chat.completions.create(...)

AFTER:
    from gateway.sdk import PrivacyOpenAI
    client = PrivacyOpenAI(api_key="sk-...")
    response = client.chat(messages=[...])
    # response.final = PII restored
    # response.masked = what the LLM actually saw
    # The LLM NEVER received real PII

This wrapper:
  1. Intercepts messages before they reach OpenAI
  2. Masks all PII in user/assistant messages
  3. Sends masked messages to OpenAI
  4. Unmasks PII in the response
  5. Returns both masked and unmasked versions

Works the same way for Anthropic/Google — use the PrivacySession
directly for those (or build similar wrappers).
"""

from __future__ import annotations

import json
import logging
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, Any

from .privacy_session import PrivacySession

logger = logging.getLogger(__name__)


@dataclass
class PrivacyChatResponse:
    """Response from a privacy-wrapped chat completion."""
    final: str                    # PII restored — show this to the user
    masked: str                   # What the LLM returned (tokens only)
    masked_messages: list[dict]   # The messages the LLM actually received
    entities: list[dict]          # All PII entities detected
    session_id: str
    raw_openai_response: dict = field(default_factory=dict)  # Full OpenAI response


class PrivacyOpenAI:
    """
    Drop-in OpenAI wrapper with automatic PII masking.

    Every message is routed through the Privacy Gateway before reaching
    OpenAI. The LLM only sees tokens like [PERSON_1], [EMAIL_1].

    Args:
        api_key: OpenAI API key.
        model: Model to use (default: gpt-4).
        gateway_url: Privacy Gateway URL (default: http://localhost:7860).
        session: Optional existing PrivacySession for token consistency.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4",
        gateway_url: str = "http://localhost:7860",
        endpoint: str = "https://api.openai.com/v1",
        session: Optional[PrivacySession] = None,
    ):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self._session = session or PrivacySession(gateway_url=gateway_url)
        self._owns_session = session is None

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs,
    ) -> PrivacyChatResponse:
        """
        Send a chat completion with automatic PII masking.

        Args:
            messages: List of {"role": "...", "content": "..."} dicts.
            temperature: Sampling temperature.
            max_tokens: Max tokens in response.

        Returns:
            PrivacyChatResponse with .final (PII restored) and .masked.
        """
        # Step 1: Mask PII in all user/assistant messages
        masked_messages = []
        all_entities = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                # System prompts pass through — they're from the developer,
                # not from user data. Inject the token-preservation instruction.
                system_content = content
                if "[PERSON_" not in content and "[EMAIL_" not in content:
                    system_content += (
                        "\n\nIMPORTANT: The user's message contains anonymized "
                        "tokens like [PERSON_1], [EMAIL_1]. Use these tokens "
                        "exactly as-is — never try to guess the real values."
                    )
                masked_messages.append({"role": "system", "content": system_content})
            else:
                # User and assistant messages get masked
                mask_result = self._session.mask(content)
                masked_messages.append({"role": role, "content": mask_result.masked_text})
                all_entities.extend(mask_result.entities)

        # Step 2: Call OpenAI with masked messages
        openai_body = {
            "model": self.model,
            "messages": masked_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        body = json.dumps(openai_body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        with urllib.request.urlopen(req, timeout=60) as resp:
            raw_response = json.loads(resp.read())

        llm_text = raw_response["choices"][0]["message"]["content"]

        # Step 3: Unmask PII in the response
        unmask_result = self._session.unmask(llm_text)

        return PrivacyChatResponse(
            final=unmask_result.unmasked_text,
            masked=llm_text,
            masked_messages=masked_messages,
            entities=all_entities,
            session_id=self._session.session_id,
            raw_openai_response=raw_response,
        )

    @property
    def session(self) -> PrivacySession:
        """Access the underlying PrivacySession for advanced use."""
        return self._session

    def close(self):
        """Destroy the session if we own it."""
        if self._owns_session:
            self._session.destroy()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
