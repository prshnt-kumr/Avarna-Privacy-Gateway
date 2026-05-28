"""
Agent Privacy Middleware
========================
Generic middleware for agentic AI workflows.

Works with ANY agent framework (LangChain, AutoGen, CrewAI, Semantic Kernel,
or your own). The middleware provides two hook points:

  1. before_llm(messages) → masks all PII before it reaches the LLM
  2. after_llm(response)  → unmasks tokens in the LLM's response
  3. before_tool(name, args) → unmasks tokens in tool arguments
  4. after_tool(name, result) → masks PII in tool output

This creates the Dual-Context pattern:

    Agent Orchestrator
        │
        ├── LLM calls:  real data ──[before_llm]──▶ masked ──▶ LLM
        │                           ◀──[after_llm]── masked ◀── LLM
        │
        ├── Tool calls: [before_tool] unmasks args ──▶ Tool (real data)
        │               [after_tool] masks results ◀── Tool (real data)
        │
        └── Final output: [after_llm] restores PII for user

Example with LangChain:
    middleware = AgentPrivacyMiddleware(gateway_url="http://localhost:7860")

    # In your custom LLM wrapper or callback:
    def invoke(messages):
        masked = middleware.before_llm(messages)
        response = real_llm.invoke(masked)
        return middleware.after_llm(response)

Example with raw agent loop:
    middleware = AgentPrivacyMiddleware(gateway_url="http://localhost:7860")

    while not done:
        # Mask before LLM
        masked_msgs = middleware.before_llm(messages)
        llm_output = call_openai(masked_msgs)

        if llm_output.tool_call:
            # Unmask tool args, execute, mask results
            real_args = middleware.before_tool("search_crm", llm_output.tool_args)
            tool_result = search_crm(**real_args)
            masked_result = middleware.after_tool("search_crm", str(tool_result))
            messages.append({"role": "tool", "content": masked_result})
        else:
            # Unmask final response for user
            final = middleware.after_llm(llm_output.text)
            # final contains the unmasked response for the user
            done = True

    middleware.close()
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional, Any, Union

from .privacy_session import PrivacySession, MaskResult

logger = logging.getLogger(__name__)


@dataclass
class MiddlewareStats:
    """Running stats for the middleware."""
    llm_calls: int = 0
    tool_calls: int = 0
    total_entities_masked: int = 0
    total_tokens_restored: int = 0


class AgentPrivacyMiddleware:
    """
    Generic privacy middleware for agentic AI workflows.

    Drop this into any agent loop. It intercepts the data flowing between
    the orchestrator, the LLM, and the tools — masking PII at the boundary
    and unmasking it when data returns to the perimeter.

    Args:
        gateway_url: Privacy Gateway URL.
        session_id: Optional session ID for token consistency.
        system_prompt_injection: If True, automatically adds a token-preservation
            instruction to system messages.
    """

    SYSTEM_PROMPT_SUFFIX = (
        "\n\nIMPORTANT: Messages may contain anonymized tokens like "
        "[PERSON_1], [EMAIL_1], [PHONE_1]. Always use these tokens exactly "
        "as provided — never try to guess, decode, or infer the real values "
        "behind the tokens. When calling tools, pass the tokens as-is."
    )

    def __init__(
        self,
        gateway_url: str = "http://localhost:7860",
        session_id: Optional[str] = None,
        system_prompt_injection: bool = True,
    ):
        self._session = PrivacySession(
            gateway_url=gateway_url,
            session_id=session_id,
        )
        self._inject_system = system_prompt_injection
        self._stats = MiddlewareStats()

    # ─── LLM Boundary ──────────────────────────────────────────────

    def before_llm(
        self,
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """
        OUTBOUND: Mask PII in messages before they go to the LLM.

        Call this right before sending messages to the LLM API.
        Returns a new list with all user/assistant/tool content masked.
        System messages pass through with an optional token instruction.

        Args:
            messages: Chat messages [{"role": "...", "content": "..."}]

        Returns:
            New list with PII masked. Same structure, safe to send to LLM.
        """
        self._stats.llm_calls += 1
        masked = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                new_content = content
                if self._inject_system and self.SYSTEM_PROMPT_SUFFIX not in content:
                    new_content = content + self.SYSTEM_PROMPT_SUFFIX
                masked.append({**msg, "content": new_content})
            else:
                # Mask user, assistant, and tool messages
                result = self._session.mask(content)
                self._stats.total_entities_masked += result.entities_found
                masked.append({**msg, "content": result.masked_text})

        return masked

    def after_llm(self, response_text: str) -> str:
        """
        INBOUND: Unmask PII tokens in the LLM's response.

        Call this on the LLM's response text before showing to the user
        or before further processing that needs real data.

        Args:
            response_text: The LLM's response (contains tokens like [PERSON_1]).

        Returns:
            Text with real PII restored from the vault.
        """
        result = self._session.unmask(response_text)
        self._stats.total_tokens_restored += result.tokens_restored
        return result.unmasked_text

    # ─── Tool Boundary ──────────────────────────────────────────────

    def before_tool(self, tool_name: str, args: Union[str, dict]) -> Union[str, dict]:
        """
        Unmask PII tokens in tool arguments before execution.

        When the LLM decides to call a tool, its arguments contain tokens
        (e.g., "search for [PERSON_1]"). This restores them to real values
        so the tool can execute properly inside the perimeter.

        Args:
            tool_name: Tool being called (for audit trail).
            args: Tool arguments (string or dict).

        Returns:
            Arguments with real PII restored. Same type as input.
        """
        self._stats.tool_calls += 1

        if isinstance(args, dict):
            # Unmask each string value in the dict
            restored = {}
            for key, val in args.items():
                if isinstance(val, str):
                    restored[key] = self._session.unmask_tool_args(
                        f"{tool_name}.{key}", val
                    )
                else:
                    restored[key] = val
            return restored
        else:
            return self._session.unmask_tool_args(tool_name, str(args))

    def after_tool(self, tool_name: str, result: str) -> str:
        """
        Mask PII in tool output before feeding it back to the LLM.

        Tools return real data (names, emails, etc.). Before sending this
        back to the LLM as context, mask it so the LLM only sees tokens.

        Args:
            tool_name: Tool that was called (for audit trail).
            result: Raw tool output containing potential PII.

        Returns:
            Masked text safe to send to the LLM.
        """
        mask_result = self._session.mask_tool_result(tool_name, result)
        self._stats.total_entities_masked += mask_result.entities_found
        return mask_result.masked_text

    # ─── Convenience: One-Shot ──────────────────────────────────────

    def wrap_llm_call(
        self,
        messages: list[dict[str, str]],
        llm_fn: Any,
    ) -> str:
        """
        Convenience: mask → call LLM → unmask in one step.

        Args:
            messages: Chat messages to send.
            llm_fn: Callable that takes masked messages and returns response text.
                    Signature: (messages: list[dict]) -> str

        Returns:
            Final response with PII restored.
        """
        masked_messages = self.before_llm(messages)
        raw_response = llm_fn(masked_messages)
        return self.after_llm(raw_response)

    # ─── Session / Lifecycle ────────────────────────────────────────

    @property
    def session(self) -> PrivacySession:
        """Access the underlying PrivacySession."""
        return self._session

    @property
    def stats(self) -> MiddlewareStats:
        """Running statistics."""
        return self._stats

    @property
    def audit_log(self) -> list[str]:
        """Full audit trail."""
        return self._session.audit_log

    def close(self):
        """Destroy the session, wiping all PII mappings."""
        self._session.destroy()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
