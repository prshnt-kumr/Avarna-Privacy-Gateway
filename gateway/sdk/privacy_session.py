"""
PrivacySession — Core SDK Object
=================================
A session-scoped privacy context for agentic AI workflows.

Key design: one session per agent run → all tokens stay consistent.
The agent's tools run with REAL data inside the perimeter.
Only LLM calls cross the boundary, and they go through mask → LLM → unmask.

Architecture:
    ┌──────────────────────────────────────────────────────┐
    │  INTERNAL PERIMETER (your infrastructure)            │
    │                                                      │
    │  Agent Orchestrator                                  │
    │   ├── Tool calls (DB, API, email) → use REAL data    │
    │   └── LLM calls → go through PrivacySession         │
    │         ┌──────────────────────┐                     │
    │         │   Privacy Gateway    │                     │
    │         │   mask() ─┐         │                     │
    │         │           ▼         │                     │
    │         │    ┌──────────┐     │                     │
    │         │    │  Vault   │     │                     │
    │         │    │(encrypted)│     │                     │
    │         │    └──────────┘     │                     │
    │         │           │         │                     │
    │         │   unmask()◄─┘       │                     │
    │         └──────────────────────┘                     │
    │                   │  ▲                               │
    └───────────────────│──│───────────────────────────────┘
                        ▼  │
              ┌──────────────────┐
              │  External LLM    │
              │  (sees only      │
              │   [PERSON_1],    │
              │   [EMAIL_1]...)  │
              └──────────────────┘

Usage:
    # As context manager (recommended)
    with PrivacySession(gateway_url="http://localhost:7860") as session:
        masked = session.mask("Call John Smith at john@acme.com")
        # masked.masked_text = "Call [PERSON_1] at [EMAIL_1]"
        # ... send to LLM ...
        final = session.unmask(llm_response_text)
        # final = response with real PII restored

    # Or call_llm() for one-shot (mask → LLM → unmask automatically)
    with PrivacySession(gateway_url="http://localhost:7860") as session:
        result = session.call_llm(
            prompt="What is John's salary?",
            context="Employee John Smith earns $120k."
        )
        # result.final_response has PII restored
"""

from __future__ import annotations

import json
import logging
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Optional, Any

logger = logging.getLogger(__name__)


@dataclass
class MaskResult:
    """Result of masking a piece of text."""
    masked_text: str
    entities_found: int
    entities: list[dict] = field(default_factory=list)


@dataclass
class UnmaskResult:
    """Result of unmasking (restoring PII) in text."""
    unmasked_text: str
    tokens_restored: int


@dataclass
class LLMResult:
    """Result of a full mask → LLM → unmask cycle."""
    final_response: str          # PII restored
    llm_response_masked: str     # What the LLM actually returned (tokens only)
    masked_prompt: str           # What the LLM received as prompt
    masked_context: str          # What the LLM received as context
    entities: list[dict]         # All PII entities found
    session_id: str
    flow_steps: list[str]        # Audit trail


class PrivacySession:
    """
    A session-scoped privacy context for agentic AI workflows.

    One session = one agent run. Tokens stay consistent across all mask/unmask
    calls within the session ([PERSON_1] always maps to the same person).

    Can be used as a context manager or standalone.
    """

    def __init__(
        self,
        gateway_url: str = "http://localhost:7860",
        session_id: Optional[str] = None,
        timeout: int = 30,
    ):
        self.gateway_url = gateway_url.rstrip("/")
        self.session_id = session_id or str(uuid.uuid4())[:12]
        self.timeout = timeout
        self._all_entities: list[dict] = []
        self._step_log: list[str] = []
        self._call_count = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.destroy()
        return False

    # ─── Core: Mask ────────────────────────────────────────────────

    def mask(self, text: str) -> MaskResult:
        """
        Mask PII in text using the gateway.
        Uses the session's vault so tokens are consistent across calls.

        Args:
            text: Raw text that may contain PII.

        Returns:
            MaskResult with masked_text and entity list.
        """
        payload = {
            "text": text,
            "session_id": self.session_id,
        }

        data = self._api_call("POST", "/api/v1/mask", payload)

        result = MaskResult(
            masked_text=data["masked_text"],
            entities_found=data["entities_found"],
            entities=data.get("entities", []),
        )

        self._all_entities.extend(result.entities)
        self._step_log.append(
            f"mask: {result.entities_found} PII entities found in {len(text)} chars"
        )

        return result

    # ─── Core: Unmask ──────────────────────────────────────────────

    def unmask(self, text: str) -> UnmaskResult:
        """
        Restore PII tokens in text using the session vault.

        Args:
            text: Text containing tokens like [PERSON_1], [EMAIL_1].

        Returns:
            UnmaskResult with real PII restored.
        """
        payload = {
            "text": text,
            "session_id": self.session_id,
        }

        data = self._api_call("POST", "/api/v1/unmask", payload)

        result = UnmaskResult(
            unmasked_text=data["unmasked_text"],
            tokens_restored=data["tokens_restored"],
        )

        self._step_log.append(
            f"unmask: restored {result.tokens_restored} PII tokens"
        )

        return result

    # ─── Convenience: Full LLM Round-Trip ──────────────────────────

    def call_llm(
        self,
        prompt: str,
        context: str = "",
        system_prompt: str = "",
        llm_provider: str = "",
    ) -> LLMResult:
        """
        Full privacy-safe LLM call: mask → LLM → unmask.

        This uses the gateway's /process or /rag/process endpoint
        depending on whether context is provided.

        Args:
            prompt: User's question/instruction (may contain PII).
            context: Grounding context from tools/RAG (may contain PII).
            system_prompt: System prompt for the LLM.
            llm_provider: Override provider (default: use active connection).

        Returns:
            LLMResult with final_response (PII restored) and audit trail.
        """
        self._call_count += 1

        if context:
            return self._call_rag(prompt, context, llm_provider)
        else:
            return self._call_simple(prompt, llm_provider)

    def _call_simple(self, prompt: str, llm_provider: str) -> LLMResult:
        """Simple mask → LLM → unmask without context."""
        payload = {
            "text": prompt,
            "llm_provider": llm_provider or "",
            "session_id": self.session_id,
        }

        data = self._api_call("POST", "/api/v1/process", payload)

        result = LLMResult(
            final_response=data["final_response"],
            llm_response_masked=data["llm_response_masked"],
            masked_prompt=data["masked_text"],
            masked_context="",
            entities=data.get("pii_entities", []),
            session_id=data["session_id"],
            flow_steps=data.get("flow_steps", []),
        )

        self._all_entities.extend(result.entities)
        self._step_log.append(
            f"call_llm #{self._call_count}: simple, "
            f"{len(result.entities)} entities masked"
        )

        return result

    def _call_rag(self, prompt: str, context: str,
                  llm_provider: str) -> LLMResult:
        """RAG-aware mask → LLM → unmask with grounding context."""
        # Package context as a grounding doc
        docs = [{
            "content": context,
            "source": f"agent_step_{self._call_count}",
            "relevance_score": 1.0,
        }]

        payload = {
            "query": prompt,
            "grounding_docs": docs,
            "llm_provider": llm_provider or "",
            "session_id": self.session_id,
        }

        data = self._api_call("POST", "/api/v1/rag/process", payload)

        all_entities = data.get("query_entities", []) + data.get("doc_entities", [])
        masked_payload = data.get("masked_payload", {})

        result = LLMResult(
            final_response=data["final_response"],
            llm_response_masked=data.get("llm_response_masked", ""),
            masked_prompt=masked_payload.get("masked_query", ""),
            masked_context=masked_payload.get("masked_context", ""),
            entities=all_entities,
            session_id=data["session_id"],
            flow_steps=data.get("flow_steps", []),
        )

        self._all_entities.extend(result.entities)
        self._step_log.append(
            f"call_llm #{self._call_count}: RAG, "
            f"{len(result.entities)} entities masked"
        )

        return result

    # ─── Mask Tool Results ──────────────────────────────────────────

    def mask_tool_result(self, tool_name: str, result_text: str) -> MaskResult:
        """
        Mask PII in a tool's output before feeding it back to the LLM.

        In an agentic flow, tools (DB queries, API calls, file reads) return
        data with real PII. Before sending that back to the LLM as context,
        mask it through the same session so tokens stay consistent.

        Args:
            tool_name: Name of the tool (for audit logging).
            result_text: Raw tool output containing potential PII.

        Returns:
            MaskResult — use .masked_text when sending to LLM.
        """
        result = self.mask(result_text)
        self._step_log.append(
            f"mask_tool_result({tool_name}): {result.entities_found} entities"
        )
        return result

    # ─── Unmask Tool Arguments ──────────────────────────────────────

    def unmask_tool_args(self, tool_name: str, masked_args: str) -> str:
        """
        When the LLM decides to call a tool, its arguments contain tokens
        (e.g., "search CRM for [PERSON_1]"). Unmask them back to real values
        before executing the tool inside the perimeter.

        Args:
            tool_name: Name of the tool being called.
            masked_args: The LLM's tool arguments (may contain tokens).

        Returns:
            Real arguments with PII restored.
        """
        result = self.unmask(masked_args)
        self._step_log.append(
            f"unmask_tool_args({tool_name}): restored {result.tokens_restored} tokens"
        )
        return result.unmasked_text

    # ─── Session Management ─────────────────────────────────────────

    def destroy(self):
        """Destroy the vault session, wiping all PII mappings."""
        try:
            self._api_call("DELETE", f"/api/v1/session/{self.session_id}")
            self._step_log.append("session destroyed")
        except Exception as e:
            logger.warning("Failed to destroy session %s: %s", self.session_id, e)

    @property
    def audit_log(self) -> list[str]:
        """Full audit trail of all mask/unmask/call operations."""
        return list(self._step_log)

    @property
    def all_entities(self) -> list[dict]:
        """All PII entities detected across all calls in this session."""
        # Deduplicate by token
        seen = set()
        unique = []
        for e in self._all_entities:
            token = e.get("token", "")
            if token and token not in seen:
                seen.add(token)
                unique.append(e)
        return unique

    @property
    def entity_count(self) -> int:
        return len(self.all_entities)

    # ─── HTTP Helper ────────────────────────────────────────────────

    def _api_call(self, method: str, path: str,
                  payload: Optional[dict] = None) -> dict:
        """Make an HTTP call to the Privacy Gateway API."""
        url = f"{self.gateway_url}{path}"

        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
        else:
            body = None

        req = urllib.request.Request(
            url,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"} if body else {},
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status == 204:
                    return {}
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            error_body = e.read().decode() if e.fp else str(e)
            raise RuntimeError(
                f"Gateway API error {e.code} on {method} {path}: {error_body}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Gateway connection failed ({method} {url}): {e}"
            ) from e
