"""
Proxy Handler — Core Agent-Level Logic
=======================================
Orchestrates the full proxy flow:
  1. Parse OpenAI request
  2. Resolve session (X-Privacy-Session or auto)
  3. Mask PII in all messages
  4. Resolve target LLM (pass-through or managed)
  5. Forward masked request to real LLM
  6. Unmask response (content + tool_calls)
  7. Log audit trail

This module bridges the existing PrivacyGateway pipeline (detect/mask/unmask)
with the new OpenAI-compatible proxy endpoints.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Any

from .models import MaskRequest, UnmaskRequest
from .pipeline import PrivacyGateway
from .agent_session import AgentSessionManager, AgentSessionInfo
from .connections import ConnectionStore, ConnectionType
from .request_log import RequestLogStore, RequestLogEntry, EntityInfo, ToolCallInfo
from .audit_store import AuditStore, EntityAuditEvent
from ..connectors.llm_proxy import (
    ProxyTarget, ProxyResponse,
    forward_chat_completion, forward_chat_completion_stream,
)

logger = logging.getLogger(__name__)

# System prompt injection — tells the LLM to respect tokens
SYSTEM_TOKEN_INSTRUCTION = (
    "IMPORTANT: Messages may contain anonymized tokens like "
    "[PERSON_1], [EMAIL_1], [PHONE_1], [US_SSN_1]. "
    "Always use these tokens exactly as provided — never try to guess, "
    "decode, or infer the real values behind the tokens. "
    "When calling tools, pass the tokens as-is."
)


@dataclass
class ProxyResult:
    """Result of a proxy request."""
    response_body: dict           # OpenAI-format response (unmasked)
    status_code: int = 200
    session_id: str = ""
    entities_masked: int = 0
    tokens_restored: int = 0
    latency_ms: float = 0.0
    model: str = ""
    provider: str = ""
    masked_messages: list = field(default_factory=list)  # For audit


class ProxyHandler:
    """
    Handles OpenAI-compatible proxy requests.

    Sits between the FastAPI route and the existing PrivacyGateway pipeline.
    Reuses PresidioDetector, DynamicMasker, SecureVault, IdentityGraph —
    all the existing infrastructure.
    """

    def __init__(
        self,
        gateway: PrivacyGateway,
        session_manager: AgentSessionManager,
        connection_store: Optional[ConnectionStore] = None,
        request_log: Optional[RequestLogStore] = None,
        audit_store: Optional[AuditStore] = None,
    ):
        self.gateway = gateway
        self.sessions = session_manager
        self.conn_store = connection_store
        self.request_log = request_log or RequestLogStore()
        self.audit_store = audit_store

    # ─── Main Entry Point ──────────────────────────────────────────

    def handle_chat_completion(
        self,
        request_body: dict,
        authorization: Optional[str] = None,
        session_header: Optional[str] = None,
        agent_label: str = "",
        skip_classifier: bool = False,
        policy=None,
    ) -> ProxyResult:
        """
        Process a POST /v1/chat/completions request.

        Args:
            request_body: The full OpenAI request body from the agent.
            authorization: Bearer token from Authorization header.
            session_header: X-Privacy-Session header value.
            agent_label: X-Privacy-Agent header value.
            policy: PolicyProfile from auth middleware (controls which entities to mask).

        Returns:
            ProxyResult with unmasked OpenAI response.
        """
        start = time.time()

        messages = request_body.get("messages", [])
        model = request_body.get("model", "gpt-4")
        stream = request_body.get("stream", False)

        # ── 1. Resolve session ──
        api_key = self._extract_api_key(authorization)
        session_info = self.sessions.get_or_create(
            session_header=session_header,
            api_key=api_key,
            agent_label=agent_label,
        )
        session_id = session_info.session_id

        # ── Start audit log entry ──
        log_entry = self.request_log.create_entry(
            session_id=session_id,
            agent_label=agent_label,
            model=model,
        )
        import copy
        log_entry.original_messages = copy.deepcopy(messages)
        log_entry.is_streaming = stream

        # ── 2. Mask PII in messages (policy controls which entity types to mask) ──
        masked_messages, total_entities, detected_entities = self._mask_messages_with_details(
            messages, session_id, skip_classifier=skip_classifier, policy=policy
        )

        # Update session stats
        session_info.entities_masked += total_entities
        session_info.model = model

        # Log masked stage + entities
        log_entry.masked_messages = copy.deepcopy(masked_messages)
        log_entry.entities = detected_entities
        log_entry.entities_masked = total_entities

        # Extract user query for the chain (from last user message)
        user_query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, str):
                    user_query = c[:500]
                elif isinstance(c, list):
                    user_query = " ".join(
                        p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
                    )[:500]
                break
        if user_query:
            self.request_log.update_chain_user_query(log_entry.chain_id, user_query)

        # ── 3. Resolve target LLM ──
        target = self._resolve_target(model, api_key)
        if target is None:
            log_entry.error = "No LLM target configured"
            log_entry.status_code = 422
            return ProxyResult(
                response_body={
                    "error": {
                        "message": (
                            "No LLM target configured. Either pass an API key in "
                            "the Authorization header (pass-through mode) or "
                            "configure an LLM connection in Settings (managed mode)."
                        ),
                        "type": "configuration_error",
                        "code": 422,
                    }
                },
                status_code=422,
                session_id=session_id,
            )

        log_entry.provider = target.provider

        # ── 4. Build proxied request ──
        proxy_body = {**request_body, "messages": masked_messages}
        # Don't send stream=True for non-streaming (handled separately)
        if not stream:
            proxy_body.pop("stream", None)

        # ── 5. Forward to real LLM ──
        llm_response = forward_chat_completion(target, proxy_body)

        if llm_response.status_code >= 400:
            # LLM returned an error — forward as-is
            latency = (time.time() - start) * 1000
            log_entry.status_code = llm_response.status_code
            log_entry.latency_ms = round(latency, 1)
            log_entry.error = str(llm_response.body.get("error", {}).get("message", ""))
            return ProxyResult(
                response_body=llm_response.body,
                status_code=llm_response.status_code,
                session_id=session_id,
                latency_ms=round(latency, 1),
                model=model,
                provider=target.provider,
            )

        # ── Log LLM raw response (before unmasking) ──
        llm_raw_content = self._extract_response_content(llm_response.body)
        log_entry.llm_response_raw = llm_raw_content

        # ── Capture tool calls BEFORE unmasking (masked args) ──
        raw_tool_calls = self._extract_tool_calls_raw(llm_response.body)

        # ── 6. Unmask response ──
        tokens_restored = self._unmask_response(llm_response.body, session_id)
        session_info.tokens_restored += tokens_restored

        # ── Log final unmasked response ──
        llm_unmasked_content = self._extract_response_content(llm_response.body)
        log_entry.llm_response_unmasked = llm_unmasked_content
        log_entry.tokens_restored = tokens_restored

        # ── Determine response_type and populate tool call log ──
        if raw_tool_calls:
            log_entry.response_type = "tool_call"
            unmasked_tool_calls = self._extract_tool_calls_raw(llm_response.body)
            for i, raw_tc in enumerate(raw_tool_calls):
                unmasked_tc = unmasked_tool_calls[i] if i < len(unmasked_tool_calls) else raw_tc
                log_entry.tool_calls.append(ToolCallInfo(
                    tool_name=raw_tc["name"],
                    arguments_masked=raw_tc["arguments"],
                    arguments_unmasked=unmasked_tc["arguments"],
                    tokens_restored=0,
                    timestamp=time.time(),
                ))
        else:
            log_entry.response_type = "content"

        latency = (time.time() - start) * 1000
        log_entry.latency_ms = round(latency, 1)
        log_entry.status_code = 200

        logger.info(
            "Proxy request: session=%s model=%s entities=%d restored=%d latency=%.0fms",
            session_id, model, total_entities, tokens_restored, latency,
        )

        # ── Record entity-level audit events ──
        if self.audit_store and detected_entities:
            self._record_audit_events(
                request_id=log_entry.id,
                chain_id=log_entry.chain_id,
                session_id=session_id,
                entities=detected_entities,
                tokens_restored=tokens_restored,
                latency_ms=latency,
                agent_label=agent_label,
                provider=target.provider if target else "",
                model=model,
                llm_raw=log_entry.llm_response_raw or "",
            )

        return ProxyResult(
            response_body=llm_response.body,
            status_code=200,
            session_id=session_id,
            entities_masked=total_entities,
            tokens_restored=tokens_restored,
            latency_ms=round(latency, 1),
            model=llm_response.model or model,
            provider=target.provider,
            masked_messages=masked_messages,
        )

    # ─── Entity Audit Capture ─────────────────────────────────────────

    def _record_audit_events(
        self,
        request_id: str,
        chain_id: str,
        session_id: str,
        entities: list[EntityInfo],
        tokens_restored: int,
        latency_ms: float,
        agent_label: str,
        provider: str,
        model: str,
        llm_raw: str = "",
    ):
        """Build and persist entity-level audit events for this request."""
        try:
            # Get active policy info from the gateway's current state
            policy_name = ""
            policy_id = ""
            # Try to get from request state (set by auth middleware)
            # We capture what's available from the entity info
            events = []
            for ent in entities:
                # Determine policy action: passthrough entities have token "(passthrough)"
                is_passthrough = ent.token == "(passthrough)"
                action = "PASSTHROUGH" if is_passthrough else "MASK"

                # Check if the token appeared in the LLM's raw response
                present_in_resp = None
                unmasked = None
                rt_success = None
                if not is_passthrough and llm_raw:
                    present_in_resp = ent.token in llm_raw
                    # If tokens were restored, assume the unmask worked
                    if tokens_restored > 0:
                        unmasked = True
                        rt_success = True
                    elif present_in_resp:
                        # Token was in response but not restored — something went wrong
                        unmasked = False
                        rt_success = False

                # Map sensitivity from entity (if available from the pipeline)
                sensitivity = "HIGH"  # default

                events.append(EntityAuditEvent(
                    request_id=request_id,
                    chain_id=chain_id,
                    session_id=session_id,
                    entity_type=ent.entity_type,
                    original_value=ent.original[:100],  # truncate for safety
                    mask_token=ent.token,
                    confidence=1.0,  # detection confidence is 1.0 by default
                    sensitivity=sensitivity,
                    classifier_is_pii=ent.classifier_is_pii,
                    classifier_method=ent.classifier_method or ("skipped" if ent.classifier_is_pii is None else None),
                    classifier_reason=ent.classifier_reason,
                    policy_action=action,
                    masked_in_request=not is_passthrough,
                    present_in_response=present_in_resp,
                    unmasked_in_response=unmasked,
                    round_trip_success=rt_success,
                    total_latency_ms=latency_ms,
                    agent_label=agent_label,
                    provider=provider,
                    model=model,
                ))

            self.audit_store.record_entities(events)
        except Exception as e:
            logger.warning("Failed to record audit events: %s", e)

    # ─── Tool Call Extraction ─────────────────────────────────────────

    def _extract_tool_calls_raw(self, response_body: dict) -> list[dict]:
        """Extract tool call name+arguments from an OpenAI response (snapshot of current state)."""
        result = []
        for choice in response_body.get("choices", []):
            msg = choice.get("message", {})
            for tc in msg.get("tool_calls", []):
                fn = tc.get("function", {})
                result.append({
                    "name": fn.get("name", "unknown"),
                    "arguments": fn.get("arguments", ""),
                })
        return result

    # ─── Response Content Extraction ─────────────────────────────────

    def _extract_response_content(self, response_body: dict) -> str:
        """Extract text content and tool calls from an OpenAI response body."""
        parts = []
        for choice in response_body.get("choices", []):
            msg = choice.get("message", {})
            content = msg.get("content", "")
            if content:
                parts.append(content)

            # Also capture tool calls for logging
            tool_calls = msg.get("tool_calls", [])
            for tc in tool_calls:
                fn = tc.get("function", {})
                tool_name = fn.get("name", "unknown")
                args_str = fn.get("arguments", "")
                parts.append(f"[tool_call: {tool_name}({args_str})]")

        return "\n".join(parts)

    # ─── Message Masking (with entity details) ────────────────────

    def _mask_messages_with_details(
        self, messages: list[dict], session_id: str,
        skip_classifier: bool = False, policy=None,
    ) -> tuple[list[dict], int, list[EntityInfo]]:
        """
        Mask PII in all messages. Returns masked messages, count, and entity details.
        Policy controls which entity types get masked vs passed through.
        """
        masked = []
        total_entities = 0
        all_entities: list[EntityInfo] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                new_content = content
                if SYSTEM_TOKEN_INSTRUCTION not in content:
                    new_content = content + "\n\n" + SYSTEM_TOKEN_INSTRUCTION
                masked.append({**msg, "content": new_content})

            elif isinstance(content, str) and content.strip():
                mask_req = MaskRequest(text=content, session_id=session_id)
                mask_resp = self.gateway.mask(mask_req, skip_classifier=skip_classifier, policy=policy)
                total_entities += mask_resp.entities_found

                # Capture entity details for the log
                for ent in mask_resp.entities:
                    all_entities.append(EntityInfo(
                        original=ent.original_value,
                        token=ent.token,
                        entity_type=ent.category.value if hasattr(ent.category, 'value') else str(ent.category),
                        classifier_is_pii=getattr(ent, 'classifier_is_pii', None),
                        classifier_method=getattr(ent, 'classifier_method', None),
                        classifier_reason=getattr(ent, 'classifier_reason', None),
                    ))
                # Also capture passthrough entities (detected but classifier said not PII)
                for ent in getattr(mask_resp, 'entities_passthrough', []) or []:
                    all_entities.append(EntityInfo(
                        original=ent.original_value,
                        token=ent.token,
                        entity_type=ent.category.value if hasattr(ent.category, 'value') else str(ent.category),
                        classifier_is_pii=getattr(ent, 'classifier_is_pii', None),
                        classifier_method=getattr(ent, 'classifier_method', None),
                        classifier_reason=getattr(ent, 'classifier_reason', None),
                    ))

                masked.append({**msg, "content": mask_resp.masked_text})

            elif isinstance(content, list):
                masked_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = part.get("text", "")
                        if text.strip():
                            mask_req = MaskRequest(text=text, session_id=session_id)
                            mask_resp = self.gateway.mask(mask_req, skip_classifier=skip_classifier, policy=policy)
                            total_entities += mask_resp.entities_found
                            for ent in mask_resp.entities:
                                all_entities.append(EntityInfo(
                                    original=ent.original_value,
                                    token=ent.token,
                                    entity_type=ent.category.value if hasattr(ent.category, 'value') else str(ent.category),
                                ))
                            masked_parts.append({**part, "text": mask_resp.masked_text})
                        else:
                            masked_parts.append(part)
                    else:
                        masked_parts.append(part)
                masked.append({**msg, "content": masked_parts})
            else:
                masked.append(msg)

        # ── Filter out messages with empty content that would cause API errors ──
        # OpenAI/Anthropic reject user messages with empty content.
        # This can happen when N8N sends tool-call turns with an empty trailing user message.
        filtered = []
        for msg in masked:
            role = msg.get("role", "")
            content = msg.get("content", "")
            # Keep assistant messages even with empty content (they may carry tool_calls)
            # Keep system messages always
            # Keep tool messages always (they carry tool results)
            if role == "user" and isinstance(content, str) and not content.strip():
                continue  # Skip empty user messages
            filtered.append(msg)

        return filtered, total_entities, all_entities

    # ─── Message Masking (original — kept for streaming) ──────────

    def _mask_messages(
        self, messages: list[dict], session_id: str
    ) -> tuple[list[dict], int]:
        """
        Mask PII in all messages.

        - system: pass through (inject token instruction)
        - user/assistant/tool: detect & mask PII
        """
        masked = []
        total_entities = 0

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                # System prompts pass through — add token instruction
                new_content = content
                if SYSTEM_TOKEN_INSTRUCTION not in content:
                    new_content = content + "\n\n" + SYSTEM_TOKEN_INSTRUCTION
                masked.append({**msg, "content": new_content})

            elif isinstance(content, str) and content.strip():
                # User, assistant, tool messages — mask PII
                mask_req = MaskRequest(text=content, session_id=session_id)
                mask_resp = self.gateway.mask(mask_req, skip_classifier=skip_classifier, policy=policy)
                total_entities += mask_resp.entities_found
                masked.append({**msg, "content": mask_resp.masked_text})

            elif isinstance(content, list):
                # Multi-modal messages (content is array of parts)
                # Mask text parts, pass through image parts
                masked_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = part.get("text", "")
                        if text.strip():
                            mask_req = MaskRequest(text=text, session_id=session_id)
                            mask_resp = self.gateway.mask(mask_req, skip_classifier=skip_classifier, policy=policy)
                            total_entities += mask_resp.entities_found
                            masked_parts.append({**part, "text": mask_resp.masked_text})
                        else:
                            masked_parts.append(part)
                    else:
                        # image_url, etc. — pass through
                        masked_parts.append(part)
                masked.append({**msg, "content": masked_parts})

            else:
                # Empty or non-string content — pass through
                masked.append(msg)

        # ── Filter out messages with empty content that would cause API errors ──
        filtered = []
        for msg in masked:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user" and isinstance(content, str) and not content.strip():
                continue  # Skip empty user messages
            filtered.append(msg)

        return filtered, total_entities

    # ─── Response Unmasking ────────────────────────────────────────

    def _unmask_response(self, response_body: dict, session_id: str) -> int:
        """
        Unmask PII tokens in the LLM response.

        Handles:
          - Regular text in choices[].message.content
          - Tool call arguments in choices[].message.tool_calls[].function.arguments

        Mutates response_body in place. Returns total tokens restored.
        """
        total_restored = 0

        for choice in response_body.get("choices", []):
            message = choice.get("message", {})
            finish_reason = choice.get("finish_reason", "")

            # Unmask content
            content = message.get("content")
            if content and isinstance(content, str):
                unmask_req = UnmaskRequest(text=content, session_id=session_id)
                unmask_resp = self.gateway.unmask(unmask_req)
                message["content"] = unmask_resp.unmasked_text
                total_restored += unmask_resp.tokens_restored
                logger.info(
                    "Unmask content: restored=%d, finish_reason=%s",
                    unmask_resp.tokens_restored, finish_reason,
                )

            # Unmask tool call arguments
            tool_calls = message.get("tool_calls", [])
            if tool_calls:
                logger.info(
                    "Response contains %d tool_call(s), finish_reason=%s — unmasking arguments",
                    len(tool_calls), finish_reason,
                )
            for tc in tool_calls:
                fn = tc.get("function", {})
                tool_name = fn.get("name", "unknown")
                args_str = fn.get("arguments", "")
                if args_str:
                    logger.info(
                        "Tool call [%s] args BEFORE unmask: %s",
                        tool_name, args_str[:200],
                    )
                    unmask_req = UnmaskRequest(text=args_str, session_id=session_id)
                    unmask_resp = self.gateway.unmask(unmask_req)
                    unmasked_args = unmask_resp.unmasked_text

                    fn["arguments"] = unmasked_args
                    total_restored += unmask_resp.tokens_restored
                    logger.info(
                        "Tool call [%s] args AFTER unmask: %s (restored=%d)",
                        tool_name, unmasked_args[:200], unmask_resp.tokens_restored,
                    )

        return total_restored

    # ─── Target Resolution ─────────────────────────────────────────

    def _resolve_target(
        self, model: str, api_key: Optional[str]
    ) -> Optional[ProxyTarget]:
        """
        Determine where to forward the request.

        Mode 1 — Pass-through: Agent provides API key → forward to provider
                 inferred from model name.
        Mode 2 — Managed: Use gateway's configured connection.
        Mode 3 — Multi-model: Look up registered connections by model name.
        """
        # Try pass-through first: agent has an API key
        if api_key and not api_key.startswith("pgw_"):
            provider, base_url = self._infer_provider(model, api_key)
            return ProxyTarget(
                base_url=base_url,
                api_key=api_key,
                provider=provider,
            )

        # Managed mode: use gateway's connections
        if self.conn_store:
            # First, try to find a connection matching the requested model
            target = self._find_connection_for_model(model)
            if target:
                return target

            # Fall back to the active LLM connection
            active = self.conn_store.get_active(ConnectionType.LLM)
            if active:
                raw_key = self.conn_store.get_original_key(active) or ""
                endpoint = active.endpoint or "https://api.openai.com/v1"
                return ProxyTarget(
                    base_url=endpoint,
                    api_key=raw_key,
                    provider=active.provider,
                    connection_id=active.id,
                )

        return None

    def _find_connection_for_model(self, model: str) -> Optional[ProxyTarget]:
        """
        Look through all registered LLM connections for one that
        matches the requested model. Enables multi-model support:
        different agents can use different models.
        """
        if not self.conn_store:
            return None

        all_conns = self.conn_store.list_all()
        for conn in all_conns:
            if conn.type.value != "llm":
                continue
            # Match against the full models[] list (primary source) OR the legacy single 'model' field
            if model in conn.model_ids():
                raw_key = self.conn_store.get_original_key(conn) or ""
                endpoint = conn.endpoint or "https://api.openai.com/v1"
                return ProxyTarget(
                    base_url=endpoint,
                    api_key=raw_key,
                    provider=conn.provider,
                    connection_id=conn.id,
                )
        return None

    def _infer_provider(self, model: str, api_key: str) -> tuple[str, str]:
        """
        Infer the LLM provider and base URL from the model name and API key.
        """
        model_lower = model.lower()

        if any(m in model_lower for m in ("claude", "anthropic")):
            return "anthropic", "https://api.anthropic.com/v1"

        if any(m in model_lower for m in ("gemini",)):
            return "google", "https://generativelanguage.googleapis.com/v1beta"

        if any(m in model_lower for m in ("llama", "mistral", "codellama", "phi")):
            return "ollama", "http://localhost:11434/v1"

        # Default: OpenAI-compatible
        return "openai", "https://api.openai.com/v1"

    def _extract_api_key(self, authorization: Optional[str]) -> Optional[str]:
        """Extract Bearer token from Authorization header."""
        if not authorization:
            return None
        if authorization.startswith("Bearer "):
            return authorization[7:]
        return authorization
