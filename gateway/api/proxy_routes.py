"""
OpenAI-Compatible Proxy Routes
===============================
These endpoints implement the OpenAI API contract so that any agent
framework can use the Privacy Gateway by simply changing base_url.

Endpoints:
  POST /v1/chat/completions    Chat completions with PII masking
  GET  /v1/models              List available models
  POST /v1/embeddings          Embeddings with PII masking (future)

The agent sets:
    base_url = "http://gateway:7860/proxy/v1"

And everything just works — PII is masked before reaching the LLM,
and unmasked in the response before returning to the agent.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from fastapi import APIRouter, Request, Header
from fastapi.responses import JSONResponse, StreamingResponse

from ..core.proxy_handler import ProxyHandler
from ..core.stream_processor import StreamUnmasker
from ..core.auth import check_connection_allowed
from ..core.license import LicenseManager
from ..connectors.llm_proxy import (
    forward_chat_completion_stream, ProxyTarget,
)

logger = logging.getLogger(__name__)

proxy_router = APIRouter()

# These get set by main.py at startup
_proxy_handler: Optional[ProxyHandler] = None
_license_mgr: Optional[LicenseManager] = None


def init_proxy_handler(handler: ProxyHandler, license_mgr: Optional[LicenseManager] = None):
    """Called by main.py to inject dependencies."""
    global _proxy_handler, _license_mgr
    _proxy_handler = handler
    _license_mgr = license_mgr


def _license_block_response() -> Optional[JSONResponse]:
    """
    Returns a 402 Payment Required JSONResponse if the license is
    in a state that should block usage; None if we're allowed to serve.

    Called at the top of every PII-processing endpoint.
    """
    if _license_mgr is None:
        return None  # license manager not wired — fail open (dev mode)
    gate = _license_mgr.check_request_allowed()
    if gate.get("allowed"):
        return None
    return JSONResponse(
        status_code=402,
        content={
            "error": {
                "message": gate.get("reason", "License required."),
                "type": "license_required",
                "code": gate.get("status", "license_invalid"),
            }
        },
    )


# ─── POST /v1/chat/completions ─────────────────────────────────────

@proxy_router.post("/v1/chat/completions")
async def proxy_chat_completions(
    request: Request,
    authorization: Optional[str] = Header(None),
    x_privacy_session: Optional[str] = Header(None),
    x_privacy_agent: Optional[str] = Header(None),
    x_privacy_skip_classifier: Optional[str] = Header(None),
):
    """
    OpenAI-compatible chat completion endpoint with automatic PII masking.

    The agent sends a standard OpenAI request. The gateway:
      1. Masks PII in all messages
      2. Forwards masked request to the real LLM
      3. Unmasks response tokens
      4. Returns standard OpenAI response

    Headers:
      - Authorization: Bearer <api-key>  (pass-through to LLM, or gateway token)
      - X-Privacy-Session: <session-id>  (optional, for multi-turn consistency)
      - X-Privacy-Agent: <label>         (optional, for multi-agent tracking)
    """
    if not _proxy_handler:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": "Proxy handler not initialized", "type": "server_error"}},
        )

    # License gate — block if no valid license (trial expired, license
    # expired, grace exhausted, etc.). 402 Payment Required is the
    # right semantic code; tools that handle 4xx will surface it.
    blocked = _license_block_response()
    if blocked is not None:
        return blocked

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
        )

    # Validate required fields
    if "messages" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "messages is required", "type": "invalid_request_error"}},
        )
    if "model" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "model is required", "type": "invalid_request_error"}},
        )

    # ── LLM allowlist check (if per-key allowlist is set) ──
    model = body.get("model", "")
    api_key_hdr = None
    if authorization and authorization.startswith("Bearer "):
        api_key_hdr = authorization[7:]
    target_preview = _proxy_handler._resolve_target(model, api_key_hdr)
    if target_preview and target_preview.connection_id:
        blocked = check_connection_allowed(request, target_preview.connection_id)
        if blocked is not None:
            return blocked

    stream = body.get("stream", False)

    # Allow callers to skip the context classifier (e.g. for RAG chunks already
    # inside their perimeter — avoids N Phi-3 calls per request).
    skip_classifier = str(x_privacy_skip_classifier or "").lower() in ("1", "true", "yes")

    # Resolve policy from auth middleware (set by request.state.policy)
    policy = getattr(request.state, "policy", None)

    if stream:
        return await _handle_stream(body, authorization, x_privacy_session, x_privacy_agent, skip_classifier, policy=policy)
    else:
        return _handle_sync(body, authorization, x_privacy_session, x_privacy_agent, skip_classifier, policy=policy)


def _handle_sync(
    body: dict,
    authorization: Optional[str],
    session_header: Optional[str],
    agent_label: Optional[str],
    skip_classifier: bool = False,
    policy=None,
) -> JSONResponse:
    """Handle a non-streaming chat completion."""
    result = _proxy_handler.handle_chat_completion(
        request_body=body,
        authorization=authorization,
        session_header=session_header,
        agent_label=agent_label or "",
        skip_classifier=skip_classifier,
        policy=policy,
    )

    response = JSONResponse(
        status_code=result.status_code,
        content=result.response_body,
    )

    # Add privacy headers to response
    response.headers["X-Privacy-Session"] = result.session_id
    response.headers["X-Privacy-Entities-Masked"] = str(result.entities_masked)
    response.headers["X-Privacy-Tokens-Restored"] = str(result.tokens_restored)
    response.headers["X-Privacy-Latency-Ms"] = str(result.latency_ms)

    return response


async def _handle_stream(
    body: dict,
    authorization: Optional[str],
    session_header: Optional[str],
    agent_label: Optional[str],
    skip_classifier: bool = False,
    policy=None,
) -> StreamingResponse:
    """Handle a streaming chat completion with SSE."""
    import copy

    # ── 1. Mask messages (same as sync) ──
    messages = body.get("messages", [])
    model = body.get("model", "gpt-4")

    api_key = None
    if authorization and authorization.startswith("Bearer "):
        api_key = authorization[7:]

    session_info = _proxy_handler.sessions.get_or_create(
        session_header=session_header,
        api_key=api_key,
        agent_label=agent_label or "",
    )
    session_id = session_info.session_id

    # Use detailed masking for dashboard logging
    masked_messages, total_entities, detected_entities = _proxy_handler._mask_messages_with_details(
        messages, session_id, skip_classifier=skip_classifier, policy=policy
    )
    session_info.entities_masked += total_entities
    session_info.model = model

    # ── Create audit log entry for dashboard ──
    log_entry = _proxy_handler.request_log.create_entry(
        session_id=session_id,
        agent_label=agent_label or "",
        model=model,
    )
    log_entry.original_messages = copy.deepcopy(messages)
    log_entry.masked_messages = copy.deepcopy(masked_messages)
    log_entry.entities = detected_entities
    log_entry.entities_masked = total_entities
    log_entry.is_streaming = True

    # ── 2. Resolve target ──
    target = _proxy_handler._resolve_target(model, api_key)
    if target is None:
        log_entry.error = "No LLM target configured"
        log_entry.status_code = 422
        async def error_stream():
            error = json.dumps({
                "error": {"message": "No LLM target configured", "type": "configuration_error"}
            })
            yield f"data: {error}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    log_entry.provider = target.provider

    # ── 3. Build proxied request ──
    proxy_body = {**body, "messages": masked_messages, "stream": True}

    # ── 4. Stream with unmasking ──
    unmasker = StreamUnmasker(_proxy_handler.gateway, session_id)
    start_time = time.time()

    def generate():
        collected_raw_chunks = []      # LLM response tokens (before unmask)
        collected_unmasked_chunks = []  # Final response (after unmask)

        for sse_line in forward_chat_completion_stream(target, proxy_body):
            # Capture raw LLM chunk content
            if sse_line.startswith("data: ") and sse_line != "data: [DONE]":
                try:
                    chunk_data = json.loads(sse_line[6:])
                    delta = chunk_data.get("choices", [{}])[0].get("delta", {})
                    raw_content = delta.get("content", "")
                    if raw_content:
                        collected_raw_chunks.append(raw_content)
                except (json.JSONDecodeError, IndexError, KeyError):
                    pass

            for output_line in unmasker.process_line(sse_line):
                # Capture unmasked chunk content
                if output_line.startswith("data: ") and output_line != "data: [DONE]":
                    try:
                        chunk_data = json.loads(output_line[6:])
                        delta = chunk_data.get("choices", [{}])[0].get("delta", {})
                        unmasked_content = delta.get("content", "")
                        if unmasked_content:
                            collected_unmasked_chunks.append(unmasked_content)
                    except (json.JSONDecodeError, IndexError, KeyError):
                        pass
                yield output_line + "\n\n"

        # Flush remaining buffer
        for output_line in unmasker.flush():
            if output_line.startswith("data: ") and output_line != "data: [DONE]":
                try:
                    chunk_data = json.loads(output_line[6:])
                    delta = chunk_data.get("choices", [{}])[0].get("delta", {})
                    unmasked_content = delta.get("content", "")
                    if unmasked_content:
                        collected_unmasked_chunks.append(unmasked_content)
                except (json.JSONDecodeError, IndexError, KeyError):
                    pass
            yield output_line + "\n\n"

        # ── Finalize audit log ──
        log_entry.llm_response_raw = "".join(collected_raw_chunks)
        log_entry.llm_response_unmasked = "".join(collected_unmasked_chunks)
        log_entry.latency_ms = round((time.time() - start_time) * 1000, 1)
        log_entry.status_code = 200

    headers = {
        "X-Privacy-Session": session_id,
        "X-Privacy-Entities-Masked": str(total_entities),
    }

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers=headers,
    )


# ─── GET /v1/models ────────────────────────────────────────────────

@proxy_router.get("/v1/models")
async def proxy_list_models(
    authorization: Optional[str] = Header(None),
):
    """
    List available models.

    In pass-through mode: forwards to the real LLM provider.
    In managed mode: returns models from configured connections.
    """
    if not _proxy_handler:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": "Proxy handler not initialized"}},
        )

    # If we have a connection store, list registered models.
    # We aggregate across all LLM connections and all models[] entries.
    if _proxy_handler.conn_store:
        all_conns = _proxy_handler.conn_store.list_all()
        models = []
        seen = set()
        for conn in all_conns:
            if conn.type.value != "llm":
                continue
            # Full list from models[] with tags + legacy single-model fallback
            model_entries = list(conn.models or [])
            if not model_entries and conn.model:
                from ..core.connections import ModelConfig
                model_entries = [ModelConfig(id=conn.model, tags=[])]
            for m in model_entries:
                # Model IDs are globally unique in the dropdown; first-seen wins
                key = (m.id, conn.id)
                if key in seen:
                    continue
                seen.add(key)
                models.append({
                    "id": m.id,
                    "object": "model",
                    "owned_by": conn.provider,
                    "connection_id": conn.id,
                    "connection_name": conn.name,
                    "tags": list(m.tags or []),
                    "is_default": (m.id == conn.default_model),
                    "permission": [],
                })

        if models:
            return JSONResponse(content={
                "object": "list",
                "data": models,
            })

    # Fallback: try forwarding to the provider — but only if the key
    # looks like a real provider key (not a gateway pgw_ key).
    api_key = None
    if authorization and authorization.startswith("Bearer "):
        api_key = authorization[7:]

    if api_key and not api_key.startswith("pgw_"):
        from ..connectors.llm_proxy import forward_models_list
        target = ProxyTarget(
            base_url="https://api.openai.com/v1",
            api_key=api_key,
        )
        result = forward_models_list(target)
        return JSONResponse(
            status_code=result.status_code,
            content=result.body,
        )

    # Return a generic model entry so credential tests pass.
    # Actual model routing happens at chat-completion time based
    # on configured LLM connections in the gateway dashboard.
    return JSONResponse(content={
        "object": "list",
        "data": [
            {"id": "gateway-proxy", "object": "model", "owned_by": "privacy-gateway"},
        ],
    })


# ─── Proxy Stats ───────────────────────────────────────────────────

@proxy_router.get("/stats")
async def proxy_stats():
    """Return proxy session and usage statistics."""
    if not _proxy_handler:
        return JSONResponse(content={"status": "not_initialized"})

    return JSONResponse(content={
        "status": "active",
        **_proxy_handler.sessions.get_stats(),
    })
