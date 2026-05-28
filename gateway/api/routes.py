"""
FastAPI Routes for the Privacy Gateway
=======================================
Exposes the gateway's mask/unmask/process pipeline as REST endpoints.
"""

from datetime import datetime
from fastapi import APIRouter, HTTPException, Request

from ..core.models import (
    MaskRequest, MaskResponse,
    UnmaskRequest, UnmaskResponse,
    GatewayRequest, GatewayResponse,
    RAGMaskRequest, RAGGatewayResponse,
    HealthResponse,
)
from ..core.pipeline import PrivacyGateway
from ..core.vault import SessionExpiredError
from ..core.connections import ConnectionStore
from ..core.policy_engine import PolicyBlockedError

router = APIRouter()

# Shared connection store — same instance used by gateway + connections_routes
import os as _os
_conn_path = _os.environ.get("GATEWAY_DATA_DIR", "/app/data") + "/connections.enc"
connection_store = ConnectionStore(storage_path=_conn_path)
gateway = PrivacyGateway(vault_ttl=3600, min_confidence=0.5,
                         connection_store=connection_store)


# ─── Health Check ───────────────────────────────────────────────────

_instance_id = None

def _get_instance_id() -> str:
    """Stable instance ID — persists across requests within one process."""
    global _instance_id
    if _instance_id is None:
        import uuid, os
        _instance_id = os.environ.get("INSTANCE_ID", f"gw-{uuid.uuid4().hex[:8]}")
    return _instance_id


@router.get("/health", response_model=HealthResponse)
async def health():
    """
    Health check — suitable for load balancer health probes.
    Reports instance ID, database status, and vault state.
    """
    stats = gateway.get_stats()
    db_type = "none"
    storage_mode = "in-memory"
    try:
        from ..db.engine import get_db_manager
        db_mgr = get_db_manager()
        if db_mgr and db_mgr.is_available:
            db_type = db_mgr.db_type
            storage_mode = "database"
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        version="0.7.0",
        instance_id=_get_instance_id(),
        vault_sessions=stats["active_sessions"],
        timestamp=datetime.utcnow().isoformat(),
        detection_engine=gateway.detector.engine_name,
        database=db_type,
        storage_mode=storage_mode,
    )


@router.get("/ready")
async def readiness():
    """
    Kubernetes-style readiness probe.
    Returns 200 if the instance can serve traffic; 503 otherwise.

    Checks:
      - Gateway pipeline is initialized
      - Database is reachable (if configured)
    """
    checks = {
        "gateway": gateway is not None,
        "detector": gateway.detector is not None if gateway else False,
    }

    try:
        from ..db.engine import get_db_manager
        db_mgr = get_db_manager()
        if db_mgr:
            checks["database"] = db_mgr.is_available
        else:
            checks["database"] = None  # Not configured — OK
    except Exception:
        checks["database"] = None

    is_ready = checks["gateway"] and checks["detector"]
    if checks.get("database") is False:
        is_ready = False  # DB configured but not reachable

    from fastapi.responses import JSONResponse
    status_code = 200 if is_ready else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "ready": is_ready,
            "instance_id": _get_instance_id(),
            "checks": checks,
        },
    )


@router.get("/metadata/status")
async def metadata_status():
    """Check metadata service (PostgreSQL) connectivity."""
    from ..core.metadata_store import MetadataStore
    store = MetadataStore()
    available = store.is_available()
    if available:
        stats = store.get_stats()
        return {
            "status": "connected",
            "database": "PostgreSQL",
            "tables": stats,
        }
    return {
        "status": "unavailable",
        "database": "PostgreSQL",
        "note": "Gateway operates with in-memory fallback when metadata service is down",
    }


# ─── Step 3: Outbound — Mask PII ───────────────────────────────────

@router.post("/mask", response_model=MaskResponse)
async def mask_pii(request: MaskRequest, raw_request: Request):
    """
    OUTBOUND: Detect and mask PII in text before sending to an LLM.

    Send your user query here. Returns masked text with tokens like
    [PERSON_1], [EMAIL_1] and a session_id for later unmasking.

    Policy enforcement: if the API key has a policy attached, only
    entity types enabled in that policy's entity_rules will be masked.
    """
    try:
        policy = getattr(raw_request.state, "policy", None)
        return gateway.mask(request, policy=policy)
    except PolicyBlockedError as e:
        raise HTTPException(status_code=422, detail={
            "error": "policy_blocked",
            "message": str(e),
            "rule": e.rule,
            "criticality": e.criticality,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Step 6: Inbound — Unmask/Restore PII ──────────────────────────

@router.post("/unmask", response_model=UnmaskResponse)
async def unmask_pii(request: UnmaskRequest):
    """
    INBOUND: Restore PII tokens in an LLM response using the vault.

    Pass the LLM's response (containing tokens) and the session_id.
    Real PII is looked up from the encrypted vault and restored.
    """
    try:
        return gateway.unmask(request)
    except SessionExpiredError as e:
        raise HTTPException(status_code=410, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Full Round-Trip Demo ──────────────────────────────────────────

@router.post("/process", response_model=GatewayResponse)
async def process_full(request: GatewayRequest, raw_request: Request):
    """
    Full end-to-end Privacy Gateway flow:

    ① User query → ③ Mask PII → ④ Send to LLM → ⑤ LLM responds →
    ⑥ Unmask → ⑦ Return to user

    Uses a mock LLM for the PoC. In production, configure llm_provider
    to route to OpenAI, Anthropic, Google, etc.
    """
    try:
        policy = getattr(raw_request.state, "policy", None)
        return gateway.process(request, policy=policy)
    except PolicyBlockedError as e:
        raise HTTPException(status_code=422, detail={
            "error": "policy_blocked",
            "message": str(e),
            "rule": e.rule,
            "criticality": e.criticality,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── RAG-Aware Full Pipeline ───────────────────────────────────────

@router.post("/rag/process", response_model=RAGGatewayResponse)
async def process_rag(request: RAGMaskRequest, raw_request: Request):
    """
    Full RAG-aware Privacy Gateway flow (Approach A — Dual-Path):

    ① User query arrives (may contain PII)
    ② Semantic search runs with ORIGINAL query (inside perimeter)
    ③ Retrieved grounding docs returned (may contain PII)
    ④ OUTBOUND: Mask BOTH query AND grounding docs (shared session)
    ⑤ [Masked Query + Masked Context] → External LLM (zero real PII)
    ⑥ LLM responds (still masked tokens)
    ⑦ INBOUND: Unmask response
    ⑧ User receives response with real data restored

    Send query + grounding_docs (from your vector DB). The gateway
    masks everything in one session so tokens stay consistent.
    """
    try:
        policy = getattr(raw_request.state, "policy", None)
        return gateway.process_rag(request, policy=policy)
    except PolicyBlockedError as e:
        raise HTTPException(status_code=422, detail={
            "error": "policy_blocked",
            "message": str(e),
            "rule": e.rule,
            "criticality": e.criticality,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Session Management ────────────────────────────────────────────

@router.delete("/session/{session_id}")
async def destroy_session(session_id: str):
    """Securely destroy a vault session and all its PII mappings."""
    try:
        gateway.destroy_session(session_id)
        return {"status": "destroyed", "session_id": session_id}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/stats")
async def vault_stats():
    """Get vault + cache statistics."""
    return gateway.get_stats()


# ─── Classification Cache ────────────────────────────────────────

@router.get("/cache/stats")
async def cache_stats():
    """Get classification cache performance statistics."""
    return gateway.classification_cache.get_stats()


@router.delete("/cache")
async def cache_clear():
    """Clear the in-memory classification cache."""
    count = gateway.classification_cache.clear()
    return {"status": "cleared", "entries_removed": count}


# ─── Knowledge Graph (Apache AGE) ─────────────────────────────────

@router.get("/graph/status")
async def graph_status():
    """Check if the Apache AGE knowledge graph is available and return stats."""
    from ..core.metadata_store import MetadataStore
    store = MetadataStore()
    return store.get_graph_status()


@router.get("/graph/session/{session_id}")
async def graph_session(session_id: str):
    """
    Get the full knowledge graph for a vault session.
    Returns nodes and edges for D3.js visualization.
    """
    from ..core.metadata_store import MetadataStore
    store = MetadataStore()
    data = store.get_session_graph(session_id)
    if not data or (not data.get("nodes") and not data.get("edges")):
        raise HTTPException(status_code=404, detail=f"No graph data for session {session_id}")
    return data


@router.get("/graph/person/{person_name}")
async def graph_person(person_name: str):
    """
    Multi-hop query: get all relationships for a person.
    Useful for identity resolution and audit trails.
    """
    from ..core.metadata_store import MetadataStore
    store = MetadataStore()
    data = store.get_person_graph(person_name)
    if not data:
        raise HTTPException(status_code=404, detail=f"No graph data for person '{person_name}'")
    return data


@router.get("/graph/all")
async def graph_all_sessions():
    """
    Get the combined knowledge graph across ALL sessions.
    Falls back to metadata service /graph/status for node/edge counts.
    """
    from ..core.metadata_store import MetadataStore
    store = MetadataStore()
    status = store.get_graph_status()
    if not status.get("available"):
        return {"nodes": [], "edges": [], "status": "graph_unavailable"}
    # For visualization, we need actual nodes/edges — fetch via a wildcard session
    # The metadata service /graph/session/all returns everything
    try:
        data = store.get_session_graph("__all__")
        return data
    except Exception:
        return {"nodes": [], "edges": [], "status": "error"}


# ─── Pattern Registry (Dynamic PII Patterns) ─────────────────────

@router.get("/patterns")
async def list_patterns():
    """List all custom PII detection patterns from the registry."""
    from ..core.pattern_registry import get_registry
    registry = get_registry()
    return {
        "total": len(registry.patterns),
        "always_mask_types": sorted(registry.get_always_mask_types()),
        "patterns": [
            {
                "name": p.name,
                "description": p.description,
                "category": p.category,
                "sensitivity": p.sensitivity,
                "confidence": p.confidence,
                "always_mask": p.always_mask,
                "enabled": p.enabled,
                "has_cue_regex": p.regex_cue is not None,
                "cue_words": p.cue_words,
            }
            for p in registry.patterns
        ],
    }


@router.post("/patterns/reload")
async def reload_patterns():
    """Hot-reload custom patterns from custom_patterns.json without restart."""
    from ..core.pattern_registry import reload_registry, get_registry
    reload_registry()
    registry = get_registry()
    return {
        "status": "reloaded",
        "total_patterns": len(registry.patterns),
        "always_mask_types": sorted(registry.get_always_mask_types()),
    }
