"""
Connection Management API Routes
=================================
CRUD endpoints for managing LLM provider connections.

The gateway's internal database is configured via the setup wizard (config.json),
not through the Connections system. RAG (vector DB + embeddings) belongs in the
User Frontend, not the Privacy Gateway.

Security: API keys are NEVER returned in full — always masked as ****1234.
Keys are encrypted at rest and only decrypted at moment of use by connectors.
"""

from fastapi import APIRouter, HTTPException
from typing import Optional

from ..core.connections import (
    ConnectionStore, ConnectionType,
    ConnectionCreateRequest, ConnectionUpdateRequest, ConnectionResponse,
    PROVIDER_CONFIGS, LLMProvider,
)
from ..connectors.llm import create_llm_adapter

router = APIRouter()

# Lazy reference to shared store — set during app startup from routes.py
store: ConnectionStore = None  # type: ignore


def init_store(shared_store: ConnectionStore):
    """Called at startup to wire in the shared ConnectionStore."""
    global store
    store = shared_store
    # Clean up legacy vector_db/embedding connections on startup
    _cleanup_legacy_connections()


def _cleanup_legacy_connections():
    """Remove any non-LLM connections left over from earlier versions
    (database, vector_db, embedding all belong elsewhere now)."""
    try:
        all_conns = store.list_all()
        removed = 0
        for c in all_conns:
            if c.type != ConnectionType.LLM:
                store.delete(c.id)
                removed += 1
        if removed:
            import logging
            logging.getLogger(__name__).info(
                "Cleaned up %d legacy non-LLM connections", removed
            )
    except Exception:
        pass  # Non-critical — UI filter handles it as fallback


# ─── Provider Metadata (for UI dropdowns) ───────────────────────────

@router.get("/providers")
async def list_providers():
    """
    Get all supported providers with their config fields,
    default values, and available models. Powers the UI dropdowns.
    """
    result = {}
    for provider, config in PROVIDER_CONFIGS.items():
        key = provider.value if hasattr(provider, "value") else str(provider)
        result[key] = {
            "name": config["name"],
            "type": config["type"].value,
            "fields": config["fields"],
            "defaults": config.get("defaults", {}),
            "models": config.get("models", []),
            "extra_fields": config.get("extra_fields", []),
            "description": config.get("description", ""),
            "auth_type": config.get("auth_type", ""),
            "install_hint": config.get("install_hint", ""),
        }
    return result


# ─── CRUD ───────────────────────────────────────────────────────────

@router.post("/connections", response_model=ConnectionResponse)
async def create_connection(req: ConnectionCreateRequest):
    """
    Create a new connection. API key is encrypted before storage.
    Response always returns masked key (e.g. sk-****1234).
    """
    try:
        config = store.create(req)
        return store.to_response(config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/connections", response_model=list[ConnectionResponse])
async def list_connections(type: Optional[ConnectionType] = None):
    """
    List all connections. Keys are always masked.
    Optionally filter by type. Only LLM connections are supported —
    legacy database/vector_db/embedding connections are excluded.
    """
    configs = store.list_all(conn_type=type)
    # Only LLM connections — DB is configured via setup wizard, RAG belongs in User Frontend
    configs = [c for c in configs if c.type == ConnectionType.LLM]
    return [store.to_response(c) for c in configs]


@router.get("/connections/{conn_id}", response_model=ConnectionResponse)
async def get_connection(conn_id: str):
    """Get a specific connection. Key is always masked."""
    try:
        config = store.get(conn_id)
        return store.to_response(config)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.put("/connections/{conn_id}", response_model=ConnectionResponse)
async def update_connection(conn_id: str, req: ConnectionUpdateRequest):
    """
    Update a connection. If api_key is provided, the old key is replaced
    with the new encrypted key. Response always returns masked key.
    """
    try:
        config = store.update(conn_id, req)
        return store.to_response(config)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete("/connections/{conn_id}")
async def delete_connection(conn_id: str):
    """Delete a connection and its encrypted key."""
    try:
        store.delete(conn_id)
        return {"status": "deleted", "id": conn_id}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ─── Activate / Deactivate ──────────────────────────────────────────

@router.post("/connections/{conn_id}/activate", response_model=ConnectionResponse)
async def activate_connection(conn_id: str):
    """
    Set this connection as the active one for its type.
    Only one LLM and one Vector DB can be active at a time.
    """
    try:
        config = store.set_active(conn_id)
        return store.to_response(config)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ─── Test Connection ────────────────────────────────────────────────

@router.post("/connections/{conn_id}/test")
async def test_connection(conn_id: str):
    """
    Test a connection by making a minimal API call.
    For LLMs: sends a simple prompt. For Vector DBs: checks heartbeat.
    Returns success/failure and a message.
    """
    try:
        config = store.get(conn_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Decrypt the key at moment of use
    raw_key = store.get_original_key(config) or ""

    try:
        if config.type == ConnectionType.LLM:
            # Gather every model on this connection (multi-model support).
            # Fall back to the legacy single-model field if models[] is empty.
            model_ids = config.model_ids() if hasattr(config, "model_ids") else []
            if not model_ids and config.model:
                model_ids = [config.model]
            if not model_ids:
                success, message = False, "No models configured on this connection"
            else:
                results = []  # per-model {model, ok, message}
                for m in model_ids:
                    try:
                        adapter = create_llm_adapter(
                            provider=config.provider,
                            api_key=raw_key,
                            model=m,
                            endpoint=config.endpoint or "",
                            **config.extra,
                        )
                        ok, msg = adapter.test_connection()
                    except Exception as e:
                        ok, msg = False, str(e)
                    results.append({"model": m, "ok": ok, "message": msg})
                passed = [r for r in results if r["ok"]]
                failed = [r for r in results if not r["ok"]]
                success = len(failed) == 0
                if success:
                    message = f"{len(passed)}/{len(results)} models OK: " + ", ".join(r["model"] for r in results)
                else:
                    ok_list = ", ".join(r["model"] + " ✓" for r in passed) or "(none)"
                    fail_list = ", ".join(r["model"] + " ✗ " + r["message"][:40] for r in failed)
                    message = f"{len(passed)}/{len(results)} OK. Passed: {ok_list}. Failed: {fail_list}"
                # Return per-model results for the UI
                store.set_test_result(conn_id, success, message if not success else "")
                return {
                    "success": success,
                    "message": message,
                    "connection_id": conn_id,
                    "provider": config.provider,
                    "models": results,
                }

        else:
            success, message = False, f"Test not implemented for type: {config.type}"

        store.set_test_result(conn_id, success, message if not success else "")
        return {
            "success": success,
            "message": message,
            "connection_id": conn_id,
            "provider": config.provider,
        }

    except Exception as e:
        store.set_test_result(conn_id, False, str(e))
        return {
            "success": False,
            "message": str(e),
            "connection_id": conn_id,
            "provider": config.provider,
        }


# ─── Active Connections Summary ─────────────────────────────────────

@router.get("/connections/active/summary")
async def active_summary():
    """Get the currently active LLM connection."""
    active_llm = store.get_active(ConnectionType.LLM)

    return {
        "llm": store.to_response(active_llm).model_dump() if active_llm else None,
    }
