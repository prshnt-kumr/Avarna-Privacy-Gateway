"""
API Key REST endpoints.

GET    /api/v1/api-keys                  List all keys (never returns raw key)
POST   /api/v1/api-keys                  Create new key (returns raw_key ONCE)
GET    /api/v1/api-keys/{id}             Get one key (no raw)
PATCH  /api/v1/api-keys/{id}             Update policy/allowlist/tags/etc.
POST   /api/v1/api-keys/{id}/revoke      Soft-revoke (can't be used)
POST   /api/v1/api-keys/{id}/rotate      Create a replacement key, revoke old one
DELETE /api/v1/api-keys/{id}             Hard delete

All endpoints require that the referenced policy_id exists.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..core.api_keys import (
    APIKeyStore,
    APIKeyCreateRequest, APIKeyUpdateRequest,
    APIKeyResponse, APIKeyCreateResponse,
)
from ..core.policies import PolicyStore
from ..core.license import LicenseManager

router = APIRouter()

key_store: APIKeyStore = None    # type: ignore
policy_store: PolicyStore = None  # type: ignore
license_mgr: LicenseManager = None  # type: ignore


def init_api_keys(k_store: APIKeyStore, p_store: PolicyStore, l_mgr: LicenseManager = None):
    global key_store, policy_store, license_mgr
    key_store = k_store
    policy_store = p_store
    license_mgr = l_mgr


def _ensure_policy_exists(policy_id: str):
    if not policy_id:
        raise HTTPException(400, "policy_id is required")
    if policy_store.get(policy_id) is None:
        raise HTTPException(400, f"Policy '{policy_id}' does not exist")


@router.get("/auth/status")
async def auth_status():
    """
    Public endpoint — tells clients whether auth is enabled.
    Used by the User Frontend on startup to decide if it needs to prompt
    for an API key. Does NOT require authentication.
    """
    active_keys = [k for k in key_store.list_all() if not k.revoked] if key_store else []
    total_keys = key_store.list_all() if key_store else []
    return {
        "auth_enabled": len(total_keys) > 0,    # bootstrap is off once any key ever exists
        "active_keys": len(active_keys),
        "total_keys": len(total_keys),
    }


@router.get("/api-keys", response_model=list[APIKeyResponse])
async def list_keys():
    return [key_store.to_response(k) for k in key_store.list_all()]


@router.post("/api-keys", response_model=APIKeyCreateResponse)
async def create_key(req: APIKeyCreateRequest):
    # ── License enforcement: check API key limit ──
    if license_mgr:
        active_keys = len([k for k in key_store.list_all() if not k.revoked])
        check = license_mgr.check_api_key_limit(active_keys)
        if not check["allowed"]:
            raise HTTPException(403, check["reason"])

    _ensure_policy_exists(req.policy_id)
    raw_key, rec = key_store.create(
        name=req.name,
        policy_id=req.policy_id,
        description=req.description,
        allowed_connections=req.allowed_connections,
        tags=req.tags,
        rate_limit_per_min=req.rate_limit_per_min,
    )
    resp = key_store.to_response(rec).model_dump()
    resp["raw_key"] = raw_key
    return APIKeyCreateResponse(**resp)


@router.get("/api-keys/{key_id}", response_model=APIKeyResponse)
async def get_key(key_id: str):
    k = key_store.get(key_id)
    if not k:
        raise HTTPException(404, "API key not found")
    return key_store.to_response(k)


@router.patch("/api-keys/{key_id}", response_model=APIKeyResponse)
async def update_key(key_id: str, req: APIKeyUpdateRequest):
    k = key_store.get(key_id)
    if not k:
        raise HTTPException(404, "API key not found")
    if req.policy_id is not None:
        _ensure_policy_exists(req.policy_id)

    changes = {k: v for k, v in req.model_dump().items() if v is not None}
    updated = key_store.update(key_id, **changes)
    return key_store.to_response(updated)


@router.post("/api-keys/{key_id}/revoke", response_model=APIKeyResponse)
async def revoke_key(key_id: str):
    if not key_store.revoke(key_id):
        raise HTTPException(404, "API key not found")
    return key_store.to_response(key_store.get(key_id))


@router.post("/api-keys/{key_id}/rotate", response_model=APIKeyCreateResponse)
async def rotate_key(key_id: str):
    result = key_store.rotate(key_id)
    if not result:
        raise HTTPException(404, "API key not found")
    raw_key, new = result
    resp = key_store.to_response(new).model_dump()
    resp["raw_key"] = raw_key
    return APIKeyCreateResponse(**resp)


@router.delete("/api-keys/{key_id}")
async def delete_key(key_id: str):
    if not key_store.delete(key_id):
        raise HTTPException(404, "API key not found")
    return {"deleted": key_id}
