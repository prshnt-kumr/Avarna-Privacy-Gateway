"""
API Key Authentication + Policy Resolution middleware.

On every non-public request this middleware:
    1. Reads X-API-Key from the request.
    2. Validates against APIKeyStore (new v2 store with policy_id).
    3. Resolves the associated PolicyProfile.
    4. Fails closed with distinct error codes:
         - missing_api_key         → 401
         - invalid_api_key         → 403
         - policy_not_defined      → 403 (key has no policy_id)
         - policy_not_found        → 403 (policy_id references deleted policy)
         - policy_disabled         → 403 (policy is disabled)
    5. Attaches to request.state:
         - api_key: APIKey record
         - policy: PolicyProfile object
         - allowed_connections: list of connection ids (empty = all)

Bootstrap: if zero API keys exist, requests are allowed (no auth) so the
first admin can use the dashboard to create their first key.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from .api_keys import APIKeyStore
from .policies import PolicyStore
from .license import LicenseManager

logger = logging.getLogger(__name__)


# Paths that never require authentication
PUBLIC_PATHS = {
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/v1/health",
    "/api/v1/ready",
    "/",
    "/setup",
    "/favicon.ico",
}

PUBLIC_PREFIXES = (
    "/docs",
    "/redoc",
    "/dashboard",          # dashboard UI + monitoring endpoints
    "/api/v1/providers",   # connection-provider metadata (UI dropdown)
    "/api/v1/connections", # connection CRUD (admin UI)
    "/api/v1/policies",    # policy CRUD (admin UI)
    "/api/v1/api-keys",    # key CRUD (admin UI)
    "/api/v1/templates",   # built-in template list (admin UI)
    "/api/v1/auth",        # /auth/status (public — clients query before sending key)
    "/api/v1/entities",    # supported entity types (read-only metadata)
    "/api/v1/patterns",    # pattern registry (read-only metadata)
    "/api/v1/cache",       # classification cache stats (read-only)
    "/api/v1/license",     # license management (admin UI)
    "/api/v1/setup",       # first-time setup wizard (self-guards after completion)
    "/api/v1/database",    # database status (read-only, dashboard widget)
    "/api/v1/evaluate",    # evaluation suite (admin)
    "/api/v1/audit",       # entity audit log + evaluation runs (admin)
    "/api/v1/settings",    # runtime settings (admin dashboard)
    "/static",
)


class APIKeyMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app,
        key_store: APIKeyStore,
        policy_store: PolicyStore,
        license_manager: LicenseManager = None,
    ):
        super().__init__(app)
        self.key_store = key_store
        self.policy_store = policy_store
        self.license_manager = license_manager

    async def dispatch(self, request: Request, call_next):
        path = request.url.path.rstrip("/") or "/"

        # Public paths (dashboard, docs, admin CRUD — always accessible)
        if path in PUBLIC_PATHS or any(path.startswith(p) for p in PUBLIC_PREFIXES):
            return await call_next(request)

        # ── Trial Expiry Check ──────────────────────────────────
        # If no license is active and the trial has elapsed,
        # block ALL API/proxy requests. Dashboard stays accessible
        # (it's in PUBLIC_PREFIXES) so admin can still activate a license.
        if self.license_manager and self.license_manager.is_trial_expired():
            from .license import TRIAL_DURATION_DAYS
            return JSONResponse(
                status_code=403,
                content={
                    "error": "trial_expired",
                    "message": (
                        f"Your {TRIAL_DURATION_DAYS}-day trial has expired. "
                        "Activate a license key in the dashboard (Settings → License) "
                        "to continue using the Privacy Gateway."
                    ),
                },
            )

        # Bootstrap: no keys exist yet → allow through so first admin can create one
        if not self.key_store.has_keys:
            return await call_next(request)

        # Extract API key from X-API-Key header or Authorization: Bearer header
        api_key = request.headers.get("X-API-Key", "")
        if not api_key:
            auth_header = request.headers.get("Authorization", "")
            if auth_header.startswith("Bearer "):
                token = auth_header[7:]
                # Only treat as gateway key if it has pgw_ prefix;
                # otherwise it's a pass-through provider key
                if token.startswith("pgw_"):
                    api_key = token
                elif path.startswith("/proxy"):
                    # Pass-through mode: direct provider key on proxy routes
                    # Let the proxy handler forward it to the real LLM
                    return await call_next(request)
        if not api_key:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "missing_api_key",
                    "message": "API key required. Send X-API-Key header.",
                },
            )

        record = self.key_store.validate(api_key)
        if not record:
            return JSONResponse(
                status_code=403,
                content={
                    "error": "invalid_api_key",
                    "message": "API key is invalid or has been revoked.",
                },
            )

        # Policy resolution — fail closed
        if not record.policy_id:
            return JSONResponse(
                status_code=403,
                content={
                    "error": "policy_not_defined",
                    "message": (
                        "API key has no policy assigned. "
                        "Assign a policy in the dashboard before using this key."
                    ),
                    "key_id": record.key_id,
                },
            )

        policy = self.policy_store.get(record.policy_id)
        if policy is None:
            return JSONResponse(
                status_code=403,
                content={
                    "error": "policy_not_found",
                    "message": (
                        f"Policy '{record.policy_id}' referenced by this API key no longer exists. "
                        "Reassign a valid policy."
                    ),
                    "key_id": record.key_id,
                },
            )

        if policy.disabled:
            return JSONResponse(
                status_code=403,
                content={
                    "error": "policy_disabled",
                    "message": f"Policy '{policy.name}' is disabled. Enable it or assign a different one.",
                    "key_id": record.key_id,
                    "policy_id": policy.id,
                },
            )

        # Attach to request state for downstream handlers
        request.state.api_key = record
        request.state.policy = policy
        request.state.allowed_connections = list(record.allowed_connections)

        return await call_next(request)


def check_connection_allowed(request: Request, connection_id: str) -> Optional[JSONResponse]:
    """
    Called by proxy endpoints to enforce LLM allowlist. Returns None if OK,
    a JSONResponse (403) if blocked.
    """
    allowed = getattr(request.state, "allowed_connections", None)
    if not allowed:
        return None   # empty allowlist = all allowed
    if connection_id in allowed:
        return None
    key = getattr(request.state, "api_key", None)
    return JSONResponse(
        status_code=403,
        content={
            "error": "connection_not_allowed",
            "message": (
                f"This API key is not permitted to route to connection '{connection_id}'. "
                "Update the key's allowed_connections in the dashboard."
            ),
            "key_id": key.key_id if key else None,
            "connection_id": connection_id,
        },
    )
