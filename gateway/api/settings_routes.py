"""
Runtime Settings API Routes
============================
GET  /api/v1/settings/runtime        — List all tunable settings
PUT  /api/v1/settings/runtime        — Update one or more settings
"""

from __future__ import annotations

import logging
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict

logger = logging.getLogger(__name__)

settings_router = APIRouter()


class SettingsUpdateRequest(BaseModel):
    settings: Dict[str, str]  # key → value pairs to update


@settings_router.get("/settings/runtime")
async def list_runtime_settings():
    """List all tunable runtime settings with current values and metadata."""
    try:
        from ..core.runtime_settings import runtime_settings
        return JSONResponse(content={
            "settings": runtime_settings.list_all(),
        })
    except Exception as e:
        logger.error("Failed to list runtime settings: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@settings_router.put("/settings/runtime")
async def update_runtime_settings(request: SettingsUpdateRequest):
    """Update one or more tunable runtime settings."""
    try:
        from ..core.runtime_settings import runtime_settings, _DEFS_BY_KEY

        results = {}
        errors = {}

        for key, value in request.settings.items():
            if key not in _DEFS_BY_KEY:
                errors[key] = f"Unknown setting: {key}"
                continue

            ok = runtime_settings.set(key, value, updated_by="admin")
            if ok:
                results[key] = value
            else:
                errors[key] = f"Validation failed for value: {value}"

        status = 200 if not errors else 207  # 207 Multi-Status if partial
        return JSONResponse(
            status_code=status,
            content={
                "updated": results,
                "errors": errors,
            },
        )
    except Exception as e:
        logger.error("Failed to update runtime settings: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})
