"""
License Management REST endpoints.

GET    /api/v1/license                    License status
POST   /api/v1/license/activate           Activate a license key
POST   /api/v1/license/deactivate         Deactivate current license

Activation calls the Avarna License Server (online) to verify the key.
Status calls trigger a lazy 30-day re-verify. Keys are NOT generated
client-side — only Avarna's license server can mint them.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core.license import LicenseManager

router = APIRouter()

_license_manager: LicenseManager = None  # type: ignore


def init_license(manager: LicenseManager):
    global _license_manager
    _license_manager = manager


class ActivateRequest(BaseModel):
    license_key: str
    organization: str = ""


@router.get("/license")
async def license_status():
    """Current license status — plan, max API keys, org."""
    return _license_manager.get_status()


@router.post("/license/activate")
async def activate_license(req: ActivateRequest):
    """
    Activate a license key provided by Avarna.

    Makes an HTTPS call to the Avarna License Server to verify the key.
    If the server is unreachable, activation fails — the customer should
    retry once their network is up.
    """
    result = _license_manager.activate(
        raw_key=req.license_key,
        organization=req.organization,
    )
    if not result["success"]:
        raise HTTPException(400, result["error"])
    return result


@router.post("/license/deactivate")
async def deactivate_license():
    """Deactivate the current license. Reverts to trial (1 API key)."""
    success = _license_manager.deactivate()
    if not success:
        raise HTTPException(400, "No active license to deactivate")
    return {"success": True, "message": "License deactivated. Trial mode (1 API key)."}
