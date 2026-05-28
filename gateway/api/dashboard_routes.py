"""
Dashboard API Routes (v2 — Chain Grouping + Download)
=====================================================
Endpoints for the Privacy Gateway monitoring dashboard.

  GET  /dashboard/logs              — Recent individual request logs (legacy)
  GET  /dashboard/logs/{id}         — Single request detail
  GET  /dashboard/chains            — Recent agent chains (grouped view)
  GET  /dashboard/chains/{chain_id} — Single chain with all steps
  GET  /dashboard/summary           — Aggregate stats
  GET  /dashboard/download           — Download all logs as JSON
  GET  /dashboard/ui                — Dashboard HTML page
"""

from __future__ import annotations

import json
import logging
from typing import Optional
from pathlib import Path

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse, FileResponse, Response

from ..core.request_log import RequestLogStore

logger = logging.getLogger(__name__)

dashboard_router = APIRouter()

_log_store: Optional[RequestLogStore] = None


def init_dashboard(log_store: RequestLogStore):
    """Called by main.py to inject the log store."""
    global _log_store
    _log_store = log_store


# ─── Individual Logs (legacy) ─────────────────────────────────────

@dashboard_router.get("/logs")
async def get_logs(limit: int = Query(default=50, le=200)):
    """Get recent proxy request logs, newest first."""
    if not _log_store:
        return JSONResponse(content={"logs": [], "error": "Not initialized"})
    return JSONResponse(content={"logs": _log_store.get_recent(limit)})


@dashboard_router.get("/logs/{entry_id}")
async def get_log_detail(entry_id: str):
    """Get detailed view of a single request."""
    if not _log_store:
        return JSONResponse(status_code=503, content={"error": "Not initialized"})
    entry = _log_store.get_entry(entry_id)
    if not entry:
        return JSONResponse(status_code=404, content={"error": "Not found"})
    return JSONResponse(content=entry)


# ─── Agent Chains (grouped view) ─────────────────────────────────

@dashboard_router.get("/chains")
async def get_chains(limit: int = Query(default=50, le=200)):
    """Get recent agent chains (grouped by user turn), newest first."""
    if not _log_store:
        return JSONResponse(content={"chains": [], "error": "Not initialized"})
    return JSONResponse(content={"chains": _log_store.get_recent_chains(limit)})


@dashboard_router.get("/chains/{chain_id}")
async def get_chain_detail(chain_id: str):
    """Get a single chain with all its steps."""
    if not _log_store:
        return JSONResponse(status_code=503, content={"error": "Not initialized"})
    chain = _log_store.get_chain(chain_id)
    if not chain:
        return JSONResponse(status_code=404, content={"error": "Chain not found"})
    return JSONResponse(content=chain)


# ─── Summary + Download ──────────────────────────────────────────

@dashboard_router.get("/summary")
async def get_summary():
    """Get aggregate dashboard stats."""
    if not _log_store:
        return JSONResponse(content={"error": "Not initialized"})
    return JSONResponse(content=_log_store.get_summary())


@dashboard_router.get("/download")
async def download_logs(format: str = Query(default="json")):
    """Download all logs as JSON file."""
    if not _log_store:
        return JSONResponse(status_code=503, content={"error": "Not initialized"})

    data = {
        "summary": _log_store.get_summary(),
        "chains": _log_store.get_all_chains(),
        "entries": _log_store.get_all_entries(),
    }

    content = json.dumps(data, indent=2, default=str)
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": "attachment; filename=privacy_gateway_logs.json",
        },
    )


# ─── Dashboard UI ────────────────────────────────────────────────

@dashboard_router.get("/ui")
async def dashboard_ui():
    """Serve the dashboard HTML page."""
    html_path = Path(__file__).parent.parent.parent / "static" / "dashboard.html"
    if html_path.exists():
        return FileResponse(html_path)
    return JSONResponse(status_code=404, content={"error": "Dashboard UI not found"})
