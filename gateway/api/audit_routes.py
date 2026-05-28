"""
Audit & Evaluation API Routes
==============================
Exposes the entity-level audit trail and evaluation run management.

GET  /api/v1/audit/log          — Paginated, filterable entity audit log
GET  /api/v1/audit/summary      — Aggregate stats (by entity type, policy, etc.)
GET  /api/v1/audit/runs         — List evaluation runs
GET  /api/v1/audit/runs/{id}    — Get specific evaluation run
POST /api/v1/audit/evaluate     — Trigger an evaluation run
GET  /dashboard/audit           — Serve audit dashboard HTML
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

logger = logging.getLogger(__name__)

audit_router = APIRouter()

# Wired by main.py
_audit_store = None


def init_audit(audit_store):
    """Called by main.py to inject dependencies."""
    global _audit_store
    _audit_store = audit_store


# ═══════════════════════════════════════════════════════════════
#  AUDIT LOG ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@audit_router.get("/audit/log")
async def get_audit_log(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    entity_type: Optional[str] = None,
    policy_name: Optional[str] = None,
    session_id: Optional[str] = None,
    round_trip: Optional[str] = None,
    since: Optional[str] = None,
):
    """
    Query the entity-level audit log.

    Filters:
      - entity_type: PERSON, EMAIL, SSN, etc.
      - policy_name: filter by policy
      - session_id: filter by session
      - round_trip: success / failed / pending
      - since: ISO timestamp cutoff
    """
    if not _audit_store:
        return JSONResponse(status_code=503, content={"error": "Audit store not initialized"})

    return _audit_store.get_audit_log(
        limit=limit, offset=offset,
        entity_type=entity_type,
        policy_name=policy_name,
        session_id=session_id,
        round_trip=round_trip,
        since=since,
    )


@audit_router.get("/audit/summary")
async def get_audit_summary(since: Optional[str] = None):
    """
    Aggregate audit statistics.

    Returns: total entities, by type, by policy, by classifier method,
    round-trip success rates, hourly trend.
    """
    if not _audit_store:
        return JSONResponse(status_code=503, content={"error": "Audit store not initialized"})

    return _audit_store.get_summary(since=since)


# ═══════════════════════════════════════════════════════════════
#  EVALUATION RUN ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@audit_router.get("/audit/runs")
async def list_evaluation_runs(limit: int = 20):
    """List recent evaluation runs."""
    if not _audit_store:
        return JSONResponse(status_code=503, content={"error": "Audit store not initialized"})
    return _audit_store.get_evaluation_runs(limit=limit)


@audit_router.get("/audit/runs/{run_id}")
async def get_evaluation_run(run_id: str):
    """Get a specific evaluation run with full report."""
    if not _audit_store:
        return JSONResponse(status_code=503, content={"error": "Audit store not initialized"})
    result = _audit_store.get_evaluation_run(run_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": f"Run {run_id} not found"})
    return result


@audit_router.post("/audit/evaluate")
async def trigger_evaluation():
    """
    Trigger a new evaluation run.

    Sends predefined scenarios through the User Frontend pipeline,
    captures entity-level audit data, and stores the results.
    """
    if not _audit_store:
        return JSONResponse(status_code=503, content={"error": "Audit store not initialized"})

    from .evaluate_routes import run_evaluation, EVAL_SCENARIOS

    run_id = f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

    # Store initial "running" status
    _audit_store.store_evaluation_run({
        "run_id": run_id,
        "status": "running",
        "total_scenarios": len(EVAL_SCENARIOS),
        "triggered_by": "dashboard",
    })

    try:
        t0 = time.time()
        report = await run_evaluation()
        duration = time.time() - t0

        summary = report.get("summary", {})

        # Count entities from all results
        total_entities = 0
        entities_masked_count = 0
        for r in report.get("results", []):
            pipeline = r.get("pipeline", {})
            # The frontend debug captures entity counts from gateway
            total_entities += pipeline.get("chunks_retrieved", 0)

        _audit_store.store_evaluation_run({
            "run_id": run_id,
            "status": "completed",
            "total_scenarios": summary.get("total", 0),
            "passed": summary.get("passed", 0),
            "failed": summary.get("failed", 0),
            "total_entities": total_entities,
            "avg_latency_ms": summary.get("avg_latency_ms", 0),
            "duration_seconds": round(duration, 2),
            "report_json": json.dumps(report),
            "triggered_by": "dashboard",
        })

        return {
            "run_id": run_id,
            "status": "completed",
            "summary": summary,
            "duration_seconds": round(duration, 2),
        }

    except Exception as e:
        logger.error("Evaluation run failed: %s", e)
        _audit_store.store_evaluation_run({
            "run_id": run_id,
            "status": "failed",
            "report_json": json.dumps({"error": str(e)}),
            "triggered_by": "dashboard",
        })
        return JSONResponse(
            status_code=500,
            content={"run_id": run_id, "status": "failed", "error": str(e)},
        )


# ─── Dashboard UI ────────────────────────────────────────────

@audit_router.get("/audit")
async def audit_dashboard():
    """Redirect to main dashboard with audit tab active."""
    return RedirectResponse(url="/dashboard/ui#audit", status_code=302)
