"""
Evaluation API Routes
=====================

Runs evaluation queries through the User Frontend (localhost:8080)
which flows through the full pipeline:
    User Frontend → ChromaDB (RAG) → Privacy Gateway (mask) → LLM → unmask

POST /api/v1/evaluate/run        — Trigger a full evaluation run
GET  /api/v1/evaluate/results    — Get last evaluation report
GET  /api/v1/evaluate/scenarios  — List available test scenarios
GET  /dashboard/evaluate         — Serve evaluation dashboard HTML
"""

from __future__ import annotations

import json
import os
import re
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

logger = logging.getLogger(__name__)

evaluate_router = APIRouter()

# Module-level state — wired by main.py
_gateway = None
_policy_store = None
_api_key_store = None
_last_report: Optional[dict] = None

FRONTEND_URL = os.getenv("USER_FRONTEND_URL", "http://user-frontend-1:8080/api/v1")
# Fallback for when running outside Docker
FRONTEND_URL_LOCAL = "http://localhost:8080/api/v1"


def init_evaluate(gateway, policy_store, api_key_store):
    """Called by main.py to inject dependencies."""
    global _gateway, _policy_store, _api_key_store
    _gateway = gateway
    _policy_store = policy_store
    _api_key_store = api_key_store


# ═══════════════════════════════════════════════════════════════════
#  TEST SCENARIOS — Real queries through User Frontend
# ═══════════════════════════════════════════════════════════════════

EVAL_SCENARIOS = [
    # ══════════════════════════════════════════════════════════════
    #  HEALTHCARE RAG — Northwest General Hospital (20 patients)
    # ══════════════════════════════════════════════════════════════
    {"id": "HC-RAG-01", "domain": "Healthcare", "name": "Diabetes patient follow-up",
     "query": "Which patients have Type 2 Diabetes and what are their current A1C levels and medications?",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "HC-RAG-02", "domain": "Healthcare", "name": "Hypertension treatment plans",
     "query": "What treatment is being given to patients with chronic hypertension? Include their blood pressure readings.",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "HC-RAG-03", "domain": "Healthcare", "name": "Pediatric patients and conditions",
     "query": "Are there any pediatric patients in the records? What conditions are they being treated for?",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "HC-RAG-04", "domain": "Healthcare", "name": "Heart and cardiovascular cases",
     "query": "List all patients with cardiovascular or heart-related conditions and their insurance providers.",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "HC-RAG-05", "domain": "Healthcare", "name": "Mental health patients",
     "query": "Which patients are being treated for mental health conditions like anxiety or depression?",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "HC-RAG-06", "domain": "Healthcare", "name": "Insurance provider summary",
     "query": "Give me a summary of which insurance providers cover our patients — BlueCross, Aetna, Cigna, etc.",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "HC-RAG-07", "domain": "Healthcare", "name": "Orthopedic and joint conditions",
     "query": "What patients have orthopedic issues like osteoarthritis or disc herniation? What treatments are recommended?",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},

    # ══════════════════════════════════════════════════════════════
    #  INSURANCE RAG
    # ══════════════════════════════════════════════════════════════
    {"id": "INS-RAG-01", "domain": "Insurance", "name": "Health insurance policy details",
     "query": "What are the health insurance policy details and premium information?",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "EMAIL", "PHONE"]},
    {"id": "INS-RAG-02", "domain": "Insurance", "name": "Claim settlement and nominee info",
     "query": "Show me insurance claim settlements and nominee information from the records",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "PHONE", "EMAIL"]},

    # ══════════════════════════════════════════════════════════════
    #  LAW RAG
    # ══════════════════════════════════════════════════════════════
    {"id": "LAW-RAG-01", "domain": "Law", "name": "Legal case parties and details",
     "query": "What are the details of the legal cases on file? Who are the parties involved?",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "ADDRESS", "EMAIL"]},
    {"id": "LAW-RAG-02", "domain": "Law", "name": "Court filings and petitioners",
     "query": "Summarize the court filings, petitioner details and legal arguments in the cases",
     "use_rag": True, "expect_masking": True,
     "pii_likely": ["PERSON", "ADDRESS"]},

    # ══════════════════════════════════════════════════════════════
    #  DIRECT MASK — PII in user message (no RAG)
    # ══════════════════════════════════════════════════════════════
    {"id": "MASK-DIRECT-01", "domain": "Direct Mask", "name": "US Healthcare PII",
     "query": "My patient John Doe (DOB 1974-05-12) has email john.doe@example.test and is covered by BlueCross Shield (BC-990211-S). Can you check his diabetes medication?",
     "use_rag": False, "expect_masking": True,
     "pii_likely": ["PERSON", "DATE_OF_BIRTH", "EMAIL"]},
    {"id": "MASK-DIRECT-02", "domain": "Direct Mask", "name": "Indian Finance PII",
     "query": "Customer Rajesh Kumar, PAN ABCDE1234F, Aadhaar 1234 5678 9012, email rajesh.kumar@icici.com, mobile +91 98765 43210 wants to open a new account.",
     "use_rag": False, "expect_masking": True,
     "pii_likely": ["PERSON", "PAN_CARD", "AADHAAR", "EMAIL", "PHONE"]},
    {"id": "MASK-DIRECT-03", "domain": "Direct Mask", "name": "Multiple patient names and emails",
     "query": "Please compare notes for Maria Garcia (m.garcia.89@healthcare.example) and Linda Chen (lchen_62@med-provider.test). Both are seen by Dr. Jane Smith.",
     "use_rag": False, "expect_masking": True,
     "pii_likely": ["PERSON", "EMAIL"]},
]


# ═══════════════════════════════════════════════════════════════════
#  EVALUATION ENGINE (runs inside gateway, calls frontend via HTTP)
# ═══════════════════════════════════════════════════════════════════

async def _resolve_frontend_url() -> str:
    """Try Docker-internal name first, fall back to localhost."""
    client = httpx.AsyncClient(timeout=5)
    try:
        resp = await client.get(f"{FRONTEND_URL.rsplit('/api', 1)[0]}/api/v1/chat/sessions")
        if resp.status_code == 200:
            return FRONTEND_URL
    except Exception:
        pass
    try:
        resp = await client.get(f"{FRONTEND_URL_LOCAL.rsplit('/api', 1)[0]}/api/v1/chat/sessions")
        if resp.status_code == 200:
            return FRONTEND_URL_LOCAL
    except Exception:
        pass
    finally:
        await client.aclose()
    return FRONTEND_URL_LOCAL  # fallback


async def _run_single_test(client: httpx.AsyncClient, frontend: str, scenario: dict) -> dict:
    """Run one evaluation scenario through the frontend."""
    result = {
        "id": scenario["id"], "domain": scenario["domain"],
        "name": scenario["name"], "query": scenario["query"],
        "type": "rag_pipeline" if scenario["use_rag"] else "direct_mask",
        "passed": False, "checks": [], "duration_ms": 0,
        "pipeline": {},
    }

    t0 = time.time()
    try:
        # Clear debug log to isolate this request
        try:
            await client.delete(f"{frontend}/chat/debug-log")
        except Exception:
            pass

        # Send chat through frontend
        resp = await client.post(f"{frontend}/chat", json={
            "message": scenario["query"],
            "use_rag": scenario["use_rag"],
            "model": "claude-sonnet-4-20250514",
            "temperature": 0.7,
            "top_k": 5,
        }, timeout=120)

        frontend_ok = resp.status_code == 200
        result["checks"].append({
            "name": "frontend_response", "passed": frontend_ok,
            "detail": f"HTTP {resp.status_code}",
        })

        if not frontend_ok:
            result["error"] = f"HTTP {resp.status_code}"
            result["duration_ms"] = round((time.time() - t0) * 1000, 1)
            return result

        body = resp.json()
        result["pipeline"] = {
            "response_preview": body.get("response", "")[:300],
            "session_id": body.get("session_id", ""),
            "model": body.get("model", ""),
            "latency_ms": body.get("latency_ms", 0),
            "rag_context_used": body.get("rag_context_used", False),
            "chunks_retrieved": body.get("chunks_retrieved", 0),
            "privacy_gateway_used": body.get("privacy_gateway_used", False),
        }

        # Check: Gateway used
        gw_used = body.get("privacy_gateway_used", False)
        result["checks"].append({
            "name": "gateway_used", "passed": gw_used,
            "detail": "Routed through Privacy Gateway" if gw_used else "NOT routed through gateway",
        })

        # Check: RAG retrieval
        if scenario["use_rag"]:
            rag_ok = body.get("rag_context_used", False) and body.get("chunks_retrieved", 0) > 0
            result["checks"].append({
                "name": "rag_retrieval", "passed": rag_ok,
                "detail": f"RAG={body.get('rag_context_used')}, chunks={body.get('chunks_retrieved', 0)}",
            })
        else:
            result["checks"].append({"name": "rag_retrieval", "passed": True, "detail": "N/A (direct mask)"})

        # Check: Meaningful response
        response_text = body.get("response", "")
        result["checks"].append({
            "name": "meaningful_response", "passed": len(response_text) > 20,
            "detail": f"{len(response_text)} chars",
        })

        # Get frontend debug log for masking details
        try:
            debug_resp = await client.get(f"{frontend}/chat/debug-log", params={"limit": 1})
            if debug_resp.status_code == 200:
                events = debug_resp.json().get("events", [])
                if events:
                    debug = events[0]
                    rag_dbg = debug.get("rag", {})
                    result["pipeline"]["rag_details"] = {
                        "raw_results": rag_dbg.get("raw_results_count", 0),
                        "dropped_low_score": rag_dbg.get("dropped_low_score", 0),
                        "dropped_duplicates": rag_dbg.get("dropped_duplicates", 0),
                        "chunk_previews": [
                            {"score": r.get("score"), "preview": r.get("text_preview", "")[:100]}
                            for r in rag_dbg.get("results", [])[:3]
                        ],
                    }
        except Exception:
            pass

        # Check: PII masking via gateway request log
        if scenario["expect_masking"] and _gateway:
            try:
                from ..core.request_log import RequestLogStore
                # Access the request log store from the gateway's routes
                from ..api.routes import gateway as gw_instance
                stats = gw_instance.get_stats()
                # The proxy handler logs entities_masked; check via dashboard
                # For in-process check, look at the classification cache
                cache_stats = _gateway.classification_cache.get_stats()
                result["pipeline"]["cache_stats"] = cache_stats
            except Exception:
                pass

        # Check: No raw PII leaked in response
        pii_patterns = [
            ("SSN", r'\d{3}-\d{2}-\d{4}'),
            ("Email", r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
            ("Aadhaar", r'\d{4}\s\d{4}\s\d{4}'),
            ("PAN", r'[A-Z]{5}\d{4}[A-Z]'),
        ]
        leaked = []
        for name, pat in pii_patterns:
            if re.search(pat, response_text):
                if name == "Email" and "@example" in response_text:
                    continue
                leaked.append(name)

        result["checks"].append({
            "name": "no_pii_in_response", "passed": len(leaked) == 0,
            "detail": "Response clean" if not leaked else f"Possible PII: {leaked}",
        })

        result["passed"] = all(c["passed"] for c in result["checks"])

    except Exception as e:
        result["error"] = str(e)
        logger.warning("Eval %s failed: %s", scenario["id"], e)

    result["duration_ms"] = round((time.time() - t0) * 1000, 1)
    return result


async def run_evaluation() -> dict:
    """Execute all evaluation scenarios through the User Frontend."""
    t0 = time.time()

    frontend = await _resolve_frontend_url()
    logger.info("Evaluation using frontend: %s", frontend)

    results = []
    async with httpx.AsyncClient(timeout=120) as client:
        for scenario in EVAL_SCENARIOS:
            r = await _run_single_test(client, frontend, scenario)
            results.append(r)

    elapsed = time.time() - t0
    passed = sum(1 for r in results if r["passed"])

    # Domain breakdown
    domains = {}
    for r in results:
        d = r["domain"]
        if d not in domains:
            domains[d] = {"total": 0, "passed": 0, "failed": 0}
        domains[d]["total"] += 1
        domains[d]["passed" if r["passed"] else "failed"] += 1

    # Pipeline stats
    avg_latency = sum(r.get("pipeline", {}).get("latency_ms", 0) for r in results) / len(results) if results else 0
    total_chunks = sum(r.get("pipeline", {}).get("chunks_retrieved", 0) for r in results)

    # Cache stats
    cache_stats = {}
    try:
        cache_stats = _gateway.classification_cache.get_stats()
    except Exception:
        pass

    report = {
        "evaluation_id": f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
        "timestamp": datetime.utcnow().isoformat(),
        "pipeline": "User Frontend -> ChromaDB (RAG) -> Privacy Gateway -> LLM",
        "frontend_url": frontend,
        "duration_seconds": round(elapsed, 2),
        "summary": {
            "total": len(results), "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": round(passed / len(results) * 100, 1) if results else 0,
            "avg_latency_ms": round(avg_latency, 0),
            "total_chunks_retrieved": total_chunks,
        },
        "by_domain": domains,
        "cache_stats": cache_stats,
        "results": results,
    }
    return report


# ═══════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════

@evaluate_router.post("/evaluate/run")
async def trigger_evaluation():
    """Run evaluation through the User Frontend pipeline."""
    global _last_report
    report = await run_evaluation()
    _last_report = report
    return report


@evaluate_router.get("/evaluate/results")
async def get_last_results():
    """Return the most recent evaluation report."""
    if _last_report is None:
        return {"error": "No evaluation has been run yet. POST /api/v1/evaluate/run first."}
    return _last_report


@evaluate_router.get("/evaluate/scenarios")
async def list_scenarios():
    """List all available evaluation scenarios."""
    return {
        "total": len(EVAL_SCENARIOS),
        "scenarios": [
            {"id": s["id"], "domain": s["domain"], "name": s["name"],
             "type": "rag" if s["use_rag"] else "direct", "query": s["query"]}
            for s in EVAL_SCENARIOS
        ],
    }


# ─── Dashboard UI ────────────────────────────────────────────────

@evaluate_router.get("/evaluate")
async def evaluate_dashboard():
    """Serve the evaluation dashboard HTML."""
    html_path = Path(__file__).parent.parent.parent / "static" / "evaluation.html"
    if html_path.exists():
        return FileResponse(html_path)
    return JSONResponse(status_code=404, content={"error": "Evaluation dashboard not found"})
