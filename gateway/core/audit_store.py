"""
Entity Audit Store
==================
Captures per-entity audit trail for every PII detection across the gateway.
Persists to PostgreSQL via the Metadata Service REST API.

Each proxy request produces N audit rows (one per detected entity), tracking:
  detect → classify → mask → LLM → unmask → verify

The audit data powers the Evaluation dashboard tab.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

METADATA_SERVICE_URL = os.getenv("METADATA_SERVICE_URL", "http://metadata-service:8100")
METADATA_SERVICE_URL_LOCAL = "http://localhost:8100"


@dataclass
class EntityAuditEvent:
    """One entity's journey through the pipeline."""
    request_id: str
    session_id: str
    entity_type: str
    original_value: str
    mask_token: str
    confidence: float = 1.0
    char_start: int = 0
    char_end: int = 0
    sensitivity: str = "HIGH"

    # Classification
    classifier_is_pii: Optional[bool] = None
    classifier_method: Optional[str] = None
    classifier_reason: Optional[str] = None

    # Policy
    policy_id: Optional[str] = None
    policy_name: Optional[str] = None
    policy_action: str = "MASK"  # MASK / BLOCK / ALLOW / PASSTHROUGH

    # Chain / LLM context
    chain_id: Optional[str] = None
    agent_label: str = ""
    provider: str = ""
    model: str = ""

    # Round-trip tracking (set later during unmask)
    masked_in_request: bool = True
    present_in_response: Optional[bool] = None
    unmasked_in_response: Optional[bool] = None
    round_trip_success: Optional[bool] = None

    # Timing
    detection_ms: float = 0
    masking_ms: float = 0
    unmask_ms: float = 0
    total_latency_ms: float = 0

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "chain_id": self.chain_id,
            "session_id": self.session_id,
            "entity_type": self.entity_type,
            "original_value": self.original_value,
            "mask_token": self.mask_token,
            "confidence": self.confidence,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sensitivity": self.sensitivity,
            "classifier_is_pii": self.classifier_is_pii,
            "classifier_method": self.classifier_method,
            "classifier_reason": self.classifier_reason,
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "policy_action": self.policy_action,
            "masked_in_request": self.masked_in_request,
            "present_in_response": self.present_in_response,
            "unmasked_in_response": self.unmasked_in_response,
            "round_trip_success": self.round_trip_success,
            "detection_ms": self.detection_ms,
            "masking_ms": self.masking_ms,
            "unmask_ms": self.unmask_ms,
            "total_latency_ms": self.total_latency_ms,
            "agent_label": self.agent_label,
            "provider": self.provider,
            "model": self.model,
        }


class AuditStore:
    """
    Async client that persists entity-level audit events to PostgreSQL
    via the Metadata Service.
    """

    def __init__(self, metadata_url: str = None):
        self._url = (metadata_url or METADATA_SERVICE_URL).rstrip("/")
        self._client = httpx.Client(timeout=10)
        self._available = None  # lazy check

    def _base(self) -> str:
        """Resolve metadata service URL (Docker-internal or localhost)."""
        if self._available is not None:
            return self._url if self._available else METADATA_SERVICE_URL_LOCAL

        try:
            r = self._client.get(f"{self._url}/health", timeout=3)
            if r.status_code == 200:
                self._available = True
                return self._url
        except Exception:
            pass

        try:
            r = self._client.get(f"{METADATA_SERVICE_URL_LOCAL}/health", timeout=3)
            if r.status_code == 200:
                self._available = False
                self._url = METADATA_SERVICE_URL_LOCAL
                return METADATA_SERVICE_URL_LOCAL
        except Exception:
            pass

        self._available = True  # fallback to configured
        return self._url

    # ── Write ─────────────────────────────────────────────

    def record_entities(self, events: list[EntityAuditEvent]):
        """Persist a batch of entity audit events."""
        if not events:
            return
        try:
            base = self._base()
            resp = self._client.post(
                f"{base}/audit/entities/bulk",
                json={"events": [e.to_dict() for e in events]},
                timeout=15,
            )
            if resp.status_code == 201:
                logger.info("Audit: stored %d entity events", len(events))
            else:
                logger.warning("Audit store failed: HTTP %d — %s",
                               resp.status_code, resp.text[:200])
        except Exception as e:
            logger.warning("Audit store error: %s", e)

    def update_unmask(self, request_id: str, tokens_restored: int, unmask_ms: float):
        """Mark entities as unmasked after response processing."""
        try:
            base = self._base()
            self._client.patch(
                f"{base}/audit/entities/unmask/{request_id}",
                params={"tokens_restored": tokens_restored, "unmask_ms": unmask_ms},
                timeout=10,
            )
        except Exception as e:
            logger.warning("Audit unmask update error: %s", e)

    # ── Read ──────────────────────────────────────────────

    def get_audit_log(self, limit=100, offset=0, **filters) -> dict:
        """Query the audit log with optional filters."""
        try:
            base = self._base()
            params = {"limit": limit, "offset": offset}
            params.update({k: v for k, v in filters.items() if v is not None})
            resp = self._client.get(f"{base}/audit/entities", params=params, timeout=10)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.warning("Audit log query error: %s", e)
        return {"total": 0, "events": []}

    def get_summary(self, since: str = None) -> dict:
        """Get aggregate audit stats."""
        try:
            base = self._base()
            params = {}
            if since:
                params["since"] = since
            resp = self._client.get(f"{base}/audit/entities/summary", params=params, timeout=10)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.warning("Audit summary error: %s", e)
        return {}

    # ── Evaluation Runs ───────────────────────────────────

    def store_evaluation_run(self, run_data: dict):
        """Persist an evaluation run record."""
        try:
            base = self._base()
            resp = self._client.post(
                f"{base}/audit/evaluations",
                json=run_data,
                timeout=15,
            )
            if resp.status_code == 201:
                logger.info("Stored evaluation run: %s", run_data.get("run_id"))
        except Exception as e:
            logger.warning("Evaluation run store error: %s", e)

    def get_evaluation_runs(self, limit=20) -> list:
        """Get recent evaluation runs."""
        try:
            base = self._base()
            resp = self._client.get(
                f"{base}/audit/evaluations",
                params={"limit": limit},
                timeout=10,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.warning("Evaluation runs query error: %s", e)
        return []

    def get_evaluation_run(self, run_id: str) -> dict:
        """Get a specific evaluation run."""
        try:
            base = self._base()
            resp = self._client.get(f"{base}/audit/evaluations/{run_id}", timeout=10)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.warning("Evaluation run query error: %s", e)
        return {}
