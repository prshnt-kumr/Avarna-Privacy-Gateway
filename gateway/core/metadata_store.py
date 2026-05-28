"""
Metadata Store Client
======================
REST client for the PostgreSQL-backed Metadata Service (v0.6.0).

The gateway NEVER talks to PostgreSQL directly — it always goes
through the metadata service API. This keeps the database behind
an internal API boundary, just like a real corporate deployment.

Usage:
    store = MetadataStore()  # auto-discovers from env
    store.store_parents_bulk(parents)
    content = store.get_parent_content("parent_id")
"""

from __future__ import annotations

import os
import logging
from typing import Optional
from urllib.request import urlopen, Request
from urllib.error import URLError
import json

logger = logging.getLogger(__name__)

# Default metadata service URL (Docker internal network)
DEFAULT_METADATA_URL = os.environ.get(
    "METADATA_SERVICE_URL",
    "http://metadata-service:8100",
)


class MetadataStore:
    """
    REST client for the metadata service.

    Falls back gracefully when the service is unavailable —
    the gateway still works with in-memory storage.
    """

    def __init__(self, base_url: str = DEFAULT_METADATA_URL):
        self.base_url = base_url.rstrip("/")
        self._available: Optional[bool] = None

    # ─── Health ───────────────────────────────────────────────

    def is_available(self) -> bool:
        """Check if the metadata service is reachable."""
        if self._available is not None:
            return self._available
        try:
            resp = self._get("/health")
            self._available = resp.get("status") == "healthy"
        except Exception:
            self._available = False
            logger.warning("Metadata service at %s is not available — using in-memory fallback", self.base_url)
        return self._available

    def reset_availability(self):
        """Force re-check on next call."""
        self._available = None

    # ═════════════════════════════════════════════════════════
    #  PARENT CHUNKS
    # ═════════════════════════════════════════════════════════

    def store_parents_bulk(self, parents: list[dict]) -> int:
        """
        Store multiple parent chunks.

        Args:
            parents: list of dicts with keys:
                parent_id, doc_id, source, content, record_id, char_count, children_count
        Returns:
            Number stored, or 0 if service unavailable.
        """
        if not self.is_available() or not parents:
            return 0
        try:
            resp = self._post("/parents/bulk", {"parents": parents})
            stored = resp.get("stored", 0)
            logger.info("Stored %d parent chunks in metadata service", stored)
            return stored
        except Exception as e:
            logger.error("Failed to store parent chunks: %s", e)
            return 0

    def get_parent_content(self, parent_id: str) -> Optional[str]:
        """
        Get parent chunk content by ID (for RAG context expansion).

        Returns:
            Full parent content string, or None if not found / service down.
        """
        if not self.is_available():
            return None
        try:
            resp = self._get(f"/parents/{parent_id}")
            return resp.get("content")
        except Exception:
            return None

    def get_parents_by_doc(self, doc_id: str) -> list[dict]:
        """Get all parent chunks for a document."""
        if not self.is_available():
            return []
        try:
            return self._get(f"/parents/doc/{doc_id}")
        except Exception:
            return []

    def delete_parents_by_doc(self, doc_id: str) -> int:
        """Delete all parent chunks for a document."""
        if not self.is_available():
            return 0
        try:
            resp = self._delete(f"/parents/doc/{doc_id}")
            return resp.get("deleted", 0)
        except Exception:
            return 0

    def delete_all_parents(self) -> int:
        """Clear all parent chunks."""
        if not self.is_available():
            return 0
        try:
            resp = self._delete("/parents")
            return resp.get("deleted", 0)
        except Exception:
            return 0

    # ═════════════════════════════════════════════════════════
    #  CHUNK METADATA
    # ═════════════════════════════════════════════════════════

    def store_chunks_bulk(self, chunks: list[dict]) -> int:
        """
        Store metadata for multiple leaf chunks.

        Args:
            chunks: list of dicts with keys:
                chunk_id, doc_id, parent_id, source, chunk_index,
                record_id, section_type, page, char_count, entity_hints,
                is_leaf, content_preview
        """
        if not self.is_available() or not chunks:
            return 0
        try:
            resp = self._post("/chunks/bulk", {"chunks": chunks})
            stored = resp.get("stored", 0)
            logger.info("Stored %d chunk metadata records in metadata service", stored)
            return stored
        except Exception as e:
            logger.error("Failed to store chunk metadata: %s", e)
            return 0

    def get_chunks_by_doc(self, doc_id: str) -> list[dict]:
        """Get all chunk metadata for a document."""
        if not self.is_available():
            return []
        try:
            return self._get(f"/chunks/doc/{doc_id}")
        except Exception:
            return []

    # ═════════════════════════════════════════════════════════
    #  IDENTITY GRAPH
    # ═════════════════════════════════════════════════════════

    def store_identity_clusters(self, session_id: str, clusters: list[dict]) -> int:
        """
        Persist identity clusters for a session.

        Args:
            session_id: vault session ID
            clusters: list of dicts with keys:
                anchor_token, anchor_value, anchor_category, attributes
                (attributes: list of {"token": ..., "category": ...})
        """
        if not self.is_available() or not clusters:
            return 0
        try:
            payload = [
                {
                    "session_id": session_id,
                    "anchor_token": c["anchor_token"],
                    "anchor_value": c["anchor_value"],
                    "anchor_category": c.get("anchor_category", "PERSON"),
                    "attributes": c.get("attributes", []),
                }
                for c in clusters
            ]
            resp = self._post("/identity/clusters/bulk", payload)
            stored = resp.get("stored", 0)
            logger.info("Persisted %d identity clusters for session %s", stored, session_id)
            return stored
        except Exception as e:
            logger.error("Failed to persist identity clusters: %s", e)
            return 0

    def get_identity_clusters(self, session_id: str) -> list[dict]:
        """Get all identity clusters for a session."""
        if not self.is_available():
            return []
        try:
            return self._get(f"/identity/session/{session_id}")
        except Exception:
            return []

    # ═════════════════════════════════════════════════════════
    #  KNOWLEDGE GRAPH (Apache AGE)
    # ═════════════════════════════════════════════════════════

    def get_graph_status(self) -> dict:
        """Check if the Apache AGE knowledge graph is available."""
        if not self.is_available():
            return {"available": False, "reason": "metadata service unavailable"}
        try:
            return self._get("/graph/status")
        except Exception as e:
            logger.debug("Graph status check failed: %s", e)
            return {"available": False, "reason": str(e)}

    def store_graph(self, session_id: str, nodes: list[dict], edges: list[dict]) -> dict:
        """
        Ingest nodes and edges into the Apache AGE knowledge graph.

        Args:
            session_id: vault session ID (tagged on every node)
            nodes: list of {"id": ..., "label": ..., "properties": {...}}
            edges: list of {"source": ..., "target": ..., "label": ..., "properties": {...}}

        Returns:
            {"nodes_created": N, "edges_created": M} or empty dict on failure.
        """
        if not self.is_available() or (not nodes and not edges):
            return {}
        try:
            payload = {
                "session_id": session_id,
                "nodes": nodes,
                "edges": edges,
            }
            resp = self._post("/graph/ingest", payload)
            logger.info(
                "Knowledge graph ingested: %d nodes, %d edges for session %s",
                resp.get("nodes_created", 0), resp.get("edges_created", 0), session_id,
            )
            return resp
        except Exception as e:
            logger.error("Failed to ingest knowledge graph: %s", e)
            return {}

    def get_session_graph(self, session_id: str) -> dict:
        """
        Get full knowledge graph for a session (for visualization).

        Returns:
            {"nodes": [...], "edges": [...]} or empty dict.
        """
        if not self.is_available():
            return {"nodes": [], "edges": []}
        try:
            return self._get(f"/graph/session/{session_id}")
        except Exception:
            return {"nodes": [], "edges": []}

    def get_person_graph(self, person_name: str) -> dict:
        """
        Multi-hop query: get all relationships for a person.

        Returns:
            {"person": ..., "relationships": [...]} or empty dict.
        """
        if not self.is_available():
            return {}
        try:
            # URL-encode the person name
            from urllib.parse import quote
            encoded = quote(person_name, safe="")
            return self._get(f"/graph/person/{encoded}")
        except Exception:
            return {}

    # ═════════════════════════════════════════════════════════
    #  INGESTION AUDIT LOG
    # ═════════════════════════════════════════════════════════

    def log_ingestion(self, log_data: dict) -> Optional[int]:
        """
        Record an ingestion event in the audit log.

        Returns:
            log_id if successful, None otherwise.
        """
        if not self.is_available():
            return None
        try:
            resp = self._post("/audit/ingestion", log_data)
            return resp.get("log_id")
        except Exception as e:
            logger.error("Failed to log ingestion: %s", e)
            return None

    def get_ingestion_logs(self, limit: int = 50) -> list[dict]:
        """Get recent ingestion logs."""
        if not self.is_available():
            return []
        try:
            return self._get(f"/audit/ingestion?limit={limit}")
        except Exception:
            return []

    # ═════════════════════════════════════════════════════════
    #  STATS
    # ═════════════════════════════════════════════════════════

    def get_stats(self) -> dict:
        """Get metadata service statistics."""
        if not self.is_available():
            return {"status": "unavailable"}
        try:
            return self._get("/stats")
        except Exception:
            return {"status": "error"}

    # ═════════════════════════════════════════════════════════
    #  CLASSIFICATION CACHE
    # ═════════════════════════════════════════════════════════

    def store_classification_cache(self, entries: list[dict]) -> int:
        """
        Persist classification cache entries to PostgreSQL.

        Args:
            entries: list of dicts with keys:
                cache_key, entity_type, entity_text, is_pii, confidence,
                method, reason, created_at, expires_at
        Returns:
            Number stored, or 0 if service unavailable.
        """
        if not self.is_available() or not entries:
            return 0
        try:
            resp = self._post("/cache/classifications", {"entries": entries})
            stored = resp.get("stored", 0)
            logger.debug("Stored %d classification cache entries", stored)
            return stored
        except Exception as e:
            logger.debug("Failed to store classification cache: %s", e)
            return 0

    def lookup_classification_cache(self, cache_keys: list[str]) -> dict:
        """
        Batch lookup of classification cache entries by key.

        Args:
            cache_keys: list of SHA-256 hex cache keys

        Returns:
            dict mapping cache_key → row_dict for found entries.
            Missing keys are not included.
        """
        if not self.is_available() or not cache_keys:
            return {}
        try:
            resp = self._post("/cache/classifications/lookup", {"keys": cache_keys})
            # Response: {"results": {key: {is_pii, confidence, method, ...}, ...}}
            return resp.get("results", {})
        except Exception as e:
            logger.debug("Failed to lookup classification cache: %s", e)
            return {}

    def get_classification_cache_stats(self) -> dict:
        """Get classification cache statistics from PostgreSQL."""
        if not self.is_available():
            return {"status": "unavailable"}
        try:
            return self._get("/cache/classifications/stats")
        except Exception:
            return {"status": "error"}

    # ═════════════════════════════════════════════════════════
    #  HTTP HELPERS
    # ═════════════════════════════════════════════════════════

    def _get(self, path: str) -> dict | list:
        url = f"{self.base_url}{path}"
        req = Request(url, method="GET")
        req.add_header("Content-Type", "application/json")
        with urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())

    def _post(self, path: str, data: dict | list) -> dict:
        url = f"{self.base_url}{path}"
        body = json.dumps(data, default=str).encode()
        req = Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())

    def _delete(self, path: str) -> dict:
        url = f"{self.base_url}{path}"
        req = Request(url, method="DELETE")
        req.add_header("Content-Type", "application/json")
        with urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())
