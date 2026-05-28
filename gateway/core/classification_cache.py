"""
Entity Classification Cache
============================
Two-tier cache that remembers PII classification decisions so the LLM
classifier doesn't re-evaluate the same entity in the same context twice.

Tier 1 — In-memory LRU (sub-millisecond, per-process):
    Keyed by hash(entity_value + entity_type + context_snippet).
    Bounded to MAX_ENTRIES to prevent unbounded growth.
    TTL-based expiry (default 24h).

Tier 2 — PostgreSQL via MetadataStore (cross-session, cross-restart):
    On cache miss in memory → check PostgreSQL.
    On new LLM classification → write to both memory + PostgreSQL.
    Falls back gracefully when PostgreSQL is unavailable.

Cache Key Design:
    The key is SHA-256(entity_text_normalized | entity_type | context_30).
    - entity_text_normalized: lowercase, stripped
    - entity_type: e.g. "PERSON", "ADDRESS"
    - context_30: 30 chars before + 30 chars after the entity in the source text

    This captures the LOCAL CONTEXT that determines whether something is PII.
    "Calgary" in "weather in Calgary today" → different key than
    "Calgary" in "patient lives at 123 Main, Calgary"

Usage:
    cache = ClassificationCache()

    # Lookup before calling LLM
    result = cache.get(entity_text, entity_type, text, start, end)
    if result is not None:
        return result  # cache hit — skip LLM

    # After LLM classification
    cache.put(entity_text, entity_type, text, start, end, classifier_result)
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
import threading
from collections import OrderedDict
from dataclasses import dataclass, asdict
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Configuration ──────────────────────────────────────────────
MAX_ENTRIES = int(os.environ.get("CLASSIFICATION_CACHE_MAX_ENTRIES", "10000"))
TTL_SECONDS = int(os.environ.get("CLASSIFICATION_CACHE_TTL", str(24 * 3600)))  # 24h
CONTEXT_WINDOW = 30  # chars before/after entity for cache key


# ─── Cache Entry ────────────────────────────────────────────────

@dataclass
class CacheEntry:
    """Stored classification decision."""
    is_pii: bool
    confidence: float
    method: str          # "rules", "llm", "fallback"
    reason: str
    entity_type: str
    entity_text: str     # normalized (lowercase, stripped)
    cache_key: str       # SHA-256 hex
    created_at: float    # time.time()
    expires_at: float    # created_at + TTL
    hit_count: int = 0   # how many times this entry was served from cache


# ─── Cache Key Builder ──────────────────────────────────────────

def _build_cache_key(
    entity_text: str,
    entity_type: str,
    text: str,
    start: int,
    end: int,
) -> str:
    """
    Build a deterministic cache key from entity + local context.

    The context window (30 chars before/after) ensures that the same
    entity in different contexts gets different cache keys:
      "Calgary" in "weather in Calgary" ≠ "Calgary" in "lives at Calgary"
    """
    normalized = entity_text.lower().strip()
    ctx_before = text[max(0, start - CONTEXT_WINDOW):start].lower().strip()
    ctx_after = text[end:end + CONTEXT_WINDOW].lower().strip()
    raw = f"{normalized}|{entity_type}|{ctx_before}|{ctx_after}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ─── In-Memory LRU Cache ───────────────────────────────────────

class ClassificationCache:
    """
    Thread-safe two-tier classification cache.

    Tier 1: In-memory LRU (sub-millisecond, per-process)
    Tier 2: Database via SQLAlchemy (cross-instance, persistent)
            OR via MetadataStore REST client (legacy)

    The DB backend is activated by calling attach_db(db_manager).
    The MetadataStore backend is used if metadata_store is passed
    and no DB is attached (legacy mode).
    """

    def __init__(
        self,
        max_entries: int = MAX_ENTRIES,
        ttl: int = TTL_SECONDS,
        metadata_store=None,
    ):
        self.max_entries = max_entries
        self.ttl = ttl
        self.metadata_store = metadata_store
        self._db = None  # DatabaseManager instance (preferred over metadata_store)

        # LRU ordered dict: key → CacheEntry
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

        # Stats
        self._hits = 0
        self._misses = 0
        self._pg_hits = 0
        self._evictions = 0
        self._stores = 0

    def attach_db(self, db_manager) -> bool:
        """
        Attach a SQLAlchemy database backend for persistent cache.
        Once attached, this takes priority over the MetadataStore REST client.
        """
        if not db_manager or not db_manager.is_available:
            return False
        self._db = db_manager
        logger.info("Classification cache: database backend attached (%s)", db_manager.db_type)
        return True

    @property
    def has_db(self) -> bool:
        return self._db is not None

    @property
    def _has_persistent_backend(self) -> bool:
        """True if either DB or MetadataStore is available."""
        return self.has_db or self.metadata_store is not None

    # ─── Public API ─────────────────────────────────────────────

    def get(
        self,
        entity_text: str,
        entity_type: str,
        text: str,
        start: int,
        end: int,
    ) -> Optional[CacheEntry]:
        """
        Look up a cached classification decision.

        Returns CacheEntry if found and not expired, None otherwise.
        Checks in-memory first, falls back to PostgreSQL.
        """
        key = _build_cache_key(entity_text, entity_type, text, start, end)
        now = time.time()

        # Tier 1: in-memory
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                if now < entry.expires_at:
                    # Cache hit — move to end (most recently used)
                    self._cache.move_to_end(key)
                    entry.hit_count += 1
                    self._hits += 1
                    return entry
                else:
                    # Expired — remove
                    del self._cache[key]

        # Tier 2: Persistent backend (DB or MetadataStore)
        if self._has_persistent_backend:
            pg_entry = self._pg_lookup(key)
            if pg_entry is not None and now < pg_entry.expires_at:
                # Promote to in-memory cache
                with self._lock:
                    self._cache[key] = pg_entry
                    self._enforce_max_size()
                self._pg_hits += 1
                self._hits += 1
                return pg_entry

        self._misses += 1
        return None

    def put(
        self,
        entity_text: str,
        entity_type: str,
        text: str,
        start: int,
        end: int,
        is_pii: bool,
        confidence: float,
        method: str,
        reason: str,
    ) -> None:
        """
        Store a classification decision in both tiers.
        """
        key = _build_cache_key(entity_text, entity_type, text, start, end)
        now = time.time()

        entry = CacheEntry(
            is_pii=is_pii,
            confidence=confidence,
            method=method,
            reason=reason,
            entity_type=entity_type,
            entity_text=entity_text.lower().strip(),
            cache_key=key,
            created_at=now,
            expires_at=now + self.ttl,
            hit_count=0,
        )

        # Tier 1: in-memory
        with self._lock:
            self._cache[key] = entry
            self._cache.move_to_end(key)
            self._enforce_max_size()
            self._stores += 1

        # Tier 2: Persistent backend (non-blocking)
        if self._has_persistent_backend:
            self._pg_store(entry)

    def get_batch(
        self,
        items: list[dict],
    ) -> list[Optional[CacheEntry]]:
        """
        Batch lookup for classify_batch() integration.

        Args:
            items: list of {text, entity_text, entity_type, entity_start, entity_end}

        Returns:
            list of CacheEntry or None, same length as items.
        """
        results: list[Optional[CacheEntry]] = []
        pg_miss_indices: list[int] = []

        now = time.time()

        # Phase 1: check in-memory for all items
        for i, item in enumerate(items):
            key = _build_cache_key(
                item.get("entity_text", ""),
                item.get("entity_type", ""),
                item.get("text", ""),
                item.get("entity_start", 0),
                item.get("entity_end", 0),
            )
            with self._lock:
                entry = self._cache.get(key)
                if entry is not None and now < entry.expires_at:
                    self._cache.move_to_end(key)
                    entry.hit_count += 1
                    self._hits += 1
                    results.append(entry)
                    continue
                elif entry is not None:
                    del self._cache[key]

            results.append(None)
            pg_miss_indices.append(i)

        # Phase 2: batch persistent backend lookup for misses
        if pg_miss_indices and self._has_persistent_backend:
            miss_keys = []
            for i in pg_miss_indices:
                item = items[i]
                key = _build_cache_key(
                    item.get("entity_text", ""),
                    item.get("entity_type", ""),
                    item.get("text", ""),
                    item.get("entity_start", 0),
                    item.get("entity_end", 0),
                )
                miss_keys.append((i, key))

            pg_results = self._pg_lookup_batch([k for _, k in miss_keys])
            for (idx, key), pg_entry in zip(miss_keys, pg_results):
                if pg_entry is not None and now < pg_entry.expires_at:
                    with self._lock:
                        self._cache[key] = pg_entry
                        self._enforce_max_size()
                    self._pg_hits += 1
                    self._hits += 1
                    results[idx] = pg_entry
                else:
                    self._misses += 1

        # Count remaining misses (no persistent backend)
        if not self._has_persistent_backend:
            self._misses += len(pg_miss_indices)

        return results

    def put_batch(
        self,
        entries: list[dict],
    ) -> None:
        """
        Batch store for classify_batch() integration.

        Args:
            entries: list of {entity_text, entity_type, text, start, end,
                              is_pii, confidence, method, reason}
        """
        now = time.time()
        pg_entries = []

        for e in entries:
            key = _build_cache_key(
                e["entity_text"], e["entity_type"],
                e["text"], e["start"], e["end"],
            )
            entry = CacheEntry(
                is_pii=e["is_pii"],
                confidence=e["confidence"],
                method=e["method"],
                reason=e["reason"],
                entity_type=e["entity_type"],
                entity_text=e["entity_text"].lower().strip(),
                cache_key=key,
                created_at=now,
                expires_at=now + self.ttl,
                hit_count=0,
            )
            with self._lock:
                self._cache[key] = entry
                self._cache.move_to_end(key)
                self._stores += 1
            pg_entries.append(entry)

        with self._lock:
            self._enforce_max_size()

        # Bulk persistent backend store
        if self._has_persistent_backend and pg_entries:
            self._pg_store_batch(pg_entries)

    # ─── Stats ──────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return cache performance statistics."""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0.0
        backend = "database" if self.has_db else ("metadata_service" if self.metadata_store else "in-memory-only")
        return {
            "cache_size": len(self._cache),
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl,
            "total_lookups": total,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate_pct": round(hit_rate, 1),
            "db_hits": self._pg_hits,
            "stores": self._stores,
            "evictions": self._evictions,
            "persistent_backend": backend,
        }

    def clear(self) -> int:
        """Clear all in-memory entries. Returns count cleared."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    # ─── Internal: LRU enforcement ──────────────────────────────

    def _enforce_max_size(self):
        """Evict oldest entries if over max. Must be called under _lock."""
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)  # remove oldest
            self._evictions += 1

    # ─── Internal: Persistent Backend ────────────────────────────

    def _pg_lookup(self, cache_key: str) -> Optional[CacheEntry]:
        """Single key lookup from persistent backend."""
        try:
            results = self._pg_lookup_batch([cache_key])
            return results[0] if results else None
        except Exception as e:
            logger.debug("DB cache lookup failed: %s", e)
            return None

    def _pg_lookup_batch(self, cache_keys: list[str]) -> list[Optional[CacheEntry]]:
        """Batch lookup from persistent backend (DB or MetadataStore)."""
        if not cache_keys:
            return [None] * len(cache_keys)

        # Prefer direct SQLAlchemy DB access
        if self.has_db:
            return self._db_lookup_batch(cache_keys)

        # Fall back to MetadataStore REST client (legacy)
        if self.metadata_store:
            return self._metadata_lookup_batch(cache_keys)

        return [None] * len(cache_keys)

    def _pg_store(self, entry: CacheEntry) -> None:
        """Store single entry to persistent backend."""
        self._pg_store_batch([entry])

    def _pg_store_batch(self, entries: list[CacheEntry]) -> None:
        """Bulk store to persistent backend (DB or MetadataStore)."""
        if not entries:
            return

        # Prefer direct SQLAlchemy DB access
        if self.has_db:
            self._db_store_batch(entries)
            return

        # Fall back to MetadataStore REST client (legacy)
        if self.metadata_store:
            self._metadata_store_batch(entries)

    # ─── SQLAlchemy Direct DB Access ──────────────────────────

    def _db_lookup_batch(self, cache_keys: list[str]) -> list[Optional[CacheEntry]]:
        """Batch lookup directly from SQLAlchemy database."""
        try:
            from ..db.models import ClassificationCacheModel
            import calendar

            with self._db.session() as session:
                rows = session.query(ClassificationCacheModel).filter(
                    ClassificationCacheModel.cache_key.in_(cache_keys)
                ).all()

                # Build lookup dict
                row_map = {r.cache_key: r for r in rows}

                results = []
                now = time.time()
                for key in cache_keys:
                    row = row_map.get(key)
                    if row is not None:
                        # Use calendar.timegm for UTC naive datetime → epoch
                        created = calendar.timegm(row.created_at.timetuple()) if row.created_at else 0
                        expires = created + self.ttl
                        if now < expires:
                            # Update hit count
                            row.hit_count = (row.hit_count or 0) + 1
                            row.last_hit = __import__('datetime').datetime.utcnow()

                            results.append(CacheEntry(
                                is_pii=row.is_pii,
                                confidence=row.confidence or 0.0,
                                method=row.method or "",
                                reason=row.reason or "",
                                entity_type=row.category or "",
                                entity_text=row.entity_text or "",
                                cache_key=key,
                                created_at=created,
                                expires_at=expires,
                                hit_count=row.hit_count or 0,
                            ))
                        else:
                            results.append(None)
                    else:
                        results.append(None)

                session.commit()  # Commit hit_count updates
                return results

        except Exception as e:
            logger.debug("DB batch cache lookup failed: %s", e)
            return [None] * len(cache_keys)

    def _db_store_batch(self, entries: list[CacheEntry]) -> None:
        """Bulk store directly to SQLAlchemy database."""
        try:
            from ..db.models import ClassificationCacheModel
            from datetime import datetime

            with self._db.session() as session:
                for e in entries:
                    existing = session.query(ClassificationCacheModel).filter_by(
                        cache_key=e.cache_key
                    ).first()

                    if existing:
                        existing.is_pii = e.is_pii
                        existing.confidence = e.confidence
                        existing.method = e.method
                        existing.reason = e.reason
                        existing.category = e.entity_type
                        existing.entity_text = e.entity_text
                        existing.created_at = datetime.utcnow()
                        existing.last_hit = datetime.utcnow()
                    else:
                        row = ClassificationCacheModel(
                            cache_key=e.cache_key,
                            entity_text=e.entity_text,
                            is_pii=e.is_pii,
                            category=e.entity_type,
                            confidence=e.confidence,
                            method=e.method,
                            reason=e.reason,
                            hit_count=0,
                        )
                        session.add(row)

                session.commit()
                logger.debug("Stored %d classification cache entries to database", len(entries))

        except Exception as e:
            logger.debug("DB cache store failed (non-blocking): %s", e)

    # ─── MetadataStore REST Client (legacy) ───────────────────

    def _metadata_lookup_batch(self, cache_keys: list[str]) -> list[Optional[CacheEntry]]:
        """Batch lookup via MetadataStore REST client (legacy)."""
        try:
            rows = self.metadata_store.lookup_classification_cache(cache_keys)
            results = []
            for key in cache_keys:
                row = rows.get(key)
                if row is not None:
                    results.append(CacheEntry(
                        is_pii=row["is_pii"],
                        confidence=row["confidence"],
                        method=row["method"],
                        reason=row.get("reason", ""),
                        entity_type=row.get("entity_type", ""),
                        entity_text=row.get("entity_text", ""),
                        cache_key=key,
                        created_at=row.get("created_at", 0),
                        expires_at=row.get("expires_at", 0),
                        hit_count=row.get("hit_count", 0),
                    ))
                else:
                    results.append(None)
            return results
        except Exception as e:
            logger.debug("MetadataStore batch cache lookup failed: %s", e)
            return [None] * len(cache_keys)

    def _metadata_store_batch(self, entries: list[CacheEntry]) -> None:
        """Bulk store via MetadataStore REST client (legacy)."""
        try:
            payload = [
                {
                    "cache_key": e.cache_key,
                    "entity_type": e.entity_type,
                    "entity_text": e.entity_text,
                    "is_pii": e.is_pii,
                    "confidence": e.confidence,
                    "method": e.method,
                    "reason": e.reason,
                    "created_at": e.created_at,
                    "expires_at": e.expires_at,
                }
                for e in entries
            ]
            self.metadata_store.store_classification_cache(payload)
            logger.debug("Stored %d classification cache entries via MetadataStore", len(entries))
        except Exception as e:
            logger.debug("MetadataStore cache store failed (non-blocking): %s", e)
