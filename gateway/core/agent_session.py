"""
Agent Session Manager
=====================
Manages sessions for the OpenAI-compatible proxy.

Key design decisions:
  - SHARED token registry: If Agent A and Agent B both see "John Smith",
    they get the same [PERSON_1] token. Efficient, avoids duplicate work.
  - Per-session vaults: Each session still has its own encrypted vault
    for isolation, but the global registry handles deduplication.
  - Session headers: X-Privacy-Session for explicit tracking.
  - Auto-session: If no header, derive from API key hash or generate new.

Storage backends (in priority order):
  1. Database (SQLAlchemy) — multi-instance, persistent across restarts
  2. In-memory — ephemeral, single-instance only

The DB backend auto-activates when attach_db() is called from main.py.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class AgentSessionInfo:
    """Metadata about an agent proxy session."""
    session_id: str
    created_at: float
    last_used: float
    request_count: int = 0
    entities_masked: int = 0
    tokens_restored: int = 0
    model: str = ""
    agent_label: str = ""          # e.g. "researcher", "analyst"

    def touch(self):
        self.last_used = time.time()
        self.request_count += 1


class GlobalTokenRegistry:
    """
    Shared token registry across sessions.

    When Agent A masks "John Smith" → [PERSON_1], and later Agent B
    encounters "John Smith", it also gets [PERSON_1] — not a new token.

    This avoids duplicate detection work and keeps tokens consistent
    across the entire gateway.

    Thread-safe: uses a lock for concurrent access.
    """

    def __init__(self):
        self._value_to_token: dict[str, str] = {}   # "John Smith" → "[PERSON_1]"
        self._token_to_value: dict[str, str] = {}   # "[PERSON_1]" → "John Smith"
        self._lock = Lock()

    def lookup_value(self, original_value: str) -> Optional[str]:
        """Check if a value already has a token assigned."""
        with self._lock:
            return self._value_to_token.get(original_value)

    def lookup_token(self, token: str) -> Optional[str]:
        """Get the original value for a token."""
        with self._lock:
            return self._token_to_value.get(token)

    def register(self, original_value: str, token: str):
        """Register a value ↔ token mapping."""
        with self._lock:
            self._value_to_token[original_value] = token
            self._token_to_value[token] = original_value

    def get_all_mappings(self) -> dict[str, str]:
        """Return a copy of token → value mappings."""
        with self._lock:
            return dict(self._token_to_value)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._value_to_token)

    def clear(self):
        with self._lock:
            self._value_to_token.clear()
            self._token_to_value.clear()


class AgentSessionManager:
    """
    Manages proxy sessions for agents.

    Responsibilities:
      - Create / retrieve sessions by header or auto-generation
      - Track session metadata (request count, entities, timing)
      - Provide the global token registry
      - Clean up expired sessions
      - Persist session metadata to database for multi-instance support
    """

    def __init__(self, session_ttl: int = 7200):
        self._sessions: dict[str, AgentSessionInfo] = {}
        self._lock = Lock()
        self._session_ttl = session_ttl
        self._db = None  # DatabaseManager instance
        self.token_registry = GlobalTokenRegistry()

    def attach_db(self, db_manager) -> bool:
        """
        Attach a SQLAlchemy database backend for persistent session tracking.
        Loads any existing sessions from DB into the in-memory cache.
        """
        if not db_manager or not db_manager.is_available:
            return False
        self._db = db_manager
        self._load_from_db()
        logger.info("Agent session manager: database backend attached")
        return True

    @property
    def has_db(self) -> bool:
        return self._db is not None

    def _load_from_db(self):
        """Load active sessions from database into in-memory cache."""
        if not self.has_db:
            return
        try:
            from ..db.models import AgentSessionModel
            import calendar

            with self._db.session() as session:
                rows = session.query(AgentSessionModel).all()
                for row in rows:
                    created = calendar.timegm(row.created_at.timetuple()) if row.created_at else time.time()
                    last_active = calendar.timegm(row.last_active.timetuple()) if row.last_active else created
                    metadata = json.loads(row.metadata_json or "{}") if row.metadata_json else {}

                    info = AgentSessionInfo(
                        session_id=row.session_id,
                        created_at=created,
                        last_used=last_active,
                        request_count=row.request_count or 0,
                        entities_masked=metadata.get("entities_masked", 0),
                        tokens_restored=metadata.get("tokens_restored", 0),
                        model=metadata.get("model", ""),
                        agent_label=row.agent_role or "",
                    )
                    self._sessions[row.session_id] = info

                if rows:
                    logger.info("Loaded %d agent sessions from database", len(rows))

        except Exception as e:
            logger.warning("Failed to load agent sessions from DB: %s", e)

    def _db_upsert(self, info: AgentSessionInfo):
        """Persist session info to database."""
        if not self.has_db:
            return
        try:
            from ..db.models import AgentSessionModel

            metadata = json.dumps({
                "entities_masked": info.entities_masked,
                "tokens_restored": info.tokens_restored,
                "model": info.model,
            })

            with self._db.session() as session:
                existing = session.query(AgentSessionModel).filter_by(
                    session_id=info.session_id,
                    agent_id=info.session_id,  # Use session_id as agent_id for proxy sessions
                ).first()

                if existing:
                    existing.request_count = info.request_count
                    existing.last_active = datetime.utcnow()
                    existing.agent_role = info.agent_label
                    existing.metadata_json = metadata
                else:
                    row = AgentSessionModel(
                        session_id=info.session_id,
                        agent_id=info.session_id,
                        agent_role=info.agent_label,
                        token_count=0,
                        request_count=info.request_count,
                        metadata_json=metadata,
                    )
                    session.add(row)
                session.commit()

        except Exception as e:
            logger.debug("Agent session DB upsert failed: %s", e)

    def _db_delete(self, session_id: str):
        """Remove session from database."""
        if not self.has_db:
            return
        try:
            from ..db.models import AgentSessionModel

            with self._db.session() as session:
                row = session.query(AgentSessionModel).filter_by(
                    session_id=session_id,
                    agent_id=session_id,
                ).first()
                if row:
                    session.delete(row)
                    session.commit()

        except Exception as e:
            logger.debug("Agent session DB delete failed: %s", e)

    def get_or_create(
        self,
        session_header: Optional[str] = None,
        api_key: Optional[str] = None,
        agent_label: str = "",
    ) -> AgentSessionInfo:
        """
        Get an existing session or create a new one.

        Priority:
          1. X-Privacy-Session header → use as session ID
          2. API key hash → derive session ID (same key = same session)
          3. Generate new UUID session
        """
        if session_header:
            session_id = session_header
        elif api_key:
            # Derive a stable session ID from the API key
            # Same agent with same key always gets the same session
            session_id = "key-" + hashlib.sha256(
                api_key.encode()
            ).hexdigest()[:12]
        else:
            session_id = str(uuid.uuid4())[:12]

        with self._lock:
            if session_id in self._sessions:
                info = self._sessions[session_id]
                info.touch()
                if agent_label:
                    info.agent_label = agent_label
                # Persist updated metadata (every N requests to reduce DB writes)
                if info.request_count % 5 == 0:
                    self._db_upsert(info)
                return info

            # Create new session
            now = time.time()
            info = AgentSessionInfo(
                session_id=session_id,
                created_at=now,
                last_used=now,
                agent_label=agent_label,
            )
            self._sessions[session_id] = info
            self._db_upsert(info)
            logger.info("Created agent session: %s (label=%s)", session_id, agent_label)
            return info

    def get_session(self, session_id: str) -> Optional[AgentSessionInfo]:
        """Get session info by ID."""
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> list[AgentSessionInfo]:
        """List all active sessions."""
        with self._lock:
            return list(self._sessions.values())

    def destroy_session(self, session_id: str) -> bool:
        """Remove a session."""
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                self._db_delete(session_id)
                logger.info("Destroyed agent session: %s", session_id)
                return True
            return False

    def cleanup_expired(self):
        """Remove sessions that haven't been used within TTL."""
        now = time.time()
        with self._lock:
            expired = [
                sid for sid, info in self._sessions.items()
                if (now - info.last_used) > self._session_ttl
            ]
            for sid in expired:
                del self._sessions[sid]
                self._db_delete(sid)
                logger.info("Expired agent session: %s", sid)

    def get_stats(self) -> dict:
        """Return summary stats."""
        with self._lock:
            return {
                "active_sessions": len(self._sessions),
                "global_tokens_registered": self.token_registry.size,
                "storage_backend": "database" if self.has_db else "in-memory",
                "sessions": [
                    {
                        "session_id": info.session_id,
                        "request_count": info.request_count,
                        "entities_masked": info.entities_masked,
                        "agent_label": info.agent_label,
                        "age_seconds": int(time.time() - info.created_at),
                    }
                    for info in self._sessions.values()
                ],
            }
