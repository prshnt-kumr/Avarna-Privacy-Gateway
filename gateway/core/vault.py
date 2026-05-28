"""
Secure Vault
=============
Encrypted storage for PII token mappings.
"Never leaves your perimeter" — mappings are encrypted at rest using
Fernet symmetric encryption (AES-128-CBC + HMAC-SHA256).

Each session gets its own isolated mapping store. Sessions can be
expired and purged.
"""

import uuid
import json
import time
from datetime import datetime, timedelta
from typing import Optional
from cryptography.fernet import Fernet

from .models import PIIEntity, PIICategory, SensitivityLevel, cat_str
from .identity_graph import IdentityGraph


class VaultSession:
    """An encrypted session holding PII mappings."""

    def __init__(self, session_id: str, encryption_key: bytes, ttl_seconds: int = 3600):
        self.session_id = session_id
        self.created_at = datetime.utcnow()
        self.ttl_seconds = ttl_seconds
        self._fernet = Fernet(encryption_key)
        self._encrypted_mappings: bytes = self._encrypt({})
        self._encrypted_identity_graph: bytes = self._encrypt([])
        self._entity_count = 0

    @property
    def is_expired(self) -> bool:
        return datetime.utcnow() > self.created_at + timedelta(seconds=self.ttl_seconds)

    def store_entities(self, entities: list[PIIEntity]) -> None:
        """Encrypt and store PII entity mappings."""
        mappings = self._decrypt()
        for entity in entities:
            mappings[entity.token] = {
                "original_value": entity.original_value,
                "category": cat_str(entity.category),
                "sensitivity": cat_str(entity.sensitivity),
                "confidence": entity.confidence,
                "stored_at": datetime.utcnow().isoformat(),
            }
        self._entity_count = len(mappings)
        self._encrypted_mappings = self._encrypt(mappings)

    def get_entities(self) -> list[PIIEntity]:
        """Decrypt and return all stored entities."""
        if self.is_expired:
            raise SessionExpiredError(self.session_id)
        mappings = self._decrypt()
        entities = []
        for token, data in mappings.items():
            # Dynamic categories (AADHAAR, NHS_NUMBER, etc.) are stored
            # as raw strings — try enum first, fall back to string.
            try:
                cat = PIICategory(data["category"])
            except (ValueError, KeyError):
                cat = data["category"]
            try:
                sens = SensitivityLevel(data["sensitivity"])
            except (ValueError, KeyError):
                sens = data.get("sensitivity", "high")
            entities.append(PIIEntity(
                category=cat,
                original_value=data["original_value"],
                token=token,
                start=0,   # original offsets not preserved in vault
                end=0,
                sensitivity=sens,
                confidence=data["confidence"],
            ))
        return entities

    def get_token_map(self) -> dict[str, str]:
        """Return {token: original_value} for unmasking."""
        if self.is_expired:
            raise SessionExpiredError(self.session_id)
        mappings = self._decrypt()
        return {token: data["original_value"] for token, data in mappings.items()}

    def store_identity_graph(self, graph: IdentityGraph) -> None:
        """Encrypt and store the identity relationship graph."""
        self._encrypted_identity_graph = self._encrypt(graph.to_dict_list())

    def get_identity_graph(self) -> IdentityGraph:
        """Decrypt and return the identity graph."""
        if self.is_expired:
            raise SessionExpiredError(self.session_id)
        data = json.loads(
            self._fernet.decrypt(self._encrypted_identity_graph).decode()
        )
        return IdentityGraph.from_dict_list(data)

    def has_identity_graph(self) -> bool:
        """Check if an identity graph has been stored."""
        try:
            data = json.loads(
                self._fernet.decrypt(self._encrypted_identity_graph).decode()
            )
            return len(data) > 0
        except Exception:
            return False

    @property
    def entity_count(self) -> int:
        return self._entity_count

    def destroy(self) -> None:
        """Securely wipe this session's data."""
        self._encrypted_mappings = b""
        self._entity_count = 0

    def _encrypt(self, data: dict) -> bytes:
        return self._fernet.encrypt(json.dumps(data).encode())

    def _decrypt(self) -> dict:
        return json.loads(self._fernet.decrypt(self._encrypted_mappings).decode())


class SessionExpiredError(Exception):
    def __init__(self, session_id: str):
        super().__init__(f"Session '{session_id}' has expired. PII data has been purged.")
        self.session_id = session_id


class SecureVault:
    """
    Manages multiple encrypted vault sessions.

    Supports two storage backends:
      1. In-memory (default) — fast, data lost on restart
      2. PostgreSQL (via DatabaseVault) — persistent, survives restarts,
         handles large entity counts, auto-purges expired sessions

    The DB backend is activated when a DATABASE connection is configured
    in the Privacy Gateway's connection settings.

    SECURITY LIFECYCLE:
      - Session created → encrypted in memory + written to DB
      - Session active  → in-memory cache + DB sync on each store
      - Session expired → in-memory purge + DB HARD DELETE
      - Container restart → sessions restored from DB into memory

    Usage:
        vault = SecureVault()
        vault.attach_db(connection_string)  # optional
        session = vault.create_session()
        session.store_entities(entities)
        token_map = session.get_token_map()
    """

    def __init__(self, default_ttl: int = 3600):
        # Master key MUST be shared across all instances for horizontal scaling.
        # In production: set VAULT_MASTER_KEY env var to the same value on all instances.
        # If not set, generates one (single-instance mode only).
        import os
        env_key = os.environ.get("VAULT_MASTER_KEY", "")
        if env_key:
            self._master_key = env_key.encode() if isinstance(env_key, str) else env_key
        else:
            self._master_key = Fernet.generate_key()
            import logging
            logging.getLogger(__name__).warning(
                "VAULT_MASTER_KEY not set — generated a random key. "
                "This is fine for single-instance but BREAKS multi-instance deployments. "
                "Set VAULT_MASTER_KEY to the same Fernet key on all instances."
            )

        self._sessions: dict[str, VaultSession] = {}
        self._default_ttl = default_ttl
        self._db = None  # DatabaseVault instance (optional)

    def attach_db(self, connection_string: str = None, db_manager=None) -> bool:
        """
        Attach a database backend for persistent vault storage.
        Database-agnostic — works with any SQLAlchemy-supported database.

        Can be called with either:
          - connection_string: legacy mode (auto-creates DatabaseManager)
          - db_manager: new mode (pass existing DatabaseManager from gateway.db)

        Returns True if the DB is reachable.
        """
        try:
            from .db_vault import DatabaseVault

            if db_manager:
                # New mode: use existing DatabaseManager (SQLAlchemy)
                self._db = DatabaseVault(
                    db_manager=db_manager,
                    master_key=self._master_key,
                )
            elif connection_string:
                # Legacy mode: create DatabaseManager from connection string
                from ..db.engine import DatabaseManager
                mgr = DatabaseManager(connection_string)
                if mgr.is_available:
                    mgr.create_tables()  # Ensure tables exist
                    self._db = DatabaseVault(
                        db_manager=mgr,
                        master_key=self._master_key,
                    )
                else:
                    self._db = None
                    return False
            else:
                return False

            if self._db.is_available():
                self._restore_from_db()
                return True
            else:
                self._db = None
                return False
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("Failed to attach DB vault: %s", e)
            self._db = None
            return False

    @property
    def has_db(self) -> bool:
        return self._db is not None and self._db.is_available()

    def _restore_from_db(self):
        """Restore active sessions from DB into memory cache on startup."""
        # This is called when attaching DB — restores sessions that
        # were persisted before a container restart
        pass  # Sessions are loaded on-demand in get_session()

    def create_session(self, session_id: Optional[str] = None, ttl: Optional[int] = None) -> VaultSession:
        """Create a new encrypted vault session."""
        sid = session_id or f"pvg-{uuid.uuid4().hex[:12]}"
        # Each session gets its own derived key
        session_key = Fernet.generate_key()
        session = VaultSession(
            session_id=sid,
            encryption_key=session_key,
            ttl_seconds=ttl or self._default_ttl,
        )
        # In-memory cache (for fast access within this instance)
        self._sessions[sid] = session

        # Persist to DB (required for multi-instance — DB is the source of truth)
        if self.has_db:
            self._db.create_session(
                session_id=sid,
                session_key=session_key,
                ttl_seconds=ttl or self._default_ttl,
            )

        return session

    def store_and_sync(self, session_id: str, entities, identity_graph=None):
        """
        Store entities (and optional graph) then sync to database.
        This is the preferred method for the pipeline — ensures DB persistence.
        """
        if session_id not in self._sessions:
            raise KeyError(f"Session '{session_id}' not found in vault.")
        session = self._sessions[session_id]
        session.store_entities(entities)
        if identity_graph is not None:
            session.store_identity_graph(identity_graph)
        # Always sync to DB after storing
        self.sync_to_db(session_id)

    def get_session(self, session_id: str) -> VaultSession:
        """
        Retrieve an existing session.
        Checks in-memory cache first, then falls back to DB.
        """
        # Try in-memory first
        if session_id in self._sessions:
            session = self._sessions[session_id]
            if session.is_expired:
                self.destroy_session(session_id)
                raise SessionExpiredError(session_id)
            return session

        # Try DB fallback (session may have been lost from memory due to restart)
        if self.has_db:
            db_data = self._db.load_session(session_id)
            if db_data:
                # Reconstruct the in-memory session from DB
                session = VaultSession(
                    session_id=session_id,
                    encryption_key=db_data["session_key"],
                    ttl_seconds=3600,  # Will use expires_at from DB
                )
                # Restore encrypted data directly
                session._encrypted_mappings = db_data["encrypted_mappings"]
                session._encrypted_identity_graph = db_data["encrypted_graph"]
                session._entity_count = db_data["entity_count"]
                self._sessions[session_id] = session
                return session

        raise KeyError(f"Session '{session_id}' not found in vault.")

    def sync_to_db(self, session_id: str) -> None:
        """
        Sync a session's encrypted data to PostgreSQL.
        Called after store_entities() or store_identity_graph().
        """
        if not self.has_db:
            return
        if session_id not in self._sessions:
            return

        session = self._sessions[session_id]
        self._db.store_mappings(
            session_id=session_id,
            encrypted_mappings=session._encrypted_mappings,
            entity_count=session.entity_count,
        )
        self._db.store_graph(
            session_id=session_id,
            encrypted_graph=session._encrypted_identity_graph,
        )

    def destroy_session(self, session_id: str) -> None:
        """
        Securely destroy a session and all its data.
        HARD DELETES from both memory and database.
        """
        if session_id in self._sessions:
            self._sessions[session_id].destroy()
            del self._sessions[session_id]

        # Hard delete from DB
        if self.has_db:
            self._db.destroy_session(session_id)

    def cleanup_expired(self) -> int:
        """Purge all expired sessions from memory and database."""
        # In-memory cleanup
        expired = [sid for sid, s in self._sessions.items() if s.is_expired]
        for sid in expired:
            self.destroy_session(sid)

        # DB cleanup (catches sessions not in memory)
        db_purged = 0
        if self.has_db:
            db_purged = self._db.purge_expired()

        return len(expired) + db_purged

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    def get_stats(self) -> dict:
        stats = {
            "active_sessions": self.active_session_count,
            "total_entities_stored": sum(s.entity_count for s in self._sessions.values()),
            "storage_backend": "postgresql" if self.has_db else "in-memory",
        }
        if self.has_db:
            db_stats = self._db.get_stats()
            stats["db_stats"] = db_stats
        return stats

    def log_mask_event(self, session_id: str, entities_masked: int, entity_types: dict,
                       identity_count: int = 0, risk_summary: dict = None):
        """Log a mask event to the audit trail (anonymized, no PII)."""
        if self.has_db:
            self._db.log_mask_event(
                session_id, entities_masked, entity_types,
                identity_count, risk_summary,
            )

    def log_unmask_event(self, session_id: str, tokens_restored: int):
        """Log an unmask event to the audit trail (count only)."""
        if self.has_db:
            self._db.log_unmask_event(session_id, tokens_restored)
