"""
Database-Backed Vault (SQLAlchemy)
===================================
Persistent encrypted storage for PII token mappings and identity graphs.
Database-agnostic — works with PostgreSQL, MySQL, SQL Server, Oracle, SQLite.

SECURITY LIFECYCLE:
  Session created  → encrypted vault row inserted
  Session active   → mappings updated on each mask/unmask call
  Session expired  → row HARD DELETED (not soft-deleted, not archived)
  Audit trail      → only anonymized stats kept (no raw PII ever in audit)

Data at rest is double-encrypted:
  1. Fernet encryption in Python BEFORE writing to DB
  2. The DB only sees ciphertext

This module uses SQLAlchemy ORM for database-agnostic operation.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)


class DatabaseVault:
    """
    Database-backed vault for PII token mappings.
    Uses SQLAlchemy — works with any supported database.

    All data is Fernet-encrypted before touching the database.
    Sessions are hard-deleted on expiry — no raw PII lingers.
    Audit log stores only anonymized statistics.
    """

    def __init__(self, db_manager=None, master_key: bytes = None):
        """
        Args:
            db_manager: A DatabaseManager instance from gateway.db.engine
            master_key: Fernet key for encrypting session keys at rest.
                        In production, load from VAULT_MASTER_KEY env var.
                        Must be the SAME key across all instances for horizontal scaling.
        """
        self._db = db_manager
        self._master_fernet = Fernet(master_key or Fernet.generate_key())
        self._available: Optional[bool] = None

        if self._db:
            self._check_availability()

    def _check_availability(self):
        """Verify database is reachable."""
        try:
            if self._db and self._db.is_available:
                self._available = True
            else:
                self._available = False
        except Exception:
            self._available = False

    def is_available(self) -> bool:
        if self._available is None:
            self._check_availability()
        return self._available or False

    # ─── Session CRUD ─────────────────────────────────────────────

    def create_session(
        self,
        session_id: str,
        session_key: bytes,
        ttl_seconds: int = 3600,
    ) -> bool:
        """
        Insert a new vault session row.
        The session_key is encrypted with the master key before storage.
        """
        if not self.is_available():
            return False

        try:
            from ..db.models import VaultSessionModel

            # Encrypt the session's Fernet key with our master key
            encrypted_session_key = self._master_fernet.encrypt(session_key)
            empty_encrypted = Fernet(session_key).encrypt(json.dumps({}).encode())
            empty_graph = Fernet(session_key).encrypt(json.dumps([]).encode())
            expires_at = datetime.utcnow() + timedelta(seconds=ttl_seconds)

            with self._db.session() as session:
                # Check if already exists
                existing = session.query(VaultSessionModel).filter_by(
                    session_id=session_id
                ).first()
                if existing:
                    return True  # Already exists, no-op

                vault_session = VaultSessionModel(
                    session_id=session_id,
                    encrypted_mappings=empty_encrypted,
                    encrypted_graph=empty_graph,
                    encryption_key=encrypted_session_key,
                    entity_count=0,
                    expires_at=expires_at,
                )
                session.add(vault_session)
                session.commit()

            self._log_audit(session_id, "created")
            return True

        except Exception as e:
            logger.warning("DB vault create_session failed: %s", e)
            return False

    def store_mappings(
        self,
        session_id: str,
        encrypted_mappings: bytes,
        entity_count: int,
    ) -> bool:
        """Update the encrypted mappings for a session."""
        if not self.is_available():
            return False

        try:
            from ..db.models import VaultSessionModel

            with self._db.session() as session:
                vault_session = session.query(VaultSessionModel).filter_by(
                    session_id=session_id
                ).first()
                if vault_session:
                    vault_session.encrypted_mappings = encrypted_mappings
                    vault_session.entity_count = entity_count
                    vault_session.last_accessed = datetime.utcnow()
                    session.commit()
                    return True
            return False

        except Exception as e:
            logger.warning("DB vault store_mappings failed: %s", e)
            return False

    def store_graph(self, session_id: str, encrypted_graph: bytes) -> bool:
        """Update the encrypted identity graph for a session."""
        if not self.is_available():
            return False

        try:
            from ..db.models import VaultSessionModel

            with self._db.session() as session:
                vault_session = session.query(VaultSessionModel).filter_by(
                    session_id=session_id
                ).first()
                if vault_session:
                    vault_session.encrypted_graph = encrypted_graph
                    vault_session.last_accessed = datetime.utcnow()
                    session.commit()
                    return True
            return False

        except Exception as e:
            logger.warning("DB vault store_graph failed: %s", e)
            return False

    def load_session(self, session_id: str) -> Optional[dict]:
        """
        Load a session's encrypted data from DB.
        Returns dict with encrypted_mappings, encrypted_graph, encryption_key,
        entity_count, expires_at — or None if not found/expired.
        """
        if not self.is_available():
            return None

        try:
            from ..db.models import VaultSessionModel

            with self._db.session() as session:
                vault_session = session.query(VaultSessionModel).filter_by(
                    session_id=session_id
                ).first()

                if not vault_session:
                    return None

                # Check expiry
                if vault_session.expires_at and datetime.utcnow() > vault_session.expires_at:
                    # Expired — hard delete
                    session.delete(vault_session)
                    session.commit()
                    self._log_audit(session_id, "expired")
                    return None

                # Decrypt the session key
                session_key = self._master_fernet.decrypt(bytes(vault_session.encryption_key))

                # Update last_accessed
                vault_session.last_accessed = datetime.utcnow()
                session.commit()

                return {
                    "encrypted_mappings": bytes(vault_session.encrypted_mappings),
                    "encrypted_graph": bytes(vault_session.encrypted_graph),
                    "session_key": session_key,
                    "entity_count": vault_session.entity_count,
                    "expires_at": vault_session.expires_at,
                }

        except Exception as e:
            logger.warning("DB vault load_session failed: %s", e)
            return None

    def destroy_session(self, session_id: str) -> bool:
        """
        HARD DELETE a session and all its encrypted data.
        This is the critical security operation — no soft deletes.
        """
        if not self.is_available():
            return False

        try:
            from ..db.models import VaultSessionModel

            with self._db.session() as session:
                vault_session = session.query(VaultSessionModel).filter_by(
                    session_id=session_id
                ).first()
                if vault_session:
                    session.delete(vault_session)
                    session.commit()

            self._log_audit(session_id, "destroyed")
            logger.info("Vault session %s HARD DELETED from database", session_id)
            return True

        except Exception as e:
            logger.warning("DB vault destroy_session failed: %s", e)
            return False

    # ─── Expiry Cleanup ───────────────────────────────────────────

    def purge_expired(self) -> int:
        """
        Hard-delete ALL expired sessions from the database.
        Should be called periodically (e.g. every 60s via background task).
        Returns count of purged sessions.
        """
        if not self.is_available():
            return 0

        try:
            from ..db.models import VaultSessionModel

            with self._db.session() as session:
                expired = session.query(VaultSessionModel).filter(
                    VaultSessionModel.expires_at < datetime.utcnow()
                ).all()

                if not expired:
                    return 0

                count = len(expired)
                for vs in expired:
                    self._log_audit(vs.session_id, "expired", entities_masked=vs.entity_count)
                    session.delete(vs)

                session.commit()
                logger.info("Purged %d expired vault sessions from database", count)
                return count

        except Exception as e:
            logger.warning("DB vault purge_expired failed: %s", e)
            return 0

    # ─── Anonymized Audit Log ─────────────────────────────────────

    def _log_audit(
        self,
        session_id: str,
        event_type: str,
        entities_masked: int = 0,
        tokens_restored: int = 0,
        entity_types: dict = None,
        identity_count: int = 0,
        risk_summary: dict = None,
    ):
        """
        Write an anonymized audit log entry.
        CRITICAL: This NEVER contains raw PII values — only counts and types.
        """
        if not self.is_available():
            return

        try:
            from ..db.models import VaultAuditLogModel

            with self._db.session() as session:
                entry = VaultAuditLogModel(
                    session_id=session_id,
                    event_type=event_type,
                    entities_masked=entities_masked,
                    tokens_restored=tokens_restored,
                    entity_types=json.dumps(entity_types or {}),
                    identity_count=identity_count,
                    risk_summary=json.dumps(risk_summary or {}),
                )
                session.add(entry)
                session.commit()

        except Exception as e:
            logger.debug("Audit log write failed: %s", e)

    def log_mask_event(
        self,
        session_id: str,
        entities_masked: int,
        entity_types: dict,
        identity_count: int = 0,
        risk_summary: dict = None,
    ):
        """Log a mask operation (anonymized — counts only, no PII values)."""
        self._log_audit(
            session_id, "mask",
            entities_masked=entities_masked,
            entity_types=entity_types,
            identity_count=identity_count,
            risk_summary=risk_summary,
        )

    def log_unmask_event(self, session_id: str, tokens_restored: int):
        """Log an unmask operation (count only)."""
        self._log_audit(session_id, "unmask", tokens_restored=tokens_restored)

    # ─── Stats ────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Get vault statistics (no PII)."""
        if not self.is_available():
            return {"db_available": False}

        try:
            from ..db.models import VaultSessionModel, VaultAuditLogModel
            from sqlalchemy import func

            with self._db.session() as session:
                # Active sessions
                total = session.query(func.count(VaultSessionModel.session_id)).scalar() or 0
                total_entities = session.query(
                    func.coalesce(func.sum(VaultSessionModel.entity_count), 0)
                ).scalar()

                # Expired but not yet purged
                expired = session.query(func.count(VaultSessionModel.session_id)).filter(
                    VaultSessionModel.expires_at < datetime.utcnow()
                ).scalar() or 0

                # Audit entries
                audit_entries = session.query(func.count(VaultAuditLogModel.id)).scalar() or 0

                return {
                    "db_available": True,
                    "active_sessions": total - expired,
                    "expired_pending_purge": expired,
                    "total_entities_stored": total_entities,
                    "audit_log_entries": audit_entries,
                }

        except Exception as e:
            return {"db_available": False, "error": str(e)}

    def get_audit_log(self, limit: int = 50, session_id: str = None) -> list[dict]:
        """Retrieve anonymized audit log entries."""
        if not self.is_available():
            return []

        try:
            from ..db.models import VaultAuditLogModel

            with self._db.session() as session:
                query = session.query(VaultAuditLogModel).order_by(
                    VaultAuditLogModel.timestamp.desc()
                )
                if session_id:
                    query = query.filter_by(session_id=session_id)
                rows = query.limit(limit).all()

                return [
                    {
                        "session_id": r.session_id,
                        "event_type": r.event_type,
                        "entities_masked": r.entities_masked,
                        "tokens_restored": r.tokens_restored,
                        "entity_types": json.loads(r.entity_types) if isinstance(r.entity_types, str) else r.entity_types,
                        "identity_count": r.identity_count,
                        "risk_summary": json.loads(r.risk_summary) if isinstance(r.risk_summary, str) else r.risk_summary,
                        "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                    }
                    for r in rows
                ]

        except Exception as e:
            logger.warning("Audit log read failed: %s", e)
            return []

    # ─── Cleanup ──────────────────────────────────────────────────

    def close(self):
        """No-op — connection managed by DatabaseManager."""
        pass
