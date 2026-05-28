"""
SQLAlchemy Models
==================
Database-agnostic table definitions for the Privacy Gateway.
Works with PostgreSQL, MySQL, SQL Server, Oracle, SQLite.

All tables use standard SQL types for maximum compatibility.
No database-specific features (JSONB, ARRAY, etc.) — JSON is stored
as TEXT and parsed in Python.
"""

from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, Text, LargeBinary, DateTime,
    Boolean, Float, Index, UniqueConstraint,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


# ─── Vault Sessions ──────────────────────────────────────────────

class VaultSessionModel(Base):
    """
    Encrypted PII token mappings per session.
    Each mask request creates a session; unmask reads from it.
    Data is Fernet-encrypted BEFORE storage — the DB only sees ciphertext.
    """
    __tablename__ = "vault_sessions"

    session_id = Column(String(255), primary_key=True)
    encrypted_mappings = Column(LargeBinary, nullable=False)
    encrypted_graph = Column(LargeBinary, nullable=False)
    encryption_key = Column(LargeBinary, nullable=False)  # Session key encrypted with master key
    entity_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=False)
    last_accessed = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("idx_vault_expires", "expires_at"),
        Index("idx_vault_last_accessed", "last_accessed"),
    )


class VaultAuditLogModel(Base):
    """
    Anonymized audit trail for vault operations.
    CRITICAL: Never contains raw PII — only counts and type names.
    """
    __tablename__ = "vault_audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(255), nullable=False)
    event_type = Column(String(50), nullable=False)  # created, mask, unmask, expired, destroyed
    entities_masked = Column(Integer, default=0)
    tokens_restored = Column(Integer, default=0)
    entity_types = Column(Text, default="{}")  # JSON string: {"PERSON": 3, "EMAIL": 2}
    identity_count = Column(Integer, default=0)
    risk_summary = Column(Text, default="{}")  # JSON string: {"high": 1, "medium": 2}
    timestamp = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_audit_session", "session_id"),
        Index("idx_audit_time", "timestamp"),
    )


# ─── Token Registry ──────────────────────────────────────────────

class TokenRegistryModel(Base):
    """
    Global token-to-value mappings for cross-agent token deduplication.
    Ensures the same PII value always gets the same token across instances.
    """
    __tablename__ = "token_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    value_hash = Column(String(64), nullable=False)  # SHA-256 hash of original value (never store plaintext)
    token = Column(String(255), nullable=False)  # e.g., [PERSON_1]
    category = Column(String(100), nullable=False)  # e.g., PERSON, EMAIL
    session_id = Column(String(255), nullable=False)  # Which session owns this token
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_token_hash", "value_hash"),
        Index("idx_token_session", "session_id"),
        UniqueConstraint("value_hash", "session_id", "category", name="uq_token_value_session"),
    )


# ─── API Keys ────────────────────────────────────────────────────

class APIKeyModel(Base):
    """
    API key storage — replaces file-based api_keys.v2.enc for multi-instance support.
    Keys are SHA-256 hashed; the raw key is only shown once at creation.
    """
    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key_id = Column(String(255), unique=True, nullable=False)       # e.g. "key_abc123def456"
    name = Column(String(255), nullable=False)
    description = Column(Text, default="")
    key_hash = Column(String(128), nullable=False)                  # SHA-256 of raw key
    key_prefix = Column(String(20), default="")                     # First 12 chars for UI display
    policy_id = Column(String(255), default="")                     # Required at runtime; empty fails closed
    allowed_connections = Column(Text, default="[]")                 # JSON array of connection IDs
    tags = Column(Text, default="[]")                                # JSON array of free-form labels
    rate_limit_per_min = Column(Integer, default=0)                  # 0 = unlimited
    revoked = Column(Boolean, default=False)
    created_at = Column(Float, default=0.0)                          # epoch timestamp (matches APIKey dataclass)
    last_used = Column(Float, default=0.0)                           # epoch timestamp
    rotated_from = Column(String(255), nullable=True)                # Previous key_id if rotated

    __table_args__ = (
        Index("idx_apikey_hash", "key_hash"),
        Index("idx_apikey_revoked", "revoked"),
    )


# ─── Agent Sessions ──────────────────────────────────────────────

class AgentSessionModel(Base):
    """
    Agent session tracking for multi-agent workflows.
    Stores session metrics, TTL, and token counters.
    """
    __tablename__ = "agent_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(255), nullable=False)
    agent_id = Column(String(255), nullable=False)
    agent_role = Column(String(255), default="")
    token_count = Column(Integer, default=0)
    request_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_active = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=True)
    metadata_json = Column(Text, default="{}")  # JSON string for flexible metadata

    __table_args__ = (
        Index("idx_agent_session", "session_id"),
        Index("idx_agent_id", "agent_id"),
        UniqueConstraint("session_id", "agent_id", name="uq_agent_session"),
    )


# ─── Classification Cache ────────────────────────────────────────

class ClassificationCacheModel(Base):
    """
    Entity classification cache for deduplicating LLM calls.
    Stores the result of 'is this text PII?' classification.
    """
    __tablename__ = "classification_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    cache_key = Column(String(64), unique=True, nullable=False)  # SHA-256 hash of (text + context)
    entity_text = Column(Text, nullable=False)  # The text that was classified
    is_pii = Column(Boolean, nullable=False)
    category = Column(String(100), default="")  # PII category if is_pii
    confidence = Column(Float, default=0.0)
    method = Column(String(50), default="")  # classifier method: llm, presidio, regex
    reason = Column(Text, default="")  # Why this classification
    hit_count = Column(Integer, default=1)  # How many times this entry was used
    created_at = Column(DateTime, default=datetime.utcnow)
    last_hit = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_cache_key", "cache_key"),
        Index("idx_cache_category", "category"),
    )


# ─── License Keys ────────────────────────────────────────────────

class LicenseModel(Base):
    """
    License key activation record.

    The gateway no longer validates keys offline — it asks the Avarna
    License Server. This table caches the server's authoritative answer
    so the gateway can keep running between re-verifications.

    Re-verify cadence is 30 days (see core.license.REVERIFY_INTERVAL_DAYS).
    If the server is unreachable during a scheduled re-verify, the gateway
    enters a 7-day grace period — `grace_started_at` records when it began.
    """
    __tablename__ = "license_info"

    id = Column(Integer, primary_key=True, autoincrement=True)
    license_key_hash = Column(String(128), unique=True, nullable=False)
    max_api_keys = Column(Integer, default=1)         # 3, 5, 10, 999=unlimited
    organization = Column(String(255), default="")
    activated_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    # ── v2 columns: online verification ──
    expires_at = Column(DateTime, nullable=True)        # license server's authoritative expiry
    last_verified_at = Column(DateTime, nullable=True)  # last successful /api/verify response
    grace_started_at = Column(DateTime, nullable=True)  # set when re-verify started failing; cleared on success


class TrialInfoModel(Base):
    """
    Tracks when the trial period started.
    Only one row ever exists — created on first gateway startup.

    The authoritative trial duration lives in
    core.license.TRIAL_DURATION_DAYS (currently 180 days). This
    column is informational only and matches the constant at the
    time the row is written.
    """
    __tablename__ = "trial_info"

    id = Column(Integer, primary_key=True, autoincrement=True)
    started_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    duration_days = Column(Integer, default=180)


# ─── Instance Registry ───────────────────────────────────────────

class InstanceRegistryModel(Base):
    """
    Tracks running gateway instances for load balancing awareness.
    Each instance registers itself on startup and sends heartbeats.
    """
    __tablename__ = "instance_registry"

    instance_id = Column(String(255), primary_key=True)
    hostname = Column(String(255), default="")
    port = Column(Integer, default=0)
    version = Column(String(50), default="")
    started_at = Column(DateTime, default=datetime.utcnow)
    last_heartbeat = Column(DateTime, default=datetime.utcnow)
    status = Column(String(50), default="active")  # active, draining, stopped
    request_count = Column(Integer, default=0)

    __table_args__ = (
        Index("idx_instance_status", "status"),
    )


# ─── Runtime Settings ────────────────────────────────────────────

class RuntimeSettingModel(Base):
    """
    Tunable runtime settings stored in the database.
    Admin can change these from the dashboard without restarting.
    Falls back to environment variables → hardcoded defaults.

    Critical settings (ENCRYPTION_KEY, DATABASE_URL) are NOT stored here —
    they remain env-only for security.
    """
    __tablename__ = "runtime_settings"

    key = Column(String(255), primary_key=True)
    value = Column(Text, nullable=False)
    description = Column(Text, default="")
    category = Column(String(100), default="general")  # performance, classifier, pipeline
    value_type = Column(String(50), default="string")   # int, float, string, bool
    min_value = Column(Float, nullable=True)             # validation: min (for int/float)
    max_value = Column(Float, nullable=True)             # validation: max (for int/float)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    updated_by = Column(String(255), default="system")   # "system", "admin", "env"

    __table_args__ = (
        Index("idx_runtime_settings_category", "category"),
    )
