"""
First-class API Key management with per-key policy + LLM allowlist.

Each key carries:
    policy_id           — required (fail-closed if missing)
    allowed_connections — LLM connection ids this key may route to (empty = all)
    tags                — optional free-form labels (e.g. "eu", "retail")
    rate_limit_per_min  — optional, enforced by middleware

Keys use the pgw_ prefix, are SHA-256 hashed for storage.

Storage backends (in priority order):
    1. Database (SQLAlchemy) — multi-instance, persistent across restarts
    2. Encrypted file (legacy) — single-instance fallback
    3. In-memory — ephemeral, dev only

The DB backend auto-activates when attach_db() is called from main.py.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

KEY_PREFIX = "pgw_"
DATA_DIR = Path(os.environ.get("GATEWAY_DATA_DIR", "./data"))
KEYS_FILE = DATA_DIR / "api_keys.v2.enc"


@dataclass
class APIKey:
    key_id: str
    name: str
    description: str
    key_hash: str
    key_prefix: str                       # first 12 chars for UI ("pgw_ab12...")
    policy_id: Optional[str] = None       # required at runtime; None fails closed
    allowed_connections: list[str] = field(default_factory=list)   # empty = all allowed
    tags: list[str] = field(default_factory=list)
    rate_limit_per_min: int = 0            # 0 = unlimited
    revoked: bool = False
    created_at: float = field(default_factory=time.time)
    last_used: float = 0.0
    rotated_from: Optional[str] = None     # previous key_id if rotated


# ─── Pydantic Models ────────────────────────────────────────────

class APIKeyCreateRequest(BaseModel):
    name: str
    description: str = ""
    policy_id: str
    allowed_connections: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    rate_limit_per_min: int = 0


class APIKeyUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    policy_id: Optional[str] = None
    allowed_connections: Optional[list[str]] = None
    tags: Optional[list[str]] = None
    rate_limit_per_min: Optional[int] = None


class APIKeyResponse(BaseModel):
    key_id: str
    name: str
    description: str
    key_prefix: str
    policy_id: Optional[str]
    allowed_connections: list[str]
    tags: list[str]
    rate_limit_per_min: int
    revoked: bool
    created_at: float
    last_used: float


class APIKeyCreateResponse(APIKeyResponse):
    raw_key: str    # shown ONCE at creation time only


# ─── Store ─────────────────────────────────────────────────────

class APIKeyStore:
    """
    API key store with database-primary storage and in-memory cache.

    Startup flow:
        1. __init__: loads from encrypted file (legacy, if exists)
        2. attach_db(): switches to database backend
           - migrates any file-based keys into the database
           - all subsequent writes go to DB
           - in-memory dict acts as read cache
    """

    def __init__(self, storage_path: Optional[str] = None):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._path = Path(storage_path) if storage_path else KEYS_FILE
        self._fernet = self._init_fernet()
        self._keys: dict[str, APIKey] = {}
        self._db = None  # DatabaseManager instance
        self._load_from_file()

    def _init_fernet(self) -> Fernet:
        env_key = os.environ.get("GATEWAY_ENCRYPTION_KEY")
        if env_key:
            return Fernet(env_key.encode())
        key_file = DATA_DIR / ".fernet.key"
        if key_file.exists():
            return Fernet(key_file.read_bytes())
        k = Fernet.generate_key()
        key_file.write_bytes(k)
        return Fernet(k)

    # ─── File Backend (legacy fallback) ──────────────────────────

    def _load_from_file(self):
        """Load keys from encrypted file — used as initial source before DB is attached."""
        if not self._path.exists():
            logger.info("No API keys file found — starting fresh")
            return
        try:
            raw = self._path.read_bytes()
            if not raw:
                return
            data = self._fernet.decrypt(raw)
            records = json.loads(data)
            self._keys = {k: APIKey(**v) for k, v in records.items()}
            logger.info("Loaded %d API keys from file", len(self._keys))
        except Exception as e:
            logger.error(
                "CRITICAL: Failed to decrypt API keys: %s. "
                "Encryption key may have changed. Backing up to %s.bak",
                e, self._path,
            )
            try:
                import shutil
                shutil.copy2(self._path, str(self._path) + ".bak")
            except Exception:
                pass

    def _save_to_file(self):
        """Save to encrypted file — only used when no DB is attached."""
        if self._db is not None:
            return  # DB is primary, skip file writes
        data = json.dumps({k: asdict(v) for k, v in self._keys.items()})
        self._path.write_bytes(self._fernet.encrypt(data.encode()))

    # ─── Database Backend ────────────────────────────────────────

    def attach_db(self, db_manager) -> bool:
        """
        Attach a database backend. Migrates any file-based keys into the DB.
        After this call, all writes go to the database.
        """
        if not db_manager or not db_manager.is_available:
            return False

        self._db = db_manager

        try:
            # Migrate file-based keys to DB (idempotent — skips if already exists)
            migrated = 0
            for key_id, key in self._keys.items():
                if self._db_upsert(key):
                    migrated += 1

            if migrated:
                logger.info("Migrated %d API keys from file to database", migrated)

            # Now reload from DB to pick up any keys from other instances
            self._load_from_db()
            return True

        except Exception as e:
            logger.warning("Failed to attach DB for API keys: %s — falling back to file", e)
            self._db = None
            return False

    @property
    def has_db(self) -> bool:
        return self._db is not None

    def _load_from_db(self):
        """Load all keys from database into in-memory cache."""
        if not self.has_db:
            return
        try:
            from ..db.models import APIKeyModel

            with self._db.session() as session:
                rows = session.query(APIKeyModel).all()
                self._keys = {}
                for row in rows:
                    self._keys[row.key_id] = APIKey(
                        key_id=row.key_id,
                        name=row.name,
                        description=row.description or "",
                        key_hash=row.key_hash,
                        key_prefix=row.key_prefix or "",
                        policy_id=row.policy_id or None,
                        allowed_connections=json.loads(row.allowed_connections or "[]"),
                        tags=json.loads(row.tags or "[]"),
                        rate_limit_per_min=row.rate_limit_per_min or 0,
                        revoked=row.revoked or False,
                        created_at=row.created_at or 0.0,
                        last_used=row.last_used or 0.0,
                        rotated_from=row.rotated_from,
                    )
                logger.info("Loaded %d API keys from database", len(self._keys))

        except Exception as e:
            logger.warning("Failed to load API keys from DB: %s", e)

    def _db_upsert(self, key: APIKey) -> bool:
        """Insert or update a single key in the database."""
        if not self.has_db:
            return False
        try:
            from ..db.models import APIKeyModel

            with self._db.session() as session:
                existing = session.query(APIKeyModel).filter_by(key_id=key.key_id).first()
                if existing:
                    # Update all fields
                    existing.name = key.name
                    existing.description = key.description
                    existing.key_hash = key.key_hash
                    existing.key_prefix = key.key_prefix
                    existing.policy_id = key.policy_id or ""
                    existing.allowed_connections = json.dumps(key.allowed_connections)
                    existing.tags = json.dumps(key.tags)
                    existing.rate_limit_per_min = key.rate_limit_per_min
                    existing.revoked = key.revoked
                    existing.created_at = key.created_at
                    existing.last_used = key.last_used
                    existing.rotated_from = key.rotated_from
                else:
                    row = APIKeyModel(
                        key_id=key.key_id,
                        name=key.name,
                        description=key.description,
                        key_hash=key.key_hash,
                        key_prefix=key.key_prefix,
                        policy_id=key.policy_id or "",
                        allowed_connections=json.dumps(key.allowed_connections),
                        tags=json.dumps(key.tags),
                        rate_limit_per_min=key.rate_limit_per_min,
                        revoked=key.revoked,
                        created_at=key.created_at,
                        last_used=key.last_used,
                        rotated_from=key.rotated_from,
                    )
                    session.add(row)
                session.commit()
            return True

        except Exception as e:
            logger.warning("DB upsert failed for key %s: %s", key.key_id, e)
            return False

    def _db_delete(self, key_id: str) -> bool:
        """Hard delete a key from the database."""
        if not self.has_db:
            return False
        try:
            from ..db.models import APIKeyModel

            with self._db.session() as session:
                row = session.query(APIKeyModel).filter_by(key_id=key_id).first()
                if row:
                    session.delete(row)
                    session.commit()
                    return True
            return False

        except Exception as e:
            logger.warning("DB delete failed for key %s: %s", key_id, e)
            return False

    def _persist(self, key: APIKey):
        """Write a key to the active backend (DB or file)."""
        if self.has_db:
            self._db_upsert(key)
        else:
            self._save_to_file()

    # ─── Public API (unchanged interface) ────────────────────────

    @staticmethod
    def _hash(raw: str) -> str:
        return hashlib.sha256(raw.encode()).hexdigest()

    def create(
        self,
        name: str,
        policy_id: str,
        description: str = "",
        allowed_connections: Optional[list[str]] = None,
        tags: Optional[list[str]] = None,
        rate_limit_per_min: int = 0,
    ) -> tuple[str, APIKey]:
        raw = KEY_PREFIX + secrets.token_urlsafe(32)
        rec = APIKey(
            key_id="key_" + uuid.uuid4().hex[:12],
            name=name,
            description=description,
            key_hash=self._hash(raw),
            key_prefix=raw[:12],
            policy_id=policy_id,
            allowed_connections=list(allowed_connections or []),
            tags=list(tags or []),
            rate_limit_per_min=rate_limit_per_min,
        )
        self._keys[rec.key_id] = rec
        self._persist(rec)
        logger.info("Created API key '%s' (id=%s, policy=%s)", name, rec.key_id, policy_id)
        return raw, rec

    def get(self, key_id: str) -> Optional[APIKey]:
        return self._keys.get(key_id)

    def validate(self, raw_key: str) -> Optional[APIKey]:
        """
        Validate raw key → return record. Touches last_used.

        Checks in-memory cache first. On miss, refreshes from DB
        (another instance may have created the key after we loaded).
        """
        h = self._hash(raw_key)
        for rec in self._keys.values():
            if rec.key_hash == h and not rec.revoked:
                rec.last_used = time.time()
                self._persist(rec)
                return rec

        # DB fallback: key may have been created by another instance
        if self.has_db:
            self._load_from_db()  # Refresh cache
            for rec in self._keys.values():
                if rec.key_hash == h and not rec.revoked:
                    rec.last_used = time.time()
                    self._persist(rec)
                    return rec

        return None

    def update(self, key_id: str, **changes) -> Optional[APIKey]:
        rec = self._keys.get(key_id)
        if not rec:
            return None
        for k, v in changes.items():
            if hasattr(rec, k) and v is not None:
                setattr(rec, k, v)
        self._persist(rec)
        return rec

    def revoke(self, key_id: str) -> bool:
        rec = self._keys.get(key_id)
        if not rec:
            return False
        rec.revoked = True
        self._persist(rec)
        logger.info("Revoked API key id=%s", key_id)
        return True

    def delete(self, key_id: str) -> bool:
        if key_id in self._keys:
            del self._keys[key_id]
            if self.has_db:
                self._db_delete(key_id)
            else:
                self._save_to_file()
            return True
        return False

    def rotate(self, key_id: str) -> Optional[tuple[str, APIKey]]:
        """Create a replacement key with same policy/settings, revoke the old one."""
        old = self._keys.get(key_id)
        if not old:
            return None
        raw, new = self.create(
            name=old.name + " (rotated)",
            policy_id=old.policy_id,
            description=old.description,
            allowed_connections=list(old.allowed_connections),
            tags=list(old.tags),
            rate_limit_per_min=old.rate_limit_per_min,
        )
        new.rotated_from = old.key_id
        self.revoke(old.key_id)
        self._persist(new)
        return raw, new

    def list_all(self) -> list[APIKey]:
        return list(self._keys.values())

    def policy_in_use(self, policy_id: str) -> list[APIKey]:
        """Return keys that reference a given policy — used to block deletion."""
        return [k for k in self._keys.values() if k.policy_id == policy_id and not k.revoked]

    def to_response(self, rec: APIKey) -> APIKeyResponse:
        return APIKeyResponse(
            key_id=rec.key_id,
            name=rec.name,
            description=rec.description,
            key_prefix=rec.key_prefix + "...",
            policy_id=rec.policy_id,
            allowed_connections=list(rec.allowed_connections),
            tags=list(rec.tags),
            rate_limit_per_min=rec.rate_limit_per_min,
            revoked=rec.revoked,
            created_at=rec.created_at,
            last_used=rec.last_used,
        )

    @property
    def has_keys(self) -> bool:
        # Bootstrap mode exits as soon as ANY key has ever been created,
        # even if all are currently revoked. Otherwise revoking the last key
        # would silently disable auth entirely.
        return len(self._keys) > 0
