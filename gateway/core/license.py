"""
Offline License Key System
===========================
Simple, offline-only licensing for Privacy Gateway.

How it works:
    1. Customer buys a license (e.g., 3 API keys, 5 API keys, unlimited).
    2. We (Avarna) generate the license key offline using the CLI tool.
    3. Customer enters the key in their deployment dashboard.
    4. Gateway validates the HMAC signature (no network call needed).
    5. Gateway enforces: can't create more API keys than the license allows.

License Key Format:
    PGW-{MAX_KEYS}-{RANDOM_16HEX}-{HMAC_8HEX}

    Examples:
        PGW-003-a1b2c3d4e5f6a7b8-9f3c2e1a   →  3 API keys allowed
        PGW-005-e9d8c7b6a5f4e3d2-4b7a1f8e   →  5 API keys allowed
        PGW-010-1a2b3c4d5e6f7a8b-c3d9e5f1   → 10 API keys allowed
        PGW-999-f1e2d3c4b5a6f7e8-2a4c6e80   →  unlimited (999 = ∞)

Enforcement:
    - Checked when creating a new API key
    - If active_keys >= max_allowed → block key creation
    - No monthly counters, no instance limits, no feature flags
    - 999 = unlimited API keys

Security:
    - Keys are HMAC-SHA256 signed — can't be forged without the secret
    - Signature verified offline — no API call, no phone-home
    - Raw key stored as SHA-256 hash in DB (same as before)

Generation:
    - ONLY via the offline CLI tool (generate_license_key.py)
    - NO generation endpoint in the gateway API
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Signing Secret ─────────────────────────────────────────────
# This secret is used to HMAC-sign license keys. Only Avarna knows it.
# In production, compile this into the binary or inject at build time.
# Changing this invalidates ALL previously issued license keys.
_LICENSE_SECRET = os.environ.get("LICENSE_SIGNING_SECRET", "").encode()
if not _LICENSE_SECRET:
    logger.warning(
        "LICENSE_SIGNING_SECRET not set; using empty string for licensing. "
        "License operations will still work but without cryptographic protection."
    )
    _LICENSE_SECRET = b""

# 999 means unlimited
UNLIMITED = 999

# Trial duration — 180 days from first deployment, then gateway blocks requests
TRIAL_DURATION_DAYS = 180


# ─── Data Class ─────────────────────────────────────────────────

@dataclass
class LicenseInfo:
    """Runtime representation of an active license."""
    max_api_keys: int           # 3, 5, 10, 999 (unlimited)
    organization: str
    activated_at: Optional[datetime]
    is_active: bool
    license_key_hash: str = ""

    @property
    def is_unlimited(self) -> bool:
        return self.max_api_keys >= UNLIMITED

    @property
    def plan_name(self) -> str:
        if self.max_api_keys >= UNLIMITED:
            return "unlimited"
        return f"{self.max_api_keys}-key"


# ─── Key Generation (offline only) ─────────────────────────────

def generate_license_key(max_api_keys: int) -> str:
    """
    Generate a signed license key. Called ONLY from the offline CLI tool.
    NOT exposed as an API endpoint.

    Args:
        max_api_keys: number of API keys allowed (3, 5, 10, 999 for unlimited)

    Returns:
        License key string: PGW-{MAX}-{RANDOM}-{HMAC}
    """
    if max_api_keys < 1 or max_api_keys > 999:
        raise ValueError("max_api_keys must be 1–999 (999 = unlimited)")

    max_str = f"{max_api_keys:03d}"
    random_part = secrets.token_hex(8)  # 16 hex chars
    payload = f"PGW-{max_str}-{random_part}"
    signature = hmac.new(_LICENSE_SECRET, payload.encode(), hashlib.sha256).hexdigest()[:8]
    return f"{payload}-{signature}"


def validate_license_key(key: str) -> Optional[int]:
    """
    Validate a license key's HMAC signature offline.

    Returns:
        max_api_keys (int) if valid, None if invalid/forged.
    """
    parts = key.split("-")
    if len(parts) != 4 or parts[0] != "PGW":
        return None

    max_str = parts[1]
    random_part = parts[2]
    provided_sig = parts[3]

    # Verify HMAC
    payload = f"PGW-{max_str}-{random_part}"
    expected_sig = hmac.new(_LICENSE_SECRET, payload.encode(), hashlib.sha256).hexdigest()[:8]

    if not hmac.compare_digest(provided_sig, expected_sig):
        return None

    # Parse max keys
    try:
        max_keys = int(max_str)
        if max_keys < 1 or max_keys > 999:
            return None
        return max_keys
    except ValueError:
        return None


def hash_key(raw_key: str) -> str:
    """SHA-256 hash of the raw license key for storage."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


# ─── License Manager ────────────────────────────────────────────

class LicenseManager:
    """
    Manages license activation and API key limit enforcement.

    Storage:
      - Database (SQLAlchemy) — persistent across restarts
      - In-memory — fallback (no license = 1 API key allowed)

    If no license is activated, allows 1 API key (trial mode).
    """

    def __init__(self):
        self._db = None
        self._current_license: Optional[LicenseInfo] = None
        self._trial_started_at: Optional[datetime] = None  # When trial began

    def attach_db(self, db_manager) -> bool:
        """Attach database and load active license + trial info."""
        if not db_manager or not db_manager.is_available:
            return False
        self._db = db_manager
        self._load_from_db()
        self._load_trial_info()
        return True

    @property
    def has_db(self) -> bool:
        return self._db is not None

    @property
    def license(self) -> LicenseInfo:
        """Get the current active license (or trial default)."""
        if self._current_license is None:
            return self._trial_default()
        return self._current_license

    def _trial_default(self) -> LicenseInfo:
        """No license activated → 1 API key allowed (trial)."""
        return LicenseInfo(
            max_api_keys=1,
            organization="(no license)",
            activated_at=None,
            is_active=False,
        )

    # ─── Trial Period Tracking ───────────────────────────────────

    def init_trial(self):
        """
        Called on gateway startup. Records when the trial started.
        If no trial_started_at exists yet, sets it to now.
        Idempotent — only writes the first time.
        """
        if self._trial_started_at is not None:
            return  # Already loaded from DB or set previously

        self._trial_started_at = datetime.utcnow()

        if self.has_db:
            self._save_trial_info()

        logger.info(
            "Trial started: %s (expires in %d days)",
            self._trial_started_at.isoformat(),
            TRIAL_DURATION_DAYS,
        )

    @property
    def trial_started_at(self) -> Optional[datetime]:
        return self._trial_started_at

    def is_trial_expired(self) -> bool:
        """
        Returns True if:
        - No active license AND
        - Trial period has elapsed (30 days from first start)

        If a valid license is active, trial expiry is irrelevant.
        """
        # Active license → trial doesn't matter
        if self._current_license is not None and self._current_license.is_active:
            return False

        # No trial start recorded → not expired yet (init_trial hasn't run)
        if self._trial_started_at is None:
            return False

        elapsed = datetime.utcnow() - self._trial_started_at
        return elapsed.days >= TRIAL_DURATION_DAYS

    def trial_days_remaining(self) -> int:
        """Days left in trial. Returns 0 if expired, -1 if licensed."""
        if self._current_license is not None and self._current_license.is_active:
            return -1  # Licensed, trial irrelevant

        if self._trial_started_at is None:
            return TRIAL_DURATION_DAYS  # Not started yet

        elapsed = datetime.utcnow() - self._trial_started_at
        remaining = TRIAL_DURATION_DAYS - elapsed.days
        return max(0, remaining)

    # ─── Activation ──────────────────────────────────────────────

    def activate(self, raw_key: str, organization: str = "") -> dict:
        """
        Activate a license key (offline validation — no network call).

        Returns:
            {"success": True, "max_api_keys": N, ...}
            or {"success": False, "error": "..."}
        """
        max_keys = validate_license_key(raw_key)
        if max_keys is None:
            return {"success": False, "error": "Invalid or forged license key"}

        key_hash = hash_key(raw_key)
        now = datetime.utcnow()

        info = LicenseInfo(
            max_api_keys=max_keys,
            organization=organization,
            activated_at=now,
            is_active=True,
            license_key_hash=key_hash,
        )

        self._current_license = info

        if self.has_db:
            self._save_to_db(info)

        plan = "unlimited" if max_keys >= UNLIMITED else f"{max_keys} API keys"
        logger.info("License activated: %s, org=%s", plan, organization)

        return {
            "success": True,
            "max_api_keys": max_keys,
            "plan": info.plan_name,
            "organization": organization,
        }

    def deactivate(self) -> bool:
        """Deactivate → reverts to trial (1 API key)."""
        if self._current_license is None:
            return False

        if self.has_db:
            self._db_deactivate(self._current_license.license_key_hash)

        self._current_license = None
        logger.info("License deactivated — trial mode (1 API key)")
        return True

    # ─── Enforcement ─────────────────────────────────────────────

    def check_api_key_limit(self, current_active_keys: int) -> dict:
        """
        Called before creating a new API key.
        Returns {"allowed": True} or {"allowed": False, "reason": "..."}.
        """
        lic = self.license
        if lic.max_api_keys >= UNLIMITED:
            return {"allowed": True}

        if current_active_keys >= lic.max_api_keys:
            return {
                "allowed": False,
                "reason": (
                    f"License allows {lic.max_api_keys} API key(s). "
                    f"You have {current_active_keys} active. "
                    f"Upgrade your license to create more."
                ),
                "max_api_keys": lic.max_api_keys,
                "current_keys": current_active_keys,
            }
        return {"allowed": True}

    # ─── Status ──────────────────────────────────────────────────

    def get_status(self) -> dict:
        """Dashboard status — includes trial expiry info."""
        lic = self.license
        days_remaining = self.trial_days_remaining()
        trial_expired = self.is_trial_expired()
        return {
            "is_active": lic.is_active,
            "plan": lic.plan_name,
            "max_api_keys": lic.max_api_keys,
            "is_unlimited": lic.is_unlimited,
            "organization": lic.organization,
            "activated_at": lic.activated_at.isoformat() if lic.activated_at else None,
            "storage_backend": "database" if self.has_db else "in-memory",
            # Trial info
            "trial_started_at": self._trial_started_at.isoformat() if self._trial_started_at else None,
            "trial_days_remaining": days_remaining,
            "trial_expired": trial_expired,
            "trial_duration_days": TRIAL_DURATION_DAYS,
        }

    # ─── DB Operations ───────────────────────────────────────────

    def _load_from_db(self):
        """Load the active license from database."""
        if not self.has_db:
            return
        try:
            from ..db.models import LicenseModel

            with self._db.session() as session:
                row = session.query(LicenseModel).filter_by(is_active=True).first()
                if not row:
                    return

                self._current_license = LicenseInfo(
                    max_api_keys=row.max_api_keys or 1,
                    organization=row.organization or "",
                    activated_at=row.activated_at,
                    is_active=True,
                    license_key_hash=row.license_key_hash,
                )
                logger.info(
                    "Loaded license: %s keys, org=%s",
                    row.max_api_keys, row.organization,
                )

        except Exception as e:
            logger.warning("Failed to load license from DB: %s", e)

    def _save_to_db(self, info: LicenseInfo):
        """Save license to database (deactivate any existing first)."""
        if not self.has_db:
            return
        try:
            from ..db.models import LicenseModel

            with self._db.session() as session:
                session.query(LicenseModel).filter_by(is_active=True).update(
                    {"is_active": False}
                )

                row = LicenseModel(
                    license_key_hash=info.license_key_hash,
                    max_api_keys=info.max_api_keys,
                    organization=info.organization,
                    activated_at=info.activated_at,
                    is_active=True,
                )
                session.add(row)
                session.commit()

        except Exception as e:
            logger.warning("Failed to save license to DB: %s", e)

    def _db_deactivate(self, key_hash: str):
        """Deactivate a license in the database."""
        if not self.has_db:
            return
        try:
            from ..db.models import LicenseModel

            with self._db.session() as session:
                session.query(LicenseModel).filter_by(
                    license_key_hash=key_hash
                ).update({"is_active": False})
                session.commit()

        except Exception as e:
            logger.warning("Failed to deactivate license in DB: %s", e)

    # ─── Trial Info DB Persistence ───────────────────────────────

    def _load_trial_info(self):
        """Load trial start time from database. If none exists, create one."""
        if not self.has_db:
            return
        try:
            from ..db.models import TrialInfoModel

            with self._db.session() as session:
                row = session.query(TrialInfoModel).first()
                if row:
                    self._trial_started_at = row.started_at
                    logger.info(
                        "Trial started at %s (%d days remaining)",
                        row.started_at.isoformat(),
                        self.trial_days_remaining(),
                    )
                else:
                    # First startup — record trial start now
                    self.init_trial()

        except Exception as e:
            logger.warning("Failed to load trial info from DB: %s", e)

    def _save_trial_info(self):
        """Save trial start time to database (only once, first startup)."""
        if not self.has_db or self._trial_started_at is None:
            return
        try:
            from ..db.models import TrialInfoModel

            with self._db.session() as session:
                existing = session.query(TrialInfoModel).first()
                if existing:
                    return  # Already saved — don't overwrite

                row = TrialInfoModel(
                    started_at=self._trial_started_at,
                    duration_days=TRIAL_DURATION_DAYS,
                )
                session.add(row)
                session.commit()

        except Exception as e:
            logger.warning("Failed to save trial info to DB: %s", e)
