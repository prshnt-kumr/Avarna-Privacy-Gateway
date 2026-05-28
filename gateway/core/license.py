"""
Online License System (v2 — phones home for verification)
==========================================================
The gateway no longer validates license keys offline. Instead it asks
the Avarna License Server, which holds the signing secret and the
authoritative record of every issued key.

Flow:
    1. Customer pastes their license key in the dashboard.
    2. Gateway POSTs the key to AVARNA_LICENSE_SERVER/api/verify.
    3. Server returns {valid: bool, max_api_keys, organization,
       expires_at, ...}.
    4. Gateway caches the answer in its local DB.
    5. Every 30 days the gateway re-checks. If the server is
       unreachable, it enters a 7-day grace period before blocking
       new API key creation.

Trial mode (no license activated):
    - 1 API key allowed
    - Lasts 180 days from first deployment
    - After that, gateway blocks new API key creation until activation.

License key format (server-issued, opaque to the client):
    PGW-{MAX_KEYS}-{RANDOM_16HEX}-{HMAC_8HEX}

The gateway does NOT need the HMAC signing secret — only the license
server needs it. The gateway just calls /api/verify and trusts the
response over HTTPS.

Enforcement principles (anti-tamper, within the limits of self-hosted SW):
    - License server URL is HARD-CODED. Customers cannot redirect
      verification at a fake server via env vars.
    - Re-verification uses the stored hash via /api/reverify. No need
      for the customer to keep the raw key in an env var. The check
      fires automatically on schedule with no opt-out.
    - Both API key creation AND PII redaction traffic are gated by
      license status. Customers cannot keep using "old" API keys
      after a license expires.
    - Trial expiry blocks new key creation. The dashboard stops
      generating new keys; existing trial key keeps functioning
      until the trial truly expires server-side enforcement is added.

Customers who really want to defeat this can fork and edit the
source. That violates the Business Source License — that is the
real protection. The code-level enforcement keeps honest customers
on the licensed path.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Configuration ─────────────────────────────────────────────

# HARD-CODED — no env var override.
# Customers cannot point this at a fake/captive server to bypass licensing.
# (If you fork the code to point elsewhere, you are violating the BSL.)
LICENSE_SERVER_URL = "https://license.avarna.co"

# Timeout for the HTTPS call. Tight so a slow server doesn't hang requests.
# Configurable so air-gapped staging environments can extend it for slow
# corporate proxies — but it can't be set to "infinity" by code-level
# enforcement; very large values still let the grace period kick in if
# we never get a real answer.
VERIFY_TIMEOUT_SECONDS = max(2, min(60, int(os.environ.get("AVARNA_LICENSE_TIMEOUT", "10"))))

# Re-verify cadence
REVERIFY_INTERVAL_DAYS = 30
# How long the gateway tolerates an unreachable license server
GRACE_PERIOD_DAYS = 7
# Trial duration if no license is activated
TRIAL_DURATION_DAYS = 180
# 999 means unlimited
UNLIMITED = 999

# License key format — sanity check before we hit the network
_KEY_RE = re.compile(r"^PGW-\d{3}-[0-9a-f]{16}-[0-9a-f]{8}$")


# ─── Data Class ─────────────────────────────────────────────────

@dataclass
class LicenseInfo:
    """Runtime representation of an active license."""
    max_api_keys: int
    organization: str
    activated_at: Optional[datetime]
    expires_at: Optional[datetime]
    last_verified_at: Optional[datetime]
    grace_started_at: Optional[datetime]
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

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.utcnow() >= self.expires_at

    @property
    def days_until_expiry(self) -> Optional[int]:
        if self.expires_at is None:
            return None
        delta = self.expires_at - datetime.utcnow()
        return max(0, delta.days)

    @property
    def needs_reverify(self) -> bool:
        if self.last_verified_at is None:
            return True
        elapsed = datetime.utcnow() - self.last_verified_at
        return elapsed.days >= REVERIFY_INTERVAL_DAYS

    @property
    def in_grace_period(self) -> bool:
        return self.grace_started_at is not None

    @property
    def grace_days_remaining(self) -> int:
        if self.grace_started_at is None:
            return GRACE_PERIOD_DAYS
        elapsed = datetime.utcnow() - self.grace_started_at
        return max(0, GRACE_PERIOD_DAYS - elapsed.days)

    @property
    def grace_expired(self) -> bool:
        return self.in_grace_period and self.grace_days_remaining == 0


# ─── Helpers ────────────────────────────────────────────────────

def hash_key(raw_key: str) -> str:
    """SHA-256 hash of the raw license key for storage / comparison."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


def looks_like_license_key(raw_key: str) -> bool:
    """Cheap client-side format check (no signature verification)."""
    return bool(_KEY_RE.match(raw_key or ""))


def _parse_iso(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    # Strip the trailing Z that JS often emits
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        # Strip timezone so it's comparable to naive datetime.utcnow()
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt
    except ValueError:
        return None


# ─── Online verification ───────────────────────────────────────

def _post_json(path: str, body: dict) -> dict:
    """
    POST a JSON body to LICENSE_SERVER_URL + path and parse the response.

    Returns:
        - on success:                    server's JSON dict (usually has `valid`)
        - on structured 4xx with `valid`: server's JSON dict (rejection)
        - on network / parse failure:    {"valid": None, "error": "..."}
    """
    url = f"{LICENSE_SERVER_URL}{path}"
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"content-type": "application/json", "user-agent": "avarna-gateway/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=VERIFY_TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            data = json.loads(e.read().decode("utf-8"))
            if "valid" in data:
                return data
        except Exception:
            pass
        return {"valid": None, "error": f"HTTP {e.code}"}
    except urllib.error.URLError as e:
        return {"valid": None, "error": f"network: {e.reason}"}
    except (TimeoutError, json.JSONDecodeError) as e:
        return {"valid": None, "error": str(e)}


def verify_online(raw_key: str) -> dict:
    """
    Activate-time call. Submits the raw key to /api/verify.

    Used only during activation. After activation we use the hash
    via reverify_by_hash() so we never need the raw key again.
    """
    return _post_json("/api/verify", {"license_key": raw_key})


def reverify_by_hash(key_hash: str) -> dict:
    """
    Periodic re-check using the stored hash. Submits to /api/reverify.

    The hash is what we stored at activation — we do not need (nor
    want) to keep the raw key around just so we can re-verify.
    """
    return _post_json("/api/reverify", {"key_hash": key_hash})


# ─── License Manager ────────────────────────────────────────────

class LicenseManager:
    """
    Manages license activation, periodic re-verification, and trial.

    Storage:
      - Database (SQLAlchemy) — persists across restarts
      - In-memory fallback — no license = 1 API key (trial)

    Behavior:
      - If no license activated → trial defaults (1 API key, 180 days).
      - After activation, re-verifies every 30 days with the license server.
      - If server is unreachable → 7-day grace, then license deactivates.
    """

    def __init__(self):
        self._db = None
        self._current_license: Optional[LicenseInfo] = None
        self._trial_started_at: Optional[datetime] = None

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
        """Current license — or trial default if none active."""
        if self._current_license is None:
            return self._trial_default()
        return self._current_license

    def _trial_default(self) -> LicenseInfo:
        """No license activated → 1 API key allowed (trial)."""
        return LicenseInfo(
            max_api_keys=1,
            organization="(no license)",
            activated_at=None,
            expires_at=None,
            last_verified_at=None,
            grace_started_at=None,
            is_active=False,
        )

    # ─── Trial Period Tracking ───────────────────────────────────

    def init_trial(self):
        """Records when the trial started — idempotent."""
        if self._trial_started_at is not None:
            return
        self._trial_started_at = datetime.utcnow()
        if self.has_db:
            self._save_trial_info()
        logger.info(
            "Trial started: %s (expires in %d days)",
            self._trial_started_at.isoformat(), TRIAL_DURATION_DAYS,
        )

    @property
    def trial_started_at(self) -> Optional[datetime]:
        return self._trial_started_at

    def is_trial_expired(self) -> bool:
        """True if no active license and trial period has elapsed."""
        if self._current_license is not None and self._current_license.is_active:
            return False
        if self._trial_started_at is None:
            return False
        elapsed = datetime.utcnow() - self._trial_started_at
        return elapsed.days >= TRIAL_DURATION_DAYS

    def trial_days_remaining(self) -> int:
        """Days left in trial. 0 if expired, -1 if licensed."""
        if self._current_license is not None and self._current_license.is_active:
            return -1
        if self._trial_started_at is None:
            return TRIAL_DURATION_DAYS
        elapsed = datetime.utcnow() - self._trial_started_at
        return max(0, TRIAL_DURATION_DAYS - elapsed.days)

    # ─── Activation (calls license server) ───────────────────────

    def activate(self, raw_key: str, organization: str = "") -> dict:
        """
        Activate a license by calling the license server.

        Activation is ONLINE — if the server is unreachable, we refuse
        rather than guess (the customer can retry once their network is up).

        Returns:
            {"success": True, "max_api_keys": N, ...}  or
            {"success": False, "error": "..."}
        """
        if not looks_like_license_key(raw_key):
            return {"success": False, "error": "Invalid license key format"}

        result = verify_online(raw_key)

        if result.get("valid") is True:
            now = datetime.utcnow()
            expires = _parse_iso(result.get("expires_at"))
            org_from_server = (result.get("organization") or "").strip()
            org = org_from_server or organization

            info = LicenseInfo(
                max_api_keys=int(result["max_api_keys"]),
                organization=org,
                activated_at=now,
                expires_at=expires,
                last_verified_at=now,
                grace_started_at=None,
                is_active=True,
                license_key_hash=hash_key(raw_key),
            )
            self._current_license = info
            if self.has_db:
                self._save_to_db(info)
            logger.info(
                "License activated: %s, org=%s, expires=%s",
                info.plan_name, info.organization,
                info.expires_at.isoformat() if info.expires_at else "—",
            )
            return {
                "success": True,
                "max_api_keys": info.max_api_keys,
                "plan": info.plan_name,
                "organization": info.organization,
                "expires_at": info.expires_at.isoformat() if info.expires_at else None,
            }

        if result.get("valid") is False:
            reason = result.get("reason", "invalid")
            human = {
                "expired": "License has expired",
                "revoked": "License has been revoked",
                "unknown_key": "License key not recognized — please double-check it",
                "invalid_signature": "Invalid license key (signature mismatch)",
            }.get(reason, f"License rejected: {reason}")
            logger.warning("License activation rejected (reason=%s)", reason)
            return {"success": False, "error": human, "reason": reason}

        # valid is None → network error
        err = result.get("error", "unknown network error")
        logger.error("Could not reach license server during activation: %s", err)
        return {
            "success": False,
            "error": (
                "Could not reach the Avarna license server. "
                f"Please check your network and try again. ({err})"
            ),
            "reason": "network_error",
        }

    # ─── Re-verification (periodic) ──────────────────────────────

    def reverify_if_due(self) -> dict:
        """
        Refresh the active license against the server if 30 days have
        passed since the last successful verification.

        Uses /api/reverify with the stored hash — no raw key needed.
        Customers cannot suppress this check via env vars; the only way
        to "not be checked" is to be offline, which trips the 7-day
        grace and then blocks. That's intentional.

        Returns a status dict — caller usually ignores it; this is
        called for the side effects on `self._current_license`.
        """
        lic = self._current_license
        if lic is None or not lic.is_active:
            return {"action": "no-op", "reason": "no active license"}

        if not lic.needs_reverify:
            return {"action": "skipped", "reason": "within 30-day window"}

        result = reverify_by_hash(lic.license_key_hash)
        now = datetime.utcnow()

        if result.get("valid") is True:
            lic.last_verified_at = now
            lic.grace_started_at = None
            lic.max_api_keys = int(result["max_api_keys"])
            lic.expires_at = _parse_iso(result.get("expires_at")) or lic.expires_at
            if self.has_db:
                self._save_to_db(lic)
            return {"action": "reverified", "valid": True}

        if result.get("valid") is False:
            reason = result.get("reason", "invalid")
            logger.warning("Re-verify FAILED (reason=%s) — deactivating license", reason)
            self._current_license = None
            if self.has_db:
                self._db_deactivate(lic.license_key_hash)
            return {"action": "deactivated", "valid": False, "reason": reason}

        # Network error — enter / continue grace
        if lic.grace_started_at is None:
            lic.grace_started_at = now
            if self.has_db:
                self._save_to_db(lic)
            logger.warning("Re-verify network error — entering %d-day grace period", GRACE_PERIOD_DAYS)
            return {"action": "grace-started", "grace_days_remaining": GRACE_PERIOD_DAYS}

        if lic.grace_expired:
            logger.error("Grace period exhausted — deactivating license")
            self._current_license = None
            if self.has_db:
                self._db_deactivate(lic.license_key_hash)
            return {"action": "deactivated", "valid": None, "reason": "grace_expired"}

        return {"action": "in-grace", "grace_days_remaining": lic.grace_days_remaining}

    # ─── Deactivation ────────────────────────────────────────────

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

    def check_request_allowed(self) -> dict:
        """
        Shared license gate for any operation that requires a healthy
        license: API key creation, PII redaction, etc.

        Returns {"allowed": True} or {"allowed": False, "reason": "...",
        "status": "trial_expired"|"license_expired"|"license_inactive"|...}.

        Triggers a lazy re-verify if 30 days have elapsed since the
        last successful check.
        """
        self.reverify_if_due()
        lic = self.license

        # Active license but expired (server-side) → block
        if lic.is_active and lic.is_expired:
            return {
                "allowed": False,
                "status": "license_expired",
                "reason": "License has expired. Please renew with Avarna.",
                "expires_at": lic.expires_at.isoformat() if lic.expires_at else None,
            }

        # No active license + trial used up → block (Fix #1)
        if not lic.is_active and self.is_trial_expired():
            return {
                "allowed": False,
                "status": "trial_expired",
                "reason": (
                    f"Trial expired after {TRIAL_DURATION_DAYS} days. "
                    f"Activate a license to continue using the gateway."
                ),
            }

        return {"allowed": True}

    def check_api_key_limit(self, current_active_keys: int) -> dict:
        """
        Called before creating a new API key. Adds the per-license
        key-count cap on top of the shared license gate.
        """
        gate = self.check_request_allowed()
        if not gate["allowed"]:
            return gate

        lic = self.license

        if lic.max_api_keys >= UNLIMITED:
            return {"allowed": True}

        if current_active_keys >= lic.max_api_keys:
            return {
                "allowed": False,
                "status": "key_limit",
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
        """Dashboard status — includes trial, expiry, and grace info."""
        # Refresh in case it's been >30 days since last verify
        self.reverify_if_due()

        lic = self.license
        return {
            "is_active": lic.is_active,
            "plan": lic.plan_name,
            "max_api_keys": lic.max_api_keys,
            "is_unlimited": lic.is_unlimited,
            "organization": lic.organization,
            "activated_at": lic.activated_at.isoformat() if lic.activated_at else None,
            "expires_at": lic.expires_at.isoformat() if lic.expires_at else None,
            "days_until_expiry": lic.days_until_expiry,
            "last_verified_at": lic.last_verified_at.isoformat() if lic.last_verified_at else None,
            "in_grace_period": lic.in_grace_period,
            "grace_days_remaining": lic.grace_days_remaining if lic.in_grace_period else None,
            "storage_backend": "database" if self.has_db else "in-memory",
            "license_server": LICENSE_SERVER_URL,
            # Trial info
            "trial_started_at": self._trial_started_at.isoformat() if self._trial_started_at else None,
            "trial_days_remaining": self.trial_days_remaining(),
            "trial_expired": self.is_trial_expired(),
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
                    expires_at=getattr(row, "expires_at", None),
                    last_verified_at=getattr(row, "last_verified_at", None),
                    grace_started_at=getattr(row, "grace_started_at", None),
                    is_active=True,
                    license_key_hash=row.license_key_hash,
                )
                logger.info(
                    "Loaded license: %s keys, org=%s, expires=%s",
                    row.max_api_keys, row.organization,
                    self._current_license.expires_at.isoformat() if self._current_license.expires_at else "—",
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
                session.query(LicenseModel).filter(
                    LicenseModel.is_active.is_(True),
                    LicenseModel.license_key_hash != info.license_key_hash,
                ).update({"is_active": False})

                row = session.query(LicenseModel).filter_by(
                    license_key_hash=info.license_key_hash
                ).first()
                if row:
                    row.max_api_keys = info.max_api_keys
                    row.organization = info.organization
                    row.activated_at = info.activated_at
                    row.is_active = True
                    # New fields — guarded so old DB schemas don't blow up
                    if hasattr(row, "expires_at"):
                        row.expires_at = info.expires_at
                    if hasattr(row, "last_verified_at"):
                        row.last_verified_at = info.last_verified_at
                    if hasattr(row, "grace_started_at"):
                        row.grace_started_at = info.grace_started_at
                else:
                    row = LicenseModel(
                        license_key_hash=info.license_key_hash,
                        max_api_keys=info.max_api_keys,
                        organization=info.organization,
                        activated_at=info.activated_at,
                        is_active=True,
                    )
                    # Set new fields only if the column exists on the model
                    for field in ("expires_at", "last_verified_at", "grace_started_at"):
                        if hasattr(LicenseModel, field):
                            setattr(row, field, getattr(info, field))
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
                    return
                row = TrialInfoModel(
                    started_at=self._trial_started_at,
                    duration_days=TRIAL_DURATION_DAYS,
                )
                session.add(row)
                session.commit()
        except Exception as e:
            logger.warning("Failed to save trial info to DB: %s", e)
