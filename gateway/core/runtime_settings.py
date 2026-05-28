"""
Runtime Settings Store
=======================
Tunable settings stored in PostgreSQL, changeable from the dashboard.
Priority: DB value → environment variable → hardcoded default.

Critical settings (ENCRYPTION_KEY, DATABASE_URL) are env-only and
cannot be changed from the UI.

Usage:
    from gateway.core.runtime_settings import runtime_settings

    # Read (hot — every call checks DB with a short TTL cache)
    batch_size = runtime_settings.get_int("classifier_max_batch")
    timeout = runtime_settings.get_float("classifier_llm_timeout")

    # Write (from API/dashboard)
    runtime_settings.set("classifier_max_batch", "5", updated_by="admin")
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ─── Setting Definitions ──────────────────────────────────────────
# Each tunable setting: key, default, env_var, type, min, max, description, category

@dataclass
class SettingDef:
    key: str
    default: str
    env_var: str                  # environment variable to check as fallback
    value_type: str = "int"       # int, float, string, bool
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    description: str = ""
    category: str = "general"


# ── All tunable settings ──
SETTING_DEFINITIONS: List[SettingDef] = [
    # ── Classifier / Performance ──
    SettingDef(
        key="classifier_max_batch",
        default="1",
        env_var="CLASSIFIER_MAX_BATCH",
        value_type="int",
        min_value=1, max_value=20,
        description="Max entities per LLM batch call. 1=fastest on most GPUs, 3-5=balanced, 10+=high-throughput servers.",
        category="performance",
    ),
    SettingDef(
        key="classifier_llm_timeout",
        default="8.0",
        env_var="CLASSIFIER_LLM_TIMEOUT",
        value_type="float",
        min_value=2.0, max_value=60.0,
        description="Timeout (seconds) for each LLM classification call.",
        category="performance",
    ),
    SettingDef(
        key="classifier_retry_timeout",
        default="5.0",
        env_var="CLASSIFIER_LLM_RETRY_TIMEOUT",
        value_type="float",
        min_value=1.0, max_value=30.0,
        description="Timeout (seconds) for individual entity retry after batch failure.",
        category="performance",
    ),
    SettingDef(
        key="classifier_context_window",
        default="40",
        env_var="CLASSIFIER_CONTEXT_WINDOW",
        value_type="int",
        min_value=20, max_value=500,
        description="Characters of surrounding text included for context classification.",
        category="performance",
    ),
    SettingDef(
        key="classifier_llm_keep_alive",
        default="30m",
        env_var="CLASSIFIER_LLM_KEEP_ALIVE",
        value_type="string",
        description="How long Ollama keeps the model loaded in memory between requests.",
        category="performance",
    ),
    SettingDef(
        key="classifier_llm_model",
        default="qwen2.5:7b",
        env_var="CLASSIFIER_LLM_MODEL",
        value_type="string",
        description="Ollama model used for PII context classification.",
        category="classifier",
    ),
    SettingDef(
        key="embedding_model",
        default="BAAI/bge-large-en-v1.5",
        env_var="EMBEDDING_MODEL",
        value_type="string",
        description="Sentence-transformers model for local embeddings.",
        category="classifier",
    ),
    SettingDef(
        key="use_llm_first",
        default="true",
        env_var="USE_LLM_FIRST",
        value_type="bool",
        description="Send all entities to LLM first (true) or use rules-first (false).",
        category="classifier",
    ),
    # ── Pipeline ──
    SettingDef(
        key="vault_session_ttl_hours",
        default="24",
        env_var="VAULT_SESSION_TTL_HOURS",
        value_type="int",
        min_value=1, max_value=720,
        description="Hours before vault sessions expire and PII mappings are deleted.",
        category="pipeline",
    ),
    SettingDef(
        key="cache_ttl_hours",
        default="168",
        env_var="CLASSIFICATION_CACHE_TTL_HOURS",
        value_type="int",
        min_value=1, max_value=8760,
        description="Hours before classification cache entries expire (default: 7 days).",
        category="pipeline",
    ),
]

# Build lookup
_DEFS_BY_KEY: Dict[str, SettingDef] = {s.key: s for s in SETTING_DEFINITIONS}

# ── Critical settings that are NEVER exposed to the UI ──
CRITICAL_ENV_ONLY = frozenset([
    "GATEWAY_ENCRYPTION_KEY",
    "GATEWAY_DATABASE_URL",
    "POSTGRES_PASSWORD",
    "POSTGRES_USER",
])


class RuntimeSettingsStore:
    """
    DB-backed settings with in-memory TTL cache.
    Hot-reads: every get() checks the in-memory cache (refreshed every 10s).
    """

    def __init__(self, cache_ttl: float = 10.0):
        self._cache: Dict[str, str] = {}
        self._cache_ts: float = 0.0
        self._cache_ttl = cache_ttl
        self._db_available = False

    # ── Initialization ────────────────────────────────────────────

    def init_defaults(self):
        """
        Called at startup. Seed DB with any settings that don't exist yet.
        Existing DB values are NOT overwritten.
        """
        try:
            from ..db.engine import get_db_manager
            db = get_db_manager()
            if not db.is_available:
                logger.info("Runtime settings: DB not available, using env/defaults only")
                return

            from ..db.models import RuntimeSettingModel

            with db.session() as session:
                existing_keys = {
                    row.key for row in session.query(RuntimeSettingModel.key).all()
                }

                new_count = 0
                for sdef in SETTING_DEFINITIONS:
                    if sdef.key not in existing_keys:
                        # Check env var first, then use default
                        env_val = os.environ.get(sdef.env_var, "")
                        initial_value = env_val if env_val else sdef.default
                        source = "env" if env_val else "system"

                        setting = RuntimeSettingModel(
                            key=sdef.key,
                            value=initial_value,
                            description=sdef.description,
                            category=sdef.category,
                            value_type=sdef.value_type,
                            min_value=sdef.min_value,
                            max_value=sdef.max_value,
                            updated_by=source,
                        )
                        session.add(setting)
                        new_count += 1

                if new_count:
                    session.commit()
                    logger.info("Runtime settings: seeded %d new settings in DB", new_count)

            self._db_available = True
            self._refresh_cache()
        except Exception as e:
            logger.warning("Runtime settings init failed (using env/defaults): %s", e)
            self._db_available = False

    # ── Read ──────────────────────────────────────────────────────

    def _refresh_cache(self):
        """Reload all settings from DB into memory."""
        try:
            from ..db.engine import get_db_manager
            from ..db.models import RuntimeSettingModel

            db = get_db_manager()
            if not db.is_available:
                self._db_available = False
                return

            with db.session() as session:
                rows = session.query(RuntimeSettingModel).all()
                self._cache = {row.key: row.value for row in rows}
                self._cache_ts = time.time()
                self._db_available = True
        except Exception as e:
            logger.debug("Cache refresh failed: %s", e)
            self._db_available = False

    def _ensure_cache(self):
        """Refresh cache if stale."""
        if time.time() - self._cache_ts > self._cache_ttl:
            self._refresh_cache()

    def get(self, key: str) -> str:
        """
        Get a setting value. Priority: DB → env → default.
        Returns string value — use get_int/get_float/get_bool for typed access.
        """
        sdef = _DEFS_BY_KEY.get(key)
        if sdef is None:
            return ""

        # Try DB cache
        if self._db_available:
            self._ensure_cache()
            if key in self._cache:
                return self._cache[key]

        # Fallback: environment variable
        env_val = os.environ.get(sdef.env_var, "")
        if env_val:
            return env_val

        # Final fallback: hardcoded default
        return sdef.default

    def get_int(self, key: str) -> int:
        try:
            return int(self.get(key))
        except (ValueError, TypeError):
            sdef = _DEFS_BY_KEY.get(key)
            return int(sdef.default) if sdef else 0

    def get_float(self, key: str) -> float:
        try:
            return float(self.get(key))
        except (ValueError, TypeError):
            sdef = _DEFS_BY_KEY.get(key)
            return float(sdef.default) if sdef else 0.0

    def get_bool(self, key: str) -> bool:
        val = self.get(key).lower().strip()
        return val in ("true", "1", "yes", "on")

    # ── Write ─────────────────────────────────────────────────────

    def set(self, key: str, value: str, updated_by: str = "admin") -> bool:
        """
        Update a setting in the database.
        Validates type and range before saving.
        Returns True on success, False on failure.
        """
        sdef = _DEFS_BY_KEY.get(key)
        if sdef is None:
            logger.warning("Attempted to set unknown setting: %s", key)
            return False

        # Validate
        error = self._validate(sdef, value)
        if error:
            logger.warning("Setting validation failed for %s=%s: %s", key, value, error)
            return False

        try:
            from ..db.engine import get_db_manager
            from ..db.models import RuntimeSettingModel

            db = get_db_manager()
            if not db.is_available:
                logger.warning("Cannot save setting %s: DB not available", key)
                return False

            with db.session() as session:
                existing = session.query(RuntimeSettingModel).filter_by(key=key).first()
                if existing:
                    existing.value = value
                    existing.updated_by = updated_by
                    existing.updated_at = datetime.utcnow()
                else:
                    setting = RuntimeSettingModel(
                        key=key,
                        value=value,
                        description=sdef.description,
                        category=sdef.category,
                        value_type=sdef.value_type,
                        min_value=sdef.min_value,
                        max_value=sdef.max_value,
                        updated_by=updated_by,
                    )
                    session.add(setting)
                session.commit()

            # Update local cache immediately
            self._cache[key] = value
            self._cache_ts = time.time()
            logger.info("Runtime setting updated: %s = %s (by %s)", key, value, updated_by)
            return True
        except Exception as e:
            logger.error("Failed to save setting %s: %s", key, e)
            return False

    def _validate(self, sdef: SettingDef, value: str) -> Optional[str]:
        """Validate a setting value. Returns error message or None."""
        if sdef.value_type == "int":
            try:
                v = int(value)
            except ValueError:
                return f"Must be an integer, got: {value}"
            if sdef.min_value is not None and v < sdef.min_value:
                return f"Minimum is {int(sdef.min_value)}, got {v}"
            if sdef.max_value is not None and v > sdef.max_value:
                return f"Maximum is {int(sdef.max_value)}, got {v}"

        elif sdef.value_type == "float":
            try:
                v = float(value)
            except ValueError:
                return f"Must be a number, got: {value}"
            if sdef.min_value is not None and v < sdef.min_value:
                return f"Minimum is {sdef.min_value}, got {v}"
            if sdef.max_value is not None and v > sdef.max_value:
                return f"Maximum is {sdef.max_value}, got {v}"

        elif sdef.value_type == "bool":
            if value.lower().strip() not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
                return f"Must be true/false, got: {value}"

        return None

    # ── Listing for UI ────────────────────────────────────────────

    def list_all(self) -> List[Dict[str, Any]]:
        """Return all settings with current values and metadata for the UI."""
        self._ensure_cache()
        result = []
        for sdef in SETTING_DEFINITIONS:
            current = self.get(sdef.key)
            source = "default"
            if sdef.key in self._cache and self._db_available:
                source = "database"
            elif os.environ.get(sdef.env_var, ""):
                source = "environment"

            result.append({
                "key": sdef.key,
                "value": current,
                "default": sdef.default,
                "env_var": sdef.env_var,
                "value_type": sdef.value_type,
                "min_value": sdef.min_value,
                "max_value": sdef.max_value,
                "description": sdef.description,
                "category": sdef.category,
                "source": source,
            })
        return result


# ─── Module-Level Singleton ───────────────────────────────────────

_store: Optional[RuntimeSettingsStore] = None


def get_runtime_settings() -> RuntimeSettingsStore:
    """Get or create the singleton RuntimeSettingsStore."""
    global _store
    if _store is None:
        _store = RuntimeSettingsStore()
    return _store


# Convenience alias
runtime_settings = get_runtime_settings()
