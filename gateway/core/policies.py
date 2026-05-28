"""
Policy Profiles — per-API-key PII masking rules.

Concepts
--------
- **Template**: shipped-with-the-gateway recipe (HIPAA, GDPR, etc.). Read-only.
- **Profile**: org-editable policy created by cloning a template (or blank).
  API keys reference Profiles, never Templates directly.
- **Rule**: a combination of entities that escalates criticality when co-occurring.
- **Action**: what to do at each criticality level (mask / block / audit).

Enforcement is per-request (v1). Session-scope can be added later.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DATA_DIR = Path(os.environ.get("GATEWAY_DATA_DIR", "./data"))
POLICY_FILE = DATA_DIR / "policies.enc"


# ─── Enums ─────────────────────────────────────────────────────────

class Criticality(str, Enum):
    OFF = "off"          # do not detect / do not mask (passthrough)
    LOW = "low"          # mask, no audit
    MEDIUM = "medium"    # mask, standard audit
    HIGH = "high"        # mask, full audit
    CRITICAL = "critical"  # mask, full audit, may block


class ActionMode(str, Enum):
    MASK = "mask"          # replace with token
    PASSTHROUGH = "passthrough"  # let through untouched
    BLOCK = "block"        # reject request entirely


# ─── Entity Registry (mirrors PIICategory in models.py) ──────────

# Built-in entity types — always available
BUILT_IN_ENTITIES = [
    "PERSON",
    "EMAIL",
    "PHONE",
    "SSN",
    "CREDIT_CARD",
    "ADDRESS",
    "IP_ADDRESS",
    "DATE_OF_BIRTH",
    "PASSPORT",
    "DRIVER_LICENSE",
    "BANK_ACCOUNT",
    "API_KEY",
    "SIN",
    "NATIONAL_ID",
    "INSURANCE_ID",
    "PAN_CARD",
]


def get_supported_entities() -> list[str]:
    """Return built-in + all dynamic entity types from the pattern registry."""
    entities = list(BUILT_IN_ENTITIES)
    try:
        from .pattern_registry import get_registry
        registry = get_registry()
        for p in registry.patterns:
            if p.category not in entities:
                entities.append(p.category)
    except Exception:
        pass
    return entities


# Backward-compatible alias
SUPPORTED_ENTITIES = BUILT_IN_ENTITIES


# ─── Profile Structure ────────────────────────────────────────────

@dataclass
class EntityRule:
    """Per-entity detection toggle + base criticality."""
    entity: str                    # e.g. "EMAIL"
    enabled: bool = True
    criticality: Criticality = Criticality.MEDIUM


@dataclass
class CustomPattern:
    """
    A user-defined PII detection pattern — stored per-policy.

    US policy might have SSN/US-phone patterns.
    India policy might have PAN/Aadhaar/Indian-mobile patterns.
    Standard built-in patterns always run; these are ADDITIONAL.
    """
    id: str                          # unique within this policy
    name: str                        # display name (e.g. "Indian PAN Card")
    description: str = ""
    category: str = ""               # PII category (e.g. "PAN_CARD") — auto-registered
    sensitivity: str = "high"        # critical | high | medium | low
    regex: str = ""                  # standalone regex pattern
    regex_cue: str = ""              # higher-confidence regex with cue words
    confidence: float = 0.85         # base confidence for standalone
    confidence_cue: float = 0.92     # confidence for cue-word variant
    cue_words: list[str] = field(default_factory=list)
    always_mask: bool = False        # skip classifier — always mask
    enabled: bool = True


@dataclass
class CombinationRule:
    """When N entities co-occur in the same request, escalate criticality."""
    id: str
    name: str
    entities: list[str]            # entity types that must all be present
    escalate_to: Criticality = Criticality.CRITICAL
    action: ActionMode = ActionMode.MASK    # override action when rule fires


@dataclass
class CriticalityAction:
    """What to do for each criticality level."""
    level: Criticality
    action: ActionMode = ActionMode.MASK
    audit: bool = True


@dataclass
class PolicyProfile:
    id: str
    name: str
    description: str = ""
    based_on_template: Optional[str] = None     # e.g. "hipaa_v1"
    template_version: Optional[str] = None      # e.g. "1.2"
    entity_rules: list[EntityRule] = field(default_factory=list)
    combination_rules: list[CombinationRule] = field(default_factory=list)
    criticality_actions: list[CriticalityAction] = field(default_factory=list)
    custom_patterns: list[CustomPattern] = field(default_factory=list)
    version: int = 1
    disabled: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Enums → values
        for er in d["entity_rules"]:
            er["criticality"] = er["criticality"].value if isinstance(
                er["criticality"], Criticality) else er["criticality"]
        for cr in d["combination_rules"]:
            cr["escalate_to"] = cr["escalate_to"].value if isinstance(
                cr["escalate_to"], Criticality) else cr["escalate_to"]
            cr["action"] = cr["action"].value if isinstance(
                cr["action"], ActionMode) else cr["action"]
        for ca in d["criticality_actions"]:
            ca["level"] = ca["level"].value if isinstance(
                ca["level"], Criticality) else ca["level"]
            ca["action"] = ca["action"].value if isinstance(
                ca["action"], ActionMode) else ca["action"]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PolicyProfile":
        d = dict(d)
        d["entity_rules"] = [
            EntityRule(
                entity=er["entity"],
                enabled=er.get("enabled", True),
                criticality=Criticality(er["criticality"]),
            ) for er in d.get("entity_rules", [])
        ]
        d["combination_rules"] = [
            CombinationRule(
                id=cr["id"],
                name=cr["name"],
                entities=list(cr["entities"]),
                escalate_to=Criticality(cr.get("escalate_to", "critical")),
                action=ActionMode(cr.get("action", "mask")),
            ) for cr in d.get("combination_rules", [])
        ]
        d["criticality_actions"] = [
            CriticalityAction(
                level=Criticality(ca["level"]),
                action=ActionMode(ca.get("action", "mask")),
                audit=ca.get("audit", True),
            ) for ca in d.get("criticality_actions", [])
        ]
        d["custom_patterns"] = [
            CustomPattern(**cp) for cp in d.get("custom_patterns", [])
        ]
        return cls(**d)


# ─── Pydantic API Schemas ─────────────────────────────────────────

class EntityRuleModel(BaseModel):
    entity: str
    enabled: bool = True
    criticality: Criticality = Criticality.MEDIUM


class CombinationRuleModel(BaseModel):
    id: Optional[str] = None
    name: str
    entities: list[str]
    escalate_to: Criticality = Criticality.CRITICAL
    action: ActionMode = ActionMode.MASK


class CriticalityActionModel(BaseModel):
    level: Criticality
    action: ActionMode = ActionMode.MASK
    audit: bool = True


class CustomPatternModel(BaseModel):
    """API model for custom PII detection patterns (per-policy)."""
    id: Optional[str] = None          # auto-generated if not provided
    name: str
    description: str = ""
    category: str                      # e.g. "PAN_CARD", "AADHAAR"
    sensitivity: str = "high"          # critical | high | medium | low
    regex: str = ""                    # standalone regex
    regex_cue: str = ""                # cue-word regex (higher confidence)
    confidence: float = 0.85
    confidence_cue: float = 0.92
    cue_words: list[str] = Field(default_factory=list)
    always_mask: bool = False
    enabled: bool = True


class PolicyCreateRequest(BaseModel):
    name: str
    description: str = ""
    from_template: Optional[str] = None      # template id; if omitted, starts blank
    entity_rules: Optional[list[EntityRuleModel]] = None
    combination_rules: Optional[list[CombinationRuleModel]] = None
    criticality_actions: Optional[list[CriticalityActionModel]] = None
    custom_patterns: Optional[list[CustomPatternModel]] = None


class PolicyUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    entity_rules: Optional[list[EntityRuleModel]] = None
    combination_rules: Optional[list[CombinationRuleModel]] = None
    criticality_actions: Optional[list[CriticalityActionModel]] = None
    custom_patterns: Optional[list[CustomPatternModel]] = None
    disabled: Optional[bool] = None


class PolicyResponse(BaseModel):
    id: str
    name: str
    description: str
    based_on_template: Optional[str] = None
    template_version: Optional[str] = None
    entity_rules: list[EntityRuleModel]
    combination_rules: list[CombinationRuleModel] = Field(default_factory=list)
    criticality_actions: list[CriticalityActionModel] = Field(default_factory=list)
    custom_patterns: list[CustomPatternModel] = Field(default_factory=list)
    version: int
    disabled: bool
    created_at: float
    updated_at: float


class TemplateResponse(BaseModel):
    id: str
    name: str
    description: str
    version: str
    regulation_refs: list[str] = Field(default_factory=list)
    entity_rules: list[EntityRuleModel]
    combination_rules: list[CombinationRuleModel] = Field(default_factory=list)
    criticality_actions: list[CriticalityActionModel] = Field(default_factory=list)


# ─── Persistent Store ─────────────────────────────────────────────

class PolicyStore:
    """Encrypted persistent store for policy profiles."""

    def __init__(self, storage_path: Optional[str] = None):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._path = Path(storage_path) if storage_path else POLICY_FILE
        self._fernet = self._init_fernet()
        self._profiles: dict[str, PolicyProfile] = {}
        self._load()

    def _init_fernet(self) -> Fernet:
        env_key = os.environ.get("GATEWAY_ENCRYPTION_KEY")
        if env_key:
            return Fernet(env_key.encode())
        key_file = DATA_DIR / ".fernet.key"
        if key_file.exists():
            return Fernet(key_file.read_bytes())
        key = Fernet.generate_key()
        key_file.write_bytes(key)
        return Fernet(key)

    def _load(self):
        if not self._path.exists():
            logger.info("No policies file found — starting fresh")
            return
        try:
            raw = self._path.read_bytes()
            if not raw:
                return
            data = self._fernet.decrypt(raw)
            records = json.loads(data)
            self._profiles = {k: PolicyProfile.from_dict(v) for k, v in records.items()}
            logger.info("Loaded %d policy profiles", len(self._profiles))
        except Exception as e:
            logger.error(
                "CRITICAL: Failed to decrypt policies: %s. "
                "Encryption key may have changed. Backing up to %s.bak",
                e, self._path,
            )
            try:
                import shutil
                shutil.copy2(self._path, str(self._path) + ".bak")
            except Exception:
                pass

    def _save(self):
        data = json.dumps({k: v.to_dict() for k, v in self._profiles.items()})
        self._path.write_bytes(self._fernet.encrypt(data.encode()))

    # ── CRUD ──

    def create(self, profile: PolicyProfile) -> PolicyProfile:
        if not profile.id:
            profile.id = "pol_" + uuid.uuid4().hex[:12]
        profile.created_at = time.time()
        profile.updated_at = profile.created_at
        self._profiles[profile.id] = profile
        self._save()
        return profile

    def get(self, profile_id: str) -> Optional[PolicyProfile]:
        return self._profiles.get(profile_id)

    def update(self, profile_id: str, **changes) -> Optional[PolicyProfile]:
        p = self._profiles.get(profile_id)
        if not p:
            return None
        for k, v in changes.items():
            if hasattr(p, k) and v is not None:
                setattr(p, k, v)
        p.version += 1
        p.updated_at = time.time()
        self._save()
        return p

    def delete(self, profile_id: str) -> bool:
        if profile_id in self._profiles:
            del self._profiles[profile_id]
            self._save()
            return True
        return False

    def list_all(self) -> list[PolicyProfile]:
        return list(self._profiles.values())

    def to_response(self, p: PolicyProfile) -> PolicyResponse:
        return PolicyResponse(**p.to_dict())
