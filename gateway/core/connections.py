"""
Connection Manager
==================
Secure storage for LLM and Vector DB connection configs.

Security:
  - API keys encrypted at rest using Fernet (AES-128-CBC + HMAC-SHA256)
  - Keys NEVER returned in full via API — always masked as sk-****1234
  - Keys only decrypted at the moment of use (in connector adapters)
  - Connection configs persisted to encrypted JSON file
"""

from __future__ import annotations

import json
import os
import uuid
import logging
from enum import Enum
from typing import Optional, Any
from datetime import datetime
from pydantic import BaseModel, Field
from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)

# ─── Enums ──────────────────────────────────────────────────────────

class ConnectionType(str, Enum):
    LLM = "llm"
    # DATABASE, VECTOR_DB, and EMBEDDING are kept in the enum ONLY for backward
    # compatibility when deserializing legacy connection files. No provider configs
    # are registered for them — the gateway's internal DB is configured via the
    # setup wizard (config.json), and RAG belongs in the User Frontend.
    DATABASE = "database"
    VECTOR_DB = "vector_db"
    EMBEDDING = "embedding"


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    AZURE_OPENAI = "azure_openai"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    CUSTOM = "custom"


# NOTE: VectorDBProvider, EmbeddingProvider, and DatabaseProvider enums are NOT
# in the Privacy Gateway. RAG (embed + vector search) belongs in the User Frontend.
# The gateway's internal database is configured via the setup wizard (config.json),
# not through the Connections system.


# ─── Provider Metadata (for UI dropdowns) ───────────────────────────

PROVIDER_CONFIGS = {
    # LLM Providers
    LLMProvider.OPENAI: {
        "name": "OpenAI",
        "type": ConnectionType.LLM,
        "fields": ["api_key", "model", "endpoint"],
        "defaults": {"endpoint": "https://api.openai.com/v1", "model": "gpt-4"},
        "models": ["gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-3.5-turbo"],
    },
    LLMProvider.ANTHROPIC: {
        "name": "Anthropic",
        "type": ConnectionType.LLM,
        "fields": ["api_key", "model", "endpoint"],
        "defaults": {"endpoint": "https://api.anthropic.com", "model": "claude-sonnet-4-20250514"},
        "models": ["claude-sonnet-4-20250514", "claude-opus-4-20250514", "claude-haiku-4-20250514"],
    },
    LLMProvider.GOOGLE: {
        "name": "Google Gemini",
        "type": ConnectionType.LLM,
        "fields": ["api_key", "model", "endpoint"],
        "defaults": {"endpoint": "https://generativelanguage.googleapis.com/v1beta", "model": "gemini-pro"},
        "models": ["gemini-pro", "gemini-1.5-pro", "gemini-1.5-flash"],
    },
    LLMProvider.AZURE_OPENAI: {
        "name": "Azure OpenAI",
        "type": ConnectionType.LLM,
        "fields": ["api_key", "model", "endpoint", "api_version"],
        "defaults": {"api_version": "2024-02-01"},
        "models": ["gpt-4", "gpt-4-turbo", "gpt-35-turbo"],
    },
    LLMProvider.OLLAMA: {
        "name": "Ollama (Local)",
        "type": ConnectionType.LLM,
        "fields": ["endpoint", "model"],
        "defaults": {"endpoint": "http://localhost:11434", "model": "llama3"},
        "models": ["llama3", "mistral", "codellama", "phi3"],
    },
    LLMProvider.HUGGINGFACE: {
        "name": "HuggingFace Inference",
        "type": ConnectionType.LLM,
        "fields": ["api_key", "model", "endpoint"],
        "defaults": {"endpoint": "https://api-inference.huggingface.co/models"},
        "models": [],
    },
    LLMProvider.CUSTOM: {
        "name": "Custom LLM",
        "type": ConnectionType.LLM,
        "fields": ["api_key", "model", "endpoint", "headers"],
        "defaults": {},
        "models": [],
    },
}


# ─── Connection Models ──────────────────────────────────────────────

class ModelConfig(BaseModel):
    """A single model exposed by a connection, with optional tags."""
    id: str                                      # e.g. "gpt-4o", "claude-opus-4.6"
    tags: list[str] = Field(default_factory=list)   # e.g. ["reasoning", "premium"]


class ConnectionConfig(BaseModel):
    """A single connection configuration."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str                                    # user-friendly label
    type: ConnectionType
    provider: str                                # LLMProvider value (e.g. "openai")
    api_key: Optional[str] = None                # encrypted at rest
    endpoint: Optional[str] = None
    # Legacy single-model field (kept for backward compat + DB connections).
    model: Optional[str] = None
    # NEW: list of models exposed by this connection.
    # For LLM connections, this is what the User Frontend dropdown pulls from.
    models: list[ModelConfig] = Field(default_factory=list)
    # Which model in `models` is the default / primary for this connection.
    default_model: Optional[str] = None
    extra: dict[str, Any] = Field(default_factory=dict)  # collection, namespace, headers, etc.
    is_active: bool = False                      # currently selected for use
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    last_tested: Optional[str] = None
    test_status: Optional[str] = None            # "success", "failed", "untested"

    def model_ids(self) -> list[str]:
        """All model IDs this connection exposes (models[] + legacy model)."""
        ids = [m.id for m in self.models if m and m.id]
        if self.model and self.model not in ids:
            ids.append(self.model)
        return ids


class ConnectionCreateRequest(BaseModel):
    """API request to create a connection."""
    name: str
    type: ConnectionType
    provider: str
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    model: Optional[str] = None
    models: Optional[list[ModelConfig]] = None
    default_model: Optional[str] = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ConnectionUpdateRequest(BaseModel):
    """API request to update a connection."""
    name: Optional[str] = None
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    model: Optional[str] = None
    models: Optional[list[ModelConfig]] = None
    default_model: Optional[str] = None
    extra: Optional[dict[str, Any]] = None
    is_active: Optional[bool] = None


class ConnectionResponse(BaseModel):
    """API response — key is ALWAYS masked."""
    id: str
    name: str
    type: ConnectionType
    provider: str
    api_key_masked: str                          # "sk-****1234" or "Not set"
    endpoint: Optional[str] = None
    model: Optional[str] = None
    models: list[ModelConfig] = Field(default_factory=list)
    default_model: Optional[str] = None
    extra: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = False
    created_at: str
    last_tested: Optional[str] = None
    test_status: Optional[str] = None


# ─── Key Masking ────────────────────────────────────────────────────

def mask_key(key: Optional[str]) -> str:
    """
    Mask an API key for safe display.
    "sk-abc123xyz789" → "sk-****z789"
    "myLongSecretKey123" → "****y123"
    """
    if not key:
        return "Not set"
    if len(key) <= 4:
        return "****"
    # Show prefix if it has one (e.g. "sk-"), plus last 4 chars
    prefix = ""
    for sep in ["-", "_"]:
        idx = key.find(sep)
        if 0 < idx <= 6:
            prefix = key[:idx + 1]
            break
    suffix = key[-4:]
    return f"{prefix}****{suffix}"


# ─── Connection Store (Encrypted Persistence) ──────────────────────

class ConnectionStore:
    """
    Manages connection configurations with encrypted API key storage.
    Persists to a JSON file with Fernet-encrypted sensitive fields.
    """

    def __init__(self, storage_path: str = "/app/data/connections.enc"):
        self._storage_path = storage_path
        self._connections: dict[str, ConnectionConfig] = {}
        self._fernet = self._init_encryption()
        self._load()

    def _init_encryption(self) -> Fernet:
        """Initialize Fernet encryption. Uses env var or generates a key."""
        env_key = os.environ.get("GATEWAY_ENCRYPTION_KEY")
        if env_key:
            return Fernet(env_key.encode())
        # Auto-generate and persist a key
        key_path = os.path.join(os.path.dirname(self._storage_path), ".encryption.key")
        os.makedirs(os.path.dirname(self._storage_path), exist_ok=True)
        if os.path.exists(key_path):
            with open(key_path, "rb") as f:
                return Fernet(f.read())
        key = Fernet.generate_key()
        with open(key_path, "wb") as f:
            f.write(key)
        return Fernet(key)

    # ── CRUD ────────────────────────────────────────────────────────

    def create(self, req: ConnectionCreateRequest) -> ConnectionConfig:
        """Create a new connection. Encrypts API key before storing."""
        # Normalize models list
        models_list = list(req.models or [])
        # If only the legacy single 'model' is provided, promote it into models[]
        if not models_list and req.model:
            models_list = [ModelConfig(id=req.model, tags=[])]
        default_model = req.default_model or (req.model if req.model else (models_list[0].id if models_list else None))
        config = ConnectionConfig(
            name=req.name,
            type=req.type,
            provider=req.provider,
            api_key=self._encrypt(req.api_key) if req.api_key else None,
            endpoint=req.endpoint,
            model=req.model or default_model,
            models=models_list,
            default_model=default_model,
            extra=req.extra,
            test_status="untested",
        )
        self._connections[config.id] = config
        self._save()
        return config

    def get(self, conn_id: str) -> ConnectionConfig:
        if conn_id not in self._connections:
            raise KeyError(f"Connection '{conn_id}' not found")
        return self._connections[conn_id]

    def list_all(self, conn_type: Optional[ConnectionType] = None) -> list[ConnectionConfig]:
        conns = list(self._connections.values())
        if conn_type:
            conns = [c for c in conns if c.type == conn_type]
        return sorted(conns, key=lambda c: c.created_at, reverse=True)

    def update(self, conn_id: str, req: ConnectionUpdateRequest) -> ConnectionConfig:
        config = self.get(conn_id)
        if req.name is not None:
            config.name = req.name
        if req.api_key is not None:
            config.api_key = self._encrypt(req.api_key) if req.api_key else None
        if req.endpoint is not None:
            config.endpoint = req.endpoint
        if req.model is not None:
            config.model = req.model
        if req.models is not None:
            config.models = list(req.models)
        if req.default_model is not None:
            config.default_model = req.default_model
        if req.extra is not None:
            config.extra = req.extra
        if req.is_active is not None:
            # Deactivate others of same type if activating this one
            if req.is_active:
                for c in self._connections.values():
                    if c.type == config.type and c.id != conn_id:
                        c.is_active = False
            config.is_active = req.is_active
        self._save()
        return config

    def delete(self, conn_id: str) -> None:
        if conn_id not in self._connections:
            raise KeyError(f"Connection '{conn_id}' not found")
        del self._connections[conn_id]
        self._save()

    def set_active(self, conn_id: str) -> ConnectionConfig:
        """Set a connection as the active one for its type."""
        config = self.get(conn_id)
        for c in self._connections.values():
            if c.type == config.type:
                c.is_active = (c.id == conn_id)
        self._save()
        return config

    def get_active(self, conn_type: ConnectionType) -> Optional[ConnectionConfig]:
        """Get the currently active connection for a type."""
        for c in self._connections.values():
            if c.type == conn_type and c.is_active:
                return c
        return None

    def set_test_result(self, conn_id: str, success: bool, detail: str = "") -> None:
        config = self.get(conn_id)
        config.last_tested = datetime.utcnow().isoformat()
        config.test_status = "success" if success else f"failed: {detail}"
        self._save()

    # ── Key Access (only for connectors) ────────────────────────────

    def get_decrypted_key(self, conn_id: str) -> Optional[str]:
        """
        Decrypt and return the API key. ONLY called by connector adapters
        at the moment of use — never exposed via API.
        """
        config = self.get(conn_id)
        if not config.api_key:
            return None
        return self._decrypt(config.api_key)

    def get_original_key(self, config: ConnectionConfig) -> Optional[str]:
        """Decrypt key from a config object."""
        if not config.api_key:
            return None
        return self._decrypt(config.api_key)

    # ── Response Builder (always masks keys) ────────────────────────

    def to_response(self, config: ConnectionConfig) -> ConnectionResponse:
        """Convert to API response with masked key."""
        # Decrypt just to mask (show last 4 chars)
        raw_key = None
        if config.api_key:
            try:
                raw_key = self._decrypt(config.api_key)
            except Exception:
                raw_key = None

        # Lazy migration: if only legacy 'model' is set, synthesize models[]
        models_list = list(config.models or [])
        if not models_list and config.model:
            models_list = [ModelConfig(id=config.model, tags=[])]

        return ConnectionResponse(
            id=config.id,
            name=config.name,
            type=config.type,
            provider=config.provider,
            api_key_masked=mask_key(raw_key),
            endpoint=config.endpoint,
            model=config.model,
            models=models_list,
            default_model=config.default_model or config.model,
            extra=config.extra,
            is_active=config.is_active,
            created_at=config.created_at,
            last_tested=config.last_tested,
            test_status=config.test_status,
        )

    # ── Encryption ──────────────────────────────────────────────────

    def _encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode()).decode()

    def _decrypt(self, ciphertext: str) -> str:
        return self._fernet.decrypt(ciphertext.encode()).decode()

    # ── Persistence ─────────────────────────────────────────────────

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._storage_path), exist_ok=True)
        data = {
            cid: config.model_dump()
            for cid, config in self._connections.items()
        }
        # Encrypt the entire file content
        encrypted = self._fernet.encrypt(json.dumps(data).encode())
        with open(self._storage_path, "wb") as f:
            f.write(encrypted)

    def _load(self) -> None:
        if not os.path.exists(self._storage_path):
            logger.info("No connections file found at %s — starting fresh", self._storage_path)
            return
        try:
            with open(self._storage_path, "rb") as f:
                raw = f.read()
            if not raw:
                logger.info("Connections file is empty — starting fresh")
                return
            decrypted = self._fernet.decrypt(raw)
            data = json.loads(decrypted)
            for cid, config_dict in data.items():
                self._connections[cid] = ConnectionConfig(**config_dict)
            logger.info("Loaded %d connections from storage", len(self._connections))
        except Exception as exc:
            logger.error(
                "CRITICAL: Failed to decrypt connections file: %s. "
                "This usually means the encryption key changed between restarts. "
                "Creating backup at %s.bak — connections will start empty.",
                exc, self._storage_path,
            )
            try:
                import shutil
                shutil.copy2(self._storage_path, self._storage_path + ".bak")
                logger.info("Backup saved to %s.bak", self._storage_path)
            except Exception:
                pass
