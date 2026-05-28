"""
Core data models for the Privacy Gateway.
These models define the structure of PII entities, classification levels,
masking sessions, and the API request/response contracts.
"""

from enum import Enum
from typing import Optional, Union
from pydantic import BaseModel, Field
from datetime import datetime


# ─── Data Classification ────────────────────────────────────────────

class SensitivityLevel(str, Enum):
    """Sensitivity levels per data classification standards."""
    CRITICAL = "critical"      # SSN, passwords, financial accounts
    HIGH = "high"              # Full names + emails, phone numbers
    MEDIUM = "medium"          # First names, partial addresses
    LOW = "low"                # General location, public info


class PIICategory(str, Enum):
    """Categories of personally identifiable information."""
    PERSON = "PERSON"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    ADDRESS = "ADDRESS"
    IP_ADDRESS = "IP_ADDRESS"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    PASSPORT = "PASSPORT"
    DRIVER_LICENSE = "DRIVER_LICENSE"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    API_KEY = "API_KEY"
    SIN = "SIN"                # Canadian Social Insurance Number
    NATIONAL_ID = "NATIONAL_ID"  # Generic national ID numbers
    INSURANCE_ID = "INSURANCE_ID"  # Health/life insurance policy/member IDs
    PAN_CARD = "PAN_CARD"        # Indian Permanent Account Number


def cat_str(category) -> str:
    """Safely extract string value from a PIICategory enum or a raw string.

    Dynamic pattern categories (AADHAAR, NHS_NUMBER, etc.) may be plain
    strings rather than PIICategory enum members.  Every place that used
    to call ``category.value`` should call ``cat_str(category)`` instead
    to avoid ``AttributeError: 'str' object has no attribute 'value'``.
    """
    return category.value if hasattr(category, "value") else str(category)


# Mapping: category → sensitivity
CATEGORY_SENSITIVITY: dict[PIICategory, SensitivityLevel] = {
    PIICategory.SSN: SensitivityLevel.CRITICAL,
    PIICategory.CREDIT_CARD: SensitivityLevel.CRITICAL,
    PIICategory.BANK_ACCOUNT: SensitivityLevel.CRITICAL,
    PIICategory.API_KEY: SensitivityLevel.CRITICAL,
    PIICategory.PASSPORT: SensitivityLevel.CRITICAL,
    PIICategory.DRIVER_LICENSE: SensitivityLevel.HIGH,
    PIICategory.PERSON: SensitivityLevel.HIGH,
    PIICategory.EMAIL: SensitivityLevel.HIGH,
    PIICategory.PHONE: SensitivityLevel.HIGH,
    PIICategory.DATE_OF_BIRTH: SensitivityLevel.HIGH,
    PIICategory.ADDRESS: SensitivityLevel.MEDIUM,
    PIICategory.IP_ADDRESS: SensitivityLevel.MEDIUM,
    PIICategory.SIN: SensitivityLevel.CRITICAL,
    PIICategory.NATIONAL_ID: SensitivityLevel.CRITICAL,
    PIICategory.INSURANCE_ID: SensitivityLevel.HIGH,
    PIICategory.PAN_CARD: SensitivityLevel.CRITICAL,
}


# ─── PII Entity ─────────────────────────────────────────────────────

class PIIEntity(BaseModel):
    """A single detected PII entity within text."""
    category: Union[PIICategory, str]   # str for dynamic categories (AADHAAR, NHS_NUMBER, etc.)
    original_value: str
    token: str                  # e.g. [PERSON_1], [EMAIL_1]
    start: int                  # char offset in original text
    end: int
    sensitivity: SensitivityLevel
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    # Context classifier decision (populated when classifier ran)
    classifier_is_pii: Optional[bool] = None
    classifier_method: Optional[str] = None   # "rules" | "llm" | "fallback"
    classifier_reason: Optional[str] = None


# ─── API Models ─────────────────────────────────────────────────────

class MaskRequest(BaseModel):
    """Inbound request: raw text that may contain PII."""
    text: str
    session_id: Optional[str] = None   # reuse an existing session
    context: Optional[str] = None      # e.g. "customer-support"

class MaskResponse(BaseModel):
    """Outbound response: masked text + metadata."""
    masked_text: str
    session_id: str
    entities_found: int
    entities: list[PIIEntity]
    classification_summary: dict[str, int]   # category → count
    # Entities detected but NOT masked (classifier decided they weren't PII)
    entities_passthrough: list[PIIEntity] = Field(default_factory=list)

class UnmaskRequest(BaseModel):
    """Request to restore PII in an LLM response."""
    text: str
    session_id: str

class UnmaskResponse(BaseModel):
    """Response with PII restored from vault."""
    unmasked_text: str
    tokens_restored: int

class GatewayRequest(BaseModel):
    """Full end-to-end: send text through gateway → LLM → back."""
    text: str
    session_id: Optional[str] = None
    # Empty string = use active LLM from Settings. "mock" = use mock LLM.
    llm_provider: str = ""

class GatewayResponse(BaseModel):
    """Full round-trip result."""
    original_text: str
    masked_text: str
    llm_response_masked: str
    final_response: str
    session_id: str
    pii_entities: list[PIIEntity]
    flow_steps: list[str]       # human-readable audit trail


# ─── RAG-Aware Models ──────────────────────────────────────────────

class RAGDocument(BaseModel):
    """A single document chunk retrieved from vector/semantic search."""
    content: str
    source: Optional[str] = None          # e.g. "hr_policies.pdf", "employee_db"
    relevance_score: Optional[float] = None

class RAGMaskRequest(BaseModel):
    """
    RAG-aware mask request.
    Accepts the user query + grounding documents retrieved by semantic search.
    Both get masked in the SAME session so tokens stay consistent.
    """
    query: str                                    # user's original question
    grounding_docs: list[RAGDocument] = []        # retrieved RAG chunks
    session_id: Optional[str] = None
    llm_provider: str = ""

class RAGMaskedPayload(BaseModel):
    """What gets sent to the external LLM — fully masked, no real PII."""
    masked_query: str
    masked_context: str                   # all grounding docs combined, masked
    masked_docs: list[RAGDocument]        # individual masked docs with sources

class RAGGatewayResponse(BaseModel):
    """Full RAG pipeline result with audit trail."""
    # Originals (never leave perimeter)
    original_query: str
    original_docs: list[RAGDocument]
    # Masked versions (what the LLM sees)
    masked_payload: RAGMaskedPayload
    # LLM interaction
    llm_response_masked: str
    final_response: str
    # Metadata
    session_id: str
    query_entities: list[PIIEntity]       # PII found in query
    doc_entities: list[PIIEntity]         # PII found in grounding docs
    flow_steps: list[str]                 # human-readable audit trail


class HealthResponse(BaseModel):
    status: str
    version: str
    instance_id: str = ""
    vault_sessions: int
    timestamp: str
    detection_engine: str = "regex"  # "presidio" or "regex"
    database: str = "none"           # "postgresql", "mysql", "sqlite", "none"
    storage_mode: str = "in-memory"  # "database" or "in-memory"
