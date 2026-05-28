"""
Built-in policy templates shipped with Privacy Gateway.

Templates are read-only recipes. Users clone them into editable Profiles
via the Policies tab. API keys only ever reference Profiles, never Templates.

To add a new template: append a dict to BUILTIN_TEMPLATES.
"""

from .policies import Criticality, ActionMode


def _er(entity: str, crit: Criticality = Criticality.MEDIUM, enabled: bool = True) -> dict:
    return {"entity": entity, "enabled": enabled, "criticality": crit.value}


def _cr(rule_id: str, name: str, entities: list, escalate: Criticality = Criticality.CRITICAL,
        action: ActionMode = ActionMode.MASK) -> dict:
    return {
        "id": rule_id, "name": name, "entities": entities,
        "escalate_to": escalate.value, "action": action.value,
    }


def _ca(level: Criticality, action: ActionMode = ActionMode.MASK, audit: bool = True) -> dict:
    return {"level": level.value, "action": action.value, "audit": audit}


# ─── Default criticality-action table (standard: mask + audit) ─────

STANDARD_ACTIONS = [
    _ca(Criticality.LOW, ActionMode.MASK, audit=False),
    _ca(Criticality.MEDIUM, ActionMode.MASK, audit=True),
    _ca(Criticality.HIGH, ActionMode.MASK, audit=True),
    _ca(Criticality.CRITICAL, ActionMode.MASK, audit=True),
]

STRICT_ACTIONS = [
    _ca(Criticality.LOW, ActionMode.MASK, audit=True),
    _ca(Criticality.MEDIUM, ActionMode.MASK, audit=True),
    _ca(Criticality.HIGH, ActionMode.MASK, audit=True),
    _ca(Criticality.CRITICAL, ActionMode.BLOCK, audit=True),  # block on Critical
]

SANDBOX_ACTIONS = [
    _ca(Criticality.LOW, ActionMode.PASSTHROUGH, audit=True),
    _ca(Criticality.MEDIUM, ActionMode.PASSTHROUGH, audit=True),
    _ca(Criticality.HIGH, ActionMode.PASSTHROUGH, audit=True),
    _ca(Criticality.CRITICAL, ActionMode.PASSTHROUGH, audit=True),
]


# ─── Built-in Templates ───────────────────────────────────────────

BUILTIN_TEMPLATES = [
    # 1. BASIC — general B2B
    {
        "id": "basic_v1",
        "name": "Basic",
        "description": "General-purpose PII masking for common identifiers. Good default for B2B SaaS.",
        "version": "1.0",
        "regulation_refs": [],
        "entity_rules": [
            _er("PERSON", Criticality.MEDIUM),
            _er("EMAIL", Criticality.MEDIUM),
            _er("PHONE", Criticality.MEDIUM),
            _er("ADDRESS", Criticality.LOW),
            _er("CREDIT_CARD", Criticality.HIGH),
            _er("IP_ADDRESS", Criticality.LOW),
            _er("SSN", Criticality.HIGH),
            _er("DATE_OF_BIRTH", Criticality.LOW, enabled=False),
            _er("PASSPORT", Criticality.HIGH, enabled=False),
            _er("DRIVER_LICENSE", Criticality.HIGH, enabled=False),
            _er("BANK_ACCOUNT", Criticality.HIGH, enabled=False),
            _er("API_KEY", Criticality.HIGH),
            _er("SIN", Criticality.HIGH, enabled=False),
            _er("NATIONAL_ID", Criticality.HIGH, enabled=False),
        ],
        "combination_rules": [
            _cr("basic_name_email_phone", "Full contact identity",
                ["PERSON", "EMAIL", "PHONE"], Criticality.HIGH),
            _cr("basic_name_cc", "Name + Credit Card",
                ["PERSON", "CREDIT_CARD"], Criticality.CRITICAL),
        ],
        "criticality_actions": STANDARD_ACTIONS,
    },

    # 2. GDPR STANDARD
    {
        "id": "gdpr_standard_v1",
        "name": "GDPR Standard",
        "description": "EU personal data protection per GDPR Art. 4. Standard masking with full audit.",
        "version": "1.0",
        "regulation_refs": ["GDPR Art. 4(1)", "GDPR Art. 9"],
        "entity_rules": [
            _er("PERSON", Criticality.HIGH),
            _er("EMAIL", Criticality.HIGH),
            _er("PHONE", Criticality.HIGH),
            _er("ADDRESS", Criticality.HIGH),
            _er("DATE_OF_BIRTH", Criticality.HIGH),
            _er("IP_ADDRESS", Criticality.HIGH),
            _er("NATIONAL_ID", Criticality.CRITICAL),
            _er("PASSPORT", Criticality.CRITICAL),
            _er("DRIVER_LICENSE", Criticality.HIGH),
            _er("BANK_ACCOUNT", Criticality.CRITICAL),
            _er("CREDIT_CARD", Criticality.CRITICAL),
            _er("SSN", Criticality.CRITICAL),
            _er("API_KEY", Criticality.HIGH),
            _er("SIN", Criticality.CRITICAL),
        ],
        "combination_rules": [
            _cr("gdpr_name_dob", "Name + Date of Birth",
                ["PERSON", "DATE_OF_BIRTH"], Criticality.CRITICAL),
            _cr("gdpr_name_addr", "Name + Address",
                ["PERSON", "ADDRESS"], Criticality.CRITICAL),
            _cr("gdpr_contact", "Full contact identity",
                ["PERSON", "EMAIL", "PHONE"], Criticality.CRITICAL),
        ],
        "criticality_actions": STANDARD_ACTIONS,
    },

    # 3. GDPR STRICT
    {
        "id": "gdpr_strict_v1",
        "name": "GDPR Strict",
        "description": "Strict GDPR enforcement — blocks requests containing Critical PII combinations.",
        "version": "1.0",
        "regulation_refs": ["GDPR Art. 4(1)", "GDPR Art. 9", "GDPR Art. 32"],
        "entity_rules": [
            _er("PERSON", Criticality.HIGH),
            _er("EMAIL", Criticality.HIGH),
            _er("PHONE", Criticality.HIGH),
            _er("ADDRESS", Criticality.HIGH),
            _er("DATE_OF_BIRTH", Criticality.CRITICAL),
            _er("IP_ADDRESS", Criticality.HIGH),
            _er("NATIONAL_ID", Criticality.CRITICAL),
            _er("PASSPORT", Criticality.CRITICAL),
            _er("DRIVER_LICENSE", Criticality.CRITICAL),
            _er("BANK_ACCOUNT", Criticality.CRITICAL),
            _er("CREDIT_CARD", Criticality.CRITICAL),
            _er("SSN", Criticality.CRITICAL),
            _er("API_KEY", Criticality.CRITICAL),
            _er("SIN", Criticality.CRITICAL),
        ],
        "combination_rules": [
            _cr("gdprs_name_dob", "Name + Date of Birth",
                ["PERSON", "DATE_OF_BIRTH"], Criticality.CRITICAL),
            _cr("gdprs_name_addr", "Name + Address",
                ["PERSON", "ADDRESS"], Criticality.CRITICAL),
            _cr("gdprs_name_id", "Name + National ID",
                ["PERSON", "NATIONAL_ID"], Criticality.CRITICAL),
        ],
        "criticality_actions": STRICT_ACTIONS,
    },

    # 4. HIPAA
    {
        "id": "hipaa_v1",
        "name": "HIPAA",
        "description": "US healthcare PHI protection per HIPAA Privacy Rule (Safe Harbor identifiers).",
        "version": "1.0",
        "regulation_refs": ["45 CFR 164.514(b)(2)"],
        "entity_rules": [
            _er("PERSON", Criticality.HIGH),
            _er("DATE_OF_BIRTH", Criticality.HIGH),
            _er("ADDRESS", Criticality.HIGH),
            _er("PHONE", Criticality.HIGH),
            _er("EMAIL", Criticality.HIGH),
            _er("SSN", Criticality.CRITICAL),
            _er("IP_ADDRESS", Criticality.MEDIUM),
            _er("BANK_ACCOUNT", Criticality.HIGH),
            _er("PASSPORT", Criticality.HIGH),
            _er("DRIVER_LICENSE", Criticality.HIGH),
            _er("CREDIT_CARD", Criticality.HIGH),
            _er("API_KEY", Criticality.HIGH),
        ],
        "combination_rules": [
            _cr("hipaa_name_dob", "Patient identity: Name + DOB",
                ["PERSON", "DATE_OF_BIRTH"], Criticality.CRITICAL),
            _cr("hipaa_name_addr", "Name + Address",
                ["PERSON", "ADDRESS"], Criticality.CRITICAL),
            _cr("hipaa_name_ssn", "Name + SSN",
                ["PERSON", "SSN"], Criticality.CRITICAL, ActionMode.MASK),
        ],
        "criticality_actions": STANDARD_ACTIONS,
    },

    # 5. PCI-DSS
    {
        "id": "pci_dss_v1",
        "name": "PCI-DSS",
        "description": "Payment card data protection per PCI-DSS. Blocks unmasked card data.",
        "version": "1.0",
        "regulation_refs": ["PCI-DSS v4.0 Req. 3"],
        "entity_rules": [
            _er("PERSON", Criticality.HIGH),
            _er("CREDIT_CARD", Criticality.CRITICAL),
            _er("BANK_ACCOUNT", Criticality.CRITICAL),
            _er("EMAIL", Criticality.MEDIUM),
            _er("PHONE", Criticality.MEDIUM),
            _er("ADDRESS", Criticality.MEDIUM),
            _er("SSN", Criticality.CRITICAL),
            _er("API_KEY", Criticality.HIGH),
        ],
        "combination_rules": [
            _cr("pci_name_pan", "Cardholder + PAN",
                ["PERSON", "CREDIT_CARD"], Criticality.CRITICAL, ActionMode.BLOCK),
            _cr("pci_name_account", "Name + Bank Account",
                ["PERSON", "BANK_ACCOUNT"], Criticality.CRITICAL, ActionMode.BLOCK),
        ],
        "criticality_actions": STRICT_ACTIONS,
    },

    # 6. PASSTHROUGH
    {
        "id": "passthrough_v1",
        "name": "Passthrough",
        "description": "No masking. Use for internal-only keys or pre-production debugging. Still audits.",
        "version": "1.0",
        "regulation_refs": [],
        "entity_rules": [
            _er(e, Criticality.OFF, enabled=False) for e in [
                "PERSON", "EMAIL", "PHONE", "SSN", "CREDIT_CARD", "ADDRESS",
                "IP_ADDRESS", "DATE_OF_BIRTH", "PASSPORT", "DRIVER_LICENSE",
                "BANK_ACCOUNT", "API_KEY", "SIN", "NATIONAL_ID",
            ]
        ],
        "combination_rules": [],
        "criticality_actions": [
            _ca(Criticality.LOW, ActionMode.PASSTHROUGH, audit=True),
            _ca(Criticality.MEDIUM, ActionMode.PASSTHROUGH, audit=True),
            _ca(Criticality.HIGH, ActionMode.PASSTHROUGH, audit=True),
            _ca(Criticality.CRITICAL, ActionMode.PASSTHROUGH, audit=True),
        ],
    },

    # 7. DEVELOPER SANDBOX
    {
        "id": "dev_sandbox_v1",
        "name": "Developer Sandbox",
        "description": "Detects PII but does not mask. Useful for seeing what the gateway *would* catch.",
        "version": "1.0",
        "regulation_refs": [],
        "entity_rules": [
            _er("PERSON", Criticality.MEDIUM),
            _er("EMAIL", Criticality.MEDIUM),
            _er("PHONE", Criticality.MEDIUM),
            _er("SSN", Criticality.HIGH),
            _er("CREDIT_CARD", Criticality.HIGH),
            _er("ADDRESS", Criticality.LOW),
            _er("IP_ADDRESS", Criticality.LOW),
            _er("DATE_OF_BIRTH", Criticality.LOW),
            _er("PASSPORT", Criticality.HIGH),
            _er("DRIVER_LICENSE", Criticality.HIGH),
            _er("BANK_ACCOUNT", Criticality.HIGH),
            _er("API_KEY", Criticality.HIGH),
            _er("SIN", Criticality.HIGH),
            _er("NATIONAL_ID", Criticality.HIGH),
        ],
        "combination_rules": [],
        "criticality_actions": SANDBOX_ACTIONS,
    },
]


def list_templates() -> list[dict]:
    """Return all built-in templates."""
    return list(BUILTIN_TEMPLATES)


def get_template(template_id: str) -> dict | None:
    for t in BUILTIN_TEMPLATES:
        if t["id"] == template_id:
            return t
    return None
