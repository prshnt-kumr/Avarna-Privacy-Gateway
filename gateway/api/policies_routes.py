"""
Policies & Templates REST API.

Endpoints
---------
GET    /api/v1/policies                  List all policy profiles
POST   /api/v1/policies                  Create a new policy (optionally from template)
GET    /api/v1/policies/{id}             Get one policy
PATCH  /api/v1/policies/{id}             Update policy (rules, actions, enable/disable)
DELETE /api/v1/policies/{id}             Delete policy (fails if API keys reference it)
POST   /api/v1/policies/{id}/duplicate   Duplicate an existing policy

GET    /api/v1/templates                 List built-in templates (read-only)
GET    /api/v1/templates/{id}            Get one template
GET    /api/v1/entities                  List supported PII entity types
"""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException

from ..core.policies import (
    PolicyStore, PolicyProfile, EntityRule, CombinationRule, CriticalityAction,
    CustomPattern,
    Criticality, ActionMode,
    PolicyCreateRequest, PolicyUpdateRequest, PolicyResponse,
    TemplateResponse, EntityRuleModel, CombinationRuleModel, CriticalityActionModel,
    CustomPatternModel,
    get_supported_entities,
)
from ..core.policy_templates import list_templates, get_template

router = APIRouter()

# Lazy stores — wired by main.py
policy_store: PolicyStore = None           # type: ignore
api_key_store = None                        # APIKeyStore; only used for in-use check on delete


def init_policies(p_store: PolicyStore, key_store):
    global policy_store, api_key_store
    policy_store = p_store
    api_key_store = key_store


# ── Helpers ──

def _template_to_profile_data(template: dict) -> dict:
    return {
        "based_on_template": template["id"],
        "template_version": template.get("version", "1.0"),
        "entity_rules": [EntityRule(
            entity=er["entity"],
            enabled=er.get("enabled", True),
            criticality=Criticality(er["criticality"]),
        ) for er in template.get("entity_rules", [])],
        "combination_rules": [CombinationRule(
            id=cr.get("id") or "cr_" + uuid.uuid4().hex[:8],
            name=cr["name"],
            entities=list(cr["entities"]),
            escalate_to=Criticality(cr.get("escalate_to", "critical")),
            action=ActionMode(cr.get("action", "mask")),
        ) for cr in template.get("combination_rules", [])],
        "criticality_actions": [CriticalityAction(
            level=Criticality(ca["level"]),
            action=ActionMode(ca.get("action", "mask")),
            audit=ca.get("audit", True),
        ) for ca in template.get("criticality_actions", [])],
    }


# ─── Policies CRUD ─────────────────────────────────────────────

@router.get("/policies", response_model=list[PolicyResponse])
async def list_policies():
    return [policy_store.to_response(p) for p in policy_store.list_all()]


@router.post("/policies", response_model=PolicyResponse)
async def create_policy(req: PolicyCreateRequest):
    data = {
        "id": "pol_" + uuid.uuid4().hex[:12],
        "name": req.name,
        "description": req.description,
    }

    # Start from template if requested
    if req.from_template:
        t = get_template(req.from_template)
        if t is None:
            raise HTTPException(404, f"Template '{req.from_template}' not found")
        data.update(_template_to_profile_data(t))

    # Apply explicit overrides
    if req.entity_rules is not None:
        data["entity_rules"] = [EntityRule(
            entity=er.entity, enabled=er.enabled, criticality=er.criticality,
        ) for er in req.entity_rules]
    if req.combination_rules is not None:
        data["combination_rules"] = [CombinationRule(
            id=cr.id or "cr_" + uuid.uuid4().hex[:8],
            name=cr.name, entities=list(cr.entities),
            escalate_to=cr.escalate_to, action=cr.action,
        ) for cr in req.combination_rules]
    if req.criticality_actions is not None:
        data["criticality_actions"] = [CriticalityAction(
            level=ca.level, action=ca.action, audit=ca.audit,
        ) for ca in req.criticality_actions]
    if req.custom_patterns is not None:
        data["custom_patterns"] = [CustomPattern(
            id=cp.id or "cp_" + uuid.uuid4().hex[:8],
            name=cp.name, description=cp.description,
            category=cp.category, sensitivity=cp.sensitivity,
            regex=cp.regex, regex_cue=cp.regex_cue,
            confidence=cp.confidence, confidence_cue=cp.confidence_cue,
            cue_words=list(cp.cue_words), always_mask=cp.always_mask,
            enabled=cp.enabled,
        ) for cp in req.custom_patterns]

    data.setdefault("entity_rules", [])
    data.setdefault("combination_rules", [])
    data.setdefault("criticality_actions", [])
    data.setdefault("custom_patterns", [])

    profile = PolicyProfile(**data)
    profile = policy_store.create(profile)
    return policy_store.to_response(profile)


@router.get("/policies/{policy_id}", response_model=PolicyResponse)
async def get_policy(policy_id: str):
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")
    return policy_store.to_response(p)


@router.patch("/policies/{policy_id}", response_model=PolicyResponse)
async def update_policy(policy_id: str, req: PolicyUpdateRequest):
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")

    changes: dict = {}
    if req.name is not None:
        changes["name"] = req.name
    if req.description is not None:
        changes["description"] = req.description
    if req.disabled is not None:
        changes["disabled"] = req.disabled
    if req.entity_rules is not None:
        changes["entity_rules"] = [EntityRule(
            entity=er.entity, enabled=er.enabled, criticality=er.criticality,
        ) for er in req.entity_rules]
    if req.combination_rules is not None:
        changes["combination_rules"] = [CombinationRule(
            id=cr.id or "cr_" + uuid.uuid4().hex[:8],
            name=cr.name, entities=list(cr.entities),
            escalate_to=cr.escalate_to, action=cr.action,
        ) for cr in req.combination_rules]
    if req.criticality_actions is not None:
        changes["criticality_actions"] = [CriticalityAction(
            level=ca.level, action=ca.action, audit=ca.audit,
        ) for ca in req.criticality_actions]
    if req.custom_patterns is not None:
        changes["custom_patterns"] = [CustomPattern(
            id=cp.id or "cp_" + uuid.uuid4().hex[:8],
            name=cp.name, description=cp.description,
            category=cp.category, sensitivity=cp.sensitivity,
            regex=cp.regex, regex_cue=cp.regex_cue,
            confidence=cp.confidence, confidence_cue=cp.confidence_cue,
            cue_words=list(cp.cue_words), always_mask=cp.always_mask,
            enabled=cp.enabled,
        ) for cp in req.custom_patterns]

    p = policy_store.update(policy_id, **changes)
    return policy_store.to_response(p)


@router.delete("/policies/{policy_id}")
async def delete_policy(policy_id: str):
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")
    # Block deletion if any active API key references this policy
    if api_key_store is not None:
        in_use = api_key_store.policy_in_use(policy_id)
        if in_use:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "policy_in_use",
                    "message": (
                        f"Policy '{p.name}' is assigned to "
                        f"{len(in_use)} active API key(s). Reassign them first."
                    ),
                    "keys": [{"key_id": k.key_id, "name": k.name} for k in in_use],
                },
            )
    policy_store.delete(policy_id)
    return {"deleted": policy_id}


@router.post("/policies/{policy_id}/duplicate", response_model=PolicyResponse)
async def duplicate_policy(policy_id: str, new_name: Optional[str] = None):
    src = policy_store.get(policy_id)
    if not src:
        raise HTTPException(404, "Policy not found")
    copy = PolicyProfile(
        id="pol_" + uuid.uuid4().hex[:12],
        name=new_name or (src.name + " (copy)"),
        description=src.description,
        based_on_template=src.based_on_template,
        template_version=src.template_version,
        entity_rules=[EntityRule(er.entity, er.enabled, er.criticality) for er in src.entity_rules],
        combination_rules=[CombinationRule(
            id="cr_" + uuid.uuid4().hex[:8],
            name=cr.name, entities=list(cr.entities),
            escalate_to=cr.escalate_to, action=cr.action,
        ) for cr in src.combination_rules],
        criticality_actions=[CriticalityAction(ca.level, ca.action, ca.audit)
                             for ca in src.criticality_actions],
        custom_patterns=[CustomPattern(
            id="cp_" + uuid.uuid4().hex[:8],
            name=cp.name, description=cp.description,
            category=cp.category, sensitivity=cp.sensitivity,
            regex=cp.regex, regex_cue=cp.regex_cue,
            confidence=cp.confidence, confidence_cue=cp.confidence_cue,
            cue_words=list(cp.cue_words), always_mask=cp.always_mask,
            enabled=cp.enabled,
        ) for cp in src.custom_patterns],
    )
    copy = policy_store.create(copy)
    return policy_store.to_response(copy)


# ─── Templates (read-only) ─────────────────────────────────────

@router.get("/templates", response_model=list[TemplateResponse])
async def list_built_in_templates():
    out = []
    for t in list_templates():
        out.append(TemplateResponse(
            id=t["id"],
            name=t["name"],
            description=t["description"],
            version=t["version"],
            regulation_refs=t.get("regulation_refs", []),
            entity_rules=[EntityRuleModel(**er) for er in t.get("entity_rules", [])],
            combination_rules=[CombinationRuleModel(
                id=cr.get("id"),
                name=cr["name"],
                entities=list(cr["entities"]),
                escalate_to=cr.get("escalate_to", "critical"),
                action=cr.get("action", "mask"),
            ) for cr in t.get("combination_rules", [])],
            criticality_actions=[CriticalityActionModel(**ca)
                                 for ca in t.get("criticality_actions", [])],
        ))
    return out


@router.get("/templates/{template_id}", response_model=TemplateResponse)
async def get_built_in_template(template_id: str):
    t = get_template(template_id)
    if not t:
        raise HTTPException(404, "Template not found")
    return TemplateResponse(
        id=t["id"],
        name=t["name"],
        description=t["description"],
        version=t["version"],
        regulation_refs=t.get("regulation_refs", []),
        entity_rules=[EntityRuleModel(**er) for er in t.get("entity_rules", [])],
        combination_rules=[CombinationRuleModel(
            id=cr.get("id"),
            name=cr["name"],
            entities=list(cr["entities"]),
            escalate_to=cr.get("escalate_to", "critical"),
            action=cr.get("action", "mask"),
        ) for cr in t.get("combination_rules", [])],
        criticality_actions=[CriticalityActionModel(**ca)
                             for ca in t.get("criticality_actions", [])],
    )


# ─── Entity registry ───────────────────────────────────────────

@router.get("/entities")
async def list_entities():
    """List PII entity types the gateway can detect (built-in + dynamic)."""
    return {"entities": get_supported_entities()}


# ─── Per-Policy Custom Pattern CRUD ───────────────────────────

@router.get("/policies/{policy_id}/patterns")
async def list_policy_patterns(policy_id: str):
    """List custom detection patterns for a specific policy."""
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")
    return {
        "policy_id": policy_id,
        "policy_name": p.name,
        "total": len(p.custom_patterns),
        "patterns": [
            {
                "id": cp.id, "name": cp.name, "description": cp.description,
                "category": cp.category, "sensitivity": cp.sensitivity,
                "regex": cp.regex, "regex_cue": cp.regex_cue,
                "confidence": cp.confidence, "confidence_cue": cp.confidence_cue,
                "cue_words": cp.cue_words, "always_mask": cp.always_mask,
                "enabled": cp.enabled,
            }
            for cp in p.custom_patterns
        ],
    }


@router.post("/policies/{policy_id}/patterns")
async def add_policy_pattern(policy_id: str, req: CustomPatternModel):
    """Add a custom detection pattern to a policy."""
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")

    pattern = CustomPattern(
        id=req.id or "cp_" + uuid.uuid4().hex[:8],
        name=req.name, description=req.description,
        category=req.category.upper(), sensitivity=req.sensitivity,
        regex=req.regex, regex_cue=req.regex_cue,
        confidence=req.confidence, confidence_cue=req.confidence_cue,
        cue_words=list(req.cue_words), always_mask=req.always_mask,
        enabled=req.enabled,
    )

    # Validate regex compiles
    import re
    if pattern.regex:
        try:
            re.compile(pattern.regex)
        except re.error as e:
            raise HTTPException(400, f"Invalid regex: {e}")
    if pattern.regex_cue:
        try:
            re.compile(pattern.regex_cue)
        except re.error as e:
            raise HTTPException(400, f"Invalid cue regex: {e}")

    p.custom_patterns.append(pattern)
    policy_store.update(policy_id, custom_patterns=p.custom_patterns)
    return {"added": pattern.id, "total": len(p.custom_patterns)}


@router.patch("/policies/{policy_id}/patterns/{pattern_id}")
async def update_policy_pattern(policy_id: str, pattern_id: str, req: CustomPatternModel):
    """Update an existing custom pattern in a policy."""
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")

    found = None
    for cp in p.custom_patterns:
        if cp.id == pattern_id:
            found = cp
            break
    if not found:
        raise HTTPException(404, f"Pattern '{pattern_id}' not found in policy")

    # Update fields
    import re
    if req.name:
        found.name = req.name
    if req.description is not None:
        found.description = req.description
    if req.category:
        found.category = req.category.upper()
    if req.sensitivity:
        found.sensitivity = req.sensitivity
    if req.regex is not None:
        if req.regex:
            try:
                re.compile(req.regex)
            except re.error as e:
                raise HTTPException(400, f"Invalid regex: {e}")
        found.regex = req.regex
    if req.regex_cue is not None:
        if req.regex_cue:
            try:
                re.compile(req.regex_cue)
            except re.error as e:
                raise HTTPException(400, f"Invalid cue regex: {e}")
        found.regex_cue = req.regex_cue
    found.confidence = req.confidence
    found.confidence_cue = req.confidence_cue
    found.cue_words = list(req.cue_words)
    found.always_mask = req.always_mask
    found.enabled = req.enabled

    policy_store.update(policy_id, custom_patterns=p.custom_patterns)
    return {"updated": pattern_id}


@router.delete("/policies/{policy_id}/patterns/{pattern_id}")
async def delete_policy_pattern(policy_id: str, pattern_id: str):
    """Remove a custom pattern from a policy."""
    p = policy_store.get(policy_id)
    if not p:
        raise HTTPException(404, "Policy not found")

    original_len = len(p.custom_patterns)
    p.custom_patterns = [cp for cp in p.custom_patterns if cp.id != pattern_id]
    if len(p.custom_patterns) == original_len:
        raise HTTPException(404, f"Pattern '{pattern_id}' not found in policy")

    policy_store.update(policy_id, custom_patterns=p.custom_patterns)
    return {"deleted": pattern_id, "remaining": len(p.custom_patterns)}
