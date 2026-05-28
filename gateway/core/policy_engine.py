"""
Policy Engine — per-request enforcement.

Flow:
    1. Detector returns entities (e.g. [PERSON, EMAIL, DATE_OF_BIRTH]).
    2. Engine filters by profile.entity_rules (disabled entities pass through).
    3. Engine evaluates combination_rules; any rule whose entity set is a
       subset of detected types fires, escalating criticality.
    4. Engine picks the max criticality observed, looks up its action:
         - MASK          → mask all applicable entities
         - PASSTHROUGH   → do not mask
         - BLOCK         → raise PolicyBlockedError (caller returns 422)

The engine is intentionally stateless. Session-scope rules would wrap this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .policies import (
    PolicyProfile, Criticality, ActionMode, CombinationRule, CriticalityAction,
)


# ── Criticality ordering for "max" resolution ──
_CRIT_ORDER = {
    Criticality.OFF: 0,
    Criticality.LOW: 1,
    Criticality.MEDIUM: 2,
    Criticality.HIGH: 3,
    Criticality.CRITICAL: 4,
}


class PolicyBlockedError(Exception):
    """Raised when a policy action of BLOCK fires."""
    def __init__(self, reason: str, rule: Optional[str] = None, criticality: Optional[str] = None):
        self.reason = reason
        self.rule = rule
        self.criticality = criticality
        super().__init__(reason)


@dataclass
class EvaluationResult:
    allowed_entities: set[str]              # entities to mask
    disabled_entities: set[str]             # entities to leave untouched
    detected_entities: set[str]             # what detector found
    fired_rules: list[str]                  # combination rule names that fired
    max_criticality: Criticality            # max observed
    effective_action: ActionMode            # final action
    audit: bool                             # whether to record audit


class PolicyEngine:
    """Stateless evaluator. One instance per app is fine."""

    def evaluate(
        self,
        profile: PolicyProfile,
        detected_entities: set[str],
    ) -> EvaluationResult:
        """Apply a profile to a set of detected entity types."""

        # ── Step 1: apply entity_rules (filter disabled) ──
        enabled_map: dict[str, Criticality] = {}
        disabled_entities: set[str] = set()
        for rule in profile.entity_rules:
            if rule.enabled and rule.criticality != Criticality.OFF:
                enabled_map[rule.entity] = rule.criticality
            else:
                disabled_entities.add(rule.entity)

        allowed_entities = detected_entities & set(enabled_map.keys())
        passthrough_entities = detected_entities & disabled_entities

        # ── Step 2: base criticality = max across enabled detected entities ──
        base_crit = Criticality.LOW
        for ent in allowed_entities:
            c = enabled_map.get(ent, Criticality.LOW)
            if _CRIT_ORDER[c] > _CRIT_ORDER[base_crit]:
                base_crit = c

        # ── Step 3: evaluate combination rules ──
        fired_rules: list[str] = []
        fired_actions: list[ActionMode] = []
        for cr in profile.combination_rules:
            required = set(cr.entities)
            if required.issubset(detected_entities):
                fired_rules.append(cr.name)
                if _CRIT_ORDER[cr.escalate_to] > _CRIT_ORDER[base_crit]:
                    base_crit = cr.escalate_to
                fired_actions.append(cr.action)

        # ── Step 4: lookup action for max criticality ──
        action_map = {ca.level: ca for ca in profile.criticality_actions}
        ca: Optional[CriticalityAction] = action_map.get(base_crit)

        if ca is None:
            # No explicit action defined → sensible default: mask + audit
            effective_action = ActionMode.MASK
            audit = True
        else:
            effective_action = ca.action
            audit = ca.audit

        # Any fired rule with BLOCK overrides
        if ActionMode.BLOCK in fired_actions:
            effective_action = ActionMode.BLOCK

        # If effective action is BLOCK → raise immediately
        if effective_action == ActionMode.BLOCK:
            raise PolicyBlockedError(
                reason=(
                    f"Request blocked by policy '{profile.name}'. "
                    f"Criticality={base_crit.value}. "
                    f"Fired rules: {', '.join(fired_rules) or '(none)'}."
                ),
                rule=fired_rules[0] if fired_rules else None,
                criticality=base_crit.value,
            )

        return EvaluationResult(
            allowed_entities=allowed_entities,
            disabled_entities=passthrough_entities,
            detected_entities=detected_entities,
            fired_rules=fired_rules,
            max_criticality=base_crit,
            effective_action=effective_action,
            audit=audit,
        )
