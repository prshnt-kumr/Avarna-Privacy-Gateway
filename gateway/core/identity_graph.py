"""
Identity Graph
===============
Tracks relationships between PII entities belonging to the same identity.

Instead of treating [PERSON_1], [EMAIL_1], [DATE_OF_BIRTH_1] as isolated tokens,
the identity graph links them:

    Identity "PERSON_1":
      ├── name:  [PERSON_1]  → "David L. Kim"
      ├── email: [EMAIL_1]   → "d.kim.patient@access.test"
      ├── dob:   [DOB_1]     → "1978-09-05"
      └── physician: [PERSON_2] → "Dr. Marcus Reed"

This enables:
  - Relationship-aware unmasking (validate LLM didn't mix up identities)
  - Selective unmasking by role (doctor sees all, billing sees only insurance)
  - Privacy risk scoring per identity
  - Rich audit trail showing identity profiles
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from .models import PIIEntity, PIICategory, cat_str

logger = logging.getLogger(__name__)


def _safe_category(val: str):
    """Convert string to PIICategory enum, falling back to raw string for dynamic types."""
    try:
        return PIICategory(val)
    except (ValueError, KeyError):
        return val


# PII categories that can serve as the "anchor" (primary key) of an identity
IDENTITY_ANCHOR_CATEGORIES = {PIICategory.PERSON}

# PII categories that are attributes of an identity (linked to nearest anchor)
IDENTITY_ATTRIBUTE_CATEGORIES = {
    PIICategory.EMAIL,
    PIICategory.PHONE,
    PIICategory.DATE_OF_BIRTH,
    PIICategory.SSN,
    PIICategory.SIN,
    PIICategory.NATIONAL_ID,
    PIICategory.CREDIT_CARD,
    PIICategory.BANK_ACCOUNT,
    PIICategory.PASSPORT,
    PIICategory.DRIVER_LICENSE,
    PIICategory.ADDRESS,
    PIICategory.IP_ADDRESS,
    PIICategory.API_KEY,
}

# How close (in characters) an attribute must be to an anchor to be linked
DEFAULT_PROXIMITY_WINDOW = 500


@dataclass
class IdentityCluster:
    """
    A cluster of PII entities belonging to the same real-world identity.

    The anchor is always a PERSON token. Attributes are other PII types
    (email, DOB, SSN, etc.) that were detected near this person in the text.
    """
    anchor_token: str                          # e.g. "[PERSON_1]"
    anchor_value: str                          # e.g. "David L. Kim"
    anchor_category: PIICategory = PIICategory.PERSON
    attributes: dict[str, str] = field(default_factory=dict)
    # attributes: { "[EMAIL_1]": "EMAIL", "[DOB_1]": "DATE_OF_BIRTH", ... }
    # Token → category name, so we can describe relationships

    def add_attribute(self, token: str, category: PIICategory) -> None:
        """Link a PII token as an attribute of this identity."""
        self.attributes[token] = cat_str(category)

    @property
    def attribute_count(self) -> int:
        return len(self.attributes)

    @property
    def all_tokens(self) -> list[str]:
        """All tokens belonging to this identity (anchor + attributes)."""
        return [self.anchor_token] + list(self.attributes.keys())

    @property
    def risk_score(self) -> str:
        """
        Simple privacy risk assessment based on attribute types.
        More identifying attributes = higher re-identification risk.
        """
        critical_types = {"SSN", "SIN", "NATIONAL_ID", "CREDIT_CARD",
                          "BANK_ACCOUNT", "PASSPORT", "DRIVER_LICENSE"}
        high_types = {"EMAIL", "PHONE", "DATE_OF_BIRTH"}

        attr_types = set(self.attributes.values())
        if attr_types & critical_types:
            return "critical"
        elif len(attr_types & high_types) >= 2:
            return "high"
        elif attr_types & high_types:
            return "medium"
        return "low"

    def to_dict(self) -> dict:
        """Serialize for storage and audit trail."""
        return {
            "anchor_token": self.anchor_token,
            "anchor_value": self.anchor_value,
            "anchor_category": cat_str(self.anchor_category),
            "attributes": self.attributes,
            "attribute_count": self.attribute_count,
            "risk_score": self.risk_score,
        }

    @classmethod
    def from_dict(cls, data: dict) -> IdentityCluster:
        """Deserialize from storage."""
        return cls(
            anchor_token=data["anchor_token"],
            anchor_value=data["anchor_value"],
            anchor_category=_safe_category(data.get("anchor_category", "PERSON")),
            attributes=data.get("attributes", {}),
        )


class IdentityGraph:
    """
    Builds and manages identity clusters from detected PII entities.

    Uses proximity-based clustering: PII attributes (email, DOB, etc.)
    are linked to the nearest PERSON anchor within a configurable
    character window.
    """

    def __init__(self, proximity_window: int = DEFAULT_PROXIMITY_WINDOW):
        self.proximity_window = proximity_window
        self.clusters: dict[str, IdentityCluster] = {}  # anchor_token → cluster

    def build_from_entities(
        self,
        entities: list[PIIEntity],
        source_text: str = "",
    ) -> None:
        """
        Build identity clusters from a list of PII entities.

        Args:
            entities: All PII entities detected in the text.
            source_text: The original text (used to check context around entities,
                e.g. whether a PERSON is preceded by "Dr.").

        Algorithm:
          1. Find all PERSON entities → create an IdentityCluster for each
          2. Sort all entities by text position
          3. Walk through in order: each PERSON becomes the "current owner"
             and subsequent non-PERSON attributes are linked to that owner
          4. Special handling: skip "Dr." / physician persons as record owners
             (they're attributes OF a record, not the record subject)

        This record-aware approach correctly handles:
          NW-008 | David L. Kim        ← PERSON_1 becomes owner
          DOB: 1978-09-05              ← linked to PERSON_1
          Physician: Dr. Marcus Reed   ← PERSON_2 (not an owner, just mentioned)
          Email: d.kim@test            ← linked to PERSON_1 (not PERSON_2)
        """
        # Step 1: Create anchor clusters for each unique PERSON token
        for entity in entities:
            if (entity.category in IDENTITY_ANCHOR_CATEGORIES
                    and entity.token not in self.clusters):
                self.clusters[entity.token] = IdentityCluster(
                    anchor_token=entity.token,
                    anchor_value=entity.original_value,
                    anchor_category=entity.category,
                )

        if not self.clusters:
            return

        # Step 2: Sort entities by position, then walk through sequentially
        positioned = [e for e in entities if e.start > 0 or e.end > 0]
        positioned.sort(key=lambda e: e.start)

        # Also handle entities with no position info (start=0, end=0)
        # e.g. entities loaded from vault — use proximity fallback for these
        unpositioned = [e for e in entities if e.start == 0 and e.end == 0
                        and e.category not in IDENTITY_ANCHOR_CATEGORIES]

        # Step 3: Walk positioned entities — track "current record owner"
        current_owner_token: Optional[str] = None

        for entity in positioned:
            if entity.category in IDENTITY_ANCHOR_CATEGORIES:
                # Is this a record owner or a mentioned person (e.g. physician)?
                if self._is_record_owner(entity, source_text):
                    current_owner_token = entity.token
                else:
                    # Non-owner person (physician, referral, etc.)
                    # Link them as an attribute of the current owner
                    if current_owner_token and current_owner_token in self.clusters:
                        self.clusters[current_owner_token].add_attribute(
                            entity.token, PIICategory.PERSON
                        )
            elif entity.category in IDENTITY_ATTRIBUTE_CATEGORIES:
                if current_owner_token and current_owner_token in self.clusters:
                    self.clusters[current_owner_token].add_attribute(
                        entity.token, entity.category
                    )

        # Step 4: Handle unpositioned entities via nearest-token heuristic
        # (fallback for entities loaded from vault without position info)
        if unpositioned and len(self.clusters) == 1:
            # Only one identity — all attributes belong to it
            owner = list(self.clusters.values())[0]
            for entity in unpositioned:
                owner.add_attribute(entity.token, entity.category)

    @staticmethod
    def _is_record_owner(entity: PIIEntity, source_text: str = "") -> bool:
        """
        Determine if a PERSON entity is a record owner (patient, employee, etc.)
        vs a mentioned person (physician, manager, referral).

        Checks the text BEFORE the entity for role indicators like
        "Dr.", "Physician:", "Manager:", "Referred by:", etc.
        """
        import re

        value = entity.original_value.strip()
        # Check if the name itself starts with "Dr."
        if value.lower().startswith("dr.") or value.lower().startswith("dr "):
            return False

        # Check preceding text for role indicators
        if source_text and entity.start > 0:
            # Look at up to 30 chars before the entity
            lookback = max(0, entity.start - 30)
            preceding = source_text[lookback:entity.start].lower()
            # Patterns that indicate this person is NOT the record owner
            role_patterns = [
                r'dr\.?\s*$', r'physician\s*:?\s*$', r'doctor\s*:?\s*$',
                r'manager\s*:?\s*$', r'supervisor\s*:?\s*$', r'director\s*:?\s*$',
                r'referred\s+by\s*:?\s*$', r'assigned\s+to\s*:?\s*$',
                r'reviewed\s+by\s*:?\s*$', r'approved\s+by\s*:?\s*$',
                r'attending\s*:?\s*$', r'consultant\s*:?\s*$',
            ]
            for pattern in role_patterns:
                if re.search(pattern, preceding):
                    return False

        return True

    def merge_from(self, other: IdentityGraph) -> None:
        """
        Merge another graph's clusters into this one.
        Used when masking context after query — merges new relationships
        from context entities into existing clusters.
        """
        for token, cluster in other.clusters.items():
            if token in self.clusters:
                # Merge attributes into existing cluster
                for attr_token, attr_cat in cluster.attributes.items():
                    self.clusters[token].attributes[attr_token] = attr_cat
            else:
                self.clusters[token] = cluster

    def get_cluster_for_token(self, token: str) -> Optional[IdentityCluster]:
        """
        Find which identity cluster a token belongs to.
        Works for both anchor tokens and attribute tokens.
        """
        # Direct anchor lookup
        if token in self.clusters:
            return self.clusters[token]
        # Search attributes
        for cluster in self.clusters.values():
            if token in cluster.attributes:
                return cluster
        return None

    def validate_relationship(self, token_a: str, token_b: str) -> bool:
        """
        Check if two tokens belong to the same identity.
        Used to validate LLM output — e.g., did the LLM correctly associate
        [PERSON_1]'s email as [EMAIL_1] and not [EMAIL_2]?
        """
        cluster_a = self.get_cluster_for_token(token_a)
        cluster_b = self.get_cluster_for_token(token_b)
        if cluster_a is None or cluster_b is None:
            return True  # Can't validate — assume OK
        return cluster_a.anchor_token == cluster_b.anchor_token

    def validate_response(self, masked_response: str) -> list[dict]:
        """
        Scan a masked LLM response for cross-identity data leaks.

        A violation is when the LLM associates one person's attribute with
        another person. For example:
          - "[PERSON_1]'s email is [EMAIL_2]" → violation if EMAIL_2 belongs to PERSON_3
          - "[PERSON_1] was diagnosed on [DOB_2]" → violation if DOB_2 belongs to PERSON_3

        Simply mentioning multiple patients near each other is NOT a violation.
        The key is: does the response ATTRIBUTE data from one identity to another?

        Returns a list of violations found (empty = all good).
        """
        import re

        violations = []
        seen_violations = set()  # dedup

        # Find all tokens with their positions in the response
        token_positions = [
            (m.group(), m.start(), m.end())
            for m in re.finditer(r'\[[A-Z_]+_\d+\]', masked_response)
        ]

        if len(token_positions) < 2:
            return violations

        # Possessive/association patterns that imply a relationship
        # e.g., "[PERSON_1]'s email is [EMAIL_2]" or "[PERSON_1] has DOB [DOB_2]"
        ASSOC_PATTERNS = [
            r"'s\s+\w+\s+(?:is|was|=)",    # 's email is
            r"'s\s+",                        # 's [anything]
            r"\s+(?:has|had|with|of)\s+",    # has/had/with/of
            r"\s+(?:email|phone|dob|ssn|address|born|diagnosed)\s*(?:is|was|:)?\s*",
            r"\s+(?:can be reached at|contacted at|lives at)\s+",
        ]

        for i, (token_a, start_a, end_a) in enumerate(token_positions):
            cluster_a = self.get_cluster_for_token(token_a)
            if cluster_a is None:
                continue

            # Only check PERSON anchors as the "subject" of a potential violation
            # (we're looking for "PERSON_X's attribute is ATTR_Y from different identity")
            is_anchor_a = token_a in self.clusters

            for token_b, start_b, end_b in token_positions[i + 1: i + 3]:
                if token_a == token_b:
                    continue

                cluster_b = self.get_cluster_for_token(token_b)
                if cluster_b is None:
                    continue

                # Same identity → no violation
                if cluster_a.anchor_token == cluster_b.anchor_token:
                    continue

                # Both are PERSON anchors → not a violation, just mentioning two people
                is_anchor_b = token_b in self.clusters
                if is_anchor_a and is_anchor_b:
                    continue

                # Check: is there an association pattern between them?
                between_text = masked_response[end_a:start_b]

                # Only flag if the tokens are close and connected by associative language
                if len(between_text) > 100:
                    continue  # too far apart to be an association

                is_associated = False
                for pattern in ASSOC_PATTERNS:
                    if re.search(pattern, between_text, re.IGNORECASE):
                        is_associated = True
                        break

                # Also flag if they're immediately adjacent (< 5 chars apart)
                # e.g., "[PERSON_1] [EMAIL_2]" with minimal separation
                if len(between_text.strip()) < 5:
                    is_associated = True

                if is_associated:
                    violation_key = (token_a, token_b)
                    if violation_key not in seen_violations:
                        seen_violations.add(violation_key)
                        violations.append({
                            "token_a": token_a,
                            "token_b": token_b,
                            "identity_a": cluster_a.anchor_token,
                            "identity_b": cluster_b.anchor_token,
                            "between_text": between_text.strip()[:50],
                            "issue": (
                                f"Cross-identity data leak: {token_a} "
                                f"(identity: {cluster_a.anchor_token}) is associated "
                                f"with {token_b} (identity: {cluster_b.anchor_token})"
                            ),
                        })

        return violations

    def to_dict_list(self) -> list[dict]:
        """Serialize all clusters for storage/audit."""
        return [c.to_dict() for c in self.clusters.values()]

    @classmethod
    def from_dict_list(cls, data: list[dict],
                       proximity_window: int = DEFAULT_PROXIMITY_WINDOW) -> IdentityGraph:
        """Deserialize from storage."""
        graph = cls(proximity_window=proximity_window)
        for item in data:
            cluster = IdentityCluster.from_dict(item)
            graph.clusters[cluster.anchor_token] = cluster
        return graph

    def get_audit_summary(self) -> dict:
        """Generate a human-readable audit summary of all identities."""
        identities = []
        for cluster in self.clusters.values():
            identity = {
                "identity": cluster.anchor_token,
                "attributes": {},
                "risk_score": cluster.risk_score,
            }
            for attr_token, attr_cat in cluster.attributes.items():
                identity["attributes"][attr_cat] = (
                    identity["attributes"].get(attr_cat, [])
                )
                if isinstance(identity["attributes"][attr_cat], list):
                    identity["attributes"][attr_cat].append(attr_token)
                else:
                    identity["attributes"][attr_cat] = [
                        identity["attributes"][attr_cat], attr_token
                    ]
            identities.append(identity)

        risk_counts = {}
        for cluster in self.clusters.values():
            risk_counts[cluster.risk_score] = risk_counts.get(cluster.risk_score, 0) + 1

        return {
            "total_identities": len(self.clusters),
            "risk_summary": risk_counts,
            "identities": identities,
        }
