"""
Dynamic Masking Engine
======================
Layer 3 of the Privacy Gateway pipeline.
Takes raw PII detections and replaces them with anonymized tokens.
Tokens follow the pattern: [CATEGORY_N] e.g. [PERSON_1], [EMAIL_1]

The masker is context-aware: it maintains counters per category so
multiple entities of the same type get unique tokens.
"""

from .models import PIIEntity, PIICategory, CATEGORY_SENSITIVITY, cat_str
from .pii_detector import RawDetection


class DynamicMasker:
    """
    Replaces PII in text with deterministic tokens.

    Usage:
        masker = DynamicMasker()
        masked_text, entities = masker.mask(text, detections)
    """

    def mask(
        self,
        text: str,
        detections: list[RawDetection],
        existing_entities: list[PIIEntity] | None = None,
    ) -> tuple[str, list[PIIEntity]]:
        """
        Replace all detected PII with tokens.

        Args:
            text: The text to mask.
            detections: Raw PII detections from the detector.
            existing_entities: Previously masked entities from the same session.
                When provided, counters and value maps are initialized from these
                so new tokens don't collide (e.g. context masking continues from
                where query masking left off).

        Returns:
            (masked_text, list_of_PIIEntity)
        """
        if not detections:
            return text, []

        # Assign tokens: [CATEGORY_N] with per-category counters
        counters: dict[PIICategory, int] = {}
        # Track unique values → same token (if "John Smith" appears twice, same token)
        value_token_map: dict[tuple[PIICategory, str], str] = {}

        # Resume counters from existing entities (avoids token collisions
        # when masking query and context in the same session)
        if existing_entities:
            for entity in existing_entities:
                cat = entity.category
                # Parse the counter from the token, e.g. [PERSON_3] → 3
                try:
                    num = int(entity.token.rsplit("_", 1)[1].rstrip("]"))
                    counters[cat] = max(counters.get(cat, 0), num)
                except (ValueError, IndexError):
                    pass
                value_token_map[(cat, entity.original_value)] = entity.token

        entities: list[PIIEntity] = []

        for det in detections:
            key = (det.category, det.value)
            if key in value_token_map:
                token = value_token_map[key]
            else:
                # Fuzzy name matching: if this is a PERSON and a name variant
                # already exists (e.g. "David Kim" vs "David L. Kim"), reuse that token
                fuzzy_token = None
                if det.category == PIICategory.PERSON:
                    fuzzy_token = self._fuzzy_match_name(
                        det.value, value_token_map, det.category
                    )

                if fuzzy_token:
                    token = fuzzy_token
                    value_token_map[key] = token  # cache for next occurrence
                else:
                    count = counters.get(det.category, 0) + 1
                    counters[det.category] = count
                    token = f"[{cat_str(det.category)}_{count}]"
                    value_token_map[key] = token

            entities.append(PIIEntity(
                category=det.category,
                original_value=det.value,
                token=token,
                start=det.start,
                end=det.end,
                sensitivity=CATEGORY_SENSITIVITY.get(
                    det.category, CATEGORY_SENSITIVITY[PIICategory.ADDRESS]
                ),
                confidence=det.confidence,
            ))

        # Replace from end to start so offsets stay valid
        masked = text
        for entity in reversed(entities):
            masked = masked[:entity.start] + entity.token + masked[entity.end:]

        return masked, entities

    @staticmethod
    def _normalize_name(name: str) -> list[str]:
        """
        Normalize a name for fuzzy comparison.

        Strips possessives, trailing periods, non-alpha junk,
        and returns lowercase word parts.
        """
        import re
        # Strip possessives: "Kim's" → "Kim"
        cleaned = re.sub(r"[''']s\b", "", name)
        # Strip non-alpha/space characters that might leak from NER over-capture
        cleaned = re.sub(r"[•·|:;/\\#@\[\]<>{}()]+.*$", "", cleaned)
        cleaned = cleaned.lower().strip()
        # Split into parts and strip trailing periods from initials
        return [p.rstrip(".") for p in cleaned.split() if p.rstrip(".")]

    @staticmethod
    def _fuzzy_match_name(
        name: str,
        value_token_map: dict[tuple[PIICategory, str], str],
        category: PIICategory,
    ) -> str | None:
        """
        Check if a name variant already has a token assigned.

        Only merges names that are COMPATIBLE — one must be a less-specific
        version of the other. Never merges names that CONFLICT.

        Compatible (merge):
          - "David Kim" ↔ "David L. Kim"   (missing vs present middle initial)
          - "David Kim" ↔ "David Lee Kim"  (missing vs present middle name)

        Conflicting (do NOT merge):
          - "David L. Kim" vs "David M. Kim"  (different middle initials)
          - "David Lee Kim" vs "David Mark Kim" (different middle names)
          - "James Kim" vs "David Kim"  (different first names)

        Returns the existing token if a compatible match is found, else None.
        """
        name_parts = DynamicMasker._normalize_name(name)

        for (cat, existing_name), token in value_token_map.items():
            if cat != category:
                continue
            existing_parts = DynamicMasker._normalize_name(existing_name)

            # Exact match already handled upstream
            if name_parts == existing_parts:
                continue

            # Both must have at least first + last name
            if len(name_parts) < 2 or len(existing_parts) < 2:
                continue

            # First and last name MUST match exactly
            if name_parts[0] != existing_parts[0]:
                continue
            if name_parts[-1] != existing_parts[-1]:
                continue

            # Extract middle parts (everything between first and last)
            new_middle = name_parts[1:-1]
            existing_middle = existing_parts[1:-1]

            # Case 1: One has no middle, other does → compatible
            # "David Kim" ↔ "David L. Kim" or "David Lee Kim"
            if not new_middle or not existing_middle:
                return token

            # Case 2: Both have middles — check compatibility
            # "David L. Kim" ↔ "David Lee Kim" → compatible (L matches Lee)
            # "David L. Kim" ↔ "David M. Kim" → CONFLICT
            if len(new_middle) == len(existing_middle):
                compatible = True
                for nm, em in zip(new_middle, existing_middle):
                    # If one is an initial, check if the other starts with it
                    if len(nm) == 1 and em.startswith(nm):
                        continue
                    if len(em) == 1 and nm.startswith(em):
                        continue
                    if nm == em:
                        continue
                    # Conflict: different middle parts
                    compatible = False
                    break
                if compatible:
                    return token

            # Case 3: Different number of middles — only compatible if
            # the shorter is a prefix-match of the longer
            # "David L. Kim" ↔ "David Lee Kim" (1 vs 1, handled above)
            # "David Kim" ↔ "David L. M. Kim" (0 vs 2, handled by Case 1)

        return None

    def unmask(self, text: str, entities: list[PIIEntity]) -> tuple[str, int]:
        """
        Restore PII tokens back to original values.

        Returns:
            (unmasked_text, count_of_tokens_restored)
        """
        restored = text
        count = 0

        # Build token → original mapping
        token_map: dict[str, str] = {}
        for entity in entities:
            token_map[entity.token] = entity.original_value

        # Replace tokens with originals
        for token, original in token_map.items():
            if token in restored:
                restored = restored.replace(token, original)
                count += 1

        return restored, count
