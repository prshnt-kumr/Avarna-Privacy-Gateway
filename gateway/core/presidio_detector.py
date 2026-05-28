"""
Presidio-Powered PII Detection Engine
======================================
Uses Microsoft Presidio (spaCy NER + regex + context) for production-grade
PII detection.  Falls back to the built-in regex engine if Presidio is not
installed.

Install:
    pip install presidio-analyzer presidio-anonymizer spacy
    python -m spacy download en_core_web_lg     # best accuracy
    # or: python -m spacy download en_core_web_sm  # lighter alternative
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import re

from .models import PIICategory
from .pattern_registry import get_registry

logger = logging.getLogger(__name__)

# ─── Post-Processing Filters for Presidio PERSON Detections ──────
# Presidio's NER often over-captures: "David L. Kim   • DOB" instead of
# "David L. Kim", or misclassifies medical terms as names.
# These filters clean up the output.

# Characters that should NOT be part of a person name
_NAME_BOUNDARY_CHARS = re.compile(r'[•·|:;/\\#@{}()\[\]<>]')

# Strip possessives from name values: "David Kim's" → "David Kim"
_POSSESSIVE = re.compile(r"[''']s\s*$")

# Medical/clinical terms that Presidio's NER misclassifies as PERSON
# ─── PERSON Detection Strategy ──────────────────────────────────
# Instead of maintaining a massive hardcoded false-positive word list
# (which doesn't generalize), we use two generalizable filters:
#
# 1. CONFIDENCE THRESHOLD: Presidio gives low scores (0.3-0.6) to
#    false positives like "Diabetic neuropathy", "BlueCross Shield",
#    "Average stay". Real person names score 0.85+. We raise the
#    threshold for PERSON specifically.
#
# 2. STRUCTURAL FILTER: The _clean_person_value() method checks
#    if the text looks like a name (capitalized words, 2+ parts,
#    no boundary characters). This catches most non-name phrases.
#
# 3. LLM VERIFICATION: Anything that passes filters 1 & 2 goes to
#    the LLM classifier for contextual verification. The LLM handles
#    edge cases that no static list can cover.
#
PERSON_MIN_CONFIDENCE = 0.7  # Higher bar for PERSON than other types

# Minimal structural false positives — only Indian locality suffixes
# that consistently fool NER because they look like proper nouns.
# Everything else should be handled by confidence + LLM.
PERSON_FALSE_POSITIVES = {
    # Indian locality suffixes (proper-noun-like, fool NER consistently)
    "nagar", "colony", "sector", "vihar", "enclave", "layout", "puram",
    "bagh", "bazaar", "marg", "chowk", "extension", "phase", "block",
}

# ID code pattern — "HU-66721-P", "AET-9903-B", etc.
_ID_CODE_PATTERN = re.compile(
    r'^[A-Z]{1,5}\s*[-–]\s*\d{3,}(?:\s*[-–]\s*[A-Z0-9]+)?$'
)

# ─── Post-Processing Filters for DATE_TIME Detections ─────────────
# Presidio's DATE_TIME recognizer over-captures: "150 minutes", "Annual",
# "today", "2024" (a year in context), etc. We only want actual dates of birth
# or specific calendar dates tied to a person. Generic durations, relative
# words, and standalone years/months should NOT be masked.

# Pattern for a real date: YYYY-MM-DD, MM/DD/YYYY, "January 15, 1993", etc.
_REAL_DATE_PATTERN = re.compile(
    r'\d{4}[-/]\d{1,2}[-/]\d{1,2}'       # 1978-09-05, 2024/01/15
    r'|'
    r'\d{1,2}[-/]\d{1,2}[-/]\d{4}'       # 09/05/1978, 01-15-2024
    r'|'
    r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}'  # January 15, 1993
    r'|'
    r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,?\s+\d{4}'  # 15 January 1993
, re.IGNORECASE)

# Words/phrases that Presidio tags as DATE_TIME but are NOT actual PII dates
DATE_TIME_FALSE_POSITIVES = {
    # Relative time words
    "today", "tomorrow", "yesterday", "now", "currently",
    # Frequencies / durations
    "annual", "annually", "quarterly", "monthly", "weekly", "daily",
    "biweekly", "bimonthly", "semiannual",
    # Duration phrases (will also catch via numeric check)
    "minutes", "hours", "seconds", "days", "weeks", "months", "years",
    # Generic temporal references
    "morning", "afternoon", "evening", "night",
    "spring", "summer", "fall", "autumn", "winter",
}

# ─── Post-Processing Filters for LOCATION Detections ─────────────
# Presidio tags geographic proper nouns (Mediterranean, etc.) as LOCATION
# even when used as adjectives (Mediterranean diet). We filter common non-PII.
LOCATION_FALSE_POSITIVES = {
    # Dietary/cultural terms often tagged as locations
    "mediterranean", "asian", "western", "eastern", "european",
    "american", "african", "latin", "nordic", "japanese",
    "chinese", "indian", "korean", "mexican", "italian", "french",
    "greek", "thai", "vietnamese", "spanish",
    # Medical/clinical context
    "general", "regional", "local", "national", "international",
    "rural", "urban", "suburban", "central", "bilateral",
    # Technical/system terms misidentified as locations
    "knowledge base", "knowledge", "database", "repository",
    "archive", "catalog", "collection",
    # Country names used in generic disclaimers (not PII addresses)
    "united states", "united kingdom", "european union",
}

# ─── Map Presidio entity types → our PIICategory ──────────────────────
PRESIDIO_TO_CATEGORY: dict[str, PIICategory] = {
    "PERSON":           PIICategory.PERSON,
    "EMAIL_ADDRESS":    PIICategory.EMAIL,
    "PHONE_NUMBER":     PIICategory.PHONE,
    "US_SSN":           PIICategory.SSN,
    "CREDIT_CARD":      PIICategory.CREDIT_CARD,
    "IP_ADDRESS":       PIICategory.IP_ADDRESS,
    "DATE_TIME":        PIICategory.DATE_OF_BIRTH,
    "NRP":              PIICategory.PERSON,      # nationality/religion/political
    "LOCATION":         PIICategory.ADDRESS,
    "US_PASSPORT":      PIICategory.PASSPORT,
    "UK_NHS":           PIICategory.NATIONAL_ID,
    "US_DRIVER_LICENSE": PIICategory.NATIONAL_ID,
    "IBAN_CODE":        PIICategory.CREDIT_CARD,
    "US_BANK_NUMBER":   PIICategory.CREDIT_CARD,
    "AU_ABN":           PIICategory.NATIONAL_ID,
    "AU_ACN":           PIICategory.NATIONAL_ID,
    "AU_TFN":           PIICategory.NATIONAL_ID,
    "AU_MEDICARE":      PIICategory.NATIONAL_ID,
    "SG_NRIC_FIN":      PIICategory.NATIONAL_ID,
    "IN_PAN":           PIICategory.NATIONAL_ID,
    "IN_AADHAAR":       PIICategory.NATIONAL_ID,
    "IN_VEHICLE_REGISTRATION": PIICategory.NATIONAL_ID,
}


@dataclass
class RawDetection:
    """A raw PII detection before tokenization."""
    category: PIICategory
    value: str
    start: int
    end: int
    confidence: float = 1.0


def _try_import_presidio():
    """Attempt to import Presidio; return (AnalyzerEngine class, True) or (None, False)."""
    try:
        from presidio_analyzer import AnalyzerEngine  # noqa: F401
        return AnalyzerEngine, True
    except ImportError:
        return None, False


class PresidioDetector:
    """
    Hybrid PII detector:
      - If Presidio is installed → uses it (NER + regex + context)
      - Otherwise → falls back to the built-in regex PIIDetector

    Adds custom recognisers for Canadian SIN and generic National IDs
    that Presidio doesn't ship by default.
    """

    def __init__(
        self,
        min_confidence: float = 0.5,
        spacy_model: str = "en_core_web_lg",
    ):
        self.min_confidence = min_confidence
        self._presidio_available = False
        self._analyzer = None
        self._fallback = None

        AnalyzerEngine, available = _try_import_presidio()
        if available:
            try:
                self._init_presidio(AnalyzerEngine, spacy_model)
                self._presidio_available = True
                logger.info("Presidio engine loaded (model=%s)", spacy_model)
                # ALWAYS init regex fallback — supplements Presidio with patterns
                # it doesn't cover (API keys, dashed CCs, Indian addresses, etc.)
                self._init_fallback()
            except Exception as exc:
                logger.warning("Presidio init failed (%s) — using regex fallback", exc)
                self._init_fallback()
        else:
            logger.info("Presidio not installed — using regex fallback")
            self._init_fallback()

    # ── Presidio setup ──────────────────────────────────────────────
    def _init_presidio(self, AnalyzerEngine, spacy_model: str):
        from presidio_analyzer import PatternRecognizer, Pattern
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        # Configure NLP engine with the requested spaCy model
        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": spacy_model}],
        })
        nlp_engine = provider.create_engine()

        self._analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            supported_languages=["en"],
        )

        # ── Custom recogniser: Canadian SIN ──
        # NOTE: Presidio captures FULL regex match (not groups), so we use
        # lookbehind to exclude the cue words from the match
        sin_pattern = Pattern(
            name="sin_pattern",
            regex=r'(?<=(?i:sin|social insurance)\s{0,5}(?:number|no|#)?\.?\s{0,5}(?:is|:|-|=)?\s{0,5})\d{3}[\s-]?\d{3}[\s-]?\d{2,3}\b',
            score=0.85,
        )
        # Also match standalone 9-digit SIN format: ### ### ### or ###-###-###
        sin_standalone = Pattern(
            name="sin_standalone",
            regex=r'\b\d{3}[\s-]\d{3}[\s-]\d{3}\b',
            score=0.6,
        )
        sin_recognizer = PatternRecognizer(
            supported_entity="SIN",
            name="Canadian SIN Recognizer",
            patterns=[sin_pattern, sin_standalone],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(sin_recognizer)

        # ── Custom recogniser: generic National ID ──
        nid_pattern = Pattern(
            name="national_id_pattern",
            regex=r'(?<=(?i:national\s?id|tax\s?id|id\s?(?:number|no|#)|identification\s?(?:number|no))\s{0,5}(?:is|:|-|=)?\s{0,5})\d{5,12}\b',
            score=0.75,
        )
        nid_recognizer = PatternRecognizer(
            supported_entity="NATIONAL_ID",
            name="Generic National ID Recognizer",
            patterns=[nid_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(nid_recognizer)

        # ── Custom recogniser: short phone numbers after cue words ──
        # Presidio's built-in phone recogniser misses short numbers like "865103"
        phone_cue_pattern = Pattern(
            name="phone_cue_pattern",
            regex=r'(?<=(?i:phone|call|contact|tel|mobile|cell|fax)\s{0,5}(?:number|no|#)?\.?\s{0,5}(?:is|:|-|=)?\s{0,5})\d{6,15}\b',
            score=0.80,
        )
        phone_recognizer = PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="Short Phone Recognizer",
            patterns=[phone_cue_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(phone_recognizer)

        # ── Custom recogniser: robust email detection ──
        # Presidio's built-in email recognizer misses non-standard TLDs
        # like .test, .local, .internal, .example, and newer TLDs.
        # This broader pattern catches all valid email formats.
        email_broad_pattern = Pattern(
            name="email_broad_pattern",
            regex=r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b',
            score=0.95,
        )
        email_recognizer = PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            name="Broad Email Recognizer",
            patterns=[email_broad_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(email_recognizer)

        # ── Custom recogniser: US SSN (enhanced) ──
        # Presidio's built-in SSN recognizer sometimes misses standalone
        # SSN patterns without cue words. Add a pattern with cue words
        # and a standalone format.
        ssn_cue_pattern = Pattern(
            name="ssn_cue_pattern",
            regex=r'(?<=(?i:ssn|social security)\s{0,5}(?:number|no|#)?\.?\s{0,5}(?:is|:|-|=)?\s{0,5})\d{3}[\s-]?\d{2}[\s-]?\d{4}\b',
            score=0.90,
        )
        ssn_standalone = Pattern(
            name="ssn_standalone",
            regex=r'\b\d{3}-\d{2}-\d{4}\b',
            score=0.70,
        )
        ssn_recognizer = PatternRecognizer(
            supported_entity="US_SSN",
            name="Enhanced SSN Recognizer",
            patterns=[ssn_cue_pattern, ssn_standalone],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(ssn_recognizer)

        # ── Custom recogniser: parenthesized US phone ──
        # Presidio's built-in phone recogniser misses (555) 123-4567 format
        phone_paren_pattern = Pattern(
            name="phone_paren_pattern",
            regex=r'\(\d{3}\)\s*\d{3}[-.\s]?\d{4}',
            score=0.85,
        )
        phone_paren_recognizer = PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="Parenthesized Phone Recognizer",
            patterns=[phone_paren_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(phone_paren_recognizer)

        # ── Custom recogniser: Indian mobile (+91) ──
        phone_india_pattern = Pattern(
            name="phone_india_pattern",
            regex=r'\+?91[\s-]?\d{5}[\s-]?\d{5}',
            score=0.85,
        )
        phone_india_recognizer = PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="Indian Mobile Recognizer",
            patterns=[phone_india_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(phone_india_recognizer)

        # ── Custom recogniser: Insurance ID ──
        # Formats: BC-990211-S, HU-66721-P, AET-9903-B, CG-334455
        ins_pattern = Pattern(
            name="insurance_id_pattern",
            regex=r'\b[A-Z]{2,4}-\d{4,6}(?:-[A-Z0-9]{1,2})?\b',
            score=0.85,
        )
        ins_cue_pattern = Pattern(
            name="insurance_id_cue_pattern",
            regex=r'(?<=(?i:policy|member|insurance|plan|group|subscriber)\s{0,5}(?:id|number|no|#)?\.?\s{0,5}(?:is|:|-|=)?\s{0,5})[A-Z]{2,4}[\s-]?\d{4,6}(?:[\s-]?[A-Z0-9]{1,2})?\b',
            score=0.90,
        )
        ins_recognizer = PatternRecognizer(
            supported_entity="INSURANCE_ID",
            name="Insurance ID Recognizer",
            patterns=[ins_pattern, ins_cue_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(ins_recognizer)

        # ── Custom recogniser: Indian PAN Card ──
        # Format: ABCDE1234F (5 letters, 4 digits, 1 letter)
        pan_pattern = Pattern(
            name="pan_card_pattern",
            regex=r'\b[A-Z]{5}\d{4}[A-Z]\b',
            score=0.80,
        )
        pan_cue_pattern = Pattern(
            name="pan_card_cue_pattern",
            regex=r'(?<=(?i:pan|pan\s?card|permanent\s?account)\s{0,5}(?:number|no|#)?\.?\s{0,5}(?:is|:|-|=)?\s{0,5})[A-Z]{5}\d{4}[A-Z]\b',
            score=0.95,
        )
        pan_recognizer = PatternRecognizer(
            supported_entity="PAN_CARD",
            name="Indian PAN Card Recognizer",
            patterns=[pan_pattern, pan_cue_pattern],
            supported_language="en",
        )
        self._analyzer.registry.add_recognizer(pan_recognizer)

        # Map custom entities
        PRESIDIO_TO_CATEGORY["SIN"] = PIICategory.SIN
        PRESIDIO_TO_CATEGORY["NATIONAL_ID"] = PIICategory.NATIONAL_ID
        PRESIDIO_TO_CATEGORY["INSURANCE_ID"] = PIICategory.INSURANCE_ID
        PRESIDIO_TO_CATEGORY["PAN_CARD"] = PIICategory.PAN_CARD

        # ── Dynamic patterns from custom_patterns.json ──
        self._register_dynamic_patterns(PatternRecognizer, Pattern)

    # ── Dynamic pattern registration from config ──────────────────
    def _register_dynamic_patterns(self, PatternRecognizer, Pattern):
        """Load patterns from custom_patterns.json and register as Presidio recognizers."""
        registry = get_registry()
        count = 0
        for defn in registry.get_presidio_definitions():
            entity_type = defn["entity_type"]
            patterns = []
            for p in defn["patterns"]:
                patterns.append(Pattern(
                    name=p["name"],
                    regex=p["regex"],
                    score=p["score"],
                ))
            if not patterns:
                continue
            recognizer = PatternRecognizer(
                supported_entity=entity_type,
                name=f"Custom: {defn.get('description', defn['name'])}",
                patterns=patterns,
                supported_language="en",
            )
            self._analyzer.registry.add_recognizer(recognizer)
            # Map to PIICategory if not already mapped
            if entity_type not in PRESIDIO_TO_CATEGORY:
                # Use string-based category for dynamic types
                PRESIDIO_TO_CATEGORY[entity_type] = entity_type
            count += 1
        if count:
            logger.info("Registered %d dynamic Presidio recognizers from config", count)

    # ── Fallback setup ────────────────────��─────────────────────────
    def _init_fallback(self):
        from .pii_detector import PIIDetector
        self._fallback = PIIDetector(min_confidence=self.min_confidence)

    # ── Public API ──────────────────────────────────────────────────
    @property
    def engine_name(self) -> str:
        return "presidio" if self._presidio_available else "regex"

    def detect(self, text: str) -> list[RawDetection]:
        """
        Detect PII in *text*.  Returns a sorted, deduplicated list of
        RawDetection objects compatible with the rest of the pipeline.

        Strategy: Presidio (NER + custom recognizers) runs first, then
        the regex fallback fills any gaps Presidio missed (e.g. short
        text where spaCy NER has no context, Indian addresses with
        non-standard formats).  Results are merged and deduplicated.
        """
        if self._presidio_available:
            presidio_hits = self._detect_presidio(text)
            # Supplement with regex fallback to catch patterns Presidio misses
            if self._fallback is not None:
                regex_hits = self._fallback.detect(text)
                merged = self._merge_detections(presidio_hits, regex_hits)
                return merged
            return presidio_hits
        return self._fallback.detect(text)

    def _merge_detections(
        self, primary: list[RawDetection], secondary: list[RawDetection]
    ) -> list[RawDetection]:
        """Merge two detection lists; secondary fills gaps not covered by primary."""
        if not secondary:
            return primary
        if not primary:
            return secondary

        # Build interval set from primary detections
        covered: list[tuple[int, int]] = [(d.start, d.end) for d in primary]

        def _is_covered(start: int, end: int) -> bool:
            """Check if a span significantly overlaps any primary detection."""
            for cs, ce in covered:
                overlap = min(end, ce) - max(start, cs)
                span_len = end - start
                if span_len > 0 and overlap / span_len > 0.5:
                    return True
            return False

        merged = list(primary)
        for det in secondary:
            # Skip PERSON detections from regex when Presidio is active —
            # Presidio's spaCy NER is far better at name detection than
            # regex heuristics. Regex PERSON hits ("Billing card",
            # "Receipt attached") cause massive false positives.
            if det.category == PIICategory.PERSON:
                continue
            if not _is_covered(det.start, det.end):
                merged.append(det)

        merged = self._deduplicate(merged)
        merged.sort(key=lambda d: d.start)
        return merged

    # ── Presidio detection ──────────────────────────────────────────
    def _detect_presidio(self, text: str) -> list[RawDetection]:
        results = self._analyzer.analyze(
            text=text,
            language="en",
            score_threshold=self.min_confidence,
        )

        detections: list[RawDetection] = []
        for res in results:
            category = PRESIDIO_TO_CATEGORY.get(res.entity_type)
            if category is None:
                logger.debug("Skipping unmapped Presidio entity: %s", res.entity_type)
                continue

            raw_value = text[res.start:res.end]

            # Filter out very short ADDRESS detections (e.g. "ST" from
            # "ST elevation" misclassified as a US state abbreviation)
            if category == PIICategory.ADDRESS and len(raw_value.strip()) <= 3:
                logger.debug(
                    "Filtered too-short ADDRESS: '%s' (pos %d-%d)",
                    raw_value, res.start, res.end,
                )
                continue

            # Post-process PERSON entities — confidence threshold + structural filter
            # Instead of hardcoding false-positive words, we use a higher confidence
            # bar for PERSON. Presidio gives low scores to misclassified phrases.
            if category == PIICategory.PERSON:
                if res.score < PERSON_MIN_CONFIDENCE:
                    logger.debug(
                        "Filtered low-confidence PERSON: '%s' (score=%.2f < %.2f)",
                        raw_value, res.score, PERSON_MIN_CONFIDENCE,
                    )
                    continue
                cleaned = self._clean_person_value(raw_value, text=text, start=res.start)
                if cleaned is None:
                    logger.debug(
                        "Filtered false-positive PERSON: '%s' (pos %d-%d)",
                        raw_value, res.start, res.end,
                    )
                    continue
                # Adjust boundaries if value was trimmed
                if cleaned != raw_value:
                    # Find where the cleaned name starts/ends in the original span
                    offset = raw_value.find(cleaned)
                    if offset >= 0:
                        new_start = res.start + offset
                        new_end = new_start + len(cleaned)
                    else:
                        new_start = res.start
                        new_end = res.start + len(cleaned)
                    detections.append(RawDetection(
                        category=category,
                        value=cleaned,
                        start=new_start,
                        end=new_end,
                        confidence=res.score,
                    ))
                    continue

            # Post-process DATE_TIME — filter generic dates, durations, etc.
            if res.entity_type == "DATE_TIME":
                if not self._is_real_date(raw_value):
                    logger.debug(
                        "Filtered false-positive DATE_TIME: '%s' (pos %d-%d, score=%.2f)",
                        raw_value, res.start, res.end, res.score,
                    )
                    continue

            # Post-process LOCATION — filter adjective/cultural uses
            if res.entity_type == "LOCATION":
                if self._is_false_positive_location(raw_value):
                    logger.debug(
                        "Filtered false-positive LOCATION: '%s' (pos %d-%d)",
                        raw_value, res.start, res.end,
                    )
                    continue

            detections.append(RawDetection(
                category=category,
                value=raw_value,
                start=res.start,
                end=res.end,
                confidence=res.score,
            ))

        # Deduplicate overlapping spans (keep highest confidence)
        detections = self._deduplicate(detections)
        detections.sort(key=lambda d: d.start)
        return detections

    # ── PERSON value cleanup ───────────────────────────────────────
    @staticmethod
    def _clean_person_value(raw_value: str, text: str = "", start: int = 0) -> str | None:
        """
        Clean up a Presidio PERSON detection value.

        Returns cleaned name, or None if it's a false positive.

        Handles:
          - Over-captured boundaries: "David L. Kim   • DOB" → "David L. Kim"
          - Possessives: "David Kim's" → "David Kim"
          - Medical false positives: "Suspected Sleep Apnea" → None
          - ID codes: "HU-66721-P" → None
        """
        # 1. Truncate at boundary characters (•, |, :, etc.)
        #    Presidio sometimes includes text past the actual name
        boundary_match = _NAME_BOUNDARY_CHARS.search(raw_value)
        if boundary_match:
            raw_value = raw_value[:boundary_match.start()]

        # 2. Strip whitespace and possessives
        cleaned = raw_value.strip()
        cleaned = _POSSESSIVE.sub("", cleaned).strip()

        if not cleaned:
            return None

        # 3. Check if it looks like an ID code
        if _ID_CODE_PATTERN.match(cleaned):
            return None

        # 4. Check for medical/clinical false positives
        words = cleaned.split()
        if not words:
            return None

        # If ANY word is a known false positive, reject the whole detection
        for word in words:
            if word.lower() in PERSON_FALSE_POSITIVES:
                return None

        # 5. Must have at least 2 "name parts" (first + last)
        #    Single words like "DOB" or "Insurance" shouldn't be names
        #    EXCEPTION: allow single-word names after title prefixes (Mr., Dr., etc.)
        name_parts = [w for w in words if len(w) >= 2 or (len(w) == 1 and w.isupper())]
        if len(name_parts) < 2:
            # Check if preceded by a title — allows "Mr. Sterling", "Dr. Patel"
            if text and start > 0:
                before = text[max(0, start - 6):start].lower().strip()
                if re.search(r'\b(?:mr|mrs|ms|dr|prof)\.?$', before):
                    return cleaned  # Allow single-word name after title
            return None

        # 6. Generalizable common-word filter: if ALL words in the detection
        #    are common lowercase English words (verbs, nouns, adjectives),
        #    it's almost certainly not a person name. Real names have at
        #    least one proper noun. This catches "Service uses", "Average
        #    stay", "Billing card", "Receipt attached" etc. without needing
        #    a hardcoded list.
        #    We use a compact set of the most frequent English words that
        #    Presidio commonly misclassifies as PERSON components.
        _COMMON_WORDS = {
            # Verbs
            "uses", "used", "using", "attached", "requested", "confirmed",
            "enrolled", "admitted", "noted", "reported", "processed",
            "scheduled", "managed", "provided", "required", "recommended",
            "reviewed", "completed", "performed", "received", "approved",
            "denied", "submitted", "assigned", "located", "updated",
            "stay", "call", "send", "show", "check", "set", "run",
            # Common nouns / adjectives
            "service", "average", "total", "billing", "receipt", "callback",
            "summary", "collection", "privacy", "gateway", "system",
            "general", "standard", "primary", "secondary", "public",
            "annual", "quarterly", "monthly", "clinical", "medical",
            "premium", "corporate", "national", "regional", "central",
            "diagnostic", "surgical", "chronic", "acute",
        }
        if all(w.lower() in _COMMON_WORDS for w in name_parts):
            return None

        return cleaned

    # ── DATE_TIME cleanup ─────────────────────────────────────────────
    @staticmethod
    def _is_real_date(raw_value: str) -> bool:
        """
        Determine if a Presidio DATE_TIME detection is a real date worth masking.

        Returns True if it looks like an actual date (YYYY-MM-DD, full calendar date).
        Returns False for: durations ("150 minutes"), relative words ("today", "Annual"),
        standalone years ("2024"), and other non-PII temporal references.
        """
        stripped = raw_value.strip()
        lower = stripped.lower()

        # Reject if it exactly matches a known false positive word
        if lower in DATE_TIME_FALSE_POSITIVES:
            return False

        # Reject if ANY word is a false positive (e.g., "150 minutes")
        words = lower.split()
        for word in words:
            if word.rstrip('.,;:') in DATE_TIME_FALSE_POSITIVES:
                return False

        # Reject standalone 4-digit years: "2024", "2026"
        if re.match(r'^\d{4}$', stripped):
            return False

        # Reject pure numbers with units: "150", "30", "7.4"
        if re.match(r'^\d+\.?\d*$', stripped):
            return False

        # Accept if it matches a real date pattern (YYYY-MM-DD, etc.)
        if _REAL_DATE_PATTERN.search(stripped):
            return True

        # Accept date-like strings with month names + day + year
        # "Saturday, April 11, 2026", "April 6, 2026"
        if re.search(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', stripped, re.IGNORECASE):
            if re.search(r'\d', stripped):
                return True

        # Accept date ranges like "April 11" (month + day)
        if re.search(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}', stripped, re.IGNORECASE):
            return True

        # Reject everything else (generic time references, durations, etc.)
        return False

    # ── LOCATION cleanup ──────────────────────────────────────────────
    @staticmethod
    def _is_false_positive_location(raw_value: str) -> bool:
        """
        Check if a Presidio LOCATION detection is a false positive.

        Returns True if the location is likely used as an adjective or
        in a non-PII context (e.g., "Mediterranean diet").
        """
        stripped = raw_value.strip().lower()

        # Strip leading articles ("the Knowledge Base" → "knowledge base")
        clean = re.sub(r'^(the|a|an)\s+', '', stripped)

        # Full-string match (with or without article)
        if stripped in LOCATION_FALSE_POSITIVES or clean in LOCATION_FALSE_POSITIVES:
            return True

        # Check individual words
        words = clean.split()
        if len(words) == 1 and words[0] in LOCATION_FALSE_POSITIVES:
            return True

        return False

    # ── Dedup (shared) ──────────────────────────────────────────────
    @staticmethod
    def _deduplicate(detections: list[RawDetection]) -> list[RawDetection]:
        if not detections:
            return []
        detections.sort(key=lambda d: (d.start, -d.confidence))
        result = [detections[0]]
        for det in detections[1:]:
            prev = result[-1]
            if det.start < prev.end:
                # Overlapping — prefer the LONGER span (more complete match).
                # Only replace with the shorter one if it has significantly
                # higher confidence AND is a different category (e.g. SSN
                # inside an address is more specific).
                prev_len = prev.end - prev.start
                det_len = det.end - det.start
                if det_len > prev_len:
                    # New detection is longer — always prefer it
                    result[-1] = det
                elif (det.confidence > prev.confidence + 0.1
                      and det.category != prev.category):
                    # Different category with much higher confidence — prefer it
                    result[-1] = det
                # Otherwise keep the existing (longer or same-length) detection
            else:
                result.append(det)
        return result
