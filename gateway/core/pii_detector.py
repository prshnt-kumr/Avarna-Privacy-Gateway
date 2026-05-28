"""
PII Detection Engine
====================
Layer 1 of the Privacy Gateway pipeline.
Uses regex + pattern matching to detect PII entities in text.
(In production, you'd add spaCy NER or a dedicated PII model here.)

Supports: names (via heuristic), emails, phones, SSNs, credit cards,
IP addresses, dates of birth, passport numbers, API keys, addresses.
"""

import re
from dataclasses import dataclass, field
from .models import PIICategory
from .pattern_registry import get_registry


@dataclass
class RawDetection:
    """A raw PII detection before tokenization."""
    category: PIICategory
    value: str
    start: int
    end: int
    confidence: float = 1.0


# ─── Regex Patterns ─────────────────────────────────────────────────

PATTERNS: list[tuple[PIICategory, re.Pattern, float]] = [
    # SSN (US: ###-##-####)
    (PIICategory.SSN,
     re.compile(r'\b\d{3}-\d{2}-\d{4}\b'), 0.99),

    # SIN (Canadian Social Insurance Number: ### ### ### or #########)
    # Also matches when preceded by "sin", "SIN", "social insurance"
    # Accepts 8-9 digits to handle partial/varied formats
    (PIICategory.SIN,
     re.compile(r'(?i:(?:sin|social\s+insurance)\s*(?:number|no|#)?\.?\s*(?:is|:|-|=)?\s*)(\d{3}[\s-]?\d{3}[\s-]?\d{2,3})\b'), 0.97),

    # Generic national ID: any 6-12 digit number after keywords like
    # "sin", "ssn", "national id", "tax id", "id number", etc.
    (PIICategory.NATIONAL_ID,
     re.compile(r'(?i:(?:sin|ssn|national\s*id|tax\s*id|id\s*(?:number|no|#)|identification\s*(?:number|no))\s*(?:is|:|-|=)?\s*)(\d{5,12})\b'), 0.90),

    # Credit card — explicit formats for reliable matching
    # 16 digits with dashes: 5425-2334-5567-7890
    (PIICategory.CREDIT_CARD,
     re.compile(r'\b\d{4}-\d{4}-\d{4}-\d{4}\b'), 0.95),
    # 16 digits with spaces: 4532 0151 2345 6789
    (PIICategory.CREDIT_CARD,
     re.compile(r'\b\d{4}\s\d{4}\s\d{4}\s\d{4}\b'), 0.95),
    # 15 digits with spaces (Amex): 3782 822463 10005
    (PIICategory.CREDIT_CARD,
     re.compile(r'\b\d{4}\s\d{6}\s\d{5}\b'), 0.95),
    # 13-19 contiguous digits (no separators)
    (PIICategory.CREDIT_CARD,
     re.compile(r'\b\d{13,19}\b'), 0.85),
    # Generic fallback: 13-19 digits with optional spaces/dashes
    (PIICategory.CREDIT_CARD,
     re.compile(r'\b(?:\d[ -]*?){13,19}\b'), 0.80),

    # Email
    (PIICategory.EMAIL,
     re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'), 0.98),

    # Phone — international and varied formats (6-15 digits)
    # Matches: +91-9876543210, (555) 123-4567, 865103, 555-123-4567, etc.
    (PIICategory.PHONE,
     re.compile(r'(?i:(?:phone|call|contact|tel|mobile|cell|fax)\s*(?:number|no|#)?\.?\s*(?:is|:|-|=)?\s*)(\+?\d[\d\s\-().]{4,16}\d)\b'), 0.92),

    # Phone — standalone US/international formats (7+ digits)
    (PIICategory.PHONE,
     re.compile(r'\b(?:\+?[1-9]\d{0,2}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b'), 0.90),

    # Phone — short format after cue words (6+ digits)
    # NOTE: "number" and "#" removed — too generic, conflicts with "SIN number", "ID number", etc.
    (PIICategory.PHONE,
     re.compile(r'(?i:(?:phone|call|contact|tel|mobile|cell|fax)\s*(?:number|no|#)?\.?\s*(?:is|:|-|=)?\s*)(\d{6,15})\b'), 0.88),

    # Phone — parenthesized US format: (555) 123-4567 or (555)123-4567
    (PIICategory.PHONE,
     re.compile(r'\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b'), 0.92),

    # Phone — Indian mobile: +91 98765 43210, +91-9876543210, 91 98765-43210
    (PIICategory.PHONE,
     re.compile(r'\+?91[\s-]?\d{5}[\s-]?\d{5}\b'), 0.92),

    # IP address (IPv4)
    (PIICategory.IP_ADDRESS,
     re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'), 0.95),

    # Date of birth patterns (MM/DD/YYYY, YYYY-MM-DD, etc.)
    (PIICategory.DATE_OF_BIRTH,
     re.compile(r'\b(?:born(?:\s+on)?|dob|date\s+of\s+birth)\s*[:\s]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b', re.IGNORECASE), 0.92),

    # API keys — prefixed patterns: sk_live_xxx, sk_test_xxx, pk_live_xxx, api_key_xxx, apikey_xxx
    (PIICategory.API_KEY,
     re.compile(r'\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b'), 0.95),
    # API key with generic prefix: api_key_xxx, apikey-xxx, token_xxx, secret_xxx
    (PIICategory.API_KEY,
     re.compile(r'\b(?:api[_-]?key|apikey|token|secret)[_-][A-Za-z0-9]{16,}\b', re.IGNORECASE), 0.92),
    # Fallback: long alphanumeric after key-like prefix (20+ chars)
    (PIICategory.API_KEY,
     re.compile(r'\b(?:sk|pk|api[_-]?key|token|secret)[_-]?[A-Za-z0-9]{20,}\b', re.IGNORECASE), 0.88),

    # Passport (simple US pattern: letter + 8 digits)
    (PIICategory.PASSPORT,
     re.compile(r'\b[A-Z]\d{8}\b'), 0.70),

    # Insurance ID — formats: BC-990211-S, HU-66721-P, AET-9903-B, CG-334455
    # 2-4 uppercase letters, dash, 4-6 digits, optional dash + 1-2 alphanumeric
    (PIICategory.INSURANCE_ID,
     re.compile(r'\b[A-Z]{2,4}-\d{4,6}(?:-[A-Z0-9]{1,2})?\b'), 0.90),

    # Insurance ID — with cue words (looser format): "policy HU66721P", "member id BC990211S"
    (PIICategory.INSURANCE_ID,
     re.compile(r'(?i:(?:policy|member|insurance|plan|group|subscriber)\s*(?:id|number|no|#)?\.?\s*(?:is|:|-|=)?\s*)([A-Z]{2,4}[\s-]?\d{4,6}(?:[\s-]?[A-Z0-9]{1,2})?)\b'), 0.92),

    # Indian PAN card — ABCDE1234F (5 uppercase, 4 digits, 1 uppercase)
    (PIICategory.PAN_CARD,
     re.compile(r'\b[A-Z]{5}\d{4}[A-Z]\b'), 0.85),

    # Indian PAN with cue words — higher confidence
    (PIICategory.PAN_CARD,
     re.compile(r'(?i:(?:pan|pan\s*card|permanent\s*account)\s*(?:number|no|#)?\.?\s*(?:is|:|-|=)?\s*)([A-Z]{5}\d{4}[A-Z])\b'), 0.97),
]

# Name part pattern: handles regular names AND apostrophe names (O'Malley, O'Brien, etc.)
# After the first letter, allow lowercase, apostrophe, AND uppercase (for O'Malley → 'M' is caps)
_NAME_PART = r"[A-Za-z][a-zA-Z']{2,15}"
_NAME_PART_CAP = r"[A-Z][a-zA-Z']{2,15}"

# Name detection heuristic: capitalized word pairs after certain cue words
# The cue word itself is NOT captured — only the name that follows it
# Supports: "Rajesh sharma", "David L. Kim", "Karen O'Malley"
NAME_CUES = re.compile(
    r'(?i:contact|named?|call|email|reach|ask\s+for|speak\s+(?:to|with)|'
    r'mr\.?|mrs\.?|ms\.?|dr\.?|dear|hi|hello|from|by|signed|regards|'
    r'patient|client|customer|employee|manager|director|ceo|cto)'
    r'\s+'
    rf'({_NAME_PART_CAP}(?:\s+(?:[A-Z]\.?\s+)?{_NAME_PART})+)',
    re.MULTILINE
)

# Fallback: standalone name pairs — at least first word capitalized
# Handles "John Smith", "David L. Kim", "Karen O'Malley", etc.
STANDALONE_NAMES = re.compile(
    rf'\b({_NAME_PART_CAP}\s+(?:[A-Z]\.?\s+)?{_NAME_PART})\b'
)

# Words that look like names (capitalized) but aren't
NAME_STOPWORDS = {
    "contact", "email", "call", "dear", "hello", "please", "thanks",
    "thank", "best", "regards", "sincerely", "the", "this", "that",
    "here", "there", "what", "when", "where", "which", "about",
    "from", "with", "have", "will", "would", "could", "should",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "street", "avenue", "drive", "road", "lane", "court", "place",
    "north", "south", "east", "west",
    # Common business/document terms that look like names
    "employee", "record", "annual", "salary", "performance", "review",
    "outstanding", "rating", "department", "manager", "director",
    "total", "report", "summary", "document", "section", "chapter",
    "invoice", "account", "balance", "payment", "credit", "debit",
    "insurance", "policy", "number", "status", "type", "level",
    "effective", "date", "start", "begin", "created", "updated",
    # Medical / clinical terms that look like names (capitalized in clinical notes)
    "diagnosed", "suspected", "treating", "confirmed", "chronic", "acute",
    "disorder", "disease", "syndrome", "condition", "infection", "injury",
    "migraine", "diabetes", "hypertension", "asthma", "anemia", "arthritis",
    "apnea", "sleep", "anxiety", "depression", "cancer", "tumor",
    "cardiac", "renal", "hepatic", "pulmonary", "neurological",
    "generalized", "localized", "bilateral", "unilateral",
    "scheduling", "polysomnography", "prescribed", "administered",
    "clinical", "confidential", "general", "medicine", "detailed",
    "hospital", "patient", "physician", "member", "blood", "group",
    "screening", "monitoring", "follow", "therapy", "treatment",
    # Insurance/ID patterns
    "humana", "kaiser", "permanente", "aetna", "cigna", "united",
    "medicare", "medicaid", "tricare", "anthem",
    # Indian locality suffixes (can look like capitalized names)
    "nagar", "colony", "sector", "vihar", "enclave", "layout", "puram",
    "bagh", "bazaar", "marg", "chowk", "extension", "phase", "block",
}

# Regex patterns for strings that look like names but are actually IDs/codes
# e.g. "HU-66721-P", "KP-88214-Z", "NW-008"
ID_CODE_PATTERN = re.compile(
    r'^[A-Z]{1,4}\s*[-–]\s*\d{3,}(?:\s*[-–]\s*[A-Z0-9]+)?$'
)

# Simple address pattern — US style
ADDRESS_PATTERN = re.compile(
    r'\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:St(?:reet)?|Ave(?:nue)?|Blvd|Dr(?:ive)?|Rd|Road|Ln|Lane|Way|Ct|Court|Pl(?:ace)?)\b\.?',
    re.IGNORECASE
)

# PO Box pattern — "PO Box 4411, Springfield, IL 62704"
PO_BOX_PATTERN = re.compile(
    r'\bP\.?O\.?\s*Box\s+\d+\s*'
    r'(?:,\s*[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)?'  # city
    r'(?:\s*,?\s*[A-Z]{2})?\s*'                          # state
    r'(?:\d{5}(?:-\d{4})?)?',                             # ZIP
    re.IGNORECASE
)

# Indian address pattern — "45 MG Road, Bengaluru 560001" or "12 Nehru Nagar, Mumbai"
# Matches: number + road/area name + Indian locality suffixes + optional PIN code
INDIAN_ADDRESS_PATTERN = re.compile(
    r'\b\d{1,5}\s+(?:[A-Z][a-zA-Z]+\s+){1,4}'
    r'(?:Road|Marg|Nagar|Colony|Sector|Chowk|Gali|Lane|Path|Enclave|Layout|Extension|Phase|Block|Plot|Vihar|Puram|Bagh|Bazaar|Market|Cross|Main)\b'
    r'(?:\s*,\s*[A-Z][a-zA-Z\s]+)?'    # optional city name
    r'(?:\s+\d{6})?',                    # optional 6-digit PIN code
    re.IGNORECASE
)

# Broader Indian address — handles Survey No., Plot No., House No., Door No. etc.
# "Survey No. 45/2, Rajarajeshwari Nagar, Bangalore 560098"
INDIAN_ADDRESS_BROAD = re.compile(
    r'(?:Survey|Plot|House|Door|Flat|Shop|Khasra|Municipal)\s*(?:No\.?|Number)\s*'
    r'[\w/.-]+\s*'                                       # number part (45/2, 123-A, etc.)
    r',?\s*'
    r'(?:[A-Z][a-zA-Z]+\s*,?\s*)*'                       # locality words
    r'(?:Road|Marg|Nagar|Colony|Sector|Chowk|Gali|Lane|Path|Enclave|Layout|Extension|Vihar|Puram|Bagh|Bazaar|Market|Cross|Main|Street|Galli)\b'
    r'(?:\s*,\s*[A-Z][a-zA-Z]+)?'                         # city name (no \s — let PIN grab it)
    r'(?:\s+\d{6})?',                                     # PIN code
    re.IGNORECASE
)

# Locality suffix + City + PIN pattern (catches "Rajarajeshwari Nagar, Bangalore 560098")
INDIAN_LOCALITY_PATTERN = re.compile(
    r'(?:[A-Z][a-zA-Z]+\s+)'
    r'(?:Nagar|Colony|Sector|Layout|Vihar|Enclave|Puram|Bagh|Extension|Phase)\b'
    r'(?:\s*,\s*[A-Z][a-zA-Z]+)'                          # city name (required)
    r'(?:\s+\d{6})',                                       # PIN code (required)
    re.IGNORECASE
)

# Standalone Indian PIN code with cue words
INDIAN_PIN_PATTERN = re.compile(
    r'(?i:(?:pin|pincode|pin\s*code|postal\s*code|zip)\s*(?:is|:|-|=)?\s*)(\d{6})\b'
)

# Common first names for boosting name detection confidence
COMMON_FIRST_NAMES = {
    "james", "john", "robert", "michael", "william", "david", "richard",
    "joseph", "thomas", "charles", "mary", "patricia", "jennifer", "linda",
    "elizabeth", "barbara", "susan", "jessica", "sarah", "karen", "nancy",
    "lisa", "betty", "margaret", "sandra", "ashley", "emily", "donna",
    "daniel", "matthew", "anthony", "mark", "donald", "steven", "paul",
    "andrew", "joshua", "kenneth", "kevin", "brian", "george", "timothy",
    "ronald", "edward", "jason", "jeffrey", "ryan", "jacob", "gary",
    "prashant", "rahul", "amit", "deepak", "rajesh", "anil", "suresh",
}


class PIIDetector:
    """
    Detects PII entities in text using regex patterns and heuristics.

    Usage:
        detector = PIIDetector()
        detections = detector.detect("Contact John Smith at john@acme.com")
    """

    def __init__(self, min_confidence: float = 0.5):
        self.min_confidence = min_confidence

    def detect(self, text: str) -> list[RawDetection]:
        """Run all detection strategies and return merged results."""
        detections: list[RawDetection] = []

        # 1. Regex-based detection
        detections.extend(self._detect_regex(text))

        # 2. Name detection (heuristic)
        detections.extend(self._detect_names(text))

        # 3. Address detection
        detections.extend(self._detect_addresses(text))

        # 4. Deduplicate overlapping detections (keep highest confidence)
        detections = self._deduplicate(detections)

        # 5. Filter by min confidence
        detections = [d for d in detections if d.confidence >= self.min_confidence]

        # Sort by position in text
        detections.sort(key=lambda d: d.start)
        return detections

    def _detect_regex(self, text: str) -> list[RawDetection]:
        results = []
        # Built-in patterns
        for category, pattern, confidence in PATTERNS:
            for match in pattern.finditer(text):
                # For DOB, capture just the date part if it's a group
                value = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group(0)
                results.append(RawDetection(
                    category=category,
                    value=value.strip(),
                    start=match.start(),
                    end=match.end(),
                    confidence=confidence,
                ))
        # Dynamic patterns from custom_patterns.json
        registry = get_registry()
        for cat_str, pattern, confidence in registry.get_regex_patterns():
            # Resolve category string to PIICategory enum
            try:
                category = PIICategory(cat_str)
            except ValueError:
                # Dynamic category — use string (will be handled downstream)
                category = cat_str
            for match in pattern.finditer(text):
                value = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group(0)
                results.append(RawDetection(
                    category=category,
                    value=value.strip(),
                    start=match.start(),
                    end=match.end(),
                    confidence=confidence,
                ))
        return results

    def _detect_names(self, text: str) -> list[RawDetection]:
        results = []
        seen_spans = set()

        # High-confidence: names after cue words
        for match in NAME_CUES.finditer(text):
            name = match.group(1)
            span = (match.start(1), match.end(1))
            if span in seen_spans:
                continue
            # Skip if it looks like an ID code (e.g. "HU-66721-P")
            if ID_CODE_PATTERN.match(name.strip()):
                continue
            # Skip if any word is a medical/document stopword
            parts = name.split()
            if any(w.lower() in NAME_STOPWORDS for w in parts):
                continue
            seen_spans.add(span)
            results.append(RawDetection(
                category=PIICategory.PERSON,
                value=name,
                start=match.start(1),
                end=match.end(1),
                confidence=0.92,
            ))

        # Lower-confidence: standalone capitalized pairs
        for match in STANDALONE_NAMES.finditer(text):
            name = match.group(1)
            span = (match.start(1), match.end(1))
            if span in seen_spans:
                continue
            # Skip if it looks like an ID code
            if ID_CODE_PATTERN.match(name.strip()):
                continue
            parts = name.split()
            first = parts[0].lower()
            # Skip if any word is a stopword (e.g. "Contact John")
            if any(w.lower() in NAME_STOPWORDS for w in parts):
                continue
            # Boost if first name is common
            conf = 0.80 if first in COMMON_FIRST_NAMES else 0.55
            # Skip if it looks like a title/header (all caps following word)
            if name.isupper():
                continue
            seen_spans.add(span)
            results.append(RawDetection(
                category=PIICategory.PERSON,
                value=name,
                start=match.start(1),
                end=match.end(1),
                confidence=conf,
            ))

        return results

    def _detect_addresses(self, text: str) -> list[RawDetection]:
        results = []
        seen_spans: set[tuple[int, int]] = set()

        def _add(match, confidence=0.85):
            span = (match.start(), match.end())
            # Skip if this span is already covered by a longer match
            for s, e in seen_spans:
                if match.start() >= s and match.end() <= e:
                    return
            seen_spans.add(span)
            results.append(RawDetection(
                category=PIICategory.ADDRESS,
                value=match.group(0).rstrip('.'),
                start=match.start(),
                end=match.end(),
                confidence=confidence,
            ))

        # US-style addresses
        for match in ADDRESS_PATTERN.finditer(text):
            _add(match)
        # PO Box addresses
        for match in PO_BOX_PATTERN.finditer(text):
            _add(match, 0.90)
        # Indian broad format (Survey No., Plot No., etc.) — check first, longer match
        for match in INDIAN_ADDRESS_BROAD.finditer(text):
            _add(match, 0.88)
        # Indian standard format (number + locality suffix)
        for match in INDIAN_ADDRESS_PATTERN.finditer(text):
            _add(match)
        # Indian locality + city + PIN fallback
        for match in INDIAN_LOCALITY_PATTERN.finditer(text):
            _add(match, 0.82)
        return results

    def _deduplicate(self, detections: list[RawDetection]) -> list[RawDetection]:
        """Remove overlapping detections, preferring longer spans."""
        if not detections:
            return []
        # Sort by start, then by confidence descending
        detections.sort(key=lambda d: (d.start, -d.confidence))
        result = [detections[0]]
        for det in detections[1:]:
            prev = result[-1]
            # Check overlap
            if det.start < prev.end:
                # Prefer longer span; only replace with shorter if
                # different category AND much higher confidence
                prev_len = prev.end - prev.start
                det_len = det.end - det.start
                if det_len > prev_len:
                    result[-1] = det
                elif (det.confidence > prev.confidence + 0.1
                      and det.category != prev.category):
                    result[-1] = det
            else:
                result.append(det)
        return result
