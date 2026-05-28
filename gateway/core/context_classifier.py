"""
Context-Aware PII Classifier
=============================
Given a detected entity + the surrounding text, decide whether this mention
is ACTUALLY PII in context, or just a noun (public place, news topic, reference).

Two-stage pipeline (fail-safe):
    1. Rule-based fast path — trigger phrases around the entity
       ("my name is", "lives at", "weather in", "tell me about", ...)
    2. LLM-based classification for ambiguous cases
       Calls a LOCAL Ollama model (Qwen 2.5 7B by default) — nothing leaves
       your perimeter. Returns structured yes/no + reason.
       Supported models: Qwen 2.5 7B, Mistral 7B, Llama 3 8B.

If Ollama is unreachable, the classifier returns CLASSIFIER_UNAVAILABLE and
the pipeline falls back to policy-only behavior (masks as before).

Usage:
    classifier = ContextClassifier()
    result = classifier.classify(
        text="what is the weather in Calgary",
        entity_text="Calgary",
        entity_type="ADDRESS",
        entity_start=29,
        entity_end=36,
    )
    # result.is_pii  -> False
    # result.method  -> "rules"
    # result.reason  -> "non-PII trigger: 'weather in'"
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .pattern_registry import get_registry

logger = logging.getLogger(__name__)


# ── Ollama URL is infrastructure-level — stays env-only ──
OLLAMA_URL = os.environ.get("CLASSIFIER_LLM_URL", "http://localhost:11434")

# ── Tunable settings: read from runtime_settings (DB → env → default) ──
# These are functions so they pick up DB changes without restart.

def _rs():
    """Lazy import to avoid circular imports at module load time."""
    try:
        from .runtime_settings import runtime_settings
        return runtime_settings
    except Exception:
        return None

def _get_ollama_model():
    rs = _rs()
    return rs.get("classifier_llm_model") if rs else os.environ.get("CLASSIFIER_LLM_MODEL", "qwen2.5:7b")

def _get_ollama_timeout():
    rs = _rs()
    return rs.get_float("classifier_llm_timeout") if rs else float(os.environ.get("CLASSIFIER_LLM_TIMEOUT", "8.0"))

def _get_ollama_retry_timeout():
    rs = _rs()
    return rs.get_float("classifier_retry_timeout") if rs else float(os.environ.get("CLASSIFIER_LLM_RETRY_TIMEOUT", "5.0"))

def _get_ollama_window():
    rs = _rs()
    return rs.get_int("classifier_context_window") if rs else int(os.environ.get("CLASSIFIER_CONTEXT_WINDOW", "80"))

def _get_ollama_keep_alive():
    rs = _rs()
    return rs.get("classifier_llm_keep_alive") if rs else os.environ.get("CLASSIFIER_LLM_KEEP_ALIVE", "30m")

def _get_max_batch():
    rs = _rs()
    return rs.get_int("classifier_max_batch") if rs else int(os.environ.get("CLASSIFIER_MAX_BATCH", "1"))

# ── Legacy module-level aliases (for warmup and init that run before DB is ready) ──
OLLAMA_MODEL = os.environ.get("CLASSIFIER_LLM_MODEL", "qwen2.5:7b")
OLLAMA_TIMEOUT = float(os.environ.get("CLASSIFIER_LLM_TIMEOUT", "8.0"))
OLLAMA_RETRY_TIMEOUT = float(os.environ.get("CLASSIFIER_LLM_RETRY_TIMEOUT", "5.0"))
OLLAMA_WINDOW = int(os.environ.get("CLASSIFIER_CONTEXT_WINDOW", "80"))
OLLAMA_KEEP_ALIVE = os.environ.get("CLASSIFIER_LLM_KEEP_ALIVE", "30m")
CLASSIFIER_MAX_BATCH = int(os.environ.get("CLASSIFIER_MAX_BATCH", "1"))


class ClassifierMethod(str, Enum):
    RULES = "rules"
    LLM = "llm"
    FALLBACK = "fallback"          # classifier unavailable → policy fallback
    UNCERTAIN = "uncertain"        # rules + LLM both ambiguous → conservative


@dataclass
class ClassifierResult:
    is_pii: bool
    confidence: float                   # 0.0 – 1.0
    method: ClassifierMethod
    reason: str = ""                    # short human-readable explanation
    latency_ms: float = 0.0


# ─── Classification Strategy ─────────────────────────────────────
#
# LLM-first approach: the Phi-3 LLM handles ALL contextual decisions.
# Rules only handle cases where format alone is decisive (IP ranges,
# ALWAYS_PII types, DOB signal check, ADDRESS structural markers).
#
# The trigger lists below are KEPT as a FALLBACK — they only fire when
# the LLM is unreachable (Ollama down, timeout, etc.). When Phi-3 is
# available, all ambiguous entities go straight to the LLM.
#
# Set USE_LLM_FIRST = False to revert to the old rules-first behavior.
USE_LLM_FIRST = True

PII_TRIGGERS = [
    # Direct ownership / personal reference
    "my name is", "my address is", "my phone", "my email", "my ssn",
    "i live", "i work at", "i was born", "contact me at",
    "her name", "his name", "their name",
    "her address", "his address", "their address",
    "her phone", "his phone", "her email", "his email",
    # Records / forms
    "patient", "customer", "employee", "client",
    "date of birth", "dob", "ssn", "social security",
    "credit card", "cardholder", "account number",
    # Directives / actions on someone
    "ship to", "bill to", "send to", "mail to", "dispatch",
    "property located", "property at", "resides at", "residing at",
    "located at", "lives at", "address:",
    "call me", "call him", "call her", "call them", "call this",
    "email me", "email him", "email her", "email them",
    "reach me", "reach him", "reach her", "reach them",
    "contact me", "contact him", "contact her", "contact them",
    "contact", "registered to",
    # Possession
    " of mr.", " of mrs.", " of ms.", " of dr.",
    # Legal context — names in legal docs are always PII
    "plaintiff", "defendant", "petitioner", "respondent",
    "appellant", "claimant", "deponent", "witness",
    "beneficiary", "testator", "executor", "assignee",
    "the parties", "party named", "party name",
    "hereinafter", "hereinafter referred",
    # Title prefixes — strong PII signal
    "mr.", "mrs.", "ms.", "dr.", "prof.",
]

NON_PII_TRIGGERS = [
    # Technical/system terms that are not PII
    "knowledge base", "the knowledge base", "our knowledge base",
    "query the", "search the", "query-knowledge-base",
    # Information queries about a place/thing
    "weather in", "weather at", "weather for",
    "temperature in", "forecast for", "forecast in",
    "news from", "news in", "news about",
    "flight to", "flight from", "flights to", "flights from",
    "travel to", "travel from", "trip to", "vacation in",
    "tell me about", "what is", "who is", "where is",
    "capital of", "currency of", "population of", "history of",
    "restaurants in", "hotels in", "things to do in", "attractions in",
    "map of", "directions to", "drive to",
    "born in the city", "lived there",
    # Entertainment / media references
    "movie", "book", "song", "novel", "story set in",
    # General discussion
    "born in", "based in", "located in", "situated in",
    # ── Document metadata dates — NOT DOBs ──
    "date:", "published:", "published on", "version:", "version ",
    "last updated", "updated on", "updated:", "as of",
    "effective date", "effective:", "report date",
    "document date", "issue date", "issued on", "issued:",
    "valid from", "valid until", "valid through",
    "created on", "created:", "modified on", "modified:",
    "revision:", "revision date", "revised on",
    # ── Legal / event dates — NOT DOBs ──
    " dated ", "dated:", "was dated",
    "filed on", "filed in", "filed:",
    "executed on", "executed:",
    "signed on", "signed:",
    "registered on", "registered:",
    "notarized on", "notarized:",
    "certified on", "certified:",
    "witnessed on",
    "decree dated", "order dated", "judgment dated",
    "certificate dated", "petition dated",
    "will dated", "deed dated", "agreement dated",
    "on or about", "sometime in", "around the year",
    "in the year", "year of",
    "amended on", "amended:",
    "enacted on", "passed on",
    "during the period", "between the years",
    "died on", "death on", "demise on", "passed away",
    "married on", "marriage on", "wedding on",
    "divorced on", "separation on",
    "appointed on", "retired on", "joined on",
    "commenced on", "terminated on", "expired on",
]


# Entities where context matters a lot vs ones where it rarely does
AMBIGUOUS_TYPES = {"ADDRESS", "PERSON", "PHONE", "EMAIL", "IP_ADDRESS"}
ALWAYS_PII_TYPES = {
    "SSN", "CREDIT_CARD", "PASSPORT", "DRIVER_LICENSE",
    "BANK_ACCOUNT", "API_KEY", "SIN", "NATIONAL_ID",
    "INSURANCE_ID", "PAN_CARD",
}


def get_all_always_pii_types() -> set[str]:
    """Merge static ALWAYS_PII_TYPES with dynamic ones from custom_patterns.json."""
    try:
        registry = get_registry()
        return ALWAYS_PII_TYPES | registry.get_always_mask_types()
    except Exception:
        return ALWAYS_PII_TYPES


# ─── Classifier ───────────────────────────────────────────────────

class ContextClassifier:
    """Stateless classifier. Safe to share across requests."""

    def __init__(
        self,
        ollama_url: str = OLLAMA_URL,
        model: str = OLLAMA_MODEL,
        timeout: float = OLLAMA_TIMEOUT,
        enabled: bool = True,
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.enabled = enabled
        self._llm_available_cache: Optional[bool] = None
        self._last_check: float = 0.0
        # Kick off a background warmup so the first real classification
        # doesn't pay the 10-30s cold-start penalty. Runs in a daemon thread
        # so it never blocks startup.
        if self.enabled:
            import threading
            threading.Thread(target=self._warmup, daemon=True).start()

    def _warmup(self):
        """Send a tiny prompt to Ollama to pre-load the classifier model into RAM."""
        try:
            # Give Ollama up to 60 seconds to load the model on first call
            payload = {
                "model": self.model,
                "prompt": 'Reply only with: {"is_pii": false, "reason": "warmup"}',
                "stream": False,
                "format": "json",
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"temperature": 0.0, "num_predict": 20},
            }
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.ollama_url}/api/generate",
                data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60.0) as r:
                if r.status == 200:
                    logger.info("Context classifier warmup OK: %s loaded in Ollama", self.model)
                    self._llm_available_cache = True
                    self._last_check = time.time()
        except Exception as e:
            logger.info("Context classifier warmup skipped: %s (will retry on first request)", e)

    def classify_batch(self, items: list[dict]) -> list[ClassifierResult]:
        """Classify a batch of entities.

        Each item: {text, entity_text, entity_type, entity_start, entity_end}.
        Returns a list of ClassifierResult in the same order as input.

        When USE_LLM_FIRST is True (default):
          1. Only format-based rules run (ALWAYS_PII, SSN context, IP, DOB, ADDRESS)
          2. Everything else → LLM in one batched call
          3. If LLM unreachable → trigger lists as fallback → fail-safe mask

        When USE_LLM_FIRST is False (legacy):
          1. All rules + trigger lists run first
          2. Ambiguous items → LLM
          3. If LLM unreachable → fail-safe mask
        """
        results: list[Optional[ClassifierResult]] = [None] * len(items)
        ambiguous_indices: list[int] = []

        # ── Stage 1: format-based rules that always run ──
        all_always_pii = get_all_always_pii_types()
        for i, item in enumerate(items):
            ent_type = item.get("entity_type", "")

            # Pre-check: SSN-format numbers can be order/tracking numbers.
            # Must run BEFORE the always-PII shortcut.
            if ent_type == "SSN":
                text_l = item.get("text", "").lower()
                start = item.get("entity_start", 0)
                before_ssn = text_l[max(0, start - 40):start]
                ssn_non_pii = ["order", "tracking", "reference", "invoice",
                               "case no", "case #", "confirmation", "receipt",
                               "shipment", "package", "delivery"]
                if any(s in before_ssn for s in ssn_non_pii):
                    results[i] = ClassifierResult(
                        is_pii=False, confidence=0.88,
                        method=ClassifierMethod.RULES,
                        reason="SSN-format number preceded by non-PII context "
                               "(order/tracking/reference number)",
                    )
                    continue

            if ent_type in all_always_pii:
                results[i] = ClassifierResult(
                    is_pii=True, confidence=1.0,
                    method=ClassifierMethod.RULES,
                    reason=f"{ent_type} is always PII by definition",
                )
                continue

            # Format-based rules (IP, ADDRESS structural, DOB signal, PERSON title)
            # These run regardless of USE_LLM_FIRST — they're structural, not contextual
            rule_res = self._rule_based_structural(
                item.get("text", ""),
                item.get("entity_text", ""),
                item.get("entity_start", 0),
                item.get("entity_end", 0),
                entity_type=ent_type,
            )
            if rule_res is not None:
                results[i] = rule_res
                continue

            # If LLM-first mode: skip trigger lists, send to LLM
            if USE_LLM_FIRST:
                ambiguous_indices.append(i)
                continue

            # Legacy mode: run trigger lists before LLM
            trigger_res = self._rule_based_triggers(
                item.get("text", ""),
                item.get("entity_text", ""),
                item.get("entity_start", 0),
                item.get("entity_end", 0),
            )
            if trigger_res is not None:
                results[i] = trigger_res
            else:
                ambiguous_indices.append(i)

        # ── Stage 2: LLM calls in sub-batches to avoid timeouts ──
        # Batch size configurable via dashboard Settings → Performance
        max_batch = _get_max_batch()
        if ambiguous_indices and self.enabled and self._llm_reachable():
            resolved = set()
            for chunk_start in range(0, len(ambiguous_indices), max_batch):
                chunk_idx = ambiguous_indices[chunk_start:chunk_start + max_batch]
                chunk_items = [items[i] for i in chunk_idx]
                llm_results = self._llm_batch(chunk_items)
                if llm_results is not None:
                    # Accept partial results — if LLM returned fewer than
                    # expected, use what we got and leave the rest ambiguous
                    for i, res in zip(chunk_idx[:len(llm_results)], llm_results):
                        results[i] = res
                        resolved.add(i)
            ambiguous_indices = [i for i in ambiguous_indices if i not in resolved]

        # ── Stage 3: Individual LLM retry for unresolved entities ──
        # Batch may have returned short — retry each one individually
        # Uses shorter timeout since batch already failed/timed out
        if ambiguous_indices and self.enabled and self._llm_reachable():
            still_ambiguous = []
            for i in ambiguous_indices:
                item = items[i]
                llm_res = self._llm_based(
                    item.get("text", ""),
                    item.get("entity_text", ""),
                    item.get("entity_type", ""),
                    item.get("entity_start", 0),
                    item.get("entity_end", 0),
                    timeout_override=OLLAMA_RETRY_TIMEOUT,
                )
                if llm_res is not None:
                    results[i] = llm_res
                else:
                    still_ambiguous.append(i)
            ambiguous_indices = still_ambiguous

        # ── Stage 4: trigger lists as fallback ──
        if ambiguous_indices:
            for i in list(ambiguous_indices):
                trigger_res = self._rule_based_triggers(
                    items[i].get("text", ""),
                    items[i].get("entity_text", ""),
                    items[i].get("entity_start", 0),
                    items[i].get("entity_end", 0),
                )
                if trigger_res is not None:
                    trigger_res.method = ClassifierMethod.FALLBACK
                    trigger_res.reason = f"LLM unavailable — trigger fallback: {trigger_res.reason}"
                    results[i] = trigger_res
                    ambiguous_indices.remove(i)

        # ── Stage 5: nothing worked — fail-safe mask ──
        for i in ambiguous_indices:
            results[i] = ClassifierResult(
                is_pii=True, confidence=0.5,
                method=ClassifierMethod.FALLBACK,
                reason="LLM unavailable and no trigger matched — "
                       "masking as fail-safe",
            )

        return results  # type: ignore[return-value]

    def _llm_batch(self, items: list[dict]) -> Optional[list[ClassifierResult]]:
        """Send all items in one LLM prompt; parse JSON array back."""
        if not items:
            return []

        ctx_window = _get_ollama_window()
        numbered = []
        for i, item in enumerate(items, start=1):
            text = item.get("text", "")
            start = item.get("entity_start", 0)
            end = item.get("entity_end", start + len(item.get("entity_text", "")))
            window_before = max(0, start - ctx_window)
            window_after = min(len(text), end + ctx_window)
            snippet = text[window_before:window_after]
            numbered.append(
                f'{i}. Entity "{item.get("entity_text","")}" '
                f'(type: {item.get("entity_type","")}) in context: "{snippet}"'
            )

        prompt = (
            "You are a PII classification expert. Your job is to decide whether each "
            "detected entity is PERSONAL IDENTIFYING INFORMATION (PII) that identifies "
            "or could identify a SPECIFIC REAL INDIVIDUAL, or is just a generic reference.\n\n"
            "## KEY PRINCIPLES\n"
            "1. PII = information TIED TO A SPECIFIC PERSON (their name, their address, "
            "their phone number, their medical record, etc.)\n"
            "2. NOT PII = generic references, public places, informational queries, "
            "news topics, product names, organization names, document metadata\n"
            "3. CONTEXT IS EVERYTHING: 'Calgary' in 'Patient lives at 123 Main St, Calgary' "
            "IS PII (personal address). 'Calgary' in 'What is the weather in Calgary' is NOT.\n"
            "4. Names of PERSONS in medical records, legal documents, HR files, or customer "
            "records ARE PII — they identify real individuals.\n"
            "5. City/place names ALONE in queries, news, travel, or weather contexts are NOT PII.\n"
            "6. Dates are PII only when they are someone's date of birth or a date tied to "
            "a specific person. Document dates, legal event dates, publication dates are NOT PII.\n"
            "7. Phone numbers and emails in personal records or contact info ARE PII. "
            "Business/public phone numbers mentioned generically are NOT.\n"
            "8. Organization names, product names, and brand names are NOT PII.\n\n"
            "## EXAMPLES\n"
            '- "James R. Sterling" in "The patient James R. Sterling was admitted" → PII (patient name)\n'
            '- "Washington" in "How is the weather in Washington today" → NOT PII (weather query)\n'
            '- "New York" in "Best restaurants in New York" → NOT PII (travel/informational)\n'
            '- "Jane Doe" in "Ship to Jane Doe, 123 Oak St" → PII (recipient name)\n'
            '- "04/17/1970" in "Date of Birth: 04/17/1970" → PII (personal DOB)\n'
            '- "March 2024" in "Report dated March 2024" → NOT PII (document date)\n'
            '- "Shivaji Nagar" in "residing at 45 MG Road, Shivaji Nagar, Bangalore" → PII (personal address)\n'
            '- "Shivaji Nagar" in "Shivaji Nagar is a locality in Bangalore" → NOT PII (general reference)\n'
            '- "Receipt attached" or "Billing card" → NOT PII (common phrases, not person names)\n'
            '- "knowledge base" in "query the knowledge base" → NOT PII (system term)\n\n'
            "## ENTITIES TO CLASSIFY\n"
            + "\n".join(numbered)
            + "\n\nReply with ONLY a JSON array of the same length, each element: "
            '{"idx": N, "is_pii": true|false, "reason": "short sentence"}'
        )

        payload = {
            "model": _get_ollama_model(),
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": _get_ollama_keep_alive(),
            "options": {"temperature": 0.0, "num_predict": 50 * len(items) + 100},
        }
        body = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.ollama_url}/api/generate",
                data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=_get_ollama_timeout()) as r:
                data = json.loads(r.read())
        except (TimeoutError, OSError) as e:
            # Timeout or slow response — Ollama is alive but model is busy.
            # Do NOT mark as unavailable; next request may succeed.
            logger.warning("Batch LLM classifier call timed out: %s", e)
            return None
        except urllib.error.URLError as e:
            # Connection refused — Ollama is actually down.
            logger.warning("Batch LLM classifier unreachable: %s", e)
            self._llm_available_cache = False
            return None
        except Exception as e:
            logger.warning("Batch LLM classifier call failed: %s", e)
            return None

        raw = (data.get("response") or "").strip()
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            logger.debug("Batch LLM returned unparseable: %s", raw[:200])
            return None

        # Ollama may wrap it as {"results": [...]} or just return [...]
        if isinstance(parsed, dict):
            if "results" in parsed:
                parsed = parsed["results"]
            elif "entities" in parsed:
                parsed = parsed["entities"]
            else:
                # Single-object fallback — if only one item was sent
                parsed = [parsed]
        if not isinstance(parsed, list):
            return None

        out: list[ClassifierResult] = []
        for i, entry in enumerate(parsed):
            if not isinstance(entry, dict):
                out.append(ClassifierResult(
                    is_pii=True, confidence=0.5,
                    method=ClassifierMethod.FALLBACK,
                    reason="LLM entry malformed — fail-safe mask",
                ))
                continue
            is_pii = bool(entry.get("is_pii", True))
            reason = str(entry.get("reason", ""))[:200]
            out.append(ClassifierResult(
                is_pii=is_pii, confidence=0.85,
                method=ClassifierMethod.LLM,
                reason=f"LLM: {reason}" if reason else "LLM classification",
            ))
        # Return only ACTUAL LLM results — do NOT pad with fail-safe.
        # Unresolved entities will get individual retry in classify_batch().
        if len(out) < len(items):
            logger.info(
                "LLM batch returned %d/%d results — remainder will retry individually",
                len(out), len(items),
            )
        return out

    def classify(
        self,
        text: str,
        entity_text: str,
        entity_type: str,
        entity_start: int = 0,
        entity_end: int = 0,
    ) -> ClassifierResult:
        """Classify whether `entity_text` in `text` is PII in context.
        Uses the same LLM-first / fallback strategy as classify_batch."""
        started = time.time()

        # ── Hard rule: ALWAYS_PII types ──
        if entity_type in get_all_always_pii_types():
            return ClassifierResult(
                is_pii=True, confidence=1.0,
                method=ClassifierMethod.RULES,
                reason=f"{entity_type} is always PII by definition",
                latency_ms=(time.time() - started) * 1000,
            )

        # ── Structural rules (always run) ──
        struct_result = self._rule_based_structural(
            text, entity_text, entity_start, entity_end,
            entity_type=entity_type)
        if struct_result is not None:
            struct_result.latency_ms = (time.time() - started) * 1000
            return struct_result

        # ── LLM-first: skip triggers, go straight to LLM ──
        if USE_LLM_FIRST and self.enabled and self._llm_reachable():
            llm_result = self._llm_based(text, entity_text, entity_type,
                                         entity_start, entity_end)
            if llm_result is not None:
                llm_result.latency_ms = (time.time() - started) * 1000
                return llm_result

        # ── Trigger lists (primary in legacy mode, fallback in LLM-first mode) ──
        trigger_result = self._rule_based_triggers(
            text, entity_text, entity_start, entity_end)
        if trigger_result is not None:
            if USE_LLM_FIRST:
                trigger_result.method = ClassifierMethod.FALLBACK
                trigger_result.reason = f"LLM unavailable — trigger fallback: {trigger_result.reason}"
            trigger_result.latency_ms = (time.time() - started) * 1000
            return trigger_result

        # ── Legacy mode: try LLM after triggers ──
        if not USE_LLM_FIRST and self.enabled and self._llm_reachable():
            llm_result = self._llm_based(text, entity_text, entity_type,
                                         entity_start, entity_end)
            if llm_result is not None:
                llm_result.latency_ms = (time.time() - started) * 1000
                return llm_result

        # ── Nothing worked — fail-safe mask ──
        return ClassifierResult(
            is_pii=True, confidence=0.5,
            method=ClassifierMethod.FALLBACK,
            reason="LLM unavailable and no trigger matched — "
                   "masking as fail-safe",
            latency_ms=(time.time() - started) * 1000,
        )

    # ── Stage 1a: structural rules (always run — format-based, not contextual) ──

    def _rule_based_structural(
        self, text: str, entity_text: str, start: int, end: int,
        entity_type: str = "",
    ) -> Optional[ClassifierResult]:
        """Format/structure-based rules that the LLM can't do better.
        These always run regardless of USE_LLM_FIRST setting."""
        lower = text.lower()
        ent_l = entity_text.lower()

        if start <= 0:
            idx = lower.find(ent_l)
            start = idx if idx >= 0 else 0
            end = start + len(ent_l)
        before = lower[max(0, start - OLLAMA_WINDOW):start]
        after = lower[end:end + OLLAMA_WINDOW]

        # ── ADDRESS with structural indicators ──
        if entity_type == "ADDRESS":
            address_structural = [
                "survey no", "plot no", "house no", "door no", "flat no",
                "shop no", "khasra", "po box", "p.o. box",
            ]
            address_locality = [
                "nagar", "colony", "sector", "layout", "vihar", "enclave",
                "puram", "bagh", "extension", "marg", "chowk", "bazaar",
            ]
            # Common street type suffixes — if the entity contains a
            # number + street type, it's a specific address, not a place name
            address_street_types = [
                "street", "st.", "road", "rd.", "avenue", "ave.",
                "boulevard", "blvd.", "lane", "drive", "dr.",
                "court", "ct.", "place", "pl.", "way", "circle",
                "terrace", "trail", "pike", "highway", "hwy.",
            ]
            combined_addr = before + " " + ent_l + " " + after
            has_structural = any(s in combined_addr for s in address_structural)
            has_locality = any(s in combined_addr for s in address_locality)
            has_pin = bool(re.search(r'\b\d{6}\b', combined_addr))
            has_zip = bool(re.search(r'\b\d{5}(?:-\d{4})?\b', combined_addr))
            # Check for number + street name + street type pattern
            # e.g. "45 Oak Lane", "123 Main Street", "7890 Cedar Road"
            # Uses a tight regex: number + 1-3 words + street type suffix
            # This avoids false matches like "2023 in the High Court"
            street_type_re = (
                r'\d+\s+\w+\s+(?:street|st\.?|road|rd\.?|avenue|ave\.?|'
                r'boulevard|blvd\.?|lane|drive|dr\.?|court|ct\.?|place|pl\.?|'
                r'way|circle|terrace|trail|pike|highway|hwy\.?)\b'
            )
            has_street = bool(re.search(street_type_re, ent_l))
            if has_structural or (has_locality and has_pin) or has_pin or has_zip or has_street:
                return ClassifierResult(
                    is_pii=True, confidence=0.92,
                    method=ClassifierMethod.RULES,
                    reason="ADDRESS with structural/locality indicators is PII",
                )

        # ── SSN context (order/tracking numbers) ──
        if entity_type == "SSN":
            ssn_non_pii = ["order", "tracking", "reference", "invoice",
                           "case no", "case #", "confirmation", "receipt",
                           "shipment", "package", "delivery"]
            tight_before_ssn = lower[max(0, start - 40):start]
            if any(s in tight_before_ssn for s in ssn_non_pii):
                return ClassifierResult(
                    is_pii=False, confidence=0.88,
                    method=ClassifierMethod.RULES,
                    reason="SSN-format number preceded by non-PII context "
                           "(order/tracking/reference number)",
                )

        # ── IP_ADDRESS (localhost / public / private) ──
        if entity_type == "IP_ADDRESS":
            import ipaddress
            try:
                ip = ipaddress.ip_address(ent_l.strip())
                if ip.is_loopback or ip.is_unspecified:
                    return ClassifierResult(
                        is_pii=False, confidence=0.95,
                        method=ClassifierMethod.RULES,
                        reason="Localhost/unspecified IP — not personal PII",
                    )
                # Both public and private IPs can identify users/devices
                # on their respective networks. Mask them all.
                return ClassifierResult(
                    is_pii=True, confidence=0.85,
                    method=ClassifierMethod.RULES,
                    reason="IP address (public or private) can identify a user or device",
                )
            except ValueError:
                pass

        # ── DATE_OF_BIRTH signal check ──
        # Presidio flags many dates as DOB. Only treat as real DOB if
        # "born", "birth", "dob", "birthday" appears in context.
        # Also check the full text (broader window) because sometimes
        # the label "Date of Birth:" is right at the boundary.
        if entity_type == "DATE_OF_BIRTH":
            combined = before + " " + ent_l + " " + after
            # Also search the full text for DOB signals in case the
            # before/after window is too narrow
            full_lower = lower[:start]
            dob_signals = ["born", "birth", "dob", "birthday", "date of birth", "d.o.b"]
            has_dob_signal = (
                any(sig in combined for sig in dob_signals)
                or any(sig in full_lower for sig in dob_signals)
            )
            if has_dob_signal:
                return ClassifierResult(
                    is_pii=True, confidence=0.92,
                    method=ClassifierMethod.RULES,
                    reason="DATE_OF_BIRTH with birth-related context signal",
                )
            else:
                return ClassifierResult(
                    is_pii=False, confidence=0.85,
                    method=ClassifierMethod.RULES,
                    reason="DATE_OF_BIRTH entity but no birth-related context — "
                           "likely a legal/event/document date",
                )

        # ── EMAIL — mask all detected emails (safe-by-default) ──
        # Design decision: the gateway masks every email address regardless
        # of whether it appears to be a system/functional address. We cannot
        # reliably distinguish system emails from personal emails disguised
        # as system emails. Unmasking restores the original before any
        # downstream tool or agent receives it, so there is no functional
        # impact. See AGENT_ARCHITECTURE.md §9 Design Decision #6.
        if entity_type == "EMAIL":
            return ClassifierResult(
                is_pii=True, confidence=0.90,
                method=ClassifierMethod.RULES,
                reason="EMAIL is masked by default (safe-by-default policy)",
            )

        # ── PHONE in very short text (contact card) ──
        if entity_type == "PHONE":
            if len(text.strip()) < 60:
                return ClassifierResult(
                    is_pii=True, confidence=0.88,
                    method=ClassifierMethod.RULES,
                    reason="PHONE in short text — likely contact card / record",
                )

        # ── PERSON with title prefix (Mr./Dr.) or possessive ──
        if entity_type == "PERSON":
            after_entity = lower[end:end + 5]
            if re.match(r"[''']s\b", after_entity):
                return ClassifierResult(
                    is_pii=True, confidence=0.92,
                    method=ClassifierMethod.RULES,
                    reason="possessive form indicates personal reference",
                )
            tight = lower[max(0, start - 6):start]
            if re.search(r'\b(?:mr|mrs|ms|dr|prof)\.?\s*$', tight):
                return ClassifierResult(
                    is_pii=True, confidence=0.95,
                    method=ClassifierMethod.RULES,
                    reason="title prefix (Mr./Mrs./Dr.) indicates real person",
                )

        return None

    # ── Stage 1b: trigger list matching (fallback when LLM unavailable) ──

    def _rule_based_triggers(
        self, text: str, entity_text: str, start: int, end: int,
    ) -> Optional[ClassifierResult]:
        """Trigger-phrase matching from PII_TRIGGERS / NON_PII_TRIGGERS.
        Used as primary classifier when USE_LLM_FIRST=False (legacy),
        or as fallback when USE_LLM_FIRST=True but LLM is unreachable."""
        lower = text.lower()
        ent_l = entity_text.lower()

        if start <= 0:
            idx = lower.find(ent_l)
            start = idx if idx >= 0 else 0
            end = start + len(ent_l)
        before = lower[max(0, start - OLLAMA_WINDOW):start]

        # Non-PII triggers first (more specific)
        for trig in NON_PII_TRIGGERS:
            if trig in before:
                return ClassifierResult(
                    is_pii=False, confidence=0.9,
                    method=ClassifierMethod.RULES,
                    reason=f"non-PII trigger: '{trig}'",
                )

        # PII triggers
        for trig in PII_TRIGGERS:
            if trig in before:
                return ClassifierResult(
                    is_pii=True, confidence=0.9,
                    method=ClassifierMethod.RULES,
                    reason=f"PII trigger: '{trig}'",
                )

        # Possessive pronouns
        _NON_PII_AFTER_POSSESSIVE = {
            "knowledge base", "knowledge", "database", "system", "team",
            "organization", "company", "platform", "service", "application",
            "tool", "agent", "workflow", "pipeline", "api", "server",
            "documentation", "repository", "archive", "catalog",
        }
        tight_before = lower[max(0, start - 20):start]
        if re.search(r"\b(my|his|her|their|our|this person'?s?)\s+\w*\s*$", tight_before):
            if entity_text.lower().strip() not in _NON_PII_AFTER_POSSESSIVE:
                return ClassifierResult(
                    is_pii=True, confidence=0.85,
                    method=ClassifierMethod.RULES,
                    reason="possessive pronoun immediately before entity",
                )

        return None

    # ── Stage 2: LLM-based classification ──

    def _llm_reachable(self) -> bool:
        # Cache for 30 seconds to avoid spamming Ollama on every request
        now = time.time()
        if self._llm_available_cache is not None and (now - self._last_check) < 30:
            return self._llm_available_cache

        try:
            req = urllib.request.Request(
                f"{self.ollama_url}/api/tags", method="GET",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2.0) as r:
                ok = r.status == 200
        except Exception:
            ok = False
        self._llm_available_cache = ok
        self._last_check = now
        if not ok:
            logger.debug("Classifier LLM at %s unreachable", self.ollama_url)
        return ok

    def _llm_based(
        self, text: str, entity_text: str, entity_type: str,
        start: int, end: int,
        timeout_override: float = 0.0,
    ) -> Optional[ClassifierResult]:
        effective_timeout = timeout_override if timeout_override > 0 else _get_ollama_timeout()
        # Extract a wider context window for the LLM
        window_before = max(0, start - 120)
        window_after = min(len(text), end + 120)
        snippet = text[window_before:window_after]

        prompt = (
            "You are a PII classification expert. Decide whether the entity below is "
            "PERSONAL IDENTIFYING INFORMATION (PII) — meaning it identifies or could "
            "identify a SPECIFIC REAL INDIVIDUAL in this context.\n\n"
            "KEY RULES:\n"
            "- PII: names/addresses/phones/emails TIED TO a specific person (patient, "
            "customer, employee, legal party)\n"
            "- NOT PII: generic places in queries/news/travel ('weather in Calgary'), "
            "organization names, document dates, product names, common phrases\n"
            "- Context decides: 'New York' in a shipping address = PII; in 'restaurants "
            "in New York' = NOT PII\n"
            "- Capitalized common phrases like 'Billing card', 'Receipt attached', "
            "'Callback requested' are NOT person names\n\n"
            f"Entity: \"{entity_text}\"\n"
            f"Context: \"{snippet}\"\n\n"
            "Reply with ONLY valid JSON: "
            '{"is_pii": true|false, "reason": "one short sentence"}'
        )

        payload = {
            "model": _get_ollama_model(),
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": _get_ollama_keep_alive(),
            "options": {"temperature": 0.0, "num_predict": 120},
        }
        body = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.ollama_url}/api/generate",
                data=body, method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=effective_timeout) as r:
                data = json.loads(r.read())
        except (TimeoutError, OSError) as e:
            # Timeout — Ollama is alive but model is busy/slow.
            logger.warning("LLM classifier call timed out (%.1fs): %s", effective_timeout, e)
            return None
        except urllib.error.URLError as e:
            # Connection refused — Ollama is actually down.
            logger.warning("LLM classifier unreachable: %s", e)
            self._llm_available_cache = False
            return None
        except Exception as e:
            logger.warning("LLM classifier call failed: %s", e)
            return None

        raw = (data.get("response") or "").strip()
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            # Model returned non-JSON — try to coax out yes/no
            lower = raw.lower()
            if '"is_pii": true' in lower or '"is_pii":true' in lower:
                return ClassifierResult(
                    is_pii=True, confidence=0.7,
                    method=ClassifierMethod.LLM,
                    reason="LLM said yes (non-JSON recovered)",
                )
            if '"is_pii": false' in lower or '"is_pii":false' in lower:
                return ClassifierResult(
                    is_pii=False, confidence=0.7,
                    method=ClassifierMethod.LLM,
                    reason="LLM said no (non-JSON recovered)",
                )
            logger.debug("LLM returned unparseable response: %s", raw[:200])
            return None

        is_pii = bool(parsed.get("is_pii", True))
        reason = str(parsed.get("reason", ""))[:200]
        return ClassifierResult(
            is_pii=is_pii,
            confidence=0.85,
            method=ClassifierMethod.LLM,
            reason=f"LLM: {reason}" if reason else "LLM classification",
        )
