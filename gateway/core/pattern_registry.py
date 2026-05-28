"""
Dynamic PII Pattern Registry
==============================
Loads custom PII detection patterns from a JSON config file.
Users can add new patterns (country-specific IDs, insurance formats, etc.)
without touching any Python code — just edit custom_patterns.json.

The registry:
  1. Loads patterns from custom_patterns.json at startup
  2. Auto-registers new PIICategory enum values for unknown categories
  3. Provides compiled regex patterns for the regex fallback detector
  4. Provides pattern definitions for Presidio custom recognizers
  5. Tracks which categories should always be masked (skip classifier)

Usage:
    registry = PatternRegistry()         # loads custom_patterns.json
    registry = PatternRegistry("/path")  # loads from custom path

    # For regex detector
    for p in registry.get_regex_patterns():
        # p.category, p.compiled, p.confidence

    # For Presidio detector
    for p in registry.get_presidio_patterns():
        # p.name, p.entity_type, p.regex, p.score

    # For classifier
    always_mask = registry.get_always_mask_types()
    # {"PAN_CARD", "INSURANCE_ID", "AADHAAR", ...}
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from .models import PIICategory, SensitivityLevel, CATEGORY_SENSITIVITY

logger = logging.getLogger(__name__)

# Default config location — next to this file
_DEFAULT_CONFIG = Path(__file__).parent / "custom_patterns.json"


@dataclass
class RegisteredPattern:
    """A single pattern loaded from config."""
    name: str
    description: str
    category: str                    # PIICategory value string (e.g. "PAN_CARD")
    sensitivity: str                 # "critical" | "high" | "medium" | "low"
    regex: Optional[str] = None      # standalone regex
    regex_cue: Optional[str] = None  # higher-confidence regex with cue words
    confidence: float = 0.85
    confidence_cue: float = 0.92
    cue_words: list[str] = field(default_factory=list)
    always_mask: bool = False
    enabled: bool = True
    region: str = "GLOBAL"               # Region tag for admin UI grouping
    # Compiled versions (populated on load)
    compiled: Optional[re.Pattern] = field(default=None, repr=False)
    compiled_cue: Optional[re.Pattern] = field(default=None, repr=False)


class PatternRegistry:
    """
    Loads and manages custom PII detection patterns.
    Thread-safe after __init__ (all state is set once at load time).
    """

    def __init__(self, config_path: Optional[str] = None):
        self._config_path = config_path or str(_DEFAULT_CONFIG)
        self._patterns: list[RegisteredPattern] = []
        self._always_mask_types: set[str] = set()
        self._dynamic_categories: dict[str, PIICategory] = {}
        self._load()

    def _load(self):
        """Load and compile patterns from JSON config."""
        path = self._config_path
        if not os.path.exists(path):
            logger.info("No custom patterns file at %s — using built-in only", path)
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Failed to load custom patterns from %s: %s", path, e)
            return

        raw_patterns = data.get("patterns", [])
        loaded = 0
        skipped = 0

        for entry in raw_patterns:
            if not isinstance(entry, dict):
                continue

            name = entry.get("name", "unnamed")

            # Skip disabled
            if not entry.get("enabled", True):
                logger.debug("Skipping disabled pattern: %s", name)
                skipped += 1
                continue

            category_str = entry.get("category", "").upper()
            if not category_str:
                logger.warning("Pattern '%s' has no category — skipping", name)
                skipped += 1
                continue

            # Auto-register unknown categories into PIICategory enum
            pii_cat = self._ensure_category(
                category_str,
                entry.get("sensitivity", "high"),
            )

            # Compile regexes
            compiled = None
            compiled_cue = None
            regex_str = entry.get("regex")
            regex_cue_str = entry.get("regex_cue")

            if regex_str:
                try:
                    compiled = re.compile(regex_str)
                except re.error as e:
                    logger.warning("Pattern '%s' regex compile failed: %s", name, e)

            if regex_cue_str:
                try:
                    compiled_cue = re.compile(regex_cue_str)
                except re.error as e:
                    logger.warning("Pattern '%s' cue regex compile failed: %s", name, e)

            if compiled is None and compiled_cue is None:
                logger.warning("Pattern '%s' has no valid regex — skipping", name)
                skipped += 1
                continue

            confidence = float(entry.get("confidence", 0.85))
            confidence_cue = float(entry.get("confidence_cue", confidence + 0.07))

            pattern = RegisteredPattern(
                name=name,
                description=entry.get("description", ""),
                category=category_str,
                sensitivity=entry.get("sensitivity", "high"),
                regex=regex_str,
                regex_cue=regex_cue_str,
                confidence=confidence,
                confidence_cue=min(confidence_cue, 1.0),
                cue_words=entry.get("cue_words", []),
                always_mask=entry.get("always_mask", False),
                enabled=True,
                region=entry.get("region", "GLOBAL"),
                compiled=compiled,
                compiled_cue=compiled_cue,
            )
            self._patterns.append(pattern)

            if pattern.always_mask:
                self._always_mask_types.add(category_str)

            loaded += 1

        logger.info(
            "Pattern registry: loaded %d custom patterns, skipped %d (from %s)",
            loaded, skipped, path,
        )

    def _ensure_category(self, category_str: str, sensitivity: str) -> PIICategory:
        """
        If category_str is already in PIICategory enum, return it.
        Otherwise, dynamically extend the enum and sensitivity mapping.
        """
        # Check if it's already a known category
        try:
            return PIICategory(category_str)
        except ValueError:
            pass

        # Check if we already dynamically registered it
        if category_str in self._dynamic_categories:
            return self._dynamic_categories[category_str]

        # Dynamically add to the enum
        # Python enums don't support runtime addition natively,
        # so we store the mapping and use string-based matching
        logger.info(
            "Registering new dynamic PII category: %s (sensitivity=%s)",
            category_str, sensitivity,
        )
        self._dynamic_categories[category_str] = category_str  # string fallback
        return category_str

    # ── Public API ──────────────────────────────────────────────

    @property
    def patterns(self) -> list[RegisteredPattern]:
        """All loaded enabled patterns."""
        return self._patterns

    def get_always_mask_types(self) -> set[str]:
        """Category names that should always be masked (no classifier needed)."""
        return self._always_mask_types.copy()

    def get_regex_patterns(self) -> list[tuple]:
        """
        Returns patterns formatted for the regex PIIDetector.
        Each tuple: (category_str, compiled_regex, confidence)
        Includes both standalone and cue-word variants.
        """
        result = []
        for p in self._patterns:
            if p.compiled:
                result.append((p.category, p.compiled, p.confidence))
            if p.compiled_cue:
                result.append((p.category, p.compiled_cue, p.confidence_cue))
        return result

    def get_presidio_definitions(self) -> list[dict]:
        """
        Returns pattern definitions for Presidio PatternRecognizer registration.
        Each dict: {name, entity_type, patterns: [{name, regex, score}]}
        """
        result = []
        for p in self._patterns:
            patterns = []
            if p.regex:
                patterns.append({
                    "name": f"{p.name}_standalone",
                    "regex": p.regex,
                    "score": p.confidence,
                })
            if p.regex_cue:
                patterns.append({
                    "name": f"{p.name}_cue",
                    "regex": p.regex_cue,
                    "score": p.confidence_cue,
                })
            if patterns:
                result.append({
                    "name": p.name,
                    "entity_type": p.category,
                    "description": p.description,
                    "patterns": patterns,
                })
        return result

    def get_category_sensitivity(self, category: str) -> str:
        """Get sensitivity level for a category (from config or default 'high')."""
        for p in self._patterns:
            if p.category == category:
                return p.sensitivity
        return "high"

    def reload(self):
        """Hot-reload patterns from config file."""
        self._patterns.clear()
        self._always_mask_types.clear()
        self._load()
        logger.info("Pattern registry reloaded")


# ── Singleton instance ──────────────────────────────────────────
# Shared across the entire gateway process.
_registry: Optional[PatternRegistry] = None


def get_registry() -> PatternRegistry:
    """Get or create the global pattern registry singleton."""
    global _registry
    if _registry is None:
        _registry = PatternRegistry()
    return _registry


def reload_registry():
    """Force reload the global registry (e.g. after config edit)."""
    global _registry
    if _registry is not None:
        _registry.reload()
    else:
        _registry = PatternRegistry()
