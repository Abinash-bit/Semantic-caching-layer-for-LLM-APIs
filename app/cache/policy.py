"""TTL policy: classify how long a response should be cached.

The classifier is intentionally simple and *config-driven* — all tiers and
keyword lists live in ``app.config.Settings`` so they can be tuned without code
changes. Precedence when classifying a prompt:

    1. NO_CACHE keywords   -> never cache (always forward fresh)
    2. time-sensitive      -> short TTL
    3. a 20xx year mention -> short TTL
    4. definitional        -> long TTL
    5. otherwise           -> default TTL

Per-request overrides (an ``X-Cache-TTL`` header or a ``cache_ttl`` body field)
take precedence over the classifier; see ``resolve_ttl``.
"""

from __future__ import annotations

import re

from app.config import settings

# Sentinel meaning "do not cache this request at all".
NO_CACHE = -1

# Matches a 20xx year (e.g. 2025, 2026) as a time-sensitivity signal.
_YEAR_RE = re.compile(r"\b20\d{2}\b")

# Strings that indicate an explicit "no cache" override in a header/field.
_NO_CACHE_TOKENS = {"no-cache", "no_cache", "nocache", "none", "never", "off"}


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(kw in text for kw in keywords)


def classify_ttl(prompt_text: str | None) -> int:
    """Return a TTL (seconds) for a prompt, or ``NO_CACHE``.

    See module docstring for precedence. Empty prompts get the default TTL.
    """
    text = (prompt_text or "").lower()
    if not text:
        return settings.default_ttl_seconds

    if _contains_any(text, settings.no_cache_keywords):
        return NO_CACHE
    if _contains_any(text, settings.short_ttl_keywords) or _YEAR_RE.search(text):
        return settings.ttl_short_seconds
    if _contains_any(text, settings.long_ttl_keywords):
        return settings.ttl_long_seconds
    return settings.default_ttl_seconds


def parse_ttl_value(value: object) -> int | None:
    """Parse a TTL override from a header/body value.

    Returns an int TTL, ``NO_CACHE``, or ``None`` if nothing usable was given.
    Non-positive numbers and the "no-cache" tokens map to ``NO_CACHE``.
    """
    if value is None:
        return None
    if isinstance(value, bool):  # guard: bool is a subclass of int
        return None
    if isinstance(value, (int, float)):
        iv = int(value)
        return NO_CACHE if iv <= 0 else iv
    if isinstance(value, str):
        v = value.strip().lower()
        if not v:
            return None
        if v in _NO_CACHE_TOKENS:
            return NO_CACHE
        try:
            iv = int(v)
        except ValueError:
            return None
        return NO_CACHE if iv <= 0 else iv
    return None


def resolve_ttl(prompt_text: str | None, override: int | None = None) -> int:
    """Resolve the effective TTL: override wins, else classify the prompt.

    ``override`` should already be parsed via :func:`parse_ttl_value` (it may be
    a positive int or ``NO_CACHE``).
    """
    if override is not None:
        return override
    return classify_ttl(prompt_text)


# --- Adaptive similarity thresholds (Day 8) -----------------------------------
#
# Different kinds of requests tolerate different amounts of paraphrase before a
# cached answer stops being "correct enough":
#   * classification  -> answers are short and low-variance, so a looser
#                        threshold safely raises the hit rate;
#   * creative         -> output is expected to vary, so only a near-exact match
#                        should be served;
#   * default          -> the general-purpose middle ground.
# All tiers and keyword lists are config-driven.

REQUEST_TYPE_DEFAULT = "default"
REQUEST_TYPE_CLASSIFICATION = "classification"
REQUEST_TYPE_CREATIVE = "creative"


def classify_request_type(prompt_text: str | None) -> str:
    """Classify a prompt into a request type for threshold selection."""
    text = (prompt_text or "").lower()
    if not text:
        return REQUEST_TYPE_DEFAULT
    if _contains_any(text, settings.creative_keywords):
        return REQUEST_TYPE_CREATIVE
    if _contains_any(text, settings.classification_keywords):
        return REQUEST_TYPE_CLASSIFICATION
    return REQUEST_TYPE_DEFAULT


def threshold_for_type(request_type: str) -> float:
    if request_type == REQUEST_TYPE_CREATIVE:
        return settings.threshold_creative
    if request_type == REQUEST_TYPE_CLASSIFICATION:
        return settings.threshold_classification
    return settings.threshold_default


def resolve_threshold(prompt_text: str | None, override: float | None = None) -> float:
    """Resolve the effective similarity threshold: override wins, else adaptive."""
    if override is not None:
        return override
    return threshold_for_type(classify_request_type(prompt_text))
