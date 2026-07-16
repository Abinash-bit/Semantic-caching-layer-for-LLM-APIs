"""Cache partitioning and key strategy.

The core invariant of the whole system lives here: a cached response may only be
served to a request that shares the *exact* partition signature
``(provider+model, system-prompt hash, temperature, max_tokens)``.

We encode that signature into a single stable ``partition_tag``. Vector
similarity search is always filtered by this tag, so a semantically similar
prompt sent to a different model, with a different system prompt, or with
different sampling parameters can never match — it lands in a different
partition.
"""

from __future__ import annotations

import hashlib

# Field separator that cannot appear inside the numeric/string fields we join.
_SEP = "\x1f"  # ASCII unit separator


def _canonical_number(value: float | int | None) -> str:
    """Render a numeric field canonically so 0.7 and 0.70 hash identically.

    ``None`` maps to a distinct sentinel so "unset" never collides with 0.
    """
    if value is None:
        return "none"
    # Normalize to float then strip trailing zeros for a stable representation.
    formatted = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return formatted if formatted else "0"


def partition_tag(
    provider: str,
    model: str,
    system_prompt: str | None,
    temperature: float | None,
    max_tokens: int | None,
) -> str:
    """Return a stable SHA-256 tag for a request's partition signature.

    Different providers, models, system prompts, temperatures, or max_tokens
    produce different tags. The system prompt is hashed as part of the canonical
    string, so its full text never needs to be stored to compare partitions.
    """
    canonical = _SEP.join(
        [
            (provider or "").strip().lower(),
            (model or "").strip().lower(),
            system_prompt or "",
            _canonical_number(temperature),
            _canonical_number(max_tokens),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def system_hash(system_prompt: str | None) -> str:
    """Return a stable SHA-256 hash of a system prompt (empty for none).

    Stored alongside each entry so a system-prompt change can invalidate every
    partition that used that prompt, regardless of model/params.
    """
    return hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()


def entry_key(tag: str, uuid: str) -> str:
    """Return the Redis key for a single cache entry.

    Format: ``cache:{tag}:{uuid}``. The shared ``cache:`` prefix lets the
    RedisVL index (and prefix-based invalidation) find every entry.
    """
    return f"cache:{tag}:{uuid}"
