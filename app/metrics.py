"""Prometheus instrumentation for the semantic cache proxy.

All series live on a dedicated :class:`CollectorRegistry` so the exposition is
self-contained and predictable in tests. Counters are declared *without* the
``_total`` suffix — ``prometheus_client`` appends it automatically, so e.g.
``Counter("cache_requests", ...)`` is exposed as ``cache_requests_total``.

Exposed series:
  * ``cache_requests_total{result,model}``   — lookups by outcome + model
  * ``cache_latency_seconds{result}``        — handling latency, hit vs miss
  * ``cache_cost_savings_usd_total``         — USD saved by serving cache hits
  * ``cache_size``                           — entries currently in the index
  * ``cache_evictions_total``                — entries expired via TTL
  * ``similarity_score{result}``             — best-neighbour similarity/lookup
"""

from __future__ import annotations

from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.config import settings

CONTENT_TYPE = CONTENT_TYPE_LATEST

# Self-contained registry (keeps the default global registry out of our output).
REGISTRY = CollectorRegistry()

_LATENCY_BUCKETS = (
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
)
# Cosine similarities cluster high; bucket finely near the decision boundary.
_SIMILARITY_BUCKETS = (
    0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.0,
)

cache_requests_total = Counter(
    "cache_requests",
    "Total cache lookups by result and model.",
    ["result", "model"],
    registry=REGISTRY,
)
cache_latency_seconds = Histogram(
    "cache_latency_seconds",
    "Request handling latency in seconds, labelled by result.",
    ["result"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
cache_cost_savings_usd = Counter(
    "cache_cost_savings_usd",
    "Estimated cumulative USD saved by serving responses from cache.",
    registry=REGISTRY,
)
cache_size = Gauge(
    "cache_size",
    "Number of cached entries currently held in the index.",
    registry=REGISTRY,
)
cache_evictions_total = Counter(
    "cache_evictions",
    "Cache entries removed via TTL expiry (from Redis expired_keys).",
    registry=REGISTRY,
)
similarity_score = Histogram(
    "similarity_score",
    "Best-neighbour cosine similarity observed per lookup, labelled by result.",
    ["result"],
    buckets=_SIMILARITY_BUCKETS,
    registry=REGISTRY,
)


# --- request-level helpers ----------------------------------------------------

def observe_request(result: str, model: str | None, latency_seconds: float) -> None:
    """Record one lookup outcome: bump the counter and the latency histogram."""
    label_model = model or "unknown"
    cache_requests_total.labels(result=result, model=label_model).inc()
    cache_latency_seconds.labels(result=result).observe(max(latency_seconds, 0.0))


def observe_similarity(result: str, similarity: float | None) -> None:
    """Record the best-neighbour similarity for a lookup (hit or near-miss)."""
    if similarity is None:
        return
    similarity_score.labels(result=result).observe(float(similarity))


# --- cost model ---------------------------------------------------------------

def price_for_model(model: str | None) -> dict[str, float]:
    """Return the {input, output} per-1M-token price for a model (prefix match)."""
    name = (model or "").lower()
    best_key: str | None = None
    for key in settings.model_prices:
        if name.startswith(key) and (best_key is None or len(key) > len(best_key)):
            best_key = key
    if best_key is None:
        return settings.default_model_price
    return settings.model_prices[best_key]


def estimate_cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    """USD cost of a completion given its token counts and the model price."""
    price = price_for_model(model)
    return (
        prompt_tokens / 1_000_000 * price.get("input", 0.0)
        + completion_tokens / 1_000_000 * price.get("output", 0.0)
    )


def record_cost_savings(model: str | None, response: dict[str, Any] | None) -> float:
    """On a hit, count the money we *didn't* spend re-generating the response.

    Uses the cached response's ``usage`` token counts. Returns the amount added
    (0.0 if usage is missing).
    """
    usage = (response or {}).get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    cost = estimate_cost(model, prompt_tokens, completion_tokens)
    if cost > 0:
        cache_cost_savings_usd.inc(cost)
    return cost


# --- store-derived gauges -----------------------------------------------------

# Redis' expired_keys is monotonic per instance lifetime; we track the delta so
# cache_evictions_total keeps proper counter semantics across scrapes.
_last_expired_keys: dict[str, int | None] = {"value": None}


async def refresh_store_gauges(store: Any) -> None:
    """Refresh cache_size and evictions from the store; best-effort."""
    try:
        stats = await store.stats()
        cache_size.set(float(stats.get("num_docs", 0)))
    except Exception:
        pass

    try:
        info = await store._redis.info("stats")
        expired = int(info.get("expired_keys", 0))
        prev = _last_expired_keys["value"]
        if prev is not None and expired > prev:
            cache_evictions_total.inc(expired - prev)
        _last_expired_keys["value"] = expired
    except Exception:
        pass


def render() -> bytes:
    """Return the Prometheus text exposition for our registry."""
    return generate_latest(REGISTRY)
