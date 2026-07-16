"""Proxy orchestration: cache-check -> serve-or-forward -> save.

This is the request lifecycle in one place, independent of FastAPI so it can be
unit-tested directly:

    lookup(cache)
      hit  -> return cached response  (X-Cache: HIT)
      miss -> forward to provider
                success + cacheable -> save, then return  (X-Cache: MISS)
                error               -> propagate, never cache
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app import metrics
from app.cache.engine import CacheEngine
from app.cache.policy import NO_CACHE
from app.models import ChatCompletionRequest
from app.providers.base import (
    Provider,
    assemble_from_chunks,
    make_chunk,
    new_completion_id,
)

# finish_reasons that represent a complete, cacheable generation.
_CACHEABLE_FINISH_REASONS = {"stop", "length", "tool_calls", "function_call"}


@dataclass
class ProxyResult:
    """Outcome of handling a request, including cache metadata for headers."""

    response: dict[str, Any]
    cache_status: str  # "HIT" or "MISS"
    similarity: float | None = None


def is_cacheable(response: dict[str, Any]) -> bool:
    """True only for complete, successful responses.

    Requires at least one choice whose ``finish_reason`` indicates a finished
    generation. Missing/None finish_reason (e.g. truncated or streamed-partial)
    is treated as not cacheable.
    """
    choices = response.get("choices")
    if not choices:
        return False
    for choice in choices:
        if choice.get("finish_reason") not in _CACHEABLE_FINISH_REASONS:
            return False
    return True


async def handle_chat_completion(
    request: ChatCompletionRequest,
    engine: CacheEngine,
    provider: Provider,
    ttl_seconds: int | None = None,
    threshold: float | None = None,
) -> ProxyResult:
    """Serve a chat completion from cache when possible, else forward and save."""
    start = time.perf_counter()

    # NO_CACHE: never read or write the cache — always forward fresh.
    if ttl_seconds == NO_CACHE:
        response = await provider.complete(request)
        metrics.observe_request("bypass", request.model, time.perf_counter() - start)
        return ProxyResult(response=response, cache_status="BYPASS", similarity=None)

    cached = await engine.lookup(request, threshold=threshold)
    if cached is not None:
        metrics.observe_request("hit", request.model, time.perf_counter() - start)
        metrics.record_cost_savings(request.model, cached.response)
        return ProxyResult(
            response=cached.response,
            cache_status="HIT",
            similarity=cached.similarity,
        )

    # Miss: forward upstream. Errors propagate (ProviderError) and are not cached.
    response = await provider.complete(request)

    # Only cache complete, successful responses.
    if is_cacheable(response):
        await engine.save(request, response, ttl_seconds=ttl_seconds)

    metrics.observe_request("miss", request.model, time.perf_counter() - start)
    return ProxyResult(response=response, cache_status="MISS", similarity=None)


# --- Streaming path -----------------------------------------------------------

def _sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk)}\n\n"


_DONE = "data: [DONE]\n\n"


async def handle_chat_completion_streaming(
    request: ChatCompletionRequest,
    engine: CacheEngine,
    provider: Provider,
    ttl_seconds: int | None = None,
    threshold: float | None = None,
) -> tuple[str, float | None, AsyncIterator[str]]:
    """Prepare an SSE stream for a chat completion.

    Returns ``(cache_status, similarity, sse_generator)``. The hit/miss decision
    is made eagerly (via ``lookup``) so the ``X-Cache`` header can be set before
    streaming begins; the returned async generator produces the SSE body.
    """
    # For streaming, latency is recorded up to the hit/miss decision (time to
    # first byte); the generation itself streams out afterwards.
    start = time.perf_counter()

    # NO_CACHE: stream straight from the provider, never read or write cache.
    if ttl_seconds == NO_CACHE:
        metrics.observe_request("bypass", request.model, time.perf_counter() - start)
        return "BYPASS", None, _forward_stream_no_cache(request, provider)

    cached = await engine.lookup(request, threshold=threshold)
    if cached is not None:
        metrics.observe_request("hit", request.model, time.perf_counter() - start)
        metrics.record_cost_savings(request.model, cached.response)
        return "HIT", cached.similarity, _replay_stream(cached.response)

    metrics.observe_request("miss", request.model, time.perf_counter() - start)
    return "MISS", None, _forward_and_cache_stream(
        request, engine, provider, ttl_seconds
    )


async def _forward_stream_no_cache(
    request: ChatCompletionRequest, provider: Provider
) -> AsyncIterator[str]:
    """Stream from the provider without ever touching the cache (NO_CACHE)."""
    try:
        async for chunk in provider.stream(request):
            yield _sse(chunk)
    except Exception as exc:
        yield _sse({"error": {"message": f"upstream stream error: {exc}"}})
        return
    yield _DONE


async def _replay_stream(response: dict[str, Any]) -> AsyncIterator[str]:
    """Replay a cached response as an SSE stream so hits still 'stream'."""
    model = response.get("model")
    cid = response.get("id") or new_completion_id()
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message", {})
    content = message.get("content", "")
    finish = choice.get("finish_reason", "stop")

    yield _sse(make_chunk(cid, model, role="assistant", content=content))
    yield _sse(make_chunk(cid, model, finish_reason=finish))
    yield _DONE


async def _forward_and_cache_stream(
    request: ChatCompletionRequest,
    engine: CacheEngine,
    provider: Provider,
    ttl_seconds: int | None,
) -> AsyncIterator[str]:
    """Stream a miss from the provider, buffering to cache only on clean finish.

    Chunks are forwarded to the client as they arrive. The assembled response is
    saved **only** if the stream completed without error AND produced a complete
    generation (a valid ``finish_reason``). Any interruption -> no cache write.
    """
    chunks: list[dict[str, Any]] = []
    interrupted = False
    try:
        async for chunk in provider.stream(request):
            chunks.append(chunk)
            yield _sse(chunk)
    except Exception as exc:  # upstream/network error mid-stream
        interrupted = True
        yield _sse({"error": {"message": f"upstream stream error: {exc}"}})

    if not interrupted:
        response = assemble_from_chunks(chunks)
        if is_cacheable(response):
            await engine.save(request, response, ttl_seconds=ttl_seconds)
        yield _DONE
