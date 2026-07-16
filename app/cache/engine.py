"""The cache "brain": ties embeddings + vector store into lookup/save.

This is a pure library-level component — no HTTP. The proxy (Day 4) will call
``lookup`` before forwarding a request and ``save`` after a successful upstream
response.

Partition invariant: both ``lookup`` and ``save`` derive the same partition tag
from ``(provider+model, system-prompt, temperature, max_tokens)``. A lookup can
only ever match an entry saved under an identical signature, because the tag is
part of the vector search filter (enforced in ``CacheStore.search``).
"""

from __future__ import annotations

import time
from typing import Any

from app import metrics
from app.cache.keys import partition_tag, system_hash
from app.cache.policy import classify_request_type, resolve_threshold
from app.cache.store import CacheStore
from app.config import settings
from app.embeddings import EmbeddingClient
from app.models import CacheResult, ChatCompletionRequest


class CacheEngine:
    """Coordinates embedding a request and reading/writing the vector store."""

    def __init__(
        self,
        embedder: EmbeddingClient | None = None,
        store: CacheStore | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingClient()
        self.store = store or CacheStore()

    async def connect(self) -> None:
        await self.store.connect()

    async def close(self) -> None:
        await self.store.close()

    def _tag_for(self, request: ChatCompletionRequest) -> str:
        return partition_tag(
            provider=request.provider,
            model=request.model,
            system_prompt=request.system_prompt(),
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

    async def lookup(
        self,
        request: ChatCompletionRequest,
        threshold: float | None = None,
    ) -> CacheResult | None:
        """Return a cached response for a semantically-matching prior request.

        Builds the partition tag, embeds the user-facing prompt, and runs a
        tag-filtered KNN search. On a hit the entry's hit counter is incremented
        and a ``CacheResult`` (response + similarity + entry id) is returned;
        otherwise ``None``.
        """
        user_text = request.user_prompt()
        if not user_text:
            return None

        tag = self._tag_for(request)
        # Adaptive per-request-type threshold unless the caller overrides it.
        thr = resolve_threshold(user_text, override=threshold)
        embedding = await self.embedder.embed(user_text)

        best = await self.store.search_best(embedding, tag)
        similarity = best["similarity"] if best else None
        is_hit = best is not None and similarity >= thr

        # Record the best-neighbour similarity for hits and near-misses so the
        # similarity_score histogram reflects real lookup quality.
        metrics.observe_similarity("hit" if is_hit else "miss", similarity)

        # Log every lookup outcome (including near-misses) for tuner replay.
        await self.store.log_event(
            {
                "ts": int(time.time()),
                "prompt": user_text[:200],
                "tag": tag,
                "model": request.model,
                "request_type": classify_request_type(user_text),
                "threshold": thr,
                "similarity": similarity,
                "hit": is_hit,
                "entry_id": best["entry_id"] if best else None,
            }
        )

        if not is_hit:
            return None

        new_count = await self.store.increment_hit(best["entry_id"])
        return CacheResult(
            response=best["response_json"],
            similarity=similarity,
            entry_id=best["entry_id"],
            hit_count=new_count,
        )

    async def save(
        self,
        request: ChatCompletionRequest,
        response: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> str | None:
        """Embed the request's prompt and store the response under its partition.

        Returns the new entry id, or ``None`` if there is no user text to embed.
        """
        user_text = request.user_prompt()
        if not user_text:
            return None

        tag = self._tag_for(request)
        ttl = ttl_seconds if ttl_seconds is not None else settings.default_ttl_seconds
        embedding = await self.embedder.embed(user_text)

        return await self.store.store(
            embedding=embedding,
            tag=tag,
            prompt_text=user_text,
            response_json=response,
            ttl_seconds=ttl,
            model=request.model,
            system_hash=system_hash(request.system_prompt()),
        )
