"""Vector storage layer backed by Redis Stack + RedisVL.

``CacheStore`` owns a single RedisVL search index (prefix ``cache:``) holding one
hash per cached response. Each entry carries a normalized 1536-dim embedding plus
the metadata needed to serve and manage it.

Partition invariant (enforced here): every vector search is filtered by the
entry's ``tag`` field, so a KNN query can only ever return neighbours from the
*same* partition. Cross-partition matches are structurally impossible — there is
no code path that queries vectors without a tag filter.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import redis.asyncio as aioredis
from redisvl.index import AsyncSearchIndex
from redisvl.query import FilterQuery, VectorQuery
from redisvl.query.filter import Tag
from redisvl.redis.utils import array_to_buffer
from redisvl.schema import IndexSchema

from app.cache.keys import entry_key
from app.config import settings

VECTOR_DIM = 1536
VECTOR_FIELD = "vector"
KEY_PREFIX = "cache"
_DTYPE = "float32"

# Redis list holding recent lookup events for replay-based threshold tuning.
EVENTS_KEY = "cache:events"

# Fields returned from a vector search (the raw embedding is never returned).
_RETURN_FIELDS = [
    "tag",
    "prompt_text",
    "response_json",
    "created_at",
    "hit_count",
]


def _build_schema(index_name: str) -> IndexSchema:
    return IndexSchema.from_dict(
        {
            "index": {
                "name": index_name,
                "prefix": KEY_PREFIX,
                "key_separator": ":",
                "storage_type": "hash",
            },
            "fields": [
                {"name": "tag", "type": "tag"},
                # model + system_hash enable cross-partition invalidation
                # (a model upgrade or a system-prompt change) without needing to
                # reverse the opaque partition tag.
                {"name": "model", "type": "tag"},
                {"name": "system_hash", "type": "tag"},
                {"name": "prompt_text", "type": "text"},
                {"name": "response_json", "type": "text"},
                {"name": "created_at", "type": "numeric"},
                {"name": "hit_count", "type": "numeric"},
                {
                    "name": VECTOR_FIELD,
                    "type": "vector",
                    "attrs": {
                        "dims": VECTOR_DIM,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": _DTYPE,
                    },
                },
            ],
        }
    )


class CacheStore:
    """Async wrapper around a RedisVL vector index for cached LLM responses."""

    def __init__(
        self,
        redis_url: str | None = None,
        index_name: str | None = None,
    ) -> None:
        self.redis_url = redis_url or settings.redis_url
        self.index_name = index_name or settings.cache_index_name
        self.index = AsyncSearchIndex(
            schema=_build_schema(self.index_name),
            redis_url=self.redis_url,
        )
        # Separate raw client for direct ops (hit counter, TTL reads, scans).
        self._redis = aioredis.from_url(self.redis_url, decode_responses=True)

    async def connect(self) -> None:
        """Create the index if it does not already exist (idempotent)."""
        await self.index.create(overwrite=False)

    async def close(self) -> None:
        await self._redis.aclose()
        await self.index.disconnect()

    async def store(
        self,
        embedding: list[float],
        tag: str,
        prompt_text: str,
        response_json: dict[str, Any] | str,
        ttl_seconds: int | None = None,
        model: str = "",
        system_hash: str = "",
    ) -> str:
        """Write a cache entry and return its Redis key (the entry id).

        ``ttl_seconds`` (when > 0) is applied as a Redis key expiry so entries
        drop out of the index automatically once stale. ``model`` and
        ``system_hash`` are stored as tags for cross-partition invalidation.
        """
        entry_id = uuid.uuid4().hex
        key = entry_key(tag, entry_id)
        payload = (
            response_json
            if isinstance(response_json, str)
            else json.dumps(response_json)
        )
        record = {
            "tag": tag,
            "model": model,
            "system_hash": system_hash,
            "prompt_text": prompt_text,
            "response_json": payload,
            "created_at": int(time.time()),
            "hit_count": 0,
            VECTOR_FIELD: array_to_buffer(embedding, dtype=_DTYPE),
        }
        ttl = ttl_seconds if (ttl_seconds and ttl_seconds > 0) else None
        await self.index.load([record], keys=[key], ttl=ttl)
        return key

    async def search_best(
        self,
        embedding: list[float],
        tag: str,
    ) -> dict[str, Any] | None:
        """Return the nearest neighbour *within a partition*, ignoring threshold.

        Returns the top entry with its cosine ``similarity`` (``1 - distance``),
        or ``None`` if the partition is empty. The search is always filtered by
        ``tag`` — the partition invariant. Callers apply the threshold; exposing
        the raw best-neighbour similarity is what lets us log near-misses and
        replay them in the tuner.
        """
        query = VectorQuery(
            vector=embedding,
            vector_field_name=VECTOR_FIELD,
            return_fields=_RETURN_FIELDS,
            filter_expression=Tag("tag") == tag,
            num_results=1,
            return_score=True,
            dtype=_DTYPE,
        )
        results = await self.index.query(query)
        if not results:
            return None

        top = results[0]
        similarity = 1.0 - float(top["vector_distance"])
        return {
            "entry_id": top["id"],
            "similarity": similarity,
            "tag": top.get("tag"),
            "prompt_text": top.get("prompt_text"),
            "response_json": _maybe_json(top.get("response_json")),
            "created_at": _maybe_int(top.get("created_at")),
            "hit_count": _maybe_int(top.get("hit_count")),
        }

    async def search(
        self,
        embedding: list[float],
        tag: str,
        threshold: float,
    ) -> dict[str, Any] | None:
        """KNN=1 search that returns the match only if it meets ``threshold``."""
        best = await self.search_best(embedding, tag)
        if best is None or best["similarity"] < threshold:
            return None
        return best

    async def increment_hit(self, entry_id: str) -> int:
        """Atomically increment an entry's hit counter; returns the new value."""
        return int(await self._redis.hincrby(entry_id, "hit_count", 1))

    async def delete_by_tag(self, tag: str) -> int:
        """Delete every entry in a partition; returns the count deleted.

        Trigger: a targeted flush of one exact signature. Entries share the
        ``cache:{tag}:`` key prefix, so a scoped SCAN cleanly targets exactly one
        partition and nothing else.
        """
        return await self.delete_by_prefix(f"{KEY_PREFIX}:{tag}:")

    async def delete_by_model(self, model: str) -> int:
        """Delete every entry for a model, across all system prompts / params.

        Trigger: invalidate a model when it is upgraded/retired so stale answers
        from the old model are not served under the new one.
        """
        return await self._delete_by_filter(Tag("model") == model)

    async def delete_by_system(self, system_hash: str) -> int:
        """Delete every entry produced under a given system-prompt hash.

        Trigger: invalidate a system-prompt hash when that feature's prompt
        changes, since prior responses no longer reflect the new instructions.
        """
        return await self._delete_by_filter(Tag("system_hash") == system_hash)

    async def delete_by_prefix(self, prefix: str) -> int:
        """Delete every key matching ``{prefix}*``; returns the count deleted."""
        deleted = 0
        async for key in self._redis.scan_iter(match=f"{prefix}*", count=200):
            deleted += await self._redis.delete(key)
        return deleted

    async def _delete_by_filter(self, filter_expression) -> int:
        """Delete all entries matching a tag filter, in batches; returns count.

        Deleted keys leave the index, so re-querying naturally advances to the
        next batch until nothing remains.
        """
        total = 0
        while True:
            query = FilterQuery(
                filter_expression=filter_expression,
                return_fields=["tag"],
                num_results=500,
            )
            results = await self.index.query(query)
            if not results:
                break
            keys = [r["id"] for r in results]
            total += await self._redis.delete(*keys)
        return total

    async def stats(self) -> dict[str, Any]:
        """Return index/document counts and basic index info."""
        info = await self.index.info()
        return {
            "index_name": self.index_name,
            "num_docs": int(info.get("num_docs", 0)),
            "num_records": int(info.get("num_records", info.get("num_docs", 0))),
            "indexing": info.get("indexing", 0),
        }

    async def log_event(self, event: dict[str, Any]) -> None:
        """Append a lookup event to the capped ``cache:events`` list.

        Newest first (LPUSH), trimmed to ``settings.events_max`` so it stays
        lightweight. Best-effort: logging never breaks a lookup.
        """
        try:
            await self._redis.lpush(EVENTS_KEY, json.dumps(event))
            await self._redis.ltrim(EVENTS_KEY, 0, settings.events_max - 1)
        except Exception:
            pass

    async def get_events(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return recent lookup events (newest first), up to ``limit``."""
        n = limit or settings.events_max
        raw = await self._redis.lrange(EVENTS_KEY, 0, n - 1)
        events: list[dict[str, Any]] = []
        for item in raw:
            try:
                events.append(json.loads(item))
            except (TypeError, ValueError):
                continue
        return events

    async def get_ttl(self, entry_id: str) -> int:
        """Return the remaining TTL (seconds) for an entry key.

        -1 means no expiry set, -2 means the key does not exist.
        """
        return int(await self._redis.ttl(entry_id))


def _maybe_json(value: Any) -> Any:
    if not value:
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _maybe_int(value: Any) -> Any:
    try:
        return int(value)
    except (TypeError, ValueError):
        return value
