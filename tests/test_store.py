"""Tests for CacheStore against a real local Redis Stack.

These tests require Redis Stack (with the search module) reachable at REDIS_URL.
If it isn't, the whole module is skipped with a clear message rather than failing.
Start one with:  docker run -d -p 6379:6379 redis/redis-stack:latest
"""

from __future__ import annotations

import uuid

import numpy as np
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.cache.keys import partition_tag
from app.cache.store import VECTOR_DIM, CacheStore
from app.config import settings


def _unit_vector(seed: int) -> list[float]:
    """A deterministic normalized 1536-dim vector."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=VECTOR_DIM).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


def _near_vector(base: list[float], noise: float, seed: int) -> list[float]:
    """A normalized vector close to ``base`` (small ``noise`` => high similarity)."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(base, dtype=np.float32)
    arr = arr + rng.normal(size=VECTOR_DIM).astype(np.float32) * noise
    arr /= np.linalg.norm(arr)
    return arr.tolist()


async def _redis_available() -> bool:
    try:
        client = aioredis.from_url(settings.redis_url)
        await client.ping()
        modules = await client.execute_command("MODULE", "LIST")
        await client.aclose()
        # Redis Stack ships the search module; plain Redis does not.
        flat = str(modules).lower()
        return "search" in flat or "ft" in flat
    except Exception:
        return False


@pytest_asyncio.fixture
async def store():
    if not await _redis_available():
        pytest.skip(
            "Redis Stack (with search module) not reachable at "
            f"{settings.redis_url}; skipping vector store tests."
        )
    # Unique index name per test run to avoid collisions/leftovers.
    s = CacheStore(index_name=f"test_semantic_cache_{uuid.uuid4().hex[:8]}")
    await s.connect()
    try:
        yield s
    finally:
        # Clean up: drop the index and its documents.
        try:
            await s.index.delete(drop=True)
        except Exception:
            pass
        await s.close()


@pytest.mark.asyncio
async def test_tag_isolation_search_never_crosses_partitions(store):
    tag_a = partition_tag("openai", "gpt-4o-mini", "sys-A", 0.0, 256)
    tag_b = partition_tag("openai", "gpt-4o-mini", "sys-B", 0.0, 256)

    vec = _unit_vector(1)
    # Store the SAME vector under two different tags.
    await store.store(vec, tag_a, "prompt A", {"answer": "A"}, ttl_seconds=3600)
    await store.store(vec, tag_b, "prompt B", {"answer": "B"}, ttl_seconds=3600)

    # Searching within tag A returns A's entry, never B's.
    hit = await store.search(vec, tag_a, threshold=0.9)
    assert hit is not None
    assert hit["response_json"] == {"answer": "A"}
    assert hit["tag"] == tag_a


@pytest.mark.asyncio
async def test_above_threshold_match_returns_entry(store):
    tag = partition_tag("openai", "gpt-4o-mini", "sys", 0.2, 512)
    base = _unit_vector(2)
    await store.store(base, tag, "What is Python?", {"answer": "lang"}, 3600)

    # A very close vector -> high similarity -> hit.
    probe = _near_vector(base, noise=0.01, seed=99)
    hit = await store.search(probe, tag, threshold=0.9)

    assert hit is not None
    assert hit["similarity"] >= 0.9
    assert hit["response_json"] == {"answer": "lang"}


@pytest.mark.asyncio
async def test_below_threshold_match_returns_none(store):
    tag = partition_tag("openai", "gpt-4o-mini", "sys", 0.2, 512)
    base = _unit_vector(3)
    await store.store(base, tag, "stored prompt", {"answer": "x"}, 3600)

    # A nearly-orthogonal vector -> low similarity -> miss.
    far = _unit_vector(4)
    hit = await store.search(far, tag, threshold=0.95)

    assert hit is None


@pytest.mark.asyncio
async def test_ttl_is_actually_set_on_the_key(store):
    tag = partition_tag("openai", "gpt-4o-mini", "sys", 0.0, 128)
    vec = _unit_vector(5)
    key = await store.store(vec, tag, "ttl prompt", {"answer": "ttl"}, ttl_seconds=120)

    ttl = await store.get_ttl(key)
    assert 0 < ttl <= 120


@pytest.mark.asyncio
async def test_increment_hit_and_delete_by_tag(store):
    tag = partition_tag("openai", "gpt-4o-mini", "sys", 0.0, 64)
    vec = _unit_vector(6)
    key = await store.store(vec, tag, "hit prompt", {"answer": "h"}, 3600)

    assert await store.increment_hit(key) == 1
    assert await store.increment_hit(key) == 2

    deleted = await store.delete_by_tag(tag)
    assert deleted == 1
    # After deletion the entry is gone.
    assert await store.search(vec, tag, threshold=0.5) is None
