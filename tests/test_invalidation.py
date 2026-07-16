"""Invalidation tests: partition-scoped deletes (real Redis) + admin auth."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
from fastapi.testclient import TestClient

from app.cache.keys import partition_tag, system_hash
from app.cache.store import VECTOR_DIM, CacheStore
from app.config import settings
from app.main import app, get_engine


def _vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=VECTOR_DIM).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


async def _redis_available() -> bool:
    try:
        client = aioredis.from_url(settings.redis_url)
        await client.ping()
        modules = await client.execute_command("MODULE", "LIST")
        await client.aclose()
        return "search" in str(modules).lower()
    except Exception:
        return False


@pytest_asyncio.fixture
async def store():
    if not await _redis_available():
        pytest.skip(f"Redis Stack not reachable at {settings.redis_url}")
    s = CacheStore(index_name=f"test_inval_{uuid.uuid4().hex[:8]}")
    await s.connect()
    try:
        yield s
    finally:
        try:
            await s.index.delete(drop=True)
        except Exception:
            pass
        await s.close()


async def _store_entry(store, model, system, seed):
    tag = partition_tag("openai", model, system, 0.0, 256)
    await store.store(
        _vec(seed),
        tag,
        f"prompt {seed}",
        {"answer": seed},
        ttl_seconds=3600,
        model=model,
        system_hash=system_hash(system),
    )
    return tag


@pytest.mark.asyncio
async def test_invalidate_by_model_only_clears_that_model(store):
    await _store_entry(store, "gpt-4o-mini", "sysA", 1)
    await _store_entry(store, "gpt-4o-mini", "sysB", 2)  # same model, other system
    await _store_entry(store, "claude-3-5-sonnet", "sysA", 3)

    assert await store.delete_by_model("gpt-4o-mini") == 2
    assert await store.delete_by_model("gpt-4o-mini") == 0  # idempotent
    # The other model's entry is untouched.
    assert await store.delete_by_model("claude-3-5-sonnet") == 1


@pytest.mark.asyncio
async def test_invalidate_by_system_only_clears_that_system(store):
    await _store_entry(store, "gpt-4o-mini", "sysA", 1)
    await _store_entry(store, "claude-3-5-sonnet", "sysA", 2)  # same system, other model
    await _store_entry(store, "gpt-4o-mini", "sysB", 3)

    deleted = await store.delete_by_system(system_hash("sysA"))
    assert deleted == 2
    # sysB entry remains.
    assert await store.delete_by_system(system_hash("sysB")) == 1


@pytest.mark.asyncio
async def test_invalidate_by_tag_only_clears_that_partition(store):
    tag_a = await _store_entry(store, "gpt-4o-mini", "sysA", 1)
    await _store_entry(store, "gpt-4o-mini", "sysB", 2)

    assert await store.delete_by_tag(tag_a) == 1
    # The other partition still there.
    stats = await store.stats()
    assert stats["num_docs"] == 1


@pytest.mark.asyncio
async def test_invalidate_by_prefix_clears_matching(store):
    # The tuner's cache:events list also lives under the cache: prefix; clear it
    # first so this test's count is deterministic.
    await store._redis.delete("cache:events")
    await _store_entry(store, "gpt-4o-mini", "sysA", 1)
    await _store_entry(store, "claude-3-5-sonnet", "sysB", 2)

    deleted = await store.delete_by_prefix("cache:")
    assert deleted == 2


# --- admin auth (no Redis needed) --------------------------------------------

class FakeStore:
    async def delete_by_tag(self, tag):
        return 3

    async def delete_by_model(self, model):
        return 5

    async def delete_by_system(self, h):
        return 2

    async def delete_by_prefix(self, prefix):
        return 7


class FakeEngine:
    def __init__(self):
        self.store = FakeStore()


@pytest.fixture
def admin_client(monkeypatch):
    monkeypatch.setattr(settings, "admin_token", "secret-token")
    app.dependency_overrides[get_engine] = lambda: FakeEngine()
    client = TestClient(app)
    try:
        yield client
    finally:
        app.dependency_overrides.clear()


def test_admin_requires_bearer_token(admin_client):
    # No auth header -> 401.
    r = admin_client.post("/admin/invalidate/model/gpt-4o-mini")
    assert r.status_code == 401
    # Wrong token -> 401.
    r = admin_client.post(
        "/admin/invalidate/model/gpt-4o-mini",
        headers={"Authorization": "Bearer wrong"},
    )
    assert r.status_code == 401


def test_admin_invalidate_endpoints_with_token(admin_client):
    auth = {"Authorization": "Bearer secret-token"}

    r = admin_client.post("/admin/invalidate/tag/abc123", headers=auth)
    assert r.status_code == 200 and r.json()["deleted"] == 3

    r = admin_client.post("/admin/invalidate/model/gpt-4o-mini", headers=auth)
    assert r.status_code == 200 and r.json()["deleted"] == 5

    r = admin_client.post(
        "/admin/invalidate/system", headers=auth, json={"system": "you are helpful"}
    )
    assert r.status_code == 200 and r.json()["deleted"] == 2

    r = admin_client.post(
        "/admin/invalidate/prefix", headers=auth, json={"prefix": "cache:"}
    )
    assert r.status_code == 200 and r.json()["deleted"] == 7


def test_admin_system_requires_a_target(admin_client):
    auth = {"Authorization": "Bearer secret-token"}
    r = admin_client.post("/admin/invalidate/system", headers=auth, json={})
    assert r.status_code == 422
