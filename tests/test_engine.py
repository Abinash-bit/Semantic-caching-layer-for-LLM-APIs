"""Tests for CacheEngine: mocked embeddings + real local Redis Stack store.

Embeddings are faked deterministically from the prompt text so that identical
text -> identical vector (similarity 1.0) and different text -> near-orthogonal
vector (similarity ~0). This lets us assert hit/miss behavior without OpenAI.
Redis is required; the module skips cleanly if it isn't reachable.
"""

from __future__ import annotations

import hashlib
import uuid

import numpy as np
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.cache.engine import CacheEngine
from app.cache.store import VECTOR_DIM, CacheStore
from app.config import settings
from app.models import ChatCompletionRequest


class FakeEmbedder:
    """Deterministic text -> normalized vector, no network."""

    async def embed(self, text: str) -> list[float]:
        seed = int.from_bytes(
            hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"
        )
        rng = np.random.default_rng(seed)
        v = rng.normal(size=VECTOR_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        return v.tolist()


def _request(user: str, temperature: float | None = 0.0) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=256,
    )


def _canned_response(text: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}}
        ],
    }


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
async def engine():
    if not await _redis_available():
        pytest.skip(f"Redis Stack not reachable at {settings.redis_url}")
    store = CacheStore(index_name=f"test_engine_{uuid.uuid4().hex[:8]}")
    eng = CacheEngine(embedder=FakeEmbedder(), store=store)
    await eng.connect()
    try:
        yield eng
    finally:
        try:
            await store.index.delete(drop=True)
        except Exception:
            pass
        await eng.close()


@pytest.mark.asyncio
async def test_save_then_identical_lookup_is_hit(engine):
    req = _request("What is Python?")
    await engine.save(req, _canned_response("Python is a language."), ttl_seconds=3600)

    result = await engine.lookup(req, threshold=0.95)

    assert result is not None
    assert result.similarity >= 0.99
    assert result.response["choices"][0]["message"]["content"] == "Python is a language."
    assert result.hit_count == 1


@pytest.mark.asyncio
async def test_different_prompt_same_tag_is_miss(engine):
    saved = _request("What is Python?")
    await engine.save(saved, _canned_response("Python is a language."), ttl_seconds=3600)

    # Same partition (same model/system/params), semantically different prompt.
    other = _request("How do I bake sourdough bread?")
    result = await engine.lookup(other, threshold=0.95)

    assert result is None


@pytest.mark.asyncio
async def test_same_prompt_different_temperature_is_miss(engine):
    saved = _request("What is Python?", temperature=0.0)
    await engine.save(saved, _canned_response("Python is a language."), ttl_seconds=3600)

    # Identical prompt, different temperature -> different partition tag -> miss.
    hotter = _request("What is Python?", temperature=0.9)
    result = await engine.lookup(hotter, threshold=0.95)

    assert result is None


@pytest.mark.asyncio
async def test_no_user_text_is_noop(engine):
    req = ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "system only"}],
    )
    assert await engine.save(req, _canned_response("x")) is None
    assert await engine.lookup(req) is None
