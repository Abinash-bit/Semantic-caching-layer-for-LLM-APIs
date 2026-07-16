"""Proxy tests via FastAPI TestClient with the provider + engine mocked.

We assert the core contract: first call is a MISS and forwards upstream; an
identical second call is a HIT served from cache without touching the provider;
and non-cacheable (e.g. truncated / error) responses are never stored.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.cache.keys import partition_tag
from app.main import app, get_engine
from app.models import CacheResult, ChatCompletionRequest


class FakeEngine:
    """In-memory stand-in for CacheEngine (no embeddings, no Redis)."""

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}
        self.hits = 0

    @staticmethod
    def _key(req: ChatCompletionRequest) -> str:
        tag = partition_tag(
            req.provider, req.model, req.system_prompt(), req.temperature, req.max_tokens
        )
        return f"{tag}::{req.user_prompt()}"

    async def lookup(self, request, threshold=None):
        entry = self._data.get(self._key(request))
        if entry is None:
            return None
        self.hits += 1
        return CacheResult(
            response=entry, similarity=1.0, entry_id="fake-id", hit_count=self.hits
        )

    async def save(self, request, response, ttl_seconds=None):
        self._data[self._key(request)] = response
        return "fake-id"


class FakeProvider:
    """Provider that returns a canned OpenAI response and counts its calls."""

    def __init__(self, finish_reason: str = "stop") -> None:
        self.calls = 0
        self.finish_reason = finish_reason

    async def complete(self, request):
        self.calls += 1
        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": self.finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }


BODY = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is the answer?"}],
    "temperature": 0.0,
    "max_tokens": 16,
}


@pytest.fixture
def client_and_provider(monkeypatch):
    fake_engine = FakeEngine()
    fake_provider = FakeProvider()

    app.dependency_overrides[get_engine] = lambda: fake_engine
    monkeypatch.setattr(main_module, "get_provider", lambda model: fake_provider)

    # No `with` -> lifespan (real engine/Redis) is not triggered.
    client = TestClient(app)
    try:
        yield client, fake_provider
    finally:
        app.dependency_overrides.clear()


def test_health(client_and_provider):
    client, _ = client_and_provider
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_first_miss_then_hit(client_and_provider):
    client, provider = client_and_provider

    r1 = client.post("/v1/chat/completions", json=BODY)
    assert r1.status_code == 200
    assert r1.headers["X-Cache"] == "MISS"
    assert "X-Cache-Similarity" not in r1.headers
    assert provider.calls == 1
    assert r1.json()["choices"][0]["message"]["content"] == "42"

    r2 = client.post("/v1/chat/completions", json=BODY)
    assert r2.status_code == 200
    assert r2.headers["X-Cache"] == "HIT"
    assert r2.headers["X-Cache-Similarity"] == "1.0000"
    # Provider was NOT called again — served from cache.
    assert provider.calls == 1
    assert r2.json() == r1.json()


def test_non_cacheable_response_is_not_stored(monkeypatch):
    fake_engine = FakeEngine()
    truncated_provider = FakeProvider(finish_reason=None)  # incomplete generation

    app.dependency_overrides[get_engine] = lambda: fake_engine
    monkeypatch.setattr(main_module, "get_provider", lambda model: truncated_provider)
    client = TestClient(app)
    try:
        r1 = client.post("/v1/chat/completions", json=BODY)
        r2 = client.post("/v1/chat/completions", json=BODY)
        assert r1.headers["X-Cache"] == "MISS"
        assert r2.headers["X-Cache"] == "MISS"  # still a miss; never cached
        assert truncated_provider.calls == 2
    finally:
        app.dependency_overrides.clear()
