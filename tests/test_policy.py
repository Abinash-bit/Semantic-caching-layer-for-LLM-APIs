"""Tests for the TTL classifier, override parsing, and NO_CACHE bypass."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.cache.keys import partition_tag
from app.cache.policy import (
    NO_CACHE,
    classify_ttl,
    parse_ttl_value,
    resolve_ttl,
)
from app.config import settings
from app.main import app, get_engine
from app.models import CacheResult, ChatCompletionRequest

# --- classifier ---------------------------------------------------------------

def test_time_sensitive_prompt_gets_short_ttl():
    assert classify_ttl("What is the weather today?") == settings.ttl_short_seconds
    assert classify_ttl("Give me the latest news") == settings.ttl_short_seconds


def test_year_mention_gets_short_ttl():
    assert classify_ttl("Who won the election in 2026?") == settings.ttl_short_seconds


def test_no_cache_prompt_returns_no_cache():
    assert classify_ttl("Give me the real-time stock feed") == NO_CACHE
    assert classify_ttl("What time is it right now") == NO_CACHE


def test_definitional_prompt_gets_long_ttl():
    assert classify_ttl("What is Python?") == settings.ttl_long_seconds
    assert classify_ttl("Explain how photosynthesis works") == settings.ttl_long_seconds


def test_unmatched_prompt_gets_default_ttl():
    assert classify_ttl("Write a haiku about the ocean") == settings.default_ttl_seconds


def test_time_sensitivity_wins_over_definitional():
    # Contains both "what is" (long) and "latest"/"news" (short) -> short wins.
    assert classify_ttl("What is the latest news") == settings.ttl_short_seconds


# --- override parsing ---------------------------------------------------------

@pytest.mark.parametrize(
    "value,expected",
    [
        ("no-cache", NO_CACHE),
        ("none", NO_CACHE),
        ("0", NO_CACHE),
        ("-5", NO_CACHE),
        ("300", 300),
        (120, 120),
        (-1, NO_CACHE),
        (None, None),
        ("", None),
        ("abc", None),
        (True, None),  # bool is rejected
    ],
)
def test_parse_ttl_value(value, expected):
    assert parse_ttl_value(value) == expected


def test_resolve_ttl_override_wins():
    assert resolve_ttl("What is Python?", override=42) == 42
    assert resolve_ttl("What is Python?", override=NO_CACHE) == NO_CACHE
    # No override -> classifier applies.
    assert resolve_ttl("What is Python?", override=None) == settings.ttl_long_seconds


# --- integration: bypass + override reach the cache save ----------------------

class FakeEngine:
    def __init__(self) -> None:
        self._data: dict[str, dict] = {}
        self.saves = 0
        self.last_ttl: int | None = None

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
        return CacheResult(response=entry, similarity=1.0, entry_id="fake", hit_count=1)

    async def save(self, request, response, ttl_seconds=None):
        self.saves += 1
        self.last_ttl = ttl_seconds
        self._data[self._key(request)] = response
        return "fake"


class FakeProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        }


def _client(monkeypatch, engine, provider):
    app.dependency_overrides[get_engine] = lambda: engine
    monkeypatch.setattr(main_module, "get_provider", lambda model: provider)
    return TestClient(app)


def _body(user: str):
    return {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 16,
    }


def test_no_cache_header_bypasses_cache(monkeypatch):
    engine, provider = FakeEngine(), FakeProvider()
    client = _client(monkeypatch, engine, provider)
    try:
        headers = {"X-Cache-TTL": "no-cache"}
        r1 = client.post("/v1/chat/completions", json=_body("hi"), headers=headers)
        r2 = client.post("/v1/chat/completions", json=_body("hi"), headers=headers)
        assert r1.headers["X-Cache"] == "BYPASS"
        assert r2.headers["X-Cache"] == "BYPASS"
        assert provider.calls == 2  # always forwarded
        assert engine.saves == 0  # never stored
    finally:
        app.dependency_overrides.clear()


def test_header_ttl_override_is_passed_to_save(monkeypatch):
    engine, provider = FakeEngine(), FakeProvider()
    client = _client(monkeypatch, engine, provider)
    try:
        client.post(
            "/v1/chat/completions",
            json=_body("What is Python?"),
            headers={"X-Cache-TTL": "5"},
        )
        # Override beats the classifier (which would say long TTL).
        assert engine.last_ttl == 5
    finally:
        app.dependency_overrides.clear()


def test_classifier_applies_when_no_override(monkeypatch):
    engine, provider = FakeEngine(), FakeProvider()
    client = _client(monkeypatch, engine, provider)
    try:
        client.post("/v1/chat/completions", json=_body("What is Python?"))
        assert engine.last_ttl == settings.ttl_long_seconds
    finally:
        app.dependency_overrides.clear()
