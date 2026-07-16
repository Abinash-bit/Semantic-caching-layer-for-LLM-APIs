"""Prometheus metrics tests: proxy-level counters/latency/cost + helpers.

Metric values are read as before/after deltas from the registry so these tests
are robust regardless of what other tests have already recorded in the session.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import metrics
from app.cache.keys import partition_tag
from app.main import app, get_engine
from app.models import CacheResult, ChatCompletionRequest


class FakeEngine:
    """In-memory stand-in for CacheEngine (no embeddings, no Redis)."""

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}
        self.store = None  # /metrics refresh handles a missing store gracefully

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
        return CacheResult(response=entry, similarity=1.0, entry_id="fake-id", hit_count=1)

    async def save(self, request, response, ttl_seconds=None):
        self._data[self._key(request)] = response
        return "fake-id"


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
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }


BODY = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is the answer to everything?"}],
    "temperature": 0.0,
    "max_tokens": 16,
}


def _val(name: str, labels: dict | None = None) -> float:
    v = metrics.REGISTRY.get_sample_value(name, labels or {})
    return v or 0.0


@pytest.fixture
def client(monkeypatch):
    fake_engine = FakeEngine()
    fake_provider = FakeProvider()
    app.dependency_overrides[get_engine] = lambda: fake_engine
    monkeypatch.setattr(main_module, "get_provider", lambda model: fake_provider)
    c = TestClient(app)
    try:
        yield c
    finally:
        app.dependency_overrides.clear()


def test_miss_then_hit_records_all_metrics(client):
    hit_labels = {"result": "hit", "model": "gpt-4o-mini"}
    miss_labels = {"result": "miss", "model": "gpt-4o-mini"}

    before = {
        "hit": _val("cache_requests_total", hit_labels),
        "miss": _val("cache_requests_total", miss_labels),
        "lat_hit": _val("cache_latency_seconds_count", {"result": "hit"}),
        "lat_miss": _val("cache_latency_seconds_count", {"result": "miss"}),
        "cost": _val("cache_cost_savings_usd_total"),
    }

    r1 = client.post("/v1/chat/completions", json=BODY)
    r2 = client.post("/v1/chat/completions", json=BODY)
    assert r1.headers["X-Cache"] == "MISS"
    assert r2.headers["X-Cache"] == "HIT"

    after = {
        "hit": _val("cache_requests_total", hit_labels),
        "miss": _val("cache_requests_total", miss_labels),
        "lat_hit": _val("cache_latency_seconds_count", {"result": "hit"}),
        "lat_miss": _val("cache_latency_seconds_count", {"result": "miss"}),
        "cost": _val("cache_cost_savings_usd_total"),
    }

    # Exactly one hit and one miss recorded, with latency samples in both.
    assert after["hit"] - before["hit"] == 1
    assert after["miss"] - before["miss"] == 1
    assert after["lat_hit"] - before["lat_hit"] == 1
    assert after["lat_miss"] - before["lat_miss"] == 1

    # Cost savings on the hit: 100 in + 50 out tokens at gpt-4o-mini prices.
    expected = 100 / 1_000_000 * 0.15 + 50 / 1_000_000 * 0.60
    assert after["cost"] - before["cost"] == pytest.approx(expected)


def test_metrics_endpoint_exposes_prometheus_text(client):
    client.post("/v1/chat/completions", json=BODY)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    body = resp.text
    for name in (
        "cache_requests_total",
        "cache_latency_seconds_bucket",
        "cache_cost_savings_usd_total",
        "cache_size",
        "similarity_score",
    ):
        assert name in body


def test_observe_similarity_records_by_result():
    before = _val("similarity_score_count", {"result": "miss"})
    before_sum = _val("similarity_score_sum", {"result": "miss"})
    metrics.observe_similarity("miss", 0.93)
    metrics.observe_similarity("miss", None)  # ignored
    assert _val("similarity_score_count", {"result": "miss"}) - before == 1
    assert _val("similarity_score_sum", {"result": "miss"}) - before_sum == pytest.approx(0.93)


def test_price_for_model_prefix_match():
    # Full versioned name still resolves via longest-prefix match.
    assert metrics.price_for_model("gpt-4o-mini-2024-07-18") == {"input": 0.15, "output": 0.60}
    assert metrics.price_for_model("gpt-4o") == {"input": 2.50, "output": 10.00}
    assert metrics.price_for_model("claude-3-5-sonnet-20241022")["input"] == 3.00
    # Unknown model -> default price.
    assert metrics.price_for_model("mystery-model") == {"input": 0.50, "output": 1.50}


def test_estimate_cost():
    cost = metrics.estimate_cost("gpt-4o", 1_000_000, 1_000_000)
    assert cost == pytest.approx(2.50 + 10.00)
