"""Tests for the threshold tuner + adaptive request-type thresholds."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.cache.policy import (
    REQUEST_TYPE_CLASSIFICATION,
    REQUEST_TYPE_CREATIVE,
    REQUEST_TYPE_DEFAULT,
    classify_request_type,
    resolve_threshold,
)
from app.cache.tuner import near_misses, project, threshold_range
from app.config import settings
from app.main import app, get_engine

# Synthetic events: best-neighbour similarity + the hit decision recorded then.
# (Recorded decisions here reflect a 0.95 threshold at lookup time.)
EVENTS = [
    {"similarity": 0.99, "hit": True},
    {"similarity": 0.96, "hit": True},
    {"similarity": 0.94, "hit": False},
    {"similarity": 0.80, "hit": False},
    {"similarity": None, "hit": False},  # empty partition / no neighbour
]


# --- pure tuner math ----------------------------------------------------------

def _result_at(report, threshold):
    for r in report["results"]:
        if r["threshold"] == threshold:
            return r
    raise AssertionError(f"threshold {threshold} not in report")


def test_projected_hit_rate_is_arithmetically_correct():
    report = project(EVENTS, [0.90, 0.95, 0.97, 1.00])
    assert report["total_events"] == 5

    # >= 0.90 -> 0.99, 0.96, 0.94 => 3/5
    assert _result_at(report, 0.90)["projected_hits"] == 3
    assert _result_at(report, 0.90)["projected_hit_rate"] == pytest.approx(0.6)

    # >= 0.95 -> 0.99, 0.96 => 2/5
    assert _result_at(report, 0.95)["projected_hit_rate"] == pytest.approx(0.4)

    # >= 0.97 -> 0.99 => 1/5
    assert _result_at(report, 0.97)["projected_hits"] == 1

    # >= 1.00 -> none
    assert _result_at(report, 1.00)["projected_hits"] == 0


def test_flips_and_flipped_similarities():
    report = project(EVENTS, [0.93, 0.97])

    # At 0.93: 0.94 was a recorded miss but now projects a hit -> flipped_to_hit.
    r93 = _result_at(report, 0.93)
    assert r93["flipped_to_hit"] == 1
    assert r93["flipped_hit_similarities"] == [0.94]
    assert r93["flipped_to_miss"] == 0

    # At 0.97: 0.96 was a recorded hit but now projects a miss -> flipped_to_miss.
    r97 = _result_at(report, 0.97)
    assert r97["flipped_to_miss"] == 1
    assert r97["flipped_to_hit"] == 0


def test_hit_rate_rises_as_threshold_drops():
    report = project(EVENTS, threshold_range(0.90, 0.99, 0.01))
    rates = [r["projected_hit_rate"] for r in report["results"]]
    # Ascending thresholds -> non-increasing hit rate.
    assert rates == sorted(rates, reverse=True)


def test_threshold_range():
    assert threshold_range(0.90, 0.99, 0.01) == [
        0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99
    ]
    assert threshold_range(0.95, 0.95, 0.01) == [0.95]
    with pytest.raises(ValueError):
        threshold_range(0.9, 0.8, 0.01)


def test_empty_events_report():
    report = project([], [0.95])
    assert report["total_events"] == 0
    assert report["results"][0]["projected_hit_rate"] == 0.0


# --- adaptive thresholds ------------------------------------------------------

def test_request_type_classification():
    assert classify_request_type("Write a poem about the sea") == REQUEST_TYPE_CREATIVE
    assert classify_request_type("Classify this review sentiment") == REQUEST_TYPE_CLASSIFICATION
    assert classify_request_type("What is the capital of France?") == REQUEST_TYPE_DEFAULT


def test_resolve_threshold_by_type():
    assert resolve_threshold("Write a poem") == settings.threshold_creative
    assert resolve_threshold("classify sentiment") == settings.threshold_classification
    assert resolve_threshold("normal question") == settings.threshold_default
    # explicit override wins
    assert resolve_threshold("Write a poem", override=0.5) == 0.5


# --- /admin/tune endpoint -----------------------------------------------------

class FakeStore:
    async def get_events(self, limit=None):
        return EVENTS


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


def test_tune_endpoint_requires_auth(admin_client):
    r = admin_client.post("/admin/tune", json={"min": 0.9, "max": 0.99, "step": 0.01})
    assert r.status_code == 401


def test_tune_endpoint_returns_report(admin_client):
    r = admin_client.post(
        "/admin/tune",
        json={"min": 0.90, "max": 0.99, "step": 0.01},
        headers={"Authorization": "Bearer secret-token"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["total_events"] == 5
    assert len(body["results"]) == 10
    rates = [x["projected_hit_rate"] for x in body["results"]]
    assert rates == sorted(rates, reverse=True)


# --- near-miss analyzer (Day 10) ----------------------------------------------

NM_EVENTS = [
    {"prompt": "a", "hit": False, "similarity": 0.94, "threshold": 0.95},  # gap 0.01
    {"prompt": "b", "hit": False, "similarity": 0.93, "threshold": 0.95},  # gap 0.02
    {"prompt": "c", "hit": False, "similarity": 0.80, "threshold": 0.95},  # far miss
    {"prompt": "d", "hit": True, "similarity": 0.99, "threshold": 0.95},   # hit, skip
    {"prompt": "e", "hit": False, "similarity": None, "threshold": 0.95},  # no neighbour
]


def test_near_misses_within_margin_sorted_closest_first():
    result = near_misses(NM_EVENTS, margin=0.03)
    assert [r["prompt"] for r in result] == ["a", "b"]
    assert result[0]["gap"] == pytest.approx(0.01)
    assert result[1]["gap"] == pytest.approx(0.02)


def test_near_misses_margin_and_limit():
    assert [r["prompt"] for r in near_misses(NM_EVENTS, margin=0.01)] == ["a"]
    assert [r["prompt"] for r in near_misses(NM_EVENTS, margin=0.03, limit=1)] == ["a"]


class NearMissStore:
    async def get_events(self, limit=None):
        return NM_EVENTS


class NearMissEngine:
    def __init__(self):
        self.store = NearMissStore()


@pytest.fixture
def near_miss_client(monkeypatch):
    monkeypatch.setattr(settings, "admin_token", "secret-token")
    app.dependency_overrides[get_engine] = lambda: NearMissEngine()
    client = TestClient(app)
    try:
        yield client
    finally:
        app.dependency_overrides.clear()


def test_near_misses_endpoint_requires_auth(near_miss_client):
    assert near_miss_client.get("/admin/near-misses").status_code == 401


def test_near_misses_endpoint_returns_wellformed_json(near_miss_client):
    r = near_miss_client.get(
        "/admin/near-misses?margin=0.03&limit=50",
        headers={"Authorization": "Bearer secret-token"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["margin"] == 0.03
    assert body["count"] == 2
    assert {e["prompt"] for e in body["near_misses"]} == {"a", "b"}
    for entry in body["near_misses"]:
        assert {"prompt", "similarity", "threshold", "gap"} <= entry.keys()


# --- monitoring assets (Day 10) -----------------------------------------------

def test_grafana_dashboard_json_is_valid():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    path = root / "monitoring" / "grafana" / "dashboards" / "semantic-cache.json"
    dashboard = json.loads(path.read_text(encoding="utf-8"))

    assert dashboard["uid"] == "semantic-cache"
    assert isinstance(dashboard["panels"], list) and dashboard["panels"]
    # Every panel target must bind to the provisioned Prometheus datasource.
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            assert target["datasource"]["uid"] == "prometheus"
            assert target["expr"]


def test_monitoring_files_exist():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "monitoring"
    assert (root / "prometheus.yml").exists()
    assert (root / "grafana" / "provisioning" / "datasources" / "datasource.yml").exists()
    assert (root / "grafana" / "provisioning" / "dashboards" / "dashboards.yml").exists()
