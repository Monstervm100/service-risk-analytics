"""Tests for the FastAPI serving layer (Phase 4)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(synthetic_dataset):
    from opencybergraph.api.main import app

    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_summary(client):
    r = client.get("/api/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["services"] > 0
    assert "primary_model" in body


def test_services_and_detail(client):
    r = client.get("/api/services")
    assert r.status_code == 200
    services = r.json()
    assert len(services) > 0
    first = services[0]
    assert 0.0 <= first["risk"] <= 1.0

    detail = client.get(f"/api/services/{first['service_id']}")
    assert detail.status_code == 200
    body = detail.json()
    assert "releases" in body and len(body["releases"]) > 0

    # release risk + explanation
    rid = body["releases"][0]["release_id"]
    rr = client.get(f"/api/releases/{rid}/risk")
    assert rr.status_code == 200
    assert len(rr.json()["top_contributors"]) > 0


def test_blast_radius(client):
    first = client.get("/api/services").json()[0]["service_id"]
    r = client.get(f"/api/services/{first}/blast-radius?hops=2")
    assert r.status_code == 200
    assert "impacted" in r.json()


def test_graph_endpoint(client):
    r = client.get("/api/graph")
    assert r.status_code == 200
    g = r.json()
    assert len(g["nodes"]) > 0


def test_query_endpoint(client):
    r = client.get("/api/query/highest_fan_in")
    assert r.status_code == 200
    assert r.json()["name"] == "highest_fan_in"
    assert client.get("/api/query/does_not_exist").status_code == 404


def test_unknown_service_404(client):
    assert client.get("/api/services/nope-999").status_code == 404
