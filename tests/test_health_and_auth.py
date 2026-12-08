"""Health endpoint and the bearer-token gate on every internal route."""

from __future__ import annotations

import pytest
from conftest import payload

pytestmark = pytest.mark.usefixtures("client")


def test_health_answers_without_a_token(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "fraud-scoring-agent"}


def test_evaluate_without_a_token_is_rejected(client):
    response = client.post("/evaluate", json=payload())
    assert response.status_code == 401


def test_evaluate_with_a_wrong_token_is_rejected(client):
    response = client.post(
        "/evaluate", json=payload(), headers={"Authorization": "Bearer not-the-token"}
    )
    assert response.status_code == 401


def test_evaluate_with_a_malformed_header_is_rejected(client):
    response = client.post("/evaluate", json=payload(), headers={"Authorization": "token"})
    assert response.status_code == 401


def test_peers_without_a_token_is_rejected(client):
    assert client.get("/internal/peers").status_code == 401


def test_evaluations_without_a_token_is_rejected(client):
    assert client.get("/evaluations/CP-10001").status_code == 401


def test_blank_configured_token_rejects_even_a_matching_request(client, monkeypatch):
    monkeypatch.setenv("APP_SERVICE_TOKEN", "   ")
    response = client.get("/internal/peers", headers={"Authorization": "Bearer    "})
    assert response.status_code == 401


def test_missing_configured_token_rejects_every_internal_route(client, monkeypatch, auth):
    monkeypatch.delenv("APP_SERVICE_TOKEN", raising=False)
    assert client.get("/internal/peers", headers=auth).status_code == 401
    assert client.post("/evaluate", json=payload(), headers=auth).status_code == 401
    assert client.get("/evaluations/CP-10001", headers=auth).status_code == 401
