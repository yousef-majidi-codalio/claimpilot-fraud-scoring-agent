"""`GET /internal/peers` — one real call per peer, stubbed at the HTTP boundary."""

from __future__ import annotations

import httpx
import pytest

from fraud_agent import peers as peers_module


class FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class RecordingClient:
    """Stands in for httpx.Client; records every call it is asked to make."""

    calls: list[tuple[str, dict[str, str]]] = []
    response: FakeResponse | None = None
    error: Exception | None = None

    def __init__(self, timeout=None, follow_redirects=True) -> None:
        self.timeout = timeout
        self.follow_redirects = follow_redirects

    def __enter__(self) -> RecordingClient:
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

    def get(self, url: str, headers: dict[str, str] | None = None) -> FakeResponse:
        RecordingClient.calls.append((url, headers or {}))
        if RecordingClient.error is not None:
            raise RecordingClient.error
        assert RecordingClient.response is not None
        return RecordingClient.response


@pytest.fixture(autouse=True)
def fake_http(monkeypatch):
    RecordingClient.calls = []
    RecordingClient.response = FakeResponse(200)
    RecordingClient.error = None
    monkeypatch.setattr(peers_module.httpx, "Client", RecordingClient)
    return RecordingClient


def test_peers_reports_the_main_app_as_reachable(client, auth, monkeypatch, fake_http):
    monkeypatch.setenv("MAIN_APP_URL", "http://main-app.test:3000")
    monkeypatch.setenv("MAIN_APP_HEALTH_PATH", "/up")

    response = client.get("/internal/peers", headers=auth)

    assert response.status_code == 200
    assert response.json() == {"peers": {"main-app": True}}
    assert fake_http.calls == [
        ("http://main-app.test:3000/up", {"Authorization": "Bearer test-service-token"})
    ]


def test_peers_reports_false_when_the_peer_fails(client, auth, monkeypatch, fake_http):
    monkeypatch.setenv("MAIN_APP_URL", "http://main-app.test:3000")
    fake_http.error = httpx.ConnectError("connection refused")

    response = client.get("/internal/peers", headers=auth)

    assert response.status_code == 200
    assert response.json() == {"peers": {"main-app": False}}


def test_peers_reports_false_on_a_non_2xx_answer(client, auth, monkeypatch, fake_http):
    monkeypatch.setenv("MAIN_APP_URL", "http://main-app.test:3000")
    fake_http.response = FakeResponse(503)

    assert client.get("/internal/peers", headers=auth).json() == {"peers": {"main-app": False}}


def test_peers_reports_false_without_a_configured_url(client, auth, monkeypatch, fake_http):
    monkeypatch.delenv("MAIN_APP_URL", raising=False)

    assert client.get("/internal/peers", headers=auth).json() == {"peers": {"main-app": False}}
    assert fake_http.calls == []
