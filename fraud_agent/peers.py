"""Peer reachability for `GET /internal/peers`.

The agent talks to `main-app`. A probe is one real HTTP call to the peer's
health endpoint, authenticated with the shared `APP_SERVICE_TOKEN`; any failure
(unconfigured URL, timeout, non-2xx) reports `false` instead of raising.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from fraud_agent.config import Settings


def _auth_headers() -> dict[str, str]:
    token = os.environ.get("APP_SERVICE_TOKEN", "")
    return {"Authorization": f"Bearer {token}"} if token.strip() else {}


def probe(url: str, timeout: float) -> bool:
    """One real call to `url`; True only for a 2xx answer."""
    if not url.startswith(("http://", "https://")):
        return False
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            response = client.get(url, headers=_auth_headers())
    except httpx.HTTPError:
        return False
    return 200 <= response.status_code < 300


def probe_peers(settings: Settings) -> dict[str, Any]:
    base = settings.main_app_url.rstrip("/")
    path = settings.main_app_health_path or "/up"
    if not path.startswith("/"):
        path = f"/{path}"
    url = f"{base}{path}" if base else ""
    return {"main-app": probe(url, settings.peer_timeout_seconds)}
