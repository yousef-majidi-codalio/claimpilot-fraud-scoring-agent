"""Bearer-token gate for every internal endpoint.

The shared token is `APP_SERVICE_TOKEN`. A blank or missing token in the
environment rejects every request (a blank token never lets a call through) and
the comparison is constant-time.
"""

from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException, status

BEARER_PREFIX = "bearer "


def _expected_token() -> str:
    return os.environ.get("APP_SERVICE_TOKEN", "")


def tokens_match(provided: str, expected: str) -> bool:
    """Constant-time comparison; an empty expected token never matches."""
    if not expected or not expected.strip():
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def require_service_token(authorization: str | None = Header(default=None)) -> None:
    """FastAPI dependency: 401 unless `Authorization: Bearer $APP_SERVICE_TOKEN`."""
    expected = _expected_token()
    if not expected.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Service token is not configured.",
        )
    if authorization is None or not authorization.lower().startswith(BEARER_PREFIX):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )
    if not tokens_match(authorization[len(BEARER_PREFIX) :], expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )
