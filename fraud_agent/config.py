"""Configuration read exclusively from the process environment.

No URL, token or threshold is written into the code: every value below has a
documented name in `.env.example` and a defensive default that keeps the service
importable (and testable) without any environment at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _text(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def _number(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """A snapshot of the environment for one evaluation request."""

    database_url: str
    main_app_url: str
    main_app_health_path: str
    default_stp_max_amount: float
    system_max_stp_amount: float
    default_max_fraud_score: float
    min_extraction_confidence: float
    exif_hours_tolerance: float
    exif_miles_tolerance: float
    peer_timeout_seconds: float
    host: str
    port: int
    ai_base_url: str
    ai_api_key: str
    ai_model: str
    ai_timeout_seconds: float
    max_tool_rounds: int

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=_text("DATABASE_URL"),
            main_app_url=_text("MAIN_APP_URL"),
            main_app_health_path=_text("MAIN_APP_HEALTH_PATH", "/up"),
            default_stp_max_amount=_number("DEFAULT_STP_MAX_AMOUNT", 2000.0),
            system_max_stp_amount=_number("SYSTEM_MAX_STP_AMOUNT", 5000.0),
            default_max_fraud_score=_number("DEFAULT_MAX_FRAUD_SCORE", 29.0),
            min_extraction_confidence=_number("MIN_EXTRACTION_CONFIDENCE", 0.85),
            exif_hours_tolerance=_number("EXIF_HOURS_TOLERANCE", 48.0),
            exif_miles_tolerance=_number("EXIF_MILES_TOLERANCE", 50.0),
            peer_timeout_seconds=_number("PEER_TIMEOUT_SECONDS", 3.0),
            host=_text("HOST", "0.0.0.0"),
            port=int(_number("PORT", 8000)),
            # The LLM connection: read on every request, never written in code.
            ai_base_url=_text("APP_AI_BASE_URL"),
            ai_api_key=_text("APP_AI_API_KEY"),
            ai_model=_text("APP_AI_MODEL"),
            ai_timeout_seconds=_number("APP_AI_TIMEOUT_SECONDS", 30.0),
            max_tool_rounds=int(_number("APP_AI_MAX_TOOL_ROUNDS", 4)),
        )

    def ai_configured(self) -> bool:
        return bool(self.ai_base_url and self.ai_api_key and self.ai_model)


    def stp_ceiling(self, requested: float | None) -> float:
        """The manager threshold, never above the hard system ceiling."""
        threshold = self.default_stp_max_amount if requested is None else float(requested)
        return min(max(threshold, 0.0), self.system_max_stp_amount)
