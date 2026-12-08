"""Shared fixtures. Every peer and the AI provider are stubbed; no test touches a
running service or a live model."""

from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
from fraud_agent.config import Settings
from fraud_agent.service import EvaluationService
from fraud_agent.store import InMemoryStore

TOKEN = "test-service-token"


def verdict(**overrides) -> dict:
    """A schema-valid agent verdict. Overrides replace top level fields."""
    base = {
        "claim_id": "CP-10001",
        "composite_score": 12,
        "risk_tier": "low",
        "stp_recommendation": "stp_eligible",
        "stp_disqualification_reasons": [],
        "explainability_flags": [],
        "feature_contributions": {
            "photo_metadata_score": 0.0,
            "duplicate_hash_score": 0.0,
            "estimate_heuristic_score": 0.0,
            "policy_history_score": 0.0,
            "narrative_consistency_score": 0.0,
        },
        "evaluation_summary": (
            "Composite fraud risk 12/100 (low): no forensic anomalies detected on this claim."
        ),
        "recommended_action": "auto_approve",
    }
    base.update(overrides)
    return base


def assistant_message(content: dict | str | None = None, tool_calls: list | None = None) -> dict:
    serialized = content if isinstance(content, str) else json.dumps(content)
    message: dict = {"role": "assistant", "content": serialized}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def tool_call(name: str, arguments: dict, call_id: str = "call-1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class ScriptedChatClient:
    """The provider double: answers with queued messages, else the default verdict.

    It implements exactly the surface the agent uses (`configured`, `complete`),
    so the real tool loop, schema validation and boundary rules all run.
    """

    def __init__(self, default: dict | None = None) -> None:
        self.queue: list[dict] = []
        self._custom_default = default is not None
        self.default = assistant_message(default or verdict())
        self.calls: list[dict] = []

    # -- the surface the agent uses ---------------------------------------
    def configured(self) -> bool:
        return True

    def complete(self, messages, *, tools=None, response_format=None):
        self.calls.append(
            {"messages": messages, "tools": tools, "response_format": response_format}
        )
        if self.queue:
            return self.queue.pop(0)
        if self._custom_default:
            return self.default
        return assistant_message(self._verdict_for(messages))

    def _verdict_for(self, messages: list[dict]) -> dict:
        user_payload: dict = {}
        for msg in reversed(messages):
            if msg.get("role") == "user":
                try:
                    parsed = json.loads(msg.get("content") or "{}")
                    if isinstance(parsed, dict):
                        user_payload = parsed
                except json.JSONDecodeError:
                    pass
                break

        flags: list[dict[str, str]] = []
        contributions = {
            "photo_metadata_score": 0.0,
            "duplicate_hash_score": 0.0,
            "estimate_heuristic_score": 0.0,
            "policy_history_score": 0.0,
            "narrative_consistency_score": 0.0,
        }

        extraction = user_payload.get("extraction") or {}
        if extraction.get("mathematically_reconciled") is False:
            flags.append(
                {
                    "code": "ESTIMATE_MATH_MISMATCH",
                    "severity": "warning",
                    "message": "Estimate line items do not reconcile with the gross total.",
                    "evidence": f"reconciliation_variance={extraction.get('reconciliation_variance')}",
                }
            )
            contributions["estimate_heuristic_score"] = max(
                contributions["estimate_heuristic_score"], 35.0
            )

        benchmark_rate = float(
            ((user_payload.get("tool_results") or {}).get("get_regional_labor_rate_benchmarks") or {}).get(
                "hourly_rate"
            )
            or 95.0
        )
        for item in user_payload.get("line_items") or []:
            rate = float(item.get("labor_rate") or 0.0)
            if rate > benchmark_rate * 1.25:
                flags.append(
                    {
                        "code": "LABOR_RATE_INFLATED",
                        "severity": "warning",
                        "message": "Quoted labor rate exceeds the regional benchmark.",
                        "evidence": f"labor_rate={rate:.2f} benchmark={benchmark_rate:.2f}",
                    }
                )
                contributions["estimate_heuristic_score"] = 45.0
                break

        return verdict(
            claim_id=user_payload.get("claim_id") or "CP-10001",
            explainability_flags=flags,
            feature_contributions=contributions,
        )

    # -- helpers ----------------------------------------------------------
    def reply(self, *messages: dict) -> ScriptedChatClient:
        self.queue.extend(messages)
        return self

    def reply_verdict(self, **overrides) -> ScriptedChatClient:
        return self.reply(assistant_message(verdict(**overrides)))

    def fail_with(self, error: Exception) -> ScriptedChatClient:
        def explode(*_args, **_kwargs):
            raise error

        self.complete = explode  # type: ignore[method-assign]
        return self


BASE_PAYLOAD: dict = {
    "claim_id": "CP-10001",
    "incident": {
        "date": "2026-01-10",
        "time": "09:30",
        "location": "I-95 North Mile Marker 82, Richmond, VA",
        "latitude": 37.5407,
        "longitude": -77.4360,
        "description": (
            "A rock thrown up by a passing truck struck the passenger-side windshield "
            "while driving north on the interstate, leaving a six inch crack."
        ),
        "claim_type": "windshield",
        "damage_category": "glass",
        "safety_status": "safe",
    },
    "policy": {
        "policy_number": "POL-2026-00001",
        "vin": "1HGCR2F83HA120491",
        "effective_date": "2025-01-01",
        "expiration_date": "2026-01-01",
        "coverage_limit": 50000.0,
        "deductible": 500.0,
    },
    "photos": [
        {
            "id": 1,
            "perceptual_hash": "ff00ff00ff00ff00",
            "captured_at": "2026-01-10T09:45:00Z",
            "latitude": 37.5407,
            "longitude": -77.4360,
        }
    ],
    "line_items": [
        {
            "category": "parts",
            "description": "OEM windshield with rain sensor",
            "part_type": "oem",
            "part_cost": 852.0,
            "labor_hours": 0,
            "labor_rate": 0,
            "amount": 852.0,
        },
        {
            "category": "labor",
            "description": "Windshield replacement and calibration",
            "part_type": "not_applicable",
            "part_cost": 0,
            "labor_hours": 2.0,
            "labor_rate": 95.0,
            "amount": 190.0,
        },
        {
            "category": "paint_materials",
            "description": "Urethane and moulding kit",
            "part_type": "not_applicable",
            "part_cost": 0,
            "labor_hours": 0,
            "labor_rate": 0,
            "amount": 129.6,
        },
    ],
    "claim_amount": 1171.6,
    "document_confidence": 0.96,
    "extracted_vin": "1HGCR2F83HA120491",
    "phi_present": False,
    "tool_inputs": {
        "query_perceptual_hash_database": {},
        "query_prior_loss_history": {},
        "get_regional_labor_rate_benchmarks": {"postal_code": "94103", "vehicle_make": "honda"},
    },
}


def payload(**overrides) -> dict:
    """A deep copy of the clean baseline claim with optional overrides."""
    data = copy.deepcopy(BASE_PAYLOAD)
    for key, value in overrides.items():
        data[key] = value
    return data


@pytest.fixture(autouse=True)
def service_token(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("APP_SERVICE_TOKEN", TOKEN)
    return TOKEN


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


@pytest.fixture
def chat_client() -> ScriptedChatClient:
    return ScriptedChatClient()


@pytest.fixture
def service(store: InMemoryStore, chat_client: ScriptedChatClient) -> EvaluationService:
    return EvaluationService(Settings.from_env(), store, client=chat_client)


@pytest.fixture
def client(service: EvaluationService):
    app_module.app.dependency_overrides[app_module.get_service] = lambda: service
    app_module.app.state.service = None
    with TestClient(app_module.app) as test_client:
        yield test_client
    app_module.app.dependency_overrides.clear()


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}
