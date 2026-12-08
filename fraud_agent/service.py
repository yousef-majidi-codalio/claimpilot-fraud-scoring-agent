"""Evaluation orchestration: thresholds, graph run, persistence, retrieval."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fraud_agent.config import Settings
from fraud_agent.graph import run_evaluation
from fraud_agent.llm import ChatClient
from fraud_agent.schema import ClaimEvaluationRequest
from fraud_agent.store import Store
from fraud_agent.tools import FraudTools


class EvaluationService:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        tools: FraudTools | None = None,
        client: ChatClient | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.tools = tools or FraudTools(store)
        # Built from the environment unless a caller (the tests) injects one.
        self.client = client or ChatClient(
            settings.ai_base_url,
            settings.ai_api_key,
            settings.ai_model,
            timeout=settings.ai_timeout_seconds,
        )

    def limits(self, request: ClaimEvaluationRequest) -> dict[str, Any]:
        """Resolve the thresholds the decision node applies, from the environment."""
        rules = request.stp_rules
        requested_cap = rules.max_claim_amount if rules else None
        max_fraud_score = (
            rules.max_fraud_score if rules and rules.max_fraud_score is not None else None
        )
        return {
            "max_claim_amount": self.settings.stp_ceiling(requested_cap),
            "max_fraud_score": (
                self.settings.default_max_fraud_score
                if max_fraud_score is None
                else float(max_fraud_score)
            ),
            "min_extraction_confidence": self.settings.min_extraction_confidence,
            "allowed_claim_types": rules.allowed_claim_types if rules else None,
            "exif_hours_tolerance": self.settings.exif_hours_tolerance,
            "exif_miles_tolerance": self.settings.exif_miles_tolerance,
            "max_tool_rounds": self.settings.max_tool_rounds,
        }

    def evaluate(self, request: ClaimEvaluationRequest) -> dict[str, Any]:
        result = run_evaluation(request, self.tools, self.limits(request), self.client)
        result["evaluated_at"] = datetime.now(UTC).isoformat()
        self._record(request, result)
        return result

    def _record(self, request: ClaimEvaluationRequest, result: dict[str, Any]) -> None:
        payload = dict(result)
        payload["photo_hashes"] = [
            photo.perceptual_hash for photo in request.photos if photo.perceptual_hash
        ]
        self.store.record_evaluation(
            {
                "claim_id": request.claim_id,
                "policy_number": request.policy.policy_number,
                "vin": request.policy.vin,
                "incident_date": request.incident.date,
                "composite_score": result["composite_score"],
                "risk_tier": result["risk_tier"],
                "stp_recommendation": result["stp_recommendation"],
                "payload": payload,
            }
        )

    def latest(self, claim_id: str) -> dict[str, Any] | None:
        record = self.store.latest_evaluation(claim_id)
        if record is None:
            return None
        payload = dict(record.get("payload") or {})
        payload.setdefault("claim_id", record.get("claim_id"))
        payload["stored_evaluation"] = {
            "composite_score": record.get("composite_score"),
            "risk_tier": record.get("risk_tier"),
            "stp_recommendation": record.get("stp_recommendation"),
            "created_at": record.get("created_at"),
        }
        return payload
