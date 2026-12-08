"""The LangGraph evaluation graph.

Flow::

    START -> gather_signals -> llm_assess -> decide_stp -> summarise -> END

`gather_signals` invokes the agent's three tools and detects EXIF contradictions.
`llm_assess` is the model call: it reads the project prompt and schema files,
runs the model's tool loop and validates the verdict. `decide_stp` applies the
ordered straight-through-processing boundaries deterministically — whatever the
model recommended — and `summarise` shapes the documented response contract.

Any tool error, provider failure or schema violation aborts the run, so the
service can fail safe into manual adjuster review.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from fraud_agent import scoring
from fraud_agent.llm import ChatClient, assess_with_tools, read_prompt, read_schema
from fraud_agent.schema import ClaimEvaluationRequest
from fraud_agent.tools import TOOL_SPECS, FraudTools, ToolError, execute_tool


class EvaluationState(TypedDict, total=False):
    claim_id: str
    incident: dict[str, Any]
    policy: dict[str, Any]
    photos: list[dict[str, Any]]
    line_items: list[dict[str, Any]]
    phi_present: bool
    claim_type: str | None
    amount: float
    extraction: dict[str, Any]
    extracted_vin: str | None
    tool_inputs: dict[str, Any]
    limits: dict[str, Any]
    signals: dict[str, Any]
    exif_codes: list[str]
    exif_flags: list[dict[str, str]]
    contributions: dict[str, float]
    flags: list[dict[str, str]]
    score: int
    tier: str
    reasons: list[str]
    recommendation: str
    action: str
    summary: str


def _tool_inputs_from(state: EvaluationState) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    supplied = state.get("tool_inputs") or {}
    return (
        supplied.get("query_perceptual_hash_database") or {},
        supplied.get("query_prior_loss_history") or {},
        supplied.get("get_regional_labor_rate_benchmarks") or {},
    )


def _assistant_payload(state: EvaluationState, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the model sees: the claim telemetry plus the deterministic signals.

    PHI is excluded here as well as upstream: no clinical text, document body or
    patient identifier is part of this payload, so no medical detail can reach the
    explainability fields.
    """
    signals = state.get("signals") or {}
    limits = state.get("limits") or {}
    payload: dict[str, Any] = {
        "claim_id": state.get("claim_id"),
        "incident": state.get("incident") or {},
        "policy": state.get("policy") or {},
        "photos": state.get("photos") or [],
        "line_items": state.get("line_items") or [],
        "claim_amount": state.get("amount"),
        "phi_present": bool(state.get("phi_present")),
        "extraction": state.get("extraction") or {},
        "extracted_vin": state.get("extracted_vin"),
        "exif_anomalies": state.get("exif_codes") or [],
        "tool_results": {
            "query_perceptual_hash_database": signals.get("perceptual_hash") or {},
            "query_prior_loss_history": signals.get("prior_loss_history") or {},
            "get_regional_labor_rate_benchmarks": signals.get("labor_benchmark") or {},
        },
        "thresholds": {
            "max_claim_amount": limits.get("max_claim_amount"),
            "max_fraud_score": limits.get("max_fraud_score"),
            "min_extraction_confidence": limits.get("min_extraction_confidence"),
            "allowed_claim_types": limits.get("allowed_claim_types"),
        },
    }
    if schema is not None:
        payload["output_json_schema"] = schema
    return payload


def build_graph(tools: FraudTools, client: ChatClient):
    """Compile the agent graph around a tool box and a provider client."""

    def gather_signals(state: EvaluationState) -> dict[str, Any]:
        hash_inputs, history_inputs, labor_inputs = _tool_inputs_from(state)

        hashes = list(hash_inputs.get("image_hashes") or [])
        if not hashes:
            hashes = [
                photo["perceptual_hash"]
                for photo in state.get("photos", [])
                if photo.get("perceptual_hash")
            ]

        limits = state.get("limits") or {}
        try:
            hash_result = tools.query_perceptual_hash_database(
                image_hashes=hashes,
                similarity_threshold=float(hash_inputs.get("similarity_threshold") or 0.9),
                claim_id=state["claim_id"],
            )
            history_result = tools.query_prior_loss_history(
                policy_number=history_inputs.get("policy_number")
                or (state.get("policy") or {}).get("policy_number"),
                vin=history_inputs.get("vin") or (state.get("policy") or {}).get("vin"),
                lookback_months=int(history_inputs.get("lookback_months") or 36),
                claim_id=state["claim_id"],
                incident_date=_incident_date(state),
            )
            benchmark = tools.get_regional_labor_rate_benchmarks(
                postal_code=labor_inputs.get("postal_code"),
                vehicle_make=labor_inputs.get("vehicle_make"),
            )
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - any tool crash must fail safe
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

        exif_codes, exif_flags = scoring.detect_exif_anomalies(
            state.get("incident") or {},
            state.get("photos") or [],
            hours_tolerance=float(limits.get("exif_hours_tolerance", 48)),
            miles_tolerance=float(limits.get("exif_miles_tolerance", 50)),
        )

        return {
            "signals": {
                "perceptual_hash": hash_result,
                "prior_loss_history": history_result,
                "labor_benchmark": benchmark,
            },
            "exif_codes": exif_codes,
            "exif_flags": exif_flags,
        }

    def llm_assess(state: EvaluationState) -> dict[str, Any]:
        """One model conversation: the project prompt, the claim, the tool loop."""
        limits = state.get("limits") or {}
        # Both files are read here, on every evaluation — never cached.
        prompt = read_prompt()
        schema = read_schema()

        verdict = assess_with_tools(
            client,
            system_prompt=prompt,
            user_payload=_assistant_payload(state, schema),
            tool_specs=TOOL_SPECS,
            executor=lambda name, arguments: execute_tool(tools, name, arguments),
            schema=schema,
            max_rounds=int(limits.get("max_tool_rounds", 4)),
        )

        score = int(verdict["composite_score"])
        return {
            "score": score,
            # The tier is recomputed from the score: the model's label is not trusted.
            "tier": scoring.tier_for(score),
            "contributions": verdict.get("feature_contributions") or {},
            "flags": _normalise_flags(verdict.get("explainability_flags")),
            "summary": str(verdict.get("evaluation_summary") or ""),
        }

    def decide_stp(state: EvaluationState) -> dict[str, Any]:
        limits = state.get("limits") or {}
        signals = state.get("signals") or {}
        duplicate_detected = bool((signals.get("perceptual_hash") or {}).get("duplicate_detected"))

        reasons, boundary_flags, recommendation, action = scoring.evaluate_boundaries(
            amount=float(state.get("amount") or 0.0),
            score=int(state.get("score") or 0),
            phi_present=bool(state.get("phi_present")),
            policy_vin=(state.get("policy") or {}).get("vin"),
            extracted_vin=state.get("extracted_vin"),
            document_confidence=(state.get("extraction") or {}).get("document_confidence"),
            duplicate_detected=duplicate_detected,
            exif_codes=set(state.get("exif_codes") or []),
            claim_type=state.get("claim_type"),
            max_claim_amount=float(limits.get("max_claim_amount", 2000.0)),
            max_fraud_score=float(limits.get("max_fraud_score", 29.0)),
            min_extraction_confidence=float(limits.get("min_extraction_confidence", 0.85)),
            allowed_claim_types=limits.get("allowed_claim_types"),
        )

        flags = _merge_flags(
            state.get("flags") or [],
            [
                *(state.get("exif_flags") or []),
                *boundary_flags,
                *_reason_flags(reasons),
            ],
        )
        return {
            "reasons": reasons,
            "flags": flags,
            "recommendation": recommendation,
            "action": action,
        }

    def summarise(state: EvaluationState) -> dict[str, Any]:
        summary = str(state.get("summary") or "").strip()
        if not summary:
            summary = (
                f"Composite fraud risk {int(state.get('score') or 0)}/100 "
                f"({state.get('tier') or 'low'}); verdict {state.get('recommendation')}."
            )
        return {"summary": summary}

    graph = StateGraph(EvaluationState)
    graph.add_node("gather_signals", gather_signals)
    graph.add_node("llm_assess", llm_assess)
    graph.add_node("decide_stp", decide_stp)
    graph.add_node("summarise", summarise)
    graph.add_edge(START, "gather_signals")
    graph.add_edge("gather_signals", "llm_assess")
    graph.add_edge("llm_assess", "decide_stp")
    graph.add_edge("decide_stp", "summarise")
    graph.add_edge("summarise", END)
    return graph.compile()


def _normalise_flags(raw: Any) -> list[dict[str, str]]:
    flags: list[dict[str, str]] = []
    for flag in raw or []:
        if not isinstance(flag, dict):
            continue
        flags.append(
            {
                "code": str(flag.get("code") or ""),
                "severity": str(flag.get("severity") or "info"),
                "message": str(flag.get("message") or ""),
                "evidence": str(flag.get("evidence") or ""),
            }
        )
    return flags


def _merge_flags(*groups: list[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    seen: set[str] = set()
    for group in groups:
        for flag in group:
            code = flag.get("code") or ""
            if code in seen:
                continue
            seen.add(code)
            merged.append(flag)
    return merged


# Boundary breaches the deterministic layer must show even when the model's own
# explainability list omitted them.
_REASON_FLAGS: dict[str, tuple[str, str, str]] = {
    "bodily_injury_phi_present": (
        "BODILY_INJURY_PHI_PRESENT",
        "critical",
        "Bodily injury documentation present; straight-through processing is unavailable.",
    ),
    "duplicate_photo_match": (
        "DUPLICATE_PHOTO_MATCH",
        "critical",
        "Damage photos match images already submitted on another claim.",
    ),
    "extraction_confidence_below_threshold": (
        "LOW_EXTRACTION_CONFIDENCE",
        "warning",
        "Document extraction confidence is below the required floor.",
    ),
}


def _reason_flags(reasons: list[str]) -> list[dict[str, str]]:
    flags: list[dict[str, str]] = []
    for reason in reasons:
        key = reason.split(" ", 1)[0]
        entry = _REASON_FLAGS.get(key)
        if entry is None:
            continue
        code, severity, message = entry
        flags.append(scoring.make_flag(code, severity, message, reason))
    return flags


def _incident_date(state: EvaluationState):
    from datetime import date

    raw = (state.get("incident") or {}).get("date")
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        try:
            return date.fromisoformat(raw)
        except ValueError:
            return None
    return None


def initial_state(request: ClaimEvaluationRequest, limits: dict[str, Any]) -> EvaluationState:
    """Flatten the request into the graph's state."""
    incident = request.incident.model_dump(mode="json")
    policy = request.policy.model_dump(mode="json")
    line_items = [item.model_dump(mode="json") for item in request.line_items]
    extraction: dict[str, Any] = {}
    if request.document_confidence is not None:
        extraction["document_confidence"] = request.document_confidence
    if request.extraction_variance is not None:
        extraction["reconciliation_variance"] = request.extraction_variance
        extraction["mathematically_reconciled"] = abs(request.extraction_variance) <= 1.0

    return EvaluationState(
        claim_id=request.claim_id,
        incident=incident,
        policy=policy,
        photos=[photo.model_dump(mode="json") for photo in request.photos],
        line_items=line_items,
        phi_present=bool(request.phi_present),
        claim_type=incident.get("claim_type"),
        amount=scoring.claim_amount(line_items, request.claim_amount),
        extraction=extraction,
        extracted_vin=request.extracted_vin,
        tool_inputs=request.tool_inputs.model_dump(mode="json"),
        limits=limits,
    )


def run_evaluation(
    request: ClaimEvaluationRequest,
    tools: FraudTools,
    limits: dict[str, Any],
    client: ChatClient,
) -> dict[str, Any]:
    """Execute the graph once and shape the documented output contract."""
    state = build_graph(tools, client).invoke(initial_state(request, limits))
    return {
        "claim_id": state["claim_id"],
        "composite_score": int(state["score"]),
        "risk_tier": state["tier"],
        "stp_recommendation": state["recommendation"],
        "stp_disqualification_reasons": state["reasons"],
        "explainability_flags": state["flags"],
        "feature_contributions": state["contributions"],
        "evaluation_summary": state["summary"],
        "recommended_action": state["action"],
        "agent_status": "completed",
        "tool_results": {
            "query_perceptual_hash_database": state["signals"]["perceptual_hash"],
            "query_prior_loss_history": state["signals"]["prior_loss_history"],
            "get_regional_labor_rate_benchmarks": state["signals"]["labor_benchmark"],
        },
    }
