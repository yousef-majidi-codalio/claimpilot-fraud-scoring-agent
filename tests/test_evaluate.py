"""`POST /evaluate` end to end: the graph, the three tools and the STP verdict."""

from __future__ import annotations

from conftest import payload

from fraud_agent.tools import ToolError

CONTRIBUTION_KEYS = {
    "photo_metadata_score",
    "duplicate_hash_score",
    "estimate_heuristic_score",
    "policy_history_score",
    "narrative_consistency_score",
}


def evaluate(client, auth, body):
    response = client.post("/evaluate", json=body, headers=auth)
    assert response.status_code == 200, response.text
    return response.json()


def test_clean_claim_is_auto_approvable(client, auth):
    result = evaluate(client, auth, payload())

    assert result["claim_id"] == "CP-10001"
    assert result["risk_tier"] == "low"
    assert result["composite_score"] < 30
    assert result["stp_recommendation"] == "stp_eligible"
    assert result["recommended_action"] == "auto_approve"
    assert result["stp_disqualification_reasons"] == []
    assert set(result["feature_contributions"]) == CONTRIBUTION_KEYS
    assert result["agent_status"] == "completed"
    assert result["evaluation_summary"].startswith("Composite fraud risk")
    assert result["evaluated_at"]


def test_the_response_carries_every_tool_result(client, auth):
    result = evaluate(client, auth, payload())

    tools = result["tool_results"]
    assert tools["query_perceptual_hash_database"]["checked"] == 1
    assert tools["query_prior_loss_history"]["prior_loss_count"] == 0
    assert tools["get_regional_labor_rate_benchmarks"]["hourly_rate"] == 95.0


def test_a_claim_over_the_cap_is_routed_to_an_adjuster(client, auth):
    result = evaluate(client, auth, payload(claim_amount=4200.0))

    assert result["stp_recommendation"] == "manual_review_required"
    assert result["recommended_action"] == "route_to_adjuster"
    reasons = result["stp_disqualification_reasons"]
    assert any(reason.startswith("claim_amount_exceeds_threshold") for reason in reasons)
    assert "CLAIM_AMOUNT_EXCEEDS_THRESHOLD" in {flag["code"] for flag in result["explainability_flags"]}


def test_manager_rules_can_tighten_the_cap(client, auth):
    body = payload(stp_rules={"max_claim_amount": 500.0, "max_fraud_score": 29})
    result = evaluate(client, auth, body)

    assert result["stp_recommendation"] == "manual_review_required"
    assert any("500.00" in reason for reason in result["stp_disqualification_reasons"])


def test_the_system_ceiling_wins_over_a_generous_manager_rule(client, auth):
    body = payload(claim_amount=6000.0, stp_rules={"max_claim_amount": 999999})
    result = evaluate(client, auth, body)

    assert any("$5,000.00" in reason for reason in result["stp_disqualification_reasons"])


def test_bodily_injury_phi_blocks_stp(client, auth):
    result = evaluate(client, auth, payload(phi_present=True))

    assert result["stp_recommendation"] != "stp_eligible"
    assert "bodily_injury_phi_present" in result["stp_disqualification_reasons"]
    assert "BODILY_INJURY_PHI_PRESENT" in {flag["code"] for flag in result["explainability_flags"]}
    # PHI never leaks a medical narrative into the explainability payload.
    assert all("diagnosis" not in str(flag).lower() for flag in result["explainability_flags"])


def test_a_reused_damage_photo_escalates_to_the_siu(client, auth):
    evaluate(client, auth, payload(claim_id="CP-20001"))

    second = evaluate(client, auth, payload(claim_id="CP-20002"))

    assert second["recommended_action"] == "refer_to_siu"
    assert second["stp_recommendation"] == "siu_escalation_recommended"
    assert "DUPLICATE_PHOTO_MATCH" in {flag["code"] for flag in second["explainability_flags"]}
    assert "duplicate_photo_match" in second["stp_disqualification_reasons"]


def test_a_vin_mismatch_blocks_stp(client, auth):
    result = evaluate(client, auth, payload(extracted_vin="1FTFW1ED4MFA83921"))

    assert "vin_mismatch" in result["stp_disqualification_reasons"]
    assert "VIN_MISMATCH" in {flag["code"] for flag in result["explainability_flags"]}


def test_low_extraction_confidence_blocks_stp(client, auth):
    result = evaluate(client, auth, payload(document_confidence=0.62))

    assert any(
        reason.startswith("extraction_confidence_below_threshold")
        for reason in result["stp_disqualification_reasons"]
    )
    assert "LOW_EXTRACTION_CONFIDENCE" in {flag["code"] for flag in result["explainability_flags"]}


def test_an_unreconciled_estimate_is_flagged(client, auth):
    result = evaluate(client, auth, payload(extraction_variance=18.4))

    assert "ESTIMATE_MATH_MISMATCH" in {flag["code"] for flag in result["explainability_flags"]}


def test_an_inflated_labour_rate_raises_the_score(client, auth):
    body = payload(
        line_items=[
            {
                "category": "labor",
                "description": "Frame straightening",
                "part_type": "not_applicable",
                "part_cost": 0,
                "labor_hours": 6.0,
                "labor_rate": 240.0,
                "amount": 1440.0,
            }
        ],
        claim_amount=1440.0,
    )
    result = evaluate(client, auth, body)

    assert "LABOR_RATE_INFLATED" in {flag["code"] for flag in result["explainability_flags"]}
    assert result["feature_contributions"]["estimate_heuristic_score"] == 45.0


def test_exif_contradictions_are_flagged(client, auth):
    body = payload(
        photos=[
            {
                "id": 9,
                "perceptual_hash": "aa11aa11aa11aa11",
                "captured_at": "2025-11-02T08:00:00Z",
                "latitude": 40.7128,
                "longitude": -74.0060,
            }
        ]
    )
    result = evaluate(client, auth, body)

    codes = {flag["code"] for flag in result["explainability_flags"]}
    assert {"EXIF_TIMESTAMP_ANOMALY", "EXIF_LOCATION_ANOMALY"} <= codes
    assert "exif_spatial_temporal_contradiction" in result["stp_disqualification_reasons"]


def test_a_missing_postal_code_still_evaluates_with_the_national_benchmark(client, auth):
    body = payload(tool_inputs={"get_regional_labor_rate_benchmarks": {}})

    result = evaluate(client, auth, body)

    benchmark = result["tool_results"]["get_regional_labor_rate_benchmarks"]
    assert benchmark["hourly_rate"] == 95.0
    assert benchmark["source"] == "national_default"
    assert result["agent_status"] == "completed"


def test_prior_losses_are_discovered_from_stored_evaluations(client, auth):
    evaluate(client, auth, payload(claim_id="CP-30001"))

    second = evaluate(client, auth, payload(claim_id="CP-30002"))

    history = second["tool_results"]["query_prior_loss_history"]
    assert history["prior_loss_count"] == 1
    assert history["prior_losses"][0]["claim_id"] == "CP-30001"


def test_a_stored_evaluation_can_be_read_back(client, auth):
    evaluate(client, auth, payload())

    response = client.get("/evaluations/CP-10001", headers=auth)

    assert response.status_code == 200
    body = response.json()
    assert body["claim_id"] == "CP-10001"
    assert body["stored_evaluation"]["risk_tier"] == "low"


def test_an_unknown_claim_has_no_stored_evaluation(client, auth):
    assert client.get("/evaluations/CP-99999", headers=auth).status_code == 404


def test_a_tool_failure_fails_safe_with_503(client, auth, service, monkeypatch):
    def explode(**_kwargs):
        raise ToolError("hash registry unavailable")

    monkeypatch.setattr(service.tools, "query_perceptual_hash_database", explode)

    response = client.post("/evaluate", json=payload(), headers=auth)

    assert response.status_code == 503
    assert response.json()["error"] == "agent_failed"
    # No evaluation was invented for the claim.
    assert client.get("/evaluations/CP-10001", headers=auth).status_code == 404


def test_an_unexpected_tool_crash_also_fails_safe(client, auth, service, monkeypatch):
    def explode(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(service.tools, "get_regional_labor_rate_benchmarks", explode)

    assert client.post("/evaluate", json=payload(), headers=auth).status_code == 503
