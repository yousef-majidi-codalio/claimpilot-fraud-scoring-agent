"""Deterministic rules the agent applies on top of the model's assessment.

The model scores the claim; these functions decide what the score is allowed to
do. They perform no I/O and call no model, so every hard boundary from the PRD
is exhaustively testable and cannot be talked around by a persuasive answer:

* photo EXIF contradictions (``> 48 hours`` or ``> 50 miles``) are detected here,
  not judged by the model;
* the risk tier is recomputed from the final score (0-29 low, 30-69 medium,
  70-100 high);
* the straight-through-processing boundaries are evaluated in order, and any
  breach forces ``manual_review_required`` / ``route_to_adjuster`` regardless of
  what the model recommended.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime, time
from typing import Any

MAX_ESTIMATE_VARIANCE = 1.00
EARTH_RADIUS_MILES = 3958.8


def make_flag(code: str, severity: str, message: str, evidence: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message, "evidence": evidence}


def tier_for(score: int) -> str:
    """The only tier mapping the pipeline trusts."""
    if score >= 70:
        return "high"
    if score >= 30:
        return "medium"
    return "low"


def claim_amount(line_items: list[dict[str, Any]], explicit: float | None) -> float:
    """The claimed amount: the caller's figure, else the sum of the line items."""
    if explicit is not None:
        return float(explicit)
    total = 0.0
    for item in line_items:
        amount = item.get("amount")
        if amount is not None:
            total += float(amount)
            continue
        parts = float(item.get("part_cost") or 0.0)
        hours = float(item.get("labor_hours") or 0.0)
        rate = float(item.get("labor_rate") or 0.0)
        total += parts + (hours * rate)
    return round(total, 2)


def _incident_datetime(incident: dict[str, Any]) -> datetime | None:
    raw_date = incident.get("date")
    if not raw_date:
        return None
    if isinstance(raw_date, str):
        try:
            parsed_date = date.fromisoformat(raw_date)
        except ValueError:
            return None
    elif isinstance(raw_date, date):
        parsed_date = raw_date
    else:  # pragma: no cover - pydantic already normalises this
        return None
    raw_time = (incident.get("time") or "12:00").strip() or "12:00"
    match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", raw_time)
    hour, minute, second = (12, 0, 0)
    if match:
        hour = min(int(match.group(1)), 23)
        minute = min(int(match.group(2)), 59)
        second = int(match.group(3) or 0)
    return datetime.combine(parsed_date, time(hour, minute, second, tzinfo=UTC))


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


def distance_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = phi2 - phi1
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    return EARTH_RADIUS_MILES * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def detect_exif_anomalies(
    incident: dict[str, Any],
    photos: list[dict[str, Any]],
    *,
    hours_tolerance: float,
    miles_tolerance: float,
) -> tuple[list[str], list[dict[str, str]]]:
    """The PRD's EXIF hard boundary, computed from the photo metadata itself.

    Returns the anomaly codes and their explainability flags. A capture time more
    than ``hours_tolerance`` away from the reported incident, or GPS coordinates
    more than ``miles_tolerance`` away, is a contradiction — it is never left to
    the model to notice.
    """
    codes: list[str] = []
    flags: list[dict[str, str]] = []
    if not photos:
        return codes, flags

    incident_at = _incident_datetime(incident)
    for photo in photos:
        captured = _as_datetime(photo.get("captured_at"))
        if captured is not None and incident_at is not None:
            delta_hours = abs((captured - incident_at).total_seconds()) / 3600.0
            if delta_hours > hours_tolerance and "EXIF_TIMESTAMP_ANOMALY" not in codes:
                codes.append("EXIF_TIMESTAMP_ANOMALY")
                flags.append(
                    make_flag(
                        "EXIF_TIMESTAMP_ANOMALY",
                        "warning",
                        "Photo capture time does not match the reported incident time.",
                        f"captured_at={captured.isoformat()} delta_hours={delta_hours:.1f}",
                    )
                )

        lat, lon = photo.get("latitude"), photo.get("longitude")
        inc_lat, inc_lon = incident.get("latitude"), incident.get("longitude")
        if None not in (lat, lon, inc_lat, inc_lon):
            miles = distance_miles(float(lat), float(lon), float(inc_lat), float(inc_lon))
            if miles > miles_tolerance and "EXIF_LOCATION_ANOMALY" not in codes:
                codes.append("EXIF_LOCATION_ANOMALY")
                flags.append(
                    make_flag(
                        "EXIF_LOCATION_ANOMALY",
                        "warning",
                        "Photo GPS coordinates are far from the reported incident location.",
                        f"distance_miles={miles:.1f}",
                    )
                )
    return codes, flags


def vin_mismatch(policy_vin: str | None, extracted_vin: str | None) -> bool:
    if not policy_vin or not extracted_vin:
        return False
    return policy_vin.strip().upper() != extracted_vin.strip().upper()


def evaluate_boundaries(
    *,
    amount: float,
    score: int,
    phi_present: bool,
    policy_vin: str | None,
    extracted_vin: str | None,
    document_confidence: float | None,
    duplicate_detected: bool,
    exif_codes: set[str],
    claim_type: str | None,
    max_claim_amount: float,
    max_fraud_score: float,
    min_extraction_confidence: float,
    allowed_claim_types: list[str] | None,
) -> tuple[list[str], list[dict[str, str]], str, str]:
    """Ordered hard-boundary evaluation; returns reasons, flags and the verdict."""
    reasons: list[str] = []
    flags: list[dict[str, str]] = []

    if amount > max_claim_amount:
        reasons.append(
            f"claim_amount_exceeds_threshold (${amount:,.2f} > ${max_claim_amount:,.2f})"
        )
        flags.append(
            make_flag(
                "CLAIM_AMOUNT_EXCEEDS_THRESHOLD",
                "warning",
                "Claim amount exceeds the configured straight-through processing cap.",
                f"amount={amount:.2f} cap={max_claim_amount:.2f}",
            )
        )

    if score >= max_fraud_score:
        reasons.append(f"fraud_score_at_or_above_threshold ({score} >= {max_fraud_score:g})")

    if phi_present:
        reasons.append("bodily_injury_phi_present")

    if vin_mismatch(policy_vin, extracted_vin):
        reasons.append("vin_mismatch")
        flags.append(
            make_flag(
                "VIN_MISMATCH",
                "critical",
                "The VIN extracted from the estimate does not match the insured vehicle.",
                f"policy_vin={policy_vin} extracted_vin={extracted_vin}",
            )
        )

    if document_confidence is not None and float(document_confidence) < min_extraction_confidence:
        reasons.append(
            f"extraction_confidence_below_threshold "
            f"({float(document_confidence):.2f} < {min_extraction_confidence:.2f})"
        )

    if duplicate_detected:
        reasons.append("duplicate_photo_match")

    if {"EXIF_TIMESTAMP_ANOMALY", "EXIF_LOCATION_ANOMALY"} <= exif_codes:
        reasons.append("exif_spatial_temporal_contradiction")

    if allowed_claim_types and claim_type and claim_type not in allowed_claim_types:
        reasons.append(f"claim_type_not_allowed ({claim_type})")

    if score >= 70 or duplicate_detected:
        recommendation, action = "siu_escalation_recommended", "refer_to_siu"
    elif reasons:
        recommendation, action = "manual_review_required", "route_to_adjuster"
    else:
        recommendation, action = "stp_eligible", "auto_approve"

    return reasons, flags, recommendation, action
