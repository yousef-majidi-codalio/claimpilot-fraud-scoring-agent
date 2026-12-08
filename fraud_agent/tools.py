"""The agent's three tools, exactly as the capability spec names them.

* :meth:`FraudTools.query_perceptual_hash_database`
* :meth:`FraudTools.query_prior_loss_history`
* :meth:`FraudTools.get_regional_labor_rate_benchmarks`

Each tool returns a plain dict so the LangGraph node state stays serialisable,
and each raises :class:`ToolError` on unusable input — the graph then fails and
the caller fails safe into manual adjuster review.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from fraud_agent.store import Store

MAX_PRIOR_LOSSES = 50
MAX_HASH_CANDIDATES = 500


class ToolError(RuntimeError):
    """A tool could not produce a trustworthy answer."""


def hash_similarity(left: str, right: str) -> float:
    """Similarity coefficient (0.0 - 1.0) between two perceptual hashes.

    Identical hashes score 1.0. Equal-length hexadecimal hashes are compared bit
    by bit (hamming distance over the decoded bits), which is how pHash/dHash
    neighbours are normally scored. Anything else scores 0.0.
    """
    left = (left or "").strip().lower()
    right = (right or "").strip().lower()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if len(left) != len(right):
        return 0.0
    try:
        left_bits = bin(int(left, 16))[2:].zfill(len(left) * 4)
        right_bits = bin(int(right, 16))[2:].zfill(len(right) * 4)
    except ValueError:
        return 0.0
    distance = sum(1 for a, b in zip(left_bits, right_bits, strict=True) if a != b)
    return round(1.0 - (distance / len(left_bits)), 4)


class FraudTools:
    """Tool implementations bound to one signal store."""

    def __init__(self, store: Store) -> None:
        self.store = store

    # -- tool 1 ------------------------------------------------------------
    def query_perceptual_hash_database(
        self,
        image_hashes: list[str] | None = None,
        similarity_threshold: float = 0.9,
        claim_id: str = "",
        **_ignored: Any,
    ) -> dict[str, Any]:
        hashes = [digest for digest in (image_hashes or []) if digest]
        if not hashes:
            return {"checked": 0, "matches": [], "duplicate_detected": False}

        try:
            threshold = float(similarity_threshold)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ToolError(f"similarity_threshold is not a number: {exc}") from exc
        threshold = min(max(threshold, 0.5), 1.0)

        candidates = self.store.photo_hashes(exclude_claim_id=claim_id, limit=MAX_HASH_CANDIDATES)
        matches: list[dict[str, Any]] = []
        for submitted in hashes:
            for other_claim, other_hash in candidates:
                similarity = hash_similarity(submitted, other_hash)
                if similarity >= threshold:
                    matches.append(
                        {
                            "submitted_hash": submitted,
                            "matched_hash": other_hash,
                            "matched_claim_id": other_claim,
                            "similarity": similarity,
                        }
                    )
        matches.sort(key=lambda row: row["similarity"], reverse=True)
        return {
            "checked": len(hashes),
            "threshold": threshold,
            "matches": matches[:10],
            "duplicate_detected": bool(matches),
        }

    # -- tool 2 ------------------------------------------------------------
    def query_prior_loss_history(
        self,
        policy_number: str | None = None,
        vin: str | None = None,
        lookback_months: int | None = 36,
        claim_id: str = "",
        incident_date: date | None = None,
        **_ignored: Any,
    ) -> dict[str, Any]:
        if not (policy_number or vin):
            return {
                "prior_losses": [],
                "prior_loss_count": 0,
                "prior_losses_12_months": 0,
                "policy_age_days": None,
                "prior_siu_flags": 0,
            }

        months = int(lookback_months or 36)
        reference = incident_date or date.today()
        since = reference - timedelta(days=30 * months)
        rows = self.store.prior_evaluations(
            policy_number=policy_number,
            vin=vin,
            since=since,
            exclude_claim_id=claim_id,
        )
        prior: list[dict[str, Any]] = []
        for row in rows[:MAX_PRIOR_LOSSES]:
            incident = row.get("incident_date")
            prior.append(
                {
                    "claim_id": row.get("claim_id"),
                    "incident_date": incident.isoformat() if hasattr(incident, "isoformat") else incident,
                    "composite_score": row.get("composite_score"),
                    "risk_tier": row.get("risk_tier"),
                }
            )

        twelve_months = reference - timedelta(days=365)
        recent = 0
        for row in rows:
            incident = row.get("incident_date")
            if incident is None or (hasattr(incident, "date") and incident >= twelve_months):
                recent += 1

        return {
            "prior_losses": prior,
            "prior_loss_count": len(prior),
            "prior_losses_12_months": recent,
            "lookback_months": months,
            "prior_siu_flags": sum(1 for row in prior if row.get("risk_tier") == "high"),
        }

    # -- tool 3 ------------------------------------------------------------
    def get_regional_labor_rate_benchmarks(
        self,
        postal_code: str | None = None,
        vehicle_make: str | None = None,
        **_ignored: Any,
    ) -> dict[str, Any]:
        # A missing ZIP or make never aborts the evaluation: the store falls back
        # to the regional, make-level and finally national benchmark, and says
        # which one it used in `source`.
        benchmark = self.store.labor_benchmark(postal_code, vehicle_make)
        if "hourly_rate" not in benchmark:
            raise ToolError("No labour benchmark could be resolved.")
        return benchmark


# The declarations the model receives over the standard Chat Completions `tools`
# field. They are the capability spec's three tools, verbatim: the names, the
# required parameters and the documented bounds.
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_perceptual_hash_database",
            "description": (
                "Queries the cross-claim perceptual hash (pHash/dHash) database using image "
                "hashes generated from uploaded vehicle damage photos to identify duplicate or "
                "recycled collision images across past claims."
            ),
            "parameters": {
                "type": "object",
                "required": ["image_hashes"],
                "properties": {
                    "image_hashes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of hexadecimal perceptual hash strings computed from the "
                            "submitted damage photos."
                        ),
                    },
                    "similarity_threshold": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 1,
                        "default": 0.9,
                        "description": (
                            "Minimum similarity coefficient threshold (0.5 to 1.0) for matching "
                            "historical photos."
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_prior_loss_history",
            "description": (
                "Queries the policy and loss history repository for prior claims filed under the "
                "policyholder or vehicle VIN, tracking loss frequency, prior SIU referrals, and "
                "policy inception duration."
            ),
            "parameters": {
                "type": "object",
                "required": ["policy_number", "vin"],
                "properties": {
                    "vin": {
                        "type": "string",
                        "description": "17-character vehicle identification number.",
                    },
                    "policy_number": {
                        "type": "string",
                        "description": "Insurance policy number.",
                    },
                    "lookback_months": {
                        "type": "integer",
                        "default": 36,
                        "description": "Number of historical months to query for prior loss events.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_regional_labor_rate_benchmarks",
            "description": (
                "Retrieves certified body shop prevailing labor rates and paint materials cost "
                "percentiles for a specific postal/ZIP code and vehicle make to identify inflated "
                "repair estimates."
            ),
            "parameters": {
                "type": "object",
                "required": ["postal_code", "vehicle_make"],
                "properties": {
                    "postal_code": {
                        "type": "string",
                        "description": "5-digit ZIP code of the repair facility or incident location.",
                    },
                    "vehicle_make": {
                        "type": "string",
                        "description": (
                            "Vehicle make (e.g., Honda, Ford, Tesla) for labor specialization "
                            "benchmarking."
                        ),
                    },
                },
            },
        },
    },
]


def execute_tool(tools: FraudTools, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run one allowlisted tool call. Anything else is rejected, not executed."""
    if name == "query_perceptual_hash_database":
        return tools.query_perceptual_hash_database(**arguments)
    if name == "query_prior_loss_history":
        return tools.query_prior_loss_history(**arguments)
    if name == "get_regional_labor_rate_benchmarks":
        return tools.get_regional_labor_rate_benchmarks(**arguments)
    raise ToolError(f"Unknown tool: {name}")
