"""Request models for the claim payload posted by the main application.

The shape mirrors `FraudScoring::Client#payload` in the Rails application
(`server/app/services/fraud_scoring/client.rb`): claim telemetry, the policy
record, the uploaded photos with their EXIF metadata, the extracted estimate
line items and the three tool inputs. Every field is optional except the claim
identifier so a partially populated claim still scores instead of erroring.
"""

from __future__ import annotations

from datetime import date as DateType
from datetime import datetime as DateTimeType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Incident(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: DateType | None = None
    time: str | None = None
    location: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    description: str | None = None
    claim_type: str | None = None
    damage_category: str | None = None
    safety_status: str | None = None


class Policy(BaseModel):
    model_config = ConfigDict(extra="allow")

    policy_number: str | None = None
    vin: str | None = None
    effective_date: DateType | None = None
    expiration_date: DateType | None = None
    coverage_limit: float | None = None
    deductible: float | None = None


class Photo(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int | str | None = None
    perceptual_hash: str | None = None
    captured_at: DateTimeType | None = None
    latitude: float | None = None
    longitude: float | None = None


class LineItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    category: str | None = None
    description: str | None = None
    part_type: str | None = None
    part_cost: float | None = None
    labor_hours: float | None = None
    labor_rate: float | None = None
    amount: float | None = None


class ToolInputs(BaseModel):
    """Inputs the agent hands to its three tools, as supplied by the caller."""

    model_config = ConfigDict(extra="allow")

    query_perceptual_hash_database: dict[str, Any] = Field(default_factory=dict)
    query_prior_loss_history: dict[str, Any] = Field(default_factory=dict)
    get_regional_labor_rate_benchmarks: dict[str, Any] = Field(default_factory=dict)


class StpRules(BaseModel):
    """Manager-configured thresholds; omitted values fall back to the settings."""

    model_config = ConfigDict(extra="allow")

    max_claim_amount: float | None = None
    max_fraud_score: float | None = None
    allowed_claim_types: list[str] | None = None


class ClaimEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    claim_id: str
    incident: Incident = Field(default_factory=Incident)
    policy: Policy = Field(default_factory=Policy)
    photos: list[Photo] = Field(default_factory=list)
    line_items: list[LineItem] = Field(default_factory=list)
    phi_present: bool | None = False
    claim_amount: float | None = None
    document_confidence: float | None = None
    extraction_variance: float | None = None
    extracted_vin: str | None = None
    stp_rules: StpRules | None = None
    tool_inputs: ToolInputs = Field(default_factory=ToolInputs)
