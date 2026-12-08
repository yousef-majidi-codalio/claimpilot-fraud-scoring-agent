"""HTTP entry point for the fraud risk scoring agent.

Routes
------
* ``GET  /health``                 – unauthenticated liveness probe.
* ``GET  /internal/peers``         – bearer token; one real call per peer.
* ``POST /evaluate``               – bearer token; run the graph for one claim.
* ``GET  /evaluations/{claim_id}`` – bearer token; latest stored evaluation.

Every route except ``/health`` rejects a request without
``Authorization: Bearer $APP_SERVICE_TOKEN``.
"""

from __future__ import annotations

from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from fraud_agent.auth import require_service_token
from fraud_agent.config import Settings
from fraud_agent.llm import InsufficientCredits, LlmError
from fraud_agent.peers import probe_peers
from fraud_agent.schema import ClaimEvaluationRequest
from fraud_agent.service import EvaluationService
from fraud_agent.store import build_store
from fraud_agent.tools import ToolError

app = FastAPI(title="ClaimPilot fraud risk scoring agent", version="1.0.0")


def get_service(request: Request) -> EvaluationService:
    """Lazily built, per-process evaluation service (overridable in tests)."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        settings = Settings.from_env()
        service = EvaluationService(settings, build_store(settings.database_url))
        request.app.state.service = service
    return service


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "fraud-scoring-agent"}


@app.get("/internal/peers", dependencies=[Depends(require_service_token)])
def peers() -> dict[str, Any]:
    return {"peers": probe_peers(Settings.from_env())}


@app.post("/evaluate", dependencies=[Depends(require_service_token)])
def evaluate(
    payload: ClaimEvaluationRequest,
    service: EvaluationService = Depends(get_service),
) -> JSONResponse:
    try:
        result = service.evaluate(payload)
    except InsufficientCredits as exc:
        # The AI account is out of credits: not a scoring failure, and never
        # retried. The main app shows this sentence to the user.
        return JSONResponse(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            content={"error": "insufficient_credits", "detail": str(exc)},
        )
    except (LlmError, ToolError) as exc:
        # Fail safe: the main application routes the claim to a human adjuster.
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "agent_failed", "detail": str(exc)},
        )
    return JSONResponse(status_code=status.HTTP_200_OK, content=result)


@app.get("/evaluations/{claim_id}", dependencies=[Depends(require_service_token)])
def latest_evaluation(
    claim_id: str,
    service: EvaluationService = Depends(get_service),
) -> dict[str, Any]:
    record = service.latest(claim_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation stored for this claim.",
        )
    return record


if __name__ == "__main__":
    settings = Settings.from_env()
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
