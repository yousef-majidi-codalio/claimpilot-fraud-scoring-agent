# fraud-scoring-agent

ClaimPilot's **Automated Fraud Risk Scoring Engine** — the long-running Python
LangGraph agent that scores one submitted auto claim and answers with the
composite risk score, the risk tier, the reasons behind it and whether the claim
may be straight-through processed.

## Why it is a separate service

The scoring engine is a LangGraph agent with its own tool registry and its own
signal history (photo hashes, prior losses, labour benchmarks), so it runs as its
own process instead of inside the Rails request cycle.

## HTTP surface

| Route | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | none | Liveness probe for the platform. |
| `GET /internal/peers` | bearer | One real call per peer; `{"peers": {"main-app": true}}`. |
| `POST /evaluate` | bearer | Run the graph for one claim and return the documented contract. |
| `GET /evaluations/{claim_id}` | bearer | The latest evaluation stored for that claim. |

Every route except `/health` requires `Authorization: Bearer $APP_SERVICE_TOKEN`.
A blank `APP_SERVICE_TOKEN` rejects every internal request, and the comparison is
constant-time.

## The graph

```
START -> gather_signals -> score_signals -> decide_stp -> summarise -> END
```

`gather_signals` invokes the three tools the capability spec names:

1. `query_perceptual_hash_database(image_hashes, similarity_threshold)` — cross-claim
   duplicate damage photos, scored by hamming similarity over the hashes.
2. `query_prior_loss_history(policy_number, vin, lookback_months)` — earlier
   evaluations for the same policy or VIN (policy inception proximity, loss
   frequency, prior high-risk outcomes).
3. `get_regional_labor_rate_benchmarks(postal_code, vehicle_make)` — prevailing
   hourly labour rate and 90th-percentile paint/materials cost.

`score_signals` produces the five weighted sub-scores
(`photo_metadata_score` 0.20, `duplicate_hash_score` 0.30,
`estimate_heuristic_score` 0.20, `policy_history_score` 0.20,
`narrative_consistency_score` 0.10) and the explainability flags.
`decide_stp` applies the ordered hard boundaries — amount cap (never above the
`SYSTEM_MAX_STP_AMOUNT` ceiling), fraud score, bodily injury/PHI, VIN mismatch,
extraction confidence, duplicate photo, EXIF contradiction, allowed claim types —
and returns `stp_eligible` / `manual_review_required` /
`siu_escalation_recommended` with every breached rule listed.

### Fail safe

Any tool error or unexpected exception aborts the run and answers `503
{"error": "agent_failed"}`. Nothing is invented and nothing is stored, so the
calling application flags the claim `fraud_agent_failed` and routes it to a human
adjuster.

## Configuration

Every value comes from the environment; see `.env.example` for the full list.
`HOST`/`PORT` are the bind address, `DATABASE_URL` the signal store (unset = in
memory), `APP_SERVICE_TOKEN` the shared secret and `MAIN_APP_URL` the peer base
URL.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q     # tests
.venv/bin/ruff check .            # lint
.venv/bin/python app.py           # serve on $HOST:$PORT
```

Tests never call a running service: every peer is stubbed at the HTTP boundary
and every store is in memory.
