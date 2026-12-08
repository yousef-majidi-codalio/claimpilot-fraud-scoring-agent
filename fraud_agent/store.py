"""Signal storage behind the agent's three tools.

Two interchangeable implementations:

* :class:`PostgresStore` — the deployed one; the database named by
  `DATABASE_URL`. It records every evaluation and every damage-photo hash, so
  the duplicate-photo and prior-loss tools query real cross-claim history.
* :class:`InMemoryStore` — used by the tests and by any run without
  `DATABASE_URL`, seeded with the same reference labour benchmarks.

Both expose exactly the same four reads plus the two writes the pipeline needs.
"""

from __future__ import annotations

import threading
from datetime import UTC, date, datetime
from typing import Any, Protocol

# Reference body-shop labour benchmarks (hourly rate, 90th-percentile paint and
# materials cost) per ZIP prefix and vehicle make. Deterministic reference data
# so the tool answers the same way in every environment.
REFERENCE_BENCHMARKS: tuple[tuple[str, str, float, float], ...] = (
    ("94103", "honda", 95.0, 320.0),
    ("94103", "ford", 105.0, 380.0),
    ("94103", "toyota", 98.0, 340.0),
    ("94107", "honda", 97.0, 325.0),
    ("10001", "honda", 112.0, 410.0),
    ("10001", "ford", 118.0, 445.0),
    ("60601", "honda", 88.0, 300.0),
    ("30301", "ford", 92.0, 315.0),
)
DEFAULT_BENCHMARK: tuple[float, float] = (95.0, 320.0)


def utcnow() -> datetime:
    return datetime.now(UTC)


class Store(Protocol):
    def record_evaluation(self, record: dict[str, Any]) -> None: ...

    def latest_evaluation(self, claim_id: str) -> dict[str, Any] | None: ...

    def prior_evaluations(
        self,
        policy_number: str | None,
        vin: str | None,
        since: date | None,
        exclude_claim_id: str,
    ) -> list[dict[str, Any]]: ...

    def photo_hashes(self, exclude_claim_id: str, limit: int) -> list[tuple[str, str]]: ...

    def labor_benchmark(self, postal_code: str | None, vehicle_make: str | None) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _benchmark_row(
    postal_code: str | None, vehicle_make: str | None
) -> tuple[float, float, str]:
    postal = (postal_code or "").strip()
    make = (vehicle_make or "").strip().lower()
    for code, row_make, hourly, paint in REFERENCE_BENCHMARKS:
        if code == postal and row_make == make:
            return hourly, paint, "postal_and_make"
    for code, _row_make, hourly, paint in REFERENCE_BENCHMARKS:
        if code == postal:
            return hourly, paint, "postal_prefix"
    for _code, row_make, hourly, paint in REFERENCE_BENCHMARKS:
        if row_make == make:
            return hourly, paint, "make_national"
    hourly, paint = DEFAULT_BENCHMARK
    return hourly, paint, "national_default"


class InMemoryStore:
    """Process-local store used by tests and by runs without `DATABASE_URL`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._evaluations: list[dict[str, Any]] = []
        self._hashes: dict[str, set[str]] = {}

    def record_evaluation(self, record: dict[str, Any]) -> None:
        with self._lock:
            stored = dict(record)
            stored.setdefault("created_at", utcnow())
            self._evaluations.append(stored)
            for photo in stored.get("payload", {}).get("photo_hashes", []):
                if photo:
                    self._hashes.setdefault(stored["claim_id"], set()).add(photo)

    def latest_evaluation(self, claim_id: str) -> dict[str, Any] | None:
        with self._lock:
            rows = [row for row in self._evaluations if row["claim_id"] == claim_id]
        return rows[-1] if rows else None

    def prior_evaluations(
        self,
        policy_number: str | None,
        vin: str | None,
        since: date | None,
        exclude_claim_id: str,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = [dict(row) for row in self._evaluations]
        matches = []
        for row in rows:
            if row["claim_id"] == exclude_claim_id:
                continue
            same_policy = bool(policy_number) and row.get("policy_number") == policy_number
            same_vin = bool(vin) and (row.get("vin") or "").lower() == vin.lower()
            if not (same_policy or same_vin):
                continue
            incident = row.get("incident_date")
            if since is not None and incident is not None and incident < since:
                continue
            matches.append(row)
        return matches

    def photo_hashes(self, exclude_claim_id: str, limit: int) -> list[tuple[str, str]]:
        with self._lock:
            pairs = [
                (claim_id, digest)
                for claim_id, digests in self._hashes.items()
                if claim_id != exclude_claim_id
                for digest in digests
            ]
        return pairs[:limit]

    def labor_benchmark(
        self, postal_code: str | None, vehicle_make: str | None
    ) -> dict[str, Any]:
        hourly, paint, source = _benchmark_row(postal_code, vehicle_make)
        return {
            "postal_code": postal_code,
            "vehicle_make": vehicle_make,
            "hourly_rate": hourly,
            "paint_materials_p90": paint,
            "source": source,
        }

    def close(self) -> None:  # pragma: no cover - nothing to release
        return None


SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS fraud_evaluations (
        id BIGSERIAL PRIMARY KEY,
        claim_id TEXT NOT NULL,
        policy_number TEXT,
        vin TEXT,
        incident_date DATE,
        composite_score INTEGER NOT NULL,
        risk_tier TEXT NOT NULL,
        stp_recommendation TEXT NOT NULL,
        payload JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS claim_photo_hashes (
        claim_id TEXT NOT NULL,
        perceptual_hash TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (claim_id, perceptual_hash)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS labor_rate_benchmarks (
        postal_code TEXT NOT NULL,
        vehicle_make TEXT NOT NULL,
        hourly_rate NUMERIC NOT NULL,
        paint_materials_p90 NUMERIC NOT NULL,
        PRIMARY KEY (postal_code, vehicle_make)
    )
    """,
)


class PostgresStore:
    """`DATABASE_URL`-backed store; creates its own small schema on first use."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._schema_ready = False
        self._lock = threading.Lock()

    # -- plumbing ----------------------------------------------------------
    def _connect(self):  # pragma: no cover - requires a live database
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self._dsn, row_factory=dict_row, connect_timeout=5)

    def ensure_schema(self) -> None:  # pragma: no cover - requires a live database
        if self._schema_ready:
            return
        with self._lock:
            if self._schema_ready:
                return
            with self._connect() as conn, conn.cursor() as cur:
                for statement in SCHEMA_STATEMENTS:
                    cur.execute(statement)
                cur.executemany(
                    """
                    INSERT INTO labor_rate_benchmarks
                        (postal_code, vehicle_make, hourly_rate, paint_materials_p90)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (postal_code, vehicle_make) DO NOTHING
                    """,
                    [(code, make, hourly, paint) for code, make, hourly, paint in REFERENCE_BENCHMARKS],
                )
                conn.commit()
            self._schema_ready = True

    # -- writes ------------------------------------------------------------
    def record_evaluation(self, record: dict[str, Any]) -> None:  # pragma: no cover
        import json

        self.ensure_schema()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO fraud_evaluations
                    (claim_id, policy_number, vin, incident_date, composite_score,
                     risk_tier, stp_recommendation, payload)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record["claim_id"],
                    record.get("policy_number"),
                    record.get("vin"),
                    record.get("incident_date"),
                    record["composite_score"],
                    record["risk_tier"],
                    record["stp_recommendation"],
                    json.dumps(record.get("payload", {})),
                ),
            )
            hashes = [h for h in record.get("payload", {}).get("photo_hashes", []) if h]
            if hashes:
                cur.executemany(
                    """
                    INSERT INTO claim_photo_hashes (claim_id, perceptual_hash)
                    VALUES (%s, %s) ON CONFLICT DO NOTHING
                    """,
                    [(record["claim_id"], digest) for digest in hashes],
                )
            conn.commit()

    # -- reads -------------------------------------------------------------
    def latest_evaluation(self, claim_id: str) -> dict[str, Any] | None:  # pragma: no cover
        self.ensure_schema()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT claim_id, composite_score, risk_tier, stp_recommendation, payload, created_at
                FROM fraud_evaluations WHERE claim_id = %s
                ORDER BY id DESC LIMIT 1
                """,
                (claim_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        row["created_at"] = row["created_at"].isoformat()
        return row

    def prior_evaluations(
        self,
        policy_number: str | None,
        vin: str | None,
        since: date | None,
        exclude_claim_id: str,  # pragma: no cover - requires a live database
    ) -> list[dict[str, Any]]:
        self.ensure_schema()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT claim_id, policy_number, vin, incident_date, composite_score, risk_tier
                FROM fraud_evaluations
                WHERE claim_id <> %s
                  AND (%s = '' OR policy_number = %s OR LOWER(COALESCE(vin, '')) = LOWER(%s))
                  AND (%s::date IS NULL OR incident_date >= %s::date)
                ORDER BY id DESC
                """,
                (
                    exclude_claim_id,
                    policy_number or "",
                    policy_number or "",
                    vin or "",
                    since,
                    since,
                ),
            )
            return list(cur.fetchall())

    def photo_hashes(self, exclude_claim_id: str, limit: int) -> list[tuple[str, str]]:  # pragma: no cover
        self.ensure_schema()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT claim_id, perceptual_hash FROM claim_photo_hashes
                WHERE claim_id <> %s LIMIT %s
                """,
                (exclude_claim_id, limit),
            )
            return [(row["claim_id"], row["perceptual_hash"]) for row in cur.fetchall()]

    def labor_benchmark(  # pragma: no cover - requires a live database
        self, postal_code: str | None, vehicle_make: str | None
    ) -> dict[str, Any]:
        self.ensure_schema()
        postal = (postal_code or "").strip()
        make = (vehicle_make or "").strip().lower()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT postal_code, vehicle_make, hourly_rate, paint_materials_p90
                FROM labor_rate_benchmarks
                WHERE postal_code = %s AND vehicle_make = %s
                """,
                (postal, make),
            )
            row = cur.fetchone()
        if row is not None:
            return {
                "postal_code": row["postal_code"],
                "vehicle_make": row["vehicle_make"],
                "hourly_rate": float(row["hourly_rate"]),
                "paint_materials_p90": float(row["paint_materials_p90"]),
                "source": "postal_and_make",
            }
        hourly, paint, source = _benchmark_row(postal_code, vehicle_make)
        return {
            "postal_code": postal_code,
            "vehicle_make": vehicle_make,
            "hourly_rate": hourly,
            "paint_materials_p90": paint,
            "source": source,
        }

    def close(self) -> None:  # pragma: no cover - connections are per call
        return None


def build_store(database_url: str) -> Store:
    if database_url.strip():
        return PostgresStore(database_url.strip())
    return InMemoryStore()
