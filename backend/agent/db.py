"""Postgres persistence for execution, validation and cost records.

Uses ``asyncpg`` when available and ``DATABASE_URL`` is configured. Persistence
is *observability*, not correctness: if the database is unreachable or the
driver is missing, every function logs and returns ``False`` rather than
raising. A logging outage must never fail a cleaning job.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from .config import get_settings

logger = logging.getLogger(__name__)

try:  # pragma: no cover - import-time branch
    import asyncpg

    ASYNCPG_AVAILABLE = True
except Exception:  # pragma: no cover - import-time branch
    asyncpg = None  # type: ignore[assignment]
    ASYNCPG_AVAILABLE = False

_pool: Any = None
_pool_lock = asyncio.Lock()

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS execution_log (
    id               BIGSERIAL PRIMARY KEY,
    job_id           TEXT        NOT NULL,
    attempt          INTEGER     NOT NULL DEFAULT 0,
    generated_code   TEXT        NOT NULL,
    success          BOOLEAN     NOT NULL,
    error            TEXT,
    error_type       TEXT,
    rows_before      INTEGER,
    rows_after       INTEGER,
    columns_modified JSONB,
    stdout           TEXT,
    stderr           TEXT,
    duration_seconds DOUBLE PRECISION,
    peak_memory_mb   DOUBLE PRECISION,
    executed_at      TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS execution_log_job_id_idx ON execution_log (job_id);

CREATE TABLE IF NOT EXISTS validation_log (
    id                BIGSERIAL PRIMARY KEY,
    job_id            TEXT        NOT NULL,
    attempt           INTEGER     NOT NULL DEFAULT 0,
    validation_passed BOOLEAN     NOT NULL,
    errors            JSONB,
    report            JSONB,
    validated_at      TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS validation_log_job_id_idx ON validation_log (job_id);

CREATE TABLE IF NOT EXISTS cost_log (
    id            BIGSERIAL PRIMARY KEY,
    job_id        TEXT        NOT NULL,
    step          TEXT        NOT NULL,
    model         TEXT,
    tokens_in     INTEGER     NOT NULL DEFAULT 0,
    tokens_out    INTEGER     NOT NULL DEFAULT 0,
    cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0,
    recorded_at   TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS cost_log_job_id_idx ON cost_log (job_id);

CREATE TABLE IF NOT EXISTS eda_reports (
    job_id       TEXT        PRIMARY KEY,
    status       TEXT        NOT NULL,
    report       JSONB       NOT NULL,
    generated_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS eda_reports_status_idx ON eda_reports (status);
"""


async def get_pool():
    """Lazily create the shared connection pool; ``None`` if unavailable."""
    global _pool
    settings = get_settings()
    if not ASYNCPG_AVAILABLE or not settings.database_url:
        return None
    if _pool is not None:
        return _pool
    async with _pool_lock:
        if _pool is None:
            try:
                _pool = await asyncpg.create_pool(
                    settings.database_url, min_size=1, max_size=5
                )
                async with _pool.acquire() as conn:
                    await conn.execute(SCHEMA_DDL)
            except Exception as exc:
                logger.warning("postgres unavailable, logging to stdout only: %s", exc)
                _pool = None
    return _pool


async def close_pool() -> None:
    """Close the pool on application shutdown."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def _execute(sql: str, *args: Any) -> bool:
    pool = await get_pool()
    if pool is None:
        return False
    try:
        async with pool.acquire() as conn:
            await conn.execute(sql, *args)
        return True
    except Exception as exc:
        logger.warning("failed to persist log row: %s", exc)
        return False


async def log_execution(
    job_id: str,
    generated_code: str,
    success: bool,
    error: Optional[str],
    error_type: Optional[str],
    duration_seconds: float,
    peak_memory_mb: float,
    executed_at: datetime,
    *,
    attempt: int = 0,
    rows_before: int = 0,
    rows_after: int = 0,
    columns_modified: Optional[list[str]] = None,
    stdout: str = "",
    stderr: str = "",
) -> bool:
    """Persist one sandboxed execution attempt."""
    logger.info(
        "job %s attempt %s: success=%s error_type=%s duration=%.2fs peak_mem=%.1fMB",
        job_id, attempt, success, error_type, duration_seconds, peak_memory_mb,
    )
    return await _execute(
        """
        INSERT INTO execution_log (
            job_id, attempt, generated_code, success, error, error_type,
            rows_before, rows_after, columns_modified, stdout, stderr,
            duration_seconds, peak_memory_mb, executed_at
        ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
        """,
        job_id, attempt, generated_code, success, error, error_type,
        rows_before, rows_after, json.dumps(columns_modified or []),
        stdout[:100_000], stderr[:100_000],
        duration_seconds, peak_memory_mb, _aware(executed_at),
    )


async def log_validation(
    job_id: str,
    validation_passed: bool,
    errors: list[str],
    report: dict[str, Any],
    *,
    attempt: int = 0,
    validated_at: Optional[datetime] = None,
) -> bool:
    """Persist a full validation report."""
    logger.info(
        "job %s attempt %s: validation_passed=%s (%d errors)",
        job_id, attempt, validation_passed, len(errors),
    )
    return await _execute(
        """
        INSERT INTO validation_log (
            job_id, attempt, validation_passed, errors, report, validated_at
        ) VALUES ($1,$2,$3,$4,$5,$6)
        """,
        job_id, attempt, validation_passed,
        json.dumps(errors), json.dumps(report, default=str),
        _aware(validated_at or datetime.now(timezone.utc)),
    )


async def log_cost(
    job_id: str,
    step: str,
    tokens_in: int,
    tokens_out: int,
    cost_usd: float,
    *,
    model: Optional[str] = None,
    recorded_at: Optional[datetime] = None,
) -> bool:
    """Append a token-cost record for one LLM call within a job."""
    logger.info(
        "job %s: cost step=%s tokens_in=%d tokens_out=%d cost=$%.6f",
        job_id, step, tokens_in, tokens_out, cost_usd,
    )
    return await _execute(
        """
        INSERT INTO cost_log (
            job_id, step, model, tokens_in, tokens_out, cost_usd, recorded_at
        ) VALUES ($1,$2,$3,$4,$5,$6,$7)
        """,
        job_id, step, model, tokens_in, tokens_out, cost_usd,
        _aware(recorded_at or datetime.now(timezone.utc)),
    )


async def save_report(
    job_id: str,
    status: str,
    report: dict[str, Any],
    *,
    generated_at: Optional[datetime] = None,
) -> bool:
    """Upsert the final EDA report. Re-running a job replaces its report."""
    logger.info("job %s: saving report (status=%s)", job_id, status)
    return await _execute(
        """
        INSERT INTO eda_reports (job_id, status, report, generated_at)
        VALUES ($1, $2, $3, $4)
        ON CONFLICT (job_id) DO UPDATE
          SET status = EXCLUDED.status,
              report = EXCLUDED.report,
              generated_at = EXCLUDED.generated_at
        """,
        job_id, status, json.dumps(report, default=str),
        _aware(generated_at or datetime.now(timezone.utc)),
    )


async def fetch_report(job_id: str) -> Optional[dict[str, Any]]:
    """Load a stored report, or ``None`` if absent / the DB is unavailable."""
    pool = await get_pool()
    if pool is None:
        return None
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT report FROM eda_reports WHERE job_id = $1", job_id
            )
    except Exception as exc:
        logger.warning("could not fetch report for %s: %s", job_id, exc)
        return None
    if row is None:
        return None
    payload = row["report"]
    # asyncpg returns JSONB as a string unless a codec is registered.
    return json.loads(payload) if isinstance(payload, str) else payload


def _aware(value: datetime) -> datetime:
    """asyncpg requires tz-aware datetimes for TIMESTAMPTZ columns."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value
