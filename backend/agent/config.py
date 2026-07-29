"""Pipeline configuration, sourced from environment variables."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

#: Maximum planner→execute→validate retry cycles before escalating to a human.
MAX_RETRIES = int(os.getenv("EDA_MAX_RETRIES", "3"))

#: Model used for planning and the report narrative.
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

#: Wall-clock ceiling for a single LLM call, in seconds.
LLM_TIMEOUT_SECONDS = float(os.getenv("EDA_LLM_TIMEOUT", "60"))

#: Rows to scan when profiling. Above this the profiler takes a systematic
#: sample — statistics converge long before the whole dataset is read, and
#: profiling is the only stage that would otherwise need the file in memory.
#: Set to 0 to always profile the full dataset.
PROFILE_SAMPLE_ROWS = int(os.getenv("EDA_PROFILE_SAMPLE_ROWS", "200000"))

#: Per-million-token (input, output) USD pricing. Sticker rates — the report's
#: cost note tells the reader to verify against the billing dashboard.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
#: Fallback for an unrecognised model — Sonnet-tier rates.
DEFAULT_PRICING = (3.0, 15.0)

#: Per-job cost above which the report emits a tuning warning.
COST_WARNING_THRESHOLD_USD = 0.10


def estimate_cost_usd(model: str | None, tokens_in: int, tokens_out: int) -> float:
    """Convert token usage into USD using the per-million-token rate card."""
    rate_in, rate_out = MODEL_PRICING.get(model or "", DEFAULT_PRICING)
    cost = (tokens_in / 1_000_000) * rate_in + (tokens_out / 1_000_000) * rate_out
    return round(cost, 6)


def build_cost_record(
    node: str, attempt: int, usage: Any, model: str
) -> dict[str, Any]:
    """Build one entry for ``state["cost_records"]`` from an SDK usage object."""
    tokens_in = int(getattr(usage, "input_tokens", 0) or 0)
    tokens_out = int(getattr(usage, "output_tokens", 0) or 0)
    return {
        "node": node,
        "attempt": int(attempt),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "model": model,
        "estimated_usd": estimate_cost_usd(model, tokens_in, tokens_out),
    }


@lru_cache(maxsize=1)
def get_anthropic_client():
    """Process-wide async Anthropic client, or ``None`` if unavailable.

    Cached because constructing a client per call leaks connection pools. The
    per-request timeout is set here so no LLM call can outlive the job; a
    transient 429/5xx is retried by the caller's backoff rather than the SDK's,
    so the two don't compound into a multi-minute stall.
    """
    try:
        from anthropic import AsyncAnthropic
    except ImportError:
        logger.warning("anthropic SDK not installed — LLM calls will be skipped")
        return None
    try:
        client = AsyncAnthropic(timeout=LLM_TIMEOUT_SECONDS, max_retries=0)
    except Exception as exc:  # bad base URL, malformed config, …
        logger.warning("could not initialise Anthropic client: %s", exc)
        return None

    # The constructor succeeds even with no credentials — it only fails on the
    # first request, which would surface as an opaque TypeError mid-pipeline
    # and burn the whole retry budget. Detect it here so callers can fall back
    # to their offline path immediately.
    if not (getattr(client, "api_key", None) or getattr(client, "auth_token", None)):
        logger.warning(
            "no Anthropic credentials found (set ANTHROPIC_API_KEY or run "
            "`ant auth login`) — LLM calls will be skipped"
        )
        return None
    return client


def default_job_root() -> Path:
    """Base directory for per-job artefacts (``<root>/{job_id}/cleaned.parquet``)."""
    env = os.getenv("EDA_JOB_ROOT")
    if env:
        return Path(env)
    base = Path("/tmp") if sys.platform != "win32" else Path(tempfile.gettempdir())
    return base / "jobs"


class Settings(BaseModel):
    """Runtime settings for the agent pipeline."""

    max_retries: int = Field(default=MAX_RETRIES)
    job_root: Path = Field(default_factory=default_job_root)

    # LLM
    anthropic_model: str = Field(default=ANTHROPIC_MODEL)
    profile_sample_rows: int = Field(default=PROFILE_SAMPLE_ROWS)
    llm_timeout_seconds: float = Field(default=LLM_TIMEOUT_SECONDS)

    # Sandbox limits
    sandbox_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("EDA_SANDBOX_TIMEOUT", "120"))
    )
    sandbox_max_memory_mb: int = Field(
        default_factory=lambda: int(os.getenv("EDA_SANDBOX_MEMORY_MB", "512"))
    )
    sandbox_max_output_bytes: int = Field(
        default_factory=lambda: int(os.getenv("EDA_SANDBOX_MAX_OUTPUT", "10485760"))
    )

    # Validation thresholds
    default_max_null_rate: float = 0.05
    default_min_row_ratio: float = 0.5

    # Persistence
    database_url: str | None = Field(
        default_factory=lambda: os.getenv("DATABASE_URL")
    )

    def job_dir(self, job_id: str) -> Path:
        return self.job_root / str(job_id)

    def cleaned_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "cleaned.parquet"

    def report_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "report.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
