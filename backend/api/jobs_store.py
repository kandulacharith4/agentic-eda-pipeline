"""Lookup layer for finished jobs, backing the REST routes.

Resolution order for a report: in-process registry (a job that just ran in this
worker) → Postgres → ``<job_root>/<job_id>/report.json`` on disk. The disk
fallback means a single-node deployment works with no database at all, and a
job whose DB write failed is still retrievable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from ..agent.config import get_settings
from ..agent.db import fetch_report

logger = logging.getLogger(__name__)

#: Reports produced by this worker process, keyed by job_id.
_registry: dict[str, dict[str, Any]] = {}


def register_report(job_id: str, report: dict[str, Any]) -> None:
    """Cache a freshly generated report for immediate retrieval."""
    _registry[str(job_id)] = report


def clear_registry() -> None:
    """Drop the in-process cache (used by tests)."""
    _registry.clear()


async def get_report(job_id: str) -> Optional[dict[str, Any]]:
    """Return the stored report for ``job_id``, or ``None`` if not available."""
    cached = _registry.get(str(job_id))
    if cached is not None:
        return cached

    from_db = await fetch_report(job_id)
    if from_db is not None:
        return from_db

    path = get_settings().report_path(job_id)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("could not read report at %s: %s", path, exc)
    return None


def get_cleaned_path(job_id: str) -> Optional[Path]:
    """Return the cleaned parquet path for ``job_id`` if it exists on disk."""
    path = get_settings().cleaned_path(job_id)
    return path if path.exists() else None
