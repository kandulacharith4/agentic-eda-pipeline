"""REST routes exposing a completed job's report and cleaned data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException, Path as PathParam
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from ...agent.nodes.report import CostReport, EDAReport, QualityScorecard
from ..jobs_store import get_cleaned_path, get_report

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["jobs"])

#: Returned for both "unknown job" and "job still running" — the client can't
#: distinguish them, and shouldn't: neither has a report to read.
NOT_FOUND_DETAIL = "Job not found or not yet complete"

#: 1 MiB chunks — large enough to keep syscall overhead low, small enough that
#: a multi-GB export never materialises in memory.
_CHUNK_SIZE = 1024 * 1024

_JobId = PathParam(..., min_length=1, max_length=128, description="The job identifier")


async def _load_report(job_id: str) -> dict[str, Any]:
    report = await get_report(job_id)
    if report is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)
    return report


def _section(report: dict[str, Any], key: str, model: type) -> Any:
    """Validate one section of a stored report, 404-ing if it's absent."""
    payload = report.get(key)
    if payload is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)
    try:
        return model(**payload)
    except ValidationError as exc:
        logger.error("stored report section %r failed validation: %s", key, exc)
        raise HTTPException(
            status_code=500, detail=f"Stored report section {key!r} is malformed"
        ) from exc


@router.get(
    "/{job_id}/report",
    response_model=EDAReport,
    summary="Full EDA report",
    responses={404: {"description": NOT_FOUND_DETAIL}},
)
async def get_job_report(job_id: str = _JobId) -> EDAReport:
    """Return the complete report for a finished job."""
    report = await _load_report(job_id)
    try:
        return EDAReport(**report)
    except ValidationError as exc:
        logger.error("stored report for %s failed validation: %s", job_id, exc)
        raise HTTPException(
            status_code=500, detail="Stored report is malformed"
        ) from exc


@router.get(
    "/{job_id}/report/scorecard",
    response_model=QualityScorecard,
    summary="Data quality scorecard only",
    responses={404: {"description": NOT_FOUND_DETAIL}},
)
async def get_job_scorecard(job_id: str = _JobId) -> QualityScorecard:
    """Return just the before/after quality scorecard."""
    report = await _load_report(job_id)
    return _section(report, "quality_scorecard", QualityScorecard)


@router.get(
    "/{job_id}/report/cost",
    response_model=CostReport,
    summary="Token cost breakdown only",
    responses={404: {"description": NOT_FOUND_DETAIL}},
)
async def get_job_cost(job_id: str = _JobId) -> CostReport:
    """Return just the cost report for a finished job."""
    report = await _load_report(job_id)
    return _section(report, "cost_report", CostReport)


@router.get(
    "/{job_id}/cleaned-data",
    summary="Download the cleaned dataset as parquet",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"application/octet-stream": {}},
            "description": "Parquet file download",
        },
        404: {"description": NOT_FOUND_DETAIL},
    },
)
async def download_cleaned_data(job_id: str = _JobId) -> StreamingResponse:
    """Stream the cleaned parquet file back to the caller."""
    path = get_cleaned_path(job_id)
    if path is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)

    def _iter_file(target: Path) -> Iterator[bytes]:
        # Streamed rather than read into memory: cleaned exports can be large,
        # and the API process should not size its RAM to the biggest dataset.
        with target.open("rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                yield chunk

    return StreamingResponse(
        _iter_file(path),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="cleaned_{job_id}.parquet"',
            "Content-Length": str(path.stat().st_size),
        },
    )
