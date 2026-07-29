"""Tests for the job REST routes."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api import jobs_store
from backend.api.app import create_app
from backend.api.routes.jobs import NOT_FOUND_DETAIL

JOB_ID = "job-routes"


def _report_payload(job_id: str = JOB_ID) -> dict:
    """A minimal but schema-valid stored report."""
    return {
        "job_id": job_id,
        "dataset_name": "test.csv",
        "generated_at": "2026-01-01T00:00:00Z",
        "executive_summary": "Cleaning improved the dataset.",
        "quality_scorecard": {
            "overall_score_before": 0.7, "overall_score_after": 0.95,
            "score_improvement": 0.25,
            "rows_before": 100, "rows_after": 95, "rows_removed": 5,
            "columns_before": 3, "columns_after": 3,
            "null_rate_before": 0.2, "null_rate_after": 0.0,
            "duplicate_rate_before": 0.05, "duplicate_rate_after": 0.0,
            "columns": [], "cleaning_steps_applied": 2,
            "cleaning_steps_skipped": 0, "retries_needed": 0,
        },
        "correlation_summary": {"pairs": [], "strongest_pair": None, "note": "none"},
        "outlier_summary": {"columns": [], "total_outlier_cells": 0, "recommendation": "ok"},
        "distributions": [],
        "cleaning_plan": {"steps": [], "estimated_quality_gain": 0.2, "warnings": []},
        "plan_attempts": 1,
        "execution_result": {
            "success": True, "rows_before": 100, "rows_after": 95,
            "columns_modified": [], "stdout": "", "stderr": "",
            "duration_seconds": 1.2, "peak_memory_mb": 40.0,
            "generated_code": "# code", "job_id": job_id,
            "executed_at": "2026-01-01T00:00:00Z",
        },
        "cost_report": {
            "total_input_tokens": 1000, "total_output_tokens": 200,
            "total_tokens": 1200, "total_estimated_usd": 0.006,
            "cost_by_node": {"planner": 0.006},
            "cost_by_attempt": [{"attempt": 0, "node": "planner", "usd": 0.006}],
            "model_used": "claude-sonnet-4-6", "note": "Estimated.",
        },
        "cleaned_data_path": "/tmp/cleaned.parquet",
        "status": "completed",
    }


@pytest.fixture
def client():
    jobs_store.clear_registry()
    with TestClient(create_app()) as test_client:
        yield test_client
    jobs_store.clear_registry()


@pytest.fixture
def registered(client):
    jobs_store.register_report(JOB_ID, _report_payload())
    return client


# --------------------------------------------------------------------------- #
# Happy paths
# --------------------------------------------------------------------------- #


def test_get_full_report(registered):
    response = registered.get(f"/jobs/{JOB_ID}/report")

    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == JOB_ID
    assert body["status"] == "completed"
    assert body["quality_scorecard"]["overall_score_after"] == 0.95


def test_get_scorecard_only(registered):
    response = registered.get(f"/jobs/{JOB_ID}/report/scorecard")

    assert response.status_code == 200
    body = response.json()
    assert body["rows_before"] == 100
    # The scorecard endpoint must not leak the rest of the report.
    assert "executive_summary" not in body
    assert "cost_report" not in body


def test_get_cost_only(registered):
    response = registered.get(f"/jobs/{JOB_ID}/report/cost")

    assert response.status_code == 200
    body = response.json()
    assert body["total_tokens"] == 1200
    assert body["cost_by_node"] == {"planner": 0.006}
    assert "quality_scorecard" not in body


# --------------------------------------------------------------------------- #
# 404s
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "suffix", ["report", "report/scorecard", "report/cost", "cleaned-data"]
)
def test_unknown_job_returns_404(client, suffix):
    response = client.get(f"/jobs/does-not-exist/{suffix}")

    assert response.status_code == 404
    assert response.json()["detail"] == NOT_FOUND_DETAIL


def test_running_job_with_no_report_returns_404(client):
    """A job that exists but hasn't finished has no report to serve."""
    response = client.get("/jobs/still-running/report")
    assert response.status_code == 404


# --------------------------------------------------------------------------- #
# File download
# --------------------------------------------------------------------------- #


def test_cleaned_data_download(client, tmp_path, monkeypatch):
    from backend.agent import config

    monkeypatch.setattr(config.get_settings(), "job_root", tmp_path)
    job_dir = tmp_path / JOB_ID
    job_dir.mkdir(parents=True)
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    df.to_parquet(job_dir / "cleaned.parquet", index=False)

    response = client.get(f"/jobs/{JOB_ID}/cleaned-data")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert (
        response.headers["content-disposition"]
        == f'attachment; filename="cleaned_{JOB_ID}.parquet"'
    )

    # The bytes must be a real, readable parquet file.
    out = tmp_path / "downloaded.parquet"
    out.write_bytes(response.content)
    pd.testing.assert_frame_equal(pd.read_parquet(out), df)


# --------------------------------------------------------------------------- #
# Store resolution
# --------------------------------------------------------------------------- #


async def test_store_falls_back_to_report_json_on_disk(tmp_path, monkeypatch):
    """A single-node deploy with no database still serves reports."""
    from backend.agent import config

    monkeypatch.setattr(config.get_settings(), "job_root", tmp_path)
    jobs_store.clear_registry()

    job_dir = tmp_path / "disk-job"
    job_dir.mkdir(parents=True)
    payload = _report_payload("disk-job")
    (job_dir / "report.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = await jobs_store.get_report("disk-job")

    assert loaded is not None
    assert loaded["job_id"] == "disk-job"


def test_openapi_documents_every_route(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]

    assert "/jobs/{job_id}/report" in paths
    assert "/jobs/{job_id}/report/scorecard" in paths
    assert "/jobs/{job_id}/report/cost" in paths
    assert "/jobs/{job_id}/cleaned-data" in paths

    # Response models must be wired so /docs renders real schemas.
    report_get = paths["/jobs/{job_id}/report"]["get"]
    assert "200" in report_get["responses"] and "404" in report_get["responses"]
