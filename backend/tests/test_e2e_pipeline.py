"""End-to-end pipeline test: profile → plan → execute → validate → report.

Runs the real LangGraph state machine against a real CSV with real, known
defects, in a real sandboxed subprocess. Nothing here is mocked except the
database.

The full-fidelity variant is marked `integration` and needs `ANTHROPIC_API_KEY`
because it exercises the live planner. A second variant runs the identical
assertions against the deterministic fallback planner so the pipeline's
end-to-end contract stays covered in CI without an API key.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from backend.agent.graph import run_pipeline
from backend.agent.nodes.report import EDAReport


def _dirty_dataset() -> pd.DataFrame:
    """100 rows with four planted defects: nulls, a null column, and dupes."""
    return pd.DataFrame(
        {
            "id": range(1, 101),
            "age": [None if i % 7 == 0 else i % 80 + 18 for i in range(100)],
            "income": [None if i % 10 == 0 else i * 1000 + 20000 for i in range(100)],
            "city": [
                "NYC" if i % 3 == 0 else "LA" if i % 3 == 1 else None
                for i in range(100)
            ],
            "junk": [None] * 100,  # 100% null — must be dropped
        }
    )


@pytest.fixture
def dataset(tmp_path: Path) -> str:
    path = tmp_path / "dirty.csv"
    _dirty_dataset().to_csv(path, index=False)
    return str(path)


async def _run_and_assert(job_id: str, dataset: str, tmp_path: Path) -> EDAReport:
    """Run the pipeline and assert the end-to-end contract holds."""
    # Keep artefacts inside tmp_path and skip the DB — everything else is real.
    from backend.agent import config

    settings = config.get_settings()
    original_root = settings.job_root
    settings.job_root = tmp_path / "jobs"
    try:
        with patch("backend.agent.nodes.report.save_report", AsyncMock(return_value=False)), \
             patch("backend.agent.db.log_execution", AsyncMock(return_value=False)), \
             patch("backend.agent.db.log_validation", AsyncMock(return_value=False)):
            state = await run_pipeline(job_id, dataset)
    finally:
        settings.job_root = original_root

    assert not state.get("escalated"), (
        f"pipeline escalated: {state.get('escalation_reason')}"
    )
    assert state["status"] in {"completed", "completed_with_warnings"}

    report = state["report"]
    assert isinstance(report, EDAReport)

    card = report.quality_scorecard

    # Cleaning must measurably improve quality.
    assert card.overall_score_after > card.overall_score_before
    assert card.null_rate_after < card.null_rate_before

    # The all-null column must have been handled, not silently retained.
    untouched = [c.column for c in card.columns if not c.was_modified]
    assert "junk" not in untouched

    # More than half the rows must survive.
    assert card.rows_after >= card.rows_before * 0.5

    # The cleaned artefact must exist and be readable by pandas.
    cleaned = Path(report.cleaned_data_path)
    assert cleaned.exists()
    cleaned_df = pd.read_parquet(cleaned)
    assert len(cleaned_df) == card.rows_after
    assert "junk" not in cleaned_df.columns

    # The report must survive a JSON round-trip (it is stored as JSONB).
    EDAReport(**report.model_dump(mode="json"))

    return report


async def test_e2e_pipeline_with_fallback_planner(dataset, tmp_path):
    """Full pipeline on the deterministic planner.

    The offline path is forced explicitly rather than relying on the absence of
    ANTHROPIC_API_KEY — otherwise this test silently becomes a second (slow,
    billable) live run on any machine that has a key configured.
    """
    with patch("backend.agent.nodes.planner.get_anthropic_client", return_value=None), \
         patch("backend.agent.nodes.report.get_anthropic_client", return_value=None):
        report = await _run_and_assert("e2e-fallback", dataset, tmp_path)

    # No LLM was called, so cost is zero but the report still renders.
    assert report.cost_report.total_estimated_usd == 0.0
    assert report.executive_summary
    assert report.plan_attempts >= 1


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set — skipping live LLM integration test",
)
async def test_e2e_pipeline_with_live_planner(dataset, tmp_path):
    """Full pipeline against the real Claude planner and narrative writer."""
    report = await _run_and_assert("e2e-live", dataset, tmp_path)

    # A live run must have spent tokens and produced a real narrative.
    assert report.cost_report.total_estimated_usd > 0
    assert report.cost_report.total_tokens > 0
    assert len(report.executive_summary) > 100
    assert report.cleaning_plan.steps, "planner returned an empty plan"

    # Every step must cite a rationale — constraint 4 of the system prompt.
    assert all(s.rationale.strip() for s in report.cleaning_plan.steps)
