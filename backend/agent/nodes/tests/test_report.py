"""Tests for the report node: scorecard, correlations, outliers, cost, assembly."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from backend.agent.nodes import report as report_mod
from backend.agent.nodes.report import (
    SCORE_WEIGHTS,
    CostReport,
    EDAReport,
    QualityScorecard,
    compute_correlation_summary,
    compute_cost_report,
    compute_distribution_summary,
    compute_outlier_summary,
    compute_overall_score,
    compute_quality_scorecard,
    report_node,
)
from backend.agent.sandbox.schemas import CleaningPlan, CleaningStep, ExecutionResult


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _column(null_rate=0.0, dtype="float64", numeric=True, distinct=10, **extra):
    stats = {
        "dtype": dtype,
        "null_rate": null_rate,
        "null_count": int(null_rate * 100),
        "distinct_count": distinct,
        "is_numeric": numeric,
        "outlier_count": 0,
        "outlier_count_zscore": 0,
    }
    stats.update(extra)
    return stats


def _profile(columns: dict, rows=100, duplicates=0):
    return {
        "row_count": rows,
        "column_count": len(columns),
        "duplicate_row_count": duplicates,
        "columns": columns,
    }


# --------------------------------------------------------------------------- #
# Scorecard
# --------------------------------------------------------------------------- #


def test_score_formula_weights_sum_to_one():
    """The composite must be a true weighted average, or scores aren't in [0,1]."""
    assert sum(SCORE_WEIGHTS.values()) == pytest.approx(1.0)
    assert SCORE_WEIGHTS["null"] == 0.40
    assert SCORE_WEIGHTS["duplicate"] == 0.25
    assert SCORE_WEIGHTS["dtype"] == 0.20
    assert SCORE_WEIGHTS["outlier"] == 0.15


def test_perfect_dataset_scores_one():
    profile = _profile({"a": _column(), "b": _column()})
    assert compute_overall_score(profile) == pytest.approx(1.0)


def test_quality_scorecard_computed_correctly():
    before = _profile(
        {"age": _column(null_rate=0.30), "city": _column(null_rate=0.10, numeric=False, dtype="object")},
        rows=100, duplicates=10,
    )
    after = _profile(
        {"age": _column(null_rate=0.0), "city": _column(null_rate=0.0, numeric=False, dtype="object")},
        rows=90, duplicates=0,
    )
    plan = CleaningPlan(
        steps=[CleaningStep(action="impute", column="age", method="median",
                            rationale="nulls", priority=1)],
        estimated_quality_gain=0.3, warnings=[],
    )

    card = compute_quality_scorecard(before, after, plan=plan, retries_needed=1)

    assert card.overall_score_after > card.overall_score_before
    assert card.score_improvement == pytest.approx(
        card.overall_score_after - card.overall_score_before
    )
    assert card.rows_before == 100 and card.rows_after == 90
    assert card.rows_removed == 10
    assert card.null_rate_before == pytest.approx(0.20)
    assert card.null_rate_after == 0.0
    assert card.duplicate_rate_before == pytest.approx(0.10)
    assert card.cleaning_steps_applied == 1
    assert card.retries_needed == 1


def test_scorecard_marks_dropped_column():
    before = _profile({"a": _column(), "junk": _column(null_rate=1.0)})
    after = _profile({"a": _column()})

    card = compute_quality_scorecard(before, after)

    junk = next(c for c in card.columns if c.column == "junk")
    assert junk.was_modified is True
    assert "dropped" in junk.modification_summary
    assert junk.dtype_after == "—"


def test_scorecard_reports_imputed_null_count():
    before = _profile({"age": _column(null_rate=0.20)})
    after = _profile({"age": _column(null_rate=0.0)})
    plan = CleaningPlan(
        steps=[CleaningStep(action="impute", column="age", method="median",
                            rationale="x", priority=1)],
        estimated_quality_gain=0.1, warnings=[],
    )

    card = compute_quality_scorecard(before, after, plan=plan)
    age = next(c for c in card.columns if c.column == "age")

    assert age.was_modified is True
    assert "imputed 20 nulls via median" in age.modification_summary


def test_scorecard_follows_a_rename():
    """A renamed column must not be reported as dropped-and-recreated."""
    before = _profile({"old_name": _column()})
    after = _profile({"new_name": _column()})
    plan = CleaningPlan(
        steps=[CleaningStep(action="rename", column="old_name", method="rename",
                            value="new_name", rationale="clarity", priority=1)],
        estimated_quality_gain=0.0, warnings=[],
    )

    card = compute_quality_scorecard(before, after, plan=plan)

    assert len(card.columns) == 1
    assert "renamed to new_name" in card.columns[0].modification_summary


def test_unchanged_column_is_not_marked_modified():
    profile = _profile({"a": _column()})
    card = compute_quality_scorecard(profile, profile)

    assert card.columns[0].was_modified is False
    assert card.columns[0].modification_summary == "unchanged"


# --------------------------------------------------------------------------- #
# Correlations
# --------------------------------------------------------------------------- #


def test_correlation_filters_weak_pairs(tmp_path: Path):
    rng = np.random.default_rng(0)
    n = 200
    base = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "a": base,
            "b": base * 2 + rng.normal(0, 0.05, n),  # near-perfect with a
            "c": rng.normal(0, 1, n),                # independent -> weak
        }
    )
    path = tmp_path / "c.parquet"
    df.to_parquet(path, index=False)

    summary = compute_correlation_summary(str(path))

    pairs = {frozenset((p.col_a, p.col_b)) for p in summary.pairs}
    assert frozenset(("a", "b")) in pairs
    assert frozenset(("a", "c")) not in pairs
    assert all(abs(p.pearson_r) > 0.3 for p in summary.pairs)
    assert summary.strongest_pair is not None
    assert summary.strongest_pair.strength == "strong"
    assert summary.strongest_pair.direction == "positive"


def test_correlation_reports_negative_direction(tmp_path: Path):
    n = 100
    x = np.linspace(0, 10, n)
    df = pd.DataFrame({"x": x, "y": -3 * x + 1})
    path = tmp_path / "neg.parquet"
    df.to_parquet(path, index=False)

    summary = compute_correlation_summary(str(path))

    assert summary.strongest_pair.direction == "negative"
    assert summary.strongest_pair.pearson_r < 0


def test_correlation_handles_no_numeric_columns(tmp_path: Path):
    df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
    path = tmp_path / "s.parquet"
    df.to_parquet(path, index=False)

    summary = compute_correlation_summary(str(path))

    assert summary.pairs == []
    assert summary.strongest_pair is None
    assert "Insufficient numeric columns" in summary.note


def test_correlation_ignores_constant_columns(tmp_path: Path):
    """A zero-variance column yields NaN correlations, which must not leak out."""
    df = pd.DataFrame({"a": [1, 2, 3, 4], "const": [7, 7, 7, 7]})
    path = tmp_path / "k.parquet"
    df.to_parquet(path, index=False)

    summary = compute_correlation_summary(str(path))

    assert "Insufficient numeric columns" in summary.note


def test_correlation_pairs_are_capped(tmp_path: Path):
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 100)
    df = pd.DataFrame({f"c{i}": base + rng.normal(0, 0.01, 100) for i in range(12)})
    path = tmp_path / "many.parquet"
    df.to_parquet(path, index=False)

    summary = compute_correlation_summary(str(path))

    assert len(summary.pairs) <= report_mod.CORRELATION_MAX_PAIRS
    # Sorted strongest-first.
    magnitudes = [abs(p.pearson_r) for p in summary.pairs]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_correlation_handles_unreadable_file(tmp_path: Path):
    summary = compute_correlation_summary(str(tmp_path / "missing.parquet"))
    assert summary.pairs == []
    assert "Could not read" in summary.note


# --------------------------------------------------------------------------- #
# Outliers
# --------------------------------------------------------------------------- #


def test_outlier_summary_uses_conservative_method(tmp_path: Path):
    """When IQR and z-score disagree, the lower count wins."""
    # A tight core plus a few extremes: IQR flags fewer than z-score here.
    values = list(np.linspace(10.0, 11.0, 95)) + [50.0, 51.0, 52.0, 53.0, 54.0]
    df = pd.DataFrame({"v": values})
    path = tmp_path / "o.parquet"
    df.to_parquet(path, index=False)

    summary = compute_outlier_summary(str(path), _profile({"v": _column()}))

    assert len(summary.columns) == 1
    report = summary.columns[0]

    series = df["v"].astype("float64")
    z_count, _ = report_mod._zscore_outliers(series)
    iqr_count, _ = report_mod._iqr_outliers(series)
    expected_method = "iqr" if iqr_count <= z_count else "zscore"

    assert report.method == expected_method
    assert report.outlier_count == min(z_count, iqr_count)


def test_outlier_summary_skips_low_rate_columns(tmp_path: Path):
    df = pd.DataFrame({"v": np.linspace(0, 1, 500)})  # uniform, no outliers
    path = tmp_path / "clean.parquet"
    df.to_parquet(path, index=False)

    summary = compute_outlier_summary(str(path), _profile({"v": _column()}))

    assert summary.columns == []
    assert "No further treatment recommended" in summary.recommendation


def test_clipped_column_is_labelled_post_clip(tmp_path: Path):
    # 3 moderate extremes out of 100: both the IQR and z-score rules flag them,
    # so the conservative-minimum rule still yields a non-empty report. (A large
    # block of extremes would inflate sigma until z-score finds none, and the
    # reported minimum would correctly be zero — see the test above.)
    values = list(np.linspace(10.0, 11.0, 97)) + [20.0, 21.0, 22.0]
    df = pd.DataFrame({"v": values})
    path = tmp_path / "clip.parquet"
    df.to_parquet(path, index=False)

    plan = CleaningPlan(
        steps=[CleaningStep(action="clip", column="v", method="quantile",
                            value="0.01,0.99", rationale="outliers", priority=1)],
        estimated_quality_gain=0.1, warnings=[],
    )
    summary = compute_outlier_summary(str(path), _profile({"v": _column()}), plan)

    assert summary.columns
    assert "(post-clip)" in summary.columns[0].column


def test_outlier_bounds_are_reported(tmp_path: Path):
    # 3 moderate extremes out of 100: both the IQR and z-score rules flag them,
    # so the conservative-minimum rule still yields a non-empty report. (A large
    # block of extremes would inflate sigma until z-score finds none, and the
    # reported minimum would correctly be zero — see the test above.)
    values = list(np.linspace(10.0, 11.0, 97)) + [20.0, 21.0, 22.0]
    df = pd.DataFrame({"v": values})
    path = tmp_path / "b.parquet"
    df.to_parquet(path, index=False)

    summary = compute_outlier_summary(str(path), _profile({"v": _column()}))

    col = summary.columns[0]
    assert col.lower_bound is not None and col.upper_bound is not None
    assert col.lower_bound < col.upper_bound


# --------------------------------------------------------------------------- #
# Distributions
# --------------------------------------------------------------------------- #


def test_distribution_shape_classification():
    profile = _profile(
        {
            "normal": _column(skewness=0.1, mean=0.0, median=0.0),
            "right": _column(skewness=1.8),
            "left": _column(skewness=-1.8),
            "unknown": _column(),
        }
    )
    shapes = {
        d.column: d.distribution_shape for d in compute_distribution_summary(profile)
    }

    assert shapes["normal"] == "normal"
    assert shapes["right"] == "right_skewed"
    assert shapes["left"] == "left_skewed"
    assert shapes["unknown"] == "unknown"


def test_bimodality_overrides_skewness():
    profile = _profile(
        {"two_peaks": _column(skewness=0.05, bimodality_coefficient=0.8)}
    )
    summary = compute_distribution_summary(profile)
    assert summary[0].distribution_shape == "bimodal"


def test_categorical_distribution_has_top_values_and_no_numeric_stats():
    top = [{"value": "NYC", "count": 40, "pct": 0.4}]
    profile = _profile(
        {"city": _column(numeric=False, dtype="object", top_values=top)}
    )
    summary = compute_distribution_summary(profile)

    assert summary[0].top_values == top
    assert summary[0].mean is None
    assert summary[0].distribution_shape is None


def test_numeric_distribution_carries_percentiles():
    profile = _profile({"v": _column(mean=5.0, median=4.0, p25=2.0, p75=8.0, std=1.5)})
    summary = compute_distribution_summary(profile)[0]

    assert summary.p25 == 2.0 and summary.p75 == 8.0
    assert summary.mean == 5.0 and summary.std == 1.5


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #


def _record(node, attempt, tin, tout, usd):
    return {
        "node": node, "attempt": attempt, "input_tokens": tin,
        "output_tokens": tout, "model": "claude-sonnet-4-6", "estimated_usd": usd,
    }


def test_cost_report_sums_correctly():
    records = [
        _record("planner", 0, 1000, 200, 0.006),
        _record("planner", 1, 1500, 300, 0.009),
        _record("report_summary", 1, 800, 400, 0.008),
    ]
    report = compute_cost_report(records, "claude-sonnet-4-6")

    assert report.total_input_tokens == 3300
    assert report.total_output_tokens == 900
    assert report.total_tokens == 4200 == sum(
        r["input_tokens"] + r["output_tokens"] for r in records
    )
    assert report.total_estimated_usd == pytest.approx(0.023)
    assert report.cost_by_node == {
        "planner": pytest.approx(0.015), "report_summary": pytest.approx(0.008)
    }
    assert len(report.cost_by_attempt) == 3


def test_cost_warning_above_threshold():
    records = [_record("planner", 0, 100000, 20000, 0.15)]
    report = compute_cost_report(records, "claude-sonnet-4-6")

    assert "Cost exceeded" in report.note


def test_cost_note_has_no_warning_below_threshold():
    records = [_record("planner", 0, 1000, 100, 0.005)]
    report = compute_cost_report(records, "claude-sonnet-4-6")

    assert "Cost exceeded" not in report.note
    assert "Verify against" in report.note


def test_cost_report_handles_no_llm_calls():
    report = compute_cost_report([], "claude-sonnet-4-6")

    assert report.total_tokens == 0
    assert report.total_estimated_usd == 0.0
    assert report.model_used == "claude-sonnet-4-6"


# --------------------------------------------------------------------------- #
# Narrative + assembly
# --------------------------------------------------------------------------- #


def _base_state(tmp_path: Path, df: pd.DataFrame) -> dict:
    from backend.agent.nodes.profile import build_profile

    cleaned = tmp_path / "cleaned.parquet"
    df.to_parquet(cleaned, index=False)

    dirty = df.copy()
    dirty.loc[dirty.index[:2], dirty.columns[0]] = None

    return {
        "job_id": "job-report",
        "dataset_name": "test.csv",
        "input_path": str(tmp_path / "raw.csv"),
        "cleaned_path": str(cleaned),
        "output_dir": str(tmp_path),
        "profile": build_profile(dirty),
        "plan": CleaningPlan(
            steps=[CleaningStep(action="impute", column=str(df.columns[0]),
                                method="median", rationale="nulls", priority=1)],
            estimated_quality_gain=0.2, warnings=[],
        ),
        "plan_history": [],
        "execution_result": ExecutionResult(success=True, job_id="job-report",
                                            rows_before=len(df) + 0, rows_after=len(df)),
        "cost_records": [_record("planner", 0, 1000, 200, 0.006)],
        "cost_usd": 0.006,
        "retry_count": 0,
        "validation_passed": True,
    }


async def test_fallback_summary_used_on_llm_failure(tmp_path: Path):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 4.0, 6.0, 8.0, 10.0]})
    state = _base_state(tmp_path, df)

    client = MagicMock()
    client.messages.create = AsyncMock(side_effect=RuntimeError("API down"))

    with patch.object(report_mod, "get_anthropic_client", return_value=client), \
         patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
        result = await report_node(state)

    report = result["report"]
    assert report.executive_summary
    assert "improved overall data quality score" in report.executive_summary


async def test_narrative_used_when_llm_succeeds(tmp_path: Path):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    state = _base_state(tmp_path, df)

    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="A crisp three-paragraph summary.")],
        usage=SimpleNamespace(input_tokens=900, output_tokens=180),
    )
    client = MagicMock()
    client.messages.create = AsyncMock(return_value=response)

    with patch.object(report_mod, "get_anthropic_client", return_value=client), \
         patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
        result = await report_node(state)

    report = result["report"]
    assert report.executive_summary == "A crisp three-paragraph summary."
    # The narrative call must be billed too.
    assert any(r["node"] == "report_summary" for r in result["cost_records"])
    assert report.cost_report.total_input_tokens == 1900


async def test_full_report_assembles_without_error(tmp_path: Path):
    """Integration: a real 5-row, 3-column CSV through the whole report node."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0],
            "label": ["a", "b", "a", "b", "a"],
        }
    )
    raw = tmp_path / "raw.csv"
    df.to_csv(raw, index=False)
    state = _base_state(tmp_path, df)
    state["input_path"] = str(raw)

    with patch.object(report_mod, "get_anthropic_client", return_value=None), \
         patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
        result = await report_node(state)

    report = result["report"]
    assert isinstance(report, EDAReport)
    EDAReport(**report.model_dump(mode="json"))  # round-trips through JSON

    assert report.job_id == "job-report"
    assert report.status in {"completed", "completed_with_warnings"}
    assert isinstance(report.quality_scorecard, QualityScorecard)
    assert isinstance(report.cost_report, CostReport)
    assert len(report.distributions) == 3
    assert result["status"] == report.status
    assert result["current_node"] == "report"

    # report.json is written next to the cleaned data for direct access.
    assert (tmp_path / "report.json").exists()


async def test_status_downgrades_with_residual_nulls(tmp_path: Path):
    df = pd.DataFrame({"a": [1.0, None, 3.0, None, 5.0], "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
    state = _base_state(tmp_path, df)

    with patch.object(report_mod, "get_anthropic_client", return_value=None), \
         patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
        result = await report_node(state)

    assert result["report"].status == "completed_with_warnings"


async def test_report_progress_events_emitted(tmp_path: Path):
    from backend.shared import events

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    state = _base_state(tmp_path, df)

    captured = []
    events.set_event_sink(captured.append)
    try:
        with patch.object(report_mod, "get_anthropic_client", return_value=None), \
             patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
            await report_node(state)
    finally:
        events.set_event_sink(None)

    stages = [e.stage for e in captured if e.type == "report_progress"]
    assert stages == [
        "scorecard", "correlations", "outliers", "distributions", "narrative", "complete"
    ]


async def test_report_survives_missing_cleaned_file(tmp_path: Path):
    """A missing artefact degrades the report; it must not raise."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    state = _base_state(tmp_path, df)
    Path(state["cleaned_path"]).unlink()

    with patch.object(report_mod, "get_anthropic_client", return_value=None), \
         patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
        result = await report_node(state)

    assert isinstance(result["report"], EDAReport)
    assert result["report"].quality_scorecard.rows_after == 0


async def test_truncated_narrative_falls_back(tmp_path: Path):
    """A summary cut off at max_tokens must not be shipped to the user."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    state = _base_state(tmp_path, df)

    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="This sentence stops mid-")],
        usage=SimpleNamespace(input_tokens=900, output_tokens=1000),
        stop_reason="max_tokens",
    )
    client = MagicMock()
    client.messages.create = AsyncMock(return_value=response)

    with patch.object(report_mod, "get_anthropic_client", return_value=client), \
         patch.object(report_mod, "save_report", AsyncMock(return_value=False)):
        result = await report_node(state)

    summary = result["report"].executive_summary
    assert "stops mid-" not in summary
    assert "improved overall data quality score" in summary
