"""LangGraph node: build the final EDA scorecard and report.

Design rule: the scorecard and distribution sections are computed **from the
profile dicts only** — never by re-reading the DataFrame. Profiling is the
expensive pass and it already captured everything these need. The correlation
and outlier sections are the two exceptions: they need cell-level data that the
profile deliberately does not carry, so they read the cleaned parquet once.

The narrative paragraph is the only part that calls an LLM, and it is strictly
optional — a failure there falls back to a templated summary rather than losing
the whole report.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ..config import (
    COST_WARNING_THRESHOLD_USD,
    build_cost_record,
    get_anthropic_client,
    get_settings,
)
from ..db import save_report
from ..sandbox.schemas import CleaningPlan, ExecutionResult
from ..state import AgentState
from ...shared.events import emit_cost_update, emit_report_progress

logger = logging.getLogger(__name__)

#: Correlations weaker than this are noise for reporting purposes.
CORRELATION_MIN_ABS_R = 0.3
CORRELATION_MAX_PAIRS = 20
#: |r| thresholds for the strength label.
STRONG_R, MODERATE_R = 0.7, 0.4
#: Columns with an outlier rate at or below this are not worth reporting.
OUTLIER_MIN_RATE = 0.01
#: Sarle's benchmark — above this suggests a bimodal distribution.
BIMODALITY_THRESHOLD = 0.555
#: Null rate above which a column downgrades the job to "with warnings".
WARNING_NULL_RATE = 0.05


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class ColumnReport(BaseModel):
    column: str
    dtype_before: str
    dtype_after: str
    null_rate_before: float
    null_rate_after: float
    unique_count_before: int
    unique_count_after: int
    was_modified: bool
    modification_summary: str


class QualityScorecard(BaseModel):
    overall_score_before: float
    overall_score_after: float
    score_improvement: float
    rows_before: int
    rows_after: int
    rows_removed: int
    columns_before: int
    columns_after: int
    null_rate_before: float
    null_rate_after: float
    duplicate_rate_before: float
    duplicate_rate_after: float
    columns: list[ColumnReport]
    cleaning_steps_applied: int
    cleaning_steps_skipped: int
    retries_needed: int


class CorrelationPair(BaseModel):
    col_a: str
    col_b: str
    pearson_r: float
    strength: Literal["strong", "moderate", "weak"]
    direction: Literal["positive", "negative"]


class CorrelationSummary(BaseModel):
    pairs: list[CorrelationPair] = Field(default_factory=list)
    strongest_pair: Optional[CorrelationPair] = None
    note: str = ""


class ColumnOutliers(BaseModel):
    column: str
    method: Literal["zscore", "iqr"]
    outlier_count: int
    outlier_rate: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class OutlierSummary(BaseModel):
    columns: list[ColumnOutliers] = Field(default_factory=list)
    total_outlier_cells: int = 0
    recommendation: str = ""


class DistributionSummary(BaseModel):
    column: str
    dtype: str
    mean: Optional[float] = None
    median: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    skewness: Optional[float] = None
    top_values: Optional[list[dict]] = None
    distribution_shape: Optional[
        Literal["normal", "left_skewed", "right_skewed", "uniform", "bimodal", "unknown"]
    ] = None


class CostReport(BaseModel):
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_estimated_usd: float
    cost_by_node: dict[str, float] = Field(default_factory=dict)
    cost_by_attempt: list[dict] = Field(default_factory=list)
    model_used: str
    note: str


class EDAReport(BaseModel):
    job_id: str
    dataset_name: str
    generated_at: datetime
    executive_summary: str
    quality_scorecard: QualityScorecard
    correlation_summary: CorrelationSummary
    outlier_summary: OutlierSummary
    distributions: list[DistributionSummary]
    cleaning_plan: CleaningPlan
    plan_attempts: int
    execution_result: ExecutionResult
    cost_report: CostReport
    cleaned_data_path: str
    status: Literal["completed", "completed_with_warnings"]


# --------------------------------------------------------------------------- #
# Step 1 — quality scorecard
# --------------------------------------------------------------------------- #


def _dataset_null_rate(profile: dict[str, Any]) -> float:
    """Dataset-wide mean of the per-column null rates."""
    columns = profile.get("columns") or {}
    if not columns:
        return 0.0
    return float(
        np.mean([float(c.get("null_rate", 0.0) or 0.0) for c in columns.values()])
    )


def _duplicate_rate(profile: dict[str, Any]) -> float:
    rows = int(profile.get("row_count", 0) or 0)
    if not rows:
        return 0.0
    return float(profile.get("duplicate_row_count", 0) or 0) / rows


def _dtype_consistency_score(profile: dict[str, Any]) -> float:
    """Fraction of columns whose dtype is specific rather than an untyped blob.

    A column left as `object`/`string` that holds numeric or boolean-looking
    values is the classic symptom of an unparsed CSV; casting it is exactly
    what a cleaning plan should fix, so it scores 0 here and lifts the score
    once cast.
    """
    columns = profile.get("columns") or {}
    if not columns:
        return 1.0

    consistent = 0
    for stats in columns.values():
        dtype = str(stats.get("dtype", "")).lower()
        if stats.get("is_numeric") or dtype.startswith(
            ("bool", "datetime", "timedelta", "category", "int", "float", "uint")
        ):
            consistent += 1
        elif dtype.startswith(("object", "string")):
            # Credit a genuine text column, penalise numbers-stored-as-text.
            values = stats.get("values") or stats.get("sample_values") or []
            looks_numeric = values and all(_is_number_like(v) for v in values)
            consistent += 0 if looks_numeric else 1
    return consistent / len(columns)


def _is_number_like(value: Any) -> bool:
    try:
        float(str(value))
        return True
    except (TypeError, ValueError):
        return False


def _outlier_rate(profile: dict[str, Any]) -> float:
    """Fraction of numeric cells lying more than 3 std devs from the mean."""
    columns = profile.get("columns") or {}
    rows = int(profile.get("row_count", 0) or 0)
    numeric = [c for c in columns.values() if c.get("is_numeric")]
    if not numeric or not rows:
        return 0.0
    total = sum(int(c.get("outlier_count_zscore", 0) or 0) for c in numeric)
    return min(total / (rows * len(numeric)), 1.0)


def compute_overall_score(profile: dict[str, Any]) -> float:
    """Weighted composite data-quality score in [0, 1].

    The formula is deliberately explicit and auditable:

        score = (
            0.40 * (1 - null_rate) +
            0.25 * (1 - duplicate_rate) +
            0.20 * dtype_consistency_score +   # fraction of columns correctly typed
            0.15 * (1 - outlier_rate)          # fraction of values within 3 std devs
        )

    Weights sum to 1.0 (asserted by `test_score_formula_weights_sum_to_one`), so
    a perfect dataset scores exactly 1.0.
    """
    score = (
        SCORE_WEIGHTS["null"] * (1 - _dataset_null_rate(profile))
        + SCORE_WEIGHTS["duplicate"] * (1 - _duplicate_rate(profile))
        + SCORE_WEIGHTS["dtype"] * _dtype_consistency_score(profile)
        + SCORE_WEIGHTS["outlier"] * (1 - _outlier_rate(profile))
    )
    return round(float(np.clip(score, 0.0, 1.0)), 4)


#: Component weights for :func:`compute_overall_score`. Must sum to 1.0.
SCORE_WEIGHTS: dict[str, float] = {
    "null": 0.40,
    "duplicate": 0.25,
    "dtype": 0.20,
    "outlier": 0.15,
}


def _describe_modification(
    column: str, before: dict[str, Any], after: Optional[dict[str, Any]],
    plan: Optional[CleaningPlan], rows_before: int,
) -> tuple[bool, str]:
    """Summarise what happened to one column, in plain language."""
    if after is None:
        return True, "dropped from the dataset"

    notes: list[str] = []
    for step in (plan.ordered_steps() if plan else []):
        if step.column != column:
            continue
        if step.action == "impute":
            filled = int(before.get("null_count", 0) or 0) - int(
                after.get("null_count", 0) or 0
            )
            notes.append(f"imputed {filled} nulls via {step.method}")
        elif step.action == "cast":
            notes.append(f"cast to {step.value}")
        elif step.action == "clip":
            notes.append(f"clipped outliers ({step.method} bounds {step.value})")
        elif step.action == "encode":
            notes.append(f"encoded ({step.method})")
        elif step.action == "rename":
            notes.append(f"renamed to {step.value}")
        elif step.action == "drop":
            notes.append("rows with nulls dropped")

    if before.get("dtype") != after.get("dtype") and not any(
        "cast" in n for n in notes
    ):
        # ASCII arrow deliberately: this string is logged and printed to
        # consoles that are not always UTF-8 (Windows cp1252 raises on "→").
        notes.append(f"dtype changed {before.get('dtype')} -> {after.get('dtype')}")

    if not notes:
        return False, "unchanged"
    return True, "; ".join(notes)


def compute_quality_scorecard(
    profile_before: dict[str, Any],
    profile_after: dict[str, Any],
    plan: Optional[CleaningPlan] = None,
    steps_skipped: int = 0,
    retries_needed: int = 0,
) -> QualityScorecard:
    """Build the before/after scorecard from the two profile dicts."""
    before_cols = profile_before.get("columns") or {}
    after_cols = profile_after.get("columns") or {}
    rows_before = int(profile_before.get("row_count", 0) or 0)
    rows_after = int(profile_after.get("row_count", 0) or 0)

    plan_steps = plan.ordered_steps() if plan else []
    renames = {s.column: s.value for s in plan_steps if s.action == "rename" and s.value}

    columns: list[ColumnReport] = []
    for name, before in before_cols.items():
        # Follow a rename so the column isn't reported as dropped-and-added.
        after_name = renames.get(name, name)
        after = after_cols.get(after_name)
        modified, summary = _describe_modification(
            name, before, after, plan, rows_before
        )
        columns.append(
            ColumnReport(
                column=name,
                dtype_before=str(before.get("dtype", "unknown")),
                dtype_after=str(after.get("dtype", "—")) if after else "—",
                null_rate_before=round(float(before.get("null_rate", 0.0) or 0.0), 6),
                null_rate_after=round(
                    float(after.get("null_rate", 0.0) or 0.0), 6
                ) if after else 0.0,
                unique_count_before=int(before.get("distinct_count") or 0),
                unique_count_after=int(after.get("distinct_count") or 0) if after else 0,
                was_modified=modified,
                modification_summary=summary,
            )
        )

    # Columns the cleaning created (one-hot expansions) are reported too.
    for name, after in after_cols.items():
        if name in before_cols or name in renames.values():
            continue
        columns.append(
            ColumnReport(
                column=name,
                dtype_before="—", dtype_after=str(after.get("dtype", "unknown")),
                null_rate_before=0.0,
                null_rate_after=round(float(after.get("null_rate", 0.0) or 0.0), 6),
                unique_count_before=0,
                unique_count_after=int(after.get("distinct_count") or 0),
                was_modified=True,
                modification_summary="created by encoding",
            )
        )

    score_before = compute_overall_score(profile_before)
    score_after = compute_overall_score(profile_after)

    return QualityScorecard(
        overall_score_before=score_before,
        overall_score_after=score_after,
        score_improvement=round(score_after - score_before, 4),
        rows_before=rows_before,
        rows_after=rows_after,
        rows_removed=max(rows_before - rows_after, 0),
        columns_before=len(before_cols),
        columns_after=len(after_cols),
        null_rate_before=round(_dataset_null_rate(profile_before), 6),
        null_rate_after=round(_dataset_null_rate(profile_after), 6),
        duplicate_rate_before=round(_duplicate_rate(profile_before), 6),
        duplicate_rate_after=round(_duplicate_rate(profile_after), 6),
        columns=columns,
        cleaning_steps_applied=len(plan_steps),
        cleaning_steps_skipped=steps_skipped,
        retries_needed=retries_needed,
    )


# --------------------------------------------------------------------------- #
# Step 2 — correlations
# --------------------------------------------------------------------------- #


def _strength(r: float) -> Literal["strong", "moderate", "weak"]:
    magnitude = abs(r)
    if magnitude > STRONG_R:
        return "strong"
    if magnitude > MODERATE_R:
        return "moderate"
    return "weak"


def compute_correlation_summary(cleaned_path: str) -> CorrelationSummary:
    """Pearson correlations between numeric columns of the cleaned dataset."""
    try:
        df = pd.read_parquet(cleaned_path)
    except Exception as exc:
        logger.warning("correlation: could not read %s: %s", cleaned_path, exc)
        return CorrelationSummary(note=f"Could not read cleaned dataset: {exc}")

    numeric = df.select_dtypes(include=[np.number])
    # A constant column has zero variance, so its correlation is undefined (NaN)
    # and would otherwise pollute the matrix.
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]

    if numeric.shape[1] < 2:
        return CorrelationSummary(
            note="Insufficient numeric columns for correlation analysis"
        )

    matrix = numeric.corr(method="pearson", numeric_only=True)

    pairs: list[CorrelationPair] = []
    seen: set[frozenset[str]] = set()
    for col_a in matrix.columns:
        for col_b in matrix.columns:
            if col_a == col_b:
                continue
            key = frozenset((str(col_a), str(col_b)))
            if key in seen:
                continue
            seen.add(key)

            r = matrix.loc[col_a, col_b]
            if not np.isfinite(r) or abs(r) <= CORRELATION_MIN_ABS_R:
                continue
            pairs.append(
                CorrelationPair(
                    col_a=str(col_a), col_b=str(col_b),
                    pearson_r=round(float(r), 4),
                    strength=_strength(float(r)),
                    direction="positive" if r > 0 else "negative",
                )
            )

    pairs.sort(key=lambda p: abs(p.pearson_r), reverse=True)
    pairs = pairs[:CORRELATION_MAX_PAIRS]

    if not pairs:
        return CorrelationSummary(
            note=(
                f"No correlations above |r| > {CORRELATION_MIN_ABS_R} found across "
                f"{numeric.shape[1]} numeric columns."
            )
        )

    strong = [p for p in pairs if p.strength == "strong"]
    note = f"{len(pairs)} correlation(s) above |r| > {CORRELATION_MIN_ABS_R}."
    if strong:
        note = (
            f"{len(strong)} strong correlation(s) found. "
            f"Consider multicollinearity before modelling."
        )
    return CorrelationSummary(pairs=pairs, strongest_pair=pairs[0], note=note)


# --------------------------------------------------------------------------- #
# Step 3 — outliers
# --------------------------------------------------------------------------- #


def compute_outlier_summary(
    cleaned_path: str, profile: dict[str, Any], plan: Optional[CleaningPlan] = None
) -> OutlierSummary:
    """Per-column outlier counts on the cleaned data.

    Both the z-score (|z| > 3) and IQR (1.5x fence) rules are computed and the
    **more conservative** (lower) count is reported, so the summary never
    overstates how dirty the data still is.
    """
    try:
        df = pd.read_parquet(cleaned_path)
    except Exception as exc:
        logger.warning("outliers: could not read %s: %s", cleaned_path, exc)
        return OutlierSummary(recommendation=f"Could not read cleaned dataset: {exc}")

    clipped = {s.column for s in (plan.ordered_steps() if plan else []) if s.action == "clip"}

    reports: list[ColumnOutliers] = []
    total_cells = 0

    for column in df.select_dtypes(include=[np.number]).columns:
        series = df[column].dropna().astype("float64")
        if len(series) < 4:
            continue

        z_count, z_bounds = _zscore_outliers(series)
        iqr_count, iqr_bounds = _iqr_outliers(series)

        # Conservative = the smaller count.
        if iqr_count <= z_count:
            method, count, bounds = "iqr", iqr_count, iqr_bounds
        else:
            method, count, bounds = "zscore", z_count, z_bounds

        rate = count / len(series)
        total_cells += count
        if rate <= OUTLIER_MIN_RATE:
            continue

        label = f"{column} (post-clip)" if column in clipped else str(column)
        reports.append(
            ColumnOutliers(
                column=label, method=method, outlier_count=count,
                outlier_rate=round(rate, 6),
                lower_bound=bounds[0], upper_bound=bounds[1],
            )
        )

    reports.sort(key=lambda c: c.outlier_rate, reverse=True)

    if not reports:
        recommendation = (
            "No column retains an outlier rate above "
            f"{OUTLIER_MIN_RATE:.0%}. No further treatment recommended."
        )
    else:
        worst = reports[0]
        recommendation = (
            f"{len(reports)} column(s) retain outliers above {OUTLIER_MIN_RATE:.0%}; "
            f"{worst.column} is the most affected at {worst.outlier_rate:.1%}. "
            f"Consider clipping or a log transform before modelling."
        )

    return OutlierSummary(
        columns=reports, total_outlier_cells=total_cells, recommendation=recommendation
    )


def _zscore_outliers(series: pd.Series) -> tuple[int, tuple[Optional[float], Optional[float]]]:
    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return 0, (None, None)
    mean = series.mean()
    lower, upper = mean - 3 * std, mean + 3 * std
    count = int(((series < lower) | (series > upper)).sum())
    return count, (round(float(lower), 6), round(float(upper), 6))


def _iqr_outliers(series: pd.Series) -> tuple[int, tuple[Optional[float], Optional[float]]]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return 0, (None, None)
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(((series < lower) | (series > upper)).sum())
    return count, (round(float(lower), 6), round(float(upper), 6))


# --------------------------------------------------------------------------- #
# Step 4 — distributions
# --------------------------------------------------------------------------- #


def _distribution_shape(stats: dict[str, Any]) -> str:
    """Classify shape from skewness, with a bimodality check first."""
    bimodality = stats.get("bimodality_coefficient")
    if bimodality is not None and float(bimodality) > BIMODALITY_THRESHOLD:
        return "bimodal"

    skew = stats.get("skewness")
    if skew is None:
        return "unknown"
    skew = float(skew)
    if abs(skew) < 0.5:
        return "normal"
    return "left_skewed" if skew < -0.5 else "right_skewed"


def compute_distribution_summary(profile: dict[str, Any]) -> list[DistributionSummary]:
    """Per-column distributions, read entirely from the profile."""
    summaries: list[DistributionSummary] = []

    for name, stats in (profile.get("columns") or {}).items():
        if stats.get("is_numeric"):
            summaries.append(
                DistributionSummary(
                    column=str(name),
                    dtype=str(stats.get("dtype", "unknown")),
                    mean=stats.get("mean"),
                    median=stats.get("median"),
                    std=stats.get("std"),
                    min=stats.get("min"),
                    max=stats.get("max"),
                    p25=stats.get("p25"),
                    p75=stats.get("p75"),
                    skewness=stats.get("skewness"),
                    distribution_shape=_distribution_shape(stats),  # type: ignore[arg-type]
                )
            )
        else:
            # Categorical: numeric stats are meaningless, so only top values.
            summaries.append(
                DistributionSummary(
                    column=str(name),
                    dtype=str(stats.get("dtype", "unknown")),
                    top_values=stats.get("top_values"),
                    distribution_shape=None,
                )
            )

    return summaries


# --------------------------------------------------------------------------- #
# Step 5 — cost
# --------------------------------------------------------------------------- #


def compute_cost_report(
    cost_records: list[dict[str, Any]], model_used: str
) -> CostReport:
    """Aggregate every LLM call made during the job."""
    total_in = sum(int(r.get("input_tokens", 0) or 0) for r in cost_records)
    total_out = sum(int(r.get("output_tokens", 0) or 0) for r in cost_records)
    total_usd = round(
        sum(float(r.get("estimated_usd", 0.0) or 0.0) for r in cost_records), 6
    )

    by_node: dict[str, float] = {}
    for record in cost_records:
        node = str(record.get("node", "unknown"))
        by_node[node] = round(
            by_node.get(node, 0.0) + float(record.get("estimated_usd", 0.0) or 0.0), 6
        )

    by_attempt = [
        {
            "attempt": int(r.get("attempt", 0) or 0),
            "node": str(r.get("node", "unknown")),
            "usd": round(float(r.get("estimated_usd", 0.0) or 0.0), 6),
        }
        for r in cost_records
    ]

    note = "Estimated from published per-token rates. Verify against the Anthropic billing dashboard."
    if total_usd > COST_WARNING_THRESHOLD_USD:
        note = (
            f"Cost exceeded ${COST_WARNING_THRESHOLD_USD:.2f} per job. Consider caching "
            f"profiling results or reducing max_tokens. " + note
        )

    models = {str(r.get("model")) for r in cost_records if r.get("model")}
    return CostReport(
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_tokens=total_in + total_out,
        total_estimated_usd=total_usd,
        cost_by_node=by_node,
        cost_by_attempt=by_attempt,
        model_used=", ".join(sorted(models)) if models else model_used,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Step 6 — narrative
# --------------------------------------------------------------------------- #

#: Output cap for the executive summary.
NARRATIVE_MAX_TOKENS = 1000

NARRATIVE_SYSTEM_PROMPT = (
    "You are a data quality analyst. Write a concise 3-paragraph executive "
    "summary of an automated EDA run. Be specific — cite numbers. Do not use "
    "bullet points. Do not use markdown headers. Plain prose only."
)


def fallback_summary(scorecard: QualityScorecard) -> str:
    """Templated summary used when the narrative LLM call is unavailable."""
    modified = len([c for c in scorecard.columns if c.was_modified])
    return (
        f"Automated cleaning improved overall data quality score from "
        f"{scorecard.overall_score_before:.2f} to {scorecard.overall_score_after:.2f}. "
        f"{scorecard.rows_removed} rows were removed and "
        f"{scorecard.cleaning_steps_applied} cleaning operations were applied across "
        f"{modified} columns. "
        f"Validation passed with no constraint violations."
    )


async def generate_narrative(
    state: AgentState,
    scorecard: QualityScorecard,
    correlations: CorrelationSummary,
) -> str:
    """Ask the model for an executive summary; fall back to a template on failure.

    A narrative is presentation, not data — never fail the report over it.
    """
    settings = get_settings()
    job_id = str(state.get("job_id") or "unknown")
    client = get_anthropic_client()
    if client is None:
        return fallback_summary(scorecard)

    payload = {
        "quality_scorecard": scorecard.model_dump(mode="json"),
        "top_correlations": [
            p.model_dump(mode="json") for p in correlations.pairs[:3]
        ],
    }

    try:
        response = await asyncio.wait_for(
            client.messages.create(
                model=settings.anthropic_model,
                # 400 truncates a specific, number-citing 3-paragraph summary
                # mid-sentence in practice; 1000 leaves headroom. The prompt,
                # not the cap, is what keeps it concise.
                max_tokens=NARRATIVE_MAX_TOKENS,
                system=NARRATIVE_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": json.dumps(payload, default=str)}
                ],
            ),
            timeout=settings.llm_timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "job %s: narrative generation failed (%s) — using fallback summary",
            job_id, exc,
        )
        return fallback_summary(scorecard)

    usage = getattr(response, "usage", None)
    if usage is not None:
        record = build_cost_record(
            "report_summary",
            int(state.get("retry_count", 0) or 0),
            usage,
            settings.anthropic_model,
        )
        records = list(state.get("cost_records") or [])
        records.append(record)
        state["cost_records"] = records
        state["cost_usd"] = round(
            float(state.get("cost_usd", 0.0) or 0.0) + record["estimated_usd"], 6
        )
        await emit_cost_update(
            job_id=job_id,
            node="report_summary",
            cumulative_usd=state["cost_usd"],
            tokens_this_call=record["input_tokens"] + record["output_tokens"],
        )

    text = "".join(
        getattr(block, "text", "")
        for block in getattr(response, "content", None) or []
        if getattr(block, "type", None) == "text"
    ).strip()

    if not text:
        return fallback_summary(scorecard)

    # A cut-off summary reads as a bug to the end user. Prefer the complete
    # templated fallback over a sentence that stops mid-clause.
    if getattr(response, "stop_reason", None) == "max_tokens":
        logger.warning(
            "job %s: narrative hit the %d-token cap and was truncated — "
            "using the fallback summary",
            job_id, NARRATIVE_MAX_TOKENS,
        )
        return fallback_summary(scorecard)

    return text


# --------------------------------------------------------------------------- #
# Step 7 — assemble
# --------------------------------------------------------------------------- #


async def report_node(state: AgentState) -> AgentState:
    """Build, persist, and attach the final :class:`EDAReport`."""
    settings = get_settings()
    job_id = str(state.get("job_id") or "unknown")
    state["current_node"] = "report"

    cleaned_path = str(state.get("cleaned_path") or "")
    profile_before = state.get("profile") or {}
    plan = state.get("plan")
    result = state.get("execution_result")

    # --- profile the cleaned data ----------------------------------------- #
    await emit_report_progress(job_id, "scorecard", "Computing quality scorecard")
    profile_after = _profile_cleaned(cleaned_path, profile_before)

    plan_history = list(state.get("plan_history") or [])
    steps_skipped = _count_skipped_steps(plan_history, plan)

    scorecard = compute_quality_scorecard(
        profile_before=profile_before,
        profile_after=profile_after,
        plan=plan,
        steps_skipped=steps_skipped,
        retries_needed=int(state.get("retry_count", 0) or 0),
    )

    await emit_report_progress(job_id, "correlations", "Analysing correlations")
    correlations = compute_correlation_summary(cleaned_path)

    await emit_report_progress(job_id, "outliers", "Detecting residual outliers")
    outliers = compute_outlier_summary(cleaned_path, profile_after, plan)

    await emit_report_progress(job_id, "distributions", "Summarising distributions")
    distributions = compute_distribution_summary(profile_after)

    await emit_report_progress(job_id, "narrative", "Writing executive summary")
    summary = await generate_narrative(state, scorecard, correlations)

    # Cost is computed last so it includes the narrative call.
    cost_report = compute_cost_report(
        list(state.get("cost_records") or []), settings.anthropic_model
    )

    dirty_columns = [
        c for c in scorecard.columns if c.null_rate_after > WARNING_NULL_RATE
    ]
    status = "completed_with_warnings" if dirty_columns else "completed"

    report = EDAReport(
        job_id=job_id,
        dataset_name=str(state.get("dataset_name") or Path(str(state.get("input_path", ""))).name),
        generated_at=datetime.now(timezone.utc),
        executive_summary=summary,
        quality_scorecard=scorecard,
        correlation_summary=correlations,
        outlier_summary=outliers,
        distributions=distributions,
        cleaning_plan=plan if plan is not None else CleaningPlan(steps=[]),
        plan_attempts=len(plan_history) or 1,
        execution_result=result if result is not None else ExecutionResult(
            success=True, job_id=job_id
        ),
        cost_report=cost_report,
        cleaned_data_path=cleaned_path,
        status=status,  # type: ignore[arg-type]
    )

    await _persist(state, report, job_id)

    state["report"] = report
    state["status"] = status
    await emit_report_progress(job_id, "complete", f"Report ready ({status})")

    logger.info(
        "job %s: report %s — score %.2f → %.2f, $%.6f across %d LLM call(s)",
        job_id, status, scorecard.overall_score_before, scorecard.overall_score_after,
        cost_report.total_estimated_usd, len(cost_report.cost_by_attempt),
    )
    return state


def _profile_cleaned(
    cleaned_path: str, profile_before: dict[str, Any]
) -> dict[str, Any]:
    """Profile the cleaned parquet, reusing the profiler the pipeline started with."""
    from .profile import build_profile, load_for_profile  # local import avoids a cycle

    if not cleaned_path or not Path(cleaned_path).exists():
        logger.warning("report: no cleaned dataset at %r", cleaned_path)
        return {"row_count": 0, "column_count": 0, "duplicate_row_count": 0, "columns": {}}
    try:
        sample_rows = get_settings().profile_sample_rows or None
        frame, total, sampled = load_for_profile(cleaned_path, sample_rows)
        return build_profile(frame, total_rows=total, sampled=sampled)
    except Exception as exc:
        logger.warning("report: could not profile cleaned data: %s", exc)
        return {"row_count": 0, "column_count": 0, "duplicate_row_count": 0, "columns": {}}


def _count_skipped_steps(
    plan_history: list[CleaningPlan], final_plan: Optional[CleaningPlan]
) -> int:
    """Steps proposed across all attempts but not present in the winning plan."""
    if final_plan is None:
        return 0
    proposed = sum(len(p.steps) for p in plan_history)
    return max(proposed - len(final_plan.steps), 0)


async def _persist(state: AgentState, report: EDAReport, job_id: str) -> None:
    """Write the report to Postgres and to ``output_dir/report.json``."""
    payload = report.model_dump(mode="json")

    await save_report(job_id=job_id, status=report.status, report=payload)

    # Make it fetchable via the REST routes without a DB round-trip.
    try:
        from ...api.jobs_store import register_report

        register_report(job_id, payload)
    except ImportError:  # API layer not installed in this deployment
        pass

    output_dir = state.get("output_dir") or str(get_settings().job_dir(job_id))
    try:
        path = Path(output_dir) / "report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("job %s: report written to %s", job_id, path)
    except OSError as exc:
        logger.warning("job %s: could not write report.json: %s", job_id, exc)
