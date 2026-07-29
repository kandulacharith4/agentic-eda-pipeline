"""LangGraph node: profile the raw dataset before any planning happens.

The profile is the planner's only view of the data — the raw DataFrame is never
sent to the model. Keep it compact (it goes into the prompt) but complete
enough to justify every cleaning decision.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..config import get_settings
from ..state import AgentState

logger = logging.getLogger(__name__)

#: Cardinality at or below which a column's distinct values are listed verbatim.
_SAMPLE_CARDINALITY = 10


def load_dataframe(path: str) -> pd.DataFrame:
    """Load a ``.csv`` or ``.parquet`` file into a DataFrame in full."""
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError(f"unsupported input format: {suffix}")


def load_for_profile(
    path: str, sample_rows: Optional[int] = None
) -> tuple[pd.DataFrame, int, bool]:
    """Load data for *profiling*, sampling if the file is larger than the budget.

    Returns ``(frame, total_row_count, was_sampled)``. The row count is always
    exact — only the statistics are estimated.

    Profiling is the one stage that must scale sublinearly: the cleaning plan
    depends on distributions and null rates, and those converge long before you
    have read a billion rows. Execution still runs over the complete dataset, so
    nothing is silently cleaned on a subset.
    """
    suffix = Path(path).suffix.lower()

    if sample_rows is None or sample_rows <= 0:
        frame = load_dataframe(path)
        return frame, len(frame), False

    if suffix == ".parquet":
        return _sample_parquet(path, sample_rows)
    if suffix in {".csv", ".txt"}:
        return _sample_csv(path, sample_rows)
    raise ValueError(f"unsupported input format: {suffix}")


def _reservoir(chunks: list[pd.DataFrame], kept: int, sample_rows: int) -> int:
    """Halve the retained sample in place once it outgrows twice the budget.

    Keeps peak memory bounded at ~2x ``sample_rows`` regardless of file size,
    while preserving even coverage across everything read so far.
    """
    for i, frame in enumerate(chunks):
        chunks[i] = frame.iloc[::2]
    return sum(len(f) for f in chunks)


def _stream_sample(
    batches: Any, sample_rows: int, total_hint: Optional[int] = None
) -> tuple[pd.DataFrame, int, bool]:
    """Consume an iterator of DataFrames, retaining a bounded even sample."""
    chunks: list[pd.DataFrame] = []
    kept = 0
    total = 0
    stride = 1  # rows are kept every `stride` positions within each chunk

    for chunk in batches:
        total += len(chunk)
        piece = chunk.iloc[::stride] if stride > 1 else chunk
        chunks.append(piece)
        kept += len(piece)

        # Bound memory: once we hold twice the budget, thin what we have and
        # sample the remaining chunks half as densely.
        if kept > sample_rows * 2:
            kept = _reservoir(chunks, kept, sample_rows)
            stride *= 2

    if not chunks:
        return pd.DataFrame(), int(total_hint or 0), False

    frame = pd.concat(chunks, ignore_index=True)
    total = int(total_hint if total_hint is not None else total)

    if len(frame) <= sample_rows and stride == 1:
        return frame, total, total > len(frame)

    step = max(len(frame) // sample_rows, 1)
    return frame.iloc[::step].head(sample_rows), total, True


def _sample_parquet(path: str, sample_rows: int) -> tuple[pd.DataFrame, int, bool]:
    """Sample a parquet file, taking its row count from metadata (no full scan)."""
    try:
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(path)
        total = parquet_file.metadata.num_rows
    except Exception as exc:  # pyarrow missing or unreadable footer
        logger.warning("could not read parquet metadata (%s); loading in full", exc)
        frame = pd.read_parquet(path)
        return frame, len(frame), False

    if total <= sample_rows:
        frame = pd.read_parquet(path)
        return frame, len(frame), False

    # Stream row groups so a file larger than RAM never lands in memory at once.
    batches = (
        batch.to_pandas()
        for batch in parquet_file.iter_batches(batch_size=max(sample_rows, 50_000))
    )
    return _stream_sample(batches, sample_rows, total_hint=total)


def _sample_csv(path: str, sample_rows: int) -> tuple[pd.DataFrame, int, bool]:
    """Stream a CSV in chunks, retaining a bounded, evenly-spread sample.

    Peak memory stays near the sample budget rather than the file size, which is
    what makes a multi-GB CSV profileable on a laptop. The row count returned is
    exact because every chunk is counted even though most rows are discarded.
    """
    chunk_size = max(min(sample_rows, 200_000), 50_000)
    return _stream_sample(pd.read_csv(path, chunksize=chunk_size), sample_rows)


def profile_column(series: pd.Series) -> dict[str, Any]:
    """Build the per-column statistics the planner reasons over."""
    total = len(series)
    null_count = int(series.isna().sum())
    stats: dict[str, Any] = {
        "dtype": str(series.dtype),
        "null_count": null_count,
        "null_rate": round(null_count / total, 6) if total else 0.0,
        "distinct_count": _safe_nunique(series),
    }

    non_null = series.dropna()
    stats["is_numeric"] = bool(pd.api.types.is_numeric_dtype(series))

    if stats["is_numeric"] and not non_null.empty:
        described = non_null.astype("float64")
        skew = _finite(described.skew()) if len(described) > 2 else None
        stats.update(
            {
                "min": _finite(described.min()),
                "max": _finite(described.max()),
                "mean": _finite(described.mean()),
                "median": _finite(described.median()),
                "std": _finite(described.std(ddof=0)),
                "p25": _finite(described.quantile(0.25)),
                "p75": _finite(described.quantile(0.75)),
                "skewness": skew,
                "kurtosis": _finite(described.kurtosis())
                if len(described) > 3
                else None,
                # Outlier counts by both rules — the report picks the more
                # conservative one, and clip steps cite the IQR figure.
                "outlier_count": _iqr_outliers(described),
                "outlier_count_zscore": _zscore_outliers(described),
                "bimodality_coefficient": _bimodality(described),
            }
        )
    elif not non_null.empty:
        counts = non_null.astype(str).value_counts()
        total_non_null = int(counts.sum())
        stats["top_values"] = [
            {
                "value": str(value),
                "count": int(count),
                "pct": round(count / total_non_null, 6) if total_non_null else 0.0,
            }
            for value, count in counts.head(5).items()
        ]
        if stats["distinct_count"] is not None and (
            stats["distinct_count"] <= _SAMPLE_CARDINALITY
        ):
            stats["values"] = [str(v) for v in non_null.unique()[:_SAMPLE_CARDINALITY]]
        else:
            stats["sample_values"] = [str(v) for v in non_null.head(5)]

    return stats


def _safe_nunique(series: pd.Series) -> int | None:
    try:
        return int(series.nunique(dropna=True))
    except TypeError:  # unhashable values
        return None


def _finite(value: Any) -> float | None:
    """Convert numpy scalars to JSON-safe floats, mapping NaN/inf to None."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _zscore_outliers(series: pd.Series, threshold: float = 3.0) -> int:
    """Count values more than ``threshold`` standard deviations from the mean."""
    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return 0
    return int((((series - series.mean()) / std).abs() > threshold).sum())


def _bimodality(series: pd.Series) -> float | None:
    """Sarle's bimodality coefficient: (skew^2 + 1) / (kurtosis + 3(n-1)^2/((n-2)(n-3))).

    Values above ~0.555 (the uniform-distribution benchmark) suggest bimodality.
    Undefined for fewer than 4 points.
    """
    n = len(series)
    if n < 4:
        return None
    skew, kurt = series.skew(), series.kurtosis()
    if not (np.isfinite(skew) and np.isfinite(kurt)):
        return None
    correction = 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    denominator = kurt + correction
    if denominator <= 0:
        return None
    return _finite((skew**2 + 1) / denominator)


def _iqr_outliers(series: pd.Series) -> int:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return 0
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def build_profile(
    df: pd.DataFrame,
    total_rows: Optional[int] = None,
    sampled: bool = False,
) -> dict[str, Any]:
    """Profile a DataFrame.

    When ``sampled`` is set, ``df`` is a subset and ``total_rows`` is the true
    size. Rates measured on the sample are extrapolated to the full dataset;
    ``row_count`` stays exact so downstream row-loss checks remain valid.
    """
    scanned = int(len(df))
    row_count = int(total_rows if total_rows is not None else scanned)

    duplicate_rows = int(df.duplicated().sum())
    if sampled and scanned:
        # A duplicate rate measured on a systematic sample is an estimate;
        # scale it so the planner's dedup threshold sees comparable magnitudes.
        duplicate_rows = int(round(duplicate_rows / scanned * row_count))

    profile: dict[str, Any] = {
        "row_count": row_count,
        "column_count": int(len(df.columns)),
        "duplicate_row_count": duplicate_rows,
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 3),
        "columns": {str(c): profile_column(df[c]) for c in df.columns},
    }

    if sampled:
        profile["sampled"] = True
        profile["rows_scanned"] = scanned
        profile["sampling_note"] = (
            f"Statistics estimated from a systematic sample of {scanned:,} of "
            f"{row_count:,} rows. Cleaning is applied to all rows."
        )
        # Counts scale with the sample; rates do not. Scale the counts so a
        # rationale citing "N nulls" refers to the real dataset.
        factor = row_count / scanned if scanned else 1.0
        for stats in profile["columns"].values():
            for key in ("null_count", "outlier_count", "outlier_count_zscore"):
                if stats.get(key) is not None:
                    stats[key] = int(round(stats[key] * factor))

    return profile


def infer_expected_schema(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Derive a starting Pandera schema from the raw dtypes.

    Two deliberate relaxations, because this schema is *inferred* rather than
    declared — it is a dtype hint, not a contract the caller asked for:

    * ``nullable`` — the validate node's null-rate check enforces cleanliness.
      A strict non-null schema would fail before the planner gets a chance to
      impute anything.
    * ``required=False`` — dropping a column (e.g. one that is 100% null) is a
      legitimate cleaning outcome. Requiring every raw column to survive would
      fail validation on a correct plan and burn the whole retry budget.

    A caller who passes an explicit ``expected_schema`` gets it honoured as
    written, including ``required: True``.
    """
    return {
        str(column): {"dtype": str(dtype), "nullable": True, "required": False}
        for column, dtype in df.dtypes.items()
    }


async def profile_node(state: AgentState) -> AgentState:
    """Read the input dataset and attach its profile to the state."""
    job_id = str(state.get("job_id") or "unknown")
    input_path = state.get("input_path")

    if not input_path:
        state["escalated"] = True
        state["escalation_reason"] = "no input_path provided"
        return state

    sample_rows = int(
        state.get("profile_sample_rows", get_settings().profile_sample_rows) or 0
    )

    try:
        df, total_rows, sampled = load_for_profile(str(input_path), sample_rows or None)
    except Exception as exc:
        logger.exception("job %s: could not load input dataset", job_id)
        state["escalated"] = True
        state["escalation_reason"] = f"could not read input dataset: {exc}"
        return state

    profile = build_profile(df, total_rows=total_rows, sampled=sampled)
    if sampled:
        logger.info(
            "job %s: profiled a %d-row sample of %d total rows",
            job_id, len(df), total_rows,
        )
    state["profile"] = profile
    state["rows_before"] = profile["row_count"]
    state.setdefault("expected_schema", infer_expected_schema(df))
    state.setdefault("min_rows", int(profile["row_count"] * 0.5))

    logger.info(
        "job %s: profiled %d rows x %d columns",
        job_id, profile["row_count"], profile["column_count"],
    )
    return state
