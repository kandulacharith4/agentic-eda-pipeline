"""LangGraph node: verify the cleaned DataFrame before it is reported as done.

Two independent layers:

1. **Schema validation** with Pandera, built dynamically from
   ``state["expected_schema"]``.
2. **Statistical checks** with plain Pandas — null rate, row loss and zero
   variance. These catch the failure mode Pandera cannot: code that "succeeds"
   by destroying the data (dropping every row, constant-filling a column).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..config import get_settings
from ..db import log_validation
from ..state import AgentState

logger = logging.getLogger(__name__)

try:  # pragma: no cover - import-time branch
    import pandera.pandas as pa
    from pandera.errors import SchemaError, SchemaErrors

    PANDERA_AVAILABLE = True
except Exception:  # pragma: no cover - older pandera or not installed
    try:
        import pandera as pa  # type: ignore[no-redef]
        from pandera.errors import SchemaError, SchemaErrors  # type: ignore

        PANDERA_AVAILABLE = True
    except Exception as _exc:
        pa = None  # type: ignore[assignment]
        SchemaError = SchemaErrors = Exception  # type: ignore[misc,assignment]
        PANDERA_AVAILABLE = False
        logger.warning("pandera unavailable (%s); schema validation skipped", _exc)


#: Maps the loose dtype names a planner/profiler emits onto pandas dtypes.
_DTYPE_ALIASES: dict[str, str] = {
    "int": "int64", "integer": "int64", "int64": "int64", "int32": "int32",
    "float": "float64", "double": "float64", "float64": "float64", "float32": "float32",
    "str": "object", "string": "object", "text": "object", "object": "object",
    "bool": "bool", "boolean": "bool",
    "datetime": "datetime64[ns]", "date": "datetime64[ns]",
    "datetime64[ns]": "datetime64[ns]",
    "category": "category",
}


def build_schema(expected_schema: dict[str, Any]):
    """Build a ``pandera.DataFrameSchema`` from a column → spec mapping.

    Each spec may be a plain dtype string (``"int64"``) or a dict with
    ``dtype`` and ``nullable`` keys. Unknown columns in the DataFrame are
    tolerated (``strict=False``) — cleaning legitimately adds one-hot columns.
    """
    if not PANDERA_AVAILABLE:
        raise RuntimeError("pandera is not installed")

    columns: dict[str, Any] = {}
    for name, spec in (expected_schema or {}).items():
        if isinstance(spec, str):
            dtype_raw, nullable, required = spec, True, True
        else:
            dtype_raw = str(spec.get("dtype", "object"))
            nullable = bool(spec.get("nullable", True))
            required = bool(spec.get("required", True))
        dtype = _DTYPE_ALIASES.get(dtype_raw.lower(), dtype_raw)
        columns[name] = pa.Column(
            dtype, nullable=nullable, required=required, coerce=True
        )
    return pa.DataFrameSchema(columns, strict=False, coerce=True)


# --------------------------------------------------------------------------- #
# Statistical checks
# --------------------------------------------------------------------------- #


def check_null_rates(df: pd.DataFrame, max_null_rate: float) -> tuple[list[str], dict[str, float]]:
    """Flag any column whose null fraction exceeds ``max_null_rate``."""
    errors: list[str] = []
    rates: dict[str, float] = {}
    if len(df) == 0:
        return errors, rates
    for column in df.columns:
        rate = float(df[column].isna().mean())
        rates[str(column)] = round(rate, 6)
        if rate > max_null_rate:
            errors.append(
                f"Column '{column}' has a null rate of {rate:.2%}, "
                f"above the maximum of {max_null_rate:.2%}"
            )
    return errors, rates


def check_row_count(rows_after: int, min_rows: int) -> list[str]:
    """Flag excessive row loss."""
    if rows_after < min_rows:
        return [
            f"Row count {rows_after} is below the minimum of {min_rows} — "
            f"cleaning removed too much data"
        ]
    return []


def check_zero_variance(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Flag columns that collapsed to a single value.

    An all-null column is reported by the null-rate check instead, so it is
    skipped here to avoid a duplicate error for the same defect.
    """
    errors: list[str] = []
    offenders: list[str] = []
    if len(df) < 2:
        return errors, offenders
    for column in df.columns:
        series = df[column].dropna()
        if series.empty:
            continue
        try:
            distinct = int(series.nunique(dropna=True))
        except TypeError:
            # Unhashable values (lists, dicts) — treat as varying.
            continue
        if distinct <= 1:
            offenders.append(str(column))
            errors.append(
                f"Column '{column}' has zero variance — every non-null row "
                f"holds the same value ({series.iloc[0]!r})"
            )
    return errors, offenders


# --------------------------------------------------------------------------- #
# Node
# --------------------------------------------------------------------------- #


async def validate_node(state: AgentState) -> AgentState:
    """Validate the cleaned parquet file; set ``validation_passed``/``_errors``."""
    settings = get_settings()
    job_id = str(state.get("job_id") or "unknown")
    attempt = int(state.get("retry_count", 0))
    cleaned_path = state.get("cleaned_path")

    errors: list[str] = []
    report: dict[str, Any] = {
        "job_id": job_id,
        "attempt": attempt,
        "cleaned_path": cleaned_path,
        "validated_at": datetime.now(timezone.utc).isoformat(),
    }

    # --- load -------------------------------------------------------------- #
    if not cleaned_path:
        return await _finish(
            state, job_id, attempt,
            ["No cleaned_path in state — execute node did not produce output"],
            report,
        )
    try:
        df = pd.read_parquet(cleaned_path)
    except Exception as exc:
        return await _finish(
            state, job_id, attempt,
            [f"Could not read cleaned parquet at {cleaned_path}: {exc}"],
            report,
        )

    rows_after = int(len(df))
    report["rows_after"] = rows_after
    report["columns"] = [str(c) for c in df.columns]
    report["dtypes"] = {str(c): str(t) for c, t in df.dtypes.items()}

    if rows_after == 0:
        errors.append("Cleaned DataFrame is empty — every row was removed")

    # --- 1. Pandera schema validation -------------------------------------- #
    expected_schema = state.get("expected_schema") or {}
    if expected_schema and PANDERA_AVAILABLE:
        try:
            schema = build_schema(expected_schema)
            schema.validate(df, lazy=True)
            report["schema_validation"] = "passed"
        except SchemaErrors as exc:
            failures = _describe_schema_errors(exc)
            errors.extend(failures)
            report["schema_validation"] = failures
        except SchemaError as exc:
            message = f"Schema validation failed: {exc}"
            errors.append(message)
            report["schema_validation"] = [message]
        except Exception as exc:
            message = f"Could not build/apply expected schema: {exc}"
            errors.append(message)
            report["schema_validation"] = [message]
    elif expected_schema:
        report["schema_validation"] = "skipped (pandera not installed)"
    else:
        report["schema_validation"] = "skipped (no expected_schema in state)"

    # --- 2. null rate ------------------------------------------------------- #
    max_null_rate = float(
        state.get("max_null_rate", settings.default_max_null_rate)
    )
    null_errors, null_rates = check_null_rates(df, max_null_rate)
    errors.extend(null_errors)
    report["max_null_rate"] = max_null_rate
    report["null_rates"] = null_rates

    # --- 3. row count ------------------------------------------------------- #
    rows_before = int(state.get("rows_before", 0) or 0)
    min_rows = state.get("min_rows")
    if min_rows is None:
        min_rows = int(rows_before * settings.default_min_row_ratio)
    min_rows = int(min_rows)
    errors.extend(check_row_count(rows_after, min_rows))
    report["rows_before"] = rows_before
    report["min_rows"] = min_rows

    # --- 4. zero variance --------------------------------------------------- #
    variance_errors, offenders = check_zero_variance(df)
    errors.extend(variance_errors)
    report["zero_variance_columns"] = offenders

    return await _finish(state, job_id, attempt, errors, report)


def _describe_schema_errors(exc: Any) -> list[str]:
    """Turn a Pandera ``SchemaErrors`` into human-readable strings."""
    messages: list[str] = []
    failure_cases = getattr(exc, "failure_cases", None)
    if isinstance(failure_cases, pd.DataFrame) and not failure_cases.empty:
        columns = failure_cases.columns
        for _, row in failure_cases.head(50).iterrows():
            column = row.get("column") if "column" in columns else None
            check = row.get("check") if "check" in columns else "schema check"
            case = row.get("failure_case") if "failure_case" in columns else None
            # Schema-level checks (e.g. a missing required column) carry no
            # `column`; there the failing value *is* the column name, so
            # reporting "column 'None'" would bury the actual subject.
            subject = column if column is not None and pd.notna(column) else case
            detail = f" (failing value: {case!r})" if column is not None else ""
            messages.append(
                f"Schema check failed on column '{subject}': {check}{detail}"
            )
    if not messages:
        messages.append(f"Schema validation failed: {exc}")
    return messages


async def _finish(
    state: AgentState,
    job_id: str,
    attempt: int,
    errors: list[str],
    report: dict[str, Any],
) -> AgentState:
    """Apply the verdict to state and persist the full report."""
    passed = not errors
    # Deduplicate while preserving order — the same defect can trip two checks.
    deduped = list(dict.fromkeys(errors))

    report["validation_passed"] = passed
    report["errors"] = deduped

    state["validation_passed"] = passed
    state["validation_errors"] = deduped
    state["validation_report"] = report

    if not passed:
        state["retry_count"] = attempt + 1
        logger.warning(
            "job %s: validation failed with %d error(s): %s",
            job_id, len(deduped), deduped[:3],
        )
    else:
        logger.info("job %s: validation passed", job_id)

    await log_validation(
        job_id=job_id,
        validation_passed=passed,
        errors=deduped,
        report=report,
        attempt=attempt,
    )
    return state
