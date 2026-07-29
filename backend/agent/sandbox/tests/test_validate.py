"""Tests for the Pandera + statistical validation node."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.agent.nodes.validate import (
    check_null_rates,
    check_row_count,
    check_zero_variance,
    validate_node,
)

def _write(tmp_path: Path, df: pd.DataFrame) -> str:
    path = tmp_path / "cleaned.parquet"
    df.to_parquet(path, index=False)
    return str(path)


def _state(path: str, **overrides):
    state = {
        "job_id": "job1",
        "cleaned_path": path,
        "retry_count": 0,
        "rows_before": 100,
        "min_rows": 50,
        "max_null_rate": 0.05,
    }
    state.update(overrides)
    return state


def _clean_df(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(seed=42)
    return pd.DataFrame(
        {
            "id": np.arange(n, dtype="int64"),
            "score": rng.normal(50, 10, n).astype("float64"),
            "group": [f"g{i % 4}" for i in range(n)],
        }
    )


# --------------------------------------------------------------------------- #
# Node-level
# --------------------------------------------------------------------------- #


async def test_valid_dataframe_passes(tmp_path):
    path = _write(tmp_path, _clean_df())
    schema = {
        "id": {"dtype": "int64", "nullable": False},
        "score": {"dtype": "float64", "nullable": False},
        "group": {"dtype": "str", "nullable": False},
    }

    result = await validate_node(_state(path, expected_schema=schema))

    assert result["validation_passed"] is True
    assert result["validation_errors"] == []
    assert result["validation_report"]["rows_after"] == 100
    assert result["retry_count"] == 0  # unchanged on success


async def test_null_rate_above_threshold_fails(tmp_path):
    df = _clean_df()
    df.loc[:29, "score"] = np.nan  # 30% nulls against a 5% threshold

    result = await validate_node(_state(_write(tmp_path, df)))

    assert result["validation_passed"] is False
    assert any("null rate" in e for e in result["validation_errors"])
    assert any("score" in e for e in result["validation_errors"])
    assert result["retry_count"] == 1  # failure increments the retry budget


async def test_row_loss_too_high_fails(tmp_path):
    df = _clean_df(60)  # 40% of the original 100 rows removed; min_rows is 50

    result = await validate_node(_state(_write(tmp_path, df), min_rows=80))

    assert result["validation_passed"] is False
    assert any("below the minimum" in e for e in result["validation_errors"])


async def test_zero_variance_column_fails(tmp_path):
    df = _clean_df()
    df["group"] = "constant"

    result = await validate_node(_state(_write(tmp_path, df)))

    assert result["validation_passed"] is False
    assert any("zero variance" in e for e in result["validation_errors"])
    assert "group" in result["validation_report"]["zero_variance_columns"]


async def test_schema_dtype_mismatch_fails(tmp_path):
    df = _clean_df()
    df["id"] = df["id"].astype(str)
    schema = {"id": {"dtype": "int64", "nullable": False}}

    # Values are digit strings, so coercion succeeds — force a real mismatch.
    df.loc[0, "id"] = "not-a-number"
    result = await validate_node(_state(_write(tmp_path, df), expected_schema=schema))

    assert result["validation_passed"] is False
    assert result["validation_errors"]


async def test_empty_dataframe_fails(tmp_path):
    df = _clean_df().iloc[0:0]

    result = await validate_node(_state(_write(tmp_path, df)))

    assert result["validation_passed"] is False
    assert any("empty" in e for e in result["validation_errors"])


async def test_missing_cleaned_path_fails_cleanly(tmp_path):
    result = await validate_node(_state(""))

    assert result["validation_passed"] is False
    assert any("No cleaned_path" in e for e in result["validation_errors"])


async def test_unreadable_parquet_fails_cleanly(tmp_path):
    bogus = tmp_path / "cleaned.parquet"
    bogus.write_text("this is not parquet", encoding="utf-8")

    result = await validate_node(_state(str(bogus)))

    assert result["validation_passed"] is False
    assert any("Could not read" in e for e in result["validation_errors"])


async def test_errors_are_deduplicated(tmp_path):
    df = _clean_df()
    df["score"] = np.nan  # trips null-rate; zero-variance skips all-null columns

    result = await validate_node(_state(_write(tmp_path, df)))

    errors = result["validation_errors"]
    assert len(errors) == len(set(errors))


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #


def test_check_null_rates_reports_per_column_rates():
    df = pd.DataFrame({"a": [1, None, 3, 4], "b": [1, 2, 3, 4]})
    errors, rates = check_null_rates(df, max_null_rate=0.05)

    assert rates["a"] == 0.25
    assert rates["b"] == 0.0
    assert len(errors) == 1 and "'a'" in errors[0]


def test_check_null_rates_at_threshold_passes():
    df = pd.DataFrame({"a": [1, 2, 3, 4, None] * 4})  # exactly 20%
    errors, _ = check_null_rates(df, max_null_rate=0.20)
    assert errors == []


def test_check_row_count():
    assert check_row_count(rows_after=49, min_rows=50)
    assert check_row_count(rows_after=50, min_rows=50) == []


def test_check_zero_variance_ignores_all_null_columns():
    """An all-null column is the null-rate check's finding, not this one's."""
    df = pd.DataFrame({"a": [None, None, None], "b": [1, 1, 1], "c": [1, 2, 3]})
    errors, offenders = check_zero_variance(df)

    assert offenders == ["b"]
    assert len(errors) == 1


def test_check_zero_variance_skips_single_row_frames():
    """One row is trivially constant — not a defect."""
    errors, offenders = check_zero_variance(pd.DataFrame({"a": [1]}))
    assert errors == [] and offenders == []
