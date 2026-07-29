"""Pydantic models for the sandbox subsystem.

These are the contract between the LLM planner, the code generator, the
subprocess executor and the LangGraph nodes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

CleaningAction = Literal[
    "impute", "drop", "cast", "encode", "clip", "rename", "dedup"
]

#: Imputation methods understood by the code generator.
IMPUTE_METHODS = {"mean", "median", "mode", "ffill", "bfill", "constant"}
#: Drop methods understood by the code generator.
DROP_METHODS = {"rows", "column", "dropna", "drop_column"}
#: Encoding methods understood by the code generator.
ENCODE_METHODS = {"auto", "label", "onehot", "one_hot"}


class CleaningStep(BaseModel):
    """A single, atomic cleaning operation proposed by the planner."""

    action: CleaningAction
    column: str
    method: str  # e.g. "median", "mode", "ffill", "zscore"
    value: Optional[str] = None  # for cast: target dtype; for clip: "lower,upper"
    rationale: str
    priority: int

    @field_validator("column")
    @classmethod
    def _column_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("column must be a non-empty string")
        return v

    @field_validator("method")
    @classmethod
    def _method_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("method must be a non-empty string")
        return v


class CleaningPlan(BaseModel):
    """An ordered set of cleaning steps plus the planner's self-assessment."""

    steps: list[CleaningStep]
    estimated_quality_gain: float = 0.0
    warnings: list[str] = Field(default_factory=list)

    def ordered_steps(self) -> list[CleaningStep]:
        """Steps sorted by ``priority`` ascending, stable within equal priority."""
        return sorted(self.steps, key=lambda s: s.priority)


class SandboxConfig(BaseModel):
    """Hard resource limits applied to every sandboxed run."""

    timeout_seconds: int = 120
    max_memory_mb: int = 512
    max_output_size_bytes: int = 10_485_760  # 10 MB


ErrorType = Literal["timeout", "memory", "runtime", "codegen"]


class ExecutionResult(BaseModel):
    """Structured outcome of one sandboxed execution, success or failure."""

    success: bool
    output_path: Optional[str] = None
    rows_before: int = 0
    rows_after: int = 0
    columns_modified: list[str] = Field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    error_type: Optional[str] = None  # "timeout" | "memory" | "runtime" | "codegen"
    duration_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    generated_code: str = ""  # always store what was run, even on failure
    job_id: str = ""
    executed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
