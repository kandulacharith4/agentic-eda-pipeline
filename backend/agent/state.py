"""The LangGraph shared state passed between every node."""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from .config import get_settings
from .sandbox.schemas import CleaningPlan, ExecutionResult


class ColumnSpec(TypedDict, total=False):
    """One entry of ``expected_schema``."""

    dtype: str
    nullable: bool


class AgentState(TypedDict, total=False):
    """State threaded through profile → planner → execute → validate → report.

    ``total=False`` because nodes populate their own slices incrementally; every
    reader must use ``state.get(...)`` with a default.
    """

    # --- identity / inputs ------------------------------------------------- #
    job_id: str
    input_path: str
    dataset_name: str

    # --- profile node ------------------------------------------------------ #
    profile: dict[str, Any]
    rows_before: int
    expected_schema: dict[str, ColumnSpec]
    profile_sample_rows: int

    # --- planner node ------------------------------------------------------ #
    plan: CleaningPlan
    plan_history: list[CleaningPlan]
    #: One entry per LLM call: node, attempt, tokens, model, estimated_usd.
    cost_records: list[dict[str, Any]]
    cost_usd: float

    # --- execute node ------------------------------------------------------ #
    generated_code: str
    cleaned_path: str
    execution_result: ExecutionResult
    execution_error: Optional[str]
    execution_error_type: Optional[str]

    # --- validate node ----------------------------------------------------- #
    validation_passed: bool
    validation_errors: list[str]
    validation_report: dict[str, Any]
    max_null_rate: float
    min_rows: int

    # --- report node ------------------------------------------------------- #
    report: Any  # EDAReport on success, dict on escalation
    output_dir: str

    # --- control flow ------------------------------------------------------ #
    retry_count: int
    escalated: bool
    escalation_reason: Optional[str]
    current_node: str
    status: str  # "running" | "completed" | "completed_with_warnings" | "escalated"
    messages: list[dict[str, Any]]


def new_state(job_id: str, input_path: str, **overrides: Any) -> AgentState:
    """Construct a fresh state with sane defaults for every control-flow field."""
    state: AgentState = {
        "job_id": job_id,
        "input_path": input_path,
        "retry_count": 0,
        "escalated": False,
        "validation_passed": False,
        "validation_errors": [],
        "plan_history": [],
        "messages": [],
        "cost_records": [],
        "cost_usd": 0.0,
        "current_node": "",
        "status": "running",
        "execution_error": None,
        "execution_error_type": None,
    }
    state.setdefault(
        "output_dir", str(get_settings().job_dir(job_id))
    )
    state.update(overrides)  # type: ignore[typeddict-item]
    return state
