"""LangGraph node: turn the planner's ``CleaningPlan`` into a cleaned parquet file.

This node is the only place in the system that runs model-influenced code, so
it is deliberately paranoid: generate → statically verify → run isolated →
verify the artefact → record everything.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from ..config import get_settings
from ..db import log_cost, log_execution
from ..sandbox.codegen import check_code_safety, generate_code
from ..sandbox.exceptions import CodegenError, SafetyViolationError
from ..sandbox.executor import run_sandboxed
from ..sandbox.schemas import CleaningPlan, ExecutionResult, SandboxConfig
from ..state import AgentState

logger = logging.getLogger(__name__)



async def execute_node(state: AgentState) -> AgentState:
    """Generate, safety-check and sandbox-execute the current cleaning plan."""
    settings = get_settings()
    job_id = str(state.get("job_id") or "unknown")
    attempt = int(state.get("retry_count", 0))
    input_path = state.get("input_path")
    plan = state.get("plan")

    output_path = str(settings.cleaned_path(job_id))
    started_at = datetime.now(timezone.utc)

    # Clear any error from the previous attempt so stale routing can't occur.
    state["execution_error"] = None
    state["execution_error_type"] = None

    # --- preconditions ----------------------------------------------------- #
    if not isinstance(plan, CleaningPlan):
        return await _fail_codegen(
            state, job_id, attempt, "",
            "no CleaningPlan present in state — planner node did not run",
            started_at,
        )
    if not input_path:
        return await _fail_codegen(
            state, job_id, attempt, "",
            "no input_path present in state", started_at,
        )

    # --- 1. code generation ------------------------------------------------ #
    try:
        code = generate_code(plan, str(input_path), output_path, job_id=job_id)
    except SafetyViolationError as exc:
        logger.error("job %s: codegen produced unsafe code: %s", job_id, exc)
        return await _fail_safety(state, job_id, attempt, "", str(exc), started_at)
    except CodegenError as exc:
        logger.warning("job %s: plan could not be compiled: %s", job_id, exc)
        return await _fail_codegen(state, job_id, attempt, "", str(exc), started_at)

    state["generated_code"] = code

    # --- 2. independent safety re-check ------------------------------------ #
    # generate_code() already ran this, but the node re-runs it as a standalone
    # gate: it is the check that decides routing, and it must not depend on the
    # generator having been the thing that produced `code`.
    try:
        check_code_safety(code)
    except CodegenError as exc:
        return await _fail_safety(state, job_id, attempt, code, str(exc), started_at)

    # --- 3. sandboxed execution -------------------------------------------- #
    config = SandboxConfig(
        timeout_seconds=settings.sandbox_timeout_seconds,
        max_memory_mb=settings.sandbox_max_memory_mb,
        max_output_size_bytes=settings.sandbox_max_output_bytes,
    )
    result = await run_sandboxed(
        code=code,
        input_path=str(input_path),
        output_path=output_path,
        job_id=job_id,
        config=config,
    )

    # --- 4. persistence ----------------------------------------------------- #
    await log_execution(
        job_id=job_id,
        generated_code=result.generated_code,
        success=result.success,
        error=result.error,
        error_type=result.error_type,
        duration_seconds=result.duration_seconds,
        peak_memory_mb=result.peak_memory_mb,
        executed_at=result.executed_at,
        attempt=attempt,
        rows_before=result.rows_before,
        rows_after=result.rows_after,
        columns_modified=result.columns_modified,
        stdout=result.stdout,
        stderr=result.stderr,
    )
    await _log_planner_cost(state, job_id)

    # --- 5. state transition ------------------------------------------------ #
    state["execution_result"] = result
    if result.success:
        state["cleaned_path"] = output_path
        state["rows_before"] = result.rows_before or int(state.get("rows_before", 0))
        # min_rows defaults to "we must not lose more than half the rows".
        if "min_rows" not in state and result.rows_before:
            state["min_rows"] = int(
                result.rows_before * settings.default_min_row_ratio
            )
        logger.info(
            "job %s: cleaned %d → %d rows in %.2fs",
            job_id, result.rows_before, result.rows_after, result.duration_seconds,
        )
    else:
        state["execution_error"] = result.error
        state["execution_error_type"] = result.error_type
        state["retry_count"] = attempt + 1
        logger.warning(
            "job %s: execution failed (%s) — retry_count now %d",
            job_id, result.error_type, state["retry_count"],
        )

    return state


# --------------------------------------------------------------------------- #
# Failure paths
# --------------------------------------------------------------------------- #


async def _finalise_failure(
    state: AgentState,
    job_id: str,
    attempt: int,
    code: str,
    error: str,
    error_type: str,
    started_at: datetime,
    *,
    increment_retry: bool,
) -> AgentState:
    result = ExecutionResult(
        success=False,
        error=error,
        error_type=error_type,
        generated_code=code,
        job_id=job_id,
        executed_at=started_at,
    )
    await log_execution(
        job_id=job_id,
        generated_code=code,
        success=False,
        error=error,
        error_type=error_type,
        duration_seconds=0.0,
        peak_memory_mb=0.0,
        executed_at=started_at,
        attempt=attempt,
    )
    await _log_planner_cost(state, job_id)

    state["execution_result"] = result
    state["execution_error"] = error
    state["execution_error_type"] = error_type
    if increment_retry:
        state["retry_count"] = attempt + 1
    return state


async def _fail_codegen(
    state: AgentState, job_id: str, attempt: int, code: str,
    error: str, started_at: datetime,
) -> AgentState:
    """A plan that could not be compiled — retryable, the planner can fix it."""
    return await _finalise_failure(
        state, job_id, attempt, code, error, "codegen", started_at,
        increment_retry=True,
    )


async def _fail_safety(
    state: AgentState, job_id: str, attempt: int, code: str,
    error: str, started_at: datetime,
) -> AgentState:
    """A static safety violation — never retried, routed straight to escalation."""
    state["escalation_reason"] = f"codegen safety violation: {error}"
    result_state = await _finalise_failure(
        state, job_id, attempt, code, error, "codegen", started_at,
        increment_retry=False,
    )
    # Distinct sentinel the router keys on. Set last so nothing overwrites it.
    result_state["execution_error"] = "codegen_safety_violation"
    result_state["execution_error_type"] = "codegen_safety_violation"
    return result_state


async def _log_planner_cost(state: AgentState, job_id: str) -> None:
    """Persist any cost records the planner produced but hasn't flushed to Postgres.

    The planner owns cost *accounting* (it appends to ``state["cost_records"]``
    the moment the tokens are spent); this only mirrors those records into the
    database. Each record is marked ``persisted`` after writing so a retry
    doesn't insert it twice.
    """
    for record in state.get("cost_records") or []:
        if record.get("persisted"):
            continue
        await log_cost(
            job_id=job_id,
            step=record.get("node", "planner"),
            tokens_in=record.get("input_tokens", 0),
            tokens_out=record.get("output_tokens", 0),
            cost_usd=record.get("estimated_usd", 0.0),
            model=record.get("model"),
        )
        record["persisted"] = True
