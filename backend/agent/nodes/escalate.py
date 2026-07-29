"""LangGraph node: terminal failure path — hand the job to a human.

Reached on a safety violation (never retried) or once the retry budget is
exhausted. Its job is to produce a report a human can act on without replaying
the run: what was attempted, what failed, and the exact code that failed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from ..config import get_settings
from ..db import log_validation
from ..state import AgentState

logger = logging.getLogger(__name__)

#: How the router got here → what a human should look at first.
_REMEDIATION: dict[str, str] = {
    "codegen_safety_violation": (
        "The generated code failed static safety analysis. This is never retried. "
        "Review `generated_code` and the planner prompt for injection before rerunning."
    ),
    "codegen": (
        "The plan could not be compiled into Pandas code — an unsupported action, "
        "method, or dtype. Review the plan against the codegen allowlists."
    ),
    "timeout": (
        "Execution exceeded the wall-clock budget on every attempt. Raise "
        "EDA_SANDBOX_TIMEOUT, shrink the input, or simplify the plan."
    ),
    "memory": (
        "Execution exceeded the memory budget on every attempt. Raise "
        "EDA_SANDBOX_MEMORY_MB or reduce the plan's memory footprint "
        "(one-hot encoding on a high-cardinality column is the usual cause)."
    ),
    "runtime": (
        "The generated code raised on every attempt. See `stderr` for the traceback."
    ),
    "validation": (
        "The cleaned output failed validation on every attempt. See "
        "`validation_errors` — the thresholds may be stricter than the data allows."
    ),
}


async def escalate_node(state: AgentState) -> AgentState:
    """Mark the job as escalated and build a human-readable failure report."""
    settings = get_settings()
    job_id = str(state.get("job_id") or "unknown")
    result = state.get("execution_result")

    error_type = state.get("execution_error_type")
    validation_errors = list(state.get("validation_errors") or [])
    reason_key = error_type or ("validation" if validation_errors else "runtime")

    reason = state.get("escalation_reason") or _describe(state, reason_key)

    report: dict[str, Any] = {
        "job_id": job_id,
        "status": "escalated",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "remediation": _REMEDIATION.get(reason_key, _REMEDIATION["runtime"]),
        "attempts": int(state.get("retry_count", 0)),
        "max_retries": settings.max_retries,
        "input_path": state.get("input_path"),
        "execution_error": state.get("execution_error"),
        # Fall back to the routing key so a validation-only failure reports
        # "validation" rather than a bare None.
        "execution_error_type": error_type or reason_key,
        "validation_errors": validation_errors,
        "cost_usd": round(float(state.get("cost_usd", 0.0) or 0.0), 6),
        "plan_history": list(state.get("plan_history") or []),
        "generated_code": getattr(result, "generated_code", "")
        or state.get("generated_code", ""),
        "stderr": getattr(result, "stderr", ""),
    }

    state["escalated"] = True
    state["escalation_reason"] = reason
    state["report"] = report
    state["validation_passed"] = False

    logger.error(
        "job %s ESCALATED after %d attempt(s): %s",
        job_id, report["attempts"], reason,
    )

    await log_validation(
        job_id=job_id,
        validation_passed=False,
        errors=validation_errors or [reason],
        report=report,
        attempt=report["attempts"],
    )
    return state


def _describe(state: AgentState, reason_key: str) -> str:
    if reason_key == "validation":
        errors = state.get("validation_errors") or []
        return f"validation failed after all retries: {'; '.join(errors[:3])}"
    error = state.get("execution_error") or "unknown failure"
    return f"execution failed after all retries ({reason_key}): {error}"
