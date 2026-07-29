"""LangGraph node: turn a dataset profile into a :class:`CleaningPlan`.

The planner is the only place the model influences what code runs, so its
output is treated as untrusted:

* **Forced tool use** — ``tool_choice`` pins the response to one tool whose
  schema is ``CleaningPlan``'s, so there is no free text to parse.
* **Post-validation** — every returned step is re-checked against the live
  profile and the codegen allowlists. Invented columns and unsupported methods
  are dropped individually rather than failing the whole plan, because one bad
  step out of eight shouldn't burn a retry.
* **Retry awareness** — the prior plan and the exact error that killed it are
  fed back so the model corrects rather than repeats.

Codegen's ``ALLOWED_METHODS`` is imported, never restated: the prompt and the
generator cannot drift.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ..config import (
    ANTHROPIC_MODEL,
    LLM_TIMEOUT_SECONDS,
    build_cost_record,
    get_anthropic_client,
    get_settings,
)
from ..sandbox.codegen import ALLOWED_METHODS
from ..sandbox.schemas import CleaningPlan, CleaningStep
from ..state import AgentState
from ...shared.events import emit_cost_update

logger = logging.getLogger(__name__)

TOOL_NAME = "submit_cleaning_plan"

#: Rate-limit backoff: 3 attempts, 2s base, exponential.
_MAX_RATE_LIMIT_RETRIES = 3
_BACKOFF_BASE_SECONDS = 2

SYSTEM_PROMPT = """\
You are a senior data engineer. Your job is to generate a minimal, safe cleaning plan.

You are given a statistical profile of a tabular dataset. You never see the raw
rows — every decision must be justified by the profile.

Hard constraints — you MUST follow all of these:
1. Only use columns that exist in the profile. Never invent column names.
2. Prefer imputation over dropping rows — only drop if null rate > 80%.
3. Never generate more than 12 steps. Prefer fewer.
4. Each step must have a rationale grounded in the profile statistics.
5. Do not re-clean columns already cleaned in a previous attempt unless the
   validation error specifically names them.
6. Drop any column whose `distinct_count` is 1. A constant column carries no
   information and is rejected by the downstream zero-variance check, so
   leaving it in place will fail validation no matter what else you do.
7. Never choose a step that would make a column constant — an `impute` on a
   column that is almost entirely null will do exactly that; drop it instead.

Available actions and the methods each accepts:
{allowed_methods}

Field notes:
- `priority` is the execution order, ascending, starting at 1.
- `value` is required for: cast (target dtype), rename (new column name),
  clip ("lower,upper" — either side may be blank), impute/constant (fill value).
- For `dedup`, a column of "*" means deduplicate on all columns.
- Rename before any later step that references the new name.

Submit your plan by calling the `{tool_name}` tool. Do not reply with prose.
"""


def _render_allowed_methods() -> str:
    """Render codegen's allowlist into the prompt, sorted for cache stability."""
    return "\n".join(
        f"- {action}: {', '.join(sorted(methods))}"
        for action, methods in sorted(ALLOWED_METHODS.items())
    )


def _format_plan(plan: CleaningPlan) -> str:
    """Render a plan as numbered steps with rationale, for the retry block."""
    if not plan.steps:
        return "(empty plan — no steps were proposed)"
    return "\n".join(
        f"{i}. {s.action} column={s.column!r} method={s.method!r}"
        + (f" value={s.value!r}" if s.value else "")
        + f" — {s.rationale}"
        for i, s in enumerate(plan.ordered_steps(), start=1)
    )


def build_planner_prompt(state: AgentState) -> str:
    """Build the user turn: the profile, plus prior-failure context on a retry.

    Returned as a single string so tests can assert on its content; the system
    prompt is a separate constant passed alongside it.
    """
    settings = get_settings()
    profile = state.get("profile") or {}
    parts = [
        "<dataset_profile>",
        json.dumps(profile, indent=2, default=str),
        "</dataset_profile>",
        "",
        "Quality targets for the cleaned output:",
        f"- Null rate at or below "
        f"{float(state.get('max_null_rate', settings.default_max_null_rate)):.1%} "
        f"in every column",
        f"- At least {int(state.get('min_rows', 0) or 0)} rows retained",
        "- No column may collapse to a single constant value",
    ]

    retry_count = int(state.get("retry_count", 0) or 0)
    if retry_count > 0:
        previous_plan = state.get("plan")
        errors = state.get("validation_errors") or []
        execution_error = state.get("execution_error")

        parts += ["", "<previous_attempt>", f"<attempt_number>{retry_count}</attempt_number>"]
        if previous_plan is not None:
            parts += [
                "<previous_plan>",
                _format_plan(previous_plan),
                "</previous_plan>",
            ]
        parts.append(
            f"<error_type>{state.get('execution_error_type') or 'validation'}</error_type>"
        )
        parts.append("<error>")
        if execution_error:
            parts.append(str(execution_error))
        if errors:
            parts += [f"- {e}" for e in errors]
        if not execution_error and not errors:
            parts.append("(no error detail was captured)")
        parts += [
            "</error>",
            "",
            "Your previous plan failed. Generate a different approach. "
            "Do not repeat the same steps that caused the failure.",
            "</previous_attempt>",
        ]
    else:
        parts += [
            "",
            "Generate the initial cleaning plan for this dataset.",
        ]

    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Response sanitisation
# --------------------------------------------------------------------------- #


def sanitise_plan(plan: CleaningPlan, profile: dict[str, Any]) -> tuple[CleaningPlan, list[str]]:
    """Drop steps the model shouldn't have produced; return the plan + warnings.

    Individual bad steps are removed rather than rejecting the plan wholesale —
    a single hallucinated column shouldn't cost a full retry cycle when the
    other seven steps are sound.
    """
    known_columns = set((profile.get("columns") or {}).keys())
    kept: list[CleaningStep] = []
    warnings: list[str] = []

    for step in plan.ordered_steps():
        # "*" is the documented wildcard for dedup across all columns.
        if step.column != "*" and known_columns and step.column not in known_columns:
            warnings.append(
                f"dropped {step.action} step: column {step.column!r} is not in the dataset"
            )
            continue

        allowed = ALLOWED_METHODS.get(step.action)
        if allowed is None:
            warnings.append(f"dropped step with unsupported action {step.action!r}")
            continue
        if step.method.strip().lower() not in allowed:
            warnings.append(
                f"dropped {step.action} step on {step.column!r}: "
                f"method {step.method!r} is not supported"
            )
            continue

        kept.append(step)

    for warning in warnings:
        logger.warning("planner: %s", warning)

    return (
        CleaningPlan(
            steps=kept,
            estimated_quality_gain=plan.estimated_quality_gain,
            warnings=list(plan.warnings) + warnings,
        ),
        warnings,
    )


def _is_rate_limit(exc: BaseException) -> bool:
    """True for a 429 from the Anthropic SDK (or anything exposing status 429)."""
    return getattr(exc, "status_code", None) == 429


# --------------------------------------------------------------------------- #
# Node
# --------------------------------------------------------------------------- #


async def planner_node(state: AgentState) -> AgentState:
    """Generate the next ``CleaningPlan`` and record its cost."""
    settings = get_settings()
    job_id = str(state.get("job_id") or "unknown")
    attempt = int(state.get("retry_count", 0) or 0)
    model = settings.anthropic_model

    state["current_node"] = "planner"

    if not state.get("profile"):
        state["escalated"] = True
        state["escalation_reason"] = "planner ran before profile_node"
        return state

    client = get_anthropic_client()
    if client is None:
        logger.warning(
            "job %s: no Anthropic client — falling back to the heuristic planner",
            job_id,
        )
        return _apply_plan(state, heuristic_plan(state.get("profile") or {}))

    tools = [
        {
            "name": TOOL_NAME,
            "description": "Submit the cleaning plan for execution",
            "input_schema": CleaningPlan.model_json_schema(),
        }
    ]

    # --- call ------------------------------------------------------------- #
    try:
        response = await asyncio.wait_for(
            _call_with_backoff(
                client=client,
                model=model,
                system=SYSTEM_PROMPT.format(
                    allowed_methods=_render_allowed_methods(), tool_name=TOOL_NAME
                ),
                user_prompt=build_planner_prompt(state),
                tools=tools,
            ),
            timeout=settings.llm_timeout_seconds,
        )
    except (asyncio.TimeoutError, TimeoutError):
        logger.error(
            "job %s: planner exceeded %ss timeout", job_id, settings.llm_timeout_seconds
        )
        state["execution_error"] = "planner_timeout"
        state["execution_error_type"] = "timeout"
        state["retry_count"] = attempt + 1
        return state
    except TypeError as exc:
        # The SDK raises TypeError for unresolvable credentials. Retrying can
        # never fix a configuration problem, so degrade to the offline planner
        # rather than spending the retry budget on a guaranteed failure.
        logger.warning(
            "job %s: Anthropic auth unusable (%s) — using the heuristic planner",
            job_id, exc,
        )
        return _apply_plan(state, heuristic_plan(state.get("profile") or {}))
    except Exception as exc:
        logger.exception("job %s: planner API call failed", job_id)
        state["execution_error"] = f"planner_api_error: {exc}"
        state["execution_error_type"] = "runtime"
        state["retry_count"] = attempt + 1
        return state

    # --- cost (recorded even if parsing fails — the tokens were spent) ----- #
    await _record_cost(state, job_id, attempt, response, model)

    # --- parse ------------------------------------------------------------- #
    tool_input = _extract_tool_input(response)
    if tool_input is None:
        logger.error(
            "job %s: no %s tool_use block in response: %r",
            job_id, TOOL_NAME, getattr(response, "content", None),
        )
        state["execution_error"] = "planner_output_parse_error: no tool_use block"
        state["execution_error_type"] = "codegen"
        state["retry_count"] = attempt + 1
        return state

    try:
        plan = CleaningPlan(**tool_input)
    except (ValidationError, TypeError) as exc:
        logger.error(
            "job %s: could not parse planner output %r: %s", job_id, tool_input, exc
        )
        state["execution_error"] = f"planner_output_parse_error: {exc}"
        state["execution_error_type"] = "codegen"
        state["retry_count"] = attempt + 1
        return state

    plan, _ = sanitise_plan(plan, state.get("profile") or {})
    return _apply_plan(state, plan)


@retry(
    retry=retry_if_exception(_is_rate_limit),
    stop=stop_after_attempt(_MAX_RATE_LIMIT_RETRIES),
    wait=wait_exponential(multiplier=_BACKOFF_BASE_SECONDS, min=_BACKOFF_BASE_SECONDS),
    reraise=True,
)
async def _call_with_backoff(
    client: Any, model: str, system: str, user_prompt: str, tools: list[dict[str, Any]]
):
    """One Messages call, retried with exponential backoff on 429 only.

    Only rate limits are retried — a 400 means the request is malformed and
    replaying it verbatim just burns the timeout budget.
    """
    return await client.messages.create(
        model=model,
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
        tools=tools,
        tool_choice={"type": "tool", "name": TOOL_NAME},
    )


def _extract_tool_input(response: Any) -> Optional[dict[str, Any]]:
    """Pull the forced tool call's input dict out of the response content."""
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) == "tool_use" and (
            getattr(block, "name", None) == TOOL_NAME
        ):
            tool_input = getattr(block, "input", None)
            if isinstance(tool_input, dict):
                return tool_input
    return None


async def _record_cost(
    state: AgentState, job_id: str, attempt: int, response: Any, model: str
) -> None:
    """Append a cost record and emit the running total to the client."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return

    record = build_cost_record("planner", attempt, usage, model)
    records = list(state.get("cost_records") or [])
    records.append(record)
    state["cost_records"] = records
    state["cost_usd"] = round(
        float(state.get("cost_usd", 0.0) or 0.0) + record["estimated_usd"], 6
    )

    logger.info(
        "job %s attempt %s: planner used %d in / %d out tokens ($%.6f)",
        job_id, attempt, record["input_tokens"], record["output_tokens"],
        record["estimated_usd"],
    )
    await emit_cost_update(
        job_id=job_id,
        node="planner",
        cumulative_usd=state["cost_usd"],
        tokens_this_call=record["input_tokens"] + record["output_tokens"],
    )


def _apply_plan(state: AgentState, plan: CleaningPlan) -> AgentState:
    """Commit a plan to state and clear the feedback it was generated against."""
    state["plan"] = plan
    history = list(state.get("plan_history") or [])
    history.append(plan)
    state["plan_history"] = history

    # The next planner call must not re-correct an error this plan already
    # addresses, so the feedback channel is cleared once consumed.
    state["execution_error"] = None
    state["execution_error_type"] = None
    state["validation_errors"] = []

    logger.info(
        "job %s: planned %d step(s), estimated gain %.2f",
        state.get("job_id"), len(plan.steps), plan.estimated_quality_gain,
    )
    return state


# --------------------------------------------------------------------------- #
# Deterministic fallback planner
# --------------------------------------------------------------------------- #


def heuristic_plan(profile: dict[str, Any]) -> CleaningPlan:
    """Build a conservative plan from the profile using fixed rules.

    Used when no Anthropic client is configured. Applies the same policy the
    system prompt describes, so an offline run produces a plan of the same
    shape the model would have returned.
    """
    steps: list[CleaningStep] = []
    warnings: list[str] = []
    priority = 1
    row_count = int(profile.get("row_count", 0) or 0)

    if profile.get("duplicate_row_count", 0):
        steps.append(
            CleaningStep(
                action="dedup", column="*", method="first",
                rationale=(
                    f"{profile['duplicate_row_count']} fully duplicated rows present"
                ),
                priority=priority,
            )
        )
        priority += 1

    for name, stats in (profile.get("columns") or {}).items():
        null_rate = float(stats.get("null_rate", 0.0) or 0.0)
        numeric = bool(stats.get("is_numeric"))
        distinct = stats.get("distinct_count")

        # A constant column carries no information and is rejected outright by
        # the validator's zero-variance check. Without this rule the job can
        # never pass validation, so it retries to exhaustion and escalates.
        if distinct is not None and int(distinct) <= 1 and null_rate < 1.0:
            steps.append(
                CleaningStep(
                    action="drop", column=name, method="column",
                    rationale=(
                        f"column holds a single distinct value across all rows; "
                        f"it carries no information and fails the zero-variance check"
                    ),
                    priority=priority,
                )
            )
            priority += 1
            continue

        # Constraint 2: only drop above an 80% null rate.
        if null_rate > 0.8:
            steps.append(
                CleaningStep(
                    action="drop", column=name, method="column",
                    rationale=f"null rate {null_rate:.1%} exceeds the 80% keep threshold",
                    priority=priority,
                )
            )
            priority += 1
            continue

        if null_rate > 0:
            method, why = (
                ("median", "numeric column; median resists outliers")
                if numeric
                else ("mode", "categorical column; mode preserves the dtype")
            )
            steps.append(
                CleaningStep(
                    action="impute", column=name, method=method,
                    rationale=f"null rate {null_rate:.1%}; {why}",
                    priority=priority,
                )
            )
            priority += 1

        outliers = int(stats.get("outlier_count", 0) or 0)
        if numeric and row_count and outliers / row_count > 0.01:
            steps.append(
                CleaningStep(
                    action="clip", column=name, method="quantile", value="0.01,0.99",
                    rationale=(
                        f"{outliers} values fall outside 1.5*IQR "
                        f"({outliers / row_count:.1%} of rows)"
                    ),
                    priority=priority,
                )
            )
            priority += 1

    # Constraint 3: never more than 12 steps.
    if len(steps) > 12:
        warnings.append(f"truncated heuristic plan from {len(steps)} to 12 steps")
        steps = steps[:12]

    if not steps:
        warnings.append("profile showed no issues meeting the cleaning thresholds")

    columns = profile.get("columns") or {}
    total_null_rate = sum(
        float(s.get("null_rate", 0.0) or 0.0) for s in columns.values()
    )
    gain = min(total_null_rate / max(len(columns), 1), 1.0)

    return CleaningPlan(
        steps=steps, estimated_quality_gain=round(gain, 4), warnings=warnings
    )
