"""The LangGraph state machine wiring the EDA pipeline together.

    profile → planner → execute ─┬─ success ──→ validate ─┬─ passed ──→ report
                        ▲        │                        │
                        │        ├─ safety violation ─────┼──→ escalate
                        └────────┴─ retryable failure ────┘  (retries exhausted)

Routing rules live in :func:`route_after_execute` and
:func:`route_after_validate`, which are plain functions so they can be unit
tested without building the graph.
"""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from .config import MAX_RETRIES, get_settings
from .nodes.escalate import escalate_node
from .nodes.execute import execute_node
from .nodes.planner import planner_node
from .nodes.profile import profile_node
from .nodes.report import report_node
from .nodes.validate import validate_node
from .state import AgentState, new_state

logger = logging.getLogger(__name__)

#: Sentinel the execute node sets when static analysis rejects generated code.
SAFETY_VIOLATION = "codegen_safety_violation"

#: Failure classes worth another planner attempt.
RETRYABLE_ERROR_TYPES = frozenset({"timeout", "runtime", "memory", "codegen"})


# --------------------------------------------------------------------------- #
# Routers
# --------------------------------------------------------------------------- #


def route_after_profile(state: AgentState) -> Literal["planner", "escalate"]:
    """Profiling can fail outright (unreadable input) — there is nothing to plan."""
    return "escalate" if state.get("escalated") else "planner"


def route_after_planner(state: AgentState) -> Literal["execute", "escalate"]:
    return "escalate" if state.get("escalated") else "execute"


def route_after_execute(state: AgentState) -> Literal["validate", "planner", "escalate"]:
    """Decide what to do with an execution result.

    A safety violation is terminal by design: the generated code tried to do
    something outside the Pandas allowlist, and re-prompting the same planner
    with the same profile is as likely to produce it again. That path is for a
    human, not a retry.
    """
    result = state.get("execution_result")
    if result is not None and result.success:
        return "validate"

    error_type = state.get("execution_error_type")

    if error_type == SAFETY_VIOLATION or state.get("execution_error") == SAFETY_VIOLATION:
        logger.error(
            "job %s: safety violation — escalating without retry", state.get("job_id")
        )
        return "escalate"

    retry_count = int(state.get("retry_count", 0))
    max_retries = get_settings().max_retries
    if error_type in RETRYABLE_ERROR_TYPES and retry_count < max_retries:
        logger.info(
            "job %s: %s failure, retry %d/%d → replanning",
            state.get("job_id"), error_type, retry_count, max_retries,
        )
        return "planner"

    return "escalate"


def route_after_validate(state: AgentState) -> Literal["report", "planner", "escalate"]:
    """Passed validation → report; otherwise replan until the budget runs out."""
    if state.get("validation_passed"):
        return "report"

    retry_count = int(state.get("retry_count", 0))
    max_retries = get_settings().max_retries
    if retry_count < max_retries:
        logger.info(
            "job %s: validation failed, retry %d/%d → replanning",
            state.get("job_id"), retry_count, max_retries,
        )
        return "planner"

    return "escalate"


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #


def build_graph() -> StateGraph:
    """Construct the uncompiled pipeline graph."""
    graph = StateGraph(AgentState)

    graph.add_node("profile", profile_node)
    graph.add_node("planner", planner_node)
    graph.add_node("execute", execute_node)
    graph.add_node("validate", validate_node)
    graph.add_node("report", report_node)
    graph.add_node("escalate", escalate_node)

    graph.set_entry_point("profile")

    graph.add_conditional_edges(
        "profile", route_after_profile,
        {"planner": "planner", "escalate": "escalate"},
    )
    graph.add_conditional_edges(
        "planner", route_after_planner,
        {"execute": "execute", "escalate": "escalate"},
    )
    graph.add_conditional_edges(
        "execute", route_after_execute,
        {"validate": "validate", "planner": "planner", "escalate": "escalate"},
    )
    graph.add_conditional_edges(
        "validate", route_after_validate,
        {"report": "report", "planner": "planner", "escalate": "escalate"},
    )

    graph.add_edge("report", END)
    graph.add_edge("escalate", END)

    return graph


def compile_graph(checkpointer=None):
    """Compile the graph for execution.

    ``recursion_limit`` is enforced at invoke time; the retry counter is the
    real loop bound, but the limit is a backstop against a router bug.
    """
    compiled = build_graph().compile(checkpointer=checkpointer)
    return compiled


async def run_pipeline(job_id: str, input_path: str, **overrides) -> AgentState:
    """Run one dataset end-to-end and return the final state."""
    app = compile_graph()
    state = new_state(job_id=job_id, input_path=input_path, **overrides)
    # Each retry costs 4 node visits; MAX_RETRIES cycles plus the terminal
    # nodes fits comfortably inside this bound.
    config = {"recursion_limit": 4 * (MAX_RETRIES + 1) + 6}
    return await app.ainvoke(state, config=config)
