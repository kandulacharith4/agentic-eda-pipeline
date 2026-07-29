"""Tests for the planner node: prompting, parsing, sanitisation, cost, retries."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.agent.nodes import planner as planner_mod
from backend.agent.nodes.planner import (
    TOOL_NAME,
    build_planner_prompt,
    planner_node,
    sanitise_plan,
)
from backend.agent.sandbox.schemas import CleaningPlan, CleaningStep


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _profile() -> dict:
    return {
        "row_count": 100,
        "column_count": 2,
        "duplicate_row_count": 0,
        "columns": {
            "age": {
                "dtype": "float64", "null_count": 14, "null_rate": 0.14,
                "distinct_count": 60, "is_numeric": True, "outlier_count": 2,
            },
            "city": {
                "dtype": "object", "null_count": 0, "null_rate": 0.0,
                "distinct_count": 3, "is_numeric": False,
            },
        },
    }


def _state(**overrides) -> dict:
    state = {
        "job_id": "job-1",
        "profile": _profile(),
        "retry_count": 0,
        "cost_records": [],
        "cost_usd": 0.0,
        "plan_history": [],
        "min_rows": 50,
        "max_null_rate": 0.05,
    }
    state.update(overrides)
    return state


def _tool_use_response(plan_input: dict, tokens_in: int = 1200, tokens_out: int = 300):
    """Build a mock Messages response containing the forced tool call."""
    block = SimpleNamespace(type="tool_use", name=TOOL_NAME, input=plan_input)
    return SimpleNamespace(
        content=[block],
        usage=SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out),
    )


VALID_PLAN_INPUT = {
    "steps": [
        {
            "action": "impute", "column": "age", "method": "median",
            "rationale": "null rate 14%", "priority": 1,
        }
    ],
    "estimated_quality_gain": 0.2,
    "warnings": [],
}


def _client_returning(*responses):
    """Mock client whose messages.create yields each response/exception in turn."""
    client = MagicMock()
    client.messages.create = AsyncMock(side_effect=list(responses))
    return client


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #


def test_initial_prompt_has_no_previous_attempt_block():
    prompt = build_planner_prompt(_state())
    assert "<previous_attempt>" not in prompt
    assert "Generate the initial cleaning plan" in prompt
    assert "age" in prompt and "city" in prompt


def test_retry_prompt_includes_previous_error():
    previous = CleaningPlan(
        steps=[
            CleaningStep(action="impute", column="age", method="mean",
                         rationale="prior attempt", priority=1)
        ],
        estimated_quality_gain=0.1, warnings=[],
    )
    state = _state(
        retry_count=1,
        validation_errors=["age: null rate 0.32 exceeds 0.05"],
        plan=previous,
    )

    prompt = build_planner_prompt(state)

    assert "<previous_attempt>" in prompt and "</previous_attempt>" in prompt
    assert "age: null rate 0.32 exceeds 0.05" in prompt
    assert "Do not repeat the same steps that caused the failure" in prompt
    # The prior plan is echoed back so the model can see what it just tried.
    assert "impute" in prompt and "prior attempt" in prompt


def test_retry_prompt_includes_execution_error_and_type():
    state = _state(
        retry_count=2,
        execution_error="Execution exceeded timeout of 120s",
        execution_error_type="timeout",
    )
    prompt = build_planner_prompt(state)

    assert "<error_type>timeout</error_type>" in prompt
    assert "Execution exceeded timeout of 120s" in prompt


def test_system_prompt_embeds_codegen_allowlist():
    """The prompt must be generated from codegen's table, never a copy of it."""
    from backend.agent.sandbox.codegen import ALLOWED_METHODS

    rendered = planner_mod._render_allowed_methods()
    for action, methods in ALLOWED_METHODS.items():
        assert action in rendered
        for method in methods:
            assert method in rendered


def test_system_prompt_states_the_five_hard_constraints():
    prompt = planner_mod.SYSTEM_PROMPT
    assert "senior data engineer" in prompt
    assert "Never invent column names" in prompt
    assert "null rate > 80%" in prompt
    assert "more than 12 steps" in prompt
    assert "rationale grounded in the profile" in prompt


# --------------------------------------------------------------------------- #
# Successful generation
# --------------------------------------------------------------------------- #


async def test_initial_plan_generated_successfully():
    client = _client_returning(_tool_use_response(VALID_PLAN_INPUT))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    assert state["plan"] is not None
    assert len(state["plan"].steps) == 1
    assert state["plan"].steps[0].column == "age"
    assert len(state["cost_records"]) == 1
    assert state["current_node"] == "planner"
    assert state["plan_history"] == [state["plan"]]


async def test_forced_tool_choice_is_sent():
    """Free-text responses are impossible only if tool_choice pins the tool."""
    client = _client_returning(_tool_use_response(VALID_PLAN_INPUT))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        await planner_node(_state())

    kwargs = client.messages.create.await_args.kwargs
    assert kwargs["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert kwargs["max_tokens"] == 2048
    assert kwargs["tools"][0]["name"] == TOOL_NAME
    assert kwargs["tools"][0]["input_schema"] == CleaningPlan.model_json_schema()


async def test_previous_error_is_cleared_after_planning():
    """Stale feedback must not steer the next attempt's prompt."""
    client = _client_returning(_tool_use_response(VALID_PLAN_INPUT))
    state = _state(
        retry_count=1, execution_error="boom",
        execution_error_type="runtime", validation_errors=["bad"],
    )

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(state)

    assert state["execution_error"] is None
    assert state["execution_error_type"] is None
    assert state["validation_errors"] == []


# --------------------------------------------------------------------------- #
# Sanitisation
# --------------------------------------------------------------------------- #


async def test_invented_column_is_stripped():
    plan_input = {
        "steps": [
            {"action": "impute", "column": "age", "method": "median",
             "rationale": "real column", "priority": 1},
            {"action": "impute", "column": "salary", "method": "median",
             "rationale": "hallucinated column", "priority": 2},
        ],
        "estimated_quality_gain": 0.3, "warnings": [],
    }
    client = _client_returning(_tool_use_response(plan_input))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    columns = [s.column for s in state["plan"].steps]
    assert columns == ["age"]
    assert any("salary" in w for w in state["plan"].warnings)


async def test_unsupported_method_step_is_stripped():
    plan_input = {
        "steps": [
            {"action": "impute", "column": "age", "method": "median",
             "rationale": "ok", "priority": 1},
            {"action": "impute", "column": "city", "method": "interpolate_spline",
             "rationale": "not in the allowlist", "priority": 2},
        ],
        "estimated_quality_gain": 0.3, "warnings": [],
    }
    client = _client_returning(_tool_use_response(plan_input))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    assert [s.method for s in state["plan"].steps] == ["median"]


def test_dedup_wildcard_column_survives_sanitisation():
    """"*" is the documented all-columns wildcard, not an invented column."""
    plan = CleaningPlan(
        steps=[CleaningStep(action="dedup", column="*", method="first",
                            rationale="dupes", priority=1)],
        estimated_quality_gain=0.1, warnings=[],
    )
    cleaned, warnings = sanitise_plan(plan, _profile())

    assert len(cleaned.steps) == 1
    assert warnings == []


def test_sanitise_keeps_a_valid_plan_intact():
    plan = CleaningPlan(
        steps=[CleaningStep(action="impute", column="age", method="median",
                            rationale="ok", priority=1)],
        estimated_quality_gain=0.2, warnings=[],
    )
    cleaned, warnings = sanitise_plan(plan, _profile())

    assert len(cleaned.steps) == 1 and warnings == []


# --------------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------------- #


async def test_rate_limit_triggers_backoff():
    """A 429 is retried; the second call succeeds and the plan lands."""
    rate_limited = Exception("rate limited")
    rate_limited.status_code = 429  # type: ignore[attr-defined]

    client = _client_returning(rate_limited, _tool_use_response(VALID_PLAN_INPUT))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client), \
         patch.object(planner_mod, "_BACKOFF_BASE_SECONDS", 0), \
         patch("tenacity.nap.time.sleep"), \
         patch.object(asyncio, "sleep", AsyncMock()):
        state = await planner_node(_state())

    assert state["plan"] is not None
    assert client.messages.create.await_count == 2


async def test_non_rate_limit_error_is_not_retried():
    """A 400 replayed verbatim just burns the budget — fail fast instead."""
    bad_request = Exception("invalid request")
    bad_request.status_code = 400  # type: ignore[attr-defined]

    client = _client_returning(bad_request, _tool_use_response(VALID_PLAN_INPUT))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    assert client.messages.create.await_count == 1
    assert state["execution_error_type"] == "runtime"


async def test_planner_timeout_sets_error_state():
    client = MagicMock()

    async def _hang(**_kwargs):
        await asyncio.sleep(3600)

    client.messages.create = AsyncMock(side_effect=_hang)

    with patch.object(planner_mod, "get_anthropic_client", return_value=client), \
         patch.object(planner_mod.get_settings(), "llm_timeout_seconds", 0.05):
        state = await planner_node(_state())

    assert state["execution_error"] == "planner_timeout"
    assert state["execution_error_type"] == "timeout"
    assert state["retry_count"] == 1


async def test_parse_failure_sets_codegen_error():
    """Malformed tool input is a codegen-class failure, and is retryable."""
    malformed = {"steps": [{"action": "not_an_action", "column": "age"}]}
    client = _client_returning(_tool_use_response(malformed))

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    assert state["execution_error_type"] == "codegen"
    assert "planner_output_parse_error" in state["execution_error"]
    assert state["retry_count"] == 1


async def test_missing_tool_use_block_sets_codegen_error():
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="here is a plan in prose")],
        usage=SimpleNamespace(input_tokens=100, output_tokens=50),
    )
    client = _client_returning(response)

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    assert state["execution_error_type"] == "codegen"
    # Tokens were still spent, so they must still be billed.
    assert len(state["cost_records"]) == 1


async def test_missing_profile_escalates():
    state = await planner_node(_state(profile=None))
    assert state["escalated"] is True


async def test_no_client_falls_back_to_heuristic_planner():
    with patch.object(planner_mod, "get_anthropic_client", return_value=None):
        state = await planner_node(_state())

    assert state["plan"] is not None
    assert state["cost_records"] == []  # no LLM call, no cost


# --------------------------------------------------------------------------- #
# Cost tracking
# --------------------------------------------------------------------------- #


async def test_cost_record_appended():
    client = _client_returning(
        _tool_use_response(VALID_PLAN_INPUT, tokens_in=5000, tokens_out=800)
    )

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())

    record = state["cost_records"][0]
    assert record["input_tokens"] == 5000
    assert record["output_tokens"] == 800
    assert record["estimated_usd"] > 0
    assert record["node"] == "planner"
    assert record["model"]
    assert state["cost_usd"] == record["estimated_usd"]


async def test_cost_accumulates_across_retries():
    client = _client_returning(
        _tool_use_response(VALID_PLAN_INPUT),
        _tool_use_response(VALID_PLAN_INPUT),
    )

    with patch.object(planner_mod, "get_anthropic_client", return_value=client):
        state = await planner_node(_state())
        state["retry_count"] = 1
        state = await planner_node(state)

    assert len(state["cost_records"]) == 2
    assert state["cost_usd"] == pytest.approx(
        sum(r["estimated_usd"] for r in state["cost_records"])
    )
    assert [r["attempt"] for r in state["cost_records"]] == [0, 1]


async def test_cost_update_event_emitted():
    from backend.shared import events

    captured = []
    events.set_event_sink(captured.append)
    try:
        client = _client_returning(_tool_use_response(VALID_PLAN_INPUT))
        with patch.object(planner_mod, "get_anthropic_client", return_value=client):
            await planner_node(_state())
    finally:
        events.set_event_sink(None)

    cost_events = [e for e in captured if e.type == "cost_update"]
    assert len(cost_events) == 1
    assert cost_events[0].node == "planner"
    assert cost_events[0].tokens_this_call == 1500


# --------------------------------------------------------------------------- #
# Heuristic fallback
# --------------------------------------------------------------------------- #


def test_heuristic_only_drops_above_80_percent_nulls():
    """Constraint 2: a 70%-null column is imputed, not dropped."""
    profile = _profile()
    profile["columns"]["age"]["null_rate"] = 0.7
    plan = planner_mod.heuristic_plan(profile)

    age_steps = [s for s in plan.steps if s.column == "age"]
    # Imputed, not dropped. (A clip step may also be present — the column has
    # outliers — so assert on the absence of a drop, not on the exact set.)
    assert any(s.action == "impute" for s in age_steps)
    assert not any(s.action == "drop" for s in age_steps)

    profile["columns"]["age"]["null_rate"] = 0.9
    plan = planner_mod.heuristic_plan(profile)
    assert any(s.action == "drop" for s in plan.steps if s.column == "age")


def test_heuristic_caps_at_twelve_steps():
    """Constraint 3: never more than 12 steps."""
    profile = {
        "row_count": 100, "duplicate_row_count": 1,
        "columns": {
            f"c{i}": {"dtype": "float64", "null_rate": 0.2, "is_numeric": True,
                      "distinct_count": 10, "null_count": 20, "outlier_count": 0}
            for i in range(30)
        },
    }
    plan = planner_mod.heuristic_plan(profile)
    assert len(plan.steps) <= 12


def test_heuristic_drops_zero_variance_column():
    """A constant column must be dropped, or validation can never pass.

    Regression: the zero-variance validator check had no corresponding planner
    rule, so any dataset with a constant column exhausted all retries and
    escalated no matter what else the plan did.
    """
    profile = _profile()
    profile["columns"]["source"] = {
        "dtype": "object", "null_count": 0, "null_rate": 0.0,
        "distinct_count": 1, "is_numeric": False,
    }

    plan = planner_mod.heuristic_plan(profile)
    source_steps = [s for s in plan.steps if s.column == "source"]

    assert len(source_steps) == 1
    assert source_steps[0].action == "drop"
    assert source_steps[0].method == "column"


def test_heuristic_does_not_drop_an_all_null_column_as_constant():
    """A 100%-null column is handled by the null-rate rule, not the constant rule."""
    profile = _profile()
    profile["columns"]["empty"] = {
        "dtype": "float64", "null_count": 100, "null_rate": 1.0,
        "distinct_count": 0, "is_numeric": True,
    }

    plan = planner_mod.heuristic_plan(profile)
    empty_steps = [s for s in plan.steps if s.column == "empty"]

    assert len(empty_steps) == 1
    assert empty_steps[0].action == "drop"
    assert "80%" in empty_steps[0].rationale


def test_system_prompt_instructs_dropping_constant_columns():
    assert "distinct_count` is 1" in planner_mod.SYSTEM_PROMPT
