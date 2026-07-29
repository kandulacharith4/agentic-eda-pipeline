"""Tests for plan → code generation and the static safety gate."""

from __future__ import annotations

import ast

import pytest

from backend.agent.sandbox.codegen import (
    GENERATED_HEADER,
    check_code_safety,
    generate_code,
)
from backend.agent.sandbox.exceptions import CodegenError, SafetyViolationError
from backend.agent.sandbox.schemas import CleaningPlan, CleaningStep

IN, OUT = "/tmp/in.csv", "/tmp/out.parquet"


def _plan(*steps: CleaningStep) -> CleaningPlan:
    return CleaningPlan(steps=list(steps), estimated_quality_gain=0.1, warnings=[])


def _step(**kwargs) -> CleaningStep:
    base = {"rationale": "test", "priority": 1}
    base.update(kwargs)
    return CleaningStep(**base)


# --------------------------------------------------------------------------- #
# Per-action generation
# --------------------------------------------------------------------------- #


def test_impute_median_generates_correct_code():
    code = generate_code(
        _plan(_step(action="impute", column="age", method="median")), IN, OUT
    )
    assert "fillna" in code
    assert "median()" in code
    assert repr("age") in code


def test_cast_generates_astype():
    code = generate_code(
        _plan(_step(action="cast", column="id", method="astype", value="int64")),
        IN, OUT,
    )
    assert "astype" in code
    assert repr("int64") in code


def test_generated_code_has_required_header_and_job_id():
    code = generate_code(_plan(), IN, OUT, job_id="job-123")
    assert code.startswith(GENERATED_HEADER)
    assert "job-123" in code


def test_generated_code_is_valid_python_and_writes_parquet():
    code = generate_code(
        _plan(_step(action="impute", column="x", method="mean")), IN, OUT
    )
    ast.parse(code)  # must be syntactically valid
    assert "to_parquet" in code
    assert "to_csv" not in code
    assert "rows_before" in code and "rows_after" in code


def test_steps_are_emitted_in_priority_order():
    code = generate_code(
        _plan(
            _step(action="impute", column="second", method="mean", priority=2),
            _step(action="rename", column="first", method="rename",
                  value="renamed", priority=1),
        ),
        IN, OUT,
    )
    assert code.index("step 1") < code.index("step 2")
    assert code.index(repr("renamed")) < code.index(repr("second"))


@pytest.mark.parametrize(
    "step",
    [
        _step(action="impute", column="a", method="median"),
        _step(action="drop", column="b", method="rows"),
        _step(action="cast", column="c", method="astype", value="float64"),
        _step(action="encode", column="d", method="auto"),
        _step(action="clip", column="e", method="clip", value="0,100"),
        _step(action="rename", column="f", method="rename", value="g"),
        _step(action="dedup", column="*", method="first"),
    ],
    ids=["impute", "drop", "cast", "encode", "clip", "rename", "dedup"],
)
def test_all_actions_covered(step):
    """Every action produces non-empty, parseable, safety-clean code."""
    code = generate_code(_plan(step), IN, OUT)
    assert code.strip()
    ast.parse(code)
    check_code_safety(code)  # must not raise
    assert f"--- step 1: {step.action}" in code


# --------------------------------------------------------------------------- #
# Static safety analysis
# --------------------------------------------------------------------------- #


def test_safety_check_blocks_eval():
    with pytest.raises(SafetyViolationError, match="eval"):
        check_code_safety("import pandas as pd\nresult = eval('1 + 1')\n")


def test_safety_check_blocks_exec_and_compile():
    with pytest.raises(SafetyViolationError):
        check_code_safety("exec('x = 1')")
    with pytest.raises(SafetyViolationError):
        check_code_safety("compile('x = 1', '<s>', 'exec')")


def test_safety_check_blocks_os_import():
    with pytest.raises(SafetyViolationError, match="os"):
        check_code_safety("import os\nos.system('rm -rf /')\n")


def test_safety_check_blocks_subprocess():
    with pytest.raises(SafetyViolationError, match="subprocess"):
        check_code_safety("import subprocess\nsubprocess.run(['ls'])\n")

    with pytest.raises(SafetyViolationError, match="subprocess"):
        check_code_safety("from subprocess import run\n")


def test_safety_check_blocks_dunder_attribute_escape():
    """The classic sandbox escape: walk __class__ → __subclasses__ to os."""
    with pytest.raises(SafetyViolationError, match="__subclasses__"):
        check_code_safety("x = ().__class__.__bases__[0].__subclasses__()")


def test_safety_check_blocks_import_smuggled_via_builtins():
    with pytest.raises(SafetyViolationError):
        check_code_safety("__import__('os').system('id')")


def test_safety_check_blocks_aliasing_a_forbidden_builtin():
    """`f = eval; f(...)` must be caught at the reference, not just the call."""
    with pytest.raises(SafetyViolationError, match="eval"):
        check_code_safety("f = eval\nf('1+1')\n")


def test_safety_check_allows_the_generated_script():
    code = generate_code(
        _plan(_step(action="encode", column="cat", method="auto")), IN, OUT
    )
    check_code_safety(code)  # must not raise


def test_safety_check_rejects_unparseable_source():
    with pytest.raises(CodegenError, match="not valid Python"):
        check_code_safety("def broken(:\n")


# --------------------------------------------------------------------------- #
# Allowlist enforcement (the first line of defence)
# --------------------------------------------------------------------------- #


def test_unknown_method_is_rejected_before_codegen():
    """A malicious method string never reaches the emitted source."""
    with pytest.raises(CodegenError, match="unsupported method"):
        generate_code(
            _plan(_step(action="impute", column="a", method="median'); eval('1")),
            IN, OUT,
        )


def test_cast_to_disallowed_dtype_is_rejected():
    with pytest.raises(CodegenError, match="disallowed dtype"):
        generate_code(
            _plan(_step(action="cast", column="a", method="astype", value="object()")),
            IN, OUT,
        )


def test_malicious_column_name_becomes_an_inert_literal():
    """Column names are emitted via repr(), so they can never become syntax."""
    hostile = '"); import os; os.system("id"); df["x'
    code = generate_code(
        _plan(_step(action="impute", column=hostile, method="mean")), IN, OUT
    )
    check_code_safety(code)  # no import, no call — just a string constant
    assert repr(hostile) in code


def test_clip_requires_parseable_bounds():
    with pytest.raises(CodegenError, match="lower,upper"):
        generate_code(_plan(_step(action="clip", column="a", method="clip")), IN, OUT)

    with pytest.raises(CodegenError, match="not a number"):
        generate_code(
            _plan(_step(action="clip", column="a", method="clip", value="x,10")),
            IN, OUT,
        )


def test_clip_rejects_inverted_bounds():
    with pytest.raises(CodegenError, match="exceeds upper"):
        generate_code(
            _plan(_step(action="clip", column="a", method="clip", value="100,1")),
            IN, OUT,
        )


def test_rename_requires_a_new_name():
    with pytest.raises(CodegenError, match="rename step requires"):
        generate_code(
            _plan(_step(action="rename", column="a", method="rename")), IN, OUT
        )


def test_empty_plan_still_produces_a_runnable_script():
    code = generate_code(_plan(), IN, OUT)
    ast.parse(code)
    check_code_safety(code)
    assert "to_parquet" in code
