"""Tests for the sandboxed subprocess executor.

The subprocess is mocked throughout — these assert the executor's contract
(timeouts, exit-code handling, env scrubbing, temp-file cleanup), not that
Python can run a script.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from backend.agent.sandbox import executor as executor_mod
from backend.agent.sandbox.executor import build_sandbox_env, run_sandboxed
from backend.agent.sandbox.schemas import SandboxConfig

SAFE_CODE = "import pandas as pd\nprint('hi')\n"


@pytest.fixture
def input_file(tmp_path: Path) -> str:
    path = tmp_path / "input.csv"
    pd.DataFrame({"a": [1, 2, 3]}).to_csv(path, index=False)
    return str(path)


@pytest.fixture
def output_file(tmp_path: Path) -> str:
    return str(tmp_path / "cleaned.parquet")


def _write_parquet(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"a": [1, 2]}).to_parquet(path, index=False)


def _fake_proc(returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> MagicMock:
    proc = MagicMock()
    proc.pid = 0  # falsy → the monitor task is skipped
    proc.returncode = returncode
    proc.communicate = AsyncMock(return_value=(stdout, stderr))
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=returncode)
    return proc


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


async def test_successful_execution_returns_result(input_file, output_file):
    _write_parquet(output_file)
    summary = json.dumps(
        {"rows_before": 3, "rows_after": 2, "columns_modified": ["a"]}
    ).encode()

    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(0, stdout=summary)),
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.success is True
    assert result.error is None
    assert result.rows_before == 3
    assert result.rows_after == 2
    assert result.columns_modified == ["a"]
    assert result.output_path == output_file
    assert result.generated_code == SAFE_CODE
    assert result.job_id == "job1"
    assert result.duration_seconds >= 0


async def test_missing_output_file_is_a_runtime_error(input_file, output_file):
    """Exit 0 with no parquet written must not be reported as success."""
    summary = json.dumps({"rows_before": 3, "rows_after": 3}).encode()

    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(0, stdout=summary)),
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.success is False
    assert result.error_type == "runtime"
    assert "was not created" in result.error


# --------------------------------------------------------------------------- #
# Failure paths
# --------------------------------------------------------------------------- #


async def test_timeout_kills_process_and_returns_error(input_file, output_file):
    proc = _fake_proc(0)
    # A process that is still running reports returncode None — this is what
    # makes _terminate actually issue the kill rather than skip an exited child.
    proc.returncode = None

    async def _never_returns():
        await asyncio.sleep(3600)

    proc.communicate = AsyncMock(side_effect=_never_returns)

    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec", AsyncMock(return_value=proc)
    ):
        result = await run_sandboxed(
            SAFE_CODE, input_file, output_file, "job1",
            SandboxConfig(timeout_seconds=1),
        )

    assert result.success is False
    assert result.error_type == "timeout"
    assert "timeout" in result.error.lower()
    proc.kill.assert_called_once()
    proc.wait.assert_awaited()


async def test_nonzero_exit_returns_runtime_error(input_file, output_file):
    stderr = b"Traceback (most recent call last):\nKeyError: 'missing_column'\n"

    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(1, stderr=stderr)),
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.success is False
    assert result.error_type == "runtime"
    assert "KeyError" in result.error
    assert "KeyError" in result.stderr


async def test_memory_error_in_stderr_is_classified_as_memory(input_file, output_file):
    """An RLIMIT_AS breach surfaces as MemoryError, not a signal."""
    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(1, stderr=b"MemoryError\n")),
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.error_type == "memory"


async def test_cpu_limit_signal_is_classified_as_timeout(input_file, output_file):
    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(-24)),  # SIGXCPU
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.error_type == "timeout"


async def test_unsafe_code_is_never_executed(input_file, output_file):
    spawn = AsyncMock(return_value=_fake_proc(0))
    with patch.object(executor_mod.asyncio, "create_subprocess_exec", spawn):
        result = await run_sandboxed(
            "import os\nos.system('id')\n", input_file, output_file, "job1"
        )

    assert result.success is False
    assert result.error_type == "codegen"
    spawn.assert_not_called()


async def test_missing_input_file_fails_before_launch(tmp_path, output_file):
    spawn = AsyncMock(return_value=_fake_proc(0))
    with patch.object(executor_mod.asyncio, "create_subprocess_exec", spawn):
        result = await run_sandboxed(
            SAFE_CODE, str(tmp_path / "nope.csv"), output_file, "job1"
        )

    assert result.success is False
    assert "does not exist" in result.error
    spawn.assert_not_called()


async def test_missing_json_summary_is_a_runtime_error(input_file, output_file):
    _write_parquet(output_file)
    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(0, stdout=b"not json at all")),
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.success is False
    assert "no JSON summary" in result.error


# --------------------------------------------------------------------------- #
# Resource + isolation guarantees
# --------------------------------------------------------------------------- #


async def test_oversized_stdout_is_truncated(input_file, output_file):
    _write_parquet(output_file)
    summary = json.dumps({"rows_before": 1, "rows_after": 1}).encode()
    flood = b"x" * 5000 + b"\n" + summary

    with patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(0, stdout=flood)),
    ):
        result = await run_sandboxed(
            SAFE_CODE, input_file, output_file, "job1",
            SandboxConfig(max_output_size_bytes=100),
        )

    assert len(result.stdout) < len(flood)
    assert "truncated" in result.stdout


async def test_temp_file_always_deleted(input_file, output_file):
    """Even when the subprocess launch itself explodes."""
    captured: list[str] = []
    real_write = executor_mod._write_temp_script

    def _spy(code: str, job_id: str):
        path = real_write(code, job_id)
        captured.append(str(path))
        return path

    with patch.object(executor_mod, "_write_temp_script", _spy), patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(side_effect=OSError("cannot fork")),
    ):
        result = await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert result.success is False
    assert captured, "temp script was never written"
    assert not Path(captured[0]).exists(), "temp script survived the failure"


async def test_temp_file_deleted_on_success(input_file, output_file):
    _write_parquet(output_file)
    captured: list[str] = []
    real_write = executor_mod._write_temp_script

    def _spy(code: str, job_id: str):
        path = real_write(code, job_id)
        captured.append(str(path))
        return path

    summary = json.dumps({"rows_before": 2, "rows_after": 2}).encode()
    with patch.object(executor_mod, "_write_temp_script", _spy), patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(0, stdout=summary)),
    ):
        await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert not Path(captured[0]).exists()


async def test_temp_filenames_are_unique_per_call(input_file, output_file):
    """Never reuse a filename across jobs — collisions would leak code."""
    captured: list[str] = []
    real_write = executor_mod._write_temp_script

    def _spy(code: str, job_id: str):
        path = real_write(code, job_id)
        captured.append(path.name)
        return path

    with patch.object(executor_mod, "_write_temp_script", _spy), patch.object(
        executor_mod.asyncio, "create_subprocess_exec",
        AsyncMock(return_value=_fake_proc(1)),
    ):
        await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")
        await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    assert len(set(captured)) == 2
    assert all(name.startswith("sandbox_job1_") for name in captured)


async def test_secrets_stripped_from_env(input_file, output_file, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-should-not-leak")
    monkeypatch.setenv("DATABASE_URL", "postgres://should-not-leak")
    monkeypatch.setenv("PATH", os.environ.get("PATH", "/usr/bin"))

    spawn = AsyncMock(return_value=_fake_proc(1))
    with patch.object(executor_mod.asyncio, "create_subprocess_exec", spawn):
        await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    env = spawn.await_args.kwargs["env"]
    assert "ANTHROPIC_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "DATABASE_URL" not in env
    assert "PATH" in env
    assert not any("leak" in str(v) for v in env.values())


def test_build_sandbox_env_is_an_allowlist(monkeypatch):
    monkeypatch.setenv("SOME_FUTURE_SECRET", "value")
    monkeypatch.setenv("OPENAI_API_KEY", "value")
    env = build_sandbox_env()

    assert "SOME_FUTURE_SECRET" not in env
    assert "OPENAI_API_KEY" not in env
    # Everything present must come from the allowlist (plus the two vars we add).
    allowed = set(executor_mod.ENV_ALLOWLIST) | set(
        executor_mod._WINDOWS_ENV_ALLOWLIST
    ) | {"PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED"}
    assert set(env) <= allowed


async def test_subprocess_launched_with_pipes_and_no_stdin(input_file, output_file):
    spawn = AsyncMock(return_value=_fake_proc(1))
    with patch.object(executor_mod.asyncio, "create_subprocess_exec", spawn):
        await run_sandboxed(SAFE_CODE, input_file, output_file, "job1")

    kwargs = spawn.await_args.kwargs
    assert kwargs["stdout"] is asyncio.subprocess.PIPE
    assert kwargs["stderr"] is asyncio.subprocess.PIPE
    assert kwargs["stdin"] is asyncio.subprocess.DEVNULL
