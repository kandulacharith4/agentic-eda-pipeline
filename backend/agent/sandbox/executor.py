"""Async sandboxed subprocess runner.

Isolation guarantees, strongest first:

* **Separate process.** Generated code is never ``exec()``-ed in the API
  process. A crash, a segfault or an OOM kill takes down only the child.
* **Wall-clock timeout** via ``asyncio.wait_for`` + ``proc.kill()``. Works on
  every platform.
* **Scrubbed environment.** The child receives an allowlisted env dict — no
  ``ANTHROPIC_*``, ``AWS_*``, ``DATABASE_URL`` or anything else from the parent.
* **POSIX rlimits** (``RLIMIT_AS``/``CPU``/``NPROC``/``NOFILE``) applied in a
  ``preexec_fn``. Linux/macOS only.
* **RSS monitor** (``monitor.py``) as a cross-platform backstop for memory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .codegen import check_code_safety
from .exceptions import CodegenError
from .monitor import monitor_process
from .schemas import ExecutionResult, SandboxConfig

logger = logging.getLogger(__name__)

#: The only environment variables forwarded to the sandboxed child.
ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "HOME", "PYTHONPATH")

#: Extra vars the interpreter needs to start and import correctly on Windows.
#: Without SYSTEMROOT, CPython fails to initialise its socket/random subsystems;
#: without APPDATA, `site` cannot resolve the per-user site-packages directory,
#: so optional deps installed there (commonly pyarrow) silently fail to import
#: and parquet output breaks. Neither carries secrets.
_WINDOWS_ENV_ALLOWLIST: tuple[str, ...] = (
    "SYSTEMROOT",
    "SystemRoot",
    "COMSPEC",
    "TEMP",
    "TMP",
    "PATHEXT",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
)

# resource is POSIX-only; on Windows the import simply fails and we fall back
# to timeout + kill (see _build_preexec_fn).
try:  # pragma: no cover - platform branch
    import resource

    RESOURCE_AVAILABLE = True
except ImportError:  # pragma: no cover - platform branch
    resource = None  # type: ignore[assignment]
    RESOURCE_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Environment & resource limits
# --------------------------------------------------------------------------- #


def build_sandbox_env() -> dict[str, str]:
    """Build a minimal environment dict for the child process.

    Deliberately constructed from scratch rather than by deleting keys from
    ``os.environ`` — a denylist would silently leak any secret we forgot to
    name. ``PYTHONDONTWRITEBYTECODE`` keeps the child from littering
    ``__pycache__`` next to the temp script.
    """
    allowed = list(ENV_ALLOWLIST)
    if sys.platform == "win32":
        allowed.extend(_WINDOWS_ENV_ALLOWLIST)

    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.setdefault("PATH", os.defpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # No network credentials, no cloud metadata, no DB URL — by construction.
    return env


def _build_preexec_fn(config: SandboxConfig):
    """Return a ``preexec_fn`` applying rlimits, or ``None`` on unsupported platforms.

    macOS/Windows: Windows has no ``fork``/``setrlimit`` at all, so
    ``preexec_fn`` is not supported there and we rely purely on the asyncio
    timeout plus ``proc.kill()`` and the psutil RSS monitor. macOS *does* have
    ``setrlimit`` but ignores ``RLIMIT_AS`` for most allocations, so limits are
    applied best-effort and the monitor remains the real backstop.

    Each limit is set inside its own try/except: hardened containers frequently
    forbid raising/lowering specific limits, and one rejected limit must not
    abort the launch (design note 8).
    """
    if sys.platform == "win32" or not RESOURCE_AVAILABLE:
        return None

    max_bytes = config.max_memory_mb * 1024 * 1024
    cpu_seconds = config.timeout_seconds

    def _apply_limits() -> None:  # pragma: no cover - runs post-fork in the child
        # NOTE: this runs after fork() and before exec(). It must not allocate
        # much or acquire locks. Printing goes to the child's stderr, which the
        # executor captures and surfaces in ExecutionResult.stderr.
        limits = [
            ("RLIMIT_AS", getattr(resource, "RLIMIT_AS", None), (max_bytes, max_bytes)),
            ("RLIMIT_CPU", getattr(resource, "RLIMIT_CPU", None), (cpu_seconds, cpu_seconds + 5)),
            ("RLIMIT_NPROC", getattr(resource, "RLIMIT_NPROC", None), (0, 0)),
            ("RLIMIT_NOFILE", getattr(resource, "RLIMIT_NOFILE", None), (64, 64)),
            # No core dumps: a 512 MB core file on OOM helps nobody.
            ("RLIMIT_CORE", getattr(resource, "RLIMIT_CORE", None), (0, 0)),
        ]
        for name, which, values in limits:
            if which is None:
                continue
            try:
                resource.setrlimit(which, values)
            except (ValueError, OSError) as exc:
                sys.stderr.write(
                    "[sandbox] warning: could not set %s: %s\n" % (name, exc)
                )

    return _apply_limits


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _sandbox_temp_dir() -> Path:
    """Directory for generated scripts.

    ``/tmp`` on POSIX per the design doc; ``tempfile.gettempdir()`` elsewhere so
    the executor is runnable on a Windows dev machine.
    """
    base = Path("/tmp") if sys.platform != "win32" else Path(tempfile.gettempdir())
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:  # pragma: no cover - defensive
        base = Path(tempfile.gettempdir())
    return base


def _write_temp_script(code: str, job_id: str) -> Path:
    """Write ``code`` to a uniquely-named temp file and return its path."""
    safe_job = "".join(c for c in str(job_id) if c.isalnum() or c in "-_")[:64] or "job"
    path = _sandbox_temp_dir() / f"sandbox_{safe_job}_{uuid.uuid4().hex[:8]}.py"
    path.write_text(code, encoding="utf-8")
    return path


def _decode(raw: Optional[bytes], limit: int) -> tuple[str, bool]:
    """Decode and size-cap a captured stream. Returns ``(text, truncated)``."""
    if not raw:
        return "", False
    truncated = len(raw) > limit
    if truncated:
        raw = raw[:limit]
    return raw.decode("utf-8", errors="replace"), truncated


def _parse_summary(stdout: str) -> dict[str, Any]:
    """Extract the JSON summary the generated script prints to stdout.

    Tolerates leading noise (a stray pandas warning on stdout) by scanning for
    the last line that parses as a JSON object.
    """
    stdout = stdout.strip()
    if not stdout:
        return {}
    try:
        parsed = json.loads(stdout)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _verify_parquet(path: str) -> Optional[str]:
    """Return an error string if ``path`` is not a readable parquet file."""
    target = Path(path)
    if not target.exists():
        return f"expected output file was not created: {path}"
    if target.stat().st_size == 0:
        return f"output file is empty: {path}"
    try:
        import pandas as pd

        pd.read_parquet(target, columns=[])
    except Exception as exc:
        return f"output file is not a readable parquet file: {exc}"
    return None


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """Kill a process and reap it, tolerating an already-exited child."""
    if proc.returncode is not None:
        return
    try:
        proc.kill()
    except ProcessLookupError:  # pragma: no cover - race with natural exit
        return
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("failed to kill sandbox process: %s", exc)
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (asyncio.TimeoutError, Exception):  # pragma: no cover - defensive
        logger.warning("sandbox process did not reap within 5s")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


async def run_sandboxed(
    code: str,
    input_path: str,
    output_path: str,
    job_id: str,
    config: SandboxConfig | None = None,
) -> ExecutionResult:
    """Execute ``code`` in an isolated subprocess and return a structured result.

    Never raises for *execution* failures — timeouts, OOM kills and tracebacks
    all come back as ``ExecutionResult(success=False, ...)`` so the LangGraph
    node can route on ``error_type``. Only a safety violation short-circuits,
    and even that is returned as ``error_type="codegen"`` rather than raised.
    """
    config = config or SandboxConfig()
    started_at = datetime.now(timezone.utc)
    start = time.monotonic()

    def _result(**kwargs: Any) -> ExecutionResult:
        payload: dict[str, Any] = {
            "generated_code": code,
            "job_id": job_id,
            "output_path": None,
            "rows_before": 0,
            "rows_after": 0,
            "columns_modified": [],
            "stdout": "",
            "stderr": "",
            "duration_seconds": round(time.monotonic() - start, 4),
            "peak_memory_mb": 0.0,
            "executed_at": started_at,
        }
        payload.update(kwargs)
        return ExecutionResult(**payload)

    # (7) Static analysis runs before anything touches the filesystem.
    try:
        check_code_safety(code)
    except CodegenError as exc:
        logger.error("job %s: refusing to execute unsafe code: %s", job_id, exc)
        return _result(success=False, error=str(exc), error_type="codegen")

    if not Path(input_path).exists():
        return _result(
            success=False,
            error=f"input file does not exist: {input_path}",
            error_type="runtime",
        )

    temp_path: Path | None = None
    peak_holder: list[float] = []
    monitor_task: asyncio.Task[float] | None = None
    memory_killed = asyncio.Event()
    proc: asyncio.subprocess.Process | None = None

    try:
        temp_path = _write_temp_script(code, job_id)

        popen_kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "stdin": asyncio.subprocess.DEVNULL,
            "env": build_sandbox_env(),
            "cwd": str(temp_path.parent),
        }
        preexec = _build_preexec_fn(config)
        if preexec is not None:
            popen_kwargs["preexec_fn"] = preexec
            popen_kwargs["start_new_session"] = True  # own process group → clean kill

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            # Interpreter isolation flags are deliberately NOT used here:
            #   -S  hides site-packages entirely, breaking `import pandas`.
            #   -I  additionally discards the PYTHONPATH we intentionally forward.
            #   -s  drops the per-user site-packages dir, which in practice is
            #       where deps like pyarrow land under a non-venv `pip install`
            #       — losing it breaks parquet output. Its isolation value is
            #       marginal anyway: that directory is writable by the same
            #       account that owns the venv the interpreter runs from.
            # The real containment is the separate process, the scrubbed env,
            # the rlimits, and the AST gate on the code itself.
            "-B",  # no .pyc files next to the temp script
            str(temp_path),
            **popen_kwargs,
        )

        if proc.pid:
            monitor_task = asyncio.create_task(
                monitor_process(
                    proc.pid,
                    poll_interval=0.25,
                    max_memory_mb=config.max_memory_mb,
                    killed_event=memory_killed,
                    peak_holder=peak_holder,
                )
            )

        try:
            raw_out, raw_err = await asyncio.wait_for(
                proc.communicate(), timeout=config.timeout_seconds
            )
        except asyncio.TimeoutError:
            await _terminate(proc)
            logger.warning(
                "job %s: execution exceeded %ss timeout", job_id, config.timeout_seconds
            )
            return _result(
                success=False,
                error=f"Execution exceeded timeout of {config.timeout_seconds}s",
                error_type="timeout",
                peak_memory_mb=round(peak_holder[0] if peak_holder else 0.0, 2),
            )

        peak_mb = round(peak_holder[0] if peak_holder else 0.0, 2)

        stdout, out_truncated = _decode(raw_out, config.max_output_size_bytes)
        stderr, err_truncated = _decode(raw_err, config.max_output_size_bytes)
        if out_truncated:
            logger.warning(
                "job %s: stdout exceeded %s bytes and was truncated",
                job_id,
                config.max_output_size_bytes,
            )
            stdout += "\n[truncated: output exceeded max_output_size_bytes]"
        if err_truncated:
            logger.warning(
                "job %s: stderr exceeded %s bytes and was truncated",
                job_id,
                config.max_output_size_bytes,
            )
            stderr += "\n[truncated: output exceeded max_output_size_bytes]"

        # Memory kill is reported as its own error_type so the planner can be
        # told to produce a less memory-hungry plan rather than a simpler one.
        if memory_killed.is_set():
            return _result(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error=(
                    f"Execution exceeded memory limit of {config.max_memory_mb} MB "
                    f"(peak {peak_mb} MB)"
                ),
                error_type="memory",
                peak_memory_mb=peak_mb,
            )

        returncode = proc.returncode
        if returncode != 0:
            # A POSIX RLIMIT_AS breach usually surfaces as MemoryError in the
            # traceback rather than a signal; classify it as a memory failure.
            is_oom = "MemoryError" in stderr
            # SIGXCPU (-24) means the CPU rlimit fired.
            if returncode == -24:
                error_type, error = "timeout", "Execution exceeded CPU time limit"
            elif is_oom:
                error_type = "memory"
                error = f"Execution ran out of memory (limit {config.max_memory_mb} MB)"
            else:
                error_type = "runtime"
                error = stderr.strip() or f"process exited with code {returncode}"
            return _result(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error=error,
                error_type=error_type,
                peak_memory_mb=peak_mb,
            )

        summary = _parse_summary(stdout)
        if not summary:
            return _result(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error="generated script produced no JSON summary on stdout",
                error_type="runtime",
                peak_memory_mb=peak_mb,
            )

        parquet_error = _verify_parquet(output_path)
        if parquet_error:
            return _result(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error=parquet_error,
                error_type="runtime",
                peak_memory_mb=peak_mb,
            )

        return _result(
            success=True,
            output_path=output_path,
            rows_before=int(summary.get("rows_before", 0)),
            rows_after=int(summary.get("rows_after", 0)),
            columns_modified=[str(c) for c in summary.get("columns_modified", [])],
            stdout=stdout,
            stderr=stderr,
            peak_memory_mb=peak_mb,
        )

    except Exception as exc:  # unexpected executor-side failure
        logger.exception("job %s: sandbox executor failed", job_id)
        if proc is not None:
            await _terminate(proc)
        return _result(
            success=False,
            error=f"sandbox executor error: {exc}",
            error_type="runtime",
            peak_memory_mb=round(peak_holder[0] if peak_holder else 0.0, 2),
        )

    finally:
        # (10) The temp script is always removed, on every path.
        if monitor_task is not None and not monitor_task.done():
            monitor_task.cancel()
            try:
                await monitor_task
            except (asyncio.CancelledError, Exception):
                pass
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as exc:  # pragma: no cover - defensive
                logger.warning("could not remove temp script %s: %s", temp_path, exc)
