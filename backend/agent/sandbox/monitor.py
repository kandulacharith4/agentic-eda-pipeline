"""Async memory monitoring for sandboxed subprocesses.

``psutil`` is an optional dependency: if it is missing (or the process vanishes
mid-poll), monitoring degrades to a no-op that reports 0 MB and logs a warning.
It must never take down an execution — the asyncio wall-clock timeout and the
Linux ``RLIMIT_AS`` remain the hard guarantees.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

logger = logging.getLogger(__name__)

try:  # pragma: no cover - import-time branch
    import psutil

    PSUTIL_AVAILABLE = True
except Exception as _exc:  # pragma: no cover - import-time branch
    psutil = None  # type: ignore[assignment]
    PSUTIL_AVAILABLE = False
    logger.warning("psutil unavailable (%s); memory monitoring disabled", _exc)


def _rss_mb(proc) -> float:
    """Resident set size of ``proc`` and all its children, in MB."""
    total = proc.memory_info().rss
    try:
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except Exception:
                # Child exited between enumeration and measurement.
                continue
    except Exception:
        pass
    return total / (1024 * 1024)


def _kill_process(pid: int) -> None:
    """Best-effort hard kill of ``pid`` and its children."""
    if not PSUTIL_AVAILABLE:
        return
    try:
        proc = psutil.Process(pid)
        for child in proc.children(recursive=True):
            try:
                child.kill()
            except Exception:
                continue
        if sys.platform == "win32":
            proc.kill()
        else:
            proc.send_signal(signal.SIGKILL)
    except Exception as exc:
        logger.warning("failed to kill pid %s: %s", pid, exc)


async def monitor_process(
    pid: int,
    poll_interval: float = 0.5,
    max_memory_mb: float | None = None,
    killed_event: asyncio.Event | None = None,
    peak_holder: list[float] | None = None,
) -> float:
    """Poll ``pid``'s RSS until it exits; return the peak observed, in MB.

    If ``max_memory_mb`` is given and the peak crosses it, the process tree is
    SIGKILLed and ``killed_event`` (if provided) is set so the executor can
    report ``error_type="memory"`` rather than a generic runtime failure.

    ``peak_holder`` is a single-element list mirroring the running peak. The
    executor cancels this task once ``communicate()`` returns, at which point a
    return value is no longer retrievable — ``peak_holder`` survives
    cancellation and is how the peak actually gets reported.
    """
    peak_mb = 0.0

    def _publish(value: float) -> None:
        if peak_holder is not None:
            if peak_holder:
                peak_holder[0] = value
            else:
                peak_holder.append(value)

    if not PSUTIL_AVAILABLE:
        logger.warning(
            "psutil not installed — skipping memory monitoring for pid %s", pid
        )
        return peak_mb

    try:
        proc = psutil.Process(pid)
    except Exception as exc:
        logger.warning("cannot attach monitor to pid %s: %s", pid, exc)
        return peak_mb

    try:
        while True:
            try:
                if not proc.is_running():
                    break
                current = _rss_mb(proc)
            except psutil.NoSuchProcess:
                break
            except Exception as exc:
                logger.debug("memory poll failed for pid %s: %s", pid, exc)
                break

            if current > peak_mb:
                peak_mb = current
                _publish(peak_mb)

            if max_memory_mb is not None and peak_mb > max_memory_mb:
                logger.warning(
                    "pid %s exceeded memory limit (%.1f MB > %s MB) — killing",
                    pid,
                    peak_mb,
                    max_memory_mb,
                )
                if killed_event is not None:
                    killed_event.set()
                _kill_process(pid)
                break

            await asyncio.sleep(poll_interval)
    except asyncio.CancelledError:
        # Normal shutdown path: the subprocess finished first.
        raise

    return peak_mb
