"""WebSocket event payloads streamed to the client during a job.

Every event carries `job_id` so a single socket can multiplex jobs, and a
literal `type` discriminator so the client can switch on it without sniffing
fields. `AnyEvent` is the tagged union to validate an inbound frame against.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Annotated, Any, Awaitable, Callable, Literal, Optional, Union

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class BaseEvent(BaseModel):
    job_id: str
    emitted_at: datetime = Field(default_factory=_now)


# --------------------------------------------------------------------------- #
# Pipeline lifecycle
# --------------------------------------------------------------------------- #


class JobStartedEvent(BaseEvent):
    type: Literal["job_started"] = "job_started"
    dataset_name: str


class NodeStartedEvent(BaseEvent):
    type: Literal["node_started"] = "node_started"
    node: str
    attempt: int = 0


class NodeCompletedEvent(BaseEvent):
    type: Literal["node_completed"] = "node_completed"
    node: str
    attempt: int = 0
    duration_seconds: float = 0.0


class RetryEvent(BaseEvent):
    type: Literal["retry"] = "retry"
    attempt: int
    reason: str
    error_type: Optional[str] = None


class JobCompletedEvent(BaseEvent):
    type: Literal["job_completed"] = "job_completed"
    status: str
    cleaned_data_path: Optional[str] = None


class JobFailedEvent(BaseEvent):
    type: Literal["job_failed"] = "job_failed"
    reason: str
    error_type: Optional[str] = None


# --------------------------------------------------------------------------- #
# Report + cost
# --------------------------------------------------------------------------- #


class ReportProgressEvent(BaseEvent):
    type: Literal["report_progress"] = "report_progress"
    stage: Literal[
        "scorecard",
        "correlations",
        "outliers",
        "distributions",
        "narrative",
        "complete",
    ]
    message: str


class CostUpdateEvent(BaseEvent):
    type: Literal["cost_update"] = "cost_update"
    node: str
    cumulative_usd: float
    tokens_this_call: int


AnyEvent = Annotated[
    Union[
        JobStartedEvent,
        NodeStartedEvent,
        NodeCompletedEvent,
        RetryEvent,
        JobCompletedEvent,
        JobFailedEvent,
        ReportProgressEvent,
        CostUpdateEvent,
    ],
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------- #
# Emission
# --------------------------------------------------------------------------- #

#: Sink invoked for every emitted event. The API layer swaps in the real
#: WebSocket broadcaster at startup; until then events only reach the log.
EventSink = Callable[[BaseEvent], Any]

_sink: Optional[EventSink] = None


def set_event_sink(sink: Optional[EventSink]) -> None:
    """Install (or clear, with ``None``) the process-wide event sink."""
    global _sink
    _sink = sink


async def emit(event: BaseEvent) -> None:
    """Publish one event.

    Never raises: a broken socket must not take down a running pipeline, so a
    failing sink is logged and swallowed. Supports both sync and async sinks.
    """
    logger.debug("event %s: %s", getattr(event, "type", "?"), event.job_id)
    if _sink is None:
        return
    try:
        result = _sink(event)
        if isinstance(result, Awaitable):
            await result
    except Exception as exc:
        logger.warning("event sink failed for %s: %s", getattr(event, "type", "?"), exc)


async def emit_cost_update(
    job_id: str, node: str, cumulative_usd: float, tokens_this_call: int
) -> None:
    """Convenience wrapper — emitted after every LLM call."""
    await emit(
        CostUpdateEvent(
            job_id=job_id,
            node=node,
            cumulative_usd=round(cumulative_usd, 6),
            tokens_this_call=tokens_this_call,
        )
    )


async def emit_report_progress(job_id: str, stage: str, message: str) -> None:
    """Convenience wrapper — emitted at each report-generation stage."""
    await emit(
        ReportProgressEvent(job_id=job_id, stage=stage, message=message)  # type: ignore[arg-type]
    )
