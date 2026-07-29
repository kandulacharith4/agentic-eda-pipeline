"""Command-line entry point: run a dataset through the pipeline and show the report.

    python -m backend.cli data.csv
    python -m backend.cli data.csv --offline        # no LLM, deterministic planner
    python -m backend.cli data.csv --json           # full report as JSON
    python -m backend.cli data.csv --out ./results  # keep artefacts somewhere
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from .agent.config import get_settings
from .agent.graph import run_pipeline


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m backend.cli",
        description="Profile, clean, validate and report on a CSV or parquet dataset.",
    )
    parser.add_argument("dataset", help="Path to the input .csv or .parquet file")
    parser.add_argument("--job-id", default=None, help="Job id (default: random)")
    parser.add_argument(
        "--out", default=None,
        help="Directory for artefacts (default: a temp dir under the job root)",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Skip all LLM calls and use the deterministic planner",
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="Print the full report as JSON instead of the human summary",
    )
    parser.add_argument(
        "--max-null-rate", type=float, default=None,
        help="Validation threshold for per-column null rate (default 0.05)",
    )
    parser.add_argument(
        "--sample-rows", type=int, default=None, metavar="N",
        help=("Rows to scan when profiling large files (default 200000; "
              "0 profiles the full dataset). Cleaning always runs on all rows."),
    )
    parser.add_argument(
        "--html", nargs="?", const=True, default=None,
        help="Also write a standalone HTML report (optionally to a given path)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Show pipeline log output"
    )
    return parser.parse_args(argv)


def _fmt(value: Any, spec: str = ".3f") -> str:
    return format(value, spec) if isinstance(value, (int, float)) else str(value)


def print_report(report: Any, profile: dict | None = None) -> None:
    """Render the report as a readable terminal summary."""
    card = report.quality_scorecard
    line = "-" * 72

    print(f"\n{line}\n  EDA REPORT — {report.dataset_name}  [{report.status}]\n{line}")

    # Statistics from a sample are estimates; say so rather than letting the
    # reader assume every number was measured over the full dataset.
    if profile and profile.get("sampled"):
        print(f"\nNOTE  {profile.get('sampling_note', 'Profiled from a sample.')}")

    print("\nQUALITY")
    print(f"  score            {_fmt(card.overall_score_before)} -> "
          f"{_fmt(card.overall_score_after)}  ({card.score_improvement:+.3f})")
    print(f"  rows             {card.rows_before} -> {card.rows_after} "
          f"({card.rows_removed} removed)")
    print(f"  columns          {card.columns_before} -> {card.columns_after}")
    print(f"  null rate        {_fmt(card.null_rate_before)} -> {_fmt(card.null_rate_after)}")
    print(f"  duplicate rate   {_fmt(card.duplicate_rate_before)} -> "
          f"{_fmt(card.duplicate_rate_after)}")
    print(f"  steps applied    {card.cleaning_steps_applied} "
          f"(retries: {card.retries_needed}, plans tried: {report.plan_attempts})")

    print("\nCLEANING PLAN")
    if not report.cleaning_plan.steps:
        print("  (no steps — the profile showed nothing worth cleaning)")
    for step in report.cleaning_plan.ordered_steps():
        value = f" value={step.value!r}" if step.value else ""
        print(f"  {step.priority}. {step.action:7s} {step.column:<14s} "
              f"via {step.method}{value}")
        print(f"     {step.rationale}")
    for warning in report.cleaning_plan.warnings:
        print(f"  ! {warning}")

    print("\nCOLUMNS")
    for col in card.columns:
        flag = "*" if col.was_modified else " "
        print(f" {flag} {col.column:<16s} {col.dtype_before:>9s} -> {col.dtype_after:<9s}"
              f"  null {col.null_rate_before:.2f} -> {col.null_rate_after:.2f}"
              f"  {col.modification_summary}")

    print("\nCORRELATIONS")
    print(f"  {report.correlation_summary.note}")
    for pair in report.correlation_summary.pairs[:5]:
        print(f"  {pair.col_a} ~ {pair.col_b}: r={pair.pearson_r:+.3f} "
              f"({pair.strength}, {pair.direction})")

    print("\nOUTLIERS")
    print(f"  {report.outlier_summary.recommendation}")
    for col in report.outlier_summary.columns[:5]:
        print(f"  {col.column}: {col.outlier_count} ({col.outlier_rate:.1%}) "
              f"by {col.method}, bounds [{col.lower_bound}, {col.upper_bound}]")

    print("\nDISTRIBUTIONS")
    for dist in report.distributions:
        if dist.mean is not None:
            print(f"  {dist.column:<16s} {dist.dtype:<10s} {dist.distribution_shape or '':<13s}"
                  f" mean={dist.mean:.2f} p25={dist.p25:.2f} p75={dist.p75:.2f}")
        else:
            top = dist.top_values[0] if dist.top_values else None
            top_text = f"top={top['value']!r} ({top['pct']:.0%})" if top else "no values"
            print(f"  {dist.column:<16s} {dist.dtype:<10s} {'categorical':<13s} {top_text}")

    cost = report.cost_report
    print("\nCOST")
    print(f"  {cost.total_tokens} tokens "
          f"({cost.total_input_tokens} in / {cost.total_output_tokens} out) "
          f"= ${cost.total_estimated_usd:.6f}")
    if cost.cost_by_node:
        print(f"  by node: {cost.cost_by_node}")
    print(f"  {cost.note}")

    print("\nSUMMARY")
    for paragraph in report.executive_summary.split("\n"):
        if paragraph.strip():
            print(f"  {paragraph.strip()}")

    print(f"\nARTEFACTS\n  cleaned data : {report.cleaned_data_path}")


def print_failure(state: dict) -> None:
    """Render the escalation report when the pipeline gives up."""
    report = state.get("report") or {}
    print("\n" + "-" * 72)
    print(f"  JOB ESCALATED — {report.get('reason', state.get('escalation_reason'))}")
    print("-" * 72)
    print(f"\n  attempts    : {report.get('attempts')} / {report.get('max_retries')}")
    print(f"  error type  : {report.get('execution_error_type')}")
    print(f"\n  what to do  : {report.get('remediation', '')}")
    for error in report.get("validation_errors") or []:
        print(f"    - {error}")
    stderr = (report.get("stderr") or "").strip()
    if stderr:
        print(f"\n  stderr tail :\n{stderr[-1500:]}")


async def _run(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset).expanduser().resolve()
    if not dataset.exists():
        print(f"error: no such file: {dataset}", file=sys.stderr)
        return 2

    job_id = args.job_id or f"cli-{uuid.uuid4().hex[:8]}"
    settings = get_settings()
    if args.out:
        settings.job_root = Path(args.out).expanduser().resolve()

    overrides: dict[str, Any] = {"dataset_name": dataset.name}
    if args.max_null_rate is not None:
        overrides["max_null_rate"] = args.max_null_rate
    if args.sample_rows is not None:
        overrides["profile_sample_rows"] = args.sample_rows

    print(f"running job {job_id} on {dataset.name} ...", file=sys.stderr)

    # The DB is optional for a CLI run; patch it out so a missing DATABASE_URL
    # doesn't produce a wall of connection warnings.
    patches = [
        patch("backend.agent.nodes.report.save_report", AsyncMock(return_value=False)),
    ]
    if args.offline:
        patches += [
            patch("backend.agent.nodes.planner.get_anthropic_client", return_value=None),
            patch("backend.agent.nodes.report.get_anthropic_client", return_value=None),
        ]

    for active in patches:
        active.start()
    try:
        state = await run_pipeline(job_id, str(dataset), **overrides)
    finally:
        for active in patches:
            active.stop()

    if state.get("escalated"):
        if args.as_json:
            print(json.dumps(state.get("report") or {}, indent=2, default=str))
        else:
            print_failure(state)
        return 1

    report = state["report"]
    if args.as_json:
        print(json.dumps(report.model_dump(mode="json"), indent=2, default=str))
    else:
        print_report(report, state.get('profile'))
        print(f"  full report  : {settings.report_path(job_id)}")

    if args.html:
        from .report_html import write_report_html

        target = (Path(args.html) if isinstance(args.html, str)
                  else settings.job_dir(job_id) / "report.html")
        written = write_report_html(report.model_dump(mode="json"), target)
        if not args.as_json:
            print(f"  html report  : {written}")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
