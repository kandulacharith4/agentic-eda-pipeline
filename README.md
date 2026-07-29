# Agentic EDA Pipeline

An LLM-planned data-cleaning pipeline that **executes model-generated code without trusting it**.

Point it at a messy CSV. It profiles the data, asks Claude to plan a cleaning
strategy, generates Pandas code from that plan, runs the code in a sandboxed
subprocess with hard resource limits, validates the result, and — if validation
fails — feeds the errors back to the planner and tries again. After three failed
attempts it escalates to a human with a report explaining what to fix.

```bash
python -m backend.cli samples/customers.csv --offline --html
```

---

## Why this is interesting

Most "LLM writes code" demos call `exec()` on model output and hope. The hard
part isn't the prompt — it's everything around it:

| Concern | How it's handled |
|---|---|
| **Model-generated code is untrusted** | Three independent layers: allowlisted actions/methods, `repr()`-quoted data (never string-interpolated into source), and an AST visitor that runs *before* code touches disk |
| **A runaway job can take down the API** | Isolated subprocess with `RLIMIT_AS`/`CPU`/`NPROC`/`NOFILE`, wall-clock timeout, and a psutil RSS monitor |
| **Secrets must not leak into generated code** | The child process gets an allowlist-built environment — no `ANTHROPIC_*`, no `AWS_*`, no `DATABASE_URL` |
| **LLMs fail in varied ways** | Failures are classified (`timeout` / `memory` / `runtime` / `codegen`) and routed differently; safety violations are *never* retried |
| **Nobody wants a surprise API bill** | Every call is token-tracked and costed per node and per attempt, with a threshold warning in the report |
| **Dependencies break** | Missing `psutil`, Postgres, or an API key degrades gracefully instead of crashing |

## Architecture

```mermaid
flowchart LR
  P[profile] --> PL[planner]
  PL --> E[execute]
  E -->|success| V[validate]
  E -->|timeout / runtime / memory| PL
  E -->|safety violation| ESC[escalate]
  V -->|passed| R[report]
  V -->|failed, retries left| PL
  V -->|retries exhausted| ESC
```

Built on **LangGraph**, with routing decisions as plain functions so they're
unit-testable without constructing the graph.

| Node | Responsibility |
|---|---|
| `profile` | Column stats, null rates, skewness, outliers, bimodality. The planner never sees raw rows — only this profile |
| `planner` | Claude call with **forced tool use** so the response is schema-valid, never prose. Retry-aware: prior plan + exact failure are fed back |
| `execute` | Plan → Pandas source → AST safety gate → sandboxed subprocess → parquet |
| `validate` | Pandera schema + null-rate, row-loss, and zero-variance checks |
| `report` | Quality scorecard, correlations, residual outliers, distributions, cost, LLM narrative |
| `escalate` | Terminal path: what failed, what was tried, and what a human should do |

## The sandbox

The security model, strongest guarantee first:

1. **Separate process.** Generated code is never `exec()`-ed in the API process.
2. **Allowlisted semantics.** Every `action`/`method`/dtype is checked against a
   fixed table before codegen. This — not the AST check — is what stops a
   malicious plan.
3. **No interpolation of data into code.** Column names and values are emitted
   via `repr()`, so a column named `"); import os; os.system("id` becomes an
   inert string constant.
4. **Static analysis before disk.** An `ast.NodeVisitor` rejects disallowed
   imports, `eval`/`exec`/`__import__`/`compile`, and dunder attribute escapes
   like `().__class__.__bases__[0].__subclasses__()`.
5. **OS-level limits.** POSIX rlimits, plus a wall-clock timeout and an RSS
   monitor that work everywhere.

Verified with a real credential in the parent process:

```
parent env has ANTHROPIC_API_KEY : True
sandbox env keys                 : [APPDATA, COMSPEC, HOME, PATH, ...]
secret VALUES leaked             : NONE
AST gate on `import os`          : codegen - import of disallowed module 'os'
```

> **Honest scope:** this is defence-in-depth for *accidental and adversarial
> code generation*, not a hostile-multi-tenant boundary. Real isolation for
> untrusted third-party input needs a container or gVisor. The subprocess still
> shares a kernel and filesystem with the host.

## Quickstart

```bash
pip install -r backend/requirements.txt
```

Run with no API key — the deterministic planner applies the same policy rules:

```bash
python -m backend.cli samples/customers.csv --offline --html
```

Run with the real Claude planner:

```bash
ANTHROPIC_API_KEY=sk-... python -m backend.cli samples/customers.csv --html
```

Serve the REST API:

```bash
uvicorn backend.api.app:app --reload
```

`GET /jobs/{id}/report` · `/report/scorecard` · `/report/cost` ·
`/cleaned-data` (streamed parquet). Interactive docs at `/docs`.

## Sample output

Given a CSV with 26 nulls in `age`, 36 in `region`, a 100%-null column, a
constant column, three salary outliers, and 8 duplicate rows, the live planner
produced:

```
1. drop    signup_source  — distinct_count of 1 (all 'web'); constant column,
                            carries no information, fails the zero-variance check
2. drop    notes          — null_rate 1.0 (100% missing); entirely empty
3. dedup   *              — 8 duplicate rows; keeps 200, above the 104-row minimum
4. impute  age            — 12.5% null, skewness -0.13; median (54.5) is safe
5. impute  region         — 17.3% null, categorical; mode imputation
6. clip    salary         — skewness 8.0, max $1,000,000 vs median ~$59,215
```

Quality score **0.903 → 0.999**, 208 → 200 rows, null rate 21.6% → 0.0%, at a
cost of **$0.029** (4,659 tokens).

The HTML report renders this as a scannable page — see `--html`.

## Scaling to large datasets

Profiling and execution scale differently, and the split is deliberate:

- **Profiling is sublinear.** Above `--sample-rows` (default 200,000) the
  profiler takes a systematic sample, thinning chunks as they stream so peak
  memory stays near the sample budget no matter how large the file is. Row
  counts stay exact — every chunk is counted before rows are discarded — so the
  row-loss validation check remains valid. Counts are scaled to the full
  dataset; rates are not.
- **Execution is linear.** Cleaning always runs over *every* row in a
  subprocess, so nothing is silently cleaned on a subset. Memory there scales
  with file size: allow roughly 3x the parquet size in `EDA_SANDBOX_MEMORY_MB`.

Measured on a 2M-row, 97MB CSV:

| Mode | Rows scanned | Time | Peak memory | Null rate found |
|---|---|---|---|---|
| Sampled (200k) | 200,000 | 2.2s | **94 MB** | 0.1206 |
| Full load | 2,000,000 | 7.4s | 244 MB | 0.1198 |

Accurate to 0.07 percentage points at a third of the memory. Full pipeline on
that file: 4.4s execution, 293 MB peak, all 2,000,000 rows cleaned.

```bash
# Convert to parquet first — row counts come from metadata, no full scan
python -c "import pandas as pd; pd.read_csv('huge.csv').to_parquet('huge.parquet', index=False)"

EDA_SANDBOX_MEMORY_MB=8192 EDA_SANDBOX_TIMEOUT=1800 \
  python -m backend.cli huge.parquet --sample-rows 500000 --html
```

**Beyond ~50GB** the single-DataFrame executor is the wrong tool — that calls
for Polars, DuckDB, or chunked execution. The architecture supports swapping it
(codegen and the sandbox are separate concerns), but this repo does not do it.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Enables the LLM planner; without it the deterministic planner runs |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Planner and narrative model |
| `EDA_PROFILE_SAMPLE_ROWS` | `200000` | Profiling budget; `0` = always full scan |
| `EDA_SANDBOX_MEMORY_MB` | `512` | Subprocess memory ceiling |
| `EDA_SANDBOX_TIMEOUT` | `120` | Subprocess wall-clock ceiling (seconds) |
| `EDA_MAX_RETRIES` | `3` | Planner retries before escalating |
| `EDA_JOB_ROOT` | temp dir | Where job artefacts are written |
| `DATABASE_URL` | — | Postgres for logs and reports; degrades to stdout |

## Testing

```bash
python -m pytest backend -q          # 129 tests
python -m pytest backend -q -m integration   # + live LLM (needs a key, ~$0.03)
```

The suite runs green **with and without** an API key: the offline path is forced
explicitly in tests rather than depending on ambient environment, so a developer
with a key configured doesn't silently trigger billable runs.

Coverage worth noting:
- Sandbox escapes: `eval`, `exec`, `__import__`, `import os`, `subprocess`,
  `__subclasses__` walks, and aliasing (`f = eval; f(...)`)
- Executor contract: timeout kills the process, temp file deleted on *every*
  path, secrets stripped, output size capped, filenames never reused
- Planner: forced tool choice, invented columns stripped, 429 backoff,
  parse-failure classification, cost accrual across retries
- A real 5-row CSV through the entire report node, asserting JSON round-trip

## Bugs this process caught

Kept because "what broke and how you found it" is the interesting part:

- **Zero-variance deadlock.** The validator rejected constant columns but no
  planner rule removed one — so such a dataset could *never* pass. It burned all
  retries and escalated. Found by running a real CSV, not by a unit test.
- **Auth failure burned the retry budget.** `AsyncAnthropic()` constructs fine
  without credentials and fails at request time with an opaque `TypeError`,
  which the planner treated as retryable. Config-level problems can't be fixed
  by retrying; it now degrades to the offline planner immediately.
- **Truncated narrative.** A 400-token cap cut the summary mid-sentence. Raised,
  *and* a `stop_reason == "max_tokens"` check now prefers the complete templated
  fallback over a dangling clause.
- **Inferred schema over-constrained.** Auto-inferred schemas marked every raw
  column `required`, so legitimately dropping a 100%-null column failed
  validation. Inferred schemas are a dtype hint, not a presence contract.
- **`-s` broke parquet.** Interpreter isolation excluded the user site-packages
  where `pyarrow` lived. Dropped, with the tradeoff documented in-code.

## Layout

```
backend/
├── agent/
│   ├── graph.py          # LangGraph state machine + routing
│   ├── state.py          # AgentState
│   ├── config.py         # settings, model pricing, client factory
│   ├── db.py             # Postgres logging (degrades to stdout)
│   ├── nodes/            # profile · planner · execute · validate · report · escalate
│   └── sandbox/
│       ├── codegen.py    # plan → Pandas source + AST safety gate
│       ├── executor.py   # async sandboxed subprocess runner
│       └── monitor.py    # psutil RSS monitor
├── api/                  # FastAPI routes
├── shared/events.py      # WebSocket event payloads
├── cli.py                # terminal entry point
└── report_html.py        # standalone HTML report renderer
```

## Stack

Python 3.12 · LangGraph · Claude (Messages API, forced tool use) · Pandas ·
Pandera · Pydantic v2 · FastAPI · asyncpg · pytest


##Results
<img width="1920" height="1140" alt="image" src="https://github.com/user-attachments/assets/bfffe024-bf59-40a9-afdf-b2f8f2ad904e" />

<img width="1920" height="1140" alt="image" src="https://github.com/user-attachments/assets/cc8a8871-1f60-4f9a-92b7-29a2bfad991d" />

<img width="1920" height="1140" alt="image" src="https://github.com/user-attachments/assets/de6fffaf-a2dd-4664-94ae-044ac7c151e0" />

