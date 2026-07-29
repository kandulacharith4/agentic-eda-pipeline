"""Render an :class:`EDAReport` payload as a self-contained HTML page.

No external assets: fonts are system stacks and all CSS is inline, so the file
opens correctly from disk, from S3, or inside a CI artifact viewer with no
network access.

The page is an instrument, not a document — it is scanned, not read top to
bottom. So state is encoded in form (pills, severity stripes, coloured deltas)
as well as in number, and every digit is tabular so columns align.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# Severity thresholds for the per-column null-rate stripe.
_NULL_WARN = 0.05
_NULL_BAD = 0.20


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _num(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if abs(number) >= 10_000:
        return f"{number:,.0f}"
    return f"{number:.{digits}f}"


def _delta_class(before: float, after: float, lower_is_better: bool) -> str:
    if after == before:
        return "flat"
    improved = (after < before) if lower_is_better else (after > before)
    return "good" if improved else "bad"


def _severity(null_rate: float) -> str:
    if null_rate > _NULL_BAD:
        return "crit"
    if null_rate > _NULL_WARN:
        return "warn"
    return "ok"


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


def _metric(label: str, before: Any, after: Any, *, kind: str, lower_is_better: bool) -> str:
    """One card in the top metrics strip: before → after with a coloured delta."""
    fmt = _pct if kind == "pct" else (lambda v: f"{int(v):,}" if kind == "int" else _num(v, 3))
    try:
        cls = _delta_class(float(before), float(after), lower_is_better)
    except (TypeError, ValueError):
        cls = "flat"
    return f"""
      <div class="metric">
        <div class="metric-label">{_esc(label)}</div>
        <div class="metric-values">
          <span class="was">{_esc(fmt(before))}</span>
          <span class="arrow" aria-label="changes to">&rarr;</span>
          <span class="now {cls}">{_esc(fmt(after))}</span>
        </div>
      </div>"""


def _score_bar(before: float, after: float) -> str:
    return f"""
      <div class="score">
        <div class="score-head">
          <span class="score-label">Overall quality score</span>
          <span class="score-now">{after:.3f}<span class="score-delta"> ({after - before:+.3f})</span></span>
        </div>
        <div class="track" role="img"
             aria-label="Quality score improved from {before:.3f} to {after:.3f} out of 1">
          <div class="fill-before" style="width:{max(0.0, min(before, 1.0)) * 100:.1f}%"></div>
          <div class="fill-after" style="width:{max(0.0, min(after, 1.0)) * 100:.1f}%"></div>
        </div>
        <div class="track-scale"><span>0.0</span><span>was {before:.3f}</span><span>1.0</span></div>
      </div>"""


def _plan_section(plan: dict[str, Any]) -> str:
    steps = sorted(plan.get("steps") or [], key=lambda s: s.get("priority", 0))
    if not steps:
        body = '<p class="empty">No cleaning steps — the profile showed nothing worth changing.</p>'
    else:
        rows = "".join(
            f"""
            <li class="step">
              <div class="step-head">
                <span class="step-n">{_esc(step.get('priority', i))}</span>
                <span class="tag tag-{_esc(step.get('action', ''))}">{_esc(step.get('action', ''))}</span>
                <code class="col">{_esc(step.get('column', ''))}</code>
                <span class="via">via</span>
                <code class="method">{_esc(step.get('method', ''))}</code>
                {f'<code class="value">{_esc(step.get("value"))}</code>' if step.get("value") else ''}
              </div>
              <p class="rationale">{_esc(step.get('rationale', ''))}</p>
            </li>"""
            for i, step in enumerate(steps, start=1)
        )
        body = f'<ol class="steps">{rows}</ol>'

    warnings = plan.get("warnings") or []
    if warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in warnings)
        body += f'<div class="warnings"><div class="warnings-label">Planner caveats</div><ul>{items}</ul></div>'
    return body


def _columns_table(columns: list[dict[str, Any]]) -> str:
    rows = []
    for col in columns:
        before = float(col.get("null_rate_before", 0) or 0)
        after = float(col.get("null_rate_after", 0) or 0)
        dropped = col.get("dtype_after") in {"—", "-", None, ""}
        rows.append(f"""
          <tr class="{'dropped' if dropped else ''}">
            <td><span class="stripe {_severity(before)}"></span><code>{_esc(col.get('column'))}</code></td>
            <td class="mono dim">{_esc(col.get('dtype_before'))}</td>
            <td class="mono">{_esc(col.get('dtype_after'))}</td>
            <td class="mono num">{_pct(before)}</td>
            <td class="mono num {_delta_class(before, after, True)}">{_pct(after)}</td>
            <td class="summary">{_esc(col.get('modification_summary'))}</td>
          </tr>""")
    return f"""
      <div class="scroll">
        <table>
          <thead>
            <tr><th>Column</th><th>Type before</th><th>after</th>
                <th class="num">Null before</th><th class="num">after</th><th>What changed</th></tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>"""


def _correlations(summary: dict[str, Any]) -> str:
    pairs = summary.get("pairs") or []
    note = f'<p class="note">{_esc(summary.get("note", ""))}</p>'
    if not pairs:
        return note
    rows = "".join(f"""
        <tr>
          <td><code>{_esc(p.get('col_a'))}</code> <span class="dim">~</span> <code>{_esc(p.get('col_b'))}</code></td>
          <td class="mono num">{float(p.get('pearson_r', 0)):+.3f}</td>
          <td><span class="pill pill-{_esc(p.get('strength'))}">{_esc(p.get('strength'))}</span></td>
        </tr>""" for p in pairs[:10])
    return note + f'<div class="scroll"><table class="compact"><tbody>{rows}</tbody></table></div>'


def _outliers(summary: dict[str, Any]) -> str:
    cols = summary.get("columns") or []
    note = f'<p class="note">{_esc(summary.get("recommendation", ""))}</p>'
    if not cols:
        return note
    rows = "".join(f"""
        <tr>
          <td><code>{_esc(c.get('column'))}</code></td>
          <td class="mono num">{int(c.get('outlier_count', 0))}</td>
          <td class="mono num">{_pct(c.get('outlier_rate'))}</td>
          <td><span class="pill pill-method">{_esc(c.get('method'))}</span></td>
        </tr>""" for c in cols[:10])
    return note + f"""
      <div class="scroll"><table class="compact">
        <thead><tr><th>Column</th><th class="num">Count</th><th class="num">Rate</th><th>Method</th></tr></thead>
        <tbody>{rows}</tbody></table></div>"""


def _distributions(dists: list[dict[str, Any]]) -> str:
    rows = []
    for d in dists:
        if d.get("mean") is not None:
            detail = (f'<span class="mono">μ {_num(d.get("mean"))}</span>'
                      f'<span class="mono dim">p25 {_num(d.get("p25"))}</span>'
                      f'<span class="mono dim">p75 {_num(d.get("p75"))}</span>')
            shape = d.get("distribution_shape") or "unknown"
        else:
            top = (d.get("top_values") or [{}])[0]
            detail = (f'<span class="mono">top {_esc(top.get("value", "—"))}</span>'
                      f'<span class="mono dim">{_pct(top.get("pct", 0), 0)}</span>') if top else ""
            shape = "categorical"
        rows.append(f"""
          <tr>
            <td><code>{_esc(d.get('column'))}</code></td>
            <td><span class="pill pill-shape">{_esc(shape)}</span></td>
            <td class="detail">{detail}</td>
          </tr>""")
    return f'<div class="scroll"><table class="compact"><tbody>{"".join(rows)}</tbody></table></div>'


def _cost(cost: dict[str, Any]) -> str:
    by_node = cost.get("cost_by_node") or {}
    chips = "".join(
        f'<span class="chip"><span class="chip-k">{_esc(k)}</span>'
        f'<span class="chip-v mono">${float(v):.6f}</span></span>'
        for k, v in by_node.items()
    ) or '<span class="chip"><span class="chip-k">no LLM calls</span></span>'
    total = float(cost.get("total_estimated_usd", 0) or 0)
    return f"""
      <div class="cost-head">
        <div class="cost-total mono">${total:.6f}</div>
        <div class="cost-tokens mono dim">{int(cost.get('total_tokens', 0)):,} tokens
          ({int(cost.get('total_input_tokens', 0)):,} in / {int(cost.get('total_output_tokens', 0)):,} out)</div>
      </div>
      <div class="chips">{chips}</div>
      <p class="note small">{_esc(cost.get('note', ''))}</p>"""


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

_CSS = """
:root{
  --bg:#F4F6F7; --surface:#FFFFFF; --surface-2:#FAFBFB; --line:#DDE3E6;
  --ink:#14181B; --ink-2:#4A555E; --dim:#78858F;
  --accent:#0F766E; --accent-soft:#0F766E1A;
  --good:#15803D; --warn:#B45309; --crit:#B91C1C;
  --good-soft:#15803D14; --warn-soft:#B4530914; --crit-soft:#B91C1C14;
  --radius:10px;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace;
}
@media (prefers-color-scheme:dark){
  :root{
    --bg:#0D1012; --surface:#15191C; --surface-2:#1A1F23; --line:#272E33;
    --ink:#E7EBEE; --ink-2:#AEB9C2; --dim:#7C8A94;
    --accent:#2DD4BF; --accent-soft:#2DD4BF1F;
    --good:#4ADE80; --warn:#FBBF24; --crit:#F87171;
    --good-soft:#4ADE8016; --warn-soft:#FBBF2416; --crit-soft:#F8717116;
  }
}
:root[data-theme="dark"]{
  --bg:#0D1012; --surface:#15191C; --surface-2:#1A1F23; --line:#272E33;
  --ink:#E7EBEE; --ink-2:#AEB9C2; --dim:#7C8A94;
  --accent:#2DD4BF; --accent-soft:#2DD4BF1F;
  --good:#4ADE80; --warn:#FBBF24; --crit:#F87171;
  --good-soft:#4ADE8016; --warn-soft:#FBBF2416; --crit-soft:#F8717116;
}
:root[data-theme="light"]{
  --bg:#F4F6F7; --surface:#FFFFFF; --surface-2:#FAFBFB; --line:#DDE3E6;
  --ink:#14181B; --ink-2:#4A555E; --dim:#78858F;
  --accent:#0F766E; --accent-soft:#0F766E1A;
  --good:#15803D; --warn:#B45309; --crit:#B91C1C;
  --good-soft:#15803D14; --warn-soft:#B4530914; --crit-soft:#B91C1C14;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);
  font-size:15px;line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:1180px;margin:0 auto;padding:32px 20px 72px;display:flex;flex-direction:column;gap:20px}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.num{text-align:right}
.dim{color:var(--dim)}
code{font-family:var(--mono);font-size:.92em}

header{display:flex;flex-wrap:wrap;gap:16px;align-items:baseline;justify-content:space-between;
  padding-bottom:18px;border-bottom:1px solid var(--line)}
.eyebrow{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);
  font-weight:650;margin:0 0 6px}
h1{margin:0;font-size:27px;line-height:1.2;letter-spacing:-.02em;text-wrap:balance;font-weight:640}
.meta{color:var(--dim);font-size:13px;margin-top:6px}
.status{display:inline-flex;align-items:center;gap:7px;padding:6px 13px;border-radius:999px;
  font-size:12.5px;font-weight:600;border:1px solid}
.status.completed{color:var(--good);background:var(--good-soft);border-color:var(--good)}
.status.completed_with_warnings{color:var(--warn);background:var(--warn-soft);border-color:var(--warn)}
.status .dot{width:7px;height:7px;border-radius:50%;background:currentColor}

.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:20px}
.card h2{margin:0 0 14px;font-size:12px;letter-spacing:.12em;text-transform:uppercase;
  color:var(--dim);font-weight:650}

.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;
  background:var(--line);border:1px solid var(--line);border-radius:var(--radius);overflow:hidden}
.metric{background:var(--surface);padding:14px 16px}
.metric-label{font-size:11.5px;color:var(--dim);letter-spacing:.05em;text-transform:uppercase;
  font-weight:600;margin-bottom:7px}
.metric-values{display:flex;align-items:baseline;gap:7px;font-family:var(--mono);
  font-variant-numeric:tabular-nums;font-size:15px}
.metric-values .was{color:var(--dim)}
.metric-values .arrow{color:var(--dim);font-size:12px}
.metric-values .now{font-weight:650;font-size:17px}
.now.good{color:var(--good)} .now.bad{color:var(--crit)} .now.flat{color:var(--ink)}

.score-head{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:11px}
.score-label{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim);font-weight:650}
.score-now{font-family:var(--mono);font-size:24px;font-weight:660;font-variant-numeric:tabular-nums}
.score-delta{color:var(--good);font-size:14px;font-weight:600}
.track{position:relative;height:9px;background:var(--surface-2);border:1px solid var(--line);
  border-radius:999px;overflow:hidden}
.fill-before{position:absolute;inset-block:0;left:0;background:var(--line)}
.fill-after{position:absolute;inset-block:0;left:0;background:var(--accent);border-radius:999px}
.track-scale{display:flex;justify-content:space-between;font-size:11px;color:var(--dim);
  margin-top:5px;font-family:var(--mono)}

.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:20px;align-items:start}
.col-stack{display:flex;flex-direction:column;gap:20px;min-width:0}
@media (max-width:900px){.grid{grid-template-columns:1fr}}

.steps{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:13px}
.step{border-left:2px solid var(--accent);padding-left:13px}
.step-head{display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin-bottom:3px}
.step-n{font-family:var(--mono);font-size:11px;color:var(--dim);min-width:14px}
.tag{font-family:var(--mono);font-size:11px;padding:2px 7px;border-radius:5px;font-weight:600;
  background:var(--accent-soft);color:var(--accent);letter-spacing:.02em}
.tag-drop{background:var(--crit-soft);color:var(--crit)}
.tag-dedup{background:var(--warn-soft);color:var(--warn)}
.step-head .col{font-weight:650}
.via{color:var(--dim);font-size:12px}
.method,.value{color:var(--ink-2);background:var(--surface-2);padding:1px 6px;border-radius:4px;
  border:1px solid var(--line)}
.rationale{margin:0;font-size:13.5px;color:var(--ink-2);max-width:68ch}

.warnings{margin-top:16px;padding:12px 14px;border-radius:8px;background:var(--warn-soft);
  border:1px solid var(--warn)}
.warnings-label{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--warn);
  font-weight:650;margin-bottom:6px}
.warnings ul{margin:0;padding-left:17px;font-size:13px;color:var(--ink-2)}
.warnings li{margin:3px 0}

.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{text-align:left;font-size:11px;letter-spacing:.07em;text-transform:uppercase;color:var(--dim);
  font-weight:650;padding:0 10px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th.num{text-align:right}
td{padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
tbody tr:last-child td{border-bottom:none}
table.compact td,table.compact th{padding:6px 9px}
td.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
td.good{color:var(--good);font-weight:600} td.bad{color:var(--crit);font-weight:600}
td.summary{color:var(--ink-2);font-size:13px}
tr.dropped code{text-decoration:line-through;text-decoration-color:var(--dim);opacity:.75}
.stripe{display:inline-block;width:3px;height:12px;border-radius:2px;margin-right:7px;
  vertical-align:-1px;background:var(--good)}
.stripe.warn{background:var(--warn)} .stripe.crit{background:var(--crit)}

.pill{font-size:11px;padding:2px 8px;border-radius:999px;font-weight:600;border:1px solid var(--line);
  background:var(--surface-2);color:var(--ink-2);white-space:nowrap}
.pill-strong{color:var(--crit);border-color:var(--crit);background:var(--crit-soft)}
.pill-moderate{color:var(--warn);border-color:var(--warn);background:var(--warn-soft)}

.detail{display:flex;gap:11px;flex-wrap:wrap;font-size:12.5px}
.note{margin:0 0 11px;font-size:13.5px;color:var(--ink-2);max-width:68ch}
.note.small{font-size:12px;margin:11px 0 0;color:var(--dim)}
.empty{margin:0;color:var(--dim);font-size:13.5px}

.cost-head{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.cost-total{font-size:26px;font-weight:660;color:var(--accent)}
.cost-tokens{font-size:12.5px}
.chips{display:flex;flex-wrap:wrap;gap:7px}
.chip{display:inline-flex;align-items:center;gap:7px;padding:4px 10px;border-radius:6px;
  background:var(--surface-2);border:1px solid var(--line);font-size:12px}
.chip-k{color:var(--dim)} .chip-v{font-weight:600}

.summary-prose p{margin:0 0 11px;font-size:14.5px;line-height:1.68;color:var(--ink-2);max-width:72ch}
.summary-prose p:last-child{margin-bottom:0}

footer{color:var(--dim);font-size:12px;padding-top:16px;border-top:1px solid var(--line);
  display:flex;flex-wrap:wrap;gap:14px;justify-content:space-between}
footer code{color:var(--ink-2)}
"""


def render_html(report: dict[str, Any]) -> str:
    """Render a report payload (the dict form of :class:`EDAReport`) as HTML."""
    card = report.get("quality_scorecard") or {}
    cost = report.get("cost_report") or {}
    status = str(report.get("status", "completed"))
    status_text = "Completed" if status == "completed" else "Completed with warnings"

    generated = report.get("generated_at", "")
    try:
        generated = datetime.fromisoformat(str(generated).replace("Z", "+00:00")).strftime(
            "%d %b %Y, %H:%M UTC"
        )
    except (TypeError, ValueError):
        pass

    metrics = "".join([
        _metric("Rows", card.get("rows_before", 0), card.get("rows_after", 0),
                kind="int", lower_is_better=False),
        _metric("Columns", card.get("columns_before", 0), card.get("columns_after", 0),
                kind="int", lower_is_better=False),
        _metric("Null rate", card.get("null_rate_before", 0), card.get("null_rate_after", 0),
                kind="pct", lower_is_better=True),
        _metric("Duplicate rate", card.get("duplicate_rate_before", 0),
                card.get("duplicate_rate_after", 0), kind="pct", lower_is_better=True),
    ])

    paragraphs = "".join(
        f"<p>{_esc(p.strip())}</p>"
        for p in str(report.get("executive_summary", "")).split("\n") if p.strip()
    )

    return f"""<div class="wrap">
  <header>
    <div>
      <p class="eyebrow">Automated EDA pipeline</p>
      <h1>{_esc(report.get('dataset_name', 'Dataset'))}</h1>
      <div class="meta mono">job {_esc(report.get('job_id', ''))} &middot; {_esc(generated)}
        &middot; {int(card.get('cleaning_steps_applied', 0))} steps
        &middot; {int(card.get('retries_needed', 0))} retries
        &middot; {int(report.get('plan_attempts', 1))} plan(s)</div>
    </div>
    <span class="status {_esc(status)}"><span class="dot"></span>{_esc(status_text)}</span>
  </header>

  <div class="strip">{metrics}</div>

  <div class="card">{_score_bar(
      float(card.get('overall_score_before', 0) or 0),
      float(card.get('overall_score_after', 0) or 0))}</div>

  <div class="card summary-prose">
    <h2>Executive summary</h2>
    {paragraphs or '<p class="empty">No summary was generated.</p>'}
  </div>

  <div class="grid">
    <div class="col-stack">
      <section class="card">
        <h2>Cleaning plan</h2>
        {_plan_section(report.get('cleaning_plan') or {})}
      </section>
      <section class="card">
        <h2>Columns</h2>
        {_columns_table(card.get('columns') or [])}
      </section>
    </div>
    <div class="col-stack">
      <section class="card">
        <h2>Correlations</h2>
        {_correlations(report.get('correlation_summary') or {})}
      </section>
      <section class="card">
        <h2>Residual outliers</h2>
        {_outliers(report.get('outlier_summary') or {})}
      </section>
      <section class="card">
        <h2>Distributions</h2>
        {_distributions(report.get('distributions') or [])}
      </section>
      <section class="card">
        <h2>LLM cost</h2>
        {_cost(cost)}
      </section>
    </div>
  </div>

  <footer>
    <span>Cleaned data: <code>{_esc(report.get('cleaned_data_path', ''))}</code></span>
    <span>Model: <code>{_esc(cost.get('model_used', 'n/a'))}</code></span>
  </footer>
</div>"""


def render_page(report: dict[str, Any]) -> str:
    """Wrap :func:`render_html` in a full standalone HTML document."""
    title = f"EDA Report — {report.get('dataset_name', 'dataset')}"
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n"
        "</head>\n<body>\n" + render_html(report) + "\n</body>\n</html>\n"
    )


def write_report_html(report: dict[str, Any], destination: str | Path) -> Path:
    """Write the standalone page to ``destination`` and return the path."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_page(report), encoding="utf-8")
    return path


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m backend.report_html report.json [out.html]``"""
    import sys

    args = list(argv if argv is not None else sys.argv[1:])
    if not args:
        print("usage: python -m backend.report_html <report.json> [out.html]", file=sys.stderr)
        return 2
    source = Path(args[0])
    target = Path(args[1]) if len(args) > 1 else source.with_suffix(".html")
    payload = json.loads(source.read_text(encoding="utf-8"))
    print(write_report_html(payload, target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
