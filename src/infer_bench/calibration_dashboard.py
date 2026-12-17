"""Offline zero-dependency HTML/SVG dashboard renderer for CalibrationReport (V8C)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from infer_bench.schemas import (
    CalibrationReport,
    ParityReport,
    ParityStepComparison,
    SimSummarySnapshot,
    TraceProvenance,
)

_REQUIRED_NONEMPTY = (
    "base_profile",
    "calibrated_profile_id",
    "measured_source",
    "simulated_source",
    "ts_profile_snippet",
)
_REQUIRED_MAPPINGS = (
    "before_parity",
    "after_parity",
    "before_score",
    "after_score",
    "provenance",
    "base_cost",
    "calibrated_cost",
)
_REQUIRED_LISTS = ("fit_concurrencies", "holdout_concurrencies")

_COLOR_MEASURED = "#38bdf8"
_COLOR_BEFORE = "#fbbf24"
_COLOR_AFTER = "#34d399"
_COLOR_HOLDOUT = "#f472b6"

_FONT_STACK = (
    'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
)

_CSS = f"""
:root {{
  --bg: #0b1220;
  --panel: #111a2e;
  --border: #1e293b;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --dim: #64748b;
  --good-bg: #14532d;
  --good-fg: #86efac;
  --bad-bg: #7f1d1d;
  --bad-fg: #fca5a5;
  --measured-bg: #0c4a6e;
  --measured-fg: #7dd3fc;
  --sim-bg: #4c1d95;
  --sim-fg: #ddd6fe;
  --fit-bg: #164e63;
  --fit-fg: #67e8f9;
  --holdout-bg: #831843;
  --holdout-fg: #f9a8d4;
  --before-bg: #78350f;
  --before-fg: #fcd34d;
  --after-bg: #14532d;
  --after-fg: #86efac;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{
  background: var(--bg);
  color: var(--text);
  font-family: {_FONT_STACK};
  line-height: 1.5;
  font-size: 14px;
}}
.page {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 40px; }}
header.page-header {{ margin-bottom: 22px; }}
.eyebrow {{
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 11px;
  color: var(--dim);
}}
header.page-header h1 {{
  margin: 6px 0 10px;
  font-size: 24px;
  line-height: 1.25;
  word-break: break-word;
}}
.meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  color: var(--muted);
  font-size: 12px;
  align-items: center;
}}
.meta strong {{ color: var(--text); font-weight: 600; margin-right: 4px; }}
.source-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
main {{ display: flex; flex-direction: column; gap: 16px; }}
.card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
}}
.card h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 600; }}
.kpis {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
  gap: 12px;
}}
.kpi {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
}}
.kpi-label {{
  font-size: 11px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}}
.kpi-value {{
  font-size: 19px;
  font-weight: 650;
  margin-top: 4px;
  font-variant-numeric: tabular-nums;
  word-break: break-word;
}}
.kpi-hint {{ font-size: 11px; color: var(--dim); margin-top: 2px; }}
.kpi.good {{ border-color: #166534; }}
.kpi.danger {{ border-color: #991b1b; }}
.charts {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 14px;
}}
.chart {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
svg text {{ font-family: {_FONT_STACK}; }}
.badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
}}
.badge.pass {{ background: var(--good-bg); color: var(--good-fg); }}
.badge.fail {{ background: var(--bad-bg); color: var(--bad-fg); }}
.badge.measured {{ background: var(--measured-bg); color: var(--measured-fg); }}
.badge.simulated {{ background: var(--sim-bg); color: var(--sim-fg); }}
.badge.fit {{ background: var(--fit-bg); color: var(--fit-fg); }}
.badge.holdout {{ background: var(--holdout-bg); color: var(--holdout-fg); }}
.badge.before {{ background: var(--before-bg); color: var(--before-fg); }}
.badge.after {{ background: var(--after-bg); color: var(--after-fg); }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{
  padding: 8px 10px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}}
th {{
  color: var(--muted);
  font-weight: 600;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  white-space: nowrap;
}}
.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
tbody tr:last-child td {{ border-bottom: none; }}
.muted {{ color: var(--dim); }}
.failures {{ margin: 0; padding-left: 18px; }}
.failures li {{ margin: 4px 0; word-break: break-word; }}
.notes {{ margin: 0; padding-left: 18px; color: var(--muted); }}
.notes li {{ margin: 4px 0; word-break: break-word; }}
code {{
  background: #0f172a;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 1px 5px;
  font-size: 12px;
  word-break: break-all;
}}
pre.code {{
  margin: 0;
  background: #0f172a;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
  overflow-x: auto;
  font-size: 12px;
  line-height: 1.5;
  white-space: pre;
}}
pre.code code {{ border: none; padding: 0; background: transparent; word-break: normal; }}
footer {{ margin-top: 26px; color: var(--dim); font-size: 11px; text-align: center; }}
""".strip()


# --------------------------------------------------------------------------- helpers


def _redact_text(value: Any, api_key: str | None) -> str:
    text = str(value)
    if api_key:
        text = text.replace(api_key, "***")
    return text


def _esc(value: Any, api_key: str | None = None) -> str:
    """Redact a non-empty API key first, then HTML-escape with quote=True."""
    return html.escape(_redact_text(value, api_key), quote=True)


def _redact_document(document: str, api_key: str | None) -> str:
    if not api_key:
        return document
    redacted = document.replace(api_key, "***")
    escaped = html.escape(api_key, quote=True)
    if escaped != api_key:
        redacted = redacted.replace(escaped, "***")
    return redacted


def _fmt_float(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(numeric):
        return "-"
    return f"{numeric:.{digits}f}"


def _fmt_signed_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:+.2f}%"


def _fmt_bool(value: bool | None) -> str:
    if value is None:
        return "-"
    return "true" if value else "false"


def _badge(passed: bool) -> str:
    label = "PASS" if passed else "FAIL"
    cls = "pass" if passed else "fail"
    return f'<span class="badge {cls}">{label}</span>'


def _source_badge(label: str, detail: str, cls: str, api_key: str | None) -> str:
    return (
        f'<span class="badge {cls}">{_esc(label, api_key)}</span> '
        f'<span class="muted">{_esc(detail, api_key)}</span>'
    )


def _role_badge(concurrency: int, fit: set[int], holdout: set[int]) -> str:
    in_fit = concurrency in fit
    in_holdout = concurrency in holdout
    if in_fit and in_holdout:
        return '<span class="badge fit">Fit / Holdout</span>'
    if in_holdout:
        return '<span class="badge holdout">Holdout</span>'
    if in_fit:
        return '<span class="badge fit">Fit</span>'
    return '<span class="muted">-</span>'


def _kpi_card(
    label: str,
    value: str,
    *,
    hint: str | None = None,
    tone: str = "",
    api_key: str | None = None,
) -> str:
    cls = f"kpi {tone}".strip()
    hint_html = f'<div class="kpi-hint">{_esc(hint, api_key)}</div>' if hint else ""
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{_esc(label, api_key)}</div>'
        f'<div class="kpi-value">{_esc(value, api_key)}</div>'
        f"{hint_html}"
        f"</div>"
    )


def _kpi_grid(cards: list[str]) -> str:
    return f'<div class="kpis">{"".join(cards)}</div>'


def _section(title: str, content: str, api_key: str | None = None) -> str:
    return f'<section class="card"><h2>{_esc(title, api_key)}</h2>{content}</section>'


def _table(
    headers: list[str],
    rows: list[list[str]],
    *,
    numeric_columns: set[int] | None = None,
    api_key: str | None = None,
) -> str:
    numeric = numeric_columns or set()
    head_cells = []
    for index, header in enumerate(headers):
        cls = ' class="num"' if index in numeric else ""
        head_cells.append(f"<th{cls}>{_esc(header, api_key)}</th>")
    body_rows = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            cls = ' class="num"' if index in numeric else ""
            cells.append(f"<td{cls}>{cell}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + "".join(head_cells)
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table></div>"
    )


def _snapshot(step: ParityStepComparison | None) -> SimSummarySnapshot | None:
    if step is None:
        return None
    if step.simulated_cb is not None:
        return step.simulated_cb
    return step.simulated_fcfs


def _snapshot_value(snapshot: SimSummarySnapshot | None, attr: str) -> float | None:
    if snapshot is None:
        return None
    value = getattr(snapshot, attr, None)
    if value is None or isinstance(value, bool):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _first_not_none(*values: float | None) -> float | None:
    for value in values:
        if value is not None and math.isfinite(value):
            return float(value)
    return None


# --------------------------------------------------------------------------- SVG charts


def _grouped_bar_chart_svg(
    *,
    chart_title: str,
    categories: list[str],
    groups: list[tuple[str, str]],
    values: dict[tuple[str, str], float | None],
    width: int = 760,
    height: int = 320,
    api_key: str | None = None,
) -> str:
    left, right, bottom = 64, 24, 54
    plot_w = width - left - right
    legend_y = 34
    top = 34 + 18
    plot_h = max(height - top - bottom, 80)

    finite_values = [
        value for value in values.values() if value is not None and math.isfinite(value)
    ]
    max_value = max(finite_values) if finite_values else 0.0
    y_max = max_value * 1.15 if max_value > 0 else 1.0

    def _y(value: float) -> float:
        return top + plot_h * (1.0 - (value / y_max))

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(chart_title, api_key)}" class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0f172a" rx="8"/>',
        f'<text x="{left}" y="22" fill="#e2e8f0" font-size="14" '
        f'font-weight="600">{_esc(chart_title, api_key)}</text>',
    ]

    legend_x = left
    for group, color in groups:
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y}" width="10" height="10" rx="2" '
            f'fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 15}" y="{legend_y + 9}" fill="#cbd5e1" '
            f'font-size="11">{_esc(group, api_key)}</text>'
        )
        legend_x += 20 + len(str(group)) * 7 + 16

    for step in range(5):
        value = y_max * step / 4
        gy = _y(value)
        parts.append(
            f'<line x1="{left}" y1="{gy:.1f}" x2="{left + plot_w}" y2="{gy:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{gy + 4:.1f}" fill="#94a3b8" font-size="10" '
            f'text-anchor="end">{_fmt_float(value, 1)}</text>'
        )

    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        f'stroke="#334155" stroke-width="1"/>'
    )

    has_any_value = any(
        value is not None and math.isfinite(value) for value in values.values()
    )
    if not categories or not groups or not has_any_value:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" fill="#64748b" '
            f'font-size="12" text-anchor="middle">No error convergence data available</text>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    band = plot_w / len(categories)
    slot = (band * 0.78) / len(groups)
    for cindex, category in enumerate(categories):
        band_x = left + cindex * band
        parts.append(
            f'<text x="{band_x + band / 2:.1f}" y="{top + plot_h + 18}" fill="#94a3b8" '
            f'font-size="10" text-anchor="middle">{_esc(category, api_key)}</text>'
        )
        for gindex, (group, color) in enumerate(groups):
            value = values.get((category, group))
            bar_x = band_x + band * 0.11 + gindex * slot
            bar_w = max(slot * 0.86, 1.0)
            if value is not None and math.isfinite(value) and value > 0:
                bar_y = _y(value)
                bar_h = max(top + plot_h - bar_y, 0.5)
                parts.append(
                    f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" '
                    f'height="{bar_h:.1f}" rx="2" fill="{color}"/>'
                )
                parts.append(
                    f'<text x="{bar_x + bar_w / 2:.1f}" y="{bar_y - 5:.1f}" fill="{color}" '
                    f'font-size="9" text-anchor="middle">{_fmt_float(value, 1)}</text>'
                )
            else:
                parts.append(
                    f'<text x="{bar_x + bar_w / 2:.1f}" y="{top + plot_h - 4:.1f}" '
                    f'fill="#475569" font-size="9" text-anchor="middle">-</text>'
                )

    parts.append("</svg>")
    return "\n".join(parts)


def _line_chart_svg(
    *,
    chart_title: str,
    x_labels: list[str],
    series: list[tuple[str, str, list[float | None]]],
    markers: list[tuple[int, str, str]] | None = None,
    x_label: str = "",
    empty_message: str = "No ladder data available",
    width: int = 640,
    height: int = 300,
    api_key: str | None = None,
) -> str:
    left, right, top, bottom = 64, 24, 56, 46
    plot_w = width - left - right
    plot_h = height - top - bottom

    finite_values = [
        value
        for _name, _color, values in series
        for value in values
        if value is not None and math.isfinite(value)
    ]
    if finite_values:
        raw_min = min(finite_values)
        raw_max = max(finite_values)
    else:
        raw_min, raw_max = 0.0, 1.0
    y_min = 0.0 if raw_min >= 0.0 else raw_min * 1.15
    y_max = raw_max * 1.15 if raw_max > 0.0 else 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0

    n_points = len(x_labels)

    def _y(value: float) -> float:
        ratio = (value - y_min) / (y_max - y_min)
        return top + plot_h * (1.0 - ratio)

    def _x(index: int) -> float:
        if n_points <= 1:
            return left + plot_w / 2.0
        return left + (plot_w * index) / (n_points - 1)

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(chart_title, api_key)}" class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0f172a" rx="8"/>',
        f'<text x="{left}" y="22" fill="#e2e8f0" font-size="14" '
        f'font-weight="600">{_esc(chart_title, api_key)}</text>',
    ]

    legend_x = left
    for name, color, _values in series:
        parts.append(f'<rect x="{legend_x}" y="32" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 15}" y="41" fill="#cbd5e1" font-size="11">'
            f"{_esc(name, api_key)}</text>"
        )
        legend_x += 20 + len(name) * 7 + 14

    for step in range(5):
        value = y_min + (y_max - y_min) * step / 4
        gy = _y(value)
        parts.append(
            f'<line x1="{left}" y1="{gy:.1f}" x2="{left + plot_w}" y2="{gy:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{gy + 4:.1f}" fill="#94a3b8" font-size="10" '
            f'text-anchor="end">{_fmt_float(value, 1)}</text>'
        )

    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        f'stroke="#334155" stroke-width="1"/>'
    )

    for index, label in enumerate(x_labels):
        lx = _x(index)
        parts.append(
            f'<text x="{lx:.1f}" y="{top + plot_h + 18}" fill="#94a3b8" font-size="10" '
            f'text-anchor="middle">{_esc(label, api_key)}</text>'
        )
    if x_label:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" fill="#64748b" font-size="10" '
            f'text-anchor="middle">{_esc(x_label, api_key)}</text>'
        )

    if n_points == 0 or not finite_values:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" fill="#64748b" '
            f'font-size="12" text-anchor="middle">{_esc(empty_message, api_key)}</text>'
        )

    for marker_index, (index, label, color) in enumerate(markers or []):
        if 0 <= index < n_points:
            mx = _x(index)
            parts.append(
                f'<line x1="{mx:.1f}" y1="{top}" x2="{mx:.1f}" y2="{top + plot_h}" '
                f'stroke="{color}" stroke-width="1.5" stroke-dasharray="5 4"/>'
            )
            label_y = top + 12 + (marker_index % 2) * 13
            parts.append(
                f'<text x="{mx + 4:.1f}" y="{label_y:.1f}" fill="{color}" '
                f'font-size="10">{_esc(label, api_key)}</text>'
            )

    for _name, color, values in series:
        runs: list[list[tuple[float, float, float]]] = []
        current: list[tuple[float, float, float]] = []
        for index in range(min(n_points, len(values))):
            value = values[index]
            if value is not None and math.isfinite(value):
                current.append((_x(index), _y(value), value))
            elif current:
                runs.append(current)
                current = []
        if current:
            runs.append(current)

        for run in runs:
            if len(run) > 1:
                path = " ".join(
                    f"{'M' if pos == 0 else 'L'} {px:.1f} {py:.1f}"
                    for pos, (px, py, _value) in enumerate(run)
                )
                parts.append(
                    f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.2" '
                    f'stroke-linejoin="round" stroke-linecap="round"/>'
                )
            for px, py, value in run:
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}" '
                    f'stroke="#0f172a" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{px:.1f}" y="{py - 8:.1f}" fill="{color}" font-size="10" '
                    f'text-anchor="middle">{_fmt_float(value, 1)}</text>'
                )

    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------------------- report data


def _concurrencies(report: CalibrationReport) -> list[int]:
    values: set[int] = set(report.fit_concurrencies) | set(report.holdout_concurrencies)
    values.update(step.concurrency for step in report.before_parity.steps)
    values.update(step.concurrency for step in report.after_parity.steps)
    return sorted(values)


def _step_map(report: ParityReport) -> dict[int, ParityStepComparison]:
    return {step.concurrency: step for step in report.steps}


def _step_abs_error_pct(
    step: ParityStepComparison | None,
    objective_metrics: list[str],
) -> float | None:
    if step is None:
        return None
    deltas = list(step.deltas)
    if objective_metrics:
        wanted = set(objective_metrics)
        selected = [delta for delta in deltas if delta.metric in wanted]
        if selected:
            deltas = selected
    values = [
        abs(float(delta.rel_error_pct))
        for delta in deltas
        if delta.rel_error_pct is not None and math.isfinite(delta.rel_error_pct)
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _provenance_rows(provenance: TraceProvenance, api_key: str | None) -> list[list[str]]:
    server_args = json.dumps(provenance.server_args, sort_keys=True, default=str)
    return [
        ["Source", _esc(provenance.source, api_key)],
        ["Runtime", _esc(provenance.runtime, api_key)],
        ["Runtime version", _esc(provenance.runtime_version or "-", api_key)],
        ["Model", _esc(provenance.model or "-", api_key)],
        ["Model SHA-256", f"<code>{_esc(provenance.model_sha256 or '-', api_key)}</code>"],
        ["Model path", _esc(provenance.model_path or "-", api_key)],
        ["Temperature", _esc(_fmt_float(provenance.temperature), api_key)],
        ["Cache prompt", _esc(_fmt_bool(provenance.cache_prompt), api_key)],
        ["TTFT mode", _esc(provenance.ttft_mode, api_key)],
        ["Dataset path", _esc(provenance.dataset_path or "-", api_key)],
        ["Server args", f"<code>{_esc(server_args, api_key)}</code>"],
    ]


# --------------------------------------------------------------------------- render blocks


def _render_header_meta(report: CalibrationReport, api_key: str | None) -> str:
    fit_text = ", ".join(str(item) for item in report.fit_concurrencies) or "-"
    holdout_text = ", ".join(str(item) for item in report.holdout_concurrencies) or "-"
    return (
        f'<div class="source-row">'
        f"{_source_badge('MEASURED', report.measured_source, 'measured', api_key)}"
        f"{_source_badge('SIMULATED', report.simulated_source, 'simulated', api_key)}"
        f'<span class="badge before">Before</span>'
        f'<span class="badge after">After</span>'
        f"{_badge(report.passed)}"
        f"</div>"
        f'<div class="meta">'
        f"<span><strong>Base profile</strong>{_esc(report.base_profile, api_key)}</span>"
        f"<span><strong>Calibrated profile</strong>"
        f"{_esc(report.calibrated_profile_id, api_key)}</span>"
        f"<span><strong>Fit concurrency</strong>{_esc(fit_text, api_key)}</span>"
        f"<span><strong>Holdout concurrency</strong>{_esc(holdout_text, api_key)}</span>"
        f"<span><strong>Evaluations</strong>{_esc(report.evaluations, api_key)}</span>"
        f"<span><strong>Status</strong>{_badge(report.passed)}</span>"
        f"</div>"
    )


def _render_kpis(report: CalibrationReport, api_key: str | None) -> str:
    before = report.before_score
    after = report.after_score

    def transition(old: float | None, new: float | None) -> tuple[str, str]:
        old_text = _fmt_float(old)
        new_text = _fmt_float(new)
        hint = f"Before {old_text}% → After {new_text}%"
        return f"{old_text}% → {new_text}%", hint

    fit_value, fit_hint = transition(before.fit_mape_pct, after.fit_mape_pct)
    holdout_value, holdout_hint = transition(before.holdout_mape_pct, after.holdout_mape_pct)
    max_value, max_hint = transition(before.max_abs_err_pct, after.max_abs_err_pct)

    cards = [
        _kpi_card(
            "Fit MAPE %",
            fit_value,
            hint=fit_hint,
            tone="good" if after.fit_mape_pct <= before.fit_mape_pct else "danger",
            api_key=api_key,
        ),
        _kpi_card(
            "Holdout MAPE %",
            holdout_value,
            hint=holdout_hint,
            tone=(
                "good"
                if before.holdout_mape_pct is not None
                and after.holdout_mape_pct is not None
                and after.holdout_mape_pct <= before.holdout_mape_pct
                else ""
            ),
            api_key=api_key,
        ),
        _kpi_card(
            "Max abs err %",
            max_value,
            hint=max_hint,
            tone="good" if after.max_abs_err_pct <= before.max_abs_err_pct else "danger",
            api_key=api_key,
        ),
        _kpi_card(
            "Optimization evaluations",
            str(report.evaluations),
            hint="Fit-only search budget used",
            api_key=api_key,
        ),
        _kpi_card(
            "Profile transition",
            f"{report.base_profile} → {report.calibrated_profile_id}",
            hint="Before → After",
            api_key=api_key,
        ),
        _kpi_card(
            "Gate status",
            "PASS" if report.passed else "FAIL",
            hint="Verified after calibration" if report.passed else "Gate failed",
            tone="good" if report.passed else "danger",
            api_key=api_key,
        ),
    ]
    return _kpi_grid(cards)


def _render_curves(
    report: CalibrationReport,
    concurrencies: list[int],
    fit_set: set[int],
    holdout_set: set[int],
    api_key: str | None,
) -> str:
    before_steps = _step_map(report.before_parity)
    after_steps = _step_map(report.after_parity)

    x_labels = [f"c{concurrency}" for concurrency in concurrencies]

    measured_tok: list[float | None] = []
    before_tok: list[float | None] = []
    after_tok: list[float | None] = []
    measured_ttft: list[float | None] = []
    before_ttft: list[float | None] = []
    after_ttft: list[float | None] = []

    for concurrency in concurrencies:
        b_step = before_steps.get(concurrency)
        a_step = after_steps.get(concurrency)
        b_snap = _snapshot(b_step)
        a_snap = _snapshot(a_step)
        measured_tok.append(
            _first_not_none(
                b_step.measured_tok_s if b_step is not None else None,
                a_step.measured_tok_s if a_step is not None else None,
            )
        )
        before_tok.append(_snapshot_value(b_snap, "output_tokens_per_sec"))
        after_tok.append(_snapshot_value(a_snap, "output_tokens_per_sec"))
        measured_ttft.append(
            _first_not_none(
                b_step.measured_ttft_p95_ms if b_step is not None else None,
                a_step.measured_ttft_p95_ms if a_step is not None else None,
            )
        )
        before_ttft.append(_snapshot_value(b_snap, "ttft_p95_ms"))
        after_ttft.append(_snapshot_value(a_snap, "ttft_p95_ms"))

    markers = [
        (index, f"Holdout c{concurrency}", _COLOR_HOLDOUT)
        for index, concurrency in enumerate(concurrencies)
        if concurrency in holdout_set
    ]

    throughput_svg = _line_chart_svg(
        chart_title="Throughput vs concurrency (tok/s) · MEASURED vs Before vs After",
        x_labels=x_labels,
        series=[
            ("MEASURED", _COLOR_MEASURED, measured_tok),
            ("Before (SIMULATED)", _COLOR_BEFORE, before_tok),
            ("After (SIMULATED)", _COLOR_AFTER, after_tok),
        ],
        markers=markers,
        x_label="Concurrency",
        empty_message="No throughput curve data available",
        api_key=api_key,
    )
    ttft_svg = _line_chart_svg(
        chart_title="TTFT P95 vs concurrency (ms) · MEASURED vs Before vs After",
        x_labels=x_labels,
        series=[
            ("MEASURED", _COLOR_MEASURED, measured_ttft),
            ("Before (SIMULATED)", _COLOR_BEFORE, before_ttft),
            ("After (SIMULATED)", _COLOR_AFTER, after_ttft),
        ],
        markers=markers,
        x_label="Concurrency",
        empty_message="No TTFT P95 curve data available",
        api_key=api_key,
    )
    return f'<div class="charts">{throughput_svg}{ttft_svg}</div>'


def _render_error_chart(
    report: CalibrationReport,
    concurrencies: list[int],
    api_key: str | None,
) -> str:
    before_steps = _step_map(report.before_parity)
    after_steps = _step_map(report.after_parity)
    categories = [f"c{concurrency}" for concurrency in concurrencies]
    groups = [
        ("Before", _COLOR_BEFORE),
        ("After", _COLOR_AFTER),
    ]
    values: dict[tuple[str, str], float | None] = {}
    for concurrency in concurrencies:
        category = f"c{concurrency}"
        values[(category, "Before")] = _step_abs_error_pct(
            before_steps.get(concurrency), report.objective_metrics
        )
        values[(category, "After")] = _step_abs_error_pct(
            after_steps.get(concurrency), report.objective_metrics
        )
    return _grouped_bar_chart_svg(
        chart_title="Absolute relative error convergence per concurrency (%) · Before vs After",
        categories=categories,
        groups=groups,
        values=values,
        api_key=api_key,
    )


def _render_step_table(
    report: CalibrationReport,
    concurrencies: list[int],
    fit_set: set[int],
    holdout_set: set[int],
    api_key: str | None,
) -> str:
    if not concurrencies or (
        not report.before_parity.steps and not report.after_parity.steps
    ):
        return '<p class="muted">No concurrency ladder data recorded.</p>'
    before_steps = _step_map(report.before_parity)
    after_steps = _step_map(report.after_parity)
    rows: list[list[str]] = []
    for concurrency in concurrencies:
        b_step = before_steps.get(concurrency)
        a_step = after_steps.get(concurrency)
        b_snap = _snapshot(b_step)
        a_snap = _snapshot(a_step)
        measured_tok = _first_not_none(
            b_step.measured_tok_s if b_step is not None else None,
            a_step.measured_tok_s if a_step is not None else None,
        )
        measured_ttft = _first_not_none(
            b_step.measured_ttft_p95_ms if b_step is not None else None,
            a_step.measured_ttft_p95_ms if a_step is not None else None,
        )
        before_err = _step_abs_error_pct(b_step, report.objective_metrics)
        after_err = _step_abs_error_pct(a_step, report.objective_metrics)
        rows.append(
            [
                _esc(concurrency, api_key),
                _role_badge(concurrency, fit_set, holdout_set),
                _fmt_float(measured_tok),
                _fmt_float(_snapshot_value(b_snap, "output_tokens_per_sec")),
                _fmt_float(_snapshot_value(a_snap, "output_tokens_per_sec")),
                _fmt_float(measured_ttft),
                _fmt_float(_snapshot_value(b_snap, "ttft_p95_ms")),
                _fmt_float(_snapshot_value(a_snap, "ttft_p95_ms")),
                _fmt_float(before_err),
                _fmt_float(after_err),
            ]
        )
    return _table(
        [
            "Concurrency",
            "Role",
            "MEASURED tok/s",
            "Before tok/s",
            "After tok/s",
            "MEASURED TTFT P95 (ms)",
            "Before TTFT P95 (ms)",
            "After TTFT P95 (ms)",
            "Before abs err (%)",
            "After abs err (%)",
        ],
        rows,
        numeric_columns={0, 2, 3, 4, 5, 6, 7, 8, 9},
        api_key=api_key,
    )


def _render_param_changes(report: CalibrationReport, api_key: str | None) -> str:
    rows: list[list[str]] = []
    for change in report.param_changes:
        rows.append(
            [
                f"<code>{_esc(change.name, api_key)}</code>",
                _fmt_float(change.before),
                _fmt_float(change.after),
                _fmt_signed_pct(change.rel_change_pct),
            ]
        )
    if not rows:
        return '<p class="muted">No parameter changes recorded.</p>'
    return _table(
        ["Parameter", "Before", "After", "Rel change (%)"],
        rows,
        numeric_columns={1, 2, 3},
        api_key=api_key,
    )


def _render_cost_table(report: CalibrationReport, api_key: str | None) -> str:
    keys = sorted(set(report.base_cost) | set(report.calibrated_cost))
    if not keys:
        return '<p class="muted">No cost model parameters recorded.</p>'
    rows: list[list[str]] = []
    for key in keys:
        rows.append(
            [
                f"<code>{_esc(key, api_key)}</code>",
                _fmt_float(report.base_cost.get(key), digits=4),
                _fmt_float(report.calibrated_cost.get(key), digits=4),
            ]
        )
    return _table(
        ["Cost model key", "Base cost", "Calibrated cost"],
        rows,
        numeric_columns={1, 2},
        api_key=api_key,
    )


def _render_list(items: list[str], empty_message: str, css_class: str, api_key: str | None) -> str:
    if not items:
        return f'<p class="muted">{_esc(empty_message, api_key)}</p>'
    entries = "".join(f"<li>{_esc(item, api_key)}</li>" for item in items)
    return f'<ul class="{css_class}">{entries}</ul>'


def _render_rules(report: CalibrationReport, api_key: str | None) -> str:
    rules = report.rules
    rows: list[list[str]] = []
    for label, value in (
        ("max_makespan_err_pct", rules.max_makespan_err_pct),
        ("max_ttft_p50_err_pct", rules.max_ttft_p50_err_pct),
        ("max_ttft_p95_err_pct", rules.max_ttft_p95_err_pct),
        ("max_tpot_p50_err_pct", rules.max_tpot_p50_err_pct),
        ("max_e2e_p95_err_pct", rules.max_e2e_p95_err_pct),
        ("max_throughput_err_pct", rules.max_throughput_err_pct),
    ):
        if value is not None:
            rows.append([f"<code>{_esc(label, api_key)}</code>", f"±{_fmt_float(value)}%"])
    if not rows:
        return '<p class="muted">No gate thresholds configured.</p>'
    return _table(["Rule", "Limit"], rows, numeric_columns={1}, api_key=api_key)


# --------------------------------------------------------------------------- public API


def detect_calibration_report(payload: dict[str, Any]) -> bool:
    """Return True if a decoded JSON mapping matches the CalibrationReport contract."""
    if not isinstance(payload, dict):
        return False
    for key in _REQUIRED_NONEMPTY:
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            return False
    for key in _REQUIRED_MAPPINGS:
        if not isinstance(payload.get(key), dict):
            return False
    for key in _REQUIRED_LISTS:
        if not isinstance(payload.get(key), list):
            return False
    return True


def load_calibration_report(path: str | Path) -> CalibrationReport:
    """Load and validate a CalibrationReport JSON file from disk."""
    raw_text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid calibration report JSON: {exc}") from exc
    if not detect_calibration_report(payload):
        raise ValueError("JSON file is not a valid CalibrationReport payload")
    try:
        return CalibrationReport.from_dict(payload)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid CalibrationReport structure: {exc}") from exc


def render_calibration_html(
    report: CalibrationReport,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render a single-file offline HTML5 + inline SVG dashboard for Before/After calibration."""
    if not isinstance(report, CalibrationReport):
        raise TypeError(f"unsupported report type: {type(report).__name__}")

    if title:
        display_title = title
    elif report.title:
        display_title = report.title
    else:
        display_title = (
            f"infer-bench calibration · {report.base_profile} → {report.calibrated_profile_id}"
        )
    concurrencies = _concurrencies(report)
    fit_set = set(report.fit_concurrencies)
    holdout_set = set(report.holdout_concurrencies)

    meta = _render_header_meta(report, api_key)
    kpi_section = _section("Calibration summary", _render_kpis(report, api_key), api_key)
    curve_section = _section(
        "MEASURED vs Before vs After concurrency curves",
        _render_curves(report, concurrencies, fit_set, holdout_set, api_key),
        api_key,
    )
    error_section = _section(
        "Error convergence per concurrency",
        _render_error_chart(report, concurrencies, api_key)
        + _render_step_table(report, concurrencies, fit_set, holdout_set, api_key),
        api_key,
    )
    param_section = _section(
        "Cost model parameter changes",
        _render_param_changes(report, api_key)
        + '<h2>Base vs calibrated cost</h2>'
        + _render_cost_table(report, api_key),
        api_key,
    )
    snippet_section = _section(
        "TypeScript profile snippet",
        f'<pre class="code"><code>{_esc(report.ts_profile_snippet, api_key)}</code></pre>',
        api_key,
    )
    gate_section = _section(
        "Gate rules",
        _render_rules(report, api_key),
        api_key,
    )
    failures_section = _section(
        "Failures",
        _render_list(report.failures, "No failures recorded.", "failures", api_key),
        api_key,
    )
    notes_section = _section(
        "Notes",
        _render_list(report.notes, "No notes recorded.", "notes", api_key),
        api_key,
    )
    provenance_section = _section(
        "Provenance and model traceability",
        _table(
            ["Field", "Value"],
            _provenance_rows(report.provenance, api_key),
            api_key=api_key,
        ),
        api_key,
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(display_title, api_key)}</title>
<style>
{_CSS}
</style>
</head>
<body>
<div class="page">
<header class="page-header">
<div class="eyebrow">calibration before vs after · offline report</div>
<h1>{_esc(display_title, api_key)}</h1>
{meta}
</header>
<main>
{kpi_section}
{curve_section}
{error_section}
{param_section}
{snippet_section}
{gate_section}
{failures_section}
{notes_section}
{provenance_section}
</main>
<footer>infer-bench · calibration dashboard · offline · zero external assets</footer>
</div>
</body>
</html>
"""
    return _redact_document(document, api_key)


def write_calibration_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a CalibrationReport JSON file and write a single-file HTML5 dashboard."""
    report = load_calibration_report(input_path)
    document = render_calibration_html(report, title=title, api_key=api_key)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination
