"""Offline zero-dependency HTML/SVG dashboard renderer for Real vs Sim parity reports (V7C)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from infer_bench.schemas import (
    BenchmarkTrace,
    ParityMetricDelta,
    ParityReport,
    SimSummarySnapshot,
    TraceProvenance,
)

_REQUIRED_NONEMPTY = ("measured_source", "simulated_source", "cost_model_version")

_PALETTE = ("#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#fb7185")
_COLOR_REAL = "#38bdf8"
_COLOR_SIM_CB = "#34d399"
_COLOR_SIM_FCFS = "#fbbf24"
_COLOR_REASONING = "#a78bfa"
_COLOR_CONTENT = "#38bdf8"
_COLOR_CACHE = "#34d399"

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
  grid-template-columns: repeat(auto-fit, minmax(148px, 1fr));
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
  font-size: 22px;
  font-weight: 650;
  margin-top: 4px;
  font-variant-numeric: tabular-nums;
  word-break: break-word;
}}
.kpi-hint {{ font-size: 11px; color: var(--dim); margin-top: 2px; }}
.kpi.good {{ border-color: #166534; }}
.kpi.danger {{ border-color: #991b1b; }}
.kpi.warn {{ border-color: #92400e; }}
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
.callout {{
  margin: 0 0 10px;
  color: var(--muted);
  font-size: 13px;
}}
.callout strong {{ color: var(--text); }}
code {{
  background: #0f172a;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 1px 5px;
  font-size: 12px;
  word-break: break-all;
}}
footer {{ margin-top: 26px; color: var(--dim); font-size: 11px; text-align: center; }}
""".strip()


# --------------------------------------------------------------------------- helpers


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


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


def _source_badge(label: str, detail: str, cls: str) -> str:
    return (
        f'<span class="badge {cls}">{_esc(label)}</span> <span class="muted">{_esc(detail)}</span>'
    )


def _kpi_card(label: str, value_html: str, *, hint: str | None = None, tone: str = "") -> str:
    cls = f"kpi {tone}".strip()
    hint_html = f'<div class="kpi-hint">{hint}</div>' if hint else ""
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{_esc(label)}</div>'
        f'<div class="kpi-value">{value_html}</div>'
        f"{hint_html}"
        f"</div>"
    )


def _kpi_grid(cards: list[str]) -> str:
    return f'<div class="kpis">{"".join(cards)}</div>'


def _section(title: str, content: str) -> str:
    return f'<section class="card"><h2>{_esc(title)}</h2>{content}</section>'


def _table(
    headers: list[str],
    rows: list[list[str]],
    *,
    numeric_columns: set[int] | None = None,
) -> str:
    numeric = numeric_columns or set()
    head_cells = []
    for index, header in enumerate(headers):
        cls = ' class="num"' if index in numeric else ""
        head_cells.append(f"<th{cls}>{_esc(header)}</th>")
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


def _redact(text: str, api_key: str | None) -> str:
    if not api_key:
        return text
    redacted = text
    escaped = html.escape(api_key, quote=True)
    if escaped != api_key:
        redacted = redacted.replace(escaped, "***")
    return redacted.replace(api_key, "***")


def _snapshot_value(
    snapshot: SimSummarySnapshot | None,
    attr: str,
) -> float | None:
    if snapshot is None:
        return None
    value = getattr(snapshot, attr, None)
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    return float(value)


def _delta_value(
    deltas: dict[str, ParityMetricDelta],
    names: tuple[str, ...],
    attr: str,
) -> float | None:
    for name in names:
        delta = deltas.get(name)
        if delta is not None:
            value = getattr(delta, attr)
            if value is not None:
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
    height: int = 340,
) -> str:
    left, right, bottom = 64, 24, 54
    plot_w = width - left - right

    legend_lines: list[list[tuple[str, str]]] = [[]]
    cursor = left
    for group, color in groups:
        item_w = 20 + len(str(group)) * 7 + 16
        if legend_lines[-1] and cursor + item_w > left + plot_w:
            legend_lines.append([])
            cursor = left
        legend_lines[-1].append((group, color))
        cursor += item_w

    top = 34 + 18 * len(legend_lines)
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
        f'aria-label="{_esc(chart_title)}" class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0f172a" rx="8"/>',
        f'<text x="{left}" y="22" fill="#e2e8f0" font-size="14" '
        f'font-weight="600">{_esc(chart_title)}</text>',
    ]

    for line_index, line in enumerate(legend_lines):
        legend_y = 34 + line_index * 18
        legend_x = left
        for group, color in line:
            parts.append(
                f'<rect x="{legend_x}" y="{legend_y}" width="10" height="10" rx="2" '
                f'fill="{color}"/>'
            )
            parts.append(
                f'<text x="{legend_x + 15}" y="{legend_y + 9}" fill="#cbd5e1" '
                f'font-size="11">{_esc(group)}</text>'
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

    if not categories or not groups:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" fill="#64748b" '
            f'font-size="12" text-anchor="middle">No comparison data available</text>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    band = plot_w / len(categories)
    slot = (band * 0.78) / len(groups)
    for cindex, category in enumerate(categories):
        band_x = left + cindex * band
        parts.append(
            f'<text x="{band_x + band / 2:.1f}" y="{top + plot_h + 18}" fill="#94a3b8" '
            f'font-size="10" text-anchor="middle">{_esc(category)}</text>'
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
    width: int = 640,
    height: int = 300,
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
        f'aria-label="{_esc(chart_title)}" class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0f172a" rx="8"/>',
        f'<text x="{left}" y="22" fill="#e2e8f0" font-size="14" '
        f'font-weight="600">{_esc(chart_title)}</text>',
    ]

    legend_x = left
    for name, color, _values in series:
        parts.append(f'<rect x="{legend_x}" y="32" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 15}" y="41" fill="#cbd5e1" font-size="11">{_esc(name)}</text>'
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
            f'text-anchor="middle">{_esc(label)}</text>'
        )
    if x_label:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" fill="#64748b" font-size="10" '
            f'text-anchor="middle">{_esc(x_label)}</text>'
        )

    if n_points == 0:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" fill="#64748b" '
            f'font-size="12" text-anchor="middle">No ladder data available</text>'
        )

    for marker_index, marker in enumerate(markers or []):
        index, label, color = marker
        if 0 <= index < n_points:
            mx = _x(index)
            parts.append(
                f'<line x1="{mx:.1f}" y1="{top}" x2="{mx:.1f}" y2="{top + plot_h}" '
                f'stroke="{color}" stroke-width="1.5" stroke-dasharray="5 4"/>'
            )
            label_y = top + 12 + (marker_index % 2) * 13
            parts.append(
                f'<text x="{mx + 4:.1f}" y="{label_y:.1f}" fill="{color}" '
                f'font-size="10">{_esc(label)}</text>'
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


def _share_bar_svg(
    *,
    chart_title: str,
    segments: list[tuple[str, float, str]],
    width: int = 760,
    height: int = 120,
) -> str:
    left, right = 20, 20
    bar_w = width - left - right
    total = sum(max(value, 0.0) for _label, value, _color in segments if math.isfinite(value))

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(chart_title)}" class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0f172a" rx="8"/>',
        f'<text x="{left}" y="24" fill="#e2e8f0" font-size="14" '
        f'font-weight="600">{_esc(chart_title)}</text>',
    ]

    if total <= 0:
        parts.append(
            f'<text x="{left}" y="62" fill="#64748b" font-size="12">No data recorded</text>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    cursor = float(left)
    for _label, value, color in segments:
        if value <= 0 or not math.isfinite(value):
            continue
        segment_w = bar_w * (value / total)
        parts.append(
            f'<rect x="{cursor:.1f}" y="38" width="{segment_w:.1f}" height="24" '
            f'rx="3" fill="{color}"/>'
        )
        cursor += segment_w

    legend_x = left
    for label, value, color in segments:
        pct = (value / total * 100.0) if total > 0 else 0.0
        parts.append(f'<rect x="{legend_x}" y="80" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 15}" y="89" fill="#cbd5e1" font-size="11">'
            f"{_esc(label)}: {_fmt_float(value, 1)} ({_fmt_float(pct, 1)}%)</text>"
        )
        legend_x += 40 + len(label) * 7 + 95

    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------------------- provenance


def _provenance_rows(provenance: TraceProvenance) -> list[list[str]]:
    server_args = json.dumps(provenance.server_args, sort_keys=True, default=str)
    rows = [
        ["Source", _esc(provenance.source)],
        ["Runtime", _esc(provenance.runtime)],
        ["Runtime version", _esc(provenance.runtime_version or "-")],
        ["Model", _esc(provenance.model or "-")],
        ["Model SHA-256", f"<code>{_esc(provenance.model_sha256 or '-')}</code>"],
        ["Model path", _esc(provenance.model_path or "-")],
        ["Temperature", _esc(_fmt_float(provenance.temperature))],
        ["Cache prompt", _esc(_fmt_bool(provenance.cache_prompt))],
        ["TTFT mode", _esc(provenance.ttft_mode)],
        ["Dataset path", _esc(provenance.dataset_path or "-")],
        ["Server args", f"<code>{_esc(server_args)}</code>"],
    ]
    return rows


def _render_header_meta(report: ParityReport) -> str:
    return (
        f'<div class="source-row">'
        f"{_source_badge('MEASURED', report.measured_source, 'measured')}"
        f"{_source_badge('SIMULATED', report.simulated_source, 'simulated')}"
        f"{_badge(report.passed)}"
        f"</div>"
        f'<div class="meta">'
        f"<span><strong>Kind</strong>{_esc(report.kind)}</span>"
        f"<span><strong>Report title</strong>{_esc(report.title)}</span>"
        f"<span><strong>Cost model</strong>{_esc(report.cost_model_version)}</span>"
        f"<span><strong>Model</strong>{_esc(report.provenance.model or '-')}</span>"
        f"<span><strong>Status</strong>{_badge(report.passed)}</span>"
        f"</div>"
    )


# --------------------------------------------------------------------------- single render


def _single_metrics(report: ParityReport) -> tuple[list[str], dict[tuple[str, str], float | None]]:
    deltas = {delta.metric: delta for delta in report.deltas}
    measured_report = report.measured_report
    cb = report.simulated_cb
    fcfs = report.simulated_fcfs

    groups = [
        ("Real (measured)", _COLOR_REAL),
        ("Sim (CB)", _COLOR_SIM_CB),
        ("Sim (FCFS)", _COLOR_SIM_FCFS),
    ]
    group_names = [name for name, _color in groups]
    real_group, cb_group, fcfs_group = group_names

    ttft_measured = _delta_value(deltas, ("ttft_p50_ms",), "measured")
    if ttft_measured is None and measured_report is not None and measured_report.ttft_ms:
        ttft_measured = measured_report.ttft_ms.p50

    tpot_measured = _delta_value(deltas, ("tpot_p50_ms",), "measured")
    if tpot_measured is None and measured_report is not None and measured_report.itl_ms:
        tpot_measured = measured_report.itl_ms.p50

    e2e_measured = _delta_value(deltas, ("e2e_p95_ms",), "measured")
    if e2e_measured is None and measured_report is not None and measured_report.e2e_ms:
        e2e_measured = measured_report.e2e_ms.p95

    makespan_measured = _delta_value(deltas, ("makespan_ms",), "measured")
    if makespan_measured is None and measured_report is not None:
        makespan_measured = measured_report.duration_s * 1000.0

    tok_measured = _delta_value(
        deltas, ("output_tokens_per_sec", "tok_s", "throughput_tok_s"), "measured"
    )
    if tok_measured is None and measured_report is not None:
        tok_measured = measured_report.output_tokens_per_sec

    categories = [
        "TTFT p50 (ms)",
        "TPOT p50 (ms)",
        "E2E P95 (ms)",
        "Makespan (ms)",
        "Tok/s",
    ]
    values: dict[tuple[str, str], float | None] = {
        ("TTFT p50 (ms)", real_group): ttft_measured,
        ("TTFT p50 (ms)", cb_group): _snapshot_value(cb, "ttft_p50_ms"),
        ("TTFT p50 (ms)", fcfs_group): _snapshot_value(fcfs, "ttft_p50_ms"),
        ("TPOT p50 (ms)", real_group): tpot_measured,
        ("TPOT p50 (ms)", cb_group): _snapshot_value(cb, "tpot_p50_ms"),
        ("TPOT p50 (ms)", fcfs_group): _snapshot_value(fcfs, "tpot_p50_ms"),
        ("E2E P95 (ms)", real_group): e2e_measured,
        ("E2E P95 (ms)", cb_group): _snapshot_value(cb, "e2e_p95_ms"),
        ("E2E P95 (ms)", fcfs_group): _snapshot_value(fcfs, "e2e_p95_ms"),
        ("Makespan (ms)", real_group): makespan_measured,
        ("Makespan (ms)", cb_group): _snapshot_value(cb, "makespan_ms"),
        ("Makespan (ms)", fcfs_group): _snapshot_value(fcfs, "makespan_ms"),
        ("Tok/s", real_group): tok_measured,
        ("Tok/s", cb_group): _snapshot_value(cb, "output_tokens_per_sec"),
        ("Tok/s", fcfs_group): _snapshot_value(fcfs, "output_tokens_per_sec"),
    }
    return categories, values


def _render_single(report: ParityReport) -> str:
    categories, values = _single_metrics(report)
    groups = [
        ("Real (measured)", _COLOR_REAL),
        ("Sim (CB)", _COLOR_SIM_CB),
        ("Sim (FCFS)", _COLOR_SIM_FCFS),
    ]
    chart = _grouped_bar_chart_svg(
        chart_title="Real (measured) vs Sim (CB / FCFS) metric comparison",
        categories=categories,
        groups=groups,
        values=values,
    )

    delta_rows: list[list[str]] = []
    for delta in report.deltas:
        delta_rows.append(
            [
                _esc(delta.metric),
                _fmt_float(delta.measured),
                _fmt_float(delta.simulated),
                _fmt_float(delta.abs_diff),
                _fmt_signed_pct(delta.rel_error_pct),
            ]
        )
    if delta_rows:
        delta_table = _table(
            ["Metric", "MEASURED", "SIMULATED", "Abs diff", "Rel error (%)"],
            delta_rows,
            numeric_columns={1, 2, 3, 4},
        )
    else:
        delta_table = '<p class="muted">No metric deltas recorded.</p>'

    measured_report = report.measured_report
    if measured_report is not None:
        measured_kpis = _kpi_grid(
            [
                _kpi_card(
                    "MEASURED output tok/s",
                    _fmt_float(measured_report.output_tokens_per_sec),
                ),
                _kpi_card("MEASURED RPS", _fmt_float(measured_report.rps)),
                _kpi_card(
                    "MEASURED TTFT P95 (ms)",
                    _fmt_float(measured_report.ttft_ms.p95 if measured_report.ttft_ms else None),
                ),
                _kpi_card(
                    "MEASURED E2E P95 (ms)",
                    _fmt_float(measured_report.e2e_ms.p95 if measured_report.e2e_ms else None),
                ),
                _kpi_card("MEASURED requests", _esc(measured_report.total_requests)),
                _kpi_card("MEASURED failed", _esc(measured_report.failed_requests)),
            ]
        )
    else:
        measured_kpis = '<p class="muted">No measured report attached.</p>'

    sim_cb = report.simulated_cb
    sim_kpis = _kpi_grid(
        [
            _kpi_card(
                "SIMULATED CB tok/s", _fmt_float(_snapshot_value(sim_cb, "output_tokens_per_sec"))
            ),
            _kpi_card("SIMULATED CB RPS", _fmt_float(_snapshot_value(sim_cb, "rps"))),
            _kpi_card(
                "SIMULATED CB makespan (ms)", _fmt_float(_snapshot_value(sim_cb, "makespan_ms"))
            ),
            _kpi_card(
                "SIMULATED CB TTFT P50 (ms)", _fmt_float(_snapshot_value(sim_cb, "ttft_p50_ms"))
            ),
            _kpi_card(
                "SIMULATED CB TTFT P95 (ms)", _fmt_float(_snapshot_value(sim_cb, "ttft_p95_ms"))
            ),
            _kpi_card(
                "SIMULATED CB TPOT P50 (ms)", _fmt_float(_snapshot_value(sim_cb, "tpot_p50_ms"))
            ),
        ]
    )

    failures_html = _failures_block(report.failures)
    notes_html = _notes_block(report.notes)

    return "".join(
        [
            _section(
                "Gate status",
                _kpi_grid(
                    [
                        _kpi_card(
                            "Overall gate",
                            _badge(report.passed),
                            tone="good" if report.passed else "danger",
                        )
                    ]
                )
                + failures_html,
            ),
            _section("MEASURED baseline metrics", measured_kpis),
            _section("SIMULATED (llm_server) summary", sim_kpis),
            _section("Grouped comparison chart", chart),
            _section("Metric deltas and signed relative error", delta_table),
            _section("Rules", _rules_table(report)),
            _section("Notes", notes_html),
        ]
    )


# --------------------------------------------------------------------------- ladder render


def _render_ladder(report: ParityReport) -> str:
    steps = sorted(report.steps, key=lambda step: step.concurrency)
    x_labels = [f"c{step.concurrency}" for step in steps]
    tok_series: list[float | None] = []
    ttft_series: list[float | None] = []
    for step in steps:
        tok_series.append(step.measured_tok_s)
        if step.simulated_cb is not None:
            ttft_series.append(step.simulated_cb.output_tokens_per_sec)
        else:
            ttft_series.append(None)

    ttft_real: list[float | None] = [step.measured_ttft_p95_ms for step in steps]
    ttft_sim: list[float | None] = [
        step.simulated_cb.ttft_p95_ms if step.simulated_cb is not None else None for step in steps
    ]

    concurrency_to_index = {step.concurrency: index for index, step in enumerate(steps)}
    markers: list[tuple[int, str, str]] = []
    if report.measured_peak_concurrency in concurrency_to_index:
        markers.append(
            (
                concurrency_to_index[report.measured_peak_concurrency],
                f"measured peak c={report.measured_peak_concurrency}",
                _COLOR_REAL,
            )
        )
    if report.simulated_peak_concurrency in concurrency_to_index:
        markers.append(
            (
                concurrency_to_index[report.simulated_peak_concurrency],
                f"simulated peak c={report.simulated_peak_concurrency}",
                _COLOR_SIM_CB,
            )
        )

    tok_chart = _line_chart_svg(
        chart_title="Throughput (tok/s) vs concurrency: Real vs Sim (CB)",
        x_labels=x_labels,
        series=[
            ("Real (measured)", _COLOR_REAL, tok_series),
            ("Sim (CB)", _COLOR_SIM_CB, ttft_series),
        ],
        markers=markers,
        x_label="concurrency",
    )
    ttft_chart = _line_chart_svg(
        chart_title="TTFT P95 (ms) vs concurrency: Real vs Sim (CB)",
        x_labels=x_labels,
        series=[
            ("Real (measured)", _COLOR_REAL, ttft_real),
            ("Sim (CB)", _COLOR_SIM_CB, ttft_sim),
        ],
        markers=markers,
        x_label="concurrency",
    )

    measured_peak = report.measured_peak_concurrency
    simulated_peak = report.simulated_peak_concurrency
    if measured_peak is not None and simulated_peak is not None:
        shift = simulated_peak - measured_peak
        shift_label = f"{shift:+d}"
    else:
        shift_label = "-"
    measured_peak_label = measured_peak if measured_peak is not None else "-"
    simulated_peak_label = simulated_peak if simulated_peak is not None else "-"
    callout = (
        '<p class="callout">'
        f"<strong>MEASURED peak concurrency:</strong> {_esc(measured_peak_label)}"
        f" · <strong>SIMULATED peak concurrency:</strong> {_esc(simulated_peak_label)}"
        f" · <strong>Peak shift (sim - measured):</strong> {_esc(shift_label)}"
        "</p>"
    )

    step_rows: list[list[str]] = []
    for step in steps:
        cb = step.simulated_cb
        fcfs = step.simulated_fcfs
        step_rows.append(
            [
                _esc(step.concurrency),
                _fmt_float(step.measured_rps),
                _fmt_float(step.measured_tok_s),
                _fmt_float(step.measured_ttft_p50_ms),
                _fmt_float(step.measured_ttft_p95_ms),
                _fmt_float(step.measured_tpot_p50_ms),
                _fmt_float(step.measured_e2e_p95_ms),
                _fmt_float(_snapshot_value(cb, "output_tokens_per_sec")),
                _fmt_float(_snapshot_value(cb, "ttft_p50_ms")),
                _fmt_float(_snapshot_value(cb, "ttft_p95_ms")),
                _fmt_float(_snapshot_value(cb, "tpot_p50_ms")),
                _fmt_float(_snapshot_value(cb, "e2e_p95_ms")),
                _fmt_float(_snapshot_value(fcfs, "output_tokens_per_sec")),
            ]
        )
    if step_rows:
        step_table = _table(
            [
                "Concurrency",
                "MEASURED RPS",
                "MEASURED tok/s",
                "MEASURED TTFT P50 (ms)",
                "MEASURED TTFT P95 (ms)",
                "MEASURED TPOT P50 (ms)",
                "MEASURED E2E P95 (ms)",
                "SIM CB tok/s",
                "SIM CB TTFT P50 (ms)",
                "SIM CB TTFT P95 (ms)",
                "SIM CB TPOT P50 (ms)",
                "SIM CB E2E P95 (ms)",
                "SIM FCFS tok/s",
            ],
            step_rows,
            numeric_columns=set(range(13)),
        )
    else:
        step_table = '<p class="muted">No ladder steps recorded.</p>'

    return "".join(
        [
            _section(
                "Gate status",
                _kpi_grid(
                    [
                        _kpi_card(
                            "Overall gate",
                            _badge(report.passed),
                            tone="good" if report.passed else "danger",
                        ),
                        _kpi_card(
                            "MEASURED peak concurrency",
                            _esc(measured_peak if measured_peak is not None else "-"),
                        ),
                        _kpi_card(
                            "SIMULATED peak concurrency",
                            _esc(simulated_peak if simulated_peak is not None else "-"),
                        ),
                    ]
                )
                + _failures_block(report.failures),
            ),
            _section(
                "Concurrency ladder curves",
                callout + '<div class="charts">' + tok_chart + ttft_chart + "</div>",
            ),
            _section("Per-concurrency MEASURED vs SIMULATED details", step_table),
            _section("Rules", _rules_table(report)),
            _section("Notes", _notes_block(report.notes)),
        ]
    )


# --------------------------------------------------------------------------- shared blocks


def _failures_block(failures: list[str]) -> str:
    if not failures:
        return '<p class="muted">No failures recorded.</p>'
    entries = "".join(f"<li>{_esc(item)}</li>" for item in failures)
    return f'<ul class="failures">{entries}</ul>'


def _notes_block(notes: list[str]) -> str:
    if not notes:
        return '<p class="muted">No notes recorded.</p>'
    entries = "".join(f"<li>{_esc(item)}</li>" for item in notes)
    return f'<ul class="notes">{entries}</ul>'


def _rules_table(report: ParityReport) -> str:
    rules = report.rules
    rows = [
        [_esc(key), _esc(value if value is not None else "-")]
        for key, value in (
            ("max_makespan_err_pct", rules.max_makespan_err_pct),
            ("max_ttft_p50_err_pct", rules.max_ttft_p50_err_pct),
            ("max_ttft_p95_err_pct", rules.max_ttft_p95_err_pct),
            ("max_tpot_p50_err_pct", rules.max_tpot_p50_err_pct),
            ("max_e2e_p95_err_pct", rules.max_e2e_p95_err_pct),
            ("max_throughput_err_pct", rules.max_throughput_err_pct),
        )
    ]
    return _table(["Rule", "Limit (%)"], rows)


# --------------------------------------------------------------------------- trace render


def _render_trace(trace: BenchmarkTrace) -> str:
    requests = list(trace.requests)
    ok_requests = [record for record in requests if record.ok]
    failed_requests = [record for record in requests if not record.ok]

    reasoning_chunks = sum(record.reasoning_chunks for record in requests)
    content_chunks = sum(record.content_chunks for record in requests)
    total_chunks = reasoning_chunks + content_chunks

    cached_tokens = sum(
        record.cached_tokens
        for record in requests
        if record.cached_tokens is not None and record.cached_tokens > 0
    )
    prompt_tokens = sum(
        record.prompt_tokens
        for record in requests
        if record.prompt_tokens is not None and record.prompt_tokens > 0
    )
    cache_hit_ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else None

    prefix_counts: dict[str, int] = {}
    for record in requests:
        key = record.prefix_group if record.prefix_group else "none"
        prefix_counts[key] = prefix_counts.get(key, 0) + 1

    trace_meta = (
        f'<p class="callout">'
        f"<strong>Trace scenario:</strong> {_esc(trace.scenario)}"
        f" · <strong>Target:</strong> {_esc(trace.target_url)}"
        f" · <strong>Schema:</strong> {_esc(trace.schema_version)}"
        "</p>"
    )
    trace_kpis = _kpi_grid(
        [
            _kpi_card("Trace requests", _esc(len(requests))),
            _kpi_card(
                "Trace ok / failed",
                f"{_esc(len(ok_requests))} / {_esc(len(failed_requests))}",
            ),
            _kpi_card(
                "Reasoning chunks",
                _esc(reasoning_chunks),
                hint=_fmt_float(
                    (reasoning_chunks / total_chunks * 100.0) if total_chunks > 0 else None, 1
                )
                + "%",
            ),
            _kpi_card(
                "Content chunks",
                _esc(content_chunks),
                hint=_fmt_float(
                    (content_chunks / total_chunks * 100.0) if total_chunks > 0 else None, 1
                )
                + "%",
            ),
            _kpi_card("Cached tokens", _esc(cached_tokens)),
            _kpi_card(
                "Prefix cache hit ratio",
                _fmt_float(cache_hit_ratio * 100.0 if cache_hit_ratio is not None else None, 1)
                + "%",
            ),
        ]
    )

    chunk_svg = _share_bar_svg(
        chart_title="Reasoning chunks vs content chunks",
        segments=[
            ("reasoning_chunks", float(reasoning_chunks), _COLOR_REASONING),
            ("content_chunks", float(content_chunks), _COLOR_CONTENT),
        ],
    )
    cache_svg = _share_bar_svg(
        chart_title="Prefix cache token hit ratio (cached vs uncached prompt tokens)",
        segments=[
            ("cached_tokens", float(cached_tokens), _COLOR_CACHE),
            (
                "uncached_prompt_tokens",
                float(max(prompt_tokens - cached_tokens, 0)),
                "#64748b",
            ),
        ],
    )

    prefix_rows = [[_esc(group), _esc(count)] for group, count in sorted(prefix_counts.items())]
    prefix_table = (
        _table(["Prefix group", "Requests"], prefix_rows, numeric_columns={1})
        if prefix_rows
        else '<p class="muted">No prefix group data recorded.</p>'
    )

    latency_rows: list[list[str]] = []
    report = trace.report
    for label, stats in (
        ("TTFT (ms)", report.ttft_ms),
        ("ITL (ms)", report.itl_ms),
        ("E2E (ms)", report.e2e_ms),
    ):
        if stats is None:
            latency_rows.append([label, "-", "-", "-", "-", "-", "-", "-"])
            continue
        latency_rows.append(
            [
                label,
                _esc(stats.count),
                _fmt_float(stats.mean),
                _fmt_float(stats.p50),
                _fmt_float(stats.p95),
                _fmt_float(stats.p99),
                _fmt_float(stats.min),
                _fmt_float(stats.max),
            ]
        )
    latency_table = _table(
        ["Metric", "Count", "Mean", "P50", "P95", "P99", "Min", "Max"],
        latency_rows,
        numeric_columns={1, 2, 3, 4, 5, 6, 7},
    )

    ttft_values = [record.ttft_ms for record in ok_requests if record.ttft_ms is not None]
    first_content_values = [
        record.first_content_ms for record in ok_requests if record.first_content_ms is not None
    ]
    tpot_values = [record.tpot_ms for record in ok_requests if record.tpot_ms is not None]
    e2e_values = [record.e2e_ms for record in ok_requests if record.e2e_ms is not None]

    def _avg(values: list[float]) -> float | None:
        return (sum(values) / len(values)) if values else None

    per_request_summary_rows = [
        ["Mean TTFT (ms)", _fmt_float(_avg(ttft_values))],
        ["Mean first content (ms)", _fmt_float(_avg(first_content_values))],
        ["Mean TPOT (ms)", _fmt_float(_avg(tpot_values))],
        ["Mean E2E (ms)", _fmt_float(_avg(e2e_values))],
    ]
    per_request_table = _table(
        ["Per-request latency summary", "Value"],
        [[_esc(label), value] for label, value in per_request_summary_rows],
        numeric_columns={1},
    )

    request_rows: list[list[str]] = []
    for record in requests:
        request_rows.append(
            [
                _esc(record.request_id),
                _badge(record.ok),
                _fmt_float(record.ttft_ms),
                _fmt_float(record.first_content_ms),
                _fmt_float(record.tpot_ms),
                _fmt_float(record.e2e_ms),
                _esc(record.reasoning_chunks),
                _esc(record.content_chunks),
                _esc(record.cached_tokens if record.cached_tokens is not None else "-"),
                _esc(record.prefix_group or "-"),
                _esc(record.error_type or "-"),
            ]
        )
    if request_rows:
        request_table = _table(
            [
                "Request ID",
                "Status",
                "TTFT (ms)",
                "First content (ms)",
                "TPOT (ms)",
                "E2E (ms)",
                "Reasoning chunks",
                "Content chunks",
                "Cached tokens",
                "Prefix group",
                "Error",
            ],
            request_rows,
            numeric_columns={2, 3, 4, 5, 6, 7, 8},
        )
    else:
        request_table = '<p class="muted">No per-request trace records.</p>'

    return "".join(
        [
            _section("Trace overview", trace_meta + trace_kpis),
            _section("Reasoning vs content chunks", chunk_svg),
            _section("Prefix cache and prefix groups", cache_svg + prefix_table),
            _section("Latency statistics (ms)", latency_table + per_request_table),
            _section("Per-request trace", request_table),
        ]
    )


# --------------------------------------------------------------------------- public API


def detect_parity_report(payload: dict[str, Any]) -> bool:
    """Return True if a decoded JSON mapping matches the ParityReport contract."""
    if not isinstance(payload, dict):
        return False
    kind = payload.get("kind")
    if kind not in ("single", "ladder"):
        return False
    for key in _REQUIRED_NONEMPTY:
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            return False
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        return False
    return True


def load_parity_report(path: str | Path) -> ParityReport:
    """Load and validate a ParityReport JSON file from disk."""
    raw_text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid parity report JSON: {exc}") from exc
    if not detect_parity_report(payload):
        raise ValueError("JSON file is not a valid ParityReport payload")
    try:
        return ParityReport.from_dict(payload)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid ParityReport structure: {exc}") from exc


def render_parity_html(
    report: ParityReport,
    *,
    trace: BenchmarkTrace | None = None,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render a standalone offline HTML5 + inline SVG Real-vs-Sim parity dashboard."""
    if not isinstance(report, ParityReport):
        raise TypeError(f"unsupported report type: {type(report).__name__}")
    if trace is not None and not isinstance(trace, BenchmarkTrace):
        raise TypeError(f"trace must be a BenchmarkTrace, got {type(trace).__name__}")

    display_title = title if title else (report.title or f"infer-bench parity · {report.kind}")
    meta = _render_header_meta(report)
    provenance_section = _section(
        "Provenance and model traceability",
        _table(["Field", "Value"], _provenance_rows(report.provenance)),
    )
    if report.kind == "single":
        body = _render_single(report)
    else:
        body = _render_ladder(report)

    trace_section = _render_trace(trace) if trace is not None else ""
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(display_title)}</title>
<style>
{_CSS}
</style>
</head>
<body>
<div class="page">
<header class="page-header">
<div class="eyebrow">real vs sim parity · {_esc(report.kind)}</div>
<h1>{_esc(display_title)}</h1>
{meta}
</header>
<main>
{provenance_section}
{body}
{trace_section}
</main>
<footer>infer-bench · measured vs simulated parity report · offline · zero external assets</footer>
</div>
</body>
</html>
"""
    return _redact(document, api_key)


def write_parity_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    trace_path: str | Path | None = None,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a ParityReport JSON artifact and write its standalone HTML dashboard."""
    report = load_parity_report(input_path)
    trace: BenchmarkTrace | None = None
    if trace_path is not None:
        trace_text = Path(trace_path).read_text(encoding="utf-8")
        try:
            trace_payload = json.loads(trace_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid trace JSON: {exc}") from exc
        if not isinstance(trace_payload, dict):
            raise ValueError("trace JSON must be an object")
        try:
            trace = BenchmarkTrace.from_dict(trace_payload)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid BenchmarkTrace structure: {exc}") from exc

    document = render_parity_html(report, trace=trace, title=title, api_key=api_key)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination
