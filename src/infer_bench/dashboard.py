"""Offline zero-dependency HTML/SVG dashboard renderer (V6A)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Literal

from infer_bench._redaction import redact_text, redact_value
from infer_bench.schemas import (
    BenchmarkReport,
    LatencyStats,
    PrefixCacheComparison,
    SuiteReport,
    SweepReport,
)

ReportKind = Literal["run", "suite", "sweep"]
AnyReport = BenchmarkReport | SuiteReport | SweepReport

_SWEEP_KEYS = frozenset({"steps", "concurrencies", "rules"})
_SUITE_KEYS = frozenset({"results", "engines", "rounds"})
_RUN_KEYS = frozenset({"total_requests", "output_tokens_per_sec"})
_PREFIX_AB_REQUIRED = frozenset(
    {
        "schema_version",
        "scenario",
        "target_url",
        "provenance",
        "cold_ttft_p50_ms",
        "warm_ttft_p50_ms",
        "ttft_p50_speedup",
        "warm_cache_hit_rate",
    }
)
_PREFIX_AB_CONFLICT = frozenset(
    {"total_requests", "results", "steps", "before_parity", "cost_model_version"}
)

_REPORT_CLASSES: dict[ReportKind, Any] = {
    "run": BenchmarkReport,
    "suite": SuiteReport,
    "sweep": SweepReport,
}

_PALETTE = ("#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#fb7185")

_FONT_STACK = (
    'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, '
    "sans-serif"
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
}}
.meta strong {{ color: var(--text); font-weight: 600; margin-right: 4px; }}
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
.cell-metrics {{
  font-size: 11px;
  color: var(--muted);
  margin-top: 4px;
  white-space: nowrap;
}}
.muted {{ color: var(--dim); }}
.failures {{ margin: 0; padding-left: 18px; }}
.failures li {{ margin: 4px 0; word-break: break-word; }}
.failures .who {{ color: var(--muted); font-weight: 600; margin-right: 4px; }}
footer {{ margin-top: 26px; color: var(--dim); font-size: 11px; text-align: center; }}
""".strip()


# --------------------------------------------------------------------------- helpers


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_float(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{digits}f}"


def _fmt_percent(ratio: float | None) -> str:
    if ratio is None or not math.isfinite(ratio):
        return "-"
    return f"{ratio * 100:.2f}%"


def _badge(passed: bool) -> str:
    label = "PASS" if passed else "FAIL"
    cls = "pass" if passed else "fail"
    return f'<span class="badge {cls}">{label}</span>'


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


def _failures_html(items: list[tuple[str, str]]) -> str:
    if not items:
        return '<p class="muted">No failures recorded.</p>'
    entries = "".join(
        f'<li><span class="who">{_esc(who)}</span>{_esc(message)}</li>' for who, message in items
    )
    return f'<ul class="failures">{entries}</ul>'


def _redact(text: str, api_key: str | None) -> str:
    return redact_text(text, api_key)


# --------------------------------------------------------------------------- SVG charts


def _line_chart_svg(
    *,
    chart_title: str,
    x_labels: list[str],
    series: list[tuple[str, str, list[float | None]]],
    threshold: tuple[float, str] | None = None,
    x_label: str = "",
    width: int = 640,
    height: int = 280,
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
    candidates = list(finite_values)
    if threshold is not None and math.isfinite(threshold[0]):
        candidates.append(threshold[0])
    if candidates:
        raw_min = min(candidates)
        raw_max = max(candidates)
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
        parts.append(
            f'<rect x="{legend_x}" y="32" width="10" height="10" rx="2" fill="{color}"/>'
        )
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

    if threshold is not None and math.isfinite(threshold[0]):
        tval, tlabel = threshold
        ty = _y(tval)
        parts.append(
            f'<line x1="{left}" y1="{ty:.1f}" x2="{left + plot_w}" y2="{ty:.1f}" '
            f'stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        parts.append(
            f'<text x="{left + plot_w - 4}" y="{ty - 6:.1f}" fill="#f87171" font-size="10" '
            f'text-anchor="end">{_esc(tlabel)}</text>'
        )

    if n_points == 0:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" fill="#64748b" '
            f'font-size="12" text-anchor="middle">No step data available</text>'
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


def _bar_chart_svg(
    *,
    chart_title: str,
    categories: list[str],
    groups: list[str],
    values: dict[tuple[str, str], float | None],
    width: int = 720,
    height: int = 340,
) -> str:
    left, right, bottom = 64, 24, 56
    plot_w = width - left - right

    legend_lines: list[list[tuple[str, str]]] = [[]]
    cursor = left
    for gindex, group in enumerate(groups):
        item_w = 20 + len(str(group)) * 7 + 16
        if legend_lines[-1] and cursor + item_w > left + plot_w:
            legend_lines.append([])
            cursor = left
        legend_lines[-1].append((group, _PALETTE[gindex % len(_PALETTE)]))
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
            f'font-size="12" text-anchor="middle">No data available</text>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    band = plot_w / len(categories)
    slot = (band * 0.78) / len(groups)
    for cindex, category in enumerate(categories):
        band_x = left + cindex * band
        parts.append(
            f'<text x="{band_x + band / 2:.1f}" y="{top + plot_h + 18}" fill="#94a3b8" '
            f'font-size="11" text-anchor="middle">{_esc(category)}</text>'
        )
        for gindex, group in enumerate(groups):
            value = values.get((category, group))
            bar_x = band_x + band * 0.11 + gindex * slot
            bar_w = max(slot * 0.86, 1.0)
            color = _PALETTE[gindex % len(_PALETTE)]
            if value is not None and math.isfinite(value) and value >= 0:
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


def _quantile_chart_svg(
    rows: list[tuple[str, LatencyStats | None]],
    *,
    width: int = 720,
) -> str:
    left, right, top, row_h = 104, 92, 56, 66
    height = top + len(rows) * row_h + 12
    track_w = width - left - right
    quantile_defs = (("p50", "#38bdf8"), ("p95", "#fbbf24"), ("p99", "#f87171"))

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Latency quantile distribution" class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0f172a" rx="8"/>',
        '<text x="16" y="22" fill="#e2e8f0" font-size="14" font-weight="600">'
        "Latency quantiles p50 / p95 / p99 (ms, bars scaled per metric)</text>",
    ]

    legend_x = 16
    for name, color in quantile_defs:
        parts.append(
            f'<rect x="{legend_x}" y="32" width="10" height="10" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 15}" y="41" fill="#cbd5e1" font-size="11">{name}</text>'
        )
        legend_x += 64

    for rindex, (row_label, stats) in enumerate(rows):
        row_y = top + rindex * row_h
        parts.append(
            f'<text x="16" y="{row_y + 28}" fill="#cbd5e1" font-size="12">'
            f"{_esc(row_label)}</text>"
        )
        if stats is None:
            parts.append(
                f'<text x="{left}" y="{row_y + 28}" fill="#64748b" font-size="12">-</text>'
            )
            continue
        quantiles = (
            (stats.p50, quantile_defs[0][1]),
            (stats.p95, quantile_defs[1][1]),
            (stats.p99, quantile_defs[2][1]),
        )
        finite_quantiles = [value for value, _color in quantiles if math.isfinite(value)]
        row_max = max(finite_quantiles) if finite_quantiles else 0.0
        for qindex, (value, color) in enumerate(quantiles):
            bar_y = row_y + 8 + qindex * 18
            if math.isfinite(value) and row_max > 0 and value > 0:
                bar_w = max(track_w * (value / row_max), 2.0)
            else:
                bar_w = 0.0
            if bar_w > 0:
                parts.append(
                    f'<rect x="{left}" y="{bar_y}" width="{bar_w:.1f}" height="13" '
                    f'rx="2" fill="{color}"/>'
                )
                text_x = left + bar_w + 6
            else:
                text_x = left + 4
            parts.append(
                f'<text x="{text_x:.1f}" y="{bar_y + 11}" fill="{color}" '
                f'font-size="10">{_fmt_float(value, 2)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------------------- report renderers


def _render_run(report: BenchmarkReport) -> tuple[str, str]:
    meta = (
        f"<span><strong>Scenario</strong>{_esc(report.scenario)}</span>"
        f"<span><strong>Target</strong>{_esc(report.target_url)}</span>"
    )
    error_tone = "warn" if report.error_rate > 0 else ""
    kpis = _kpi_grid(
        [
            _kpi_card("Output tok/s", _fmt_float(report.output_tokens_per_sec)),
            _kpi_card("Requests/s", _fmt_float(report.rps)),
            _kpi_card(
                "Error rate",
                _fmt_float(report.error_rate, 4),
                hint=_esc(_fmt_percent(report.error_rate)),
                tone=error_tone,
            ),
            _kpi_card("Total requests", _esc(report.total_requests)),
            _kpi_card("Completed", _esc(report.completed_requests)),
            _kpi_card("Failed", _esc(report.failed_requests)),
            _kpi_card("Duration (s)", _fmt_float(report.duration_s)),
        ]
    )

    chart = _quantile_chart_svg(
        [
            ("TTFT (ms)", report.ttft_ms),
            ("ITL (ms)", report.itl_ms),
            ("E2E (ms)", report.e2e_ms),
        ]
    )

    latency_rows: list[list[str]] = []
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
                str(stats.count),
                _fmt_float(stats.mean),
                _fmt_float(stats.p50),
                _fmt_float(stats.p95),
                _fmt_float(stats.p99),
                _fmt_float(stats.min),
                _fmt_float(stats.max),
            ]
        )
    latency_table = _table(
        ["Metric", "Count", "Mean", "p50", "p95", "p99", "Min", "Max"],
        latency_rows,
        numeric_columns={1, 2, 3, 4, 5, 6, 7},
    )

    if report.errors:
        error_rows = [[_esc(key), _esc(count)] for key, count in report.errors.items()]
        errors_html = _table(["Error key", "Count"], error_rows, numeric_columns={1})
    else:
        errors_html = '<p class="muted">No errors recorded.</p>'

    body = "".join(
        [
            _section("Key metrics", kpis),
            _section("Latency quantile distribution", chart),
            _section("Latency statistics (ms)", latency_table),
            _section("Errors by category", errors_html),
        ]
    )
    return meta, body


def _render_suite(report: SuiteReport) -> tuple[str, str]:
    meta = (
        f"<span><strong>Suite</strong>{_esc(report.name)}</span>"
        f"<span><strong>Target</strong>{_esc(report.target_url)}</span>"
        f"<span><strong>Engines</strong>{_esc(', '.join(report.engines))}</span>"
        f"<span><strong>Rounds</strong>{_esc(report.rounds)}"
        f" (warmup {_esc(report.warmup_rounds)})</span>"
        f"<span><strong>Status</strong>{_badge(report.passed)}</span>"
    )

    total = len(report.results)
    passed_count = sum(1 for result in report.results if result.passed)
    kpis = _kpi_grid(
        [
            _kpi_card(
                "Overall",
                _badge(report.passed),
                tone="good" if report.passed else "danger",
            ),
            _kpi_card("Engines", _esc(len(report.engines))),
            _kpi_card("Result rows", _esc(total)),
            _kpi_card("Passed", _esc(passed_count), tone="good" if passed_count else ""),
            _kpi_card(
                "Failed",
                _esc(total - passed_count),
                tone="danger" if total - passed_count else "",
            ),
        ]
    )

    cases: list[str] = []
    for result in report.results:
        if result.case not in cases:
            cases.append(result.case)
    engines = list(report.engines)
    for result in report.results:
        if result.engine not in engines:
            engines.append(result.engine)

    tok_values: dict[tuple[str, str], float | None] = {}
    ttft_values: dict[tuple[str, str], float | None] = {}
    lookup: dict[tuple[str, str], Any] = {}
    for result in report.results:
        key = (result.case, result.engine)
        lookup[key] = result
        if result.median_report is not None:
            tok_values[key] = result.median_report.output_tokens_per_sec
            ttft_stats = result.median_report.ttft_ms
            ttft_values[key] = ttft_stats.p95 if ttft_stats is not None else None
        else:
            tok_values[key] = None
            ttft_values[key] = None

    charts = (
        '<div class="charts">'
        + _bar_chart_svg(
            chart_title="Median throughput by case and engine (tok/s)",
            categories=cases,
            groups=engines,
            values=tok_values,
        )
        + _bar_chart_svg(
            chart_title="Median TTFT P95 by case and engine (ms)",
            categories=cases,
            groups=engines,
            values=ttft_values,
        )
        + "</div>"
    )

    if cases:
        matrix_rows: list[list[str]] = []
        for case in cases:
            row = [_esc(case)]
            for engine in engines:
                result = lookup.get((case, engine))
                if result is None:
                    row.append('<span class="muted">—</span>')
                    continue
                cell = [_badge(result.passed)]
                if result.median_report is not None:
                    rep = result.median_report
                    ttft = rep.ttft_ms.p95 if rep.ttft_ms is not None else None
                    cell.append(
                        f'<div class="cell-metrics">TTFT {_fmt_float(ttft, 1)} ms · '
                        f"{_fmt_float(rep.output_tokens_per_sec, 1)} tok/s</div>"
                    )
                else:
                    cell.append('<div class="cell-metrics muted">no report</div>')
                row.append("".join(cell))
            matrix_rows.append(row)
        matrix_html = _table(["Case", *engines], matrix_rows)
    else:
        matrix_html = '<p class="muted">No suite results recorded.</p>'

    failure_items = [
        (f"{result.case} / {result.engine}", message)
        for result in report.results
        for message in (
            result.failures or (result.compare.failures if result.compare is not None else [])
        )
    ]

    body = "".join(
        [
            _section("Summary", kpis),
            _section("Engine and scenario comparison", charts),
            _section("Result matrix", matrix_html),
            _section("Failure reasons", _failures_html(failure_items)),
        ]
    )
    return meta, body


def _render_sweep(report: SweepReport) -> tuple[str, str]:
    rules = report.rules
    safe_label = "NONE" if report.max_safe_concurrency is None else str(report.max_safe_concurrency)
    meta = (
        f"<span><strong>Scenario</strong>{_esc(report.scenario)}</span>"
        f"<span><strong>Engine</strong>{_esc(report.engine)}</span>"
        f"<span><strong>Target</strong>{_esc(report.target_url)}</span>"
        f"<span><strong>Stopped early</strong>"
        f"{_esc('yes' if report.stopped_early else 'no')}</span>"
    )

    kpis = _kpi_grid(
        [
            _kpi_card(
                "Max safe concurrency",
                _esc(safe_label),
                tone="good" if report.max_safe_concurrency is not None else "danger",
            ),
            _kpi_card("Peak safe tok/s", _fmt_float(report.peak_safe_tok_s)),
            _kpi_card("SLO max TTFT P95 (ms)", _fmt_float(rules.max_ttft_p95_ms)),
            _kpi_card("SLO max ITL P95 (ms)", _fmt_float(rules.max_itl_p95_ms)),
            _kpi_card("SLO max E2E P95 (ms)", _fmt_float(rules.max_e2e_p95_ms)),
            _kpi_card("SLO max error rate", _fmt_float(rules.max_error_rate, 4)),
            _kpi_card("Stopped early", "yes" if report.stopped_early else "no"),
        ]
    )

    steps = list(report.steps)
    x_labels = [str(step.concurrency) for step in steps]
    ttft_series: list[float | None] = []
    tok_series: list[float | None] = []
    for step in steps:
        rep = step.report
        if rep is not None and rep.ttft_ms is not None:
            ttft_series.append(rep.ttft_ms.p95)
        else:
            ttft_series.append(None)
        tok_series.append(rep.output_tokens_per_sec if rep is not None else None)

    threshold: tuple[float, str] | None = None
    if rules.max_ttft_p95_ms is not None:
        threshold = (
            rules.max_ttft_p95_ms,
            f"SLO {_fmt_float(rules.max_ttft_p95_ms, 1)} ms",
        )

    charts = (
        '<div class="charts">'
        + _line_chart_svg(
            chart_title="TTFT P95 (ms) vs concurrency",
            x_labels=x_labels,
            series=[("TTFT P95 (ms)", "#38bdf8", ttft_series)],
            threshold=threshold,
            x_label="concurrency",
        )
        + _line_chart_svg(
            chart_title="Output throughput (tok/s) vs concurrency",
            x_labels=x_labels,
            series=[("Output tok/s", "#34d399", tok_series)],
            x_label="concurrency",
        )
        + "</div>"
    )

    note_bits: list[str] = []
    if report.max_safe_concurrency is None:
        note_bits.append("No concurrency step satisfied all SLO constraints.")
    if report.stopped_early:
        note_bits.append("Sweep stopped early after the first SLO violation.")
    note_html = "".join(f'<p class="legend-note">{_esc(bit)}</p>' for bit in note_bits)

    step_rows: list[list[str]] = []
    for step in steps:
        rep = step.report
        ttft = rep.ttft_ms.p95 if rep is not None and rep.ttft_ms is not None else None
        itl = rep.itl_ms.p95 if rep is not None and rep.itl_ms is not None else None
        e2e = rep.e2e_ms.p95 if rep is not None and rep.e2e_ms is not None else None
        tok = rep.output_tokens_per_sec if rep is not None else None
        error_rate = rep.error_rate if rep is not None else None
        if step.failures:
            failures_cell = "<br>".join(_esc(item) for item in step.failures)
        else:
            failures_cell = '<span class="muted">-</span>'
        step_rows.append(
            [
                _esc(step.concurrency),
                _badge(step.passed),
                _fmt_float(ttft),
                _fmt_float(itl),
                _fmt_float(e2e),
                _fmt_float(tok),
                _fmt_float(error_rate, 4),
                failures_cell,
            ]
        )
    steps_table = _table(
        [
            "Concurrency",
            "Status",
            "TTFT P95 (ms)",
            "ITL P95 (ms)",
            "E2E P95 (ms)",
            "Output tok/s",
            "Error rate",
            "Failure reasons",
        ],
        step_rows,
        numeric_columns={0, 2, 3, 4, 5, 6},
    )

    failure_items = [
        (f"c{step.concurrency}", message) for step in steps for message in step.failures
    ]

    body = "".join(
        [
            _section("Safe knee and SLO thresholds", kpis + note_html),
            _section("Concurrency ladder curves", charts),
            _section("Step details", steps_table),
            _section("Failure reasons", _failures_html(failure_items)),
        ]
    )
    return meta, body


def detect_report_kind(payload: dict[str, Any]) -> ReportKind:
    """Detect whether a decoded JSON report dict is a run, suite, or sweep report."""
    if not isinstance(payload, dict):
        raise ValueError(
            f"report payload must be a JSON object, got {type(payload).__name__}"
        )
    keys = set(payload.keys())
    if _SWEEP_KEYS <= keys:
        return "sweep"
    if _SUITE_KEYS <= keys:
        return "suite"
    if _RUN_KEYS <= keys:
        return "run"
    raise ValueError("unrecognized report structure: expected a run, suite, or sweep payload")


def load_report_artifact(path: str | Path) -> tuple[ReportKind, AnyReport]:
    """Load and parse a run, suite, or sweep JSON artifact from disk."""
    raw_text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    kind = detect_report_kind(payload)
    report_cls = _REPORT_CLASSES[kind]
    return kind, report_cls.from_dict(payload)


def _render_document(
    *,
    kind: str,
    display_title: str,
    meta: str,
    body: str,
    api_key: str | None,
) -> str:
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
<div class="eyebrow">{_esc(kind)} report</div>
<h1>{_esc(display_title)}</h1>
<div class="meta">{meta}</div>
</header>
<main>
{body}
</main>
<footer>infer-bench · offline self-contained report · zero external assets</footer>
</div>
</body>
</html>
"""
    return _redact(document, api_key)


def render_dashboard_html(
    report: AnyReport,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render a self-contained offline HTML5 + inline SVG report document."""
    if isinstance(report, SweepReport):
        kind = "sweep"
        default_title = f"infer-bench sweep · {report.scenario}"
        meta, body = _render_sweep(report)
    elif isinstance(report, SuiteReport):
        kind = "suite"
        default_title = f"infer-bench suite · {report.name}"
        meta, body = _render_suite(report)
    elif isinstance(report, BenchmarkReport):
        kind = "run"
        default_title = f"infer-bench run · {report.scenario}"
        meta, body = _render_run(report)
    else:
        raise TypeError(f"unsupported report type: {type(report).__name__}")

    display_title = title if title else default_title
    return _render_document(
        kind=kind,
        display_title=display_title,
        meta=meta,
        body=body,
        api_key=api_key,
    )


def write_dashboard_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a report JSON artifact and write its standalone HTML dashboard."""
    _kind, report = load_report_artifact(input_path)
    document = render_dashboard_html(report, title=title, api_key=api_key)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination


def detect_prefix_ab_report(payload: Any) -> bool:
    """Return True when a decoded JSON object matches PrefixCacheComparison."""
    if not isinstance(payload, dict):
        return False
    keys = set(payload.keys())
    return _PREFIX_AB_REQUIRED <= keys and not (_PREFIX_AB_CONFLICT & keys)


def load_prefix_ab_report(path: str | Path) -> PrefixCacheComparison:
    """Load and validate a PrefixCacheComparison JSON artifact from disk."""
    raw_text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if not detect_prefix_ab_report(payload):
        raise ValueError(
            "unrecognized prefix-ab structure: expected a PrefixCacheComparison payload"
        )
    return PrefixCacheComparison.from_dict(payload)


def render_prefix_ab_html(
    comparison: PrefixCacheComparison,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render an offline HTML5 + inline SVG dashboard for a PrefixCacheComparison."""
    if not isinstance(comparison, PrefixCacheComparison):
        raise TypeError(f"unsupported prefix-ab report type: {type(comparison).__name__}")
    redacted = PrefixCacheComparison.from_dict(redact_value(comparison.to_dict(), api_key))
    prov = redacted.provenance
    source_label = prov.source.upper() if prov.source else "MEASURED"
    meta = "".join(
        [
            f"<span><strong>Scenario</strong>{_esc(redacted.scenario)}</span>",
            f"<span><strong>Target</strong>{_esc(redacted.target_url)}</span>",
            f"<span><strong>Model</strong>{_esc(prov.model or '-')}</span>",
            f"<span><strong>Runtime</strong>{_esc(prov.runtime or '-')}</span>",
            f"<span><strong>TTFT mode</strong>{_esc(prov.ttft_mode or '-')}</span>",
            (
                '<span><strong>Source</strong><span class="badge pass">'
                f"{_esc(source_label)}</span></span>"
            ),
        ]
    )

    speedup = redacted.ttft_p50_speedup
    reduction = redacted.ttft_p50_reduction_pct
    if speedup is not None and math.isfinite(speedup):
        speedup_str = f"{speedup:.2f}x"
        speedup_tone = "good" if speedup > 1.0 else "warn"
    else:
        speedup_str = "-"
        speedup_tone = "warn"
    reduction_hint = (
        f"{reduction:+.1f}% TTFT P50 change"
        if reduction is not None and math.isfinite(reduction)
        else "Cold or warm TTFT P50 unavailable"
    )
    hit_rate_hint = (
        f"{redacted.warm_cached_tokens_total} / {redacted.warm_prompt_tokens_total} prompt tokens"
    )
    kpis = _kpi_grid(
        [
            _kpi_card(
                "Cold TTFT P50",
                f"{_fmt_float(redacted.cold_ttft_p50_ms)} ms",
                hint="cache_prompt=false",
            ),
            _kpi_card(
                "Warm TTFT P50",
                f"{_fmt_float(redacted.warm_ttft_p50_ms)} ms",
                hint="cache_prompt=true",
            ),
            _kpi_card(
                "TTFT P50 Speedup",
                _esc(speedup_str),
                hint=_esc(reduction_hint),
                tone=speedup_tone,
            ),
            _kpi_card(
                "Warm Cache Hit Rate",
                _esc(_fmt_percent(redacted.warm_cache_hit_rate)),
                hint=_esc(hit_rate_hint),
                tone="good" if redacted.warm_cache_hit_rate > 0.0 else "",
            ),
        ]
    )

    cold_group = "Cold (cache_prompt=false)"
    warm_group = "Warm (cache_prompt=true)"
    ttft_chart = _bar_chart_svg(
        chart_title="Cold vs Warm TTFT (ms)",
        categories=["TTFT P50", "TTFT P95"],
        groups=[cold_group, warm_group],
        values={
            ("TTFT P50", cold_group): redacted.cold_ttft_p50_ms,
            ("TTFT P50", warm_group): redacted.warm_ttft_p50_ms,
            ("TTFT P95", cold_group): redacted.cold_ttft_p95_ms,
            ("TTFT P95", warm_group): redacted.warm_ttft_p95_ms,
        },
    )
    uncached_tokens = max(
        redacted.warm_prompt_tokens_total - redacted.warm_cached_tokens_total,
        0,
    )
    token_group = "Warm tokens"
    token_chart = _bar_chart_svg(
        chart_title="Warm Prompt Cache Tokens",
        categories=["Cached", "Uncached", "Total"],
        groups=[token_group],
        values={
            ("Cached", token_group): float(redacted.warm_cached_tokens_total),
            ("Uncached", token_group): float(uncached_tokens),
            ("Total", token_group): float(redacted.warm_prompt_tokens_total),
        },
    )
    charts = f'<div class="charts">{ttft_chart}{token_chart}</div>'

    p95_delta = (
        f"{redacted.warm_ttft_p95_ms - redacted.cold_ttft_p95_ms:+.2f} ms"
        if redacted.cold_ttft_p95_ms is not None
        and redacted.warm_ttft_p95_ms is not None
        and math.isfinite(redacted.cold_ttft_p95_ms)
        and math.isfinite(redacted.warm_ttft_p95_ms)
        else "-"
    )
    rows = [
        [
            "TTFT P50 (ms)",
            _esc(_fmt_float(redacted.cold_ttft_p50_ms)),
            _esc(_fmt_float(redacted.warm_ttft_p50_ms)),
            _esc(f"{speedup_str} ({reduction_hint})"),
        ],
        [
            "TTFT P95 (ms)",
            _esc(_fmt_float(redacted.cold_ttft_p95_ms)),
            _esc(_fmt_float(redacted.warm_ttft_p95_ms)),
            _esc(p95_delta),
        ],
        [
            "Warm Prompt Tokens",
            "-",
            _esc(
                f"{redacted.warm_cached_tokens_total} cached / "
                f"{redacted.warm_prompt_tokens_total} total"
            ),
            _esc(f"hit rate {_fmt_percent(redacted.warm_cache_hit_rate)}"),
        ],
        [
            "Trace Artifacts",
            _esc(redacted.cold_trace_path or "-"),
            _esc(redacted.warm_trace_path or "-"),
            _esc(f"schema v{redacted.schema_version}"),
        ],
    ]
    detail_table = _table(
        ["Metric", "Cold (cache_prompt=false)", "Warm (cache_prompt=true)", "Delta / Detail"],
        rows,
        numeric_columns={1, 2},
    )
    body = "".join(
        [
            _section("Prefix cache A/B summary", kpis),
            _section("TTFT & cache token breakdown", charts),
            _section("Paired run details", detail_table),
        ]
    )
    display_title = (
        _redact(title, api_key) if title else f"infer-bench prefix-ab · {redacted.scenario}"
    )
    return _render_document(
        kind="prefix-ab",
        display_title=display_title,
        meta=meta,
        body=body,
        api_key=api_key,
    )


def write_prefix_ab_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a PrefixCacheComparison JSON artifact and write its standalone HTML dashboard."""
    comparison = load_prefix_ab_report(input_path)
    document = render_prefix_ab_html(comparison, title=title, api_key=api_key)
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination
