"""Build the self-contained PortfolioLab report.

Run from the repo root:

    python reports/build_report.py

The output is written to ``docs/index.html`` from a fixed seed and has no
external assets.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from portfoliolab import (
    EfficientFrontier,
    RollingAllocation,
    efficient_frontier,
    ledoit_wolf_covariance,
    ledoit_wolf_shrinkage,
    min_variance_weights,
    risk_parity_weights,
    rolling_allocations,
    sample_covariance,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"
SEED = 7
N_DAYS = 250
WINDOW = 60
REBALANCE_EVERY = 21
N_FRONTIER_POINTS = 15
COST_BPS = (0, 5, 10, 20)
LABELS = ("asset 1", "asset 2", "asset 3", "asset 4")
SAMPLE_COLOR = "#1f6f8b"
SHRUNK_COLOR = "#d17a22"


@dataclass(frozen=True)
class FrontierCase:
    name: str
    color: str
    expected_returns: np.ndarray
    covariance: np.ndarray
    frontier: EfficientFrontier
    min_variance_weights: np.ndarray
    risk_parity_weights: np.ndarray


@dataclass(frozen=True)
class RollingCase:
    name: str
    color: str
    allocation: RollingAllocation


def synthetic_returns():
    """Four-asset synthetic daily returns from one factor and idio shocks."""
    rng = np.random.default_rng(SEED)
    factor = rng.normal(0.0, 0.01, size=(N_DAYS, 1))
    loadings = np.array([1.0, 0.6, -0.3, 0.0])
    shocks = rng.normal(0.0, 1.0, size=(N_DAYS, 4)) * np.array(
        [0.01, 0.015, 0.008, 0.02]
    )
    return factor * loadings + shocks


def covariance_matrices(returns):
    sample = sample_covariance(returns)
    shrunk = ledoit_wolf_covariance(returns)
    shrinkage = ledoit_wolf_shrinkage(returns)
    mu = returns.mean(axis=0)
    return sample, shrunk, shrinkage, mu


def frontier_cases(mu, sample, shrunk):
    cases = []
    for name, color, cov in (
        ("sample covariance", SAMPLE_COLOR, sample),
        ("Ledoit-Wolf covariance", SHRUNK_COLOR, shrunk),
    ):
        cases.append(
            FrontierCase(
                name=name,
                color=color,
                expected_returns=mu,
                covariance=cov,
                frontier=efficient_frontier(mu, cov, n_points=N_FRONTIER_POINTS),
                min_variance_weights=min_variance_weights(cov),
                risk_parity_weights=risk_parity_weights(cov),
            )
        )
    return cases


def rolling_cases(returns):
    return [
        RollingCase(
            name=name,
            color=color,
            allocation=rolling_allocations(
                returns,
                window=WINDOW,
                rebalance_every=REBALANCE_EVERY,
                covariance=key,
            ),
        )
        for name, color, key in (
            ("sample", SAMPLE_COLOR, "sample"),
            ("Ledoit-Wolf", SHRUNK_COLOR, "ledoit_wolf"),
        )
    ]


def _net_returns(allocation, cost_bps):
    """Charge ``cost_bps`` times one-way turnover on each rebalance day."""
    if not np.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError("cost_bps must be finite and non-negative")
    net = allocation.portfolio_returns.copy()
    offsets = allocation.rebalance_indices - allocation.rebalance_indices[0]
    net[offsets] -= (cost_bps / 10_000.0) * allocation.turnover
    return net


def _cumulative_growth(returns):
    return np.cumprod(1.0 + returns)


def _fmt(value, digits=4):
    if not np.isfinite(value):
        raise ValueError("report values must be finite")
    if abs(value) < 0.5 * 10.0 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}"


def _fmt_tick(value):
    if abs(value) < 1e-12:
        return "0"
    magnitude = abs(value)
    if magnitude >= 100.0 or magnitude < 0.001:
        return f"{value:.3g}"
    if magnitude >= 1.0:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _padded_range(values):
    low = float(np.min(values))
    high = float(np.max(values))
    span = high - low
    padding = 0.08 * span if span > 0.0 else max(abs(low) * 0.1, 1.0)
    return low - padding, high + padding


def _svg_line_chart(
    series,
    colors,
    *,
    aria_label,
    x_label,
    y_label,
    points=(),
    dashed=(),
):
    xs_all = np.concatenate([np.asarray(item[1], dtype=float) for item in series])
    ys_all = np.concatenate([np.asarray(item[2], dtype=float) for item in series])
    if not (np.all(np.isfinite(xs_all)) and np.all(np.isfinite(ys_all))):
        raise ValueError("chart values must be finite")
    if len(series) != len(colors):
        raise ValueError("series and colors must have the same length")
    if dashed and len(dashed) != len(series):
        raise ValueError("dashed and series must have the same length")
    if points:
        point_xs = np.array([point[0] for point in points], dtype=float)
        point_ys = np.array([point[1] for point in points], dtype=float)
        if not (np.all(np.isfinite(point_xs)) and np.all(np.isfinite(point_ys))):
            raise ValueError("chart values must be finite")
        xs_all = np.concatenate([xs_all, point_xs])
        ys_all = np.concatenate([ys_all, point_ys])
    x_min, x_max = _padded_range(xs_all)
    y_min, y_max = _padded_range(ys_all)
    width, height = 640, 360
    left, right, top, bottom = 68, 18, 16, 48
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_coord(value):
        return left + (float(value) - x_min) / (x_max - x_min) * plot_width

    def y_coord(value):
        return top + plot_height - (float(value) - y_min) / (y_max - y_min) * plot_height

    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{html.escape(aria_label)}">'
        )
    ]
    for tick in np.linspace(y_min, y_max, 5):
        y = y_coord(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            'stroke="#e2e2e2" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{_fmt_tick(tick)}</text>'
        )
    for tick in np.linspace(x_min, x_max, 5):
        x = x_coord(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" '
            f'y2="{height - bottom}" stroke="#e2e2e2" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 18:.1f}" '
            f'text-anchor="middle" class="axis-label">{_fmt_tick(tick)}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" '
        f'y2="{height - bottom}" stroke="#555555" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" '
        'stroke="#555555" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{height - 10}" '
        f'text-anchor="middle" class="axis-label">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{top + plot_height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {top + plot_height / 2:.1f})" '
        f'class="axis-label">{html.escape(y_label)}</text>'
    )
    for i, (series_item, color) in enumerate(zip(series, colors)):
        coords = " L".join(
            f"{x_coord(x):.1f},{y_coord(y):.1f}"
            for x, y in zip(
                np.asarray(series_item[1], dtype=float),
                np.asarray(series_item[2], dtype=float),
            )
        )
        dash = ' stroke-dasharray="6 4"' if dashed and dashed[i] else ""
        parts.append(
            f'<path d="M{coords}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"{dash}/>'
        )
    for x, y, color, filled in points:
        parts.append(
            f'<circle cx="{x_coord(x):.1f}" cy="{y_coord(y):.1f}" r="4" '
            f'fill="{color if filled else "#ffffff"}" stroke="{color}" '
            'stroke-width="2"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _legend(items):
    entries = []
    for label, color, style in items:
        if style == "dashed":
            swatch = (
                '<span class="swatch dashed" '
                f'style="border-color:{color}"></span>'
            )
        elif style == "marker":
            swatch = (
                '<span class="swatch marker" '
                f'style="background:{color}"></span>'
            )
        elif style == "hollow":
            swatch = (
                '<span class="swatch hollow" '
                f'style="border-color:{color}"></span>'
            )
        else:
            swatch = f'<span class="swatch" style="background:{color}"></span>'
        entries.append(f"<li>{swatch}{html.escape(label)}</li>")
    return f'<ul class="legend">{"".join(entries)}</ul>'


def _point_stats(weights, mu, cov):
    expected = float(weights @ mu)
    volatility = float(np.sqrt(weights @ cov @ weights))
    return expected, volatility


def _heatmap_table(matrix, labels, scale):
    header = "<tr><th></th>" + "".join(
        f"<th>{html.escape(label)}</th>" for label in labels
    ) + "</tr>"
    rows = []
    for i, name in enumerate(labels):
        cells = []
        for j in range(len(labels)):
            value = float(matrix[i, j])
            share = min(abs(value) / scale, 1.0) if scale > 0.0 else 0.0
            shade = round(255 - 150 * share)
            cells.append(
                f'<td style="background: rgb({shade},{shade},{shade})">'
                f"{_fmt(value, 6)}</td>"
            )
        rows.append(
            f'<tr><th scope="row">{html.escape(name)}</th>{"".join(cells)}</tr>'
        )
    return (
        f'<div class="table-wrap"><table><thead>{header}</thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _volatility_table(sample, shrunk, shrinkage, labels):
    body = []
    for i, name in enumerate(labels):
        body.append(
            "<tr>"
            f'<th scope="row">{html.escape(name)}</th>'
            f"<td>{_fmt(np.sqrt(sample[i, i]), 5)}</td>"
            f"<td>{_fmt(np.sqrt(shrunk[i, i]), 5)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>asset</th><th>sample vol</th>"
        "<th>Ledoit-Wolf vol</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
        + f"<p>Ledoit-Wolf shrinkage intensity: {_fmt(shrinkage, 4)}.</p>"
    )


def _frontier_table(cases):
    body = []
    for case in cases:
        for label, weights in (
            ("minimum variance", case.min_variance_weights),
            ("risk parity", case.risk_parity_weights),
        ):
            expected, volatility = _point_stats(
                weights, case.expected_returns, case.covariance
            )
            weight_text = ", ".join(_fmt(w) for w in weights)
            body.append(
                "<tr>"
                f'<th scope="row">{html.escape(case.name)}</th>'
                f"<td>{html.escape(label)}</td>"
                f'<td class="wrap">{weight_text}</td>'
                f"<td>{_fmt(expected, 5)}</td>"
                f"<td>{_fmt(volatility, 5)}</td>"
                "</tr>"
            )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>covariance</th><th>portfolio</th><th>weights</th>"
        "<th>mean return</th><th>volatility</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _rolling_table(cases):
    body = []
    for case in cases:
        allocation = case.allocation
        cells = []
        for cost in COST_BPS:
            growth = _cumulative_growth(_net_returns(allocation, cost))
            cells.append(f"<td>{100.0 * (growth[-1] - 1.0):.2f}%</td>")
        mean_turnover = allocation.turnover[1:].mean()
        body.append(
            "<tr>"
            f'<th scope="row">{html.escape(case.name)}</th>'
            + "".join(cells)
            + f"<td>{_fmt(allocation.portfolio_returns.std(), 5)}</td>"
            f"<td>{_fmt(allocation.turnover.sum(), 4)}</td>"
            f"<td>{_fmt(mean_turnover, 4)}</td>"
            "</tr>"
        )
    cost_headers = "".join(f"<th>{cost} bps</th>" for cost in COST_BPS)
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>covariance</th>{cost_headers}<th>oos vol</th>"
        "<th>total turnover</th><th>mean turnover after build</th>"
        "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _frontier_svg(cases):
    series = [
        (f"{case.name} frontier", case.frontier.volatilities, case.frontier.returns)
        for case in cases
    ]
    colors = [case.color for case in cases]
    points = []
    for case in cases:
        for weights, filled in (
            (case.min_variance_weights, True),
            (case.risk_parity_weights, False),
        ):
            expected, volatility = _point_stats(
                weights, case.expected_returns, case.covariance
            )
            points.append((volatility, expected, case.color, filled))
    svg = _svg_line_chart(
        series,
        colors,
        aria_label="long-only mean-variance efficient frontier",
        x_label="daily volatility",
        y_label="mean daily return",
        points=points,
    )
    legend = _legend(
        [(case.name, case.color, "line") for case in cases]
        + [
            ("minimum variance", "#555555", "marker"),
            ("risk parity", "#555555", "hollow"),
        ]
    )
    return svg, legend


def _rolling_svg(cases):
    series = []
    colors = []
    dashed = []
    legend_items = []
    for case in cases:
        for cost in (0, 10):
            growth = _cumulative_growth(_net_returns(case.allocation, cost))
            days = np.arange(1, len(growth) + 1)
            series.append(
                (
                    f"{case.name}, {cost} bps",
                    days,
                    100.0 * (growth - 1.0),
                )
            )
            colors.append(case.color)
            dashed.append(cost > 0)
            legend_items.append(
                (f"{case.name}, {cost} bps", case.color, "dashed" if cost else "line")
            )
    svg = _svg_line_chart(
        series,
        colors,
        aria_label="cumulative out-of-sample return with and without costs",
        x_label="out-of-sample day",
        y_label="cumulative return (%)",
        dashed=dashed,
    )
    return svg, _legend(legend_items)


def _findings(sample_cases, rolling, shrinkage):
    sample_frontier, shrunk_frontier = sample_cases
    sample_min_var = _point_stats(
        sample_frontier.min_variance_weights,
        sample_frontier.expected_returns,
        sample_frontier.covariance,
    )
    shrunk_min_var = _point_stats(
        shrunk_frontier.min_variance_weights,
        shrunk_frontier.expected_returns,
        shrunk_frontier.covariance,
    )
    sample_roll, shrunk_roll = rolling
    sample_cost = 100.0 * (
        _cumulative_growth(_net_returns(sample_roll.allocation, 10))[-1]
        - _cumulative_growth(_net_returns(sample_roll.allocation, 0))[-1]
    )
    shrunk_cost = 100.0 * (
        _cumulative_growth(_net_returns(shrunk_roll.allocation, 10))[-1]
        - _cumulative_growth(_net_returns(shrunk_roll.allocation, 0))[-1]
    )
    return (
        "<ul>"
        f"<li>Ledoit-Wolf shrinkage intensity is {_fmt(shrinkage, 4)}. "
        "Minimum-variance volatility is "
        f"{_fmt(sample_min_var[1], 5)} with the sample covariance and "
        f"{_fmt(shrunk_min_var[1], 5)} with Ledoit-Wolf.</li>"
        f"<li>Rolling minimum variance total turnover is "
        f"{_fmt(sample_roll.allocation.turnover.sum(), 4)} for sample "
        f"covariance and {_fmt(shrunk_roll.allocation.turnover.sum(), 4)} for "
        "Ledoit-Wolf. Mean turnover after the first build is "
        f"{_fmt(sample_roll.allocation.turnover[1:].mean(), 4)} and "
        f"{_fmt(shrunk_roll.allocation.turnover[1:].mean(), 4)}.</li>"
        "<li>Charging 10 bps per unit of one-way turnover lowers the cumulative "
        f"return by {_fmt(-sample_cost, 2)} percentage points for sample "
        f"covariance and {_fmt(-shrunk_cost, 2)} for Ledoit-Wolf.</li>"
        "</ul>"
    )


CSS = """
:root {
  color-scheme: light;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #ffffff;
  color: #111111;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5;
}
main { max-width: 860px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { margin: 0 0 12px; font-size: 26px; line-height: 1.25; }
h2 { margin: 32px 0 8px; font-size: 19px; }
p { max-width: 76ch; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
}
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td {
  padding: 6px 8px;
  border-bottom: 1px solid #d0d0d0;
  text-align: right;
  white-space: nowrap;
}
td.wrap { white-space: normal; }
th:first-child, td:first-child { text-align: left; }
thead th { font-weight: 600; }
tbody th { font-weight: 600; }
.chart { overflow-x: auto; margin: 14px 0 6px; }
.chart svg { display: block; width: 100%; min-width: 620px; height: auto; }
.axis-label { fill: #555555; font-size: 11px; font-family: inherit; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; margin: 6px 0 0; padding: 0; list-style: none; font-size: 13px; }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 6px; }
.swatch.dashed { width: 14px; height: 0; border-top: 2px dashed; }
.swatch.marker { width: 8px; height: 8px; border-radius: 50%; }
.swatch.hollow { width: 8px; height: 8px; border-radius: 50%; border: 2px solid; }
footer { margin-top: 36px; padding-top: 12px; border-top: 1px solid #d0d0d0; font-size: 13px; }
@media (max-width: 560px) {
  main { padding-top: 20px; }
  h1 { font-size: 22px; }
}
"""


def build_report(path=DEFAULT_OUTPUT):
    returns = synthetic_returns()
    sample, shrunk, shrinkage, mu = covariance_matrices(returns)
    scale = max(
        float(np.max(np.abs(sample))),
        float(np.max(np.abs(shrunk))),
    )
    cases = frontier_cases(mu, sample, shrunk)
    rolling = rolling_cases(returns)
    frontier_svg, frontier_legend = _frontier_svg(cases)
    rolling_svg, rolling_legend = _rolling_svg(rolling)

    body = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PortfolioLab report</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>PortfolioLab report</h1>
<p>This page runs the package on 250 seeded synthetic daily returns for four
assets (one common factor plus independent shocks). It compares sample and
Ledoit-Wolf covariance for the long-only efficient frontier and for a rolling
minimum-variance allocation. All numbers are from this synthetic sample.</p>

<section>
<h2>Covariance estimates</h2>
<p>Daily volatility of each asset under the two estimators.</p>
{_volatility_table(sample, shrunk, shrinkage, LABELS)}
<h3>Sample covariance</h3>
{_heatmap_table(sample, LABELS, scale)}
<h3>Ledoit-Wolf covariance</h3>
{_heatmap_table(shrunk, LABELS, scale)}
<p class="caption">Covariance values are daily variances and covariances.
Cell shading scales with absolute value across both matrices.</p>
</section>

<section>
<h2>Efficient frontier</h2>
<p>The frontier minimizes variance for each target expected return, using the
sample mean returns as expected returns and long-only fully invested weights.
It runs from the minimum-variance portfolio to the single best-return
asset.</p>
{_frontier_table(cases)}
<div class="chart">
{frontier_svg}
</div>
{frontier_legend}
<p class="caption">Filled markers are minimum-variance portfolios; hollow
markers are risk parity portfolios. The two curves end at the same corner
portfolio (all weight in asset {int(np.argmax(mu)) + 1}).</p>
</section>

<section>
<h2>Rolling allocation and turnover</h2>
<p>Weights are re-estimated every {REBALANCE_EVERY} days from the previous
{WINDOW} days and held until the next rebalance. Costs are charged only in
this report as <code>cost_bps / 10000</code> times one-way turnover on each
rebalance day.</p>
{_rolling_table(rolling)}
<div class="chart">
{rolling_svg}
</div>
{rolling_legend}
<p class="caption">Cumulative out-of-sample return with 0 bps (solid) and
10 bps (dashed) trading cost.</p>
</section>

<section>
<h2>What the numbers show</h2>
{_findings(cases, rolling, shrinkage)}
</section>

<section>
<h2>Limitations</h2>
<ul>
<li>One seeded synthetic four-asset sample of {N_DAYS} days; this is a check
of the code, not evidence about real markets.</li>
<li>The frontier uses historical mean returns as expected returns, which are
noisy. Portfolios are long-only and fully invested with no upper bounds or
risk-free asset.</li>
<li>Rolling allocation uses one window ({WINDOW} days) and one rebalance
schedule ({REBALANCE_EVERY} days). Transaction costs are applied in the report
only, not by <code>rolling_allocations</code>.</li>
</ul>
</section>

<footer>
Generated by <code>reports/build_report.py</code> from seed {SEED}; no external
assets.
</footer>
</main>
</body>
</html>
"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    return target


def main():
    path = build_report()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
