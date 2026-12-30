import re
from pathlib import Path

import numpy as np
import pytest

from portfoliolab import apply_trading_costs, min_variance_weights, rolling_allocations
from reports.build_report import (
    LABELS,
    MAX_WEIGHT,
    _heatmap_table,
    _svg_line_chart,
    build_report,
    constraint_cases,
    covariance_matrices,
    frontier_cases,
    rolling_cases,
    rolling_turnover_checks,
    stress_cases,
    synthetic_returns,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_plain_report(text):
    assert text.startswith("<!doctype html>")
    for heading in (
        "Covariance estimates",
        "Efficient frontier",
        "Rolling allocation and turnover",
        "Stress tests and constraints",
        "What the numbers show",
        "Limitations",
    ):
        assert f"<h2>{heading}</h2>" in text
    assert text.count("<svg viewBox=") == 2
    assert text.count("<table>") == 7
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in text
    assert re.search(
        r"\b(?:nan|inf|infinity)\b", text, re.IGNORECASE
    ) is None


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_synthetic_returns_are_deterministic():
    first = synthetic_returns()
    second = synthetic_returns()
    assert first.shape == (250, 4)
    assert np.all(np.isfinite(first))
    assert np.array_equal(first, second)


def test_covariance_matrices_match_estimators():
    returns = synthetic_returns()
    sample, shrunk, shrinkage, mu = covariance_matrices(returns)
    assert sample.shape == (4, 4)
    assert shrunk.shape == (4, 4)
    assert np.allclose(mu, returns.mean(axis=0))
    assert 0.0 <= shrinkage <= 1.0
    biased = np.cov(returns, rowvar=False, ddof=0)
    expected = (1 - shrinkage) * biased + shrinkage * np.trace(biased) / 4 * np.eye(4)
    assert np.allclose(shrunk, expected)


def test_frontier_cases_include_min_variance_start():
    returns = synthetic_returns()
    sample, shrunk, _, mu = covariance_matrices(returns)
    cases = frontier_cases(mu, sample, shrunk)
    assert [case.name for case in cases] == [
        "sample covariance",
        "Ledoit-Wolf covariance",
    ]
    for case in cases:
        expected = min_variance_weights(case.covariance)
        assert np.allclose(case.min_variance_weights, expected)
        assert np.allclose(case.frontier.weights[0], expected)
        assert case.risk_parity_weights.sum() == pytest.approx(1.0)
        assert np.all(case.risk_parity_weights > 0.0)
        assert np.all(case.frontier.weights >= 0.0)


def test_rolling_cases_have_both_estimators():
    cases = rolling_cases(synthetic_returns())
    assert [case.name for case in cases] == ["sample", "Ledoit-Wolf"]
    for case in cases:
        allocation = case.allocation
        assert allocation.rebalance_indices[0] == 60
        assert allocation.portfolio_returns.shape == (190,)
        assert allocation.turnover[0] == 1.0


def test_stress_cases_cover_each_estimator_and_scenario():
    returns = synthetic_returns()
    sample, shrunk, _, mu = covariance_matrices(returns)
    cases = frontier_cases(mu, sample, shrunk)
    rows = stress_cases(cases)
    assert len(rows) == 2 * 3
    assert {row.covariance for row in rows} == {
        "sample covariance",
        "Ledoit-Wolf covariance",
    }
    assert {row.scenario for row in rows} == {
        "volatility x2",
        "asset 4 volatility x3",
        "correlation 0.9",
    }
    for row in rows:
        assert row.volatility > 0.0
        assert row.ratio >= 1.0
        assert row.rebalance_turnover >= 0.0
    doubled = [row for row in rows if row.scenario == "volatility x2"]
    assert all(row.ratio == pytest.approx(2.0) for row in doubled)
    # Scaling every volatility by 2 leaves weights unchanged up to solver tolerance.
    assert all(row.rebalance_turnover < 1e-4 for row in doubled)


def test_constraint_cases_flag_the_capped_sample_portfolio():
    returns = synthetic_returns()
    sample, shrunk, _, mu = covariance_matrices(returns)
    cases = frontier_cases(mu, sample, shrunk)
    rows = constraint_cases(cases)
    assert len(rows) == 4
    failed = [row.portfolio for row in rows if not row.report.ok]
    assert failed == ["sample covariance, minimum variance"]
    for row in rows:
        assert max(row.weights) <= MAX_WEIGHT or row.portfolio == failed[0]


def test_rolling_turnover_checks_use_rebalances_after_first_build():
    returns = synthetic_returns()
    cases = rolling_cases(returns)
    counts = rolling_turnover_checks(cases)
    assert [name for name, _, _ in counts] == ["sample", "Ledoit-Wolf"]
    for name, failures, total in counts:
        assert total == 9
        assert 0 <= failures <= total
    assert {name: failures for name, failures, _ in counts} == {
        "sample": 3,
        "Ledoit-Wolf": 1,
    }


def test_apply_trading_costs_charges_turnover_on_rebalance_days_only():
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0, 0.01, size=(9, 4))
    allocation = rolling_allocations(
        returns,
        window=5,
        rebalance_every=2,
    )
    before = allocation.portfolio_returns.copy()
    net = apply_trading_costs(allocation, 10.0)
    rate = 10.0 / 10_000.0

    expected = before.copy()
    expected[0] -= rate * allocation.turnover[0]
    expected[2] -= rate * allocation.turnover[1]
    assert np.allclose(net, expected)
    assert np.allclose(apply_trading_costs(allocation, 0.0), before)
    assert np.array_equal(allocation.portfolio_returns, before)


@pytest.mark.parametrize("cost_bps", [-1.0, np.nan, np.inf])
def test_apply_trading_costs_rejects_bad_cost(cost_bps):
    rng = np.random.default_rng(4)
    allocation = rolling_allocations(
        rng.normal(0.0, 0.01, size=(8, 2)),
        window=4,
    )
    with pytest.raises(ValueError):
        apply_trading_costs(allocation, cost_bps)


def test_heatmap_table_formats_and_escapes_labels():
    matrix = np.array([[0.0004, -0.0002], [-0.0002, 0.0001]])
    table = _heatmap_table(matrix, ("a<b", "c"), 0.0004)
    assert "a&lt;b" in table
    assert "0.000400" in table
    assert "-0.000200" in table
    assert "rgb(105,105,105)" in table
    assert "rgb(180,180,180)" in table


def test_line_chart_rejects_bad_input():
    series = [("a", [0.0, 1.0], [0.0, 1.0])]
    with pytest.raises(ValueError):
        _svg_line_chart(
            [("a", [0.0, 1.0], [0.0, np.nan])],
            ["#000000"],
            aria_label="bad",
            x_label="x",
            y_label="y",
        )
    with pytest.raises(ValueError):
        _svg_line_chart(
            series,
            ["#000000", "#111111"],
            aria_label="bad",
            x_label="x",
            y_label="y",
        )
    with pytest.raises(ValueError):
        _svg_line_chart(
            series,
            ["#000000"],
            aria_label="bad",
            x_label="x",
            y_label="y",
            dashed=(True, False),
        )
    svg = _svg_line_chart(
        series,
        ["#000000"],
        aria_label="good",
        x_label="x",
        y_label="y",
        points=[(10.0, -10.0, "#000000", True)],
    )
    assert svg.startswith("<svg viewBox=")
    assert svg.count("<path d=") == 1
    circle = re.search(r'<circle cx="([0-9.]+)" cy="([0-9.]+)"', svg)
    assert circle is not None
    assert 0.0 <= float(circle.group(1)) <= 640.0
    assert 0.0 <= float(circle.group(2)) <= 360.0


def test_build_report_writes_plain_self_contained_page(generated_report):
    _assert_plain_report(generated_report)
    for label in LABELS:
        assert label in generated_report
    assert "sample, 0 bps" in generated_report
    assert "risk parity" in generated_report


def test_committed_report_is_present_and_plain():
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    _assert_plain_report(committed)
