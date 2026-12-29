from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from portfoliolab import ConstraintReport, check_weights


def test_valid_weights_pass():
    report = check_weights([0.25, 0.25, 0.5])
    assert report.ok
    assert report.violations == ()
    assert report.total_weight == pytest.approx(1.0)
    assert report.turnover is None


def test_sum_violation_reports_total():
    report = check_weights([0.4, 0.4])
    assert not report.ok
    assert report.total_weight == pytest.approx(0.8)
    assert report.violations == ("weights sum to 0.8, not 1",)


def test_negative_weight_violates_minimum():
    report = check_weights([-0.1, 1.0])
    assert not report.ok
    assert "weight 0 is -0.1, below minimum 0" in report.violations


def test_weight_above_default_maximum():
    report = check_weights([1.2, -0.2])
    assert not report.ok
    assert report.violations == (
        "weight 0 is 1.2, above maximum 1",
        "weight 1 is -0.2, below minimum 0",
    )


def test_custom_position_bounds():
    report = check_weights([0.2, 0.5, 0.3], min_weight=0.25, max_weight=0.45)
    assert report.violations == (
        "weight 0 is 0.2, below minimum 0.25",
        "weight 1 is 0.5, above maximum 0.45",
    )


def test_tolerance_allows_small_rounding_errors():
    weights = [0.5, 0.5 + 1e-9]
    assert check_weights(weights).ok
    assert not check_weights(weights, tolerance=1e-10).ok
    assert check_weights([0.6 + 1e-9, 0.4 - 1e-9], max_weight=0.6).ok
    assert not check_weights([0.6 + 1e-6, 0.4 - 1e-6], max_weight=0.6).ok


def test_turnover_computed_from_previous_weights():
    report = check_weights(
        [0.4, 0.6],
        previous_weights=[0.5, 0.5],
        max_turnover=0.2,
    )
    assert report.ok
    assert report.turnover == pytest.approx(0.1)
    assert report.violations == ()


def test_turnover_violation_names_value_and_limit():
    report = check_weights(
        [0.7, 0.3],
        previous_weights=[0.3, 0.7],
        max_turnover=0.25,
    )
    assert not report.ok
    assert report.turnover == pytest.approx(0.4)
    assert report.violations == ("one-way turnover is 0.4, above limit 0.25",)


def test_violations_cover_sum_bounds_and_turnover_together():
    report = check_weights(
        [0.8, 0.1],
        max_weight=0.6,
        previous_weights=[0.6, 0.4],
        max_turnover=0.1,
    )
    assert report.total_weight == pytest.approx(0.9)
    assert len(report.violations) == 3
    assert report.violations[0].startswith("weights sum to")
    assert report.violations[1].startswith("weight 0")
    assert report.violations[2].startswith("one-way turnover")


def test_report_is_frozen():
    report = check_weights([0.5, 0.5])
    assert isinstance(report, ConstraintReport)
    with pytest.raises(FrozenInstanceError):
        report.total_weight = 2.0


def test_max_turnover_requires_previous_weights():
    with pytest.raises(ValueError, match="previous_weights"):
        check_weights([0.5, 0.5], max_turnover=0.1)


def test_previous_weights_length_must_match():
    with pytest.raises(ValueError):
        check_weights([0.5, 0.5], previous_weights=[1.0])


@pytest.mark.parametrize(
    "previous",
    [[0.0, 0.0], [-0.5, 1.5], [0.4, 0.4], [0.5, 0.5 + 1e-6]],
)
def test_previous_weights_must_be_a_valid_portfolio(previous):
    with pytest.raises(ValueError):
        check_weights([0.5, 0.5], previous_weights=previous, max_turnover=1.0)


@pytest.mark.parametrize(
    "weights",
    [
        "not numbers",
        ["0.5", "0.5"],
        [0.5, np.nan],
        [0.5, np.inf],
        [[0.5, 0.5]],
        0.5,
        [],
    ],
)
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError):
        check_weights(weights)


@pytest.mark.parametrize(
    "previous",
    ["bad", [[0.5, 0.5]], [0.5, np.nan]],
)
def test_invalid_previous_weights_raise(previous):
    with pytest.raises(ValueError):
        check_weights([0.5, 0.5], previous_weights=previous)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_weight": -0.1},
        {"max_weight": 1.5},
        {"min_weight": 0.7, "max_weight": 0.6},
        {"tolerance": -1e-8},
        {"tolerance": np.nan},
        {"min_weight": True},
        {"max_weight": "1"},
        {"min_weight": np.inf},
        {"max_turnover": -0.1, "previous_weights": [0.5, 0.5]},
        {"max_turnover": np.nan, "previous_weights": [0.5, 0.5]},
        {"max_turnover": True, "previous_weights": [0.5, 0.5]},
    ],
)
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        check_weights([0.5, 0.5], **kwargs)
