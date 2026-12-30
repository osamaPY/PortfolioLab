from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from portfoliolab import (
    EfficientFrontier,
    efficient_frontier,
    min_variance_weights,
)


def _random_inputs(seed, n):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    cov = a @ a.T + 0.05 * np.eye(n)
    mu = rng.normal(loc=0.001, scale=0.01, size=n)
    return mu, cov


def test_frontier_two_asset_uncorrelated_analytical():
    cov = np.diag([0.04, 0.01])
    mu = np.array([0.01, 0.02])
    result = efficient_frontier(mu, cov, n_points=5)

    assert result.returns.shape == (5,)
    assert result.weights.shape == (5, 2)
    assert result.returns[0] == pytest.approx(0.018)
    assert np.allclose(result.weights[0], [0.2, 0.8])
    assert result.returns[-1] == pytest.approx(0.02)
    assert np.allclose(result.weights[-1], [0.0, 1.0])
    assert np.all(np.diff(result.returns) > 0.0)
    variances = np.einsum("ij,jk,ik->i", result.weights, cov, result.weights)
    assert np.allclose(result.volatilities, np.sqrt(variances))
    assert result.volatilities[0] == pytest.approx(np.sqrt(0.008))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_frontier_points_are_long_only_and_monotone(seed):
    mu, cov = _random_inputs(seed, 4)
    result = efficient_frontier(mu, cov, n_points=12)

    assert len(result.returns) == 12
    assert np.all(result.weights >= 0.0)
    assert np.allclose(result.weights.sum(axis=1), 1.0)
    assert np.all(np.diff(result.returns) >= -1e-9)
    assert np.all(np.diff(result.volatilities) >= -1e-7)
    assert result.returns[0] == pytest.approx(
        min_variance_weights(cov) @ mu
    )
    assert result.returns[-1] == pytest.approx(np.max(mu))
    variances = np.einsum("ij,jk,ik->i", result.weights, cov, result.weights)
    assert np.allclose(result.volatilities, np.sqrt(variances))


@pytest.mark.parametrize("seed", [4, 5])
def test_frontier_points_satisfy_kkt(seed):
    mu, cov = _random_inputs(seed, 4)
    result = efficient_frontier(mu, cov, n_points=6)

    for weights in result.weights:
        gradient = 2.0 * (cov @ weights)
        active = weights > 1e-7
        if active.sum() < 2:
            continue
        design = np.column_stack([np.ones(active.sum()), mu[active]])
        multipliers, *_ = np.linalg.lstsq(
            design, gradient[active], rcond=None
        )
        reduced = gradient - multipliers[0] - multipliers[1] * mu
        assert np.allclose(reduced[active], 0.0, atol=1e-5)
        assert np.all(reduced >= -1e-5)


def test_frontier_scale_and_expected_return_invariance():
    mu, cov = _random_inputs(6, 3)
    base = efficient_frontier(mu, cov, n_points=6)

    scaled = efficient_frontier(mu, cov * 100.0, n_points=6)
    assert np.allclose(scaled.weights, base.weights)
    assert np.allclose(scaled.returns, base.returns)
    assert np.allclose(scaled.volatilities, 10.0 * base.volatilities)

    flipped = efficient_frontier(mu * 10.0, cov, n_points=6)
    assert np.allclose(flipped.weights, base.weights)
    assert np.allclose(flipped.returns, 10.0 * base.returns)


def test_frontier_single_asset():
    result = efficient_frontier([0.001], [[0.04]])
    assert np.allclose(result.returns, [0.001])
    assert np.allclose(result.volatilities, [0.2])
    assert np.array_equal(result.weights, [[1.0]])


def test_frontier_equal_expected_returns_is_single_point():
    cov = np.array([[0.04, 0.005], [0.005, 0.01]])
    result = efficient_frontier([0.002, 0.002], cov, n_points=5)
    expected = min_variance_weights(cov)
    assert result.returns.shape == (1,)
    assert np.allclose(result.weights, [expected])
    assert result.volatilities[0] == pytest.approx(
        np.sqrt(expected @ cov @ expected)
    )


@pytest.mark.parametrize(
    ("mu", "cov"),
    [
        ([0.01, 0.01], np.diag([1.0, 2.0])),
        ([0.1, 0.1], np.array([[0.04, 0.005], [0.005, 0.01]])),
        ([-0.05, -0.05, -0.05], np.diag([1.0, 2.0, 0.5])),
    ],
)
def test_frontier_equal_expected_returns_with_rounding(mu, cov):
    # least_variance @ mu can round just below max(mu) even when all mu are equal.
    expected = min_variance_weights(cov)
    result = efficient_frontier(mu, cov, n_points=5)
    assert result.returns.shape == (1,)
    assert np.allclose(result.weights, [expected])
    assert result.volatilities[0] == pytest.approx(
        np.sqrt(expected @ cov @ expected)
    )


def test_frontier_accepts_lists_and_numpy_integer():
    cov = [[0.04, 0.005], [0.005, 0.01]]
    mu = [0.001, 0.002]
    result = efficient_frontier(mu, cov, n_points=np.int64(4))
    assert isinstance(result, EfficientFrontier)
    assert result.weights.shape == (4, 2)


def test_frontier_does_not_mutate_inputs():
    mu, cov = _random_inputs(7, 3)
    mu_before = mu.copy()
    cov_before = cov.copy()
    efficient_frontier(mu, cov)
    assert np.array_equal(mu, mu_before)
    assert np.array_equal(cov, cov_before)


def test_frontier_is_frozen():
    result = efficient_frontier([0.001, 0.002], np.diag([0.04, 0.01]))
    with pytest.raises(FrozenInstanceError):
        result.returns = np.array([1.0])


@pytest.mark.parametrize(
    "expected_returns",
    [
        [0.001],
        [0.001, 0.002, 0.003],
        [[0.001, 0.002]],
        [0.001, np.nan],
        [0.001, np.inf],
        ["a", "b"],
        [True, False],
    ],
)
def test_frontier_expected_return_validation(expected_returns):
    with pytest.raises(ValueError):
        efficient_frontier(expected_returns, np.diag([0.04, 0.01]))


@pytest.mark.parametrize("n_points", [True, 1, 0, -3, 2.0, "4"])
def test_frontier_n_points_validation(n_points):
    with pytest.raises(ValueError):
        efficient_frontier([0.001, 0.002], np.diag([0.04, 0.01]), n_points)


def test_frontier_rejects_invalid_covariance():
    with pytest.raises(ValueError):
        efficient_frontier([0.001, 0.002], [[0.04, 0.01], [0.02, 0.01]])
    with pytest.raises(ValueError):
        efficient_frontier([0.001, 0.002], [[0.04, 0.1], [0.1, 0.01]])
