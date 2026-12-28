import numpy as np
import pytest

from portfoliolab import (
    min_variance_weights,
    risk_contributions,
    risk_parity_weights,
)


def _random_cov(rng, n, scaled=False):
    a = rng.normal(size=(n, n))
    cov = a @ a.T + 0.05 * np.eye(n)
    if scaled:
        d = np.exp(rng.normal(scale=3.0, size=n))
        cov = d[:, None] * cov * d[None, :]
    return cov


def test_min_variance_two_assets_analytical():
    cov = np.array([[0.04, 0.005], [0.005, 0.01]])
    weights = min_variance_weights(cov)
    assert np.allclose(weights, [0.125, 0.875])


def test_min_variance_uncorrelated_is_inverse_variance():
    cov = np.diag([0.04, 0.01, 0.02])
    expected = np.array([1 / 0.04, 1 / 0.01, 1 / 0.02])
    expected = expected / expected.sum()
    assert np.allclose(min_variance_weights(cov), expected)


def test_min_variance_long_only_clamps_negative_weight():
    cov = np.array([[4.0, 1.9], [1.9, 1.0]])
    weights = min_variance_weights(cov)
    assert np.allclose(weights, [0.0, 1.0])
    assert weights @ cov @ weights == pytest.approx(1.0)


def test_min_variance_single_asset():
    assert np.array_equal(min_variance_weights([[0.04]]), [1.0])


def test_min_variance_symmetric_correlation():
    cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    assert np.allclose(min_variance_weights(cov), [0.5, 0.5])


def test_min_variance_accepts_lists():
    weights = min_variance_weights([[4.0, 1.0], [1.0, 1.0]])
    assert weights.shape == (2,)


@pytest.mark.parametrize("seed,scaled", [(0, False), (1, True), (2, False), (3, True)])
def test_min_variance_optimality(seed, scaled):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    cov = _random_cov(rng, n, scaled)
    weights = min_variance_weights(cov)
    assert weights.shape == (n,)
    assert np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0)
    best = weights @ cov @ weights
    for _ in range(100):
        candidate = rng.dirichlet(np.ones(n))
        assert candidate @ cov @ candidate >= best * (1.0 - 1e-8)


def test_min_variance_kkt_conditions():
    rng = np.random.default_rng(9)
    cov = _random_cov(rng, 5)
    weights = min_variance_weights(cov)
    marginal = cov @ weights
    active = weights > 1e-7
    assert np.ptp(marginal[active]) == pytest.approx(0.0, abs=1e-5)
    if np.any(~active):
        assert np.all(marginal[~active] >= marginal[active].mean() - 1e-5)


def test_min_variance_scalar_scale_invariance():
    rng = np.random.default_rng(4)
    cov = _random_cov(rng, 4)
    base = min_variance_weights(cov)
    assert np.allclose(min_variance_weights(cov * 100.0), base)
    assert np.allclose(min_variance_weights(cov * 0.001), base)


def test_risk_parity_uncorrelated_is_inverse_volatility():
    cov = np.diag([0.04, 0.01, 0.09])
    expected = 1.0 / np.sqrt(np.diag(cov))
    expected = expected / expected.sum()
    assert np.allclose(risk_parity_weights(cov), expected)


def test_risk_parity_two_assets_with_covariance():
    cov = np.array([[0.04, 0.01], [0.01, 0.01]])
    assert np.allclose(risk_parity_weights(cov), [1.0 / 3.0, 2.0 / 3.0])


def test_risk_parity_single_asset():
    assert np.array_equal(risk_parity_weights([[0.04]]), [1.0])


def test_risk_parity_accepts_lists():
    weights = risk_parity_weights([[4.0, 1.0], [1.0, 1.0]])
    assert weights.shape == (2,)


@pytest.mark.parametrize("seed,scaled", [(0, False), (1, True), (2, False), (3, True), (4, True)])
def test_risk_parity_equal_contributions(seed, scaled):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    cov = _random_cov(rng, n, scaled)
    weights = risk_parity_weights(cov)
    assert weights.shape == (n,)
    assert np.all(weights > 0.0)
    assert weights.sum() == pytest.approx(1.0)
    contributions = risk_contributions(weights, cov)
    assert np.allclose(contributions, 1.0 / n, atol=1e-8)


def test_risk_parity_diagonal_scale_invariance():
    rng = np.random.default_rng(6)
    cov = _random_cov(rng, 4)
    base = risk_parity_weights(cov)
    assert np.allclose(risk_parity_weights(cov * 25.0), base)


def test_risk_contributions_manual():
    cov = np.array([[0.04, 0.01], [0.01, 0.01]])
    weights = np.array([0.5, 0.5])
    variance = weights @ cov @ weights
    expected = weights * (cov @ weights) / variance
    result = risk_contributions(weights, cov)
    assert np.allclose(result, expected)
    assert result.sum() == pytest.approx(1.0)


def test_risk_contributions_single_asset():
    assert np.array_equal(risk_contributions([1.0], [[0.04]]), [1.0])


@pytest.mark.parametrize(
    "cov",
    [
        [[0.04, 0.01]],
        np.zeros((2, 2, 2)),
        [[0.04, 0.01], [0.02, 0.01]],
        [[0.04, 0.01], [0.01, 0.0]],
        [[0.04, 0.1], [0.1, 0.01]],
        [[-1.0, 0.0], [0.0, 1.0]],
        [[0.04, np.nan], [np.nan, 0.01]],
        [["a", "b"], ["c", "d"]],
        [[True, False], [False, True]],
        np.zeros((0, 0)),
    ],
)
def test_covariance_validation_errors(cov):
    with pytest.raises(ValueError):
        min_variance_weights(cov)
    with pytest.raises(ValueError):
        risk_parity_weights(cov)
    with pytest.raises(ValueError):
        risk_contributions([0.5, 0.5], cov)


@pytest.mark.parametrize(
    "weights",
    [
        [[0.5, 0.5]],
        [1.0],
        [0.5, 0.5, 0.0],
        [0.6, 0.5],
        [1.2, -0.2],
        [np.nan, 1.0],
        ["a", "b"],
        [True, False],
    ],
)
def test_risk_contributions_weight_errors(weights):
    cov = np.array([[0.04, 0.01], [0.01, 0.01]])
    with pytest.raises(ValueError):
        risk_contributions(weights, cov)


def test_risk_contributions_accepts_lists():
    cov = [[0.04, 0.01], [0.01, 0.01]]
    assert np.allclose(risk_contributions([0.5, 0.5], cov).sum(), 1.0)


def test_optimizers_do_not_mutate_covariance():
    rng = np.random.default_rng(8)
    cov = _random_cov(rng, 3)
    before = cov.copy()
    min_variance_weights(cov)
    risk_parity_weights(cov)
    assert np.array_equal(cov, before)
