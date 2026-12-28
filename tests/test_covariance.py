import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from portfoliolab import (
    ledoit_wolf_covariance,
    ledoit_wolf_shrinkage,
    sample_covariance,
)


def test_sample_covariance_manual():
    returns = np.array([[0.01, 0.02], [0.03, -0.01], [-0.02, 0.04]])
    centered = returns - returns.mean(axis=0)
    expected = centered.T @ centered / 2.0
    assert np.allclose(sample_covariance(returns), expected)


def test_sample_covariance_uses_n_minus_one():
    returns = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    cov = sample_covariance(returns)
    assert cov.shape == (2, 2)
    assert cov[0, 0] == pytest.approx(1.0)
    assert cov[1, 1] == 0.0
    assert cov[0, 1] == 0.0


def test_sample_covariance_single_asset():
    returns = np.array([[0.01], [0.02], [0.04]])
    cov = sample_covariance(returns)
    assert cov.shape == (1, 1)
    assert cov[0, 0] == pytest.approx(np.var(returns[:, 0], ddof=1))


def test_sample_covariance_accepts_lists_and_ints():
    cov = sample_covariance([[1, 2], [3, 4], [5, 6]])
    assert np.allclose(cov, np.cov([[1, 2], [3, 4], [5, 6]], rowvar=False))


def test_sample_covariance_does_not_mutate_input():
    returns = np.array([[0.01, 0.02], [0.03, 0.0], [-0.01, 0.02]])
    before = returns.copy()
    sample_covariance(returns)
    assert np.array_equal(returns, before)


@pytest.mark.parametrize(
    "bad",
    [
        [[0.01, 0.02]],
        np.zeros((2, 2, 2)),
        np.zeros((3, 0)),
    ],
)
def test_returns_shape_errors(bad):
    with pytest.raises(ValueError):
        sample_covariance(bad)
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(bad)
    with pytest.raises(ValueError):
        ledoit_wolf_covariance(bad)


@pytest.mark.parametrize("bad", [[0.01, 0.02], [], 0.5, "returns"])
def test_returns_non_array_errors(bad):
    with pytest.raises(ValueError):
        sample_covariance(bad)


@pytest.mark.parametrize(
    "bad",
    [
        [["a", "b"], ["c", "d"]],
        [[True, False], [False, True]],
        np.array([[1 + 1j, 2], [3, 4]]),
    ],
)
def test_returns_non_numeric_errors(bad):
    with pytest.raises(ValueError):
        sample_covariance(bad)
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(bad)


@pytest.mark.parametrize(
    "bad",
    [
        [[0.01, np.nan], [0.02, 0.01]],
        [[0.01, np.inf], [0.02, 0.01]],
        [[0.01, -np.inf], [0.02, 0.01]],
    ],
)
def test_returns_non_finite_errors(bad):
    with pytest.raises(ValueError):
        sample_covariance(bad)
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(bad)
    with pytest.raises(ValueError):
        ledoit_wolf_covariance(bad)


def test_ledoit_wolf_shrinkage_manual():
    returns = np.array(
        [[0.01, 0.02, -0.01], [0.03, -0.01, 0.0], [-0.02, 0.04, 0.02], [0.0, 0.01, 0.01]]
    )
    centered = returns - returns.mean(axis=0)
    n, p = centered.shape
    sample = centered.T @ centered / n
    mu = np.trace(sample) / p
    delta_sq = np.sum((sample - mu * np.eye(p)) ** 2) / p
    row_norms_sq = np.sum(centered**2, axis=1)
    beta_sq = (np.sum(row_norms_sq**2) - n * np.sum(sample**2)) / (n * n * p)
    expected = min(beta_sq, delta_sq) / delta_sq
    assert ledoit_wolf_shrinkage(returns) == pytest.approx(expected)


@pytest.mark.parametrize("n,p", [(50, 4), (8, 5), (200, 3), (2, 2), (100, 1)])
def test_ledoit_wolf_matches_sklearn(n, p):
    rng = np.random.default_rng(3)
    returns = rng.normal(size=(n, p)) * np.linspace(0.5, 2.0, p)
    fitted = LedoitWolf(assume_centered=False).fit(returns)
    assert ledoit_wolf_shrinkage(returns) == pytest.approx(fitted.shrinkage_, abs=1e-10)
    assert np.allclose(ledoit_wolf_covariance(returns), fitted.covariance_, atol=1e-10)


def test_ledoit_wolf_covariance_matches_shrinkage_formula():
    rng = np.random.default_rng(11)
    returns = rng.normal(size=(40, 4)) * np.array([0.01, 0.02, 0.03, 0.04])
    centered = returns - returns.mean(axis=0)
    sample = centered.T @ centered / len(returns)
    mu = np.trace(sample) / 4
    delta = ledoit_wolf_shrinkage(returns)
    expected = (1.0 - delta) * sample + delta * mu * np.eye(4)
    assert np.allclose(ledoit_wolf_covariance(returns), expected)


def test_ledoit_wolf_shrinkage_is_scale_invariant():
    rng = np.random.default_rng(5)
    returns = rng.normal(size=(30, 3))
    base = ledoit_wolf_shrinkage(returns)
    assert ledoit_wolf_shrinkage(returns * 7.5) == pytest.approx(base)
    assert np.allclose(ledoit_wolf_covariance(returns * 7.5), ledoit_wolf_covariance(returns) * 7.5**2)


def test_ledoit_wolf_shrinkage_zero_when_already_isotropic():
    returns = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert ledoit_wolf_shrinkage(returns) == 0.0
    centered = returns - returns.mean(axis=0)
    sample = centered.T @ centered / len(returns)
    assert np.allclose(ledoit_wolf_covariance(returns), sample)


def test_ledoit_wolf_zero_returns():
    returns = np.zeros((5, 3))
    assert ledoit_wolf_shrinkage(returns) == 0.0
    assert np.array_equal(ledoit_wolf_covariance(returns), np.zeros((3, 3)))


@pytest.mark.parametrize("n,p", [(20, 3), (10, 8), (100, 5), (2, 4)])
def test_ledoit_wolf_shrinkage_in_unit_interval(n, p):
    rng = np.random.default_rng(1)
    returns = rng.normal(size=(n, p)) * rng.uniform(0.5, 3.0, size=p)
    delta = ledoit_wolf_shrinkage(returns)
    assert 0.0 <= delta <= 1.0
    cov = ledoit_wolf_covariance(returns)
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) >= -1e-12)


def test_ledoit_wolf_covariance_does_not_mutate_input():
    rng = np.random.default_rng(2)
    returns = rng.normal(size=(15, 3))
    before = returns.copy()
    ledoit_wolf_covariance(returns)
    assert np.array_equal(returns, before)
