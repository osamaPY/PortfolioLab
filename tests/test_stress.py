import numpy as np
import pytest

from portfoliolab import stress_covariance


def test_defaults_return_same_covariance():
    cov = np.array([[0.04, 0.01], [0.01, 0.01]])
    out = stress_covariance(cov)
    assert np.allclose(out, cov)
    out[0, 0] = 99.0
    assert cov[0, 0] == 0.04


def test_volatility_multipliers_scale_variances_and_covariances():
    cov = np.array([[0.04, 0.005], [0.005, 0.01]])
    out = stress_covariance(cov, volatility_multipliers=[2.0, 3.0])
    expected = np.array([[0.16, 0.03], [0.03, 0.09]])
    assert np.allclose(out, expected)


def test_correlation_replaces_off_diagonals_and_keeps_volatilities():
    cov = np.array([[4.0, 0.0], [0.0, 9.0]])
    out = stress_covariance(cov, correlation=0.5)
    assert np.allclose(out, [[4.0, 3.0], [3.0, 9.0]])


def test_correlation_overrides_existing_correlations():
    vol = np.array([0.1, 0.2, 0.3])
    corr = np.array(
        [
            [1.0, 0.2, -0.3],
            [0.2, 1.0, 0.4],
            [-0.3, 0.4, 1.0],
        ]
    )
    cov = corr * np.outer(vol, vol)
    out = stress_covariance(cov, correlation=0.9)
    expected_corr = np.full((3, 3), 0.9)
    np.fill_diagonal(expected_corr, 1.0)
    assert np.allclose(out, expected_corr * np.outer(vol, vol))
    assert np.allclose(np.diag(out), vol**2)


def test_volatility_and_correlation_combine():
    cov = np.array([[1.0, 0.5], [0.5, 4.0]])
    out = stress_covariance(
        cov, volatility_multipliers=[3.0, 2.0], correlation=-0.25
    )
    assert np.allclose(out, [[9.0, -3.0], [-3.0, 16.0]])


def test_single_asset_ignores_correlation():
    out = stress_covariance(
        [[0.04]], volatility_multipliers=[2.0], correlation=0.5
    )
    assert np.allclose(out, [[0.16]])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"volatility_multipliers": [1.0]},
        {"volatility_multipliers": [[1.0, 1.0], [1.0, 1.0]]},
        {"volatility_multipliers": "bad"},
        {"volatility_multipliers": ["1", "1"]},
        {"volatility_multipliers": [1.0, 0.0]},
        {"volatility_multipliers": [1.0, -2.0]},
        {"volatility_multipliers": [1.0, np.nan]},
        {"volatility_multipliers": [1.0, np.inf]},
        {"correlation": 1.0},
        {"correlation": -1.0},
        {"correlation": 1.5},
        {"correlation": np.nan},
        {"correlation": np.inf},
        {"correlation": True},
        {"correlation": "0.5"},
        {"correlation": [0.5, 0.5]},
    ],
)
def test_invalid_parameters_raise(kwargs):
    cov = np.array([[0.04, 0.01], [0.01, 0.01]])
    with pytest.raises(ValueError):
        stress_covariance(cov, **kwargs)


def test_stressed_covariance_stays_positive_definite():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 5))
    cov = a @ a.T + 0.1 * np.eye(5)
    for rho in (-0.2, 0.0, 0.5, 0.95):
        out = stress_covariance(cov, correlation=rho)
        np.linalg.cholesky(out)


def test_invalid_covariance_raises():
    with pytest.raises(ValueError):
        stress_covariance([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        stress_covariance([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0]])
    with pytest.raises(ValueError):
        stress_covariance([[1.0, np.nan], [np.nan, 1.0]])
