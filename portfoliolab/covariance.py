"""Covariance estimators for asset return matrices."""

import numpy as np


def _as_returns(returns):
    raw = np.asarray(returns)
    if raw.dtype.kind not in "fiu":
        raise ValueError("returns must be a numeric array")
    x = raw.astype(float, copy=False)
    if x.ndim != 2:
        raise ValueError("returns must be a 2D array of shape (n_observations, n_assets)")
    if x.shape[0] < 2:
        raise ValueError("need at least 2 return observations")
    if x.shape[1] < 1:
        raise ValueError("need at least 1 asset")
    if not np.all(np.isfinite(x)):
        raise ValueError("returns must contain only finite values")
    return x


def sample_covariance(returns):
    """Sample covariance of returns with Bessel's correction (n - 1 denominator)."""
    x = _as_returns(returns)
    return np.atleast_2d(np.cov(x, rowvar=False, ddof=1))


def _ledoit_wolf_terms(x):
    """Return centered sample covariance (n denominator), target scale, and shrinkage."""
    centered = x - x.mean(axis=0)
    n, p = centered.shape
    sample = centered.T @ centered / n
    mu = float(np.trace(sample) / p)
    diff = sample - mu * np.eye(p)
    delta_sq = float(np.sum(diff * diff) / p)
    if delta_sq == 0.0:
        return sample, mu, 0.0
    row_norms_sq = np.einsum("ij,ij->i", centered, centered)
    beta_sq = (
        np.sum(row_norms_sq * row_norms_sq) - n * np.sum(sample * sample)
    ) / (n * n * p)
    shrinkage = min(max(float(beta_sq), 0.0), delta_sq) / delta_sq
    return sample, mu, float(shrinkage)


def ledoit_wolf_shrinkage(returns):
    """Ledoit-Wolf shrinkage intensity toward a scaled identity target, in [0, 1].

    Returns are centered by their sample mean and the biased (n denominator)
    covariance is shrunk toward ``mu * I`` with ``mu = trace(S) / n_assets``.
    """
    return _ledoit_wolf_terms(_as_returns(returns))[2]


def ledoit_wolf_covariance(returns):
    """Ledoit-Wolf shrinkage covariance matrix toward a scaled identity target."""
    sample, mu, shrinkage = _ledoit_wolf_terms(_as_returns(returns))
    return (1.0 - shrinkage) * sample + shrinkage * mu * np.eye(sample.shape[0])
