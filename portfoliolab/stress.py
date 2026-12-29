"""Covariance stress scenarios."""

import math

import numpy as np

from .optimizers import _validate_covariance


def stress_covariance(cov, volatility_multipliers=None, correlation=None):
    """Return a covariance matrix with shocked volatilities and correlations.

    ``volatility_multipliers`` scales each asset's volatility (default 1), so
    variances scale by the square and covariances by the product of two
    multipliers. ``correlation``, when given, replaces every pairwise
    correlation with that value while keeping the stressed volatilities.
    """
    matrix = _validate_covariance(cov)
    n = matrix.shape[0]
    multipliers = np.ones(n)
    if volatility_multipliers is not None:
        raw = np.asarray(volatility_multipliers)
        if raw.dtype.kind not in "fiu":
            raise ValueError("volatility_multipliers must be a numeric array")
        multipliers = raw.astype(float, copy=False)
        if multipliers.ndim != 1 or multipliers.size != n:
            raise ValueError(
                "volatility_multipliers must be a 1D array with one value per asset"
            )
        if not np.all(np.isfinite(multipliers)):
            raise ValueError("volatility_multipliers must contain only finite values")
        if np.any(multipliers <= 0.0):
            raise ValueError("volatility_multipliers must be positive")

    stressed = matrix * multipliers[:, None] * multipliers[None, :]
    if correlation is not None:
        if isinstance(correlation, bool) or not isinstance(
            correlation, (int, float, np.integer, np.floating)
        ):
            raise ValueError("correlation must be a real number")
        rho = float(correlation)
        if not math.isfinite(rho):
            raise ValueError("correlation must be finite")
        if n > 1 and not (-1.0 / (n - 1) < rho < 1.0):
            raise ValueError("correlation must give a positive definite matrix")
        vols = np.sqrt(np.diag(stressed))
        corr = np.full((n, n), rho)
        np.fill_diagonal(corr, 1.0)
        stressed = corr * np.outer(vols, vols)

    try:
        np.linalg.cholesky(stressed)
    except np.linalg.LinAlgError:
        raise ValueError("stressed covariance must be positive definite") from None
    return stressed
