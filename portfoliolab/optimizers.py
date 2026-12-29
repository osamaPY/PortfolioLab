"""Long-only portfolio allocators."""

import numpy as np
from scipy.optimize import minimize


def _validate_covariance(cov):
    raw = np.asarray(cov)
    if raw.dtype.kind not in "fiu":
        raise ValueError("covariance must be a numeric array")
    matrix = raw.astype(float, copy=False)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be a square 2D array")
    if matrix.shape[0] < 1:
        raise ValueError("covariance must have at least 1 asset")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance must contain only finite values")
    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("covariance must be positive definite") from None
    return matrix


def min_variance_weights(cov):
    """Long-only weights summing to 1 that minimize portfolio variance."""
    matrix = _validate_covariance(cov)
    n = matrix.shape[0]
    if n == 1:
        return np.array([1.0])
    scale = np.sqrt(np.diag(matrix))
    corr = matrix / scale[:, None] / scale[None, :]
    x0 = scale / n
    result = minimize(
        lambda v: float(v @ corr @ v),
        x0,
        jac=lambda v: 2.0 * (corr @ v),
        method="SLSQP",
        bounds=[(0.0, float(s)) for s in scale],
        constraints={
            "type": "eq",
            "fun": lambda v: float(np.sum(v / scale) - 1.0),
            "jac": lambda v: 1.0 / scale,
        },
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"minimum variance optimization failed: {result.message}")
    weights = np.clip(result.x / scale, 0.0, None)
    return weights / weights.sum()


def risk_parity_weights(cov):
    """Long-only weights summing to 1 with equal risk contributions."""
    matrix = _validate_covariance(cov)
    n = matrix.shape[0]
    if n == 1:
        return np.array([1.0])
    weights = np.full(n, 1.0 / n)
    for _ in range(2000):
        previous = weights.copy()
        for i in range(n):
            diagonal = matrix[i, i]
            marginal = matrix @ weights
            off_diagonal = marginal[i] - diagonal * weights[i]
            other_variance = (
                float(weights @ marginal)
                - 2.0 * weights[i] * marginal[i]
                + weights[i] * weights[i] * diagonal
            )
            discriminant = (n - 2) ** 2 * off_diagonal**2 + (
                4.0 * (n - 1) * diagonal * other_variance
            )
            weights[i] = (
                -(n - 2) * off_diagonal + np.sqrt(max(discriminant, 0.0))
            ) / (2.0 * (n - 1) * diagonal)
        weights = weights / weights.sum()
        if np.max(np.abs(weights - previous)) < 1e-12:
            return weights
    raise RuntimeError("risk parity optimization failed to converge")


def _as_weights(weights, n_assets):
    raw = np.asarray(weights)
    if raw.dtype.kind not in "fiu":
        raise ValueError("weights must be a numeric array")
    w = raw.astype(float, copy=False)
    if w.ndim != 1 or w.size != n_assets:
        raise ValueError("weights must be a 1D array with one weight per asset")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must contain only finite values")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative")
    if not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("weights must sum to 1")
    return w


def risk_contributions(weights, cov):
    """Share of portfolio variance contributed by each asset."""
    matrix = _validate_covariance(cov)
    w = _as_weights(weights, matrix.shape[0])
    variance = float(w @ matrix @ w)
    return w * (matrix @ w) / variance
