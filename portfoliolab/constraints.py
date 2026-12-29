"""Weight constraint checks."""

import math
from dataclasses import dataclass

import numpy as np

from .optimizers import _as_weights


def _as_vector(values, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array")
    array = raw.astype(float, copy=False)
    if array.ndim != 1 or array.size < 1:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class ConstraintReport:
    """Result of checking portfolio weights against allocation limits."""

    total_weight: float
    turnover: float | None
    violations: tuple[str, ...]

    @property
    def ok(self):
        return not self.violations


def check_weights(
    weights,
    *,
    min_weight=0.0,
    max_weight=1.0,
    tolerance=1e-8,
    previous_weights=None,
    max_turnover=None,
):
    """Check weights against sum, position bound and turnover limits.

    Structural problems (non-numeric, non-finite, mismatched lengths) raise
    ``ValueError``. Limit breaches are collected in ``violations`` instead.
    ``previous_weights`` must be a valid long-only portfolio when given.
    Turnover is one-way, ``0.5 * sum(abs(w - previous))``, and is computed
    whenever ``previous_weights`` is given.
    """
    w = _as_vector(weights, "weights")
    min_weight = _finite_real(min_weight, "min_weight")
    max_weight = _finite_real(max_weight, "max_weight")
    tolerance = _finite_real(tolerance, "tolerance")
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    if min_weight < 0.0 or max_weight > 1.0:
        raise ValueError("min_weight and max_weight must lie in [0, 1]")
    if min_weight > max_weight:
        raise ValueError("min_weight must not exceed max_weight")

    previous = None
    if previous_weights is not None:
        previous = _as_weights(previous_weights, w.size)
    if max_turnover is not None:
        max_turnover = _finite_real(max_turnover, "max_turnover")
        if max_turnover < 0.0:
            raise ValueError("max_turnover must be non-negative")
        if previous is None:
            raise ValueError("max_turnover requires previous_weights")

    total = float(w.sum())
    violations = []
    if abs(total - 1.0) > tolerance:
        violations.append(f"weights sum to {total:.6g}, not 1")
    for i, value in enumerate(w):
        if value < min_weight - tolerance:
            violations.append(
                f"weight {i} is {value:.6g}, below minimum {min_weight:.6g}"
            )
        elif value > max_weight + tolerance:
            violations.append(
                f"weight {i} is {value:.6g}, above maximum {max_weight:.6g}"
            )

    turnover = None
    if previous is not None:
        turnover = 0.5 * float(np.sum(np.abs(w - previous)))
        if max_turnover is not None and turnover > max_turnover + tolerance:
            violations.append(
                f"one-way turnover is {turnover:.6g}, "
                f"above limit {max_turnover:.6g}"
            )
    return ConstraintReport(total, turnover, tuple(violations))
