"""Rolling out-of-sample portfolio allocation."""

import math
from dataclasses import dataclass

import numpy as np

from .covariance import _as_returns, ledoit_wolf_covariance, sample_covariance
from .optimizers import _as_weights, min_variance_weights

_ESTIMATORS = {
    "sample": sample_covariance,
    "ledoit_wolf": ledoit_wolf_covariance,
}


@dataclass(frozen=True)
class RollingAllocation:
    """Weights set on trailing windows, out-of-sample returns and turnover."""

    rebalance_indices: np.ndarray
    weights: np.ndarray
    portfolio_returns: np.ndarray
    turnover: np.ndarray


def _int_at_least(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def _cost_rate(cost_bps):
    if isinstance(cost_bps, bool) or not isinstance(
        cost_bps, (int, float, np.integer, np.floating)
    ):
        raise ValueError("cost_bps must be a real number")
    rate = float(cost_bps)
    if not math.isfinite(rate):
        raise ValueError("cost_bps must be finite")
    if rate < 0.0:
        raise ValueError("cost_bps must be non-negative")
    return rate / 10_000.0


def _charge_costs(portfolio_returns, rebalance_indices, turnover, rate):
    net = portfolio_returns.copy()
    net[rebalance_indices - rebalance_indices[0]] -= rate * turnover
    return net


def apply_trading_costs(allocation, cost_bps=0.0):
    """Return a copy of ``allocation.portfolio_returns`` with costs charged.

    ``cost_bps`` times one-way turnover is subtracted from the return on each
    rebalance day. The allocation itself is not modified.
    """
    if not isinstance(allocation, RollingAllocation):
        raise ValueError("allocation must be a RollingAllocation")
    return _charge_costs(
        allocation.portfolio_returns,
        allocation.rebalance_indices,
        allocation.turnover,
        _cost_rate(cost_bps),
    )


def rolling_allocations(
    returns,
    window,
    rebalance_every=1,
    covariance="sample",
    weights_fn=min_variance_weights,
    cost_bps=0.0,
):
    """Allocate on trailing windows and measure out-of-sample returns and turnover.

    At each rebalance index ``t`` (the first day the new weights apply), the
    covariance is estimated from ``returns[t - window:t]``, so no day in the
    estimation window is part of the return it predicts. The first rebalance
    index is ``window``. Turnover is one-way per rebalance: the first rebalance
    builds the portfolio from cash and counts as 1.0, later ones are
    ``0.5 * sum(abs(w_new - w_old))``. When ``cost_bps`` is positive,
    ``cost_bps`` times one-way turnover is subtracted from the return on each
    rebalance day.
    """
    x = _as_returns(returns)
    n, n_assets = x.shape
    window = _int_at_least(window, "window", 2)
    if window >= n:
        raise ValueError("window must be smaller than the number of return observations")
    rebalance_every = _int_at_least(rebalance_every, "rebalance_every", 1)
    cost_rate = _cost_rate(cost_bps)
    if isinstance(covariance, str):
        if covariance not in _ESTIMATORS:
            raise ValueError("covariance must be 'sample', 'ledoit_wolf' or a callable")
        estimator = _ESTIMATORS[covariance]
    elif callable(covariance):
        estimator = covariance
    else:
        raise ValueError("covariance must be 'sample', 'ledoit_wolf' or a callable")
    if not callable(weights_fn):
        raise ValueError("weights_fn must be callable")

    indices = np.arange(window, n, rebalance_every)
    weights = np.empty((len(indices), n_assets))
    for i, t in enumerate(indices):
        cov = estimator(x[t - window : t])
        weights[i] = _as_weights(weights_fn(cov), n_assets)

    portfolio_returns = np.empty(n - window)
    for i, t in enumerate(indices):
        stop = indices[i + 1] if i + 1 < len(indices) else n
        portfolio_returns[t - window : stop - window] = x[t:stop] @ weights[i]

    turnover = np.empty(len(indices))
    turnover[0] = 1.0
    if len(indices) > 1:
        turnover[1:] = 0.5 * np.sum(np.abs(np.diff(weights, axis=0)), axis=1)
    if cost_rate:
        portfolio_returns = _charge_costs(
            portfolio_returns, indices, turnover, cost_rate
        )
    return RollingAllocation(indices, weights, portfolio_returns, turnover)
