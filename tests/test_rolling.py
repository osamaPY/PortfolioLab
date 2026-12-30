from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from portfoliolab import (
    apply_trading_costs,
    ledoit_wolf_covariance,
    min_variance_weights,
    risk_contributions,
    risk_parity_weights,
    rolling_allocations,
    sample_covariance,
)


def _returns(seed=0, n=20, p=3):
    return np.random.default_rng(seed).normal(0.0, 0.01, size=(n, p))


def test_rolling_manual_two_assets():
    returns = np.array(
        [
            [0.01, 0.0],
            [0.02, -0.01],
            [0.03, 0.01],
            [-0.01, 0.02],
            [0.02, 0.02],
        ]
    )
    result = rolling_allocations(returns, window=3, rebalance_every=1)
    assert np.array_equal(result.rebalance_indices, [3, 4])
    first = min_variance_weights(sample_covariance(returns[:3]))
    second = min_variance_weights(sample_covariance(returns[1:4]))
    assert np.allclose(result.weights, [first, second])
    expected_returns = [returns[3] @ first, returns[4] @ second]
    assert np.allclose(result.portfolio_returns, expected_returns)
    assert np.allclose(
        result.turnover,
        [1.0, 0.5 * np.sum(np.abs(second - first))],
    )


def test_rolling_uses_only_trailing_window():
    returns = _returns(seed=4, n=20, p=3)
    result = rolling_allocations(returns, window=5, rebalance_every=4)
    assert np.array_equal(result.rebalance_indices, [5, 9, 13, 17])
    for i, t in enumerate(result.rebalance_indices):
        expected = min_variance_weights(sample_covariance(returns[t - 5 : t]))
        assert np.allclose(result.weights[i], expected)

    changed = returns.copy()
    changed[13:] += 0.05
    updated = rolling_allocations(changed, window=5, rebalance_every=4)
    assert np.allclose(updated.portfolio_returns[:8], result.portfolio_returns[:8])
    assert np.array_equal(updated.weights[:3], result.weights[:3])
    assert not np.allclose(updated.weights[3], result.weights[3])


def test_rolling_holds_weights_between_rebalances():
    returns = _returns(seed=2, n=12, p=2)
    result = rolling_allocations(returns, window=4, rebalance_every=3)
    assert np.array_equal(result.rebalance_indices, [4, 7, 10])
    w0, w1, w2 = result.weights
    expected = np.concatenate(
        [returns[4:7] @ w0, returns[7:10] @ w1, returns[10:12] @ w2]
    )
    assert result.portfolio_returns.shape == (8,)
    assert np.allclose(result.portfolio_returns, expected)


def test_rolling_returns_start_after_window():
    returns = _returns(seed=3, n=15, p=3)
    result = rolling_allocations(returns, window=6, rebalance_every=5)
    assert result.portfolio_returns.shape == (9,)
    assert np.allclose(result.portfolio_returns[:5], returns[6:11] @ result.weights[0])
    assert np.allclose(result.portfolio_returns[5:], returns[11:15] @ result.weights[1])


def test_rolling_turnover_counts_build_and_weight_changes():
    sequence = iter(
        [
            np.array([0.5, 0.5]),
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([0.25, 0.75]),
        ]
    )
    returns = _returns(seed=5, n=10, p=2)
    result = rolling_allocations(
        returns,
        window=2,
        rebalance_every=2,
        weights_fn=lambda cov: next(sequence),
    )
    assert np.array_equal(result.rebalance_indices, [2, 4, 6, 8])
    assert np.allclose(result.turnover, [1.0, 0.5, 0.0, 0.75])


@pytest.mark.parametrize("name", ["sample", "ledoit_wolf"])
def test_rolling_selects_covariance_estimator(name):
    returns = _returns(seed=7, n=25, p=4)
    estimator = sample_covariance if name == "sample" else ledoit_wolf_covariance
    result = rolling_allocations(
        returns, window=10, rebalance_every=5, covariance=name
    )
    for i, t in enumerate(result.rebalance_indices):
        expected = min_variance_weights(estimator(returns[t - 10 : t]))
        assert np.allclose(result.weights[i], expected)


def test_rolling_accepts_callable_covariance_and_risk_parity():
    windows = []

    def covariance(window):
        windows.append(window.copy())
        return sample_covariance(window)

    returns = _returns(seed=8, n=30, p=3)
    result = rolling_allocations(
        returns,
        window=8,
        rebalance_every=7,
        covariance=covariance,
        weights_fn=risk_parity_weights,
    )
    assert len(windows) == len(result.rebalance_indices)
    for i, (window, weights) in enumerate(zip(windows, result.weights)):
        t = result.rebalance_indices[i]
        assert np.array_equal(window, returns[t - 8 : t])
        assert np.allclose(
            risk_contributions(weights, sample_covariance(window)), 1.0 / 3.0
        )


def test_rolling_single_asset():
    returns = _returns(seed=1, n=8, p=1)
    result = rolling_allocations(returns, window=4, rebalance_every=2)
    assert np.allclose(result.weights, np.ones((2, 1)))
    assert np.allclose(result.portfolio_returns, returns[4:, 0])
    assert np.allclose(result.turnover, [1.0, 0.0])


def test_rolling_charges_costs_only_on_rebalance_days():
    returns = _returns(seed=10, n=10, p=2)
    gross = rolling_allocations(returns, window=3, rebalance_every=2)
    net = rolling_allocations(returns, window=3, rebalance_every=2, cost_bps=10.0)
    assert np.array_equal(net.weights, gross.weights)
    assert np.array_equal(net.turnover, gross.turnover)
    expected = gross.portfolio_returns.copy()
    offsets = gross.rebalance_indices - gross.rebalance_indices[0]
    expected[offsets] -= (10.0 / 10_000.0) * gross.turnover
    assert np.allclose(net.portfolio_returns, expected)
    assert np.allclose(apply_trading_costs(gross, 10.0), expected)
    assert np.array_equal(
        rolling_allocations(returns, window=3, rebalance_every=2, cost_bps=0.0)
        .portfolio_returns,
        gross.portfolio_returns,
    )


@pytest.mark.parametrize(
    "cost_bps", [-1.0, np.nan, np.inf, True, "5", None]
)
def test_rolling_rejects_bad_cost(cost_bps):
    with pytest.raises(ValueError):
        rolling_allocations(
            _returns(n=10, p=2), window=3, rebalance_every=2, cost_bps=cost_bps
        )


def test_apply_trading_costs_requires_rolling_allocation():
    with pytest.raises(ValueError):
        apply_trading_costs(object(), 10.0)


def test_rolling_does_not_mutate_returns():
    returns = _returns(seed=9, n=12, p=2)
    before = returns.copy()
    rolling_allocations(returns, window=4, rebalance_every=3)
    assert np.array_equal(returns, before)


def test_rolling_result_is_frozen():
    result = rolling_allocations(_returns(n=8, p=2), window=4)
    with pytest.raises(FrozenInstanceError):
        result.turnover = np.zeros(2)


@pytest.mark.parametrize("bad", [[0.01, 0.02], [], np.zeros((2, 2, 2)), [[0.01, np.nan], [0.02, 0.01]]])
def test_rolling_rejects_bad_returns(bad):
    with pytest.raises(ValueError):
        rolling_allocations(bad, window=2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 1},
        {"window": 12},
        {"window": 2.5},
        {"window": True},
        {"window": 4, "rebalance_every": 0},
        {"window": 4, "rebalance_every": 1.5},
        {"window": 4, "rebalance_every": True},
        {"window": 4, "covariance": "missing"},
        {"window": 4, "covariance": 3},
        {"window": 4, "weights_fn": None},
    ],
)
def test_rolling_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        rolling_allocations(_returns(n=12, p=2), **kwargs)


@pytest.mark.parametrize(
    "bad",
    [
        [0.5],
        [0.6, 0.4, 0.0],
        [0.6, 0.5],
        [1.2, -0.2],
        [np.nan, 1.0],
        ["a", "b"],
        [True, False],
        [[0.5, 0.5]],
        None,
    ],
)
def test_rolling_rejects_bad_weights_fn_output(bad):
    with pytest.raises(ValueError):
        rolling_allocations(
            _returns(n=8, p=2),
            window=3,
            weights_fn=lambda cov: bad,
        )
