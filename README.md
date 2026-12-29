# PortfolioLab

Small Python library for covariance estimation and long-only portfolio
allocation. It uses NumPy and SciPy and is meant as the allocation piece of a
quant research set.

## What is in it

- `sample_covariance(returns)`: sample covariance with Bessel's correction
  (`n - 1` denominator).
- `ledoit_wolf_shrinkage(returns)` and `ledoit_wolf_covariance(returns)`:
  Ledoit-Wolf shrinkage toward a scaled identity target, returns centered by
  their sample mean.
- `min_variance_weights(cov)`: long-only weights summing to 1 that minimize
  portfolio variance `w^T C w`.
- `risk_parity_weights(cov)`: long-only weights summing to 1 with equal risk
  contributions.
- `risk_contributions(weights, cov)`: share of portfolio variance contributed
  by each asset.
- `rolling_allocations(returns, window, rebalance_every=1, covariance="sample",
  weights_fn=min_variance_weights)`: applies an allocator on trailing windows
  and returns out-of-sample daily returns and one-way turnover
  (`RollingAllocation`).

## Install

Requires Python 3.10+, NumPy and SciPy.

Install the tagged release from GitHub:

```powershell
pip install "portfoliolab @ git+https://github.com/osamaPY/PortfolioLab.git@v0.2.0"
```

For development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python examples/demo.py
```

## Example

```python
from portfoliolab import min_variance_weights, risk_parity_weights, risk_contributions

cov = [[0.04, 0.005], [0.005, 0.01]]
w = min_variance_weights(cov)
print(w)                        # [0.125 0.875]
print(risk_parity_weights(cov)) # [0.33333333 0.66666667]
print(risk_contributions(w, cov))
```

`examples/demo.py` compares sample and Ledoit-Wolf covariance on 250 seeded
synthetic daily returns for four assets. Output:

```text
sample volatility: [0.01262 0.01594 0.00776 0.02015]
ledoit-wolf shrinkage: 0.0558
sample covariance
  min variance weights: [0.2428 0.0938 0.6092 0.0542]
  min variance vol: 0.00564
  risk parity weights: [0.235  0.1831 0.4347 0.1472]
  risk parity vol: 0.00619
  risk contributions: [0.25 0.25 0.25 0.25]
ledoit-wolf covariance
  min variance weights: [0.2461 0.1101 0.5764 0.0674]
  min variance vol: 0.00592
  risk parity weights: [0.2389 0.191  0.4148 0.1553]
  risk parity vol: 0.00640
  risk contributions: [0.25 0.25 0.25 0.25]
rolling min variance (window 60, rebalance every 21 days)
  sample: oos vol 0.00599, total turnover 1.7744, mean turnover after build 0.0860
  ledoit-wolf: oos vol 0.00618, total turnover 1.5302, mean turnover after build 0.0589
```

## Method notes

Ledoit-Wolf shrinks the biased covariance `S` (returns centered, `n`
denominator) toward `mu * I` with `mu = trace(S) / n_assets`:

```text
Sigma = (1 - delta) * S + delta * mu * I
delta = min(beta^2, d^2) / d^2
d^2   = ||S - mu * I||_F^2 / p
beta^2 = (sum_t ||x_t||^4 - n * ||S||_F^2) / (n^2 * p)
```

The tests compare it with `sklearn.covariance.LedoitWolf`. `scikit-learn` is
only a test dependency; the package itself needs NumPy and SciPy.

Minimum variance is solved with SLSQP on a correlation-scaled problem, so
assets with very different volatility scales do not hurt convergence. Risk
parity uses cyclic coordinate descent, solving one quadratic equation per asset
per sweep until the weights change by less than `1e-12` (it raises
`RuntimeError` if 2000 sweeps are not enough).

Rolling allocation sets weights at index `t` from returns `t - window`
through `t - 1` and applies them from day `t` to the next rebalance, so an
estimation day is never part of the return it predicts. Turnover is one-way
per rebalance: the first rebalance builds the portfolio from cash and counts as
1.0; later rebalances are `0.5 * sum(abs(w_new - w_old))`. Trading costs are not
charged. In the demo, Ledoit-Wolf lowers mean turnover after the build from
0.0860 to 0.0589, with slightly higher out-of-sample volatility.

## Rules

- `returns` must be a finite 2D numeric array with at least 2 observations and
  1 asset.
- `cov` must be square, finite, symmetric and positive definite. Singular
  covariance matrices are rejected.
- Weights must be finite, non-negative and sum to 1.
- For `rolling_allocations`, `window` is an integer in
  `[2, n_observations - 1]`, `rebalance_every >= 1`, `covariance` is `"sample"`,
  `"ledoit_wolf"` or a callable taking a window of returns, and `weights_fn(cov)`
  must return valid weights.

## Tests

```powershell
pytest
python examples/demo.py
```

111 tests cover the covariance formulas, agreement with scikit-learn, weight
optimality and KKT conditions, equal risk contributions, scale invariance,
rolling window isolation, turnover accounting and input validation.

## Limitations

- Long-only fully invested portfolios only. There are no upper bounds,
  turnover penalties or transaction costs yet.
- Risk parity weights are always strictly positive, so zero positions are not
  possible.
- No efficient frontier, covariance heatmaps, stress tests or report yet.
- Rolling allocation reports turnover but does not charge trading costs.
