"""Compare sample and Ledoit-Wolf allocation on synthetic returns."""

import numpy as np

from portfoliolab import (
    check_weights,
    ledoit_wolf_covariance,
    ledoit_wolf_shrinkage,
    min_variance_weights,
    risk_contributions,
    risk_parity_weights,
    rolling_allocations,
    sample_covariance,
    stress_covariance,
)


def _report(label, cov):
    weights = min_variance_weights(cov)
    parity = risk_parity_weights(cov)
    print(f"{label}")
    print(f"  min variance weights: {np.round(weights, 4)}")
    print(f"  min variance vol: {np.sqrt(weights @ cov @ weights):.5f}")
    print(f"  risk parity weights: {np.round(parity, 4)}")
    print(f"  risk parity vol: {np.sqrt(parity @ cov @ parity):.5f}")
    print(f"  risk contributions: {np.round(risk_contributions(parity, cov), 4)}")


def main():
    rng = np.random.default_rng(7)
    factor = rng.normal(0.0, 0.01, size=(250, 1))
    loadings = np.array([1.0, 0.6, -0.3, 0.0])
    shocks = rng.normal(0.0, 1.0, size=(250, 4)) * np.array([0.01, 0.015, 0.008, 0.02])
    returns = factor * loadings + shocks

    sample = sample_covariance(returns)
    shrunk = ledoit_wolf_covariance(returns)
    print(f"sample volatility: {np.round(np.sqrt(np.diag(sample)), 5)}")
    print(f"ledoit-wolf shrinkage: {ledoit_wolf_shrinkage(returns):.4f}")
    _report("sample covariance", sample)
    _report("ledoit-wolf covariance", shrunk)

    print("rolling min variance (window 60, rebalance every 21 days)")
    for label, covariance in [
        ("sample", "sample"),
        ("ledoit-wolf", "ledoit_wolf"),
    ]:
        result = rolling_allocations(
            returns, window=60, rebalance_every=21, covariance=covariance
        )
        print(
            f"  {label}: oos vol {result.portfolio_returns.std():.5f}, "
            f"total turnover {result.turnover.sum():.4f}, "
            f"mean turnover after build {result.turnover[1:].mean():.4f}"
        )

    weights = min_variance_weights(sample)
    stressed = stress_covariance(sample, correlation=0.9)
    stressed_weights = min_variance_weights(stressed)
    base_vol = np.sqrt(weights @ sample @ weights)
    stressed_vol = np.sqrt(weights @ stressed @ weights)
    turnover = 0.5 * np.sum(np.abs(stressed_weights - weights))
    print("correlation 0.9 stress on sample min variance")
    print(
        f"  vol {base_vol:.5f} -> {stressed_vol:.5f}, "
        f"rebalance turnover {turnover:.4f}"
    )
    check = check_weights(weights, max_weight=0.6)
    print(f"60% weight cap: ok={check.ok}")
    for violation in check.violations:
        print(f"  {violation}")


if __name__ == "__main__":
    main()
