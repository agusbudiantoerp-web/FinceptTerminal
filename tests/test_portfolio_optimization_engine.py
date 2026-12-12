import numpy as np
import pytest

from portfolio_optimization_engine import optimize_long_only


def inputs():
    mu = np.array([0.06, 0.10, 0.13])
    cov = np.array([
        [0.0100, 0.0020, 0.0010],
        [0.0020, 0.0225, 0.0040],
        [0.0010, 0.0040, 0.0400],
    ])
    return mu, cov


def test_returns_minimum_volatility_and_maximum_sharpe_solutions():
    mu, cov = inputs()
    result = optimize_long_only(mu, cov, candidates=500)
    assert np.isclose(result["weights"][result["minimum_volatility_index"]].sum(), 1)
    assert np.isclose(result["weights"][result["maximum_sharpe_index"]].sum(), 1)
    assert result["maximum_sharpe_index"] != result["minimum_volatility_index"]


def test_target_volatility_solution_obeys_risk_limit_and_weight_bounds():
    mu, cov = inputs()
    target = 0.18
    result = optimize_long_only(mu, cov, min_weight=0.05, max_weight=0.70,
                                candidates=500, target_volatility=target)
    idx = result["target_volatility_index"]
    weights = result["weights"][idx]
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.05 - 1e-6)
    assert np.all(weights <= 0.70 + 1e-6)
    assert result["volatility"][idx] <= target + 1e-6


def test_target_volatility_can_be_omitted_without_changing_api():
    mu, cov = inputs()
    result = optimize_long_only(mu, cov, candidates=500)
    assert result["target_volatility_index"] is None


def test_infeasible_target_volatility_fails_explicitly():
    mu, cov = inputs()
    with pytest.raises(RuntimeError, match="Target-volatility optimizer failed"):
        optimize_long_only(mu, cov, candidates=500, target_volatility=0.001)
