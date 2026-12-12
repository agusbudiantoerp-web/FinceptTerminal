import numpy as np
import pandas as pd
import pytest

from risk_budgeting import optimize_risk_budget, risk_contribution


def sample_returns(n=160):
    rng = np.random.default_rng(42)
    common = rng.normal(0.0003, 0.008, n)
    return pd.DataFrame({
        "AAA": common + rng.normal(0, 0.004, n),
        "BBB": 0.0001 + rng.normal(0, 0.012, n),
        "CCC": -0.0001 + rng.normal(0, 0.006, n),
    })


def test_optimizer_respects_position_bounds_and_full_investment():
    result = optimize_risk_budget(sample_returns(), [1, 1, 1], min_weight=0.10, max_weight=0.55)
    assert np.isclose(result["weights"].sum(), 1.0)
    assert np.all(result["weights"] >= 0.10 - 1e-6)
    assert np.all(result["weights"] <= 0.55 + 1e-6)
    assert np.isfinite(result["achieved_budgets"]).all()


def test_optimizer_normalizes_target_budgets():
    result = optimize_risk_budget(sample_returns(), [20, 30, 50])
    assert np.isclose(result["target_budgets"].sum(), 1.0)
    assert np.isclose(result["weights"].sum(), 1.0)


@pytest.mark.parametrize("minimum,maximum", [(-0.1, 0.5), (0.2, 1.1), (0.7, 0.2), (0.4, 0.5)])
def test_optimizer_rejects_invalid_or_infeasible_bounds(minimum, maximum):
    with pytest.raises(ValueError):
        optimize_risk_budget(sample_returns(), [1, 1, 1], min_weight=minimum, max_weight=maximum)


def test_risk_contribution_reconciles_to_portfolio_volatility():
    returns = sample_returns()
    weights = np.array([0.4, 0.35, 0.25])
    result = risk_contribution(returns, weights)
    components = result["contributions"]["Component Volatility Contribution %"].sum()
    assert np.isclose(components, result["portfolio_volatility"] * 100, rtol=1e-6)
    assert np.isclose(result["contributions"]["Weight %"].sum(), 100.0)
