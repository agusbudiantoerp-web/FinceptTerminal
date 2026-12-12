import numpy as np
import pandas as pd
import pytest

from institutional_analytics_suite import market_regime, portfolio_risk, execution_cost, portfolio_liquidity_risk


def test_market_regime_detects_positive_breadth():
    idx = pd.date_range("2024-01-01", periods=90, freq="B")
    prices = pd.DataFrame({"A": np.linspace(100, 130, 90), "B": np.linspace(80, 100, 90)}, index=idx)
    result = market_regime(prices, 30)
    assert result["regime"] == "RISK-ON"
    assert result["breadth"] == 1.0
    assert set(result["asset_metrics"].index) == {"A", "B"}


def test_market_regime_rejects_short_history():
    with pytest.raises(ValueError):
        market_regime(pd.DataFrame({"A": [1, 2, 3]}), 20)


def test_portfolio_risk_normalizes_weights_and_returns_components():
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(rng.normal(0.0004, 0.01, (120, 2)), columns=["A", "B"])
    result = portfolio_risk(returns, {"A": 60, "B": 40}, 0.95)
    assert result["weights"].sum() == pytest.approx(1.0)
    assert result["annualized_volatility"] > 0
    assert result["historical_cvar"] >= result["historical_var"]
    assert result["contributions"]["Component Risk %"].sum() == pytest.approx(100.0)
    assert result["contributions"]["Component CVaR"].sum() == pytest.approx(result["historical_cvar"])
    assert result["contributions"]["Component CVaR %"].sum() == pytest.approx(100.0)
    assert result["parametric_cvar"] >= result["parametric_var"]
    assert result["contributions"]["Component Parametric CVaR"].sum() == pytest.approx(result["parametric_cvar"])
    assert result["contributions"]["Component Parametric CVaR %"].sum() == pytest.approx(100.0)


def test_portfolio_risk_rejects_negative_weights():
    returns = pd.DataFrame({"A": np.arange(10) / 100})
    with pytest.raises(ValueError):
        portfolio_risk(returns, {"A": -1})


def test_execution_cost_buy_and_sell_signs():
    buy = execution_cost("BUY", 100, 101, 10, 2)
    sell = execution_cost("SELL", 100, 99, 10, 2)
    assert buy["slippage_bps"] == pytest.approx(100)
    assert sell["slippage_bps"] == pytest.approx(100)
    assert buy["total_cost"] > buy["slippage_cost"]


def test_execution_cost_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        execution_cost("HOLD", 100, 101, 10)
    with pytest.raises(ValueError):
        execution_cost("BUY", 0, 101, 10)


def test_portfolio_liquidity_risk_calculates_horizon_and_cost():
    holdings = pd.DataFrame([
        {"Symbol": "AAA", "Quantity": 10000, "Price": 10, "ADV Shares": 50000, "Spread bps": 20},
        {"Symbol": "BBB", "Quantity": 20000, "Price": 5, "ADV Shares": 100000, "Spread bps": 10},
    ])
    result = portfolio_liquidity_risk(holdings, participation=0.10, impact_coefficient_bps=20)
    assert result["portfolio_market_value"] == pytest.approx(200000)
    assert result["max_days_to_liquidate"] == pytest.approx(2.0)
    assert result["estimated_liquidation_cost"] > 0
    assert result["weighted_liquidation_cost_bps"] > 0


def test_portfolio_liquidity_risk_rejects_duplicate_symbols_and_invalid_adv():
    base = {"Symbol": "AAA", "Quantity": 100, "Price": 10, "ADV Shares": 1000, "Spread bps": 5}
    with pytest.raises(ValueError):
        portfolio_liquidity_risk(pd.DataFrame([base, base]))
    invalid = dict(base, **{"ADV Shares": 0})
    with pytest.raises(ValueError):
        portfolio_liquidity_risk(pd.DataFrame([invalid]))



def test_liquidity_stress_increases_days_and_cost():
    holdings = pd.DataFrame([
        {"Symbol": "AAA", "Quantity": 10000, "Price": 10, "ADV Shares": 50000, "Spread bps": 20},
    ])
    base = portfolio_liquidity_risk(holdings, 0.10, 20, adv_haircut=0.0, spread_multiplier=1.0)
    stressed = portfolio_liquidity_risk(holdings, 0.10, 20, adv_haircut=0.50, spread_multiplier=2.0)
    assert stressed["max_stressed_days_to_liquidate"] > base["max_days_to_liquidate"]
    assert stressed["stressed_estimated_liquidation_cost"] > base["estimated_liquidation_cost"]
    assert stressed["liquidity_stress_cost_increase"] > 0


@pytest.mark.parametrize("haircut,multiplier", [(-0.1, 2.0), (1.0, 2.0), (0.2, 0.9), (0.2, np.inf)])
def test_liquidity_stress_rejects_invalid_assumptions(haircut, multiplier):
    holdings = pd.DataFrame([
        {"Symbol": "AAA", "Quantity": 100, "Price": 10, "ADV Shares": 1000, "Spread bps": 5},
    ])
    with pytest.raises(ValueError):
        portfolio_liquidity_risk(holdings, adv_haircut=haircut, spread_multiplier=multiplier)
