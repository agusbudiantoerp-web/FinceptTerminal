import numpy as np
import pandas as pd
import pytest

from institutional_analytics_suite import market_regime, portfolio_risk, execution_cost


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
