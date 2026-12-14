import math

import numpy as np
import pandas as pd
import pytest

from streamlit_app.unified_risk_dashboard import calculate_var_cvar


def test_var_cvar_exposes_one_day_and_ten_day_risk():
    returns = pd.Series(np.linspace(-0.025, 0.018, 80))
    result = calculate_var_cvar(returns, 0.95)
    assert result["Observations"] == 80
    assert result["Historical VaR (10D approx.)"] == pytest.approx(
        result["Historical VaR (1D)"] * math.sqrt(10)
    )
    assert result["Historical CVaR (10D approx.)"] == pytest.approx(
        result["Historical CVaR (1D)"] * math.sqrt(10)
    )
    assert result["Annualized Volatility"] == pytest.approx(
        result["Daily Volatility"] * math.sqrt(252)
    )


def test_drawdown_and_distribution_diagnostics_are_reported():
    returns = pd.Series([0.01, 0.02, -0.15, 0.01, 0.005] * 10)
    result = calculate_var_cvar(returns, 0.90)
    assert result["Maximum Drawdown"] < 0
    assert result["Worst Daily Return"] == pytest.approx(-0.15)
    assert np.isfinite(result["Return Skewness"])
    assert np.isfinite(result["Excess Kurtosis"])


def test_invalid_total_loss_return_is_rejected():
    returns = pd.Series([0.001] * 29 + [-1.0])
    with pytest.raises(ValueError, match="greater than -100%"):
        calculate_var_cvar(returns)


def test_insufficient_history_is_rejected():
    with pytest.raises(ValueError, match="at least 30"):
        calculate_var_cvar(pd.Series([0.01] * 29))
