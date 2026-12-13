import numpy as np
import pandas as pd
import pytest

from factor_risk_model import calculate_factor_decomposition


def make_returns(n=100):
    rng = np.random.default_rng(42)
    index = pd.date_range("2025-01-01", periods=n, freq="B")
    factors = pd.DataFrame({
        "MARKET": rng.normal(0, 0.01, n),
        "VALUE": rng.normal(0, 0.006, n),
    }, index=index)
    assets = pd.DataFrame({
        "FUND_A": 0.8 * factors["MARKET"] + 0.3 * factors["VALUE"] + rng.normal(0, 0.003, n),
        "FUND_B": -0.2 * factors["MARKET"] + 0.7 * factors["VALUE"] + rng.normal(0, 0.004, n),
    }, index=index)
    return assets, factors


def test_factor_model_returns_beta_uncertainty_and_risk_decomposition():
    assets, factors = make_returns()
    result = calculate_factor_decomposition(assets, factors)
    assert len(result["summary"]) == 2
    assert set(result["betas"]["Factor"]) == {"MARKET", "VALUE"}
    assert {"Beta Std Error", "Beta t-stat"}.issubset(result["betas"].columns)
    assert (result["betas"]["Beta Std Error"] >= 0).all()
    assert np.isfinite(result["betas"]["Beta t-stat"]).all()
    assert (result["betas"]["Beta t-stat"].abs() > 0).any()
    assert np.isfinite(result["factor_contributions"]["Systematic Variance Contribution %"]).all()


def test_factor_model_rejects_insufficient_and_rank_deficient_data():
    assets, factors = make_returns(59)
    with pytest.raises(ValueError, match="Insufficient aligned"):
        calculate_factor_decomposition(assets, factors)
    assets, factors = make_returns()
    factors["DUPLICATE"] = factors["MARKET"]
    with pytest.raises(ValueError, match="rank deficient"):
        calculate_factor_decomposition(assets, factors)


def test_factor_model_rejects_returns_at_or_below_minus_100_percent():
    assets, factors = make_returns()
    assets.iloc[0, 0] = -1.0
    with pytest.raises(ValueError, match="greater than -100%"):
        calculate_factor_decomposition(assets, factors)


@pytest.mark.parametrize("lags", [True, np.bool_(True), -1, 2.5])
def test_factor_model_rejects_invalid_hac_lags(lags):
    assets, factors = make_returns()
    with pytest.raises(ValueError, match="HAC lags"):
        calculate_factor_decomposition(assets, factors, hac_lags=lags)


def test_factor_model_supports_newey_west_hac_covariance():
    assets, factors = make_returns()
    result = calculate_factor_decomposition(assets, factors, hac_lags=5)
    assert np.isfinite(result["betas"]["Beta Std Error"]).all()
    assert (result["betas"]["Beta Std Error"] >= 0).all()
