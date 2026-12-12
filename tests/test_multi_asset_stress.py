import numpy as np
import pandas as pd
import pytest

from multi_asset_stress import calculate_portfolio_stress


def holdings():
    return pd.DataFrame([
        {"Ticker":"AAA","Asset Class":"Equity","Market Value":60000.0},
        {"Ticker":"BBB","Asset Class":"Bonds","Market Value":40000.0},
    ])


def shocks():
    return pd.DataFrame([
        {"Asset Class":"Equity","Shock %":-20.0},
        {"Asset Class":"Bonds","Shock %":5.0},
    ])


def test_stress_reports_position_and_asset_class_contributions():
    result = calculate_portfolio_stress(holdings(), shocks())
    assert np.isclose(result["base_value"], 100000.0)
    assert np.isclose(result["pnl"], -10000.0)
    assert np.isclose(result["stressed_value"], 90000.0)
    classes = result["by_asset_class"].set_index("Asset Class")
    assert np.isclose(classes.loc["Equity","P&L Impact"], -12000.0)
    assert np.isclose(classes.loc["Bonds","P&L Impact"], 2000.0)
    assert np.isclose(classes["Contribution to Portfolio P&L %"].sum(), -10.0)


def test_stress_rejects_missing_class_shock_and_invalid_shock():
    with pytest.raises(ValueError, match="No shock supplied"):
        calculate_portfolio_stress(holdings(), shocks().iloc[:1])
    bad = shocks()
    bad.loc[0,"Shock %"] = -101
    with pytest.raises(ValueError, match="below -100%"):
        calculate_portfolio_stress(holdings(), bad)


def test_stress_rejects_duplicate_tickers_and_nonfinite_market_values():
    bad = holdings()
    bad.loc[1,"Ticker"] = "AAA"
    with pytest.raises(ValueError, match="Each ticker"):
        calculate_portfolio_stress(bad, shocks())
    bad = holdings()
    bad.loc[0,"Market Value"] = np.inf
    with pytest.raises(ValueError, match="finite numbers"):
        calculate_portfolio_stress(bad, shocks())
