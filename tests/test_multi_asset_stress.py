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



def test_named_scenario_comparison_ranks_worst_case_and_reconciles():
    scenarios = pd.DataFrame([
        {"Scenario":"Risk-off","Asset Class":"Equity","Shock %":-30.0},
        {"Scenario":"Risk-off","Asset Class":"Bonds","Shock %":-4.0},
        {"Scenario":"Inflation","Asset Class":"Equity","Shock %":-10.0},
        {"Scenario":"Inflation","Asset Class":"Bonds","Shock %":-12.0},
    ])
    from multi_asset_stress import compare_portfolio_scenarios
    result = compare_portfolio_scenarios(holdings(), scenarios)
    assert result["scenario_count"] == 2
    assert result["worst_scenario"] == "Risk-off"
    assert result["summary"].iloc[0]["Portfolio Return %"] < result["summary"].iloc[1]["Portfolio Return %"]
    assert result["details"]["Risk-off"]["pnl"] == pytest.approx(-19600.0)


def test_named_scenario_comparison_rejects_incomplete_or_duplicate_scenarios():
    from multi_asset_stress import compare_portfolio_scenarios
    incomplete = pd.DataFrame([{"Scenario":"Stress","Asset Class":"Equity","Shock %":-20.0}])
    with pytest.raises(ValueError, match="missing shocks"):
        compare_portfolio_scenarios(holdings(), incomplete)
    duplicate = pd.DataFrame([
        {"Scenario":"Stress","Asset Class":"Equity","Shock %":-20.0},
        {"Scenario":"Stress","Asset Class":"Equity","Shock %":-10.0},
        {"Scenario":"Stress","Asset Class":"Bonds","Shock %":-5.0},
    ])
    with pytest.raises(ValueError, match="only one shock"):
        compare_portfolio_scenarios(holdings(), duplicate)
