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


def test_historical_crisis_replay_calculates_portfolio_path_and_tail_metrics():
    from multi_asset_stress import calculate_historical_crisis_replay
    returns = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=4, freq="B"),
        "AAA": [0.10, -0.20, 0.05, 0.02],
        "BBB": [0.02, 0.01, -0.03, 0.01],
    })
    result = calculate_historical_crisis_replay(holdings(), returns)
    expected = (1 + (returns["AAA"] * .6 + returns["BBB"] * .4)).prod()
    assert result["observations"] == 4
    assert result["total_return_pct"] == pytest.approx((expected - 1) * 100)
    assert result["max_drawdown_pct"] < 0
    assert result["worst_day_pct"] == pytest.approx(-11.6)


def test_historical_crisis_replay_rejects_missing_tickers_bad_dates_and_short_history():
    from multi_asset_stress import calculate_historical_crisis_replay
    missing = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=3), "AAA": [0, .01, -.01]})
    with pytest.raises(ValueError, match="Missing historical returns"):
        calculate_historical_crisis_replay(holdings(), missing)
    short = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=1), "AAA": [0], "BBB": [0]})
    with pytest.raises(ValueError, match="At least two"):
        calculate_historical_crisis_replay(holdings(), short)
    invalid = pd.DataFrame({"Date": ["bad", "2025-01-02"], "AAA": [0, 0], "BBB": [0, 0]})
    with pytest.raises(ValueError, match="valid and unique"):
        calculate_historical_crisis_replay(holdings(), invalid)


def test_cross_asset_risk_reconciles_euler_contributions_and_correlation():
    from multi_asset_stress import calculate_cross_asset_risk
    rng = np.random.default_rng(123)
    common = rng.normal(0, 0.01, 80)
    returns = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=80, freq="B"),
        "AAA": common + rng.normal(0, 0.002, 80),
        "BBB": 0.7 * common + rng.normal(0, 0.003, 80),
    })
    result = calculate_cross_asset_risk(holdings(), returns)
    assert result["observations"] == 80
    assert result["portfolio_volatility_pct"] > 0
    assert result["risk_contributions"]["Risk Contribution %"].sum() == pytest.approx(100.0)
    assert result["risk_contributions"]["Component Volatility Contribution %"].sum() == pytest.approx(result["portfolio_volatility_pct"])
    assert result["correlation"].loc["AAA", "BBB"] > 0
    assert result["highest_correlation_pair"]["Ticker A"] in {"AAA", "BBB"}


def test_cross_asset_risk_rejects_short_history_missing_assets_and_invalid_returns():
    from multi_asset_stress import calculate_cross_asset_risk
    short = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=29), "AAA": np.zeros(29), "BBB": np.ones(29) * .01})
    with pytest.raises(ValueError, match="At least 30"):
        calculate_cross_asset_risk(holdings(), short)
    missing = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=40), "AAA": np.zeros(40)})
    with pytest.raises(ValueError, match="Missing cross-asset returns"):
        calculate_cross_asset_risk(holdings(), missing)
    invalid = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=40), "AAA": np.ones(40) * -1, "BBB": np.zeros(40)})
    with pytest.raises(ValueError, match="greater than -100%"):
        calculate_cross_asset_risk(holdings(), invalid)


def test_fx_translation_stress_reconciles_local_and_currency_effects():
    from multi_asset_stress import calculate_fx_translation_stress
    frame = pd.DataFrame([
        {"Ticker":"AAA","Currency":"USD","Market Value":1000.0,"Local Price Shock %":-10.0,"FX Shock %":5.0},
        {"Ticker":"BBB","Currency":"IDR","Market Value":500.0,"Local Price Shock %":-5.0,"FX Shock %":0.0},
    ])
    result = calculate_fx_translation_stress(frame)
    assert result["stressed_value"] == pytest.approx(1327.5)
    assert result["local_price_pnl"] == pytest.approx(-125.0)
    assert result["fx_translation_pnl"] == pytest.approx(45.0)
    assert result["pnl"] == pytest.approx(-172.5)


def test_fx_translation_stress_rejects_invalid_inputs():
    from multi_asset_stress import calculate_fx_translation_stress
    frame = pd.DataFrame([{"Ticker":"AAA","Currency":"USD","Market Value":100,"Local Price Shock %":-101,"FX Shock %":0}])
    with pytest.raises(ValueError, match="below -100"):
        calculate_fx_translation_stress(frame)


def test_liquidity_adjusted_stress_calculates_cost_and_liquidation_time():
    from multi_asset_stress import calculate_liquidity_adjusted_stress
    h = holdings()
    stress = calculate_portfolio_stress(h, shocks())
    liquidity = pd.DataFrame([
        {"Ticker":"AAA","ADV Market Value":100000.0,"Spread bps":20.0},
        {"Ticker":"BBB","ADV Market Value":200000.0,"Spread bps":10.0},
    ])
    result = calculate_liquidity_adjusted_stress(h, stress["positions"], liquidity, participation=0.10,
                                                  adv_haircut=0.20, spread_multiplier=2.0,
                                                  impact_coefficient_bps=25.0)
    assert result["estimated_liquidation_cost"] > 0
    assert result["liquidity_adjusted_value"] < result["gross_stressed_value"]
    assert result["max_days_to_liquidate"] > 0
    assert (result["positions"]["Liquidity-Adjusted Value"] <= result["positions"]["Stressed Value"]).all()


def test_liquidity_adjusted_stress_rejects_missing_or_invalid_adv():
    from multi_asset_stress import calculate_liquidity_adjusted_stress
    h = holdings()
    stress = calculate_portfolio_stress(h, shocks())
    missing = pd.DataFrame([{"Ticker":"AAA","ADV Market Value":1000,"Spread bps":10}])
    with pytest.raises(ValueError, match="Missing liquidity inputs"):
        calculate_liquidity_adjusted_stress(h, stress["positions"], missing)
    bad = pd.DataFrame([
        {"Ticker":"AAA","ADV Market Value":0,"Spread bps":10},
        {"Ticker":"BBB","ADV Market Value":1000,"Spread bps":10},
    ])
    with pytest.raises(ValueError, match="ADV must be positive"):
        calculate_liquidity_adjusted_stress(h, stress["positions"], bad)
