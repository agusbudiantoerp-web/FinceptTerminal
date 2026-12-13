import pandas as pd
import pytest

from treasury_cash_forecast import build_cash_forecast, summarize_cash_forecast


def inputs():
    balances=pd.DataFrame([{"Currency":"IDR","Opening Balance":1000},{"Currency":"USD","Opening Balance":100}])
    events=pd.DataFrame([
        {"Date":"2026-12-13","Currency":"IDR","Event Type":"OUTFLOW","Description":"Pay","Amount":500},
        {"Date":"2026-12-14","Currency":"IDR","Event Type":"INFLOW","Description":"Collect","Amount":200},
        {"Date":"2026-12-13","Currency":"USD","Event Type":"OUTFLOW","Description":"Wire","Amount":50},
    ])
    return balances,events


def test_daily_cash_ladder_and_currency_isolation():
    b,e=inputs()
    out=build_cash_forecast(b,e,"2026-12-12",5,0,1)
    idr=out[out.Currency.eq("IDR")]
    usd=out[out.Currency.eq("USD")]
    assert idr.iloc[1]["Projected Closing Balance"]==pytest.approx(500)
    assert idr.iloc[2]["Projected Closing Balance"]==pytest.approx(700)
    assert usd.iloc[1]["Projected Closing Balance"]==pytest.approx(50)


def test_stress_increases_outflow_and_haircuts_inflow():
    b,e=inputs()
    base=build_cash_forecast(b,e,"2026-12-12",5,0,1)
    stressed=build_cash_forecast(b,e,"2026-12-12",5,.2,.5)
    assert stressed[stressed.Currency.eq("IDR")].iloc[-1]["Projected Closing Balance"] < base[base.Currency.eq("IDR")].iloc[-1]["Projected Closing Balance"]


def test_summary_flags_peak_funding():
    b,e=inputs()
    out=build_cash_forecast(b,e,"2026-12-12",5,1.5,.5)
    summary=summarize_cash_forecast(out)
    row=summary[summary.Currency.eq("IDR")].iloc[0]
    assert row["Minimum Projected Cash"] < 0
    assert row["Peak Funding Required"] > 0


def test_unknown_currency_rejected():
    b,e=inputs()
    e.loc[0,"Currency"]="EUR"
    with pytest.raises(ValueError):
        build_cash_forecast(b,e,"2026-12-12",5)


def test_consolidated_cash_ladder_translates_and_aggregates_currencies():
    from treasury_cash_forecast import build_consolidated_cash_forecast
    balances, events = inputs()
    forecast = build_cash_forecast(balances, events, "2026-12-12", 5, 0, 1)
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-12"},
    ])
    shocks = pd.DataFrame([{"Currency":"IDR","FX Shock %":0.0},{"Currency":"USD","FX Shock %":10.0}])
    result = build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", shocks)
    assert result["consolidated"].iloc[0]["Consolidated Closing Cash (Base)"] == pytest.approx(1651000.0)
    assert result["consolidated"].iloc[1]["Consolidated Closing Cash (Base)"] == pytest.approx(825500.0)
    assert result["ending_consolidated_cash"] == pytest.approx(825700.0)
    assert result["currency_summary"].set_index("Currency").loc["USD","Stressed Rate to Base"] == pytest.approx(16500.0)


def test_consolidated_cash_forecast_rejects_missing_fx_and_bad_base_shock():
    from treasury_cash_forecast import build_consolidated_cash_forecast
    balances, events = inputs()
    forecast = build_cash_forecast(balances, events, "2026-12-12", 5, 0, 1)
    rates = pd.DataFrame([{"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"}])
    shocks = pd.DataFrame([{"Currency":"IDR","FX Shock %":0.0},{"Currency":"USD","FX Shock %":0.0}])
    with pytest.raises(ValueError, match="Missing FX rates"):
        build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", shocks)
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-12"},
    ])
    bad = pd.DataFrame([{"Currency":"IDR","FX Shock %":2.0},{"Currency":"USD","FX Shock %":0.0}])
    with pytest.raises(ValueError, match="Base currency FX shock"):
        build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", bad)


def test_consolidated_cash_forecast_flags_stale_fx_and_rejects_future_rate():
    from treasury_cash_forecast import build_consolidated_cash_forecast
    balances, events = inputs()
    forecast = build_cash_forecast(balances, events, "2026-12-12", 5, 0, 1)
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-01"},
    ])
    shocks = pd.DataFrame([{"Currency":"IDR","FX Shock %":0.0},{"Currency":"USD","FX Shock %":0.0}])
    result = build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", shocks, max_fx_age_days=3)
    assert result["stale_fx_count"] == 1
    rates.loc[1,"Valuation Date"] = "2026-12-13"
    with pytest.raises(ValueError, match="not later"):
        build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", shocks)


def test_consolidated_cash_forecast_supports_base_currency_without_cash_balance():
    from treasury_cash_forecast import build_consolidated_cash_forecast
    balances = pd.DataFrame([{"Currency":"USD","Opening Balance":100.0}])
    events = pd.DataFrame(columns=["Date","Currency","Event Type","Description","Amount"])
    forecast = build_cash_forecast(balances, events, "2026-12-12", 2)
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":15000.0,"Valuation Date":"2026-12-12"},
    ])
    shocks = pd.DataFrame([{"Currency":"IDR","FX Shock %":0.0},{"Currency":"USD","FX Shock %":0.0}])
    result = build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", shocks)
    assert result["ending_consolidated_cash"] == pytest.approx(1500000.0)


def test_monte_carlo_cashflow_at_risk_is_reproducible_and_reports_funding_tail():
    from treasury_cash_forecast import simulate_cashflow_at_risk
    balances = pd.DataFrame([{"Currency":"IDR","Opening Balance":100.0}])
    events = pd.DataFrame([
        {"Date":"2026-12-13","Currency":"IDR","Event Type":"OUTFLOW","Description":"Large settlement","Amount":150.0},
        {"Date":"2026-12-14","Currency":"IDR","Event Type":"INFLOW","Description":"Collection","Amount":80.0},
    ])
    a = simulate_cashflow_at_risk(balances,events,"2026-12-12",5,1000,0.2,0.8,0.1,seed=77)
    b = simulate_cashflow_at_risk(balances,events,"2026-12-12",5,1000,0.2,0.8,0.1,seed=77)
    assert a["summary"].equals(b["summary"])
    row = a["summary"].iloc[0]
    assert 0 <= row["Probability of Any Deficit %"] <= 100
    assert row["Peak Funding Gap P95"] > 0
    assert row["Peak Funding Gap ES95"] >= row["Peak Funding Gap P95"]
    assert len(a["daily_percentiles"]) == 6


def test_monte_carlo_cashflow_at_risk_no_events_has_no_funding_gap():
    from treasury_cash_forecast import simulate_cashflow_at_risk
    balances = pd.DataFrame([{"Currency":"USD","Opening Balance":500.0}])
    events = pd.DataFrame(columns=["Date","Currency","Event Type","Description","Amount"])
    result = simulate_cashflow_at_risk(balances,events,"2026-12-12",3,100,0.2,0.8,0.1)
    assert result["summary"].iloc[0]["Probability of Any Deficit %"] == 0
    assert result["summary"].iloc[0]["Peak Funding Gap P95"] == 0
    assert (result["daily_percentiles"]["Cash P05"] == 500).all()


def test_monte_carlo_cashflow_at_risk_rejects_invalid_simulation_settings():
    from treasury_cash_forecast import simulate_cashflow_at_risk
    balances, events = inputs()
    with pytest.raises(ValueError, match="100 and 50,000"):
        simulate_cashflow_at_risk(balances,events,"2026-12-12",5,50)
    with pytest.raises(ValueError, match="assumptions"):
        simulate_cashflow_at_risk(balances,events,"2026-12-12",5,100,outflow_volatility=2.0)

def test_cash_forecast_rejects_fractional_horizon_and_boolean_assumptions():
    balances, events = inputs()
    with pytest.raises(ValueError, match="whole number"):
        build_cash_forecast(balances, events, "2026-12-12", 2.5)
    with pytest.raises(ValueError, match="not boolean"):
        build_cash_forecast(balances, events, "2026-12-12", 5, True, 1.0)


def test_cash_forecast_detects_numeric_overflow():
    balances = pd.DataFrame([{"Currency":"USD","Opening Balance":1e308}])
    events = pd.DataFrame([
        {"Date":"2026-12-13","Currency":"USD","Event Type":"OUTFLOW","Description":"Stress","Amount":1e308}
    ])
    with pytest.raises(ValueError, match="overflowed"):
        build_cash_forecast(balances, events, "2026-12-12", 2, 2.0, 1.0)


def test_consolidated_cash_rejects_boolean_fx_age_and_overflowed_stress_rate():
    from treasury_cash_forecast import build_consolidated_cash_forecast
    balances, events = inputs()
    forecast = build_cash_forecast(balances, events, "2026-12-12", 5, 0, 1)
    rates = pd.DataFrame([
        {"Currency":"IDR","Rate to Base":1.0,"Valuation Date":"2026-12-12"},
        {"Currency":"USD","Rate to Base":1e308,"Valuation Date":"2026-12-12"},
    ])
    shocks = pd.DataFrame([{"Currency":"IDR","FX Shock %":0.0},{"Currency":"USD","FX Shock %":500.0}])
    with pytest.raises(ValueError, match="non-negative integer"):
        build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", max_fx_age_days=True)
    with pytest.raises(ValueError, match="finite and positive"):
        build_consolidated_cash_forecast(forecast, rates, "IDR", "2026-12-12", shocks)


def test_monte_carlo_rejects_boolean_simulation_count_and_seed():
    from treasury_cash_forecast import simulate_cashflow_at_risk
    balances, events = inputs()
    with pytest.raises(ValueError, match="integer between"):
        simulate_cashflow_at_risk(balances, events, "2026-12-12", 5, True)
    with pytest.raises(ValueError, match="Random seed"):
        simulate_cashflow_at_risk(balances, events, "2026-12-12", 5, 100, seed=True)
