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
