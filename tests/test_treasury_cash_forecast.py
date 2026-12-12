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
