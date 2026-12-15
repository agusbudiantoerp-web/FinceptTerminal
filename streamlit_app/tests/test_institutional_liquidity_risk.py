import pandas as pd
import pytest

from institutional_liquidity_risk import analyze_institutional_liquidity_risk


def inputs():
    cf = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Cash Flow ID":"1","Due Date":"2026-12-15","Direction":"INFLOW","Amount":100},
        {"Entity":"FUND-A","Currency":"USD","Cash Flow ID":"2","Due Date":"2026-12-22","Direction":"OUTFLOW","Amount":150},
        {"Entity":"FUND-A","Currency":"IDR","Cash Flow ID":"3","Due Date":"2026-12-15","Direction":"OUTFLOW","Amount":200},
    ])
    fd = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Funding Source":"BANK-A","Funding Amount":500,"Runoff Rate (%)":10,"Available Liquidity (%)":80},
        {"Entity":"FUND-A","Currency":"IDR","Funding Source":"BANK-B","Funding Amount":1000,"Runoff Rate (%)":20,"Available Liquidity (%)":50},
    ])
    return cf, fd


def test_liquidity_ladder_preserves_currency_and_cumulative_gap():
    cf, fd = inputs()
    r = analyze_institutional_liquidity_risk(cf, fd, "2026-12-15")
    usd = r["maturity_ladder"].query("Currency == 'USD'")
    assert usd["Net Gap"].tolist() == [100.0, -150.0]
    assert usd["Cumulative Net Gap"].tolist() == [100.0, -50.0]
    assert set(r["summary"]["Currency"]) == {"USD", "IDR"}


def test_runoff_stress_and_funding_concentration():
    cf, fd = inputs()
    r = analyze_institutional_liquidity_risk(cf, fd, "2026-12-15", {"TEST": 25})
    usd = r["stress"].query("Currency == 'USD'").iloc[0]
    assert usd["Total Runoff"] == 175
    assert usd["Liquidity Surplus / (Shortfall)"] == 225
    assert r["funding_summary"].query("Currency == 'USD'")["Funding HHI"].iloc[0] == pytest.approx(10000)


def test_reject_duplicate_cashflow_id_and_invalid_rates():
    cf, fd = inputs()
    cf.loc[1, "Cash Flow ID"] = "1"
    with pytest.raises(ValueError, match="unique"):
        analyze_institutional_liquidity_risk(cf, fd, "2026-12-15")
    cf, fd = inputs()
    fd.loc[0, "Runoff Rate (%)"] = 101
    with pytest.raises(ValueError, match="percentages"):
        analyze_institutional_liquidity_risk(cf, fd, "2026-12-15")


def test_currency_buckets_never_net_against_each_other():
    cf, fd = inputs()
    r = analyze_institutional_liquidity_risk(cf, fd, "2026-12-15")
    assert len(r["summary"]) == 2
    assert r["summary"]["Currency"].nunique() == 2
