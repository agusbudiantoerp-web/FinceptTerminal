import pandas as pd
import pytest

from contingency_funding import build_contingency_funding_plan


def sample():
    needs = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Scenario":"BASE","Funding Need":1000,"Available Cash":100,"Collateral Credit":200,"Undrawn Facility":300},
        {"Entity":"FUND-A","Currency":"IDR","Scenario":"BASE","Funding Need":1000,"Available Cash":100,"Collateral Credit":100,"Undrawn Facility":100},
    ])
    actions = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Action":"Repo","Priority":1,"Capacity":500,"Activation Days":1,"Cost (bps)":100,"Available":"YES"},
        {"Entity":"FUND-A","Currency":"USD","Action":"Sale","Priority":2,"Capacity":500,"Activation Days":3,"Cost (bps)":200,"Available":"YES"},
        {"Entity":"FUND-A","Currency":"USD","Action":"Facility","Priority":3,"Capacity":500,"Activation Days":1,"Cost (bps)":50,"Available":"NO"},
    ])
    return needs, actions


def test_funding_waterfall_allocates_cash_collateral_facility_then_actions():
    n, a = sample()
    r = build_contingency_funding_plan(n, a)
    usd = r["plan"].query("Currency == 'USD'").iloc[0]
    assert usd["Total Funding Allocated"] == 1000
    assert usd["Residual Funding Gap"] == 0
    alloc = r["allocation"].query("Currency == 'USD'")
    assert alloc["Allocated"].tolist() == [100, 200, 300, 400, 0]


def test_unavailable_action_is_not_used_and_currency_silos_preserved():
    n, a = sample()
    r = build_contingency_funding_plan(n, a)
    idr = r["plan"].query("Currency == 'IDR'").iloc[0]
    assert idr["Residual Funding Gap"] == 700
    assert set(r["plan"]["Currency"]) == {"USD", "IDR"}


def test_duplicate_scenarios_and_negative_resources_rejected():
    n, a = sample()
    n.loc[1, "Currency"] = "USD"
    n.loc[1, "Scenario"] = "BASE"
    with pytest.raises(ValueError, match="unique"):
        build_contingency_funding_plan(n, a)
    n, a = sample()
    n.loc[0, "Available Cash"] = -1
    with pytest.raises(ValueError, match="negative"):
        build_contingency_funding_plan(n, a)


def test_action_cost_and_activation_reported():
    n, a = sample()
    r = build_contingency_funding_plan(n, a)
    usd = r["plan"].query("Currency == 'USD'").iloc[0]
    assert usd["Estimated Action Cost"] == pytest.approx(4.0)
    assert usd["Latest Action Activation Days"] == 1
