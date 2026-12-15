import pandas as pd
import pytest

from streamlit_app.treasury_forecast_scenarios import build_treasury_scenarios


def fixtures():
    flows = pd.DataFrame([
        ["F1", "A", "USD", "2026-12-16", "INFLOW", 100, 80, "CUSTOMER", "C1"],
        ["F2", "A", "USD", "2026-12-16", "OUTFLOW", 60, 100, "PAYROLL", "P1"],
    ], columns=["Flow ID", "Entity", "Currency", "Value Date", "Direction", "Amount", "Confidence %", "Scenario Group", "Counterparty"])
    opening = pd.DataFrame([["AC1", "A", "USD", 50]], columns=["Account ID", "Entity", "Currency", "Available Balance"])
    return flows, opening


def test_scenarios_apply_confidence_haircut_delay_and_outflow_shock():
    flows, opening = fixtures()
    r = build_treasury_scenarios(flows, opening, as_of="2026-12-15")
    base = r["detail"].query("Scenario == 'BASE'")
    severe = r["detail"].query("Scenario == 'SEVERE'")
    assert base["Scenario Amount"].tolist() == [80, 60]
    assert severe["Scenario Amount"].tolist() == [40, 75]
    assert set(severe["Forecast Bucket"].astype(str)) == {"8-30D"}


def test_pool_visibility_requires_explicit_legal_authority_and_same_entity_currency():
    flows, opening = fixtures()
    pools = pd.DataFrame([
        ["P1", "A", "USD", "AC1", "YES", "2026-01-01", ""],
    ], columns=["Pool ID", "Entity", "Currency", "Member Account ID", "Legally Authorized", "Effective From", "Effective To"])
    r = build_treasury_scenarios(flows, opening, pools, as_of="2026-12-15")
    assert r["pools"].iloc[0]["Eligible Cash Visibility"] == 50
    pools.loc[0, "Legally Authorized"] = "NO"
    r = build_treasury_scenarios(flows, opening, pools, as_of="2026-12-15")
    assert r["pools"].iloc[0]["Eligible Cash Visibility"] == 0


def test_rejects_pool_cross_entity_currency_and_invalid_confidence():
    flows, opening = fixtures()
    pools = pd.DataFrame([
        ["P1", "B", "USD", "AC1", "YES", "2026-01-01", ""],
    ], columns=["Pool ID", "Entity", "Currency", "Member Account ID", "Legally Authorized", "Effective From", "Effective To"])
    with pytest.raises(ValueError, match="entity/currency"):
        build_treasury_scenarios(flows, opening, pools, as_of="2026-12-15")
    flows.loc[0, "Confidence %"] = 101
    with pytest.raises(ValueError, match="confidence"):
        build_treasury_scenarios(flows, opening, as_of="2026-12-15")
