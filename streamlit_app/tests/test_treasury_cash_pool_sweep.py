import pandas as pd
import pytest

from streamlit_app.treasury_cash_pool_sweep import simulate_cash_pool_sweeps


def pool(**overrides):
    row = {"Pool ID":"P1","Currency":"IDR","Pool Type":"SINGLE_ENTITY",
           "Effective From":"2026-01-01","Effective To":"","Legally Authorized":"YES",
           "Agreement Reference":"AGR-1","Tax Approval":"YES","Regulatory Approval":"YES",
           "Bank Setup Confirmed":"YES","Status":"ACTIVE"}
    row.update(overrides)
    return row


def members():
    return pd.DataFrame([
        {"Account ID":"H1","Pool ID":"P1","Entity":"E1","Currency":"IDR","Role":"HEADER",
         "Available Balance":1000,"Minimum Reserve":800,"Maximum Sweep":0,"Priority":0,"Account Status":"ACTIVE"},
        {"Account ID":"A1","Pool ID":"P1","Entity":"E1","Currency":"IDR","Role":"PARTICIPANT",
         "Available Balance":1500,"Minimum Reserve":500,"Maximum Sweep":600,"Priority":1,"Account Status":"ACTIVE"},
        {"Account ID":"A2","Pool ID":"P1","Entity":"E1","Currency":"IDR","Role":"PARTICIPANT",
         "Available Balance":200,"Minimum Reserve":400,"Maximum Sweep":500,"Priority":2,"Account Status":"ACTIVE"},
    ])


def test_sweep_respects_participant_caps_and_reserves_and_funds_deficit():
    result = simulate_cash_pool_sweeps(pd.DataFrame([pool()]), members(), as_of="2026-06-30")
    moves = result["movements"]
    assert moves["Amount"].sum() == pytest.approx(600)
    assert set(moves["Execution Status"]) == {"PROPOSAL_ONLY"}
    accounts = result["accounts"].set_index("Account ID")
    assert accounts.loc["A1","Closing Available (Pro Forma)"] == pytest.approx(900)
    assert accounts.loc["A2","Closing Available (Pro Forma)"] == pytest.approx(400)
    assert accounts.loc["H1","Closing Available (Pro Forma)"] == pytest.approx(1400)


def test_multi_entity_pool_requires_all_explicit_approvals():
    rows = members()
    rows.loc[2,"Entity"] = "E2"
    p = pd.DataFrame([pool(**{"Pool Type":"MULTI_ENTITY","Tax Approval":"NO"})])
    with pytest.raises(ValueError, match="legal, tax, regulatory and bank approvals"):
        simulate_cash_pool_sweeps(p, rows, as_of="2026-06-30")


def test_single_entity_pool_rejects_cross_entity_member():
    rows = members()
    rows.loc[2,"Entity"] = "E2"
    with pytest.raises(ValueError, match="cannot span legal entities"):
        simulate_cash_pool_sweeps(pd.DataFrame([pool()]), rows, as_of="2026-06-30")


def test_rejects_currency_mismatch_duplicate_accounts_and_missing_header():
    rows = members()
    rows.loc[2,"Currency"] = "USD"
    with pytest.raises(ValueError, match="currency"):
        simulate_cash_pool_sweeps(pd.DataFrame([pool()]), rows, as_of="2026-06-30")
    rows = members()
    rows.loc[2,"Account ID"] = "A1"
    with pytest.raises(ValueError, match="unique"):
        simulate_cash_pool_sweeps(pd.DataFrame([pool()]), rows, as_of="2026-06-30")
    rows = members().iloc[1:].copy()
    with pytest.raises(ValueError, match="exactly one HEADER"):
        simulate_cash_pool_sweeps(pd.DataFrame([pool()]), rows, as_of="2026-06-30")


def test_inactive_pool_and_expired_agreement_are_blocked():
    with pytest.raises(ValueError, match="not active"):
        simulate_cash_pool_sweeps(pd.DataFrame([pool(Status="SUSPENDED")]), members(), as_of="2026-06-30")
    with pytest.raises(ValueError, match="not active"):
        simulate_cash_pool_sweeps(pd.DataFrame([pool(**{"Effective To":"2026-01-31"})]), members(), as_of="2026-06-30")
