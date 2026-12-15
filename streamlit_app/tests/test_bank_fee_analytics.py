import pandas as pd
import pytest

from streamlit_app.bank_fee_analytics import analyze_bank_fees


def fixtures():
    accounts = pd.DataFrame([["A1", "ENTITY1", "BANK1", "USD"]], columns=["Account ID", "Entity", "Bank", "Currency"])
    schedules = pd.DataFrame([
        ["S1", "A1", "WIRE", "USD", "2026-12", 10, 2],
        ["S2", "A1", "MONTHLY", "USD", "2026-12", 5, 1],
    ], columns=["Fee Schedule ID", "Account ID", "Service", "Currency", "Billing Period", "Unit Rate", "Expected Units"])
    charges = pd.DataFrame([
        ["C1", "A1", "WIRE", "USD", "2026-12", 2, 22, "REF1"],
        ["C2", "A1", "ATM", "USD", "2026-12", 1, 4, "REF2"],
    ], columns=["Charge ID", "Account ID", "Service", "Currency", "Billing Period", "Units", "Amount", "Bank Reference"])
    return accounts, schedules, charges


def test_bank_fee_reconciliation_flags_variance_missing_and_unscheduled():
    r = analyze_bank_fees(*fixtures())
    status = dict(zip(r["reconciliation"]["Service"], r["reconciliation"]["Control Status"]))
    assert status == {"ATM": "UNSCHEDULED BANK CHARGE", "MONTHLY": "MISSING BANK CHARGE", "WIRE": "FEE VARIANCE"}
    assert r["reconciliation"].set_index("Service").loc["WIRE", "Variance"] == 2


def test_fee_currency_and_unknown_account_are_rejected():
    a, s, c = fixtures()
    s.loc[0, "Currency"] = "EUR"
    with pytest.raises(ValueError, match="currency"):
        analyze_bank_fees(a, s, c)
    a, s, c = fixtures()
    c.loc[0, "Account ID"] = "UNKNOWN"
    with pytest.raises(ValueError, match="unknown account"):
        analyze_bank_fees(a, s, c)


def test_duplicate_fee_period_and_negative_charge_rejected():
    a, s, c = fixtures()
    s.loc[1, ["Service", "Fee Schedule ID"]] = ["WIRE", "S3"]
    with pytest.raises(ValueError, match="Only one fee schedule"):
        analyze_bank_fees(a, s, c)
    a, s, c = fixtures()
    c.loc[0, "Amount"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        analyze_bank_fees(a, s, c)
