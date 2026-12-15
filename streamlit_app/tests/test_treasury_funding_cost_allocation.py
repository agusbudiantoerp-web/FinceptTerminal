import pandas as pd
import pytest

from treasury_funding_cost_allocation import calculate_funding_cost_allocation


def _inputs():
    facilities = pd.DataFrame([{
        "Facility ID": "F1", "Entity": "MiningCo", "Lender": "Bank A", "Currency": "USD",
        "Principal": 1_000_000, "Annual Rate (%)": 8, "Undrawn Commitment": 500_000,
        "Commitment Fee Rate (%)": 1, "Annual Recurring Fees": 2_000, "Upfront Fees": 12_000,
        "Amortization Months": 24, "Effective From": "2026-01-01", "Maturity Date": "2028-01-01",
        "Status": "ACTIVE",
    }])
    allocations = pd.DataFrame([
        {"Allocation ID": "A1", "Facility ID": "F1", "Cost Center": "MINE", "Allocation (%)": 60},
        {"Allocation ID": "A2", "Facility ID": "F1", "Cost Center": "PLANT", "Allocation (%)": 40},
    ])
    return facilities, allocations


def test_funding_cost_build_up_and_allocation_reconcile():
    f, a = _inputs()
    r = calculate_funding_cost_allocation(f, a, as_of="2026-06-30")
    row = r["facilities"].iloc[0]
    assert row["Interest Cost / Year"] == pytest.approx(80_000)
    assert row["Commitment Fee / Year"] == pytest.approx(5_000)
    assert row["Upfront Fee Amortization / Year"] == pytest.approx(6_000)
    assert row["Annual Funding Cost"] == pytest.approx(93_000)
    assert r["summary"]["Annual Funding Cost"].sum() == pytest.approx(93_000)


def test_allocation_percentage_must_reconcile_to_100():
    f, a = _inputs()
    a.loc[0, "Allocation (%)"] = 50
    with pytest.raises(ValueError, match="total 100"):
        calculate_funding_cost_allocation(f, a, as_of="2026-06-30")


def test_unknown_facility_reference_rejected():
    f, a = _inputs()
    a.loc[0, "Facility ID"] = "MISSING"
    with pytest.raises(ValueError, match="unknown facility"):
        calculate_funding_cost_allocation(f, a, as_of="2026-06-30")


def test_duplicate_facility_ids_rejected():
    f, a = _inputs()
    f = pd.concat([f, f], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        calculate_funding_cost_allocation(f, a, as_of="2026-06-30")


def test_non_active_facility_excluded_from_cost_totals():
    f, a = _inputs()
    f.loc[0, "Status"] = "CLOSED"
    r = calculate_funding_cost_allocation(f, a, as_of="2026-06-30")
    assert r["summary"]["Annual Funding Cost"].sum() == pytest.approx(0)
    assert len(r["exceptions"]) == 2
