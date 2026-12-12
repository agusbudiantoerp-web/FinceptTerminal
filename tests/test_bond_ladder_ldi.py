import pandas as pd
import pytest

from bond_ladder_ldi import analyze_bond_ladder, build_bond_cashflows, validate_liabilities


ASSETS = pd.DataFrame([
    {"bond_id":"BOND-A", "coupon_rate":0.06, "maturity_date":"2028-12-31", "face_value":1000, "quantity":10, "frequency":2},
    {"bond_id":"BOND-B", "coupon_rate":0.04, "maturity_date":"2030-06-30", "face_value":1000, "quantity":5, "frequency":1},
])
LIABS = pd.DataFrame([
    {"liability_id":"L-2027", "due_date":"2027-12-31", "amount":2000},
    {"liability_id":"L-2029", "due_date":"2029-12-31", "amount":3000},
])


def test_bond_cashflows_include_coupon_and_principal():
    flows = build_bond_cashflows(ASSETS.iloc[:1], "2026-12-31")
    assert (flows.event_type == "Coupon").sum() == 4
    assert flows.loc[flows.event_type == "Principal", "cashflow"].sum() == 10000


def test_liability_validation_rejects_past_due():
    bad = pd.DataFrame([{"liability_id":"OLD", "due_date":"2026-01-01", "amount":100}])
    with pytest.raises(ValueError):
        validate_liabilities(bad, "2026-12-31")


def test_ladder_reconciles_asset_and_liability_cashflows():
    assets, liabilities, ladder, summary = analyze_bond_ladder(ASSETS, LIABS, "2026-12-31", 0.05)
    assert summary["total_asset_cashflow"] == pytest.approx(ASSETS.iloc[0].face_value*ASSETS.iloc[0].quantity*0.06*2 + 10000 + ASSETS.iloc[1].face_value*ASSETS.iloc[1].quantity*0.04*3 + 5000)
    assert summary["total_liability_cashflow"] == 5000
    assert ladder.net_cashflow.sum() == pytest.approx(assets.cashflow.sum()-liabilities.cashflow.sum())


def test_pv_and_duration_are_positive():
    _, _, _, summary = analyze_bond_ladder(ASSETS, LIABS, "2026-12-31", 0.05)
    assert summary["asset_pv"] > 0
    assert summary["liability_pv"] > 0
    assert summary["asset_macaulay_duration"] > 0
    assert summary["liability_macaulay_duration"] > 0


def test_stress_dv01_is_finite():
    _, _, _, summary = analyze_bond_ladder(ASSETS, LIABS, "2026-12-31", 0.05, 100)
    assert pd.notna(summary["surplus_dv01"])


def test_invalid_holding_frequency_rejected():
    bad = ASSETS.iloc[:1].copy()
    bad.loc[:, "frequency"] = 3
    with pytest.raises(ValueError):
        build_bond_cashflows(bad, "2026-12-31")
