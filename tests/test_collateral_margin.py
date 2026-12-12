import pandas as pd
import pytest

from collateral_margin import calculate_margin, margin_summary


def positions():
    return pd.DataFrame([
        {"Symbol":"AAA","Position Market Value":1_000_000,"Asset Class":"Equity","Collateral Eligible":"yes","Haircut %":20,"Initial Margin %":40,"Maintenance Margin %":30,"Concentration Group":"Equity"},
        {"Symbol":"BBB","Position Market Value":500_000,"Asset Class":"Bond","Collateral Eligible":"no","Haircut %":100,"Initial Margin %":10,"Maintenance Margin %":8,"Concentration Group":"Bond"},
    ])


def test_collateral_haircut_and_margin():
    out = calculate_margin(positions(), .8, .05, .1)
    assert out["Eligible Collateral Value"].sum() == pytest.approx(800_000)
    assert out["Initial Margin Requirement"].sum() == pytest.approx(450_000)


def test_stress_and_margin_call():
    out = calculate_margin(positions(), .8, .05, .1)
    summary = margin_summary(out, 100_000)
    assert summary["resources"] == pytest.approx(900_000)
    assert summary["margin_call"] >= 0
    assert summary["stressed_requirement"] > summary["maintenance_requirement"]


def test_reject_maintenance_above_initial():
    bad = positions()
    bad.loc[0, "Maintenance Margin %"] = 50
    with pytest.raises(ValueError):
        calculate_margin(bad)


def test_reject_invalid_haircut():
    bad = positions()
    bad.loc[0, "Haircut %"] = 101
    with pytest.raises(ValueError):
        calculate_margin(bad)


from collateral_margin import analyze_funding_facilities


def facility_inputs():
    facilities = pd.DataFrame([
        {"Facility":"RCF-A","Currency":"USD","Collateral Pool":"POOL-A","Commitment":1_000_000,"Drawn":400_000,"Rate %":8,"Unused Fee %":0.5,"Maturity Date":"2027-06-30","Covenant Metric":2.0,"Covenant Limit":3.0},
        {"Facility":"RCF-B","Currency":"USD","Collateral Pool":"POOL-A","Commitment":500_000,"Drawn":200_000,"Rate %":7,"Unused Fee %":0.25,"Maturity Date":"2027-02-01","Covenant Metric":3.5,"Covenant Limit":3.0},
    ])
    collateral = pd.DataFrame([
        {"Collateral Pool":"POOL-A","Asset":"BOND-A","Market Value":1_000_000,"Eligible":"yes","Haircut %":10,"Advance Rate %":80},
        {"Collateral Pool":"POOL-A","Asset":"EQUITY-A","Market Value":500_000,"Eligible":"no","Haircut %":50,"Advance Rate %":50},
    ])
    return facilities, collateral


def test_facility_cost_maturity_and_covenant():
    f, c = facility_inputs()
    out = analyze_funding_facilities(f, c, "2026-12-12")
    assert out["total_commitment"] == pytest.approx(1_500_000)
    assert out["total_drawn"] == pytest.approx(600_000)
    assert out["annual_funding_cost"] == pytest.approx(32_000 + 3_000 + 14_000 + 750)
    assert out["covenant_breaches"] == 1
    assert out["borrowing_base"].iloc[0]["Borrowing Base"] == pytest.approx(720_000)
    assert out["borrowing_base"].iloc[0]["Borrowing Base Headroom"] == pytest.approx(120_000)


def test_reject_facility_overdrawn_and_invalid_collateral():
    f, c = facility_inputs()
    f.loc[0, "Drawn"] = 1_100_000
    with pytest.raises(ValueError):
        analyze_funding_facilities(f, c, "2026-12-12")
    f, c = facility_inputs()
    c.loc[0, "Haircut %"] = 101
    with pytest.raises(ValueError):
        analyze_funding_facilities(f, c, "2026-12-12")


def test_reject_duplicate_facility_and_missing_maturity():
    f, c = facility_inputs()
    f.loc[1, "Facility"] = "RCF-A"
    with pytest.raises(ValueError):
        analyze_funding_facilities(f, c, "2026-12-12")
    f, c = facility_inputs()
    f.loc[0, "Maturity Date"] = "invalid"
    with pytest.raises(ValueError):
        analyze_funding_facilities(f, c, "2026-12-12")
