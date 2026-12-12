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


from collateral_margin import (build_intraday_liquidity_ladder, select_collateral_substitution,
                                run_margin_call_waterfall, optimize_liquidity_buffer)


def test_intraday_ladder_detects_peak_funding_gap():
    events = pd.DataFrame([
        {"Timestamp":"2026-12-12 09:00","Direction":"OUTFLOW","Amount":250,"Reference":"A"},
        {"Timestamp":"2026-12-12 10:00","Direction":"INFLOW","Amount":100,"Reference":"B"},
        {"Timestamp":"2026-12-12 11:00","Direction":"OUTFLOW","Amount":300,"Reference":"C"},
    ])
    out = build_intraday_liquidity_ladder(events, 200)
    assert out["intraday_minimum"] == pytest.approx(-250)
    assert out["peak_intraday_funding_gap"] == pytest.approx(250)
    assert out["ending_cash"] == pytest.approx(-250)


def test_collateral_substitution_uses_low_cost_eligible_assets():
    assets = pd.DataFrame([
        {"Asset":"A","Market Value":500,"Eligible":"yes","Haircut %":0,"Transfer Cost bps":2},
        {"Asset":"B","Market Value":500,"Eligible":"yes","Haircut %":20,"Transfer Cost bps":10},
        {"Asset":"C","Market Value":1000,"Eligible":"no","Haircut %":0,"Transfer Cost bps":0},
    ])
    out = select_collateral_substitution(assets, 600)
    assert out["allocated_credit"] == pytest.approx(600)
    assert out["remaining_gap"] == pytest.approx(0)
    selected = out["selected"].set_index("Asset")
    assert selected.loc["A","Selected Credit"] == pytest.approx(500)
    assert selected.loc["B","Selected Credit"] == pytest.approx(100)


def test_margin_call_waterfall_funds_in_priority_order():
    out = run_margin_call_waterfall(500, 100, 250, 75)
    assert out["cash_used"] == pytest.approx(100)
    assert out["collateral_credit_used"] == pytest.approx(250)
    assert out["facility_draw_used"] == pytest.approx(75)
    assert out["unfunded_gap"] == pytest.approx(75)


def test_liquidity_buffer_quantile_and_validation():
    scenarios = pd.DataFrame({"Scenario":["A","B","C","D"],"Net Outflow":[100,200,300,1000]})
    out = optimize_liquidity_buffer(scenarios, .75)
    assert out["recommended_buffer"] == pytest.approx(1000)
    assert out["max_buffer"] == pytest.approx(1000)
    with pytest.raises(ValueError):
        optimize_liquidity_buffer(scenarios, 1.0)
