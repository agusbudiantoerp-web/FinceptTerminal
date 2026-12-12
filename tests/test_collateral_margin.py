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
