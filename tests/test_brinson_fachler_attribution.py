import pandas as pd
import pytest
from brinson_fachler_attribution import brinson_fachler_attribution, validate_brinson_input

def sample():
    return pd.DataFrame([
        {"Date":"2026-01-31","Sector":"TECH","Portfolio Weight":.6,"Portfolio Return":.10,"Benchmark Weight":.5,"Benchmark Return":.08},
        {"Date":"2026-01-31","Sector":"BANK","Portfolio Weight":.4,"Portfolio Return":.02,"Benchmark Weight":.5,"Benchmark Return":.04},
    ])

def test_brinson_effects_reconcile_to_active_return():
    r=brinson_fachler_attribution(sample())
    p=r["period"].iloc[0]
    assert abs(p["Active_Return"]-p["Attributed_Active"])<1e-12
    assert abs(p["Allocation_Effect"]+p["Selection_Effect"]+p["Interaction_Effect"]-p["Active_Return"])<1e-12

def test_sector_effects_sum_to_period_effects():
    r=brinson_fachler_attribution(sample())
    assert abs(r["sector"]["Allocation_Effect"].sum()-r["period"]["Allocation_Effect"].sum())<1e-12
    assert abs(r["sector"]["Total_Active_Contribution"].sum()-r["period"]["Active_Return"].sum())<1e-12

def test_multi_period_geometric_returns_compound():
    x=pd.concat([sample(),sample().assign(Date="2026-02-28")],ignore_index=True)
    r=brinson_fachler_attribution(x)
    expected=(1+r["period"]["Portfolio_Return"]).prod()-1
    assert abs(r["summary"]["Portfolio Cumulative Return"]-expected)<1e-12

def test_weights_must_sum_to_one():
    x=sample(); x.loc[0,"Portfolio Weight"]=.4
    with pytest.raises(ValueError,match="sum to 100"):
        validate_brinson_input(x)

def test_duplicate_date_sector_rejected():
    x=pd.concat([sample(),sample().iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match="unique"):
        validate_brinson_input(x)

def test_invalid_returns_rejected():
    x=sample(); x.loc[0,"Portfolio Return"]=-1.0
    with pytest.raises(ValueError,match="greater than -100"):
        validate_brinson_input(x)

def test_missing_sector_rejected():
    x=sample(); x.loc[0,"Sector"]=""
    with pytest.raises(ValueError,match="non-empty"):
        validate_brinson_input(x)
