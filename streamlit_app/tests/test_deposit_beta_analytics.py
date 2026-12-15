import pandas as pd
import pytest
from deposit_beta_analytics import analyze_deposit_beta

def products():
    return pd.DataFrame([
        ["D1","Entity A","Retail","IDR",1000000,3.0,2.0,6.0,5.0,9.0,20,10,5,"2027-01-10","ACTIVE"],
        ["D2","Entity A","SME","IDR",2000000,4.0,3.0,6.0,5.0,10.0,30,15,10,"2027-02-10","ACTIVE"],
    ], columns=["Product ID","Entity","Customer Segment","Currency","Balance","Current Deposit Rate %","Previous Deposit Rate %","Current Benchmark %","Previous Benchmark %","Asset Yield %","Liquidity Premium Bps","Reserve Cost Bps","Servicing Cost Bps","Next Reset Date","Status"])

def shocks():
    return pd.DataFrame([["IDR","UP100",100],["IDR","DOWN100",-100]],columns=["Currency","Scenario","Shock Bps"])

def test_beta_cost_margin_and_scenarios():
    r=analyze_deposit_beta(products(),shocks(),as_of="2026-12-16")
    assert r["products"].loc[0,"Observed Deposit Beta"] == pytest.approx(1.0)
    assert r["products"].loc[0,"All-in Deposit Cost %"] == pytest.approx(3.35)
    assert r["products"].loc[0,"Net Interest Margin Bps"] == pytest.approx(565)
    assert len(r["scenarios"]) == 2

def test_zero_benchmark_change_uses_floor():
    p=products()
    p.loc[0,"Previous Benchmark %"]=6.0
    r=analyze_deposit_beta(p,shocks(),as_of="2026-12-16")
    assert pd.isna(r["products"].loc[0,"Observed Deposit Beta"])
    assert r["products"].loc[0,"Applied Beta"] == 0

def test_currency_silos_and_missing_shock_exception():
    p=products()
    p.loc[1,"Currency"]="USD"
    r=analyze_deposit_beta(p,shocks(),as_of="2026-12-16")
    assert set(r["summary"]["Currency"]) == {"IDR","USD"}
    assert "USD" in set(r["exceptions"]["Currency"])

def test_duplicate_product_id_rejected():
    p=products()
    p.loc[1,"Product ID"]="D1"
    with pytest.raises(ValueError,match="unique"):
        analyze_deposit_beta(p,shocks())

def test_invalid_cost_or_beta_bounds_rejected():
    p=products()
    p.loc[0,"Servicing Cost Bps"]=-1
    with pytest.raises(ValueError,match="cannot be negative"):
        analyze_deposit_beta(p,shocks())
    with pytest.raises(ValueError,match="Beta bounds"):
        analyze_deposit_beta(products(),shocks(),beta_floor=2,beta_cap=1)
