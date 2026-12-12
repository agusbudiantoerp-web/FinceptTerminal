import pandas as pd
import pytest
from corporate_action_accounting import process_corporate_actions

def holdings(qty=100,cost=1000,symbol="AAA",currency="IDR"):
    return pd.DataFrame([{"Symbol":symbol,"Quantity":qty,"Total Cost Base":cost,"Currency":currency}])

def event(event_id,typ,old="AAA",new="",ratio=2,sub_qty=0,sub_price=0,basis=0,cil=0,fx=1):
    return {"Event ID":event_id,"Effective Date":"2026-01-02","Action Type":typ,"Old Symbol":old,"New Symbol":new,"Ratio":ratio,"Subscription Quantity":sub_qty,"Subscription Price":sub_price,"Basis Allocation %":basis,"Cash-in-Lieu Price":cil,"FX to Base":fx}

def test_split_preserves_cost_basis():
    r=process_corporate_actions(holdings(),pd.DataFrame([event("S1","STOCK_SPLIT",ratio=2)]),"2026-01-03")
    assert r["positions"].iloc[0]["Quantity"]==200
    assert r["total_cost_base"]==1000

def test_fractional_split_generates_cash_and_realized_pnl():
    r=process_corporate_actions(holdings(qty=3,cost=30),pd.DataFrame([event("S2","STOCK_SPLIT",ratio=1.5,cil=12)]),"2026-01-03")
    assert r["positions"].iloc[0]["Quantity"]==4
    assert r["cash_flow_base"]==6
    assert abs(r["realized_pnl_base"]-2.6666666667)<1e-8
    assert r["journals"]["Debit Base"].sum()==r["journals"]["Credit Base"].sum()

def test_rights_issue_caps_subscription_and_adds_cost():
    r=process_corporate_actions(holdings(),pd.DataFrame([event("R1","RIGHTS_ISSUE",ratio=.2,sub_qty=15,sub_price=50,fx=1.1)]),"2026-01-03")
    assert r["positions"].iloc[0]["Quantity"]==115
    assert r["total_cost_base"]==1825
    assert r["cash_flow_base"]==-825

def test_rights_cannot_exceed_entitlement():
    with pytest.raises(ValueError,match="exceeds rights entitlement"):
        process_corporate_actions(holdings(),pd.DataFrame([event("R2","RIGHTS_ISSUE",ratio=.1,sub_qty=11,sub_price=10)]),"2026-01-03")

def test_merger_transfers_cost_basis():
    r=process_corporate_actions(holdings(),pd.DataFrame([event("M1","MERGER",new="BBB",ratio=.5)]),"2026-01-03")
    assert "AAA" not in set(r["positions"]["Symbol"])
    assert r["positions"].iloc[0]["Symbol"]=="BBB"
    assert r["positions"].iloc[0]["Quantity"]==50
    assert r["total_cost_base"]==1000

def test_spin_off_allocates_basis_without_changing_total():
    r=process_corporate_actions(holdings(),pd.DataFrame([event("D1","SPIN_OFF",new="CHILD",ratio=.25,basis=20)]),"2026-01-03")
    assert r["total_cost_base"]==1000
    child=r["positions"].set_index("Symbol").loc["CHILD"]
    assert child["Quantity"]==25
    assert child["Total Cost Base"]==200

def test_future_events_are_not_applied():
    r=process_corporate_actions(holdings(),pd.DataFrame([event("F1","STOCK_SPLIT",ratio=2)]),"2026-01-01")
    assert r["positions"].iloc[0]["Quantity"]==100
    assert r["audit"].empty
