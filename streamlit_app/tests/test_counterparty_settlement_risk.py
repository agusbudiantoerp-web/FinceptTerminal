import pandas as pd
import pytest
from streamlit_app.counterparty_settlement_risk import analyze_counterparty_settlement_risk

def fixtures():
    cp = pd.DataFrame([["CP-01","Bank Alpha","ID","A","ACTIVE"],["CP-02","Broker Beta","SG","BBB","ACTIVE"]],
        columns=["Counterparty ID","Counterparty Name","Country","Risk Rating","Status"])
    ex = pd.DataFrame([
        ["EX-01","CP-01","ENTITY-A","USD","OTC",120,20,100,"2026-12-15","TRADE-01"],
        ["EX-02","CP-02","ENTITY-A","USD","CASH",40,0,100,"2026-12-15","CASH-01"],
        ["EX-03","CP-01","ENTITY-B","IDR","OTC",200,50,300,"2026-12-15","TRADE-02"]],
        columns=["Exposure ID","Counterparty ID","Entity","Currency","Exposure Type","Gross Exposure","Eligible Collateral","Exposure Limit","As Of Date","Reference"])
    stl = pd.DataFrame([
        ["ST-01","EX-01","CP-01","ENTITY-A","USD","2026-12-10",30,"PAY","PENDING","BANK-01"],
        ["ST-02","EX-02","CP-02","ENTITY-A","USD","2026-12-20",15,"RECEIVE","IN_TRANSIT","BANK-02"],
        ["ST-03","EX-03","CP-01","ENTITY-B","IDR","2026-12-15",50,"PAY","SETTLED","BANK-03"]],
        columns=["Settlement ID","Exposure ID","Counterparty ID","Entity","Currency","Due Date","Amount","Direction","Status","Bank Reference"])
    return cp,ex,stl

def test_explicit_counterparty_join_limit_and_aging():
    cp,ex,stl=fixtures()
    r=analyze_counterparty_settlement_risk(cp,ex,stl,as_of="2026-12-16")
    a=r["summary"][(r["summary"]["Counterparty ID"]=="CP-01")&(r["summary"]["Entity"]=="ENTITY-A")].iloc[0]
    assert a["Net Exposure"]==100 and a["Utilization %"]==100
    assert a["Overdue Amount"]==30 and a["Risk Status"]=="SETTLEMENT ATTENTION"

def test_settlement_identity_must_match_exposure():
    cp,ex,stl=fixtures()
    stl.loc[0,"Counterparty ID"]="CP-02"
    with pytest.raises(ValueError,match="Counterparty ID"): analyze_counterparty_settlement_risk(cp,ex,stl)

def test_entity_currency_silos_are_preserved():
    cp,ex,stl=fixtures()
    r=analyze_counterparty_settlement_risk(cp,ex,stl,as_of="2026-12-16")
    assert set(zip(r["summary"]["Entity"],r["summary"]["Currency"]))=={("ENTITY-A","USD"),("ENTITY-B","IDR")}
    assert len(r["summary"])==3

def test_duplicate_exposure_and_excess_collateral_rejected():
    cp,ex,stl=fixtures(); ex.loc[1,"Exposure ID"]="EX-01"
    with pytest.raises(ValueError,match="Exposure ID"): analyze_counterparty_settlement_risk(cp,ex,stl)
    cp,ex,stl=fixtures(); ex.loc[0,"Eligible Collateral"]=121
    with pytest.raises(ValueError,match="Eligible Collateral"): analyze_counterparty_settlement_risk(cp,ex,stl)

def test_unknown_settlement_reference_and_negative_amount_rejected():
    cp,ex,stl=fixtures(); stl.loc[0,"Exposure ID"]="UNKNOWN"
    with pytest.raises(ValueError,match="Exposure ID"): analyze_counterparty_settlement_risk(cp,ex,stl)
    cp,ex,stl=fixtures(); stl.loc[0,"Amount"]=-1
    with pytest.raises(ValueError,match="positive"): analyze_counterparty_settlement_risk(cp,ex,stl)
