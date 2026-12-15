import pandas as pd
import pytest
from fx_forward_curve import analyze_fx_forwards

def sample():
    return pd.DataFrame([
        ["Q1","USD","IDR","2026-12-16","2027-03-16",16500,120,10000,4,6,"ACT/360","ACTIVE"],
        ["Q2","EUR","USD","2026-12-16","2027-06-16",1.17,-15,10000,2.5,3.5,"ACT/365","ACTIVE"],
    ],columns=["Quote ID","Base Currency","Quote Currency","Spot Date","Maturity Date","Spot Rate","Forward Points","Points Scale","Base Rate %","Quote Rate %","Day Count","Status"])

def test_outright_forward_and_cip_basis():
    r=analyze_fx_forwards(sample(),as_of="2026-12-16")
    q=r["quotes"].set_index("Quote ID")
    assert q.loc["Q1","Outright Forward"]==pytest.approx(16500.012)
    assert q.loc["Q1","CIP Implied Forward"]>0
    assert pd.notna(q.loc["Q1","CIP Basis (bps)"])
    assert q.loc["Q1","Days to Maturity"]==90

def test_currency_pairs_remain_separate():
    r=analyze_fx_forwards(sample(),as_of="2026-12-16")
    assert set(r["summary"]["Pair"])=={"USD/IDR","EUR/USD"}

def test_duplicate_quote_id_rejected():
    q=sample();q.loc[1,"Quote ID"]="Q1"
    with pytest.raises(ValueError,match="unique"): analyze_fx_forwards(q)

def test_maturity_must_follow_spot_date():
    q=sample();q.loc[0,"Maturity Date"]="2026-12-16"
    with pytest.raises(ValueError,match="after"): analyze_fx_forwards(q)

def test_invalid_pair_or_rate_rejected():
    q=sample();q.loc[0,"Quote Currency"]="USD"
    with pytest.raises(ValueError,match="differ"): analyze_fx_forwards(q)
    q=sample();q.loc[0,"Base Rate %"]=-101
    with pytest.raises(ValueError,match="below -100"): analyze_fx_forwards(q)

def test_inactive_quotes_are_not_in_curve():
    q=sample();q.loc[1,"Status"]="EXPIRED"
    r=analyze_fx_forwards(q,as_of="2026-12-16")
    assert list(r["quotes"]["Quote ID"])==["Q1"]
    assert list(r["inactive"]["Quote ID"])==["Q2"]
