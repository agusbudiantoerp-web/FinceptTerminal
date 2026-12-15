import pandas as pd
import pytest
from treasury_funds_transfer_pricing import calculate_funds_transfer_pricing

def inputs():
    curves=pd.DataFrame([
    {"Curve ID":"USD-SHORT","Currency":"USD","Min Tenor Days":0,"Max Tenor Days":365,"Base Rate (%)":4,"Liquidity Premium (%)":.5,"Credit Spread (%)":.2,"Capital Charge (%)":.1,"Reserve Cost (%)":.2},
    {"Curve ID":"USD-LONG","Currency":"USD","Min Tenor Days":365,"Max Tenor Days":5000,"Base Rate (%)":4.5,"Liquidity Premium (%)":.7,"Credit Spread (%)":.2,"Capital Charge (%)":.1,"Reserve Cost (%)":.2}])
    positions=pd.DataFrame([
    {"Position ID":"A1","Entity":"BankCo","Business Unit":"Lending","Cost Center":"CORP","Currency":"USD","Side":"ASSET","Balance":1000000,"Customer Rate (%)":7,"Tenor Days":180,"Effective Date":"2026-01-01","Maturity Date":"2027-01-01","Status":"ACTIVE"},
    {"Position ID":"L1","Entity":"BankCo","Business Unit":"Deposits","Cost Center":"RETAIL","Currency":"USD","Side":"LIABILITY","Balance":500000,"Customer Rate (%)":3,"Tenor Days":90,"Effective Date":"2026-01-01","Maturity Date":"2027-01-01","Status":"ACTIVE"}])
    return curves,positions

def test_asset_liability_ftp_and_margin():
    c,p=inputs(); r=calculate_funds_transfer_pricing(c,p,as_of="2026-06-30"); d=r["positions"].set_index("Position ID")
    assert d.loc["A1","FTP Rate (%)"]==pytest.approx(5)
    assert d.loc["A1","FTP Annual Amount"]==pytest.approx(50000)
    assert d.loc["A1","Business Contribution"]==pytest.approx(20000)
    assert d.loc["L1","FTP Credit / (Charge)"]==pytest.approx(-25000)
    assert d.loc["L1","Business Contribution"]==pytest.approx(10000)

def test_overlapping_curve_tenors_rejected():
    c,p=inputs(); c.loc[1,"Min Tenor Days"]=300
    with pytest.raises(ValueError,match="Overlapping"): calculate_funds_transfer_pricing(c,p,as_of="2026-06-30")

def test_missing_currency_tenor_match_rejected():
    c,p=inputs(); p.loc[0,"Tenor Days"]=9000
    with pytest.raises(ValueError,match="No unique FTP curve tenor match"): calculate_funds_transfer_pricing(c,p,as_of="2026-06-30")

def test_duplicate_position_id_rejected():
    c,p=inputs(); p=pd.concat([p,p.iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match="unique"): calculate_funds_transfer_pricing(c,p,as_of="2026-06-30")

def test_matured_positions_excluded():
    c,p=inputs(); p.loc[0,"Maturity Date"]="2026-01-01"
    r=calculate_funds_transfer_pricing(c,p,as_of="2026-06-30")
    assert "A1" not in r["positions"]["Position ID"].tolist()
    assert "A1" in r["exceptions"]["Position ID"].tolist()
