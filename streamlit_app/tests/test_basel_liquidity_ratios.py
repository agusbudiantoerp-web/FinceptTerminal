import pandas as pd
import pytest
from basel_liquidity_ratios import calculate_liquidity_ratios

def register():
    return pd.DataFrame([
        ["CASH","Bank","IDR","ASSET",1000,"LEVEL 1",0,0,0,0,0],
        ["BOND","Bank","IDR","ASSET",500,"LEVEL 2A",10,0,0,0,15],
        ["LOAN","Bank","IDR","ASSET",2000,"NON-HQLA",0,0,5,0,85],
        ["DEP","Bank","IDR","LIABILITY",1800,"NON-HQLA",0,10,0,90,0],
        ["EQUITY","Bank","IDR","EQUITY",300,"NON-HQLA",0,0,0,100,0],
    ],columns=["Record ID","Entity","Currency","Side","Carrying Value","HQLA Level","HQLA Haircut %","30D Outflow %","30D Inflow %","ASF Factor %","RSF Factor %"])

def test_lcr_and_nsfr_calculated():
    r=calculate_liquidity_ratios(register())["ratios"].iloc[0]
    assert r["Eligible HQLA"]>0
    assert r["Net 30D Outflow"]==pytest.approx(180)
    assert r["Available Stable Funding"]==pytest.approx(1920)
    assert r["Required Stable Funding"]==pytest.approx(1775)
    assert r["LCR %"]>0 and r["NSFR %"]>0

def test_inflow_capped_at_75_percent_of_outflow():
    d=register(); d.loc[d["Record ID"]=="LOAN","30D Inflow %"]=100
    r=calculate_liquidity_ratios(d)["ratios"].iloc[0]
    assert r["Eligible Inflow"]<=0.75*r["Gross 30D Outflow"]

def test_currency_silos_preserved():
    d=register(); d.loc[d["Record ID"]=="DEP","Currency"]="USD"
    d.loc[d["Record ID"]=="EQUITY","Currency"]="USD"
    r=calculate_liquidity_ratios(d)["ratios"]
    assert set(r["Currency"])=={"IDR","USD"}

def test_duplicate_record_rejected():
    d=pd.concat([register(),register().iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match="unique"): calculate_liquidity_ratios(d)

def test_non_asset_cannot_be_hqla():
    d=register(); d.loc[d["Record ID"]=="DEP","HQLA Level"]="LEVEL 1"
    with pytest.raises(ValueError,match="Only assets"): calculate_liquidity_ratios(d)

def test_invalid_hqlacap_rejected():
    with pytest.raises(ValueError,match="Caps"): calculate_liquidity_ratios(register(),20,30)
