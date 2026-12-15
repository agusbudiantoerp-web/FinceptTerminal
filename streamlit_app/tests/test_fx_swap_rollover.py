import pandas as pd
import pytest
from fx_swap_rollover import analyze_fx_swap_rollovers

def sample():
    return pd.DataFrame([
        ["S1","Entity A","Bank A","USD","IDR","BUY_BASE",1000000,"2026-12-16","2027-01-15",16500,16540,1,"ACTIVE"],
        ["S2","Entity A","Bank B","EUR","USD","SELL_BASE",500000,"2026-12-16","2027-03-16",1.17,1.165,10000,"ACTIVE"],
    ],columns=["Trade ID","Entity","Counterparty","Base Currency","Quote Currency","Direction","Base Notional","Near Date","Far Date","Near Rate","Far Rate","Points Scale","Status"])

def test_swap_points_and_leg_cash_flows():
    r=analyze_fx_swap_rollovers(sample(),as_of="2026-12-16")
    x=r["trades"].set_index("Trade ID")
    assert x.loc["S1","Swap Points"]==pytest.approx(40)
    assert x.loc["S1","Net Quote Currency Carry"]==pytest.approx(40000000)
    assert x.loc["S1","Near Base Flow"]==1000000
    assert x.loc["S1","Far Base Flow"]==-1000000

def test_sell_base_direction_reverses_carry():
    r=analyze_fx_swap_rollovers(sample(),as_of="2026-12-16")
    x=r["trades"].set_index("Trade ID")
    assert x.loc["S2","Net Quote Currency Carry"]==pytest.approx(2500)

def test_currency_pairs_and_entities_separated():
    r=analyze_fx_swap_rollovers(sample(),as_of="2026-12-16")
    assert set(r["summary"]["Currency Pair"])=={"USD/IDR","EUR/USD"}

def test_duplicate_trade_id_rejected():
    d=sample();d.loc[1,"Trade ID"]="S1"
    with pytest.raises(ValueError,match="unique"): analyze_fx_swap_rollovers(d)

def test_far_date_must_follow_near_date():
    d=sample();d.loc[0,"Far Date"]="2026-12-16"
    with pytest.raises(ValueError,match="after"): analyze_fx_swap_rollovers(d)

def test_inactive_trade_excluded_from_active_summary():
    d=sample();d.loc[1,"Status"]="MATURED"
    r=analyze_fx_swap_rollovers(d,as_of="2026-12-16")
    assert list(r["trades"]["Trade ID"])==["S1"]
    assert list(r["inactive"]["Trade ID"])==["S2"]
