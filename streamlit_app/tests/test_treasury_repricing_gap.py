import pandas as pd
import pytest
from treasury_repricing_gap import analyze_repricing_gap

def positions():
    return pd.DataFrame([
        ["A1","Entity","Retail","IDR","ASSET",1000000,8,"2027-01-01","2028-01-01","FLOATING","BI7DRR","ACTIVE"],
        ["L1","Entity","Retail","IDR","LIABILITY",600000,4,"2027-02-01","2028-02-01","FLOATING","BI7DRR","ACTIVE"]],
        columns=["Position ID","Entity","Business Unit","Currency","Side","Balance","Current Rate %","Next Repricing Date","Maturity Date","Rate Type","Benchmark","Status"])

def shocks():
    return pd.DataFrame([["IDR","UP_100",100],["IDR","DOWN_100",-100]],columns=["Currency","Scenario","Shock Bps"])

def test_gap_and_scenario_sensitivity():
    r=analyze_repricing_gap(positions(),shocks(),"2026-12-16",365)
    assert set(r["gap"]["Currency"])=={"IDR"}
    v=r["sensitivity"].set_index("Scenario")["NII Impact"]
    assert v["UP_100"]>0 and v["DOWN_100"]<0

def test_currency_silos_are_preserved():
    p=positions(); p.loc[1,"Currency"]="USD"
    s=pd.DataFrame([["IDR","UP",100],["USD","UP",100]],columns=["Currency","Scenario","Shock Bps"])
    r=analyze_repricing_gap(p,s,"2026-12-16",365)
    assert set(r["sensitivity"]["Currency"])=={"IDR","USD"}

def test_missing_currency_shock_is_reported():
    s=shocks().iloc[:1].assign(Currency="USD")
    r=analyze_repricing_gap(positions(),s,"2026-12-16",365)
    assert "NO SHOCK CURVE FOR CURRENCY" in set(r["exceptions"]["Type"])

def test_duplicate_position_id_rejected():
    p=pd.concat([positions(),positions().iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match="unique"): analyze_repricing_gap(p,shocks(),"2026-12-16",365)

def test_maturity_before_repricing_rejected():
    p=positions(); p.loc[0,"Maturity Date"]="2026-01-01"
    with pytest.raises(ValueError,match="cannot precede"): analyze_repricing_gap(p,shocks(),"2026-12-16",365)

def test_inactive_positions_excluded():
    p=positions(); p.loc[0,"Status"]="INACTIVE"
    r=analyze_repricing_gap(p,shocks(),"2026-12-16",365)
    assert "A1" not in set(r["positions"]["Position ID"])
