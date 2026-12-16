import pandas as pd
from debt_interest_rate_hedging import analyze_debt_hedges

def _inputs():
    loans=pd.DataFrame([["L1","Borrower","Lender","USD","SOFR",1000000,5.0,2.0,0.0,12.0,"2029-12-31","ACTIVE"]],columns=["Loan ID","Borrower Entity","Lender Entity","Currency","Benchmark","Notional","Current Benchmark Rate (%)","Loan Margin (%)","Loan Floor (%)","Loan Cap (%)","Maturity Date","Status"])
    hedges=pd.DataFrame([["H1","L1","IRS",500000,4.0,"SOFR",0.0,"2026-01-01","2028-12-31","RECEIVE FIXED","Bank","APPROVED"]],columns=["Hedge ID","Loan ID","Instrument","Hedge Notional","Hedge Fixed Rate (%)","Hedge Floating Benchmark","Hedge Spread (%)","Hedge Start","Hedge End","Hedge Direction","Counterparty","Approval Status"])
    return loans,hedges

def test_approved_active_hedge_coverage_and_shock():
    l,h=_inputs(); r=analyze_debt_hedges(l,h,"2026-06-30",[-100,0,100]); d=r["detail"]
    assert d.loc[d["Scenario Shock (bps)"]==0,"Coverage (%)"].iloc[0]==50
    assert d.loc[d["Scenario Shock (bps)"]==100,"Net Annual Interest Change"].iloc[0] < d.loc[d["Scenario Shock (bps)"]==100,"Unhedged Annual Interest Change"].iloc[0]

def test_pending_or_expired_hedge_not_counted():
    l,h=_inputs(); h.loc[0,"Approval Status"]="PENDING"
    r=analyze_debt_hedges(l,h,"2026-06-30",[0])
    assert r["detail"]["Coverage (%)"].iloc[0]==0

def test_unknown_loan_reference_rejected():
    l,h=_inputs(); h.loc[0,"Loan ID"]="MISSING"
    r=analyze_debt_hedges(l,h,"2026-06-30",[0])
    assert "Exception" in r["exceptions"].columns and r["detail"].empty

def test_floor_and_cap_bound_loan_rate():
    l,h=_inputs(); l.loc[0,"Current Benchmark Rate (%)"]=20
    r=analyze_debt_hedges(l,h,"2026-06-30",[0])
    assert r["detail"]["Current Loan Rate (%)"].iloc[0]==12
