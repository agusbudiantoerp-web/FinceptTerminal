import pandas as pd
import pytest

from streamlit_app.intercompany_funding_control import analyze_intercompany_funding

def loan(**overrides):
    row={"Loan ID":"L1","Lender Entity":"HOLDCO","Borrower Entity":"OPCO","Currency":"IDR","Agreement Reference":"AGR-1","Start Date":"2026-01-01","Maturity Date":"2027-01-01","Principal":10000,"Annual Rate %":8.0,"Benchmark":"JIBOR","Benchmark Rate %":6.0,"Arm's Length Low %":7.0,"Arm's Length High %":9.0,"Legal Approval":"YES","Tax Approval":"YES","Treasury Approval":"YES","Status":"ACTIVE"}
    row.update(overrides); return row

def test_interest_and_principal_roll_forward_act_365():
    payments=pd.DataFrame([{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-07-01","Principal Repaid":2000,"Evidence Reference":"BANK-1"}])
    r=analyze_intercompany_funding(pd.DataFrame([loan()]),payments,as_of="2026-12-31")
    d=r["loans"].iloc[0]
    expected=10000*.08*181/365+8000*.08*183/365
    assert d["Outstanding Principal"]==pytest.approx(8000)
    assert d["Accrued Interest (ACT/365)"]==pytest.approx(expected)
    assert d["Pricing Status"]=="WITHIN USER RANGE"

def test_pricing_and_approval_exceptions_are_visible():
    r=analyze_intercompany_funding(pd.DataFrame([loan(**{"Annual Rate %":12.0,"Tax Approval":"NO"})]),as_of="2026-06-30")
    d=r["loans"].iloc[0]
    assert d["Pricing Status"]=="OUTSIDE USER RANGE"
    assert d["Approval Status"].startswith("BLOCKED")
    assert d["Control Status"]=="REVIEW"

def test_rejects_same_entity_duplicate_loan_and_bad_pricing_range():
    with pytest.raises(ValueError,match="distinct legal entities"):
        analyze_intercompany_funding(pd.DataFrame([loan(**{"Borrower Entity":"HOLDCO"})]),as_of="2026-06-30")
    with pytest.raises(ValueError,match="unique"):
        analyze_intercompany_funding(pd.DataFrame([loan(),loan()]),as_of="2026-06-30")
    with pytest.raises(ValueError,match="lower bound"):
        analyze_intercompany_funding(pd.DataFrame([loan(**{"Arm's Length Low %":10,"Arm's Length High %":9})]),as_of="2026-06-30")

def test_rejects_unknown_loan_overpayment_and_future_payment():
    p=pd.DataFrame([{"Payment ID":"P1","Loan ID":"UNKNOWN","Payment Date":"2026-03-01","Principal Repaid":1,"Evidence Reference":"E1"}])
    with pytest.raises(ValueError,match="unknown loan"):
        analyze_intercompany_funding(pd.DataFrame([loan()]),p,as_of="2026-06-30")
    p=pd.DataFrame([{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-03-01","Principal Repaid":11000,"Evidence Reference":"E1"}])
    with pytest.raises(ValueError,match="exceed outstanding"):
        analyze_intercompany_funding(pd.DataFrame([loan()]),p,as_of="2026-06-30")
    p=pd.DataFrame([{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-08-01","Principal Repaid":100,"Evidence Reference":"E1"}])
    with pytest.raises(ValueError,match="Future-dated"):
        analyze_intercompany_funding(pd.DataFrame([loan()]),p,as_of="2026-06-30")

def test_rejects_invalid_loan_dates_rates_and_missing_approval():
    with pytest.raises(ValueError,match="maturity"):
        analyze_intercompany_funding(pd.DataFrame([loan(**{"Maturity Date":"2025-01-01"})]),as_of="2026-06-30")
    with pytest.raises(ValueError,match="finite numeric"):
        analyze_intercompany_funding(pd.DataFrame([loan(**{"Annual Rate %":"NaN"})]),as_of="2026-06-30")
    with pytest.raises(ValueError,match="explicit"):
        analyze_intercompany_funding(pd.DataFrame([loan(**{"Legal Approval":"UNKNOWN"})]),as_of="2026-06-30")
