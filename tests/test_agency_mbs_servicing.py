import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"streamlit_app"))
import pandas as pd
import pytest
from agency_mbs_servicing import run_servicing, sample_tape, validate_tape

def test_projection_balances_and_summary():
    cf,s=run_servicing(sample_tape(),months=24)
    assert len(cf)==24
    assert (cf.ending_upb>=0).all()
    assert (cf[["delinquent_30","delinquent_60","delinquent_90_plus"]]>=0).all().all()
    assert s["opening_upb"]==sample_tape().upb.sum()
    assert s["total_credit_loss"]>=0

def test_monthly_prepayment_conversion():
    _,s=run_servicing(sample_tape(),months=1,cpr=6)
    assert s["smm_pct"]==pytest.approx((1-(1-.06)**(1/12))*100)

def test_bad_tape_rejected():
    d=sample_tape(); d.loc[0,"upb"]=-1
    with pytest.raises(ValueError): validate_tape(d)

def test_invalid_assumptions_rejected():
    with pytest.raises(ValueError): run_servicing(sample_tape(),cpr=101)

def test_delinquency_bucket_overallocation_rejected():
    d=sample_tape(); d.loc[0,["dq30_pct","dq60_pct","dq90_pct"]]=[60,30,20]
    with pytest.raises(ValueError): validate_tape(d)


def test_reject_boolean_and_nonfinite_loan_fields():
    d=sample_tape(); d.loc[0,"upb"]=True
    with pytest.raises(ValueError): validate_tape(d)
    d=sample_tape(); d.loc[0,"rate"]=float("inf")
    with pytest.raises(ValueError): validate_tape(d)

def test_reject_fractional_month_fields_and_projection_horizon():
    d=sample_tape(); d.loc[0,"remaining_months"]=12.5
    with pytest.raises(ValueError): validate_tape(d)
    with pytest.raises(ValueError): run_servicing(sample_tape(),months=1.5)

def test_reject_boolean_assumptions():
    with pytest.raises(ValueError): run_servicing(sample_tape(),cpr=True)


def test_90_plus_default_transition_is_removed_once():
    d=sample_tape().iloc[[0]].copy()
    d["upb"]=1000.0
    d["dq30_pct"]=0.0; d["dq60_pct"]=0.0; d["dq90_pct"]=10.0
    d["rate"]=0.0; d["remaining_months"]=12
    cf,_=run_servicing(d,months=1,cpr=0,default_annual=0,recovery_pct=0,
                       roll_90_default=50,servicing_bps=0)
    assert cf.loc[0,"defaults"]==pytest.approx(50.0)
    assert cf.loc[0,"delinquent_90_plus"]==pytest.approx(50.0)
