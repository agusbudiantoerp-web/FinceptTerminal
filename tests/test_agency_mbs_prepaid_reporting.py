import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"streamlit_app"))
import pandas as pd
import pytest
from agency_mbs_prepaid_reporting import psa_cpr,cpr_to_smm,project_pool,analyze_vintages,reconcile_remittance,sample_vintages,sample_remittance

def test_psa_ramp_caps_at_six_percent():
    assert psa_cpr(1,100)==pytest.approx(.2)
    assert psa_cpr(30,100)==pytest.approx(6)
    assert psa_cpr(60,150)==pytest.approx(9)

def test_pool_factor_monotonic_and_bounded():
    d=project_pool(1_000_000,6,360,12,100,horizon=36)
    assert (d.pool_factor.between(0,1)).all()
    assert d.pool_factor.is_monotonic_decreasing
    assert (d.total_principal>=0).all()

def test_cpr_conversion():
    assert cpr_to_smm(0)==0
    assert cpr_to_smm(100)==1

def test_vintage_metrics():
    d=analyze_vintages(sample_vintages())
    assert (d.pool_factor<=1).all()
    assert (d.total_delinquency_pct>=0).all()

def test_remittance_variance_and_missing_period():
    e,a=sample_remittance()
    d=reconcile_remittance(e,a)
    assert d.loc[d.period=="2026-10","status"].iloc[0]=="BREAK"
    assert d.loc[d.period=="2026-11","status"].iloc[0]=="BREAK"

def test_bad_vintage_rejected():
    d=sample_vintages(); d.loc[0,"current_balance"]=20_000_000
    with pytest.raises(ValueError): analyze_vintages(d)

def test_invalid_psa_rejected():
    with pytest.raises(ValueError): psa_cpr(5,-10)
