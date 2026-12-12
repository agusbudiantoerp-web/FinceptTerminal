import pandas as pd
import pytest

from fund_administration import validate_investor_register, audit_capital_activities, calculate_fee_accrual


def register():
    return pd.DataFrame([{"Investor ID":"I1","Investor Name":"Investor One","Share Class":"A","Base Currency":"IDR","Status":"ACTIVE"}])


def activity():
    return pd.DataFrame([{"Transaction Ref":"T1","Date":"2026-12-12","Investor ID":"I1","Transaction Type":"SUBSCRIPTION","Currency":"IDR","Amount":100000,"Dealing NAV per Unit":10000,"Units":10}])


def test_investor_register_unique_ids():
    assert len(validate_investor_register(register()))==1


def test_capital_activity_passes():
    assert audit_capital_activities(register(),activity()).iloc[0]["Control Status"]=="PASS"


def test_capital_activity_flags_unit_break_and_currency():
    a=activity()
    a.loc[0,"Units"]=9
    a.loc[0,"Currency"]="USD"
    result=audit_capital_activities(register(),a).iloc[0]
    assert "UNIT_CALCULATION_BREAK" in result["Exception"]
    assert "CURRENCY_MISMATCH" in result["Exception"]


def test_fee_accrual():
    result=calculate_fee_accrual(1_000_000,1_100_000,0,30,.015,.05,.2,1_000_000)
    assert result["Management Fee Accrual"]==pytest.approx(1_232.8767,rel=1e-5)
    assert result["Performance Fee Accrual"]>0


def test_fee_inputs_validated():
    with pytest.raises(ValueError):
        calculate_fee_accrual(0,100,0,30,.01,.05,.2,100)
