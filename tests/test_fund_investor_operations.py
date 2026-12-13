import pandas as pd
import pytest

from fund_investor_operations import (
    process_transfer_agency, calculate_fund_dealing, build_unit_registry,
    calculate_fee_equalization, create_investor_statement,
)


def test_transfer_agency_rolls_forward_accepted_units_only():
    investors=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Opening Units":100}])
    tx=pd.DataFrame([
        {"Transaction ID":"T1","Investor ID":"I1","Trade Date":"2026-12-01","Type":"SUBSCRIPTION","Amount":50,"NAV per Unit":10,"Status":"ACCEPTED"},
        {"Transaction ID":"T2","Investor ID":"I1","Trade Date":"2026-12-02","Type":"REDEMPTION","Amount":20,"NAV per Unit":10,"Status":"PENDING"},
    ])
    assert process_transfer_agency(investors,tx).iloc[0]["Closing Units"]==pytest.approx(105)


def test_transfer_agency_rejects_redemption_over_units():
    inv=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Opening Units":1}])
    tx=pd.DataFrame([{"Transaction ID":"T","Investor ID":"I1","Trade Date":"2026-12-01","Type":"REDEMPTION","Amount":20,"NAV per Unit":10,"Status":"ACCEPTED"}])
    with pytest.raises(ValueError): process_transfer_agency(inv,tx)


def test_fund_dealing_flags_late_orders_and_computes_signed_units():
    d=pd.DataFrame([{"Order ID":"O1","Investor ID":"I1","Side":"REDEMPTION","Amount":20,"Received At":"2026-12-12 17:00","Status":"RECEIVED"}])
    x=calculate_fund_dealing(d,10)
    assert x.iloc[0]["Cut-off Status"]=="LATE"
    assert x.iloc[0]["Indicative Units"]==pytest.approx(-2)


def test_unit_registry_computes_ownership_percent():
    d=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Units":60},{"Investor ID":"I2","Investor Name":"B","Fund":"F","Currency":"USD","Units":40}])
    x=build_unit_registry(d,10)
    assert x["Ownership %"].sum()==pytest.approx(100)


def test_fee_equalization_calculates_fee_and_net_value():
    d=pd.DataFrame([{"Investor ID":"I1","Units":100,"Entry NAV":9,"Current NAV":10}])
    x=calculate_fee_equalization(d,0.02,365)
    assert x.iloc[0]["Accrued Management Fee"]==pytest.approx(20)
    assert x.iloc[0]["Equalization Credit/Debit"]==pytest.approx(2)


def test_investor_statement_values_units_at_nav():
    h=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Units":100}])
    t=pd.DataFrame([{"Investor ID":"I1","Date":"2026-12-01","Type":"SUBSCRIPTION","Amount":1000,"Units":100,"Reference":"T1"}])
    assert create_investor_statement(h,t,12).iloc[0]["Closing Value"]==pytest.approx(1200)


def test_transfer_agency_rejects_boolean_and_duplicate_column_inputs():
    investors=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Opening Units":100}])
    tx=pd.DataFrame([{"Transaction ID":"T1","Investor ID":"I1","Trade Date":"2026-12-01","Type":"SUBSCRIPTION","Amount":True,"NAV per Unit":10,"Status":"ACCEPTED"}])
    with pytest.raises(ValueError): process_transfer_agency(investors,tx)
    duplicate=pd.DataFrame([[ "I1", "A", "F", "USD", 100, 200 ]],columns=["Investor ID","Investor Name","Fund","Currency","Opening Units","Opening Units"])
    with pytest.raises(ValueError): process_transfer_agency(duplicate,tx)


def test_transfer_agency_detects_aggregation_overflow():
    investors=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Opening Units":1e308}])
    tx=pd.DataFrame([{"Transaction ID":"T1","Investor ID":"I1","Trade Date":"2026-12-01","Type":"SUBSCRIPTION","Amount":1e308,"NAV per Unit":1e-308,"Status":"ACCEPTED"}])
    with pytest.raises(ValueError): process_transfer_agency(investors,tx)


def test_dealing_rejects_boolean_amount_and_invalid_nav():
    d=pd.DataFrame([{"Order ID":"O1","Investor ID":"I1","Side":"SUBSCRIPTION","Amount":True,"Received At":"2026-12-12 12:00","Status":"RECEIVED"}])
    with pytest.raises(ValueError): calculate_fund_dealing(d,10)
    d["Amount"]=10
    with pytest.raises(ValueError): calculate_fund_dealing(d,True)


def test_unit_registry_rejects_duplicate_columns_and_holding_overflow():
    d=pd.DataFrame([[ "I1", "A", "F", "USD", 1, 2 ]],columns=["Investor ID","Investor Name","Fund","Currency","Units","Units"])
    with pytest.raises(ValueError): build_unit_registry(d,10)
    d=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Units":1e308}])
    with pytest.raises(ValueError): build_unit_registry(d,10)


def test_fee_equalization_rejects_boolean_parameters_and_overflow():
    d=pd.DataFrame([{"Investor ID":"I1","Units":100,"Entry NAV":9,"Current NAV":10}])
    with pytest.raises(ValueError): calculate_fee_equalization(d,True,365)
    d["Units"]=1e308; d["Current NAV"]=1e308
    with pytest.raises(ValueError): calculate_fee_equalization(d,0.02,30)


def test_distribution_rejects_boolean_inputs_and_overflow():
    d=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Units":100}])
    from fund_investor_operations import process_fund_distributions
    with pytest.raises(ValueError): process_fund_distributions(d,True)
    d["Units"]=1e308
    with pytest.raises(ValueError): process_fund_distributions(d,1e308)


def test_share_class_nav_rejects_duplicate_classes_and_expense_overflow():
    from fund_investor_operations import allocate_share_class_nav
    d=pd.DataFrame([{"Share Class":"A","Currency":"USD","Units Outstanding":10,"Allocation Weight %":50,"Class Fee Rate":0.01},{"Share Class":"A","Currency":"USD","Units Outstanding":10,"Allocation Weight %":50,"Class Fee Rate":0.01}])
    with pytest.raises(ValueError): allocate_share_class_nav(d,1000)
    d=pd.DataFrame([{"Share Class":"A","Currency":"USD","Units Outstanding":1,"Allocation Weight %":100,"Class Fee Rate":0.01}])
    with pytest.raises(ValueError): allocate_share_class_nav(d,1e308,pd.DataFrame([{"Share Class":"A","Class Expenses":1e308}]))


def test_onboarding_requires_review_date_and_unique_columns():
    from fund_investor_operations import assess_investor_onboarding
    d=pd.DataFrame([{"Investor ID":"I1","Identity Verified":"YES","Address Verified":"YES","Tax Form Received":"YES","Sanctions Screening":"YES","PEP Review":"YES","Risk Rating":"LOW","Reviewer":"OPS","Review Date":None}])
    with pytest.raises(ValueError): assess_investor_onboarding(d)
    duplicate=pd.DataFrame([[ "I1","YES","YES","YES","YES","YES","LOW","OPS","2026-12-12","2026-12-12" ]],columns=["Investor ID","Identity Verified","Address Verified","Tax Form Received","Sanctions Screening","PEP Review","Risk Rating","Reviewer","Review Date","Review Date"])
    with pytest.raises(ValueError): assess_investor_onboarding(duplicate)
