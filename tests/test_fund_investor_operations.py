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
