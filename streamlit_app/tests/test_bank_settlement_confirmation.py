import pandas as pd
import pytest
from streamlit_app.bank_settlement_confirmation import reconcile_bank_settlement_confirmations

def expected(**kw):
    d={"Payment ID":"P-1","Transaction ID":"T-1","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Amount":100.0,"Value Date":"2026-12-15","Expected Status":"SETTLED"};d.update(kw);return pd.DataFrame([d])
def bank(**kw):
    d={"Bank Reference":"B-1","Payment ID":"P-1","Transaction ID":"T-1","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Amount":100.0,"Value Date":"2026-12-15","Bank Status":"SETTLED"};d.update(kw);return pd.DataFrame([d])
def confirmation(**kw):
    d={"Payment ID":"P-1","Confirmation ID":"C-1","Confirmed At":"2026-12-15 10:00","Confirmation Status":"CONFIRMED","Evidence Reference":"BANK-ADVICE-1","Confirmed By":"OPS"};d.update(kw);return pd.DataFrame([d])

def test_three_way_match_requires_confirmed_record():
    x=reconcile_bank_settlement_confirmations(expected(),bank(),confirmation())
    assert x["reconciliation"].iloc[0]["Confirmation Control"]=="CONFIRMED_AND_RECONCILED"
    assert x["summary"]["confirmed_and_reconciled"]==1

def test_confirmed_but_unmatched_transaction_is_control_break():
    x=reconcile_bank_settlement_confirmations(expected(),bank(Counterparty="BANK-B"),confirmation())
    assert x["reconciliation"].iloc[0]["Confirmation Control"]=="CONFIRMATION_WITH_RECONCILIATION_BREAK"

def test_missing_and_unexpected_bank_lines_are_reported():
    x=reconcile_bank_settlement_confirmations(expected(),bank(**{"Payment ID":"P-2","Transaction ID":"T-2"}))
    assert set(x["reconciliation"]["Reconciliation Status"])=={"MISSING_IN_BANK","UNEXPECTED_BANK_LINE"}

def test_currency_entity_amount_and_date_breaks_are_detected():
    x=reconcile_bank_settlement_confirmations(expected(),bank(Entity="FUND-B",Currency="IDR",Amount=105,**{"Value Date":"2026-12-17"}),amount_tolerance=1,date_tolerance_days=0)
    row=x["reconciliation"].iloc[0]
    assert row["Reconciliation Status"]=="DATA_OR_AMOUNT_BREAK"
    for name in ["Entity","Currency","Amount","Value Date"]: assert name in row["Exception Detail"]

def test_duplicate_bank_reference_and_invalid_confirmation_are_rejected():
    with pytest.raises(ValueError,match="Bank Reference"):
        reconcile_bank_settlement_confirmations(expected(),pd.concat([bank(),bank(**{"Bank Reference":"B-1","Payment ID":"P-2","Transaction ID":"T-2"})],ignore_index=True))
    with pytest.raises(ValueError,match="Confirmation Status"):
        reconcile_bank_settlement_confirmations(expected(),bank(),confirmation(**{"Confirmation Status":"UNKNOWN"}))
