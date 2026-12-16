import pandas as pd
from fund_accrual_fx import (
    validate_accruals, build_accrual_journal, validate_settlements,
    build_settlement_journal, build_open_fx_remeasurement, validate_generated_journals
)

CODES={"5000","2100","1000","4900","5900"}
def accruals():
    f=pd.DataFrame([["A1","2026-01-31","MANAGEMENT_FEE","EUR",100,1.1,"5000","2100","Monthly management fee"]],
    columns=["Accrual ID","Accrual Date","Fee / Expense Type","Currency","Foreign Amount","Booking FX to Base","Debit Account","Credit Account","Description"])
    return validate_accruals(f,CODES)[0]

def test_accrual_journal_is_base_currency_balanced():
    a=accruals(); j=build_accrual_journal(a,"USD")
    assert j["Debit"].sum()==110 and j["Credit"].sum()==110
    assert not validate_generated_journals(j,CODES)

def test_reject_duplicate_accrual_and_bad_fx():
    a=accruals()
    bad=pd.concat([a,a],ignore_index=True)
    _,errors=validate_accruals(bad,CODES)
    assert any("unique" in e for e in errors)
    bad=a.copy(); bad["Booking FX to Base"]=0
    _,errors=validate_accruals(bad,CODES)
    assert any("positive" in e for e in errors)

def test_settlement_realized_fx_loss_and_gain():
    a=accruals()
    s=pd.DataFrame([["S1","A1","2026-02-10",40,1.2,"1000"]],
    columns=["Settlement ID","Accrual ID","Settlement Date","Foreign Amount Settled","Settlement FX to Base","Cash Account"])
    s,errors=validate_settlements(s,a); assert not errors
    j=build_settlement_journal(a,s,"USD","4900","5900")
    assert j["Debit"].sum()==48 and j["Credit"].sum()==48
    assert "5900" in set(j["Account Code"])
    s["Settlement FX to Base"]=1.0
    j=build_settlement_journal(a,s,"USD","4900","5900")
    assert "4900" in set(j["Account Code"])

def test_reject_over_settlement():
    a=accruals()
    s=pd.DataFrame([["S1","A1","2026-02-10",120,1.1,"1000"]],
    columns=["Settlement ID","Accrual ID","Settlement Date","Foreign Amount Settled","Settlement FX to Base","Cash Account"])
    _,errors=validate_settlements(s,a)
    assert any("exceed" in e for e in errors)

def test_open_liability_fx_remeasurement():
    a=accruals()
    s=pd.DataFrame(columns=["Settlement ID","Accrual ID","Settlement Date","Foreign Amount Settled","Settlement FX to Base","Cash Account"])
    r=pd.DataFrame([["A1","2026-02-28",1.2,"4900","5900"]],
    columns=["Accrual ID","Remeasurement Date","Closing FX to Base","FX Gain Account","FX Loss Account"])
    j,errors=build_open_fx_remeasurement(a,s,r,"USD")
    assert not errors and j["Debit"].sum()==10 and j["Credit"].sum()==10
    assert not validate_generated_journals(j,CODES)

def test_partial_settlement_remeasures_only_open_amount():
    a=accruals()
    s=pd.DataFrame([["S1","A1","2026-02-10",40,1.1,"1000"]],
    columns=["Settlement ID","Accrual ID","Settlement Date","Foreign Amount Settled","Settlement FX to Base","Cash Account"])
    r=pd.DataFrame([["A1","2026-02-28",1.2,"4900","5900"]],
    columns=["Accrual ID","Remeasurement Date","Closing FX to Base","FX Gain Account","FX Loss Account"])
    j,errors=build_open_fx_remeasurement(a,s,r,"USD")
    assert not errors and j["Debit"].sum()==6

def test_settlement_rejects_unknown_cash_account():
    a=accruals()
    s=pd.DataFrame([["S2","A1","2026-02-10",10,1.1,"9999"]],
    columns=["Settlement ID","Accrual ID","Settlement Date","Foreign Amount Settled","Settlement FX to Base","Cash Account"])
    _,errors=validate_settlements(s,a,CODES)
    assert any("Unknown cash accounts" in e for e in errors)


def test_accrual_journal_rejects_overflowed_base_amount():
    a = accruals().copy()
    a["Foreign Amount"] = pd.Series([1e308], index=a.index, dtype=float)
    a["Booking FX to Base"] = pd.Series([1e308], index=a.index, dtype=float)
    import pytest
    with pytest.raises(ValueError, match="overflowed"):
        build_accrual_journal(a, "USD")


def test_generated_journal_rejects_boolean_and_negative_amounts():
    import pytest
    a = accruals()
    journal = build_accrual_journal(a, "USD")
    journal["Debit"] = pd.Series([True] + journal["Debit"].iloc[1:].tolist(), index=journal.index, dtype=object)
    assert any("finite numeric" in error for error in validate_generated_journals(journal, CODES))
    journal = build_accrual_journal(a, "USD")
    journal.loc[0, "Debit"] = -1
    assert any("cannot be negative" in error for error in validate_generated_journals(journal, CODES))
