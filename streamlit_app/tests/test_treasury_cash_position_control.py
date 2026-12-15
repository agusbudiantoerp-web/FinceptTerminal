import pandas as pd
import pytest
from treasury_cash_position_control import build_treasury_cash_position


def inputs():
    accounts = pd.DataFrame([
        {"Account ID":"A1","Entity":"E1","Bank":"Bank X","Currency":"USD","Account Name":"Operating","Account Type":"CURRENT","Status":"ACTIVE","Credit Limit":0},
        {"Account ID":"A2","Entity":"E2","Bank":"Bank Y","Currency":"IDR","Account Name":"Payroll","Account Type":"CURRENT","Status":"ACTIVE","Credit Limit":0},
    ])
    balances = pd.DataFrame([
        {"Account ID":"A1","As Of":"2026-12-15","Ledger Balance":100,"Available Balance":80,"Reserved Balance":20},
        {"Account ID":"A2","As Of":"2026-12-15","Ledger Balance":500,"Available Balance":500,"Reserved Balance":0},
    ])
    flows = pd.DataFrame([
        {"Flow ID":"F1","Account ID":"A1","Value Date":"2026-12-16","Direction":"INFLOW","Amount":50,"Status":"CONFIRMED","Counterparty":"C1"},
        {"Flow ID":"F2","Account ID":"A1","Value Date":"2026-12-16","Direction":"OUTFLOW","Amount":30,"Status":"PENDING","Counterparty":"C2"},
    ])
    return accounts, balances, flows


def test_cash_positions_are_segregated_by_entity_and_currency():
    a,b,f=inputs()
    r=build_treasury_cash_position(a,b,f,as_of="2026-12-15")
    s=r["summary"].set_index(["Entity","Currency"])
    assert s.loc[("E1","USD"),"Available Cash"] == 80
    assert s.loc[("E2","IDR"),"Available Cash"] == 500
    assert len(s)==2


def test_balance_break_and_account_status_are_flagged():
    a,b,f=inputs()
    b.loc[0,"Ledger Balance"]=101
    a.loc[1,"Status"]="BLOCKED"
    r=build_treasury_cash_position(a,b,f,as_of="2026-12-15")
    x=r["accounts"].set_index("Account ID")
    assert x.loc["A1","Balance Check"]=="BREAK"
    assert x.loc["A2","Position Status"]=="ACCOUNT NOT ACTIVE"


def test_only_confirmed_flows_enter_cash_forecast():
    a,b,f=inputs()
    r=build_treasury_cash_position(a,b,f,as_of="2026-12-15")
    forecast=r["forecast"]
    assert forecast["Eligible Signed Amount"].sum()==pytest.approx(50)


def test_duplicate_accounts_unknown_references_and_invalid_flows_rejected():
    a,b,f=inputs()
    with pytest.raises(ValueError,match="unique"):
        build_treasury_cash_position(pd.concat([a,a.iloc[[0]]]),b,f)
    b.loc[0,"Account ID"]="UNKNOWN"
    with pytest.raises(ValueError,match="unknown account"):
        build_treasury_cash_position(a,b,f)
    a,b,f=inputs()
    f.loc[0,"Direction"]="TRANSFER"
    with pytest.raises(ValueError,match="Direction"):
        build_treasury_cash_position(a,b,f)
