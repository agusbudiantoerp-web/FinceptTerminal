import pandas as pd
from fund_general_ledger import (
    validate_chart_of_accounts, validate_journal, build_trial_balance,
    build_financial_statements, reconcile_nav
)

def fixtures():
    coa = pd.DataFrame([
        ["1000","Cash","ASSET","DEBIT"],
        ["2000","Payables","LIABILITY","CREDIT"],
        ["3000","Capital","EQUITY","CREDIT"],
        ["4000","Income","INCOME","CREDIT"],
        ["5000","Expense","EXPENSE","DEBIT"],
    ], columns=["Account Code","Account Name","Account Type","Normal Balance"])
    journal = pd.DataFrame([
        ["J1",1,"2026-01-01","1000","Cash",1000,0],
        ["J1",2,"2026-01-01","3000","Capital",0,1000],
        ["J2",1,"2026-01-02","1000","Fee received",100,0],
        ["J2",2,"2026-01-02","4000","Fee income",0,100],
        ["J3",1,"2026-01-03","5000","Operating cost",25,0],
        ["J3",2,"2026-01-03","1000","Cash paid",0,25],
    ], columns=["Journal ID","Line No","Date","Account Code","Description","Debit","Credit"])
    return coa, journal

def test_valid_chart_and_journal():
    coa, journal = fixtures()
    a, ae = validate_chart_of_accounts(coa)
    j, je = validate_journal(journal, a)
    assert not ae and not je and len(j) == 6

def test_reject_unbalanced_journal():
    coa, journal = fixtures()
    journal.loc[1,"Credit"] = 999
    a, _ = validate_chart_of_accounts(coa)
    _, errors = validate_journal(journal, a)
    assert any("Unbalanced" in e for e in errors)

def test_reject_unknown_account_and_double_sided_line():
    coa, journal = fixtures()
    journal.loc[0,"Account Code"] = "9999"
    journal.loc[2,"Credit"] = 1
    a, _ = validate_chart_of_accounts(coa)
    _, errors = validate_journal(journal, a)
    assert any("Unknown account" in e for e in errors)
    assert any("positive debit OR" in e for e in errors)

def test_trial_balance_and_financial_statements():
    coa, journal = fixtures()
    a, _ = validate_chart_of_accounts(coa)
    j, errors = validate_journal(journal, a)
    assert not errors
    tb = build_trial_balance(a, j, "2026-01-31")
    tb.attrs["period_journal"] = j
    fs = build_financial_statements(tb, "2026-01-01", "2026-01-31")
    assert fs["net_income"] == 75
    assert fs["total_assets"] == 1075
    assert fs["equity_including_profit"] == 1075
    assert fs["balanced"]

def test_nav_reconciliation():
    coa, journal = fixtures()
    a, _ = validate_chart_of_accounts(coa)
    j, _ = validate_journal(journal, a)
    tb = build_trial_balance(a, j, "2026-01-31")
    result = reconcile_nav(tb, pd.DataFrame([["2026-01-31",1075]], columns=["Date","Reported NAV"]))
    assert result.iloc[0]["Ledger Net Assets"] == 1075
    assert result.iloc[0]["Difference"] == 0
