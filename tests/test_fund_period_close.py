import pandas as pd
from fund_period_close import validate_approvals, reconcile_subledgers, validate_close_checklist
from fund_general_ledger import validate_chart_of_accounts, validate_journal, build_trial_balance

def data():
    coa=pd.DataFrame([["1000","Cash","ASSET","DEBIT"],["3000","Capital","EQUITY","CREDIT"]],columns=["Account Code","Account Name","Account Type","Normal Balance"])
    j=pd.DataFrame([["J1",1,"2026-01-31","1000","Cash",100,0],["J1",2,"2026-01-31","3000","Capital",0,100]],columns=["Journal ID","Line No","Date","Account Code","Description","Debit","Credit"])
    a,_=validate_chart_of_accounts(coa); journal,_=validate_journal(j,a)
    return a,journal,build_trial_balance(a,journal,"2026-01-31")

def test_approval_maker_checker_and_complete_coverage():
    _,j,_=data()
    ok=pd.DataFrame([["J1","Maker","Checker","APPROVED","E-1"]],columns=["Journal ID","Prepared By","Approved By","Approval Status","Evidence Ref"])
    _,errors=validate_approvals(ok,j)
    assert not errors
    bad=ok.copy(); bad["Approved By"]="Maker"
    _,errors=validate_approvals(bad,j)
    assert any("maker-checker" in e.lower() for e in errors)

def test_approval_rejects_missing_journal():
    _,j,_=data()
    empty=pd.DataFrame(columns=["Journal ID","Prepared By","Approved By","Approval Status","Evidence Ref"])
    _,errors=validate_approvals(empty,j)
    assert any("exactly one" in e for e in errors)

def test_subledger_match_and_break():
    _,_,tb=data()
    r=pd.DataFrame([["1000",100,"Reviewer","BANK-1","RECONCILED"]],columns=["Account Code","Subledger Balance","Reconciled By","Evidence Ref","Status"])
    result,errors=reconcile_subledgers(tb,r)
    assert not errors and result.iloc[0]["Reconciliation Result"]=="MATCH"
    r.loc[0,"Subledger Balance"]=99
    result,errors=reconcile_subledgers(tb,r)
    assert any("do not match" in e for e in errors)

def test_checklist_blocks_open_and_waived_controls():
    c=pd.DataFrame([["Bank rec","Owner","COMPLETE","E1",""]],columns=["Control","Owner","Status","Evidence Ref","Notes"])
    _,errors=validate_close_checklist(c)
    assert not errors
    c.loc[0,"Status"]="OPEN"
    _,errors=validate_close_checklist(c)
    assert any("must be COMPLETE" in e for e in errors)

def test_checklist_requires_waiver_rationale():
    c=pd.DataFrame([["Control","Owner","WAIVED","E1",""]],columns=["Control","Owner","Status","Evidence Ref","Notes"])
    _,errors=validate_close_checklist(c)
    assert any("rationale" in e for e in errors)
