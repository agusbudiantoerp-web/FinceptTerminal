import pandas as pd
from income_corporate_action import validate_income_events, build_income_journals, validate_journals

CODES={"1200","4000","1000","1300","4900","5900"}
COLS=["Event ID","Event Type","Symbol","Entitlement Date","Pay Date","Currency","Eligible Quantity","Gross per Unit","Withholding Rate (%)","Recognition FX to Base","Settlement FX to Base","Receivable Account","Income Account","Cash Account","Withholding Account","FX Gain Account","FX Loss Account"]

def sample():
    return pd.DataFrame([["D1","DIVIDEND","ABC","2026-03-01","2026-03-20","EUR",100,2,10,1.1,1.2,"1200","4000","1000","1300","4900","5900"]],columns=COLS)

def test_accrual_and_settlement_journals_balance():
    events=validate_income_events(sample(),CODES)
    a,s=build_income_journals(events,"USD")
    assert a["Debit"].sum()==220 and a["Credit"].sum()==220
    assert s["Debit"].sum()==240 and s["Credit"].sum()==240
    assert not validate_journals(pd.concat([a,s]),CODES)

def test_reject_invalid_tax_rate_and_unknown_account():
    x=sample(); x.loc[0,"Withholding Rate (%)"]=101
    try: validate_income_events(x,CODES); assert False
    except ValueError as e: assert "withholding" in str(e).lower()
    x=sample(); x.loc[0,"Cash Account"]="9999"
    try: validate_income_events(x,CODES); assert False
    except ValueError as e: assert "unknown" in str(e).lower()

def test_reject_duplicate_event_id_and_invalid_dates():
    x=pd.concat([sample(),sample()],ignore_index=True)
    try: validate_income_events(x,CODES); assert False
    except ValueError as e: assert "unique" in str(e).lower()
    x=sample(); x.loc[0,"Pay Date"]="2026-02-01"
    try: validate_income_events(x,CODES); assert False
    except ValueError as e: assert "dates" in str(e).lower()

def test_realized_fx_gain_and_loss_journals_balance():
    x=sample(); x.loc[0,"Settlement FX to Base"]=1.3
    a,s=build_income_journals(validate_income_events(x,CODES),"USD")
    assert not validate_journals(s,CODES)
    x.loc[0,"Settlement FX to Base"]=1.0
    a,s=build_income_journals(validate_income_events(x,CODES),"USD")
    assert not validate_journals(s,CODES)
