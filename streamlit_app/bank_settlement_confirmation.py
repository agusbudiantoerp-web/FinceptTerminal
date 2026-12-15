from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

EXPECTED_FIELDS = ["Payment ID","Transaction ID","Entity","Currency","Counterparty","Amount","Value Date","Expected Status"]
BANK_FIELDS = ["Bank Reference","Payment ID","Transaction ID","Entity","Currency","Counterparty","Amount","Value Date","Bank Status"]
CONFIRM_FIELDS = ["Payment ID","Confirmation ID","Confirmed At","Confirmation Status","Evidence Reference","Confirmed By"]

def _frame(df, fields, label):
    if not isinstance(df,pd.DataFrame) or df.empty or df.columns.has_duplicates:
        raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
    missing=[c for c in fields if c not in df.columns]
    if missing: raise ValueError(f"{label} missing fields: "+", ".join(missing))
    out=df[fields].copy()
    return out

def reconcile_bank_settlement_confirmations(expected: pd.DataFrame, bank: pd.DataFrame,
                                            confirmations: pd.DataFrame | None = None,
                                            as_of=None, amount_tolerance: float = 0.01,
                                            date_tolerance_days: int = 0) -> dict:
    e=_frame(expected,EXPECTED_FIELDS,"Expected payments")
    b=_frame(bank,BANK_FIELDS,"Bank statement")
    c=None if confirmations is None or confirmations.empty else _frame(confirmations,CONFIRM_FIELDS,"Confirmations")
    for df,cols,label in [(e,["Payment ID","Transaction ID","Entity","Currency","Counterparty","Expected Status"],"Expected"),
                          (b,["Bank Reference","Payment ID","Transaction ID","Entity","Currency","Counterparty","Bank Status"],"Bank")]:
        for col in cols:
            df[col]=df[col].fillna("").astype(str).str.strip().str.upper()
            if df[col].eq("").any(): raise ValueError(f"{label}: {col} cannot be blank.")
    for col in ["Amount"]:
        e[col]=pd.to_numeric(e[col],errors="coerce"); b[col]=pd.to_numeric(b[col],errors="coerce")
    if e["Amount"].isna().any() or b["Amount"].isna().any() or not np.isfinite(e["Amount"]).all() or not np.isfinite(b["Amount"]).all():
        raise ValueError("Amounts must be finite numeric values.")
    if (e["Amount"]<=0).any() or (b["Amount"]<0).any(): raise ValueError("Expected amount must be positive and bank amount non-negative.")
    for df,col in [(e,"Value Date"),(b,"Value Date")]:
        df[col]=pd.to_datetime(df[col],errors="coerce").dt.normalize()
        if df[col].isna().any(): raise ValueError(f"{col} must contain valid dates.")
    if e["Payment ID"].duplicated().any(): raise ValueError("Expected Payment ID must be unique.")
    if e["Transaction ID"].duplicated().any(): raise ValueError("Expected Transaction ID must be unique.")
    if b["Bank Reference"].duplicated().any(): raise ValueError("Bank Reference must be unique.")
    if not e["Expected Status"].isin(["INSTRUCTED","PROCESSING","SETTLED","CANCELLED"]).all():
        raise ValueError("Unsupported Expected Status.")
    if not b["Bank Status"].isin(["BOOKED","SETTLED","PENDING","REJECTED","RETURNED","REVERSED"]).all():
        raise ValueError("Unsupported Bank Status.")
    try: tol=float(amount_tolerance); day_tol=int(date_tolerance_days)
    except (TypeError,ValueError,OverflowError) as exc: raise ValueError("Tolerances must be numeric.") from exc
    if isinstance(amount_tolerance,(bool,np.bool_)) or isinstance(date_tolerance_days,(bool,np.bool_)) or not np.isfinite(tol) or tol<0 or day_tol<0:
        raise ValueError("Tolerances must be finite and non-negative.")
    merged=e.merge(b,on=["Payment ID","Transaction ID"],how="outer",suffixes=("_Expected","_Bank"),indicator=True)
    rec=[]
    for _,x in merged.iterrows():
        if x["_merge"]=="left_only":
            status="MISSING_IN_BANK"; breaks=["No matching bank statement line"]
        elif x["_merge"]=="right_only":
            status="UNEXPECTED_BANK_LINE"; breaks=["No matching expected payment"]
        else:
            breaks=[]
            for col in ["Entity","Currency","Counterparty"]:
                if x[f"{col}_Expected"]!=x[f"{col}_Bank"]: breaks.append(col)
            if abs(float(x["Amount_Expected"])-float(x["Amount_Bank"]))>tol: breaks.append("Amount")
            date_gap=abs((x["Value Date_Expected"]-x["Value Date_Bank"]).days)
            if date_gap>day_tol: breaks.append("Value Date")
            if x["Expected Status"]=="CANCELLED" and x["Bank Status"] in {"BOOKED","SETTLED"}: breaks.append("Cancelled payment booked")
            if breaks: status="DATA_OR_AMOUNT_BREAK"
            elif x["Bank Status"] in {"PENDING"}: status="BANK_PENDING"
            elif x["Bank Status"] in {"REJECTED","RETURNED","REVERSED"}: status="BANK_EXCEPTION"
            elif x["Bank Status"] in {"BOOKED","SETTLED"}: status="MATCHED_BOOKED"
            else: status="REVIEW"
        rec.append({"Payment ID":x.get("Payment ID"),"Transaction ID":x.get("Transaction ID"),
                    "Bank Reference":x.get("Bank Reference"),"Reconciliation Status":status,
                    "Exception Detail":"; ".join(breaks),
                    "Entity":x.get("Entity_Expected",x.get("Entity_Bank")),
                    "Currency":x.get("Currency_Expected",x.get("Currency_Bank")),
                    "Counterparty":x.get("Counterparty_Expected",x.get("Counterparty_Bank")),
                    "Expected Amount":x.get("Amount_Expected"),"Bank Amount":x.get("Amount_Bank"),
                    "Expected Value Date":x.get("Value Date_Expected"),"Bank Value Date":x.get("Value Date_Bank"),
                    "Bank Status":x.get("Bank Status")})
    reconciliation=pd.DataFrame(rec)
    if c is not None:
        for col in ["Payment ID","Confirmation ID","Confirmation Status","Evidence Reference","Confirmed By"]:
            c[col]=c[col].fillna("").astype(str).str.strip()
            if c[col].eq("").any(): raise ValueError(f"Confirmation {col} cannot be blank.")
        c["Payment ID"]=c["Payment ID"].str.upper()
        c["Confirmed At"]=pd.to_datetime(c["Confirmed At"],errors="coerce")
        if c["Confirmed At"].isna().any(): raise ValueError("Confirmed At must contain valid timestamps.")
        if c["Confirmation ID"].duplicated().any(): raise ValueError("Confirmation ID must be unique.")
        if c["Payment ID"].duplicated().any(): raise ValueError("Only one current confirmation record per Payment ID is allowed.")
        if not c["Confirmation Status"].str.upper().isin(["CONFIRMED","REJECTED","PENDING"]).all():
            raise ValueError("Confirmation Status must be CONFIRMED, REJECTED or PENDING.")
        c["Confirmation Status"]=c["Confirmation Status"].str.upper()
        if not set(c["Payment ID"]).issubset(set(e["Payment ID"])):
            raise ValueError("Confirmation references an unknown Payment ID.")
        reconciliation=reconciliation.merge(c,on="Payment ID",how="left")
    else:
        reconciliation["Confirmation Status"]="NOT_RECORDED"
        reconciliation["Confirmation ID"]=None
        reconciliation["Confirmed At"]=pd.NaT
        reconciliation["Evidence Reference"]=None
        reconciliation["Confirmed By"]=None
    reconciliation["Confirmation Control"]=np.select(
        [reconciliation["Confirmation Status"].eq("CONFIRMED") & reconciliation["Reconciliation Status"].eq("MATCHED_BOOKED"),
         reconciliation["Confirmation Status"].eq("CONFIRMED") & ~reconciliation["Reconciliation Status"].eq("MATCHED_BOOKED"),
         reconciliation["Confirmation Status"].eq("REJECTED")],
        ["CONFIRMED_AND_RECONCILED","CONFIRMATION_WITH_RECONCILIATION_BREAK","CONFIRMATION_REJECTED"],default="AWAITING_CONFIRMATION")
    now=pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now()
    summary={"expected_payments":int(len(e)),"bank_lines":int(len(b)),
             "matched_booked":int(reconciliation["Reconciliation Status"].eq("MATCHED_BOOKED").sum()),
             "exceptions":int((~reconciliation["Reconciliation Status"].isin(["MATCHED_BOOKED"])).sum()),
             "confirmed_and_reconciled":int(reconciliation["Confirmation Control"].eq("CONFIRMED_AND_RECONCILED").sum()),
             "awaiting_confirmation":int(reconciliation["Confirmation Control"].eq("AWAITING_CONFIRMATION").sum()),
             "confirmation_breaks":int(reconciliation["Confirmation Control"].eq("CONFIRMATION_WITH_RECONCILIATION_BREAK").sum())}
    return {"reconciliation":reconciliation,"summary":summary,"as_of":now}

def bank_settlement_confirmation_page():
    st.title("Bank Statement Matching & Settlement Confirmation Control")
    st.caption("Three-way control across expected payment, bank statement and explicit settlement confirmation. Upload-based control only; no direct bank connectivity or movement of funds.")
    expected_sample=pd.DataFrame([{"Payment ID":"PAY-2001","Transaction ID":"TX-2001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Amount":25000.0,"Value Date":"2026-12-15","Expected Status":"SETTLED"}])
    bank_sample=pd.DataFrame([{"Bank Reference":"BNK-9001","Payment ID":"PAY-2001","Transaction ID":"TX-2001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Amount":25000.0,"Value Date":"2026-12-15","Bank Status":"SETTLED"}])
    conf_sample=pd.DataFrame([{"Payment ID":"PAY-2001","Confirmation ID":"CONF-2001","Confirmed At":"2026-12-15 10:00","Confirmation Status":"CONFIRMED","Evidence Reference":"BANK-ADVICE-9001","Confirmed By":"OPS-USER"}])
    cols=st.columns(3)
    for col,label,data,name in [(cols[0],"Expected payments",expected_sample,"ulil_expected_settlements.csv"),(cols[1],"Bank statement",bank_sample,"ulil_bank_statement.csv"),(cols[2],"Settlement confirmations",conf_sample,"ulil_settlement_confirmations.csv")]:
        col.download_button(f"Download {label} template",data.to_csv(index=False).encode(),name,"text/csv")
    u1,u2,u3=st.columns(3)
    f1=u1.file_uploader("Expected payment file",type=["csv"],key="bank_match_expected")
    f2=u2.file_uploader("Bank statement file",type=["csv"],key="bank_match_statement")
    f3=u3.file_uploader("Confirmation register (optional)",type=["csv"],key="bank_match_confirm")
    tol=st.number_input("Amount tolerance",min_value=0.0,value=0.01,step=0.01,key="bank_match_tol")
    days=st.number_input("Value-date tolerance (days)",min_value=0,value=0,step=1,key="bank_match_days")
    if st.button("RUN BANK MATCH & CONFIRMATION CONTROL",type="primary",key="run_bank_confirmation"):
        try:
            out=reconcile_bank_settlement_confirmations(pd.read_csv(f1) if f1 else expected_sample,pd.read_csv(f2) if f2 else bank_sample,pd.read_csv(f3) if f3 else conf_sample,amount_tolerance=tol,date_tolerance_days=days)
            m=out["summary"]
            k=st.columns(5)
            for col,label,key in zip(k,["Expected","Matched","Exceptions","Confirmed","Awaiting"],["expected_payments","matched_booked","exceptions","confirmed_and_reconciled","awaiting_confirmation"]): col.metric(label,m[key])
            st.dataframe(out["reconciliation"],use_container_width=True,hide_index=True)
            st.download_button("Export settlement control audit",out["reconciliation"].to_csv(index=False).encode(),"ulil_bank_settlement_confirmation_audit.csv","text/csv")
        except (ValueError,TypeError,KeyError,OverflowError) as exc: st.error(str(exc))
