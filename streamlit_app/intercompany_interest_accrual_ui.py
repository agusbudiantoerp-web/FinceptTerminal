from __future__ import annotations
import pandas as pd
import streamlit as st
from intercompany_interest_accrual import calculate_intercompany_interest, LOAN_COLUMNS, PAYMENT_COLUMNS

def intercompany_interest_accrual_page():
    st.title("Intercompany Interest Accrual & Settlement Reconciliation")
    st.caption("Loan-level interest accrual, principal roll-forward and interest-payment audit. Outputs are indicative controls, not accounting postings.")
    loan_template=pd.DataFrame([
        ["ICL-001","ENTITY-A","ENTITY-B","IDR","AGR-001","2026-01-01","2027-01-01",1000000000,8.5,"ACT/365","ACTIVE"]
    ],columns=LOAN_COLUMNS)
    payment_template=pd.DataFrame([
        ["PAY-001","ICL-001","2026-06-30","INTEREST",25000000,"BANK-REF-001"]
    ],columns=PAYMENT_COLUMNS)
    c1,c2=st.columns(2)
    with c1: st.download_button("Download loan register template",loan_template.to_csv(index=False).encode("utf-8"),"intercompany_loans_template.csv","text/csv")
    with c2: st.download_button("Download payment template",payment_template.to_csv(index=False).encode("utf-8"),"intercompany_interest_payments_template.csv","text/csv")
    left,right=st.columns(2)
    with left: loan_file=st.file_uploader("Loan register CSV",type=["csv"],key="ic_interest_loans")
    with right: payment_file=st.file_uploader("Principal and interest payments CSV",type=["csv"],key="ic_interest_payments")
    loans=pd.read_csv(loan_file) if loan_file else loan_template
    payments=pd.read_csv(payment_file) if payment_file else pd.DataFrame(columns=PAYMENT_COLUMNS)
    as_of=st.date_input("Accrual as-of date",value=pd.Timestamp.today().date(),key="ic_interest_asof")
    result=calculate_intercompany_interest(loans,payments,as_of)
    d=result["detail"]; s=result["summary"]; e=result["exceptions"]
    a,b,c,dcol=st.columns(4)
    a.metric("Loans accrued",len(d))
    b.metric("Outstanding principal",f'{d["Outstanding Principal"].sum():,.2f}' if not d.empty else "0.00")
    c.metric("Net accrued interest",f'{d["Net Accrued Interest"].sum():,.2f}' if not d.empty else "0.00")
    dcol.metric("Exceptions",len(e))
    t1,t2,t3=st.tabs(["Loan accrual detail","Entity / currency summary","Exception queue"])
    with t1:
        st.dataframe(d,use_container_width=True,hide_index=True)
        if not d.empty: st.download_button("Export accrual detail",d.to_csv(index=False).encode("utf-8"),"intercompany_interest_accrual.csv","text/csv")
    with t2:
        st.dataframe(s,use_container_width=True,hide_index=True)
        if not s.empty: st.download_button("Export funding summary",s.to_csv(index=False).encode("utf-8"),"intercompany_interest_summary.csv","text/csv")
    with t3:
        st.dataframe(e,use_container_width=True,hide_index=True)
        if not e.empty: st.download_button("Export exceptions",e.to_csv(index=False).encode("utf-8"),"intercompany_interest_exceptions.csv","text/csv")
    st.info("Method: simple interest, user-supplied annual rate, ACT/360, ACT/365 or 30/360. Principal payments reduce future accrual from payment date; interest payments reduce accrued interest. No compounding, tax determination, external bank confirmation, FX translation or ledger posting.")
