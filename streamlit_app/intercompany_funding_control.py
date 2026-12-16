from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

LOAN_FIELDS = ["Loan ID","Lender Entity","Borrower Entity","Currency","Agreement Reference","Start Date","Maturity Date","Principal","Annual Rate %","Benchmark","Benchmark Rate %","Arm's Length Low %","Arm's Length High %","Legal Approval","Tax Approval","Treasury Approval","Status"]
PAYMENT_FIELDS = ["Payment ID","Loan ID","Payment Date","Principal Repaid","Evidence Reference"]

def analyze_intercompany_funding(loans: pd.DataFrame, payments: pd.DataFrame | None = None, as_of=None) -> dict:
    """Analyze explicit intercompany loan contracts, principal repayments and indicative pricing controls."""
    if not isinstance(loans,pd.DataFrame) or loans.empty or loans.columns.has_duplicates:
        raise ValueError("Loan register must be a non-empty DataFrame with unique columns.")
    missing=[c for c in LOAN_FIELDS if c not in loans.columns]
    if missing: raise ValueError("Loan register missing required fields: "+", ".join(missing))
    l=loans[LOAN_FIELDS].copy()
    text_cols=["Loan ID","Lender Entity","Borrower Entity","Currency","Agreement Reference","Benchmark","Status"]
    for c in text_cols:
        l[c]=l[c].astype("string").str.strip()
        if l[c].isna().any() or l[c].eq("").any(): raise ValueError(f"{c} cannot be blank.")
        l[c]=l[c].str.upper()
    if l["Loan ID"].duplicated().any(): raise ValueError("Loan IDs must be unique.")
    if (l["Lender Entity"]==l["Borrower Entity"]).any(): raise ValueError("Lender and borrower must be distinct legal entities.")
    if not l["Status"].isin({"ACTIVE","REPAID","SUSPENDED","CANCELLED"}).all(): raise ValueError("Unsupported loan status.")
    for c in ["Legal Approval","Tax Approval","Treasury Approval"]:
        raw=l[c].map(lambda x: str(x).strip().upper() if not isinstance(x,(bool,np.bool_)) else ("TRUE" if x else "FALSE"))
        mapped=raw.map({"TRUE":True,"FALSE":False,"YES":True,"NO":False,"1":True,"0":False})
        if mapped.isna().any(): raise ValueError(f"{c} must contain explicit TRUE/FALSE or YES/NO values.")
        l[c]=mapped.astype(bool)
    numeric=["Principal","Annual Rate %","Benchmark Rate %","Arm's Length Low %","Arm's Length High %"]
    for c in numeric:
        l[c]=pd.to_numeric(l[c],errors="coerce")
        if l[c].isna().any() or not np.isfinite(l[c].to_numpy(float)).all(): raise ValueError(f"{c} must contain finite numeric values.")
    if (l[["Principal"]] < 0).any().any(): raise ValueError("Principal cannot be negative.")
    if ((l[["Annual Rate %","Benchmark Rate %","Arm's Length Low %","Arm's Length High %"]] < 0).any().any()): raise ValueError("Rates and pricing bounds cannot be negative.")
    if (l["Arm's Length Low %"]>l["Arm's Length High %"]).any(): raise ValueError("Arm's-length lower bound cannot exceed upper bound.")
    l["Start Date"]=pd.to_datetime(l["Start Date"],errors="coerce")
    l["Maturity Date"]=pd.to_datetime(l["Maturity Date"],errors="coerce")
    if l[["Start Date","Maturity Date"]].isna().any().any(): raise ValueError("Loan start and maturity dates must be valid.")
    if (l["Maturity Date"]<l["Start Date"]).any(): raise ValueError("Loan maturity date cannot precede the start date.")
    date=pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now().normalize()
    if (l["Start Date"].dt.normalize()>date).any(): raise ValueError("As-of date cannot precede a loan start date.")
    p=pd.DataFrame(columns=PAYMENT_FIELDS)
    if payments is not None and not payments.empty:
        if not isinstance(payments,pd.DataFrame) or payments.columns.has_duplicates: raise ValueError("Payment register must have unique columns.")
        missing=[c for c in PAYMENT_FIELDS if c not in payments.columns]
        if missing: raise ValueError("Payment register missing required fields: "+", ".join(missing))
        p=payments[PAYMENT_FIELDS].copy()
        for c in ["Payment ID","Loan ID","Evidence Reference"]:
            p[c]=p[c].astype("string").str.strip()
            if p[c].isna().any() or p[c].eq("").any(): raise ValueError(f"Payment {c} cannot be blank.")
        p["Payment ID"]=p["Payment ID"].str.upper(); p["Loan ID"]=p["Loan ID"].str.upper()
        if p["Payment ID"].duplicated().any(): raise ValueError("Payment IDs must be unique.")
        if not p["Loan ID"].isin(l["Loan ID"]).all(): raise ValueError("Payment references an unknown loan.")
        p["Payment Date"]=pd.to_datetime(p["Payment Date"],errors="coerce")
        p["Principal Repaid"]=pd.to_numeric(p["Principal Repaid"],errors="coerce")
        if p[["Payment Date","Principal Repaid"]].isna().any().any() or not np.isfinite(p["Principal Repaid"].to_numpy(float)).all(): raise ValueError("Payment dates and amounts must be valid finite values.")
        if (p["Principal Repaid"]<=0).any(): raise ValueError("Principal repayments must be positive.")
        if (p["Payment Date"].dt.normalize()>date).any(): raise ValueError("Future-dated principal repayments cannot be included in the as-of position.")
        if (p["Payment Date"].dt.normalize()<l.set_index("Loan ID").loc[p["Loan ID"],"Start Date"].reset_index(drop=True).dt.normalize()).any(): raise ValueError("Repayment cannot precede loan start date.")
        p=p.sort_values(["Loan ID","Payment Date","Payment ID"],kind="stable")
    payment_groups={k:g for k,g in p.groupby("Loan ID")} if not p.empty else {}
    rows=[]; payment_audit=[]
    for _,loan in l.iterrows():
        loan_id=loan["Loan ID"]; principal=float(loan["Principal"]); accrued=0.0
        cursor=loan["Start Date"].normalize()
        end=min(date,loan["Maturity Date"].normalize())
        if loan["Status"] in {"SUSPENDED","CANCELLED"}: end=cursor
        for _,pay in payment_groups.get(loan_id,pd.DataFrame(columns=PAYMENT_FIELDS)).iterrows():
            pay_date=pay["Payment Date"].normalize()
            if pay_date>end: continue
            days=max(0,(pay_date-cursor).days)
            accrued += principal*(float(loan["Annual Rate %"])/100)*days/365
            amount=float(pay["Principal Repaid"])
            if amount>principal+0.005: raise ValueError(f"Loan {loan_id}: principal repayments exceed outstanding principal.")
            principal=max(0.0,principal-amount)
            payment_audit.append({"Loan ID":loan_id,"Payment ID":pay["Payment ID"],"Payment Date":pay_date,"Principal Repaid":amount,"Outstanding After Payment":principal,"Evidence Reference":pay["Evidence Reference"]})
            cursor=pay_date
        days=max(0,(end-cursor).days)
        if loan["Status"] not in {"SUSPENDED","CANCELLED"}: accrued += principal*(float(loan["Annual Rate %"])/100)*days/365
        approved=bool(loan["Legal Approval"] and loan["Tax Approval"] and loan["Treasury Approval"] and loan["Agreement Reference"])
        rate=float(loan["Annual Rate %"]); low=float(loan["Arm's Length Low %"]); high=float(loan["Arm's Length High %"])
        pricing="WITHIN USER RANGE" if low<=rate<=high else "OUTSIDE USER RANGE"
        rows.append({"Loan ID":loan_id,"Lender Entity":loan["Lender Entity"],"Borrower Entity":loan["Borrower Entity"],"Currency":loan["Currency"],"Agreement Reference":loan["Agreement Reference"],"Status":loan["Status"],"Original Principal":float(loan["Principal"]),"Principal Repaid":float(loan["Principal"])-principal,"Outstanding Principal":principal,"Annual Rate %":rate,"Benchmark":loan["Benchmark"],"Benchmark Rate %":float(loan["Benchmark Rate %"]),"Spread vs Benchmark (bps)":(rate-float(loan["Benchmark Rate %"]))*100,"Arm's Length Low %":low,"Arm's Length High %":high,"Pricing Status":pricing,"Accrued Interest (ACT/365)":accrued,"Maturity Date":loan["Maturity Date"],"Days to Maturity":(loan["Maturity Date"].normalize()-date).days,"Approval Status":"APPROVED" if approved else "BLOCKED - APPROVAL/EVIDENCE","Control Status":"REVIEW" if pricing!="WITHIN USER RANGE" or not approved else "PASS"})
    detail=pd.DataFrame(rows)
    summary=detail.groupby(["Lender Entity","Borrower Entity","Currency"],as_index=False).agg(**{"Loans":("Loan ID","count"),"Outstanding Principal":("Outstanding Principal","sum"),"Accrued Interest":("Accrued Interest (ACT/365)","sum"),"Pricing Exceptions":("Pricing Status",lambda x:int(x.ne("WITHIN USER RANGE").sum())),"Approval Blocks":("Approval Status",lambda x:int(x.ne("APPROVED").sum()))})
    return {"loans":detail,"summary":summary,"payments":pd.DataFrame(payment_audit,columns=["Loan ID","Payment ID","Payment Date","Principal Repaid","Outstanding After Payment","Evidence Reference"]),"as_of":date}

def intercompany_funding_page():
    st.title("INTERCOMPANY FUNDING & TRANSFER PRICING CONTROL")
    st.caption("Contract-linked intercompany loan register, principal repayment roll-forward, ACT/365 interest estimate and user-supplied arm's-length range checks. Analysis only.")
    sample=pd.DataFrame([{"Loan ID":"ICL-001","Lender Entity":"HOLDCO","Borrower Entity":"OPCO-1","Currency":"IDR","Agreement Reference":"ICL-AGR-001","Start Date":"2026-01-01","Maturity Date":"2027-12-31","Principal":10000000000,"Annual Rate %":8.5,"Benchmark":"JIBOR / USER INPUT","Benchmark Rate %":6.0,"Arm's Length Low %":7.0,"Arm's Length High %":10.0,"Legal Approval":"YES","Tax Approval":"YES","Treasury Approval":"YES","Status":"ACTIVE"}])
    pay_sample=pd.DataFrame([{"Payment ID":"PAY-001","Loan ID":"ICL-001","Payment Date":"2026-06-30","Principal Repaid":500000000,"Evidence Reference":"BANK-REF-001"}])
    with st.expander("Download input templates"):
        st.download_button("Loan register template",sample.to_csv(index=False),"intercompany_loan_register.csv","text/csv")
        st.download_button("Principal repayment template",pay_sample.iloc[0:0].to_csv(index=False),"intercompany_principal_repayments.csv","text/csv")
    lf=st.file_uploader("Intercompany loan register CSV",type=["csv"],key="icf_loans")
    pf=st.file_uploader("Principal repayments CSV (optional)",type=["csv"],key="icf_payments")
    loans=pd.read_csv(lf) if lf else sample
    payments=pd.read_csv(pf) if pf else None
    st.subheader("Contract and pricing register"); st.dataframe(loans,use_container_width=True,hide_index=True)
    as_of=st.date_input("Analysis as-of date",value=pd.Timestamp.now().date(),key="icf_asof")
    if st.button("RUN INTERCOMPANY FUNDING CONTROL",type="primary",use_container_width=True):
        try: st.session_state["icf_result"]=analyze_intercompany_funding(loans,payments,as_of)
        except Exception as exc: st.error(f"{type(exc).__name__}: {exc}")
    result=st.session_state.get("icf_result")
    if result:
        d=result["loans"]; c=st.columns(4)
        c[0].metric("Outstanding principal",f"{d['Outstanding Principal'].sum():,.2f}")
        c[1].metric("Accrued interest ACT/365",f"{d['Accrued Interest (ACT/365)'].sum():,.2f}")
        c[2].metric("Pricing exceptions",int(d["Pricing Status"].ne("WITHIN USER RANGE").sum()))
        c[3].metric("Approval blocks",int(d["Approval Status"].ne("APPROVED").sum()))
        st.subheader("Loan-level exposure and pricing controls"); st.dataframe(d,use_container_width=True,hide_index=True)
        st.subheader("Legal-entity funding matrix"); st.dataframe(result["summary"],use_container_width=True,hide_index=True)
        st.subheader("Principal repayment audit"); st.dataframe(result["payments"],use_container_width=True,hide_index=True)
        for key,name in [("loans","intercompany_loan_control.csv"),("summary","intercompany_funding_matrix.csv"),("payments","intercompany_repayment_audit.csv")]:
            st.download_button("EXPORT "+key.upper(),result[key].to_csv(index=False).encode(),name,"text/csv",key="icf_export_"+key)
    st.caption("Important: benchmark rates, arm's-length bounds, approvals and evidence are user-supplied. ACT/365 interest is a simple estimate without compounding, withholding tax, FX translation, day-count contract conventions, legal netting or tax-law validation. No loan booking, payment, cash transfer or accounting entry is executed.")
