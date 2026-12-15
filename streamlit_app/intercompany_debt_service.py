from __future__ import annotations
import math
import pandas as pd

FIELDS=["Facility ID","Borrower Entity","Lender Entity","Currency","Agreement Reference","As-of Date","Maturity Date","Next Payment Date","Opening Principal","Annual Rate %","Payment Frequency Months","Amortization Type","Day Count Basis","Status"]

def build_intercompany_debt_service(facilities):
    if not isinstance(facilities,pd.DataFrame) or facilities.empty or facilities.columns.has_duplicates:
        raise ValueError("Facility register must be a non-empty DataFrame with unique columns.")
    missing=[c for c in FIELDS if c not in facilities.columns]
    if missing: raise ValueError("Missing required fields: "+", ".join(missing))
    d=facilities[FIELDS].copy()
    for c in ["Facility ID","Borrower Entity","Lender Entity","Currency","Agreement Reference","Amortization Type","Day Count Basis","Status"]:
        d[c]=d[c].astype("string").str.strip()
        if d[c].isna().any() or d[c].eq("").any(): raise ValueError(f"{c} cannot be blank.")
        d[c]=d[c].str.upper()
    if d["Facility ID"].duplicated().any(): raise ValueError("Facility IDs must be unique.")
    if (d["Borrower Entity"]==d["Lender Entity"]).any(): raise ValueError("Borrower and lender must be distinct entities.")
    if not d["Amortization Type"].isin({"BULLET","EQUAL_PRINCIPAL"}).all(): raise ValueError("Amortization Type must be BULLET or EQUAL_PRINCIPAL.")
    if not d["Day Count Basis"].isin({"ACT/360","ACT/365"}).all(): raise ValueError("Day Count Basis must be ACT/360 or ACT/365.")
    if not d["Status"].isin({"ACTIVE","SUSPENDED","MATURED"}).all(): raise ValueError("Unsupported facility status.")
    for c in ["Opening Principal","Annual Rate %","Payment Frequency Months"]:
        d[c]=pd.to_numeric(d[c],errors="coerce")
        if d[c].isna().any() or not d[c].map(lambda x: math.isfinite(float(x))).all(): raise ValueError(f"{c} must be finite numeric values.")
    if (d["Opening Principal"]<=0).any() or (d["Annual Rate %"]<0).any(): raise ValueError("Opening principal must be positive and rate cannot be negative.")
    if not d["Payment Frequency Months"].isin([1,3,6,12]).all(): raise ValueError("Payment frequency must be 1, 3, 6 or 12 months.")
    for c in ["As-of Date","Maturity Date","Next Payment Date"]:
        d[c]=pd.to_datetime(d[c],errors="coerce").dt.normalize()
        if d[c].isna().any(): raise ValueError(f"{c} must contain valid dates.")
    if (d["Maturity Date"]<=d["As-of Date"]).any(): raise ValueError("Maturity Date must follow As-of Date.")
    if (d["Next Payment Date"]<=d["As-of Date"]).any() or (d["Next Payment Date"]>d["Maturity Date"]).any(): raise ValueError("Next Payment Date must be after as-of and on or before maturity.")
    schedule=[]
    for _,f in d.iterrows():
        if f["Status"]!="ACTIVE": continue
        dates=[]; due=f["Next Payment Date"]
        while due<f["Maturity Date"]:
            dates.append(due)
            due=due+pd.DateOffset(months=int(f["Payment Frequency Months"]))
            if len(dates)>600: raise ValueError(f"Facility {f['Facility ID']} creates an excessive schedule.")
        if not dates or dates[-1]!=f["Maturity Date"]: dates.append(f["Maturity Date"])
        n=len(dates); original=float(f["Opening Principal"]); balance=original
        previous=f["As-of Date"]; basis=360 if f["Day Count Basis"]=="ACT/360" else 365
        equal_amount=original/n
        for i,pay_date in enumerate(dates):
            days=(pay_date-previous).days
            interest=balance*(float(f["Annual Rate %"])/100)*days/basis
            principal=balance if f["Amortization Type"]=="BULLET" and i==n-1 else 0.0 if f["Amortization Type"]=="BULLET" else min(balance,equal_amount) if i==n-1 else equal_amount
            closing=max(0.0,balance-principal)
            schedule.append({"Facility ID":f["Facility ID"],"Borrower Entity":f["Borrower Entity"],"Lender Entity":f["Lender Entity"],"Currency":f["Currency"],"Agreement Reference":f["Agreement Reference"],"Payment Date":pay_date,"Period Days":days,"Opening Principal":balance,"Principal Due":principal,"Interest Due":interest,"Total Debt Service":principal+interest,"Closing Principal":closing,"Payment Number":i+1,"Payment Count":n,"Amortization Type":f["Amortization Type"],"Day Count Basis":f["Day Count Basis"]})
            balance=closing; previous=pay_date
    detail=pd.DataFrame(schedule)
    if detail.empty:
        detail=pd.DataFrame(columns=["Facility ID","Borrower Entity","Lender Entity","Currency","Agreement Reference","Payment Date","Period Days","Opening Principal","Principal Due","Interest Due","Total Debt Service","Closing Principal","Payment Number","Payment Count","Amortization Type","Day Count Basis"])
    summary=detail.groupby(["Currency","Borrower Entity","Lender Entity"],as_index=False).agg(Installments=("Payment Date","count"),Principal_Due=("Principal Due","sum"),Interest_Due=("Interest Due","sum"),Total_Debt_Service=("Total Debt Service","sum"),Peak_Installment=("Total Debt Service","max"))
    summary=summary.rename(columns={"Principal_Due":"Principal Due","Interest_Due":"Interest Due","Total_Debt_Service":"Total Debt Service","Peak_Installment":"Peak Installment"})
    metrics={"facilities":int((d["Status"]=="ACTIVE").sum()),"installments":len(detail),"principal_due":float(detail["Principal Due"].sum()) if not detail.empty else 0.0,"interest_due":float(detail["Interest Due"].sum()) if not detail.empty else 0.0,"debt_service":float(detail["Total Debt Service"].sum()) if not detail.empty else 0.0}
    return {"detail":detail,"summary":summary,"metrics":metrics,"facility_register":d}
