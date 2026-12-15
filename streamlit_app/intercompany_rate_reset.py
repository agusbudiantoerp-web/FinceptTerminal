from __future__ import annotations

import math
import pandas as pd

FACILITY_FIELDS = ["Facility ID","Borrower Entity","Lender Entity","Currency","Agreement Reference","Benchmark","Outstanding Principal","Margin bps","Current Benchmark %","Previous Benchmark %","Last Reset Date","Next Reset Date","Reset Frequency Days","Rate Floor %","Rate Cap %","Status"]

def analyze_intercompany_rate_resets(facilities, as_of=None):
    if not isinstance(facilities, pd.DataFrame) or facilities.empty or facilities.columns.has_duplicates:
        raise ValueError("Facility register must be a non-empty DataFrame with unique columns.")
    missing=[c for c in FACILITY_FIELDS if c not in facilities.columns]
    if missing: raise ValueError("Missing required fields: "+", ".join(missing))
    d=facilities[FACILITY_FIELDS].copy()
    text_cols=["Facility ID","Borrower Entity","Lender Entity","Currency","Agreement Reference","Benchmark","Status"]
    for c in text_cols:
        d[c]=d[c].astype("string").str.strip()
        if d[c].isna().any() or d[c].eq("").any(): raise ValueError(f"{c} cannot be blank.")
        d[c]=d[c].str.upper()
    if d["Facility ID"].duplicated().any(): raise ValueError("Facility IDs must be unique.")
    if (d["Borrower Entity"]==d["Lender Entity"]).any(): raise ValueError("Borrower and lender must be distinct entities.")
    if not d["Status"].isin({"ACTIVE","SUSPENDED","MATURED"}).all(): raise ValueError("Unsupported facility status.")
    numeric=["Outstanding Principal","Margin bps","Current Benchmark %","Previous Benchmark %","Reset Frequency Days","Rate Floor %","Rate Cap %"]
    for c in numeric:
        d[c]=pd.to_numeric(d[c],errors="coerce")
        if d[c].isna().any() or not math.isfinite(float(d[c].sum())) or not d[c].map(math.isfinite).all():
            raise ValueError(f"{c} must contain finite numeric values.")
    if (d["Outstanding Principal"]<0).any() or (d["Margin bps"]<0).any() or (d["Reset Frequency Days"]<=0).any():
        raise ValueError("Principal and margin cannot be negative; reset frequency must be positive.")
    if (d["Rate Floor %"]>d["Rate Cap %"]).any(): raise ValueError("Rate floor cannot exceed rate cap.")
    for c in ["Last Reset Date","Next Reset Date"]:
        d[c]=pd.to_datetime(d[c],errors="coerce")
        if d[c].isna().any(): raise ValueError(f"{c} must contain valid dates.")
    if (d["Next Reset Date"]<=d["Last Reset Date"]).any(): raise ValueError("Next reset must follow last reset.")
    expected=(d["Next Reset Date"]-d["Last Reset Date"]).dt.days
    if (expected!=d["Reset Frequency Days"]).any(): raise ValueError("Reset frequency must equal the days between last and next reset.")
    date=pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now().normalize()
    d["Days to Reset"]=(d["Next Reset Date"].dt.normalize()-date).dt.days
    d["Uncapped Current Rate %"]=d["Current Benchmark %"]+d["Margin bps"]/100
    d["Uncapped Previous Rate %"]=d["Previous Benchmark %"]+d["Margin bps"]/100
    d["Current All-in Rate %"]=d["Uncapped Current Rate %"].clip(lower=d["Rate Floor %"],upper=d["Rate Cap %"])
    d["Previous All-in Rate %"]=d["Uncapped Previous Rate %"].clip(lower=d["Rate Floor %"],upper=d["Rate Cap %"])
    d["Rate Change bps"]=(d["Current All-in Rate %"]-d["Previous All-in Rate %"])*100
    d["Annual Interest Run-rate"]=d["Outstanding Principal"]*d["Current All-in Rate %"]/100
    d["Annual Interest Change"]=d["Outstanding Principal"]*d["Rate Change bps"]/10000
    d["Reset Status"]=d["Days to Reset"].map(lambda x:"OVERDUE" if x<0 else "DUE" if x<=30 else "UPCOMING" if x<=90 else "SCHEDULED")
    d.loc[d["Status"]!="ACTIVE","Reset Status"]="INACTIVE"
    active=d[d["Status"]=="ACTIVE"]
    summary=active.groupby(["Currency","Benchmark"],as_index=False).agg(Facilities=("Facility ID","count"),Principal=("Outstanding Principal","sum"),Annual_Interest_Run_rate=("Annual Interest Run-rate","sum"),Annual_Interest_Change=("Annual Interest Change","sum"))
    summary=summary.rename(columns={"Annual_Interest_Run_rate":"Annual Interest Run-rate","Annual_Interest_Change":"Annual Interest Change"})
    metrics={"facility_count":len(d),"active_count":len(active),"principal":float(active["Outstanding Principal"].sum()),"annual_interest":float(active["Annual Interest Run-rate"].sum()),"annual_interest_change":float(active["Annual Interest Change"].sum()),"overdue_count":int((d["Reset Status"]=="OVERDUE").sum()),"due_30_count":int(d["Reset Status"].isin(["OVERDUE","DUE"]).sum())}
    return {"detail":d,"summary":summary,"exceptions":d[d["Reset Status"].isin(["OVERDUE","DUE"])].copy(),"metrics":metrics,"as_of":date}
