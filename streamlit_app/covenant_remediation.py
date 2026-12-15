from __future__ import annotations
import numpy as np
import pandas as pd

CASE_FIELDS=["Case ID","Facility ID","Covenant ID","Breach Date","Original Cure Deadline","Severity","Responsible Owner","Case Status"]
ACTION_FIELDS=["Action ID","Case ID","Action Date","Action Type","Description","Cost","Status","Evidence Reference"]
WAIVER_FIELDS=["Waiver ID","Case ID","Request Date","Requested Extension Days","Decision Date","Decision","Approved Extension Days","Approver","Conditions","Evidence Reference"]

def _frame(data, fields, label, optional=None):
    optional=optional or set()
    if not isinstance(data,pd.DataFrame): raise ValueError(f"{label} must be a DataFrame.")
    if data.empty: return pd.DataFrame(columns=fields)
    if data.columns.duplicated().any(): raise ValueError(f"{label} contains duplicate columns.")
    missing=[x for x in fields if x not in data.columns]
    if missing: raise ValueError(f"{label} missing columns: {', '.join(missing)}")
    out=data[fields].copy()
    for col in fields:
        if col not in optional and (out[col].isna().any() or out[col].astype(str).str.strip().eq("").any()):
            raise ValueError(f"{label}: {col} cannot be blank.")
    return out

def build_covenant_remediation_register(cases,facilities,actions=None,waivers=None,as_of=None):
    c=_frame(cases,CASE_FIELDS,"Cases")
    f=_frame(facilities,["Facility ID","Entity","Currency"],"Facilities")
    a=_frame(actions if actions is not None else pd.DataFrame(columns=ACTION_FIELDS),ACTION_FIELDS,"Actions",{"Description","Cost","Evidence Reference"})
    w=_frame(waivers if waivers is not None else pd.DataFrame(columns=WAIVER_FIELDS),WAIVER_FIELDS,"Waivers",{"Decision Date","Approved Extension Days","Approver","Conditions","Evidence Reference"})
    if c.empty: raise ValueError("At least one covenant case is required.")
    for frame, cols in [(c, ["Case ID", "Facility ID"]), (f, ["Facility ID"]), (a, ["Action ID", "Case ID"]), (w, ["Waiver ID", "Case ID"])]:
        for col in cols:
            if col in frame.columns: frame[col] = frame[col].astype(str).str.strip()
    if c["Case ID"].astype(str).duplicated().any(): raise ValueError("Case ID must be unique.")
    if f["Facility ID"].astype(str).duplicated().any(): raise ValueError("Facility ID must be unique.")
    if not c["Facility ID"].astype(str).isin(f["Facility ID"].astype(str)).all(): raise ValueError("Case references an unknown facility.")
    if a["Action ID"].astype(str).duplicated().any(): raise ValueError("Action ID must be unique.")
    if w["Waiver ID"].astype(str).duplicated().any(): raise ValueError("Waiver ID must be unique.")
    ids=set(c["Case ID"].astype(str))
    if not a.empty and not a["Case ID"].astype(str).isin(ids).all(): raise ValueError("Action references an unknown case.")
    if not w.empty and not w["Case ID"].astype(str).isin(ids).all(): raise ValueError("Waiver references an unknown case.")
    c["Breach Date"]=pd.to_datetime(c["Breach Date"],errors="raise").dt.normalize()
    c["Original Cure Deadline"]=pd.to_datetime(c["Original Cure Deadline"],errors="raise").dt.normalize()
    if (c["Original Cure Deadline"]<c["Breach Date"]).any(): raise ValueError("Original Cure Deadline cannot precede Breach Date.")
    if not c["Severity"].astype(str).str.upper().isin(["LOW","MEDIUM","HIGH","CRITICAL"]).all(): raise ValueError("Severity must be LOW, MEDIUM, HIGH or CRITICAL.")
    if not c["Case Status"].astype(str).str.upper().isin(["OPEN","UNDER_REVIEW","CLOSED"]).all(): raise ValueError("Case Status must be OPEN, UNDER_REVIEW or CLOSED.")
    if not a.empty:
        a["Action Date"]=pd.to_datetime(a["Action Date"],errors="raise").dt.normalize()
        a["Cost"]=pd.to_numeric(a["Cost"].replace("",0),errors="raise").fillna(0)
        if (~np.isfinite(a["Cost"])).any() or (a["Cost"]<0).any(): raise ValueError("Action Cost must be finite and non-negative.")
        if not a["Action Type"].astype(str).str.upper().isin(["CURE","REMEDIATION","MITIGATION","MONITORING","OTHER"]).all(): raise ValueError("Unsupported Action Type.")
        if not a["Status"].astype(str).str.upper().isin(["PLANNED","IN_PROGRESS","COMPLETED","VERIFIED","CANCELLED"]).all(): raise ValueError("Unsupported Action Status.")
    if not w.empty:
        w["Request Date"]=pd.to_datetime(w["Request Date"],errors="raise").dt.normalize()
        w["Decision Date"]=pd.to_datetime(w["Decision Date"],errors="coerce").dt.normalize()
        w["Requested Extension Days"]=pd.to_numeric(w["Requested Extension Days"],errors="raise")
        w["Approved Extension Days"]=pd.to_numeric(w["Approved Extension Days"].replace("",0),errors="raise").fillna(0)
        for col in ["Requested Extension Days","Approved Extension Days"]:
            if (~np.isfinite(w[col])).any() or (w[col]<0).any(): raise ValueError(f"{col} must be finite and non-negative.")
        if (w["Approved Extension Days"]>w["Requested Extension Days"]).any(): raise ValueError("Approved extension cannot exceed requested extension.")
        if not w["Decision"].astype(str).str.upper().isin(["PENDING","APPROVED","REJECTED","WITHDRAWN"]).all(): raise ValueError("Unsupported waiver decision.")
        ok=w["Decision"].astype(str).str.upper().eq("APPROVED")
        if w.loc[ok,"Decision Date"].isna().any() or w.loc[ok,"Approver"].isna().any() or w.loc[ok,"Approver"].astype(str).str.strip().eq("").any(): raise ValueError("Approved waivers require a Decision Date and Approver.")
        if (w.loc[ok,"Approved Extension Days"]<=0).any(): raise ValueError("Approved waivers require a positive approved extension.")
    ref=pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    approved=w[w["Decision"].astype(str).str.upper().eq("APPROVED")].copy()
    ext_map,waiver_map={},{}
    if not approved.empty:
        approved=approved.sort_values(["Decision Date","Request Date","Waiver ID"]).drop_duplicates("Case ID",keep="last")
        ext_map=approved.set_index(approved["Case ID"].astype(str))["Approved Extension Days"].to_dict()
        waiver_map=approved.set_index(approved["Case ID"].astype(str))["Waiver ID"].to_dict()
    pending=set(w.loc[w["Decision"].astype(str).str.upper().eq("PENDING"),"Case ID"].astype(str)) if not w.empty else set()
    verified=a[a["Status"].astype(str).str.upper().eq("VERIFIED")] if not a.empty else a
    cured=set(verified["Case ID"].astype(str)) if not verified.empty else set()
    dates=verified.groupby(verified["Case ID"].astype(str))["Action Date"].max().to_dict() if not verified.empty else {}
    c["Case ID"]=c["Case ID"].astype(str)
    c["Approved Extension Days"]=c["Case ID"].map(ext_map).fillna(0).astype(int)
    c["Effective Cure Deadline"]=c["Original Cure Deadline"]+pd.to_timedelta(c["Approved Extension Days"],unit="D")
    c["Days to Deadline"]=(c["Effective Cure Deadline"]-ref).dt.days
    c["Verified Cure Date"]=c["Case ID"].map(dates)
    c["Pending Waiver"]=c["Case ID"].isin(pending)
    c["Approved Waiver ID"]=c["Case ID"].map(waiver_map).fillna("")
    c["Verified Cure"]=c["Case ID"].isin(cured)
    c["Closure Integrity"]=np.where(c["Case Status"].astype(str).str.upper().eq("CLOSED")&~c["Verified Cure"],"CLOSED WITHOUT VERIFIED CURE","OK")
    c["Remediation Status"]=np.select([c["Verified Cure"],c["Pending Waiver"],c["Days to Deadline"]<0,c["Days to Deadline"]<=7],["CURE VERIFIED","WAIVER PENDING","OVERDUE","DUE WITHIN 7 DAYS"],default="OPEN - WITHIN CURE PERIOD")
    c=c.merge(f,on="Facility ID",how="left",validate="many_to_one")
    if not a.empty:
        active=a[a["Status"].astype(str).str.upper().ne("CANCELLED")]
        stats=active.groupby(active["Case ID"].astype(str)).agg(Action_Count=("Action ID","count"),Action_Cost=("Cost","sum")).reset_index()
        c=c.merge(stats,on="Case ID",how="left")
    else: c["Action_Count"],c["Action_Cost"]=0,0.0
    c["Action_Count"]=c["Action_Count"].fillna(0).astype(int); c["Action_Cost"]=c["Action_Cost"].fillna(0.0); c["As Of Date"]=ref
    summary=c.groupby(["Currency","Remediation Status","Severity"],as_index=False).agg(Cases=("Case ID","count"),Action_Cost=("Action_Cost","sum"),Overdue_Cases=("Days to Deadline",lambda x:int((x<0).sum())))
    exceptions=c[(c["Remediation Status"].isin(["OVERDUE","DUE WITHIN 7 DAYS"]))|(c["Closure Integrity"]!="OK")].copy()
    return {"case_register":c.sort_values(["Days to Deadline","Severity"],ascending=[True,False]),"actions":a.sort_values(["Case ID","Action Date"]) if not a.empty else a,"waivers":w.sort_values(["Case ID","Request Date"]) if not w.empty else w,"summary":summary,"exceptions":exceptions}
