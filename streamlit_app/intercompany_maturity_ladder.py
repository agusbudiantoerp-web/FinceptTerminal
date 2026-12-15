from __future__ import annotations
from datetime import date
import math
import pandas as pd

COLUMNS=["Facility ID","Borrower Entity","Lender / Counterparty","Currency","Facility Type","Agreement Reference","Maturity Date","Outstanding Principal","Committed Limit","Status"]

def _text(v):
    if v is None or pd.isna(v): return ""
    return str(v).strip()
def _date(v):
    try:
        x=pd.to_datetime(v,errors="coerce")
        return None if pd.isna(x) else x.date()
    except Exception: return None
def _num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def build_intercompany_maturity_ladder(facilities,as_of=None,warning_days=90,critical_days=30):
    as_of=_date(as_of) or date.today()
    df=pd.DataFrame(facilities).copy()
    for c in COLUMNS:
        if c not in df: df[c]=None
    ids=df["Facility ID"].map(_text)
    duplicates=set(ids[ids.ne("") & ids.duplicated(False)])
    detail=[]; exceptions=[]
    for _,r in df.iterrows():
        fid=_text(r["Facility ID"]); borrower=_text(r["Borrower Entity"]); lender=_text(r["Lender / Counterparty"])
        currency=_text(r["Currency"]).upper(); maturity=_date(r["Maturity Date"])
        principal=_num(r["Outstanding Principal"]); limit=_num(r["Committed Limit"])
        status=_text(r["Status"]).upper(); reason=None
        if not fid: reason="MISSING_FACILITY_ID"
        elif fid in duplicates: reason="DUPLICATE_FACILITY_ID"
        elif not borrower or not lender or borrower==lender: reason="INVALID_ENTITY_PAIR"
        elif not currency: reason="MISSING_CURRENCY"
        elif not _text(r["Agreement Reference"]): reason="MISSING_AGREEMENT_REFERENCE"
        elif maturity is None: reason="INVALID_MATURITY_DATE"
        elif principal is None or principal<0: reason="INVALID_OUTSTANDING_PRINCIPAL"
        elif limit is None or limit<0 or limit+0.01<principal: reason="INVALID_COMMITTED_LIMIT"
        elif status not in {"ACTIVE","APPROVED","OPEN","MATURED"}: reason="INVALID_FACILITY_STATUS"
        if reason:
            exceptions.append({"Facility ID":fid,"Reason":reason}); continue
        days=(maturity-as_of).days
        bucket=("OVERDUE" if days<0 else "0-30 DAYS" if days<=30 else "31-90 DAYS" if days<=90 else "91-180 DAYS" if days<=180 else "181-365 DAYS" if days<=365 else ">365 DAYS")
        utilization=principal/limit if limit>0 else (0.0 if principal==0 else None)
        risk=("OVERDUE" if days<0 else "CRITICAL" if days<=critical_days else "WARNING" if days<=warning_days else "NORMAL")
        detail.append({"Facility ID":fid,"Borrower Entity":borrower,"Lender / Counterparty":lender,"Currency":currency,"Facility Type":_text(r["Facility Type"]),"Agreement Reference":_text(r["Agreement Reference"]),"Maturity Date":maturity,"Days to Maturity":days,"Maturity Bucket":bucket,"Outstanding Principal":principal,"Committed Limit":limit,"Utilization %":utilization*100 if utilization is not None else None,"Risk Status":risk})
    d=pd.DataFrame(detail)
    if d.empty:
        buckets=pd.DataFrame(columns=["Currency","Maturity Bucket","Facility Count","Outstanding Principal"])
        counterparties=pd.DataFrame(columns=["Currency","Lender / Counterparty","Facility Count","Outstanding Principal"])
        entities=pd.DataFrame(columns=["Currency","Borrower Entity","Facility Count","Outstanding Principal"])
        metrics={"facility_count":0,"outstanding":0.0,"overdue":0.0,"due_30":0.0,"due_90":0.0,"weighted_days":None}
    else:
        buckets=d.groupby(["Currency","Maturity Bucket"],as_index=False).agg({"Facility ID":"count","Outstanding Principal":"sum"}).rename(columns={"Facility ID":"Facility Count"})
        counterparties=d.groupby(["Currency","Lender / Counterparty"],as_index=False).agg({"Facility ID":"count","Outstanding Principal":"sum"}).rename(columns={"Facility ID":"Facility Count"}).sort_values("Outstanding Principal",ascending=False)
        entities=d.groupby(["Currency","Borrower Entity"],as_index=False).agg({"Facility ID":"count","Outstanding Principal":"sum"}).rename(columns={"Facility ID":"Facility Count"}).sort_values("Outstanding Principal",ascending=False)
        total=d["Outstanding Principal"].sum()
        metrics={"facility_count":len(d),"outstanding":float(total),"overdue":float(d.loc[d["Days to Maturity"]<0,"Outstanding Principal"].sum()),"due_30":float(d.loc[d["Days to Maturity"].between(0,30),"Outstanding Principal"].sum()),"due_90":float(d.loc[d["Days to Maturity"].between(0,90),"Outstanding Principal"].sum()),"weighted_days":float((d["Days to Maturity"].clip(lower=0)*d["Outstanding Principal"]).sum()/total) if total>0 else None}
    return {"detail":d,"buckets":buckets,"counterparties":counterparties,"entities":entities,"exceptions":pd.DataFrame(exceptions),"metrics":metrics,"as_of":as_of}
