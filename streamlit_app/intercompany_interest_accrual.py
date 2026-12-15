from __future__ import annotations

from datetime import date
import math
import pandas as pd

LOAN_COLUMNS = ["Loan ID","Lender Entity","Borrower Entity","Currency","Agreement Reference","Start Date","Maturity Date","Principal","Annual Rate %","Day Count Basis","Status"]
PAYMENT_COLUMNS = ["Payment ID","Loan ID","Payment Date","Payment Type","Amount","Reference"]
ALLOWED_BASIS = {"ACT/360":360,"ACT/365":365,"30/360":360}
ACTIVE = {"ACTIVE","APPROVED","OPEN"}

def _s(value):
    if value is None or pd.isna(value): return ""
    return str(value).strip()

def _num(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def _date(value):
    try:
        x=pd.to_datetime(value,errors="coerce")
        return None if pd.isna(x) else x.date()
    except Exception: return None

def _day_count(start, end, basis):
    if end <= start: return 0
    if basis == "30/360":
        d1=min(start.day,30)
        d2=min(end.day,30) if d1==30 else end.day
        return max(0,(end.year-start.year)*360+(end.month-start.month)*30+d2-d1)
    return (end-start).days

def calculate_intercompany_interest(loans, payments=None, as_of=None):
    """Accrue simple interest on actual/30-360 day-count periods; payments reduce principal from their effective date."""
    as_of = _date(as_of) or date.today()
    loans = pd.DataFrame(loans).copy()
    payments = pd.DataFrame(payments if payments is not None else []).copy()
    for c in LOAN_COLUMNS:
        if c not in loans: loans[c] = None
    for c in PAYMENT_COLUMNS:
        if c not in payments: payments[c] = None
    exceptions=[]; detail=[]
    if not payments.empty:
        payments["Payment ID normalized"]=payments["Payment ID"].map(_s)
        dup_pay=set(payments.loc[payments["Payment ID normalized"].ne("") & payments["Payment ID normalized"].duplicated(False),"Payment ID normalized"])
    else: dup_pay=set()
    if not loans.empty:
        loans["Loan ID normalized"]=loans["Loan ID"].map(_s)
        dup_loan=set(loans.loc[loans["Loan ID normalized"].ne("") & loans["Loan ID normalized"].duplicated(False),"Loan ID normalized"])
    else: dup_loan=set()
    valid_ids=set(loans.loc[~loans["Loan ID normalized"].isin(dup_loan),"Loan ID normalized"])
    accepted=[]
    for _,p in payments.iterrows():
        pid=_s(p["Payment ID"]); lid=_s(p["Loan ID"]); dt=_date(p["Payment Date"]); amount=_num(p["Amount"])
        reason=None
        if not pid: reason="MISSING_PAYMENT_ID"
        elif pid in dup_pay: reason="DUPLICATE_PAYMENT_ID"
        elif lid not in valid_ids: reason="UNKNOWN_OR_DUPLICATE_LOAN"
        elif dt is None: reason="INVALID_PAYMENT_DATE"
        elif dt>as_of: reason="FUTURE_PAYMENT"
        elif amount is None or amount<=0: reason="INVALID_PAYMENT_AMOUNT"
        elif _s(p["Payment Type"]).upper() not in {"PRINCIPAL","INTEREST"}: reason="INVALID_PAYMENT_TYPE"
        if reason: exceptions.append({"Record Type":"PAYMENT","Record ID":pid or lid,"Reason":reason})
        else: accepted.append({"Payment ID":pid,"Loan ID":lid,"Payment Date":dt,"Payment Type":_s(p["Payment Type"]).upper(),"Amount":amount,"Reference":_s(p["Reference"])})
    paydf=pd.DataFrame(accepted)
    for _,loan in loans.iterrows():
        lid=_s(loan["Loan ID"]); lender=_s(loan["Lender Entity"]); borrower=_s(loan["Borrower Entity"])
        start=_date(loan["Start Date"]); maturity=_date(loan["Maturity Date"])
        principal=_num(loan["Principal"]); rate=_num(loan["Annual Rate %"])
        basis=_s(loan["Day Count Basis"]).upper(); status=_s(loan["Status"]).upper()
        reason=None
        if not lid: reason="MISSING_LOAN_ID"
        elif lid in dup_loan: reason="DUPLICATE_LOAN_ID"
        elif not lender or not borrower or lender==borrower: reason="INVALID_LEGAL_ENTITY_PAIR"
        elif not _s(loan["Currency"]): reason="MISSING_CURRENCY"
        elif not _s(loan["Agreement Reference"]): reason="MISSING_AGREEMENT_REFERENCE"
        elif start is None or maturity is None or maturity<=start: reason="INVALID_TENOR"
        elif start>as_of: reason="FUTURE_LOAN_START"
        elif principal is None or principal<=0: reason="INVALID_PRINCIPAL"
        elif rate is None or rate<0 or rate>100: reason="INVALID_ANNUAL_RATE"
        elif basis not in ALLOWED_BASIS: reason="UNSUPPORTED_DAY_COUNT_BASIS"
        elif status not in ACTIVE: reason="INACTIVE_LOAN"
        if reason:
            exceptions.append({"Record Type":"LOAN","Record ID":lid,"Reason":reason}); continue
        lp=paydf[paydf["Loan ID"]==lid].sort_values(["Payment Date","Payment ID"]) if not paydf.empty else pd.DataFrame()
        outstanding=principal; accrued=0.0; cursor=start; principal_paid=0.0; interest_paid=0.0
        events=[]
        if not lp.empty:
            for _,p in lp.iterrows(): events.append((p["Payment Date"],p["Payment Type"],p["Amount"],p["Payment ID"]))
        events.append((as_of,"ACCRUE_TO_AS_OF",0.0,""))
        for dt,kind,amount,pid in events:
            effective=min(dt,maturity)
            if effective>cursor and outstanding>0:
                days=_day_count(cursor,effective,basis)
                accrued += outstanding*(rate/100)*days/ALLOWED_BASIS[basis]
                cursor=effective
            if kind=="PRINCIPAL":
                if amount>outstanding+0.01:
                    exceptions.append({"Record Type":"PAYMENT","Record ID":pid,"Reason":"PRINCIPAL_PAYMENT_EXCEEDS_OUTSTANDING"})
                    continue
                outstanding=max(0.0,outstanding-amount); principal_paid+=amount
            elif kind=="INTEREST":
                if amount>accrued+0.01:
                    exceptions.append({"Record Type":"PAYMENT","Record ID":pid,"Reason":"INTEREST_PAYMENT_EXCEEDS_ACCRUED"})
                    continue
                accrued=max(0.0,accrued-amount); interest_paid+=amount
        accrual_end=min(as_of,maturity)
        days=_day_count(start,accrual_end,basis)
        detail.append({"Loan ID":lid,"Lender Entity":lender,"Borrower Entity":borrower,"Currency":_s(loan["Currency"]).upper(),"Agreement Reference":_s(loan["Agreement Reference"]),"Start Date":start,"Maturity Date":maturity,"As Of":as_of,"Day Count Basis":basis,"Days Accrued":days,"Original Principal":principal,"Principal Repaid":principal_paid,"Outstanding Principal":outstanding,"Annual Rate %":rate,"Gross Accrued Interest":accrued+interest_paid,"Interest Paid":interest_paid,"Net Accrued Interest":accrued,"Status":"MATURED" if as_of>=maturity else "ACTIVE"})
    detail_df=pd.DataFrame(detail)
    if detail_df.empty: summary=pd.DataFrame()
    else:
        summary=detail_df.groupby(["Lender Entity","Borrower Entity","Currency"],as_index=False).agg(Loan Count=("Loan ID","count"),Outstanding Principal=("Outstanding Principal","sum"),Net Accrued Interest=("Net Accrued Interest","sum"),Interest Paid=("Interest Paid","sum"))
    return {"detail":detail_df,"summary":summary,"exceptions":pd.DataFrame(exceptions),"as_of":as_of}
