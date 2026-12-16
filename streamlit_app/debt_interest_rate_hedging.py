from __future__ import annotations

import numpy as np
import pandas as pd

LOAN_FIELDS = ["Loan ID", "Borrower Entity", "Lender Entity", "Currency", "Benchmark", "Notional", "Current Benchmark Rate (%)", "Loan Margin (%)", "Loan Floor (%)", "Loan Cap (%)", "Maturity Date", "Status"]
HEDGE_FIELDS = ["Hedge ID", "Loan ID", "Instrument", "Hedge Notional", "Hedge Fixed Rate (%)", "Hedge Floating Benchmark", "Hedge Spread (%)", "Hedge Start", "Hedge End", "Hedge Direction", "Counterparty", "Approval Status"]

def _number(frame, col, errors, label):
    frame[col] = pd.to_numeric(frame[col], errors="coerce")
    bad = frame[col].isna() | ~np.isfinite(frame[col])
    if bad.any(): errors.extend([f"{label}: {col} must be finite numeric." for _ in range(int(bad.sum()))])

def analyze_debt_hedges(loans, hedges, as_of=None, shocks_bps=None):
    loans = pd.DataFrame(loans).copy()
    hedges = pd.DataFrame(hedges).copy()
    errors=[]
    for label, frame, fields in [("Loan",loans,LOAN_FIELDS),("Hedge",hedges,HEDGE_FIELDS)]:
        missing=[c for c in fields if c not in frame.columns]
        if missing: errors.append(f"{label} missing columns: {', '.join(missing)}")
    if errors: return {"detail":pd.DataFrame(),"summary":pd.DataFrame(),"exceptions":pd.DataFrame({"Exception":errors})}
    loans["Loan ID"]=loans["Loan ID"].astype(str).str.strip()
    hedges["Hedge ID"]=hedges["Hedge ID"].astype(str).str.strip()
    hedges["Loan ID"]=hedges["Loan ID"].astype(str).str.strip()
    if loans["Loan ID"].eq("").any() or loans["Loan ID"].duplicated().any(): errors.append("Loan IDs must be non-empty and unique.")
    if hedges["Hedge ID"].eq("").any() or hedges["Hedge ID"].duplicated().any(): errors.append("Hedge IDs must be non-empty and unique.")
    for c in ["Notional","Current Benchmark Rate (%)","Loan Margin (%)","Loan Floor (%)","Loan Cap (%)"]: _number(loans,c,errors,"Loan")
    for c in ["Hedge Notional","Hedge Fixed Rate (%)","Hedge Spread (%)"]: _number(hedges,c,errors,"Hedge")
    for frame,label in [(loans,"Loan"),(hedges,"Hedge")]:
        for c in (["Maturity Date"] if label=="Loan" else ["Hedge Start","Hedge End"]):
            frame[c]=pd.to_datetime(frame[c],errors="coerce")
            if frame[c].isna().any(): errors.append(f"{label}: invalid {c}.")
    if errors: return {"detail":pd.DataFrame(),"summary":pd.DataFrame(),"exceptions":pd.DataFrame({"Exception":errors})}
    as_of=pd.Timestamp(as_of or pd.Timestamp.today()).normalize()
    shocks_bps=shocks_bps or [-200,-100,0,100,200]
    known=set(loans["Loan ID"])
    if (~hedges["Loan ID"].isin(known)).any(): errors.append("Hedge references an unknown Loan ID.")
    if (loans["Notional"]<=0).any() or (hedges["Hedge Notional"]<0).any(): errors.append("Loan notional must be positive and hedge notional non-negative.")
    if (loans["Loan Floor (%)"]>loans["Loan Cap (%)"]).any(): errors.append("Loan floor cannot exceed loan cap.")
    if (hedges["Hedge Start"]>hedges["Hedge End"]).any(): errors.append("Hedge start must not be after hedge end.")
    if errors: return {"detail":pd.DataFrame(),"summary":pd.DataFrame(),"exceptions":pd.DataFrame({"Exception":errors})}
    active=hedges[(hedges["Approval Status"].astype(str).str.upper()=="APPROVED") & (hedges["Hedge Direction"].astype(str).str.upper().isin(["PAY FIXED","RECEIVE FIXED"])) & (hedges["Hedge Start"]<=as_of) & (hedges["Hedge End"]>=as_of)].copy()
    rows=[]
    for _,loan in loans.iterrows():
        linked=active[active["Loan ID"]==loan["Loan ID"]]
        valid=linked[(linked["Hedge Floating Benchmark"].astype(str).str.upper()==str(loan["Benchmark"]).upper())]
        hedge_notional=float(valid["Hedge Notional"].sum())
        capped=min(float(loan["Notional"]),hedge_notional)
        current=float(loan["Current Benchmark Rate (%)"])
        loan_rate=min(max(current+float(loan["Loan Margin (%)"]),float(loan["Loan Floor (%)"])),float(loan["Loan Cap (%)"]))
        fixed=float((valid["Hedge Fixed Rate (%)"]*valid["Hedge Notional"]).sum()/hedge_notional) if hedge_notional>0 else np.nan
        spread=float((valid["Hedge Spread (%)"]*valid["Hedge Notional"]).sum()/hedge_notional) if hedge_notional>0 else 0.0
        direction="; ".join(sorted(set(valid["Hedge Direction"].astype(str).str.upper()))) if len(valid) else "UNHEDGED"
        coverage=capped/float(loan["Notional"])
        # Pay-fixed swaps offset benchmark increases; receive-fixed offsets decreases. This is a simplified linear sensitivity.
        pay_fixed_notional=float(valid.loc[valid["Hedge Direction"].astype(str).str.upper()=="PAY FIXED","Hedge Notional"].sum())
        receive_fixed_notional=float(valid.loc[valid["Hedge Direction"].astype(str).str.upper()=="RECEIVE FIXED","Hedge Notional"].sum())
        # Cap each directional hedge bucket at the underlying loan notional to avoid over-crediting excess swaps.
        hedge_sensitivity=min(pay_fixed_notional,float(loan["Notional"]))-min(receive_fixed_notional,float(loan["Notional"]))
        for shock in shocks_bps:
            shocked_benchmark=current+float(shock)/100
            shocked_loan=min(max(shocked_benchmark+float(loan["Loan Margin (%)"]),float(loan["Loan Floor (%)"])),float(loan["Loan Cap (%)"]))
            unhedged_delta=float(loan["Notional"])*(shocked_loan-loan_rate)/100
            hedge_delta=hedge_sensitivity*float(shock)/10000
            rows.append({"Loan ID":loan["Loan ID"],"Borrower Entity":loan["Borrower Entity"],"Lender Entity":loan["Lender Entity"],"Currency":loan["Currency"],"Benchmark":loan["Benchmark"],"Scenario Shock (bps)":float(shock),"Loan Notional":float(loan["Notional"]),"Approved Active Hedge Notional":hedge_notional,"Effective Covered Notional":capped,"Coverage (%)":coverage*100,"Current Loan Rate (%)":loan_rate,"Weighted Hedge Fixed Rate (%)":fixed,"Hedge Direction":direction,"Unhedged Annual Interest Change":unhedged_delta,"Estimated Hedge Offset":hedge_delta,"Net Annual Interest Change":unhedged_delta+hedge_delta,"Maturity Date":loan["Maturity Date"],"Status":loan["Status"]})
    detail=pd.DataFrame(rows)
    summary=detail[detail["Scenario Shock (bps)"]==0].groupby(["Currency","Borrower Entity"],dropna=False).agg(**{"Loan Count":("Loan ID","nunique"),"Loan Notional":("Loan Notional","sum"),"Covered Notional":("Effective Covered Notional","sum")}).reset_index()
    summary["Coverage (%)"]=np.where(summary["Loan Notional"]>0,100*summary["Covered Notional"]/summary["Loan Notional"],np.nan)
    exceptions=[]
    for _,l in loans.iterrows():
        if l["Maturity Date"]<as_of: exceptions.append({"Loan ID":l["Loan ID"],"Exception":"Loan maturity is before analysis date."})
        if float(l["Notional"])>0:
            cov=detail[(detail["Loan ID"]==l["Loan ID"])&(detail["Scenario Shock (bps)"]==0)]["Coverage (%)"].iloc[0]
            if cov>100: exceptions.append({"Loan ID":l["Loan ID"],"Exception":"Hedge notional exceeds loan notional; excess excluded from covered notional."})
            if cov==0: exceptions.append({"Loan ID":l["Loan ID"],"Exception":"No approved, active, benchmark-matched hedge."})
    return {"detail":detail,"summary":summary,"exceptions":pd.DataFrame(exceptions,columns=["Loan ID","Exception"])}
