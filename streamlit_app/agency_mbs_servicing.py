"""Agency MBS pool and servicing analytics with explicit monthly transition assumptions."""
from __future__ import annotations
import numpy as np
import pandas as pd

LOAN_COLUMNS = ["loan_id", "upb", "rate", "remaining_months", "age_months", "dq30_pct", "dq60_pct", "dq90_pct", "escrow_balance"]
REQUIRED = ["loan_id", "upb", "rate", "remaining_months"]

def validate_tape(tape: pd.DataFrame) -> pd.DataFrame:
    missing=[c for c in REQUIRED if c not in tape.columns]
    if missing: raise ValueError("Missing columns: "+", ".join(missing))
    if not isinstance(tape, pd.DataFrame): raise ValueError("Mortgage tape must be a pandas DataFrame.")
    if tape.columns.duplicated().any(): raise ValueError("Mortgage tape contains duplicate columns.")
    d=tape.copy()
    if d.empty: raise ValueError("Mortgage tape cannot be empty.")
    if d.loan_id.isna().any() or d.loan_id.astype(str).str.strip().eq("").any() or d.loan_id.astype(str).duplicated().any(): raise ValueError("Loan IDs must be nonblank and unique.")
    for c in ["age_months","dq30_pct","dq60_pct","dq90_pct","escrow_balance"]:
        if c not in d: d[c]=0.0
    numeric=["upb","rate","remaining_months","age_months","dq30_pct","dq60_pct","dq90_pct","escrow_balance"]
    for c in numeric:
        if d[c].map(lambda x: isinstance(x,(bool,np.bool_))).any(): raise ValueError(f"{c} cannot contain boolean values.")
        d[c]=pd.to_numeric(d[c],errors="coerce")
        if d[c].isna().any() or not np.isfinite(d[c].to_numpy(dtype=float)).all(): raise ValueError(f"{c} must contain finite numeric values.")
    if (d.upb<=0).any() or (d.rate<0).any() or (d.remaining_months<1).any(): raise ValueError("UPB must be positive; rate non-negative; term at least one month.")
    for c in ["remaining_months","age_months"]:
        if ((d[c] % 1) != 0).any(): raise ValueError(f"{c} must contain whole months.")
    if ((d[["dq30_pct","dq60_pct","dq90_pct"]] < 0) | (d[["dq30_pct","dq60_pct","dq90_pct"]] > 100)).any().any(): raise ValueError("Delinquency percentages must be 0–100.")
    if (d[["dq30_pct","dq60_pct","dq90_pct"]].sum(axis=1)>100.000001).any(): raise ValueError("Delinquency buckets cannot exceed 100% of loan UPB.")
    if (d.escrow_balance<0).any() or (d.age_months<0).any(): raise ValueError("Escrow balance and loan age cannot be negative.")
    if not np.isfinite(float(d.upb.sum())) or not np.isfinite(float(d.escrow_balance.sum())): raise ValueError("Mortgage tape aggregates overflow.")
    return d

def run_servicing(tape: pd.DataFrame, months: int=60, cpr: float=6.0, default_annual: float=1.0,
                  recovery_pct: float=40.0, cure_30: float=35.0, roll_30_60: float=25.0,
                  roll_60_90: float=35.0, roll_90_default: float=25.0,
                  servicing_bps: float=25.0, escrow_disbursement_monthly_pct: float=1.0,
                  advance_limit_pct: float=2.0, advance_recovery_pct: float=75.0):
    d=validate_tape(tape)
    vals=[months,cpr,default_annual,recovery_pct,cure_30,roll_30_60,roll_60_90,roll_90_default,servicing_bps,escrow_disbursement_monthly_pct,advance_limit_pct,advance_recovery_pct]
    if any(isinstance(x,(bool,np.bool_)) for x in vals): raise ValueError("Boolean assumptions are not permitted.")
    if not all(np.isfinite(float(x)) for x in vals): raise ValueError("All assumptions must be finite.")
    if int(months)!=months or not 1<=months<=600: raise ValueError("Projection horizon must be a whole number from 1–600 months.")
    if not 0<=cpr<=100 or not 0<=default_annual<=100 or not 0<=recovery_pct<=100: raise ValueError("CPR, default and recovery must be 0–100.")
    if any(not 0<=x<=100 for x in [cure_30,roll_30_60,roll_60_90,roll_90_default,advance_recovery_pct]): raise ValueError("Transition and advance recovery assumptions must be 0–100.")
    if servicing_bps<0 or escrow_disbursement_monthly_pct<0 or advance_limit_pct<0: raise ValueError("Fees and limits cannot be negative.")
    # Aggregate initial performing/delinquent balances. Percentages are measured against each loan's opening UPB.
    upb=float(d.upb.sum())
    p=upb-float((d.upb*d.dq30_pct/100).sum()+(d.upb*d.dq60_pct/100).sum()+(d.upb*d.dq90_pct/100).sum())
    b30=float((d.upb*d.dq30_pct/100).sum()); b60=float((d.upb*d.dq60_pct/100).sum()); b90=float((d.upb*d.dq90_pct/100).sum())
    escrow=float(d.escrow_balance.sum())
    smm=1-(1-cpr/100)**(1/12)
    default_m=1-(1-default_annual/100)**(1/12)
    rows=[]; adv_receivable=0.0; cumulative_loss=0.0
    wac=float(np.average(d.rate,weights=d.upb))/1200
    for m in range(1,months+1):
        opening=p+b30+b60+b90
        sched=0.0
        if p>0:
            # Weighted contractual payment using pool WAC and remaining term.
            term=max(1,int(round(np.average(d.remaining_months,weights=d.upb))))
            payment=(p*wac/(1-(1+wac)**(-term))) if wac>0 else p/term
            interest=p*wac
            sched=min(p,max(0.0,payment-interest))
        else: interest=0.0
        # Delinquent balances roll once per month; transitions are percentages of opening bucket.
        cure=b30*cure_30/100
        to60=b30*roll_30_60/100
        to90=b60*roll_60_90/100
        todefault=b90*roll_90_default/100
        # Remaining 30-day balances cure/roll/continue; remaining 60-day roll/continue.
        next30=max(0,b30-cure-to60)
        next60=max(0,b60-to90)+to60
        next90=max(0,b90-todefault)+to90
        # Monthly default assumption applies to performing balance only; delinquency 90+ roll is incremental.
        perf_default=p*default_m
        defaulted=min(opening, todefault+perf_default)
        recoveries=defaulted*recovery_pct/100
        loss=defaulted-recoveries
        # Scheduled principal and prepayment are collected only from performing loans.
        scheduled=min(p,sched)
        prepay=max(0,p-scheduled)*smm
        p=max(0,p-scheduled-prepay-perf_default)
        b30,b60,b90=next30,next60,next90
        # Remove defaulted 90+ amount from the delinquency balance already rolled.
        b90=max(0,b90-todefault)
        gross_collections=interest+scheduled+prepay+recoveries
        servicing_fee=opening*servicing_bps/10000/12
        # Advances are a separate receivable, capped against opening pool; never counted as borrower collections.
        advance=min(max(0,opening*advance_limit_pct/100-adv_receivable), (b30+b60+b90)*wac if opening>0 else 0)
        adv_receivable+=advance
        advance_repaid=min(adv_receivable, advance_recovery_pct/100*(recoveries+interest))
        adv_receivable-=advance_repaid
        escrow_out=min(escrow, escrow*escrow_disbursement_monthly_pct/100)
        escrow=max(0,escrow-escrow_out)
        investor_remittance=max(0,interest-servicing_fee)
        ending=max(0,p+b30+b60+b90)
        cumulative_loss+=loss
        rows.append({"month":m,"opening_upb":opening,"performing_upb":p+scheduled+prepay+perf_default,
          "scheduled_principal":scheduled,"prepayment":prepay,"interest_collected":interest,
          "delinquent_30":b30,"delinquent_60":b60,"delinquent_90_plus":b90,
          "defaults":defaulted,"recoveries":recoveries,"credit_loss":loss,"servicing_fee":servicing_fee,
          "investor_interest_remittance":investor_remittance,"investor_principal_remittance":scheduled+prepay,
          "gross_collections":gross_collections,"servicing_advance_new":advance,
          "servicing_advance_receivable":adv_receivable,"servicing_advance_repaid":advance_repaid,
          "escrow_disbursement":escrow_out,"escrow_closing":escrow,"ending_upb":ending,
          "cumulative_credit_loss":cumulative_loss})
    cf=pd.DataFrame(rows)
    numeric=cf.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all(): raise ValueError("Servicing projection produced non-finite values; review pool size and assumptions.")
    summary={"opening_upb":upb,"ending_upb":float(cf.ending_upb.iloc[-1]),"total_defaults":float(cf.defaults.sum()),
      "total_recoveries":float(cf.recoveries.sum()),"total_credit_loss":float(cf.credit_loss.sum()),
      "total_servicing_fees":float(cf.servicing_fee.sum()),"total_investor_interest":float(cf.investor_interest_remittance.sum()),
      "total_investor_principal":float(cf.investor_principal_remittance.sum()),"ending_advance_receivable":float(cf.servicing_advance_receivable.iloc[-1]),
      "ending_escrow":float(cf.escrow_closing.iloc[-1]),"smm_pct":smm*100}
    return cf,summary

def sample_tape():
    return pd.DataFrame([
      {"loan_id":"AGY-001","upb":250000,"rate":5.75,"remaining_months":300,"age_months":60,"dq30_pct":1.5,"dq60_pct":0.5,"dq90_pct":0.2,"escrow_balance":4200},
      {"loan_id":"AGY-002","upb":325000,"rate":6.125,"remaining_months":320,"age_months":36,"dq30_pct":2.0,"dq60_pct":0.8,"dq90_pct":0.3,"escrow_balance":5100},
      {"loan_id":"AGY-003","upb":180000,"rate":5.5,"remaining_months":240,"age_months":96,"dq30_pct":0.5,"dq60_pct":0.2,"dq90_pct":0.1,"escrow_balance":2900},
    ])
