"""Agency MBS prepayment, pool factor, delinquency vintage and remittance analytics."""
from __future__ import annotations
import numpy as np
import pandas as pd

def psa_cpr(age_month: int, psa_speed: float=100.0) -> float:
    if isinstance(age_month,(bool,np.bool_)) or int(age_month)!=age_month or int(age_month)<0: raise ValueError("Loan age must be a non-negative whole month.")
    if isinstance(psa_speed,(bool,np.bool_)) or not np.isfinite(float(psa_speed)) or not 0 <= float(psa_speed) <= 1000: raise ValueError("PSA speed must be finite and 0–1000.")
    return min(6.0, float(age_month)*0.2) * float(psa_speed)/100.0

def cpr_to_smm(cpr_pct: float) -> float:
    if isinstance(cpr_pct,(bool,np.bool_)) or not np.isfinite(float(cpr_pct)) or not 0<=float(cpr_pct)<=100: raise ValueError("CPR must be finite and 0–100.")
    return 1-(1-float(cpr_pct)/100)**(1/12)

def project_pool(opening_upb: float, WAC_pct: float, WAM_months: int, age_months: int,
                 psa_speed: float=100.0, override_cpr_pct: float|None=None, horizon: int=360) -> pd.DataFrame:
    vals=[opening_upb,WAC_pct,WAM_months,age_months,psa_speed,horizon]
    if any(isinstance(v,(bool,np.bool_)) for v in vals): raise ValueError("Boolean inputs are not permitted.")
    if not all(np.isfinite(float(v)) for v in vals): raise ValueError("Inputs must be finite.")
    if int(WAM_months)!=WAM_months or int(age_months)!=age_months or int(horizon)!=horizon: raise ValueError("WAM, age and horizon must be whole months.")
    if opening_upb<=0 or WAC_pct<0 or WAM_months<1 or age_months<0 or not 1<=horizon<=600: raise ValueError("Invalid pool amount, rate, term, age or horizon.")
    if override_cpr_pct is not None and (isinstance(override_cpr_pct,(bool,np.bool_)) or not np.isfinite(float(override_cpr_pct)) or not 0<=float(override_cpr_pct)<=100): raise ValueError("CPR override must be finite and 0–100.")
    bal=float(opening_upb); rate=float(WAC_pct)/1200; rows=[]
    for m in range(1,min(int(horizon),int(WAM_months))+1):
        age=int(age_months)+m-1
        cpr=float(override_cpr_pct) if override_cpr_pct is not None else psa_cpr(age,psa_speed)
        smm=cpr_to_smm(cpr)
        payment=bal*rate/(1-(1+rate)**(-max(1,int(WAM_months)-m+1))) if rate>0 else bal/max(1,int(WAM_months)-m+1)
        interest=bal*rate
        scheduled=min(bal,max(0,payment-interest))
        prepay=max(0,bal-scheduled)*smm
        ending=max(0,bal-scheduled-prepay)
        rows.append({"month":m,"loan_age_months":age+1,"opening_upb":bal,"cpr_pct":cpr,"smm_pct":smm*100,
          "scheduled_principal":scheduled,"prepayment":prepay,"interest":interest,"total_principal":scheduled+prepay,
          "ending_upb":ending,"pool_factor":ending/opening_upb})
        bal=ending
    result=pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all(): raise ValueError("Pool projection produced non-finite values; review pool size and assumptions.")
    return result

def analyze_vintages(vintage: pd.DataFrame) -> pd.DataFrame:
    required=["vintage","months_on_book","original_balance","current_balance","dq30_balance","dq60_balance","dq90_balance","foreclosure_balance"]
    missing=[c for c in required if c not in vintage.columns]
    if missing: raise ValueError("Missing vintage columns: "+", ".join(missing))
    if not isinstance(vintage,pd.DataFrame) or vintage.empty: raise ValueError("Vintage input must be a non-empty DataFrame.")
    if vintage.columns.duplicated().any(): raise ValueError("Vintage input contains duplicate columns.")
    d=vintage.copy()
    if d.vintage.isna().any() or d.vintage.astype(str).str.strip().eq("").any(): raise ValueError("Vintage labels must be populated.")
    for c in required[1:]:
        if d[c].map(lambda x: isinstance(x,(bool,np.bool_))).any(): raise ValueError(f"{c} cannot contain boolean values.")
        d[c]=pd.to_numeric(d[c],errors="coerce")
    if d[required[1:]].isna().any().any() or not np.isfinite(d[required[1:]].to_numpy(dtype=float)).all(): raise ValueError("Vintage numeric fields must be finite and populated.")
    if ((d.months_on_book%1)!=0).any() or (d.months_on_book<0).any(): raise ValueError("Months on book must be non-negative whole months.")
    if (d[["original_balance","current_balance","dq30_balance","dq60_balance","dq90_balance","foreclosure_balance"]]<0).any().any(): raise ValueError("Vintage balances cannot be negative.")
    if (d.original_balance<=0).any() or (d.current_balance>d.original_balance*1.000001).any(): raise ValueError("Original balance must be positive and current balance cannot exceed original balance.")
    delinquent=d[["dq30_balance","dq60_balance","dq90_balance","foreclosure_balance"]].sum(axis=1)
    if (delinquent>d.current_balance*1.000001).any(): raise ValueError("Delinquency and foreclosure balances cannot exceed current balance.")
    d["pool_factor"]=d.current_balance/d.original_balance
    d["dq30_pct"]=d.dq30_balance/d.current_balance.replace(0,np.nan)*100
    d["dq60_pct"]=d.dq60_balance/d.current_balance.replace(0,np.nan)*100
    d["dq90_pct"]=d.dq90_balance/d.current_balance.replace(0,np.nan)*100
    d["foreclosure_pct"]=d.foreclosure_balance/d.current_balance.replace(0,np.nan)*100
    d["total_delinquency_pct"]=delinquent/d.current_balance.replace(0,np.nan)*100
    if not np.isfinite(d[["pool_factor","dq30_pct","dq60_pct","dq90_pct","foreclosure_pct","total_delinquency_pct"]].fillna(0).to_numpy(dtype=float)).all(): raise ValueError("Vintage metrics produced non-finite values.")
    return d

def reconcile_remittance(expected: pd.DataFrame, actual: pd.DataFrame, tolerance: float=0.01):
    cols=["period","principal","interest","servicing_fee","other_adjustments"]
    if not isinstance(expected,pd.DataFrame) or not isinstance(actual,pd.DataFrame): raise ValueError("Expected and actual remittances must be DataFrames.")
    if expected.columns.duplicated().any() or actual.columns.duplicated().any(): raise ValueError("Remittance inputs contain duplicate columns.")
    e=expected.copy(); a=actual.copy()
    for label,d in [("Expected",e),("Actual",a)]:
        miss=[c for c in cols if c not in d.columns]
        if miss: raise ValueError(f"{label} remittance missing columns: "+", ".join(miss))
        if d.period.isna().any() or d.period.astype(str).str.strip().eq("").any() or d.period.astype(str).duplicated().any(): raise ValueError(f"{label} period values must be nonblank and unique.")
        for c in cols[1:]:
            if d[c].map(lambda x: isinstance(x,(bool,np.bool_))).any(): raise ValueError(f"{label} {c} cannot contain boolean values.")
            d[c]=pd.to_numeric(d[c],errors="coerce")
        if d[cols[1:]].isna().any().any() or not np.isfinite(d[cols[1:]].to_numpy(dtype=float)).all(): raise ValueError(f"{label} remittance amounts must be finite numeric values.")
    if isinstance(tolerance,(bool,np.bool_)) or not np.isfinite(float(tolerance)) or tolerance<0: raise ValueError("Tolerance must be finite and non-negative.")
    merged=e.merge(a,on="period",how="outer",suffixes=("_expected","_actual"),indicator=True)
    for c in cols[1:]:
        merged[c+"_variance"]=merged[c+"_actual"].fillna(0)-merged[c+"_expected"].fillna(0)
    merged["gross_remittance_expected"]=sum(merged[c+"_expected"].fillna(0) for c in cols[1:])
    merged["gross_remittance_actual"]=sum(merged[c+"_actual"].fillna(0) for c in cols[1:])
    merged["gross_variance"]=merged.gross_remittance_actual-merged.gross_remittance_expected
    merged["status"]=np.where(merged["_merge"]!="both","MISSING PERIOD",np.where(merged.gross_variance.abs()<=tolerance,"MATCH","BREAK"))
    numeric=merged.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all(): raise ValueError("Remittance reconciliation overflowed.")
    return merged.drop(columns=["_merge"])

def sample_vintages():
    return pd.DataFrame([
      {"vintage":"2022-Q1","months_on_book":45,"original_balance":12000000,"current_balance":10500000,"dq30_balance":120000,"dq60_balance":65000,"dq90_balance":42000,"foreclosure_balance":18000},
      {"vintage":"2023-Q1","months_on_book":33,"original_balance":18000000,"current_balance":16900000,"dq30_balance":165000,"dq60_balance":72000,"dq90_balance":38000,"foreclosure_balance":9000},
      {"vintage":"2024-Q1","months_on_book":21,"original_balance":22000000,"current_balance":21400000,"dq30_balance":195000,"dq60_balance":55000,"dq90_balance":21000,"foreclosure_balance":3000},
    ])

def sample_remittance():
    expected=pd.DataFrame([{"period":"2026-10","principal":95000,"interest":52000,"servicing_fee":4500,"other_adjustments":0},
      {"period":"2026-11","principal":98000,"interest":51500,"servicing_fee":4450,"other_adjustments":-120}])
    actual=pd.DataFrame([{"period":"2026-10","principal":95000,"interest":51980,"servicing_fee":4500,"other_adjustments":0},
      {"period":"2026-11","principal":98100,"interest":51500,"servicing_fee":4450,"other_adjustments":-120}])
    return expected,actual
