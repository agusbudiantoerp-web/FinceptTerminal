from __future__ import annotations
from datetime import date
import numpy as np
import pandas as pd

POSITION_REQUIRED=["Position ID","Entity","Business Unit","Currency","Side","Balance","Current Rate %","Next Repricing Date","Maturity Date","Rate Type","Benchmark","Status"]
SHOCK_REQUIRED=["Currency","Scenario","Shock Bps"]
BUCKETS=[(0,1,"Overnight"),(1,31,"1–30D"),(31,91,"31–90D"),(91,181,"91–180D"),(181,366,"181–365D"),(366,10**9,">365D")]

def analyze_repricing_gap(positions:pd.DataFrame,shocks:pd.DataFrame,as_of:date|str|None=None,horizon_days:int=365):
    p=positions.copy(); s=shocks.copy(); exceptions=[]
    for label,frame,required in [("positions",p,POSITION_REQUIRED),("shocks",s,SHOCK_REQUIRED)]:
        missing=[x for x in required if x not in frame.columns]
        if missing: raise ValueError(f"{label}: missing required columns: {', '.join(missing)}")
    if p.empty or s.empty: raise ValueError("Position register and currency shock scenarios must not be empty.")
    asof=pd.Timestamp(as_of if as_of is not None else pd.Timestamp.today()).normalize()
    if not 1<=int(horizon_days)<=3650: raise ValueError("horizon_days must be between 1 and 3650.")
    if p["Position ID"].astype(str).str.strip().eq("").any() or p["Position ID"].duplicated().any(): raise ValueError("Position ID must be populated and unique.")
    if s[["Currency","Scenario"]].astype(str).apply(lambda x:x.str.strip().eq("")).any().any(): raise ValueError("Shock Currency and Scenario must be populated.")
    if s.duplicated(["Currency","Scenario"]).any(): raise ValueError("Currency/Scenario shock keys must be unique.")
    for col in ["Currency"]: p[col]=p[col].astype(str).str.strip().str.upper(); s[col]=s[col].astype(str).str.strip().str.upper()
    for col in ["Side","Rate Type","Status"]: p[col]=p[col].astype(str).str.strip().str.upper()
    s["Scenario"]=s["Scenario"].astype(str).str.strip()
    if p["Currency"].eq("").any() or s["Currency"].eq("").any(): raise ValueError("Currency is required.")
    if not p["Side"].isin(["ASSET","LIABILITY"]).all(): raise ValueError("Side must be ASSET or LIABILITY.")
    if not p["Rate Type"].isin(["FIXED","FLOATING"]).all(): raise ValueError("Rate Type must be FIXED or FLOATING.")
    if not p["Status"].isin(["ACTIVE","INACTIVE","MATURED"]).all(): raise ValueError("Status must be ACTIVE, INACTIVE or MATURED.")
    for col in ["Balance","Current Rate %"]:
        p[col]=pd.to_numeric(p[col],errors="coerce")
        if not np.isfinite(p[col]).all(): raise ValueError(f"{col} must contain finite numeric values.")
    s["Shock Bps"]=pd.to_numeric(s["Shock Bps"],errors="coerce")
    if not np.isfinite(s["Shock Bps"]).all(): raise ValueError("Shock Bps must contain finite numeric values.")
    if (p["Balance"]<0).any(): raise ValueError("Balance cannot be negative.")
    for col in ["Next Repricing Date","Maturity Date"]: p[col]=pd.to_datetime(p[col],errors="coerce").dt.normalize()
    if p[["Next Repricing Date","Maturity Date"]].isna().any().any(): raise ValueError("Repricing and maturity dates must be valid.")
    if (p["Maturity Date"]<p["Next Repricing Date"]).any(): raise ValueError("Maturity Date cannot precede Next Repricing Date.")
    if (p["Next Repricing Date"]<asof).any(): exceptions.append({"Type":"REPRICING DATE IN PAST","Count":int((p["Next Repricing Date"]<asof).sum())})
    missing_ccy=sorted(set(p["Currency"])-set(s["Currency"]))
    if missing_ccy: exceptions.append({"Type":"NO SHOCK CURVE FOR CURRENCY","Count":len(missing_ccy),"Reference":", ".join(missing_ccy)})
    active=p[p["Status"].eq("ACTIVE")].copy()
    active["Days to Repricing"]=(active["Next Repricing Date"]-asof).dt.days.clip(lower=0)
    active["Gap Bucket"]=active["Days to Repricing"].map(lambda d:next((name for lo,hi,name in BUCKETS if lo<=d<hi),">365D"))
    active["Signed Balance"]=np.where(active["Side"].eq("ASSET"),active["Balance"],-active["Balance"])
    gap=active.groupby(["Currency","Gap Bucket","Side"],as_index=False)["Balance"].sum()
    if not gap.empty:
        wide=gap.pivot_table(index=["Currency","Gap Bucket"],columns="Side",values="Balance",aggfunc="sum",fill_value=0).reset_index()
        for side in ["ASSET","LIABILITY"]:
            if side not in wide: wide[side]=0.0
        wide["Repricing Gap"]=wide["ASSET"]-wide["LIABILITY"]
        wide["Gap Bucket"]=pd.Categorical(wide["Gap Bucket"],categories=[x[2] for x in BUCKETS],ordered=True)
        wide=wide.sort_values(["Currency","Gap Bucket"]).reset_index(drop=True)
        wide["Cumulative Gap"]=wide.groupby("Currency",observed=True)["Repricing Gap"].cumsum()
    else: wide=pd.DataFrame(columns=["Currency","Gap Bucket","ASSET","LIABILITY","Repricing Gap","Cumulative Gap"])
    horizon_end=asof+pd.Timedelta(days=int(horizon_days)); rows=[]
    for shock in s.itertuples(index=False):
        subset=active[active["Currency"].eq(shock.Currency)].copy()
        if subset.empty: continue
        effective=subset["Next Repricing Date"].where(subset["Next Repricing Date"]>=asof,asof)
        end=subset["Maturity Date"].where(subset["Maturity Date"]<horizon_end,horizon_end)
        days=(end-effective).dt.days.clip(lower=0)
        days=days.where((effective<horizon_end)&(subset["Maturity Date"]>asof),0)
        sign=np.where(subset["Side"].eq("ASSET"),1.0,-1.0)
        bps=float(getattr(shock,"Shock_Bps"))
        impact=subset["Balance"].to_numpy()*(bps/10000.0)*days.to_numpy()/365.0*sign
        rows.append({"Currency":shock.Currency,"Scenario":shock.Scenario,"Shock Bps":bps,"Horizon Days":int(horizon_days),
                     "NII Impact":float(np.sum(impact)),"Positions Repriced":int((days>0).sum()),"Exposure Days":int(days.sum())})
    sensitivity=pd.DataFrame(rows)
    summary=active.groupby(["Currency","Side"],as_index=False).agg(Positions=("Position ID","count"),Balance=("Balance","sum"))
    return {"positions":active,"gap":wide,"sensitivity":sensitivity,"summary":summary,"exceptions":pd.DataFrame(exceptions),"as_of":asof.date().isoformat(),"horizon_days":int(horizon_days)}

def repricing_gap_page():
    import streamlit as st
    st.title("ASSET–LIABILITY REPRICING GAP & NII SENSITIVITY")
    st.caption("Repricing ladder, cumulative gap and currency-specific parallel rate-shock analysis.")
    with st.expander("Data model & assumptions",expanded=False):
        st.markdown("Upload active balance-sheet positions and a shock table keyed by currency/scenario. Assets contribute positive NII sensitivity; liabilities contribute negative sensitivity. The supplied shock applies from the next repricing date through the earlier of maturity or the analysis horizon.")
        st.warning("Simplified static-balance sensitivity; excludes behavioral deposits, prepayments, basis risk, optionality, curve-shape changes, compounding, taxes and accounting treatment. Not a regulatory IRRBB measurement.")
    pc=["Position ID","Entity","Business Unit","Currency","Side","Balance","Current Rate %","Next Repricing Date","Maturity Date","Rate Type","Benchmark","Status"]
    sc=["Currency","Scenario","Shock Bps"]
    sample=pd.DataFrame([["LN-001","PT Example","Corporate","IDR","ASSET",10000000000,8.5,"2027-01-15","2029-01-15","FLOATING","JIBOR","ACTIVE"],["DEP-001","PT Example","Retail","IDR","LIABILITY",7000000000,4.0,"2027-02-01","2028-02-01","FLOATING","BI7DRR","ACTIVE"]],columns=pc)
    st.download_button("DOWNLOAD POSITION TEMPLATE",sample.to_csv(index=False).encode(),"repricing_positions_template.csv","text/csv")
    shock_sample=pd.DataFrame([["IDR","UP_100",100],["IDR","DOWN_100",-100]],columns=sc)
    st.download_button("DOWNLOAD SHOCK TEMPLATE",shock_sample.to_csv(index=False).encode(),"repricing_shocks_template.csv","text/csv")
    a,b=st.columns(2)
    with a: pu=st.file_uploader("Upload position register CSV",type=["csv"],key="repricing_positions_upload")
    with b: su=st.file_uploader("Upload currency shock scenarios CSV",type=["csv"],key="repricing_shocks_upload")
    a,b=st.columns(2)
    with a: asof=st.date_input("As-of date",value=date.today(),key="repricing_asof")
    with b: horizon=st.number_input("NII horizon (days)",min_value=1,max_value=3650,value=365,key="repricing_horizon")
    if pu is None or su is None: st.info("Upload kedua file CSV untuk menjalankan analisis."); return
    try: result=analyze_repricing_gap(pd.read_csv(pu),pd.read_csv(su),asof,int(horizon))
    except Exception as exc: st.error(f"Analisis tidak dapat dijalankan: {exc}"); return
    active=result["positions"]
    k=st.columns(4)
    with k[0]: st.metric("ACTIVE POSITIONS",f"{len(active):,}")
    with k[1]: st.metric("CURRENCY SILOS",f"{active['Currency'].nunique():,}")
    with k[2]: st.metric("ASSET BALANCE",f"{active.loc[active['Side'].eq('ASSET'),'Balance'].sum():,.2f}")
    with k[3]: st.metric("LIABILITY BALANCE",f"{active.loc[active['Side'].eq('LIABILITY'),'Balance'].sum():,.2f}")
    tabs=st.tabs(["Repricing Gap","NII Sensitivity","Position Register","Exceptions"])
    with tabs[0]:
        st.dataframe(result["gap"],use_container_width=True,hide_index=True)
        st.download_button("EXPORT REPRICING GAP",result["gap"].to_csv(index=False).encode(),"repricing_gap.csv","text/csv")
    with tabs[1]:
        st.dataframe(result["sensitivity"],use_container_width=True,hide_index=True)
        if not result["sensitivity"].empty: st.bar_chart(result["sensitivity"].set_index(["Currency","Scenario"])["NII Impact"])
        st.download_button("EXPORT NII SENSITIVITY",result["sensitivity"].to_csv(index=False).encode(),"nii_sensitivity.csv","text/csv")
    with tabs[2]:
        st.dataframe(active,use_container_width=True,hide_index=True)
        st.download_button("EXPORT ACTIVE POSITIONS",active.to_csv(index=False).encode(),"repricing_active_positions.csv","text/csv")
    with tabs[3]: st.dataframe(result["exceptions"],use_container_width=True,hide_index=True)
