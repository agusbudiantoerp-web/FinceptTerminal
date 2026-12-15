from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED=["Record ID","Entity","Currency","Side","Carrying Value","HQLA Level","HQLA Haircut %","30D Outflow %","30D Inflow %","ASF Factor %","RSF Factor %"]
LEVELS={"LEVEL 1","LEVEL 2A","LEVEL 2B","NON-HQLA"}

def calculate_liquidity_ratios(register:pd.DataFrame,level2_cap_pct:float=40.0,level2b_cap_pct:float=15.0):
    df=register.copy()
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing: raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty: raise ValueError("Liquidity register must not be empty.")
    if df["Record ID"].astype(str).str.strip().eq("").any() or df["Record ID"].duplicated().any(): raise ValueError("Record ID must be populated and unique.")
    df["Currency"]=df["Currency"].astype(str).str.strip().str.upper()
    df["Side"]=df["Side"].astype(str).str.strip().str.upper()
    df["HQLA Level"]=df["HQLA Level"].astype(str).str.strip().str.upper()
    if df["Currency"].eq("").any(): raise ValueError("Currency is required.")
    if not df["Side"].isin(["ASSET","LIABILITY","EQUITY"]).all(): raise ValueError("Side must be ASSET, LIABILITY or EQUITY.")
    if not df["HQLA Level"].isin(LEVELS).all(): raise ValueError("HQLA Level must be LEVEL 1, LEVEL 2A, LEVEL 2B or NON-HQLA.")
    if not 0<=float(level2_cap_pct)<=100 or not 0<=float(level2b_cap_pct)<=100 or level2b_cap_pct>level2_cap_pct:
        raise ValueError("Caps must satisfy 0 <= Level 2B cap <= Level 2 cap <= 100.")
    numeric=["Carrying Value","HQLA Haircut %","30D Outflow %","30D Inflow %","ASF Factor %","RSF Factor %"]
    for col in numeric:
        df[col]=pd.to_numeric(df[col],errors="coerce")
        if not np.isfinite(df[col]).all(): raise ValueError(f"{col} must contain finite numeric values.")
        if ((df[col]<0)|(df[col]>100)).any() if col.endswith("%") else (df[col]<0).any():
            raise ValueError(f"{col} is outside its permitted range.")
    if (df["Carrying Value"]<0).any(): raise ValueError("Carrying Value cannot be negative.")
    if ((df["Side"]!="ASSET") & (df["HQLA Level"]!="NON-HQLA")).any():
        raise ValueError("Only assets may be classified as HQLA.")
    df["HQLA After Haircut"]=np.where(df["HQLA Level"]=="NON-HQLA",0.0,df["Carrying Value"]*(1-df["HQLA Haircut %"]/100))
    df["30D Gross Outflow"]=np.where(df["Side"]=="LIABILITY",df["Carrying Value"]*df["30D Outflow %"]/100,0.0)
    df["30D Gross Inflow"]=np.where(df["Side"]=="ASSET",df["Carrying Value"]*df["30D Inflow %"]/100,0.0)
    df["ASF Amount"]=np.where(df["Side"].isin(["LIABILITY","EQUITY"]),df["Carrying Value"]*df["ASF Factor %"]/100,0.0)
    df["RSF Amount"]=np.where(df["Side"]=="ASSET",df["Carrying Value"]*df["RSF Factor %"]/100,0.0)
    rows=[]
    for ccy,g in df.groupby("Currency"):
        l1=float(g.loc[g["HQLA Level"]=="LEVEL 1","HQLA After Haircut"].sum())
        l2a=float(g.loc[g["HQLA Level"]=="LEVEL 2A","HQLA After Haircut"].sum())
        l2b=float(g.loc[g["HQLA Level"]=="LEVEL 2B","HQLA After Haircut"].sum())
        # Solve caps as a fixed point because Level 2 limits are fractions of final HQLA.
        hqla=l1+l2a+l2b
        for _ in range(100):
            eligible_l2b=min(l2b,float(level2b_cap_pct)/100*hqla)
            eligible_l2=min(l2a+eligible_l2b,float(level2_cap_pct)/100*hqla)
            new=l1+eligible_l2
            if abs(new-hqla)<1e-10: break
            hqla=new
        outflow=float(g["30D Gross Outflow"].sum())
        inflow=float(g["30D Gross Inflow"].sum())
        eligible_inflow=min(inflow,0.75*outflow)
        net_outflow=max(outflow-eligible_inflow,0.0)
        asf=float(g["ASF Amount"].sum()); rsf=float(g["RSF Amount"].sum())
        rows.append({"Currency":ccy,"Level 1 HQLA":l1,"Level 2A HQLA":l2a,"Level 2B HQLA":l2b,
                     "Eligible HQLA":hqla,"Gross 30D Outflow":outflow,"Gross 30D Inflow":inflow,
                     "Eligible Inflow":eligible_inflow,"Net 30D Outflow":net_outflow,
                     "LCR %":hqla/net_outflow*100 if net_outflow>0 else np.nan,
                     "Available Stable Funding":asf,"Required Stable Funding":rsf,
                     "NSFR %":asf/rsf*100 if rsf>0 else np.nan,
                     "LCR Status":"NO NET OUTFLOW" if net_outflow==0 else ("PASS" if hqla>=net_outflow else "BELOW 100%"),
                     "NSFR Status":"NO RSF" if rsf==0 else ("PASS" if asf>=rsf else "BELOW 100%")})
    return {"detail":df,"ratios":pd.DataFrame(rows),"level2_cap_pct":float(level2_cap_pct),"level2b_cap_pct":float(level2b_cap_pct)}

def liquidity_ratios_page():
    st.title("BASEL LIQUIDITY RATIOS & HQLA CONTROL")
    st.caption("Currency-specific LCR / NSFR indicative calculation, HQLA haircuts and 30-day cash-flow controls.")
    with st.expander("Methodology & limitations",expanded=False):
        st.markdown("Upload a position-level register. LCR applies the 75% inflow cap and configurable Level 2 / Level 2B HQLA caps. NSFR applies user-supplied Available Stable Funding (ASF) and Required Stable Funding (RSF) factors.")
        st.warning("This is a management calculation using user-supplied factors and classifications, not regulatory reporting or a determination of Basel eligibility. Validate local implementation, consolidation scope, operational HQLA restrictions and supervisory rules before use.")
    cols=REQUIRED
    sample=pd.DataFrame([
        ["CASH-001","Bank A","IDR","ASSET",10000000000,"LEVEL 1",0,0,0,0,0],
        ["BOND-001","Bank A","IDR","ASSET",5000000000,"LEVEL 2A",15,0,0,0,15],
        ["LOAN-001","Bank A","IDR","ASSET",8000000000,"NON-HQLA",0,0,5,0,85],
        ["DEP-001","Bank A","IDR","LIABILITY",12000000000,"NON-HQLA",0,10,0,90,0],
        ["CAP-001","Bank A","IDR","EQUITY",2000000000,"NON-HQLA",0,0,0,100,0],
    ],columns=cols)
    st.download_button("DOWNLOAD LIQUIDITY REGISTER TEMPLATE",sample.to_csv(index=False).encode(),"basel_liquidity_register_template.csv","text/csv")
    up=st.file_uploader("Upload liquidity register CSV",type=["csv"],key="basel_liquidity_register")
    a,b=st.columns(2)
    with a: cap2=st.number_input("Level 2 total cap (%)",min_value=0.0,max_value=100.0,value=40.0,step=1.0)
    with b: cap2b=st.number_input("Level 2B cap (%)",min_value=0.0,max_value=100.0,value=15.0,step=1.0)
    if up is None:
        st.info("Upload register CSV untuk menghitung rasio. Gunakan template sebagai struktur data."); return
    try: result=calculate_liquidity_ratios(pd.read_csv(up),cap2,cap2b)
    except Exception as exc:
        st.error(f"Calculation blocked: {exc}"); return
    ratios=result["ratios"]
    st.subheader("Currency-separated liquidity ratios")
    st.dataframe(ratios,use_container_width=True,hide_index=True)
    if not ratios.empty:
        a,b=st.columns(2)
        with a: st.bar_chart(ratios.set_index("Currency")["LCR %"])
        with b: st.bar_chart(ratios.set_index("Currency")["NSFR %"])
    tabs=st.tabs(["HQLA & Cash Flows","ASF / RSF Register","Exports"])
    with tabs[0]:
        st.dataframe(result["detail"][["Record ID","Currency","Side","HQLA Level","Carrying Value","HQLA After Haircut","30D Gross Outflow","30D Gross Inflow"]],use_container_width=True,hide_index=True)
    with tabs[1]:
        st.dataframe(result["detail"][["Record ID","Currency","Side","Carrying Value","ASF Factor %","ASF Amount","RSF Factor %","RSF Amount"]],use_container_width=True,hide_index=True)
    with tabs[2]:
        st.download_button("EXPORT LCR / NSFR",ratios.to_csv(index=False).encode(),"basel_liquidity_ratios.csv","text/csv")
        st.download_button("EXPORT CALCULATION DETAIL",result["detail"].to_csv(index=False).encode(),"basel_liquidity_detail.csv","text/csv")
