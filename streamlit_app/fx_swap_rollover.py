from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = [
    "Trade ID", "Entity", "Counterparty", "Base Currency", "Quote Currency",
    "Direction", "Base Notional", "Near Date", "Far Date", "Near Rate",
    "Far Rate", "Points Scale", "Status",
]

def analyze_fx_swap_rollovers(trades: pd.DataFrame, as_of: date | str | None = None) -> dict:
    df=trades.copy()
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing: raise ValueError("FX swap register missing columns: "+", ".join(missing))
    if df.empty: raise ValueError("FX swap register must not be empty.")
    df["Trade ID"]=df["Trade ID"].astype(str).str.strip()
    if df["Trade ID"].eq("").any() or df["Trade ID"].duplicated().any():
        raise ValueError("Trade ID must be populated and unique.")
    for c in ["Base Currency","Quote Currency","Direction","Status"]:
        df[c]=df[c].astype(str).str.strip().str.upper()
    if (df["Base Currency"].str.len()!=3).any() or (df["Quote Currency"].str.len()!=3).any():
        raise ValueError("Currency codes must be three letters.")
    if (df["Base Currency"]==df["Quote Currency"]).any():
        raise ValueError("Base and quote currencies must differ.")
    if not df["Direction"].isin(["BUY_BASE","SELL_BASE"]).all():
        raise ValueError("Direction must be BUY_BASE or SELL_BASE.")
    if not df["Status"].isin(["ACTIVE","INACTIVE","MATURED"]).all():
        raise ValueError("Status must be ACTIVE, INACTIVE or MATURED.")
    for c in ["Base Notional","Near Rate","Far Rate","Points Scale"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
        if not np.isfinite(df[c]).all(): raise ValueError(f"{c} must contain finite numeric values.")
    if (df["Base Notional"]<=0).any() or (df["Near Rate"]<=0).any() or (df["Far Rate"]<=0).any() or (df["Points Scale"]<=0).any():
        raise ValueError("Notional, near/far rates and points scale must be positive.")
    df["Near Date"]=pd.to_datetime(df["Near Date"],errors="coerce").dt.normalize()
    df["Far Date"]=pd.to_datetime(df["Far Date"],errors="coerce").dt.normalize()
    if df[["Near Date","Far Date"]].isna().any().any(): raise ValueError("Near Date and Far Date must be valid dates.")
    if (df["Far Date"]<=df["Near Date"]).any(): raise ValueError("Far Date must be after Near Date.")
    asof=pd.Timestamp(as_of if as_of is not None else pd.Timestamp.today()).normalize()
    df["Swap Points"]=df["Far Rate"]-df["Near Rate"]
    df["Swap Points (scaled)"]=df["Swap Points"]*df["Points Scale"]
    df["Swap Premium Bps"]=(df["Far Rate"]/df["Near Rate"]-1)*10000
    df["Tenor Days"]=(df["Far Date"]-df["Near Date"]).dt.days
    df["Annualized Swap Premium %"]=((df["Far Rate"]/df["Near Rate"]-1)*365/df["Tenor Days"])*100
    df["Near Quote Leg"]=df["Base Notional"]*df["Near Rate"]
    df["Far Quote Leg"]=df["Base Notional"]*df["Far Rate"]
    sign=np.where(df["Direction"].eq("BUY_BASE"),1.0,-1.0)
    df["Near Base Flow"]=sign*df["Base Notional"]
    df["Far Base Flow"]=-sign*df["Base Notional"]
    df["Near Quote Flow"]=-sign*df["Near Quote Leg"]
    df["Far Quote Flow"]=sign*df["Far Quote Leg"]
    df["Net Quote Currency Carry"]=df["Near Quote Flow"]+df["Far Quote Flow"]
    df["Days to Far Date"]=(df["Far Date"]-asof).dt.days
    df["Rollover Status"]=np.select(
        [df["Days to Far Date"]<0,df["Days to Far Date"]<=2,df["Days to Far Date"]<=7],
        ["PAST FAR DATE","DUE WITHIN 2D","DUE WITHIN 7D"],default="OPEN"
    )
    active=df[df["Status"].eq("ACTIVE")].copy()
    active["Currency Pair"]=active["Base Currency"]+"/"+active["Quote Currency"]
    summary=active.groupby(["Currency Pair","Entity"],as_index=False).agg(
        Trades=("Trade ID","count"),Base_Notional=("Base Notional","sum"),
        Net_Quote_Currency_Carry=("Net Quote Currency Carry","sum"),
        Weighted_Swap_Premium_Bps=("Swap Premium Bps",lambda x: float(np.average(x,weights=active.loc[x.index,"Base Notional"]))),
        Nearest_Far_Date=("Far Date","min")
    )
    return {"trades":active,"summary":summary,"inactive":df[~df["Status"].eq("ACTIVE")].copy(),"as_of":asof.date().isoformat()}

def fx_swap_rollover_page():
    st.title("FX SWAP ROLLOVER & FUNDING COST ANALYTICS")
    st.caption("Near/far FX swap legs, swap points, annualized carry and currency-specific rollover cash flows.")
    with st.expander("Methodology & limitations",expanded=False):
        st.markdown("Rates are quoted as quote-currency units per one base-currency unit. BUY_BASE means buy base/sell quote on the near leg and reverse on the far leg; SELL_BASE is the opposite. Net quote-currency carry is the sum of the two quote-currency leg cash flows.")
        st.warning("User-supplied trade terms only. No independent market valuation, executable bid/ask, collateral/funding valuation adjustment, settlement-calendar validation, counterparty credit limit, accounting treatment, payment instruction or trade execution.")
    sample=pd.DataFrame([
        ["SWP-001","PT Example","Bank A","USD","IDR","BUY_BASE",1000000,"2026-12-16","2027-01-15",16500.0,16540.0,1,"ACTIVE"],
        ["SWP-002","PT Example","Bank B","EUR","USD","SELL_BASE",500000,"2026-12-16","2027-03-16",1.17,1.165,10000,"ACTIVE"],
    ],columns=REQUIRED)
    st.download_button("DOWNLOAD FX SWAP TEMPLATE",sample.to_csv(index=False).encode(),"fx_swap_rollover_template.csv","text/csv")
    upload=st.file_uploader("Upload FX swap register CSV",type=["csv"],key="fx_swap_rollover")
    as_of=st.date_input("Analysis date",value=date.today(),key="fx_swap_asof")
    if upload is None:
        st.info("Upload CSV untuk menghitung swap points dan rollover exposure.")
        return
    try: result=analyze_fx_swap_rollovers(pd.read_csv(upload),as_of)
    except Exception as exc:
        st.error(f"Analisis tidak dapat dijalankan: {exc}")
        return
    df=result["trades"]
    c=st.columns(4)
    with c[0]: st.metric("ACTIVE SWAPS",f"{len(df):,}")
    with c[1]: st.metric("BASE NOTIONAL",f"{df['Base Notional'].sum():,.2f}")
    with c[2]: st.metric("AVG SWAP PREMIUM",f"{df['Swap Premium Bps'].mean():,.2f} bps" if not df.empty else "—")
    with c[3]: st.metric("DUE WITHIN 7 DAYS",f"{df['Rollover Status'].isin(['DUE WITHIN 2D','DUE WITHIN 7D']).sum():,}")
    tabs=st.tabs(["Trade Register","Currency Pair Summary","Rollover Queue","Exports"])
    with tabs[0]: st.dataframe(df,use_container_width=True,hide_index=True)
    with tabs[1]: st.dataframe(result["summary"],use_container_width=True,hide_index=True)
    with tabs[2]: st.dataframe(df[df["Rollover Status"]!="OPEN"],use_container_width=True,hide_index=True)
    with tabs[3]:
        st.download_button("EXPORT ACTIVE SWAP ANALYTICS",df.to_csv(index=False).encode(),"fx_swap_rollover_analytics.csv","text/csv")
        st.download_button("EXPORT PAIR SUMMARY",result["summary"].to_csv(index=False).encode(),"fx_swap_pair_summary.csv","text/csv")
        st.download_button("EXPORT INACTIVE TRADES",result["inactive"].to_csv(index=False).encode(),"fx_swap_inactive_trades.csv","text/csv")
