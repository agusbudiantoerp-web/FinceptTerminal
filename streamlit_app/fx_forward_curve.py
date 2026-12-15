from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = [
    "Quote ID", "Base Currency", "Quote Currency", "Spot Date", "Maturity Date",
    "Spot Rate", "Forward Points", "Points Scale", "Base Rate %", "Quote Rate %",
    "Day Count", "Status",
]

def analyze_fx_forwards(quotes: pd.DataFrame, as_of: date | str | None = None) -> dict:
    q=quotes.copy()
    missing=[c for c in REQUIRED if c not in q.columns]
    if missing: raise ValueError("FX forward register missing columns: "+", ".join(missing))
    if q.empty: raise ValueError("FX forward register must not be empty.")
    q["Quote ID"]=q["Quote ID"].astype(str).str.strip()
    if q["Quote ID"].eq("").any() or q["Quote ID"].duplicated().any():
        raise ValueError("Quote ID must be populated and unique.")
    for c in ["Base Currency","Quote Currency","Status","Day Count"]:
        q[c]=q[c].astype(str).str.strip().str.upper()
    if (q["Base Currency"].str.len()!=3).any() or (q["Quote Currency"].str.len()!=3).any():
        raise ValueError("Currencies must be three-letter ISO-style codes.")
    if (q["Base Currency"]==q["Quote Currency"]).any():
        raise ValueError("Base and quote currencies must differ.")
    if not q["Status"].isin(["ACTIVE","INACTIVE","EXPIRED"]).all():
        raise ValueError("Status must be ACTIVE, INACTIVE or EXPIRED.")
    if not q["Day Count"].isin(["ACT/360","ACT/365"]).all():
        raise ValueError("Day Count must be ACT/360 or ACT/365.")
    for c in ["Spot Rate","Forward Points","Points Scale","Base Rate %","Quote Rate %"]:
        q[c]=pd.to_numeric(q[c],errors="coerce")
        if not np.isfinite(q[c]).all(): raise ValueError(f"{c} must contain finite numeric values.")
    if (q["Spot Rate"]<=0).any() or (q["Points Scale"]<=0).any():
        raise ValueError("Spot Rate and Points Scale must be positive.")
    if (q[["Base Rate %","Quote Rate %"]]<-100).any().any():
        raise ValueError("Interest rates cannot be below -100%.")
    q["Spot Date"]=pd.to_datetime(q["Spot Date"],errors="coerce").dt.normalize()
    q["Maturity Date"]=pd.to_datetime(q["Maturity Date"],errors="coerce").dt.normalize()
    if q[["Spot Date","Maturity Date"]].isna().any().any():
        raise ValueError("Spot Date and Maturity Date must be valid dates.")
    if (q["Maturity Date"]<=q["Spot Date"]).any():
        raise ValueError("Maturity Date must be after Spot Date.")
    asof=pd.Timestamp(as_of if as_of is not None else pd.Timestamp.today()).normalize()
    q["Tenor Days"]=(q["Maturity Date"]-q["Spot Date"]).dt.days
    q["Days to Maturity"]=(q["Maturity Date"]-asof).dt.days
    q["Year Fraction"]=q["Tenor Days"]/np.where(q["Day Count"].eq("ACT/360"),360.0,365.0)
    q["Outright Forward"]=q["Spot Rate"]+q["Forward Points"]/q["Points Scale"]
    if (q["Outright Forward"]<=0).any() or not np.isfinite(q["Outright Forward"]).all():
        raise ValueError("Outright forward must be finite and positive.")
    base=q["Base Rate %"]/100
    quote=q["Quote Rate %"]/100
    denom=1+base*q["Year Fraction"]
    numer=1+quote*q["Year Fraction"]
    if (denom<=0).any() or (numer<=0).any():
        raise ValueError("Interest-rate discount factors must be positive.")
    q["CIP Implied Forward"]=q["Spot Rate"]*numer/denom
    q["Market Forward Premium %"]=(q["Outright Forward"]/q["Spot Rate"]-1)*100
    q["Annualized Forward Premium %"]=q["Market Forward Premium %"]/q["Year Fraction"]
    q["CIP Implied Premium %"]=(q["CIP Implied Forward"]/q["Spot Rate"]-1)*100
    q["CIP Basis (bps)"]=(q["Outright Forward"]/q["CIP Implied Forward"]-1)*10000
    q["Forward Points Premium (bps)"]=((q["Outright Forward"]/q["Spot Rate"])-1)*10000
    q["Maturity Status"]=np.select([q["Days to Maturity"]<0,q["Days to Maturity"]<=7,q["Days to Maturity"]<=30],
                                    ["PAST MATURITY","DUE WITHIN 7D","DUE WITHIN 30D"],default="OPEN")
    active=q[q["Status"].eq("ACTIVE")].copy()
    curve=active.sort_values(["Base Currency","Quote Currency","Maturity Date"]).reset_index(drop=True)
    curve["Pair"]=curve["Base Currency"]+"/"+curve["Quote Currency"]
    summary=curve.groupby("Pair",as_index=False).agg(
        Quotes=("Quote ID","count"),Average_Spot=("Spot Rate","mean"),
        Average_Forward_Premium_Bps=("Forward Points Premium (bps)","mean"),
        Average_CIP_Basis_Bps=("CIP Basis (bps)","mean"),
        Nearest_Maturity=("Maturity Date","min"),Total_Quoted_Notional_Proxy=("Spot Rate","count")
    )
    summary=summary.drop(columns=["Total_Quoted_Notional_Proxy"])
    return {"quotes":curve,"summary":summary,"as_of":asof.date().isoformat(),
            "inactive":q[~q["Status"].eq("ACTIVE")].copy()}

def fx_forward_page():
    st.title("FX FORWARD CURVE & COVERED INTEREST PARITY ANALYTICS")
    st.caption("Forward points, outright rates, annualized carry and covered-interest-parity basis by currency pair.")
    with st.expander("Methodology & limitations",expanded=False):
        st.markdown("Convention: spot is quote-currency units per one base-currency unit. Outright = spot + forward points / points scale. CIP-implied forward = spot × (1 + quote rate × year fraction) / (1 + base rate × year fraction).")
        st.warning("User-supplied quotes and rates only. No executable dealing prices, collateral/funding adjustments, cross-currency basis curve calibration, settlement calendars, holiday conventions, bid/ask side, credit limits or trade execution. The CIP residual is indicative, not an arbitrage signal.")
    sample=pd.DataFrame([
        ["FX-001","USD","IDR","2026-12-16","2027-03-16",16500.0,120.0,10000,4.0,6.0,"ACT/360","ACTIVE"],
        ["FX-002","EUR","USD","2026-12-16","2027-06-16",1.17,-15.0,10000,2.5,3.5,"ACT/365","ACTIVE"],
    ],columns=REQUIRED)
    st.download_button("DOWNLOAD FX FORWARD TEMPLATE",sample.to_csv(index=False).encode(),"fx_forward_curve_template.csv","text/csv")
    upload=st.file_uploader("Upload FX forward quotes CSV",type=["csv"],key="fx_forward_quotes")
    as_of=st.date_input("Analysis date",value=date.today(),key="fx_forward_asof")
    if upload is None:
        st.info("Upload CSV untuk menghitung forward curve dan CIP basis.")
        return
    try: result=analyze_fx_forwards(pd.read_csv(upload),as_of)
    except Exception as exc:
        st.error(f"Analisis tidak dapat dijalankan: {exc}")
        return
    q=result["quotes"]
    c=st.columns(4)
    with c[0]: st.metric("ACTIVE QUOTES",f"{len(q):,}")
    with c[1]: st.metric("CURRENCY PAIRS",f"{q[['Base Currency','Quote Currency']].drop_duplicates().shape[0]:,}")
    with c[2]: st.metric("AVG FORWARD PREMIUM",f"{q['Forward Points Premium (bps)'].mean():,.2f} bps" if not q.empty else "—")
    with c[3]: st.metric("AVG CIP BASIS",f"{q['CIP Basis (bps)'].mean():,.2f} bps" if not q.empty else "—")
    tabs=st.tabs(["Forward Curve","Pair Summary","Inactive / Expired","Export"])
    with tabs[0]:
        st.dataframe(q,use_container_width=True,hide_index=True)
        if not q.empty:
            chart=q.copy()
            chart["Tenor"]=chart["Maturity Date"].dt.strftime("%Y-%m-%d")
            st.line_chart(chart.pivot_table(index="Tenor",columns="Pair",values="Outright Forward",aggfunc="last"))
    with tabs[1]: st.dataframe(result["summary"],use_container_width=True,hide_index=True)
    with tabs[2]: st.dataframe(result["inactive"],use_container_width=True,hide_index=True)
    with tabs[3]:
        st.download_button("EXPORT FORWARD ANALYTICS",q.to_csv(index=False).encode(),"fx_forward_analytics.csv","text/csv")
        st.download_button("EXPORT PAIR SUMMARY",result["summary"].to_csv(index=False).encode(),"fx_forward_pair_summary.csv","text/csv")
