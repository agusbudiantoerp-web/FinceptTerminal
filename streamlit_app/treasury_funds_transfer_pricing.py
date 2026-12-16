from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st

CURVE_FIELDS = ["Curve ID","Currency","Min Tenor Days","Max Tenor Days","Base Rate (%)","Liquidity Premium (%)","Credit Spread (%)","Capital Charge (%)","Reserve Cost (%)"]
POSITION_FIELDS = ["Position ID","Entity","Business Unit","Cost Center","Currency","Side","Balance","Customer Rate (%)","Tenor Days","Effective Date","Maturity Date","Status"]

def calculate_funds_transfer_pricing(curves: pd.DataFrame, positions: pd.DataFrame, as_of=None) -> dict:
    for frame, fields, label in [(curves,CURVE_FIELDS,"FTP curves"),(positions,POSITION_FIELDS,"Positions")]:
        if not isinstance(frame,pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
        missing=[x for x in fields if x not in frame.columns]
        if missing: raise ValueError(f"{label} missing required fields: "+", ".join(missing))
    c,p=curves[CURVE_FIELDS].copy(),positions[POSITION_FIELDS].copy()
    for col in ["Curve ID","Currency"]:
        c[col]=c[col].astype(str).str.strip().str.upper()
        if c[col].eq("").any(): raise ValueError(f"FTP curves: {col} cannot be blank.")
    if c["Curve ID"].duplicated().any(): raise ValueError("Curve IDs must be unique.")
    for col in ["Min Tenor Days","Max Tenor Days","Base Rate (%)","Liquidity Premium (%)","Credit Spread (%)","Capital Charge (%)","Reserve Cost (%)"]:
        c[col]=pd.to_numeric(c[col],errors="coerce")
        if c[col].isna().any() or not np.isfinite(c[col].to_numpy(float)).all(): raise ValueError(f"{col} must contain finite numeric values.")
    if (c["Min Tenor Days"]<0).any() or (c["Max Tenor Days"]<=c["Min Tenor Days"]).any(): raise ValueError("FTP tenor bands must satisfy 0 <= minimum tenor < maximum tenor.")
    addons=["Liquidity Premium (%)","Credit Spread (%)","Capital Charge (%)","Reserve Cost (%)"]
    if (c[addons]<0).any().any(): raise ValueError("FTP add-on components cannot be negative.")
    c=c.sort_values(["Currency","Min Tenor Days"]).reset_index(drop=True)
    for currency,g in c.groupby("Currency"):
        if (g["Min Tenor Days"].iloc[1:].to_numpy(float)<g["Max Tenor Days"].iloc[:-1].to_numpy(float)).any(): raise ValueError(f"Overlapping FTP tenor bands for {currency}.")
    for col in ["Position ID","Entity","Business Unit","Cost Center","Currency","Side","Status"]:
        p[col]=p[col].astype(str).str.strip()
        if p[col].eq("").any(): raise ValueError(f"Positions: {col} cannot be blank.")
    p["Position ID"]=p["Position ID"].str.upper(); p["Currency"]=p["Currency"].str.upper()
    p["Side"]=p["Side"].str.upper(); p["Status"]=p["Status"].str.upper()
    if p["Position ID"].duplicated().any(): raise ValueError("Position IDs must be unique.")
    if not p["Side"].isin({"ASSET","LIABILITY"}).all(): raise ValueError("Side must be ASSET or LIABILITY.")
    if not p["Status"].isin({"ACTIVE","INACTIVE","MATURED","CLOSED"}).all(): raise ValueError("Position Status must be ACTIVE, INACTIVE, MATURED or CLOSED.")
    for col in ["Balance","Customer Rate (%)","Tenor Days"]:
        p[col]=pd.to_numeric(p[col],errors="coerce")
        if p[col].isna().any() or not np.isfinite(p[col].to_numpy(float)).all(): raise ValueError(f"{col} must contain finite numeric values.")
    if (p["Balance"]<0).any() or (p["Tenor Days"]<=0).any(): raise ValueError("Position balances cannot be negative and tenor must be positive.")
    p["Effective Date"]=pd.to_datetime(p["Effective Date"],errors="coerce"); p["Maturity Date"]=pd.to_datetime(p["Maturity Date"],errors="coerce")
    if p[["Effective Date","Maturity Date"]].isna().any().any(): raise ValueError("Position effective and maturity dates must be valid.")
    if (p["Maturity Date"]<p["Effective Date"]).any(): raise ValueError("Position maturity cannot precede effective date.")
    as_of=pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    if as_of.tzinfo is not None: as_of=as_of.tz_convert(None)
    if (p["Effective Date"]>as_of).any(): raise ValueError("Future-effective positions cannot be included.")
    p.loc[p["Maturity Date"]<as_of,"Status"]="MATURED"
    active=p.loc[p["Status"].eq("ACTIVE")].copy()
    merged=active.merge(c,on="Currency",how="left")
    matched=merged["Min Tenor Days"].notna()&(merged["Tenor Days"]>=merged["Min Tenor Days"])&(merged["Tenor Days"]<merged["Max Tenor Days"])
    matched_rows=merged.loc[matched].copy()
    match_counts=matched_rows.groupby("Position ID")["Curve ID"].nunique()
    unmatched=active.loc[~active["Position ID"].isin(match_counts.index),"Position ID"].astype(str).tolist()
    multiple=match_counts[match_counts.ne(1)].index.astype(str).tolist()
    if unmatched: raise ValueError("No unique FTP curve tenor match for active positions: "+", ".join(unmatched))
    if multiple: raise ValueError("Multiple FTP curve rows matched a position; resolve overlapping bands: "+", ".join(multiple))
    merged=matched_rows
    merged["FTP Rate (%)"]=merged[["Base Rate (%)"]+addons].sum(axis=1)
    merged["FTP Annual Amount"]=merged["Balance"]*merged["FTP Rate (%)"]/100
    merged["Customer Annual Amount"]=merged["Balance"]*merged["Customer Rate (%)"]/100
    asset=merged["Side"].eq("ASSET")
    merged["FTP Credit / (Charge)"]=np.where(asset,merged["FTP Annual Amount"],-merged["FTP Annual Amount"])
    merged["Customer Interest Income / (Expense)"]=np.where(asset,merged["Customer Annual Amount"],-merged["Customer Annual Amount"])
    merged["Business Contribution"]=np.where(asset,merged["Customer Annual Amount"]-merged["FTP Annual Amount"],merged["FTP Annual Amount"]-merged["Customer Annual Amount"])
    summary=merged.groupby(["Entity","Business Unit","Cost Center","Currency"],as_index=False).agg(**{"Positions":("Position ID","nunique"),"Balance":("Balance","sum"),"FTP Credit / (Charge)":("FTP Credit / (Charge)","sum"),"Customer Interest Income / (Expense)":("Customer Interest Income / (Expense)","sum"),"Business Contribution":("Business Contribution","sum")})
    return {"curves":c,"positions":merged,"summary":summary,"exceptions":p.loc[~p["Status"].eq("ACTIVE")].copy(),"as_of":as_of}

def funds_transfer_pricing_page():
    st.title("Funds Transfer Pricing & Liquidity Premium Analytics")
    st.caption("Matched currency/tenor internal funding curves, liquidity and capital add-ons, asset/liability FTP credits and charges, and business-unit contribution margins. Annualized management analytics; not an accounting or regulatory capital determination.")
    with st.expander("Download CSV templates"):
        st.download_button("FTP curve template",pd.DataFrame(columns=CURVE_FIELDS).to_csv(index=False),"ftp_curve_template.csv")
        st.download_button("Position template",pd.DataFrame(columns=POSITION_FIELDS).to_csv(index=False),"ftp_positions_template.csv")
    l,r=st.columns(2)
    with l: cf=st.file_uploader("FTP curves CSV",type="csv",key="ftp_curves_upload")
    with r: pf=st.file_uploader("Balance-sheet positions CSV",type="csv",key="ftp_positions_upload")
    if not cf or not pf: st.info("Upload FTP curves and balance-sheet positions to run matched-tenor transfer pricing."); return
    try: result=calculate_funds_transfer_pricing(pd.read_csv(cf),pd.read_csv(pf))
    except Exception as exc: st.error(str(exc)); return
    s=result["summary"]; a,b,d,e=st.columns(4)
    a.metric("Active positions",len(result["positions"])); b.metric("Business units",s["Business Unit"].nunique())
    d.metric("Currency silos",s["Currency"].nunique()); e.metric("Matched FTP curves",result["positions"]["Curve ID"].nunique())
    st.caption("Financial totals are intentionally shown by currency; amounts across currencies are never added without an explicit FX conversion basis.")
    st.subheader("Business-unit FTP attribution"); st.dataframe(s,use_container_width=True,hide_index=True)
    st.subheader("Position-level matched FTP"); st.dataframe(result["positions"],use_container_width=True,hide_index=True)
    st.subheader("FTP curve register"); st.dataframe(result["curves"],use_container_width=True,hide_index=True)
    if not result["exceptions"].empty: st.info("Inactive, closed and matured positions are excluded from current FTP calculations."); st.dataframe(result["exceptions"],use_container_width=True,hide_index=True)
    st.download_button("Export FTP position detail",result["positions"].to_csv(index=False),"ftp_position_attribution.csv")
    st.download_button("Export business-unit FTP summary",s.to_csv(index=False),"ftp_business_unit_summary.csv")
