from __future__ import annotations
import pandas as pd
import streamlit as st
from intercompany_rate_reset import FACILITY_FIELDS, analyze_intercompany_rate_resets

def intercompany_rate_reset_page():
    st.title("Intercompany Interest Rate Reset & Benchmark Repricing")
    st.caption("Contract-level reset calendar, benchmark repricing and indicative annual interest sensitivity. Inputs must come from approved facility terms and benchmark fixings.")
    template=pd.DataFrame([["ICL-001","ENTITY-A","ENTITY-B","IDR","AGR-001","JIBOR",10000000000,250,6.0,5.75,"2026-09-30","2026-12-29",90,0,20,"ACTIVE"]],columns=FACILITY_FIELDS)
    st.download_button("Download facility template",template.to_csv(index=False).encode("utf-8"),"intercompany_rate_reset_template.csv","text/csv")
    upload=st.file_uploader("Upload facility reset register",type=["csv"],key="ic_rate_reset_upload")
    data=pd.read_csv(upload) if upload else template
    as_of=st.date_input("Analysis as-of date",value=pd.Timestamp.today().date(),key="ic_rate_reset_asof")
    try:
        r=analyze_intercompany_rate_resets(data,as_of); m=r["metrics"]
    except Exception as exc:
        st.error(str(exc)); return
    a,b,c,d=st.columns(4)
    a.metric("Active facilities",m["active_count"]); b.metric("Principal",f'{m["principal"]:,.2f}')
    c.metric("Annual interest run-rate",f'{m["annual_interest"]:,.2f}'); d.metric("Annual interest change",f'{m["annual_interest_change"]:,.2f}')
    t1,t2,t3=st.tabs(["Reset schedule","Currency / benchmark summary","Due & overdue"])
    with t1: st.dataframe(r["detail"],use_container_width=True,hide_index=True)
    with t2: st.dataframe(r["summary"],use_container_width=True,hide_index=True)
    with t3: st.dataframe(r["exceptions"],use_container_width=True,hide_index=True)
    st.download_button("Export reset analysis",r["detail"].to_csv(index=False).encode("utf-8"),"intercompany_rate_reset_analysis.csv","text/csv")
    st.info("Benchmark observations, contractual floors/caps and reset terms are user-supplied. No external fixing validation, tax/transfer-pricing opinion, accounting posting, lender confirmation or payment execution.")
