from __future__ import annotations
import pandas as pd
import streamlit as st
from intercompany_maturity_ladder import build_intercompany_maturity_ladder,COLUMNS

def intercompany_maturity_ladder_page():
    st.title("Intercompany Maturity Ladder & Refinancing Concentration")
    st.caption("Facility-level maturity schedule and concentration diagnostics. Amounts remain segregated by currency; this is a planning control, not a refinancing commitment.")
    template=pd.DataFrame([["FAC-001","ENTITY-A","BANK / ENTITY-B","IDR","INTERCOMPANY LOAN","AGR-001","2027-03-31",500000000,1000000000,"ACTIVE"]],columns=COLUMNS)
    st.download_button("Download facility register template",template.to_csv(index=False).encode("utf-8"),"intercompany_maturity_template.csv","text/csv")
    f=st.file_uploader("Upload facility register CSV",type=["csv"],key="ic_maturity_file")
    data=pd.read_csv(f) if f else template
    c1,c2,c3=st.columns(3)
    with c1: as_of=st.date_input("As-of date",value=pd.Timestamp.today().date(),key="ic_maturity_asof")
    with c2: warning=st.number_input("Warning horizon (days)",min_value=1,max_value=3650,value=90)
    with c3: critical=st.number_input("Critical horizon (days)",min_value=0,max_value=3650,value=30)
    result=build_intercompany_maturity_ladder(data,as_of,int(warning),int(critical))
    m=result["metrics"]; a,b,c,d=st.columns(4)
    a.metric("Facilities",m["facility_count"])
    b.metric("Outstanding",f'{m["outstanding"]:,.2f}')
    c.metric("Overdue",f'{m["overdue"]:,.2f}')
    d.metric("Due ≤90 days",f'{m["due_90"]:,.2f}')
    t1,t2,t3,t4=st.tabs(["Maturity ladder","Counterparty concentration","Borrower concentration","Exceptions"])
    with t1:
        st.dataframe(result["detail"],use_container_width=True,hide_index=True)
        st.dataframe(result["buckets"],use_container_width=True,hide_index=True)
        if not result["detail"].empty: st.download_button("Export maturity detail",result["detail"].to_csv(index=False).encode("utf-8"),"intercompany_maturity_detail.csv","text/csv")
    with t2: st.dataframe(result["counterparties"],use_container_width=True,hide_index=True)
    with t3: st.dataframe(result["entities"],use_container_width=True,hide_index=True)
    with t4:
        st.dataframe(result["exceptions"],use_container_width=True,hide_index=True)
        if not result["exceptions"].empty: st.download_button("Export exceptions",result["exceptions"].to_csv(index=False).encode("utf-8"),"intercompany_maturity_exceptions.csv","text/csv")
    st.info("No FX aggregation, committed refinancing assumption, covenant interpretation, live lender data, legal opinion or automated funding execution.")
