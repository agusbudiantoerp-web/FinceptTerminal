from __future__ import annotations
import pandas as pd
import streamlit as st
from counterparty_settlement_risk import COUNTERPARTY_FIELDS, EXPOSURE_FIELDS, SETTLEMENT_FIELDS, analyze_counterparty_settlement_risk

def _csv(fields, rows):
    return pd.DataFrame(rows,columns=fields).to_csv(index=False).encode("utf-8")

def counterparty_settlement_risk_page():
    st.markdown("## Counterparty Exposure & Settlement Risk Analytics")
    st.caption("Explicit counterparty identity joined to exposure limits, eligible collateral and dated settlement obligations. Entity and currency silos remain separate.")
    today=pd.Timestamp.today().date()
    with st.expander("CSV templates and data contract"):
        a,b,c=st.columns(3)
        a.download_button("Counterparty template",_csv(COUNTERPARTY_FIELDS,[["CP-01","Example Bank","ID","A","ACTIVE"]]),"counterparties_template.csv","text/csv")
        b.download_button("Exposure template",_csv(EXPOSURE_FIELDS,[["EX-01","CP-01","ENTITY-A","USD","OTC",1000000,200000,1500000,str(today),"TRADE-001"]]),"exposures_template.csv","text/csv")
        c.download_button("Settlement template",_csv(SETTLEMENT_FIELDS,[["ST-01","EX-01","CP-01","ENTITY-A","USD",str(today),100000,"PAY","PENDING","BANK-REF-001"]]),"settlements_template.csv","text/csv")
    left,right=st.columns(2)
    with left:
        cp_file=st.file_uploader("Counterparty register CSV",type=["csv"],key="cpsr_cp")
        ex_file=st.file_uploader("Exposure register CSV",type=["csv"],key="cpsr_ex")
    with right:
        st_file=st.file_uploader("Settlement register CSV",type=["csv"],key="cpsr_st")
        as_of=st.date_input("Risk as-of date",value=today,key="cpsr_asof")
    if not all([cp_file,ex_file,st_file]):
        st.info("Upload all three registers to calculate counterparty exposure and settlement risk.")
        return
    try:
        result=analyze_counterparty_settlement_risk(pd.read_csv(cp_file),pd.read_csv(ex_file),pd.read_csv(st_file),as_of=as_of)
    except Exception as exc:
        st.error(f"Validation failed: {exc}")
        return
    s=result["summary"]
    k1,k2,k3,k4=st.columns(4)
    k1.metric("REGISTERED COUNTERPARTIES",result["counterparty_count"])
    k2.metric("NET CREDIT EXPOSURE",f"{result['net_exposure']:,.2f}")
    k3.metric("OVERDUE SETTLEMENT",f"{result['overdue_amount']:,.2f}")
    k4.metric("FAILED / REJECTED",f"{result['failed_amount']:,.2f}")
    tabs=st.tabs(["Counterparty Risk","Exposure Detail","Settlement Queue","Audit Export"])
    with tabs[0]:
        st.dataframe(s,use_container_width=True,hide_index=True)
        st.bar_chart(s.set_index("Counterparty ID")["Net Exposure"])
    with tabs[1]: st.dataframe(result["exposures"],use_container_width=True,hide_index=True)
    with tabs[2]:
        q=result["settlements"][result["settlements"]["Open Amount"]>0]
        st.dataframe(q,use_container_width=True,hide_index=True)
    with tabs[3]:
        st.download_button("Download risk summary",s.to_csv(index=False).encode("utf-8"),"counterparty_risk_summary.csv","text/csv")
        st.download_button("Download exposure audit",result["exposures"].to_csv(index=False).encode("utf-8"),"counterparty_exposure_audit.csv","text/csv")
        st.download_button("Download settlement audit",result["settlements"].to_csv(index=False).encode("utf-8"),"counterparty_settlement_audit.csv","text/csv")
    st.caption("Analytical control only. Limits, collateral eligibility and settlement records are user-supplied; no legal netting conclusion, live bank/custodian connection, calibrated default probability or payment execution.")
