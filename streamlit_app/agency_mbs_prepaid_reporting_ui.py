"""Agency MBS prepayment and investor remittance reporting workspace."""
import pandas as pd
import streamlit as st
from agency_mbs_prepaid_reporting import project_pool, analyze_vintages, reconcile_remittance, sample_vintages, sample_remittance

def agency_mbs_prepaid_reporting_page():
    st.markdown("## AGENCY MBS PREPAYMENT, POOL FACTOR & INVESTOR REMITTANCE")
    st.caption("PSA benchmark · CPR/SMM · pool factor · vintage performance · remittance reconciliation")
    st.warning("Analytical estimates only. This workspace does not replace agency disclosures, servicer reports, trustee statements or official investor remittance records.")
    tabs=st.tabs(["Prepayment & Pool Factor","Delinquency Vintages","Investor Remittance"])
    with tabs[0]:
        x,y,z=st.columns(3)
        with x:
            upb=st.number_input("Original pool UPB",min_value=1.0,value=10000000.0,step=100000.0)
            wac=st.number_input("Weighted average coupon (%)",min_value=0.0,value=6.0,step=.05)
        with y:
            wam=st.number_input("Remaining term (months)",min_value=1,max_value=600,value=300)
            age=st.number_input("Current loan age (months)",min_value=0,max_value=600,value=24)
        with z:
            psa=st.number_input("PSA speed (%)",min_value=0.0,max_value=1000.0,value=100.0,step=25.0)
            horizon=st.slider("Projection horizon",1,360,120)
        override=st.checkbox("Use constant CPR instead of PSA")
        cpr=st.number_input("Constant CPR (%)",min_value=0.0,max_value=100.0,value=6.0,step=.25,disabled=not override)
        if st.button("PROJECT PREPAYMENT & POOL FACTOR",type="primary"):
            try: st.session_state["agency_mbs_factor"]=project_pool(upb,wac,int(wam),int(age),psa,cpr if override else None,int(horizon))
            except Exception as e: st.error(str(e))
        if "agency_mbs_factor" in st.session_state:
            d=st.session_state["agency_mbs_factor"]
            st.metric("Ending pool factor",f"{d.pool_factor.iloc[-1]:.4f}")
            st.dataframe(d,use_container_width=True,hide_index=True)
            st.download_button("EXPORT PREPAYMENT CSV",d.to_csv(index=False).encode(),"agency_mbs_pool_factor.csv","text/csv")
    with tabs[1]:
        up=st.file_uploader("Upload vintage performance CSV",type=["csv"],key="agency_mbs_vintage")
        try:
            d=analyze_vintages(pd.read_csv(up) if up else sample_vintages())
            st.dataframe(d,use_container_width=True,hide_index=True)
            st.download_button("EXPORT VINTAGE ANALYSIS",d.to_csv(index=False).encode(),"agency_mbs_vintage_analysis.csv","text/csv")
        except Exception as e: st.error(str(e))
    with tabs[2]:
        st.caption("Upload two CSVs with period, principal, interest, servicing_fee and other_adjustments.")
        efile=st.file_uploader("Expected remittance CSV",type=["csv"],key="agency_mbs_expected")
        afile=st.file_uploader("Actual remittance CSV",type=["csv"],key="agency_mbs_actual")
        tol=st.number_input("Matching tolerance (currency units)",min_value=0.0,value=.01,step=.01)
        if st.button("RECONCILE INVESTOR REMITTANCE"):
            try:
                e=pd.read_csv(efile) if efile else sample_remittance()[0]
                a=pd.read_csv(afile) if afile else sample_remittance()[1]
                st.session_state["agency_mbs_remit"]=reconcile_remittance(e,a,tol)
            except Exception as ex: st.error(str(ex))
        if "agency_mbs_remit" in st.session_state:
            d=st.session_state["agency_mbs_remit"]
            st.metric("Periods with breaks",int((d.status!="MATCH").sum()))
            st.dataframe(d,use_container_width=True,hide_index=True)
            st.download_button("EXPORT REMITTANCE AUDIT",d.to_csv(index=False).encode(),"agency_mbs_remittance_reconciliation.csv","text/csv")
