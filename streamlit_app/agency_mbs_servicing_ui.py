"""Streamlit page for agency MBS servicing analytics."""
import pandas as pd
import streamlit as st
from agency_mbs_servicing import run_servicing, sample_tape

def agency_mbs_servicing_page():
    st.markdown("## INSTITUTIONAL AGENCY MBS & MORTGAGE SERVICING")
    st.caption("Monthly pool roll-forward · delinquency transitions · servicing economics · investor remittance")
    st.info("Modeling workspace only. Transition rates, advances, escrow and remittance conventions are user assumptions—not agency, servicer, trustee or investor statements.")
    uploaded=st.file_uploader("Upload mortgage servicing tape (CSV)",type=["csv"],key="agency_mbs_tape")
    try:
        tape=pd.read_csv(uploaded) if uploaded else sample_tape()
        st.dataframe(tape,use_container_width=True,hide_index=True)
        a,b,c=st.columns(3)
        with a:
            months=st.slider("Projection months",1,360,60)
            cpr=st.number_input("Annual CPR (%)",0.0,100.0,6.0,.25)
            default=st.number_input("Annual performing default (%)",0.0,100.0,1.0,.1)
            recovery=st.number_input("Recovery rate (%)",0.0,100.0,40.0,.5)
        with b:
            cure=st.number_input("30-day cure (%)",0.0,100.0,35.0,.5)
            roll1=st.number_input("30→60 roll (%)",0.0,100.0,25.0,.5)
            roll2=st.number_input("60→90 roll (%)",0.0,100.0,35.0,.5)
            roll3=st.number_input("90+→default (%)",0.0,100.0,25.0,.5)
        with c:
            fee=st.number_input("Servicing strip (bps p.a.)",0.0,500.0,25.0,.5)
            escrow=st.number_input("Monthly escrow disbursement (%)",0.0,100.0,1.0,.1)
            advance=st.number_input("Advance cap (% of pool)",0.0,100.0,2.0,.1)
            advrec=st.number_input("Advance recovery (%)",0.0,100.0,75.0,.5)
        if st.button("RUN AGENCY MBS SERVICING MODEL",type="primary"):
            cf,s=run_servicing(tape,months,cpr,default,recovery,cure,roll1,roll2,roll3,fee,escrow,advance,advrec)
            st.session_state["agency_mbs_result"]=(cf,s)
        if "agency_mbs_result" in st.session_state:
            cf,s=st.session_state["agency_mbs_result"]
            k=st.columns(4)
            k[0].metric("Opening UPB",f"{s['opening_upb']:,.0f}")
            k[1].metric("Ending UPB",f"{s['ending_upb']:,.0f}")
            k[2].metric("Cumulative credit loss",f"{s['total_credit_loss']:,.0f}")
            k[3].metric("Investor interest",f"{s['total_investor_interest']:,.0f}")
            st.dataframe(cf,use_container_width=True,hide_index=True)
            st.download_button("DOWNLOAD MONTHLY SERVICING CSV",cf.to_csv(index=False).encode(), "ulil_agency_mbs_monthly.csv","text/csv")
            st.download_button("DOWNLOAD SUMMARY CSV",pd.DataFrame([s]).to_csv(index=False).encode(),"ulil_agency_mbs_summary.csv","text/csv")
    except Exception as e:
        st.error(f"Unable to run model: {e}")
