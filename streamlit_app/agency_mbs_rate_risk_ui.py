"""Agency MBS rate-risk and OAS analytics."""
import streamlit as st
import pandas as pd
from agency_mbs_rate_risk import price_pool,effective_risk,solve_oas

def agency_mbs_rate_risk_page():
    st.markdown("## AGENCY MBS EFFECTIVE DURATION, CONVEXITY & OAS")
    st.caption("Refinance-sensitive prepayment · rate shocks · effective risk · option-adjusted spread")
    st.warning("Simplified scenario model. This is not a calibrated dealer OAS model: no volatility lattice, stochastic rates, specified-pool pay-ups, servicing valuation or agency prepayment engine.")
    a,b,c=st.columns(3)
    with a:
        upb=st.number_input("Current pool UPB",min_value=1.0,value=10000000.0,step=100000.0)
        wac=st.number_input("Mortgage WAC (%)",min_value=0.0,value=6.0,step=.05)
        wam=st.number_input("Remaining term (months)",min_value=1,max_value=600,value=300)
    with b:
        age=st.number_input("Current loan age (months)",min_value=0,max_value=600,value=24)
        market=st.number_input("Current market mortgage rate (%)",min_value=0.0,value=5.75,step=.05)
        discount=st.number_input("Benchmark discount rate (%)",min_value=0.0,value=4.5,step=.05)
    with c:
        psa=st.number_input("PSA speed (%)",min_value=0.0,max_value=1000.0,value=100.0,step=25.0)
        beta=st.number_input("Refinance incentive sensitivity",min_value=0.0,max_value=3.0,value=.35,step=.05)
        shock=st.number_input("Effective duration shock (bp)",min_value=1.0,max_value=500.0,value=25.0,step=5.0)
    if st.button("CALCULATE MBS RATE RISK",type="primary"):
        try:
            risk=effective_risk(upb,wac,int(wam),int(age),market,discount,psa,beta,shock)
            st.session_state["agency_mbs_rate_risk"]=risk
            base,cf=price_pool(upb,wac,int(wam),int(age),market,discount,psa,beta)
            st.session_state["agency_mbs_rate_cashflows"]=cf
        except Exception as e: st.error(str(e))
    if "agency_mbs_rate_risk" in st.session_state:
        r=st.session_state["agency_mbs_rate_risk"]
        x=st.columns(4)
        x[0].metric("Model price",f"{r['base_price']:,.2f}")
        x[1].metric("Effective duration",f"{r['effective_duration']:.3f}")
        x[2].metric("Effective convexity",f"{r['effective_convexity']:.3f}")
        x[3].metric("Down-rate price change",f"{r['price_change_down_pct']:+.2f}%")
        st.dataframe(pd.DataFrame([r]),use_container_width=True)
        cf=st.session_state["agency_mbs_rate_cashflows"]
        st.dataframe(cf,use_container_width=True,hide_index=True)
        st.download_button("EXPORT RATE RISK CASHFLOWS",cf.to_csv(index=False).encode(),"agency_mbs_rate_cashflows.csv","text/csv")
    st.divider()
    st.markdown("### OPTION-ADJUSTED SPREAD SOLVER")
    target=st.number_input("Observed clean price / target PV",min_value=1.0,value=9800000.0,step=10000.0)
    low=st.number_input("Lower OAS bound (bp)",value=-1000.0,step=50.0)
    high=st.number_input("Upper OAS bound (bp)",value=2000.0,step=50.0)
    if st.button("SOLVE IMPLIED OAS"):
        try:
            oas=solve_oas(target,upb,wac,int(wam),int(age),market,discount,psa,beta,low,high)
            st.success(f"Model-implied OAS: {oas:,.2f} bp")
        except Exception as e: st.error(str(e))
