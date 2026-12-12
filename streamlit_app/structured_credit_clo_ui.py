from __future__ import annotations

import pandas as pd
import streamlit as st

from structured_credit_clo import sample_collateral, run_clo_waterfall, tranche_summary


def institutional_clo_page():
    st.markdown("## INSTITUTIONAL STRUCTURED CREDIT & CLO ANALYTICS")
    st.caption("Loan-level collateral, coverage tests, reinvestment assumptions and sequential-pay waterfall. Deterministic scenario model; not legal-document or trustee-calculated cashflows.")
    with st.expander("COLLATERAL POOL INPUT", expanded=True):
        base=sample_collateral()
        uploaded=st.file_uploader("Upload loan-level collateral CSV",type=["csv"],key="clo_collateral")
        loans=pd.read_csv(uploaded) if uploaded else base.copy()
        st.dataframe(loans,use_container_width=True,height=190)
        st.download_button("DOWNLOAD COLLATERAL TEMPLATE",base.to_csv(index=False).encode(), "clo_collateral_template.csv","text/csv")
    st.markdown("### CAPITAL STRUCTURE")
    total=float(loans["balance"].sum()) if "balance" in loans else 0.0
    defaults=pd.DataFrame([
        ["Class A Senior",1,total*.68,.055,1.20,1.10],
        ["Class B Mezzanine",2,total*.14,.075,1.20,1.10],
        ["Equity",3,total*.08,.12,1.20,1.10],
    ],columns=["tranche","seniority","initial_balance","coupon","oc_test_min","ic_test_min"])
    tranche_file=st.file_uploader("Optional tranche capital-stack CSV",type=["csv"],key="clo_tranches")
    tranches=pd.read_csv(tranche_file) if tranche_file else defaults
    st.dataframe(tranches,use_container_width=True)
    a,b,c,d=st.columns(4)
    with a: horizon=st.number_input("Projection years",1,30,7)
    with b: reinvest=st.number_input("Reinvestment period (years)",0,int(horizon),3)
    with c: expenses=st.number_input("Annual expenses",min_value=0.0,value=100000.0,step=10000.0)
    with d: oc=st.number_input("OC trigger",min_value=0.01,value=1.20,step=.05)
    e,f,g=st.columns(3)
    with e: ic=st.number_input("IC trigger",min_value=0.01,value=1.10,step=.05)
    with f: default_stress=st.number_input("Default multiplier",min_value=0.0,value=1.0,step=.25)
    with g: recovery_haircut=st.slider("Recovery haircut",0.0,1.0,0.0,.05)
    if st.button("RUN CLO WATERFALL",type="primary",use_container_width=True):
        try:
            pool, cash, stack=run_clo_waterfall(loans,tranches,int(horizon),int(reinvest),expenses,oc,ic,default_stress,recovery_haircut)
            st.session_state["clo_pool_projection"]=pool
            st.session_state["clo_tranche_cashflows"]=cash
            st.session_state["clo_tranche_summary"]=tranche_summary(cash)
        except Exception as exc:
            st.error(str(exc))
    if "clo_pool_projection" in st.session_state:
        pool=st.session_state["clo_pool_projection"]
        cash=st.session_state["clo_tranche_cashflows"]
        summary=st.session_state["clo_tranche_summary"]
        st.markdown("### COLLATERAL & COVERAGE DASHBOARD")
        m=st.columns(4)
        m[0].metric("Initial collateral",f"{total:,.0f}")
        m[1].metric("Ending collateral",f"{pool.closing_collateral.iloc[-1]:,.0f}")
        m[2].metric("Ending debt",f"{pool.closing_debt.iloc[-1]:,.0f}")
        m[3].metric("OC test failures",int((~pool.oc_pass).sum()))
        st.dataframe(pool,use_container_width=True,hide_index=True)
        st.markdown("### TRANCHES / WATERFALL")
        st.dataframe(summary,use_container_width=True,hide_index=True)
        st.dataframe(cash,use_container_width=True,hide_index=True)
        st.download_button("EXPORT COLLATERAL PROJECTION",pool.to_csv(index=False).encode(),"clo_pool_projection.csv","text/csv")
        st.download_button("EXPORT TRANCHE CASHFLOWS",cash.to_csv(index=False).encode(),"clo_tranche_cashflows.csv","text/csv")
        st.download_button("EXPORT TRANCHE SUMMARY",summary.to_csv(index=False).encode(),"clo_tranche_summary.csv","text/csv")
    with st.expander("MODEL SCOPE & LIMITATIONS"):
        st.write("Sequential interest and principal priority; annual defaults/recoveries/prepayments/maturities; OC/IC diagnostics; principal reinvestment toggle; tranche WAL and cashflow reporting.")
        st.write("Simplified annual-period waterfall. Replacement collateral is modeled by proportional replenishment at par; no loan-level reinvestment eligibility, reinvestment spread, manager trading, fee priority, interest diversion detailed by indenture, par build, turbo tests, class-specific OC/IC definitions, deferred interest, PIK, non-call, call/redemption, tax, trustee reports, legal documents, live loan prices, stochastic defaults, correlation or calibrated ratings. Coverage triggers are user-defined scenario thresholds, not transaction covenants.")
