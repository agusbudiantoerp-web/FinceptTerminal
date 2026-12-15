from __future__ import annotations
import pandas as pd
import streamlit as st
from debt_interest_rate_hedging import LOAN_FIELDS,HEDGE_FIELDS,analyze_debt_hedges

def debt_interest_rate_hedging_page():
    st.title("Debt Interest-Rate Hedging & Hedge Effectiveness")
    st.caption("Loan-level hedge coverage and parallel benchmark-shock sensitivity. User-supplied positions only; simplified linear sensitivity, not hedge-accounting effectiveness testing.")
    with st.expander("Input templates",expanded=True):
        a=pd.DataFrame([["LN-001","Operating Co","Bank A","USD","SOFR",10000000,5.25,2.0,0.0,15.0,"2029-12-31","ACTIVE"]],columns=LOAN_FIELDS)
        b=pd.DataFrame([["HG-001","LN-001","INTEREST RATE SWAP",6000000,4.1,"SOFR",0.0,"2026-01-01","2028-12-31","PAY FIXED","Bank B","APPROVED"]],columns=HEDGE_FIELDS)
        c1,c2=st.columns(2); c1.download_button("Loan CSV template",a.to_csv(index=False),"debt_hedge_loans_template.csv"); c2.download_button("Hedge CSV template",b.to_csv(index=False),"debt_hedge_register_template.csv")
    c1,c2=st.columns(2)
    lf=c1.file_uploader("Loan register CSV",type=["csv"],key="debt_hedge_loans")
    hf=c2.file_uploader("Hedge register CSV",type=["csv"],key="debt_hedge_swaps")
    if lf is None or hf is None:
        st.info("Upload both loan and hedge CSV files to run the analysis.")
        loans,hedges=a,b
    else:
        loans,hedges=pd.read_csv(lf),pd.read_csv(hf)
    as_of=st.date_input("Analysis date",value=pd.Timestamp.today().date(),key="debt_hedge_asof")
    shocks=st.multiselect("Benchmark shocks (bps)",[-300,-200,-100,-50,0,50,100,200,300],default=[-200,-100,0,100,200])
    result=analyze_debt_hedges(loans,hedges,as_of,shocks)
    if not result["exceptions"].empty and "Exception" in result["exceptions"].columns and "Loan ID" not in result["exceptions"].columns:
        st.error("Input validation failed"); st.dataframe(result["exceptions"],use_container_width=True); return
    d=result["detail"]
    if d.empty: st.warning("No scenario results. Check inputs and selected shocks."); return
    base=d[d["Scenario Shock (bps)"]==0]
    x,y,z=st.columns(3); x.metric("Loan notional",f'{base["Loan Notional"].sum():,.2f}'); y.metric("Covered notional",f'{base["Effective Covered Notional"].sum():,.2f}'); z.metric("Weighted coverage",f'{100*base["Effective Covered Notional"].sum()/base["Loan Notional"].sum():.1f}%')
    st.subheader("Hedge coverage & loan register"); st.dataframe(base,use_container_width=True,hide_index=True)
    st.subheader("Interest-rate shock sensitivity"); st.dataframe(d,use_container_width=True,hide_index=True)
    st.subheader("Borrower / currency summary"); st.dataframe(result["summary"],use_container_width=True,hide_index=True)
    if not result["exceptions"].empty: st.subheader("Exception queue"); st.dataframe(result["exceptions"],use_container_width=True,hide_index=True)
    st.download_button("Export hedge stress results",d.to_csv(index=False),"debt_hedge_stress_results.csv")
