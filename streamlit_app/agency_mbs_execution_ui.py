"""Streamlit interface for TBA and specified-pool execution analytics."""
import pandas as pd
import streamlit as st
from agency_mbs_execution import dollar_roll, specified_pool_analysis, tba_settlement_check, sample_pools

def agency_mbs_execution_page():
    st.markdown("## AGENCY MBS TBA, DOLLAR-ROLL & SPECIFIED-POOL ANALYTICS")
    st.caption("Dollar-roll implied financing · specified-pool pay-ups · TBA settlement cash exposure")
    st.info("Scenario analytics only. This is not an executable trading, deliverability, good-delivery or dealer quotation system.")
    t1,t2,t3=st.tabs(["DOLLAR ROLL","SPECIFIED POOLS","TBA SETTLEMENT"])
    with t1:
        c=st.columns(3)
        front=c[0].number_input("Front-month price",1.0,200.0,101.25,.01)
        back=c[1].number_input("Back-month price",1.0,200.0,100.95,.01)
        coupon=c[2].number_input("Pass-through coupon (%)",0.0,20.0,5.5,.125)
        c=st.columns(3)
        days=c[0].number_input("Roll days",1,180,30)
        funding=c[1].number_input("Funding rate (%)",0.0,30.0,5.0,.05)
        carry=c[2].number_input("Other carry per $100",0.0,10.0,.02,.01)
        cost=st.number_input("Transaction cost per $100",0.0,10.0,.01,.005)
        if st.button("CALCULATE DOLLAR ROLL",key="run_dollar_roll"):
            r=dollar_roll(front,back,coupon,days,funding,carry,cost)
            st.session_state["ulil_dollar_roll"]=r
        if "ulil_dollar_roll" in st.session_state:
            r=st.session_state["ulil_dollar_roll"]
            k=st.columns(3); k[0].metric("Net roll cost / $100",f"{r['net_roll_cost_per_100']:.4f}")
            k[1].metric("Implied funding",f"{r['implied_funding_rate_pct']:.3f}%")
            k[2].metric("Annualized net cost",f"{r['annualized_net_roll_cost_pct']:.3f}%")
            st.dataframe(pd.DataFrame([r]),use_container_width=True,hide_index=True)
    with t2:
        up=st.file_uploader("Specified-pool comparison CSV",type=["csv"],key="specified_pool_csv")
        pools=pd.read_csv(up) if up else sample_pools()
        st.dataframe(pools,use_container_width=True,hide_index=True)
        price=st.number_input("Comparable TBA price",1.0,200.0,101.0,.01)
        face=st.number_input("Face amount for pay-up ($)",1000.0,1e10,1_000_000.0,10000.0)
        if st.button("ANALYZE SPECIFIED-POOL PAY-UPS"):
            result=specified_pool_analysis(pools,price,face)
            st.session_state["ulil_pool_payups"]=result
        if "ulil_pool_payups" in st.session_state:
            result=st.session_state["ulil_pool_payups"]
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button("DOWNLOAD PAY-UP ANALYSIS",result.to_csv(index=False).encode(),"ulil_specified_pool_payups.csv","text/csv")
    with t3:
        st.caption("Upload trades with trade_id, side (BUY/SELL), face, price, settlement_date, coupon_pct and agency.")
        up=st.file_uploader("TBA trade blotter CSV",type=["csv"],key="tba_trade_blotter")
        if up:
            try:
                checked=tba_settlement_check(pd.read_csv(up))
                st.metric("Net settlement cash ($)",f"{checked.net_dollar.sum():,.2f}")
                st.dataframe(checked,use_container_width=True,hide_index=True)
                st.download_button("DOWNLOAD SETTLEMENT CHECK",checked.to_csv(index=False).encode(),"ulil_tba_settlement_check.csv","text/csv")
            except Exception as exc: st.error(str(exc))
