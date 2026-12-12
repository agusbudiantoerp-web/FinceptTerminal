from __future__ import annotations

import pandas as pd
import streamlit as st

from options_pricing_greeks import (black_scholes_greeks, implied_volatility,
                                    option_scenario_grid, aggregate_option_portfolio)

SAMPLE_POSITIONS = pd.DataFrame([
    {"option_type":"CALL","side":"LONG","quantity":10,"multiplier":100,"spot":100,
     "strike":100,"maturity_years":0.5,"risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.25},
    {"option_type":"PUT","side":"SHORT","quantity":5,"multiplier":100,"spot":100,
     "strike":95,"maturity_years":0.25,"risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.28},
])


def options_pricing_greeks_page():
    st.title("INSTITUTIONAL OPTIONS PRICING & GREEKS INTELLIGENCE")
    st.caption("European Black–Scholes–Merton pricing, implied volatility, full first-order/second-order Greeks, scenario grid and multi-position exposure aggregation.")
    tabs = st.tabs(["OPTION PRICER","IMPLIED VOLATILITY","SCENARIO ANALYSIS","PORTFOLIO GREEKS"])
    with tabs[0]:
        c1,c2,c3 = st.columns(3)
        with c1:
            spot=st.number_input("Underlying spot",min_value=0.01,value=100.0,step=1.0,key="op_spot")
            strike=st.number_input("Strike",min_value=0.01,value=100.0,step=1.0,key="op_strike")
            maturity=st.number_input("Maturity (years)",min_value=0.001,value=0.5,step=0.05,key="op_t")
        with c2:
            rate=st.number_input("Risk-free rate (%)",value=4.0,step=0.25,key="op_r")/100
            dividend=st.number_input("Continuous dividend yield (%)",value=1.0,step=0.25,key="op_q")/100
            vol=st.number_input("Volatility (%)",min_value=0.1,value=25.0,step=1.0,key="op_vol")/100
        with c3:
            kind=st.selectbox("Option type",["CALL","PUT"],key="op_kind")
            st.caption("Rates, dividend yield and volatility are continuous annual decimals.")
        if st.button("CALCULATE PRICE & GREEKS",type="primary",key="op_price"):
            try:
                st.session_state["ulil_option_greeks"] = black_scholes_greeks(spot,strike,maturity,rate,dividend,vol,kind)
            except Exception as exc:
                st.error(f"Pricing failed: {exc}")
        if "ulil_option_greeks" in st.session_state:
            g=st.session_state["ulil_option_greeks"]
            cols=st.columns(4)
            for col,label,key,scale in [(cols[0],"Option price","price",1),(cols[1],"Delta","delta",1),(cols[2],"Gamma","gamma",1),(cols[3],"Vega / 1.00 vol","vega",1)]:
                col.metric(label,f"{g[key]:,.6f}")
            cols=st.columns(2)
            cols[0].metric("Theta / year",f"{g['theta_per_year']:,.6f}")
            cols[1].metric("Rho / 1.00 rate",f"{g['rho']:,.6f}")
            st.json(g)
    with tabs[1]:
        c1,c2,c3=st.columns(3)
        with c1:
            market=st.number_input("Observed option market price",min_value=0.0,value=8.0,step=0.1,key="op_market")
            iv_spot=st.number_input("Underlying spot",min_value=0.01,value=100.0,key="op_iv_s")
        with c2:
            iv_strike=st.number_input("Strike",min_value=0.01,value=100.0,key="op_iv_k")
            iv_t=st.number_input("Maturity (years)",min_value=0.001,value=0.5,key="op_iv_t")
        with c3:
            iv_r=st.number_input("Risk-free rate (%)",value=4.0,key="op_iv_r")/100
            iv_q=st.number_input("Dividend yield (%)",value=1.0,key="op_iv_q")/100
            iv_kind=st.selectbox("Option type",["CALL","PUT"],key="op_iv_kind")
        if st.button("SOLVE IMPLIED VOLATILITY",key="op_solve"):
            try:
                iv=implied_volatility(market,iv_spot,iv_strike,iv_t,iv_r,iv_q,iv_kind)
                st.success(f"Implied volatility: {iv*100:.4f}%")
            except Exception as exc:
                st.error(f"IV solver: {exc}")
    with tabs[2]:
        c1,c2=st.columns(2)
        with c1:
            sc_spot=st.number_input("Spot",min_value=0.01,value=100.0,key="op_sc_s")
            sc_strike=st.number_input("Strike",min_value=0.01,value=100.0,key="op_sc_k")
            sc_t=st.number_input("Maturity (years)",min_value=0.001,value=0.5,key="op_sc_t")
        with c2:
            sc_r=st.number_input("Risk-free rate (%)",value=4.0,key="op_sc_r")/100
            sc_q=st.number_input("Dividend yield (%)",value=1.0,key="op_sc_q")/100
            sc_vol=st.number_input("Volatility (%)",min_value=0.1,value=25.0,key="op_sc_v")/100
            sc_kind=st.selectbox("Option type",["CALL","PUT"],key="op_sc_kind")
        if st.button("BUILD SPOT / VOL / TIME GRID",key="op_scenario"):
            try:
                st.session_state["ulil_option_scenarios"]=option_scenario_grid(sc_spot,sc_strike,sc_t,sc_r,sc_q,sc_vol,sc_kind)
            except Exception as exc:
                st.error(f"Scenario error: {exc}")
        if "ulil_option_scenarios" in st.session_state:
            frame=st.session_state["ulil_option_scenarios"]
            st.dataframe(frame,use_container_width=True,hide_index=True)
            st.download_button("EXPORT SCENARIO CSV",frame.to_csv(index=False).encode(),"ulil_option_scenarios.csv","text/csv")
    with tabs[3]:
        st.download_button("DOWNLOAD POSITION TEMPLATE",SAMPLE_POSITIONS.to_csv(index=False).encode(),"ulil_option_positions_template.csv","text/csv")
        upload=st.file_uploader("Upload option positions CSV",type=["csv"],key="op_portfolio_csv")
        try:
            positions=pd.read_csv(upload) if upload is not None else SAMPLE_POSITIONS.copy()
            detail,total=aggregate_option_portfolio(positions)
            st.subheader("Position-level risk")
            st.dataframe(pd.concat([positions.reset_index(drop=True),detail],axis=1),use_container_width=True,hide_index=True)
            st.subheader("Aggregated portfolio exposures")
            st.json(total)
            st.download_button("EXPORT POSITION GREEKS",pd.concat([positions.reset_index(drop=True),detail],axis=1).to_csv(index=False).encode(),"ulil_option_portfolio_greeks.csv","text/csv")
        except Exception as exc:
            st.error(f"Portfolio validation: {exc}")
    st.caption("Model scope: European options only, continuous dividend yield, flat continuously compounded risk-free rate and constant volatility. No American early exercise, discrete dividends, stochastic/local volatility, volatility-surface arbitrage checks, market-data calibration, exercise/assignment, clearing, margin, broker connectivity or trade execution. Greeks are analytic model sensitivities; vega and rho are per 1.00 decimal change, not per percentage point. Research and scenario analysis only.")
