from __future__ import annotations

import math
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bs(S: float, K: float, T: float, r: float, q: float, sigma: float, kind: str) -> dict:
    if min(S, K, T, sigma) <= 0:
        raise ValueError("Spot, strike, tenor, and volatility must be positive.")
    root = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / root
    d2 = d1 - root
    disc_q, disc_r = math.exp(-q * T), math.exp(-r * T)
    if kind == "Call":
        price, delta = S * disc_q * _cdf(d1) - K * disc_r * _cdf(d2), disc_q * _cdf(d1)
        theta = (-(S * disc_q * _pdf(d1) * sigma) / (2 * math.sqrt(T)) - r*K*disc_r*_cdf(d2) + q*S*disc_q*_cdf(d1)) / 365
        rho = K*T*disc_r*_cdf(d2)/100
    else:
        price, delta = K * disc_r * _cdf(-d2) - S * disc_q * _cdf(-d1), disc_q * (_cdf(d1)-1)
        theta = (-(S * disc_q * _pdf(d1) * sigma) / (2 * math.sqrt(T)) + r*K*disc_r*_cdf(-d2) - q*S*disc_q*_cdf(-d1)) / 365
        rho = -K*T*disc_r*_cdf(-d2)/100
    return {"Theoretical premium": price, "Delta": delta, "Gamma": disc_q*_pdf(d1)/(S*root),
            "Vega / 1 vol point": S*disc_q*_pdf(d1)*math.sqrt(T)/100,
            "Theta / day": theta, "Rho / 1 rate point": rho}


def derivatives_quant_page() -> None:
    st.title("DERIVATIVES · F&O · FIXED INCOME")
    st.caption("Quantitative pricing workbench. Live option chains depend on Yahoo Finance coverage; calculations are model estimates, not executable quotes.")
    tabs = st.tabs(["OPTION PRICER & GREEKS", "LIVE OPTION CHAIN", "BINOMIAL TREE", "BOND & YIELD"])
    with tabs[0]:
        a,b,c=st.columns(3)
        with a:
            spot=st.number_input("Spot price",value=100.0,min_value=0.01,step=1.0)
            strike=st.number_input("Strike",value=100.0,min_value=0.01,step=1.0)
        with b:
            tenor=st.number_input("Time to expiry (years)",value=0.5,min_value=0.001,step=0.05)
            rate=st.number_input("Risk-free rate (%)",value=4.0,step=0.25)/100
        with c:
            dividend=st.number_input("Dividend yield (%)",value=0.0,step=0.25)/100
            vol=st.number_input("Implied volatility (%)",value=25.0,min_value=0.1,step=1.0)/100
        kind=st.radio("Option type",["Call","Put"],horizontal=True)
        if st.button("PRICE OPTION & CALCULATE GREEKS",type="primary"):
            try:
                result=_bs(spot,strike,tenor,rate,dividend,vol,kind)
                st.metric("BLACK-SCHOLES PREMIUM",f"{result['Theoretical premium']:.4f}")
                st.dataframe(pd.DataFrame([{"Metric":k,"Value":v} for k,v in result.items() if k!="Theoretical premium"]),hide_index=True,use_container_width=True)
                st.caption("European option; continuous compounding; constant volatility, rates and dividend yield. Vega/rho are per 1 percentage-point move; theta is per calendar day.")
            except ValueError as exc: st.error(str(exc))
    with tabs[1]:
        ticker=st.text_input("Yahoo Finance option ticker","AAPL").strip().upper()
        if st.button("LOAD AVAILABLE OPTION EXPIRIES"):
            try:
                expiries=list(yf.Ticker(ticker).options)
                if not expiries: st.warning("No option expiries are available from this provider.")
                else:
                    st.session_state["ulil_option_expiries"]=expiries
                    st.session_state["ulil_option_ticker"]=ticker
            except Exception as exc: st.error(f"Option-chain provider error: {exc}")
        expiries=st.session_state.get("ulil_option_expiries",[])
        if expiries:
            expiry=st.selectbox("Expiry",expiries)
            if st.button("FETCH OPTION CHAIN"):
                try:
                    chain=yf.Ticker(st.session_state["ulil_option_ticker"]).option_chain(expiry)
                    calls,puts=chain.calls.copy(),chain.puts.copy()
                    st.subheader(f"CALLS · {expiry}"); st.dataframe(calls,use_container_width=True,hide_index=True)
                    st.subheader(f"PUTS · {expiry}"); st.dataframe(puts,use_container_width=True,hide_index=True)
                    st.download_button("DOWNLOAD CALLS CSV",calls.to_csv(index=False).encode(),f"{ticker}_{expiry}_calls.csv","text/csv")
                    st.download_button("DOWNLOAD PUTS CSV",puts.to_csv(index=False).encode(),f"{ticker}_{expiry}_puts.csv","text/csv")
                except Exception as exc: st.error(f"Option-chain retrieval failed: {exc}")
    with tabs[2]:
        a,b,c=st.columns(3)
        with a:
            s0=st.number_input("Underlying spot",value=100.0,min_value=0.01,key="tree_spot")
            k0=st.number_input("Strike",value=100.0,min_value=0.01,key="tree_strike")
        with b:
            t0=st.number_input("Tenor (years)",value=1.0,min_value=0.001,key="tree_t")
            r0=st.number_input("Risk-free rate (%)",value=4.0,key="tree_r")/100
        with c:
            v0=st.number_input("Volatility (%)",value=20.0,min_value=0.1,key="tree_vol")/100
            steps=st.slider("Tree steps",10,500,100)
        typ=st.radio("Payoff",["Call","Put"],horizontal=True,key="tree_type")
        if st.button("RUN BINOMIAL TREE"):
            dt=t0/steps; up=math.exp(v0*math.sqrt(dt)); down=1/up
            prob=(math.exp(r0*dt)-down)/(up-down)
            if not 0<=prob<=1: st.error("Risk-neutral probability outside [0,1]. Check inputs.")
            else:
                j=np.arange(steps+1); terminal=s0*up**(steps-j)*down**j
                values=np.maximum(terminal-k0,0) if typ=="Call" else np.maximum(k0-terminal,0)
                for _ in range(steps): values=math.exp(-r0*dt)*(prob*values[:-1]+(1-prob)*values[1:])
                st.metric("BINOMIAL OPTION VALUE",f"{float(values[0]):.6f}")
                st.caption("CRR European binomial model; early exercise is not included.")
    with tabs[3]:
        face=st.number_input("Bond face value",value=1000.0,min_value=0.01)
        coupon=st.number_input("Annual coupon (%)",value=5.0,step=0.25)/100
        ytm=st.number_input("Yield to maturity (%)",value=4.5,step=0.25)/100
        maturity=st.number_input("Maturity (years)",value=5.0,min_value=0.1,step=0.5)
        frequency=st.selectbox("Coupon frequency",[1,2,4],index=1)
        if st.button("PRICE BOND"):
            n=max(1,int(round(maturity*frequency))); period_yield=ytm/frequency
            if period_yield<=-1: st.error("Yield per period must be greater than -100%.")
            else:
                periods=np.arange(1,n+1); cash_coupon=face*coupon/frequency
                pv_coupon=cash_coupon/(1+period_yield)**periods
                pv_face=face/(1+period_yield)**n
                price=float(np.sum(pv_coupon)+pv_face)
                macaulay=float(np.sum((periods/frequency)*pv_coupon)+(n/frequency)*pv_face)/price
                modified=macaulay/(1+period_yield)
                x,y,z=st.columns(3)
                x.metric("BOND PRICE",f"{price:,.4f}"); y.metric("MACAULAY DURATION",f"{macaulay:.4f} years"); z.metric("MODIFIED DURATION",f"{modified:.4f}")
                st.caption("Assumes settlement at coupon-period boundary; excludes accrued interest, day-count conventions, calendars, convexity and credit spread.")
