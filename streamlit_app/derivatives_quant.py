from __future__ import annotations

import math
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


def _finite_inputs(values, label: str) -> np.ndarray:
    raw = np.asarray(values, dtype=object)
    if any(isinstance(value, (bool, np.bool_)) for value in raw.flat):
        raise ValueError(f"{label} cannot contain boolean values.")
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite numeric values.") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must be finite numeric values.")
    return result


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bs(S: float, K: float, T: float, r: float, q: float, sigma: float, kind: str) -> dict:
    values = _finite_inputs([S, K, T, r, q, sigma], "Option inputs")
    if values.shape != (6,):
        raise ValueError("Option inputs must be finite numeric scalars.")
    S, K, T, r, q, sigma = values.tolist()
    if min(S, K, T, sigma) <= 0:
        raise ValueError("Spot, strike, tenor, and volatility must be positive.")
    if T > 100 or sigma > 10 or abs(r) > 5 or abs(q) > 5:
        raise ValueError("Tenor must be <=100 years, volatility <=1000%, and absolute rates <=500%.")
    if kind not in ("Call", "Put"):
        raise ValueError("Option kind must be Call or Put.")
    root = sigma * math.sqrt(T)
    d1 = (math.log(S) - math.log(K) + (r - q + 0.5 * sigma * sigma) * T) / root
    d2 = d1 - root
    try:
        disc_q, disc_r = math.exp(-q * T), math.exp(-r * T)
    except OverflowError as exc:
        raise ValueError("Option discount factor overflowed.") from exc
    if kind == "Call":
        price, delta = S * disc_q * _cdf(d1) - K * disc_r * _cdf(d2), disc_q * _cdf(d1)
        theta = (-(S * disc_q * _pdf(d1) * sigma) / (2 * math.sqrt(T)) - r*K*disc_r*_cdf(d2) + q*S*disc_q*_cdf(d1)) / 365
        rho = K*T*disc_r*_cdf(d2)/100
    else:
        price, delta = K * disc_r * _cdf(-d2) - S * disc_q * _cdf(-d1), disc_q * (_cdf(d1)-1)
        theta = (-(S * disc_q * _pdf(d1) * sigma) / (2 * math.sqrt(T)) + r*K*disc_r*_cdf(-d2) - q*S*disc_q*_cdf(-d1)) / 365
        rho = -K*T*disc_r*_cdf(-d2)/100
    result = {"Theoretical premium": price, "Delta": delta, "Gamma": disc_q*_pdf(d1)/(S*root),
              "Vega / 1 vol point": S*disc_q*_pdf(d1)*math.sqrt(T)/100,
              "Theta / day": theta, "Rho / 1 rate point": rho}
    if not np.isfinite(list(result.values())).all() or result["Theoretical premium"] < 0:
        raise ValueError("Option pricing or Greeks produced non-finite results.")
    return result


def _binomial_european_price(spot, strike, maturity, rate, volatility, steps, kind="Call"):
    values = _finite_inputs([spot, strike, maturity, rate, volatility], "Binomial inputs")
    spot, strike, maturity, rate, volatility = values.tolist()
    if spot <= 0 or strike <= 0 or maturity <= 0 or volatility <= 0:
        raise ValueError("Binomial inputs must be finite; spot, strike, maturity and volatility must be positive.")
    if (maturity > 100 or volatility > 10 or abs(rate) > 5
            or isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer))
            or not 1 <= steps <= 500):
        raise ValueError("Binomial maturity/rate/volatility or step count is outside the supported range.")
    if kind not in ("Call", "Put"):
        raise ValueError("Option kind must be Call or Put.")
    dt = maturity / steps
    try:
        up = math.exp(volatility * math.sqrt(dt))
        down = 1.0 / up
        growth = math.exp(rate * dt)
    except OverflowError as exc:
        raise ValueError("Binomial growth factor overflowed.") from exc
    denominator = up - down
    probability = (growth - down) / denominator if denominator else float("nan")
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Risk-neutral probability outside [0,1]. Check inputs.")
    j = np.arange(steps + 1)
    terminal = spot * np.power(up, steps - j) * np.power(down, j)
    values_tree = np.maximum(terminal - strike, 0) if kind == "Call" else np.maximum(strike - terminal, 0)
    discount = math.exp(-rate * dt)
    for _ in range(steps):
        values_tree = discount * (probability * values_tree[:-1] + (1 - probability) * values_tree[1:])
    result = float(values_tree[0])
    if not math.isfinite(result) or result < 0:
        raise ValueError("Binomial valuation produced a non-finite result.")
    return result


def _bond_price_duration(face, coupon_rate, ytm, maturity, frequency):
    values = _finite_inputs([face, coupon_rate, ytm, maturity], "Bond inputs")
    face, coupon_rate, ytm, maturity = values.tolist()
    if face <= 0 or coupon_rate < 0 or maturity <= 0:
        raise ValueError("Bond inputs must be finite; face/maturity positive and coupon non-negative.")
    if (isinstance(frequency, (bool, np.bool_)) or not isinstance(frequency, (int, np.integer)) or frequency not in (1, 2, 4)):
        raise ValueError("Bond maturity, yield or coupon frequency is outside the supported range.")
    periods_float = maturity * frequency
    if periods_float > 1200:
        raise ValueError("Bond schedule exceeds 1,200 coupon periods.")
    if maturity > 100 or abs(ytm) > 5:
        raise ValueError("Bond maturity, yield or coupon frequency is outside the supported range.")
    n = max(1, int(round(periods_float)))
    period_yield = ytm / frequency
    if period_yield <= -1:
        raise ValueError("Yield per period must be greater than -100%.")
    periods = np.arange(1, n + 1)
    coupon_cash = face * coupon_rate / frequency
    discount = np.power(1 + period_yield, periods)
    pv_coupon = coupon_cash / discount
    pv_face = face / discount[-1]
    price = float(np.sum(pv_coupon) + pv_face)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Bond price must be finite and positive.")
    macaulay = float(np.sum((periods / frequency) * pv_coupon) + (n / frequency) * pv_face) / price
    modified = macaulay / (1 + period_yield)
    if not np.isfinite([macaulay, modified]).all():
        raise ValueError("Bond duration produced non-finite values.")
    return {"price": price, "macaulay_duration": macaulay, "modified_duration": modified}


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
            try:
                price = _binomial_european_price(s0, k0, t0, r0, v0, steps, typ)
                st.metric("BINOMIAL OPTION VALUE",f"{price:.6f}")
                st.caption("CRR European binomial model; early exercise is not included.")
            except ValueError as exc:
                st.error(str(exc))
    with tabs[3]:
        face=st.number_input("Bond face value",value=1000.0,min_value=0.01)
        coupon=st.number_input("Annual coupon (%)",value=5.0,step=0.25)/100
        ytm=st.number_input("Yield to maturity (%)",value=4.5,step=0.25)/100
        maturity=st.number_input("Maturity (years)",value=5.0,min_value=0.1,step=0.5)
        frequency=st.selectbox("Coupon frequency",[1,2,4],index=1)
        if st.button("PRICE BOND"):
            try:
                result = _bond_price_duration(face, coupon, ytm, maturity, frequency)
                x,y,z=st.columns(3)
                x.metric("BOND PRICE",f"{result['price']:,.4f}"); y.metric("MACAULAY DURATION",f"{result['macaulay_duration']:.4f} years"); z.metric("MODIFIED DURATION",f"{result['modified_duration']:.4f}")
                st.caption("Assumes settlement at coupon-period boundary; excludes accrued interest, day-count conventions, calendars, convexity and credit spread.")
            except ValueError as exc:
                st.error(str(exc))
