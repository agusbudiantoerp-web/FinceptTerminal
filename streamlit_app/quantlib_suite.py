from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def quantlib_suite_page():
    st.title("QUANTITATIVE FINANCE & YIELD CURVE SUITE")
    st.caption("Transparent curve construction and fixed-income risk analytics. This is a lightweight analytical suite, not the QuantLib C++ library.")
    raw = st.text_area(
        "Zero-coupon curve inputs · tenor years, continuously compounded zero rate %",
        "0.25,4.20\n0.5,4.10\n1,3.95\n2,3.80\n3,3.75\n5,3.85\n7,4.00\n10,4.15\n20,4.35\n30,4.40",
        height=190,
    )
    try:
        points = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            tenor, rate = [float(x.strip()) for x in line.split(",")[:2]]
            if tenor <= 0 or not np.isfinite(tenor + rate):
                raise ValueError("Tenor must be positive and inputs finite.")
            points.append((tenor, rate / 100))
        curve = pd.DataFrame(points, columns=["Tenor (years)", "Zero rate"])
        curve = curve.sort_values("Tenor (years)").drop_duplicates("Tenor (years)")
        if len(curve) < 2:
            raise ValueError("At least two unique curve points are required.")
    except Exception as exc:
        st.error(f"Invalid curve input: {exc}")
        return
    tenors = curve["Tenor (years)"].to_numpy()
    zeros = curve["Zero rate"].to_numpy()
    curve["Discount Factor"] = np.exp(-zeros * tenors)
    curve["Continuous Forward (from prior node)"] = np.r_[np.nan, -np.diff(np.log(curve["Discount Factor"])) / np.diff(tenors)]
    st.subheader("Zero curve and discount factors")
    st.dataframe(curve.assign(**{"Zero rate":curve["Zero rate"]*100, "Continuous Forward (from prior node)":curve["Continuous Forward (from prior node)"]*100}), use_container_width=True, hide_index=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["Tenor (years)"], y=curve["Zero rate"]*100, mode="lines+markers", name="Zero rate"))
    fig.add_trace(go.Scatter(x=curve["Tenor (years)"], y=curve["Continuous Forward (from prior node)"]*100, mode="lines+markers", name="Node forward"))
    fig.update_layout(template="plotly_dark", height=370, title="Zero and segment forward rates", xaxis_title="Years", yaxis_title="Rate (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Interpolated discount factor")
    query_t = float(st.number_input("Target maturity (years)", min_value=0.01, value=4.0, step=0.25))
    zero_t = float(np.interp(query_t, tenors, zeros))
    discount_t = float(np.exp(-zero_t * query_t))
    a,b,c = st.columns(3)
    with a: st.metric("Interpolated zero rate", f"{zero_t*100:.4f}%")
    with b: st.metric("Discount factor", f"{discount_t:.8f}")
    with c: st.metric("Continuous zero yield", f"{zero_t*100:.4f}%")
    st.caption("Interpolation is linear in zero rates and flat-extrapolates beyond the first/last node. Supply market-calibrated instruments and conventions before using a curve for valuation.")
    st.subheader("Bond valuation and rate risk on curve")
    x,y,z = st.columns(3)
    with x: face = float(st.number_input("Face value", min_value=1.0, value=1000.0, step=100.0))
    with y: coupon = float(st.number_input("Annual coupon (%)", min_value=0.0, value=5.0, step=0.25))/100
    with z: maturity = float(st.number_input("Bond maturity (years)", min_value=0.25, value=5.0, step=0.25))
    freq = int(st.selectbox("Coupon frequency", [1,2,4,12], index=1))
    periods = max(1, int(round(maturity*freq)))
    times = np.arange(1, periods+1)/freq
    cashflows = np.full(periods, face*coupon/freq)
    cashflows[-1] += face
    zero_at_t = np.interp(times, tenors, zeros)
    dfs = np.exp(-zero_at_t*times)
    pv = cashflows*dfs
    price = float(pv.sum())
    macaulay = float(np.sum(times*pv)/price)
    bump = 0.0001
    up = float(np.sum(cashflows*np.exp(-(zero_at_t+bump)*times)))
    down = float(np.sum(cashflows*np.exp(-(zero_at_t-bump)*times)))
    dv01 = (down-up)/2
    modified_eff = dv01/(price*bump) if price else np.nan
    a,b,c,d = st.columns(4)
    for col,(label,value) in zip([a,b,c,d], [
        ("CURVE PV", f"{price:,.4f}"), ("MACAULAY DURATION", f"{macaulay:.4f}y"),
        ("EFFECTIVE DURATION", f"{modified_eff:.4f}"), ("DV01", f"{dv01:,.4f}")]):
        with col: st.metric(label,value)
    cashflow_frame = pd.DataFrame({"Time (years)":times,"Cash flow":cashflows,"Zero rate (%)":zero_at_t*100,"Discount factor":dfs,"Present value":pv})
    st.dataframe(cashflow_frame,use_container_width=True,hide_index=True)
    st.download_button("EXPORT CURVE & CASH FLOWS CSV",cashflow_frame.to_csv(index=False).encode("utf-8"),"quant_curve_cashflows.csv","text/csv")
    st.warning("Simplified continuous-compounding zero curve, linear zero-rate interpolation, periodic coupon schedule and parallel 1 bp shock. No bootstrapping from deposits/swaps/bonds, day-count calendars, business-day adjustment, accrued interest, convexity calibration, stochastic rates, swaps, CDS, or calibration engine.")
