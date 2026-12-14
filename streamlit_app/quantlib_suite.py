from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st




def calculate_curve_key_rate_risk(tenors, zero_rates, cashflow_times, cashflows, shocks_bps=None, bump_bps=1.0):
    """Reprice deterministic cash flows under single-node and user-defined curve shocks."""
    t = np.asarray(tenors, dtype=float)
    z = np.asarray(zero_rates, dtype=float)
    cf_t = np.asarray(cashflow_times, dtype=float)
    cf = np.asarray(cashflows, dtype=float)
    if t.ndim != 1 or z.ndim != 1 or len(t) != len(z) or len(t) < 2:
        raise ValueError("Curve tenors and rates must be matching 1-D arrays with at least two nodes.")
    if cf_t.ndim != 1 or cf.ndim != 1 or len(cf_t) != len(cf) or len(cf_t) == 0:
        raise ValueError("Cash-flow times and amounts must be matching non-empty arrays.")
    if not all(np.isfinite(x).all() for x in (t, z, cf_t, cf)):
        raise ValueError("Curve and cash-flow inputs must be finite.")
    if np.any(t <= 0) or np.any(np.diff(t) <= 0) or np.any(cf_t <= 0) or np.any(cf < 0) or cf.sum() <= 0:
        raise ValueError("Tenors and cash-flow times must be positive, tenors strictly increasing, and cash flows non-negative.")
    if not np.isfinite(bump_bps) or bump_bps <= 0:
        raise ValueError("Bump size must be positive and finite.")

    def price(rates):
        return float(np.sum(cf * np.exp(-np.interp(cf_t, t, rates) * cf_t)))

    base = price(z)
    if not np.isfinite(base) or base <= 0:
        raise ValueError("Base curve price must be positive and finite.")
    bump = bump_bps / 10000.0
    rows = []
    for i, node in enumerate(t):
        up_rates = z.copy()
        down_rates = z.copy()
        up_rates[i] += bump
        down_rates[i] -= bump
        up, down = price(up_rates), price(down_rates)
        rows.append({
            "Key tenor (years)": float(node),
            "Key rate duration": float((down - up) / (2.0 * base * bump)),
            "Key rate DV01": float((down - up) / 2.0),
            "Up-shock price": up,
            "Down-shock price": down,
        })
    parallel_up, parallel_down = price(z + bump), price(z - bump)
    parallel_duration = (parallel_down - parallel_up) / (2.0 * base * bump)
    convexity = (parallel_up + parallel_down - 2.0 * base) / (base * bump * bump)
    shocks = shocks_bps or {}
    shock_vector = np.zeros(len(t), dtype=float)
    for key, value in shocks.items():
        try:
            tenor, shock = float(key), float(value)
        except (TypeError, ValueError):
            raise ValueError("Shock keys must be curve tenors and values must be bps.")
        matches = np.flatnonzero(np.isclose(t, tenor, rtol=0, atol=1e-8))
        if len(matches) != 1:
            raise ValueError(f"Shock tenor {tenor:g} is not an exact curve node.")
        if not np.isfinite(shock):
            raise ValueError("Shock values must be finite.")
        shock_vector[matches[0]] = shock / 10000.0
    shocked = price(z + shock_vector)
    return {
        "base_price": base,
        "shocked_price": shocked,
        "scenario_pnl": shocked - base,
        "scenario_return_pct": (shocked / base - 1.0) * 100.0,
        "parallel_duration": float(parallel_duration),
        "parallel_convexity": float(convexity),
        "key_rates": rows,
        "shock_nodes_bps": {str(float(k)): float(v) for k, v in shocks.items()},
        "method": "Continuous zero-rate discounting; linear interpolation; central 1 bp parallel and single-node bumps.",
    }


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
    st.subheader("Key-Rate Duration, Convexity & Curve Scenario Lab")
    st.caption("Reprices bond cash flows under individual 1 bp curve-node bumps and user-defined node shocks.")
    shock_raw = st.text_area("Curve shocks by exact tenor node · JSON · basis points", '{ "1": -25, "2": -15, "5": 10, "10": 20 }', height=90, key="ql_key_rate_shocks")
    if st.button("CALCULATE KEY-RATE RISK & SCENARIO", type="primary", key="ql_run_key_rate"):
        try:
            shocks = json.loads(shock_raw)
            if not isinstance(shocks, dict):
                raise ValueError("Curve shocks must be a JSON object keyed by exact curve tenor.")
            st.session_state["ql_curve_risk"] = calculate_curve_key_rate_risk(tenors, zeros, times, cashflows, shocks_bps=shocks)
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Curve risk input error: {exc}")
    risk = st.session_state.get("ql_curve_risk")
    if risk:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("BASE CURVE PV", f"{risk['base_price']:,.4f}")
        q2.metric("SHOCKED CURVE PV", f"{risk['shocked_price']:,.4f}")
        q3.metric("SCENARIO P&L", f"{risk['scenario_pnl']:,.4f}", f"{risk['scenario_return_pct']:.3f}%")
        q4.metric("PARALLEL DURATION", f"{risk['parallel_duration']:.4f}")
        st.metric("PARALLEL CONVEXITY", f"{risk['parallel_convexity']:.4f}")
        key_frame = pd.DataFrame(risk["key_rates"])
        st.dataframe(key_frame, use_container_width=True, hide_index=True)
        st.download_button("EXPORT KEY-RATE RISK CSV", key_frame.to_csv(index=False).encode("utf-8"), "ulil_key_rate_risk.csv", "text/csv")
        st.download_button("EXPORT CURVE SCENARIO JSON", json.dumps(risk, indent=2).encode("utf-8"), "ulil_curve_scenario.json", "application/json")
        st.caption(risk["method"])
    st.warning("Curve inputs remain user-supplied; interpolation is linear in zero rates and flat-extrapolates beyond the nodes. Key-rate bumps are central 1 bp single-node shifts; scenario shocks apply to exact supplied tenor nodes. No market calibration, accrued interest, day-count/calendar engine, or live trading.")
