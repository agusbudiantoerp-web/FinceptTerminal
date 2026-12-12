from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from fixed_income_portfolio_intelligence import analyze_bond_universe, stress_curve_portfolio, stress_curve_scenarios


BOND_TEMPLATE = pd.DataFrame([
    {"bond_id":"IDGOV-2Y", "coupon_rate":0.055, "maturity_years":2.0, "face_value":1000000,
     "ytm":0.057, "frequency":2, "market_value":980000, "credit_spread_bps":0},
    {"bond_id":"IDGOV-10Y", "coupon_rate":0.0625, "maturity_years":10.0, "face_value":1000000,
     "ytm":0.064, "frequency":2, "market_value":950000, "credit_spread_bps":0},
    {"bond_id":"CORP-5Y", "coupon_rate":0.0725, "maturity_years":5.0, "face_value":1000000,
     "ytm":0.082, "frequency":2, "market_value":930000, "credit_spread_bps":180},
])
CURVE_TEMPLATE = pd.DataFrame({
    "tenor_years":[0.25,0.5,1,2,3,5,7,10,15,20,30],
    "zero_rate":[0.052,0.053,0.054,0.055,0.056,0.058,0.06,0.062,0.063,0.064,0.065],
})


def fixed_income_portfolio_intelligence_page():
    st.title("INSTITUTIONAL FIXED-INCOME & BOND PORTFOLIO INTELLIGENCE")
    st.caption("Bond cash-flow valuation, yield inversion, duration/convexity/DV01, curve-node key-rate risk and rate/credit spread stress. Upload actual holdings and a zero curve; sample rows are illustrative only.")
    left, right = st.columns(2)
    with left:
        st.download_button("DOWNLOAD BOND CSV TEMPLATE", BOND_TEMPLATE.to_csv(index=False).encode(), "ulil_bond_holdings_template.csv", "text/csv")
    with right:
        st.download_button("DOWNLOAD ZERO CURVE TEMPLATE", CURVE_TEMPLATE.to_csv(index=False).encode(), "ulil_zero_curve_template.csv", "text/csv")
    uploaded = st.file_uploader("Bond holdings CSV", type=["csv"], key="fi_portfolio_bonds_upload")
    if uploaded is not None:
        try:
            bonds = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Cannot read bond CSV: {exc}")
            return
    else:
        bonds = BOND_TEMPLATE.copy()
        st.info("Showing an illustrative bond universe. Upload your own CSV for actual analysis.")
    st.subheader("Bond universe")
    st.dataframe(bonds, use_container_width=True, hide_index=True)
    curve_file = st.file_uploader("Optional zero curve CSV (tenor_years, zero_rate as decimal)", type=["csv"], key="fi_portfolio_curve_upload")
    if curve_file is not None:
        try:
            curve = pd.read_csv(curve_file)
        except Exception as exc:
            st.error(f"Cannot read curve CSV: {exc}")
            return
    else:
        curve = CURVE_TEMPLATE.copy()
    st.subheader("Zero curve")
    st.dataframe(curve, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        rate_shock = st.number_input("Parallel rate shock (bps)", min_value=-1000.0, max_value=3000.0, value=100.0, step=25.0)
    with c2:
        spread_shock = st.number_input("Credit spread widening (bps)", min_value=0.0, max_value=3000.0, value=100.0, step=25.0)
    with c3:
        krd_bump = st.number_input("Key-rate bump (bps)", min_value=0.1, max_value=100.0, value=1.0, step=0.5)
    if st.button("RUN INSTITUTIONAL BOND PORTFOLIO ANALYSIS", type="primary", use_container_width=True):
        try:
            detail, portfolio, key_rates = analyze_bond_universe(bonds, curve, key_rate_bump_bps=krd_bump)
            stress = stress_curve_portfolio(bonds, curve, rate_shock, spread_shock)
            curve_scenarios = stress_curve_scenarios(bonds, curve, abs(rate_shock), spread_shock)
            stress_summary = curve_scenarios.groupby("Scenario", as_index=False).agg(
                Portfolio_PnL=("Combined Shock P&L", "sum"),
                Rate_PnL=("Rate Shock P&L", "sum"),
                Spread_PnL=("Spread Shock P&L", "sum"),
                Market_Value=("Market Value", "sum"),
            )
            stress_summary["Portfolio Return %"] = stress_summary["Portfolio_PnL"] / stress_summary["Market_Value"] * 100.0
            st.session_state["ulil_fi_detail"] = detail
            st.session_state["ulil_fi_portfolio"] = portfolio
            st.session_state["ulil_fi_krd"] = key_rates
            st.session_state["ulil_fi_stress"] = stress
            st.session_state["ulil_fi_curve_scenarios"] = curve_scenarios
            st.session_state["ulil_fi_stress_summary"] = stress_summary
            st.success("Bond portfolio analytics completed.")
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
    if "ulil_fi_portfolio" in st.session_state:
        p = st.session_state["ulil_fi_portfolio"]
        st.subheader("Portfolio risk summary")
        cols = st.columns(4)
        cols[0].metric("Market value", f"{p['market_value']:,.2f}")
        cols[1].metric("Modified duration", f"{p['weighted_modified_duration']:.3f} years")
        cols[2].metric("Portfolio DV01", f"{p['portfolio_dv01']:,.2f}")
        cols[3].metric("Weighted YTM", f"{p['weighted_yield_to_maturity']*100:.3f}%")
        st.write({k:v for k,v in p.items() if k != "key_rate_dv01"})
        st.subheader("Bond-level pricing & risk")
        st.dataframe(st.session_state["ulil_fi_detail"], use_container_width=True, hide_index=True)
        st.subheader("Key-rate DV01 by curve node")
        st.dataframe(st.session_state["ulil_fi_krd"], use_container_width=True, hide_index=True)
        st.subheader("Repricing stress results")
        st.dataframe(st.session_state["ulil_fi_stress"], use_container_width=True, hide_index=True)
        st.subheader("Non-parallel yield-curve stress scenarios")
        st.caption("Full cashflow repricing under parallel, steepener, flattener and butterfly node shocks, with separate credit-spread widening.")
        st.dataframe(st.session_state["ulil_fi_stress_summary"], use_container_width=True, hide_index=True)
        st.dataframe(st.session_state["ulil_fi_curve_scenarios"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT BOND RISK DETAIL CSV", st.session_state["ulil_fi_detail"].to_csv(index=False).encode(), "ulil_bond_risk_detail.csv", "text/csv")
        st.download_button("EXPORT KEY-RATE DV01 CSV", st.session_state["ulil_fi_krd"].to_csv(index=False).encode(), "ulil_key_rate_dv01.csv", "text/csv")
        st.download_button("EXPORT STRESS RESULTS CSV", st.session_state["ulil_fi_stress"].to_csv(index=False).encode(), "ulil_bond_stress_results.csv", "text/csv")
        st.download_button("EXPORT CURVE SCENARIO RESULTS CSV", st.session_state["ulil_fi_curve_scenarios"].to_csv(index=False).encode(), "ulil_curve_stress_scenarios.csv", "text/csv")
    st.caption("Conventions and limitations: annual nominal coupon/YTM with periodic compounding for bond risk; user-supplied continuously compounded zero rates for curve valuation; linear zero-rate interpolation with flat endpoint extrapolation; simplified regular coupon schedule without settlement date, accrued-interest/clean-dirty price, business-day calendar or day-count conventions. Credit spread is a parallel additive spread assumption, not a calibrated Z-spread or default model. No live quotes, ratings, custody feed or trade execution.")
