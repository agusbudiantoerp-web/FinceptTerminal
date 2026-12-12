from __future__ import annotations

import pandas as pd
import streamlit as st

from bond_ladder_ldi import analyze_bond_ladder, build_dated_cashflow_matching, analyze_ldi_rate_scenarios


BOND_SAMPLE = pd.DataFrame([
    {"bond_id":"IDGOV-2028", "coupon_rate":0.055, "maturity_date":"2028-12-31", "face_value":1000000, "quantity":10, "frequency":2},
    {"bond_id":"IDGOV-2030", "coupon_rate":0.0625, "maturity_date":"2030-06-30", "face_value":1000000, "quantity":5, "frequency":1},
])
LIABILITY_SAMPLE = pd.DataFrame([
    {"liability_id":"LIAB-2027", "due_date":"2027-12-31", "amount":5000000},
    {"liability_id":"LIAB-2029", "due_date":"2029-12-31", "amount":8000000},
])


def bond_ladder_ldi_page():
    st.title("INSTITUTIONAL BOND LADDER & LIABILITY-DRIVEN INVESTMENT")
    st.caption("Project bond coupon/principal cashflows, compare dated liability obligations, measure annual funding coverage and estimate discounted asset-liability duration gap and surplus DV01.")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("DOWNLOAD BOND HOLDINGS TEMPLATE", BOND_SAMPLE.to_csv(index=False).encode(), "ulil_bond_ladder_holdings.csv", "text/csv")
    with c2:
        st.download_button("DOWNLOAD LIABILITY TEMPLATE", LIABILITY_SAMPLE.to_csv(index=False).encode(), "ulil_liability_schedule.csv", "text/csv")
    as_of = st.date_input("Valuation date", value=pd.Timestamp.today().date(), key="ulil_ldi_asof")
    a = st.file_uploader("Bond holdings CSV", type=["csv"], key="ulil_ldi_assets")
    l = st.file_uploader("Liability schedule CSV", type=["csv"], key="ulil_ldi_liabilities")
    try:
        assets = pd.read_csv(a) if a is not None else BOND_SAMPLE.copy()
        liabilities = pd.read_csv(l) if l is not None else LIABILITY_SAMPLE.copy()
    except Exception as exc:
        st.error(f"CSV read error: {exc}")
        return
    st.subheader("Bond holdings")
    st.dataframe(assets, use_container_width=True, hide_index=True)
    st.subheader("Liability schedule")
    st.dataframe(liabilities, use_container_width=True, hide_index=True)
    x, y = st.columns(2)
    with x:
        discount_rate = st.number_input("Annual effective discount rate (%)", min_value=-99.0, max_value=100.0, value=5.0, step=0.25) / 100
    with y:
        shock = st.number_input("Parallel rate shock (bps)", min_value=1.0, max_value=2000.0, value=100.0, step=25.0)
    if st.button("RUN BOND LADDER & ALM ANALYSIS", type="primary", use_container_width=True):
        try:
            cashflows, liability_flows, ladder, summary = analyze_bond_ladder(
                assets, liabilities, as_of, discount_rate, shock
            )
            dated_matching, matching_metrics = build_dated_cashflow_matching(cashflows, liability_flows)
            rate_scenarios = analyze_ldi_rate_scenarios(assets, liabilities, as_of, discount_rate)
            st.session_state["ulil_ldi_results"] = (cashflows, liability_flows, ladder, summary)
            st.session_state["ulil_ldi_dated_matching"] = dated_matching
            st.session_state["ulil_ldi_matching_metrics"] = matching_metrics
            st.session_state["ulil_ldi_rate_scenarios"] = rate_scenarios
            st.success("Bond ladder and liability matching analysis completed.")
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
    if "ulil_ldi_results" in st.session_state:
        cashflows, liability_flows, ladder, summary = st.session_state["ulil_ldi_results"]
        cols = st.columns(4)
        cols[0].metric("Asset PV", f"{summary['asset_pv']:,.2f}")
        cols[1].metric("Liability PV", f"{summary['liability_pv']:,.2f}")
        cols[2].metric("Economic surplus", f"{summary['economic_surplus']:,.2f}")
        cols[3].metric("Duration gap", f"{summary['duration_gap_years']:.3f} years")
        st.write({k:v for k,v in summary.items() if k not in {"asset_pv","liability_pv","economic_surplus","duration_gap_years"}})

        st.subheader("Dated Cashflow Matching & Funding Coverage")
        match_metrics = st.session_state.get("ulil_ldi_matching_metrics", {})
        mc = st.columns(4)
        mc[0].metric("Minimum cumulative surplus", f"{match_metrics.get('minimum_cumulative_surplus', 0):,.2f}")
        coverage = match_metrics.get("minimum_cumulative_coverage")
        mc[1].metric("Minimum cumulative coverage", f"{coverage:.2%}" if pd.notna(coverage) else "N/A")
        mc[2].metric("Cashflow matched", "YES" if match_metrics.get("fully_cashflow_matched") else "NO")
        mc[3].metric("First funding shortfall", match_metrics.get("first_funding_shortfall_date") or "None")
        st.dataframe(st.session_state.get("ulil_ldi_dated_matching", pd.DataFrame()), use_container_width=True, hide_index=True)
        st.download_button("EXPORT DATED MATCHING CSV", st.session_state.get("ulil_ldi_dated_matching", pd.DataFrame()).to_csv(index=False).encode(), "ulil_dated_cashflow_matching.csv", "text/csv")
        st.subheader("Parallel Rate / Economic Surplus Sensitivity")
        st.dataframe(st.session_state.get("ulil_ldi_rate_scenarios", pd.DataFrame()), use_container_width=True, hide_index=True)
        st.download_button("EXPORT ALM RATE SCENARIOS CSV", st.session_state.get("ulil_ldi_rate_scenarios", pd.DataFrame()).to_csv(index=False).encode(), "ulil_alm_rate_scenarios.csv", "text/csv")
        st.subheader("Annual cashflow ladder")
        st.dataframe(ladder, use_container_width=True, hide_index=True)
        st.subheader("Projected bond cashflows")
        st.dataframe(cashflows, use_container_width=True, hide_index=True)
        st.subheader("Liability cashflows")
        st.dataframe(liability_flows, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CASHFLOW LADDER CSV", ladder.to_csv(index=False).encode(), "ulil_bond_liability_ladder.csv", "text/csv")
        st.download_button("EXPORT ASSET CASHFLOWS CSV", cashflows.to_csv(index=False).encode(), "ulil_projected_bond_cashflows.csv", "text/csv")
        st.download_button("EXPORT LIABILITY CASHFLOWS CSV", liability_flows.to_csv(index=False).encode(), "ulil_projected_liability_cashflows.csv", "text/csv")
    st.caption("Limitations: base-currency schedules only; coupon dates are generated backwards from maturity at regular 1/2/4/12 frequency; no accrued coupon, stub-period/day-count, holidays, settlement lag, default, reinvestment, optionality, taxes or market-value mark-to-market. Annual buckets are calendar years. Discount rate is a user-supplied flat effective rate; this is a planning/ALM diagnostic, not a regulated actuarial valuation.")
