from __future__ import annotations

import pandas as pd
import streamlit as st

from securitization_abs_analytics import sample_abs_assets, run_abs_waterfall, abs_tranche_summary


def institutional_abs_page():
    st.markdown("## INSTITUTIONAL SECURITIZATION & ABS ANALYTICS")
    st.caption("Asset-backed securities pool, credit enhancement, reserve mechanics and tranche waterfall. Scenario analytics, not trustee-calculated transaction cashflows.")
    with st.expander("ASSET POOL / RECEIVABLES", expanded=True):
        template = sample_abs_assets()
        upload = st.file_uploader("Upload asset-level CSV", type=["csv"], key="abs_assets_upload")
        assets = pd.read_csv(upload) if upload else template.copy()
        st.dataframe(assets, use_container_width=True, height=190)
        st.download_button("DOWNLOAD ASSET POOL TEMPLATE", template.to_csv(index=False).encode(), "abs_asset_pool_template.csv", "text/csv")
    pool_total = float(pd.to_numeric(assets.get("balance", pd.Series(dtype=float)), errors="coerce").sum())
    st.markdown("### SECURITIZATION CAPITAL STACK")
    default_stack = pd.DataFrame([
        ["Class A Senior", 1, pool_total*.70, .055],
        ["Class B Mezzanine", 2, pool_total*.15, .075],
        ["Class C Junior", 3, pool_total*.07, .095],
        ["Residual Equity", 4, pool_total*.03, .0],
    ], columns=["tranche", "seniority", "initial_balance", "coupon"])
    tranche_upload = st.file_uploader("Optional tranche structure CSV", type=["csv"], key="abs_tranches_upload")
    tranches = pd.read_csv(tranche_upload) if tranche_upload else default_stack
    st.dataframe(tranches, use_container_width=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1: horizon = st.number_input("Projection years", 1, 30, 7, key="abs_horizon")
    with c2: fees = st.number_input("Annual servicing fees", min_value=0.0, value=75000.0, step=5000.0)
    with c3: reserve_pct = st.number_input("Reserve target (% pool)", 0.0, .50, .02, .01, format="%.2f")
    with c4: oc = st.number_input("OC trigger", min_value=.01, value=1.10, step=.05)
    c5,c6,c7 = st.columns(3)
    with c5: default_stress = st.number_input("Default multiplier", min_value=0.0, value=1.0, step=.25)
    with c6: recovery_haircut = st.slider("Recovery haircut", 0.0, 1.0, 0.0, .05)
    with c7: prepay_stress = st.number_input("Prepayment multiplier", min_value=0.0, value=1.0, step=.25)
    if st.button("RUN ABS / SECURITIZATION WATERFALL", type="primary", use_container_width=True):
        try:
            pool, cash, _ = run_abs_waterfall(assets, tranches, int(horizon), fees, reserve_pct, oc, default_stress, recovery_haircut, prepay_stress)
            st.session_state["abs_pool_projection"] = pool
            st.session_state["abs_tranche_cashflows"] = cash
            st.session_state["abs_tranche_summary"] = abs_tranche_summary(cash)
        except Exception as exc:
            st.error(str(exc))
    if "abs_pool_projection" in st.session_state:
        pool = st.session_state["abs_pool_projection"]
        cash = st.session_state["abs_tranche_cashflows"]
        summary = st.session_state["abs_tranche_summary"]
        st.markdown("### CREDIT ENHANCEMENT & PERFORMANCE")
        m = st.columns(4)
        m[0].metric("Initial assets", f"{pool.opening_pool.iloc[0]:,.0f}")
        m[1].metric("Ending assets", f"{pool.closing_pool.iloc[-1]:,.0f}")
        m[2].metric("Reserve balance", f"{pool.reserve_closing.iloc[-1]:,.0f}")
        m[3].metric("Trigger breach years", int(pool.trigger_breach.sum()))
        st.dataframe(pool, use_container_width=True, hide_index=True)
        st.markdown("### TRANCHES / LOSS ALLOCATION / WAL")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.dataframe(cash, use_container_width=True, hide_index=True)
        st.download_button("EXPORT POOL PROJECTION", pool.to_csv(index=False).encode(), "abs_pool_projection.csv", "text/csv")
        st.download_button("EXPORT TRANCHE CASHFLOWS", cash.to_csv(index=False).encode(), "abs_tranche_cashflows.csv", "text/csv")
        st.download_button("EXPORT TRANCHES SUMMARY", summary.to_csv(index=False).encode(), "abs_tranche_summary.csv", "text/csv")
    with st.expander("MODEL SCOPE & LIMITATIONS"):
        st.write("Includes asset-level default, recovery, prepayment and maturity projections; servicing fees; reserve target and reserve draw; OC trigger; excess-spread diversion; sequential principal paydown; reverse-seniority realized loss allocation; subordination and credit-enhancement diagnostics.")
        st.write("Annual deterministic model with simplified cash timing. No asset-level amortization schedules, revolving period/replenishment eligibility, delinquency roll rates, charge-offs timing, servicing advances, taxes, detailed fee priority, turbo triggers, interest carry-forward, excess spread trapping by legal documents, reserve release rules, clean-up calls, swaps, liquidity facilities, rating-agency stresses, correlation, live data or indenture-specific rules. ABS/MBS structures differ materially; validate transaction documents.")
