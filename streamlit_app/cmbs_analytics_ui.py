from __future__ import annotations

import pandas as pd
import streamlit as st

from cmbs_analytics import sample_cmbs_loans, validate_cmbs_loans, project_cmbs_pool, run_cmbs_tranche_waterfall, cmbs_maturity_ladder


def institutional_cmbs_page():
    st.markdown("## INSTITUTIONAL CMBS ANALYTICS")
    st.caption("Commercial mortgage pool, property underwriting, DSCR/LTV, maturity balloon risk, defeasance assumptions and sequential-pay waterfall. Deterministic scenario analytics; not a rating-agency model.")
    template = sample_cmbs_loans()
    upload = st.file_uploader("Upload commercial mortgage tape CSV", type=["csv"], key="cmbs_loan_tape")
    loans = pd.read_csv(upload) if upload else template.copy()
    try:
        checked = validate_cmbs_loans(loans)
        st.dataframe(checked, use_container_width=True, height=220)
        st.download_button("DOWNLOAD CMBS LOAN TAPE TEMPLATE", template.to_csv(index=False).encode(), "cmbs_loan_tape_template.csv", "text/csv")
        st.markdown("### PROPERTY UNDERWRITING / MATURITY PROFILE")
        st.dataframe(cmbs_maturity_ladder(loans), use_container_width=True, hide_index=True)
        a,b,c,d = st.columns(4)
        with a: months = st.number_input("Projection months", 1, 600, 120, key="cmbs_months")
        with b: cpr = st.slider("CPR (%)", 0.0, 30.0, 2.0, .5)/100
        with c: dscr_floor = st.number_input("DSCR trigger", .1, 5.0, 1.20, .05)
        with d: ltv_ceiling = st.number_input("LTV trigger", .1, 2.0, .75, .05)
        e,f,g,h = st.columns(4)
        with e: noi_stress = st.number_input("NOI stress multiplier", 0.0, 2.0, 1.0, .05)
        with f: value_stress = st.number_input("Property value multiplier", .1, 2.0, 1.0, .05)
        with g: default_mult = st.number_input("Default multiplier", 0.0, 20.0, 1.0, .25)
        with h: recovery_haircut = st.slider("Recovery haircut (%)", 0.0, 100.0, 0.0, 5.0)/100
        defeasance = st.slider("Prepayment defeasance share (%)", 0.0, 100.0, 0.0, 5.0)/100
        total = float(checked.balance.sum())
        stack = pd.DataFrame([
            ["Class A Senior",1,total*.70,.050],
            ["Class B Mezzanine",2,total*.15,.065],
            ["Class C Subordinate",3,total*.08,.085],
            ["Class X / Residual",4,total*.04,0.0],
        ], columns=["tranche","seniority","initial_balance","coupon"])
        tr_upload = st.file_uploader("Optional CMBS tranche structure CSV", type=["csv"], key="cmbs_tranche_tape")
        tranches = pd.read_csv(tr_upload) if tr_upload else stack
        st.markdown("### CMBS CAPITAL STRUCTURE")
        st.dataframe(tranches, use_container_width=True)
        fee = st.number_input("Servicing fee (bps p.a.)", 0.0, 500.0, 35.0, 5.0)
        if st.button("RUN CMBS UNDERWRITING & WATERFALL", type="primary", use_container_width=True):
            pool = project_cmbs_pool(loans, int(months), cpr, dscr_floor, ltv_ceiling,
                noi_stress, value_stress, default_mult, recovery_haircut, defeasance)
            detail, summary = run_cmbs_tranche_waterfall(pool, tranches, fee)
            st.session_state["cmbs_pool_projection"] = pool
            st.session_state["cmbs_tranche_detail"] = detail
            st.session_state["cmbs_tranche_summary"] = summary
    except Exception as exc:
        st.error(str(exc))
    if "cmbs_pool_projection" in st.session_state:
        pool = st.session_state["cmbs_pool_projection"]
        detail = st.session_state["cmbs_tranche_detail"]
        summary = st.session_state["cmbs_tranche_summary"]
        x,y,z,w = st.columns(4)
        x.metric("Initial pool", f"{pool.opening_balance.iloc[0]:,.0f}")
        y.metric("Ending pool", f"{pool.closing_balance.iloc[-1]:,.0f}")
        z.metric("Balloon maturities", f"{pool.balloon_maturities.sum():,.0f}")
        w.metric("Net credit losses", f"{pool.net_credit_loss.sum():,.0f}")
        st.markdown("### MONTHLY CMBS POOL CASHFLOWS")
        st.dataframe(pool, use_container_width=True, hide_index=True)
        st.markdown("### SEQUENTIAL-PAY TRANCHES / CREDIT LOSSES / WAL")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.dataframe(detail, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CMBS POOL PROJECTION", pool.to_csv(index=False).encode(), "cmbs_pool_projection.csv", "text/csv")
        st.download_button("EXPORT CMBS TRANCHE CASHFLOWS", detail.to_csv(index=False).encode(), "cmbs_tranche_cashflows.csv", "text/csv")
        st.download_button("EXPORT CMBS TRANCHE SUMMARY", summary.to_csv(index=False).encode(), "cmbs_tranche_summary.csv", "text/csv")
