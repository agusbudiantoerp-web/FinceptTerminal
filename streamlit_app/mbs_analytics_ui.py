from __future__ import annotations

import pandas as pd
import streamlit as st

from mbs_analytics import sample_mortgage_pool, project_mortgage_pool, build_mbs_tranches, prepayment_sensitivity


def institutional_mbs_page():
    st.markdown("## INSTITUTIONAL MORTGAGE-BACKED SECURITIES ANALYTICS")
    st.caption("Mortgage pool cashflows, CPR/SMM, PSA benchmark, pass-through and sequential-pay tranche analytics. Deterministic scenario model, not agency prepayment data.")
    template = sample_mortgage_pool()
    upload = st.file_uploader("Upload mortgage tape CSV", type=["csv"], key="mbs_loan_tape")
    loans = pd.read_csv(upload) if upload else template.copy()
    st.dataframe(loans, use_container_width=True, height=190)
    st.download_button("DOWNLOAD MORTGAGE TAPE TEMPLATE", template.to_csv(index=False).encode(), "mbs_mortgage_tape_template.csv", "text/csv")
    c1,c2,c3,c4 = st.columns(4)
    with c1: months = st.number_input("Projection months", 1, 600, 360, key="mbs_months")
    with c2: mode = st.selectbox("Prepayment model", ["CPR", "PSA"], key="mbs_mode")
    with c3: cpr = st.slider("CPR (%)", 0.0, 40.0, 6.0, .5) / 100
    with c4: psa = st.number_input("PSA speed (%)", 0.0, 500.0, 100.0, 10.0) / 100
    c5,c6 = st.columns(2)
    with c5: default_mult = st.number_input("Default stress multiplier", 0.0, 20.0, 1.0, .25)
    with c6: recovery_haircut = st.slider("Recovery haircut (%)", 0.0, 100.0, 0.0, 5.0) / 100
    pool_balance = float(pd.to_numeric(loans.get("balance", pd.Series(dtype=float)), errors="coerce").sum())
    st.markdown("### MBS CAPITAL STRUCTURE")
    stack = pd.DataFrame([
        ["Class A Senior", 1, pool_balance*.75, .045],
        ["Class B Mezzanine", 2, pool_balance*.15, .060],
        ["Residual", 3, pool_balance*.05, .0],
    ], columns=["tranche","seniority","initial_balance","coupon"])
    tr_upload = st.file_uploader("Optional tranche structure CSV", type=["csv"], key="mbs_tranche_tape")
    tranches = pd.read_csv(tr_upload) if tr_upload else stack
    st.dataframe(tranches, use_container_width=True)
    fee = st.number_input("Servicing fee (bps per annum)", 0.0, 500.0, 25.0, 5.0)
    if st.button("RUN MBS CASHFLOW & WATERFALL", type="primary", use_container_width=True):
        try:
            pool = project_mortgage_pool(loans, int(months), cpr, psa, mode, default_mult, recovery_haircut)
            detail, summary = build_mbs_tranches(pool, tranches, fee)
            st.session_state["mbs_pool_projection"] = pool
            st.session_state["mbs_tranche_detail"] = detail
            st.session_state["mbs_tranche_summary"] = summary
            st.session_state["mbs_prepayment_sensitivity"] = prepayment_sensitivity(
                loans, int(months), cpr, psa, default_mult, recovery_haircut)
        except Exception as exc:
            st.error(str(exc))
    if "mbs_pool_projection" in st.session_state:
        pool = st.session_state["mbs_pool_projection"]
        detail = st.session_state["mbs_tranche_detail"]
        summary = st.session_state["mbs_tranche_summary"]
        sensitivity = st.session_state["mbs_prepayment_sensitivity"]
        a,b,c,d = st.columns(4)
        a.metric("Initial pool", f"{pool.opening_balance.iloc[0]:,.0f}")
        c.metric("Ending pool", f"{pool.closing_balance.iloc[-1]:,.0f}")
        b.metric("Cumulative principal", f"{pool.total_principal.sum():,.0f}")
        d.metric("Cumulative defaults", f"{pool.defaults.sum():,.0f}")
        st.markdown("### MONTHLY POOL / PASS-THROUGH CASHFLOWS")
        st.dataframe(pool, use_container_width=True, hide_index=True)
        st.markdown("### PREPAYMENT SPEED / EXTENSION-CONTRACTION SENSITIVITY")
        st.dataframe(sensitivity, use_container_width=True, hide_index=True)
        st.markdown("### TRANCHE PRINCIPAL / INTEREST / LOSS / WAL")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.dataframe(detail, use_container_width=True, hide_index=True)
        st.download_button("EXPORT MBS POOL CASHFLOWS", pool.to_csv(index=False).encode(), "mbs_pool_cashflows.csv", "text/csv")
        st.download_button("EXPORT MBS TRANCHE SUMMARY", summary.to_csv(index=False).encode(), "mbs_tranche_summary.csv", "text/csv")
        st.download_button("EXPORT PREPAYMENT SENSITIVITY", sensitivity.to_csv(index=False).encode(), "mbs_prepayment_sensitivity.csv", "text/csv")
