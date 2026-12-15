from __future__ import annotations

import pandas as pd
import streamlit as st

from debt_refinancing_analysis import LOAN_FIELDS, OFFER_FIELDS, analyze_refinancing_options


def debt_refinancing_page():
    st.title("Debt Prepayment & Refinancing Decision Engine")
    st.caption("Compares user-supplied refinancing offers with the remaining debt cash-flow present value. Results are scenario estimates, not lender quotes, tax/legal advice or execution instructions.")
    with st.expander("CSV templates"):
        st.download_button("Loan register template", pd.DataFrame(columns=LOAN_FIELDS).to_csv(index=False), "refinancing_loans_template.csv", key="refi_loan_template")
        st.download_button("Refinancing offers template", pd.DataFrame(columns=OFFER_FIELDS).to_csv(index=False), "refinancing_offers_template.csv", key="refi_offer_template")
    a, b = st.columns(2)
    loan_file = a.file_uploader("Existing loan register", type="csv", key="refi_loans")
    offer_file = b.file_uploader("Refinancing offers", type="csv", key="refi_offers")
    if not loan_file or not offer_file:
        st.info("Upload the existing loan register and one or more refinancing offers to run the comparison.")
        st.markdown("**Model:** monthly level-payment amortization, discounted monthly at each loan's supplied discount rate; prepayment penalty and closing costs are added at time zero.")
        return
    try:
        result = analyze_refinancing_options(pd.read_csv(loan_file), pd.read_csv(offer_file))
    except Exception as exc:
        st.error(f"Validation failed: {exc}")
        return
    offers = result["offers"]
    best = result["best_offer_by_loan"]
    x, y, z, w = st.columns(4)
    x.metric("Loans assessed", offers["Loan ID"].nunique())
    y.metric("Offers compared", len(offers))
    z.metric("Positive PV savings", int((offers["PV Savings"] > 0.01).sum()))
    w.metric("Aggregate PV savings", f"{offers['PV Savings'].sum():,.2f}")
    tabs = st.tabs(["Offer comparison", "Best offer by loan", "Currency summary", "Methodology & exports"])
    with tabs[0]:
        st.dataframe(offers, use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(best, use_container_width=True, hide_index=True)
    with tabs[2]:
        st.dataframe(result["summary"], use_container_width=True, hide_index=True)
    with tabs[3]:
        st.markdown("- Monthly level-payment schedule; no irregular amortization, floating-rate reset, fees beyond supplied inputs, tax deductibility, hedging, or optionality is modeled.\n- Currency silos are kept separate; no FX conversion or cross-currency netting.\n- Discount rates are user-supplied assumptions; results are sensitive to curve and timing assumptions.")
        for key, frame in result.items():
            st.download_button(f"Export {key}", frame.to_csv(index=False), f"debt_refinancing_{key}.csv", key=f"refi_export_{key}")
