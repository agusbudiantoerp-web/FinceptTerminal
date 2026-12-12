from __future__ import annotations

import pandas as pd
import streamlit as st

from credit_index_tranche_analytics import sample_tranche_positions, tranche_expected_loss, tranche_portfolio, tranche_sensitivity


def institutional_credit_tranche_page():
    st.title("INSTITUTIONAL CREDIT INDEX & TRANCHES")
    st.caption("Synthetic index tranche loss analytics using a one-factor Gaussian copula and homogeneous obligor pool.")
    pricing, book = st.tabs(["INDEX & TRANCHES", "PORTFOLIO TRANCHE BOOK"])
    with pricing:
        a, b, c = st.columns(3)
        with a:
            pool = st.number_input("Number of reference obligors", min_value=2, max_value=5000, value=125, step=1)
            pd_rate = st.number_input("Cumulative default probability (%)", min_value=0.01, max_value=99.0, value=2.5, step=0.25) / 100
        with b:
            recovery = st.number_input("Recovery rate (%)", min_value=0.0, max_value=99.9, value=40.0, step=1.0) / 100
            correlation = st.number_input("Asset correlation (%)", min_value=0.0, max_value=99.0, value=20.0, step=1.0) / 100
        with c:
            maturity = st.number_input("Horizon (years)", min_value=0.25, max_value=30.0, value=5.0, step=0.25)
            attachment = st.number_input("Attachment point (%)", min_value=0.0, max_value=99.0, value=3.0, step=1.0) / 100
        detachment = st.number_input("Detachment point (%)", min_value=0.1, max_value=100.0, value=7.0, step=1.0) / 100
        if attachment >= detachment:
            st.error("Detachment must exceed attachment.")
        else:
            v = tranche_expected_loss(int(pool), pd_rate, recovery, correlation, attachment, detachment, maturity)
            cols = st.columns(5)
            metrics = [("EXPECTED TRANCHE LOSS", f'{v["expected_tranche_loss_pct"]:.2f}%'), ("LOSS / POOL NOTIONAL", f'{v["expected_tranche_loss_pct_of_pool"]:.3f}%'), ("TRANCHE WIDTH", f'{v["tranche_width"]:.1%}'), ("POOL EXPECTED LOSS", f'{v["unconditional_expected_pool_loss"]:.2%}'), ("ASSET CORRELATION", f'{correlation:.1%}')]
            for col, (label, value) in zip(cols, metrics):
                col.metric(label, value)
            st.write(f'**Attachment / detachment:** {attachment:.1%} / {detachment:.1%} · **Expected tranche loss per 100 pool notional:** {v["expected_tranche_loss_pct_of_pool"]:.3f}')
            st.caption("Expected loss is expressed as a percentage of tranche notional. The pool-notional equivalent also reflects tranche width.")
            shock = st.number_input("PD / correlation sensitivity shock (percentage points)", min_value=0.5, max_value=25.0, value=5.0, step=0.5) / 100
            st.subheader("Default probability & correlation sensitivity")
            st.dataframe(tranche_sensitivity(int(pool), pd_rate, recovery, correlation, attachment, detachment, maturity, shock), use_container_width=True, hide_index=True)
            st.download_button("Download tranche sensitivity", tranche_sensitivity(int(pool), pd_rate, recovery, correlation, attachment, detachment, maturity, shock).to_csv(index=False), "credit_tranche_sensitivity.csv", "text/csv")
    with book:
        st.caption("Portfolio expected-loss exposure by tranche. BUY_PROTECTION is positive protection exposure; SELL_PROTECTION is negative.")
        sample = sample_tranche_positions()
        upload = st.file_uploader("Upload tranche positions CSV", type=["csv"], key="tranche_book_upload")
        positions = pd.read_csv(upload) if upload is not None else sample
        st.dataframe(positions, use_container_width=True, hide_index=True)
        try:
            detail, summary = tranche_portfolio(positions)
            cols = st.columns(4)
            for col, (label, value) in zip(cols, [("TRADES", summary["trade_count"]), ("GROSS NOTIONAL", f'{summary["gross_notional"]:,.0f}'), ("GROSS EXPECTED LOSS", f'{summary["gross_expected_tranche_loss"]:,.2f}'), ("NET SIGNED LOSS", f'{summary["net_signed_expected_loss_exposure"]:,.2f}')]):
                col.metric(label, value)
            st.dataframe(detail, use_container_width=True, hide_index=True)
            st.download_button("Download tranche portfolio analytics", detail.to_csv(index=False), "credit_tranche_portfolio.csv", "text/csv")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            st.error(str(exc))
        st.download_button("Download sample tranche positions", sample.to_csv(index=False), "credit_tranche_positions_template.csv", "text/csv")
    st.warning("Limitations: homogeneous obligors, common PD/recovery/correlation, one-factor Gaussian copula and finite Gaussian quadrature. No constituent-level default curves, stochastic recovery, multi-factor dependence, base correlation calibration, bespoke tranche quotes, index roll/series, premium legs, upfront pricing, correlation skew, default timing, counterparty CVA, collateral or legal settlement. Horizon PD is supplied directly and is not term-structure bootstrapped.")
