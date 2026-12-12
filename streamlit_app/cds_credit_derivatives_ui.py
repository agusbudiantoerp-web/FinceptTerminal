from __future__ import annotations

import pandas as pd
import streamlit as st

from cds_credit_derivatives import cds_portfolio, cds_sensitivity, cds_survival_curve, cds_valuation, sample_cds_positions


def institutional_cds_page():
    st.title("INSTITUTIONAL CDS & CREDIT DERIVATIVES INTELLIGENCE")
    st.caption("Single-name CDS valuation, default-risk diagnostics and portfolio exposure. Model estimates only; not executable dealer quotes.")
    pricing, portfolio = st.tabs(["CDS VALUATION & RISK", "PORTFOLIO CDS BOOK"])
    with pricing:
        a, b, c = st.columns(3)
        with a:
            notional = st.number_input("Notional", min_value=1.0, value=10_000_000.0, step=1_000_000.0)
            maturity = st.number_input("Maturity (years)", min_value=0.25, max_value=30.0, value=5.0, step=0.25)
        with b:
            coupon = st.number_input("Running coupon (%)", min_value=0.0, value=1.0, step=0.05) / 100
            hazard = st.number_input("Flat hazard rate (%)", min_value=0.0, value=2.0, step=0.1) / 100
        with c:
            recovery = st.number_input("Recovery rate (%)", min_value=0.0, max_value=99.9, value=40.0, step=1.0) / 100
            risk_free = st.number_input("Risk-free rate (%)", min_value=-99.0, value=4.0, step=0.25) / 100
        frequency = st.selectbox("Premium payment frequency", [1, 2, 4, 12], index=2, format_func=lambda x: {1:"Annual",2:"Semi-annual",4:"Quarterly",12:"Monthly"}[x])
        v = cds_valuation(notional, maturity, coupon, hazard, recovery, risk_free, frequency)
        cols = st.columns(5)
        metrics = [("MODEL PAR SPREAD", f'{v["par_spread_bps"]:,.1f} bps'), ("SURVIVAL", f'{v["survival_at_maturity"]:.2%}'), ("DEFAULT PROB.", f'{v["default_probability_to_maturity"]:.2%}'), ("RISKY ANNUITY", f'{v["risky_annuity"]:.4f}'), ("SPREAD DV01", f'{v["spread_dv01"]:,.2f}')]
        for col, (label, value) in zip(cols, metrics):
            col.metric(label, value)
        x, y = st.columns(2)
        x.metric("Protection leg PV", f'{v["protection_leg_pv"]:,.2f}')
        y.metric("Premium leg PV", f'{v["premium_leg_pv"]:,.2f}')
        st.metric("Buyer upfront (positive = buyer pays seller)", f'{v["buyer_upfront"]:,.2f}')
        st.caption("Par spread equates model protection and premium legs. Upfront is protection-leg PV less the PV of the selected running coupon; positive means the protection buyer pays upfront.")
        st.subheader("Survival curve")
        st.line_chart(cds_survival_curve(hazard, maturity).set_index("year")["survival_probability"])
        st.subheader("Premium / protection cashflow schedule")
        st.dataframe(v["periods"], use_container_width=True, hide_index=True)
        shock = st.number_input("Hazard-rate shock (bps)", min_value=1.0, value=25.0, step=5.0)
        st.subheader("Credit spread sensitivity")
        st.dataframe(cds_sensitivity(notional, maturity, coupon, hazard, recovery, risk_free, frequency, shock), use_container_width=True, hide_index=True)
        st.download_button("Download CDS cashflow schedule", v["periods"].to_csv(index=False), "cds_cashflow_schedule.csv", "text/csv")
    with portfolio:
        st.caption("Upload positions or start with the sample book. Direction signs buyer protection as positive spread exposure.")
        sample = sample_cds_positions()
        upload = st.file_uploader("CDS positions CSV", type=["csv"], key="cds_book_upload")
        positions = pd.read_csv(upload) if upload is not None else sample
        st.dataframe(positions, use_container_width=True, hide_index=True)
        try:
            detail, summary = cds_portfolio(positions, risk_free, frequency)
            cols = st.columns(4)
            for col, (label, value) in zip(cols, [("TRADES", summary["trade_count"]), ("GROSS NOTIONAL", f'{summary["gross_notional"]:,.0f}'), ("NET UPFRONT", f'{summary["net_signed_upfront"]:,.2f}'), ("NET SPREAD DV01", f'{summary["net_spread_dv01"]:,.2f}')]):
                col.metric(label, value)
            st.dataframe(detail, use_container_width=True, hide_index=True)
            st.download_button("Download portfolio CDS analytics", detail.to_csv(index=False), "cds_portfolio_analytics.csv", "text/csv")
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))
        st.download_button("Download sample CDS positions", sample.to_csv(index=False), "cds_positions_template.csv", "text/csv")
    st.warning("Model limitations: flat hazard rate and flat continuously compounded discount rate; approximate midpoint default discounting and half-period accrued premium; no calibrated issuer hazard curve, stochastic rates/recovery, restructuring clauses, deliverable obligations, auction settlement, counterparty CVA, collateral, index tranche waterfall, legal confirmation or live dealer data.")
