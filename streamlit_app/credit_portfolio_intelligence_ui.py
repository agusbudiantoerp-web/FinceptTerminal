from __future__ import annotations

import pandas as pd
import streamlit as st

from credit_portfolio_intelligence import analyze_credit_portfolio, analyze_rating_migrations


EXPOSURE_SAMPLE = pd.DataFrame([
    {"obligor_id":"OBLIGOR-001", "sector":"Energy", "rating":"BBB", "ead":10000000, "pd":0.018, "lgd":0.45, "spread_bps":185, "spread_duration":4.2},
    {"obligor_id":"OBLIGOR-002", "sector":"Mining", "rating":"BB", "ead":7500000, "pd":0.045, "lgd":0.55, "spread_bps":325, "spread_duration":3.8},
    {"obligor_id":"OBLIGOR-003", "sector":"Infrastructure", "rating":"A", "ead":5000000, "pd":0.006, "lgd":0.35, "spread_bps":95, "spread_duration":5.1},
])
MIGRATION_SAMPLE = pd.DataFrame([
    {"from_rating":"AAA", "to_rating":"AAA", "count":90},
    {"from_rating":"AAA", "to_rating":"AA", "count":10},
    {"from_rating":"AA", "to_rating":"AA", "count":85},
    {"from_rating":"AA", "to_rating":"A", "count":15},
    {"from_rating":"A", "to_rating":"A", "count":80},
    {"from_rating":"A", "to_rating":"BBB", "count":20},
    {"from_rating":"BBB", "to_rating":"BBB", "count":75},
    {"from_rating":"BBB", "to_rating":"BB", "count":25},
])


def credit_portfolio_intelligence_page():
    st.title("INSTITUTIONAL CREDIT PORTFOLIO & DEFAULT RISK INTELLIGENCE")
    st.caption("Obligor-level EAD/PD/LGD, expected loss, correlated-default Monte Carlo loss VaR/ES, sector/rating concentration, spread DV01 and rating migration matrices. Inputs are user-supplied—not agency ratings or calibrated default models.")
    a, b = st.columns(2)
    with a:
        st.download_button("DOWNLOAD CREDIT EXPOSURE TEMPLATE", EXPOSURE_SAMPLE.to_csv(index=False).encode(), "ulil_credit_exposure_template.csv", "text/csv")
    with b:
        st.download_button("DOWNLOAD RATING MIGRATION TEMPLATE", MIGRATION_SAMPLE.to_csv(index=False).encode(), "ulil_rating_migration_template.csv", "text/csv")
    exposure_file = st.file_uploader("Credit exposures CSV", type=["csv"], key="ulil_credit_exposures")
    migration_file = st.file_uploader("Optional rating migration counts CSV", type=["csv"], key="ulil_credit_migrations")
    try:
        exposures = pd.read_csv(exposure_file) if exposure_file is not None else EXPOSURE_SAMPLE.copy()
        migrations = pd.read_csv(migration_file) if migration_file is not None else MIGRATION_SAMPLE.copy()
    except Exception as exc:
        st.error(f"CSV read error: {exc}")
        return
    st.subheader("Obligor exposure universe")
    st.dataframe(exposures, use_container_width=True, hide_index=True)
    st.subheader("Stress and simulation assumptions")
    c1, c2, c3 = st.columns(3)
    with c1:
        pd_mult = st.number_input("PD stress multiplier", min_value=0.0, max_value=20.0, value=1.5, step=0.25)
        lgd_add = st.number_input("LGD stress uplift (percentage points)", min_value=0.0, max_value=100.0, value=5.0, step=1.0) / 100
    with c2:
        rho = st.number_input("Asset default correlation assumption", min_value=0.0, max_value=0.95, value=0.15, step=0.05)
        simulations = st.select_slider("Monte Carlo simulations", options=[1000, 3000, 5000, 10000, 20000, 50000, 100000], value=20000)
    with c3:
        spread_shock = st.number_input("Credit spread widening (bps)", min_value=0.0, max_value=3000.0, value=100.0, step=25.0)
        seed = st.number_input("Simulation seed", min_value=0, max_value=2147483647, value=42, step=1)
    if st.button("RUN CREDIT PORTFOLIO RISK ANALYSIS", type="primary", use_container_width=True):
        try:
            obligors, sector, rating, summary = analyze_credit_portfolio(
                exposures, pd_mult, lgd_add, spread_shock, rho, simulations, seed
            )
            migration_counts, migration_probs = analyze_rating_migrations(migrations)
            st.session_state["ulil_credit_results"] = (obligors, sector, rating, summary, migration_counts, migration_probs)
            st.success("Credit portfolio analysis completed.")
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
    if "ulil_credit_results" in st.session_state:
        obligors, sector, rating, summary, migration_counts, migration_probs = st.session_state["ulil_credit_results"]
        st.subheader("Portfolio credit risk dashboard")
        cols = st.columns(4)
        cols[0].metric("Total EAD", f"{summary['total_ead']:,.0f}")
        cols[1].metric("Expected loss", f"{summary['base_expected_loss']:,.0f}")
        cols[2].metric("Stressed expected loss", f"{summary['stressed_expected_loss']:,.0f}")
        cols[3].metric("Simulated 99% VaR", f"{summary['simulated_loss_var_99']:,.0f}")
        st.write(summary)
        st.subheader("Obligor-level credit risk")
        st.dataframe(obligors, use_container_width=True, hide_index=True)
        st.subheader("Sector concentration")
        st.dataframe(sector, use_container_width=True, hide_index=True)
        st.subheader("Rating concentration")
        st.dataframe(rating, use_container_width=True, hide_index=True)
        st.subheader("Rating migration counts")
        st.dataframe(migration_counts, use_container_width=True)
        st.subheader("Rating migration probabilities")
        st.dataframe(migration_probs, use_container_width=True)
        st.download_button("EXPORT OBLIGOR RISK CSV", obligors.to_csv(index=False).encode(), "ulil_credit_obligor_risk.csv", "text/csv")
        st.download_button("EXPORT SECTOR CONCENTRATION CSV", sector.to_csv(index=False).encode(), "ulil_credit_sector_concentration.csv", "text/csv")
        st.download_button("EXPORT RATING CONCENTRATION CSV", rating.to_csv(index=False).encode(), "ulil_credit_rating_concentration.csv", "text/csv")
        st.download_button("EXPORT MIGRATION PROBABILITIES CSV", migration_probs.to_csv().encode(), "ulil_rating_migration_probabilities.csv", "text/csv")
    st.caption("Model limitations: one-factor Gaussian copula with a single user-assumed asset correlation; Monte Carlo loss quantiles depend on sample size and seed; no recovery timing, collateral/netting, guarantees, wrong-way risk, transition calibration, default curve, sovereign transfer risk, counterparty exposure profile, regulatory capital or agency PD calibration. Spread mark-to-market is a first-order spread-duration approximation and excludes convexity.")
