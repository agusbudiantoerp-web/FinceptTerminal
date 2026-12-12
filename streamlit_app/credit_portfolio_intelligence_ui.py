from __future__ import annotations

import pandas as pd
import streamlit as st

from credit_portfolio_intelligence import (
    analyze_credit_portfolio,
    analyze_rating_migrations,
    migration_implied_credit_loss,
)


EXPOSURE_SAMPLE = pd.DataFrame([
    {"obligor_id": "OBLIGOR-001", "sector": "Energy", "rating": "BBB", "ead": 10000000, "pd": 0.018, "lgd": 0.45, "spread_bps": 185, "spread_duration": 4.2},
    {"obligor_id": "OBLIGOR-002", "sector": "Mining", "rating": "BB", "ead": 7500000, "pd": 0.045, "lgd": 0.55, "spread_bps": 325, "spread_duration": 3.8},
    {"obligor_id": "OBLIGOR-003", "sector": "Infrastructure", "rating": "A", "ead": 5000000, "pd": 0.006, "lgd": 0.35, "spread_bps": 95, "spread_duration": 5.1},
])
MIGRATION_SAMPLE = pd.DataFrame([
    {"from_rating": "AAA", "to_rating": "AAA", "count": 90},
    {"from_rating": "AAA", "to_rating": "AA", "count": 10},
    {"from_rating": "AA", "to_rating": "AA", "count": 85},
    {"from_rating": "AA", "to_rating": "A", "count": 15},
    {"from_rating": "A", "to_rating": "A", "count": 80},
    {"from_rating": "A", "to_rating": "BBB", "count": 20},
    {"from_rating": "BBB", "to_rating": "BBB", "count": 75},
    {"from_rating": "BBB", "to_rating": "BB", "count": 25},
    {"from_rating": "BB", "to_rating": "BB", "count": 70},
    {"from_rating": "BB", "to_rating": "B", "count": 30},
    {"from_rating": "B", "to_rating": "B", "count": 65},
    {"from_rating": "B", "to_rating": "CCC", "count": 25},
    {"from_rating": "B", "to_rating": "D", "count": 10},
    {"from_rating": "CCC", "to_rating": "CCC", "count": 50},
    {"from_rating": "CCC", "to_rating": "D", "count": 50},
    {"from_rating": "D", "to_rating": "D", "count": 100},
])
PD_SAMPLE = pd.DataFrame([
    {"rating": "AAA", "annual_pd": 0.0005},
    {"rating": "AA", "annual_pd": 0.001},
    {"rating": "A", "annual_pd": 0.002},
    {"rating": "BBB", "annual_pd": 0.01},
    {"rating": "BB", "annual_pd": 0.04},
    {"rating": "B", "annual_pd": 0.10},
    {"rating": "CCC", "annual_pd": 0.25},
    {"rating": "D", "annual_pd": 1.0},
])


def credit_portfolio_intelligence_page():
    st.title("INSTITUTIONAL CREDIT PORTFOLIO & DEFAULT RISK INTELLIGENCE")
    st.caption("Obligor-level EAD/PD/LGD, expected loss, correlated-default Monte Carlo loss VaR/ES, sector/rating concentration, spread DV01 and multi-year rating migration credit loss. Inputs are user-supplied—not agency ratings or calibrated default models.")
    a, b = st.columns(2)
    with a:
        st.download_button("DOWNLOAD CREDIT EXPOSURE TEMPLATE", EXPOSURE_SAMPLE.to_csv(index=False).encode(), "ulil_credit_exposure_template.csv", "text/csv")
    with b:
        st.download_button("DOWNLOAD RATING MIGRATION TEMPLATE", MIGRATION_SAMPLE.to_csv(index=False).encode(), "ulil_rating_migration_template.csv", "text/csv")
    st.download_button("DOWNLOAD RATING PD ASSUMPTION TEMPLATE", PD_SAMPLE.to_csv(index=False).encode(), "ulil_rating_pd_assumptions.csv", "text/csv")

    exposure_file = st.file_uploader("Credit exposures CSV", type=["csv"], key="ulil_credit_exposures")
    migration_file = st.file_uploader("Optional rating migration counts CSV", type=["csv"], key="ulil_credit_migrations")
    pd_file = st.file_uploader("Optional annual PD assumptions by rating CSV (rating, annual_pd)", type=["csv"], key="ulil_credit_pd_assumptions")
    try:
        exposures = pd.read_csv(exposure_file) if exposure_file is not None else EXPOSURE_SAMPLE.copy()
        migrations = pd.read_csv(migration_file) if migration_file is not None else MIGRATION_SAMPLE.copy()
        pd_assumptions = pd.read_csv(pd_file) if pd_file is not None else PD_SAMPLE.copy()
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
            if not {"rating", "annual_pd"}.issubset(pd_assumptions.columns):
                raise ValueError("PD assumptions CSV requires rating and annual_pd columns.")
            pd_assumptions["rating"] = pd_assumptions.rating.astype(str).str.strip()
            if pd_assumptions.rating.eq("").any() or pd_assumptions.rating.duplicated().any():
                raise ValueError("PD assumptions must contain unique, non-empty rating rows.")
            pd_map = dict(zip(pd_assumptions.rating, pd_assumptions.annual_pd))
            migration_projection, normalized_transition = migration_implied_credit_loss(
                exposures, migration_probs, pd_map, horizon_years=5
            )
            st.session_state["ulil_credit_results"] = (
                obligors, sector, rating, summary, migration_counts, migration_probs,
                migration_projection, normalized_transition,
            )
            st.success("Credit portfolio analysis completed.")
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")

    if "ulil_credit_results" in st.session_state:
        (obligors, sector, rating, summary, migration_counts, migration_probs,
         migration_projection, normalized_transition) = st.session_state["ulil_credit_results"]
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
        st.subheader("Normalized rating transition probabilities")
        st.dataframe(normalized_transition, use_container_width=True)
        st.subheader("Multi-year migration-implied default and expected loss")
        st.dataframe(migration_projection, use_container_width=True, hide_index=True)
        st.download_button("EXPORT OBLIGOR RISK CSV", obligors.to_csv(index=False).encode(), "ulil_credit_obligor_risk.csv", "text/csv")
        st.download_button("EXPORT SECTOR CONCENTRATION CSV", sector.to_csv(index=False).encode(), "ulil_credit_sector_concentration.csv", "text/csv")
        st.download_button("EXPORT RATING CONCENTRATION CSV", rating.to_csv(index=False).encode(), "ulil_credit_rating_concentration.csv", "text/csv")
        st.download_button("EXPORT MIGRATION PROBABILITIES CSV", normalized_transition.to_csv().encode(), "ulil_rating_migration_probabilities.csv", "text/csv")
        st.download_button("EXPORT MIGRATION CREDIT LOSS PROJECTION CSV", migration_projection.to_csv(index=False).encode(), "ulil_migration_credit_loss_projection.csv", "text/csv")

    st.caption("Migration PD assumptions are user-supplied annual rating-level inputs, not calibrated by ULIL Terminal. The multi-year projection uses a stationary transition matrix and an absorbing default state. The Monte Carlo model uses a one-factor Gaussian copula with one assumed asset correlation; loss quantiles depend on simulation count and seed. Spread mark-to-market is a first-order spread-duration approximation and excludes convexity. No collateral/netting, guarantees, wrong-way risk, recovery timing, regulatory capital, agency calibration or live counterparty exposure feed.")
