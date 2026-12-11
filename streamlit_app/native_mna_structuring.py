from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "fincept-qt" / "scripts" / "Analytics"
if str(ANALYTICS) not in sys.path:
    sys.path.insert(0, str(ANALYTICS))

try:
    from corporateFinance.deal_structure.exchange_ratio import ExchangeRatioCalculator
    from corporateFinance.deal_structure.earnout_calculator import EarnoutCalculator, EarnoutTranche, EarnoutMetric
except Exception as exc:
    ExchangeRatioCalculator = EarnoutCalculator = EarnoutTranche = EarnoutMetric = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _IMPORT_ERROR = ""


def native_mna_structuring_page():
    st.title("NATIVE FINCEPT M&A DEAL STRUCTURING")
    st.caption("Browser interface to Fincept's original exchange-ratio and earnout calculation classes. Outputs are scenario analysis, not transaction, legal or investment advice.")
    if ExchangeRatioCalculator is None:
        st.error(f"Original Fincept deal-structuring engine unavailable: {_IMPORT_ERROR}")
        return

    tab1, tab2 = st.tabs(["Stock-for-Stock Exchange Ratio", "Earnout Valuation"])
    with tab1:
        with st.form("native_mna_exchange_ratio_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                acquirer_price = st.number_input("Acquirer share price", min_value=0.0001, value=100.0, step=1.0)
                acquirer_eps = st.number_input("Acquirer EPS", min_value=0.0001, value=8.0, step=0.1)
                acquirer_shares = st.number_input("Acquirer shares outstanding", min_value=0.0001, value=100000000.0, step=1000000.0)
            with c2:
                target_price = st.number_input("Target share price", min_value=0.0001, value=40.0, step=1.0)
                target_eps = st.number_input("Target EPS", min_value=0.0001, value=3.0, step=0.1)
                target_shares = st.number_input("Target shares outstanding", min_value=0.0001, value=25000000.0, step=1000000.0)
            with c3:
                offer_price = st.number_input("Offer price per target share", min_value=0.0001, value=48.0, step=1.0)
                current_acquirer_price = st.number_input("Scenario acquirer price", min_value=0.0001, value=100.0, step=1.0)
                scenario_low = st.number_input("Scenario low share price", min_value=0.0001, value=80.0, step=1.0)
                scenario_high = st.number_input("Scenario high share price", min_value=0.0001, value=120.0, step=1.0)
            run_exchange = st.form_submit_button("RUN NATIVE EXCHANGE-RATIO ANALYSIS", type="primary", use_container_width=True)
        if run_exchange:
            if scenario_high < scenario_low:
                st.error("Scenario high must be greater than or equal to scenario low.")
            else:
                calc = ExchangeRatioCalculator(acquirer_price, target_price)
                fixed = calc.calculate_fixed_exchange_ratio(offer_price)
                fixed_value = calc.calculate_fixed_value_exchange(offer_price, current_acquirer_price)
                relative = calc.relative_valuation_ratio(acquirer_eps, target_eps, target_shares, acquirer_shares)
                movement = calc.analyze_exchange_ratio_movement(
                    fixed["exchange_ratio"],
                    [scenario_low + (scenario_high - scenario_low) * i / 8 for i in range(9)],
                    target_shares
                )
                a, b, c = st.columns(3)
                a.metric("FIXED EXCHANGE RATIO", f'{fixed["exchange_ratio"]:.4f}x')
                b.metric("OFFER PREMIUM", f'{fixed["premium_to_target"]:.2f}%')
                c.metric("TARGET POST-DEAL OWNERSHIP", f'{relative["post_deal_target_ownership"]:.2f}%')
                st.subheader("Fixed-ratio scenario")
                st.json(fixed, expanded=True)
                st.subheader("Fixed-value and EPS-parity analysis")
                st.json({"fixed_value": fixed_value, "relative_valuation": relative}, expanded=True)
                st.subheader("Acquirer share-price sensitivity")
                st.dataframe(movement["price_scenarios"], use_container_width=True, hide_index=True)
                st.caption("The source engine's exchange-ratio and relative-valuation calculations are used directly. Simplifying assumptions exclude financing, taxes, synergies, fractional-share terms and regulatory conditions.")

    with tab2:
        with st.form("native_mna_earnout_form"):
            c1, c2 = st.columns(2)
            with c1:
                base_price = st.number_input("Base consideration", min_value=0.0, value=100000000.0, step=1000000.0)
                discount_rate = st.number_input("Discount rate (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
                metric = st.selectbox("Earnout metric", ["revenue", "ebitda", "net_income", "users", "custom"])
                threshold = st.number_input("Performance threshold", min_value=0.0, value=50000000.0, step=1000000.0)
            with c2:
                payment = st.number_input("Contingent payment", min_value=0.0, value=20000000.0, step=1000000.0)
                probability = st.slider("Probability of achievement (%)", 0, 100, 65)
                years = st.number_input("Measurement period (years)", min_value=1, max_value=20, value=2)
                description = st.text_input("Tranche description", "Target achieves agreed EBITDA")
            run_earnout = st.form_submit_button("VALUE EARNOUT WITH ORIGINAL FINCEPT ENGINE", type="primary", use_container_width=True)
        if run_earnout:
            achieved = EarnoutTranche(
                metric=EarnoutMetric(metric), threshold=float(threshold), payment=float(payment),
                measurement_period_years=int(years), description=description
            )
            missed = EarnoutTranche(
                metric=EarnoutMetric(metric), threshold=float(threshold), payment=0.0,
                measurement_period_years=int(years), description="Performance threshold not achieved"
            )
            calc = EarnoutCalculator(discount_rate=float(discount_rate) / 100)
            result = calc.calculate_simple_earnout(
                float(base_price), [achieved, missed],
                [float(probability) / 100, 1.0 - float(probability) / 100]
            )
            a, b, c = st.columns(3)
            a.metric("EXPECTED EARNOUT PV", f'{result["total_expected_earnout_pv"]:,.2f}')
            b.metric("TOTAL EXPECTED CONSIDERATION", f'{result["total_consideration"]:,.2f}')
            c.metric("EARNOUT SHARE OF DEAL", f'{result["earnout_as_pct_of_deal"]:.2f}%')
            st.json(result, expanded=True)
            st.caption("Probability-weighted discounted contingent consideration. Actual earnout definitions, accounting treatment, tax, disputes and enforceability require transaction-specific review.")
