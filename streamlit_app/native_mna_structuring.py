from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "fincept-qt" / "scripts" / "Analytics"
if str(ANALYTICS) not in sys.path:
    sys.path.insert(0, str(ANALYTICS))

try:
    from corporateFinance.deal_structure.exchange_ratio import ExchangeRatioCalculator
    from corporateFinance.deal_structure.earnout_calculator import EarnoutCalculator, EarnoutTranche, EarnoutMetric
    from corporateFinance.deal_structure.payment_structure import PaymentStructureAnalyzer
    from corporateFinance.deal_structure.collar_mechanisms import CollarMechanism
    from corporateFinance.deal_structure.cvr_valuation import CVRValuation
    from corporateFinance.fairness_opinion.valuation_framework import FairnessOpinionFramework
    from corporateFinance.fairness_opinion.premium_analysis import PremiumAnalysis
    from corporateFinance.fairness_opinion.process_quality import ProcessQualityAssessment, ProcessType
    from corporateFinance.merger_models.accretion_engine import analyze as accretion_dilution_analyze
    from corporateFinance.synergies.synergy_valuation import SynergyValuation
except Exception as exc:
    ExchangeRatioCalculator = EarnoutCalculator = EarnoutTranche = EarnoutMetric = None
    PaymentStructureAnalyzer = CollarMechanism = CVRValuation = None
    FairnessOpinionFramework = PremiumAnalysis = ProcessQualityAssessment = ProcessType = None
    accretion_dilution_analyze = None
    SynergyValuation = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _IMPORT_ERROR = ""


def native_mna_structuring_page():
    st.title("NATIVE FINCEPT M&A DEAL STRUCTURING")
    st.caption("Browser interface to Fincept's original exchange-ratio and earnout calculation classes. Outputs are scenario analysis, not transaction, legal or investment advice.")
    if ExchangeRatioCalculator is None:
        st.error(f"Original Fincept deal-structuring engine unavailable: {_IMPORT_ERROR}")
        return

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs(["Exchange Ratio", "Earnout", "Cash / Stock Mix", "Collar Protection", "Contingent Value Rights (CVR)", "Valuation Range & Premium", "Sale Process Quality", "EPS Accretion / Dilution", "Synergy DCF"])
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
            a.metric("EXPECTED EARNOUT PV", f'{result["total_earnout_expected_value"]:,.2f}')
            b.metric("TOTAL EXPECTED CONSIDERATION", f'{result["total_consideration"]:,.2f}')
            c.metric("EARNOUT SHARE OF DEAL", f'{result["earnout_as_pct_of_deal"]:.2f}%')
            st.json(result, expanded=True)
            st.caption("Probability-weighted discounted contingent consideration. Actual earnout definitions, accounting treatment, tax, disputes and enforceability require transaction-specific review.")

    with tab2:
        st.divider()
        st.subheader("Tiered earnout — multiple performance outcomes")
        st.caption("Model mutually exclusive performance tiers. Probabilities must sum to 100%; payments are discounted to present value.")
        with st.form("native_mna_tiered_earnout_form"):
            e1, e2, e3 = st.columns(3)
            with e1:
                tier1_threshold = st.number_input("Tier 1 metric threshold", min_value=0.0, value=50000000.0, step=1000000.0)
                tier1_payment = st.number_input("Tier 1 payment", min_value=0.0, value=5000000.0, step=500000.0)
                tier1_probability = st.number_input("Tier 1 probability (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
            with e2:
                tier2_threshold = st.number_input("Tier 2 metric threshold", min_value=0.0, value=75000000.0, step=1000000.0)
                tier2_payment = st.number_input("Tier 2 payment", min_value=0.0, value=12000000.0, step=500000.0)
                tier2_probability = st.number_input("Tier 2 probability (%)", min_value=0.0, max_value=100.0, value=45.0, step=1.0)
            with e3:
                tier3_threshold = st.number_input("Tier 3 metric threshold", min_value=0.0, value=100000000.0, step=1000000.0)
                tier3_payment = st.number_input("Tier 3 payment", min_value=0.0, value=20000000.0, step=500000.0)
                tier3_probability = st.number_input("Tier 3 probability (%)", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            tier_metric = st.selectbox("Tiered earnout metric", ["revenue", "ebitda", "net_income", "users", "custom"], key="tiered_earnout_metric")
            tier_base_price = st.number_input("Base consideration", min_value=0.0, value=100000000.0, step=1000000.0)
            tier_discount = st.number_input("Tiered earnout discount rate (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
            tier_years = st.number_input("Payment year", min_value=1, max_value=20, value=2)
            run_tiered = st.form_submit_button("VALUE THREE-TIER EARNOUT", type="primary", use_container_width=True)
        if run_tiered:
            probabilities = [tier1_probability, tier2_probability, tier3_probability]
            if abs(sum(probabilities) - 100.0) > 0.01:
                st.error("Tier probabilities must sum to 100%.")
            elif not (tier1_threshold <= tier2_threshold <= tier3_threshold):
                st.error("Metric thresholds must be in ascending order.")
            else:
                try:
                    engine = EarnoutCalculator(discount_rate=tier_discount / 100.0)
                    tiers = [{"threshold": tier1_threshold, "payment": tier1_payment}, {"threshold": tier2_threshold, "payment": tier2_payment}, {"threshold": tier3_threshold, "payment": tier3_payment}]
                    result = engine.tiered_earnout(tier_base_price, tier_metric, tiers, [p / 100.0 for p in probabilities])
                    discounted = []
                    expected_pv = 0.0
                    for tier, probability in zip(tiers, probabilities):
                        pv = tier["payment"] / ((1 + tier_discount / 100.0) ** tier_years)
                        expected = pv * probability / 100.0
                        expected_pv += expected
                        discounted.append({"Metric threshold": tier["threshold"], "Payment": tier["payment"], "Probability (%)": probability, "Present value": pv, "Probability-weighted PV": expected, "Payment year": tier_years})
                    result["discounted_tier_analysis"] = discounted
                    result["expected_earnout_present_value"] = expected_pv
                    result["total_expected_consideration_pv"] = tier_base_price + expected_pv
                    a, b, d = st.columns(3)
                    a.metric("EXPECTED EARNOUT PV", f"{expected_pv:,.2f}")
                    b.metric("EXPECTED TOTAL CONSIDERATION", f"{tier_base_price + expected_pv:,.2f}")
                    max_payment = max(t["payment"] for t in tiers)
                    d.metric("MAXIMUM CONTINGENT PAYMENT", f"{max_payment:,.2f}")
                    st.dataframe(pd.DataFrame(discounted), use_container_width=True, hide_index=True)
                    st.download_button("DOWNLOAD TIERED EARNOUT CSV", pd.DataFrame(discounted).to_csv(index=False).encode("utf-8"), file_name="mna_tiered_earnout.csv", mime="text/csv", use_container_width=True)
                    from mna_earnout_analytics import build_tiered_earnout_sensitivity
                    sensitivity_rates = [max(0.0, tier_discount / 100.0 - 0.02), tier_discount / 100.0, min(1.0, tier_discount / 100.0 + 0.02)]
                    sensitivity = build_tiered_earnout_sensitivity(
                        tier_base_price, tiers, [p / 100.0 for p in probabilities], sensitivity_rates, int(tier_years)
                    )
                    st.subheader("Discount-rate sensitivity")
                    st.dataframe(sensitivity, use_container_width=True, hide_index=True)
                    st.download_button("DOWNLOAD EARNOUT SENSITIVITY CSV", sensitivity.to_csv(index=False).encode("utf-8"), file_name="mna_tiered_earnout_sensitivity.csv", mime="text/csv", use_container_width=True)
                    st.caption("Tier probabilities are mutually exclusive outcomes. Validate contractual definitions and correlation before transaction use.")
                except Exception as exc:
                    st.error(f"Tiered earnout engine: {type(exc).__name__}: {exc}")
    with tab3:
        with st.form("native_mna_payment_form"):
            c1, c2 = st.columns(2)
            with c1:
                purchase_price = st.number_input("Purchase price", min_value=1.0, value=500000000.0, step=1000000.0)
                cash_pct = st.slider("Cash portion (%)", 0, 100, 60)
                acquirer_cash = st.number_input("Acquirer cash available", min_value=0.0, value=150000000.0, step=1000000.0)
                debt_capacity = st.number_input("Available debt capacity", min_value=0.0, value=250000000.0, step=1000000.0)
            with c2:
                acquirer_shares = st.number_input("Acquirer shares outstanding", min_value=1.0, value=100000000.0, step=1000000.0, key="pay_acq_shares")
                acquirer_price = st.number_input("Acquirer share price", min_value=0.0001, value=100.0, step=1.0, key="pay_acq_price")
                target_shares = st.number_input("Target shares outstanding", min_value=1.0, value=25000000.0, step=1000000.0, key="pay_target_shares")
                target_price = st.number_input("Target share price", min_value=0.0001, value=40.0, step=1.0, key="pay_target_price")
            run_payment = st.form_submit_button("ANALYZE PAYMENT STRUCTURE", type="primary", use_container_width=True)
        if run_payment:
            engine = PaymentStructureAnalyzer(acquirer_shares, acquirer_price, target_shares, target_price)
            result = engine.analyze_mixed_payment(purchase_price, cash_pct, acquirer_cash, debt_capacity)
            x, y, z = st.columns(3)
            x.metric("CASH REQUIRED", f'{result["cash_required"]:,.2f}')
            y.metric("DEBT REQUIRED", f'{result["debt_required"]:,.2f}')
            z.metric("SHAREHOLDER DILUTION", f'{result["shareholder_dilution"]:.2f}%')
            if not result["debt_feasible"]:
                st.warning("Required debt exceeds the stated debt capacity.")
            st.json(result, expanded=True)

    with tab4:
        with st.form("native_mna_collar_form"):
            c1, c2 = st.columns(2)
            with c1:
                announcement_price = st.number_input("Announcement acquirer price", min_value=0.0001, value=100.0, step=1.0)
                target_shares = st.number_input("Target shares", min_value=1.0, value=25000000.0, step=1000000.0, key="collar_target_shares")
                exchange_ratio = st.number_input("Base exchange ratio", min_value=0.0001, value=0.48, step=0.01)
            with c2:
                floor_price = st.number_input("Collar floor price", min_value=0.0001, value=85.0, step=1.0)
                cap_price = st.number_input("Collar cap price", min_value=0.0001, value=115.0, step=1.0)
                low_price = st.number_input("Scenario low", min_value=0.0001, value=70.0, step=1.0)
                high_price = st.number_input("Scenario high", min_value=0.0001, value=130.0, step=1.0)
            run_collar = st.form_submit_button("MODEL FIXED COLLAR", type="primary", use_container_width=True)
        if run_collar:
            if floor_price > cap_price or high_price < low_price:
                st.error("Check floor/cap and scenario bounds.")
            else:
                engine = CollarMechanism(announcement_price, target_shares, exchange_ratio)
                scenarios = [low_price + (high_price-low_price)*i/12 for i in range(13)]
                result = engine.fixed_collar(floor_price, cap_price, scenarios)
                st.metric("BASE DEAL VALUE", f'{result["value_range"]["base"]*target_shares:,.2f}')
                st.dataframe(result["scenarios"], use_container_width=True, hide_index=True)
                st.json({k:v for k,v in result.items() if k != "scenarios"}, expanded=True)

    with tab5:
        with st.form("native_mna_cvr_form"):
            c1, c2 = st.columns(2)
            with c1:
                cvr_payment = st.number_input("Payment if regulatory milestone achieved", min_value=0.0, value=50000000.0, step=1000000.0)
                approval_probability = st.slider("Approval probability (%)", 0, 100, 60)
                decision_years = st.number_input("Expected decision time (years)", min_value=0.1, max_value=20.0, value=2.0, step=0.5)
            with c2:
                cvr_discount = st.number_input("CVR discount rate (%)", min_value=0.0, max_value=100.0, value=12.0, step=0.5)
                appeal_possible = st.checkbox("Include appeal scenario")
                appeal_probability = st.slider("Appeal success probability (%)", 0, 100, 25, disabled=not appeal_possible)
                appeal_delay = st.number_input("Appeal delay (years)", min_value=0.0, max_value=20.0, value=1.0, step=0.5, disabled=not appeal_possible)
            run_cvr = st.form_submit_button("VALUE REGULATORY CVR", type="primary", use_container_width=True)
        if run_cvr:
            engine = CVRValuation(discount_rate=cvr_discount/100)
            result = engine.value_regulatory_cvr(
                cvr_payment, approval_probability/100, decision_years,
                appeal_possible, appeal_probability/100, appeal_delay
            )
            st.metric("EXPECTED CVR VALUE", f'{result["total_expected_value"]:,.2f}')
            st.json(result, expanded=True)

    with tab6:
        with st.form("native_mna_fairness_range_form"):
            company = st.text_input("Target company", "Target Co.")
            offer_per_share = st.number_input("Offer price per share", min_value=0.0001, value=48.0, step=1.0)
            unaffected_price = st.number_input("Unaffected share price", min_value=0.0001, value=40.0, step=1.0)
            ebitda = st.number_input("Subject EBITDA / metric", min_value=0.0, value=100000000.0, step=1000000.0)
            low_multiple = st.number_input("Low trading multiple", min_value=0.0, value=7.0, step=0.5)
            high_multiple = st.number_input("High trading multiple", min_value=0.0, value=10.0, step=0.5)
            run_fairness = st.form_submit_button("BUILD VALUATION RANGE CHECK", type="primary", use_container_width=True)
        if run_fairness:
            if high_multiple < low_multiple:
                st.error("High multiple must be greater than or equal to low multiple.")
            else:
                framework = FairnessOpinionFramework(company, offer_per_share)
                valuation = framework.calculate_trading_comps_valuation(ebitda, low_multiple, high_multiple, "EBITDA")
                premium = PremiumAnalysis(offer_per_share).calculate_premiums({"unaffected": unaffected_price})
                a, b, d = st.columns(3)
                a.metric("LOW VALUATION", f'{valuation["valuation_range"]["low"]:,.2f}')
                b.metric("MIDPOINT", f'{valuation["valuation_range"]["midpoint"]:,.2f}')
                d.metric("OFFER PREMIUM", f'{premium["premiums"]["unaffected"]["premium_pct"]:.2f}%')
                st.json({"valuation_range_check": valuation, "offer_premium_analysis": premium}, expanded=True)
                st.warning("This is a valuation range check, not a formal fairness opinion. Benchmarks and inputs require transaction-specific verification.")

    with tab7:
        with st.form("native_mna_process_quality_form"):
            process_type = st.selectbox("Sale process", [x.value for x in ProcessType])
            parties = st.number_input("Potential bidders contacted", min_value=0, value=25)
            ndas = st.number_input("NDAs executed", min_value=0, value=15)
            presentations = st.number_input("Management presentations", min_value=0, value=8)
            bids = st.number_input("Final bids received", min_value=0, value=3)
            go_shop = st.number_input("Go-shop period (days; 0 if not applicable)", min_value=0, value=30)
            run_process = st.form_submit_button("ASSESS SALE PROCESS", type="primary", use_container_width=True)
        if run_process:
            engine = ProcessQualityAssessment(ProcessType(process_type))
            result = engine.evaluate_market_check(parties, ndas, presentations, bids, go_shop or None)
            st.metric("PROCESS QUALITY SCORE", f'{result["quality_score"]}/100')
            st.metric("Process assessment", "Adequate" if result["process_adequate"] else "Needs review")
            st.json(result, expanded=True)
            st.caption("This quantitative checklist does not replace legal advice, fiduciary analysis or an independent financial advisor's formal opinion.")

    with tab8:
        st.caption("Three-year EPS bridge and sensitivity analysis from Fincept's original merger accretion engine. Enter reported company figures; no company financials are fabricated.")
        with st.form("native_mna_accretion_form"):
            st.markdown("**Acquirer**")
            a1, a2, a3 = st.columns(3)
            with a1:
                acq_ni = st.number_input("Acquirer net income", min_value=0.0, value=80000000.0, step=1000000.0)
            with a2:
                acq_shares = st.number_input("Acquirer shares", min_value=1.0, value=100000000.0, step=1000000.0)
            with a3:
                acq_share_price = st.number_input("Acquirer share price", min_value=0.0001, value=100.0, step=1.0)
            st.markdown("**Target and transaction**")
            t1, t2, t3 = st.columns(3)
            with t1:
                target_ni = st.number_input("Target net income", min_value=0.0, value=20000000.0, step=1000000.0)
                deal_value = st.number_input("Equity purchase price", min_value=1.0, value=250000000.0, step=1000000.0)
            with t2:
                cash_mix = st.slider("Cash consideration (%)", 0, 100, 60)
                cash_available = st.number_input("Acquirer cash used", min_value=0.0, value=100000000.0, step=1000000.0)
            with t3:
                premium_pct = st.number_input("Offer premium (%)", min_value=0.0, max_value=300.0, value=20.0, step=1.0)
                synergies = st.number_input("Annual run-rate synergies", min_value=0.0, value=15000000.0, step=1000000.0)
            st.markdown("**Financing and integration assumptions**")
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                debt_cost = st.number_input("Cost of new debt (%)", min_value=0.0, max_value=100.0, value=6.0, step=0.5)
            with f2:
                cash_yield = st.number_input("Cash yield (%)", min_value=0.0, max_value=100.0, value=3.0, step=0.5)
            with f3:
                tax_rate = st.number_input("Tax rate (%)", min_value=0.0, max_value=99.0, value=22.0, step=1.0)
            with f4:
                integration_y1 = st.number_input("Year-1 integration costs", min_value=0.0, value=10000000.0, step=1000000.0)
            run_accretion = st.form_submit_button("RUN NATIVE 3-YEAR ACCRETION / DILUTION", type="primary", use_container_width=True)
        if run_accretion:
            try:
                result = accretion_dilution_analyze({
                    "acquirer": {"net_income": acq_ni, "shares": acq_shares, "share_price": acq_share_price},
                    "target": {"net_income": target_ni},
                    "deal_value": deal_value, "cash_pct": cash_mix,
                    "cash_from_balance_sheet": cash_available, "premium": premium_pct/100,
                    "synergies": synergies, "cost_of_debt": debt_cost/100,
                    "cash_yield": cash_yield/100, "tax_rate": tax_rate/100,
                    "integration_costs_y1": integration_y1,
                    "synergy_phase": [0.5, 0.8, 1.0]
                })
                overview = result["accretion_dilution"]
                x, y, z = st.columns(3)
                x.metric("YEAR-1 STATUS", overview["status"])
                y.metric("EPS CHANGE", f'{overview["eps_change"]:,.4f}')
                z.metric("ACCRETION / DILUTION", f'{overview["accretion_dilution_pct"]:.2f}%' if overview["accretion_dilution_pct"] is not None else "N/A")
                st.subheader("Three-year pro forma")
                st.dataframe(result["years"], use_container_width=True, hide_index=True)
                st.subheader("Year-1 EPS bridge")
                st.dataframe(result["eps_bridge"], use_container_width=True, hide_index=True)
                st.subheader("Deal overview and breakeven")
                st.json({"deal_overview": result["deal_overview"], "breakeven_synergies": result["breakeven_synergies"], "max_premium_eps_neutral_pct": result["max_premium_eps_neutral_pct"], "assumptions": result["assumptions"]}, expanded=True)
                st.subheader("Accretion sensitivity matrix")
                st.dataframe(result["sensitivity"]["accretion_premium_synergies"], use_container_width=True)
                st.subheader("Financing cost sensitivity — Year 1")
                financing = result.get("financing_sensitivity", [])
                st.dataframe(financing, use_container_width=True, hide_index=True)
                if financing:
                    st.download_button(
                        "DOWNLOAD FINANCING SENSITIVITY CSV",
                        pd.DataFrame(financing).to_csv(index=False).encode("utf-8"),
                        file_name="mna_financing_sensitivity.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                st.caption("Scenario grid varies debt interest cost and foregone cash yield independently. It is a sensitivity analysis, not a financing quote or commitment.")
            except Exception as exc:
                st.error(f"Native merger engine: {type(exc).__name__}: {exc}")

    with tab9:
        st.caption("DCF valuation of revenue synergies, cost synergies and integration costs using Fincept's original synergy valuation engine.")
        with st.form("native_mna_synergy_dcf_form"):
            c1, c2 = st.columns(2)
            with c1:
                revenue_path = st.text_input("Annual revenue synergies (comma-separated)", "5000000,10000000,15000000,18000000,20000000")
                cost_path = st.text_input("Annual cost synergies (comma-separated)", "8000000,12000000,15000000,15000000,15000000")
                integration_path = st.text_input("Integration costs by year (comma-separated)", "12000000,8000000,3000000,1000000,0")
                horizon = st.number_input("Projection years", min_value=1, max_value=10, value=5)
            with c2:
                wacc = st.number_input("WACC (%)", min_value=0.1, max_value=100.0, value=10.0, step=0.5)
                terminal_growth = st.number_input("Terminal growth (%)", min_value=0.0, max_value=99.0, value=2.0, step=0.5)
                synergy_tax = st.number_input("Tax rate (%)", min_value=0.0, max_value=99.0, value=25.0, step=1.0)
                purchase_price = st.number_input("Purchase price for synergy multiple", min_value=0.0, value=250000000.0, step=1000000.0)
                standalone_value = st.number_input("Standalone target value (optional; 0 to omit)", min_value=0.0, value=200000000.0, step=1000000.0)
            run_synergy = st.form_submit_button("VALUE SYNERGIES WITH NATIVE DCF", type="primary", use_container_width=True)
        if run_synergy:
            try:
                def _parse_path(raw):
                    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
                    if any(x < 0 for x in values):
                        raise ValueError("Projection inputs must be non-negative.")
                    return values
                revenue_values = _parse_path(revenue_path)
                cost_values = _parse_path(cost_path)
                integration_values = _parse_path(integration_path)
                if not revenue_values or not cost_values:
                    raise ValueError("Enter at least one revenue and cost synergy value.")
                if wacc <= terminal_growth:
                    raise ValueError("WACC must exceed terminal growth.")
                engine = SynergyValuation(wacc=wacc/100, terminal_growth_rate=terminal_growth/100, tax_rate=synergy_tax/100)
                result = engine.value_synergies_dcf(revenue_values, cost_values, integration_values, int(horizon))
                a, b, d = st.columns(3)
                a.metric("TOTAL SYNERGY VALUE", f'{result["total_synergy_value"]:,.2f}')
                b.metric("EXPLICIT FORECAST PV", f'{result["explicit_forecast_pv"]:,.2f}')
                d.metric("TERMINAL VALUE PV", f'{result["terminal_value_pv"]:,.2f}')
                if purchase_price > 0:
                    st.json({"synergy_multiple": engine.calculate_synergy_multiple(result["total_synergy_value"], purchase_price, standalone_value or None)}, expanded=True)
                st.dataframe(result["yearly_projections"], use_container_width=True, hide_index=True)
                st.json({"valuation_assumptions": result["valuation_assumptions"], "terminal_value_pct": result["terminal_value_pct"]}, expanded=True)
            except Exception as exc:
                st.error(f"Native synergy valuation: {type(exc).__name__}: {exc}")
