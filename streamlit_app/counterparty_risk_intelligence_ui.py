from __future__ import annotations

import pandas as pd
import streamlit as st

from counterparty_risk_intelligence import (
    calculate_netting_exposure,
    calculate_xva,
    wrong_way_risk_stress,
    summarize_counterparty_exposure,
    build_xva_stress_scenarios,
    evaluate_counterparty_concentration_limits,
    xva_sensitivity_analysis,
    summarize_wrong_way_stress_attribution,
    convert_cumulative_pd_to_marginal,
    summarize_xva_term_structure,
    reconcile_xva_profile_coverage,
)


TRADE_SAMPLE = pd.DataFrame([
    {"trade_id":"IRS-001","counterparty":"BANK-A","netting_set":"CSA-001","mtm":2500000,
     "collateral_received":1000000,"collateral_posted":0,"threshold":250000,
     "independent_amount":100000,"minimum_transfer_amount":50000,"pfe_addon":400000},
    {"trade_id":"FX-002","counterparty":"BANK-A","netting_set":"CSA-001","mtm":-500000,
     "collateral_received":1000000,"collateral_posted":0,"threshold":250000,
     "independent_amount":100000,"minimum_transfer_amount":50000,"pfe_addon":150000},
    {"trade_id":"IRS-003","counterparty":"BANK-B","netting_set":"CSA-002","mtm":800000,
     "collateral_received":0,"collateral_posted":100000,"threshold":150000,
     "independent_amount":0,"minimum_transfer_amount":25000,"pfe_addon":250000},
])
PROFILE_SAMPLE = pd.DataFrame([
    {"counterparty":"BANK-A","netting_set":"CSA-001","year":1,"ee":1200000,"ene":300000,
     "discount_factor":0.96,"marginal_pd":0.008,"own_marginal_pd":0.006,"counterparty_lgd":0.60,"own_lgd":0.45,"funding_spread_bps":80},
    {"counterparty":"BANK-A","netting_set":"CSA-001","year":2,"ee":1500000,"ene":350000,
     "discount_factor":0.91,"marginal_pd":0.010,"own_marginal_pd":0.008,"counterparty_lgd":0.60,"own_lgd":0.45,"funding_spread_bps":85},
    {"counterparty":"BANK-A","netting_set":"CSA-001","year":3,"ee":1300000,"ene":280000,
     "discount_factor":0.86,"marginal_pd":0.012,"own_marginal_pd":0.010,"counterparty_lgd":0.60,"own_lgd":0.45,"funding_spread_bps":90},
    {"counterparty":"BANK-B","netting_set":"CSA-002","year":1,"ee":500000,"ene":150000,
     "discount_factor":0.96,"marginal_pd":0.006,"own_marginal_pd":0.006,"counterparty_lgd":0.55,"own_lgd":0.45,"funding_spread_bps":75},
    {"counterparty":"BANK-B","netting_set":"CSA-002","year":2,"ee":650000,"ene":180000,
     "discount_factor":0.91,"marginal_pd":0.008,"own_marginal_pd":0.008,"counterparty_lgd":0.55,"own_lgd":0.45,"funding_spread_bps":80},
    {"counterparty":"BANK-B","netting_set":"CSA-002","year":3,"ee":600000,"ene":160000,
     "discount_factor":0.86,"marginal_pd":0.009,"own_marginal_pd":0.009,"counterparty_lgd":0.55,"own_lgd":0.45,"funding_spread_bps":85},
])


PD_CURVE_SAMPLE = pd.DataFrame([
    {"counterparty":"BANK-A","netting_set":"CSA-001","year":1,"cumulative_pd":0.008},
    {"counterparty":"BANK-A","netting_set":"CSA-001","year":2,"cumulative_pd":0.018},
    {"counterparty":"BANK-A","netting_set":"CSA-001","year":3,"cumulative_pd":0.030},
    {"counterparty":"BANK-B","netting_set":"CSA-002","year":1,"cumulative_pd":0.006},
    {"counterparty":"BANK-B","netting_set":"CSA-002","year":2,"cumulative_pd":0.014},
    {"counterparty":"BANK-B","netting_set":"CSA-002","year":3,"cumulative_pd":0.023},
])


def counterparty_risk_intelligence_page():
    st.title("COUNTERPARTY CREDIT RISK & XVA INTELLIGENCE")
    st.caption("Netting-set current exposure, collateral-adjusted PFE proxy, EE/ENE profile, simplified CVA/DVA/FVA and deterministic wrong-way risk stress. Supply legally validated netting sets and calibrated exposure profiles.")
    st.download_button("DOWNLOAD TRADE / NETTING TEMPLATE", TRADE_SAMPLE.to_csv(index=False).encode(),
                       "ulil_counterparty_netting_template.csv", "text/csv")
    st.download_button("DOWNLOAD EE / ENE PROFILE TEMPLATE", PROFILE_SAMPLE.to_csv(index=False).encode(),
                       "ulil_counterparty_exposure_profile.csv", "text/csv")
    trade_file = st.file_uploader("Trade and collateral data CSV", type=["csv"], key="ulil_cpty_trades")
    profile_file = st.file_uploader("Expected exposure profile CSV", type=["csv"], key="ulil_cpty_profile")
    trades = pd.read_csv(trade_file) if trade_file is not None else TRADE_SAMPLE.copy()
    profile = pd.read_csv(profile_file) if profile_file is not None else PROFILE_SAMPLE.copy()

    st.subheader("Trade and netting-set data")
    st.dataframe(trades, use_container_width=True, hide_index=True)
    st.subheader("Exposure profile")
    st.dataframe(profile, use_container_width=True, hide_index=True)

    st.subheader("Cumulative PD curve conversion")
    st.caption("Upload cumulative default probabilities by counterparty, netting set and horizon. The engine derives unconditional marginal PD for period CVA weighting and conditional forward PD; it does not infer or calibrate a credit curve.")
    st.download_button("DOWNLOAD CUMULATIVE PD CURVE TEMPLATE",
                       PD_CURVE_SAMPLE.to_csv(index=False).encode(),
                       "ulil_cumulative_pd_curve_template.csv", "text/csv")
    pd_curve_file = st.file_uploader("Cumulative PD curve CSV", type=["csv"], key="ulil_cpty_pd_curve")
    pd_curve = pd.read_csv(pd_curve_file) if pd_curve_file is not None else PD_CURVE_SAMPLE.copy()
    try:
        converted_pd = convert_cumulative_pd_to_marginal(pd_curve)
        st.dataframe(converted_pd, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CONVERTED MARGINAL PD CSV",
                           converted_pd.to_csv(index=False).encode(),
                           "ulil_converted_marginal_pd.csv", "text/csv")
        use_converted_pd = st.checkbox(
            "Use converted marginal PD in XVA (match counterparty / netting set / year)",
            value=False, key="ulil_cpty_use_converted_pd"
        )
    except Exception as exc:
        converted_pd = None
        use_converted_pd = False
        st.error(f"PD curve conversion failed: {type(exc).__name__}: {exc}")

    a, b, c = st.columns(3)
    with a:
        pfe_multiplier = st.number_input("PFE add-on multiplier", min_value=0.0, max_value=10.0, value=2.33, step=0.1)
        ee_multiplier = st.number_input("Wrong-way EE multiplier", min_value=1.0, max_value=10.0, value=1.5, step=0.1)
    with b:
        pd_multiplier = st.number_input("Wrong-way PD multiplier", min_value=1.0, max_value=10.0, value=1.5, step=0.1)
        lgd_uplift = st.number_input("Wrong-way LGD uplift", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
    with c:
        st.caption("XVA assumptions")
        st.info("CVA/DVA use supplied marginal PD and LGD by period. FVA is a simplified EE × funding-spread proxy; no discount-period integration or funding benefit netting.")

    if st.button("RUN COUNTERPARTY & XVA ANALYSIS", type="primary", use_container_width=True):
        try:
            netting = calculate_netting_exposure(trades, pfe_multiplier)
            xva_input_profile = profile.copy()
            if use_converted_pd:
                if converted_pd is None:
                    raise ValueError("A valid cumulative PD curve is required when conversion is enabled.")
                keys = ["counterparty", "netting_set", "year"]
                mapped = converted_pd[keys + ["marginal_pd"]]
                xva_input_profile = xva_input_profile.drop(columns=["marginal_pd"]).merge(
                    mapped, on=keys, how="left", validate="one_to_one"
                )
                if xva_input_profile["marginal_pd"].isna().any():
                    raise ValueError("Cumulative PD curve does not cover every XVA profile row.")
            xva_profile, xva_summary = calculate_xva(xva_input_profile)
            wrong_way = wrong_way_risk_stress(xva_input_profile, ee_multiplier, pd_multiplier, lgd_uplift)
            wrong_way_attribution = summarize_wrong_way_stress_attribution(wrong_way)
            counterparty_summary = summarize_counterparty_exposure(netting)
            coverage_audit = reconcile_xva_profile_coverage(netting, xva_input_profile)
            stress_scenarios = build_xva_stress_scenarios(profile)
            sensitivity = xva_sensitivity_analysis(profile)
            st.session_state["ulil_cpty_results"] = (
                netting, xva_profile, xva_summary, wrong_way,
                counterparty_summary, stress_scenarios, sensitivity, wrong_way_attribution, coverage_audit
            )
            st.success("Counterparty and XVA analysis completed.")
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")

    if "ulil_cpty_results" in st.session_state:
        netting, xva_profile, summary, wrong_way, counterparty_summary, stress_scenarios, sensitivity, wrong_way_attribution, coverage_audit = st.session_state["ulil_cpty_results"]
        st.subheader("Counterparty exposure dashboard")
        cols = st.columns(4)
        cols[0].metric("Current exposure", f"{netting.current_exposure.sum():,.0f}")
        cols[1].metric("PFE proxy", f"{netting.pfe_proxy.sum():,.0f}")
        cols[2].metric("Peak EE", f"{summary['Peak EE']:,.0f}")
        cols[3].metric("Peak ENE", f"{summary['Peak ENE']:,.0f}")
        st.dataframe(netting, use_container_width=True, hide_index=True)
        st.subheader("Counterparty concentration")
        st.dataframe(counterparty_summary, use_container_width=True, hide_index=True)
        st.download_button("EXPORT COUNTERPARTY CONCENTRATION CSV",
                           counterparty_summary.to_csv(index=False).encode(),
                           "ulil_counterparty_concentration.csv", "text/csv")
        st.subheader("Counterparty concentration limits")
        limit_a, limit_b = st.columns(2)
        with limit_a:
            exposure_limit = st.number_input("Maximum current exposure share (%)", min_value=0.0, max_value=100.0, value=35.0, step=1.0)
        with limit_b:
            pfe_limit = st.number_input("Maximum PFE proxy share (%)", min_value=0.0, max_value=100.0, value=35.0, step=1.0)
        concentration_limits = evaluate_counterparty_concentration_limits(
            counterparty_summary,
            {"current_exposure_share_pct": exposure_limit, "pfe_share_pct": pfe_limit},
        )
        st.dataframe(concentration_limits, use_container_width=True, hide_index=True)
        st.download_button("EXPORT COUNTERPARTY LIMIT AUDIT CSV",
                           concentration_limits.to_csv(index=False).encode(),
                           "ulil_counterparty_concentration_limits.csv", "text/csv")
        st.subheader("Trade-to-XVA profile coverage control")
        st.caption("Exact counterparty and netting-set key reconciliation. This is a completeness control; current exposure and expected exposure are different measures and are not forced to match.")
        st.dataframe(coverage_audit, use_container_width=True, hide_index=True)
        st.download_button("EXPORT XVA COVERAGE AUDIT CSV", coverage_audit.to_csv(index=False).encode(),
                           "ulil_xva_coverage_audit.csv", "text/csv")
        st.subheader("XVA valuation summary")
        cols = st.columns(4)
        cols[0].metric("CVA", f"{summary['CVA']:,.2f}")
        cols[1].metric("DVA", f"{summary['DVA']:,.2f}")
        cols[2].metric("FVA", f"{summary['FVA']:,.2f}")
        cols[3].metric("Net XVA", f"{summary['Net XVA (CVA-DVA+FVA)']:,.2f}")
        st.write(summary)
        st.subheader("Exposure and XVA contributions")
        st.dataframe(xva_profile, use_container_width=True, hide_index=True)
        st.subheader("XVA term structure and cumulative valuation")
        xva_term_structure = summarize_xva_term_structure(xva_profile)
        st.caption("Annual contributions are aggregated across supplied counterparties and netting sets. Cumulative values sum observed horizon years only; missing years are not interpolated.")
        st.line_chart(xva_term_structure.set_index("Year")[[
            "Cumulative_CVA", "Cumulative_DVA", "Cumulative_FVA", "Cumulative_Net_XVA"
        ]])
        st.dataframe(xva_term_structure, use_container_width=True, hide_index=True)
        st.download_button("EXPORT XVA TERM STRUCTURE CSV",
                           xva_term_structure.to_csv(index=False).encode(),
                           "ulil_xva_term_structure.csv", "text/csv")
        st.subheader("XVA wrong-way scenario ladder")
        st.dataframe(stress_scenarios, use_container_width=True, hide_index=True)
        st.download_button("EXPORT XVA SCENARIO LADDER CSV",
                           stress_scenarios.to_csv(index=False).encode(),
                           "ulil_xva_stress_scenarios.csv", "text/csv")
        st.subheader("One-factor XVA sensitivity analysis")
        sensitivity_metric = st.selectbox("Sensitivity output", ["Net XVA", "CVA", "DVA", "FVA"],
                                          key="ulil_xva_sensitivity_metric")
        sensitivity_chart = sensitivity.pivot(index="Multiplier", columns="Factor", values=sensitivity_metric)
        st.line_chart(sensitivity_chart)
        st.dataframe(sensitivity, use_container_width=True, hide_index=True)
        st.download_button("EXPORT XVA SENSITIVITY CSV",
                           sensitivity.to_csv(index=False).encode(),
                           "ulil_xva_sensitivity.csv", "text/csv")
        st.caption("One-factor shocks are applied independently to supplied exposure, default probability, LGD and funding-spread inputs. Probability and LGD shocks are capped at 100%; this is a sensitivity grid, not a calibrated joint scenario.")
        st.subheader("Configured wrong-way risk stress")
        base_cva = float(wrong_way.base_cva.sum())
        stressed_cva = float(wrong_way.stressed_cva.sum())
        st.metric("Stressed CVA", f"{stressed_cva:,.2f}", f"{stressed_cva-base_cva:,.2f} vs base")
        st.dataframe(wrong_way, use_container_width=True, hide_index=True)
        st.subheader("Wrong-way CVA attribution by counterparty / netting set")
        st.caption("Incremental CVA is allocated to each supplied counterparty/netting-set profile; shares reconcile to total incremental CVA. Deterministic scenario attribution, not stochastic dependence calibration.")
        st.dataframe(wrong_way_attribution, use_container_width=True, hide_index=True)
        st.download_button("EXPORT WRONG-WAY ATTRIBUTION CSV",
                           wrong_way_attribution.to_csv(index=False).encode(),
                           "ulil_wrong_way_cva_attribution.csv", "text/csv")
        st.download_button("EXPORT NETTING / PFE CSV", netting.to_csv(index=False).encode(),
                           "ulil_counterparty_netting_pfe.csv", "text/csv")
        st.download_button("EXPORT XVA PROFILE CSV", xva_profile.to_csv(index=False).encode(),
                           "ulil_xva_contribution_profile.csv", "text/csv")
        st.download_button("EXPORT WRONG-WAY STRESS CSV", wrong_way.to_csv(index=False).encode(),
                           "ulil_wrong_way_risk_stress.csv", "text/csv")
    st.caption("Limitations: PFE is a transparent current-exposure plus add-on proxy, not a Monte Carlo exposure simulation. Netting is assumed enforceable within each supplied netting set. Collateral terms are applied once per set. CVA/DVA use supplied marginal default probabilities and period exposures; FVA is a simplified undiscounted-in-time spread proxy. No legal opinions, CSA dispute mechanics, collateral haircuts, MPOR, wrong-way stochastic dependence, SIMM, regulatory capital or live trade feed.")
