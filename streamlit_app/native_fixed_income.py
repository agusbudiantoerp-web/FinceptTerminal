from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "fincept-qt" / "scripts" / "Analytics" / "fixedIncome" / "cli.py"


def _invoke(args: list[str], timeout: int = 120) -> dict:
    if not CLI.is_file():
        return {"error": "Original Fincept fixed-income CLI is not present in this checkout."}
    try:
        result = subprocess.run([sys.executable, str(CLI), *args], cwd=str(ROOT),
                                text=True, capture_output=True, timeout=timeout)
        if not result.stdout.strip():
            return {"error": (result.stderr or "Native CLI returned no output")[-2000:]}
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        if result.returncode and not payload.get("error"):
            payload["error"] = (result.stderr or "Native CLI failed")[-2000:]
        return payload
    except subprocess.TimeoutExpired:
        return {"error": f"Native fixed-income calculation timed out after {timeout} seconds."}
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _run_fixed_income_command(command: str, params: dict) -> dict:
    return _invoke([command, json.dumps(params, allow_nan=False)])


def _render_curve_studio() -> None:
    st.subheader("Yield Curve Construction & Shape Analytics")
    st.caption("Input par/spot-like yields and maturities to explore curve shape, fit parametric curves, interpolate or bootstrap. Confirm input convention before using outputs.")
    defaults_m = "0.25, 0.5, 1, 2, 5, 7, 10, 20, 30"
    defaults_y = "5.20, 5.10, 4.95, 4.70, 4.35, 4.30, 4.40, 4.55, 4.60"
    c1, c2 = st.columns(2)
    with c1:
        maturities_text = st.text_input("Maturities in years", defaults_m, key="fi_curve_maturities")
    with c2:
        yields_text = st.text_input("Yields in percent", defaults_y, key="fi_curve_yields")
    method = st.selectbox("Curve model", ["curve_shape", "nelson_siegel", "svensson", "interpolate", "forward_curve"], key="fi_curve_method")
    target_text = st.text_input("Interpolation target maturities (years)", "0.5, 1, 3, 5, 10, 15, 20, 30", key="fi_curve_targets")
    try:
        maturities = [float(x.strip()) for x in maturities_text.split(",") if x.strip()]
        yields = [float(x.strip()) / 100 for x in yields_text.split(",") if x.strip()]
        targets = [float(x.strip()) for x in target_text.split(",") if x.strip()]
        if len(maturities) != len(yields) or len(maturities) < 3 or any(x <= 0 for x in maturities) or any(not (0 < x < 1) for x in yields):
            raise ValueError("Provide matching maturity/yield arrays, at least 3 points, positive maturities and yields between 0% and 100%.")
        if len(set(maturities)) != len(maturities):
            raise ValueError("Maturities must be unique.")
        curve = pd.DataFrame({"Maturity (years)": maturities, "Yield (%)": [x * 100 for x in yields]}).sort_values("Maturity (years)")
        st.plotly_chart(px.line(curve, x="Maturity (years)", y="Yield (%)", markers=True, title="User-supplied yield curve", template="plotly_dark"), use_container_width=True)
        params = {"maturities": maturities, "yields": yields}
        if method == "interpolate":
            params.update({"target_maturities": targets, "method": "linear"})
        if method == "forward_curve":
            params = {"spot_rates": [[m, y] for m, y in zip(maturities, yields)]}
        if st.button("RUN NATIVE CURVE ANALYSIS", type="primary", key="fi_run_curve"):
            if method == "svensson" and len(maturities) < 6:
                st.error("Svensson fit requires at least six points.")
            elif method == "nelson_siegel" and len(maturities) < 4:
                st.error("Nelson-Siegel fit requires at least four points.")
            else:
                result = _run_fixed_income_command(method, params)
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.session_state["fi_curve_result"] = result
        if st.session_state.get("fi_curve_result"):
            st.json(st.session_state["fi_curve_result"])
            st.download_button("EXPORT CURVE RESULT JSON", json.dumps(st.session_state["fi_curve_result"], indent=2).encode(), "ulil_yield_curve_analysis.json", "application/json")
    except ValueError as exc:
        st.warning(str(exc))


def _render_bond_risk_studio() -> None:
    st.subheader("Bond Pricing, Duration, Convexity & DV01")
    c1, c2, c3 = st.columns(3)
    with c1:
        face = st.number_input("Face value", min_value=1.0, value=1000.0, step=100.0, key="fi_face")
        coupon = st.number_input("Annual coupon (%)", min_value=0.0, max_value=100.0, value=5.0, step=0.25, key="fi_coupon")
    with c2:
        ytm = st.number_input("Yield to maturity (%)", min_value=-10.0, max_value=100.0, value=6.0, step=0.25, key="fi_ytm")
        years = st.number_input("Years to maturity", min_value=0.01, max_value=100.0, value=5.0, step=0.5, key="fi_years")
    with c3:
        frequency = st.selectbox("Coupon frequency", [0, 1, 2, 4, 12], index=2, key="fi_frequency")
        shock_bps = st.number_input("Yield shock (bps)", min_value=1.0, max_value=1000.0, value=25.0, step=5.0, key="fi_shock")
    if st.button("PRICE BOND & CALCULATE RISK", type="primary", key="fi_run_bond_risk"):
        base = {"face_value": face, "coupon_rate": coupon / 100, "years_to_maturity": years,
                "ytm": ytm / 100, "frequency": frequency}
        results = {}
        for command in ["price", "macaulay_duration", "modified_duration", "convexity"]:
            results[command] = _run_fixed_income_command(command, base)
        price_result = results["price"]
        if price_result.get("error"):
            st.error(price_result["error"])
        else:
            bond_price = price_result.get("price", price_result.get("clean_price"))
            if bond_price is not None:
                results["price_up"] = _run_fixed_income_command("price", {**base, "ytm": (ytm + shock_bps / 100) / 100})
                results["price_down"] = _run_fixed_income_command("price", {**base, "ytm": (ytm - shock_bps / 100) / 100})
            st.session_state["fi_bond_results"] = results
    results = st.session_state.get("fi_bond_results")
    if results:
        for name, result in results.items():
            if result.get("error"):
                st.error(f"{name}: {result['error']}")
            else:
                with st.expander(name.replace("_", " ").title(), expanded=name == "price"):
                    st.json(result)
        st.download_button("EXPORT BOND RISK JSON", json.dumps(results, indent=2).encode(), "ulil_bond_risk_analysis.json", "application/json")
    st.caption("Duration/convexity and DV01 are model-based sensitivities. Actual bond valuation also depends on settlement, accrued interest, day-count, calendar and market conventions.")


def _render_credit_studio() -> None:
    st.subheader("Credit Risk & Expected Loss")
    c1, c2, c3 = st.columns(3)
    with c1:
        exposure = st.number_input("Exposure at default", min_value=0.0, value=1_000_000.0, step=100_000.0, key="fi_credit_ead")
        pd_pct = st.number_input("Probability of default (%)", min_value=0.0, max_value=100.0, value=2.0, step=0.25, key="fi_credit_pd")
    with c2:
        recovery = st.number_input("Recovery rate (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0, key="fi_credit_recovery")
        confidence = st.number_input("Credit VaR confidence (%)", min_value=50.0, max_value=99.9, value=99.0, step=0.5, key="fi_credit_confidence")
    with c3:
        correlation = st.number_input("Asset correlation", min_value=0.0, max_value=0.99, value=0.20, step=0.05, key="fi_credit_corr")
        years = st.number_input("Cumulative PD horizon (years)", min_value=1, max_value=50, value=5, key="fi_credit_years")
    if st.button("RUN CREDIT RISK ANALYSIS", type="primary", key="fi_run_credit"):
        params = {"exposure": exposure, "probability_of_default": pd_pct / 100,
                  "recovery_rate": recovery / 100, "confidence_level": confidence / 100,
                  "correlation": correlation}
        results = {
            "expected_loss": _run_fixed_income_command("expected_loss", params),
            "credit_var": _run_fixed_income_command("credit_var", params),
            "cumulative_pd": _run_fixed_income_command("cumulative_pd", {
                "annual_pd": pd_pct / 100, "years": years, "method": "hazard"}),
        }
        st.session_state["fi_credit_results"] = results
    results = st.session_state.get("fi_credit_results")
    if results:
        for name, result in results.items():
            with st.expander(name.replace("_", " ").title(), expanded=True):
                st.json(result)
        st.download_button("EXPORT CREDIT RISK JSON", json.dumps(results, indent=2).encode(), "ulil_credit_risk.json", "application/json")
    st.caption("Credit VaR uses the native model's assumptions. PD and recovery inputs are scenario assumptions, not agency ratings or market-implied probabilities.")


def _render_bond_portfolio_studio() -> None:
    st.subheader("Bond Portfolio Duration, DV01 & Immunization")
    st.caption("Portfolio calculations use market-value weights and caller-supplied holding duration, convexity, yield and maturity. Calculate duration/convexity for each bond first, then enter those outputs here.")
    sample = [
        {"identifier": "GOV-2Y", "market_value": 400000000, "duration": 1.85, "convexity": 4.2, "ytm": 0.052, "maturity": 2},
        {"identifier": "GOV-5Y", "market_value": 350000000, "duration": 4.35, "convexity": 23.0, "ytm": 0.055, "maturity": 5},
        {"identifier": "CORP-10Y", "market_value": 250000000, "duration": 7.1, "convexity": 68.0, "ytm": 0.067, "maturity": 10},
    ]
    raw = st.text_area("Bond holdings JSON", json.dumps(sample, indent=2), height=250, key="fi_portfolio_holdings")
    key_rates_text = st.text_input("Key maturity buckets (years)", "1, 2, 3, 5, 7, 10, 20, 30", key="fi_portfolio_key_rates")
    if st.button("ANALYZE BOND PORTFOLIO", type="primary", key="fi_run_portfolio"):
        try:
            holdings = json.loads(raw)
            if not isinstance(holdings, list) or not holdings:
                raise ValueError("Holdings must be a non-empty JSON array.")
            key_rates = [float(x.strip()) for x in key_rates_text.split(",") if x.strip()]
            if not key_rates or any(x <= 0 for x in key_rates):
                raise ValueError("Key rate buckets must be positive maturities.")
            params = {"holdings": holdings}
            results = {
                "portfolio_metrics": _run_fixed_income_command("portfolio_metrics", params),
                "duration_contribution": _run_fixed_income_command("duration_contribution", params),
                "key_rate_exposure": _run_fixed_income_command("key_rate_exposure", {"holdings": holdings, "key_rates": key_rates}),
            }
            st.session_state["fi_portfolio_results"] = results
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid portfolio input: {exc}")
    results = st.session_state.get("fi_portfolio_results")
    if results:
        for name, result in results.items():
            if result.get("error"):
                st.error(f"{name}: {result['error']}")
            else:
                with st.expander(name.replace("_", " ").title(), expanded=True):
                    st.json(result)
        st.download_button("EXPORT BOND PORTFOLIO ANALYTICS JSON", json.dumps(results, indent=2).encode(), "ulil_bond_portfolio_analytics.json", "application/json")
    st.caption("The example holdings are illustrative, not market quotes. The CLI's key-rate exposure command buckets each whole holding to its nearest tenor; it is not key-rate duration or a curve-shock sensitivity.")


def native_fixed_income_page():
    st.title("NATIVE FIXED-INCOME ANALYTICS")
    st.caption("Browser workbench for Fincept's original fixedIncome CLI: bond pricing, yield curves, duration/convexity, credit risk, portfolio analytics, structured products and market structure.")
    catalog = _invoke(["list"])
    modules = catalog.get("modules", {}) if isinstance(catalog, dict) else {}
    commands = [item.get("command") for rows in modules.values() for item in rows if item.get("command")]
    if not commands:
        st.error(catalog.get("error", "Unable to load native command catalog."))
        return
    st.metric("NATIVE ANALYTICS COMMANDS", len(commands), "Original Fincept fixedIncome CLI")
    tabs = st.tabs(["Yield Curve Studio", "Bond Risk Studio", "Credit Risk Studio", "Bond Portfolio Studio", "Native Command Console"])
    with tabs[0]:
        _render_curve_studio()
    with tabs[1]:
        _render_bond_risk_studio()
    with tabs[2]:
        _render_credit_studio()
    with tabs[3]:
        _render_bond_portfolio_studio()
    with tabs[4]:
        selected = st.selectbox("Analysis command", commands, index=commands.index("price") if "price" in commands else 0)
        examples = {
            "price": {"ytm": 0.06, "face_value": 1000, "coupon_rate": 0.05, "years_to_maturity": 5, "frequency": 2},
            "modified_duration": {"ytm": 0.06, "face_value": 1000, "coupon_rate": 0.05, "years_to_maturity": 5, "frequency": 2},
            "bootstrap": {"maturities": [0.5, 1, 2, 5, 10], "yields": [0.05, 0.049, 0.046, 0.043, 0.043]},
            "expected_loss": {"exposure": 1000000, "probability_of_default": 0.02, "recovery_rate": 0.4},
            "curve_shape": {"maturities": [0.25, 0.5, 1, 2, 5, 10], "yields": [0.052, 0.051, 0.049, 0.045, 0.043, 0.044]},
        }
        default = examples.get(selected, {})
        raw = st.text_area("Native command parameters (JSON)", json.dumps(default, indent=2), height=190)
        with st.expander("Command reference"):
            for module_name, rows in modules.items():
                st.markdown("**" + module_name.replace("_", " ").title() + "**")
                st.caption(", ".join(item.get("command", "") for item in rows))
            st.caption("Rates, yields, spreads and probabilities are decimals unless the parameter name explicitly says bps or pct. Durations are in years. Read the native command reference for day-count and settlement conventions.")
        if st.button("RUN ORIGINAL FINCEPT FIXED-INCOME ENGINE", type="primary", use_container_width=True):
            try:
                params = json.loads(raw)
                if not isinstance(params, dict):
                    raise ValueError("Parameters must be a JSON object.")
                result = _run_fixed_income_command(selected, params)
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.success(f"Native calculation completed · {selected}")
                    st.json(result, expanded=True)
                    st.download_button("EXPORT RESULT JSON", json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"), f"fixed_income_{selected}.json", "application/json")
            except (json.JSONDecodeError, ValueError) as exc:
                st.error(f"Invalid parameters: {exc}")
    st.caption("These are model outputs, not live bond quotes. No orders or trades are executed.")
