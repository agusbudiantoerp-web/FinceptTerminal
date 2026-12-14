from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = ROOT / "fincept-qt" / "scripts" / "Analytics"
STATSMODELS = ANALYTICS / "statsmodels_cli.py"
ALTERNATIVE = ANALYTICS / "alternateInvestment" / "cli.py"

STAT_COMMANDS = [
    "arima", "arima_forecast", "sarimax", "exponential_smoothing", "stl_decompose",
    "adf_test", "kpss_test", "acf", "pacf", "ljung_box", "ols",
    "regression_diagnostics", "logit", "glm", "ttest_ind", "ttest_1samp",
    "jarque_bera", "descriptive", "ttest_power", "pca", "kde", "lowess"
]
ALT_COMMANDS = [
    "digital-assets", "hedge-funds", "natural-resources", "private-capital",
    "real-estate", "intl-reit", "performance", "risk", "tips", "ibonds",
    "high-yield", "preferred-stocks", "pme", "convertible-bonds", "annuities",
    "inflation-annuity", "em-bonds", "managed-futures", "market-neutral",
    "stable-value", "eia", "asset-location", "covered-calls", "sri",
    "leveraged-funds", "structured-products", "variable-annuities"
]
ALT_DEFAULT_METHOD = {
    "digital-assets": "fundamental", "hedge-funds": "metrics", "natural-resources": "basis",
    "private-capital": "metrics", "real-estate": "summary", "intl-reit": "diversification",
    "performance": "twr", "risk": "var", "tips": "real_yield", "ibonds": "composite_rate",
    "high-yield": "credit_analysis", "preferred-stocks": "yield_analysis", "pme": "correlation",
    "convertible-bonds": "conversion_premium", "annuities": "payouts", "inflation-annuity": "compare_fixed",
    "em-bonds": "yield_spread", "managed-futures": "trend_following", "market-neutral": "beta_analysis",
    "stable-value": "market_to_book", "eia": "crediting", "asset-location": "optimal",
    "covered-calls": "tax", "sri": "performance", "leveraged-funds": "decay",
    "structured-products": "complexity", "variable-annuities": "fees"
}


def _run(script: Path, args: list[str], timeout: int = 180, stdin: str | None = None) -> dict:
    if not script.is_file():
        return {"success": False, "error": f"Native engine file not found: {script.name}"}
    try:
        p = subprocess.run([sys.executable, str(script), *args], cwd=str(ROOT),
                           input=stdin, text=True, capture_output=True, timeout=timeout)
        if not p.stdout.strip():
            return {"success": False, "error": (p.stderr or "Native engine returned no output")[-2500:]}
        result = json.loads(p.stdout.strip().splitlines()[-1])
        if p.returncode and not isinstance(result, dict):
            return {"success": False, "error": (p.stderr or "Native engine failed")[-2500:]}
        return result if isinstance(result, dict) else {"result": result}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Native engine timed out after {timeout} seconds."}
    except (OSError, json.JSONDecodeError) as exc:
        return {"success": False, "error": f"{type(exc).__name__}: {exc}"}


def native_statistics_page():
    st.title("NATIVE STATISTICAL & ECONOMETRIC WORKBENCH")
    st.caption("Direct adapter to Fincept's original statsmodels CLI. Statistical tests, econometrics, regression, time-series modelling, multivariate and nonparametric analytics.")
    with st.form("native_statsmodels_form"):
        command = st.selectbox("Analysis", STAT_COMMANDS)
        samples = {
            "descriptive": {"data": [0.012, -0.004, 0.021, 0.008, 0.015, -0.009, 0.011]},
            "adf_test": {"data": [101, 102, 101, 104, 103, 105, 107, 106, 109, 110]},
            "arima_forecast": {"data": [100, 101, 99, 103, 105, 104, 108, 109, 111, 110, 114, 116], "order": [1, 1, 1], "steps": 5},
            "ols": {"y": [1.1, 1.8, 3.2, 3.9, 5.1], "x": [[1], [2], [3], [4], [5]]},
            "ttest_ind": {"sample1": [12, 14, 13, 15, 16], "sample2": [10, 11, 12, 10, 13]},
            "pca": {"data": {"asset_a": [0.01, 0.02, -0.01, 0.03, 0.015], "asset_b": [0.012, 0.018, -0.008, 0.025, 0.01]}, "n_components": 2}
        }
        raw = st.text_area("Parameters (JSON)", json.dumps(samples.get(command, {"data": []}), indent=2), height=210)
        submit = st.form_submit_button("RUN ORIGINAL STATSMODELS ENGINE", type="primary", use_container_width=True)
    if submit:
        try:
            params = json.loads(raw)
            if not isinstance(params, dict):
                raise ValueError("Parameters must be a JSON object.")
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid JSON: {exc}")
            return
        with st.spinner("Running Fincept statsmodels CLI…"):
            result = _run(STATSMODELS, [command, json.dumps(params, allow_nan=False)])
        if result.get("error"):
            st.error(result["error"])
        else:
            st.success(f"Native statistical engine completed · {command}")
            st.json(result, expanded=True)
            st.download_button("EXPORT JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), f"statsmodels_{command}.json", "application/json")
    st.caption("Provide observations in chronological order. Results depend on the installed statsmodels/scientific Python packages. Check sample size, stationarity, model diagnostics and assumptions before interpretation.")


def native_alternative_investment_page():
    st.title("NATIVE ALTERNATIVE INVESTMENTS ANALYTICS")
    st.caption("Fincept-native research for private markets, real assets, infrastructure, specialist bonds, annuities and alternative strategies. Analytical only; no investment execution.")
    proforma_tab, reit_tab, native_tab = st.tabs(["REAL ESTATE UNDERWRITING", "LISTED REIT COMPARISON", "SPECIALIST ALTERNATIVES"])
    proforma_script = ANALYTICS / "alternateInvestment" / "real_estate_proforma.py"
    with proforma_tab:
        st.subheader("Institutional Real Estate Investment Pro Forma")
        st.caption("Annual operating model, monthly debt amortisation, exit valuation, levered/unlevered IRR and exit-cap × rent-growth sensitivity. Rates are entered as percentages.")
        with st.form("ulil_re_proforma_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                price = st.number_input("Purchase price", min_value=1.0, value=1000000.0, step=50000.0)
                rent = st.number_input("Year-1 gross annual rent", min_value=1.0, value=120000.0, step=5000.0)
                other = st.number_input("Other annual income", min_value=0.0, value=5000.0, step=1000.0)
                opex = st.number_input("Year-1 operating expenses", min_value=0.0, value=35000.0, step=2500.0)
                capex = st.number_input("Year-1 capex reserve", min_value=0.0, value=5000.0, step=500.0)
            with c2:
                ltv = st.slider("Loan-to-value (%)", 0, 90, 60)
                rate = st.number_input("Annual interest rate (%)", min_value=0.0, max_value=30.0, value=6.0, step=0.25)
                amort = st.number_input("Amortisation (years; 0 = interest-only)", min_value=0, max_value=40, value=25)
                io_years = st.number_input("Interest-only period (years)", min_value=0, max_value=30, value=0)
                hold = st.number_input("Investment holding period (years)", min_value=1, max_value=30, value=10)
            with c3:
                rent_growth = st.number_input("Annual rent growth (%)", min_value=-20.0, max_value=30.0, value=3.0, step=0.5)
                vacancy = st.number_input("Vacancy (%)", min_value=0.0, max_value=99.0, value=5.0, step=1.0)
                opex_growth = st.number_input("Operating cost growth (%)", min_value=-20.0, max_value=30.0, value=3.0, step=0.5)
                management = st.number_input("Management fee (% of effective income)", min_value=0.0, max_value=30.0, value=4.0, step=0.5)
                exit_cap = st.number_input("Exit capitalization rate (%)", min_value=0.1, max_value=30.0, value=6.5, step=0.25)
            c4, c5, c6 = st.columns(3)
            with c4:
                closing = st.number_input("Acquisition costs (%)", min_value=0.0, max_value=30.0, value=2.0, step=0.25)
            with c5:
                selling = st.number_input("Selling costs (%)", min_value=0.0, max_value=30.0, value=2.0, step=0.25)
            with c6:
                loan_fees = st.number_input("Loan fees (%)", min_value=0.0, max_value=20.0, value=1.0, step=0.25)
            run_proforma = st.form_submit_button("RUN REAL ESTATE UNDERWRITING", type="primary", use_container_width=True)
        if run_proforma:
            payload = {"price": price, "gross_rent": rent, "other_income": other, "opex": opex, "capex_reserve": capex,
                       "ltv": ltv / 100, "interest_rate": rate / 100, "amort_years": amort, "io_years": io_years,
                       "hold_years": hold, "rent_growth": rent_growth / 100, "vacancy": vacancy / 100,
                       "opex_growth": opex_growth / 100, "mgmt_fee": management / 100, "exit_cap": exit_cap / 100,
                       "closing_costs": closing / 100, "selling_costs": selling / 100, "loan_fees": loan_fees / 100}
            with st.spinner("Running Fincept real-estate pro forma engine…"):
                result = _run(proforma_script, ["proforma", "--stdin"], timeout=120, stdin=json.dumps(payload, allow_nan=False))
            if not result.get("success"):
                st.error(result.get("error", "Real-estate model failed."))
            else:
                data = result.get("data", {})
                summary = data.get("summary", {})
                st.success("Real-estate underwriting completed")
                m1, m2, m3, m4 = st.columns(4)
                for col, label, key, pct in [(m1, "Going-in cap rate", "going_in_cap", True), (m2, "Levered IRR", "levered_irr", True), (m3, "Unlevered IRR", "unlevered_irr", True), (m4, "Equity multiple", "equity_multiple", False)]:
                    value = summary.get(key)
                    col.metric(label, f"{value:.2%}" if pct and value is not None else (f"{value:.2f}x" if value is not None else "—"))
                m5, m6, m7, m8 = st.columns(4)
                for col, label, key, fmt in [(m5, "Equity required", "equity", "money"), (m6, "LTV", "ltv", "pct"), (m7, "Year-1 DSCR", "dscr_year1", "multiple"), (m8, "Debt yield", "debt_yield", "pct")]:
                    value = summary.get(key)
                    shown = f"{value:,.2f}" if value is not None and fmt == "money" else (f"{value:.2%}" if value is not None and fmt == "pct" else (f"{value:.2f}x" if value is not None else "—"))
                    col.metric(label, shown)
                years = pd.DataFrame(data.get("years", []))
                if not years.empty:
                    st.markdown("#### Annual operating and debt schedule")
                    st.dataframe(years, use_container_width=True, hide_index=True)
                    st.download_button("EXPORT ANNUAL UNDERWRITING CSV", years.to_csv(index=False).encode(), "ulil_real_estate_underwriting.csv", "text/csv")
                sens = data.get("sensitivity", {})
                values = sens.get("values", [])
                if values:
                    matrix = pd.DataFrame(values, index=[f"{x:.2%}" for x in sens.get("rows", [])], columns=[f"{x:.2%}" for x in sens.get("cols", [])])
                    st.markdown("#### Levered IRR sensitivity · Exit cap × rent growth")
                    st.dataframe(matrix.style.format("{:.2%}"), use_container_width=True)
                if data.get("notes"):
                    for note in data["notes"]: st.warning(note)
                st.caption(data.get("method", "Annual cash-flow model; review assumptions before relying on outputs."))
                st.download_button("EXPORT FULL UNDERWRITING JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), "ulil_real_estate_underwriting.json", "application/json")
    with reit_tab:
        st.subheader("Listed REIT Peer Comparison")
        st.caption("Yahoo Finance reference data; FFO is not supplied by Yahoo and must be entered manually to calculate P/FFO.")
        with st.form("ulil_reit_compare_form"):
            tickers_text = st.text_input("REIT tickers (comma-separated; max 10)", "O, PLD, SPG, VICI")
            ffo_text = st.text_area("Optional FFO per share JSON", "{}", height=90)
            run_reit = st.form_submit_button("RUN REIT PEER COMPARISON", use_container_width=True)
        if run_reit:
            try:
                ffo = json.loads(ffo_text)
                if not isinstance(ffo, dict): raise ValueError("FFO input must be a JSON object.")
                tickers = [x.strip().upper() for x in tickers_text.replace(";", ",").split(",") if x.strip()]
                if not 1 <= len(set(tickers)) <= 10: raise ValueError("Enter 1–10 unique REIT tickers.")
                result = _run(proforma_script, ["reit_compare", "--stdin"], timeout=180, stdin=json.dumps({"tickers": tickers, "ffo_per_share": ffo}, allow_nan=False))
                if not result.get("success"): st.error(result.get("error", "REIT comparison failed."))
                else:
                    rows = pd.DataFrame(result.get("data", {}).get("rows", []))
                    st.dataframe(rows, use_container_width=True, hide_index=True)
                    st.download_button("EXPORT REIT COMPARISON CSV", rows.to_csv(index=False).encode(), "ulil_reit_peer_comparison.csv", "text/csv")
                    for note in result.get("data", {}).get("notes", []): st.caption(note)
            except (json.JSONDecodeError, ValueError) as exc:
                st.error(str(exc))
    with native_tab:
        st.subheader("Fincept Native Alternative Investment Analyzers")
        with st.form("native_alt_investment_form"):
            a, b = st.columns(2)
            with a: command = st.selectbox("Asset / analysis family", ALT_COMMANDS)
            with b: method = st.text_input("Native method", ALT_DEFAULT_METHOD[command])
            starter = {
                "digital-assets": {"ticker": "BTC-USD", "name": "Bitcoin", "currency": "USD", "asset_type": "cryptocurrency", "market_cap": 0, "circulating_supply": 0, "trading_volume_24h": 0},
                "natural-resources": {"commodity_sector": "energy", "spot_price": 75, "futures_prices": {"3": 76, "6": 77}},
                "private-capital": {"investment_amount": 1000000, "current_value": 1250000, "holding_period": 5},
                "real-estate": {"property_value": 1000000, "gross_rental_income": 100000, "operating_expenses": 30000},
                "performance": {"returns": [0.02, -0.01, 0.03, 0.01, 0.015]},
                "risk": {"returns": [0.02, -0.01, 0.03, 0.01, 0.015, -0.02, 0.01]},
                "hedge-funds": {"monthly_returns": [0.01, 0.012, -0.005, 0.008, 0.011, 0.004, 0.009, -0.003, 0.014, 0.006, 0.01, 0.007]}
            }
            raw = st.text_area("Native input data (JSON)", json.dumps(starter.get(command, {}), indent=2), height=220)
            submit = st.form_submit_button("RUN ORIGINAL ALTERNATIVE INVESTMENT ENGINE", type="primary", use_container_width=True)
        if submit:
            try:
                data = json.loads(raw)
                if not isinstance(data, dict): raise ValueError("Input must be a JSON object.")
            except (json.JSONDecodeError, ValueError) as exc:
                st.error(f"Invalid JSON: {exc}")
            else:
                if command == "performance":
                    args = [command, "--returns", json.dumps(data.get("returns", [])), "--method", method]
                    if data.get("benchmark") is not None: args += ["--benchmark", json.dumps(data["benchmark"])]
                    result = _run(ALTERNATIVE, args)
                elif command == "risk":
                    args = [command, "--returns", json.dumps(data.get("returns", [])), "--method", method, "--confidence-level", str(data.get("confidence_level", 0.95))]
                    result = _run(ALTERNATIVE, args)
                else:
                    result = _run(ALTERNATIVE, [command, "--data", "-", "--method", method], stdin=json.dumps(data, allow_nan=False))
                if result.get("success") is False or result.get("error"): st.error(result.get("error", "Native alternative-investment engine failed."))
                else:
                    st.success(f"Native alternative-investment engine completed · {command} / {method}")
                    st.json(result, expanded=True)
                    st.download_button("EXPORT JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), f"alternative_{command}_{method}.json", "application/json")
        st.caption("Use verified source data. Product guides are general education, not personalized analysis; all outputs are research estimates.")
