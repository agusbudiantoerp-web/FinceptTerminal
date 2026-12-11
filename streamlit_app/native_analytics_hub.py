from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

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
    st.caption("Uses Fincept's original alternative-investment analyzer suite for digital assets, commodities, private capital, real estate, hedge funds, specialist bonds, annuities and strategy/risk analysis.")
    with st.form("native_alt_investment_form"):
        a, b = st.columns(2)
        with a:
            command = st.selectbox("Asset / analysis family", ALT_COMMANDS)
        with b:
            method = st.text_input("Native method", ALT_DEFAULT_METHOD[command])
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
            if not isinstance(data, dict):
                raise ValueError("Input must be a JSON object.")
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid JSON: {exc}")
            return
        if command == "performance":
            args = [command, "--returns", json.dumps(data.get("returns", [])), "--method", method]
            if data.get("benchmark") is not None:
                args += ["--benchmark", json.dumps(data["benchmark"])]
            result = _run(ALTERNATIVE, args)
        elif command == "risk":
            args = [command, "--returns", json.dumps(data.get("returns", [])), "--method", method,
                    "--confidence-level", str(data.get("confidence_level", 0.95))]
            result = _run(ALTERNATIVE, args)
        else:
            result = _run(ALTERNATIVE, [command, "--data", "-", "--method", method],
                          stdin=json.dumps(data, allow_nan=False))
        if result.get("success") is False or result.get("error"):
            st.error(result.get("error", "Native alternative-investment engine failed."))
        else:
            st.success(f"Native alternative-investment engine completed · {command} / {method}")
            st.json(result, expanded=True)
            st.download_button("EXPORT JSON", json.dumps(result, indent=2, ensure_ascii=False).encode(), f"alternative_{command}_{method}.json", "application/json")
    st.caption("Inputs are not market feeds. Supply verified data in the engine's documented schema. Some analyses are product guides rather than numerical valuations; inspect returned metadata and limitations.")
