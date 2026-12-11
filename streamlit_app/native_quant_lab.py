from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
QUANT_CLI = ROOT / "fincept-qt" / "scripts" / "Analytics" / "quant_analytics_cli.py"


def native_quant_lab_page(history_fn):
    st.title("NATIVE AI QUANT LAB")
    st.caption("Runs the quantitative analytics CLI included in the original Fincept source tree against historical price observations. Model/package availability varies by runtime.")
    a, b, c = st.columns(3)
    with a:
        symbol = st.text_input("Ticker", "BBCA.JK", key="native_quant_symbol").strip().upper()
    with b:
        period = st.selectbox("History", ["6mo", "1y", "2y", "5y", "10y"], index=2, key="native_quant_period")
    with c:
        command_label = st.selectbox("Analysis", [
            "Trend Analysis", "Stationarity Test", "ARIMA Model", "Forecasting",
            "Supervised Learning", "Unsupervised Learning", "Model Evaluation",
            "Resampling Methods", "Data Validation",
        ], key="native_quant_command")
    commands = {
        "Trend Analysis": "trend_analysis",
        "Stationarity Test": "stationarity_test",
        "ARIMA Model": "arima_model",
        "Forecasting": "forecasting",
        "Supervised Learning": "supervised_learning",
        "Unsupervised Learning": "unsupervised_learning",
        "Model Evaluation": "model_evaluation",
        "Resampling Methods": "resampling_methods",
        "Data Validation": "validate_data",
    }
    with st.form("native_quant_form"):
        payload = {}
        if command_label == "Trend Analysis":
            payload["trend_type"] = st.selectbox("Trend type", ["linear", "log-linear"])
        elif command_label == "Stationarity Test":
            payload["test_type"] = st.selectbox("Test", ["adf", "kpss"])
        elif command_label == "ARIMA Model":
            p, d, q = st.columns(3)
            with p: ar = int(st.number_input("AR order (p)", 0, 8, 1))
            with d: diff = int(st.number_input("Differencing (d)", 0, 3, 0))
            with q: ma = int(st.number_input("MA order (q)", 0, 8, 1))
            payload["order"] = [ar, diff, ma]
        elif command_label == "Forecasting":
            payload["horizon"] = int(st.number_input("Forecast horizon", 1, 120, 10))
            payload["method"] = st.selectbox("Forecast method", ["simple_exponential", "holt", "holt_winters", "arima"])
            payload["train_size"] = float(st.slider("Training share", 0.5, 0.95, 0.8, 0.05))
            payload["seasonal_periods"] = int(st.number_input("Seasonal periods", 2, 365, 5))
        elif command_label == "Supervised Learning":
            payload["problem_type"] = st.selectbox("Problem type", ["regression", "classification"])
            payload["n_lags"] = int(st.number_input("Lag features", 2, 30, 5))
            payload["algorithms"] = st.multiselect("Algorithms", ["ridge", "random_forest", "linear_regression", "gradient_boosting"], default=["ridge", "random_forest"])
        elif command_label == "Unsupervised Learning":
            payload["n_lags"] = int(st.number_input("Lag features", 2, 30, 5))
            payload["methods"] = st.multiselect("Methods", ["pca", "kmeans", "hierarchical"], default=["pca", "kmeans"])
        elif command_label == "Model Evaluation":
            payload["problem_type"] = st.selectbox("Problem type", ["regression", "classification"])
            payload["n_lags"] = int(st.number_input("Lag features", 2, 30, 5))
            payload["model_type"] = st.selectbox("Model", ["random_forest", "ridge", "linear_regression", "gradient_boosting"])
            payload["cv_folds"] = int(st.number_input("Cross-validation folds", 2, 10, 5))
        elif command_label == "Resampling Methods":
            payload["methods"] = st.multiselect("Methods", ["bootstrap", "jackknife", "permutation"], default=["bootstrap", "jackknife"])
            payload["n_resamples"] = int(st.number_input("Resamples", 100, 10000, 1000, 100))
        elif command_label == "Data Validation":
            payload["data_type"] = st.selectbox("Data type", ["general", "financial", "price", "returns"])
            payload["data_name"] = st.text_input("Dataset name", symbol or "price_series")
        submitted = st.form_submit_button("RUN NATIVE QUANT ANALYSIS", type="primary", use_container_width=True)
    if submitted:
        if not symbol:
            st.error("Enter a ticker.")
            return
        if not QUANT_CLI.is_file():
            st.error("Native quant analytics CLI is missing.")
            return
        data = history_fn(symbol, period)
        if data is None or data.empty or "Close" not in data:
            st.error("No historical Close series was returned for this ticker.")
            return
        close = pd.to_numeric(data["Close"], errors="coerce").dropna()
        if len(close) < 20:
            st.error("At least 20 valid price observations are required.")
            return
        payload["data"] = [float(x) for x in close.tolist()]
        payload.setdefault("interval", "1d")
        try:
            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
            with st.spinner(f"Running native quant analytics · {command_label} …"):
                proc = subprocess.run(
                    [sys.executable, str(QUANT_CLI), commands[command_label], encoded],
                    cwd=str(QUANT_CLI.parent),
                    capture_output=True,
                    text=True,
                    timeout=240,
                    check=False,
                )
            if not proc.stdout.strip():
                st.error("Native quant engine returned no output.")
                if proc.stderr:
                    st.code(proc.stderr[-8000:])
                return
            result = json.loads(proc.stdout)
            if proc.returncode != 0 or not result.get("success", False):
                st.error(str(result.get("error") or "Native quant analysis failed."))
                if proc.stderr:
                    with st.expander("Engine diagnostics"):
                        st.code(proc.stderr[-8000:])
                return
            st.success(f"{command_label} completed · {symbol} · {len(close)} observations")
            analysis = result.get("result", result)
            st.json(analysis)
            st.download_button("EXPORT QUANT RESULT JSON", json.dumps(result, indent=2, allow_nan=False).encode(), "native_quant_analysis.json", "application/json")
            if proc.stderr:
                with st.expander("Engine diagnostics"):
                    st.code(proc.stderr[-8000:])
        except subprocess.TimeoutExpired:
            st.error("Analysis exceeded the 4-minute execution limit.")
        except json.JSONDecodeError as exc:
            st.error(f"Native quant engine returned invalid JSON: {exc}")
        except Exception as exc:
            st.error(f"Native quant analysis could not run: {type(exc).__name__}: {exc}")
    st.warning("The native CLI may require optional packages such as statsmodels or scikit-learn that are not installed in every web deployment. If unavailable, the module reports the dependency error. Results are historical model diagnostics, not forecasts guaranteed to occur or investment recommendations.")
