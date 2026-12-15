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

    with st.expander("AI FACTOR DISCOVERY · LEAKAGE-AWARE WALK-FORWARD ML", expanded=False):
        st.caption("Train Ridge and Random Forest models on trailing price/volume factors, then evaluate only on a chronological out-of-sample window. This is a research diagnostic, not an execution strategy.")
        with st.form("ai_factor_discovery_form"):
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                factor_train = float(st.slider("Training share", 0.50, 0.90, 0.70, 0.05, key="factor_train_share"))
            with f2:
                factor_refit = int(st.select_slider("Refit interval (sessions)", options=[1, 5, 10, 20, 30, 60], value=20, key="factor_refit"))
            with f3:
                factor_seed = int(st.number_input("Factor model seed", min_value=0, max_value=2_147_483_647, value=42, key="factor_seed"))
            with f4:
                factor_cost = float(st.number_input("One-way cost (bps)", min_value=0.0, max_value=500.0, value=10.0, step=1.0, key="factor_cost_bps"))
            factor_run = st.form_submit_button("RUN WALK-FORWARD FACTOR DISCOVERY", type="primary", use_container_width=True)
        if factor_run:
            if not symbol:
                st.error("Enter a ticker in the Native AI Quant Lab header.")
            else:
                try:
                    from ai_quant_factor_discovery import run_walk_forward_factor_discovery
                    with st.spinner("Building lagged factors and running expanding-window models..."):
                        factor_data = history_fn(symbol, period)
                        if factor_data is None or factor_data.empty:
                            raise ValueError("No historical data returned for the selected ticker.")
                        factor_result = run_walk_forward_factor_discovery(
                            factor_data, train_fraction=factor_train,
                            refit_every=factor_refit, random_seed=factor_seed,
                            transaction_cost_bps=factor_cost
                        )
                    st.success(f"Walk-forward evaluation complete · {symbol} · {factor_result['test_observations']} untouched OOS observations")
                    import pandas as pd
                    metrics_df = pd.DataFrame(factor_result["metrics"])
                    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                    st.subheader("Out-of-sample long/flat signal diagnostics")
                    signal_rows = [{"model": name, **metrics} for name, metrics in factor_result["signal_metrics"].items()]
                    st.dataframe(pd.DataFrame(signal_rows), use_container_width=True, hide_index=True)
                    st.subheader("Out-of-sample performance by volatility regime")
                    regime_df = factor_result["oos_volatility_regimes"]
                    if regime_df.empty:
                        st.info("No OOS observations had a complete prior volatility window for regime attribution.")
                    else:
                        st.dataframe(regime_df, use_container_width=True, hide_index=True)
                        st.download_button(
                            "EXPORT VOLATILITY REGIME ATTRIBUTION CSV",
                            regime_df.to_csv(index=False).encode(),
                            "ulil_ai_quant_oos_volatility_regimes.csv",
                            "text/csv",
                        )
                    st.caption("Regime thresholds are calibrated from training-period volatility only; each OOS classification uses strictly prior returns. Net returns include the configured one-way turnover cost.")
                    st.caption(f"Paper-signal assumptions: long when predicted next-session return is positive, otherwise cash; one-way turnover cost {factor_result['transaction_cost_bps']:.1f} bps. No leverage, shorting, borrow, taxes, market impact or capacity model.")
                    signal_tabs = st.tabs(list(factor_result["signal_curves"]))
                    for signal_tab, (model_name, curve) in zip(signal_tabs, factor_result["signal_curves"].items()):
                        with signal_tab:
                            st.line_chart(curve[["equity"]], use_container_width=True)
                            st.download_button(f"EXPORT {model_name.upper()} NET SIGNAL CURVE", curve.to_csv(index=False).encode(), f"ulil_{model_name.lower().replace(' ', '_')}_signal_curve.csv", "text/csv", key=f"factor_signal_export_{model_name.lower().replace(' ', '_')}")
                    st.subheader("Out-of-sample predicted vs realized next-session returns")
                    pred_df = factor_result["predictions"].copy()
                    pred_df.index = pd.to_datetime(pred_df.index)
                    st.line_chart(pred_df[["actual_next_return", "ridge_prediction", "random_forest_prediction"]], use_container_width=True)
                    st.subheader("Random Forest factor importance")
                    st.bar_chart(factor_result["feature_importance"].set_index("feature"), use_container_width=True)
                    st.download_button("EXPORT OOS PREDICTIONS CSV", pred_df.to_csv(index_label="date").encode(), "ulil_ai_quant_oos_predictions.csv", "text/csv")
                    st.download_button("EXPORT FACTOR IMPORTANCE CSV", factor_result["feature_importance"].to_csv(index=False).encode(), "ulil_ai_quant_factor_importance.csv", "text/csv")
                    st.caption(f"Training rows: {factor_result['train_observations']:,} · OOS rows: {factor_result['test_observations']:,} · {factor_result['methodology']} No random split, no in-sample score presented as OOS performance. Model metrics do not establish profitability or predictive edge.")
                except (ValueError, KeyError, TypeError) as exc:
                    st.error(f"Factor discovery could not run: {exc}")
                except Exception as exc:
                    st.error(f"Factor discovery error: {type(exc).__name__}: {exc}")
