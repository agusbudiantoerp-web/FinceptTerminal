from __future__ import annotations

from statistics import NormalDist
import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def _validated_return_frame(returns: pd.DataFrame, minimum: int = 30) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] < 1:
        raise ValueError("Provide a non-empty wide returns table with one column per asset.")
    if returns.columns.has_duplicates or any(not str(column).strip() for column in returns.columns):
        raise ValueError("Return columns must be unique and non-empty.")
    if returns.index.has_duplicates:
        raise ValueError("Return observation index must be unique.")
    if returns.apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Boolean values are not valid asset returns.")
    try:
        frame = returns.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Asset returns must contain numeric values only.") from exc
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Asset returns cannot contain infinite values.")
    frame = frame.dropna(how="any")
    if len(frame) < minimum:
        raise ValueError(f"At least {minimum} complete daily observations are required.")
    if (frame <= -1).any().any():
        raise ValueError("Daily asset returns must be greater than -100%.")
    return frame


def _normalized_weights(columns: list[str], weights: dict[str, float]) -> pd.Series:
    if not isinstance(weights, dict) or set(columns) != set(weights):
        raise ValueError("Weights must be supplied for exactly the return columns.")
    if any(isinstance(v, (bool, np.bool_)) for v in weights.values()):
        raise ValueError("Weights cannot contain boolean values.")
    try:
        values = pd.Series({str(k): float(v) for k, v in weights.items()}, dtype=float).reindex(columns)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Weights must be finite numeric values.") from exc
    if not np.isfinite(values.to_numpy()).all() or (values < 0).any():
        raise ValueError("Weights must be finite and non-negative.")
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Weights must have a finite positive sum.")
    normalized = values / total
    if not np.isfinite(normalized.to_numpy()).all():
        raise ValueError("Normalized weights must be finite.")
    return normalized


def calculate_portfolio_risk(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.95,
    annualization: int = 252,
) -> dict:
    """Historical and Gaussian VaR/CVaR plus Euler component parametric VaR."""
    if isinstance(confidence, (bool, np.bool_)) or not np.isscalar(confidence):
        raise ValueError("Confidence must be between 90% and 99%.")
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Confidence must be between 90% and 99%.") from exc
    if not np.isfinite(confidence_value) or not 0.90 <= confidence_value <= 0.99:
        raise ValueError("Confidence must be between 90% and 99%.")
    if isinstance(annualization, (bool, np.bool_)) or not isinstance(annualization, int) or annualization < 1:
        raise ValueError("Annualization must be a positive integer.")
    frame = _validated_return_frame(returns)
    cols = list(frame.columns)
    w = _normalized_weights(cols, weights)
    portfolio = frame.mul(w, axis=1).sum(axis=1)
    if not np.isfinite(portfolio.to_numpy()).all():
        raise ValueError("Portfolio returns overflowed; check the input scale.")
    if not np.isfinite(float(portfolio.std(ddof=1))) or portfolio.std(ddof=1) <= 0:
        raise ValueError("Portfolio return volatility must be positive.")
    alpha = 1.0 - confidence_value
    z = NormalDist().inv_cdf(confidence_value)
    q = float(portfolio.quantile(alpha, interpolation="linear"))
    hist_var = max(0.0, -q)
    tail = portfolio[portfolio <= q]
    hist_cvar = max(0.0, -float(tail.mean())) if not tail.empty else hist_var
    mean = float(portfolio.mean())
    vol = float(portfolio.std(ddof=1))
    param_var = max(0.0, z * vol - mean)
    cov = frame.cov().to_numpy(dtype=float)
    vector = w.to_numpy(dtype=float)
    if not np.isfinite(cov).all():
        raise ValueError("Return covariance contains non-finite values.")
    variance = float(vector @ cov @ vector)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Portfolio variance must be finite and positive.")
    port_vol = float(np.sqrt(variance))
    marginal = z * (cov @ vector) / port_vol - frame.mean().to_numpy(dtype=float)
    component = vector * marginal
    if not np.isfinite(marginal).all() or not np.isfinite(component).all():
        raise ValueError("Risk contribution calculation overflowed.")
    contribution = pd.DataFrame({
        "Ticker": cols,
        "Weight %": vector * 100,
        "Annualized Volatility %": frame.std(ddof=1).to_numpy() * np.sqrt(annualization) * 100,
        "Marginal Parametric VaR (daily %)": marginal * 100,
        "Component Parametric VaR (daily %)": component * 100,
    })
    tail_contrib = frame.loc[tail.index].mul(w, axis=1).mean(axis=0) * -100
    contribution["Average Tail Loss Contribution %"] = contribution["Ticker"].map(tail_contrib.to_dict())
    return {
        "observations": int(len(frame)),
        "confidence": float(confidence),
        "mean_daily_return": mean,
        "daily_volatility": vol,
        "annualized_volatility": vol * np.sqrt(annualization),
        "historical_var": hist_var,
        "historical_cvar": hist_cvar,
        "parametric_var": param_var,
        # Normal-loss expected shortfall: -mean + sigma * phi(z) / alpha.
        # Do not add VaR again; that would double-count z * sigma.
        "parametric_cvar": max(0.0, -mean + vol * NormalDist().pdf(z) / alpha),
        "annualization": annualization,
        "portfolio_returns": portfolio,
        "contributions": contribution,
        "tail_observations": int(len(tail)),
    }



def backtest_historical_var(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.95,
    window: int = 250,
) -> dict:
    """One-step-ahead rolling historical VaR backtest with Kupiec POF diagnostic."""
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, int) or window < 30:
        raise ValueError("Backtest window must be an integer of at least 30 observations.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isscalar(confidence):
        raise ValueError("Confidence must be between 90% and 99%.")
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Confidence must be between 90% and 99%.") from exc
    if not np.isfinite(confidence_value) or not 0.90 <= confidence_value <= 0.99:
        raise ValueError("Confidence must be between 90% and 99%.")
    frame = _validated_return_frame(returns, minimum=window + 1)
    w = _normalized_weights(list(frame.columns), weights)
    portfolio = frame.mul(w, axis=1).sum(axis=1).reset_index(drop=True)
    if not np.isfinite(portfolio.to_numpy()).all():
        raise ValueError("Portfolio returns overflowed; check the input scale.")
    alpha = 1.0 - confidence_value
    forecasts, realized, dates = [], [], []
    for i in range(window, len(portfolio)):
        history = portfolio.iloc[i-window:i]
        threshold = float(history.quantile(alpha, interpolation="linear"))
        forecasts.append(max(0.0, -threshold))
        realized.append(float(portfolio.iloc[i]))
        dates.append(frame.index[i])
    forecast = np.asarray(forecasts, dtype=float)
    actual = np.asarray(realized, dtype=float)
    exceptions = actual < -forecast
    n = int(len(actual))
    x = int(exceptions.sum())
    observed = x / n
    eps = 1e-12
    p = min(max(observed, eps), 1 - eps)
    likelihood_ratio = -2.0 * (
        (n-x) * np.log(max(1-alpha, eps)) + x * np.log(max(alpha, eps))
        - (n-x) * np.log(1-p) - x * np.log(p)
    )
    likelihood_ratio = max(0.0, float(likelihood_ratio))
    p_value = float(math.erfc(np.sqrt(likelihood_ratio / 2.0)))
    detail = pd.DataFrame({
        "Date": dates,
        "Forecast Historical VaR %": forecast * 100,
        "Realized Portfolio Return %": actual * 100,
        "Exception": exceptions,
    })
    return {
        "observations": n,
        "exceptions": x,
        "expected_exceptions": n * alpha,
        "exception_rate": observed,
        "confidence": float(confidence),
        "kupiec_lr": likelihood_ratio,
        "kupiec_p_value": p_value,
        "detail": detail,
    }



def calculate_stress_scenarios(
    weights: dict[str, float],
    shocks: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate transparent one-period linear portfolio shocks; not a repricing engine."""
    if not isinstance(shocks, pd.DataFrame) or shocks.empty:
        raise ValueError("Provide at least one named stress scenario.")
    if shocks.columns.has_duplicates or any(not str(column).strip() for column in shocks.columns):
        raise ValueError("Stress scenario columns must be unique and non-empty.")
    if any(isinstance(value, (bool, np.bool_)) for value in shocks.to_numpy(dtype=object).flat):
        raise ValueError("Boolean values are not valid stress shocks.")
    columns = list(shocks.columns)
    if set(columns) != set(weights):
        raise ValueError("Stress shock columns must match portfolio weight tickers exactly.")
    w = _normalized_weights(columns, weights)
    shock_frame = shocks.apply(pd.to_numeric, errors="coerce")
    if shock_frame.isna().any().any() or not np.isfinite(shock_frame.to_numpy()).all():
        raise ValueError("All stress shocks must be finite numeric returns.")
    if (shock_frame < -1).any().any():
        raise ValueError("A linear stress shock cannot be below -100%.")
    weighted = shock_frame.mul(w, axis=1)
    portfolio_shocks = weighted.sum(axis=1).to_numpy(dtype=float)
    if (not np.isfinite(portfolio_shocks).all()
            or not np.isfinite(weighted.to_numpy()).all()
            or (np.abs(portfolio_shocks) > np.finfo(float).max / 100).any()):
        raise ValueError("Stress aggregation overflowed; check shock magnitudes.")
    result = pd.DataFrame({
        "Scenario": shock_frame.index.astype(str),
        "Portfolio Shock %": portfolio_shocks * 100,
    })
    for ticker in columns:
        result[f"{ticker} Contribution %"] = weighted[ticker].to_numpy() * 100
    result["Loss Severity"] = np.select(
        [result["Portfolio Shock %"] <= -20, result["Portfolio Shock %"] <= -10,
         result["Portfolio Shock %"] < 0],
        ["SEVERE", "HIGH", "MODERATE"],
        default="GAIN / NO LOSS",
    )
    return result.sort_values("Portfolio Shock %").reset_index(drop=True)


def institutional_risk_page():
    st.title("INSTITUTIONAL RISK MANAGEMENT")
    st.caption("Historical and Gaussian Value-at-Risk, Expected Shortfall, and portfolio risk decomposition. Upload actual aligned daily returns; no returns are fabricated.")
    uploaded = st.file_uploader("Upload daily returns CSV (Date column + one column per ticker)", type=["csv"], key="institutional_risk_returns")
    if uploaded is None:
        st.info("CSV format: Date, BBCA.JK, BBRI.JK, SPY. Returns must be decimal values (e.g. 0.01 = +1%).")
        sample = pd.DataFrame({
            "Date": pd.date_range("2025-01-01", periods=40, freq="B"),
            "AAA": np.linspace(-0.012, 0.014, 40),
            "BBB": np.sin(np.arange(40) / 3) * 0.008,
        })
        st.download_button("DOWNLOAD FORMAT TEMPLATE", sample.to_csv(index=False).encode(), "ulil_daily_returns_template.csv", "text/csv")
        return
    try:
        raw = pd.read_csv(uploaded)
        if "Date" not in raw.columns:
            raise ValueError("CSV must contain a Date column.")
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        if raw["Date"].isna().any() or raw["Date"].duplicated().any():
            raise ValueError("Date values must be valid and unique.")
        returns = raw.set_index("Date").sort_index()
        if returns.empty or returns.shape[1] == 0:
            raise ValueError("CSV must contain at least one asset return column.")
        returns.columns = [str(c).strip().upper() for c in returns.columns]
        if any(not c for c in returns.columns) or len(set(returns.columns)) != len(returns.columns):
            raise ValueError("Asset columns must be non-empty and unique.")
        if st.checkbox("Input returns are percentages (e.g. 1.5 means +1.5%)", value=False):
            returns = returns / 100.0
        st.subheader("Portfolio weights")
        default = pd.DataFrame({"Ticker": list(returns.columns), "Weight %": [100.0 / len(returns.columns)] * len(returns.columns)})
        weights_frame = st.data_editor(default, use_container_width=True, hide_index=True, key="institutional_risk_weights")
        confidence = st.slider("Confidence level", min_value=90, max_value=99, value=95, step=1) / 100
        annualization = st.selectbox("Annualization convention", [252, 250, 365], index=0)
        if st.button("CALCULATE INSTITUTIONAL RISK", type="primary", use_container_width=True):
            if weights_frame["Ticker"].astype(str).str.upper().tolist() != list(returns.columns):
                raise ValueError("Keep one weight row per ticker, in the displayed order.")
            weight_values = pd.to_numeric(weights_frame["Weight %"], errors="coerce")
            if weight_values.isna().any():
                raise ValueError("Weights must be numeric.")
            result = calculate_portfolio_risk(returns, dict(zip(returns.columns, weight_values / 100)), confidence, annualization)
            st.session_state["ulil_institutional_risk_result"] = result
            st.session_state.pop("ulil_institutional_risk_error", None)
        result = st.session_state.get("ulil_institutional_risk_result")
        if result:
            st.caption(f'{result["observations"]} aligned observations · {result["tail_observations"]} observations in historical tail')
            a, b, c, d = st.columns(4)
            a.metric("HISTORICAL VaR", f'{result["historical_var"]*100:.3f}%', f'{result["confidence"]:.0%} daily')
            b.metric("HISTORICAL CVaR", f'{result["historical_cvar"]*100:.3f}%', "Expected tail loss")
            c.metric("PARAMETRIC VaR", f'{result["parametric_var"]*100:.3f}%', "Gaussian, daily")
            d.metric("ANNUALIZED VOL.", f'{result["annualized_volatility"]*100:.2f}%')
            st.subheader("Risk contribution decomposition")
            table = result["contributions"]
            st.dataframe(table, use_container_width=True, hide_index=True)
            fig = px.bar(table, x="Ticker", y="Component Parametric VaR (daily %)", title="Euler component parametric VaR")
            fig.update_layout(template="plotly_dark", paper_bgcolor="#080d13", plot_bgcolor="#080d13")
            st.plotly_chart(fig, use_container_width=True)
            chart = (result["portfolio_returns"] * 100).rename("Portfolio return %").to_frame()

            st.line_chart(chart)
            with st.expander("SCENARIO STRESS TESTING", expanded=True):
                st.caption("Enter hypothetical one-period asset returns as percentages. Linear shocks do not model options, nonlinear instruments, liquidity or market impact.")
                tickers = list(returns.columns)
                defaults = {
                    "Global risk-off": [-20.0] * len(tickers),
                    "Rates / valuation shock": [-12.0] * len(tickers),
                    "Commodity / cyclical drawdown": [-25.0] * len(tickers),
                    "Bull recovery": [15.0] * len(tickers),
                }
                stress_input = pd.DataFrame(defaults, index=tickers).T
                stress_input.index.name = "Scenario"
                stress_input = st.data_editor(stress_input, use_container_width=True, key="ulil_stress_scenarios")
                if st.button("RUN PORTFOLIO STRESS TEST", key="run_portfolio_stress"):
                    try:
                        shocks = stress_input.apply(pd.to_numeric, errors="coerce") / 100.0
                        stress_result = calculate_stress_scenarios(
                            dict(zip(returns.columns, weight_values / 100)), shocks
                        )
                        st.session_state["ulil_stress_result"] = stress_result
                    except ValueError as exc:
                        st.error(str(exc))
                stress_result = st.session_state.get("ulil_stress_result")
                if stress_result is not None:
                    st.dataframe(stress_result, use_container_width=True, hide_index=True)
                    st.download_button(
                        "EXPORT STRESS TEST CSV",
                        stress_result.to_csv(index=False).encode("utf-8"),
                        "ulil_portfolio_stress_test.csv", "text/csv",
                    )
            st.download_button("EXPORT RISK CONTRIBUTIONS CSV", table.to_csv(index=False).encode(), "ulil_risk_contributions.csv", "text/csv")
            st.download_button("EXPORT PORTFOLIO RETURNS CSV", chart.to_csv(index=True).encode(), "ulil_portfolio_returns.csv", "text/csv")
            with st.expander("ROLLING HISTORICAL VaR BACKTEST", expanded=False):
                st.caption("One-step-ahead rolling historical VaR; each forecast uses only the preceding window.")
                backtest_window = st.number_input("Rolling estimation window (observations)", min_value=30, max_value=1000, value=min(250, max(30, result["observations"] - 1)), step=10)
                if st.button("RUN VaR BACKTEST", key="run_historical_var_backtest"):
                    try:
                        backtest = backtest_historical_var(returns, dict(zip(returns.columns, weight_values / 100)), confidence, int(backtest_window))
                        st.session_state["ulil_var_backtest_result"] = backtest
                    except ValueError as exc:
                        st.error(str(exc))
                backtest = st.session_state.get("ulil_var_backtest_result")
                if backtest:
                    x1, x2, x3 = st.columns(3)
                    x1.metric("EXCEPTIONS", f'{backtest["exceptions"]} / {backtest["observations"]}')
                    x2.metric("OBSERVED EXCEPTION RATE", f'{backtest["exception_rate"]*100:.2f}%', f'Expected {(1-backtest["confidence"])*100:.2f}%')
                    x3.metric("KUPIEC POF P-VALUE", f'{backtest["kupiec_p_value"]:.4f}', "Low p-value flags exception-rate mismatch")
                    st.dataframe(backtest["detail"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT VaR BACKTEST CSV", backtest["detail"].to_csv(index=False).encode(), "ulil_var_backtest.csv", "text/csv")
            st.warning("VaR/CVaR are model estimates, not maximum-loss guarantees. Historical estimates depend on the sample; Gaussian VaR assumes normality. Component VaR is Euler allocation of Gaussian volatility-based VaR. Rolling VaR backtest uses a Kupiec proportion-of-failures diagnostic only; it does not test exception independence or constitute full Basel traffic-light validation. No options convexity, liquidity, intraday gaps, or regime shifts are included.")
            with st.expander("ADVANCED MARKET RISK — EWMA / STRESSED VaR & ES", expanded=True):
                st.caption("EWMA covariance-based parametric VaR/ES plus worst rolling-window stressed VaR/ES. Uses the same uploaded aligned daily return series and current portfolio weights.")
                risk_cols = st.columns(3)
                with risk_cols[0]:
                    advanced_confidence = st.select_slider("Advanced risk confidence", options=[0.90,0.95,0.975,0.99,0.995,0.999], value=0.99, key="ulil_advanced_risk_confidence")
                with risk_cols[1]:
                    ewma_decay = st.slider("EWMA decay lambda", min_value=0.80, max_value=0.99, value=0.94, step=0.01, key="ulil_ewma_decay")
                with risk_cols[2]:
                    stress_lookback = st.number_input("Stress window (days)", min_value=20, max_value=min(500, len(returns)), value=min(60, len(returns)), step=5, key="ulil_stress_lookback")
                if st.button("CALCULATE ADVANCED MARKET RISK", type="primary", key="ulil_run_advanced_market_risk"):
                    try:
                        advanced_result = calculate_advanced_market_risk(
                            returns, dict(zip(returns.columns, weight_values / 100)),
                            float(advanced_confidence), float(ewma_decay), int(stress_lookback)
                        )
                        st.session_state["ulil_advanced_market_risk"] = advanced_result
                    except (ValueError, TypeError, KeyError) as exc:
                        st.error(f"Advanced market risk: {exc}")
                advanced_result = st.session_state.get("ulil_advanced_market_risk")
                if advanced_result:
                    a1,a2,a3 = st.columns(3)
                    a1.metric("EWMA VaR", f'{advanced_result["ewma_var"]*100:.3f}%', f'{advanced_result["confidence"]:.1%} daily')
                    a2.metric("EWMA Expected Shortfall", f'{advanced_result["ewma_es"]*100:.3f}%')
                    a3.metric("Stressed VaR", f'{advanced_result["stressed_var"]*100:.3f}%', f'{advanced_result["stress_window"]}-day window')
                    b1,b2,b3 = st.columns(3)
                    b1.metric("Historical VaR", f'{advanced_result["historical_var"]*100:.3f}%')
                    b2.metric("Historical Expected Shortfall", f'{advanced_result["historical_es"]*100:.3f}%')
                    b3.metric("Stressed Expected Shortfall", f'{advanced_result["stressed_es"]*100:.3f}%')
                    st.caption(f'Worst rolling stress window: {advanced_result["stress_start"]} to {advanced_result["stress_end"]} · EWMA annualized volatility: {advanced_result["ewma_annualized_volatility"]*100:.2f}%')
                    st.subheader("EWMA component VaR and historical tail attribution")
                    st.dataframe(advanced_result["component_attribution"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT ADVANCED MARKET RISK ATTRIBUTION", advanced_result["component_attribution"].to_csv(index=False).encode(), "ulil_advanced_market_risk_attribution.csv", "text/csv")
                    st.download_button("EXPORT STRESSED RETURN WINDOW", advanced_result["stress_window_returns"].to_csv(index=True).encode(), "ulil_stressed_market_return_window.csv", "text/csv")

    except (ValueError, TypeError, KeyError) as exc:
        st.error(str(exc))


def calculate_advanced_market_risk(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.99,
    ewma_lambda: float = 0.94,
    stress_window: int = 60,
) -> dict:
    """Historical, EWMA parametric and stressed VaR/ES with transparent component attribution."""
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] < 1:
        raise ValueError("Provide a non-empty wide asset-return table.")
    if not np.isfinite([confidence, ewma_lambda]).all() or not 0.90 <= confidence <= 0.999:
        raise ValueError("Confidence must be between 90% and 99.9%.")
    if not 0.80 <= ewma_lambda < 1.0:
        raise ValueError("EWMA lambda must be in [0.80, 1.0).")
    if not isinstance(stress_window, int) or stress_window < 20:
        raise ValueError("Stress window must be an integer of at least 20 observations.")
    cols = list(returns.columns)
    if set(cols) != set(weights):
        raise ValueError("Weights must match return columns exactly.")
    w = pd.Series({str(k): float(v) for k, v in weights.items()}).reindex(cols)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative and have a positive sum.")
    w = w / w.sum()
    frame = returns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(frame) < max(30, stress_window):
        raise ValueError(f"At least {max(30, stress_window)} complete observations are required.")
    if (frame <= -1).any().any():
        raise ValueError("Daily returns must be greater than -100%.")
    matrix = frame.to_numpy(dtype=float)
    vector = w.to_numpy(dtype=float)
    portfolio = matrix @ vector
    alpha = 1.0 - float(confidence)
    hist_cut = float(np.quantile(portfolio, alpha, method="linear"))
    hist_tail = portfolio[portfolio <= hist_cut]
    hist_var = max(0.0, -hist_cut)
    hist_es = max(0.0, -float(hist_tail.mean()))
    centered = matrix - matrix.mean(axis=0)
    cov = np.cov(centered, rowvar=False, ddof=1)
    if np.ndim(cov) == 0:
        cov = np.asarray([[float(cov)]])
    ewma_cov = np.zeros_like(cov, dtype=float)
    for row in centered:
        ewma_cov = ewma_lambda * ewma_cov + (1.0 - ewma_lambda) * np.outer(row, row)
    ewma_cov = (ewma_cov + ewma_cov.T) / 2.0
    eig_min = float(np.linalg.eigvalsh(ewma_cov).min())
    if eig_min < -1e-10:
        raise ValueError("EWMA covariance is not positive semidefinite.")
    sigma = float(np.sqrt(max(0.0, vector @ ewma_cov @ vector)))
    if sigma <= 0:
        raise ValueError("EWMA portfolio volatility must be positive.")
    z = NormalDist().inv_cdf(float(confidence))
    mean = float(np.mean(portfolio))
    ewma_var = max(0.0, z * sigma - mean)
    ewma_es = max(0.0, -mean + sigma * NormalDist().pdf(z) / alpha)
    marginal_var = z * (ewma_cov @ vector) / sigma - frame.mean().to_numpy(dtype=float)
    component_var = vector * marginal_var
    contributions = pd.DataFrame({
        "Ticker": cols, "Weight %": vector * 100,
        "EWMA Volatility %": np.sqrt(np.maximum(np.diag(ewma_cov), 0.0)) * np.sqrt(252) * 100,
        "Component EWMA VaR %": component_var * 100,
        "Average Historical Tail Loss Contribution %":
            -frame.loc[frame.index[np.flatnonzero(portfolio <= hist_cut)]].mul(w, axis=1).mean().to_numpy() * 100,
    })
    window_returns = pd.Series(portfolio, index=frame.index)
    rolling = window_returns.rolling(stress_window).sum().dropna()
    worst_end = rolling.idxmin()
    worst_start_pos = max(0, frame.index.get_loc(worst_end) - stress_window + 1)
    stressed = portfolio[worst_start_pos:worst_start_pos + stress_window]
    stressed_cut = float(np.quantile(stressed, alpha, method="linear"))
    stressed_tail = stressed[stressed <= stressed_cut]
    stress_var = max(0.0, -stressed_cut)
    stress_es = max(0.0, -float(stressed_tail.mean()))
    stress_detail = frame.iloc[worst_start_pos:worst_start_pos + stress_window].copy()
    stress_detail.insert(0, "Portfolio Return", stressed)
    return {
        "observations": int(len(frame)), "confidence": float(confidence),
        "ewma_lambda": float(ewma_lambda), "stress_window": int(stress_window),
        "historical_var": hist_var, "historical_es": hist_es,
        "ewma_var": ewma_var, "ewma_es": ewma_es,
        "stressed_var": stress_var, "stressed_es": stress_es,
        "ewma_daily_volatility": sigma, "ewma_annualized_volatility": sigma * np.sqrt(252),
        "stress_start": str(stress_detail.index[0]), "stress_end": str(stress_detail.index[-1]),
        "component_attribution": contributions,
        "stress_window_returns": stress_detail,
        "portfolio_returns": pd.Series(portfolio, index=frame.index, name="Portfolio Return"),
    }
