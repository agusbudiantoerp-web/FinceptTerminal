from __future__ import annotations

from statistics import NormalDist
import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def calculate_portfolio_risk(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.95,
    annualization: int = 252,
) -> dict:
    """Historical and Gaussian VaR/CVaR plus Euler component parametric VaR."""
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] < 1:
        raise ValueError("Provide a non-empty wide returns table with one column per asset.")
    if not 0.90 <= float(confidence) <= 0.99:
        raise ValueError("Confidence must be between 90% and 99%.")
    if not isinstance(annualization, int) or annualization < 1:
        raise ValueError("Annualization must be a positive integer.")
    cols = list(returns.columns)
    if set(cols) != set(weights):
        raise ValueError("Weights must be supplied for exactly the return columns.")
    w = pd.Series({str(k): float(v) for k, v in weights.items()}, dtype=float).reindex(cols)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative, and have a positive sum.")
    w = w / w.sum()
    frame = returns.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(frame) < 30:
        raise ValueError("At least 30 complete daily observations are required.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Returns contain non-finite values.")
    if (frame <= -1).any().any():
        raise ValueError("Daily asset returns must be greater than -100%.")
    portfolio = frame.mul(w, axis=1).sum(axis=1)
    if portfolio.std(ddof=1) <= 0:
        raise ValueError("Portfolio return volatility must be positive.")
    alpha = 1.0 - float(confidence)
    z = NormalDist().inv_cdf(float(confidence))
    q = float(portfolio.quantile(alpha, interpolation="linear"))
    hist_var = max(0.0, -q)
    tail = portfolio[portfolio <= q]
    hist_cvar = max(0.0, -float(tail.mean())) if not tail.empty else hist_var
    mean = float(portfolio.mean())
    vol = float(portfolio.std(ddof=1))
    param_var = max(0.0, z * vol - mean)
    cov = frame.cov().to_numpy(dtype=float)
    vector = w.to_numpy(dtype=float)
    port_vol = float(np.sqrt(max(0.0, vector @ cov @ vector)))
    marginal = z * (cov @ vector) / port_vol - frame.mean().to_numpy(dtype=float)
    component = vector * marginal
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
        "parametric_cvar": param_var + vol * NormalDist().pdf(z) / alpha,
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
    if not isinstance(window, int) or window < 30:
        raise ValueError("Backtest window must be an integer of at least 30 observations.")
    if not 0.90 <= float(confidence) <= 0.99:
        raise ValueError("Confidence must be between 90% and 99%.")
    if set(returns.columns) != set(weights):
        raise ValueError("Weights must match return columns exactly.")
    w = pd.Series({str(k): float(v) for k, v in weights.items()}).reindex(returns.columns)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative, and have a positive sum.")
    w = w / w.sum()
    frame = returns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(frame) <= window:
        raise ValueError(f"At least {window + 1} complete observations are required for this backtest.")
    portfolio = frame.mul(w, axis=1).sum(axis=1).reset_index(drop=True)
    alpha = 1.0 - float(confidence)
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
    except (ValueError, TypeError, KeyError) as exc:
        st.error(str(exc))
