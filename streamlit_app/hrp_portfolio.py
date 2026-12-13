from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def _clean_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 2:
        raise ValueError("Provide at least two asset return columns.")
    if returns.columns.has_duplicates or len(returns.columns) < 2:
        raise ValueError("Asset names must be unique and include at least two assets.")
    if any(not str(column).strip() for column in returns.columns):
        raise ValueError("Asset names must be non-empty.")
    if returns.index.has_duplicates:
        raise ValueError("Return observation index must be unique.")
    if returns.apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Asset returns cannot contain boolean values.")
    frame = returns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 60:
        raise ValueError("At least 60 complete daily observations are required.")
    if (frame <= -1).any().any():
        raise ValueError("Returns must be greater than -100%.")
    if (frame.std(ddof=1) <= 0).any():
        raise ValueError("Every asset must have non-zero return volatility.")
    return frame


def hierarchical_risk_parity(returns: pd.DataFrame, linkage_method: str = "single",
                             max_weight: float = 1.0, ridge: float = 1e-8) -> dict:
    """Correlation-distance HRP allocation with quasi-diagonalization and recursive bisection."""
    frame = _clean_returns(returns)
    n = frame.shape[1]
    if linkage_method not in {"single", "complete", "average", "ward"}:
        raise ValueError("Unsupported linkage method.")
    if isinstance(max_weight, (bool, np.bool_)):
        raise ValueError("Maximum weight must be numeric, not boolean.")
    if isinstance(ridge, (bool, np.bool_)):
        raise ValueError("Covariance regularization ridge must be numeric, not boolean.")
    try:
        max_weight, ridge = float(max_weight), float(ridge)
    except (TypeError, ValueError) as exc:
        raise ValueError("Maximum weight and covariance ridge must be numeric.") from exc
    if not np.isfinite(max_weight) or max_weight <= 0 or max_weight > 1:
        raise ValueError("Maximum weight must be in (0, 1].")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("Covariance regularization ridge must be finite and non-negative.")
    if n * max_weight < 1.0 - 1e-12:
        raise ValueError("Maximum weight is infeasible for this number of assets.")
    with np.errstate(over="ignore", invalid="ignore"):
        cov = frame.cov().to_numpy(dtype=float) + np.eye(n) * ridge
        corr = frame.corr().clip(-1, 1).fillna(0).to_numpy(dtype=float)
    if not np.isfinite(cov).all() or not np.isfinite(corr).all():
        raise ValueError("Return covariance or correlation contains non-finite values; rescale the input returns.")
    distance = np.sqrt(np.maximum((1.0 - corr) / 2.0, 0.0))
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=True)
    tree = linkage(condensed, method=linkage_method, optimal_ordering=True)
    order = leaves_list(tree).astype(int).tolist()

    weights = pd.Series(1.0, index=order, dtype=float)

    def cluster_variance(indices):
        sub = cov[np.ix_(indices, indices)]
        inverse_diag = 1.0 / np.maximum(np.diag(sub), 1e-16)
        ivp = inverse_diag / inverse_diag.sum()
        return float(ivp @ sub @ ivp)

    def bisect(items):
        if len(items) <= 1:
            return
        split = len(items) // 2
        left, right = items[:split], items[split:]
        var_left, var_right = cluster_variance(left), cluster_variance(right)
        alpha = 1.0 - var_left / max(var_left + var_right, 1e-16)
        weights.loc[left] *= alpha
        weights.loc[right] *= (1.0 - alpha)
        bisect(left)
        bisect(right)

    bisect(order)
    raw = weights.reindex(range(n)).to_numpy(dtype=float)
    raw = raw / raw.sum()
    capped = False
    if max_weight < 1.0:
        # Iterative water-filling cap; fail rather than silently violate the cap.
        if n * max_weight < 1.0 - 1e-12:
            raise ValueError("Maximum weight is infeasible for this number of assets.")
        w = raw.copy()
        for _ in range(n * 5):
            over = w > max_weight + 1e-12
            if not over.any():
                break
            excess = float((w[over] - max_weight).sum())
            w[over] = max_weight
            under = ~over
            if not under.any():
                break
            w[under] += excess * (w[under] / w[under].sum())
        if (w > max_weight + 1e-8).any():
            raise ValueError("Could not satisfy the maximum-weight constraint.")
        raw = w / w.sum()
        capped = True

    with np.errstate(over="ignore", invalid="ignore"):
        portfolio_var = float(raw @ cov @ raw)
    if not np.isfinite(portfolio_var) or portfolio_var < -1e-12:
        raise ValueError("Portfolio variance is non-finite or invalid.")
    sigma = float(np.sqrt(max(portfolio_var, 0.0)))
    component = raw * (cov @ raw) / max(sigma, 1e-16)
    table = pd.DataFrame({
        "Ticker": frame.columns,
        "HRP Weight %": raw * 100,
        "Standalone Volatility %": frame.std(ddof=1).to_numpy() * np.sqrt(252) * 100,
        "Component Risk Contribution %": component / max(sigma, 1e-16) * 100,
    }).sort_values("HRP Weight %", ascending=False).reset_index(drop=True)
    return {"weights": raw, "order": [str(frame.columns[i]) for i in order],
            "allocation": table, "annualized_volatility": sigma * np.sqrt(252),
            "observations": len(frame), "linkage_method": linkage_method,
            "max_weight_applied": capped, "covariance": cov}


def hrp_portfolio_page():
    st.title("HIERARCHICAL RISK PARITY")
    st.caption("Correlation-clustered allocation using hierarchical clustering, quasi-diagonalization and recursive bisection. Historical covariance estimates; not a forecast.")
    upload = st.file_uploader("Upload aligned daily asset returns CSV (Date + ticker columns)", type=["csv"], key="ulil_hrp_returns")
    if upload is None:
        st.info("Use decimal returns (0.01 = +1%), with at least 60 complete daily observations and two assets.")
        example = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=80, freq="B"),
                                "IDX_A": np.sin(np.arange(80)/5)*.012,
                                "IDX_B": np.sin(np.arange(80)/5+.4)*.010,
                                "US_A": np.cos(np.arange(80)/7)*.009,
                                "GOLD": np.sin(np.arange(80)/9)*.006})
        st.download_button("DOWNLOAD CSV TEMPLATE", example.to_csv(index=False).encode(), "ulil_hrp_template.csv", "text/csv")
        return
    try:
        raw = pd.read_csv(upload)
        if "Date" not in raw or raw["Date"].isna().any():
            raise ValueError("CSV must contain a Date column.")
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        if raw["Date"].isna().any() or raw["Date"].duplicated().any():
            raise ValueError("Dates must be valid and unique.")
        data = raw.set_index("Date").sort_index()
        data.columns = [str(c).strip().upper() for c in data.columns]
        if data.columns.has_duplicates:
            raise ValueError("Asset columns must be unique.")
        if st.checkbox("Input returns are percentages", key="ulil_hrp_pct"):
            data = data / 100
        method = st.selectbox("Hierarchical clustering method", ["single", "complete", "average", "ward"], index=2)
        cap = st.slider("Maximum asset weight (%)", 10, 100, 100, key="ulil_hrp_cap") / 100
        if st.button("RUN HIERARCHICAL RISK PARITY", type="primary", use_container_width=True):
            result = hierarchical_risk_parity(data, method, cap)
            st.session_state["ulil_hrp_result"] = result
            st.session_state["ulil_hrp_columns"] = list(data.columns)
        result = st.session_state.get("ulil_hrp_result")
        if result and st.session_state.get("ulil_hrp_columns") == list(data.columns):
            a, b, c = st.columns(3)
            a.metric("ANNUALIZED VOLATILITY", f'{result["annualized_volatility"]*100:.2f}%')
            b.metric("ASSETS", len(result["weights"]))
            c.metric("OBSERVATIONS", result["observations"])
            st.subheader("Hierarchical allocation")
            st.dataframe(result["allocation"], use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(result["allocation"], x="Ticker", y="HRP Weight %", title="HRP portfolio weights"), use_container_width=True)
            st.write("Cluster order: " + " → ".join(result["order"]))
            st.download_button("EXPORT HRP ALLOCATION CSV", result["allocation"].to_csv(index=False).encode(), "ulil_hrp_allocation.csv", "text/csv")
            st.caption("HRP avoids direct mean-return optimization and uses sample correlations/covariances. It remains sensitive to lookback period, outliers, clustering method and asset universe. No transaction costs, taxes, liquidity constraints, leverage, short positions or live rebalancing are modeled.")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
