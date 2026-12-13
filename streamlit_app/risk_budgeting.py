from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import minimize

from streamlit_app.portfolio_optimization_engine import project_bounded_simplex


def _validated_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] < 2:
        raise ValueError("At least two asset return columns are required.")
    if returns.columns.has_duplicates or any(not str(column).strip() for column in returns.columns):
        raise ValueError("Asset return columns must have unique, non-empty names.")
    if returns.index.has_duplicates:
        raise ValueError("Return observation dates must be unique.")
    if returns.apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Boolean values are not valid asset returns.")
    try:
        frame = returns.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Asset returns must contain numeric values only.") from exc
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Asset returns cannot contain infinite values.")
    frame = frame.dropna()
    if len(frame) < 30:
        raise ValueError("At least 30 complete observations are required.")
    if (frame <= -1).any().any():
        raise ValueError("Returns must be greater than -100%.")
    return frame


def _numeric_vector(values, label: str) -> np.ndarray:
    raw = np.asarray(values, dtype=object)
    if any(isinstance(value, (bool, np.bool_)) for value in raw.flat):
        raise ValueError(f"{label} cannot contain boolean values.")
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain numeric values.") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must contain finite values.")
    return result


def _estimate_covariance(returns: pd.DataFrame, method: str = "Sample", half_life: float = 20.0) -> np.ndarray:
    """Estimate daily covariance using sample or unbiased exponentially weighted returns."""
    if method not in {"Sample", "EWMA"}:
        raise ValueError("Covariance estimator must be Sample or EWMA.")
    if isinstance(half_life, (bool, np.bool_)) or not np.isfinite(float(half_life)) or float(half_life) <= 0:
        raise ValueError("EWMA half-life must be finite and positive.")
    values = returns.to_numpy(dtype=float)
    if method == "Sample":
        covariance = returns.cov().to_numpy(dtype=float)
    else:
        age = np.arange(len(values) - 1, -1, -1, dtype=float)
        weights = np.exp(-np.log(2.0) * age / float(half_life))
        weights /= weights.sum()
        mean = np.sum(values * weights[:, None], axis=0)
        centered = values - mean
        correction = 1.0 - float(np.square(weights).sum())
        if correction <= 0:
            raise ValueError("EWMA observations are insufficient for covariance estimation.")
        covariance = (centered * weights[:, None]).T @ centered / correction
    if covariance.shape != (values.shape[1], values.shape[1]) or not np.isfinite(covariance).all():
        raise ValueError("Estimated covariance matrix contains invalid values.")
    covariance = (covariance + covariance.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.isfinite(eigenvalues).all() or eigenvalues.min() < -1e-8:
        raise ValueError("Estimated covariance matrix is not positive semi-definite.")
    return covariance


def risk_contribution(returns: pd.DataFrame, weights, ridge: float = 1e-8,
                      covariance_method: str = "Sample", half_life: float = 20.0,
                      annualization_periods: int = 252) -> dict:
    """Covariance-based Euler volatility contributions for a long-only portfolio."""
    frame = _validated_returns(returns)
    ridge_value = _numeric_vector([ridge], "Covariance ridge")[0]
    if ridge_value < 0:
        raise ValueError("Covariance ridge must be non-negative.")
    w = _numeric_vector(weights, "Weights")
    if w.shape != (frame.shape[1],) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative, and match the asset columns.")
    w = w / w.sum()
    cov = _estimate_covariance(frame, covariance_method, half_life)
    cov = cov + np.eye(len(w)) * ridge_value
    if isinstance(annualization_periods, (bool, np.bool_)) or int(annualization_periods) != annualization_periods or annualization_periods <= 0:
        raise ValueError("Annualization periods must be a positive integer.")
    variance = float(w @ cov @ w)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Portfolio variance must be positive.")
    sigma = float(np.sqrt(variance))
    component = w * (cov @ w) / sigma
    marginal = (cov @ w) / sigma
    annual = np.sqrt(float(annualization_periods))
    table = pd.DataFrame({
        "Ticker": frame.columns,
        "Weight %": w * 100,
        "Standalone Volatility %": frame.std(ddof=1).to_numpy() * annual * 100,
        "Marginal Risk Contribution": marginal * annual,
        "Component Risk Contribution %": component / sigma * 100,
        "Component Volatility Contribution %": component * annual * 100,
    })
    return {"weights": w, "covariance": cov, "portfolio_volatility": sigma * annual,
            "contributions": table, "observations": len(frame), "returns": frame,
            "covariance_method": covariance_method, "half_life": float(half_life),
            "annualization_periods": int(annualization_periods)}


def optimize_risk_budget(returns: pd.DataFrame, target_budgets, ridge: float = 1e-8,
                         min_weight: float = 0.0, max_weight: float = 1.0,
                         covariance_method: str = "Sample", half_life: float = 20.0) -> dict:
    """Find long-only fully-invested weights matching target Euler risk budgets."""
    frame = _validated_returns(returns)
    budget = _numeric_vector(target_budgets, "Target risk budgets")
    n = frame.shape[1]
    if budget.shape != (n,) or not np.isfinite(budget).all() or (budget <= 0).any():
        raise ValueError("Each asset needs a finite, positive target risk budget.")
    controls = _numeric_vector([min_weight, max_weight, ridge], "Weight bounds and covariance ridge")
    min_weight, max_weight, ridge = map(float, controls)
    if ridge < 0:
        raise ValueError("Covariance ridge cannot be negative.")
    if not np.isfinite(budget.sum()) or budget.sum() <= 0:
        raise ValueError("Target risk budgets must have a finite positive total.")
    if min_weight < 0 or max_weight > 1 or min_weight > max_weight:
        raise ValueError("Weight bounds must satisfy 0 <= minimum <= maximum <= 1.")
    if n * min_weight > 1 + 1e-12 or n * max_weight < 1 - 1e-12:
        raise ValueError("Weight bounds are infeasible for a fully invested portfolio.")
    budget = budget / budget.sum()
    cov = _estimate_covariance(frame, covariance_method, half_life) + np.eye(n) * float(ridge)
    if not np.isfinite(cov).all() or np.any(np.diag(cov) <= 0):
        raise ValueError("Covariance matrix is invalid.")
    def objective(w):
        variance = max(float(w @ cov @ w), 1e-16)
        rc = w * (cov @ w) / variance
        return float(np.sum((rc - budget) ** 2))
    result = minimize(objective, np.full(n, 1/n), method="SLSQP",
                      bounds=[(min_weight, max_weight)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
                      options={"maxiter": 2000, "ftol": 1e-12})
    if not np.isfinite(result.x).all():
        raise ValueError(f"Risk-budget optimizer returned non-finite weights: {result.message}")
    w = project_bounded_simplex(result.x, min_weight, max_weight)
    achieved = w * (cov @ w) / float(w @ cov @ w)
    objective_value = objective(w)
    if not result.success and objective_value > 1e-6:
        raise ValueError(f"Risk-budget optimization did not converge: {result.message}")
    if (w < min_weight - 1e-8).any() or (w > max_weight + 1e-8).any() or abs(float(w.sum()) - 1.0) > 1e-8:
        raise RuntimeError("Risk-budget optimizer returned infeasible portfolio weights.")
    return {"weights": w, "target_budgets": budget, "achieved_budgets": achieved,
            "objective": objective_value, "success": bool(result.success), "message": str(result.message),
            "min_weight": float(min_weight), "max_weight": float(max_weight),
            "covariance_method": covariance_method, "half_life": float(half_life),
            "max_budget_deviation": float(np.max(np.abs(achieved - budget))),
            "budget_rmse": float(np.sqrt(np.mean(np.square(achieved - budget))))}



def cvar_risk_contribution(returns: pd.DataFrame, weights, confidence: float = 0.95) -> dict:
    """Historical expected-shortfall contribution by asset for a long-only portfolio."""
    frame = _validated_returns(returns)
    w = _numeric_vector(weights, "Weights")
    if w.shape != (frame.shape[1],) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, non-negative, and match the asset columns.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isfinite(float(confidence)) or not 0.50 < float(confidence) < 1.0:
        raise ValueError("CVaR confidence must be greater than 50% and less than 100%.")
    w = w / w.sum()
    matrix = frame.to_numpy(dtype=float)
    losses = -(matrix @ w)
    var = float(np.quantile(losses, float(confidence), method="linear"))
    tail_mask = losses >= var
    if not tail_mask.any():
        raise ValueError("CVaR tail sample is empty.")
    tail_asset_returns = matrix[tail_mask].mean(axis=0)
    cvar = float(losses[tail_mask].mean())
    component = -w * tail_asset_returns
    if not np.isfinite([var, cvar]).all() or not np.isfinite(component).all():
        raise ValueError("CVaR contribution results must be finite.")
    if abs(float(component.sum()) - cvar) > 1e-8 * max(1.0, abs(cvar)):
        raise RuntimeError("CVaR asset contributions do not reconcile to portfolio CVaR.")
    shares = component / cvar if abs(cvar) > 1e-12 else np.full(len(w), np.nan)
    table = pd.DataFrame({
        "Ticker": frame.columns,
        "Weight %": w * 100.0,
        "Component CVaR": component,
        "CVaR Risk Contribution %": shares * 100.0,
        "Tail Average Asset Return": tail_asset_returns,
    })
    return {
        "weights": w, "var": var, "cvar": cvar, "contributions": table,
        "component_cvar": component, "risk_shares": shares,
        "tail_observations": int(tail_mask.sum()), "confidence": float(confidence),
        "observations": len(frame), "returns": frame,
    }


def optimize_cvar_risk_budget(
    returns: pd.DataFrame, target_budgets, confidence: float = 0.95,
    min_weight: float = 0.0, max_weight: float = 1.0,
) -> dict:
    """Optimize long-only fully-invested weights to match historical CVaR risk shares."""
    frame = _validated_returns(returns)
    budget = _numeric_vector(target_budgets, "Target CVaR risk budgets")
    n = frame.shape[1]
    if budget.shape != (n,) or (budget <= 0).any() or not np.isfinite(budget.sum()):
        raise ValueError("Each asset needs a finite, positive target CVaR risk budget.")
    bounds = _numeric_vector([min_weight, max_weight], "Weight bounds")
    min_weight, max_weight = map(float, bounds)
    if min_weight < 0 or max_weight > 1 or min_weight > max_weight:
        raise ValueError("Weight bounds must satisfy 0 <= minimum <= maximum <= 1.")
    if n * min_weight > 1 + 1e-12 or n * max_weight < 1 - 1e-12:
        raise ValueError("Weight bounds are infeasible for a fully invested portfolio.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isfinite(float(confidence)) or not 0.50 < float(confidence) < 1.0:
        raise ValueError("CVaR confidence must be greater than 50% and less than 100%.")
    budget = budget / budget.sum()
    matrix = frame.to_numpy(dtype=float)

    def objective(weights):
        losses = -(matrix @ weights)
        threshold = float(np.quantile(losses, float(confidence), method="linear"))
        tail = losses >= threshold
        if not tail.any():
            return 1e6
        cvar = float(losses[tail].mean())
        component = -weights * matrix[tail].mean(axis=0)
        if not np.isfinite(component).all() or abs(cvar) <= 1e-12:
            return 1e6
        shares = component / cvar
        return float(np.sum(np.square(shares - budget)))

    starts = [np.full(n, 1.0 / n)]
    try:
        from streamlit_app.portfolio_optimization_engine import optimize_historical_cvar
        seed = optimize_historical_cvar(
            matrix, min_weight=min_weight, max_weight=max_weight,
            confidence=float(confidence),
        )["weights"]
        starts.append(np.asarray(seed, dtype=float))
    except (ValueError, RuntimeError):
        pass
    candidates = []
    for initial in starts:
        result = minimize(
            objective, initial, method="SLSQP",
            bounds=[(min_weight, max_weight)] * n,
            constraints=[{"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}],
            options={"maxiter": 1500, "ftol": 1e-10},
        )
        if np.isfinite(result.x).all():
            candidates.append(result)
    if not candidates:
        raise ValueError("CVaR risk-budget optimizer did not produce finite candidate weights.")
    best = min(candidates, key=lambda result: objective(result.x))
    weights = np.asarray(best.x, dtype=float)
    if (weights < min_weight - 1e-7).any() or (weights > max_weight + 1e-7).any() or abs(float(weights.sum()) - 1.0) > 1e-7:
        raise RuntimeError("CVaR risk-budget optimizer returned infeasible weights.")
    report = cvar_risk_contribution(frame, weights, confidence)
    achieved = report["risk_shares"]
    if not np.isfinite(achieved).all():
        raise ValueError("CVaR risk shares are undefined for this portfolio sample.")
    deviations = achieved - budget
    return {
        **report, "target_budgets": budget, "achieved_budgets": achieved,
        "objective": float(np.sum(np.square(deviations))),
        "success": bool(best.success), "message": str(best.message),
        "min_weight": min_weight, "max_weight": max_weight,
        "max_budget_deviation": float(np.max(np.abs(deviations))),
        "budget_rmse": float(np.sqrt(np.mean(np.square(deviations)))),
    }

def risk_budgeting_page():
    st.title("PORTFOLIO RISK BUDGETING")
    st.caption("Covariance-based Euler risk decomposition and long-only risk-budget optimization. Upload aligned daily asset returns; estimates are historical, not forecasts.")
    uploaded = st.file_uploader("Upload daily returns CSV (Date + ticker columns)", type=["csv"], key="ulil_risk_budget_file")
    if uploaded is None:
        st.info("Returns must be decimal values: 0.01 = +1%. Use at least 30 complete observations and two assets.")
        template = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=40, freq="B"),
                                 "ASSET_A": np.linspace(-0.01, 0.012, 40),
                                 "ASSET_B": np.sin(np.arange(40)/3)*0.008})
        st.download_button("DOWNLOAD CSV TEMPLATE", template.to_csv(index=False).encode(), "ulil_risk_budget_template.csv", "text/csv")
        return
    try:
        raw = pd.read_csv(uploaded)
        if "Date" not in raw or raw["Date"].isna().any():
            raise ValueError("CSV must include a valid Date column.")
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        if raw["Date"].isna().any() or raw["Date"].duplicated().any():
            raise ValueError("Dates must be valid and unique.")
        returns = raw.set_index("Date").sort_index()
        returns.columns = [str(c).strip().upper() for c in returns.columns]
        if len(set(returns.columns)) != len(returns.columns) or any(not c for c in returns.columns):
            raise ValueError("Ticker columns must be non-empty and unique.")
        pct = st.checkbox("Input returns are percentages", key="ulil_risk_budget_pct")
        if pct:
            returns = returns / 100
        budget_method = st.selectbox(
            "Risk-budgeting metric",
            ["Volatility (Euler)", "Historical CVaR"],
            help="Volatility allocates covariance risk; CVaR allocates historical expected-shortfall contributions.",
            key="ulil_risk_budget_metric",
        )
        cvar_confidence = 0.95
        if budget_method == "Historical CVaR":
            cvar_confidence = st.selectbox(
                "Historical CVaR confidence", [0.90, 0.95, 0.975, 0.99],
                index=1, format_func=lambda value: f"{value:.1%}",
                key="ulil_risk_budget_cvar_confidence",
            )
        st.subheader("Target risk budgets")
        default = pd.DataFrame({"Ticker": returns.columns, "Target Risk Budget %": [100/len(returns.columns)]*len(returns.columns)})
        targets = st.data_editor(default, use_container_width=True, hide_index=True, key="ulil_risk_budget_targets")
        bound_col1, bound_col2 = st.columns(2)
        with bound_col1:
            min_weight = st.number_input("Minimum position weight %", min_value=0.0, max_value=100.0,
                                          value=0.0, step=0.5, key="ulil_risk_budget_min_weight") / 100
        with bound_col2:
            max_weight = st.number_input("Maximum position weight %", min_value=0.0, max_value=100.0,
                                          value=100.0, step=0.5, key="ulil_risk_budget_max_weight") / 100
        st.caption("Position bounds constrain each asset while keeping the portfolio fully invested.")
        covariance_method = st.selectbox("Covariance estimator", ["Sample", "EWMA"], help="EWMA gives greater weight to recent observations.")
        half_life = st.number_input("EWMA half-life (trading observations)", min_value=2.0, max_value=252.0, value=20.0, step=1.0, disabled=covariance_method != "EWMA")
        annualization_periods = st.number_input("Trading observations per year", min_value=1, max_value=366, value=252, step=1)
        if st.button("OPTIMIZE RISK BUDGET", type="primary", use_container_width=True):
            if targets["Ticker"].astype(str).str.upper().tolist() != list(returns.columns):
                raise ValueError("Keep one target budget row per ticker, in the displayed order.")
            values = pd.to_numeric(targets["Target Risk Budget %"], errors="coerce")
            if values.isna().any() or (values <= 0).any():
                raise ValueError("Target budgets must be positive numbers.")
            if budget_method == "Historical CVaR":
                optimized = optimize_cvar_risk_budget(
                    returns, values.to_numpy(), confidence=cvar_confidence,
                    min_weight=min_weight, max_weight=max_weight,
                )
                optimized["budget_method"] = budget_method
            else:
                optimized = optimize_risk_budget(
                    returns, values.to_numpy(), min_weight=min_weight, max_weight=max_weight,
                    covariance_method=covariance_method, half_life=half_life,
                )
                optimized["budget_method"] = budget_method
            st.session_state["ulil_risk_budget_optimized"] = optimized
            st.session_state["ulil_risk_budget_returns"] = returns
        result = st.session_state.get("ulil_risk_budget_optimized")
        data = st.session_state.get("ulil_risk_budget_returns")
        if result and data is not None and data.equals(returns) and result.get("budget_method") == budget_method:
            if result.get("budget_method") == "Historical CVaR":
                report = cvar_risk_contribution(data, result["weights"], confidence=result["confidence"])
                st.metric("OPTIMIZED HISTORICAL CVaR", f'{report["cvar"]*100:.3f}% per observation')
                st.caption(f'{report["observations"]} aligned observations · {report["confidence"]:.1%} confidence · {report["tail_observations"]} tail observations · optimizer status: {result["message"]}')
            else:
                report = risk_contribution(data, result["weights"], covariance_method=result["covariance_method"],
                                           half_life=result["half_life"], annualization_periods=int(annualization_periods))
                st.metric("OPTIMIZED ANNUALIZED VOLATILITY", f'{report["portfolio_volatility"]*100:.2f}%')
                st.caption(f'{report["observations"]} aligned observations · {result["covariance_method"]} covariance · optimizer status: {result["message"]}')
            st.metric("MAXIMUM RISK-BUDGET DEVIATION", f'{result["max_budget_deviation"]*100:.2f} pp', f'RMSE {result["budget_rmse"]*100:.2f} pp')
            contribution_label = "Target CVaR Risk Budget %" if result.get("budget_method") == "Historical CVaR" else "Target Volatility Risk Budget %"
            achieved_label = "Achieved CVaR Risk Budget %" if result.get("budget_method") == "Historical CVaR" else "Achieved Volatility Risk Budget %"
            comparison = pd.DataFrame({"Ticker": data.columns,
                contribution_label: result["target_budgets"]*100,
                achieved_label: result["achieved_budgets"]*100,
                "Optimized Weight %": result["weights"]*100})
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(comparison, x="Ticker", y=[contribution_label, achieved_label],
                                   barmode="group", title="Target vs achieved " + result.get("budget_method", "risk") + " budget"), use_container_width=True)
            st.subheader("Historical CVaR risk contribution" if result.get("budget_method") == "Historical CVaR" else "Euler volatility risk contribution")
            st.dataframe(report["contributions"], use_container_width=True, hide_index=True)
            st.download_button("EXPORT OPTIMIZED WEIGHTS CSV", comparison.to_csv(index=False).encode(), "ulil_optimized_risk_budgets.csv", "text/csv")
            st.download_button("EXPORT RISK CONTRIBUTIONS CSV", report["contributions"].to_csv(index=False).encode(), "ulil_risk_budget_contributions.csv", "text/csv")
            st.caption("Long-only, fully invested SLSQP solution. Volatility budgeting uses sample or EWMA covariance. Historical CVaR budgeting uses empirical portfolio-tail observations and component expected-shortfall contributions; results can be sensitive to ties, regime shifts and sample length. No transaction costs, taxes, leverage, shorting, or liquidity constraints are modeled.")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
