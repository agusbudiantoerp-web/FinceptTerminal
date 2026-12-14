from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import minimize

try:
    from .portfolio_optimization_engine import project_bounded_simplex
except ImportError:
    # Streamlit Cloud launches app.py from inside streamlit_app, where modules
    # are imported as top-level files rather than through the package namespace.
    from portfolio_optimization_engine import project_bounded_simplex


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
    standalone_volatility = np.sqrt(np.maximum(np.diag(cov), 0.0)) * annual
    weighted_standalone_volatility = float(w @ standalone_volatility)
    diversification_ratio = weighted_standalone_volatility / (sigma * annual)
    diversification_benefit = weighted_standalone_volatility - sigma * annual
    table = pd.DataFrame({
        "Ticker": frame.columns,
        "Weight %": w * 100,
        "Standalone Volatility %": standalone_volatility * 100,
        "Marginal Risk Contribution": marginal * annual,
        "Component Risk Contribution %": component / sigma * 100,
        "Component Volatility Contribution %": component * annual * 100,
    })
    return {"weights": w, "covariance": cov, "portfolio_volatility": sigma * annual,
            "weighted_standalone_volatility": weighted_standalone_volatility,
            "diversification_ratio": diversification_ratio,
            "diversification_benefit": diversification_benefit,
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


def build_optimizer_risk_attribution(optimizer_returns: pd.DataFrame, target_weights: dict,
                                    confidence: float = 0.95, covariance_method: str = "Sample",
                                    half_life: float = 20.0, annualization_periods: int = 252) -> dict:
    """Attribute historical volatility and CVaR for the optimizer's selected allocation."""
    if not isinstance(optimizer_returns, pd.DataFrame) or "Date" not in optimizer_returns.columns:
        raise ValueError("Optimizer returns must include a Date column.")
    if not isinstance(target_weights, dict) or not target_weights:
        raise ValueError("A non-empty optimizer allocation is required.")
    frame = optimizer_returns.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if frame["Date"].isna().any() or frame["Date"].duplicated().any():
        raise ValueError("Optimizer return dates must be valid and unique.")
    frame = frame.set_index("Date").sort_index()
    frame.columns = [str(column).strip().upper() for column in frame.columns]
    weights = {str(symbol).strip().upper(): value for symbol, value in target_weights.items()}
    if any(not symbol for symbol in weights) or len(weights) != len(target_weights):
        raise ValueError("Optimizer allocation symbols must be non-empty and unique.")
    if set(weights) != set(frame.columns):
        raise ValueError("Optimizer allocation symbols must match the historical return columns exactly.")
    ordered_weights = _numeric_vector([weights[symbol] for symbol in frame.columns], "Optimizer weights")
    if (ordered_weights < 0).any() or not np.isclose(ordered_weights.sum(), 1.0, atol=1e-5):
        raise ValueError("Optimizer weights must be long-only and sum to 100%.")
    volatility = risk_contribution(
        frame, ordered_weights, covariance_method=covariance_method,
        half_life=half_life, annualization_periods=annualization_periods,
    )
    tail = cvar_risk_contribution(frame, ordered_weights, confidence=confidence)
    return {"returns": frame, "weights": ordered_weights, "volatility": volatility,
            "cvar": tail, "strategy": "Optimizer selected allocation"}


def backtest_risk_budget_strategy(
    returns: pd.DataFrame,
    target_budgets,
    lookback: int = 60,
    rebalance_every: int = 21,
    transaction_cost_bps: float = 10.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    covariance_method: str = "Sample",
    half_life: float = 20.0,
    risk_measure: str = "Volatility (Euler)",
    confidence: float = 0.95,
) -> dict:
    """Walk-forward volatility or historical-CVaR risk-budget backtest with turnover costs.

    At each rebalance date, estimates weights using only the preceding lookback
    observations. New weights are applied to that date's return; one-way
    turnover is charged as a fraction of beginning portfolio value.
    """
    frame = _validated_returns(returns)
    if isinstance(lookback, (bool, np.bool_)) or int(lookback) != lookback or lookback < 30:
        raise ValueError("Backtest lookback must be an integer of at least 30 observations.")
    if isinstance(rebalance_every, (bool, np.bool_)) or int(rebalance_every) != rebalance_every or rebalance_every < 1:
        raise ValueError("Rebalance frequency must be a positive integer.")
    costs = _numeric_vector([transaction_cost_bps], "Transaction costs")[0]
    if costs < 0 or costs > 10000:
        raise ValueError("Transaction costs must be between 0 and 10,000 bps.")
    budget = _numeric_vector(target_budgets, "Target risk budgets")
    if budget.shape != (frame.shape[1],) or (budget <= 0).any():
        raise ValueError("Each asset needs a finite, positive target risk budget.")
    if risk_measure not in {"Volatility (Euler)", "Historical CVaR"}:
        raise ValueError("Risk measure must be Volatility (Euler) or Historical CVaR.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isfinite(float(confidence)) or not 0.50 < float(confidence) < 1.0:
        raise ValueError("Backtest confidence must be greater than 50% and less than 100%.")
    if len(frame) <= int(lookback):
        raise ValueError("Backtest requires more observations than the lookback window.")
    previous = np.zeros(frame.shape[1], dtype=float)
    records = []
    weight_records = []
    for i in range(int(lookback), len(frame)):
        rebalanced = (i - int(lookback)) % int(rebalance_every) == 0
        if rebalanced:
            estimation_window = frame.iloc[i-int(lookback):i]
            if risk_measure == "Volatility (Euler)":
                fit = optimize_risk_budget(
                    estimation_window, budget,
                    min_weight=min_weight, max_weight=max_weight,
                    covariance_method=covariance_method, half_life=half_life,
                )
            elif risk_measure == "Historical CVaR":
                fit = optimize_cvar_risk_budget(
                    estimation_window, budget, confidence=confidence,
                    min_weight=min_weight, max_weight=max_weight,
                )
            else:
                raise ValueError("Risk measure must be Volatility (Euler) or Historical CVaR.")
            current = np.asarray(fit["weights"], dtype=float)
            turnover = float(current.sum()) if previous.sum() == 0 else float(0.5 * np.abs(current - previous).sum())
            previous = current
        else:
            current = previous
            turnover = 0.0
        gross_return = float(frame.iloc[i].to_numpy(dtype=float) @ current)
        cost_fraction = turnover * costs / 10000.0
        net_return = (1.0 + gross_return) * (1.0 - cost_fraction) - 1.0
        if not np.isfinite([gross_return, turnover, cost_fraction, net_return]).all():
            raise ValueError("Backtest generated non-finite portfolio results.")
        records.append({
            "Date": frame.index[i], "Gross Return": gross_return,
            "Turnover": turnover, "Transaction Cost": cost_fraction,
            "Net Return": net_return, "Rebalanced": bool(rebalanced),
        })
        weight_records.append({"Date": frame.index[i], **{
            str(symbol): float(weight) for symbol, weight in zip(frame.columns, current)
        }})
    path = pd.DataFrame(records)
    path["Gross Growth"] = (1.0 + path["Gross Return"]).cumprod()
    path["Net Growth"] = (1.0 + path["Net Return"]).cumprod()
    path["Net Drawdown"] = path["Net Growth"] / path["Net Growth"].cummax() - 1.0
    net = path["Net Return"].to_numpy(dtype=float)
    gross = path["Gross Return"].to_numpy(dtype=float)
    periods = 252.0
    net_vol = float(np.std(net, ddof=1) * np.sqrt(periods)) if len(net) > 1 else 0.0
    losses = -net
    oos_var = float(np.quantile(losses, float(confidence), method="linear"))
    oos_tail = losses[losses >= oos_var]
    oos_cvar = float(oos_tail.mean()) if len(oos_tail) else oos_var
    summary = {
        "risk_measure": risk_measure,
        "confidence": float(confidence),
        "out_of_sample_var": oos_var,
        "out_of_sample_cvar": oos_cvar,
        "out_of_sample_tail_observations": int(len(oos_tail)),
        "observations": int(len(path)),
        "rebalances": int(path["Rebalanced"].sum()),
        "cumulative_net_return": float(path["Net Growth"].iloc[-1] - 1.0),
        "cumulative_gross_return": float(path["Gross Growth"].iloc[-1] - 1.0),
        "annualized_net_return": float(path["Net Growth"].iloc[-1] ** (periods / len(path)) - 1.0),
        "annualized_net_volatility": net_vol,
        "net_sharpe_zero_rf": float(np.mean(net) / np.std(net, ddof=1) * np.sqrt(periods)) if len(net) > 1 and np.std(net, ddof=1) > 0 else np.nan,
        "maximum_net_drawdown": float(path["Net Drawdown"].min()),
        "total_one_way_turnover": float(path["Turnover"].sum()),
        "total_transaction_cost": float(path["Transaction Cost"].sum()),
        "average_gross_return": float(np.mean(gross)),
    }
    return {"path": path, "weights": pd.DataFrame(weight_records), "summary": summary,
            "assumptions": {"lookback": int(lookback), "rebalance_every": int(rebalance_every),
                            "transaction_cost_bps": float(costs), "covariance_method": covariance_method,
                            "half_life": float(half_life), "annualization_periods": 252,
                            "risk_measure": risk_measure, "confidence": float(confidence)}}


def risk_budgeting_page():
    st.title("PORTFOLIO RISK BUDGETING")
    st.caption("Covariance-based Euler risk decomposition and long-only risk-budget optimization. Upload aligned daily asset returns; estimates are historical, not forecasts.")
    uploaded = st.file_uploader("Upload daily returns CSV (Date + ticker columns)", type=["csv"], key="ulil_risk_budget_file")
    if uploaded is None:
        optimizer_returns = st.session_state.get("ulil_optimizer_source_returns")
        optimizer_weights = st.session_state.get("ulil_optimizer_handoff_weights")
        optimizer_strategy = st.session_state.get("ulil_optimizer_handoff_strategy", "Selected optimizer strategy")
        if isinstance(optimizer_returns, pd.DataFrame) and isinstance(optimizer_weights, dict) and optimizer_weights:
            with st.expander("DIRECT RISK ATTRIBUTION FROM PORTFOLIO OPTIMIZER", expanded=True):
                st.caption(f"Selected allocation: {optimizer_strategy}. Historical risk is calculated from the same aligned return sample; no CSV re-upload is required.")
                confidence = st.selectbox("Historical CVaR confidence", [0.90, 0.95, 0.975, 0.99], index=1, key="ulil_optimizer_risk_cvar_confidence")
                covariance_method = st.selectbox("Covariance estimator", ["Sample", "EWMA"], key="ulil_optimizer_risk_covariance")
                half_life = st.number_input("EWMA half-life", min_value=2.0, max_value=252.0, value=20.0, step=1.0, disabled=covariance_method != "EWMA", key="ulil_optimizer_risk_half_life")
                periods = st.selectbox("Annualization periods", [12, 52, 252, 365], index=2, key="ulil_optimizer_risk_periods")
                if st.button("ANALYZE OPTIMIZER ALLOCATION RISK", type="primary", use_container_width=True):
                    try:
                        st.session_state["ulil_optimizer_risk_attribution"] = build_optimizer_risk_attribution(
                            optimizer_returns, optimizer_weights, confidence, covariance_method, half_life, periods
                        )
                        st.session_state["ulil_optimizer_risk_fingerprint"] = (
                            optimizer_strategy, tuple(sorted((str(k), float(v)) for k, v in optimizer_weights.items())),
                            confidence, covariance_method, float(half_life), int(periods)
                        )
                    except (ValueError, TypeError, RuntimeError) as exc:
                        st.error(str(exc))
                risk_result = st.session_state.get("ulil_optimizer_risk_attribution")
                risk_fingerprint = (optimizer_strategy, tuple(sorted((str(k), float(v)) for k, v in optimizer_weights.items())),
                                    confidence, covariance_method, float(half_life), int(periods))
                if isinstance(risk_result, dict) and st.session_state.get("ulil_optimizer_risk_fingerprint") == risk_fingerprint:
                    vol = risk_result["volatility"]
                    tail = risk_result["cvar"]
                    a, b, c = st.columns(3)
                    a.metric("ANNUALIZED VOLATILITY", f'{vol["portfolio_volatility"]*100:.2f}%')
                    b.metric(f"HISTORICAL VaR {confidence:.1%}", f'{tail["var"]*100:.3f}% per observation')
                    c.metric(f"HISTORICAL CVaR {confidence:.1%}", f'{tail["cvar"]*100:.3f}% per observation')
                    st.subheader("Euler volatility attribution")
                    st.dataframe(vol["contributions"], use_container_width=True, hide_index=True)
                    st.subheader("Historical CVaR tail attribution")
                    st.dataframe(tail["contributions"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT OPTIMIZER RISK ATTRIBUTION", vol["contributions"].merge(
                        tail["contributions"], on=["Ticker", "Weight %"], how="inner"
                    ).to_csv(index=False).encode(), "ulil_optimizer_risk_attribution.csv", "text/csv")
                    st.caption("Historical, long-only, no forecasting. VaR/CVaR are per-observation loss measures; volatility is annualized using the selected period convention.")
            st.divider()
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
                d1, d2, d3 = st.columns(3)
                d1.metric("DIVERSIFICATION RATIO", f'{report["diversification_ratio"]:.3f}x')
                d2.metric("WEIGHTED STANDALONE VOL.", f'{report["weighted_standalone_volatility"]*100:.2f}%')
                d3.metric("DIVERSIFICATION BENEFIT", f'{report["diversification_benefit"]*100:.2f} pp')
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

            with st.expander("WALK-FORWARD OUT-OF-SAMPLE BACKTEST", expanded=False):
                st.caption("Trailing-only estimation window; weights are recalculated on scheduled rebalance dates. Turnover costs are deducted from portfolio value. This is a historical simulation, not a forecast.")
                backtest_lookback = st.number_input("Backtest estimation lookback", min_value=30, max_value=max(30, len(data)-1), value=min(60, max(30, len(data)-1)), step=5, key="ulil_rb_bt_lookback")
                backtest_frequency = st.number_input("Rebalance every N observations", min_value=1, max_value=252, value=21, step=1, key="ulil_rb_bt_frequency")
                backtest_cost = st.number_input("One-way transaction cost (bps)", min_value=0.0, max_value=500.0, value=10.0, step=1.0, key="ulil_rb_bt_cost")
                backtest_confidence = st.selectbox("Backtest VaR / CVaR confidence", [0.90, 0.95, 0.975, 0.99], index=1, format_func=lambda value: f"{value:.1%}", key="ulil_rb_bt_confidence")
                if st.button("RUN WALK-FORWARD BACKTEST", key="ulil_rb_bt_run", type="primary"):
                    try:
                        st.session_state["ulil_rb_backtest"] = backtest_risk_budget_strategy(
                            data, result["target_budgets"], lookback=int(backtest_lookback),
                            rebalance_every=int(backtest_frequency), transaction_cost_bps=float(backtest_cost),
                            min_weight=min_weight, max_weight=max_weight,
                            covariance_method=covariance_method, half_life=float(half_life),
                            risk_measure=budget_method, confidence=float(backtest_confidence),
                        )
                        st.session_state["ulil_rb_backtest_key"] = (
                            tuple(data.columns), len(data), int(backtest_lookback), int(backtest_frequency),
                            float(backtest_cost), tuple(np.round(result["target_budgets"], 10)),
                            min_weight, max_weight, covariance_method, float(half_life),
                            budget_method, float(backtest_confidence),
                        )
                    except (ValueError, TypeError, RuntimeError) as exc:
                        st.error(str(exc))
                backtest_key = (
                    tuple(data.columns), len(data), int(backtest_lookback), int(backtest_frequency),
                    float(backtest_cost), tuple(np.round(result["target_budgets"], 10)),
                    min_weight, max_weight, covariance_method, float(half_life),
                    budget_method, float(backtest_confidence),
                )
                backtest = st.session_state.get("ulil_rb_backtest")
                if isinstance(backtest, dict) and st.session_state.get("ulil_rb_backtest_key") == backtest_key:
                    summary = backtest["summary"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("NET CUMULATIVE RETURN", f'{summary["cumulative_net_return"]*100:.2f}%')
                    m2.metric("ANNUALIZED NET VOLATILITY", f'{summary["annualized_net_volatility"]*100:.2f}%')
                    m3.metric("MAXIMUM DRAWDOWN", f'{summary["maximum_net_drawdown"]*100:.2f}%')
                    m4.metric("TOTAL TURNOVER", f'{summary["total_one_way_turnover"]*100:.1f}%')
                    st.caption(f'{summary["observations"]} out-of-sample observations · {summary["rebalances"]} rebalances · cumulative transaction cost {summary["total_transaction_cost"]*100:.3f}% · zero-risk-free Sharpe {summary["net_sharpe_zero_rf"]:.3f}')
                    st.caption(f'{summary["risk_measure"]} · OOS VaR {summary["confidence"]:.1%}: {summary["out_of_sample_var"]*100:.3f}% · OOS CVaR: {summary["out_of_sample_cvar"]*100:.3f}% · tail observations: {summary["out_of_sample_tail_observations"]}')
                    st.line_chart(backtest["path"].set_index("Date")[["Gross Growth", "Net Growth"]])
                    st.dataframe(backtest["path"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT WALK-FORWARD BACKTEST CSV", backtest["path"].to_csv(index=False).encode(), "ulil_risk_budget_walk_forward_backtest.csv", "text/csv")
                    st.download_button("EXPORT BACKTEST WEIGHT HISTORY", backtest["weights"].to_csv(index=False).encode(), "ulil_risk_budget_backtest_weights.csv", "text/csv")

    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
