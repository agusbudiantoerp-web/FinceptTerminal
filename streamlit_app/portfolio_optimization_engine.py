from __future__ import annotations

import numpy as np
from scipy.optimize import linprog, minimize


def project_bounded_simplex(values, min_weight: float = 0.0, max_weight: float = 1.0) -> np.ndarray:
    """Project a finite vector onto sum(w)=1 with per-asset lower/upper bounds."""
    vector = np.asarray(values, dtype=float).reshape(-1)
    n = len(vector)
    if n < 1 or not np.isfinite(vector).all():
        raise ValueError("Projection input must be a non-empty finite vector.")
    if (not np.isfinite([min_weight, max_weight]).all()
            or min_weight < 0 or max_weight > 1 or min_weight > max_weight
            or min_weight * n > 1 + 1e-10 or max_weight * n < 1 - 1e-10):
        raise ValueError("Bounds do not admit a feasible fully invested portfolio.")
    # w_i = clip(x_i - lambda, lower, upper); solve sum(w_i)=1 by bisection.
    lo = float(np.min(vector) - max_weight - 1.0)
    hi = float(np.max(vector) - min_weight + 1.0)
    for _ in range(120):
        mid = (lo + hi) / 2.0
        total = float(np.clip(vector - mid, min_weight, max_weight).sum())
        if total > 1.0:
            lo = mid
        else:
            hi = mid
    projected = np.clip(vector - (lo + hi) / 2.0, min_weight, max_weight)
    residual = 1.0 - float(projected.sum())
    if abs(residual) > 1e-10:
        free = np.where((projected > min_weight + 1e-12) & (projected < max_weight - 1e-12))[0]
        if not len(free):
            free = np.where((projected < max_weight - 1e-12) if residual > 0
                            else (projected > min_weight + 1e-12))[0]
        if len(free):
            projected[free] += residual / len(free)
    if (abs(float(projected.sum()) - 1.0) > 1e-8
            or (projected < min_weight - 1e-8).any()
            or (projected > max_weight + 1e-8).any()):
        raise RuntimeError("Bounded-simplex projection did not converge to a feasible solution.")
    return projected


def optimize_long_only(
    expected_returns,
    covariance,
    risk_free_rate: float = 0.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    candidates: int = 5000,
    seed: int = 2026,
    target_volatility: float | None = None,
    current_weights=None,
    transaction_cost_bps: float = 0.0,
):
    """Generate feasible portfolios and solve minimum-volatility / maximum-Sharpe weights."""
    mu = np.asarray(expected_returns, dtype=float).reshape(-1)
    cov = np.asarray(covariance, dtype=float)
    n = len(mu)
    if n < 2 or cov.shape != (n, n):
        raise ValueError("Expected returns and covariance dimensions do not match (at least two assets required).")
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Expected returns and covariance must contain only finite values.")
    if not np.isfinite([risk_free_rate, min_weight, max_weight]).all():
        raise ValueError("Optimization assumptions must be finite.")
    if min_weight < 0 or max_weight > 1 or min_weight > max_weight:
        raise ValueError("Weights must satisfy 0 <= minimum <= maximum <= 1.")
    if min_weight * n > 1 + 1e-10 or max_weight * n < 1 - 1e-10:
        raise ValueError("Weight bounds are infeasible for the number of assets.")
    if not isinstance(candidates, (int, np.integer)) or isinstance(candidates, bool) or candidates < 100 or candidates > 250000:
        raise ValueError("Candidate count must be an integer between 100 and 250,000.")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError("Random seed must be an integer.")
    if target_volatility is not None and (not np.isfinite(target_volatility) or target_volatility <= 0):
        raise ValueError("Target annualized volatility must be a positive finite decimal.")
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0 or transaction_cost_bps > 10000:
        raise ValueError("Transaction cost must be between 0 and 10,000 basis points.")
    if current_weights is None:
        prior = np.full(n, 1.0 / n)
    else:
        prior = np.asarray(current_weights, dtype=float).reshape(-1)
        if prior.shape != (n,) or not np.isfinite(prior).all() or (prior < 0).any():
            raise ValueError("Current weights must be finite, non-negative, and match the asset count.")
        prior_total = float(prior.sum())
        if not np.isfinite(prior_total) or prior_total <= 0:
            raise ValueError("Current weights must have a finite positive total.")
        prior = prior / prior_total

    cov = cov / 2.0 + cov.T / 2.0
    if not np.isfinite(cov).all():
        raise ValueError("Symmetrized covariance exceeds the supported numeric range.")
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance eigendecomposition did not converge.") from exc
    if not np.isfinite(eigenvalues).all() or not np.isfinite(eigenvectors).all():
        raise ValueError("Covariance eigendecomposition returned non-finite values.")
    cov = (eigenvectors * np.maximum(eigenvalues, 1e-10)) @ eigenvectors.T
    if not np.isfinite(cov).all():
        raise ValueError("Regularized covariance exceeds the supported numeric range.")
    bounds = [(min_weight, max_weight)] * n
    constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    initial = np.full(n, min_weight, dtype=float)
    remaining = 1.0 - float(initial.sum())
    while remaining > 1e-12:
        active = np.where(initial < max_weight - 1e-12)[0]
        if not len(active):
            raise ValueError("Weight bounds do not admit a fully invested portfolio.")
        addition = min(remaining / len(active), max_weight - float(initial[active].max()))
        initial[active] += addition
        remaining = 1.0 - float(initial.sum())

    def variance(w):
        return float(w @ cov @ w)

    cost_rate = float(transaction_cost_bps) / 10000.0

    def turnover(w):
        return float(0.5 * np.abs(w - prior).sum())

    def net_return(w):
        return float(w @ mu - cost_rate * turnover(w))

    def negative_sharpe(w):
        vol = np.sqrt(max(variance(w), 1e-16))
        return -float((net_return(w) - risk_free_rate) / vol)

    min_result = minimize(variance, initial, method="SLSQP", bounds=bounds,
                          constraints=[constraint], options={"maxiter": 1500, "ftol": 1e-12})
    sharpe_result = minimize(negative_sharpe, initial, method="SLSQP", bounds=bounds,
                             constraints=[constraint], options={"maxiter": 1500, "ftol": 1e-12})
    if not min_result.success:
        raise RuntimeError(f"Minimum-volatility optimizer failed: {min_result.message}")
    if not sharpe_result.success:
        raise RuntimeError(f"Maximum-Sharpe optimizer failed: {sharpe_result.message}")
    for label, result in (("Minimum-volatility", min_result), ("Maximum-Sharpe", sharpe_result)):
        if (not np.isfinite(result.x).all() or abs(float(result.x.sum()) - 1.0) > 1e-6
                or (result.x < min_weight - 1e-6).any() or (result.x > max_weight + 1e-6).any()):
            raise RuntimeError(f"{label} optimizer returned infeasible weights.")
    target_result = None
    if target_volatility is not None:
        target_constraint = {"type": "ineq", "fun": lambda w: float(target_volatility**2 - variance(w))}
        target_result = minimize(lambda w: -net_return(w), min_result.x.copy(), method="SLSQP",
                                 bounds=bounds, constraints=[constraint, target_constraint],
                                 options={"maxiter": 2000, "ftol": 1e-12})
        target_feasible = (
            np.isfinite(target_result.x).all()
            and abs(float(target_result.x.sum()) - 1.0) <= 1e-6
            and (target_result.x >= min_weight - 1e-6).all()
            and (target_result.x <= max_weight + 1e-6).all()
            and variance(target_result.x) <= target_volatility**2 + 1e-8
        )
        if not target_result.success or not target_feasible:
            raise RuntimeError(f"Target-volatility optimizer failed or returned infeasible weights (target may be infeasible): {target_result.message}")

    rng = np.random.default_rng(int(seed))
    raw_weights = rng.dirichlet(np.ones(n), size=int(candidates))
    random_weights = np.vstack([
        project_bounded_simplex(row, min_weight, max_weight) for row in raw_weights
    ])
    solutions = [min_result.x, sharpe_result.x]
    if target_result is not None:
        solutions.append(target_result.x)
    weights = np.vstack([random_weights, *solutions])
    gross_returns = weights @ mu
    turnovers = np.asarray([turnover(w) for w in weights], dtype=float)
    costs = turnovers * cost_rate
    returns = gross_returns - costs
    volatility = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", weights, cov, weights)))
    sharpe = np.divide(returns - risk_free_rate, volatility,
                       out=np.full_like(returns, -np.inf), where=volatility > 0)
    finite_outputs = (returns, gross_returns, turnovers, costs, volatility)
    if not all(np.isfinite(values).all() for values in finite_outputs):
        raise ValueError("Optimized portfolio metrics overflowed; check input scales.")
    if np.isnan(sharpe).any() or np.isposinf(sharpe).any():
        raise ValueError("Optimized Sharpe ratios are not numerically valid.")
    return {
        "weights": weights,
        "returns": returns,
        "gross_returns": gross_returns,
        "turnover": turnovers,
        "transaction_cost": costs,
        "current_weights": prior,
        "transaction_cost_bps": float(transaction_cost_bps),
        "volatility": volatility,
        "sharpe": sharpe,
        "minimum_volatility_index": len(weights) - 2,
        "maximum_sharpe_index": len(random_weights) + 1,
        "target_volatility_index": len(weights) - 1 if target_result is not None else None,
        "candidate_count": len(random_weights),
    }


def optimize_historical_cvar(
    returns,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    confidence: float = 0.95,
    target_annual_return: float | None = None,
    periods_per_year: int = 252,
):
    """Minimize empirical one-period CVaR with long-only budget/weight and optional return constraints.

    Uses the Rockafellar-Uryasev linear-program formulation. Returns weights,
    VaR and CVaR in the same per-observation units as the input return matrix.
    """
    matrix = np.asarray(returns, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 20 or matrix.shape[1] < 2:
        raise ValueError("CVaR optimization requires at least 20 observations and two assets.")
    if not np.isfinite(matrix).all() or (matrix <= -1).any():
        raise ValueError("CVaR return observations must be finite and greater than -100%.")
    n_obs, n_assets = matrix.shape
    if (not np.isfinite([min_weight, max_weight, confidence]).all()
            or min_weight < 0 or max_weight > 1 or min_weight > max_weight
            or min_weight * n_assets > 1 + 1e-10 or max_weight * n_assets < 1 - 1e-10):
        raise ValueError("CVaR weight bounds are infeasible.")
    if not 0.50 < confidence < 1.0:
        raise ValueError("CVaR confidence must be greater than 50% and less than 100%.")
    if (not isinstance(periods_per_year, (int, np.integer))
            or isinstance(periods_per_year, (bool, np.bool_))
            or periods_per_year not in (12, 52, 252, 365)):
        raise ValueError("CVaR periods per year must be 12, 52, 252 or 365.")
    if target_annual_return is not None and (
        not np.isfinite(target_annual_return) or not -1.0 <= target_annual_return <= 5.0
    ):
        raise ValueError("CVaR target annual return must be finite and between -100% and 500%.")
    # Variables are [asset weights, VaR threshold, non-negative tail slacks].
    objective = np.concatenate([
        np.zeros(n_assets + 1),
        np.full(n_obs, 1.0 / ((1.0 - confidence) * n_obs)),
    ])
    objective[n_assets] = 1.0
    tail_constraints = np.zeros((n_obs, n_assets + 1 + n_obs), dtype=float)
    tail_constraints[:, :n_assets] = -matrix
    tail_constraints[:, n_assets] = -1.0
    tail_constraints[np.arange(n_obs), n_assets + 1 + np.arange(n_obs)] = -1.0
    a_ub = [tail_constraints]
    b_ub = [np.zeros(n_obs)]
    if target_annual_return is not None:
        annual_mu = matrix.mean(axis=0) * periods_per_year
        return_constraint = np.zeros((1, n_assets + 1 + n_obs), dtype=float)
        return_constraint[0, :n_assets] = -annual_mu
        a_ub.append(return_constraint)
        b_ub.append(np.array([-float(target_annual_return)]))
    a_eq = np.zeros((1, n_assets + 1 + n_obs), dtype=float)
    a_eq[0, :n_assets] = 1.0
    result = linprog(
        objective,
        A_ub=np.vstack(a_ub),
        b_ub=np.concatenate(b_ub),
        A_eq=a_eq,
        b_eq=np.array([1.0]),
        bounds=[(min_weight, max_weight)] * n_assets + [(None, None)] + [(0.0, None)] * n_obs,
        method="highs",
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Historical CVaR optimizer failed or target is infeasible: " + str(result.message))
    weights = result.x[:n_assets]
    if (abs(float(weights.sum()) - 1.0) > 1e-7
            or (weights < min_weight - 1e-7).any()
            or (weights > max_weight + 1e-7).any()):
        raise RuntimeError("Historical CVaR optimizer returned infeasible portfolio weights.")
    losses = -(matrix @ weights)
    var = float(np.quantile(losses, confidence, method="linear"))
    tail_mask = losses >= var
    tail = losses[tail_mask]
    cvar = float(tail.mean()) if len(tail) else var
    tail_asset_returns = matrix[tail_mask].mean(axis=0) if tail_mask.any() else matrix.mean(axis=0)
    component_cvar = -weights * tail_asset_returns
    risk_contribution_pct = (
        component_cvar / cvar * 100.0 if abs(cvar) > 1e-12
        else np.full(n_assets, np.nan, dtype=float)
    )
    if not np.isfinite([var, cvar, result.fun]).all() or not np.isfinite(component_cvar).all():
        raise ValueError("Historical CVaR results are non-finite.")
    return {
        "weights": weights,
        "var": var,
        "cvar": cvar,
        "component_cvar": component_cvar,
        "risk_contribution_pct": risk_contribution_pct,
        "tail_observations": int(tail_mask.sum()),
        "objective_cvar": float(result.fun),
        "confidence": float(confidence),
        "target_annual_return": target_annual_return,
        "observations": int(n_obs),
        "periods_per_year": int(periods_per_year),
    }
