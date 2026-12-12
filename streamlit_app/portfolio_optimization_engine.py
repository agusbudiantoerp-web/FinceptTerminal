from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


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
    if candidates < 100:
        raise ValueError("At least 100 candidate portfolios are required.")
    if target_volatility is not None and (not np.isfinite(target_volatility) or target_volatility <= 0):
        raise ValueError("Target annualized volatility must be a positive finite decimal.")
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0 or transaction_cost_bps > 10000:
        raise ValueError("Transaction cost must be between 0 and 10,000 basis points.")
    if current_weights is None:
        prior = np.full(n, 1.0 / n)
    else:
        prior = np.asarray(current_weights, dtype=float).reshape(-1)
        if prior.shape != (n,) or not np.isfinite(prior).all() or (prior < 0).any() or prior.sum() <= 0:
            raise ValueError("Current weights must be finite, non-negative, and match the asset count.")
        prior = prior / prior.sum()

    cov = (cov + cov.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    cov = (eigenvectors * np.maximum(eigenvalues, 1e-10)) @ eigenvectors.T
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
    target_result = None
    if target_volatility is not None:
        target_constraint = {"type": "ineq", "fun": lambda w: float(target_volatility**2 - variance(w))}
        target_result = minimize(lambda w: -net_return(w), min_result.x.copy(), method="SLSQP",
                                 bounds=bounds, constraints=[constraint, target_constraint],
                                 options={"maxiter": 2000, "ftol": 1e-12})
        if not target_result.success or not np.isfinite(target_result.x).all():
            raise RuntimeError(f"Target-volatility optimizer failed (target may be infeasible): {target_result.message}")

    rng = np.random.default_rng(seed)
    random_weights = rng.dirichlet(np.ones(n), size=int(candidates))
    if min_weight > 0:
        random_weights = min_weight + random_weights * (1.0 - n * min_weight)
    random_weights = np.clip(random_weights, min_weight, max_weight)
    sums = random_weights.sum(axis=1)
    random_weights = random_weights[sums > 0] / sums[sums > 0, None]
    feasible = np.all(random_weights >= min_weight - 1e-9, axis=1) & np.all(
        random_weights <= max_weight + 1e-9, axis=1
    )
    random_weights = random_weights[feasible]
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
