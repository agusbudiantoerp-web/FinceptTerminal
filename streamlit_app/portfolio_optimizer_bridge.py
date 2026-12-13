from __future__ import annotations

import numpy as np
import pandas as pd


def build_weighted_portfolio_history(returns: pd.DataFrame, weights: dict, initial_nav: float = 100.0) -> pd.DataFrame:
    """Create an auditable NAV series from aligned asset returns and fixed optimizer weights."""
    if not isinstance(returns, pd.DataFrame) or "Date" not in returns.columns:
        raise ValueError("Returns data must be a DataFrame containing Date and asset columns.")
    if not isinstance(weights, dict) or len(weights) < 2:
        raise ValueError("At least two named portfolio weights are required.")
    assets = [str(c).strip().upper() for c in returns.columns if c != "Date"]
    if len(assets) != len(set(assets)) or set(weights) != set(assets):
        raise ValueError("Optimizer weights must match the return-data asset universe exactly.")
    if any(isinstance(v, (bool, np.bool_)) for v in weights.values()):
        raise ValueError("Portfolio weights must be numeric, not boolean.")
    try:
        w = np.asarray([float(weights[a]) for a in assets], dtype=float)
        nav0 = float(initial_nav)
        values = returns.loc[:, [c for c in returns.columns if c != "Date"]].to_numpy(dtype=float)
        dates = pd.to_datetime(returns["Date"], errors="coerce", utc=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Portfolio returns, weights and dates must be valid numeric/date data.") from exc
    if not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(w.sum()) or abs(float(w.sum()) - 1.0) > 1e-6:
        raise ValueError("Weights must be finite, long-only and sum to 100%.")
    if not np.isfinite(nav0) or nav0 <= 0:
        raise ValueError("Initial NAV must be finite and positive.")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Return dates must be valid and unique.")
    if values.ndim != 2 or values.shape[1] != len(assets) or not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Asset returns must be finite and greater than -100%.")
    portfolio_returns = values @ w
    if not np.isfinite(portfolio_returns).all() or (portfolio_returns <= -1).any():
        raise ValueError("Weighted portfolio returns are outside the valid range.")
    order = np.argsort(dates.astype("int64").to_numpy())
    ordered_dates = dates.iloc[order].reset_index(drop=True)
    ordered_returns = portfolio_returns[order]
    nav = nav0 * np.cumprod(1.0 + ordered_returns)
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("Calculated portfolio NAV is not finite and positive.")
    return pd.DataFrame({"Date": ordered_dates, "NAV": nav})


def optimizer_weights_frame(weights: dict, strategy: str) -> pd.DataFrame:
    """Create a portable, explicit allocation sheet for backtest configuration."""
    if not isinstance(weights, dict) or len(weights) < 2 or not isinstance(strategy, str) or not strategy.strip():
        raise ValueError("A named strategy and at least two asset weights are required.")
    rows = []
    for symbol, raw_weight in weights.items():
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("Asset symbols must be non-empty text.")
        if isinstance(raw_weight, (bool, np.bool_)):
            raise ValueError("Weights must be numeric, not boolean.")
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Weights must be numeric.") from exc
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Weights must be finite and non-negative.")
        rows.append({"Symbol": symbol.strip().upper(), "Target Weight": weight, "Strategy": strategy.strip()})
    frame = pd.DataFrame(rows)
    if frame["Symbol"].duplicated().any() or abs(float(frame["Target Weight"].sum()) - 1.0) > 1e-6:
        raise ValueError("Allocation symbols must be unique and target weights must sum to 100%.")
    return frame.sort_values("Target Weight", ascending=False).reset_index(drop=True)


def simulate_optimizer_allocation(
    returns: pd.DataFrame,
    target_weights: dict,
    initial_capital: float = 100000.0,
    rebalance: str = "monthly",
    transaction_cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Simulate long-only portfolio NAV with explicit drift/rebalancing and turnover costs."""
    if rebalance not in {"never", "monthly", "quarterly", "daily"}:
        raise ValueError("Rebalance must be never, monthly, quarterly or daily.")
    if isinstance(initial_capital, (bool, np.bool_)) or isinstance(transaction_cost_bps, (bool, np.bool_)):
        raise ValueError("Capital and transaction costs must be numeric.")
    try:
        capital = float(initial_capital)
        cost_rate = float(transaction_cost_bps) / 10000.0
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Capital and transaction costs must be numeric.") from exc
    if not np.isfinite([capital, cost_rate]).all() or capital <= 0 or cost_rate < 0 or cost_rate > 0.05:
        raise ValueError("Capital must be positive and transaction costs must be between 0 and 500 bps.")
    allocation = optimizer_weights_frame(target_weights, "Optimizer")
    assets = [str(c).strip().upper() for c in returns.columns if c != "Date"]
    if set(allocation["Symbol"]) != set(assets):
        raise ValueError("Optimizer weights must match the return-data asset universe exactly.")
    values = returns.loc[:, [c for c in returns.columns if c != "Date"]].to_numpy(dtype=float)
    dates = pd.to_datetime(returns["Date"], errors="coerce", utc=True)
    if values.ndim != 2 or values.shape[0] == 0 or not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Asset returns must be non-empty, finite and greater than -100%.")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Return dates must be valid and unique.")
    order = np.argsort(dates.astype("int64").to_numpy())
    values, dates = values[order], dates.iloc[order].reset_index(drop=True)
    target = np.asarray([float(target_weights[a]) for a in assets], dtype=float)
    weights = target.copy()
    nav = capital
    previous_period = None
    rows = []
    for idx, row in enumerate(values):
        period = dates.iloc[idx].to_period("M")
        if rebalance == "daily":
            should_rebalance = idx > 0
        elif rebalance == "monthly":
            should_rebalance = idx > 0 and period != previous_period
        elif rebalance == "quarterly":
            should_rebalance = idx > 0 and (period.year, (period.month - 1) // 3) != (previous_period.year, (previous_period.month - 1) // 3)
        else:
            should_rebalance = False
        turnover = float(np.abs(target - weights).sum() / 2.0) if should_rebalance else 0.0
        transaction_cost = turnover * cost_rate
        net_before_market = nav * (1.0 - transaction_cost)
        if should_rebalance:
            weights = target.copy()
        gross_return = float(weights @ row)
        net_return = (1.0 - transaction_cost) * (1.0 + gross_return) - 1.0
        nav = nav * (1.0 + net_return)
        if not np.isfinite([turnover, transaction_cost, gross_return, net_return, nav]).all() or nav <= 0:
            raise ValueError("Portfolio simulation produced a non-finite or non-positive NAV.")
        rows.append({
            "Date": dates.iloc[idx], "Portfolio Return": net_return, "NAV": nav,
            "Gross Return": gross_return, "Turnover": turnover,
            "Transaction Cost": transaction_cost,
        })
        ending_values = weights * (1.0 + row)
        total = float(ending_values.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Portfolio weights cannot be drifted after the observed returns.")
        weights = ending_values / total
        previous_period = period
    return pd.DataFrame(rows)
