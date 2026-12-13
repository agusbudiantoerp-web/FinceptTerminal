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
