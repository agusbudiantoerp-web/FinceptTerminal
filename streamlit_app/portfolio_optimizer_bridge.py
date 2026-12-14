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
        period = dates.iloc[idx].tz_localize(None).to_period("M")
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


def calculate_backtest_performance_metrics(
    result: pd.DataFrame,
    initial_capital: float,
    periods_per_year: int = 252,
    annual_risk_free_rate: float = 0.0,
) -> dict:
    """Return a consistent, auditable institutional performance metric set."""
    required = {"Date", "Portfolio Return", "NAV"}
    if not isinstance(result, pd.DataFrame) or not required.issubset(result.columns):
        raise ValueError("Backtest result must contain Date, Portfolio Return and NAV.")
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("Periods per year must be a positive integer.")
    if isinstance(initial_capital, (bool, np.bool_)) or isinstance(annual_risk_free_rate, (bool, np.bool_)):
        raise ValueError("Capital and risk-free rate must be numeric.")
    try:
        capital, rf = float(initial_capital), float(annual_risk_free_rate)
        dates = pd.to_datetime(result["Date"], errors="coerce", utc=True)
        returns = pd.to_numeric(result["Portfolio Return"], errors="coerce")
        nav = pd.to_numeric(result["NAV"], errors="coerce")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Backtest metric inputs must be numeric and dates valid.") from exc
    if not np.isfinite([capital, rf]).all() or capital <= 0 or not -1 < rf < 1:
        raise ValueError("Initial capital must be positive and risk-free rate between -100% and 100%.")
    if dates.isna().any() or dates.duplicated().any() or returns.isna().any() or nav.isna().any():
        raise ValueError("Backtest dates, returns and NAV must be complete and valid.")
    order = np.argsort(dates.astype("int64").to_numpy())
    dates = dates.iloc[order].reset_index(drop=True)
    returns = returns.iloc[order].astype(float).reset_index(drop=True)
    nav = nav.iloc[order].astype(float).reset_index(drop=True)
    if len(returns) < 2 or not np.isfinite(returns.to_numpy()).all() or (returns <= -1).any():
        raise ValueError("At least two finite returns greater than -100% are required.")
    if not np.isfinite(nav.to_numpy()).all() or (nav <= 0).any() or not np.isclose(nav.iloc[-1], capital * np.prod(1 + returns), rtol=1e-6, atol=1e-8):
        raise ValueError("NAV must be positive and reconcile to initial capital compounded by returns.")
    rf_period = (1.0 + rf) ** (1.0 / periods_per_year) - 1.0
    excess = returns - rf_period
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(periods_per_year))
    annualized_return = float(np.prod(1.0 + returns) ** (periods_per_year / len(returns)) - 1.0)
    wealth = np.concatenate(([capital], nav.to_numpy(dtype=float)))
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    max_drawdown = float(drawdown.min())
    ulcer_index = float(np.sqrt(np.mean(np.square(drawdown[1:] * 100.0))))
    underwater = drawdown[1:] < -1e-12
    episode_lengths = []
    active_length = 0
    for is_underwater in underwater:
        if is_underwater:
            active_length += 1
        elif active_length:
            episode_lengths.append(active_length)
            active_length = 0
    if active_length:
        episode_lengths.append(active_length)
    current_underwater_periods = active_length
    current_drawdown = float(drawdown[-1])
    years = len(returns) / periods_per_year
    cagr = float((nav.iloc[-1] / capital) ** (1.0 / years) - 1.0) if years > 0 else np.nan
    positive = excess.to_numpy()[excess.to_numpy() > 0]
    negative = excess.to_numpy()[excess.to_numpy() < 0]
    raw_returns = returns.to_numpy(dtype=float)
    loss_quantile_95 = float(np.quantile(raw_returns, 0.05))
    loss_quantile_99 = float(np.quantile(raw_returns, 0.01))
    tail_95 = raw_returns[raw_returns <= loss_quantile_95]
    tail_99 = raw_returns[raw_returns <= loss_quantile_99]
    gain_to_pain = float(raw_returns[raw_returns > 0].sum() / abs(raw_returns[raw_returns < 0].sum())) if (raw_returns < 0).any() else (float("inf") if (raw_returns > 0).any() else np.nan)
    positive_streak = negative_streak = max_positive_streak = max_negative_streak = 0
    for observed_return in raw_returns:
        if observed_return > 0:
            positive_streak += 1
            negative_streak = 0
        elif observed_return < 0:
            negative_streak += 1
            positive_streak = 0
        else:
            positive_streak = negative_streak = 0
        max_positive_streak = max(max_positive_streak, positive_streak)
        max_negative_streak = max(max_negative_streak, negative_streak)
    omega = float(positive.sum() / abs(negative.sum())) if len(negative) else (float("inf") if len(positive) else np.nan)
    metrics = {
        "observations": int(len(returns)), "total_return": float(nav.iloc[-1] / capital - 1.0),
        "annualized_return": annualized_return, "cagr": cagr, "annualized_volatility": volatility,
        "sharpe": float(excess.mean() * periods_per_year / volatility) if volatility > 0 else np.nan,
        "sortino": float(excess.mean() * periods_per_year / downside_deviation) if downside_deviation > 0 else np.nan,
        "max_drawdown": max_drawdown, "calmar": float(cagr / abs(max_drawdown)) if max_drawdown < 0 else np.nan,
        "ulcer_index_pct": ulcer_index, "omega": omega,
        "historical_var_95": loss_quantile_95,
        "historical_expected_shortfall_95": float(tail_95.mean()),
        "historical_var_99": loss_quantile_99,
        "historical_expected_shortfall_99": float(tail_99.mean()),
        "gain_to_pain": gain_to_pain,
        "recovery_factor": float(metrics_total := (nav.iloc[-1] / capital - 1.0) / abs(max_drawdown)) if max_drawdown < 0 else np.nan,
        "max_consecutive_wins": int(max_positive_streak),
        "max_consecutive_losses": int(max_negative_streak),
        "max_underwater_periods": int(max(episode_lengths, default=0)),
        "average_underwater_periods": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "current_drawdown": current_drawdown,
        "current_underwater_periods": int(current_underwater_periods),
        "drawdown_recovery_status": "UNDERWATER" if current_underwater_periods else "AT / ABOVE PRIOR PEAK",
        "win_rate": float((returns > 0).mean()), "best_period": float(returns.max()),
        "worst_period": float(returns.min()), "skewness": float(returns.skew()),
        "excess_kurtosis": float(returns.kurt()),
        "average_turnover": float(pd.to_numeric(result["Turnover"], errors="coerce").mean()) if "Turnover" in result else np.nan,
        "total_transaction_cost": float(pd.to_numeric(result["Transaction Cost"], errors="coerce").fillna(0).sum()) if "Transaction Cost" in result else 0.0,
        "start_date": dates.iloc[0].date().isoformat(), "end_date": dates.iloc[-1].date().isoformat(),
    }
    if "Benchmark Return" in result:
        benchmark = pd.to_numeric(result.iloc[order]["Benchmark Return"], errors="coerce").reset_index(drop=True)
        if benchmark.notna().all() and np.isfinite(benchmark.to_numpy()).all() and (benchmark > -1).all():
            active = returns - benchmark
            variance = float(benchmark.var(ddof=1))
            metrics["beta"] = float(returns.cov(benchmark) / variance) if variance > 0 else np.nan
            metrics["tracking_error"] = float(active.std(ddof=1) * np.sqrt(periods_per_year))
            metrics["information_ratio"] = float(active.mean() * periods_per_year / metrics["tracking_error"]) if metrics["tracking_error"] > 0 else np.nan
            metrics["benchmark_total_return"] = float(np.prod(1.0 + benchmark) - 1.0)
            metrics["active_total_return"] = float((1.0 + metrics["total_return"]) / (1.0 + metrics["benchmark_total_return"]) - 1.0)
    return metrics

