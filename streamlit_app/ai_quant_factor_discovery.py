"""Leakage-aware walk-forward ML factor discovery for daily market data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES = [
    "return_1d", "momentum_5d", "momentum_10d", "momentum_20d",
    "volatility_5d", "volatility_20d", "rsi_14", "distance_sma_20",
    "distance_sma_50", "volume_change_1d", "volume_zscore_20",
]


def build_factor_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Create close-time features and next-session close-to-close target."""
    if not isinstance(data, pd.DataFrame) or "Close" not in data.columns:
        raise ValueError("Input data must be a DataFrame containing Close.")
    frame = pd.DataFrame(index=data.index)
    close = pd.to_numeric(data["Close"], errors="coerce")
    if (close.dropna() <= 0).any():
        raise ValueError("Close prices must be positive.")
    returns = close.pct_change(fill_method=None)
    frame["return_1d"] = returns
    for n in (5, 10, 20):
        frame[f"momentum_{n}d"] = close.pct_change(n, fill_method=None)
    frame["volatility_5d"] = returns.rolling(5, min_periods=5).std()
    frame["volatility_20d"] = returns.rolling(20, min_periods=20).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    frame["rsi_14"] = 100 - (100 / (1 + rs))
    frame.loc[(loss == 0) & (gain > 0), "rsi_14"] = 100
    frame["distance_sma_20"] = close / close.rolling(20, min_periods=20).mean() - 1
    frame["distance_sma_50"] = close / close.rolling(50, min_periods=50).mean() - 1
    if "Volume" in data.columns:
        volume = pd.to_numeric(data["Volume"], errors="coerce").replace(0, np.nan)
        frame["volume_change_1d"] = volume.pct_change(fill_method=None)
        vol_mean = volume.rolling(20, min_periods=20).mean()
        vol_std = volume.rolling(20, min_periods=20).std()
        frame["volume_zscore_20"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    else:
        frame["volume_change_1d"] = np.nan
        frame["volume_zscore_20"] = np.nan
    frame["target_next_return"] = returns.shift(-1)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=["target_next_return"]).copy()


def _model_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    if len(actual) == 0:
        raise ValueError("The out-of-sample window is empty.")
    directional = float(np.mean(np.sign(actual) == np.sign(predicted)))
    corr = float(np.corrcoef(actual, predicted)[0, 1]) if len(actual) > 1 and np.std(predicted) > 0 and np.std(actual) > 0 else None
    return {
        "observations": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "directional_accuracy": directional,
        "prediction_return_correlation": corr,
        "positive_prediction_share": float(np.mean(predicted > 0)),
    }



def evaluate_long_flat_signal(
    actual_returns: np.ndarray,
    predicted_returns: np.ndarray,
    cost_bps: float = 10.0,
    periods_per_year: int = 252,
) -> dict:
    """Evaluate a close-time forecast as a next-session long/flat paper signal.

    Position at row t is based only on the forecast made before the corresponding
    next-session return. Turnover is charged on entry, exit and reversals.
    """
    if isinstance(cost_bps, (bool, np.bool_)):
        raise ValueError("Transaction cost must be a finite number, not a boolean.")
    try:
        actual = np.asarray(actual_returns, dtype=float).reshape(-1)
        predicted = np.asarray(predicted_returns, dtype=float).reshape(-1)
        cost_bps = float(cost_bps)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Returns and transaction cost must be finite numeric values.") from None
    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Actual and predicted return arrays must have equal non-zero length.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted returns must be finite.")
    if not np.isfinite(cost_bps) or not 0 <= cost_bps <= 500:
        raise ValueError("Transaction cost must be between 0 and 500 basis points.")
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int) or not 1 <= periods_per_year <= 366:
        raise ValueError("Periods per year must be an integer from 1 to 366.")
    position = (predicted > 0).astype(float)
    turnover = np.abs(np.diff(np.r_[0.0, position]))
    gross = position * actual
    costs = turnover * cost_bps / 10000.0
    net = gross - costs
    equity = np.cumprod(1.0 + net)
    if not np.isfinite(equity).all() or (1.0 + net <= 0).any():
        raise ValueError("Signal equity became non-positive or non-finite; inspect extreme returns or costs.")
    running_peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / running_peak - 1.0
    annualized_return = float(equity[-1] ** (periods_per_year / len(net)) - 1.0) if equity[-1] > 0 else -1.0
    volatility = float(np.std(net, ddof=1) * np.sqrt(periods_per_year)) if len(net) > 1 else 0.0
    sharpe = float(np.mean(net) / np.std(net, ddof=1) * np.sqrt(periods_per_year)) if len(net) > 1 and np.std(net, ddof=1) > 0 else None
    return {
        "observations": int(len(net)),
        "total_return": float(equity[-1] - 1.0),
        "annualized_return": annualized_return,
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": float(np.min(drawdown)),
        "market_exposure_pct": float(position.mean() * 100),
        "turnover_units": float(turnover.sum()),
        "gross_return": float(np.prod(1.0 + gross) - 1.0),
        "transaction_cost_drag": float(np.sum(costs)),
        "net_return": float(equity[-1] - 1.0),
        "hit_rate_when_in_market": float(np.mean(actual[position > 0] > 0)) if position.any() else None,
        "equity_curve": pd.DataFrame({
            "actual_next_return": actual, "predicted_next_return": predicted,
            "position_long_flat": position, "turnover": turnover,
            "gross_strategy_return": gross, "transaction_cost": costs,
            "net_strategy_return": net, "equity": equity,
            "drawdown": drawdown,
        }),
        "methodology": "Long/flat signal: forecast > 0 holds one unit for the next session; otherwise cash. One-way cost is charged per unit turnover. No leverage, shorting, financing, borrow, taxes, market impact or capacity model.",
    }

def run_walk_forward_factor_discovery(
    data: pd.DataFrame,
    train_fraction: float = 0.7,
    refit_every: int = 20,
    min_train_size: int = 252,
    random_seed: int = 42,
    transaction_cost_bps: float = 10.0,
) -> dict:
    """Expanding-window, block-refit evaluation; each prediction uses only prior labels."""
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("Training fraction must be between 0.50 and 0.90.")
    if not isinstance(refit_every, int) or not 1 <= refit_every <= 60:
        raise ValueError("Refit interval must be an integer from 1 to 60.")
    if not isinstance(min_train_size, int) or not 100 <= min_train_size <= 2000:
        raise ValueError("Minimum training size must be from 100 to 2,000.")
    if not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("Random seed must be a non-negative integer.")
    if isinstance(transaction_cost_bps, (bool, np.bool_)):
        raise ValueError("Transaction cost must be a finite number, not a boolean.")
    try:
        transaction_cost_bps = float(transaction_cost_bps)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Transaction cost must be a finite numeric value.") from None
    if not np.isfinite(transaction_cost_bps) or not 0 <= transaction_cost_bps <= 500:
        raise ValueError("Transaction cost must be between 0 and 500 basis points.")
    dataset = build_factor_dataset(data)
    split = max(min_train_size, int(len(dataset) * train_fraction))
    if split >= len(dataset) or len(dataset) - split < 20:
        raise ValueError(f"Need at least {min_train_size + 20} valid feature rows; received {len(dataset)}.")
    x = dataset[FEATURES]
    y = dataset["target_next_return"]
    predictions = {"Ridge": np.full(len(dataset), np.nan), "Random Forest": np.full(len(dataset), np.nan)}
    importances = {}
    for start in range(split, len(dataset), refit_every):
        end = min(start + refit_every, len(dataset))
        x_train, y_train = x.iloc[:start], y.iloc[:start]
        x_test = x.iloc[start:end]
        ridge = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ])
        forest = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", RandomForestRegressor(n_estimators=160, min_samples_leaf=5,
                                             max_features=0.8, random_state=random_seed,
                                             n_jobs=-1)),
        ])
        ridge.fit(x_train, y_train)
        forest.fit(x_train, y_train)
        predictions["Ridge"][start:end] = ridge.predict(x_test)
        predictions["Random Forest"][start:end] = forest.predict(x_test)
        importances = dict(zip(FEATURES, forest.named_steps["model"].feature_importances_.astype(float)))
    actual = y.iloc[split:].to_numpy(dtype=float)
    rows = []
    prediction_frame = pd.DataFrame(index=dataset.index[split:])
    prediction_frame["actual_next_return"] = actual
    metrics = {}
    for name, all_preds in predictions.items():
        pred = all_preds[split:]
        metrics[name] = _model_metrics(actual, pred)
        prediction_frame[f"{name.lower().replace(' ', '_')}_prediction"] = pred
        rows.append({"model": name, **metrics[name]})
    baseline = np.zeros_like(actual)
    metrics["Zero-return baseline"] = _model_metrics(actual, baseline)
    rows.append({"model": "Zero-return baseline", **metrics["Zero-return baseline"]})
    signal_results = {}
    for name, all_preds in predictions.items():
        signal_results[name] = evaluate_long_flat_signal(
            actual, all_preds[split:], cost_bps=transaction_cost_bps
        )
    return {
        "observations": len(dataset),
        "train_observations": split,
        "test_observations": len(dataset) - split,
        "refit_every": refit_every,
        "metrics": rows,
        "predictions": prediction_frame,
        "signal_metrics": {name: {key: value for key, value in result.items() if key != "equity_curve"} for name, result in signal_results.items()},
        "signal_curves": {name: result["equity_curve"] for name, result in signal_results.items()},
        "transaction_cost_bps": float(transaction_cost_bps),
        "feature_importance": pd.DataFrame(
            [{"feature": key, "importance": value} for key, value in
             sorted(importances.items(), key=lambda item: item[1], reverse=True)]
        ),
        "feature_definitions": {
            "return_1d": "Prior close-to-close daily return",
            "momentum_5d/10d/20d": "Trailing close-price momentum",
            "volatility_5d/20d": "Trailing realized volatility",
            "rsi_14": "14-session RSI",
            "distance_sma_20/50": "Close relative to trailing simple moving average",
            "volume_change_1d": "Prior-session volume percentage change",
            "volume_zscore_20": "Trailing 20-session volume z-score",
        },
        "methodology": "Expanding-window walk-forward. Features are observable at each close; next-session return is the target. Models refit every configured block using labels available strictly before that block. No random train/test shuffle.",
    }
