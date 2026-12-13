import numpy as np
import pandas as pd
import pytest

from advanced_strategy_lab import build_strategy_backtest


def prices(n=180, seed=23):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    values = 100 * np.cumprod(1 + rng.normal(0.0007, 0.01, n))
    return pd.Series(values, index=dates, name="TEST")


@pytest.mark.parametrize("strategy", ["Momentum", "Moving Average Crossover", "RSI Mean Reversion"])
def test_supported_strategies_return_daily_and_trade_diagnostics(strategy):
    result = build_strategy_backtest(prices(), strategy=strategy, lookback=15,
                                     short_window=8, long_window=30,
                                     rsi_period=14, cost_bps=8)
    assert len(result["daily"]) == 180
    assert {"Position", "Strategy Return", "Buy & Hold Equity", "Drawdown"}.issubset(result["daily"].columns)
    assert {"Date", "New Position", "Price", "Turnover"}.issubset(result["trades"].columns)
    assert np.isfinite(result["total_return"])
    assert 0 <= result["exposure"] <= 1


def test_signals_are_lagged_and_costs_reduce_or_preserve_return():
    series = pd.Series(np.linspace(100, 180, 120), index=pd.bdate_range("2024-01-02", periods=120))
    free = build_strategy_backtest(series, strategy="Momentum", lookback=5, cost_bps=0)
    charged = build_strategy_backtest(series, strategy="Momentum", lookback=5, cost_bps=25)
    assert free["daily"]["Position"].iloc[1] == 0
    assert charged["estimated_cost"] >= free["estimated_cost"]
    assert charged["total_return"] <= free["total_return"] + 1e-12


@pytest.mark.parametrize("kwargs", [
    {"lookback": 1}, {"short_window": 30, "long_window": 10},
    {"rsi_period": 1}, {"rsi_entry": 60, "rsi_exit": 40},
    {"cost_bps": 501}, {"annualization": 260},
])
def test_invalid_strategy_parameters_are_rejected(kwargs):
    params = dict(lookback=20, short_window=10, long_window=30,
                  rsi_period=14, rsi_entry=30, rsi_exit=55,
                  cost_bps=10, annualization=252)
    params.update(kwargs)
    with pytest.raises(ValueError):
        build_strategy_backtest(prices(), **params)


def test_invalid_prices_and_unknown_strategy_are_rejected():
    with pytest.raises(ValueError):
        build_strategy_backtest(prices().iloc[:40])
    with pytest.raises(ValueError):
        build_strategy_backtest(prices(), strategy="Unsupported")


def test_backtest_rejects_boolean_prices_and_duplicate_dates():
    series = prices()
    boolean_prices = series.astype(object).copy()
    boolean_prices.iloc[0] = True
    with pytest.raises(ValueError, match="boolean"):
        build_strategy_backtest(boolean_prices)
    duplicate_dates = pd.Series(series.to_numpy(), index=[series.index[0]] * len(series))
    with pytest.raises(ValueError, match="unique dates"):
        build_strategy_backtest(duplicate_dates)


def test_backtest_rejects_boolean_window_and_nonfinite_equity_inputs():
    with pytest.raises(ValueError, match="whole-number"):
        build_strategy_backtest(prices(), lookback=True)
    extreme = pd.Series(np.geomspace(1e-300, 1e300, 180),
                        index=pd.bdate_range("2024-01-02", periods=180))
    with pytest.raises(ValueError):
        build_strategy_backtest(extreme, strategy="Momentum", lookback=2)
