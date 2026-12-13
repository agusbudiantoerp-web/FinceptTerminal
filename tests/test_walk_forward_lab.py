import numpy as np
import pandas as pd
import pytest

from walk_forward_lab import run_walk_forward


def sample_prices(n=300, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    returns = rng.normal(0.0005, 0.012, n)
    return pd.Series(100 * np.cumprod(1 + returns), index=dates, name="ASSET")


def test_walk_forward_stitches_chronological_out_of_sample_folds():
    result = run_walk_forward(sample_prices(), [5, 10], [20, 40], 120, 30, 30, 8)
    assert result["oos_days"] >= 120
    assert result["daily"].index.is_monotonic_increasing
    assert result["daily"].index.is_unique
    assert {"Fold", "Selected Short MA", "Selected Long MA", "Test Return %"}.issubset(result["folds"].columns)


def test_benchmark_relative_metrics_and_daily_series_are_returned():
    prices = sample_prices()
    benchmark = sample_prices(seed=11)
    result = run_walk_forward(prices, [5], [20], 120, 30, 30, 5, benchmark)
    assert np.isfinite(result["benchmark_total_return"])
    assert np.isfinite(result["benchmark_cagr"])
    assert np.isfinite(result["active_return"])
    assert np.isfinite(result["tracking_error"])
    assert {"Benchmark Return", "Benchmark Equity", "Active Return"}.issubset(result["daily"].columns)


def test_without_benchmark_reports_nan_relative_metrics():
    result = run_walk_forward(sample_prices(), [5], [20], 120, 30, 30)
    assert np.isnan(result["benchmark_total_return"])
    assert "Benchmark Equity" not in result["daily"].columns


@pytest.mark.parametrize("kwargs", [
    {"train_days": 80}, {"test_days": 10}, {"step_days": 0}, {"cost_bps": 600},
])
def test_invalid_walk_forward_configuration_is_rejected(kwargs):
    params = dict(train_days=120, test_days=30, step_days=30, cost_bps=10)
    params.update(kwargs)
    with pytest.raises(ValueError):
        run_walk_forward(sample_prices(), [5], [20], **params)


def test_invalid_prices_and_incompatible_windows_are_rejected():
    prices = sample_prices()
    with pytest.raises(ValueError):
        run_walk_forward(prices.iloc[:50], [5], [20], 120, 30, 30)
    with pytest.raises(ValueError):
        run_walk_forward(prices, [30], [20], 120, 30, 30)


def test_walk_forward_rejects_invalid_rows_boolean_values_and_duplicate_dates():
    prices = sample_prices()
    invalid = prices.copy()
    invalid.iloc[0] = np.nan
    with pytest.raises(ValueError, match="valid and finite"):
        run_walk_forward(invalid, [5], [20], 120, 30, 30)
    boolean_prices = prices.astype(object).copy()
    boolean_prices.iloc[0] = True
    with pytest.raises(ValueError, match="boolean"):
        run_walk_forward(boolean_prices, [5], [20], 120, 30, 30)
    duplicate = pd.Series(prices.to_numpy(), index=[prices.index[0]] * len(prices))
    with pytest.raises(ValueError, match="unique dates"):
        run_walk_forward(duplicate, [5], [20], 120, 30, 30)


def test_walk_forward_rejects_boolean_configuration_and_bad_benchmark():
    prices = sample_prices()
    with pytest.raises(ValueError, match="whole-number"):
        run_walk_forward(prices, [True], [20], 120, 30, 30)
    bad_benchmark = sample_prices(seed=19)
    bad_benchmark.iloc[0] = np.inf
    with pytest.raises(ValueError, match="valid and finite"):
        run_walk_forward(prices, [5], [20], 120, 30, 30, benchmark_prices=bad_benchmark)
