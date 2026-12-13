import numpy as np
import pandas as pd
import pytest

from monte_carlo_portfolio import simulate_portfolio_paths


def sample_returns(n=80):
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    return pd.DataFrame({"AAA":rng.normal(0.0004,0.01,n),
                         "BBB":rng.normal(0.0002,0.008,n)},index=idx)


def test_monte_carlo_is_reproducible_and_reports_loss_interval_and_tails():
    r = sample_returns()
    a = simulate_portfolio_paths(r,[0.6,0.4],initial_value=100000,horizon_days=10,paths=1000,seed=9)
    b = simulate_portfolio_paths(r,[0.6,0.4],initial_value=100000,horizon_days=10,paths=1000,seed=9)
    assert np.array_equal(a["terminal_values"],b["terminal_values"])
    lo,hi = a["probability_loss_ci95"]
    assert 0 <= lo <= a["probability_loss"] <= hi <= 1
    assert a["p01"] <= a["p05"] <= a["p10"] <= a["p25"] <= a["median_terminal"]
    assert a["median_terminal"] <= a["p75"] <= a["p90"] <= a["p95"] <= a["p99"]


def test_monte_carlo_supports_both_methods_and_normalizes_weights():
    r = sample_returns()
    for method in ["Historical Bootstrap","Multivariate Normal"]:
        out = simulate_portfolio_paths(r,[2,1],horizon_days=5,paths=1000,method=method)
        assert np.isclose(out["weights"].sum(),1)
        assert out["wealth_paths"].shape == (1000,6)
        assert np.isfinite(out["cvar95"])


def test_monte_carlo_rejects_bad_weights_and_short_history():
    with pytest.raises(ValueError,match="Weights"):
        simulate_portfolio_paths(sample_returns(),[1,-1],horizon_days=5,paths=1000)
    with pytest.raises(ValueError,match="60 complete"):
        simulate_portfolio_paths(sample_returns(59),[1,1],horizon_days=5,paths=1000)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"horizon_days": True}, "Horizon"),
        ({"paths": True}, "Number of paths"),
        ({"seed": True}, "Seed"),
        ({"initial_value": True}, "Initial investment"),
    ],
)
def test_monte_carlo_rejects_boolean_numeric_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        simulate_portfolio_paths(sample_returns(), [0.5, 0.5], **kwargs)


def test_monte_carlo_rejects_missing_boolean_and_duplicate_observations():
    data = sample_returns()
    data.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        simulate_portfolio_paths(data, [0.5, 0.5], horizon_days=5, paths=1000)

    data = sample_returns().astype(object)
    data.iloc[0, 0] = True
    with pytest.raises(ValueError, match="Boolean"):
        simulate_portfolio_paths(data, [0.5, 0.5], horizon_days=5, paths=1000)

    data = sample_returns()
    data.index = list(data.index[:-1]) + [data.index[-2]]
    with pytest.raises(ValueError, match="unique"):
        simulate_portfolio_paths(data, [0.5, 0.5], horizon_days=5, paths=1000)


def test_monte_carlo_stably_normalizes_large_finite_weights():
    result = simulate_portfolio_paths(
        sample_returns(), [1e308, 5e307], horizon_days=5, paths=1000
    )
    assert np.allclose(result["weights"], [2 / 3, 1 / 3])


def test_monte_carlo_rejects_wealth_overflow():
    data = sample_returns()
    data.iloc[:, :] = 0.5
    with pytest.raises(ValueError, match="overflowed"):
        simulate_portfolio_paths(
            data, [0.5, 0.5], initial_value=1e308,
            horizon_days=365, paths=1000
        )


def test_monte_carlo_rejects_mixed_boolean_weights():
    with pytest.raises(ValueError, match="boolean"):
        simulate_portfolio_paths(
            sample_returns(), [True, 0.5], horizon_days=5, paths=1000
        )


def test_monte_carlo_warehouse_bridge_uses_strict_synchronized_returns(tmp_path):
    from market_data_warehouse import BAR_COLUMNS, ingest_bars
    from monte_carlo_portfolio import build_monte_carlo_returns_from_warehouse

    dates = pd.date_range("2024-01-01", periods=75, freq="B", tz="UTC")
    rows = []
    for symbol, drift in (("AAA", 0.001), ("BBB", 0.0005)):
        for i, stamp in enumerate(dates):
            price = 100.0 * (1.0 + drift) ** i
            rows.append({
                "symbol": symbol, "interval": "1d",
                "timestamp": stamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "open": price, "high": price * 1.01, "low": price * 0.99,
                "close": price, "volume": 1000.0, "provider": "TEST",
            })
    assert ingest_bars(pd.DataFrame(rows, columns=BAR_COLUMNS), path=str(tmp_path / "warehouse.sqlite3")) == len(rows)
    returns = build_monte_carlo_returns_from_warehouse(
        ["AAA", "BBB"], interval="1d", path=str(tmp_path / "warehouse.sqlite3")
    )
    assert list(returns.columns) == ["AAA", "BBB"]
    assert len(returns) == 74
    assert np.isfinite(returns.to_numpy()).all()
    assert returns.index.is_monotonic_increasing


def test_monte_carlo_warehouse_bridge_rejects_missing_or_short_data(tmp_path):
    from market_data_warehouse import BAR_COLUMNS, ingest_bars
    from monte_carlo_portfolio import build_monte_carlo_returns_from_warehouse

    dates = pd.date_range("2025-01-01", periods=10, freq="B", tz="UTC")
    rows = []
    for symbol in ("AAA", "BBB"):
        for i, stamp in enumerate(dates):
            price = 50.0 + i
            rows.append({
                "symbol": symbol, "interval": "1d",
                "timestamp": stamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "open": price, "high": price + 1, "low": price - 1,
                "close": price, "volume": 100.0, "provider": "TEST",
            })
    db = str(tmp_path / "warehouse.sqlite3")
    ingest_bars(pd.DataFrame(rows, columns=BAR_COLUMNS), path=db)
    with pytest.raises(ValueError, match="at least 60"):
        build_monte_carlo_returns_from_warehouse(["AAA", "BBB"], path=db)
    with pytest.raises(ValueError, match="missing selected"):
        build_monte_carlo_returns_from_warehouse(["AAA", "CCC"], path=db)
