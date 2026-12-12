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
